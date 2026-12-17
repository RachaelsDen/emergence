"""Chat-completion transport shared only where the wire protocol is compatible."""

import json
import re
from typing import Final

import httpx
from anyio import fail_after
from pydantic import JsonValue, SecretStr, TypeAdapter

from emergence.config import ModelConfig, ProviderConfig, ProviderKind, Settings
from emergence.inference.schemas import InferenceRequest, InferenceResult, TokenUsage
from emergence.telemetry.logging import SECRET_FIELD, Redactor

from .contracts import FeatureBound as FeatureBound
from .contracts import Provider as Provider
from .contracts import ProviderFailure as ProviderFailure
from .wire import Completion


def _skip_space(text: str, index: int) -> int:
    while index < len(text) and text[index] in " \t\r\n":
        index += 1
    return index


def _value_end(text: str, index: int) -> int:
    """Index just past the JSON value starting at index, or the end of a truncated one."""
    if text[index] == '"':
        end = index + 1
        while end < len(text) and text[end] != '"':
            end += 2 if text[end] == "\\" else 1
        return end + 1 if end < len(text) else len(text)
    if text[index] not in "{[":
        end = index
        while end < len(text) and text[end] not in ",}]":
            end += 1
        return end
    depth = 0
    cursor = index
    while cursor < len(text):
        char = text[cursor]
        if char == '"':
            cursor = _value_end(text, cursor)
            continue
        if char in "{[":
            depth += 1
        elif char in "}]" and (depth := depth - 1) == 0:
            return cursor + 1
        cursor += 1
    return len(text)


def _sensitive_field(name: str) -> bool:
    """Whether a field name marks its value as credential material when it can be read."""
    try:
        decoded = json.loads(f'"{name}"')
    except ValueError:
        # A name that cannot be read cannot be trusted to be harmless.
        return True
    return SECRET_FIELD.search(decoded) is not None


# Statuses that are known not to be a successful inference, whatever the body says.
_REJECTED: Final = frozenset({400, 401, 403, 404, 422, 429})


class DuplicateMember(ValueError):
    pass


def unique_members(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    members = dict(pairs)
    if len(members) != len(pairs):
        raise DuplicateMember
    return members


def _reject_nonfinite(_: str) -> None:
    raise ValueError("nonfinite provider number")


def isolated_inference_credential(
    settings: Settings, name: str, credential: SecretStr | None
) -> SecretStr | None:
    """Return `credential` once it is isolated from API roles, reporting and other providers.

    Every configured provider takes part in the comparison, enabled or not, so a caller
    that narrows the configuration must still check against the complete one.
    """
    if credential is None:
        return None
    protected: list[str | None] = [settings.operator_token_env, settings.reader_token_env]
    for other, provider in settings.providers.items():
        if other != name:
            # A key reused across vendors is sent to each of their endpoints.
            protected.append(provider.credential_env)
        # Subscription reporting may reuse only its own provider's inference key.
        if other != name or provider.kind is ProviderKind.OPENAI:
            protected.append(provider.reporting_credential_env)
    if any(credential == settings.secret(env) for env in protected):
        raise ProviderFailure("shared_inference_credential")
    return credential


class ChatAdapter:
    """One injected HTTP client; no credential-bearing errors or automatic retries."""

    output_parameter: str = "max_tokens"
    mandatory_reasoning: bool = False
    default_reasoning_possible: bool = False
    supports_reasoning_control: bool = False

    def __init__(
        self, name: str, config: ProviderConfig, settings: Settings, client: httpx.AsyncClient
    ) -> None:
        self.name = name
        self.config = config
        self._settings = settings
        self._client = client
        self._redactor = Redactor(settings.secrets())

    def features(self, model: ModelConfig) -> tuple[FeatureBound, ...]:
        """Declare token overlap and which provider limits have supporting evidence."""
        input_bounded = model.input_bound_verified and bool(
            (model.input_bound_evidence or "").strip()
        )
        output_bounded = model.output_bound_verified and bool((model.bound_evidence or "").strip())
        reasoning_bounded = (
            output_bounded
            and model.reasoning_in_output_bound_verified
            and bool((model.reasoning_bound_evidence or "").strip())
        )
        return (
            FeatureBound(
                dimension="input",
                unit="token",
                bounded=input_bounded,
                mechanism="UTF-8 byte bound plus verified per-message protocol overhead",
                evidence=model.input_bound_evidence,
            ),
            FeatureBound(
                dimension="cached_input",
                unit="token",
                bounded=input_bounded,
                mechanism="reserve all input at uncached price; cache count overlaps input",
                evidence=model.input_bound_evidence,
                included_in="input",
            ),
            FeatureBound(
                dimension="output",
                unit="token",
                bounded=output_bounded,
                mechanism=self.output_parameter,
                evidence=model.bound_evidence,
            ),
            FeatureBound(
                dimension="reasoning",
                unit="token",
                bounded=reasoning_bounded,
                mechanism=self.output_parameter,
                evidence=model.reasoning_bound_evidence,
                included_in="output",
            ),
            FeatureBound(
                dimension="tools", unit="call", bounded=False, mechanism="disabled", evidence=None
            ),
            FeatureBound(
                dimension="extras",
                unit="vendor",
                bounded=False,
                mechanism="disabled",
                evidence=None,
            ),
        )

    def preflight(self, request: InferenceRequest, *, cost_enforced: bool) -> ModelConfig:
        model = self.config.models.get(request.model)
        if not self.config.enabled or model is None:
            raise ProviderFailure("model_unavailable")
        if request.tools or request.extensions:
            raise ProviderFailure("unbounded_feature")
        if request.reasoning and not (self.supports_reasoning_control or self.mandatory_reasoning):
            raise ProviderFailure("unsupported_reasoning_control")
        if request.max_output_tokens > model.max_output_tokens:
            raise ProviderFailure("output_limit_exceeded")
        input_bound = sum(
            len(message.content.encode("utf-8")) + model.input_overhead_tokens
            for message in request.messages
        )
        if input_bound > model.max_input_tokens:
            raise ProviderFailure("input_limit_exceeded")
        if cost_enforced:
            required = {"input", "output"}
            if request.reasoning or self.mandatory_reasoning or self.default_reasoning_possible:
                required.add("reasoning")
            if any(
                not feature.bounded
                for feature in self.features(model)
                if feature.dimension in required
            ):
                raise ProviderFailure("unverified_billable_bound")
        self._inference_credential()
        return model

    def payload(self, request: InferenceRequest, model: ModelConfig) -> dict[str, JsonValue]:
        payload: dict[str, JsonValue] = {
            "model": model.id,
            "messages": [message.model_dump(mode="json") for message in request.messages],
            self.output_parameter: request.max_output_tokens,
            "stream": False,
        }
        if request.temperature is not None:
            payload["temperature"] = request.temperature
        return payload

    def _inference_credential(self) -> SecretStr | None:
        """Resolve a header-safe credential isolated from API, reporting and other providers."""
        credential = self._settings.secret(self.config.credential_env)
        if credential is not None and any(
            not "!" <= char <= "~" for char in credential.get_secret_value()
        ):
            raise ProviderFailure("invalid_inference_credential")
        return isolated_inference_credential(self._settings, self.name, credential)

    def headers(self) -> dict[str, str]:
        headers = {"Accept-Encoding": "identity"}
        # Use the exact value just checked, not a second lookup after preflight.
        credential = self._inference_credential()
        if credential is not None:
            headers["Authorization"] = f"Bearer {credential.get_secret_value()}"
        if self.config.kind is ProviderKind.OPENAI:
            if self.config.organization:
                headers["OpenAI-Organization"] = self.config.organization
            if self.config.project:
                headers["OpenAI-Project"] = self.config.project
        return headers

    def _ordered_members(self, pairs: list[tuple[str, JsonValue]]) -> JsonValue:
        """Evidence for one decoded object; a repeated name keeps its members as pairs."""
        members = [(self._redactor.text(name), value) for name, value in pairs]
        if len({name for name, _ in members}) != len(members):
            return [
                [name, "[REDACTED]" if SECRET_FIELD.search(name) else value]
                for name, value in members
            ]
        return dict(members)

    def _conflicting_evidence(self, content: bytes) -> JsonValue:
        """Ordered evidence for a body with repeated members, with decoded content redacted."""
        try:
            ordered: JsonValue = json.loads(
                content,
                object_pairs_hook=self._ordered_members,
                parse_float=str,
                parse_constant=_reject_nonfinite,
            )
        except (ValueError, RecursionError):
            # None of it can be shown safely, so none of it is kept.
            return None
        return self._redactor.value(ordered)

    def _partial_evidence(self, data: bytes | bytearray) -> str:
        """Redact a truncated or unparsable body after decoding every JSON string in it.

        Literal redaction alone lets a credential written with JSON escapes reach the
        archive. Text outside string literals is structure and is redacted as it stands.
        """
        text = data.decode("utf-8", errors="replace")
        kept: list[str] = []
        start = 0
        while (quote := text.find('"', start)) >= 0:
            kept.append(text[start:quote])
            end = quote + 1
            while end < len(text) and text[end] != '"':
                end += 2 if text[end] == "\\" else 1
            closed = end < len(text)
            after = end + 1 if closed else len(text)
            colon = _skip_space(text, after)
            if closed and colon < len(text) and text[colon] == ":":
                # A field name: its value gets the treatment structured redaction gives it.
                kept.append(self._decoded_literal(text[quote + 1 : end], True))
                kept.append(text[after : colon + 1])
                value = _skip_space(text, colon + 1)
                kept.append(text[colon + 1 : value])
                if not _sensitive_field(text[quote + 1 : end]):
                    start = value
                elif value < len(text):
                    kept.append('"[REDACTED]"')
                    start = _value_end(text, value)
                else:
                    start = value
                continue
            kept.append(self._decoded_literal(text[quote + 1 : end], closed))
            start = after
        kept.append(text[start:])
        return self._redactor.text("".join(kept))

    def _decoded_literal(self, body: str, closed: bool) -> str:
        """One JSON string literal, decoded and redacted; an open one stays visibly open."""
        if not closed:
            # Keep the decodable prefix of a literal cut off by the limit or the disconnect.
            index = 0
            while index < len(body):
                if body[index] != "\\":
                    index += 1
                elif index + 1 >= len(body) or (
                    body[index + 1] == "u"
                    and re.fullmatch(r"[0-9a-fA-F]{4}", body[index + 2 : index + 6]) is None
                ):
                    body = body[:index]
                    break
                else:
                    index += 2
        try:
            decoded = json.loads(f'"{body}"')
        except ValueError:
            # Shown only when it can be decoded, so a literal that cannot be is not shown.
            return '"[unparsed text]"' if closed else '"[unparsed text'
        shown = json.dumps(self._redactor.text(decoded))
        return shown if closed else shown[:-1]

    async def infer(self, request: InferenceRequest) -> InferenceResult:
        model = self.preflight(request, cost_enforced=False)
        body = bytearray()
        # Set once the headers arrive, so a failed body read can keep what they proved.
        status_code: int | None = None
        try:
            with fail_after(self.config.timeout_seconds):
                async with self._client.stream(
                    "POST",
                    self.config.inference_url,
                    headers=self.headers(),
                    json=self.payload(request, model),
                    timeout=self.config.timeout_seconds,
                    follow_redirects=False,
                ) as response:
                    status_code = response.status_code
                    if response.headers.get("content-encoding", "identity").strip().lower() != (
                        "identity"
                    ):
                        if status_code in _REJECTED:
                            # A known rejection is final even when its body cannot be read.
                            raise ProviderFailure("provider_rejected", status_code=status_code)
                        raise ProviderFailure(
                            "provider_response_encoding_unsupported",
                            ambiguous=True,
                            status_code=status_code,
                        )

                    def append(chunk: bytes) -> None:
                        remaining = self.config.response_limit_bytes - len(body)
                        if len(chunk) > remaining:
                            body.extend(chunk[:remaining])
                            evidence = self._partial_evidence(body)
                            if status_code in _REJECTED:
                                # A known rejection is final even when its body was cut off.
                                raise ProviderFailure(
                                    "provider_rejected",
                                    status_code=status_code,
                                    raw_response=evidence,
                                )
                            raise ProviderFailure(
                                "provider_response_too_large",
                                ambiguous=True,
                                raw_response=evidence,
                            )
                        body.extend(chunk)

                    if response.is_stream_consumed:
                        append(response.content)  # An injected transport may preload the body.
                    else:
                        async for chunk in response.aiter_raw():
                            append(chunk)
                    content = bytes(body)
        except (TimeoutError, httpx.RequestError):
            evidence = self._partial_evidence(body)
            if status_code in _REJECTED:
                # The headers already proved the rejection; an unreadable body changes nothing.
                raise ProviderFailure(
                    "provider_rejected", status_code=status_code, raw_response=evidence
                ) from None
            raise ProviderFailure(
                "provider_transport_error", ambiguous=True, raw_response=evidence
            ) from None
        wire: JsonValue = None
        try:
            # The JSON archive represents decimal tokens as their exact original text.
            parsed: JsonValue = json.loads(
                content,
                object_pairs_hook=unique_members,
                parse_float=str,
                parse_constant=_reject_nonfinite,
            )
            # Keep actual JSON types for schema validation, not the evidence strings.
            wire = self._redactor.value(TypeAdapter(JsonValue).validate_json(content))
            raw = self._redactor.value(parsed)
        except DuplicateMember:
            # Keep every member as evidence, but only as decoded names and values the
            # redactor has seen: raw text can hide a credential inside JSON escapes.
            evidence = self._conflicting_evidence(content)
            if status_code in _REJECTED:
                # The headers already proved the rejection, whatever shape the body has.
                raise ProviderFailure(
                    "provider_rejected", status_code=status_code, raw_response=evidence
                ) from None
            raise ProviderFailure(
                "provider_schema_error",
                ambiguous=True,
                status_code=status_code,
                raw_response=evidence,
            ) from None
        except (ValueError, RecursionError):
            raw = self._partial_evidence(content)
        if not 200 <= status_code < 300:
            # Auth/rate-limit rejection is known not to be a successful inference;
            # other errors are conservative because providers can fail after work.
            raise ProviderFailure(
                "provider_rejected",
                ambiguous=status_code not in _REJECTED,
                status_code=status_code,
                raw_response=raw,
            )
        try:
            if not isinstance(raw, dict):
                raise ValueError("provider response is not a JSON object")
            completion = Completion.model_validate(wire)
            usage = completion.usage
            normalized = TokenUsage(
                input_tokens=usage.prompt_tokens if usage else None,
                output_tokens=usage.completion_tokens if usage else None,
                cached_input_tokens=(
                    usage.prompt_tokens_details.cached_tokens
                    if usage and usage.prompt_tokens_details
                    else None
                ),
                reasoning_tokens=(
                    usage.completion_tokens_details.reasoning_tokens
                    if usage and usage.completion_tokens_details
                    else None
                ),
            )
        except ValueError:
            raise ProviderFailure(
                "provider_schema_error", ambiguous=True, raw_response=raw
            ) from None
        if completion.model != model.id:
            raise ProviderFailure("provider_model_mismatch", ambiguous=True, raw_response=raw)
        choice = completion.choices[0]
        if choice.message.tool_calls:
            raise ProviderFailure("unexpected_tool_response", ambiguous=True, raw_response=raw)
        return InferenceResult(
            provider=self.name,
            model=request.model,
            upstream_model=completion.model,
            upstream_request_id=completion.id,
            content=choice.message.content or "",
            finish_reason=choice.finish_reason,
            usage=normalized,
            raw_usage=raw.get("usage"),
            raw_response=raw,
        )
