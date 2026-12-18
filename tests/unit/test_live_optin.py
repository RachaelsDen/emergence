"""Live selection must fail closed before any provider operation is available."""

from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import pytest

from emergence.config import ProviderConfig, ProviderKind, QuotaPolicy, Settings
from tests.integration._gateway_fixture import settings_for
from tests.live.contract import LiveConfigurationError, LiveOptions


def environment() -> dict[str, str]:
    return {
        "EMERGENCE_LIVE": "1",
        "EMERGENCE_CONFIG": "/operator/selected.yaml",
        "EMERGENCE_LIVE_PROVIDERS": "p",
        "EMERGENCE_LIVE_MAX_OUTPUT_TOKENS": "8",
        "EMERGENCE_LIVE_MAX_REQUEST_USD": "0.01",
        "EMERGENCE_LIVE_TOTAL_CAP_USD": "0.04",
    }


@pytest.mark.parametrize("flag", ["0", "", "true"])
def test_live_requires_exact_optin(flag: str) -> None:
    with pytest.raises(LiveConfigurationError, match="live_not_enabled"):
        LiveOptions.from_environment(environment() | {"EMERGENCE_LIVE": flag})


@pytest.mark.parametrize(
    "missing",
    [
        "EMERGENCE_CONFIG",
        "EMERGENCE_LIVE_PROVIDERS",
        "EMERGENCE_LIVE_MAX_OUTPUT_TOKENS",
        "EMERGENCE_LIVE_MAX_REQUEST_USD",
        "EMERGENCE_LIVE_TOTAL_CAP_USD",
    ],
)
def test_live_missing_selection_or_cap_is_a_failure(missing: str) -> None:
    values = environment()
    del values[missing]
    with pytest.raises(LiveConfigurationError, match="live_configuration_incomplete"):
        LiveOptions.from_environment(values)


def test_smoke_uses_isolated_enforced_state_and_preserves_operator_settings(tmp_path: Path) -> None:
    source = settings_for().model_copy(update={"enforce_budgets": False})
    bounded = LiveOptions.from_environment(environment()).bounded_settings(source, tmp_path)
    assert bounded.database_path == tmp_path / "smoke.sqlite3"
    assert bounded.spool_path == tmp_path / "spool"
    assert bounded.archive_path is None and bounded.archive_mount_path is None
    assert bounded.enforce_budgets
    assert bounded.providers["p"].monthly_budget == Decimal("100")
    assert not source.enforce_budgets
    assert source.providers["p"].monthly_budget == Decimal("100")


def test_total_cap_counts_all_cloud_selections_under_low_decimal_precision(tmp_path: Path) -> None:
    source = settings_for()
    source = source.model_copy(
        update={
            "providers": {
                "p": source.providers["p"],
                "q": source.providers["p"],
            }
        }
    )
    options = LiveOptions.from_environment(
        environment()
        | {
            "EMERGENCE_LIVE_PROVIDERS": "p,q",
            "EMERGENCE_LIVE_MAX_REQUEST_USD": "0.0100001",
            "EMERGENCE_LIVE_TOTAL_CAP_USD": "0.02",
        }
    )
    with (
        localcontext(prec=2),
        pytest.raises(LiveConfigurationError, match="live_total_cap_insufficient"),
    ):
        options.bounded_settings(source, tmp_path)


@pytest.mark.parametrize("alias", [None, "alternative"])
def test_live_multiple_aliases_require_explicit_selection(alias: str | None) -> None:
    source = settings_for()
    provider = source.providers["p"]
    provider = provider.model_copy(
        update={
            "models": {
                "m": provider.models["m"],
                "alternative": provider.models["m"].model_copy(update={"id": "different-model"}),
            }
        }
    )
    source = source.model_copy(update={"providers": {"p": provider}})
    values = environment()
    if alias is not None:
        values["EMERGENCE_LIVE_MODELS"] = '{"p":"alternative"}'
    options = LiveOptions.from_environment(values)
    if alias is None:
        with pytest.raises(LiveConfigurationError, match="live_model_selection_required"):
            options.model(source, "p")
    else:
        assert options.model(source, "p") == "alternative"


def configured(source: Settings, selected: dict[str, Any], other: dict[str, Any]) -> Settings:
    """The fixture provider with `selected` overrides, plus a MiniMax provider with
    `other` overrides that the smoke run does not select."""
    unselected = ProviderConfig(
        kind=ProviderKind.MINIMAX,
        base_url="https://unselected-fixture.invalid/v1",
        quota_policy=QuotaPolicy.LOCAL_LIMITS_ONLY,
    ).model_copy(update=other)
    return source.model_copy(
        update={
            "providers": {
                "p": source.providers["p"].model_copy(update=selected),
                "q": unselected,
            }
        }
    )


def smoke(values: dict[str, str], source: Settings, path: Path) -> Settings:
    return LiveOptions.from_environment(values).bounded_settings(source, path)


@pytest.mark.parametrize(
    "other, selected",
    [
        # The inference rule: a key reused across vendors is sent to each endpoint.
        ({"credential_env": "TEST_E005_INFERENCE"}, {}),
        ({"reporting_credential_env": "TEST_E005_INFERENCE"}, {}),
        ({"enabled": False, "credential_env": "TEST_E005_INFERENCE"}, {}),
        # The reporting rule: a reporting value belongs to one provider.
        (
            {"credential_env": "TEST_SMOKE_REPORT"},
            {"reporting_credential_env": "TEST_SMOKE_REPORT"},
        ),
        (
            {"reporting_credential_env": "TEST_SMOKE_REPORT"},
            {"reporting_credential_env": "TEST_SMOKE_REPORT"},
        ),
    ],
    ids=["inference", "reporting", "disabled", "own-reporting", "both-reporting"],
)
def test_smoke_refuses_a_credential_shared_with_an_unselected_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, other: dict[str, Any], selected: dict[str, Any]
) -> None:
    monkeypatch.setenv("TEST_E005_INFERENCE", "synthetic-smoke-inference-key")
    monkeypatch.setenv("TEST_SMOKE_REPORT", "synthetic-smoke-reporting-key")
    source = configured(settings_for(), selected, other)
    with pytest.raises(LiveConfigurationError, match="live_shared_credential"):
        smoke(environment(), source, tmp_path)


def test_smoke_narrows_only_after_checking_the_complete_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_E005_INFERENCE", "synthetic-smoke-inference-key")
    monkeypatch.setenv("TEST_Q_INFERENCE", "synthetic-unselected-inference-key")
    source = configured(settings_for(), {}, {"credential_env": "TEST_Q_INFERENCE"})
    bounded = smoke(environment(), source, tmp_path)
    assert set(bounded.providers) == {"p"}
    assert set(source.providers) == {"p", "q"}


def test_smoke_leaves_a_missing_reporting_key_to_the_reporting_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inference alone may run: a missing reporting key is not a shared one."""
    monkeypatch.setenv("TEST_E005_INFERENCE", "synthetic-smoke-inference-key")
    source = configured(settings_for(), {"reporting_credential_env": "TEST_ABSENT"}, {})
    assert set(smoke(environment(), source, tmp_path).providers) == {"p"}
