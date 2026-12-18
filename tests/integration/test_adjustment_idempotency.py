"""Financial operation identities survive retry, conflict and concurrent delivery."""

import pytest
from anyio import create_task_group
from httpx import AsyncClient
from pydantic import JsonValue
from test_api import JSON_OBJECT
from test_api import api as api
from test_api import metrics_enabled as metrics_enabled
from test_api import provider_enabled as provider_enabled
from test_migrations import migrated_path as migrated_path


@pytest.mark.anyio
@pytest.mark.parametrize("concurrent", [False, True])
async def test_same_adjustment_key_applies_once(
    api: tuple[AsyncClient, list[str]], concurrent: bool
) -> None:
    client, calls = api
    receipts: list[dict[str, JsonValue]] = []

    async def deliver() -> None:
        response = await client.post(
            "/api/v1/budgets/adjustments",
            json={"provider": "p", "amount": "10", "kind": "grant", "reason": "Confirmed grant"},
            headers={"Idempotency-Key": "one-grant"},
        )
        assert response.status_code == 200
        receipts.append(JSON_OBJECT.validate_json(response.content))

    if concurrent:
        async with create_task_group() as tasks:
            tasks.start_soon(deliver)
            tasks.start_soon(deliver)
    else:
        await deliver()
        await deliver()
    current = JSON_OBJECT.validate_json((await client.get("/api/v1/budgets")).content)
    budgets = current["budgets"]
    assert isinstance(budgets, list) and isinstance(budgets[0], dict)
    assert budgets[0]["adjustments"] == "10"
    assert sum(item["replayed"] is True for item in receipts) == 1
    assert sum(item["replayed"] is False for item in receipts) == 1
    assert receipts[0]["adjustment_id"] == receipts[1]["adjustment_id"]
    assert calls == []


@pytest.mark.anyio
async def test_adjustment_key_cannot_be_reused_for_different_money_or_reason(
    api: tuple[AsyncClient, list[str]],
) -> None:
    client, _ = api
    body = {"provider": "p", "amount": "1", "kind": "grant", "reason": "password=first"}
    headers = {"Idempotency-Key": "conflict"}
    assert (
        await client.post("/api/v1/budgets/adjustments", json=body, headers=headers)
    ).status_code == 200
    for altered in ({**body, "amount": "2"}, {**body, "reason": "password=second"}):
        response = await client.post("/api/v1/budgets/adjustments", json=altered, headers=headers)
        assert response.status_code == 409
        assert (
            JSON_OBJECT.validate_json(response.content)["error"]
            == "adjustment_idempotency_conflict"
        )


@pytest.mark.anyio
@pytest.mark.parametrize("key", [None, "", "two words", "x" * 129])
async def test_adjustment_requires_a_bounded_visible_operation_key(
    api: tuple[AsyncClient, list[str]], key: str | None
) -> None:
    client, _ = api
    response = await client.post(
        "/api/v1/budgets/adjustments",
        json={"provider": "p", "amount": "1", "kind": "grant", "reason": "confirmed"},
        headers={} if key is None else {"Idempotency-Key": key},
    )
    assert response.status_code == 422
    assert JSON_OBJECT.validate_json(response.content)["error"] == "invalid_request"


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("path", "body"),
    [
        (
            "/api/v1/budgets/adjustments",
            b'{"provider":"p","amount":"1","amount":"100","kind":"grant","reason":"duplicate"}',
        ),
        (
            "/api/v1/inference",
            b'{"provider":"p","model":"m","messages":[{"role":"user","content":"hi"}],'
            b'"max_output_tokens":5,"max_output_tokens":9}',
        ),
        (
            "/api/v1/inference/unresolved/resolution",
            b'{"amount":"1","amount":"100","reason":"duplicate"}',
        ),
        (
            "/api/v1/providers/p/exhaustion/resolution",
            b'{"request_id":"first","request_id":"second","observation_id":1,"reason":"duplicate"}',
        ),
    ],
)
async def test_duplicate_members_are_rejected_before_the_operation_runs(
    api: tuple[AsyncClient, list[str]], path: str, body: bytes
) -> None:
    client, calls = api
    response = await client.post(path, content=body, headers={"Idempotency-Key": "duplicate"})
    assert response.status_code == 422
    assert JSON_OBJECT.validate_json(response.content)["error"] == "duplicate_json_member"
    assert calls == []
    budgets = JSON_OBJECT.validate_json((await client.get("/api/v1/budgets")).content)["budgets"]
    assert isinstance(budgets, list) and isinstance(budgets[0], dict)
    assert budgets[0]["adjustments"] == "0" and budgets[0]["reserved"] == "0"


@pytest.mark.anyio
async def test_authentication_precedes_the_duplicate_member_check(
    api: tuple[AsyncClient, list[str]],
) -> None:
    client, _ = api
    response = await client.post(
        "/api/v1/budgets/adjustments",
        content=b'{"provider":"p","amount":"1","amount":"100","kind":"grant","reason":"duplicate"}',
        headers={"Idempotency-Key": "duplicate", "Authorization": ""},
    )
    assert response.status_code == 401
    assert JSON_OBJECT.validate_json(response.content)["error"] == "unauthorized"
