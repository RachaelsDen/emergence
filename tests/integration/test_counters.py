"""Requests and tokens are counted as they are recorded; /metrics reads what was kept."""

import re
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from _gateway_fixture import answer, gateway_for
from sqlalchemy import func, select, text
from sqlalchemy.dialects import sqlite
from sqlalchemy.ext.asyncio import AsyncSession
from test_budget_concurrency import NOW, admit, configuration
from test_migrations import migrated_path as migrated_path

from emergence.inference.schemas import TokenUsage
from emergence.resources.quota_polling import QuotaMonitor
from emergence.resources.usage_totals import fold_usage
from emergence.storage.models import audit_events, providers, requests, usage_transactions
from emergence.telemetry.metrics import InferenceMetrics, render_metrics

REQUESTS, TOKENS = "emergence_requests_total", "emergence_observed_tokens_total"
# Tables with a row per request: a scrape must not read them.
HISTORY = ("requests", "usage_transactions", "usage_sequence")
# A reported sample: its name, its labels, and its value as written.
Sample = tuple[str, dict[str, str], str]

VIOLATION = (
    select(audit_events.c.id)
    .join(requests, requests.c.id == audit_events.c.request_id)
    .where(
        audit_events.c.action == "billable_bound_violation",
        requests.c.provider_id == "p",
        requests.c.model_id == "alias",
    )
    .limit(1)
)


def ordered(samples: Sequence[Sample]) -> list[Sample]:
    return sorted(samples, key=lambda sample: (sample[0], sorted(sample[1].items()), sample[2]))


def reported(text: str) -> list[Sample]:
    found: list[Sample] = []
    for line in text.splitlines():
        match = re.fullmatch(r"(\w+)\{([^}]*)\} (\S+)", line)
        if match and match[1] in (REQUESTS, TOKENS):
            found.append((match[1], dict(re.findall(r'(\w+)="([^"]*)"', match[2])), match[3]))
    return ordered(found)


class Recording:
    """A session proxy that keeps the statements a reader issues."""

    def __init__(self, session: AsyncSession, sink: list[Any]) -> None:
        self._session = session
        self._sink = sink

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    async def _run(self, method: str, statement: Any, *args: Any, **kwargs: Any) -> Any:
        self._sink.append(statement)
        return await getattr(self._session, method)(statement, *args, **kwargs)

    async def execute(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return await self._run("execute", statement, *args, **kwargs)

    async def scalars(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return await self._run("scalars", statement, *args, **kwargs)

    async def stream(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return await self._run("stream", statement, *args, **kwargs)


def capture(monkeypatch: pytest.MonkeyPatch, database: Any, sink: list[Any]) -> None:
    """Record every statement the database's read sessions are given."""
    original = database.session

    @asynccontextmanager
    async def session() -> AsyncGenerator[Any, None]:
        async with original() as inner:
            yield Recording(inner, sink)

    monkeypatch.setattr(database, "session", session)


async def plans(database: Any, statements: Sequence[Any]) -> list[list[str]]:
    """The steps SQLite will take for each statement, with its parameters bound."""
    result: list[list[str]] = []
    async with database.session() as inner:
        for statement in statements:
            explained = statement.compile(
                dialect=sqlite.dialect(), compile_kwargs={"render_postcompile": True}
            )
            rows = await (await inner.connection()).exec_driver_sql(
                "EXPLAIN QUERY PLAN " + str(explained), tuple(explained.params.values())
            )
            result.append([str(row[-1]) for row in rows.all()])
    return result


async def previous(session: AsyncSession) -> list[Sample]:
    """The two totals as /metrics computed them before anything was kept: group every
    request, and stream every charge, summing in Python."""
    samples: list[Sample] = [
        (REQUESTS, {"provider": row.provider_id, "model": row.model_id}, str(row.total))
        for row in await session.execute(
            select(
                requests.c.provider_id, requests.c.model_id, func.count().label("total")
            ).group_by(requests.c.provider_id, requests.c.model_id)
        )
    ]
    tokens: dict[tuple[str, str | None, bool, str], int] = {}
    usage = await session.stream(
        select(
            usage_transactions.c.provider_id,
            usage_transactions.c.model_id,
            usage_transactions.c.request_id.is_not(None).label("request_usage"),
            usage_transactions.c.input_tokens,
            usage_transactions.c.cached_input_tokens,
            usage_transactions.c.output_tokens,
        ).execution_options(yield_per=512)
    )
    async for row in usage:
        for dimension, count in (
            ("input", row.input_tokens),
            ("cached_input", row.cached_input_tokens),
            ("output", row.output_tokens),
        ):
            if count is not None:
                key = (row.provider_id, row.model_id, row.request_usage, dimension)
                tokens[key] = tokens.get(key, 0) + count
    samples.extend(
        (
            TOKENS,
            {
                "provider": provider,
                "model": model or "unattributed",
                "source": "request" if request_usage else "provider_report",
                "dimension": dimension,
            },
            str(count),
        )
        for (provider, model, request_usage, dimension), count in tokens.items()
    )
    return ordered(samples)


async def history(database: Any, ledger: Any) -> None:
    """Every kind of row the totals are made of."""
    async with database.write() as session:
        for index in range(5):
            key = f"charge-{index}"
            await admit(session, ledger, key, 2, NOW)
            await ledger.settle(
                session,
                key,
                TokenUsage(input_tokens=1, cached_input_tokens=1, output_tokens=2),
                NOW,
            )
        await admit(session, ledger, "held", 2, NOW)
        assert not await ledger.settle(session, "held", TokenUsage(), NOW)
        await session.execute(providers.insert().values(id="q", kind="openai"))
        base = {"provider_id": "p", "currency": "USD", "occurred_at": NOW.isoformat()}
        for row in (
            # A report row that carries token counts, with no model of its own.
            {"id": "report-tokens", "input_tokens": 7, "cached_input_tokens": 0},
            # A report row that names a model.
            {"id": "report-model", "model_id": "alias", "output_tokens": 2},
            # A charge in another currency: its tokens count, its money does not.
            {
                "id": "euros",
                "request_id": "charge-0",
                "model_id": "alias",
                "currency": "EUR",
                "input_tokens": 3,
            },
        ):
            values = {**base, "reconciliation_id": row["id"], **row}
            await session.execute(usage_transactions.insert().values(**values))
        # Two counts whose sum does not fit SQLite's signed integer type.
        for identity in ("huge-a", "huge-b"):
            await session.execute(
                usage_transactions.insert().values(
                    id=identity,
                    reconciliation_id=identity,
                    provider_id="q",
                    currency="USD",
                    input_tokens=2**63 - 1,
                    occurred_at=NOW.isoformat(),
                )
            )


async def scrape(gateway: Any, monitor: QuotaMonitor) -> list[Sample]:
    return reported(await render_metrics(gateway, monitor, InferenceMetrics()))


@pytest.mark.anyio
async def test_metrics_totals_equal_the_previous_computation(migrated_path: Path) -> None:
    settings = configuration()
    async with (
        gateway_for(migrated_path, settings, lambda request: answer()) as (
            gateway,
            ledger,
            database,
            spool,
        ),
        httpx.AsyncClient() as client,
    ):
        monitor = QuotaMonitor(settings, database, spool, client)
        await history(database, ledger)
        async with database.session() as session:
            expected = await previous(session)
        assert len(expected) > 5
        # A read-only scrape folds in memory what no writable caller has folded yet.
        assert await scrape(gateway, monitor) == expected
        for provider in ("p", "q"):
            async with database.write() as session:
                await fold_usage(session, provider)
        assert await scrape(gateway, monitor) == expected
        # The exactness that made the previous code stream: Python integers, unbounded.
        assert [sample for sample in expected if sample[1]["provider"] == "q"] == [
            (
                TOKENS,
                {
                    "provider": "q",
                    "model": "unattributed",
                    "source": "provider_report",
                    "dimension": "input",
                },
                str(2 * (2**63 - 1)),
            )
        ]
        assert (REQUESTS, {"provider": "p", "model": "alias"}, "6") in expected


@pytest.mark.anyio
async def test_a_scrape_and_the_admission_audit_check_read_no_history(
    migrated_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Shadow mode: the point is a long history, not the budget.
    settings = configuration(shadow=True)
    async with gateway_for(migrated_path, settings, lambda request: answer()) as (
        gateway,
        ledger,
        database,
        spool,
    ):
        async with database.write() as session:
            for index in range(300):
                key = f"charge-{index:03d}"
                await admit(session, ledger, key, 1, NOW)
                await ledger.settle(session, key, TokenUsage(input_tokens=1, output_tokens=1), NOW)
            # Every second release wrote an audit row, as the ledger does.
            await session.execute(
                audit_events.insert(),
                [
                    {
                        "occurred_at": NOW.isoformat(),
                        "actor_id": "system",
                        "action": "no_charge",
                        "request_id": f"charge-{index:03d}",
                        "provider_id": "p",
                    }
                    for index in range(0, 300, 2)
                ],
            )
        # What a writable caller leaves behind: nothing to catch up.
        async with database.write() as session:
            for provider in ("p", "q"):
                await fold_usage(session, provider)
        async with httpx.AsyncClient() as client:
            monitor = QuotaMonitor(settings, database, spool, client)
            statements: list[Any] = []
            capture(monkeypatch, database, statements)
            # Planner statistics may or may not be present; neither may reach into history.
            for statistics in ("absent", "present"):
                if statistics == "present":
                    async with database.write() as session:
                        await session.execute(text("ANALYZE"))
                statements.clear()
                first = await scrape(gateway, monitor)
                # The request count, and the two token dimensions the charges carry.
                assert len(first) == 3
                issued = [*statements, VIOLATION]
                for statement in issued:
                    rendered_sql = str(statement)
                    assert "usage_transactions" not in rendered_sql, (statistics, rendered_sql)
                for statement, plan in zip(issued, await plans(database, issued), strict=True):
                    for step in plan:
                        scanned = re.search(r"(?:^|\s)SCAN\s", step)
                        assert not (scanned and any(table in step for table in HISTORY)), (
                            statistics,
                            str(statement),
                            plan,
                        )
                audit_plan = (await plans(database, [VIOLATION]))[0]
                assert any(
                    "ix_audit_events_action" in step and "SEARCH" in step for step in audit_plan
                ), audit_plan
                async with database.session() as session:
                    assert await session.scalar(VIOLATION) is None
            # A provider's first row registers it, so a scrape finds it without scanning
            # the sequence, and catches up that one row through a range over the sequence.
            async with database.write() as session:
                await session.execute(providers.insert().values(id="q", kind="openai"))
                await session.execute(
                    usage_transactions.insert().values(
                        id="newcomer",
                        reconciliation_id="newcomer",
                        provider_id="q",
                        currency="USD",
                        input_tokens=11,
                        occurred_at=NOW.isoformat(),
                    )
                )
            statements.clear()
            after = await scrape(gateway, monitor)
            assert any(sample[1].get("provider") == "q" and sample[2] == "11" for sample in after)
            catch_up = [s for s in statements if "usage_transactions" in str(s)]
            assert len(catch_up) == 1
            plan = (await plans(database, catch_up))[0]
            assert any("SEARCH usage_sequence" in step for step in plan), plan
            assert not any("SCAN" in step for step in plan), plan
