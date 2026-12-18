"""The balance projection reads exact totals and open holds instead of replaying the ledger."""

import json
import re
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest
from _gateway_fixture import answer, gateway_for
from sqlalchemy import func, select, text
from sqlalchemy.dialects import sqlite
from sqlalchemy.ext.asyncio import AsyncSession
from test_budget_concurrency import admit, configuration, prepared
from test_migrations import migrated_path as migrated_path
from test_reconciliation_recovery import report

from emergence.config import ProviderKind, Settings
from emergence.inference.schemas import TokenUsage
from emergence.resources.budgets import (
    BudgetBalance,
    BudgetError,
    BudgetPeriod,
    find_period,
    month,
    period,
    projection,
)
from emergence.resources.reporting_store import ReportingStore
from emergence.resources.usage_totals import fold_usage
from emergence.storage.archive import Spool
from emergence.storage.database import Database
from emergence.storage.models import (
    budget_adjustments,
    request_reservations,
    requests,
    reservation_events,
    usage_transactions,
)
from emergence.storage.usage_totals import (
    active_holds,
    usage_daily_totals,
    usage_fold_state,
    usage_sequence,
)
from emergence.telemetry.logging import Redactor

NOW = datetime(2026, 11, 29, 12, tzinfo=UTC)
DECEMBER = NOW.replace(month=12, day=1)
HISTORY = ("usage_transactions", "request_reservations", "reservation_events")
# Tables with a row per request. usage_daily_totals has about a row per provider and
# day instead, so scanning it is bounded by the calendar and not by traffic.
DERIVED = ("usage_sequence", "reservation_latest_events")


async def reference(
    session: AsyncSession, settings: Settings, provider: str, current: BudgetPeriod
) -> BudgetBalance:
    """The projection exactly as it was before totals were kept: one pass over every row."""
    config = settings.providers[provider]
    key, start, end, opening = current
    openai = config.kind == ProviderKind.OPENAI
    holds, events, usage = request_reservations.c, reservation_events.c, usage_transactions.c
    terminal = select(events.request_id).where(events.kind.in_(("settled", "released")))
    active = select(holds.budget_period_id, holds.amount).where(
        holds.provider_id == provider, holds.request_id.not_in(terminal)
    )
    costs = (
        select(usage_transactions, holds.created_at.label("admission"))
        .outerjoin(request_reservations, holds.request_id == usage.request_id)
        .where(usage.provider_id == provider, usage.currency == "USD")
    )
    if not openai:
        active = active.where(holds.budget_period_id == key)
        costs = costs.where(usage.budget_period_id == key)
    adjustments = await session.scalars(
        select(budget_adjustments.c.amount_delta).where(
            budget_adjustments.c.budget_period_id == key
        )
    )
    with localcontext(prec=2048):
        adjusted = sum((Decimal(v) for v in adjustments), Decimal(0))
        reserved = all_holds = estimated = virtual = Decimal(0)
        independent = period_independent = Decimal(0)
        for period_id, amount in await session.execute(active):
            all_holds += amount
            if period_id == key:
                reserved += amount
        measured: defaultdict[date, Decimal] = defaultdict(Decimal)
        estimates: defaultdict[date, Decimal] = defaultdict(Decimal)
        period_estimates: defaultdict[date, Decimal] = defaultdict(Decimal)
        for row in await session.execute(costs):
            if row.request_id is None:
                if not openai or row.measured_cost is None:
                    continue
                scope = json.loads(row.scope)
                if (scope["source"], scope["organization"], scope["project"]) != (
                    "reporting:openai",
                    config.organization,
                    config.project,
                ):
                    continue
                bucket = datetime.fromisoformat(row.window_start).astimezone(UTC)
                if bucket != datetime.combine(bucket.date(), datetime.min.time(), UTC) or (
                    datetime.fromisoformat(row.window_end) != bucket + timedelta(days=1)
                ):
                    raise BudgetError("unexpected_cost_window")
                measured[bucket.date()] += row.measured_cost
            else:
                estimate = row.estimated_cost or Decimal(0)
                if row.budget_period_id == key:
                    estimated += estimate
                    virtual += row.virtual_charge or Decimal(0)
                if openai:
                    first = datetime.fromisoformat(row.admission).astimezone(UTC).date()
                    last = datetime.fromisoformat(row.occurred_at).astimezone(UTC).date()
                    if first == last:
                        estimates[first] += estimate
                        if row.budget_period_id == key:
                            period_estimates[first] += estimate
                    else:
                        independent += estimate
                        if row.budget_period_id == key:
                            period_independent += estimate
        exposure = measured_total = None
        spent = virtual
        if openai:
            exposure = (
                all_holds
                + independent
                + sum(
                    max(measured.get(day, Decimal(0)), estimates.get(day, Decimal(0)))
                    for day in estimates.keys() | measured.keys()
                )
            )
            period_reports = {
                day: amount
                for day, amount in measured.items()
                if start.date() <= day <= (end - timedelta(microseconds=1)).date()
            }
            measured_total = sum(period_reports.values(), Decimal(0)) if period_reports else None
            spent = period_independent + sum(
                max(period_reports.get(day, Decimal(0)), period_estimates[day])
                for day in period_reports.keys() | period_estimates.keys()
            )
        return BudgetBalance(
            provider=provider,
            period_id=key,
            period_start=start,
            period_end=end,
            opening_budget=opening,
            adjustments=adjusted,
            spent=spent,
            reserved=reserved,
            available=opening + adjusted - spent - reserved,
            estimated_total=estimated,
            virtual_total=None if openai else virtual,
            measured_total=measured_total,
            measured_basis="unattributed_overlapping_utc_buckets"
            if measured_total is not None
            else None,
            safety_exposure=exposure,
            safety_limit=config.safety_limit if openai else None,
            safety_limit_confirmed=config.safety_limit_confirmed if openai else None,
            enforcement_mode="enforced" if settings.enforce_budgets else "shadow",
        )


class Recording:
    """A session proxy that keeps the statements a reader issues."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self.statements: list[Any] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    async def _run(self, method: str, statement: Any, *args: Any, **kwargs: Any) -> Any:
        self.statements.append(statement)
        return await getattr(self._session, method)(statement, *args, **kwargs)

    async def execute(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return await self._run("execute", statement, *args, **kwargs)

    async def scalars(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return await self._run("scalars", statement, *args, **kwargs)

    async def stream(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return await self._run("stream", statement, *args, **kwargs)


async def current_period(database: Database, settings: Settings, at: datetime) -> BudgetPeriod:
    async with database.session() as session:
        found = await find_period(session, "p", *month(at, settings.accounting_timezone))
    if found is None:
        async with database.write() as session:
            found = await period(session, settings, "p", at)
    assert found is not None
    return found


async def read(
    database: Database, settings: Settings, at: datetime, *, maintain: bool
) -> BudgetBalance:
    """The projection, run the way a writable or a read-only caller runs it."""
    current = await current_period(database, settings, at)
    if maintain:
        async with database.write() as session:
            return await projection(session, settings, "p", current, maintain=True)
    async with database.session() as session:
        return await projection(session, settings, "p", current)


async def previous_answer(database: Database, settings: Settings, at: datetime) -> dict[str, Any]:
    """The previous projection's answer, field by field as JSON."""
    async with database.session() as session:
        current = await find_period(session, "p", *month(at, settings.accounting_timezone))
        assert current is not None
        return (await reference(session, settings, "p", current)).model_dump(mode="json")


async def agree(database: Database, settings: Settings, at: datetime) -> BudgetBalance:
    """Both callers, each compared with the previous projection."""
    expected = await previous_answer(database, settings, at)
    for maintain in (False, True):
        actual = (await read(database, settings, at, maintain=maintain)).model_dump(mode="json")
        assert actual == expected, maintain
    return BudgetBalance.model_validate(expected)


async def planned(database: Database, statement: Any) -> list[str]:
    """The steps SQLite will take for `statement`, with its parameters bound."""
    explained = statement.compile(
        dialect=sqlite.dialect(), compile_kwargs={"render_postcompile": True}
    )
    async with database.session() as session:
        result = await (await session.connection()).exec_driver_sql(
            "EXPLAIN QUERY PLAN " + str(explained), tuple(explained.params.values())
        )
    return [str(row[-1]) for row in result.all()]


async def stored_rows(database: Database) -> int:
    async with database.session() as session:
        return int(
            await session.scalar(
                select(func.count()).where(usage_daily_totals.c.provider_id == "p")
            )
            or 0
        )


def scoped_report(amount: Decimal, day: datetime, project: str = "project", **extra: Any) -> Any:
    scope = {
        "line_item": "x",
        "organization": "org",
        "project": project,
        "source": "reporting:openai",
    }
    return usage_transactions.insert().values(
        id=uuid4().hex,
        reconciliation_id=uuid4().hex,
        provider_id="p",
        currency="USD",
        measured_cost=amount,
        scope=json.dumps(scope),
        window_start=day.replace(hour=0).isoformat(),
        window_end=(day.replace(hour=0) + timedelta(days=1)).isoformat(),
        occurred_at=day.isoformat(),
        **extra,
    )


@pytest.mark.anyio
async def test_totals_match_the_previous_projection_through_every_ledger_path(
    migrated_path: Path,
) -> None:
    settings = configuration(ProviderKind.OPENAI)
    days = [NOW - timedelta(days=4 - index) for index in range(4)]
    async with Database(migrated_path) as db:
        ledger = await prepared(db, settings)
        store = ReportingStore(db, Spool(migrated_path.parent / "reports", db, Redactor()))
        async with db.write() as session:
            for key, tokens, at in (("same-day-a", 3, days[0]), ("same-day-b", 4, days[1])):
                await admit(session, ledger, key, tokens, at)
                await ledger.settle(
                    session,
                    key,
                    TokenUsage(input_tokens=1, output_tokens=tokens),
                    at + timedelta(seconds=3),
                )
            # Admitted late one day and settled early the next: no day's coverage.
            await admit(session, ledger, "spanning", 2, days[1].replace(hour=23))
            await ledger.settle(
                session,
                "spanning",
                TokenUsage(input_tokens=1, output_tokens=2),
                days[2].replace(hour=1),
            )
            # Unknown usage keeps the hold; a known pre-dispatch failure releases it.
            await admit(session, ledger, "held", 5, days[2])
            assert not await ledger.settle(session, "held", TokenUsage(), days[2])
            await admit(session, ledger, "released", 6, days[3])
            await ledger.release(session, "released", days[3], "synthetic void")
            # An operator's estimate for an uncertain outcome is charged when resolved.
            await admit(session, ledger, "resolved", 4, days[3])
            assert not await ledger.settle(session, "resolved", TokenUsage(), days[3])
            await ledger.resolve(session, "resolved", Decimal("2.5"), NOW, "case#1", "operator")
            # A later budget period.
            await admit(session, ledger, "december", 7, DECEMBER)
            await ledger.settle(
                session,
                "december",
                TokenUsage(input_tokens=1, output_tokens=7),
                DECEMBER + timedelta(seconds=3),
            )
        for at, amount, project in (
            (days[0], 7, "project"),
            (days[1], 8, "project"),
            (NOW, 90, "different-project"),  # another account scope is not this exposure
            (DECEMBER, 5, "project"),
            (days[1], 9, "project"),  # a revision of an earlier day
        ):
            await report(store, at, amount, project)

        # Reports appended after the last admission: a read-only caller folds them in memory.
        november = await agree(db, settings, NOW)
        # A reservation is one input token plus the output bound, so the held one is 6.
        assert (november.measured_total, november.reserved) == (Decimal(16), Decimal(6))
        assert november.safety_exposure == Decimal("35.5")
        december = await agree(db, settings, DECEMBER)
        assert (december.measured_total, december.estimated_total) == (Decimal(5), Decimal(8))

        # Nothing folded yet, as right after the upgrade: the same answer, all in memory.
        async with db.write() as session:
            await session.execute(usage_fold_state.delete())
            await session.execute(usage_daily_totals.delete())
        assert await stored_rows(db) == 0
        expected = await previous_answer(db, settings, NOW)
        in_memory = await read(db, settings, NOW, maintain=False)
        assert in_memory.model_dump(mode="json") == expected
        assert await stored_rows(db) == 0  # a read-only caller stored nothing

        # Folded and stored, then read back from the stored rows.
        async with db.write() as session:
            await fold_usage(session, "p")
        assert await stored_rows(db) > 0
        await agree(db, settings, NOW)
        await agree(db, settings, DECEMBER)

        # Open holds are the set the previous query found, lifetime and per period.
        holds, events = request_reservations.c, reservation_events.c
        terminal = select(events.request_id).where(events.kind.in_(("settled", "released")))
        async with db.session() as session:
            previous = {
                (period_id, amount)
                for period_id, amount in await session.execute(
                    select(holds.budget_period_id, holds.amount).where(
                        holds.provider_id == "p", holds.request_id.not_in(terminal)
                    )
                )
            }
            assert set(await active_holds(session, "p", None)) == previous
            november_id = november.period_id
            assert november_id is not None
            assert set(await active_holds(session, "p", november_id)) == {
                (period_id, amount) for period_id, amount in previous if period_id == november_id
            }


@pytest.mark.anyio
async def test_a_projection_with_current_totals_replays_nothing(migrated_path: Path) -> None:
    # Shadow mode: the point is a long history of settled requests, not the budget.
    settings = configuration(ProviderKind.OPENAI, shadow=True, cap=1_000_000)
    async with Database(migrated_path) as db:
        ledger = await prepared(db, settings)
        async with db.write() as session:
            # A history of settled requests behind one hold that is still open.
            for index in range(300):
                key = f"charge-{index:03d}"
                await admit(session, ledger, key, 1, NOW)
                await ledger.settle(session, key, TokenUsage(input_tokens=1, output_tokens=1), NOW)
            await admit(session, ledger, "open", 3, NOW)
        async with db.write() as session:
            await fold_usage(session, "p")
        # Planner statistics may or may not be present; neither may reach into history.
        for statistics in ("absent", "present"):
            if statistics == "present":
                async with db.write() as session:
                    await session.execute(text("ANALYZE"))
            current = await current_period(db, settings, NOW)
            async with db.write() as session:
                recording = Recording(session)
                await projection(
                    cast(AsyncSession, recording), settings, "p", current, maintain=True
                )
            assert recording.statements
            for statement in recording.statements:
                rendered = str(statement)
                # Holds are read from the reservation itself; nothing per request is touched.
                assert "usage_transactions" not in rendered, (statistics, rendered)
                assert "reservation_events" not in rendered, (statistics, rendered)
                plan = await planned(db, statement)
                # Nothing that grows with traffic or with time may be scanned, except
                # through the index that holds only the open holds.
                scanned = [
                    step
                    for step in plan
                    if re.search(r"(?:^|\s)SCAN\s", step)
                    and any(table in step for table in (*HISTORY, *DERIVED))
                    and "ix_reservation_latest_events_open" not in step
                ]
                assert not scanned, (rendered, plan)
        # One appended row is caught up through a range over the sequence, not a replay.
        async with db.write() as session:
            await session.execute(scoped_report(Decimal("4"), NOW))
        async with db.session() as session:
            recording = Recording(session)
            balance = await projection(cast(AsyncSession, recording), settings, "p", current)
            assert balance.measured_total == Decimal(4)
        pending = [s for s in recording.statements if "usage_transactions" in str(s)]
        assert len(pending) == 1
        plan = await planned(db, pending[0])
        assert any("SEARCH usage_sequence" in step for step in plan), plan
        assert not any("usage_transactions" in step and "SCAN" in step for step in plan), plan


@pytest.mark.anyio
async def test_startup_folds_each_provider_so_no_admission_pays_for_history(
    migrated_path: Path,
) -> None:
    settings = configuration(ProviderKind.OPENAI)
    async with gateway_for(migrated_path, settings, lambda request: answer()) as (
        gateway,
        _,
        db,
        _,
    ):
        current = await current_period(db, settings, NOW)

        # Forty days of reports written without any fold, as rows that predate the revision.
        async with db.write() as session:
            for index in range(40):
                await session.execute(
                    scoped_report(Decimal(index) / 100, NOW - timedelta(days=39 - index))
                )
        assert await stored_rows(db) == 0
        await gateway.initialize()
        async with db.session() as session:
            folded = await session.scalar(
                select(usage_fold_state.c.folded_through).where(
                    usage_fold_state.c.provider_id == "p"
                )
            )
            top = await session.scalar(
                select(func.max(usage_sequence.c.sequence)).where(
                    usage_sequence.c.provider_id == "p"
                )
            )
            assert folded == top == 40
            recording = Recording(session)
            balance = await projection(cast(AsyncSession, recording), settings, "p", current)
            assert not any("usage_transactions" in str(s) for s in recording.statements)
            assert balance == await reference(session, settings, "p", current)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("project", "hours", "measured"),
    [
        ("project", 24, Decimal(9)),
        ("another", 12, None),  # outside the configured scope: not this exposure
    ],
)
async def test_a_window_that_is_not_one_whole_day_fails_closed_in_scope_only(
    migrated_path: Path, project: str, hours: int, measured: Decimal | None
) -> None:
    settings = configuration(ProviderKind.OPENAI)
    start = NOW.replace(hour=0)
    async with Database(migrated_path) as db:
        await prepared(db, settings)
        await current_period(db, settings, NOW)
        statement = scoped_report(Decimal("9"), NOW, project)
        statement = statement.values(window_end=(start + timedelta(hours=hours)).isoformat())
        async with db.write() as session:
            await session.execute(statement)
        async with db.write() as session:
            await fold_usage(session, "p")
        for maintain in (False, True):
            if project == "project" and hours != 24:
                with pytest.raises(BudgetError, match="unexpected_cost_window"):
                    await read(db, settings, NOW, maintain=maintain)
            else:
                balance = await read(db, settings, NOW, maintain=maintain)
                assert balance.measured_total == measured


@pytest.mark.anyio
async def test_evidence_that_cannot_be_placed_is_never_dropped_from_exposure(
    migrated_path: Path,
) -> None:
    settings = configuration(ProviderKind.OPENAI)
    day = NOW - timedelta(days=1)
    async with Database(migrated_path) as db:
        await prepared(db, settings)
        current = await current_period(db, settings, NOW)

        # A day whose revisions cancel out is still a day that was reported.
        async with db.write() as session:
            await session.execute(scoped_report(Decimal("4"), day))
            await session.execute(scoped_report(Decimal("-4"), day))
        balance = await agree(db, settings, NOW)
        assert balance.measured_total == 0 and balance.measured_total is not None

        # A scope that cannot be read counts, because a measured cost cannot be placed.
        # (The previous projection could not read such a row at all.)
        unreadable = scoped_report(Decimal("5"), day).values(scope="not json")
        async with db.write() as session:
            await session.execute(unreadable)
        for maintain in (False, True):
            balance = await read(db, settings, NOW, maintain=maintain)
            assert balance.measured_total == Decimal(5)

        # Another currency is not accounted in dollars.
        async with db.write() as session:
            await session.execute(scoped_report(Decimal("100"), day).values(currency="EUR"))
        for maintain in (False, True):
            balance = await read(db, settings, NOW, maintain=maintain)
            assert balance.measured_total == Decimal(5)

        # A charge with no reservation has no admission to date it by: it claims no day.
        async with db.write() as session:
            await session.execute(
                requests.insert().values(
                    id="orphan",
                    idempotency_scope="test",
                    idempotency_key="orphan",
                    input_fingerprint="f" * 64,
                    provider_id="p",
                    model_id="alias",
                    created_at=NOW.isoformat(),
                )
            )
            await session.execute(
                usage_transactions.insert().values(
                    id="orphan-charge",
                    reconciliation_id="orphan-charge",
                    request_id="orphan",
                    provider_id="p",
                    model_id="alias",
                    budget_period_id=current.id,
                    currency="USD",
                    estimated_cost=Decimal("3"),
                    occurred_at=NOW.isoformat(),
                )
            )
        for maintain in (False, True):
            balance = await read(db, settings, NOW, maintain=maintain)
            # 5 measured on the day (4 less 4, plus the unplaced 5) and 3 with no day.
            assert balance.safety_exposure == Decimal(8)
            assert (balance.spent, balance.reserved) == (Decimal(8), Decimal(0))
