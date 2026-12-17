"""Exact usage totals, folded from the append-only ledger in insertion order."""

import json
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, localcontext
from typing import Any, Final, NamedTuple

from sqlalchemy import Connection, func, select
from sqlalchemy.dialects.sqlite import insert as upsert
from sqlalchemy.ext.asyncio import AsyncSession

from emergence.storage.counters import usage_token_totals
from emergence.storage.models import request_reservations, usage_transactions
from emergence.storage.usage_totals import usage_daily_totals, usage_fold_state, usage_sequence

from .pricing import BudgetError

_REQUEST: Final = "request"
_REPORT: Final = "report"
# A report row whose scope cannot be read is kept under this source, which matches
# every configured scope: a measured cost that cannot be placed is never dropped.
_UNPLACED: Final = "\x00"
_TOKEN_COLUMNS: Final = ("input_tokens", "cached_input_tokens", "output_tokens")
_DIMENSIONS: Final = ("input", "cached_input", "output")


class _Amounts(NamedTuple):
    estimated: Decimal
    virtual: Decimal
    measured: Decimal
    irregular: int


_ZERO: Final = _Amounts(Decimal(0), Decimal(0), Decimal(0), 0)

# kind, budget period, scope source, organization, project, UTC day
_Key = tuple[str, str, str, str, str, str]
# model (None for a report row), whether the row belongs to a request
_TokenKey = tuple[str | None, bool]
# Sums per dimension; None where no count has ever been stored for the group.
_TokenSums = list[int | None]


@dataclass(frozen=True, slots=True)
class UsageTotals:
    """What the balance projection needs from one provider's usage."""

    estimated: Decimal  # of the current budget period
    virtual: Decimal  # of the current budget period
    independent: Decimal  # charges that claim no day's coverage, every period
    period_independent: Decimal  # the same, current budget period only
    measured: dict[date, Decimal]
    estimates: dict[date, Decimal]
    period_estimates: dict[date, Decimal]


def _utc_day(value: str) -> str:
    return datetime.fromisoformat(value).astimezone(UTC).date().isoformat()


def _whole_day(window_start: str | None, window_end: str | None) -> str:
    """The UTC day of a window that is exactly one whole day; '' for any other window."""
    if window_start is None or window_end is None:
        return ""
    try:
        start = datetime.fromisoformat(window_start).astimezone(UTC)
        midnight = datetime.combine(start.date(), datetime.min.time(), UTC)
        whole = start == midnight and datetime.fromisoformat(window_end) == start + timedelta(
            days=1
        )
    except ValueError:
        return ""
    return start.date().isoformat() if whole else ""


def _scope(value: str | None) -> tuple[str, str, str]:
    if value is None:
        return _UNPLACED, "", ""
    try:
        scope = json.loads(value)
        return scope["source"], scope["organization"], scope["project"]
    except (AttributeError, KeyError, TypeError, ValueError):
        return _UNPLACED, "", ""


class _Fold:
    """Daily totals and token sums as exact values, grouped by kind, period, scope and day."""

    def __init__(self) -> None:
        self.rows: dict[_Key, _Amounts] = {}
        self.tokens: dict[_TokenKey, _TokenSums] = {}

    def add(self, key: _Key, amounts: _Amounts) -> None:
        current = self.rows.get(key, _ZERO)
        self.rows[key] = _Amounts(
            current.estimated + amounts.estimated,
            current.virtual + amounts.virtual,
            current.measured + amounts.measured,
            current.irregular + amounts.irregular,
        )

    def add_tokens(self, key: _TokenKey, sums: _TokenSums) -> None:
        current = self.tokens.setdefault(key, [None, None, None])
        for index, value in enumerate(sums):
            if value is not None:
                current[index] = (current[index] or 0) + value

    def consume(self, row: Any) -> None:
        """Fold one usage row."""
        # Observed tokens are counted whatever currency the row is accounted in.
        counts = [getattr(row, name) for name in _TOKEN_COLUMNS]
        if any(count is not None for count in counts):
            self.add_tokens((row.model_id, row.request_id is not None), counts)
        if row.currency != "USD":
            return
        if row.request_id is None:
            if row.measured_cost is None:
                return
            day = _whole_day(row.window_start, row.window_end)
            self.add(
                (_REPORT, "", *_scope(row.scope), day),
                _Amounts(Decimal(0), Decimal(0), row.measured_cost, not day),
            )
            return
        last = _utc_day(row.occurred_at)
        # The billable instant is unknown when admission and settlement fall on
        # different days, or when admission itself is unknown: claim no day's coverage.
        known = row.admission is not None and _utc_day(row.admission) == last
        self.add(
            (_REQUEST, row.budget_period_id or "", "", "", "", last if known else ""),
            _Amounts(
                row.estimated_cost or Decimal(0),
                row.virtual_charge or Decimal(0),
                Decimal(0),
                0,
            ),
        )


# Every usage row with the admission time of its request, in insertion order.
_PENDING = (
    select(
        usage_sequence.c.sequence,
        usage_transactions,
        request_reservations.c.created_at.label("admission"),
    )
    .join(usage_sequence, usage_sequence.c.usage_id == usage_transactions.c.id)
    .outerjoin(
        request_reservations,
        request_reservations.c.request_id == usage_transactions.c.request_id,
    )
)


async def _stored(session: AsyncSession, provider: str, *, tokens_only: bool = False) -> _Fold:
    fold = _Fold()
    if not tokens_only:
        totals = usage_daily_totals.c
        rows = await session.execute(
            select(
                totals.kind,
                totals.budget_period_id,
                totals.scope_source,
                totals.organization,
                totals.project,
                totals.day,
                totals.estimated_cost,
                totals.virtual_charge,
                totals.measured_cost,
                totals.irregular,
            ).where(totals.provider_id == provider)
        )
        for row in rows:
            key = (
                row.kind,
                row.budget_period_id,
                row.scope_source,
                row.organization,
                row.project,
                row.day,
            )
            fold.rows[key] = _Amounts(
                row.estimated_cost, row.virtual_charge, row.measured_cost, row.irregular
            )
    tokens = usage_token_totals.c
    rows = await session.execute(
        select(
            tokens.model_id,
            tokens.request_usage,
            tokens.input_tokens,
            tokens.cached_input_tokens,
            tokens.output_tokens,
        ).where(tokens.provider_id == provider)
    )
    for row in rows:
        fold.tokens[(row.model_id or None, bool(row.request_usage))] = [
            int(value) if value is not None else None
            for value in (row.input_tokens, row.cached_input_tokens, row.output_tokens)
        ]
    return fold


async def _mark(session: AsyncSession, provider: str) -> tuple[int, int]:
    """The last sequence folded for `provider`, and the last sequence it has."""
    folded = await session.scalar(
        select(usage_fold_state.c.folded_through).where(usage_fold_state.c.provider_id == provider)
    )
    top = await session.scalar(
        select(func.max(usage_sequence.c.sequence)).where(usage_sequence.c.provider_id == provider)
    )
    return folded or 0, top or 0


async def _pending(session: AsyncSession, provider: str, through: int) -> _Fold:
    """Fold the rows appended after `through`, oldest first."""
    fold = _Fold()
    stream = await session.stream(
        _PENDING.where(
            usage_sequence.c.provider_id == provider,
            usage_sequence.c.sequence > through,
        )
        .order_by(usage_sequence.c.sequence)
        .execution_options(yield_per=512)
    )
    async for row in stream:
        fold.consume(row)
    return fold


def _writes(provider: str, stored: _Fold, pending: _Fold, top: int) -> list[Any]:
    """Statements that add what was just folded to the stored totals, then advance the mark."""
    statements: list[Any] = []
    totals = usage_daily_totals
    identity = [
        totals.c.provider_id,
        totals.c.budget_period_id,
        totals.c.scope_source,
        totals.c.organization,
        totals.c.project,
        totals.c.day,
        totals.c.kind,
    ]
    for key, amounts in pending.rows.items():
        kind, period_id, source, organization, project, day = key
        current = stored.rows.get(key, _ZERO)
        merged = _Amounts(
            current.estimated + amounts.estimated,
            current.virtual + amounts.virtual,
            current.measured + amounts.measured,
            current.irregular + amounts.irregular,
        )
        statements.append(
            upsert(totals)
            .values(
                provider_id=provider,
                budget_period_id=period_id,
                scope_source=source,
                organization=organization,
                project=project,
                day=day,
                kind=kind,
                estimated_cost=merged.estimated,
                virtual_charge=merged.virtual,
                measured_cost=merged.measured,
                irregular=merged.irregular,
            )
            .on_conflict_do_update(
                index_elements=identity,
                set_={
                    "estimated_cost": merged.estimated,
                    "virtual_charge": merged.virtual,
                    "measured_cost": merged.measured,
                    "irregular": merged.irregular,
                },
            )
        )
        stored.rows[key] = merged
    tokens = usage_token_totals
    for (model, request_usage), sums in pending.tokens.items():
        current = stored.tokens.get((model, request_usage), [None, None, None])
        merged_tokens = [
            None
            if current[index] is None and sums[index] is None
            else (current[index] or 0) + (sums[index] or 0)
            for index in range(3)
        ]
        statements.append(
            upsert(tokens)
            .values(
                provider_id=provider,
                model_id=model or "",
                request_usage=int(request_usage),
                **{
                    name: None if value is None else str(value)
                    for name, value in zip(_TOKEN_COLUMNS, merged_tokens, strict=True)
                },
            )
            .on_conflict_do_update(
                index_elements=[tokens.c.provider_id, tokens.c.model_id, tokens.c.request_usage],
                set_={
                    name: None if value is None else str(value)
                    for name, value in zip(_TOKEN_COLUMNS, merged_tokens, strict=True)
                },
            )
        )
        stored.tokens[(model, request_usage)] = merged_tokens
    statements.append(
        upsert(usage_fold_state)
        .values(provider_id=provider, folded_through=top)
        .on_conflict_do_update(
            index_elements=[usage_fold_state.c.provider_id],
            set_={"folded_through": top},
        )
    )
    return statements


async def _store(
    session: AsyncSession, provider: str, stored: _Fold, pending: _Fold, top: int
) -> None:
    for statement in _writes(provider, stored, pending, top):
        await session.execute(statement)


def _project(
    rows: dict[_Key, _Amounts], period: str, openai: bool, scope: tuple[str, str, str]
) -> UsageTotals:
    """Read the balance projection's inputs out of the totals."""
    estimated = virtual = independent = period_independent = Decimal(0)
    measured: defaultdict[date, Decimal] = defaultdict(Decimal)
    estimates: defaultdict[date, Decimal] = defaultdict(Decimal)
    period_estimates: defaultdict[date, Decimal] = defaultdict(Decimal)
    for (kind, budget_period, source, organization, project, day), amounts in rows.items():
        if kind == _REQUEST:
            if budget_period == period:
                estimated += amounts.estimated
                virtual += amounts.virtual
                if day:
                    period_estimates[date.fromisoformat(day)] += amounts.estimated
                else:
                    period_independent += amounts.estimated
            if openai:
                if day:
                    estimates[date.fromisoformat(day)] += amounts.estimated
                else:
                    independent += amounts.estimated
        elif openai and (source == _UNPLACED or (source, organization, project) == scope):
            # All line items and their signed revisions belong to one whole scoped day.
            if amounts.irregular:
                raise BudgetError("unexpected_cost_window")
            measured[date.fromisoformat(day)] += amounts.measured
    return UsageTotals(
        estimated, virtual, independent, period_independent, measured, estimates, period_estimates
    )


async def fold_usage(session: AsyncSession, provider: str) -> None:
    """Bring a provider's stored totals up to date with its ledger."""
    with localcontext(prec=2048):
        through, top = await _mark(session, provider)
        if through < top:
            await _store(
                session,
                provider,
                await _stored(session, provider),
                await _pending(session, provider, through),
                top,
            )


def fold_usage_all(connection: Connection) -> None:
    """Fold every provider's whole history into empty totals.

    The synchronous form, for the operator-run upgrade. The caller empties the totals
    first; each provider is then folded from its first row, and registered as it goes.
    """
    with localcontext(prec=2048):
        provider: str | None = None
        pending = _Fold()
        top = 0
        rows = connection.execute(
            _PENDING.order_by(
                usage_sequence.c.provider_id, usage_sequence.c.sequence
            ).execution_options(yield_per=512)
        )
        for row in rows:
            if row.provider_id != provider:
                if provider is not None:
                    for statement in _writes(provider, _Fold(), pending, top):
                        connection.execute(statement)
                provider, pending = row.provider_id, _Fold()
            top = row.sequence
            pending.consume(row)
        if provider is not None:
            for statement in _writes(provider, _Fold(), pending, top):
                connection.execute(statement)


async def usage_totals(
    session: AsyncSession,
    provider: str,
    period: str,
    openai: bool,
    scope: tuple[str, str, str],
    *,
    maintain: bool = False,
) -> UsageTotals:
    """The totals a balance projection reads.

    The cost follows the rows appended since the provider's totals were last brought
    up to date, plus one row per day of history. A writable caller stores what it
    folded; a read-only one folds it in memory and writes nothing.
    """
    with localcontext(prec=2048):
        stored = await _stored(session, provider)
        through, top = await _mark(session, provider)
        if through == top:
            return _project(stored.rows, period, openai, scope)
        pending = await _pending(session, provider, through)
        if maintain:
            await _store(session, provider, stored, pending, top)
        else:
            for key, amounts in pending.rows.items():
                stored.add(key, amounts)
        return _project(stored.rows, period, openai, scope)


async def observed_tokens(
    session: AsyncSession,
) -> dict[tuple[str, str | None, bool, str], int]:
    """Observed token totals per provider, model, source and dimension, as exact integers.

    Every provider that has usage has a fold row, so this lists providers in one small
    read and then folds, in memory, only what was appended since each one's last fold.
    """
    providers = await session.scalars(
        select(usage_fold_state.c.provider_id).order_by(usage_fold_state.c.provider_id)
    )
    totals: dict[tuple[str, str | None, bool, str], int] = {}
    for provider in providers:
        fold = await _stored(session, provider, tokens_only=True)
        through, top = await _mark(session, provider)
        if through < top:
            for key, sums in (await _pending(session, provider, through)).tokens.items():
                fold.add_tokens(key, sums)
        for (model, request_usage), sums in fold.tokens.items():
            for dimension, value in zip(_DIMENSIONS, sums, strict=True):
                if value is not None:
                    totals[(provider, model, request_usage, dimension)] = value
    return totals
