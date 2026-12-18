"""Calendar period projection and conservative, unattributed cost comparison."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
from typing import Literal, NamedTuple
from uuid import uuid4
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from emergence.config import MONTHLY_BUDGET_USD, ProviderKind, SafeModel, Settings
from emergence.storage.models import (
    budget_adjustments,
    budget_period_events,
    budget_periods,
)
from emergence.storage.usage_totals import active_holds

from .pricing import BudgetError, stamp
from .usage_totals import usage_totals


class BudgetBalance(SafeModel):
    provider: str
    enforcement_mode: Literal["enforced", "shadow", "local"]
    period_id: str | None = None
    period_start: datetime | None = None
    period_end: datetime | None = None
    opening_budget: Decimal | None = None
    adjustments: Decimal | None = None
    spent: Decimal | None = None
    reserved: Decimal | None = None
    available: Decimal | None = None
    estimated_total: Decimal | None = None
    virtual_total: Decimal | None = None
    measured_total: Decimal | None = None
    measured_basis: Literal["unattributed_overlapping_utc_buckets"] | None = None
    safety_exposure: Decimal | None = None
    safety_limit: Decimal | None = None
    safety_limit_confirmed: bool | None = None


class AdjustmentReceipt(BudgetBalance):
    adjustment_id: str
    replayed: bool


class BudgetPeriod(NamedTuple):
    id: str
    start: datetime
    end: datetime
    opening: Decimal


def month(at: datetime, zone: str) -> tuple[datetime, datetime]:
    if at.utcoffset() is None:
        raise BudgetError("timezone_required")
    local = at.astimezone(ZoneInfo(zone))
    start = datetime(local.year, local.month, 1, tzinfo=local.tzinfo)
    following = (start + timedelta(days=32)).replace(day=1)
    return start.astimezone(UTC), following.astimezone(UTC)


async def validate_accounting_timezone(session: AsyncSession, settings: Settings) -> None:
    """Do not serve a changed calendar for an established provider ledger."""
    for provider, config in settings.providers.items():
        if not config.enabled or config.kind is ProviderKind.LLAMACPP:
            continue
        stored = await session.scalar(
            select(budget_periods.c.timezone)
            .where(budget_periods.c.provider_id == provider)
            .order_by(budget_periods.c.ends_at.desc())
            .limit(1)
        )
        if stored is not None and stored != settings.accounting_timezone:
            raise BudgetError("accounting_timezone_changed")


async def find_period(
    session: AsyncSession, provider: str, start: datetime, end: datetime
) -> BudgetPeriod | None:
    periods = budget_periods.c
    existing = (
        await session.execute(
            select(budget_periods).where(
                periods.provider_id == provider,
                periods.currency == "USD",
                periods.starts_at < stamp(end),
                periods.ends_at > stamp(start),
            )
        )
    ).all()
    if not existing:
        return None
    row = existing[0]
    if len(existing) != 1 or (row.starts_at, row.ends_at) != (stamp(start), stamp(end)):
        raise BudgetError("budget_period_overlap")
    return BudgetPeriod(row.id, start, end, row.opening_budget)


async def period(
    session: AsyncSession, settings: Settings, provider: str, at: datetime
) -> BudgetPeriod:
    start, end = month(at, settings.accounting_timezone)
    if (existing := await find_period(session, provider, start, end)) is not None:
        return existing
    periods = budget_periods.c
    key = uuid4().hex
    opening = MONTHLY_BUDGET_USD
    await session.execute(
        budget_periods.insert().values(
            id=key,
            provider_id=provider,
            currency="USD",
            starts_at=stamp(start),
            ends_at=stamp(end),
            timezone=settings.accounting_timezone,
            opening_budget=opening,
        )
    )
    await session.execute(
        budget_period_events.insert().values(
            budget_period_id=key,
            kind="opened",
            occurred_at=stamp(at),
        )
    )
    closed = select(budget_period_events.c.budget_period_id).where(
        budget_period_events.c.kind == "closed"
    )
    prior = await session.execute(
        select(periods.id, periods.ends_at).where(
            periods.provider_id == provider,
            periods.ends_at <= stamp(start),
            periods.id.not_in(closed),
        )
    )
    for identity, boundary in prior:
        await session.execute(
            budget_period_events.insert().values(
                budget_period_id=identity,
                kind="closed",
                occurred_at=boundary,
            )
        )
    return BudgetPeriod(key, start, end, opening)


async def projection(
    session: AsyncSession,
    settings: Settings,
    provider: str,
    current: BudgetPeriod,
    *,
    maintain: bool = False,
) -> BudgetBalance:
    """One provider's balance.

    A writable caller passes `maintain` so that the usage totals read here are stored
    as well as computed; a read-only caller folds what is missing in memory.
    """
    config = settings.providers.get(provider)
    if config is None:
        raise BudgetError("unknown_provider")
    key, start, end, opening = current
    openai = config.kind == ProviderKind.OPENAI
    adjustments = await session.scalars(
        select(budget_adjustments.c.amount_delta).where(
            budget_adjustments.c.budget_period_id == key
        )
    )
    with localcontext(prec=2048):
        adjusted = sum((Decimal(v) for v in adjustments), Decimal(0))
        reserved = all_holds = Decimal(0)
        # OpenAI's exposure covers every period; other providers count the current one.
        for period_id, amount in await active_holds(session, provider, None if openai else key):
            all_holds += amount
            if period_id == key:
                reserved += amount
        totals = await usage_totals(
            session,
            provider,
            key,
            openai,
            ("reporting:openai", config.organization or "", config.project or ""),
            maintain=maintain,
        )
        estimated, virtual = totals.estimated, totals.virtual
        independent, period_independent = totals.independent, totals.period_independent
        measured, estimates, period_estimates = (
            totals.measured,
            totals.estimates,
            totals.period_estimates,
        )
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
            # Keep absent days unknown. max() above must not create evidence of a report.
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
