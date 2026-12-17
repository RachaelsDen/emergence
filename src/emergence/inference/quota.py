"""Known-capacity and freshness admission under the caller's SQLite writer."""

from collections.abc import Sequence
from datetime import datetime, timedelta
from decimal import Decimal, localcontext
from typing import Any, Final

from sqlalchemy import Row, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from emergence.config import QuotaPolicy, Settings
from emergence.inference.errors import GatewayError
from emergence.inference.schemas import InferenceRequest
from emergence.resources.pricing import stamp
from emergence.storage.capacity import live_claims
from emergence.storage.gateway_state import request_capacity
from emergence.storage.models import (
    quota_observations,
    request_events,
    request_reservations,
    requests,
    usage_transactions,
)

# Units whose need is counted against commitments made since the observation.
_COUNTED_UNITS: Final = frozenset(
    {"requests", "request", "calls", "call", "tokens", "token", "USD"}
)


def _expired(row: Row[Any], now: datetime) -> bool:
    return (
        row.resets_at is not None
        and row.unit != "USD"
        and datetime.fromisoformat(row.resets_at) <= now
    )


async def _commitments(
    session: AsyncSession, provider: str, since: datetime, active: set[str]
) -> Sequence[Row[Any]]:
    """Commitments that can count against an observation taken at `since` or later.

    History is narrowed in SQL to requests admitted or settled since then, plus the
    active claims, so admission never reads a provider's whole past. The margin keeps
    timestamps stored without microseconds inside the window; the exact comparison
    is made by the caller.
    """
    bound = stamp(since - timedelta(seconds=1))
    narrowed = [
        select(request_capacity.c.request_id.label("request_id")).where(
            request_capacity.c.created_at >= bound
        ),
        select(usage_transactions.c.request_id.label("request_id")).where(
            usage_transactions.c.occurred_at >= bound,
            usage_transactions.c.request_id.is_not(None),
        ),
    ]
    if active:
        narrowed.append(
            select(request_capacity.c.request_id.label("request_id")).where(
                request_capacity.c.request_id.in_(sorted(active))
            )
        )
    dispatched = (
        select(request_events.c.id)
        .where(
            request_events.c.request_id == request_capacity.c.request_id,
            request_events.c.kind == "dispatched",
        )
        .exists()
    )
    # The provider is filtered after the window, so the planner narrows by time first.
    return (
        await session.execute(
            select(
                request_capacity,
                func.coalesce(
                    usage_transactions.c.estimated_cost, request_reservations.c.amount
                ).label("committed_usd"),
                usage_transactions.c.occurred_at.label("settled_at"),
                dispatched.label("was_dispatched"),
            )
            .join(requests, requests.c.id == request_capacity.c.request_id)
            .outerjoin(
                request_reservations,
                request_reservations.c.request_id == request_capacity.c.request_id,
            )
            .outerjoin(
                usage_transactions,
                usage_transactions.c.reconciliation_id
                == "request:" + request_capacity.c.request_id,
            )
            .where(
                requests.c.provider_id == provider,
                request_capacity.c.request_id.in_(narrowed[0].union_all(*narrowed[1:])),
            )
        )
    ).all()


async def check_quota(
    settings: Settings,
    session: AsyncSession,
    invocation: InferenceRequest,
    now: datetime,
    amount: Decimal | None,
    *,
    exclude: str | None = None,
) -> None:
    config = settings.providers[invocation.provider]
    model = config.models[invocation.model]
    ordered = select(
        quota_observations,
        func.row_number()
        .over(
            partition_by=quota_observations.c.resource,
            order_by=(
                quota_observations.c.observed_at.desc(),
                quota_observations.c.id.desc(),
            ),
        )
        .label("rank"),
    ).where(quota_observations.c.provider_id == invocation.provider)
    latest = ordered.subquery()
    latest_rows = {
        row.resource: row for row in await session.execute(select(latest).where(latest.c.rank == 1))
    }
    ranked = ordered.where(
        quota_observations.c.status.in_(("verified", "observed")),
        quota_observations.c.remaining.is_not(None),
    ).subquery()
    rows = {
        row.resource: row for row in await session.execute(select(ranked).where(ranked.c.rank == 1))
    }
    for resource, row in latest_rows.items():
        if row.remaining is not None or row.quota_limit is not None or row.status == "unavailable":
            rows.setdefault(resource, row)
    # Only observations whose need is counted against commitments make history worth
    # reading; an availability check, or nothing applicable, loads none of it.
    counted = [
        row
        for row in rows.values()
        if row.unit in _COUNTED_UNITS
        and not (_expired(row, now) and config.quota_policy is QuotaPolicy.LOCAL_LIMITS_ONLY)
    ]
    commitments: Sequence[Row[Any]] = []
    active: set[str] = set()
    if counted:
        active = {claim.request_id for claim in await live_claims(session)}
        since = min(datetime.fromisoformat(row.observed_at) for row in counted)
        commitments = await _commitments(session, invocation.provider, since, active)
    has_capacity = False
    for row in rows.values():
        expired = _expired(row, now)
        if expired and config.quota_policy is QuotaPolicy.LOCAL_LIMITS_ONLY:
            continue
        remaining = (
            row.remaining if not expired and row.status in ("verified", "observed") else None
        )
        if remaining is not None and remaining <= 0:
            raise GatewayError("provider_capacity_exhausted", 429)
        fresh = (
            remaining is not None
            and latest_rows[row.resource].id == row.id
            and row.fresh_until is not None
            and datetime.fromisoformat(row.observed_at)
            <= now
            < datetime.fromisoformat(row.fresh_until)
        )
        observed = datetime.fromisoformat(row.observed_at)
        relevant = [
            item
            for item in commitments
            if item.request_id != exclude
            and (
                (item.was_dispatched and datetime.fromisoformat(item.created_at) >= observed)
                or item.request_id in active
                or (
                    item.settled_at is not None
                    and datetime.fromisoformat(item.settled_at) >= observed
                )
            )
        ]
        need: Decimal | None = None
        match row.unit:
            case "requests" | "request" | "calls" | "call":
                need = Decimal(len(relevant) + 1)
            case "tokens" | "token":
                need = Decimal(
                    model.max_input_tokens
                    + invocation.max_output_tokens
                    + sum(item.input_tokens_bound + item.output_tokens_bound for item in relevant)
                )
            case "USD":
                if amount is not None:
                    with localcontext(prec=2048):
                        need = amount + sum(
                            (
                                item.committed_usd
                                for item in relevant
                                if item.committed_usd is not None
                            ),
                            Decimal(0),
                        )
            case "availability":
                need = Decimal(1)
            case _:
                continue
        if need is not None:
            if remaining is not None and need > remaining:
                raise GatewayError("provider_capacity_insufficient", 429)
            if config.quota_policy is QuotaPolicy.REQUIRE_FRESH and not fresh:
                raise GatewayError("provider_capacity_unknown")
            has_capacity = True
    if config.quota_policy is QuotaPolicy.REQUIRE_FRESH and not has_capacity:
        raise GatewayError("provider_capacity_unknown")
