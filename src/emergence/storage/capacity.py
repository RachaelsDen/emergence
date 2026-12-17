"""Reconstruct storage claims from immutable allocations and request events."""

from dataclasses import dataclass

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from .gateway_state import request_capacity
from .latest_events import LIVE_KINDS_SQL, request_latest_events
from .models import archive_references, requests


@dataclass(frozen=True, slots=True)
class CapacityClaim:
    request_id: str
    provider: str
    state: str
    remaining_bytes: int
    input_record_id: str
    output_record_id: str
    input_tokens_bound: int
    output_tokens_bound: int
    created_at: str


async def live_claims(session: AsyncSession) -> tuple[CapacityClaim, ...]:
    """Return every request whose latest event still holds capacity or funds.

    The latest event is read from the table a trigger keeps current, so the cost
    follows the number of live claims, not the length of the event history. A claim
    stays live however old it is: an ambiguous outcome waits for the operator, and an
    interrupted admission waits for its replay or the next restart.
    """
    # The kinds are inlined rather than bound so that SQLite can prove the read stays
    # inside the partial index; see LIVE_KINDS_SQL.
    rows = (
        await session.execute(
            select(request_capacity, requests.c.provider_id, request_latest_events.c.kind)
            .join(requests, requests.c.id == request_capacity.c.request_id)
            .join(
                request_latest_events,
                request_latest_events.c.request_id == request_capacity.c.request_id,
            )
            .where(request_latest_events.c.kind.in_(text(LIVE_KINDS_SQL)))
        )
    ).all()
    claims: list[CapacityClaim] = []
    for row in rows:
        published = await session.scalars(
            select(archive_references.c.size_bytes).where(
                archive_references.c.record_id.in_((row.input_record_id, row.output_record_id))
            )
        )
        # Once the HTTP operation has terminated ambiguously no more output can
        # arrive through this process. Monetary holds and concurrency remain;
        # unused storage can be released independently of financial uncertainty.
        remaining = row.allocated_bytes - sum(published) if row.kind != "ambiguous" else 0
        claims.append(
            CapacityClaim(
                request_id=row.request_id,
                provider=row.provider_id,
                state=row.kind,
                remaining_bytes=remaining,
                input_record_id=row.input_record_id,
                output_record_id=row.output_record_id,
                input_tokens_bound=row.input_tokens_bound,
                output_tokens_bound=row.output_tokens_bound,
                created_at=row.created_at,
            )
        )
    return tuple(claims)
