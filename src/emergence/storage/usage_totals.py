"""Revision 0007 additions; earlier schema snapshots remain unchanged."""

from decimal import Decimal
from typing import Final

from sqlalchemy import (
    CheckConstraint,
    Column,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    Table,
    Text,
    select,
    text,
)
from sqlalchemy.ext.asyncio import AsyncSession

from ._schema_types import ExactDecimal, decimal_text
from ._sqlite import sqlite_literal
from .models import providers, request_reservations, usage_transactions

metadata: Final = MetaData()

# The reservation events after which a hold may still settle: everything but the two
# final ones. Only these are indexed, so reading the holds that still count costs what
# is open rather than a pass over every request ever admitted.
HOLD_KINDS: Final = ("reserved", "dispatched", "ambiguous")
HOLD_KINDS_SQL: Final = ", ".join(sqlite_literal(kind) for kind in HOLD_KINDS)

# Derived, never authority: one row per reservation, equal to its event with the
# highest sequence. A trigger keeps it current within the event's own transaction.
reservation_latest_events: Final = Table(
    "reservation_latest_events",
    metadata,
    Column(
        "request_id",
        Text,
        ForeignKey(request_reservations.c.request_id),
        primary_key=True,
        nullable=False,
    ),
    Column("sequence", Integer, nullable=False),
    Column("kind", Text, nullable=False),
)

reservation_hold_index: Final = Index(
    "ix_reservation_latest_events_open",
    reservation_latest_events.c.request_id,
    sqlite_where=text(f"kind IN ({HOLD_KINDS_SQL})"),
)

# Filled on upgrade from the events that predate the table: the ranking the balance
# used to run, run once. A hold open at upgrade time must not vanish from the balance.
RESERVATION_REBUILD: Final = (
    "INSERT INTO reservation_latest_events (request_id, sequence, kind) "
    "SELECT request_id, sequence, kind FROM ("
    "SELECT request_id, sequence, kind, "
    "row_number() OVER (PARTITION BY request_id ORDER BY sequence DESC) AS rank "
    "FROM reservation_events) AS ranked WHERE rank = 1"
)

RESERVATION_TRIGGERS: Final = (
    (
        "reservation_events_track_latest",
        "CREATE TRIGGER reservation_events_track_latest AFTER INSERT ON reservation_events "
        "BEGIN "
        "INSERT INTO reservation_latest_events (request_id, sequence, kind) "
        "VALUES (NEW.request_id, NEW.sequence, NEW.kind) "
        "ON CONFLICT (request_id) DO UPDATE SET "
        "sequence = excluded.sequence, kind = excluded.kind "
        "WHERE excluded.sequence > reservation_latest_events.sequence; END",
    ),
)

# Derived, never authority: the insertion order of usage rows per provider. Their
# identifiers are text and carry no order, and a reader that folds them into totals
# has to know which ones it has not seen yet, whichever code path appended them.
usage_sequence: Final = Table(
    "usage_sequence",
    metadata,
    Column("provider_id", Text, ForeignKey(providers.c.id), primary_key=True, nullable=False),
    Column("sequence", Integer, primary_key=True, nullable=False),
    Column("usage_id", Text, ForeignKey(usage_transactions.c.id), nullable=False, unique=True),
)

USAGE_TRIGGERS: Final = (
    (
        "usage_transactions_sequence",
        "CREATE TRIGGER usage_transactions_sequence AFTER INSERT ON usage_transactions "
        "BEGIN "
        "INSERT INTO usage_sequence (provider_id, sequence, usage_id) "
        "VALUES (NEW.provider_id, (SELECT coalesce(max(sequence), 0) + 1 FROM usage_sequence "
        "WHERE provider_id = NEW.provider_id), NEW.id); "
        # Register the provider with its first row: a reader can then find every provider
        # that has usage without scanning the sequence.
        "INSERT INTO usage_fold_state (provider_id, folded_through) "
        "VALUES (NEW.provider_id, 0) ON CONFLICT (provider_id) DO NOTHING; END",
    ),
)

SEQUENCE_BACKFILL: Final = (
    "INSERT INTO usage_sequence (provider_id, sequence, usage_id) "
    "SELECT provider_id, row_number() OVER (PARTITION BY provider_id ORDER BY rowid), id "
    "FROM usage_transactions"
)

# Derived, never authority: the last sequence number folded into a provider's totals.
# A row exists for every provider that has usage: the trigger registers the first row,
# and a fold creates the rest, so readers can list such providers without a scan.
usage_fold_state: Final = Table(
    "usage_fold_state",
    metadata,
    Column("provider_id", Text, ForeignKey(providers.c.id), primary_key=True, nullable=False),
    Column("folded_through", Integer, nullable=False),
    CheckConstraint("typeof(folded_through) = 'integer' AND folded_through >= 0"),
)

# Derived, never authority: exact sums of usage per kind, budget period, scope and UTC
# day, maintained in Python because SQLite has no exact decimal arithmetic. A day of
# '' marks a request charge whose billable day is unknown or a report row whose window
# is not one whole UTC day; `irregular` counts the latter.
usage_daily_totals: Final = Table(
    "usage_daily_totals",
    metadata,
    Column("provider_id", Text, ForeignKey(providers.c.id), primary_key=True, nullable=False),
    Column("budget_period_id", Text, primary_key=True, nullable=False),
    Column("scope_source", Text, primary_key=True, nullable=False),
    Column("organization", Text, primary_key=True, nullable=False),
    Column("project", Text, primary_key=True, nullable=False),
    Column("day", Text, primary_key=True, nullable=False),
    Column("kind", Text, primary_key=True, nullable=False),
    Column("estimated_cost", ExactDecimal, nullable=False),
    Column("virtual_charge", ExactDecimal, nullable=False),
    Column("measured_cost", ExactDecimal, nullable=False),
    Column("irregular", Integer, nullable=False),
    CheckConstraint("kind IN ('request', 'report')"),
    CheckConstraint("typeof(irregular) = 'integer' AND irregular >= 0"),
    *(decimal_text(name) for name in ("estimated_cost", "virtual_charge", "measured_cost")),
)


async def active_holds(
    session: AsyncSession, provider: str, period: str | None
) -> tuple[tuple[str, Decimal], ...]:
    """Budget period and amount of each hold that may still settle.

    A hold is open while its latest event is not `settled` or `released`; those two
    are final, since the ledger refuses to append after either.
    """
    latest = reservation_latest_events.c
    # Inlined rather than bound: a parameter would put the partial index out of reach.
    open_ids = list(
        await session.scalars(
            select(latest.request_id).where(latest.kind.in_(text(HOLD_KINDS_SQL)))
        )
    )
    if not open_ids:
        return ()
    # Two statements on purpose. Joined, the planner may scan every reservation to find
    # the few that are open; apart, each reads by key.
    holds = request_reservations.c
    query = select(holds.budget_period_id, holds.amount).where(
        holds.provider_id == provider, holds.request_id.in_(open_ids)
    )
    if period is not None:
        query = query.where(holds.budget_period_id == period)
    found: list[tuple[str, Decimal]] = []
    for budget_period, amount in (await session.execute(query)).all():
        found.append((budget_period, amount))
    return tuple(found)
