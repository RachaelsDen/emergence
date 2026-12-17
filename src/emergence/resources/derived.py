"""Every derived table, and how each is refilled from the record it is kept from."""

from typing import Final

from sqlalchemy import Connection
from sqlalchemy.ext.asyncio import AsyncSession

from emergence.storage.counters import REQUEST_COUNT_BACKFILL
from emergence.storage.latest_events import REBUILD as REQUEST_EVENTS_FILL
from emergence.storage.observation_latest import REBUILD as OBSERVATIONS_FILL
from emergence.storage.usage_totals import RESERVATION_REBUILD, SEQUENCE_BACKFILL

from .usage_totals import fold_usage_all

# Each derived table with the statements that refill it. The usage sequence comes
# before the totals, which are folded from it.
FILLS: Final = (
    ("request_latest_events", (REQUEST_EVENTS_FILL,)),
    ("quota_observation_latest", OBSERVATIONS_FILL),
    ("reservation_latest_events", (RESERVATION_REBUILD,)),
    ("request_counts", (REQUEST_COUNT_BACKFILL,)),
    ("usage_sequence", (SEQUENCE_BACKFILL,)),
)
# Emptied here; the fold refills them and registers every provider that has usage.
FOLDED: Final = ("usage_daily_totals", "usage_token_totals", "usage_fold_state")


def rebuild_derived(connection: Connection) -> None:
    """Empty every derived table and refill it from the record.

    A derived table can be emptied or damaged by hand while its triggers stay in
    place, and readiness would still pass: it checks that the tables and triggers
    exist, not what they hold. A reader would then find too little. An empty table of
    latest request events, for one, would report no live claims and leave spool
    capacity unreserved. Refilled from the record at every start, nothing that was
    lost can mislead the core past a restart.
    """
    for table, statements in FILLS:
        connection.exec_driver_sql(f"DELETE FROM {table}")
        for statement in statements:
            connection.exec_driver_sql(statement)
    for table in FOLDED:
        connection.exec_driver_sql(f"DELETE FROM {table}")
    fold_usage_all(connection)


async def rebuild_derived_tables(session: AsyncSession) -> None:
    """The rebuild, through the session's connection, without blocking the event loop."""
    await (await session.connection()).run_sync(rebuild_derived)
