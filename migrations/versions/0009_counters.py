"""Count requests and tokens as they are recorded, so /metrics stops replaying history."""

from alembic import op
from sqlalchemy.schema import CreateTable

from emergence.resources.usage_totals import fold_usage_all
from emergence.storage.counters import REQUEST_COUNT_BACKFILL, REQUEST_TRIGGERS, metadata
from emergence.storage.usage_totals import USAGE_TRIGGERS

revision = "0009_counters"
down_revision = "0008_audit_index"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for table in metadata.sorted_tables:
        op.execute(CreateTable(table))
    # Counted from here on, then filled from the requests that predate the count.
    for _, statement in REQUEST_TRIGGERS:
        op.execute(statement)
    op.execute(REQUEST_COUNT_BACKFILL)
    # The usage trigger now registers each provider with its first row.
    for name, statement in USAGE_TRIGGERS:
        op.execute(f"DROP TRIGGER IF EXISTS {name}")
        op.execute(statement)
    # Token totals need every provider's history folded once more. An upgrade is the
    # place for work that must happen once: fold here, complete, so that the first
    # start has nothing to catch up. Each fold registers its provider as it goes.
    op.execute("DELETE FROM usage_daily_totals")
    op.execute("DELETE FROM usage_fold_state")
    fold_usage_all(op.get_bind())


def downgrade() -> None:
    # Derived only: nothing here is worth preserving, and a missing object must not
    # block the downgrade that rebuilds the tables.
    for name, _ in REQUEST_TRIGGERS:
        op.execute(f"DROP TRIGGER IF EXISTS {name}")
    for table in reversed(metadata.sorted_tables):
        op.execute(f"DROP TABLE IF EXISTS {table.name}")
