"""Keep exact usage totals and open holds current so admission stops replaying the ledger."""

from alembic import op
from sqlalchemy.schema import CreateIndex, CreateTable

from emergence.storage.usage_totals import (
    RESERVATION_REBUILD,
    RESERVATION_TRIGGERS,
    SEQUENCE_BACKFILL,
    USAGE_TRIGGERS,
    metadata,
)

revision = "0007_usage_totals"
down_revision = "0006_observation_latest"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for table in metadata.sorted_tables:
        op.execute(CreateTable(table))
        for index in table.indexes:
            op.execute(CreateIndex(index))
    # Sequenced from here on, then the rows that predate the sequence.
    for _, statement in (*USAGE_TRIGGERS, *RESERVATION_TRIGGERS):
        op.execute(statement)
    op.execute(SEQUENCE_BACKFILL)
    # Holds open at upgrade time stay in the balance.
    op.execute(RESERVATION_REBUILD)
    # The totals themselves are left for the next start to fold: they are exact decimal
    # sums, which only Python can keep, and startup does it before any admission.


def downgrade() -> None:
    # Derived only: nothing here is worth preserving, and a missing object must not
    # block the downgrade that rebuilds the tables.
    for name, _ in (*USAGE_TRIGGERS, *RESERVATION_TRIGGERS):
        op.execute(f"DROP TRIGGER IF EXISTS {name}")
    for table in reversed(metadata.sorted_tables):
        op.execute(f"DROP TABLE IF EXISTS {table.name}")
