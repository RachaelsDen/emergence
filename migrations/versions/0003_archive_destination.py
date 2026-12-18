"""Bind archived acknowledgements to the destination that first received them."""

from alembic import op
from sqlalchemy.schema import CreateTable

from emergence.storage.archive_state import AUTHORITY_TABLES, metadata
from emergence.storage.models import trigger_definitions

revision = "0003_archive_destination"
down_revision = "0002_gateway_state"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for table in metadata.sorted_tables:
        op.execute(CreateTable(table))
    # Records acknowledged before this revision are bound to the first of them.
    op.execute(
        "INSERT INTO archive_destination (singleton, record_id, checksum, size_bytes) "
        "SELECT 1, reference.record_id, reference.checksum, reference.size_bytes "
        "FROM archive_outbox AS outbox "
        "JOIN archive_references AS reference ON reference.record_id = outbox.record_id "
        "WHERE outbox.state = 'archived' ORDER BY outbox.rowid LIMIT 1"
    )
    for table in AUTHORITY_TABLES:
        for statement in trigger_definitions(table).values():
            op.execute(statement)


def downgrade() -> None:
    for table in reversed(metadata.sorted_tables):
        op.drop_table(table.name)
