"""Index the column every audit lookup starts from."""

from alembic import op

from emergence.storage.audit_index import AUDIT_INDEX

revision = "0008_audit_index"
down_revision = "0007_usage_totals"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(AUDIT_INDEX[1])


def downgrade() -> None:
    op.execute(f"DROP INDEX IF EXISTS {AUDIT_INDEX[0]}")
