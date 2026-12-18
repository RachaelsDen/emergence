"""Index the columns admission reads by time and by provider."""

from alembic import op

from emergence.storage.admission_indexes import ADMISSION_INDEXES

revision = "0004_admission_indexes"
down_revision = "0003_archive_destination"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for _, statement in ADMISSION_INDEXES:
        op.execute(statement)


def downgrade() -> None:
    for name, _ in reversed(ADMISSION_INDEXES):
        op.execute(f"DROP INDEX {name}")
