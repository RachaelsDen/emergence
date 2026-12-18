"""Keep the latest observation of each group current so admission stops ranking history."""

from alembic import op
from sqlalchemy.schema import CreateTable

from emergence.storage.observation_latest import (
    REBUILD,
    TRACKING_TRIGGERS,
    quota_observation_latest,
)

revision = "0006_observation_latest"
down_revision = "0005_request_latest_events"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(CreateTable(quota_observation_latest))
    # Tracked from here on, then filled from the observations that predate it.
    for _, statement in TRACKING_TRIGGERS:
        op.execute(statement)
    for statement in REBUILD:
        op.execute(statement)


def downgrade() -> None:
    # Derived only: nothing here is worth preserving, and a missing object must not
    # block the downgrade that rebuilds the table.
    for name, _ in TRACKING_TRIGGERS:
        op.execute(f"DROP TRIGGER IF EXISTS {name}")
    op.execute(f"DROP TABLE IF EXISTS {quota_observation_latest.name}")
