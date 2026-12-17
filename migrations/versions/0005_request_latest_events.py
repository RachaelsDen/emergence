"""Keep each request's latest event current so admission stops ranking history."""

from alembic import op
from sqlalchemy.schema import CreateIndex, CreateTable

from emergence.storage.latest_events import (
    REBUILD,
    TRACKING_TRIGGERS,
    request_latest_events,
    request_live_index,
)

revision = "0005_request_latest_events"
down_revision = "0004_admission_indexes"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(CreateTable(request_latest_events))
    # Tracked from here on, then filled from the history that predates it.
    for _, statement in TRACKING_TRIGGERS:
        op.execute(statement)
    op.execute(REBUILD)
    op.execute(CreateIndex(request_live_index))


def downgrade() -> None:
    # Everything here is derived, so a missing object is nothing to preserve. In
    # particular a dropped trigger must not block the downgrade that repairs it.
    op.execute(f"DROP INDEX IF EXISTS {request_live_index.name}")
    for name, _ in TRACKING_TRIGGERS:
        op.execute(f"DROP TRIGGER IF EXISTS {name}")
    op.execute(f"DROP TABLE IF EXISTS {request_latest_events.name}")
