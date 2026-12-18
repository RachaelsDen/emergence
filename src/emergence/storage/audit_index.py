"""Revision 0008 additions; earlier schema snapshots remain unchanged."""

from typing import Final

# Admission asks whether a model ever exceeded its billable bounds. That reads
# audit_events by action, as do four other statements; the table had no index for it.
# The statement names the frozen revision 0001 table directly.
AUDIT_INDEX: Final = (
    "ix_audit_events_action",
    "CREATE INDEX ix_audit_events_action ON audit_events (action, request_id)",
)
