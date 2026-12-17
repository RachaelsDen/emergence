"""Revision 0004 additions; earlier schema snapshots remain unchanged."""

from typing import Final

SCHEMA_HEAD: Final = "0004_admission_indexes"

# Admission reads under the database writer. These indexes let it narrow history by
# time and by provider instead of scanning tables that only ever grow. They change
# no meaning: without them every check is still correct, only slower. The statements
# name existing tables directly so the frozen revision 0001 definitions stay untouched.
ADMISSION_INDEXES: Final = (
    (
        "ix_request_capacity_created_at",
        "CREATE INDEX ix_request_capacity_created_at ON request_capacity (created_at)",
    ),
    (
        "ix_usage_transactions_occurred_at",
        "CREATE INDEX ix_usage_transactions_occurred_at ON usage_transactions (occurred_at)",
    ),
    (
        "ix_quota_observations_lookup",
        "CREATE INDEX ix_quota_observations_lookup "
        "ON quota_observations (provider_id, resource, observed_at, id)",
    ),
)
