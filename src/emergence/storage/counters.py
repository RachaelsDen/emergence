"""Revision 0008 additions; earlier schema snapshots remain unchanged."""

from typing import Final

from sqlalchemy import CheckConstraint, Column, ForeignKey, Integer, MetaData, Table, Text

from .models import providers

metadata: Final = MetaData()

SCHEMA_HEAD: Final = "0009_counters"

# Derived, never authority: how many requests each provider and model has admitted.
# A trigger adds one per append, and SQLite's integer arithmetic is exact, so /metrics
# reads one row per model instead of grouping every request on each scrape.
request_counts: Final = Table(
    "request_counts",
    metadata,
    Column("provider_id", Text, ForeignKey(providers.c.id), primary_key=True, nullable=False),
    Column("model_id", Text, primary_key=True, nullable=False),
    Column("total", Integer, nullable=False),
    CheckConstraint("typeof(total) = 'integer' AND total >= 1"),
)

REQUEST_TRIGGERS: Final = (
    (
        "requests_count",
        "CREATE TRIGGER requests_count AFTER INSERT ON requests BEGIN "
        "INSERT INTO request_counts (provider_id, model_id, total) "
        "VALUES (NEW.provider_id, NEW.model_id, 1) "
        "ON CONFLICT (provider_id, model_id) DO UPDATE SET total = total + 1; END",
    ),
)

REQUEST_COUNT_BACKFILL: Final = (
    "INSERT INTO request_counts (provider_id, model_id, total) "
    "SELECT provider_id, model_id, count(*) FROM requests "
    "GROUP BY provider_id, model_id"
)

# Derived, never authority: observed token counts per provider, model and source, as
# digit text. Python's integers are unbounded and the totals are summed there; a count
# that has never been stored for a group is NULL rather than zero.
usage_token_totals: Final = Table(
    "usage_token_totals",
    metadata,
    Column("provider_id", Text, ForeignKey(providers.c.id), primary_key=True, nullable=False),
    Column("model_id", Text, primary_key=True, nullable=False),
    Column("request_usage", Integer, primary_key=True, nullable=False),
    Column("input_tokens", Text),
    Column("cached_input_tokens", Text),
    Column("output_tokens", Text),
    CheckConstraint("request_usage IN (0, 1)"),
    *(
        CheckConstraint(
            f"{name} IS NULL OR (typeof({name}) = 'text' AND length({name}) > 0 "
            f"AND {name} NOT GLOB '*[^0-9]*')"
        )
        for name in ("input_tokens", "cached_input_tokens", "output_tokens")
    ),
)
