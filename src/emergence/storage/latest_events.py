"""Revision 0005 additions; earlier schema snapshots remain unchanged."""

from typing import Final

from sqlalchemy import Column, ForeignKey, Index, Integer, MetaData, Table, Text, literal, text
from sqlalchemy.dialects import sqlite

from .models import requests

metadata: Final = MetaData()

SCHEMA_HEAD: Final = "0005_request_latest_events"

# The event kinds whose request still holds a monetary hold, a concurrency slot or
# spool capacity. Every other kind is final: no event is appended after it.
LIVE_KINDS: Final = ("admitted", "dispatched", "ambiguous")

# SQLite consults a partial index only for a filter it can prove stays inside the
# index, and the proof needs the same literals on both sides: a bound parameter
# proves nothing. The kinds are fixed here, never input, so both the index and the
# query quote them with SQLite's own rendering of a string literal.
LIVE_KINDS_SQL: Final = ", ".join(
    str(
        literal(kind, Text).compile(
            dialect=sqlite.dialect(), compile_kwargs={"literal_binds": True}
        )
    )
    for kind in LIVE_KINDS
)

# Derived, never authority: one row per request, equal to its event with the highest
# sequence. A trigger keeps it current within the event's own transaction, so reading
# live claims costs what is live rather than a ranking of every event ever appended.
# The event history remains the record; REBUILD recreates the table from it alone.
request_latest_events: Final = Table(
    "request_latest_events",
    metadata,
    Column("request_id", Text, ForeignKey(requests.c.id), primary_key=True, nullable=False),
    Column("sequence", Integer, nullable=False),
    Column("kind", Text, nullable=False),
)

TRACKING_TRIGGER: Final = "request_events_track_latest"
TRACKING_SQL: Final = (
    "CREATE TRIGGER request_events_track_latest AFTER INSERT ON request_events BEGIN "
    "INSERT INTO request_latest_events (request_id, sequence, kind) "
    "VALUES (NEW.request_id, NEW.sequence, NEW.kind) "
    "ON CONFLICT (request_id) DO UPDATE SET sequence = excluded.sequence, kind = excluded.kind "
    "WHERE excluded.sequence > request_latest_events.sequence; END"
)
REBUILD: Final = (
    "INSERT INTO request_latest_events (request_id, sequence, kind) "
    "SELECT event.request_id, event.sequence, event.kind FROM request_events AS event "
    "WHERE NOT EXISTS ("
    "SELECT 1 FROM request_events AS later "
    "WHERE later.request_id = event.request_id AND later.sequence > event.sequence)"
)

# Only live rows are indexed. Without this restriction the planner sees that nearly
# every row is a finished request and, once statistics exist, scans every allocation.
request_live_index: Final = Index(
    "ix_request_latest_events_live",
    request_latest_events.c.request_id,
    sqlite_where=text(f"kind IN ({LIVE_KINDS_SQL})"),
)
