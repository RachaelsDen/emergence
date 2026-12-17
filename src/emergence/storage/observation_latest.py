"""Revision 0006 additions; earlier schema snapshots remain unchanged."""

from enum import IntEnum
from typing import Final

from sqlalchemy import Column, ForeignKey, Integer, MetaData, Table, Text

from ._sqlite import sqlite_literal
from .models import providers, quota_observations

metadata: Final = MetaData()

SCHEMA_HEAD: Final = "0006_observation_latest"


class Scope(IntEnum):
    """The observations a latest row is drawn from, and how they are grouped."""

    RESOURCE = 0  # every observation, per provider and resource
    APPLICABLE = 1  # known capacity only, per provider and resource
    REPORTING = 2  # every observation, per provider, source, resource and availability


# The observations admission may count as known capacity. This is the only place the
# rule is stated: a trigger applies it, and admission reads what the trigger selected.
APPLICABLE_STATUSES: Final = ("verified", "observed")

# Derived, never authority: per scope, the newest observation of each group by
# observed time and then identifier. Triggers keep it current within the observation's
# own transaction, so admission and reporting look up a few rows instead of ranking
# every observation ever polled. The observations remain the record; REBUILD
# recreates the table from them alone.
quota_observation_latest: Final = Table(
    "quota_observation_latest",
    metadata,
    Column("scope", Integer, primary_key=True, nullable=False),
    Column("provider_id", Text, ForeignKey(providers.c.id), primary_key=True, nullable=False),
    Column("source", Text, primary_key=True, nullable=False),
    Column("resource", Text, primary_key=True, nullable=False),
    Column("unavailable", Integer, primary_key=True, nullable=False),
    Column("observed_at", Text, nullable=False),
    Column("id", Integer, ForeignKey(quota_observations.c.id), nullable=False),
)

_KEY: Final = "(scope, provider_id, source, resource, unavailable)"
_COLUMNS: Final = "(scope, provider_id, source, resource, unavailable, observed_at, id)"
_UNAVAILABLE: Final = sqlite_literal("unavailable")
_STATUSES: Final = ", ".join(sqlite_literal(status) for status in APPLICABLE_STATUSES)


def _newer(first: str, second: str) -> str:
    """Whether `first` sorts after `second`: observed time, then identifier.

    That is the order the ranking used, and an arriving observation may replace a
    group's row only when it really is the newer one.
    """
    return (
        f"({first}.observed_at > {second}.observed_at "
        f"OR ({first}.observed_at = {second}.observed_at AND {first}.id > {second}.id))"
    )


def _unavailable(row: str) -> str:
    """Whether `row` is an unavailable observation, as a comparison in parentheses.

    SQLite compares from left to right, so an unparenthesised flag chained with
    another comparison would be read as a boolean set against text.
    """
    return f"({row}.status = {_UNAVAILABLE})"


def _applicable(row: str) -> str:
    return f"{row}.status IN ({_STATUSES}) AND {row}.remaining IS NOT NULL"


def _track(scope: Scope, source: str, unavailable: str) -> str:
    return (
        f"INSERT INTO quota_observation_latest {_COLUMNS} VALUES "
        f"({scope.value}, NEW.provider_id, {source}, NEW.resource, {unavailable}, "
        f"NEW.observed_at, NEW.id) ON CONFLICT {_KEY} DO UPDATE SET "
        "observed_at = excluded.observed_at, id = excluded.id "
        f"WHERE {_newer('excluded', 'quota_observation_latest')}; "
    )


TRACKING_TRIGGERS: Final = (
    (
        "quota_observations_track_latest",
        "CREATE TRIGGER quota_observations_track_latest AFTER INSERT ON quota_observations "
        "BEGIN "
        + _track(Scope.RESOURCE, "''", "0")
        + _track(Scope.REPORTING, "NEW.source", _unavailable("NEW"))
        + "END",
    ),
    (
        "quota_observations_track_applicable",
        "CREATE TRIGGER quota_observations_track_applicable AFTER INSERT ON quota_observations "
        f"WHEN {_applicable('NEW')} BEGIN " + _track(Scope.APPLICABLE, "''", "0") + "END",
    ),
)

_PER_RESOURCE: Final = "quota_observations.provider_id, quota_observations.resource"


def _rebuild(scope: Scope, source: str, unavailable: str, partition: str, where: str) -> str:
    """Fill one scope from the observations that already exist, reading each once.

    This is the ranking admission used to run on every request, run once instead.
    Window functions need SQLite 3.25, which that ranking already required.
    """
    return (
        f"INSERT INTO quota_observation_latest {_COLUMNS} "
        f"SELECT {scope.value}, provider_id, {source}, resource, {unavailable}, "
        "observed_at, id FROM ("
        "SELECT provider_id, source, resource, status, observed_at, id, "
        f"row_number() OVER (PARTITION BY {partition} ORDER BY observed_at DESC, id DESC) AS rank "
        f"FROM quota_observations WHERE {where}) AS ranked WHERE rank = 1"
    )


REBUILD: Final = (
    _rebuild(Scope.RESOURCE, "''", "0", _PER_RESOURCE, "1 = 1"),
    _rebuild(Scope.APPLICABLE, "''", "0", _PER_RESOURCE, _applicable("quota_observations")),
    _rebuild(
        Scope.REPORTING,
        "source",
        f"(status = {_UNAVAILABLE})",
        "quota_observations.provider_id, quota_observations.source, "
        f"quota_observations.resource, {_unavailable('quota_observations')}",
        "1 = 1",
    ),
)
