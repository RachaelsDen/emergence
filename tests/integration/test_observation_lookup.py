"""Latest observations are looked up per group, never by ranking the polling history."""

import re
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager, suppress
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest
from _gateway_fixture import NOW, invocation, settings_for
from sqlalchemy import insert, text
from sqlalchemy.dialects import sqlite
from sqlalchemy.ext.asyncio import AsyncSession
from test_migrations import migrated_path as migrated_path

from emergence.inference.errors import GatewayError
from emergence.inference.quota import check_quota
from emergence.resources.pricing import stamp
from emergence.resources.reporting_store import ReportingStore
from emergence.resources.schemas import QuotaObservation
from emergence.storage.archive import Spool
from emergence.storage.database import Database
from emergence.storage.models import quota_observations
from emergence.storage.observation_latest import REBUILD, Scope
from emergence.storage.repositories import ensure_catalog
from emergence.telemetry.logging import Redactor

SETTINGS = settings_for()
HISTORY = 400
# The three rankings both readers used before the table existed.
NEWEST = """
    SELECT {scope} AS scope, provider_id, {source} AS source, resource,
           {unavailable} AS unavailable, id FROM (
        SELECT provider_id, source, resource, status, id,
               row_number() OVER (
                   PARTITION BY {partition} ORDER BY observed_at DESC, id DESC) AS rank
        FROM quota_observations WHERE {where})
    WHERE rank = 1
"""
RANKED = {
    Scope.RESOURCE: text(
        NEWEST.format(
            scope=0, source="''", unavailable="0", partition="provider_id, resource", where="1 = 1"
        )
    ),
    Scope.APPLICABLE: text(
        NEWEST.format(
            scope=1,
            source="''",
            unavailable="0",
            partition="provider_id, resource",
            where="status IN ('verified', 'observed') AND remaining IS NOT NULL",
        )
    ),
    Scope.REPORTING: text(
        NEWEST.format(
            scope=2,
            source="source",
            unavailable="status = 'unavailable'",
            partition="provider_id, source, resource, status = 'unavailable'",
            where="1 = 1",
        )
    ),
}
PROJECTED = text(
    "SELECT scope, provider_id, source, resource, unavailable, id FROM quota_observation_latest"
)
NEWEST_OF = text(
    "SELECT id FROM quota_observation_latest "
    "WHERE scope = :scope AND provider_id = 'p' AND source = :source AND resource = :resource "
    "AND unavailable = :unavailable"
)
# What ReportingStore.latest selected before the table existed, for the fixture provider.
REPORTED = text(
    "SELECT id FROM ("
    "SELECT id, observed_at, row_number() OVER ("
    "PARTITION BY provider_id, source, resource, status = 'unavailable' "
    "ORDER BY observed_at DESC, id DESC) AS rank "
    "FROM quota_observations "
    "WHERE provider_id IN ('p') AND (source != 'reporting:zai' OR status = 'unavailable' "
    "OR resource IN ('TOKENS_LIMIT', 'TIME_LIMIT'))) WHERE rank = 1 "
    "ORDER BY observed_at DESC, id DESC"
)


class Recording:
    """A session proxy that keeps the statements a reader issues."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self.statements: list[Any] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    async def _run(self, method: str, statement: Any, *args: Any, **kwargs: Any) -> Any:
        self.statements.append(statement)
        return await getattr(self._session, method)(statement, *args, **kwargs)

    async def execute(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return await self._run("execute", statement, *args, **kwargs)

    async def scalars(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        return await self._run("scalars", statement, *args, **kwargs)


class Captured:
    """Hand ReportingStore a database whose sessions record their statements."""

    def __init__(self, database: Database) -> None:
        self._database = database
        self.statements: list[Any] = []

    @asynccontextmanager
    async def session(self) -> AsyncGenerator[Any, None]:
        async with self._database.session() as session:
            recording = Recording(session)
            yield recording
        self.statements.extend(recording.statements)


async def observe(
    database: Database,
    resource: str,
    status: str,
    remaining: Decimal | None,
    observed_at: datetime,
    source: str = "reporting:fixture",
) -> int:
    """Append one observation directly, as the inference and operator paths do."""
    async with database.write() as session:
        identifier = await session.scalar(
            insert(quota_observations)
            .values(
                provider_id="p",
                resource=resource,
                unit="requests",
                remaining=remaining,
                observed_at=stamp(observed_at),
                fresh_until=stamp(observed_at + timedelta(seconds=60)),
                source=source,
                status=status,
            )
            .returning(quota_observations.c.id)
        )
    assert identifier is not None
    return int(identifier)


async def fetch(database: Database, statement: Any) -> list[tuple[Any, ...]]:
    async with database.session() as session:
        return [tuple(row) for row in (await session.execute(statement)).all()]


async def steps(database: Database, statement: Any) -> list[str]:
    """The steps SQLite will take for `statement`, with its parameters bound."""
    explained = statement.compile(
        dialect=sqlite.dialect(), compile_kwargs={"render_postcompile": True}
    )
    async with database.session() as session:
        result = await (await session.connection()).exec_driver_sql(
            "EXPLAIN QUERY PLAN " + str(explained), tuple(explained.params.values())
        )
    return [row[-1] for row in result.all()]


async def assert_nothing_is_ranked(statements: Sequence[Any], database: Database) -> None:
    """Only primary-key searches are allowed: no history table is ever scanned."""
    assert statements
    for statement in statements:
        plan = await steps(database, statement)
        assert not any(re.search(r"(?:^|\s)SCAN\s", step) for step in plan), (statement, plan)


async def history(database: Database) -> None:
    """Polling history no reader may have to look at, long since superseded."""
    async with database.write() as session:
        await session.execute(
            insert(quota_observations),
            [
                {
                    "provider_id": "p",
                    "resource": "accepted_requests",
                    "unit": "requests",
                    "remaining": Decimal(10 + index % 6),
                    "observed_at": stamp(NOW - timedelta(minutes=HISTORY - index)),
                    "source": "reporting:fixture",
                    "status": "verified",
                }
                for index in range(HISTORY)
            ],
        )


async def newest(database: Database, scope: Scope, source: str, resource: str) -> int | None:
    async with database.session() as session:
        value = await session.scalar(
            NEWEST_OF,
            {
                "scope": scope.value,
                "source": source,
                "resource": resource,
                "unavailable": int(source == "reporting:fixture" and resource == "inference"),
            },
        )
    return None if value is None else int(value)


@pytest.mark.anyio
async def test_the_latest_table_equals_the_ranked_history_after_every_write_path(
    migrated_path: Path, tmp_path: Path
) -> None:
    early = NOW - timedelta(hours=2)
    later = NOW - timedelta(hours=1)
    async with Database(migrated_path) as database:
        await ensure_catalog(database, SETTINGS)
        store = ReportingStore(database, Spool(tmp_path / "spool", database, Redactor()))
        # The polling path.
        polled: list[int] = []
        for resource, remaining, status in (
            ("requests", Decimal(5), "observed"),
            ("credits", Decimal(0), "verified"),
        ):
            await store.append(
                (
                    QuotaObservation.model_validate(
                        {
                            "provider": "p",
                            "resource": resource,
                            "unit": "requests",
                            "remaining": remaining,
                            "observed_at": early,
                            "source": "reporting:fixture",
                            "status": status,
                        }
                    ),
                ),
                60,
            )
            identifier = await newest(database, Scope.RESOURCE, "", resource)
            assert identifier is not None, resource
            polled.append(identifier)
        # The inference and operator paths append directly.
        unavailable = await observe(database, "requests", "unavailable", None, later)
        await observe(database, "requests", "experimental", Decimal(7), NOW)
        without_remaining = await observe(database, "requests", "observed", None, NOW)
        tie = await observe(database, "credits", "observed", Decimal(2), early)
        await observe(database, "credits", "verified", Decimal(9), early - timedelta(days=30))
        operator = await observe(database, "inference", "observed", Decimal(1), later, "operator")
        inference = await observe(database, "inference", "observed", Decimal(0), later, "inference")
        outage = await observe(database, "inference", "unavailable", None, NOW)

        projected = sorted(await fetch(database, PROJECTED))
        for scope in Scope:
            ranked = sorted(await fetch(database, RANKED[scope]))
            assert [row for row in projected if row[0] == scope.value] == ranked, scope

        # A later observation that is not capacity, or lacks a remaining value, becomes
        # the newest one without displacing the newest that still counts as capacity.
        assert unavailable < without_remaining
        assert await newest(database, Scope.RESOURCE, "", "requests") == without_remaining
        assert await newest(database, Scope.APPLICABLE, "", "requests") == polled[0]
        # Ties go to the later identifier; an older observation appended late never wins.
        assert await newest(database, Scope.RESOURCE, "", "credits") == tie
        assert await newest(database, Scope.APPLICABLE, "", "credits") == tie
        # Sources and availability are separate groups for reporting.
        assert await newest(database, Scope.RESOURCE, "", "inference") == outage
        assert await newest(database, Scope.REPORTING, "operator", "inference") == operator
        assert await newest(database, Scope.REPORTING, "inference", "inference") == inference
        assert await newest(database, Scope.REPORTING, "reporting:fixture", "inference") == outage


@pytest.mark.anyio
async def test_filling_the_latest_table_reads_each_observation_once(migrated_path: Path) -> None:
    """The upgrade runs once over an operator's whole history.

    Asking, for every observation, whether a newer one exists in its group means a
    probe into that group per row: hours at a year of polling, for thousands of rows
    in a test. The plan has to show one pass and no correlated probe.
    """
    plans: list[list[str]] = []
    async with Database(migrated_path) as database, database.session() as session:
        for statement in REBUILD:
            result = await (await session.connection()).exec_driver_sql(
                "EXPLAIN QUERY PLAN " + statement
            )
            plans.append([str(row[-1]) for row in result.all()])
    assert len(plans) == len(REBUILD)
    for plan in plans:
        assert not any("CORRELATED" in step for step in plan), plan
        assert sum("SCAN quota_observations" in step for step in plan) == 1, plan


@pytest.mark.anyio
async def test_admission_looks_up_each_resource_without_ranking_history(
    migrated_path: Path,
) -> None:
    async with Database(migrated_path) as database:
        await ensure_catalog(database, SETTINGS)
        await history(database)
        await observe(database, "requests", "observed", Decimal(5), NOW - timedelta(seconds=1))
        # Planner statistics may or may not be present; neither may reach into history.
        for statistics in ("absent", "present"):
            if statistics == "present":
                async with database.write() as session:
                    await session.execute(text("ANALYZE"))
            async with database.write() as session:
                recording = Recording(session)
                with suppress(GatewayError):
                    await check_quota(
                        SETTINGS, cast(AsyncSession, recording), invocation(), NOW, Decimal("0.03")
                    )
            reads = [
                statement
                for statement in recording.statements
                if "quota_observations" in str(statement)
            ]
            assert reads, statistics
            await assert_nothing_is_ranked(reads, database)
            assert all("quota_observation_latest" in str(statement) for statement in reads)


@pytest.mark.anyio
async def test_reporting_reads_each_groups_newest_without_ranking_history(
    migrated_path: Path, tmp_path: Path
) -> None:
    async with Database(migrated_path) as database:
        await ensure_catalog(database, SETTINGS)
        await history(database)
        later = NOW - timedelta(hours=1)
        await observe(database, "usage", "observed", Decimal(4), later)
        await observe(database, "usage", "unavailable", None, NOW)
        await observe(database, "inference", "observed", Decimal(1), later, "operator")
        await observe(database, "TIME_LIMIT", "observed", Decimal(3), later, "reporting:zai")
        await observe(database, "LEGACY", "observed", Decimal(3), later, "reporting:zai")
        spool = Spool(tmp_path / "spool", database, Redactor())
        # Planner statistics may or may not be present; neither may reach into history.
        for statistics in ("absent", "present"):
            if statistics == "present":
                async with database.write() as session:
                    await session.execute(text("ANALYZE"))
            captured = Captured(database)
            reported = await ReportingStore(cast(Database, captured), spool).latest(SETTINGS, NOW)
            async with database.session() as session:
                read = (await session.execute(captured.statements[-1])).all()
            assert len(reported) == len(read)
            await assert_nothing_is_ranked(captured.statements, database)
            # It read exactly the observations the ranking used to select, in its order.
            assert [row.id for row in read] == [row[0] for row in await fetch(database, REPORTED)]
        # One row per source, resource and availability: the retired Z.ai category is
        # not among them, while the supported one, the outage and the last good value are.
        assert sorted((item.source, item.resource, item.status) for item in reported) == [
            ("operator", "inference", "observed"),
            ("reporting:fixture", "accepted_requests", "verified"),
            ("reporting:fixture", "usage", "observed"),
            ("reporting:fixture", "usage", "unavailable"),
            ("reporting:zai", "TIME_LIMIT", "observed"),
        ]
