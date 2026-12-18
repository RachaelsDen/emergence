"""Startup disregards planner statistics, which only a tool outside this core leaves behind."""

from pathlib import Path

import httpx
import pytest
from _gateway_fixture import NOW, answer, settings_for
from sqlalchemy import text
from test_migrations import migrated_path as migrated_path

from emergence.inference.gateway import Gateway
from emergence.providers.registry import Registry
from emergence.resources.ledger import BudgetLedger
from emergence.storage.archive import Spool
from emergence.storage.database import Database
from emergence.storage.models import requests
from emergence.storage.repositories import ensure_catalog
from emergence.telemetry.logging import Redactor

# What the append-only guard asks before every insert into requests.
GUARD = text(
    "SELECT 1 FROM requests WHERE id = 'new' "
    "OR (idempotency_scope = 'test' AND idempotency_key = 'new') "
    "OR (id = 'new' AND provider_id = 'p' AND model_id = 'm')"
)


async def statistics(database: Database) -> int:
    async with database.session() as session:
        return int(
            await session.scalar(
                text("SELECT count(*) FROM sqlite_schema WHERE name LIKE 'sqlite_stat%'")
            )
            or 0
        )


async def guard_plan(database: Database) -> list[str]:
    async with database.session() as session:
        result = await session.execute(text("EXPLAIN QUERY PLAN " + str(GUARD)))
    return [str(row[-1]) for row in result.all()]


@pytest.mark.anyio
async def test_startup_drops_statistics_that_would_make_every_append_scan(
    migrated_path: Path,
) -> None:
    settings = settings_for()
    async with (
        Database(migrated_path) as database,
        httpx.AsyncClient(transport=httpx.MockTransport(lambda request: answer())) as client,
    ):
        await ensure_catalog(database, settings)
        # A tool analyses a database that has seen its first request, and the table then grows.
        async with database.write() as session:
            await session.execute(
                requests.insert().values(
                    id="seed",
                    idempotency_scope="test",
                    idempotency_key="seed",
                    input_fingerprint="a" * 64,
                    provider_id="p",
                    model_id="m",
                    created_at=NOW.isoformat(),
                )
            )
            await session.execute(text("ANALYZE"))
        async with database.write() as session:
            for index in range(300):
                identity = f"r{index:04d}"
                await session.execute(
                    requests.insert().values(
                        id=identity,
                        idempotency_scope="test",
                        idempotency_key=identity,
                        input_fingerprint="a" * 64,
                        provider_id="p",
                        model_id="m",
                        created_at=NOW.isoformat(),
                    )
                )
        assert await statistics(database) > 0
        # The statistics still describe one row, so guarding each append scans the table.
        assert any("SCAN requests" in step for step in await guard_plan(database))

        spool = Spool(
            migrated_path.parent / "spool",
            database,
            Redactor(settings.secrets()),
            limit_bytes=settings.spool_limit_bytes,
            headroom_bytes=settings.disk_headroom_bytes,
        )
        await spool.recover()
        gateway = Gateway(
            settings, database, spool, Registry(settings, client), BudgetLedger(settings, database)
        )
        await gateway.initialize()

        assert await statistics(database) == 0
        assert not any("SCAN requests" in step for step in await guard_plan(database))
