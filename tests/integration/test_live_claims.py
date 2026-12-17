"""Live claims are read from a table kept current per event, never by ranking history."""

import re
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from _gateway_fixture import NOW, settings_for
from sqlalchemy import insert, text
from sqlalchemy.dialects import sqlite
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from test_migrations import migrated_path as migrated_path

from emergence.inference.request_state import RequestState, append_event
from emergence.storage.capacity import live_claims
from emergence.storage.database import Database
from emergence.storage.gateway_state import request_capacity
from emergence.storage.models import request_events, requests
from emergence.storage.repositories import ensure_catalog

OLD = NOW - timedelta(days=30)
SETTINGS = settings_for()
WHEN = "2026-11-20T00:00:00+00:00"
ALLOCATED = 4096

# The read admission used before the table existed: the highest sequence per request.
RANKED = text(
    "SELECT request_id, sequence, kind FROM ("
    "SELECT request_id, sequence, kind, "
    "row_number() OVER (PARTITION BY request_id ORDER BY sequence DESC) AS rank "
    "FROM request_events) WHERE rank = 1 ORDER BY request_id"
)
PROJECTED = text("SELECT request_id, sequence, kind FROM request_latest_events ORDER BY request_id")


class Recording:
    """A session proxy that keeps the statements a read issues."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session
        self.statements: list[Any] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    async def execute(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        self.statements.append(statement)
        return await self._session.execute(statement, *args, **kwargs)


async def admit(database: Database, ids: Sequence[str], at: str, *kinds: str) -> None:
    """Append requests and their events directly, the way fixtures do."""
    async with database.write() as session:
        await session.execute(
            insert(requests),
            [
                {
                    "id": identity,
                    "idempotency_scope": "fixture",
                    "idempotency_key": identity,
                    "input_fingerprint": "a" * 64,
                    "provider_id": "p",
                    "model_id": "m",
                    "created_at": at,
                }
                for identity in ids
            ],
        )
        await session.execute(
            insert(request_capacity),
            [
                {
                    "request_id": identity,
                    "allocated_bytes": ALLOCATED,
                    "input_record_id": f"{identity}-input",
                    "output_record_id": f"{identity}-output",
                    "input_tokens_bound": 10,
                    "output_tokens_bound": 10,
                    "created_at": at,
                }
                for identity in ids
            ],
        )
        await session.execute(
            insert(request_events),
            [
                {"request_id": identity, "sequence": index, "kind": kind, "occurred_at": at}
                for identity in ids
                for index, kind in enumerate(kinds)
            ],
        )


async def event(session: AsyncSession, identity: str, sequence: int, kind: str) -> None:
    await session.execute(
        insert(request_events).values(
            request_id=identity, sequence=sequence, kind=kind, occurred_at=WHEN
        )
    )


async def table(database: Database, statement: Any) -> list[tuple[Any, ...]]:
    async with database.session() as session:
        return [tuple(row) for row in (await session.execute(statement)).all()]


async def live(database: Database) -> list[tuple[str, str, int]]:
    async with database.session() as session:
        claims = await live_claims(session)
    return sorted((claim.request_id, claim.state, claim.remaining_bytes) for claim in claims)


@pytest.mark.anyio
async def test_the_latest_event_table_equals_the_ranked_history_after_every_write_path(
    migrated_path: Path,
) -> None:
    async with Database(migrated_path) as database:
        await ensure_catalog(database, SETTINGS)
        requests_made = (
            "appended",
            "ambiguous",
            "completed",
            "failed",
            "interrupted",
            "out-of-order",
            "resolved",
            "rolled-back",
        )
        await admit(database, requests_made, WHEN, "admitted")
        async with database.write() as session:
            # Several events of one request in a single statement, out of order for one.
            for identity, first, kinds in (
                ("completed", 1, ("dispatched", "completed")),
                ("failed", 1, ("failed",)),
                ("resolved", 1, ("dispatched", "ambiguous", "resolved")),
                ("out-of-order", 2, ("dispatched",)),
            ):
                for index, kind in enumerate(kinds, start=first):
                    await event(session, identity, index, kind)
            # The production path, one event per statement.
            for identity, states in (
                ("appended", (RequestState.DISPATCHED,)),
                ("ambiguous", (RequestState.DISPATCHED, RequestState.AMBIGUOUS)),
                ("interrupted", (RequestState.DISPATCHED,)),
                ("rolled-back", (RequestState.DISPATCHED,)),
            ):
                for state in states:
                    await append_event(session, identity, state, OLD)
        # An unused lower sequence that arrives late is not the latest event.
        async with database.write() as session:
            await event(session, "out-of-order", 1, "completed")
        # A rejected duplicate and an abandoned unit both leave the table as it was.
        with pytest.raises(IntegrityError, match="append-only authority"):
            async with database.write() as session:
                await event(session, "completed", 2, "completed")
        with pytest.raises(RuntimeError, match="abandon the unit"):
            async with database.write() as session:
                await append_event(session, "rolled-back", RequestState.COMPLETED, NOW)
                raise RuntimeError("abandon the unit")

        assert await table(database, PROJECTED) == await table(database, RANKED)
        assert await live(database) == [
            ("ambiguous", "ambiguous", 0),
            ("appended", "dispatched", ALLOCATED),
            ("interrupted", "dispatched", ALLOCATED),
            ("out-of-order", "dispatched", ALLOCATED),
            ("rolled-back", "dispatched", ALLOCATED),
        ]


@pytest.mark.anyio
async def test_live_claims_never_read_the_event_history(migrated_path: Path) -> None:
    async with Database(migrated_path) as database:
        await ensure_catalog(database, SETTINGS)
        finished = [f"finished-{index:04d}" for index in range(300)]
        await admit(database, finished, WHEN, "admitted", "dispatched", "completed")
        await admit(database, ["in-flight"], WHEN, "admitted", "dispatched")
        # Planner statistics may or may not be present; neither may reach into history.
        for statistics in ("absent", "present"):
            if statistics == "present":
                async with database.write() as session:
                    await session.execute(text("ANALYZE"))
            async with database.session() as session:
                recording = Recording(session)
                claims = await live_claims(cast(AsyncSession, recording))
                compiled = recording.statements[0].compile(
                    dialect=sqlite.dialect(), compile_kwargs={"render_postcompile": True}
                )
                plan = await (await session.connection()).exec_driver_sql(
                    "EXPLAIN QUERY PLAN " + str(compiled), tuple(compiled.params.values())
                )
                steps = [row[-1] for row in plan.all()]
            assert [claim.request_id for claim in claims] == ["in-flight"], statistics
            assert not any(re.search(r"\brequest_events\b", step) for step in steps), steps
            # The only full scan permitted is the index of live rows.
            scans = [step for step in steps if re.search(r"(?:^|\s)SCAN\s", step)]
            assert scans, steps
            assert all("ix_request_latest_events_live" in step for step in scans), steps
            # Inline literals: a bound parameter would put the partial index out of reach.
            assert not compiled.params


@pytest.mark.anyio
async def test_a_claim_stays_live_however_old_it_is(migrated_path: Path) -> None:
    """Admission applies no time window. An ambiguous outcome waits for the operator
    and an interrupted admission for its replay or the next restart, whatever its age.
    """
    async with Database(migrated_path) as database:
        await ensure_catalog(database, SETTINGS)
        await admit(database, ["interrupted"], OLD.isoformat(), "admitted")
        await admit(database, ["ambiguous"], OLD.isoformat(), "admitted", "dispatched", "ambiguous")
        assert await live(database) == [
            ("ambiguous", "ambiguous", 0),
            ("interrupted", "admitted", ALLOCATED),
        ]
