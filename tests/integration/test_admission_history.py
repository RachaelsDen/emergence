"""Admission reads commitments since the applicable observation, not a provider's whole past."""

from collections.abc import Sequence
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from _gateway_fixture import NOW, invocation, settings_for
from sqlalchemy import insert
from sqlalchemy.ext.asyncio import AsyncSession
from test_migrations import migrated_path as migrated_path

from emergence.inference.errors import GatewayError
from emergence.inference.quota import check_quota
from emergence.resources.reporting_store import ReportingStore
from emergence.resources.schemas import QuotaObservation
from emergence.storage.archive import Spool
from emergence.storage.database import Database
from emergence.storage.gateway_state import request_capacity
from emergence.storage.models import request_events, requests, usage_transactions
from emergence.storage.repositories import ensure_catalog
from emergence.telemetry.logging import Redactor

OLD = NOW - timedelta(days=1)
RECENT = NOW - timedelta(seconds=1)
SETTINGS = settings_for()


class Recording:
    """A session proxy that counts the commitment rows each capacity check materializes."""

    def __init__(self, session: Any) -> None:
        self._session = session
        self.commitment_rows: list[int] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    async def execute(self, statement: Any, *args: Any, **kwargs: Any) -> Any:
        result = await self._session.execute(statement, *args, **kwargs)
        if "committed_usd" not in str(statement):
            return result
        uncounted = result.all

        def counted() -> Sequence[Any]:
            rows = uncounted()
            self.commitment_rows.append(len(rows))
            return rows

        return SimpleNamespace(all=counted)


async def history(database: Database, prefix: str, count: int, at: Any) -> None:
    """Append `count` finished requests for the fixture provider, every one dispatched at `at`."""
    stamp_text = at.isoformat()
    ids = [f"{prefix}-{index:05d}" for index in range(count)]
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
                    "created_at": stamp_text,
                }
                for identity in ids
            ],
        )
        await session.execute(
            insert(request_capacity),
            [
                {
                    "request_id": identity,
                    "allocated_bytes": 1,
                    "input_record_id": f"{identity}-input",
                    "output_record_id": f"{identity}-output",
                    "input_tokens_bound": 10,
                    "output_tokens_bound": 10,
                    "created_at": stamp_text,
                }
                for identity in ids
            ],
        )
        await session.execute(
            insert(request_events),
            [
                {
                    "request_id": identity,
                    "sequence": sequence,
                    "kind": kind,
                    "occurred_at": stamp_text,
                }
                for identity in ids
                for sequence, kind in enumerate(("admitted", "dispatched", "completed"))
            ],
        )


async def observe(database: Database, spool: Spool, unit: str, remaining: str, at: Any) -> None:
    await ReportingStore(database, spool).append(
        (
            QuotaObservation(
                provider="p",
                resource="capacity",
                unit=unit,
                remaining=Decimal(remaining),
                observed_at=at,
                source="fixture",
                status="observed",
            ),
        ),
        60,
    )


async def check(database: Database, amount: str) -> Recording:
    async with database.write() as session:
        recording = Recording(session)
        session = cast(AsyncSession, recording)
        await check_quota(SETTINGS, session, invocation(), NOW, Decimal(amount))
    return recording


@pytest.mark.anyio
async def test_admission_reads_only_commitments_since_the_observation(
    migrated_path: Path, tmp_path: Path
) -> None:
    async with Database(migrated_path) as database:
        await ensure_catalog(database, SETTINGS)
        spool = Spool(tmp_path / "spool", database, Redactor())
        await history(database, "old", 400, OLD)
        await observe(database, spool, "requests", "5", RECENT)
        await history(database, "new", 2, NOW)

        # The two requests after the observation count against it; 400 older ones do not.
        assert (await check(database, "0.03")).commitment_rows == [2]

        await observe(database, spool, "requests", "2", NOW)
        with pytest.raises(GatewayError, match="provider_capacity_insufficient"):
            await check(database, "0.03")


@pytest.mark.anyio
async def test_admission_without_counted_observations_reads_no_history(
    migrated_path: Path,
) -> None:
    async with Database(migrated_path) as database:
        await ensure_catalog(database, SETTINGS)
        await history(database, "old", 50, OLD)
        assert (await check(database, "0.03")).commitment_rows == []


@pytest.mark.anyio
async def test_a_settlement_after_the_observation_still_counts(
    migrated_path: Path, tmp_path: Path
) -> None:
    async with Database(migrated_path) as database:
        await ensure_catalog(database, SETTINGS)
        spool = Spool(tmp_path / "spool", database, Redactor())
        # Started the day before the observation, so only its settlement can fall inside it.
        await history(database, "settled", 1, OLD)
        async with database.write() as session:
            await session.execute(
                usage_transactions.insert().values(
                    id="settled-usage",
                    reconciliation_id="request:settled-00000",
                    request_id="settled-00000",
                    provider_id="p",
                    model_id="m",
                    currency="USD",
                    estimated_cost=Decimal("0.02"),
                    occurred_at=NOW.isoformat(),
                )
            )
        await observe(database, spool, "USD", "0.03", RECENT)
        with pytest.raises(GatewayError, match="provider_capacity_insufficient"):
            await check(database, "0.03")
