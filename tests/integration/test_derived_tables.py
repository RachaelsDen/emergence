"""Startup rebuilds every derived table from the record, so one damaged by hand cannot mislead."""

from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from _gateway_fixture import answer, gateway_for
from sqlalchemy import insert, select, text
from test_budget_concurrency import NOW, configuration
from test_budget_totals import NOW as ACCOUNTING_NOW
from test_budget_totals import previous_answer
from test_counters import history, previous, reported
from test_migrations import migrated_path as migrated_path
from test_observation_lookup import RANKED

from emergence.resources.quota_polling import QuotaMonitor
from emergence.resources.reporting_store import ReportingStore
from emergence.resources.schemas import QuotaObservation
from emergence.storage.capacity import live_claims
from emergence.storage.database import Database
from emergence.storage.gateway_state import request_capacity
from emergence.storage.models import request_events
from emergence.storage.usage_totals import usage_fold_state, usage_sequence
from emergence.telemetry.metrics import InferenceMetrics, render_metrics

# A different kind of damage for each derived table.
DAMAGE = (
    "DELETE FROM request_latest_events",
    "DELETE FROM quota_observation_latest WHERE scope = 0",
    "UPDATE reservation_latest_events SET kind = 'settled'",
    "DELETE FROM request_counts",
    "DELETE FROM usage_sequence WHERE sequence < 4",
    "UPDATE usage_daily_totals SET estimated_cost = '0'",
    "DELETE FROM usage_token_totals",
    "UPDATE usage_fold_state SET folded_through = 999999",
)
DERIVED = (
    "request_latest_events",
    "quota_observation_latest",
    "reservation_latest_events",
    "request_counts",
    "usage_sequence",
    "usage_daily_totals",
    "usage_token_totals",
    "usage_fold_state",
)


async def snapshot(database: Database) -> dict[str, list[tuple[Any, ...]]]:
    async with database.session() as session:
        return {
            table: sorted(
                tuple(row) for row in (await session.execute(text(f"SELECT * FROM {table}"))).all()
            )
            for table in DERIVED
        }


@pytest.mark.anyio
async def test_start_rebuilds_every_derived_table_from_the_record(migrated_path: Path) -> None:
    settings = configuration()

    def handler(request: httpx.Request) -> httpx.Response:
        return answer()

    async with gateway_for(migrated_path, settings, handler) as (_, ledger, database, spool):
        await history(database, ledger)
        # A claim still in flight, and a few polled observations.
        async with database.write() as session:
            await session.execute(
                insert(request_capacity).values(
                    request_id="held",
                    allocated_bytes=1024,
                    input_record_id="held-input",
                    output_record_id="held-output",
                    input_tokens_bound=1,
                    output_tokens_bound=2,
                    created_at=NOW.isoformat(),
                )
            )
            await session.execute(
                insert(request_events),
                [
                    {
                        "request_id": "held",
                        "sequence": 0,
                        "kind": "admitted",
                        "occurred_at": NOW.isoformat(),
                    },
                    {
                        "request_id": "held",
                        "sequence": 1,
                        "kind": "dispatched",
                        "occurred_at": NOW.isoformat(),
                    },
                ],
            )
        for index, remaining in enumerate((5, 3, 3)):
            await ReportingStore(database, spool).append(
                (
                    QuotaObservation(
                        provider="p",
                        resource="requests" if index < 2 else "credits",
                        unit="requests",
                        remaining=Decimal(remaining),
                        observed_at=NOW.replace(minute=index),
                        source="reporting:fixture",
                        status="observed",
                    ),
                ),
                60,
            )
        intact = await snapshot(database)
        assert all(intact[table] for table in DERIVED)

        async with database.write() as session:
            for statement in DAMAGE:
                await session.execute(text(statement))
        # Readiness checks that the tables and their triggers exist, not what they
        # hold, and readers believe what they find.
        assert await database.readiness()
        async with database.session() as session:
            assert await live_claims(session) == ()
            assert not (
                await session.scalars(
                    text(
                        "SELECT request_id FROM reservation_latest_events "
                        "WHERE kind IN ('reserved', 'dispatched', 'ambiguous')"
                    )
                )
            ).all()

    # The next start.
    async with gateway_for(migrated_path, settings, handler) as (gateway, ledger, database, spool):
        rebuilt = await snapshot(database)
        assert all(rebuilt[table] for table in DERIVED)
        async with database.session() as session:
            # Recovery ran too: a dispatched request with no outcome is ambiguous, and
            # still holds its capacity and its funds.
            assert [claim.request_id for claim in await live_claims(session)] == ["held"]
            kept = set(
                await session.scalars(
                    text(
                        "SELECT request_id FROM reservation_latest_events "
                        "WHERE kind IN ('reserved', 'dispatched', 'ambiguous')"
                    )
                )
            )
            found = set(
                await session.scalars(
                    text(
                        "SELECT request_id FROM request_reservations WHERE request_id NOT IN "
                        "(SELECT request_id FROM reservation_events WHERE kind IN "
                        "('settled', 'released'))"
                    )
                )
            )
            assert kept == found and kept
            for table, source in (
                ("request_latest_events", "request_events"),
                ("reservation_latest_events", "reservation_events"),
            ):
                ranked = text(
                    f"SELECT request_id, sequence, kind FROM (SELECT request_id, sequence, kind, "
                    f"row_number() OVER (PARTITION BY request_id ORDER BY sequence DESC) AS rank "
                    f"FROM {source}) WHERE rank = 1"
                )
                kept = await session.execute(
                    text(f"SELECT request_id, sequence, kind FROM {table}")
                )
                assert sorted(tuple(cast(Any, row)) for row in kept) == sorted(
                    tuple(cast(Any, row)) for row in await session.execute(ranked)
                ), table
            counted = await session.execute(
                text("SELECT provider_id, model_id, count(*) FROM requests GROUP BY 1, 2")
            )
            kept = await session.execute(
                text("SELECT provider_id, model_id, total FROM request_counts")
            )
            assert sorted(tuple(cast(Any, row)) for row in kept) == sorted(
                tuple(cast(Any, row)) for row in counted
            )
            for scope, statement in RANKED.items():
                kept = (
                    await session.execute(
                        text(
                            "SELECT scope, provider_id, source, resource, unavailable, id "
                            f"FROM quota_observation_latest WHERE scope = {scope.value}"
                        )
                    )
                ).all()
                assert sorted(tuple(cast(Any, row)) for row in kept) == sorted(
                    tuple(cast(Any, row)) for row in await session.execute(statement)
                )
            numbered = [
                (provider, int(sequence))
                for provider, sequence in await session.execute(
                    select(usage_sequence.c.provider_id, usage_sequence.c.sequence).order_by(
                        usage_sequence.c.provider_id, usage_sequence.c.sequence
                    )
                )
            ]
            counted = [
                (provider, int(total))
                for provider, total in await session.execute(
                    text(
                        "SELECT provider_id, count(*) FROM usage_transactions "
                        "GROUP BY provider_id ORDER BY provider_id"
                    )
                )
            ]
            marks = [
                (provider, int(through))
                for provider, through in await session.execute(
                    select(usage_fold_state.c.provider_id, usage_fold_state.c.folded_through)
                )
            ]
        # Each provider's rows are numbered from one, with none missing, and folded.
        position = 0
        for provider, total in counted:
            assert numbered[position : position + total] == [
                (provider, number) for number in range(1, total + 1)
            ]
            position += total
        assert position == len(numbered)
        assert sorted(marks) == sorted((provider, total) for provider, total in counted)

        # What the readers make of it is what the record says.
        expected = await previous_answer(database, settings, ACCOUNTING_NOW)
        assert (await ledger.balance("p", ACCOUNTING_NOW)).model_dump(mode="json") == expected
        async with httpx.AsyncClient() as client:
            monitor = QuotaMonitor(settings, database, spool, client)
            async with database.session() as session:
                metrics = await previous(session)
            scraped = await render_metrics(gateway, monitor, InferenceMetrics())
        assert reported(scraped) == metrics
