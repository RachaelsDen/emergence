import asyncio
import sqlite3
from contextlib import closing
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from emergence.storage.admission_indexes import ADMISSION_INDEXES
from emergence.storage.audit_index import AUDIT_INDEX
from emergence.storage.database import Database
from emergence.storage.latest_events import request_live_index
from emergence.storage.usage_totals import active_holds, reservation_hold_index

PROJECT = Path(__file__).resolve().parents[2]


@pytest.fixture
def migrated_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "new core #1.sqlite3"
    monkeypatch.setenv("EMERGENCE_DATABASE_PATH", str(path))
    command.upgrade(Config(str(PROJECT / "alembic.ini")), "head")
    return path


@pytest.mark.anyio
async def test_readiness_does_not_create_a_missing_database(tmp_path: Path) -> None:
    path = tmp_path / "missing.sqlite3"
    async with Database(path) as database:
        assert not await database.readiness()
    assert not path.exists()


@pytest.mark.anyio
async def test_wal_allows_writes_with_a_reader_and_is_required_for_readiness(
    migrated_path: Path,
) -> None:
    statement = text("SELECT count(*) FROM providers")
    async with Database(migrated_path) as database:
        async with database.session() as reader:
            assert await reader.scalar(statement) == 0
            async with database.write() as writer:
                await writer.execute(text("INSERT INTO providers VALUES ('new', 'openai')"))
            assert await reader.scalar(statement) == 0
        with closing(sqlite3.connect(migrated_path)) as connection:
            assert connection.execute("PRAGMA journal_mode = DELETE").fetchone() == ("delete",)
        assert not await database.readiness()
        command.upgrade(Config(str(PROJECT / "alembic.ini")), "head")
        assert await database.readiness()
        async with database.session() as session:
            assert await session.scalar(statement) == 1


@pytest.mark.anyio
@pytest.mark.parametrize(
    "damage",
    [
        "missing_version",
        "stale_version",
        "missing_trigger",
        "missing_gateway_trigger",
        "missing_archive_trigger",
        "missing_latest_events_trigger",
        "missing_observation_trigger",
        "missing_applicable_trigger",
        "missing_usage_trigger",
        "missing_reservation_trigger",
        "missing_request_trigger",
    ],
)
async def test_readiness_rejects_unusable_schema(migrated_path: Path, damage: str) -> None:
    commands = {
        "missing_version": "DROP TABLE alembic_version",
        "stale_version": "UPDATE alembic_version SET version_num = 'predecessor'",
        "missing_trigger": "DROP TRIGGER reservation_events_no_update",
        "missing_gateway_trigger": "DROP TRIGGER request_capacity_no_update",
        "missing_archive_trigger": "DROP TRIGGER archive_destination_no_update",
        "missing_latest_events_trigger": "DROP TRIGGER request_events_track_latest",
        "missing_observation_trigger": "DROP TRIGGER quota_observations_track_latest",
        "missing_applicable_trigger": "DROP TRIGGER quota_observations_track_applicable",
        "missing_usage_trigger": "DROP TRIGGER usage_transactions_sequence",
        "missing_reservation_trigger": "DROP TRIGGER reservation_events_track_latest",
        "missing_request_trigger": "DROP TRIGGER requests_count",
    }
    async with Database(migrated_path) as database:
        assert await database.readiness()
        async with database.write() as session:
            connection = await session.connection()
            await connection.exec_driver_sql(commands[damage])
        assert not await database.readiness()


def test_upgrade_rolls_back_ddl_when_existing_schema_conflicts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "conflict.sqlite3"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE requests (preexisting TEXT)")
        connection.execute("INSERT INTO requests VALUES ('keep me')")
    monkeypatch.setenv("EMERGENCE_DATABASE_PATH", str(path))

    with pytest.raises(OperationalError, match="already exists"):
        command.upgrade(Config(str(PROJECT / "alembic.ini")), "head")

    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT name FROM sqlite_schema").fetchall() == [("requests",)]
        assert connection.execute("SELECT preexisting FROM requests").fetchall() == [("keep me",)]


def test_gateway_upgrade_preserves_initial_data_and_protects_account_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "upgrade.sqlite3"
    monkeypatch.setenv("EMERGENCE_DATABASE_PATH", str(path))
    config = Config(str(PROJECT / "alembic.ini"))
    command.upgrade(config, "0001_operational_state")
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("INSERT INTO providers VALUES ('existing', 'openai')")
    command.upgrade(config, "head")
    with closing(sqlite3.connect(path)) as connection, connection:
        assert connection.execute("SELECT id, kind FROM providers").fetchall() == [
            ("existing", "openai")
        ]
        connection.execute(
            "INSERT INTO provider_accounts VALUES ('existing', 'original-org', 'original-project')"
        )
        with pytest.raises(sqlite3.IntegrityError, match="append-only authority"):
            connection.execute("UPDATE provider_accounts SET organization = 'different-org'")
        assert connection.execute(
            "SELECT organization, project FROM provider_accounts"
        ).fetchall() == [("original-org", "original-project")]


def test_archive_destination_upgrade_binds_existing_acknowledgements_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "destination.sqlite3"
    monkeypatch.setenv("EMERGENCE_DATABASE_PATH", str(path))
    config = Config(str(PROJECT / "alembic.ini"))
    record, digest = "a" * 64, "b" * 64
    command.upgrade(config, "0002_gateway_state")
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(f"INSERT INTO archive_references VALUES ('{record}', '{digest}', 10)")
        connection.execute(f"INSERT INTO archive_outbox VALUES ('{record}', 'archived')")
    command.upgrade(config, "head")
    with closing(sqlite3.connect(path)) as connection, connection:
        assert connection.execute("SELECT record_id, state FROM archive_outbox").fetchall() == [
            (record, "archived")
        ]
        # Records acknowledged before the revision are bound to the first of them.
        assert connection.execute(
            "SELECT singleton, record_id, checksum, size_bytes FROM archive_destination"
        ).fetchall() == [(1, record, digest, 10)]
        for values in (
            (1, record, digest, 10),
            (1, record, "c" * 64, 10),
            (1, "d" * 64, "c" * 64, 10),
        ):
            with pytest.raises(sqlite3.IntegrityError, match="append-only authority"):
                connection.execute(f"INSERT OR REPLACE INTO archive_destination VALUES {values}")


def test_admission_indexes_exist_after_upgrade_and_survive_a_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "indexes.sqlite3"
    monkeypatch.setenv("EMERGENCE_DATABASE_PATH", str(path))
    config = Config(str(PROJECT / "alembic.ini"))
    expected = {name for name, _ in ADMISSION_INDEXES} | {
        request_live_index.name,
        reservation_hold_index.name,
        AUDIT_INDEX[0],
    }

    def present() -> set[str]:
        with closing(sqlite3.connect(path)) as connection:
            rows = connection.execute(
                "SELECT name FROM sqlite_schema WHERE type = 'index' AND name LIKE 'ix_%'"
            )
            return {name for (name,) in rows}

    command.upgrade(config, "head")
    assert present() == expected
    command.downgrade(config, "0004_admission_indexes")
    assert present() == {name for name, _ in ADMISSION_INDEXES}
    command.downgrade(config, "0003_archive_destination")
    assert present() == set()
    command.upgrade(config, "head")
    assert present() == expected


def test_latest_events_upgrade_fills_the_table_from_history_and_tracks_new_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "latest-events.sqlite3"
    monkeypatch.setenv("EMERGENCE_DATABASE_PATH", str(path))
    config = Config(str(PROJECT / "alembic.ini"))
    event = (
        "INSERT INTO request_events (request_id, sequence, kind, occurred_at) VALUES (?, ?, ?, ?)"
    )

    def latest() -> list[tuple[Any, ...]]:
        with closing(sqlite3.connect(path)) as connection:
            return connection.execute(
                "SELECT request_id, sequence, kind FROM request_latest_events ORDER BY request_id"
            ).fetchall()

    def append(*events: tuple[str, int, str]) -> None:
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.executemany(
                event, [(r, s, k, "2026-11-20T00:00:00+00:00") for r, s, k in events]
            )

    command.upgrade(config, "0004_admission_indexes")
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("INSERT INTO providers VALUES ('p', 'openai')")
        connection.execute("INSERT INTO models VALUES ('p', 'm', 'upstream-m')")
        connection.executemany(
            "INSERT INTO requests VALUES (?, 'fixture', ?, ?, 'p', 'm', NULL, NULL, "
            "'2026-11-20T00:00:00+00:00')",
            [(identity, identity, "a" * 64) for identity in ("finished", "in-flight")],
        )
    append(
        ("finished", 0, "admitted"),
        ("finished", 2, "completed"),
        ("finished", 1, "dispatched"),
        ("in-flight", 0, "admitted"),
    )
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute(
            "SELECT count(*) FROM sqlite_schema WHERE name = 'request_latest_events'"
        ).fetchone() == (0,)
    command.upgrade(config, "head")
    # History written before the revision is filled in once, highest sequence first.
    assert latest() == [("finished", 2, "completed"), ("in-flight", 0, "admitted")]
    # Events appended afterwards are tracked by the trigger alone.
    append(("in-flight", 1, "dispatched"))
    assert latest() == [("finished", 2, "completed"), ("in-flight", 1, "dispatched")]
    command.downgrade(config, "0004_admission_indexes")
    with closing(sqlite3.connect(path)) as connection:
        assert (
            connection.execute(
                "SELECT name FROM sqlite_schema WHERE name IN "
                "('request_latest_events', 'request_events_track_latest', "
                f"'{request_live_index.name}')"
            ).fetchall()
            == []
        )
    # The event history is untouched and suffices to rebuild the table.
    append(("in-flight", 2, "ambiguous"))
    command.upgrade(config, "head")
    assert latest() == [("finished", 2, "completed"), ("in-flight", 2, "ambiguous")]
    # A dropped trigger leaves the table stale and readiness false. Rebuilding by
    # downgrade and upgrade must not depend on the object that went missing.
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("DROP TRIGGER request_events_track_latest")
    append(("finished", 3, "ambiguous"))
    assert latest() == [("finished", 2, "completed"), ("in-flight", 2, "ambiguous")]
    command.downgrade(config, "0004_admission_indexes")
    command.upgrade(config, "head")
    assert latest() == [("finished", 3, "ambiguous"), ("in-flight", 2, "ambiguous")]


def test_observation_latest_upgrade_fills_the_table_from_history_and_tracks_new_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "observation-latest.sqlite3"
    monkeypatch.setenv("EMERGENCE_DATABASE_PATH", str(path))
    config = Config(str(PROJECT / "alembic.ini"))
    statement = (
        "INSERT INTO quota_observations (provider_id, resource, unit, remaining, observed_at, "
        "source, status) VALUES (?, ?, 'requests', ?, ?, ?, ?)"
    )

    def latest() -> list[tuple[Any, ...]]:
        with closing(sqlite3.connect(path)) as connection:
            return connection.execute(
                "SELECT scope, provider_id, source, resource, unavailable, id "
                "FROM quota_observation_latest "
                "ORDER BY scope, provider_id, source, resource, unavailable"
            ).fetchall()

    def append(*observations: tuple[str, str, str | None, str, str, str]) -> None:
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.executemany(statement, observations)

    command.upgrade(config, "0005_request_latest_events")
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("INSERT INTO providers VALUES ('p', 'openai')")
    early, on_time, later = (
        "2026-11-01T00:00:00+00:00",
        "2026-11-20T00:00:00+00:00",
        "2026-11-21T00:00:00+00:00",
    )
    # An older observation appended after a newer one: identifiers 3 and 4.
    append(
        ("p", "requests", "5", on_time, "reporting:fixture", "observed"),
        ("p", "requests", None, later, "reporting:fixture", "unavailable"),
        ("p", "credits", "0", on_time, "reporting:fixture", "verified"),
        ("p", "credits", "9", early, "reporting:fixture", "verified"),
        ("p", "inference", "1", on_time, "operator", "observed"),
    )
    filled = [
        (0, "p", "", "credits", 0, 3),
        (0, "p", "", "inference", 0, 5),
        (0, "p", "", "requests", 0, 2),
        # Only observations that count as capacity compete in this scope.
        (1, "p", "", "credits", 0, 3),
        (1, "p", "", "inference", 0, 5),
        (1, "p", "", "requests", 0, 1),
        (2, "p", "operator", "inference", 0, 5),
        (2, "p", "reporting:fixture", "credits", 0, 3),
        (2, "p", "reporting:fixture", "requests", 0, 1),
        (2, "p", "reporting:fixture", "requests", 1, 2),
    ]
    command.upgrade(config, "head")
    assert latest() == filled
    # Appending afterwards is tracked by the triggers alone, in every scope.
    append(("p", "requests", "2", "2026-11-22T00:00:00+00:00", "reporting:fixture", "observed"))
    tracked = [
        (row[0], row[1], row[2], row[3], row[4], 6) if row[3] == "requests" and row[4] == 0 else row
        for row in filled
    ]
    assert latest() == tracked
    command.downgrade(config, "0005_request_latest_events")
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute(
            "SELECT count(*) FROM sqlite_schema WHERE name IN "
            "('quota_observation_latest', 'quota_observations_track_latest', "
            "'quota_observations_track_applicable')"
        ).fetchone() == (0,)
    # The observations are untouched and suffice to rebuild the table.
    command.upgrade(config, "head")
    assert latest() == tracked


def test_usage_totals_upgrade_numbers_existing_rows_per_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "usage-totals.sqlite3"
    monkeypatch.setenv("EMERGENCE_DATABASE_PATH", str(path))
    config = Config(str(PROJECT / "alembic.ini"))
    statement = (
        "INSERT INTO usage_transactions (id, reconciliation_id, provider_id, currency, "
        "occurred_at) VALUES (?, ?, ?, 'USD', '2026-11-20T00:00:00.000000+00:00')"
    )

    def numbered() -> list[tuple[Any, ...]]:
        with closing(sqlite3.connect(path)) as connection:
            return connection.execute(
                "SELECT provider_id, sequence, usage_id FROM usage_sequence "
                "ORDER BY provider_id, sequence"
            ).fetchall()

    command.upgrade(config, "0006_observation_latest")
    with closing(sqlite3.connect(path)) as connection, connection:
        for provider in ("p", "q"):
            connection.execute("INSERT INTO providers VALUES (?, 'openai')", (provider,))
        for identity in ("first", "second", "third"):
            connection.execute(statement, (identity, identity, "p"))
        connection.execute(statement, ("elsewhere", "elsewhere", "q"))
    command.upgrade(config, "head")
    # Rows that predate the sequence are numbered in insertion order, each provider apart.
    assert numbered() == [
        ("p", 1, "first"),
        ("p", 2, "second"),
        ("p", 3, "third"),
        ("q", 1, "elsewhere"),
    ]
    with closing(sqlite3.connect(path)) as connection:
        # The upgrade folded each provider's history itself: nothing is left for the
        # first start to catch up.
        assert connection.execute(
            "SELECT provider_id, folded_through FROM usage_fold_state ORDER BY provider_id"
        ).fetchall() == [("p", 3), ("q", 1)]
    # From here on the trigger numbers each append, whichever code path wrote it.
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(statement, ("fourth", "fourth", "p"))
        connection.execute(statement, ("later", "later", "q"))
    assert ("p", 4, "fourth") in numbered() and ("q", 2, "later") in numbered()
    command.downgrade(config, "0006_observation_latest")
    with closing(sqlite3.connect(path)) as connection:
        names = (
            "'usage_sequence', 'usage_fold_state', 'usage_daily_totals', "
            "'reservation_latest_events', 'usage_transactions_sequence', "
            "'reservation_events_track_latest', 'ix_reservation_latest_events_open', "
            "'request_counts', 'usage_token_totals', 'requests_count', "
            "'ix_audit_events_action'"
        )
        assert connection.execute(
            f"SELECT count(*) FROM sqlite_schema WHERE name IN ({names})"
        ).fetchone() == (0,)
    command.upgrade(config, "head")
    assert ("p", 4, "fourth") in numbered() and ("q", 2, "later") in numbered()


def test_counters_upgrade_counts_existing_requests_and_folds_every_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "counters.sqlite3"
    monkeypatch.setenv("EMERGENCE_DATABASE_PATH", str(path))
    config = Config(str(PROJECT / "alembic.ini"))
    charge = (
        "INSERT INTO usage_transactions (id, reconciliation_id, request_id, provider_id, model_id, "
        "currency, input_tokens, output_tokens, occurred_at) VALUES (?, ?, ?, ?, ?, 'USD', ?, ?, "
        "'2026-11-20T00:00:00.000000+00:00')"
    )

    def rows(statement: str) -> list[tuple[Any, ...]]:
        with closing(sqlite3.connect(path)) as connection:
            return connection.execute(statement).fetchall()

    command.upgrade(config, "0008_audit_index")
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("INSERT INTO providers VALUES ('p', 'openai')")
        connection.execute("INSERT INTO models VALUES ('p', 'm', 'upstream-m')")
        for index in range(3):
            connection.execute(
                "INSERT INTO requests VALUES (?, 's', ?, ?, 'p', 'm', NULL, NULL, 't')",
                (f"r{index}", f"r{index}", "a" * 64),
            )
        for index, tokens in enumerate((5, 7)):
            connection.execute(charge, (f"u{index}", f"u{index}", f"r{index}", "p", "m", tokens, 1))
        # A database that had already folded its usage at revision 0007.
        connection.execute("UPDATE usage_fold_state SET folded_through = 2 WHERE provider_id = 'p'")
    command.upgrade(config, "head")
    assert rows("SELECT provider_id, model_id, total FROM request_counts") == [("p", "m", 3)]
    assert rows(
        "SELECT provider_id, model_id, request_usage, input_tokens, output_tokens "
        "FROM usage_token_totals"
    ) == [("p", "m", 1, "12", "2")]
    # The upgrade folded the history itself: the first start has nothing to catch up.
    assert rows("SELECT provider_id, folded_through FROM usage_fold_state") == [("p", 2)]
    # From here on each request is counted as it is admitted.
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "INSERT INTO requests VALUES ('later', 's', 'later', '"
            + "a" * 64
            + "', 'p', 'm', NULL, NULL, 't')"
        )
    assert rows("SELECT total FROM request_counts") == [(4,)]
    command.downgrade(config, "0008_audit_index")
    assert rows(
        "SELECT count(*) FROM sqlite_schema WHERE name IN "
        "('request_counts', 'usage_token_totals', 'requests_count')"
    ) == [(0,)]
    command.upgrade(config, "head")
    assert rows("SELECT total FROM request_counts") == [(4,)]


def test_upgrade_keeps_the_holds_that_were_open_at_the_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Revision 0007 replaces a scan of every hold with a kept table. A hold that was
    open before the upgrade must be in that table, or the balance forgets it."""
    path = tmp_path / "open-holds.sqlite3"
    monkeypatch.setenv("EMERGENCE_DATABASE_PATH", str(path))
    config = Config(str(PROJECT / "alembic.ini"))
    command.upgrade(config, "0006_observation_latest")
    when = "2026-11-20T00:00:00.000000+00:00"
    lifetimes = (
        ("reserved",),
        ("reserved", "dispatched"),
        ("reserved", "settled"),
        ("reserved", "released"),
        ("reserved", "dispatched", "ambiguous"),
    )
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("INSERT INTO providers VALUES ('p', 'openai')")
        connection.execute("INSERT INTO models VALUES ('p', 'm', 'upstream')")
        connection.execute(
            "INSERT INTO budget_periods VALUES ('b', 'p', 'USD', "
            "'2026-11-01T00:00:00.000000+00:00', '2026-12-01T00:00:00.000000+00:00', "
            "'UTC', '100')"
        )
        connection.execute(
            "INSERT INTO price_versions VALUES "
            "('v', 'p', 'm', '2026-01-01T00:00:00.000000+00:00', 'USD')"
        )
        for index, kinds in enumerate(lifetimes):
            identity = f"hold-{index}"
            connection.execute(
                "INSERT INTO requests VALUES (?, 's', ?, ?, 'p', 'm', NULL, NULL, 't')",
                (identity, identity, "a" * 64),
            )
            connection.execute(
                "INSERT INTO request_reservations VALUES (?, 'p', 'm', 'USD', 'b', 'v', ?, ?)",
                (identity, f"{index + 1}.00", when),
            )
            for sequence, kind in enumerate(kinds):
                settled = identity if kind == "settled" else None
                usage = f"usage-{index}" if kind == "settled" else None
                if usage is not None:
                    connection.execute(
                        "INSERT INTO usage_transactions (id, reconciliation_id, request_id, "
                        "provider_id, model_id, budget_period_id, currency, occurred_at) "
                        "VALUES (?, ?, ?, 'p', 'm', 'b', 'USD', ?)",
                        (usage, usage, identity, when),
                    )
                connection.execute(
                    "INSERT INTO reservation_events (request_id, sequence, kind, "
                    "settled_request_id, usage_transaction_id, occurred_at) "
                    "VALUES (?, ?, ?, ?, ?, 't')",
                    (identity, sequence, kind, settled, usage),
                )

    async def open_holds() -> set[tuple[str, Decimal]]:
        async with Database(path) as database, database.session() as session:
            return set(await active_holds(session, "p", None))

    command.upgrade(config, "head")
    with closing(sqlite3.connect(path)) as connection:
        kept = sorted(
            connection.execute(
                "SELECT request_id, sequence, kind FROM reservation_latest_events"
            ).fetchall()
        )
    assert kept == [
        ("hold-0", 0, "reserved"),
        ("hold-1", 1, "dispatched"),
        ("hold-2", 1, "settled"),
        ("hold-3", 1, "released"),
        ("hold-4", 2, "ambiguous"),
    ]
    assert asyncio.run(open_holds()) == {
        ("b", Decimal("1.00")),
        ("b", Decimal("2.00")),
        ("b", Decimal("5.00")),
    }
