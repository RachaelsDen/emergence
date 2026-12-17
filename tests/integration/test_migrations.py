import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import OperationalError

from emergence.storage.admission_indexes import ADMISSION_INDEXES
from emergence.storage.database import Database
from emergence.storage.latest_events import request_live_index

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
    expected = {name for name, _ in ADMISSION_INDEXES} | {request_live_index.name}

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
