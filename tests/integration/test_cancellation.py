"""A task cancelled inside a database statement must neither commit nor leave an orphan behind."""

import asyncio
from pathlib import Path
from typing import Any

import pytest
from aiosqlite.core import Cursor
from anyio import CancelScope, Event, create_task_group, sleep
from sqlalchemy import select, text
from test_migrations import migrated_path as migrated_path

from emergence.storage.database import Database
from emergence.storage.models import providers

INSERT = "INSERT INTO providers VALUES ('cancelled', 'zai')"


class PausedStatement:
    """Hold one matching statement inside the driver until released."""

    def __init__(self, statement: str) -> None:
        self.statement = statement
        self.entered = Event()
        self.release = Event()
        self._execute = Cursor.execute

    def __enter__(self) -> "PausedStatement":
        statement, entered, release, execute = (
            self.statement,
            self.entered,
            self.release,
            self._execute,
        )

        async def paused(cursor: Cursor, *args: Any, **kwargs: Any) -> Cursor:
            if statement in str(args[0] if args else kwargs.get("sql")):
                entered.set()
                await release.wait()
            return await execute(cursor, *args, **kwargs)

        Cursor.execute = paused  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc: object) -> None:
        Cursor.execute = self._execute  # type: ignore[method-assign]


def orphaned_driver_closes() -> list[asyncio.Task[Any]]:
    """Driver close tasks that outlived their unit; anyio's own runner task is not one."""
    return [
        task for task in asyncio.all_tasks() if "_terminate_graceful_close" in repr(task.get_coro())
    ]


@pytest.mark.anyio
async def test_cancellation_inside_a_statement_rolls_back_and_leaves_no_orphan(
    migrated_path: Path,
) -> None:
    scope = CancelScope()
    async with Database(migrated_path) as database:
        with PausedStatement(INSERT) as pause:

            async def write() -> None:
                with scope:
                    async with database.write() as session:
                        await session.execute(text(INSERT))

            async with create_task_group() as tasks:
                tasks.start_soon(write)
                await pause.entered.wait()
                scope.cancel()
                # Cancellation is re-delivered while the driver is still inside the statement.
                await sleep(0.3)
                pause.release.set()

        # The driver's own shielded close would otherwise outlive the request as a stray task.
        assert orphaned_driver_closes() == []
        async with database.session() as session:
            assert await session.scalar(select(providers.c.id)) is None


@pytest.mark.anyio
async def test_cancellation_inside_a_read_statement_ends_the_unit_before_returning(
    migrated_path: Path,
) -> None:
    scope = CancelScope()
    resumed: list[str] = []
    async with Database(migrated_path) as database:
        with PausedStatement("SELECT") as pause:

            async def read() -> None:
                with scope:
                    async with database.session() as session:
                        await session.execute(select(providers.c.id))
                    resumed.append("after the unit")

            async with create_task_group() as tasks:
                tasks.start_soon(read)
                await pause.entered.wait()
                scope.cancel()
                await sleep(0.3)
                pause.release.set()

        # The statement finishes, then the caller sees the cancellation before resuming.
        assert resumed == []
        assert orphaned_driver_closes() == []
