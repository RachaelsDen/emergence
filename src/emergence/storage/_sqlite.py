"""Statement fragments that are specific to SQLite."""

from typing import Final

from sqlalchemy import Text, literal
from sqlalchemy.dialects import sqlite

_DIALECT: Final = sqlite.dialect()


def sqlite_literal(value: str) -> str:
    """Render a fixed string as SQLite's own dialect quotes a string literal.

    Only for values defined in code. A literal in the statement text is sometimes
    required: SQLite proves nothing about a partial index from a bound parameter,
    and a trigger body cannot take one.
    """
    return str(
        literal(value, Text).compile(dialect=_DIALECT, compile_kwargs={"literal_binds": True})
    )
