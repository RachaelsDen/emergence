"""Revision 0003 additions; earlier schema snapshots remain unchanged."""

from typing import Final

from sqlalchemy import CheckConstraint, Column, ForeignKey, Integer, MetaData, Table, Text

from ._schema_types import hex_digest
from .models import archive_references

metadata: Final = MetaData()
SCHEMA_HEAD: Final = "0003_archive_destination"

# The first record verified on the archive destination. Recovery trusts prior
# acknowledgements only while the configured archive still holds this record.
archive_destination: Final = Table(
    "archive_destination",
    metadata,
    Column("singleton", Integer, primary_key=True, nullable=False),
    Column("record_id", Text, ForeignKey(archive_references.c.record_id), nullable=False),
    Column("checksum", Text, nullable=False),
    Column("size_bytes", Integer, nullable=False),
    CheckConstraint("singleton = 1"),
    CheckConstraint("typeof(size_bytes) = 'integer' AND size_bytes > 0"),
    hex_digest("checksum"),
)

AUTHORITY_TABLES: Final = (archive_destination,)
