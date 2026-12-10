"""Rename the legacy default workspace without changing its stable ID."""

from sqlalchemy import text
from sqlalchemy.engine import Connection


def upgrade(connection: Connection) -> None:
    connection.execute(
        text(
            "UPDATE auth_workspaces "
            "SET name = :new_name "
            "WHERE general_marker = :marker AND name = :legacy_name"
        ),
        {"new_name": "通用知识库", "marker": "general", "legacy_name": "校园知识库"},
    )
