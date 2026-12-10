from __future__ import annotations

from sqlalchemy import create_engine, inspect, text

from manufacturing_rag.auth.migrations.v0004_workspace_deletion_state import upgrade
from manufacturing_rag.auth.migrations.v0005_general_workspace_name import upgrade as rename_general_workspace


def test_workspace_deletion_migration_adds_default_false_column():
    engine = create_engine("sqlite://")
    try:
        with engine.begin() as connection:
            connection.execute(text("CREATE TABLE auth_workspaces (id VARCHAR(36) PRIMARY KEY)"))
            upgrade(connection)

            columns = {column["name"]: column for column in inspect(connection).get_columns("auth_workspaces")}
            assert "deletion_in_progress" in columns

            connection.execute(text("INSERT INTO auth_workspaces (id) VALUES ('existing-workspace')"))
            deletion_state = connection.scalar(
                text("SELECT deletion_in_progress FROM auth_workspaces WHERE id = 'existing-workspace'")
            )
            assert deletion_state in (False, 0)
    finally:
        engine.dispose()


def test_general_workspace_name_migration_keeps_its_id_and_only_renames_default():
    engine = create_engine("sqlite://")
    try:
        with engine.begin() as connection:
            connection.execute(
                text(
                    "CREATE TABLE auth_workspaces "
                    "(id VARCHAR(36) PRIMARY KEY, name VARCHAR(100), general_marker VARCHAR(20))"
                )
            )
            connection.execute(
                text(
                    "INSERT INTO auth_workspaces (id, name, general_marker) VALUES "
                    "('campus-default', '校园知识库', 'general'), "
                    "('custom-workspace', '校园知识库', NULL)"
                )
            )

            rename_general_workspace(connection)

            rows = connection.execute(
                text("SELECT id, name FROM auth_workspaces ORDER BY id")
            ).all()
            assert rows == [("campus-default", "通用知识库"), ("custom-workspace", "校园知识库")]
    finally:
        engine.dispose()
