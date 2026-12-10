from __future__ import annotations

import json
from dataclasses import replace

from fastapi.testclient import TestClient

from manufacturing_rag.api import DEFAULT_CONFIG, create_app
from manufacturing_rag.auth.store import AuthStore
from manufacturing_rag.auth.workspace_store import WorkspaceStore
from manufacturing_rag.schemas import DocumentChunk


def test_internal_rag_search_requires_service_token_and_workspace_membership(monkeypatch):
    token = "p03-rag-service-token-with-at-least-32-characters"
    monkeypatch.setenv("P02_RAG_SERVICE_TOKENS_JSON", "{}")
    auth_store = AuthStore("sqlite://", b"p" * 32)
    try:
        admin = auth_store.create_initial_platform_admin("ragadmin", "Admin!2026abc")
        reader, _session, _csrf = auth_store.register("ragreader", "RAG Reader", "RagPass!2026abc")
        outsider, _session, _csrf = auth_store.register("ragoutsider", "RAG Outsider", "Other!2026abc")
        workspace = WorkspaceStore(auth_store).create_workspace(admin["id"], "Sales SOP")
        workspace_id = workspace["id"]
        WorkspaceStore(auth_store).set_member_role(admin["id"], workspace_id, reader["id"], "reader")
        outsider_token = "p03-outsider-token-with-at-least-32-characters"
        monkeypatch.setenv("P02_RAG_SERVICE_TOKENS_JSON", json.dumps({token: {
            "user_id": reader["id"],
            "workspace_ids": [workspace_id],
        }, outsider_token: {
            "user_id": outsider["id"],
            "workspace_ids": [workspace_id],
        }}))
        config = replace(
            DEFAULT_CONFIG,
            vector_store_provider="memory",
            embedding_provider="hash",
            rerank_provider="rule",
            query_classifier_provider="rule",
            query_agent_provider="rule",
            embedding_dimensions=64,
            debug_log_enabled=False,
            redis_enabled=False,
            mysql_enabled=False,
        )
        app = create_app(
            initial_chunks=[DocumentChunk(
                id="sop-size-1",
                text="销售 SOP：回答商品尺寸前先确认 SKU。",
                source="synthetic-sales-sop.md",
                metadata={"workspace_id": workspace_id},
            )],
            config=config,
        )
        app.state.auth_store = auth_store

        with TestClient(app) as client:
            anonymous = client.post("/internal/rag/search", json={
                "workspace_id": workspace_id, "query": "商品尺寸",
            })
            allowed = client.post("/internal/rag/search", headers={
                "Authorization": f"Bearer {token}",
            }, json={"workspace_id": workspace_id, "query": "商品尺寸"})
            outside_scope = client.post("/internal/rag/search", headers={
                "Authorization": f"Bearer {token}",
            }, json={"workspace_id": "campus-default", "query": "商品尺寸"})
            outsider_access = client.post("/internal/rag/search", headers={
                "Authorization": f"Bearer {outsider_token}",
            }, json={"workspace_id": workspace_id, "query": "商品尺寸"})

        assert anonymous.status_code == 401
        assert allowed.status_code == 200
        assert allowed.json()["workspace_id"] == workspace_id
        assert allowed.json()["evidence"]
        assert allowed.json()["evidence"][0]["source_ref"] == "sop-size-1"
        assert outside_scope.status_code == 403
        assert outsider_access.status_code == 403
    finally:
        auth_store.engine.dispose()
