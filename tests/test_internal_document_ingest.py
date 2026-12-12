from dataclasses import replace

from fastapi.testclient import TestClient

from manufacturing_rag.api import DEFAULT_CONFIG, create_app


def test_internal_document_ingest_requires_service_identity(monkeypatch):
    monkeypatch.setenv("P02_RAG_SERVICE_TOKENS_JSON", "{}")
    config = replace(DEFAULT_CONFIG, vector_store_provider="memory", redis_enabled=False,
                     mysql_enabled=False, debug_log_enabled=False)
    app = create_app(config=config)
    with TestClient(app) as client:
        response = client.post("/internal/document/ingest", json={
            "workspace_id": "workspace-a",
            "filename": "manual.pdf",
            "content_base64": "JVBERi0xLjQ=",
        })
    assert response.status_code == 401
