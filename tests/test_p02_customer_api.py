from __future__ import annotations

from dataclasses import replace

from fastapi.testclient import TestClient

from manufacturing_rag.api import create_app
from manufacturing_rag.config import DEFAULT_CONFIG
from manufacturing_rag.customer_service_agent import P02CustomerContext


def test_customer_route_requires_verified_upstream_identity():
    client = TestClient(create_app(config=DEFAULT_CONFIG))

    response = client.post("/p02/customer/answer", json={"question": "这款商品是什么？"})

    assert response.status_code == 401


def test_customer_route_fails_closed_when_commerce_api_missing():
    config = replace(DEFAULT_CONFIG, agent_loop_enabled=True)
    app = create_app(config=config, commerce_provider=None)

    @app.middleware("http")
    async def inject_test_customer(request, call_next):
        if request.url.path.startswith("/p02/customer/"):
            request.state.p02_customer_context = P02CustomerContext(
                customer_ref="synthetic-customer",
                conversation_ref="synthetic-conversation",
                readable_knowledge_workspaces=("product-kb",),
            )
        return await call_next(request)

    with TestClient(app) as client:
        response = client.post("/p02/customer/answer", json={"question": "这款商品是什么？"})

    assert response.status_code == 503
    assert "业务接口" in response.json()["detail"]
