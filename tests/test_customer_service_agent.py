from __future__ import annotations

import json

from manufacturing_rag.customer_service_agent import build_customer_service_tools, run_customer_service_agent
from manufacturing_rag.agent_runtime import ToolRegistry
from manufacturing_rag.schemas import HallucinationCheck, SafetyResult


class FakeCommerceProvider:
    def __init__(self):
        self.order_customer_ref = None
        self.created_orders = 0

    def lookup_products(self, query):
        return [{"product_ref": "sku-1", "name": "合成商品", "evidence_text": "合成商品 SKU-1", "source_ref": "catalog:test"}]

    def lookup_inventory(self, product_ref, variant_ref):
        return {"product_ref": product_ref, "quantity": 2, "evidence_text": "SKU-1 当前库存为 2 件", "source_ref": "inventory:test"}

    def lookup_order(self, customer_ref, order_ref):
        self.order_customer_ref = customer_ref
        return {"order_ref": order_ref, "status": "shipped", "evidence_text": "订单 order-1 状态为已发货", "source_ref": "orders:test"}

    def preview_purchase(self, product_ref, variant_ref, quantity):
        return {"product_ref": product_ref, "quantity": quantity, "evidence_text": "仅为购买预览，尚未创建订单", "source_ref": "checkout-preview:test"}

    def request_human_handoff(self, customer_ref, conversation_ref, reason):
        return {"status": "queued", "ticket_ref": "ticket:test"}


class ScriptedModel:
    def __init__(self, decisions):
        self.decisions = list(decisions)

    def decide_agent_action(self, messages, tools, timeout_seconds=None):
        return self.decisions.pop(0)

    def hallucination_check(self, answer, source_texts):
        return HallucinationCheck(True, [], 0.99)


class SafeGuard:
    def assess_question(self, question):
        return SafetyResult(True, "low")

    def redact(self, answer):
        return answer

    def post_audit(self, answer):
        return SafetyResult(True, "low")


class FakeKnowledgePipeline:
    def __init__(self, model):
        self.llm_router = model
        self.safety_guard = SafeGuard()
        self.config = type("Config", (), {"agent_request_timeout_seconds": 10})()

    def search_knowledge(self, query, rerank_rules=None):
        return []


def _call(name, arguments):
    return {
        "tool_calls": [{
            "id": "call-1",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
        }]
    }


def test_customer_order_lookup_is_bound_to_authenticated_customer():
    provider = FakeCommerceProvider()
    model = ScriptedModel([_call("order_lookup", {"order_ref": "order-1"}), {"content": "你的订单状态为已发货。"}])
    pipeline = FakeKnowledgePipeline(model)

    response = run_customer_service_agent(
        question="我的订单到哪了？",
        conversation_context="",
        customer_ref="authenticated-customer-7",
        conversation_ref="conversation-1",
        knowledge_pipeline=pipeline,
        commerce_provider=provider,
    )

    assert provider.order_customer_ref == "authenticated-customer-7"
    assert response.answer == "你的订单状态为已发货。"
    assert response.hallucination_check.passed
    assert response.sources[0].document_id == "orders:test"


def test_purchase_tool_only_prepares_a_preview():
    provider = FakeCommerceProvider()
    tools = build_customer_service_tools(provider, customer_ref="authenticated-customer-7")
    preview_tool = next(tool for tool in tools if tool.name == "prepare_purchase")

    result = preview_tool.handler({"product_ref": "sku-1", "quantity": 1})

    assert result.data["requires_customer_confirmation"] is True
    assert result.data["order_created"] is False
    assert provider.created_orders == 0


def test_commerce_tools_reject_unredacted_contact_details():
    provider = FakeCommerceProvider()
    provider.lookup_products = lambda _query: [{
        "product_ref": "sku-1",
        "evidence_text": "请联系 alice@example.com",
        "source_ref": "catalog:test",
    }]
    registry = ToolRegistry(build_customer_service_tools(provider, customer_ref="authenticated-customer-7"))

    result = registry.execute("product_lookup", {"query": "商品"})

    assert result.status == "error"
    assert result.error["retryable"] is True
