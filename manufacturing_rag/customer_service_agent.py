"""P02 customer service and commerce-assistance Agent over shared RAG."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from manufacturing_rag.agent_runtime import AgentRuntime, AgentTool, FinalValidation, ToolRegistry, ToolResult
from manufacturing_rag.agent_tools import build_knowledge_tools
from manufacturing_rag.query import RuleBasedQueryProcessor
from manufacturing_rag.schemas import HallucinationCheck, RAGResponse, SourceRef


class CommerceDataProvider(Protocol):
    """Adapter to approved product, inventory and order APIs."""

    def lookup_products(self, query: str) -> list[dict[str, Any]]: ...

    def lookup_inventory(self, product_ref: str, variant_ref: str | None) -> dict[str, Any]: ...

    def lookup_order(self, customer_ref: str, order_ref: str) -> dict[str, Any]: ...

    def preview_purchase(self, product_ref: str, variant_ref: str | None, quantity: int) -> dict[str, Any]: ...

    def request_human_handoff(self, customer_ref: str, conversation_ref: str | None, reason: str) -> dict[str, Any]: ...


@dataclass
class CommerceEvidence:
    rows: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class P02CustomerContext:
    customer_ref: str
    conversation_ref: str | None
    readable_knowledge_workspaces: tuple[str, ...]


_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_CN_MOBILE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")


def _validated_fact(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict) or not payload.get("evidence_text") or not payload.get("source_ref"):
        raise ValueError("commerce API facts must include evidence_text and source_ref")
    evidence_text = str(payload["evidence_text"])
    if _EMAIL.search(evidence_text) or _CN_MOBILE.search(evidence_text):
        raise ValueError("commerce API evidence must redact customer contact details")
    allowed_fields = {
        "source_ref", "evidence_text", "product_ref", "variant_ref", "name", "description",
        "price", "currency", "quantity", "availability", "status", "estimated_delivery",
        "order_ref", "preview_id", "total_amount",
    }
    return {key: value for key, value in payload.items() if key in allowed_fields}


def build_customer_service_tools(
    provider: CommerceDataProvider,
    *,
    customer_ref: str,
    conversation_ref: str | None = None,
    evidence: CommerceEvidence | None = None,
) -> list[AgentTool]:
    """Bind read tools to the customer identity resolved by trusted auth code."""
    if not customer_ref:
        raise ValueError("an authenticated customer identity is required")
    evidence_state = evidence or CommerceEvidence()
    shared = {"type": "object", "additionalProperties": False}

    def record_fact(kind: str, payload: dict[str, Any]) -> dict[str, Any]:
        fact = _validated_fact(payload)
        evidence_state.rows.append({"kind": kind, **fact})
        return fact

    def lookup_products(arguments: dict[str, Any]) -> ToolResult:
        rows = provider.lookup_products(arguments["query"])
        facts = [record_fact("product", row) for row in rows]
        if not facts:
            return ToolResult("empty", {"products": []})
        return ToolResult("ok", {"products": facts})

    def lookup_inventory(arguments: dict[str, Any]) -> ToolResult:
        fact = record_fact("inventory", provider.lookup_inventory(
            arguments["product_ref"], arguments.get("variant_ref")
        ))
        return ToolResult("ok", {"inventory": fact})

    def lookup_order(arguments: dict[str, Any]) -> ToolResult:
        fact = record_fact("order", provider.lookup_order(customer_ref, arguments["order_ref"]))
        return ToolResult("ok", {"order": fact})

    def preview_purchase(arguments: dict[str, Any]) -> ToolResult:
        fact = record_fact("purchase_preview", provider.preview_purchase(
            arguments["product_ref"], arguments.get("variant_ref"), arguments["quantity"]
        ))
        return ToolResult(
            "ok",
            {"preview": fact, "requires_customer_confirmation": True, "order_created": False},
        )

    def handoff(arguments: dict[str, Any]) -> ToolResult:
        result = provider.request_human_handoff(customer_ref, conversation_ref, arguments["reason"])
        if not isinstance(result, dict) or not result.get("status"):
            raise ValueError("handoff API returned an invalid result")
        return ToolResult("ok", {"handoff": result})

    return [
        AgentTool("product_lookup", "Search the approved product catalog.", {
            **shared,
            "properties": {"query": {"type": "string", "minLength": 1, "maxLength": 256}},
            "required": ["query"],
        }, lookup_products),
        AgentTool("inventory_lookup", "Read current inventory from the authoritative business API.", {
            **shared,
            "properties": {
                "product_ref": {"type": "string", "minLength": 1, "maxLength": 256},
                "variant_ref": {"type": ["string", "null"], "maxLength": 256},
            },
            "required": ["product_ref"],
        }, lookup_inventory),
        AgentTool("order_lookup", "Read an order belonging to the authenticated customer.", {
            **shared,
            "properties": {"order_ref": {"type": "string", "minLength": 1, "maxLength": 256}},
            "required": ["order_ref"],
        }, lookup_order),
        AgentTool("prepare_purchase", "Prepare a purchase summary. This tool never creates an order.", {
            **shared,
            "properties": {
                "product_ref": {"type": "string", "minLength": 1, "maxLength": 256},
                "variant_ref": {"type": ["string", "null"], "maxLength": 256},
                "quantity": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            "required": ["product_ref", "quantity"],
        }, preview_purchase),
        AgentTool("transfer_to_human", "Request a human service handoff for this authenticated customer.", {
            **shared,
            "properties": {"reason": {"type": "string", "minLength": 1, "maxLength": 500}},
            "required": ["reason"],
        }, handoff),
    ]


def run_customer_service_agent(
    *,
    question: str,
    conversation_context: str,
    customer_ref: str,
    conversation_ref: str | None,
    knowledge_pipeline: Any,
    commerce_provider: CommerceDataProvider,
    on_status: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> RAGResponse:
    """Run P02 with shared RAG plus customer-scoped business tools."""
    safety = knowledge_pipeline.safety_guard.assess_question(question)
    intent = RuleBasedQueryProcessor().classify_intent(question)
    entities = RuleBasedQueryProcessor().extract_entities(question)
    if not safety.allowed:
        return RAGResponse(
            question=question,
            answer="该请求未通过客服安全审核，无法继续处理。",
            intent=intent,
            safety=safety,
            entities=entities,
            hallucination_check=HallucinationCheck(True, [], 1.0),
            notices=[safety.reason],
        )

    knowledge_definitions, knowledge_state = build_knowledge_tools(knowledge_pipeline)
    commerce_evidence = CommerceEvidence()
    registry = ToolRegistry(knowledge_definitions + build_customer_service_tools(
        commerce_provider,
        customer_ref=customer_ref,
        conversation_ref=conversation_ref,
        evidence=commerce_evidence,
    ))
    model = knowledge_pipeline.llm_router
    runtime = AgentRuntime(
        model=model,
        tools=registry,
        system_prompt=(
            "你是面向电商客户的客服与商品交易 Agent。商品知识和售后规则必须使用共享知识库检索并引用依据。"
            "实时价格、库存和订单状态只能调用业务工具查询，不可猜测。购买预览只展示确认摘要，不会创建订单。"
            "订单查询只能处理当前已认证客户的订单。无法解决时可申请人工服务。不要展示员工绩效或内部销售数据。"
        ),
        request_timeout_seconds=getattr(knowledge_pipeline.config, "agent_request_timeout_seconds", 30),
    )
    accepted_check = HallucinationCheck(False, ["未完成来源核验"], 0.0)

    def validate_final(answer: str, state) -> FinalValidation:
        nonlocal accepted_check
        safe_answer = knowledge_pipeline.safety_guard.redact(answer)
        post_safety = knowledge_pipeline.safety_guard.post_audit(safe_answer)
        if not post_safety.allowed:
            return FinalValidation(False, feedback="回复未通过客服安全检查，请移除敏感信息后重试。")
        evidence_texts = [
            str(item.chunk.text)
            for item in knowledge_state.evidence.values()
        ]
        for observation in state.observations:
            data = observation.get("data") if isinstance(observation.get("data"), dict) else {}
            for key in ("products", "inventory", "order", "preview"):
                value = data.get(key)
                values = value if isinstance(value, list) else [value]
                evidence_texts.extend(
                    str(row.get("evidence_text"))
                    for row in values
                    if isinstance(row, dict) and row.get("evidence_text")
                )
        if not evidence_texts:
            return FinalValidation(False, feedback="当前回复没有知识库或业务 API 证据，不能回答具体业务事实。")
        local_check = knowledge_pipeline.llm_router.hallucination_check(safe_answer, evidence_texts)
        if not local_check.passed:
            return FinalValidation(False, feedback="；".join(local_check.issues) or "回复含有未被来源支持的数据。")
        accepted_check = local_check
        return FinalValidation(True, answer=safe_answer, metadata={"safety": post_safety.to_dict()})

    result = runtime.run(
        question,
        conversation_context,
        validate_final=validate_final,
        on_status=on_status,
        cancel_check=cancel_check,
    )
    sources = [item.to_source_ref() for item in knowledge_state.evidence.values()]
    sources.extend(
        SourceRef(
            document_id=str(row["source_ref"]),
            source_path=f"业务 API/{row['kind']}",
            modality="business_api",
            metadata={"source_type": row["kind"]},
        )
        for row in commerce_evidence.rows
    )
    notices = ["P02 客服与商品交易 Agent", "商品、库存与订单事实由受控业务工具返回"]
    if commerce_evidence.rows:
        notices.append("本轮调用了客户范围内的业务数据工具")
    return RAGResponse(
        question=question,
        answer=result.answer,
        intent=intent,
        safety=knowledge_pipeline.safety_guard.post_audit(result.answer),
        entities=entities,
        sources=sources,
        retrieval_confidence=max((source.score or 0.0 for source in sources), default=accepted_check.confidence),
        hallucination_check=accepted_check,
        notices=notices,
    )
