"""LangGraph workflow xét duyệt hoàn tiền E-commerce với Human-in-the-Loop.

Luồng:
    ticket data -> evaluate_customer -> route_action (hard rule + confidence)
        -> execute_low_risk_action  (auto execute)
        -> execute_high_risk_action (INTERRUPT BEFORE -> human review -> resume)

Graph được compile với MemorySaver() nên state không bị mất trong lúc chờ người duyệt.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, TypedDict

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from models import AgentProposal, AuditEntry, append_audit_entry

load_dotenv()  # đọc OPENAI_API_KEY từ .env (file này KHÔNG được commit)

# ---------------------------------------------------------------------------
# Policy configuration
# ---------------------------------------------------------------------------

AGENT_ID = "refund-approval-agent"

#: Ngưỡng confidence để được phép auto-execute.
CONFIDENCE_THRESHOLD = 0.85

#: Hard policy rule: các action này LUÔN phải qua human review, bất kể confidence.
HARD_RULE_ACTIONS = {"manual_review"}

#: Các action được coi là low-risk (chỉ auto-execute khi confidence đủ cao).
LOW_RISK_ACTIONS = {"auto_refund", "reject_refund"}

#: Model dùng cho agent thật. Nếu không có OPENAI_API_KEY -> tự fallback sang mock.
LLM_MODEL = os.getenv("HITL_LLM_MODEL", "gpt-4o-mini")


# ---------------------------------------------------------------------------
# Bước 1 - GraphState (persistent state đi xuyên suốt workflow)
# ---------------------------------------------------------------------------


class GraphState(TypedDict, total=False):
    # 5 field bắt buộc theo yêu cầu Lab
    ticket_id: str
    proposed_action: str
    confidence_score: float
    reasoning: str
    human_decision: Optional[str]

    # Field hỗ trợ cho execution / audit / chức năng Edit
    ticket_data: Dict[str, Any]
    use_llm: bool  # True -> gọi OpenAI thật; False -> mock agent deterministic
    agent_source: str  # "llm:<model>" hoặc "mock"
    action_amount: Optional[float]
    original_action: Optional[str]
    original_amount: Optional[float]
    raw_confidence: float
    reviewer_id: Optional[str]
    route: str
    executed: bool
    execution_result: str


# ---------------------------------------------------------------------------
# Mock Ticket database
# ---------------------------------------------------------------------------

TICKET_DB: Dict[str, Dict[str, Any]] = {
    "TICK001": {
        "customer_name": "Nguyen Van A",
        "order_value": 1_500_000,
        "refund_reason": "Sản phẩm bị lỗi kỹ thuật, bật không lên nguồn.",
        "fraud_score": 0.1,
        "has_video_proof": True,
        "customer_tier": "VIP",
    },
    "TICK002": {
        "customer_name": "Tran Thi B",
        "order_value": 300_000,
        "refund_reason": "Giao nhầm màu sản phẩm.",
        "fraud_score": 0.05,
        "has_video_proof": True,
        "customer_tier": "Normal",
    },
    "TICK003": {
        "customer_name": "Le Van C",
        "order_value": 800_000,
        "refund_reason": "Hàng giả, hàng nhái.",
        "fraud_score": 0.4,
        "has_video_proof": False, # -> confidence bị phạt
        "customer_tier": "Normal",
    },
    "TICK004": {
        "customer_name": "Pham Thi D",
        "order_value": 500_000,
        "refund_reason": "Không nhận được hàng nhưng app báo đã giao.",
        "fraud_score": 0.9, # Rủi ro gian lận cao
        "has_video_proof": False,
        "customer_tier": "Normal",
    },
}

HIGH_VALUE_ORDER = 1_000_000


# ---------------------------------------------------------------------------
# Bước 2 - Agent reasoning node
# ---------------------------------------------------------------------------


def calibrate_confidence(raw_confidence: float, ticket: Dict[str, Any]) -> float:
    """Hiệu chỉnh confidence tự báo của agent bằng chất lượng dữ liệu đầu vào.
    """
    confidence = raw_confidence
    if not ticket.get("has_video_proof", False):
        confidence -= 0.10
    if ticket.get("customer_tier", "Normal") != "VIP":
        confidence -= 0.05
    return round(max(0.0, min(1.0, confidence)), 2)


SYSTEM_PROMPT = """Bạn là nhân viên AI xét duyệt hoàn tiền (Refund Approval) của sàn E-commerce.
Đọc khiếu nại của khách hàng và đề xuất ĐÚNG MỘT hành động:
- "auto_refund": Chấp nhận hoàn tiền ngay (đơn giá trị nhỏ, lý do chính đáng, có video).
- "reject_refund": Từ chối hoàn tiền ngay (dấu hiệu gian lận rõ ràng, lý do phi lý).
- "manual_review": Chuyển cho nhân viên CSKH duyệt (đơn giá trị lớn, hoặc rủi ro cao).

Quy tắc:
- confidence_score trong [0.0, 1.0]. Đừng tự tin quá mức nếu thiếu video bằng chứng.
- Nếu chọn auto_refund hoặc manual_review, hãy đề xuất action_amount (số tiền hoàn, tối đa bằng giá trị đơn).
- reasoning viết bằng tiếng Việt, ngắn gọn, nêu rõ căn cứ.
- Bạn KHÔNG có quyền quyết định cuối cùng cho các đơn hàng lớn hoặc gian lận cao."""


def _llm_propose(ticket_id: str, ticket: Dict[str, Any]) -> Optional[AgentProposal]:
    """Gọi LLM thật với structured output. Trả None nếu không có key hoặc lỗi mạng."""
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=LLM_MODEL, temperature=0).with_structured_output(AgentProposal)
        profile = (
            f"ticket_id: {ticket_id}\n"
            f"Giá trị đơn hàng: {ticket['order_value']:,.0f} VND\n"
            f"Lý do hoàn tiền: {ticket['refund_reason']}\n"
            f"Điểm gian lận (Fraud score): {ticket['fraud_score']:.2f}\n"
            f"Có video bóc hàng: {'Có' if ticket['has_video_proof'] else 'Không'}\n"
            f"Hạng khách hàng: {ticket['customer_tier']}"
        )
        return llm.invoke(
            [("system", SYSTEM_PROMPT), ("human", f"Thông tin khiếu nại:\n{profile}")]
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[agent] LLM lỗi ({exc.__class__.__name__}: {exc}) -> dùng mock agent")
        return None


def _mock_propose(ticket: Dict[str, Any]) -> AgentProposal:
    """Mock agent rule-based: deterministic, chạy offline, không cần API key."""
    order_value = ticket["order_value"]
    fraud_score = ticket["fraud_score"]
    
    if fraud_score >= 0.8:
        proposed_action = "reject_refund" # fraud cao => tự tin reject
        action_amount = None
        raw_confidence = 0.95
        reasoning = f"Điểm gian lận rất cao ({fraud_score:.2f}). Đề xuất từ chối hoàn tiền."
    elif order_value >= HIGH_VALUE_ORDER:
        proposed_action = "manual_review"
        action_amount = float(order_value)
        raw_confidence = 0.96
        reasoning = f"Đơn hàng giá trị cao ({order_value:,.0f} VND). Cần nhân viên kiểm tra kỹ và duyệt tay."
    elif ticket["has_video_proof"]:
        proposed_action = "auto_refund"
        action_amount = float(order_value)
        raw_confidence = 0.92
        reasoning = "Lý do hợp lệ, có video bóc hàng rõ ràng. Đề xuất hoàn tiền tự động."
    else:
        proposed_action = "auto_refund"
        action_amount = float(order_value * 0.5) # ko video -> đề xuất hoàn 50%
        raw_confidence = 0.80 # Tự tin thấp để rơi vào escalation
        reasoning = "Không có video bóc hàng, chỉ đề xuất bồi thường 50% giá trị. Cần người duyệt quyết định."

    return AgentProposal(
        proposed_action=proposed_action,
        confidence_score=raw_confidence,
        reasoning=reasoning,
        action_amount=action_amount,
    )


def evaluate_customer(state: GraphState) -> Dict[str, Any]:
    """Agent node: đọc dữ liệu ticket, đề xuất action kèm confidence."""
    ticket_id = state["ticket_id"]
    ticket = TICKET_DB.get(ticket_id, TICKET_DB["TICK002"])

    use_llm = state.get("use_llm", os.getenv("HITL_USE_LLM") == "1")
    proposal = _llm_propose(ticket_id, ticket) if use_llm else None
    agent_source = f"llm:{LLM_MODEL}" if proposal else "mock"
    if proposal is None:
        proposal = _mock_propose(ticket)

    raw_confidence = proposal.confidence_score
    reasoning = proposal.reasoning

    confidence_score = calibrate_confidence(raw_confidence, ticket)
    if confidence_score != raw_confidence:
        reasoning += (
            f" [Calibration: raw {raw_confidence:.2f} -> {confidence_score:.2f} "
            "do không có video bằng chứng hoặc không phải VIP.]"
        )

    return {
        "ticket_data": ticket,
        "agent_source": agent_source,
        "proposed_action": proposal.proposed_action,
        "action_amount": proposal.action_amount,
        "original_action": proposal.proposed_action,
        "original_amount": proposal.action_amount,
        "raw_confidence": raw_confidence,
        "confidence_score": confidence_score,
        "reasoning": reasoning,
        "human_decision": None,
        "executed": False,
    }


# ---------------------------------------------------------------------------
# Bước 3 - Confidence routing + hard rules
# ---------------------------------------------------------------------------


def route_action(state: GraphState) -> str:
    """Conditional edge: auto-execute hay bắt buộc human review.

    Thứ tự kiểm tra rất quan trọng - hard policy rule LUÔN được xét TRƯỚC confidence
    threshold, nếu không confidence 0.99 sẽ override được policy.
    """
    action = state["proposed_action"]
    confidence = state["confidence_score"]

    # Rule 1 - Policy override: high-risk action luôn phải human review.
    if action in HARD_RULE_ACTIONS:
        return "execute_high_risk_action"

    # Rule 2 - Auto-execute: low-risk + confidence đủ cao.
    if confidence >= CONFIDENCE_THRESHOLD and action in LOW_RISK_ACTIONS:
        return "execute_low_risk_action"

    # Rule 3 - Escalate: confidence dưới ngưỡng -> ép human review.
    return "execute_high_risk_action"


# ---------------------------------------------------------------------------
# Execution nodes + audit logging (Bước 6)
# ---------------------------------------------------------------------------


def _log(
    state: GraphState, *, reviewer_id: str, decision: str, executed: bool, route: str
) -> AuditEntry:
    entry = AuditEntry(
        timestamp=AuditEntry.now(),
        agent_id=AGENT_ID,
        action=state.get("proposed_action", ""),
        confidence=state.get("confidence_score", 0.0),
        reviewer_id=reviewer_id,
        decision=decision,
        ticket_id=state.get("ticket_id"),
        agent_source=state.get("agent_source"),
        reasoning=state.get("reasoning"),
        original_action=state.get("original_action"),
        action_amount=state.get("action_amount"),
        original_amount=state.get("original_amount"),
        route=route,
        executed=executed,
    )
    return append_audit_entry(entry)


def execute_low_risk_action(state: GraphState) -> Dict[str, Any]:
    """Auto-execute: không cần con người, nhưng vẫn phải ghi audit."""
    action = state["proposed_action"]
    result = f"AUTO-EXECUTED: {action} cho khiếu nại {state.get('ticket_id')}."
    _log(state, reviewer_id="system-auto", decision="auto_execute", executed=True, route="low_risk")
    return {"executed": True, "execution_result": result, "route": "low_risk"}


def execute_high_risk_action(state: GraphState) -> Dict[str, Any]:
    """Chỉ chạy SAU khi graph được resume, tức là đã có human_decision."""
    decision = (state.get("human_decision") or "").strip().lower()
    reviewer_id = state.get("reviewer_id") or "unknown_operator"
    action = state.get("proposed_action", "")
    amount = state.get("action_amount")
    amount_txt = f" ({amount:,.0f} VND)" if amount else ""
    original_amount = state.get("original_amount")
    original_txt = f" {original_amount:,.0f} VND" if original_amount else ""
    ticket_id = state.get("ticket_id")

    if decision == "approve":
        executed = True
        result = f"APPROVED & EXECUTED: {action}{amount_txt} cho {ticket_id}."
    elif decision == "edit":
        executed = True
        result = (
            f"EDITED & EXECUTED: {action}{amount_txt} cho {ticket_id} "
            f"(đề xuất gốc: {state.get('original_action')}{original_txt})."
        )
    elif decision == "reject":
        executed = False
        result = f"REJECTED: không thực hiện {action} cho {ticket_id}."
    else:
        decision = "no_decision"
        executed = False
        result = "ABORTED: không có human decision, hành động bị hủy."

    _log(state, reviewer_id=reviewer_id, decision=decision, executed=executed, route="high_risk")
    return {"executed": executed, "execution_result": result, "route": "high_risk"}


# ---------------------------------------------------------------------------
# Bước 4 - Compile graph với MemorySaver + interrupt_before
# ---------------------------------------------------------------------------


def build_graph(checkpointer=None):
    """Build + compile graph. Trả về CompiledStateGraph đã gắn checkpointer."""
    builder = StateGraph(GraphState)
    builder.add_node("evaluate_customer", evaluate_customer)
    builder.add_node("execute_low_risk_action", execute_low_risk_action)
    builder.add_node("execute_high_risk_action", execute_high_risk_action)

    builder.add_edge(START, "evaluate_customer")
    builder.add_conditional_edges(
        "evaluate_customer",
        route_action,
        {
            "execute_low_risk_action": "execute_low_risk_action",
            "execute_high_risk_action": "execute_high_risk_action",
        },
    )
    builder.add_edge("execute_low_risk_action", END)
    builder.add_edge("execute_high_risk_action", END)

    memory = checkpointer or MemorySaver()
    return builder.compile(
        checkpointer=memory,
        interrupt_before=["execute_high_risk_action"],
    )


# ---------------------------------------------------------------------------
# Helper API dùng chung cho Streamlit UI và test script
# ---------------------------------------------------------------------------


def make_config(thread_id: str) -> Dict[str, Any]:
    """Mỗi lần review một khách hàng là một thread_id riêng để state không lẫn nhau."""
    return {"configurable": {"thread_id": thread_id}}


def get_snapshot(graph, config: Dict[str, Any]) -> Dict[str, Any]:
    """Lấy pending state hiện tại + cho biết graph có đang chờ người duyệt không."""
    snapshot = graph.get_state(config)
    return {
        "values": dict(snapshot.values),
        "next": list(snapshot.next),
        "is_pending": bool(snapshot.next),
    }


def start_evaluation(
    graph, ticket_id: str, thread_id: str, use_llm: bool = False
) -> Dict[str, Any]:
    """Chạy graph tới khi hoàn tất (low-risk) hoặc dừng ở interrupt (high-risk)."""
    config = make_config(thread_id)
    graph.invoke({"ticket_id": ticket_id, "use_llm": use_llm}, config)
    return get_snapshot(graph, config)


def submit_human_decision(
    graph,
    config: Dict[str, Any],
    decision: str,
    reviewer_id: str,
    edited_action: Optional[str] = None,
    edited_amount: Optional[float] = None,
) -> Dict[str, Any]:
    """Ghi quyết định của con người vào state rồi resume graph."""
    update: Dict[str, Any] = {"human_decision": decision, "reviewer_id": reviewer_id}
    if decision == "edit":
        if edited_action:
            update["proposed_action"] = edited_action
        if edited_amount is not None:
            update["action_amount"] = float(edited_amount)

    graph.update_state(config, update)
    graph.invoke(None, config)  # resume từ đúng chỗ đã interrupt
    return get_snapshot(graph, config)
