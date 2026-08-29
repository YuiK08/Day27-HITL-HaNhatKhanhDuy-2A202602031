"""LangGraph workflow đánh giá churn risk với Human-in-the-Loop.

Luồng:
    customer data -> evaluate_customer -> route_action (hard rule + confidence)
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

AGENT_ID = "churn-risk-agent"

#: Ngưỡng confidence để được phép auto-execute.
CONFIDENCE_THRESHOLD = 0.85

#: Hard policy rule: các action này LUÔN phải qua human review, bất kể confidence.
HARD_RULE_ACTIONS = {"increase_credit_limit", "waive_fee", "close_account"}

#: Các action được coi là low-risk (chỉ auto-execute khi confidence đủ cao).
LOW_RISK_ACTIONS = {"send_email", "no_action"}

#: Model dùng cho agent thật. Nếu không có OPENAI_API_KEY -> tự fallback sang mock.
LLM_MODEL = os.getenv("HITL_LLM_MODEL", "gpt-4o-mini")


# ---------------------------------------------------------------------------
# Bước 1 - GraphState (persistent state đi xuyên suốt workflow)
# ---------------------------------------------------------------------------


class GraphState(TypedDict, total=False):
    # 5 field bắt buộc theo yêu cầu Lab
    customer_id: str
    proposed_action: str
    confidence_score: float
    reasoning: str
    human_decision: Optional[str]

    # Field hỗ trợ cho execution / audit / chức năng Edit
    customer_data: Dict[str, Any]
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
# Mock customer database (thay bằng warehouse/CRM thật trong production)
# ---------------------------------------------------------------------------

CUSTOMER_DB: Dict[str, Dict[str, Any]] = {
    "CUST001": {
        "name": "Nguyen Van A",
        "total_operating_income": 480_000_000,  # TOI 12 tháng (VND)
        "churn_probability": 0.81,
        "tenure_months": 54,
        "current_credit_limit": 200_000_000,
        "income_verified": True,
        "data_age_days": 12,
    },
    "CUST002": {
        "name": "Tran Thi B",
        "total_operating_income": 90_000_000,
        "churn_probability": 0.52,
        "tenure_months": 18,
        "current_credit_limit": 50_000_000,
        "income_verified": True,
        "data_age_days": 20,
    },
    "CUST003": {
        "name": "Le Van C",
        "total_operating_income": 75_000_000,
        "churn_probability": 0.46,
        "tenure_months": 9,
        "current_credit_limit": 40_000_000,
        "income_verified": False,  # -> confidence bị phạt, rơi xuống dưới threshold
        "data_age_days": 15,
    },
    "CUST004": {
        "name": "Pham Thi D",
        "total_operating_income": 40_000_000,
        "churn_probability": 0.88,
        "tenure_months": 30,
        "current_credit_limit": 30_000_000,
        "income_verified": False,  # thu nhập chưa xác minh nhưng agent vẫn rất "tự tin"
        "data_age_days": 120,
    },
}

HIGH_VALUE_TOI = 100_000_000


# ---------------------------------------------------------------------------
# Bước 2 - Agent reasoning node
# ---------------------------------------------------------------------------


def calibrate_confidence(raw_confidence: float, customer: Dict[str, Any]) -> float:
    """Hiệu chỉnh confidence tự báo của agent bằng chất lượng dữ liệu đầu vào.

    LLM tự chấm confidence thường over-confident (xem Reflection Q3), nên trước khi
    routing ta trừ điểm dựa trên tín hiệu khách quan: thu nhập chưa xác minh,
    dữ liệu quá cũ, khách hàng còn mới (ít lịch sử).
    """
    confidence = raw_confidence
    if not customer.get("income_verified", False):
        confidence -= 0.10
    if customer.get("data_age_days", 0) > 90:
        confidence -= 0.05
    if customer.get("tenure_months", 0) < 6:
        confidence -= 0.05
    return round(max(0.0, min(1.0, confidence)), 2)


SYSTEM_PROMPT = """Bạn là churn-risk agent của một ngân hàng bán lẻ.
Đọc hồ sơ khách hàng và đề xuất ĐÚNG MỘT hành động giữ chân khách:
- "send_email": gửi email chăm sóc / ưu đãi phí (low-risk, có thể hoàn tác)
- "increase_credit_limit": tăng hạn mức tín dụng (high-risk, ảnh hưởng tài chính)
- "no_action": không cần làm gì

Quy tắc:
- confidence_score trong [0.0, 1.0], phản ánh mức chắc chắn THỰC SỰ. Nếu thu nhập chưa
  được xác minh hoặc dữ liệu đã cũ thì phải hạ điểm xuống, đừng tự tin quá mức.
- Chỉ điền action_amount khi đề xuất increase_credit_limit (đơn vị VND).
- reasoning viết bằng tiếng Việt, ngắn gọn, nêu rõ căn cứ từ số liệu.
- Bạn KHÔNG có quyền phê duyệt. Đề xuất của bạn sẽ đi qua policy engine và có thể bị
  bắt buộc chuyển cho con người duyệt, bất kể bạn tự tin đến đâu."""


def _llm_propose(customer_id: str, customer: Dict[str, Any]) -> Optional[AgentProposal]:
    """Gọi LLM thật với structured output. Trả None nếu không có key hoặc lỗi mạng.

    Không bao giờ để lỗi LLM làm sập workflow - luôn fallback sang mock agent.
    """
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        from langchain_openai import ChatOpenAI

        llm = ChatOpenAI(model=LLM_MODEL, temperature=0).with_structured_output(AgentProposal)
        profile = (
            f"customer_id: {customer_id}\n"
            f"Tổng thu nhập hoạt động 12 tháng (TOI): {customer['total_operating_income']:,.0f} VND\n"
            f"Xác suất rời bỏ (churn probability): {customer['churn_probability']:.2f}\n"
            f"Thời gian gắn bó: {customer['tenure_months']} tháng\n"
            f"Hạn mức tín dụng hiện tại: {customer['current_credit_limit']:,.0f} VND\n"
            f"Thu nhập đã được xác minh: {'có' if customer['income_verified'] else 'CHƯA'}\n"
            f"Dữ liệu cập nhật cách đây: {customer['data_age_days']} ngày"
        )
        return llm.invoke(
            [("system", SYSTEM_PROMPT), ("human", f"Hồ sơ khách hàng:\n{profile}")]
        )
    except Exception as exc:  # noqa: BLE001 - mọi lỗi LLM đều fallback về mock
        print(f"[agent] LLM lỗi ({exc.__class__.__name__}: {exc}) -> dùng mock agent")
        return None


def _mock_propose(customer: Dict[str, Any]) -> AgentProposal:
    """Mock agent rule-based: deterministic, chạy offline, không cần API key."""
    churn = customer["churn_probability"]
    toi = customer["total_operating_income"]

    if churn >= 0.70 and toi >= HIGH_VALUE_TOI:
        proposed_action = "increase_credit_limit"
        action_amount = float(round(toi * 0.10, -6))  # 480tr TOI -> +48tr
        raw_confidence = 0.96
        reasoning = (
            f"Churn probability {churn:.2f} rất cao trên khách hàng high-value "
            f"(TOI {toi:,.0f} VND, tenure {customer['tenure_months']} tháng). "
            f"Đề xuất tăng hạn mức thêm {action_amount:,.0f} VND để giữ chân khách."
        )
    elif churn >= 0.70:
        proposed_action = "increase_credit_limit"
        action_amount = float(round(toi * 0.10, -6))
        raw_confidence = 0.95
        reasoning = (
            f"Churn probability {churn:.2f} cao nhưng TOI chỉ {toi:,.0f} VND. "
            "Agent vẫn đề xuất tăng hạn mức - action high-risk, bắt buộc người duyệt."
        )
    elif churn >= 0.40:
        proposed_action = "send_email"
        action_amount = None
        raw_confidence = 0.92
        reasoning = (
            f"Churn probability {churn:.2f} ở mức trung bình, chưa cần hành động "
            "tài chính rủi ro. Đề xuất gửi email retention kèm ưu đãi phí."
        )
    else:
        proposed_action = "send_email"
        action_amount = None
        raw_confidence = 0.90
        reasoning = f"Churn probability {churn:.2f} thấp. Chỉ cần email chăm sóc định kỳ."

    return AgentProposal(
        proposed_action=proposed_action,
        confidence_score=raw_confidence,
        reasoning=reasoning,
        action_amount=action_amount,
    )


def evaluate_customer(state: GraphState) -> Dict[str, Any]:
    """Agent node: đọc TOI + churn probability, đề xuất action kèm confidence.

    Ưu tiên LLM thật (khi có OPENAI_API_KEY trong .env), tự fallback sang mock agent
    rule-based để Lab vẫn chạy được offline và test deterministic.
    """
    customer_id = state["customer_id"]
    customer = CUSTOMER_DB.get(customer_id, CUSTOMER_DB["CUST002"])

    use_llm = state.get("use_llm", os.getenv("HITL_USE_LLM") == "1")
    proposal = _llm_propose(customer_id, customer) if use_llm else None
    agent_source = f"llm:{LLM_MODEL}" if proposal else "mock"
    if proposal is None:
        proposal = _mock_propose(customer)

    raw_confidence = proposal.confidence_score
    reasoning = proposal.reasoning

    confidence_score = calibrate_confidence(raw_confidence, customer)
    if confidence_score != raw_confidence:
        reasoning += (
            f" [Calibration: raw {raw_confidence:.2f} -> {confidence_score:.2f} "
            "do thu nhập chưa xác minh / dữ liệu cũ / khách hàng mới.]"
        )

    return {
        "customer_data": customer,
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
        customer_id=state.get("customer_id"),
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
    result = f"AUTO-EXECUTED: {action} cho khách hàng {state['customer_id']}."
    _log(state, reviewer_id="system-auto", decision="auto_execute", executed=True, route="low_risk")
    return {"executed": True, "execution_result": result, "route": "low_risk"}


def execute_high_risk_action(state: GraphState) -> Dict[str, Any]:
    """Chỉ chạy SAU khi graph được resume, tức là đã có human_decision.

    interrupt_before=["execute_high_risk_action"] đảm bảo node này không bao giờ chạy
    trước khi con người xem xét.
    """
    decision = (state.get("human_decision") or "").strip().lower()
    reviewer_id = state.get("reviewer_id") or "unknown_operator"
    action = state.get("proposed_action", "")
    amount = state.get("action_amount")
    amount_txt = f" ({amount:,.0f} VND)" if amount else ""
    original_amount = state.get("original_amount")
    original_txt = f" {original_amount:,.0f} VND" if original_amount else ""

    if decision == "approve":
        executed = True
        result = f"APPROVED & EXECUTED: {action}{amount_txt} cho {state['customer_id']}."
    elif decision == "edit":
        executed = True
        result = (
            f"EDITED & EXECUTED: {action}{amount_txt} cho {state['customer_id']} "
            f"(agent đề xuất ban đầu: {state.get('original_action')}{original_txt})."
        )
    elif decision == "reject":
        executed = False
        result = f"REJECTED: không thực hiện {action} cho {state['customer_id']}."
    else:
        # Fail-safe: thiếu quyết định của con người thì tuyệt đối không thực thi.
        decision = "no_decision"
        executed = False
        result = "ABORTED: không có human decision, hành động high-risk bị hủy."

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
    graph, customer_id: str, thread_id: str, use_llm: bool = False
) -> Dict[str, Any]:
    """Chạy graph tới khi hoàn tất (low-risk) hoặc dừng ở interrupt (high-risk)."""
    config = make_config(thread_id)
    graph.invoke({"customer_id": customer_id, "use_llm": use_llm}, config)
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
