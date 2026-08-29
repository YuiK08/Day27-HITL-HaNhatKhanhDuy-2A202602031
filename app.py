"""Streamlit Human Approval Interface cho HITL churn-risk agent (Lab 27 - Bước 5).

Chạy:  streamlit run app.py
"""

from __future__ import annotations

import os
import uuid

import pandas as pd
import streamlit as st

from graph import (
    CONFIDENCE_THRESHOLD,
    CUSTOMER_DB,
    HARD_RULE_ACTIONS,
    LOW_RISK_ACTIONS,
    build_graph,
    get_snapshot,
    make_config,
    start_evaluation,
    submit_human_decision,
)
from models import AUDIT_LOG_PATH, load_audit_log

st.set_page_config(page_title="HITL Churn Risk Console", page_icon="🛡️", layout="wide")


@st.cache_resource
def get_graph():
    """Compile graph MỘT lần và giữ nguyên qua các lần Streamlit rerun.

    Quan trọng: MemorySaver lưu state trong RAM của process, nếu build lại graph mỗi
    rerun thì pending state (và customer data) sẽ mất khi người duyệt đang xem.
    """
    return build_graph()


graph = get_graph()

# ---------------------------------------------------------------------------
# Sidebar - chọn khách hàng và danh tính reviewer
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Cấu hình")
    reviewer_id = st.text_input("Reviewer ID", value="operator_01")

    customer_id = st.selectbox(
        "Khách hàng",
        list(CUSTOMER_DB),
        format_func=lambda cid: f"{cid} - {CUSTOMER_DB[cid]['name']}",
    )

    cust = CUSTOMER_DB[customer_id]
    st.caption(
        f"TOI: {cust['total_operating_income']:,.0f} VND\n\n"
        f"Churn probability: {cust['churn_probability']:.2f}\n\n"
        f"Hạn mức hiện tại: {cust['current_credit_limit']:,.0f} VND\n\n"
        f"Thu nhập đã xác minh: {'có' if cust['income_verified'] else 'CHƯA'}"
    )

    has_key = bool(os.getenv("OPENAI_API_KEY"))
    use_llm = st.toggle(
        "Dùng LLM thật (OpenAI)",
        value=False,
        disabled=not has_key,
        help="Bật: gọi OpenAI với structured output. Tắt: mock agent rule-based, chạy offline."
        if has_key
        else "Chưa có OPENAI_API_KEY trong .env — đang dùng mock agent.",
    )

    if st.button("▶️ Chạy agent đánh giá", type="primary", use_container_width=True):
        st.session_state.thread_id = f"{customer_id}-{uuid.uuid4().hex[:8]}"
        start_evaluation(graph, customer_id, st.session_state.thread_id, use_llm=use_llm)
        st.rerun()

    st.divider()
    st.subheader("📋 Policy đang áp dụng")
    st.markdown(
        f"""
- **Confidence threshold:** `{CONFIDENCE_THRESHOLD}`
- **Hard rule (luôn cần người duyệt):** `{', '.join(sorted(HARD_RULE_ACTIONS))}`
- **Low-risk actions:** `{', '.join(sorted(LOW_RISK_ACTIONS))}`
- **Interrupt:** `interrupt_before=["execute_high_risk_action"]`
"""
    )

st.title("🛡️ Human-in-the-Loop · Churn Risk Console")

# ---------------------------------------------------------------------------
# Lấy pending state từ checkpoint
# ---------------------------------------------------------------------------
thread_id = st.session_state.get("thread_id")
if not thread_id:
    st.info("Chọn một khách hàng ở sidebar rồi bấm **Chạy agent đánh giá** để bắt đầu.")
    st.stop()

config = make_config(thread_id)
snapshot = get_snapshot(graph, config)
values = snapshot["values"]

st.caption(
    f"Thread ID: `{thread_id}`  ·  Next node: `{snapshot['next'] or 'END'}`"
    f"  ·  Agent: `{values.get('agent_source', '-')}`"
)

# ---------------------------------------------------------------------------
# Action card
# ---------------------------------------------------------------------------
confidence = values.get("confidence_score", 0.0)
action = values.get("proposed_action", "-")
amount = values.get("action_amount")

st.subheader("🤖 Đề xuất của agent")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customer ID", values.get("customer_id", "-"))
c2.metric("Proposed Action", action)
c3.metric(
    "Confidence",
    f"{confidence:.2f}",
    delta=f"{confidence - CONFIDENCE_THRESHOLD:+.2f} vs threshold",
)
c4.metric("Số tiền", f"{amount:,.0f} VND" if amount else "—")

st.progress(min(confidence, 1.0), text=f"confidence {confidence:.2f} / threshold {CONFIDENCE_THRESHOLD}")
st.markdown("**Reasoning**")
st.info(values.get("reasoning", "-"))

if action in HARD_RULE_ACTIONS:
    st.warning(
        f"⛔ **Policy override:** `{action}` nằm trong hard rule nên LUÔN phải human "
        "review, kể cả khi confidence = 0.99."
    )
elif snapshot["is_pending"]:
    st.warning(
        f"⚠️ **Escalation:** confidence {confidence:.2f} < threshold "
        f"{CONFIDENCE_THRESHOLD} nên action low-risk này vẫn bị chặn để người duyệt."
    )

st.divider()

# ---------------------------------------------------------------------------
# Approve / Reject / Edit
# ---------------------------------------------------------------------------
if snapshot["is_pending"]:
    st.subheader("🧑‍⚖️ Human review — graph đang tạm dừng")
    st.caption(
        "Graph đã dừng TRƯỚC `execute_high_risk_action`. Chưa có gì được thực thi; "
        "state vẫn nằm nguyên trong checkpoint."
    )

    a, b = st.columns(2)
    if a.button("✅ Approve", type="primary", use_container_width=True):
        submit_human_decision(graph, config, "approve", reviewer_id)
        st.rerun()
    if b.button("❌ Reject", use_container_width=True):
        submit_human_decision(graph, config, "reject", reviewer_id)
        st.rerun()

    with st.expander("✏️ Edit — sửa đề xuất trước khi thực thi"):
        edited_action = st.selectbox(
            "Action sau khi sửa",
            sorted(HARD_RULE_ACTIONS | LOW_RISK_ACTIONS),
            index=sorted(HARD_RULE_ACTIONS | LOW_RISK_ACTIONS).index(action)
            if action in (HARD_RULE_ACTIONS | LOW_RISK_ACTIONS)
            else 0,
        )
        edited_amount = st.number_input(
            "Số tiền sau khi sửa (VND)",
            min_value=0.0,
            value=float(amount or 0.0),
            step=1_000_000.0,
            format="%.0f",
        )
        if st.button("💾 Lưu chỉnh sửa & Thực thi", use_container_width=True):
            submit_human_decision(
                graph,
                config,
                "edit",
                reviewer_id,
                edited_action=edited_action,
                edited_amount=edited_amount,
            )
            st.rerun()
else:
    decision = values.get("human_decision")
    result = values.get("execution_result", "-")
    if values.get("executed"):
        st.success(f"**Kết quả:** {result}")
    else:
        st.error(f"**Kết quả:** {result}")
    st.caption(
        f"Route: `{values.get('route', '-')}`  ·  Human decision: "
        f"`{decision or 'không cần (auto-execute)'}`"
    )

# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------
st.divider()
st.subheader("🧾 Audit trail")
st.caption(f"File: `{AUDIT_LOG_PATH.name}` (append-only)")

entries = load_audit_log()
if not entries:
    st.caption("Chưa có bản ghi audit nào.")
else:
    df = pd.DataFrame(entries)[
        [
            "timestamp",
            "customer_id",
            "agent_source",
            "action",
            "confidence",
            "reviewer_id",
            "decision",
            "executed",
        ]
    ]
    st.dataframe(df.iloc[::-1], use_container_width=True, hide_index=True)
    with st.expander("Xem JSON đầy đủ"):
        st.json(entries[-5:])
