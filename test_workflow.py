"""Test toàn bộ luồng HITL theo checklist "Kiểm tra kết quả" của Lab 27.

Chạy:  python test_workflow.py
Audit của test được ghi vào audit_log_test.json để không làm bẩn audit trail thật.
"""

from __future__ import annotations

import sys
from pathlib import Path

import models

# Chuyển audit log sang file test TRƯỚC khi import graph (graph dùng default path).
models.AUDIT_LOG_PATH = Path(__file__).resolve().parent / "audit_log_test.json"
if models.AUDIT_LOG_PATH.exists():
    models.AUDIT_LOG_PATH.unlink()

from graph import (  # noqa: E402
    CONFIDENCE_THRESHOLD,
    GraphState,
    build_graph,
    calibrate_confidence,
    evaluate_customer,
    make_config,
    route_action,
    start_evaluation,
    submit_human_decision,
)

PASSED, FAILED = 0, 0


def check(label: str, condition: bool, detail: str = "") -> None:
    global PASSED, FAILED
    if condition:
        PASSED += 1
        print(f"  [PASS] {label}")
    else:
        FAILED += 1
        print(f"  [FAIL] {label} {detail}")


def section(title: str) -> None:
    print(f"\n=== {title} ===")


# ---------------------------------------------------------------------------
section("1. State + Agent reasoning")
out = evaluate_customer({"customer_id": "CUST001"})
check("agent trả về proposed_action", "proposed_action" in out)
check("agent trả về confidence_score", "confidence_score" in out)
check("agent trả về reasoning", bool(out.get("reasoning")))
check(
    "0.0 <= confidence_score <= 1.0",
    0.0 <= out["confidence_score"] <= 1.0,
    f"got {out['confidence_score']}",
)
check(
    "GraphState khai báo đủ 5 field bắt buộc",
    {"customer_id", "proposed_action", "confidence_score", "reasoning", "human_decision"}
    <= set(GraphState.__annotations__),
)

# ---------------------------------------------------------------------------
section("2. Hard rule: increase_credit_limit @ 0.99 -> Human Review")
state = {"proposed_action": "increase_credit_limit", "confidence_score": 0.99}
check(
    "confidence 0.99 KHÔNG override được hard policy",
    route_action(state) == "execute_high_risk_action",
    f"got {route_action(state)}",
)

section("3. Auto-execute: send_email @ 0.90")
state = {"proposed_action": "send_email", "confidence_score": 0.90}
check("route -> execute_low_risk_action", route_action(state) == "execute_low_risk_action")

section("4. Escalation: send_email @ 0.82")
state = {"proposed_action": "send_email", "confidence_score": 0.82}
check("route -> execute_high_risk_action", route_action(state) == "execute_high_risk_action")
check("threshold đang dùng là 0.85", CONFIDENCE_THRESHOLD == 0.85)

section("5. Confidence calibration")
raw = 0.92
low = calibrate_confidence(raw, {"income_verified": False, "data_age_days": 15, "tenure_months": 24})
check("thu nhập chưa xác minh bị trừ điểm", low < raw, f"{raw} -> {low}")
check("sau calibration rơi xuống dưới threshold", low < CONFIDENCE_THRESHOLD, f"got {low}")

# ---------------------------------------------------------------------------
section("6. Interrupt: graph dừng TRƯỚC execute_high_risk_action")
graph = build_graph()
snap = start_evaluation(graph, "CUST001", "t-approve")
check("graph ở pending state", snap["is_pending"])
check("next node là execute_high_risk_action", snap["next"] == ["execute_high_risk_action"])
check("action high-risk CHƯA chạy", not snap["values"].get("executed", False))
check("state vẫn giữ customer data", snap["values"]["customer_id"] == "CUST001")
check("state giữ proposed_action", snap["values"]["proposed_action"] == "increase_credit_limit")

section("7. Approve -> resume -> execute")
snap = submit_human_decision(graph, make_config("t-approve"), "approve", "operator_01")
check("graph đã chạy xong", not snap["is_pending"])
check("action được thực thi", snap["values"]["executed"] is True)
check("human_decision = approve", snap["values"]["human_decision"] == "approve")
print(f"       -> {snap['values']['execution_result']}")

section("8. Reject -> resume -> abort")
start_evaluation(graph, "CUST001", "t-reject")
snap = submit_human_decision(graph, make_config("t-reject"), "reject", "operator_02")
check("action KHÔNG được thực thi", snap["values"]["executed"] is False)
print(f"       -> {snap['values']['execution_result']}")

section("9. Edit -> sửa số tiền -> execute")
before = start_evaluation(graph, "CUST001", "t-edit")
original = before["values"]["action_amount"]
snap = submit_human_decision(
    graph,
    make_config("t-edit"),
    "edit",
    "operator_03",
    edited_amount=20_000_000,
)
check("số tiền đã được human sửa", snap["values"]["action_amount"] == 20_000_000)
check("giữ lại đề xuất gốc của agent", snap["values"]["original_amount"] == original)
check("action được thực thi sau khi sửa", snap["values"]["executed"] is True)
print(f"       -> {snap['values']['execution_result']}")

section("10. Auto-execute path (CUST002) không bị interrupt")
snap = start_evaluation(graph, "CUST002", "t-auto")
check("graph chạy thẳng tới END", not snap["is_pending"])
check("route = low_risk", snap["values"].get("route") == "low_risk")
check("confidence >= threshold", snap["values"]["confidence_score"] >= CONFIDENCE_THRESHOLD)

section("11. Escalation thật (CUST003 - thu nhập chưa xác minh)")
snap = start_evaluation(graph, "CUST003", "t-escalate")
check("low-risk action nhưng vẫn bị chặn để review", snap["is_pending"])
check("proposed_action = send_email", snap["values"]["proposed_action"] == "send_email")
check(
    "confidence < threshold",
    snap["values"]["confidence_score"] < CONFIDENCE_THRESHOLD,
    f"got {snap['values']['confidence_score']}",
)

# ---------------------------------------------------------------------------
section("12. Audit trail")
entries = models.load_audit_log(models.AUDIT_LOG_PATH)
decisions = [e["decision"] for e in entries]
check("có entry cho approve", "approve" in decisions)
check("có entry cho reject", "reject" in decisions)
check("có entry cho edit", "edit" in decisions)
check("có entry cho auto_execute", "auto_execute" in decisions)
check("lịch sử cũ không bị ghi đè (append-only)", len(entries) >= 4, f"got {len(entries)}")
required = {"timestamp", "agent_id", "action", "confidence", "reviewer_id", "decision"}
check("mỗi entry có đủ 6 field bắt buộc", all(required <= set(e) for e in entries))

print(f"\n{'=' * 52}\nPASSED: {PASSED}   FAILED: {FAILED}\n{'=' * 52}")
sys.exit(1 if FAILED else 0)
