"""Audit schema + audit-trail storage cho hệ thống HITL.

Bước 1 (phần 2) của Lab 27: định nghĩa `AuditEntry` bằng Pydantic và các helper
đọc/ghi `audit_log.json` theo kiểu append-only (không ghi đè lịch sử cũ).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

AUDIT_LOG_PATH = Path(__file__).resolve().parent / "audit_log.json"


class AgentProposal(BaseModel):
    """Structured output mà agent (LLM hoặc mock) bắt buộc phải trả về.

    Dùng làm schema cho `with_structured_output()` nên LLM không thể trả về free-text
    hay một action nằm ngoài danh sách cho phép.
    """

    proposed_action: Literal["send_email", "increase_credit_limit", "no_action"]
    confidence_score: float = Field(ge=0.0, le=1.0)
    reasoning: str
    action_amount: Optional[float] = Field(
        default=None, description="Số tiền tăng hạn mức (VND), chỉ dùng cho increase_credit_limit"
    )


class AuditEntry(BaseModel):
    """Một bản ghi audit bất biến cho mỗi quyết định của agent hoặc con người."""

    # 6 field bắt buộc theo yêu cầu của Lab
    timestamp: str
    agent_id: str
    action: str
    confidence: float
    reviewer_id: str
    decision: str

    # Field mở rộng (optional) giúp audit trail truy vết được đầy đủ ngữ cảnh
    customer_id: Optional[str] = None
    agent_source: Optional[str] = None  # "llm:<model>" hoặc "mock"
    reasoning: Optional[str] = None
    original_action: Optional[str] = None
    action_amount: Optional[float] = None
    original_amount: Optional[float] = None
    route: Optional[str] = None
    executed: Optional[bool] = None

    @staticmethod
    def now() -> str:
        """Timestamp ISO-8601 (giây) dùng chung cho mọi entry."""
        return datetime.now().isoformat(timespec="seconds")


def load_audit_log(path: Path | str | None = None) -> List[dict]:
    """Đọc toàn bộ audit trail. Trả về list rỗng nếu file chưa tồn tại/hỏng."""
    path = Path(path or AUDIT_LOG_PATH)
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


def append_audit_entry(entry: AuditEntry, path: Path | str | None = None) -> AuditEntry:
    """Append-only: đọc lịch sử hiện có -> thêm entry mới -> ghi lại cả danh sách.

    KHÔNG bao giờ ghi đè một object mới lên toàn bộ file (lỗi thường gặp của Lab).
    Trong production nên thay bằng bảng append-only trên PostgreSQL.
    """
    path = Path(path or AUDIT_LOG_PATH)
    entries = load_audit_log(path)
    entries.append(entry.model_dump())
    path.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    return entry
