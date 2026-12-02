from __future__ import annotations

from pathlib import Path
import uuid
from resilience_assistant.schemas.models import AuditLogEntry


class AuditLogger:
    """Records every model call, validation result and safety block for Section 11 audits."""

    def __init__(self, log_path: Path | None = None) -> None:
        self.log_path = log_path
        self._entries: list[AuditLogEntry] = []

    def record(
        self,
        *,
        session_id: str,
        task_name: str,
        model_name: str,
        input_preview: str,
        output_preview: str,
        validation_passed: bool,
        validation_errors: list[str] | None = None,
        safety_blocked: bool = False,
        safety_category: str | None = None,
        retries_used: int = 0,
    ) -> AuditLogEntry:
        entry = AuditLogEntry(
            call_id=str(uuid.uuid4()),
            session_id=session_id,
            task_name=task_name,
            model_name=model_name,
            input_preview=input_preview[:400],
            output_preview=output_preview[:400],
            validation_passed=validation_passed,
            validation_errors=validation_errors or [],
            safety_blocked=safety_blocked,
            safety_category=safety_category,
            retries_used=retries_used,
        )
        self._entries.append(entry)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(entry.model_dump_json() + "\n")
        return entry

    def entries_for_session(self, session_id: str) -> list[AuditLogEntry]:
        return [e for e in self._entries if e.session_id == session_id]

    @property
    def all_entries(self) -> list[AuditLogEntry]:
        return list(self._entries)
