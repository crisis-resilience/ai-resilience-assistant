from __future__ import annotations

import html
from typing import Any, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from resilience_assistant.channels.chatwoot import ChatwootAdapter
from resilience_assistant.channels.exporter import render_plan_markdown, render_printable_plan_html
from resilience_assistant.config import ContentLibrary, Settings
from resilience_assistant.schemas.models import ApprovalDecision, PlanStatus
from resilience_assistant.workflow.engine import InterviewEngine, TurnResponse


class MessageIn(BaseModel):
    message: str
    language: Optional[str] = None


class StartSessionIn(BaseModel):
    language: Optional[str] = None


def create_app(
    settings: Settings | None = None,
    engine: InterviewEngine | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    content = ContentLibrary(cfg.content_dir)
    interview_engine = engine or InterviewEngine(settings=cfg, content_library=content)
    chatwoot = ChatwootAdapter(engine=interview_engine, settings=cfg)

    api = FastAPI(
        title="CBi AI Business and Financial Resilience Assistant",
        version="0.1.0",
        description="Deterministic L3-L4 Python interview & 13-week cash forecast service with human-in-the-loop sign-off.",
    )
    api.state.engine = interview_engine
    api.state.chatwoot = chatwoot

    @api.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "llm_provider": cfg.llm_provider,
            "langgraph_enabled": interview_engine._compiled_graph is not None,
            "templates_loaded": len(content.templates),
        }

    @api.post("/sessions/{session_id}/start", response_model=TurnResponse)
    def start_session(session_id: str, body: StartSessionIn) -> TurnResponse:
        return interview_engine.start_prompt(session_id=session_id, language=body.language)

    @api.post("/sessions/{session_id}/message", response_model=TurnResponse)
    def post_message(session_id: str, body: MessageIn) -> TurnResponse:
        return interview_engine.process_message(
            session_id=session_id,
            user_message=body.message,
            language=body.language,
        )

    @api.post("/webhooks/chatwoot")
    async def chatwoot_webhook(request: Request) -> dict[str, Any]:
        payload = await request.json()
        return chatwoot.handle_webhook(payload)

    @api.get("/approvals/pending")
    def list_pending_approvals() -> list[dict[str, Any]]:
        pending = []
        for s in interview_engine.list_sessions():
            if s.status in (PlanStatus.PENDING_HUMAN_APPROVAL, PlanStatus.HANDED_OVER_TO_FACILITATOR):
                pending.append(
                    {
                        "session_id": s.session_id,
                        "status": s.status.value,
                        "business_name": s.profile.business_name,
                        "approver_name": s.profile.approver_name,
                        "dependencies_count": len(s.dependencies),
                        "action_cards_count": len(s.action_cards),
                        "first_shortfall_week_disrupted": (
                            s.cash_forecast.first_shortfall_week_disrupted if s.cash_forecast else None
                        ),
                    }
                )
        return pending

    @api.post("/approvals/{session_id}/decide")
    def submit_approval_decision(session_id: str, decision: ApprovalDecision) -> dict[str, Any]:
        try:
            updated = interview_engine.record_human_approval(session_id=session_id, decision=decision)
            return {"session_id": session_id, "status": updated.status.value, "approvals": len(updated.approvals)}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.get("/plans/{session_id}/markdown")
    def get_plan_markdown(session_id: str) -> dict[str, str]:
        sessions = {s.session_id: s for s in interview_engine.list_sessions()}
        if session_id not in sessions:
            raise HTTPException(status_code=404, detail="Session not found")
        plan = sessions[session_id].to_continuity_plan()
        return {"session_id": session_id, "markdown": render_plan_markdown(plan)}

    @api.get("/plans/{session_id}/printable", response_class=HTMLResponse)
    def get_printable_plan(session_id: str) -> HTMLResponse:
        sessions = {s.session_id: s for s in interview_engine.list_sessions()}
        if session_id not in sessions:
            raise HTTPException(status_code=404, detail="Session not found")
        plan = sessions[session_id].to_continuity_plan()
        return HTMLResponse(content=render_printable_plan_html(plan))

    @api.get("/audit/{session_id}")
    def get_session_audit_log(session_id: str) -> list[dict[str, Any]]:
        entries = interview_engine.audit.entries_for_session(session_id)
        return [e.model_dump(mode="json") for e in entries]

    @api.get("/approvals/ui", response_class=HTMLResponse)
    def reviewer_ui() -> HTMLResponse:
        rows = ""
        for s in interview_engine.list_sessions():
            esc_id = html.escape(s.session_id)
            esc_name = html.escape(s.profile.business_name or "(Unnamed draft)")
            esc_status = html.escape(s.status.value)
            short_wk = (
                f"Week {s.cash_forecast.first_shortfall_week_disrupted}"
                if s.cash_forecast and s.cash_forecast.first_shortfall_week_disrupted
                else "None"
            )
            rows += (
                f"<tr><td><code>{esc_id}</code></td><td>{esc_name}</td>"
                f"<td><strong>{esc_status}</strong></td><td>{len(s.dependencies)}</td>"
                f"<td>{short_wk}</td>"
                f"<td><a href='/plans/{esc_id}/printable' target='_blank'>View Printable Plan</a> | "
                f"<a href='/audit/{esc_id}' target='_blank'>Audit Log</a></td></tr>"
            )
        if not rows:
            rows = "<tr><td colspan='6'><em>No active sessions yet.</em></td></tr>"

        page = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>CBi Resilience Assistant — Human Approval Desk</title>
  <style>
    body {{ font-family: Arial, sans-serif; max-width: 960px; margin: 28px auto; padding: 0 16px; color: #222; }}
    .hdr {{ background: #009EDB; color: white; padding: 14px 18px; border-radius: 4px; margin-bottom: 18px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
    th {{ background: #1F4D78; color: white; text-align: left; padding: 8px 10px; }}
    td {{ border-bottom: 1px solid #D0DCE5; padding: 8px 10px; }}
  </style>
</head>
<body>
  <div class="hdr">
    <strong>OCHA–UNDP CBi</strong> | Human-in-the-Loop Review &amp; Approval Desk
  </div>
  <p>Every continuity plan and commitment of money requires sign-off by a named person. AI never authorizes actions.</p>
  <table>
    <thead><tr><th>Session</th><th>Business</th><th>Status</th><th>Dependencies</th><th>Buffer Breach</th><th>Inspect</th></tr></thead>
    <tbody>{rows}</tbody>
  </table>
</body>
</html>"""
        return HTMLResponse(content=page)

    return api


app = create_app()
