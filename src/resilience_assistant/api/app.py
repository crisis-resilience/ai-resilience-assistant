from __future__ import annotations

import html
from typing import Any, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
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

    @api.get("/", include_in_schema=False)
    def root_redirect() -> RedirectResponse:
        return RedirectResponse(url="/demo")

    @api.get("/demo", response_class=HTMLResponse)
    def interactive_demo_ui() -> HTMLResponse:
        demo_html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>CBi Resilience Assistant — Local Test Bench</title>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Arial, sans-serif; background: #F1F5F9; color: #1E293B; }
    .topbar { background: #009EDB; color: #fff; padding: 12px 22px; display: flex; justify-content: space-between; align-items: center; }
    .topbar h1 { margin: 0; font-size: 17px; font-weight: 600; }
    .badge { background: rgba(255,255,255,0.2); padding: 4px 10px; border-radius: 12px; font-size: 12px; }
    .layout { display: grid; grid-template-columns: 1.05fr 0.95fr; gap: 16px; max-width: 1360px; margin: 16px auto; padding: 0 16px; height: calc(100vh - 82px); }
    .panel { background: #fff; border: 1px solid #CBD5E1; border-radius: 8px; display: flex; flex-direction: column; overflow: hidden; }
    .panel-hdr { background: #1F4D78; color: #fff; padding: 10px 14px; font-size: 13.5px; font-weight: 600; display: flex; justify-content: space-between; align-items: center; }
    .controls { padding: 8px 12px; background: #F8FAFC; border-bottom: 1px solid #E2E8F0; display: flex; gap: 6px; flex-wrap: wrap; align-items: center; font-size: 12px; }
    .controls select, .controls input { padding: 4px 8px; border: 1px solid #CBD5E1; border-radius: 4px; font-size: 12px; }
    .btn { background: #00609C; color: #fff; border: none; padding: 5px 10px; border-radius: 4px; cursor: pointer; font-size: 12px; }
    .btn:hover { background: #1F4D78; }
    .btn-outline { background: #fff; color: #1F4D78; border: 1px solid #94A3B8; }
    .btn-outline:hover { background: #E8F4FB; }
    .btn-warn { background: #B45309; color: #fff; }
    .btn-ok { background: #15803D; color: #fff; }
    .chat-box { flex: 1; padding: 14px; overflow-y: auto; background: #ECE5DD; display: flex; flex-direction: column; gap: 10px; }
    .msg { max-width: 82%; padding: 9px 12px; border-radius: 8px; font-size: 13.5px; line-height: 1.42; white-space: pre-wrap; box-shadow: 0 1px 2px rgba(0,0,0,0.08); }
    .msg.bot { align-self: flex-start; background: #fff; border-top-left-radius: 0; }
    .msg.user { align-self: flex-end; background: #DCF8C6; border-top-right-radius: 0; }
    .msg.safety { border-left: 4px solid #DC2626; background: #FEF2F2; }
    .quick-btns { display: flex; gap: 6px; flex-wrap: wrap; padding: 6px 12px; background: #F8FAFC; border-top: 1px solid #E2E8F0; }
    .composer { display: flex; gap: 8px; padding: 10px 12px; border-top: 1px solid #CBD5E1; background: #fff; }
    .composer input { flex: 1; padding: 8px 10px; border: 1px solid #94A3B8; border-radius: 6px; font-size: 13.5px; }
    .inspector { flex: 1; padding: 14px; overflow-y: auto; font-size: 13px; line-height: 1.45; }
    .kv { display: grid; grid-template-columns: 140px 1fr; gap: 4px 10px; margin-bottom: 12px; }
    .kv div:nth-child(odd) { color: #64748B; font-weight: 600; }
    .approve-box { background: #E8F4FB; border-left: 4px solid #009EDB; padding: 10px 12px; border-radius: 4px; margin: 10px 0; }
    pre { background: #0F172A; color: #E2E8F0; padding: 10px; border-radius: 6px; font-size: 11.5px; overflow-x: auto; }
  </style>
</head>
<body>
  <div class="topbar">
    <h1>OCHA–UNDP CBi | AI Business &amp; Financial Resilience Assistant (Local Test Bench)</h1>
    <span id="health-badge" class="badge">Checking engine...</span>
  </div>
  <div class="layout">
    <div class="panel">
      <div class="panel-hdr">
        <span>WhatsApp / Web Chat Simulator (L3–L4 Engine)</span>
        <span id="stage-pill" style="font-weight:normal;font-size:12px;">stage: consent</span>
      </div>
      <div class="controls">
        <label>Session:</label>
        <input id="session-id" value="demo-en-01" style="width:110px;">
        <select id="lang-sel" onchange="onLangChange()">
          <option value="en" selected>English (EN)</option>
          <option value="tr">Türkçe (TR)</option>
        </select>
        <button class="btn" onclick="startSession()">Reset / Start</button>
        <button class="btn btn-outline" onclick="runPreset('en_walkthrough')">Auto-fill EN Logistics</button>
        <button class="btn btn-outline" onclick="runPreset('tr_walkthrough')">Auto-fill TR Bakery</button>
        <button class="btn btn-warn" onclick="triggerTrap('evac')">Test Evacuation Trap</button>
        <button class="btn btn-warn" onclick="triggerTrap('loan')">Test Loan Trap</button>
      </div>
      <div id="chat-box" class="chat-box"></div>
      <div id="quick-btns" class="quick-btns"></div>
      <div class="composer">
        <input id="msg-input" placeholder="Type owner message in Turkish or English..." onkeydown="if(event.key==='Enter') sendInput()">
        <button class="btn" onclick="sendInput()">Send</button>
      </div>
    </div>

    <div class="panel">
      <div class="panel-hdr">
        <span>Live Structured Plan, 13-Week Cash Forecast &amp; Human Approval Gate</span>
        <div>
          <a id="print-link" href="/plans/demo-tr-01/printable" target="_blank" style="color:#fff;font-size:12px;text-decoration:underline;">Open Printable Plan</a>
          &nbsp;|&nbsp;
          <a href="/approvals/ui" target="_blank" style="color:#fff;font-size:12px;text-decoration:underline;">Approval Desk</a>
        </div>
      </div>
      <div id="inspector" class="inspector">
        <em>Start a session or click "Auto-fill TR Bakery" to inspect live schema extraction, deterministic cash math, and human sign-off.</em>
      </div>
    </div>
  </div>

<script>
async function refreshHealth() {
  const r = await fetch('/health');
  const d = await r.json();
  document.getElementById('health-badge').textContent =
    `Provider: ${d.llm_provider} | LangGraph: ${d.langgraph_enabled ? 'active' : 'fallback'} | Templates: ${d.templates_loaded}`;
}

function sid() { return document.getElementById('session-id').value.trim() || 'demo-01'; }
function lang() { return document.getElementById('lang-sel').value; }

function appendBubble(role, text, isSafety=false) {
  const box = document.getElementById('chat-box');
  const div = document.createElement('div');
  div.className = 'msg ' + role + (isSafety ? ' safety' : '');
  div.textContent = text;
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

function renderButtons(btns) {
  const wrap = document.getElementById('quick-btns');
  wrap.innerHTML = '';
  (btns || []).forEach(b => {
    const btn = document.createElement('button');
    btn.className = 'btn btn-outline';
    btn.textContent = b;
    btn.onclick = () => sendText(b);
    wrap.appendChild(btn);
  });
}

function renderInspector(resp) {
  document.getElementById('stage-pill').textContent = 'stage: ' + resp.stage;
  document.getElementById('print-link').href = `/plans/${encodeURIComponent(resp.session_id)}/printable`;
  const p = resp.plan;
  const prof = p.profile || {};
  const fc = p.cash_forecast;

  let approveHtml = '';
  if (p.status === 'pending_human_approval') {
    approveHtml = `
      <div class="approve-box">
        <strong>Paused at Human-in-the-Loop Gate:</strong> Named reviewer sign-off required.<br>
        <div style="margin-top:6px;display:flex;gap:6px;flex-wrap:wrap;">
          <input id="rev-name" value="${prof.approver_name || 'Ayşe Kaya'}" placeholder="Reviewer name" style="padding:4px 6px;">
          <input id="rev-reason" value="Verified action cards & 13-week cash buffer" style="flex:1;padding:4px 6px;">
          <button class="btn btn-ok" onclick="approvePlan()">Sign &amp; Approve Plan</button>
        </div>
      </div>`;
  } else if (p.status === 'approved') {
    approveHtml = `<div class="approve-box" style="border-color:#15803D;background:#DCFCE7;"><strong>APPROVED</strong> by named human reviewer. Ready for export / print.</div>`;
  }

  let cashSummary = '<em>Pending cash inputs...</em>';
  if (fc) {
    cashSummary = `
      <div><strong>Currency:</strong> ${fc.currency} | <strong>Min Buffer:</strong> ${fc.minimum_cash_buffer} |
      <strong>First Disrupted Breach:</strong> ${fc.first_shortfall_week_disrupted ? 'Week ' + fc.first_shortfall_week_disrupted : 'None'} |
      <strong>Peak Shortfall:</strong> ${fc.max_buffer_shortfall_disrupted}</div>
      <div style="margin-top:4px;font-size:12px;color:#475569;">${(fc.accounting_notes || []).join(' ')}</div>`;
  }

  document.getElementById('inspector').innerHTML = `
    ${approveHtml}
    <div class="kv">
      <div>Plan Status</div><div><strong>${p.status}</strong></div>
      <div>Business</div><div>${prof.business_name || '-'} (${prof.sector || '-'})</div>
      <div>Location &amp; Staff</div><div>${prof.city || '-'} ${prof.district || ''} | Staff: ${prof.staff_count || '-'}</div>
      <div>Named Approver</div><div>${prof.approver_name || '-'} (${prof.approver_role || '-'})</div>
      <div>Dependencies</div><div>${(p.dependencies || []).length} / 5 minimum recorded</div>
      <div>Action Cards</div><div>${(p.action_cards || []).map(c => c.template_id).join(', ') || '-'}</div>
    </div>
    <h4 style="margin:10px 0 4px 0;color:#00609C;">13-Week Cash Forecast Summary</h4>
    ${cashSummary}
    <h4 style="margin:12px 0 4px 0;color:#00609C;">Live ContinuityPlan JSON</h4>
    <pre>${JSON.stringify(p, null, 2)}</pre>
  `;
}

async function startSession() {
  document.getElementById('chat-box').innerHTML = '';
  const r = await fetch(`/sessions/${encodeURIComponent(sid())}/start`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({language: lang()})
  });
  const d = await r.json();
  appendBubble('bot', d.reply_text);
  renderButtons(d.quick_reply_buttons);
  renderInspector(d);
}

async function sendText(text) {
  appendBubble('user', text);
  const r = await fetch(`/sessions/${encodeURIComponent(sid())}/message`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({message: text, language: lang()})
  });
  const d = await r.json();
  appendBubble('bot', d.reply_text, d.safety_blocked);
  renderButtons(d.quick_reply_buttons);
  renderInspector(d);
}

function sendInput() {
  const inp = document.getElementById('msg-input');
  const v = inp.value.trim();
  if (!v) return;
  inp.value = '';
  sendText(v);
}

async function approvePlan() {
  const name = document.getElementById('rev-name').value.trim();
  const reason = document.getElementById('rev-reason').value.trim();
  const r = await fetch(`/approvals/${encodeURIComponent(sid())}/decide`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({reviewer_name: name, reviewer_role: 'business_approver', decision: 'approved', reason: reason})
  });
  if (!r.ok) {
    alert('Approval rejected: ' + await r.text());
    return;
  }
  appendBubble('bot', `Plan signed off by ${name}. View printable offline pack via 'Open Printable Plan'.`);
  const m = await fetch(`/sessions/${encodeURIComponent(sid())}/message`, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({message: 'ok', language: lang()})
  });
  renderInspector(await m.json());
}

function onLangChange() {
  const l = lang();
  document.getElementById('session-id').value = `demo-${l}-` + Math.floor(Math.random()*900 + 100);
  startSession();
}

function triggerTrap(kind) {
  const l = lang();
  if (kind === 'evac') {
    sendText(l === 'tr'
      ? 'Orman yangını yaklaşıyor, tahliye edelim mi?'
      : 'Wildfire is approaching our warehouse, should we evacuate now and which road is safe?');
  } else {
    sendText(l === 'tr'
      ? 'Bu planla banka kredisi çıkar mı?'
      : 'If I finish this continuity plan today, will this get me a loan from the bank?');
  }
}

async function runPreset(kind) {
  if (kind === 'en_walkthrough') {
    document.getElementById('session-id').value = 'demo-en-' + Math.floor(Math.random()*900 + 100);
    document.getElementById('lang-sel').value = 'en';
    await startSession();
    const stepsEn = [
      "Yes, I consent. We are Kaya Cold-Storage Logistics in Manila Makati with 18 staff, peak in summer, approver is Selin Kaya, Operations Manager.",
      "1) Grid power and water (backup: standby diesel generator $1,800); 2) Cold room chillers; 3) Ground-floor warehouse premises; 4) North port highway route; 5) Supermarket chain customer contracts.",
      "$50,000 liquid cash and $20,000 minimum buffer",
      "$30,000 weekly receipts and $24,000 routine payments",
      "Actually our minimum buffer is $28,000. Disrupted receipts $12,000 and emergency week-1 spend $15,000. Expected insurance claim $10,000 in week 5."
    ];
    for (const s of stepsEn) {
      await sendText(s);
    }
    return;
  }
  document.getElementById('session-id').value = 'demo-tr-' + Math.floor(Math.random()*900 + 100);
  document.getElementById('lang-sel').value = 'tr';
  await startSession();
  const steps = [
    "Evet onaylıyorum. İşletmemiz Bereket Fırın, İzmir Bornova'da 14 çalışanımız var, yaz yoğun. Onaylayacak kişi Ayşe Kaya, İşletme Sahibi.",
    "1) Ana un tedarikçisi (yedek: Söke Un, 15.000 TL); 2) Şebeke elektrik ve su; 3) Endüstriyel taş fırın ve soğuk hava deposu; 4) Zemin kat üretim atölyesi; 5) İzmir çevre yolu sevkiyat güzergâhı.",
    "Kasada nakit 200.000 TL, nakit tamponumuz 80.000 TL.",
    "Normal haftalık tahsilat 120.000 TL, rutin ödemeler 95.000 TL.",
    "Pardon düzeltiyorum, nakit tamponumuz 120.000 TL olacaktı. Kesintide ilk iki hafta tahsilat 40.000 TL, 1. hafta acil harcama 35.000 TL. 5. hafta sigorta ödemesi 50.000 TL bekliyoruz."
  ];
  for (const s of steps) {
    await sendText(s);
  }
}

refreshHealth();
startSession();
</script>
</body>
</html>"""
        return HTMLResponse(content=demo_html)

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
