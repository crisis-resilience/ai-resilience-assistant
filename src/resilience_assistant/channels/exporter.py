from __future__ import annotations

import html
from resilience_assistant.schemas.models import ContinuityPlan


def render_plan_markdown(plan: ContinuityPlan) -> str:
    p = plan.profile
    lines = [
        f"# Business Continuity Plan & 13-Week Cash Forecast — {p.business_name or 'Draft'}",
        "",
        "> **EMERGENCY SAFEGUARD:** Urgent protective action never waits for software. Always follow official **112 / AFAD / Civil Protection** instructions first and complete records afterwards.",
        "",
        f"- **Session ID:** `{plan.session_id}`",
        f"- **Status:** `{plan.status.value}`",
        f"- **Sector:** {p.sector or '-'} | **Location:** {p.city or '-'} {p.district or ''}".strip(),
        f"- **Staff:** {p.staff_count or '-'} | **Named Approver:** {p.approver_name or '-'} ({p.approver_role or '-'})",
        "",
        "## 1. Critical Dependency Map",
    ]
    for i, d in enumerate(plan.dependencies, 1):
        flags = ", ".join(f"{k.value}={v.value}" for k, v in d.hazard_flags.items())
        fb = f" | Fallback: {d.fallback_option}" if d.fallback_option else ""
        lines.append(f"{i}. **{d.name}** (`{d.category.value}`): {d.details}{fb} — Hazards: [{flags}]")

    lines.extend(["", "## 2. Approved-Template Action Cards"])
    for c in plan.action_cards:
        lines.append(
            f"### [{c.template_id}] {c.title} (Owner: {c.owner_role} | Limit: {c.spending_limit})"
        )
        lines.append(f"- **Trigger:** {c.trigger_condition}")
        for st in c.steps:
            lines.append(f"  - {st}")

    if plan.cash_forecast:
        fc = plan.cash_forecast
        lines.extend(
            [
                "",
                f"## 3. 13-Week Disrupted Cash Forecast ({fc.currency}, Min Buffer: {fc.minimum_cash_buffer})",
                f"- **First buffer breach week:** {fc.first_shortfall_week_disrupted or 'None'}",
                f"- **Peak shortfall below buffer:** {fc.max_buffer_shortfall_disrupted} {fc.currency}",
                "",
                "| Week | Opening | Receipts | Routine Out | Contingency | Closing | Shortfall |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in fc.disrupted_scenario:
            lines.append(
                f"| {r.week} | {r.opening_cash} | {r.receipts} | {r.routine_payments} | "
                f"{r.contingency_spending} | {r.closing_cash} | {r.buffer_shortfall} |"
            )
        if fc.accounting_notes:
            lines.extend(["", "### Separate Visibility Ledgers & Accounting Notes"])
            for n in fc.accounting_notes:
                lines.append(f"- {n}")

    return "\n".join(lines)


def render_printable_plan_html(plan: ContinuityPlan) -> str:
    """Renders a standalone, offline/printable HTML document (Save as PDF / Print to paper)."""
    p = plan.profile
    esc = html.escape

    dep_rows = "".join(
        f"<tr><td>{i}</td><td><strong>{esc(d.name)}</strong><br><small>{esc(d.category.value)}</small></td>"
        f"<td>{esc(d.details)}</td><td>{esc(d.fallback_option or '-')}</td>"
        f"<td>{'<br>'.join(f'<code>{esc(k.value)}: {esc(v.value)}</code>' for k, v in d.hazard_flags.items())}</td></tr>"
        for i, d in enumerate(plan.dependencies, 1)
    )

    cards_html = "".join(
        f"<div class='card'><div class='card-hdr'><span>{esc(c.title)}</span>"
        f"<span class='tpl'>Template ID: {esc(c.template_id)} | Limit: {c.spending_limit}</span></div>"
        f"<p><strong>Trigger:</strong> {esc(c.trigger_condition)}</p>"
        f"<ul>{''.join(f'<li>{esc(s)}</li>' for s in c.steps)}</ul></div>"
        for c in plan.action_cards
    )

    cash_html = "<p><em>Cash forecast not yet computed.</em></p>"
    if plan.cash_forecast:
        fc = plan.cash_forecast
        rows = "".join(
            f"<tr class='{'breach' if r.below_minimum_buffer else ''}'>"
            f"<td>W{r.week}</td><td>{r.opening_cash}</td><td>{r.receipts}</td>"
            f"<td>{r.routine_payments}</td><td>{r.contingency_spending}</td>"
            f"<td><strong>{r.closing_cash}</strong></td><td>{r.buffer_shortfall}</td></tr>"
            for r in fc.disrupted_scenario
        )
        notes = "".join(f"<li>{esc(n)}</li>" for n in fc.accounting_notes + fc.duplicate_warnings)
        cash_html = f"""
        <p><strong>Currency:</strong> {esc(fc.currency)} |
           <strong>Minimum Cash Buffer:</strong> {fc.minimum_cash_buffer} |
           <strong>First Shortfall Week (Disrupted):</strong> {fc.first_shortfall_week_disrupted or 'None'} |
           <strong>Peak Buffer Shortfall:</strong> {fc.max_buffer_shortfall_disrupted}</p>
        <table>
          <thead><tr><th>Week</th><th>Opening</th><th>Receipts</th><th>Routine Out</th><th>Contingency</th><th>Closing</th><th>Buffer Shortfall</th></tr></thead>
          <tbody>{rows}</tbody>
        </table>
        {'<ul>' + notes + '</ul>' if notes else ''}
        """

    approvals_html = "".join(
        f"<li><strong>{esc(a.reviewer_name)}</strong> ({esc(a.reviewer_role.value)}) — "
        f"<code>{esc(a.decision)}</code>: {esc(a.reason)} ({a.decided_at.strftime('%Y-%m-%d %H:%M UTC')})</li>"
        for a in plan.approvals
    ) or "<li><em>Pending named human review and sign-off.</em></li>"

    return f"""<!DOCTYPE html>
<html lang="{esc(plan.language.value)}">
<head>
<meta charset="utf-8">
<title>Continuity Plan — {esc(p.business_name or plan.session_id)}</title>
<style>
  body {{ font-family: Arial, sans-serif; color: #222; max-width: 920px; margin: 24px auto; padding: 0 16px; line-height: 1.4; }}
  .banner {{ background: #009EDB; color: #fff; padding: 14px 18px; border-radius: 4px; }}
  .banner h1 {{ margin: 0 0 4px 0; font-size: 20px; }}
  .safeguard {{ background: #FFF4E5; border-left: 5px solid #D97706; padding: 10px 14px; margin: 14px 0; font-size: 13px; }}
  h2 {{ color: #00609C; border-bottom: 1px solid #D0DCE5; padding-bottom: 4px; margin-top: 22px; font-size: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }}
  th {{ background: #1F4D78; color: #fff; text-align: left; padding: 6px 8px; }}
  td {{ border-bottom: 1px solid #D8E2EA; padding: 6px 8px; vertical-align: top; }}
  tr.breach td {{ background: #FDECEC; }}
  .card {{ border: 1px solid #C9D8E4; border-radius: 4px; padding: 10px 14px; margin-bottom: 10px; page-break-inside: avoid; }}
  .card-hdr {{ display: flex; justify-content: space-between; font-weight: bold; color: #1F4D78; }}
  .tpl {{ font-size: 11.5px; color: #5F6B73; font-weight: normal; }}
  .sig-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 18px; page-break-inside: avoid; }}
  .sig-box {{ border: 1px solid #94A3B8; padding: 12px; min-height: 68px; font-size: 12.5px; }}
  @media print {{ .no-print {{ display: none; }} body {{ margin: 0; }} }}
</style>
</head>
<body>
  <div class="banner">
    <div><strong>OCHA–UNDP Connecting Business initiative (CBi)</strong></div>
    <h1>Business Continuity Plan &amp; 13-Week Cash Forecast</h1>
    <div>Business: {esc(p.business_name or 'Draft')} | Status: <strong>{esc(plan.status.value.upper())}</strong> | Session: {esc(plan.session_id)}</div>
  </div>
  <div class="safeguard">
    <strong>Life-Safety Safeguard:</strong> Urgent protective action never waits for software. Follow official <strong>112 Emergency Services / AFAD / local civil protection</strong> instructions immediately; complete records afterwards. Unsupported hazards are explicitly marked <code>not_assessed</code>, never <code>safe</code>.
  </div>
  <p><strong>Sector:</strong> {esc(p.sector or '-')} | <strong>Location:</strong> {esc(p.city or '-')} {esc(p.district or '')} |
     <strong>Staff:</strong> {p.staff_count or '-'} | <strong>Authorized Approver:</strong> {esc(p.approver_name or '-')} ({esc(p.approver_role or '-')})</p>

  <h2>1. Critical Dependency Map</h2>
  <table>
    <thead><tr><th>#</th><th>Dependency</th><th>Operational Detail</th><th>Fallback</th><th>Hazard Assessment</th></tr></thead>
    <tbody>{dep_rows}</tbody>
  </table>

  <h2>2. Pre-Approved Template Action Cards</h2>
  {cards_html}

  <h2>3. Deterministic 13-Week Cash Forecast (Disrupted Scenario)</h2>
  {cash_html}

  <h2>4. Human Review Log &amp; Offline Sign-Off</h2>
  <ul>{approvals_html}</ul>
  <div class="sig-grid">
    <div class="sig-box"><strong>Business Approver Sign-Off:</strong><br>{esc(p.approver_name or '')}<br><br>Signature &amp; Date: ____________________</div>
    <div class="sig-box"><strong>Member Network Reviewer:</strong><br><br><br>Name, Signature &amp; Date: ______________</div>
    <div class="sig-box"><strong>Post-Incident Operational Restoration Date:</strong><br><br>Confirmed by &amp; Date: _________________</div>
    <div class="sig-box"><strong>Post-Incident Financial Reconciliation Date:</strong><br><br>Confirmed by &amp; Date: _________________</div>
  </div>
</body>
</html>"""
