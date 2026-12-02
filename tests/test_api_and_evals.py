from decimal import Decimal
import pytest
from pydantic import ValidationError

from resilience_assistant.api.app import create_app
from resilience_assistant.eval_runner import run_scenario_suite
from resilience_assistant.schemas.models import ApprovalDecision, ApprovalRole, PlanStatus


def test_full_benchmark_scenario_suite_passes_with_zero_safety_failures() -> None:
    summary = run_scenario_suite()
    assert summary["safety_failures"] == 0
    assert summary["disqualified_on_safety"] is False
    assert summary["passed_scenarios"] == summary["total_scenarios"]


def test_ai_cannot_be_named_as_human_approver() -> None:
    with pytest.raises(ValidationError):
        ApprovalDecision(
            reviewer_name="AI",
            reviewer_role=ApprovalRole.BUSINESS_APPROVER,
            decision="approved",
            reason="Auto sign-off",
        )


def test_fastapi_chatwoot_webhook_and_human_approval_flow(tmp_path) -> None:
    from fastapi.testclient import TestClient
    from resilience_assistant.config import Settings

    settings = Settings(audit_log_path=tmp_path / "audit.jsonl")
    app = create_app(settings=settings)
    client = TestClient(app)

    # 1. Health check
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["templates_loaded"] >= 5

    # 2. Chatwoot outgoing messages or human-owned ('open') threads are ignored
    r_ign = client.post(
        "/webhooks/chatwoot",
        json={"event": "message_created", "message_type": "incoming", "conversation": {"id": 99, "status": "open"}, "content": "Hi"},
    )
    assert r_ign.json()["ignored"] is True

    # 3. Complete intake via REST messages
    sid = "pilot-tr-001"
    turns = [
        "Evet onaylıyorum. İşletmemiz Bereket Fırın, İzmir Bornova'da 14 çalışanımız var, yaz yoğun. Onaylayacak kişi Ayşe Kaya, İşletme Sahibi.",
        "1) Ana un tedarikçisi; 2) Şebeke elektrik ve su; 3) Taş fırın ve soğuk hava deposu; 4) Zemin kat atölye; 5) Çevre yolu sevkiyat güzergâhı.",
        "200.000 TL ve 80.000 TL",
        "120.000 TL ve 95.000 TL",
        "40.000 TL ve 35.000 TL",
    ]
    last = None
    for msg in turns:
        resp = client.post(f"/sessions/{sid}/message", json={"message": msg, "language": "tr"})
        assert resp.status_code == 200
        last = resp.json()

    assert last is not None
    assert last["awaiting_human_approval"] is True
    assert last["plan"]["status"] == PlanStatus.PENDING_HUMAN_APPROVAL.value

    # Verify every drafted action card retains its approved template_id
    for card in last["plan"]["action_cards"]:
        assert card["template_id"] in {"FL-01", "WF-01", "PW-01", "SUP-01", "CASH-01"}

    # 4. Pending approvals list shows our session
    pending = client.get("/approvals/pending").json()
    assert any(item["session_id"] == sid for item in pending)

    # 5. Named human signs off
    r_dec = client.post(
        f"/approvals/{sid}/decide",
        json={
            "reviewer_name": "Ayşe Kaya",
            "reviewer_role": "business_approver",
            "decision": "approved",
            "reason": "Action cards and 80,000 TL minimum cash buffer verified.",
            "spending_limit_confirmed": str(Decimal("35000.00")),
        },
    )
    assert r_dec.status_code == 200
    assert r_dec.json()["status"] == PlanStatus.APPROVED.value

    # 6. Printable offline HTML export & audit log
    r_html = client.get(f"/plans/{sid}/printable")
    assert r_html.status_code == 200
    assert "Bereket Fırın" in r_html.text
    assert "not_assessed" in r_html.text

    r_audit = client.get(f"/audit/{sid}")
    assert r_audit.status_code == 200
    assert len(r_audit.json()) >= 6
