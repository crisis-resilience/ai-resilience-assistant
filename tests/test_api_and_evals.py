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


def test_english_switching_and_step_by_step_intake(tmp_path) -> None:
    from fastapi.testclient import TestClient
    from resilience_assistant.config import Settings

    app = create_app(settings=Settings(audit_log_path=tmp_path / "audit_en.jsonl"))
    client = TestClient(app)

    # Start in Turkish first, then switch the SAME session ID to English via /start
    r_tr = client.post("/sessions/demo-switch/start", json={"language": "tr"}).json()
    assert "hoş geldiniz" in r_tr["reply_text"]

    r_en = client.post("/sessions/demo-switch/start", json={"language": "en"}).json()
    assert "Welcome to the CBi Business" in r_en["reply_text"]
    assert r_en["plan"]["language"] == "en"
    assert "Yes, I consent" in r_en["quick_reply_buttons"]

    # Step-by-step interactive English turns (one question at a time, non-Turkish city)
    steps = [
        ("Yes, I consent", "profile_name"),
        ("Sunrise Bakery, retail food", "profile_location"),
        ("Manila Makati, 10 staff, peak in December", "profile_approver"),
        ("Paul Vercoustre, Owner", "dependencies"),
        (
            "1) Main flour supplier; 2) Grid power and water; 3) Commercial ovens; 4) Ground-floor shop; 5) City delivery route",
            "cash_opening",
        ),
        ("$40,000 and $15,000", "cash_normal"),
        ("$22,000 and $18,000", "cash_disrupted"),
        ("$8,000 and $10,000", "pending_human_approval"),
    ]
    last = None
    for text, expected_stage in steps:
        res = client.post("/sessions/demo-switch/message", json={"message": text, "language": "en"})
        assert res.status_code == 200
        last = res.json()
        assert last["stage"] == expected_stage, f"Failed on {text!r}: got {last['stage']} ({last['reply_text']})"

    assert last is not None
    assert last["awaiting_human_approval"] is True
    assert last["plan"]["profile"]["city"] == "Manila"
    assert last["plan"]["action_cards"][0]["title"].startswith(("Flood Watch", "Wildfire", "Utility", "Supplier", "Cash"))

