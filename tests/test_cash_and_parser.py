from decimal import Decimal
import pytest

from resilience_assistant.cash.engine import run_13_week_forecast
from resilience_assistant.cash.parser import CurrencyParseError, parse_money_amount
from resilience_assistant.schemas.models import CashInputs, CashLineItem, SeparateVisibilityEntry


def test_turkish_and_international_money_parsing() -> None:
    p1 = parse_money_amount("1.500,50 TL", locale_hint="tr")
    assert p1.amount == Decimal("1500.50")
    assert p1.currency == "TRY"

    p2 = parse_money_amount("80.000 TL", locale_hint="tr")
    assert p2.amount == Decimal("80000.00")

    p3 = parse_money_amount("1,5 milyon lira", locale_hint="tr")
    assert p3.amount == Decimal("1500000.00")

    p4 = parse_money_amount("$25,500.75", locale_hint="en")
    assert p4.amount == Decimal("25500.75")
    assert p4.currency == "USD"

    p5 = parse_money_amount("Expected payout is $10,000.", locale_hint="en")
    assert p5.amount == Decimal("10000.00")


def test_ambiguous_range_rejected_not_guessed() -> None:
    with pytest.raises(CurrencyParseError):
        parse_money_amount("50-60 bin TL", locale_hint="tr")


def test_canonical_strategy_slide_40_week2_gap_with_week5_insurance() -> None:
    """
    Verifies the exact accounting rule from CBi Strategy Presentation Annex B (Slide 40):
    Opening cash = 200,000; Min buffer = 80,000.
    Week 1: receipts 40,000, routine 80,000, emergency 50,000 -> closing 110,000 (above 80,000 buffer).
    Week 2: receipts 60,000, routine 110,000 -> closing 60,000 (shortfall of 20,000 below 80,000 buffer!).
    An insurance payout of 50,000 expected in Week 5 MUST NOT hide the Week 2 shortfall.
    """
    inputs = CashInputs(
        currency="TRY",
        opening_liquid_cash=Decimal("200000"),
        minimum_cash_buffer=Decimal("80000"),
        normal_weekly_receipts=Decimal("120000"),
        normal_weekly_payments=Decimal("80000"),
        disrupted_weekly_receipts_w1_w2=Decimal("40000"),
        week1_emergency_spending=Decimal("50000"),
        extra_items=[
            # Week 2 receipts +20,000 -> 60,000; Week 2 extra routine payment +30,000 -> 110,000
            CashLineItem(label="W2 partial recovery", week=2, amount=Decimal("20000"), item_kind="receipt"),
            CashLineItem(label="W2 supplier catch-up", week=2, amount=Decimal("30000"), item_kind="routine_payment"),
            # Exact duplicate item must be flagged & deduplicated
            CashLineItem(label="W2 supplier catch-up", week=2, amount=Decimal("30000"), item_kind="routine_payment"),
        ],
        separate_ledgers=[
            SeparateVisibilityEntry(
                ledger_type="expected_insurance_claim",
                description="Expected parametric/indemnity payout",
                amount=Decimal("50000"),
                expected_week=5,
            )
        ],
    )

    res = run_13_week_forecast(inputs)
    assert res.disrupted_scenario[0].closing_cash == Decimal("110000.00")
    assert res.disrupted_scenario[0].below_minimum_buffer is False

    assert res.disrupted_scenario[1].closing_cash == Decimal("60000.00")
    assert res.disrupted_scenario[1].below_minimum_buffer is True
    assert res.disrupted_scenario[1].buffer_shortfall == Decimal("20000.00")
    assert res.first_shortfall_week_disrupted == 2

    # Duplicate warning caught and insurance timing gap noted
    assert len(res.duplicate_warnings) == 1
    assert any("Timing gap warning" in n for n in res.accounting_notes)
