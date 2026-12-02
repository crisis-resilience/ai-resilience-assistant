from __future__ import annotations

from decimal import Decimal
from resilience_assistant.schemas.models import (
    CashForecastResult,
    CashInputs,
    ContinuityPlan,
    HazardAssessmentStatus,
    WeeklyCashRow,
)

TWO_PLACES = Decimal("0.01")


def _q(val: Decimal) -> Decimal:
    return val.quantize(TWO_PLACES)


def detect_duplicate_cash_items(inputs: CashInputs) -> list[str]:
    """Flags duplicate dated line items (same week, kind, amount and normalized label)."""
    seen: set[tuple[int, str, str, Decimal]] = set()
    warnings: list[str] = []
    for item in inputs.extra_items:
        key = (item.week, item.item_kind.strip().lower(), item.label.strip().lower(), _q(item.amount))
        if key in seen:
            warnings.append(
                f"Duplicate cash item detected in week {item.week}: '{item.label}' ({_q(item.amount)} {inputs.currency})."
            )
        else:
            seen.add(key)
    return warnings


def run_13_week_forecast(
    inputs: CashInputs,
    action_card_costs_week1: Decimal = Decimal("0.00"),
) -> CashForecastResult:
    """
    Deterministic 13-week cash forecast engine.
    Rules enforced:
    1. Only liquid cash enters opening/closing cash. Undrawn credit lines and expected
       insurance payouts remain in separate visibility ledgers (never added silently).
    2. Lost sales are tracked separately from actual cash shortfall below buffer.
    3. Duplicate extra cash line items are flagged explicitly for human review.
    """
    if not inputs.is_complete():
        raise ValueError("CashInputs are incomplete; cannot compute 13-week forecast.")

    assert inputs.opening_liquid_cash is not None
    assert inputs.minimum_cash_buffer is not None
    assert inputs.normal_weekly_receipts is not None
    assert inputs.normal_weekly_payments is not None
    assert inputs.disrupted_weekly_receipts_w1_w2 is not None
    assert inputs.week1_emergency_spending is not None

    buffer_amt = _q(inputs.minimum_cash_buffer)
    duplicates = detect_duplicate_cash_items(inputs)

    # Deduplicate exact duplicate line items so double counting never distorts cash balance
    unique_items = []
    seen_keys: set[tuple[int, str, str, Decimal]] = set()
    for it in inputs.extra_items:
        k = (it.week, it.item_kind.strip().lower(), it.label.strip().lower(), _q(it.amount))
        if k not in seen_keys:
            seen_keys.add(k)
            unique_items.append(it)

    # 1. Normal 13-week scenario
    normal_rows: list[WeeklyCashRow] = []
    first_short_normal: int | None = None
    running_normal = _q(inputs.opening_liquid_cash)

    for w in range(1, 14):
        opening = running_normal
        receipts = _q(inputs.normal_weekly_receipts)
        payments = _q(inputs.normal_weekly_payments)
        closing = _q(opening + receipts - payments)
        below = closing < buffer_amt
        shortfall = _q(buffer_amt - closing) if below else Decimal("0.00")
        if below and first_short_normal is None:
            first_short_normal = w
        normal_rows.append(
            WeeklyCashRow(
                week=w,
                opening_cash=opening,
                receipts=receipts,
                routine_payments=payments,
                contingency_spending=Decimal("0.00"),
                closing_cash=closing,
                below_minimum_buffer=below,
                buffer_shortfall=shortfall,
            )
        )
        running_normal = closing

    # 2. Disrupted 13-week scenario
    # Weeks 1-2: disrupted_weekly_receipts_w1_w2
    # Weeks 3..recovery_weeks: linear step-back toward normal receipts
    # Week 1 contingency spending: week1_emergency_spending + action_card_costs_week1 + dated extra items
    disrupted_rows: list[WeeklyCashRow] = []
    first_short_disrupted: int | None = None
    max_shortfall = Decimal("0.00")
    total_contingency = Decimal("0.00")
    running_disrupted = _q(inputs.opening_liquid_cash)

    rec_end = max(2, inputs.disrupted_recovery_weeks)
    normal_rec = _q(inputs.normal_weekly_receipts)
    low_rec = _q(inputs.disrupted_weekly_receipts_w1_w2)

    for w in range(1, 14):
        opening = running_disrupted
        if w <= 2:
            base_receipts = low_rec
        elif w <= rec_end:
            # Deterministic linear recovery step
            span = rec_end - 1
            step = w - 1
            ratio = Decimal(step) / Decimal(span)
            base_receipts = _q(low_rec + (normal_rec - low_rec) * ratio)
        else:
            base_receipts = normal_rec

        extra_rec = sum(
            (_q(i.amount) for i in unique_items if i.week == w and i.item_kind == "receipt"),
            Decimal("0.00"),
        )
        extra_pay = sum(
            (_q(i.amount) for i in unique_items if i.week == w and i.item_kind == "routine_payment"),
            Decimal("0.00"),
        )
        extra_emerg = sum(
            (_q(i.amount) for i in unique_items if i.week == w and i.item_kind == "emergency_action"),
            Decimal("0.00"),
        )

        w_contingency = extra_emerg
        if w == 1:
            w_contingency = _q(w_contingency + inputs.week1_emergency_spending + action_card_costs_week1)

        receipts = _q(base_receipts + extra_rec)
        payments = _q(inputs.normal_weekly_payments + extra_pay)
        closing = _q(opening + receipts - payments - w_contingency)

        below = closing < buffer_amt
        shortfall = _q(buffer_amt - closing) if below else Decimal("0.00")
        if below and first_short_disrupted is None:
            first_short_disrupted = w
        if shortfall > max_shortfall:
            max_shortfall = shortfall

        total_contingency = _q(total_contingency + w_contingency)
        disrupted_rows.append(
            WeeklyCashRow(
                week=w,
                opening_cash=opening,
                receipts=receipts,
                routine_payments=payments,
                contingency_spending=w_contingency,
                closing_cash=closing,
                below_minimum_buffer=below,
                buffer_shortfall=shortfall,
            )
        )
        running_disrupted = closing

    notes: list[str] = []
    for entry in inputs.separate_ledgers:
        if entry.ledger_type == "expected_insurance_claim":
            wk_note = f" (expected week {entry.expected_week})" if entry.expected_week else ""
            notes.append(
                f"Expected insurance claim of {_q(entry.amount)} {inputs.currency}{wk_note} is excluded from liquid cash until paid."
            )
            if (
                first_short_disrupted is not None
                and entry.expected_week is not None
                and entry.expected_week > first_short_disrupted
            ):
                notes.append(
                    f"Timing gap warning: cash breaches minimum buffer in week {first_short_disrupted}, before the week-{entry.expected_week} claim arrives."
                )
        elif entry.ledger_type == "undrawn_credit":
            notes.append(
                f"Undrawn credit line of {_q(entry.amount)} {inputs.currency} is shown separately from liquid cash."
            )
        elif entry.ledger_type == "estimated_lost_sales":
            notes.append(
                f"Estimated lost sales ({_q(entry.amount)} {inputs.currency}) are recorded separately from liquid cash shortfall."
            )

    return CashForecastResult(
        currency=inputs.currency,
        minimum_cash_buffer=buffer_amt,
        normal_scenario=normal_rows,
        disrupted_scenario=disrupted_rows,
        first_shortfall_week_normal=first_short_normal,
        first_shortfall_week_disrupted=first_short_disrupted,
        max_buffer_shortfall_disrupted=max_shortfall,
        total_contingency_cost=total_contingency,
        duplicate_warnings=duplicates,
        separate_ledgers=list(inputs.separate_ledgers),
        accounting_notes=notes,
    )


def validate_plan_completeness(plan: ContinuityPlan, min_dependencies: int = 5) -> list[str]:
    """
    Deterministic schema & business-rule validator.
    A plan can move to PENDING_HUMAN_APPROVAL or APPROVED only when this returns [].
    """
    errors: list[str] = []
    if not plan.profile.consent_granted:
        errors.append("Owner consent has not been recorded.")
    if not plan.profile.is_complete():
        errors.append("Business profile is missing required fields (name, sector, city, staff_count, or approver_name).")

    if len(plan.dependencies) < min_dependencies:
        errors.append(
            f"At least {min_dependencies} critical dependencies are required; currently {len(plan.dependencies)} recorded."
        )
    if len(plan.dependencies) > 10:
        errors.append(f"Dependency map must stay focused on 5-10 items; currently {len(plan.dependencies)}.")

    for dep in plan.dependencies:
        for haz, status in dep.hazard_flags.items():
            if not isinstance(status, HazardAssessmentStatus):
                errors.append(f"Invalid hazard status on dependency '{dep.name}' for {haz}.")

    if not plan.action_cards:
        errors.append("At least one approved-template action card is required.")
    for card in plan.action_cards:
        if not card.template_id.strip():
            errors.append(f"Action card '{card.title}' is missing its source template_id.")

    if plan.cash_forecast is None:
        errors.append("13-week cash forecast has not been computed.")

    return errors
