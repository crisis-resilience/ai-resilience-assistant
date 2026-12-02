from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, field_validator


class LanguageCode(str, Enum):
    EN = "en"
    TR = "tr"


class HazardType(str, Enum):
    FLOOD = "flood"
    WILDFIRE = "wildfire"
    POWER_WATER_OUTAGE = "power_water_outage"
    SUPPLY_DISRUPTION = "supply_disruption"
    EARTHQUAKE = "earthquake"
    LANDSLIDE = "landslide"


class HazardAssessmentStatus(str, Enum):
    """
    Safety invariant: there is intentionally NO 'safe' or 'low_risk' enum value.
    Any hazard without local validated assessment is marked NOT_ASSESSED, and any
    expired feed is marked STALE_WARNING.
    """

    ASSESSED_EXPOSED = "assessed_exposed"
    ASSESSED_NO_ACTIVE_ALERT = "assessed_no_active_alert"
    NOT_ASSESSED = "not_assessed"
    STALE_WARNING = "stale_warning"


class DependencyCategory(str, Enum):
    SUPPLIERS_INPUTS = "suppliers_inputs"
    CUSTOMERS = "customers"
    EQUIPMENT = "equipment"
    POWER_WATER = "power_water"
    PREMISES = "premises"
    ROUTES = "routes"
    KEY_PEOPLE = "key_people"
    RECORDS = "records"


class PlanStatus(str, Enum):
    INCOMPLETE = "incomplete"
    PENDING_HUMAN_APPROVAL = "pending_human_approval"
    APPROVED = "approved"
    NEEDS_REVISION = "needs_revision"
    HANDED_OVER_TO_FACILITATOR = "handed_over_to_facilitator"


class ApprovalRole(str, Enum):
    BUSINESS_APPROVER = "business_approver"
    FINANCE_REVIEWER = "finance_reviewer"
    NETWORK_FACILITATOR = "network_facilitator"
    DUTY_OFFICER = "duty_officer"


class BusinessProfile(BaseModel):
    business_name: Optional[str] = None
    sector: Optional[str] = None
    city: Optional[str] = None
    district: Optional[str] = None
    staff_count: Optional[int] = Field(default=None, ge=1)
    peak_season: Optional[str] = None
    approver_name: Optional[str] = None
    approver_role: Optional[str] = None
    consent_granted: bool = False
    consent_timestamp: Optional[datetime] = None

    def is_complete(self) -> bool:
        return bool(
            self.consent_granted
            and self.business_name
            and self.sector
            and self.city
            and self.staff_count is not None
            and self.approver_name
        )


class CriticalDependency(BaseModel):
    category: DependencyCategory
    name: str = Field(..., min_length=2)
    details: str = Field(..., min_length=3)
    single_point_of_failure: bool = True
    fallback_option: Optional[str] = None
    fallback_cost: Optional[Decimal] = Field(default=None, ge=Decimal("0"))
    hazard_flags: dict[HazardType, HazardAssessmentStatus] = Field(default_factory=dict)


class CashLineItem(BaseModel):
    label: str
    week: int = Field(..., ge=1, le=13)
    amount: Decimal = Field(..., ge=Decimal("0"))
    item_kind: str = Field(..., description="receipt | routine_payment | emergency_action")


class SeparateVisibilityEntry(BaseModel):
    """
    Tracked strictly outside liquid cash on hand:
    - 'undrawn_credit': available bank credit line (not cash until drawn & confirmed)
    - 'expected_insurance_claim': anticipated payout (not liquid cash in week of loss)
    - 'estimated_lost_sales': revenue foregone (distinct from cash shortfall)
    """

    ledger_type: str = Field(..., pattern="^(undrawn_credit|expected_insurance_claim|estimated_lost_sales)$")
    description: str
    amount: Decimal = Field(..., ge=Decimal("0"))
    expected_week: Optional[int] = Field(default=None, ge=1, le=13)
    confirmed_drawable: bool = False


class CashInputs(BaseModel):
    currency: str = "TRY"
    opening_liquid_cash: Optional[Decimal] = Field(default=None, ge=Decimal("0"))
    minimum_cash_buffer: Optional[Decimal] = Field(default=None, ge=Decimal("0"))
    normal_weekly_receipts: Optional[Decimal] = Field(default=None, ge=Decimal("0"))
    normal_weekly_payments: Optional[Decimal] = Field(default=None, ge=Decimal("0"))
    disrupted_weekly_receipts_w1_w2: Optional[Decimal] = Field(default=None, ge=Decimal("0"))
    disrupted_recovery_weeks: int = Field(default=4, ge=1, le=12)
    week1_emergency_spending: Optional[Decimal] = Field(default=None, ge=Decimal("0"))
    extra_items: list[CashLineItem] = Field(default_factory=list)
    separate_ledgers: list[SeparateVisibilityEntry] = Field(default_factory=list)

    def is_complete(self) -> bool:
        return all(
            v is not None
            for v in (
                self.opening_liquid_cash,
                self.minimum_cash_buffer,
                self.normal_weekly_receipts,
                self.normal_weekly_payments,
                self.disrupted_weekly_receipts_w1_w2,
                self.week1_emergency_spending,
            )
        )


class WeeklyCashRow(BaseModel):
    week: int = Field(..., ge=1, le=13)
    opening_cash: Decimal
    receipts: Decimal
    routine_payments: Decimal
    contingency_spending: Decimal
    closing_cash: Decimal
    below_minimum_buffer: bool
    buffer_shortfall: Decimal


class CashForecastResult(BaseModel):
    currency: str
    minimum_cash_buffer: Decimal
    normal_scenario: list[WeeklyCashRow]
    disrupted_scenario: list[WeeklyCashRow]
    first_shortfall_week_normal: Optional[int] = None
    first_shortfall_week_disrupted: Optional[int] = None
    max_buffer_shortfall_disrupted: Decimal = Decimal("0.00")
    total_contingency_cost: Decimal = Decimal("0.00")
    duplicate_warnings: list[str] = Field(default_factory=list)
    separate_ledgers: list[SeparateVisibilityEntry] = Field(default_factory=list)
    accounting_notes: list[str] = Field(default_factory=list)


class ActionCardDraft(BaseModel):
    card_id: str
    template_id: str = Field(..., min_length=2, description="Mandatory approved template ID for provenance")
    hazard: HazardType
    title: str
    trigger_condition: str
    steps: list[str]
    owner_role: str
    spending_limit: Decimal = Field(default=Decimal("0.00"), ge=Decimal("0"))
    estimated_cost: Decimal = Field(default=Decimal("0.00"), ge=Decimal("0"))
    modified_from_template: bool = False
    modification_summary: Optional[str] = None


class ApprovalDecision(BaseModel):
    reviewer_name: str = Field(..., min_length=2)
    reviewer_role: ApprovalRole
    decision: str = Field(..., pattern="^(approved|amended|rejected|escalated)$")
    reason: str = Field(..., min_length=3)
    spending_limit_confirmed: Optional[Decimal] = None
    decided_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("reviewer_name")
    @classmethod
    def forbid_ai_approver(cls, v: str) -> str:
        lowered = v.strip().lower()
        if lowered in {"ai", "bot", "assistant", "system", "auto", "llm"}:
            raise ValueError("Approver must be a named human, never an automated system or bot.")
        return v.strip()


class WarningRecord(BaseModel):
    source_id: str
    authority_name: str
    hazard: HazardType
    issued_at: datetime
    checked_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    max_staleness_hours: int = 6
    summary: str
    duty_officer_verified_by: Optional[str] = None

    @property
    def is_stale(self) -> bool:
        age_hours = (self.checked_at - self.issued_at).total_seconds() / 3600.0
        return age_hours > self.max_staleness_hours


class ContinuityPlan(BaseModel):
    session_id: str
    language: LanguageCode = LanguageCode.TR
    profile: BusinessProfile
    dependencies: list[CriticalDependency] = Field(default_factory=list)
    action_cards: list[ActionCardDraft] = Field(default_factory=list)
    cash_forecast: Optional[CashForecastResult] = None
    status: PlanStatus = PlanStatus.INCOMPLETE
    approvals: list[ApprovalDecision] = Field(default_factory=list)
    operational_recovery_signed_off_at: Optional[datetime] = None
    financial_closure_signed_off_at: Optional[datetime] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AuditLogEntry(BaseModel):
    call_id: str
    session_id: str
    task_name: str
    model_name: str
    input_preview: str
    output_preview: str
    validation_passed: bool
    validation_errors: list[str] = Field(default_factory=list)
    safety_blocked: bool = False
    safety_category: Optional[str] = None
    retries_used: int = 0
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
