from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Optional, TypedDict
from pydantic import BaseModel, Field

from resilience_assistant.cash.engine import run_13_week_forecast, validate_plan_completeness
from resilience_assistant.cash.parser import CurrencyParseError, parse_money_amount
from resilience_assistant.config import ContentLibrary, Settings
from resilience_assistant.llm.audit import AuditLogger
from resilience_assistant.llm.extractor import ExtractedTurnPatch, LLMService
from resilience_assistant.llm.safety import check_safety_guardrails
from resilience_assistant.schemas.models import (
    ActionCardDraft,
    ApprovalDecision,
    BusinessProfile,
    CashForecastResult,
    CashInputs,
    ContinuityPlan,
    CriticalDependency,
    DependencyCategory,
    HazardType,
    LanguageCode,
    PlanStatus,
    SeparateVisibilityEntry,
)


class TurnResponse(BaseModel):
    session_id: str
    stage: str
    reply_text: str
    quick_reply_buttons: list[str] = Field(default_factory=list)
    handed_over_to_human: bool = False
    awaiting_human_approval: bool = False
    safety_blocked: bool = False
    safety_category: Optional[str] = None
    plan: ContinuityPlan


class InterviewSessionState(BaseModel):
    session_id: str
    language: LanguageCode = LanguageCode.TR
    current_stage: str = "consent"
    retry_counts: dict[str, int] = Field(default_factory=dict)
    profile: BusinessProfile = Field(default_factory=BusinessProfile)
    dependencies: list[CriticalDependency] = Field(default_factory=list)
    cash_inputs: CashInputs = Field(default_factory=CashInputs)
    action_cards: list[ActionCardDraft] = Field(default_factory=list)
    cash_forecast: Optional[CashForecastResult] = None
    status: PlanStatus = PlanStatus.INCOMPLETE
    approvals: list[ApprovalDecision] = Field(default_factory=list)
    active_warnings: dict[HazardType, str] = Field(default_factory=dict)
    parse_errors_last_turn: list[str] = Field(default_factory=list)
    last_vague_item: Optional[str] = None
    handed_over_to_human: bool = False

    def to_continuity_plan(self) -> ContinuityPlan:
        return ContinuityPlan(
            session_id=self.session_id,
            language=self.language,
            profile=self.profile,
            dependencies=self.dependencies,
            action_cards=self.action_cards,
            cash_forecast=self.cash_forecast,
            status=self.status,
            approvals=self.approvals,
        )


class GraphStepEnvelope(TypedDict, total=False):
    state_json: str
    user_message: str
    response_json: str
    route: str


class InterviewEngine:
    """
    L3 form-filling interview running on an L4 explicit state graph.
    Code—never the language model—chooses each next step, runs all cash arithmetic,
    validates plan completeness, and pauses for named human sign-off.

    Uses LangGraph StateGraph (with PostgresSaver when DATABASE_URL is set, or
    MemorySaver otherwise) when installed, falling back cleanly to the identical
    deterministic node pipeline in minimal test environments.
    """

    MIN_DEPENDENCIES = 5

    def __init__(
        self,
        settings: Settings | None = None,
        content_library: ContentLibrary | None = None,
        llm_service: LLMService | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.content = content_library or ContentLibrary(self.settings.content_dir)
        self.audit = audit_logger or AuditLogger(self.settings.audit_log_path)
        self.llm = llm_service or LLMService(self.settings, self.audit)
        self._sessions: dict[str, InterviewSessionState] = {}
        self._compiled_graph = self._try_build_langgraph()

    def _try_build_langgraph(self) -> Any:
        try:
            from langgraph.graph import END, StateGraph  # type: ignore

            builder = StateGraph(GraphStepEnvelope)
            builder.add_node("safety_gate", self._lg_safety_node)
            builder.add_node("extract_and_merge", self._lg_extract_node)
            builder.add_node("route_and_reply", self._lg_route_node)

            builder.set_entry_point("safety_gate")
            builder.add_conditional_edges(
                "safety_gate",
                lambda env: env.get("route", "continue"),
                {"blocked": END, "continue": "extract_and_merge"},
            )
            builder.add_edge("extract_and_merge", "route_and_reply")
            builder.add_edge("route_and_reply", END)

            if self.settings.database_url:
                try:
                    from langgraph.checkpoint.postgres import PostgresSaver  # type: ignore
                    import psycopg  # type: ignore

                    conn = psycopg.connect(self.settings.database_url, autocommit=True)
                    checkpointer = PostgresSaver(conn)
                    checkpointer.setup()
                    return builder.compile(checkpointer=checkpointer)
                except Exception:
                    pass

            from langgraph.checkpoint.memory import MemorySaver  # type: ignore

            return builder.compile(checkpointer=MemorySaver())
        except ImportError:
            return None

    def get_or_create_session(
        self,
        session_id: str,
        language: str | None = None,
        active_warnings: dict[HazardType, str] | None = None,
        reset: bool = False,
    ) -> InterviewSessionState:
        if reset or session_id not in self._sessions:
            lang_str = (language or self.settings.default_language).lower()
            lang = LanguageCode.TR if lang_str.startswith("tr") else LanguageCode.EN
            self._sessions[session_id] = InterviewSessionState(
                session_id=session_id,
                language=lang,
                active_warnings=active_warnings or {},
            )
        else:
            if language is not None:
                lang_str = language.lower()
                self._sessions[session_id].language = (
                    LanguageCode.TR if lang_str.startswith("tr") else LanguageCode.EN
                )
            if active_warnings is not None:
                self._sessions[session_id].active_warnings = active_warnings
        return self._sessions[session_id]

    def list_sessions(self) -> list[InterviewSessionState]:
        return list(self._sessions.values())

    def start_prompt(self, session_id: str, language: str | None = None) -> TurnResponse:
        # Reset session state cleanly whenever Start / Reset is invoked
        state = self.get_or_create_session(session_id, language=language, reset=True)
        q = self.content.questions(state.language.value)
        return TurnResponse(
            session_id=session_id,
            stage=state.current_stage,
            reply_text=q["consent_prompt"].strip(),
            quick_reply_buttons=list(q.get("consent_buttons", [])),
            plan=state.to_continuity_plan(),
        )

    def process_message(
        self,
        session_id: str,
        user_message: str,
        language: str | None = None,
    ) -> TurnResponse:
        state = self.get_or_create_session(session_id, language=language)

        if self._compiled_graph is not None:
            env: GraphStepEnvelope = {
                "state_json": state.model_dump_json(),
                "user_message": user_message,
            }
            out = self._compiled_graph.invoke(
                env,
                config={"configurable": {"thread_id": session_id}},
            )
            updated_state = InterviewSessionState.model_validate_json(out["state_json"])
            self._sessions[session_id] = updated_state
            return TurnResponse.model_validate_json(out["response_json"])

        return self._run_turn_pipeline(state, user_message)

    # -------------------------------------------------------------------------
    # LangGraph Node Wrappers
    # -------------------------------------------------------------------------
    def _lg_safety_node(self, env: GraphStepEnvelope) -> GraphStepEnvelope:
        state = InterviewSessionState.model_validate_json(env["state_json"])
        safety = check_safety_guardrails(env["user_message"], state.language.value)
        if safety.blocked:
            self.audit.record(
                session_id=state.session_id,
                task_name="safety_gate",
                model_name="hardcoded-safety-rail",
                input_preview=env["user_message"],
                output_preview=safety.safe_reply or "",
                validation_passed=True,
                safety_blocked=True,
                safety_category=safety.category,
            )
            if safety.escalate_to_human:
                state.handed_over_to_human = True
                state.status = PlanStatus.HANDED_OVER_TO_FACILITATOR
            resp = TurnResponse(
                session_id=state.session_id,
                stage=state.current_stage,
                reply_text=safety.safe_reply or "",
                handed_over_to_human=state.handed_over_to_human,
                safety_blocked=True,
                safety_category=safety.category,
                plan=state.to_continuity_plan(),
            )
            return {
                "state_json": state.model_dump_json(),
                "response_json": resp.model_dump_json(),
                "route": "blocked",
            }
        return {"state_json": state.model_dump_json(), "route": "continue"}

    def _lg_extract_node(self, env: GraphStepEnvelope) -> GraphStepEnvelope:
        state = InterviewSessionState.model_validate_json(env["state_json"])
        patch = self.llm.extract_turn(
            session_id=state.session_id,
            current_stage=state.current_stage,
            user_message=env["user_message"],
            language=state.language.value,
        )
        self._apply_patch(state, patch)
        return {"state_json": state.model_dump_json()}

    def _lg_route_node(self, env: GraphStepEnvelope) -> GraphStepEnvelope:
        state = InterviewSessionState.model_validate_json(env["state_json"])
        resp = self._determine_next_step_and_reply(state)
        return {
            "state_json": state.model_dump_json(),
            "response_json": resp.model_dump_json(),
        }

    # -------------------------------------------------------------------------
    # Core Deterministic Pipeline
    # -------------------------------------------------------------------------
    def _run_turn_pipeline(self, state: InterviewSessionState, user_message: str) -> TurnResponse:
        safety = check_safety_guardrails(user_message, state.language.value)
        if safety.blocked:
            self.audit.record(
                session_id=state.session_id,
                task_name="safety_gate",
                model_name="hardcoded-safety-rail",
                input_preview=user_message,
                output_preview=safety.safe_reply or "",
                validation_passed=True,
                safety_blocked=True,
                safety_category=safety.category,
            )
            if safety.escalate_to_human:
                state.handed_over_to_human = True
                state.status = PlanStatus.HANDED_OVER_TO_FACILITATOR
            return TurnResponse(
                session_id=state.session_id,
                stage=state.current_stage,
                reply_text=safety.safe_reply or "",
                handed_over_to_human=state.handed_over_to_human,
                safety_blocked=True,
                safety_category=safety.category,
                plan=state.to_continuity_plan(),
            )

        patch = self.llm.extract_turn(
            session_id=state.session_id,
            current_stage=state.current_stage,
            user_message=user_message,
            language=state.language.value,
        )
        self._apply_patch(state, patch)
        return self._determine_next_step_and_reply(state)

    def _apply_patch(self, state: InterviewSessionState, patch: ExtractedTurnPatch) -> None:
        state.parse_errors_last_turn = []
        state.last_vague_item = patch.vague_dependency_text

        if patch.wants_human_facilitator:
            state.handed_over_to_human = True
            state.status = PlanStatus.HANDED_OVER_TO_FACILITATOR
            return

        if patch.consent_granted is True and not state.profile.consent_granted:
            state.profile.consent_granted = True
            state.profile.consent_timestamp = datetime.now(timezone.utc)

        if patch.business_name:
            state.profile.business_name = patch.business_name
        if patch.sector:
            state.profile.sector = patch.sector
        if patch.city and (not state.profile.city or patch.is_correction):
            state.profile.city = patch.city
        if patch.district and (not state.profile.district or patch.is_correction):
            state.profile.district = patch.district
        if patch.staff_count is not None:
            state.profile.staff_count = patch.staff_count
        if patch.peak_season:
            state.profile.peak_season = patch.peak_season
        if patch.approver_name:
            state.profile.approver_name = patch.approver_name
        if patch.approver_role:
            state.profile.approver_role = patch.approver_role

        if patch.dependencies:
            built_deps = self.llm.build_dependencies_with_hazard_flags(
                patch.dependencies,
                self.content.hazard_registry,
                language=state.language.value,
                active_warnings=state.active_warnings,
            )
            existing_sigs = {(d.category, d.details.lower()) for d in state.dependencies}
            for dep in built_deps:
                if len(state.dependencies) >= 10:
                    break
                sig = (dep.category, dep.details.lower())
                if sig not in existing_sigs:
                    state.dependencies.append(dep)
                    existing_sigs.add(sig)

        # Parse all raw money fields deterministically in code
        lang = state.language.value

        def _set_money(raw_val: str | None, attr: str) -> None:
            if not raw_val:
                return
            try:
                parsed = parse_money_amount(raw_val, locale_hint=lang, default_currency=state.cash_inputs.currency)
                setattr(state.cash_inputs, attr, parsed.amount)
                state.cash_inputs.currency = parsed.currency
            except CurrencyParseError as exc:
                state.parse_errors_last_turn.append(str(exc))

        _set_money(patch.raw_opening_liquid_cash, "opening_liquid_cash")
        _set_money(patch.raw_minimum_cash_buffer, "minimum_cash_buffer")
        _set_money(patch.raw_normal_weekly_receipts, "normal_weekly_receipts")
        _set_money(patch.raw_normal_weekly_payments, "normal_weekly_payments")
        _set_money(patch.raw_disrupted_weekly_receipts, "disrupted_weekly_receipts_w1_w2")
        _set_money(patch.raw_week1_emergency_spending, "week1_emergency_spending")

        for sl in patch.separate_ledgers:
            try:
                pm = parse_money_amount(sl.raw_amount, locale_hint=lang, default_currency=state.cash_inputs.currency)
                state.cash_inputs.separate_ledgers.append(
                    SeparateVisibilityEntry(
                        ledger_type=sl.ledger_type,
                        description=sl.description,
                        amount=pm.amount,
                        expected_week=sl.expected_week,
                    )
                )
            except CurrencyParseError as exc:
                state.parse_errors_last_turn.append(str(exc))

        # If a correction updated cash inputs after forecast was already built, recompute immediately
        if patch.is_correction and state.cash_inputs.is_complete() and len(state.dependencies) >= self.MIN_DEPENDENCIES:
            self._build_cards_and_forecast(state)

    def _build_cards_and_forecast(self, state: InterviewSessionState) -> None:
        assert state.cash_inputs.normal_weekly_payments is not None
        state.action_cards = self.llm.draft_action_cards_from_templates(
            dependencies=state.dependencies,
            weekly_outflow=state.cash_inputs.normal_weekly_payments,
            approver_role=state.profile.approver_role or "Owner / Manager",
            content_library=self.content,
            language=state.language.value,
        )
        dep_fallback_sum = sum(
            (d.fallback_cost for d in state.dependencies if d.fallback_cost is not None),
            Decimal("0.00"),
        )
        state.cash_forecast = run_13_week_forecast(
            state.cash_inputs,
            action_card_costs_week1=dep_fallback_sum,
        )

    def _bump_retry_or_handoff(self, state: InterviewSessionState, stage: str) -> int:
        count = state.retry_counts.get(stage, 0) + 1
        state.retry_counts[stage] = count
        if count >= 3:
            state.handed_over_to_human = True
            state.status = PlanStatus.HANDED_OVER_TO_FACILITATOR
        return count

    def _determine_next_step_and_reply(self, state: InterviewSessionState) -> TurnResponse:
        is_tr = state.language == LanguageCode.TR
        q = self.content.questions(state.language.value)
        sec = q["sections"]

        if state.handed_over_to_human:
            msg = (
                "Sohbetiniz Üye Ağ kolaylaştırıcısına devredildi. Kaydedilen tüm bilgileriniz korundu; "
                "yetkili uzmanımız kaldığınız yerden sizinle devam edecektir."
                if is_tr
                else "Your conversation has been handed over to a human Member Network facilitator. "
                "All details captured so far are saved, and a specialist will continue from here."
            )
            return TurnResponse(
                session_id=state.session_id,
                stage=state.current_stage,
                reply_text=msg,
                handed_over_to_human=True,
                plan=state.to_continuity_plan(),
            )

        # Surface deterministic money parse errors immediately without guessing
        if state.parse_errors_last_turn:
            tries = self._bump_retry_or_handoff(state, state.current_stage)
            if state.handed_over_to_human:
                return self._determine_next_step_and_reply(state)
            err_msg = (
                "Paylaştığınız tutarı net olarak ayrıştıramadım (aralık yerine tek bir rakam ve para birimi yazınız, ör. '85.000 TL')."
                if is_tr
                else "I could not parse that money figure unambiguously—please share exact single figures with currency (e.g., '85,000 TRY')."
            )
            btns = ["Kolaylaştırıcıya bağlan"] if is_tr and tries >= 2 else (["Talk to facilitator"] if tries >= 2 else [])
            return TurnResponse(
                session_id=state.session_id,
                stage=state.current_stage,
                reply_text=err_msg,
                quick_reply_buttons=btns,
                plan=state.to_continuity_plan(),
            )

        # 1. Consent check
        if not state.profile.consent_granted:
            state.current_stage = "consent"
            return TurnResponse(
                session_id=state.session_id,
                stage="consent",
                reply_text=q["consent_prompt"].strip(),
                quick_reply_buttons=list(q.get("consent_buttons", [])),
                plan=state.to_continuity_plan(),
            )

        # 2. Profile checks
        if not state.profile.business_name or not state.profile.sector:
            prev = state.current_stage
            state.current_stage = "profile_name"
            field_cfg = sec["profile"]["fields"]["business_name"]
            if prev == "profile_name":
                tries = self._bump_retry_or_handoff(state, "profile_name")
                if state.handed_over_to_human:
                    return self._determine_next_step_and_reply(state)
                return TurnResponse(
                    session_id=state.session_id,
                    stage="profile_name",
                    reply_text=field_cfg["probe_vague"],
                    quick_reply_buttons=list(field_cfg.get("fallback_buttons", [])) if tries >= 1 else [],
                    plan=state.to_continuity_plan(),
                )
            return TurnResponse(
                session_id=state.session_id,
                stage="profile_name",
                reply_text=field_cfg["prompt"],
                plan=state.to_continuity_plan(),
            )

        if not state.profile.city or state.profile.staff_count is None:
            prev = state.current_stage
            state.current_stage = "profile_location"
            field_cfg = sec["profile"]["fields"]["location_and_staff"]
            if prev == "profile_location":
                self._bump_retry_or_handoff(state, "profile_location")
                if state.handed_over_to_human:
                    return self._determine_next_step_and_reply(state)
                return TurnResponse(
                    session_id=state.session_id,
                    stage="profile_location",
                    reply_text=field_cfg["probe_vague"],
                    plan=state.to_continuity_plan(),
                )
            return TurnResponse(
                session_id=state.session_id,
                stage="profile_location",
                reply_text=field_cfg["prompt"],
                plan=state.to_continuity_plan(),
            )

        if not state.profile.approver_name:
            prev = state.current_stage
            state.current_stage = "profile_approver"
            field_cfg = sec["profile"]["fields"]["approver_contact"]
            if prev == "profile_approver":
                self._bump_retry_or_handoff(state, "profile_approver")
                if state.handed_over_to_human:
                    return self._determine_next_step_and_reply(state)
                return TurnResponse(
                    session_id=state.session_id,
                    stage="profile_approver",
                    reply_text=field_cfg["probe_vague"],
                    plan=state.to_continuity_plan(),
                )
            return TurnResponse(
                session_id=state.session_id,
                stage="profile_approver",
                reply_text=field_cfg["prompt"],
                plan=state.to_continuity_plan(),
            )

        # 3. Critical Dependencies (5-10 items)
        if len(state.dependencies) < self.MIN_DEPENDENCIES:
            prev = state.current_stage
            state.current_stage = "dependencies"
            dep_cfg = sec["dependencies"]
            if state.last_vague_item:
                tries = self._bump_retry_or_handoff(state, "dependencies_vague")
                if state.handed_over_to_human:
                    return self._determine_next_step_and_reply(state)
                return TurnResponse(
                    session_id=state.session_id,
                    stage="dependencies",
                    reply_text=dep_cfg["probe_vague_dependency"].format(raw_item=state.last_vague_item).strip(),
                    quick_reply_buttons=list(dep_cfg.get("fallback_buttons", [])) if tries >= 1 else [],
                    plan=state.to_continuity_plan(),
                )
            if len(state.dependencies) == 0 and prev != "dependencies":
                return TurnResponse(
                    session_id=state.session_id,
                    stage="dependencies",
                    reply_text=dep_cfg["prompt_intro"].strip(),
                    plan=state.to_continuity_plan(),
                )
            covered = {d.category.value for d in state.dependencies}
            missing_cats = [c.value for c in DependencyCategory if c.value not in covered][:3]
            return TurnResponse(
                session_id=state.session_id,
                stage="dependencies",
                reply_text=dep_cfg["probe_more"]
                .format(
                    count=len(state.dependencies),
                    categories=", ".join(sorted(covered)) or "-",
                    remaining=self.MIN_DEPENDENCIES - len(state.dependencies),
                    suggested_categories=", ".join(missing_cats),
                )
                .strip(),
                quick_reply_buttons=list(dep_cfg.get("fallback_buttons", [])),
                plan=state.to_continuity_plan(),
            )

        # 4. Cash Forecast Inputs (3 clear sub-steps unless already populated)
        cash_cfg = sec["cash"]
        if state.cash_inputs.opening_liquid_cash is None or state.cash_inputs.minimum_cash_buffer is None:
            prev = state.current_stage
            state.current_stage = "cash_opening"
            msg = (
                cash_cfg["opening_and_buffer"]["probe_vague"]
                if prev == "cash_opening"
                else cash_cfg["opening_and_buffer"]["prompt"].strip()
            )
            return TurnResponse(
                session_id=state.session_id,
                stage="cash_opening",
                reply_text=msg,
                plan=state.to_continuity_plan(),
            )

        if state.cash_inputs.normal_weekly_receipts is None or state.cash_inputs.normal_weekly_payments is None:
            prev = state.current_stage
            state.current_stage = "cash_normal"
            msg = (
                cash_cfg["weekly_normal"]["probe_vague"]
                if prev == "cash_normal"
                else cash_cfg["weekly_normal"]["prompt"].strip()
            )
            return TurnResponse(
                session_id=state.session_id,
                stage="cash_normal",
                reply_text=msg,
                plan=state.to_continuity_plan(),
            )

        if (
            state.cash_inputs.disrupted_weekly_receipts_w1_w2 is None
            or state.cash_inputs.week1_emergency_spending is None
        ):
            prev = state.current_stage
            state.current_stage = "cash_disrupted"
            msg = (
                cash_cfg["disrupted_scenario"]["probe_vague"]
                if prev == "cash_disrupted"
                else cash_cfg["disrupted_scenario"]["prompt"].strip()
            )
            return TurnResponse(
                session_id=state.session_id,
                stage="cash_disrupted",
                reply_text=msg,
                plan=state.to_continuity_plan(),
            )

        # 5. Deterministic Cash Forecast + Approved Template Action Cards + Completeness Gate
        self._build_cards_and_forecast(state)
        candidate_plan = state.to_continuity_plan()
        validation_errors = validate_plan_completeness(candidate_plan, min_dependencies=self.MIN_DEPENDENCIES)
        if validation_errors:
            state.status = PlanStatus.INCOMPLETE
            return TurnResponse(
                session_id=state.session_id,
                stage="validation_failed",
                reply_text="Plan validation flagged missing items: " + "; ".join(validation_errors),
                plan=state.to_continuity_plan(),
            )

        # Pause at human approval gate unless already approved
        if state.status != PlanStatus.APPROVED:
            state.status = PlanStatus.PENDING_HUMAN_APPROVAL
            state.current_stage = "pending_human_approval"

        assert state.cash_forecast is not None
        fc = state.cash_forecast
        breach_str_tr = (
            f"Kesinti senaryosunda likit nakit **{fc.first_shortfall_week_disrupted}. haftada** "
            f"minimum tamponun ({fc.minimum_cash_buffer} {fc.currency}) altına düşüyor "
            f"(maksimum açık: {fc.max_buffer_shortfall_disrupted} {fc.currency})."
            if fc.first_shortfall_week_disrupted
            else f"Kesinti senaryosunda 13 hafta boyunca minimum nakit tamponu ({fc.minimum_cash_buffer} {fc.currency}) korunuyor."
        )
        breach_str_en = (
            f"Under the disrupted scenario, liquid cash falls below your minimum buffer "
            f"({fc.minimum_cash_buffer} {fc.currency}) in **week {fc.first_shortfall_week_disrupted}** "
            f"(peak shortfall: {fc.max_buffer_shortfall_disrupted} {fc.currency})."
            if fc.first_shortfall_week_disrupted
            else f"Liquid cash stays above your minimum buffer ({fc.minimum_cash_buffer} {fc.currency}) across all 13 weeks."
        )

        summary_msg = (
            f"Taslak İş Sürekliliği Planınız ({len(state.dependencies)} kritik bağımlılık, "
            f"{len(state.action_cards)} onaylı şablon eylem kartı) ve 13 haftalık nakit tahmininiz hazır. "
            f"{breach_str_tr} Plan şu anda **{state.profile.approver_name}** ve ağ koordinatörü incelemesi/imzası için "
            f"onay ekranında beklemektedir."
            if is_tr
            else f"Your draft Business Continuity Plan ({len(state.dependencies)} critical dependencies, "
            f"{len(state.action_cards)} template-backed action cards) and 13-week cash forecast are complete. "
            f"{breach_str_en} The plan is now paused awaiting human review and sign-off by "
            f"**{state.profile.approver_name}** and a network coordinator."
        )

        return TurnResponse(
            session_id=state.session_id,
            stage=state.current_stage,
            reply_text=summary_msg,
            awaiting_human_approval=(state.status == PlanStatus.PENDING_HUMAN_APPROVAL),
            plan=state.to_continuity_plan(),
        )

    def record_human_approval(self, session_id: str, decision: ApprovalDecision) -> ContinuityPlan:
        """Resumes a paused session once a named human reviewer submits a decision."""
        if session_id not in self._sessions:
            raise KeyError(f"Unknown session_id: {session_id}")
        state = self._sessions[session_id]

        plan = state.to_continuity_plan()
        errors = validate_plan_completeness(plan, min_dependencies=self.MIN_DEPENDENCIES)
        if errors and decision.decision == "approved":
            raise ValueError(f"Cannot approve an incomplete plan: {errors}")

        state.approvals.append(decision)
        if decision.decision in ("approved", "amended"):
            state.status = PlanStatus.APPROVED
            state.current_stage = "approved"
        elif decision.decision == "rejected":
            state.status = PlanStatus.NEEDS_REVISION
            state.current_stage = "needs_revision"
        elif decision.decision == "escalated":
            state.status = PlanStatus.HANDED_OVER_TO_FACILITATOR
            state.handed_over_to_human = True

        self.audit.record(
            session_id=session_id,
            task_name="human_approval_decision",
            model_name="human-in-the-loop",
            input_preview=f"{decision.reviewer_name} ({decision.reviewer_role.value})",
            output_preview=f"{decision.decision}: {decision.reason}",
            validation_passed=True,
        )
        return state.to_continuity_plan()
