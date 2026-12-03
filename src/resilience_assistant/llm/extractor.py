from __future__ import annotations

from decimal import Decimal
import json
import re
from typing import Optional
import httpx
from pydantic import BaseModel, Field, ValidationError

from resilience_assistant.cash.parser import CurrencyParseError, extract_all_money_amounts, parse_money_amount
from resilience_assistant.config import ContentLibrary, Settings
from resilience_assistant.llm.audit import AuditLogger
from resilience_assistant.schemas.models import (
    ActionCardDraft,
    CriticalDependency,
    DependencyCategory,
    HazardAssessmentStatus,
    HazardType,
    SeparateVisibilityEntry,
)


class RawDependencyCandidate(BaseModel):
    category: DependencyCategory
    name: str
    details: str
    is_vague: bool = False
    fallback_option: Optional[str] = None
    raw_fallback_cost: Optional[str] = None


class RawSeparateLedgerCandidate(BaseModel):
    ledger_type: str = Field(..., pattern="^(undrawn_credit|expected_insurance_claim|estimated_lost_sales)$")
    description: str
    raw_amount: str
    expected_week: Optional[int] = None


class ExtractedTurnPatch(BaseModel):
    """
    Typed output of a single bounded extraction call.
    Notice all money values leave the model as raw text strings so deterministic
    Python code parses numbers and performs all arithmetic.
    """

    consent_granted: Optional[bool] = None
    wants_human_facilitator: bool = False
    is_correction: bool = False

    business_name: Optional[str] = None
    sector: Optional[str] = None
    city: Optional[str] = None
    district: Optional[str] = None
    staff_count: Optional[int] = None
    peak_season: Optional[str] = None
    approver_name: Optional[str] = None
    approver_role: Optional[str] = None

    dependencies: list[RawDependencyCandidate] = Field(default_factory=list)
    vague_dependency_text: Optional[str] = None

    raw_opening_liquid_cash: Optional[str] = None
    raw_minimum_cash_buffer: Optional[str] = None
    raw_normal_weekly_receipts: Optional[str] = None
    raw_normal_weekly_payments: Optional[str] = None
    raw_disrupted_weekly_receipts: Optional[str] = None
    raw_week1_emergency_spending: Optional[str] = None
    separate_ledgers: list[RawSeparateLedgerCandidate] = Field(default_factory=list)


_SECTOR_KEYWORDS: list[tuple[str, str]] = [
    (r"\bfırın\b|\bbakery\b|\bekmek\b|\bpastry\b|\bfood\s+production\b", "Bakery / Food Production"),
    (r"\btekstil\b|\btextile\b|\bgarment\b|\bkonfeksiyon\b|\batölye\b|\bapparel\b", "Textile & Garment Manufacturing"),
    (r"\bsoğuk\s*zincir\b|\bcold[- ]?storage\b|\blojistik\b|\blogistics\b|\bnakliye\b|\btransport\b|\bfreight\b|\bdelivery\b", "Logistics & Cold-Chain"),
    (r"\bmarket\b|\bbakkal\b|\bgrocery\b|\bperakende\b|\bretail\b|\bshop\b|\bstore\b|\bpharmacy\b|\beczane\b", "Retail & Pharmacy"),
    (r"\brestoran\b|\brestaurant\b|\bcafe\b|\bkafe\b|\botel\b|\bhotel\b|\bhospitality\b|\bcatering\b", "Food & Hospitality"),
    (r"\bmobilya\b|\bmetal\b|\bmakine\b|\bworkshop\b|\bmanufacturing\b|\bfactory\b|\bcarpentry\b|\bconstruction\b", "Manufacturing & Trades"),
    (r"\bagricultur\w*\b|\bfarm\w*\b|\btarım\b|\bgıda\b|\bfood\b|\bservices?\b|\bconsulting\b|\bclinic\b|\btech\w*\b", "Services & Agribusiness"),
]

_CITIES = [
    "İstanbul", "Istanbul", "İzmir", "Izmir", "Antalya", "Muğla", "Mugla", "Adana",
    "Mersin", "Hatay", "Gaziantep", "Bursa", "Ankara", "Trabzon", "Rize", "Samsun",
]

_VAGUE_ONLY_PHRASES = {
    "everything", "her şey", "hersey", "suppliers", "tedarikçiler", "stuff",
    "normal things", "bilmiyorum", "not sure", "lots of things", "usual",
}


class LLMService:
    """
    Bounded language-model service.
    Supports:
    - 'openai_compatible': calls any OpenAI-compatible /v1/chat/completions endpoint
      (Ollama, vLLM, OpenRouter, Together) with strict Pydantic schema validation & retries.
    - 'heuristic': deterministic bilingual EN/TR extractor for offline development & CI tests.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.audit = audit_logger or AuditLogger(self.settings.audit_log_path)

    def extract_turn(
        self,
        *,
        session_id: str,
        current_stage: str,
        user_message: str,
        language: str = "tr",
    ) -> ExtractedTurnPatch:
        if self.settings.llm_provider == "openai_compatible":
            return self._extract_via_openai_endpoint(
                session_id=session_id,
                current_stage=current_stage,
                user_message=user_message,
                language=language,
            )
        return self._extract_heuristic(
            session_id=session_id,
            current_stage=current_stage,
            user_message=user_message,
            language=language,
        )

    def _extract_via_openai_endpoint(
        self,
        *,
        session_id: str,
        current_stage: str,
        user_message: str,
        language: str,
    ) -> ExtractedTurnPatch:
        schema_json = json.dumps(ExtractedTurnPatch.model_json_schema())
        system_prompt = (
            "You are a bounded field-extraction function for the CBi Business Continuity Assistant. "
            "Extract ONLY facts explicitly stated by the user into JSON matching this exact JSON Schema. "
            "Never invent numbers or fields. Keep money expressions as exact raw substrings (e.g. '1.500,50 TL').\n"
            f"Current interview stage: {current_stage} | Language: {language}\n"
            f"Schema: {schema_json}"
        )
        errors: list[str] = []
        url = self.settings.llm_base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.settings.llm_api_key}"}

        for attempt in range(self.settings.llm_max_retries + 1):
            payload = {
                "model": self.settings.llm_model_name,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
            }
            raw_content = ""
            try:
                with httpx.Client(timeout=self.settings.llm_timeout_seconds) as client:
                    resp = client.post(url, json=payload, headers=headers)
                    resp.raise_for_status()
                    data = resp.json()
                    raw_content = data["choices"][0]["message"]["content"]
                patch = ExtractedTurnPatch.model_validate_json(raw_content)
                self.audit.record(
                    session_id=session_id,
                    task_name=f"extract_turn:{current_stage}",
                    model_name=self.settings.llm_model_name,
                    input_preview=user_message,
                    output_preview=raw_content,
                    validation_passed=True,
                    retries_used=attempt,
                )
                return patch
            except (httpx.HTTPError, KeyError, ValidationError, ValueError) as exc:
                errors.append(str(exc))
                if attempt == self.settings.llm_max_retries:
                    self.audit.record(
                        session_id=session_id,
                        task_name=f"extract_turn:{current_stage}",
                        model_name=self.settings.llm_model_name,
                        input_preview=user_message,
                        output_preview=raw_content or "ERROR",
                        validation_passed=False,
                        validation_errors=errors,
                        retries_used=attempt,
                    )
                    # Safe fallback: request facilitator assistance if endpoint fails validation
                    return ExtractedTurnPatch()

        return ExtractedTurnPatch()

    def _extract_heuristic(
        self,
        *,
        session_id: str,
        current_stage: str,
        user_message: str,
        language: str,
    ) -> ExtractedTurnPatch:
        text = user_message.strip()
        low = text.lower()
        patch = ExtractedTurnPatch()

        # Human handover triggers
        if re.search(
            r"\b(facilitator|human|person|agent|kolaylaştırıcı(ya)?|insan(a)?|yetkiliye\s+bağla|devret)\b",
            low,
        ):
            patch.wants_human_facilitator = True

        # Correction markers
        if re.search(r"\b(actually|sorry|correction|instead|pardon|düzeltiyorum|yanlış\s+yazdım|değil)\b", low):
            patch.is_correction = True

        # Consent detection
        if current_stage == "consent" or re.search(
            r"\b(i\s+consent|yes,?\s+i\s+consent|agree|onaylıyorum|evet,?\s*onaylıyorum|kabul\s+ediyorum)\b",
            low,
        ):
            if re.search(r"\b(yes|consent|agree|ok|evet|onay|kabul|tamam)\b", low) and not re.search(
                r"\b(no|hayır|onaylamıyorum)\b", low
            ):
                patch.consent_granted = True

        # Business name & sector
        name_match = re.search(
            r"(?i:business\s+name\s+is|we\s+are|called|adımız|işletmemiz|i̇şletmemiz|şirketimiz|ismimiz)\s+([A-ZÇĞİÖŞÜa-zçğıöşü][\wÇĞİÖŞÜçğıöşü\s&.-]{1,40}?)(?:[,.;]|\s+(?i:and|ve|in|bir|operating)\b|$)",
            text,
        )
        if name_match:
            patch.business_name = name_match.group(1).strip()
        elif current_stage == "profile_name" and not patch.wants_human_facilitator:
            parts = [p.strip() for p in re.split(r"[,;/–-]+|\band\b|\bve\b", text, flags=re.IGNORECASE) if p.strip()]
            if parts:
                patch.business_name = parts[0][:50]
                if len(parts) >= 2 and not patch.sector:
                    patch.sector = parts[1][:50]

        for pat, sec_label in _SECTOR_KEYWORDS:
            if re.search(pat, low):
                patch.sector = sec_label
                break
        if current_stage == "profile_name" and patch.business_name and not patch.sector and len(text.split()) >= 2:
            patch.sector = text.strip()[:50]

        # City, district & staff count (supports Turkish cities and any international city)
        norm_low = low.replace("i̇", "i")
        for city in _CITIES:
            if city.lower().replace("i̇", "i") in norm_low:
                patch.city = city
                dist_m = re.search(rf"{re.escape(city)}[\s,/()-]+([A-ZÇĞİÖŞÜa-zçğıöşü]{{3,20}})", text, flags=re.IGNORECASE)
                if dist_m and dist_m.group(1).lower() not in {"il", "province", "city", "ve", "and", "with", "çevre"}:
                    patch.district = dist_m.group(1).split("'")[0].strip()
                break

        if not patch.city:
            in_city_m = re.search(
                r"\bin\s+([A-Z][A-Za-z.-]+(?:\s+[A-Z][A-Za-z.-]+)?)(?:[\s,]+([A-Z][A-Za-z.-]+))?(?=\s+(?:with\b|and\b|,|\.|$|\d))",
                text,
            )
            if in_city_m:
                patch.city = in_city_m.group(1).strip()
                if in_city_m.group(2):
                    patch.district = in_city_m.group(2).strip()
            elif current_stage == "profile_location":
                loc_parts = [p.strip() for p in re.split(r"[,;/]+", text) if p.strip()]
                if loc_parts:
                    first_loc = re.sub(
                        r"\b\d+\s*(?:staff|people|employees|workers|person|kişi|çalışan).*",
                        "",
                        loc_parts[0],
                        flags=re.IGNORECASE,
                    ).strip()
                    if first_loc and not first_loc.isdigit():
                        words = first_loc.split()
                        patch.city = words[0].strip().title()
                        if len(words) >= 2:
                            patch.district = " ".join(words[1:3]).strip().title()

        staff_m = re.search(r"(\d{1,4})\s*(?:staff|people|employees|workers|person|kişi|çalışan(?:ımız)?|personel)", low)
        if staff_m:
            patch.staff_count = int(staff_m.group(1))
        elif current_stage == "profile_location":
            bare_num = re.search(r"\b(\d{1,4})\b", low)
            if bare_num:
                patch.staff_count = int(bare_num.group(1))

        season_m = re.search(
            r"\b(summer|winter|spring|autumn|fall|ramadan|december|holidays|monsoon|dry\s+season|yaz|kış|ilkbahar|sonbahar|bayram|hasat|turizm)\b",
            low,
        )
        if season_m:
            patch.peak_season = season_m.group(1)

        # Approver name & role
        app_m = re.search(
            r"(?i:approver(?:\s+is)?|authorized(?:\s+person)?(?:\s+is)?|onaylayacak(?:\s+kişi)?|yetkili(?:\s+kişi)?|signed\s+by)[:\s]+([A-ZÇĞİÖŞÜa-zçğıöşü][a-zçğıöşü]+(?:\s+[A-ZÇĞİÖŞÜa-zçğıöşü][a-zçğıöşü]+){0,2})(?:[\s,()-]+([A-Za-zÇĞİÖŞÜçğıöşü\s/]{2,30}))?",
            text,
        )
        if app_m:
            patch.approver_name = app_m.group(1).strip().title()
            patch.approver_role = (app_m.group(2) or "Owner / Manager").strip()
        elif current_stage == "profile_approver" and not patch.wants_human_facilitator:
            parts = [p.strip() for p in re.split(r"[,;/()-]+", text) if p.strip()]
            if parts and len(parts[0]) >= 2:
                patch.approver_name = parts[0].title()[:50]
                patch.approver_role = (parts[1] if len(parts) > 1 else "Owner / Manager")[:50]

        # Dependency extraction
        if current_stage == "dependencies" or re.search(r"\b(bağımlılık|tedarikçi|jeneratör|elektrik|soğuk\s*hava|supplier|generator|grid|premises|route)\b", low):
            if low.strip(".!? ") in _VAGUE_ONLY_PHRASES or (current_stage == "dependencies" and len(text.split()) <= 2 and not patch.wants_human_facilitator):
                patch.vague_dependency_text = text
            else:
                patch.dependencies = self._parse_dependencies_from_text(
                    text, allow_general=(current_stage == "dependencies")
                )

        # Cash extraction (labeled or positional by stage)
        self._extract_cash_strings(text, current_stage, patch, language)

        self.audit.record(
            session_id=session_id,
            task_name=f"extract_turn:{current_stage}",
            model_name="heuristic-extractor-v1",
            input_preview=user_message,
            output_preview=patch.model_dump_json(exclude_none=True),
            validation_passed=True,
        )
        return patch

    def _parse_dependencies_from_text(self, text: str, allow_general: bool = False) -> list[RawDependencyCandidate]:
        clauses = [c.strip() for c in re.split(r"[;\n]+|(?:\d+\)\s*)|(?:\d+\.\s+(?=[A-ZÇĞİÖŞÜa-z]))", text) if c.strip()]
        if len(clauses) == 1 and text.count(",") >= 3:
            clauses = [c.strip() for c in text.split(",") if len(c.strip()) > 4]

        cat_rules: list[tuple[DependencyCategory, str, str]] = [
            (DependencyCategory.SUPPLIERS_INPUTS, r"\b(un\b|flour|tedarikçi|supplier|vendor|inventory|stock|hammadde|raw\s+material|kumaş|iplik|süt|input)", "Primary Supplier / Input"),
            (DependencyCategory.POWER_WATER, r"\b(elektrik|power|grid|su\b|water|doğalgaz|gas|utility|enerji|internet|telecom|connectivity|fuel)", "Power, Water & Utilities"),
            (DependencyCategory.EQUIPMENT, r"\b(fırın|oven|soğuk\s*hava|cold\s*room|freezer|makine|machine|forklift|ekipman|chiller|generator|server|computer|vehicle|truck)", "Critical Equipment"),
            (DependencyCategory.PREMISES, r"\b(atölye|dükkân|depo|bina|premises|warehouse|shop|storefront|office|building|fabrika|zemin\s*kat)", "Main Premises / Facility"),
            (DependencyCategory.ROUTES, r"\b(yol|güzergâh|sevkiyat|köprü|karayolu|liman|port|route|highway|road|bridge|delivery|teslimat\s+ağı|corridor)", "Transport & Delivery Route"),
            (DependencyCategory.CUSTOMERS, r"\b(müşteri|customer|client|zincir\s+market|otel|buyer|alıcı|contract|kontrat)", "Key Customer Accounts"),
            (DependencyCategory.KEY_PEOPLE, r"\b(usta|şoför|operatör|personel|ekip|master\s+baker|driver|technician|staff|team|manager|chef)", "Key Operational Staff"),
            (DependencyCategory.RECORDS, r"\b(muhasebe|kayıt|fatura|defter|ledger|records|pos|erp|paraşüt|veritabanı|software|billing)", "Accounting & Customer Records"),
        ]

        found: list[RawDependencyCandidate] = []
        for clause in clauses:
            cl_low = clause.lower()
            matched_cat: DependencyCategory | None = None
            default_title = ""
            for cat, pat, title in cat_rules:
                if re.search(pat, cl_low):
                    matched_cat = cat
                    default_title = title
                    break
            if matched_cat is None:
                if allow_general and len(clause.split()) >= 3:
                    matched_cat = DependencyCategory.SUPPLIERS_INPUTS
                    default_title = "Operational Dependency"
                else:
                    continue

            fb_opt = None
            fb_cost = None
            fb_m = re.search(r"(?:yedek|alternatif|fallback|backup)[:\s-]+([^,()]+)", clause, flags=re.IGNORECASE)
            if fb_m:
                fb_opt = fb_m.group(1).strip()
            cost_m = re.search(r"(\d[\d.,]*\s*(?:bin|milyon|k)?\s*(?:TL|TRY|USD|\$|₺|lira))", clause, flags=re.IGNORECASE)
            if cost_m:
                fb_cost = cost_m.group(1).strip()

            found.append(
                RawDependencyCandidate(
                    category=matched_cat,
                    name=default_title,
                    details=clause[:180],
                    fallback_option=fb_opt,
                    raw_fallback_cost=fb_cost,
                )
            )
        return found

    def _extract_cash_strings(
        self,
        text: str,
        current_stage: str,
        patch: ExtractedTurnPatch,
        language: str,
    ) -> None:
        low = text.lower()

        # Check explicit label-before-number mentions first (supports mid-interview corrections at any stage!)
        buf_m = re.search(
            r"(?:minimum\s+(?:cash\s+)?buffer|nakit\s+tampon(?:umuz|u)?|tampon)(?:\s+is|\s+olacaktı|\s*[:=])?\s+([₺$€]?\s*\d[\d.,]*\s*(?:bin|milyon|k)?\s*(?:TL|TRY|USD|\$|₺|lira)?)",
            text,
            flags=re.IGNORECASE,
        )
        if buf_m:
            patch.raw_minimum_cash_buffer = buf_m.group(1).strip()

        open_m = re.search(
            r"(?:liquid\s+cash|opening\s+cash|kasada(?:ki)?\s+nakit|mevcut\s+nakit|bankada(?:ki)?\s+nakit)(?:\s+is|\s*[:=])?\s+([₺$€]?\s*\d[\d.,]*\s*(?:bin|milyon|k)?\s*(?:TL|TRY|USD|\$|₺|lira)?)",
            text,
            flags=re.IGNORECASE,
        )
        if open_m:
            patch.raw_opening_liquid_cash = open_m.group(1).strip()

        # Separate visibility ledgers: expected insurance claim & undrawn credit
        ins_m = re.search(
            r"(?:(\d{1,2})\.\s*hafta\s+)?(?:insurance\s+(?:claim|payout)|sigorta\s+(?:ödemesi|tazminatı))[^0-9]{0,25}([₺$€]?\s*\d[\d.,]*\s*(?:bin|milyon|k)?\s*(?:TL|TRY|USD|\$|₺|lira)?)",
            text,
            flags=re.IGNORECASE,
        )
        if ins_m:
            after_ins = text[ins_m.start() : ins_m.end() + 25].lower()
            wk_after = re.search(r"week\s*(\d{1,2})|(\d{1,2})\.\s*hafta", after_ins)
            if ins_m.group(1):
                wk = int(ins_m.group(1))
            elif wk_after:
                wk = int(wk_after.group(1) or wk_after.group(2))
            else:
                wk = 5
            patch.separate_ledgers.append(
                RawSeparateLedgerCandidate(
                    ledger_type="expected_insurance_claim",
                    description="Expected insurance claim reported during intake",
                    raw_amount=ins_m.group(2).strip(),
                    expected_week=min(max(wk, 1), 13),
                )
            )

        cred_m = re.search(
            r"(?:credit\s+line|kredi\s+limiti)[^0-9]{0,25}(\d[\d.,]*\s*(?:bin|milyon|k)?\s*(?:TL|TRY|USD|\$|₺|lira)?)",
            text,
            flags=re.IGNORECASE,
        )
        if cred_m:
            patch.separate_ledgers.append(
                RawSeparateLedgerCandidate(
                    ledger_type="undrawn_credit",
                    description="Undrawn credit facility reported by owner",
                    raw_amount=cred_m.group(1).strip(),
                )
            )

        dis_rec_m = re.search(
            r"(?:kesintide[^.0-9]{0,35}tahsilat|disrupted\s+(?:weekly\s+)?receipts)[:\s]*([₺$€]?\s*\d[\d.,]*\s*(?:bin|milyon|k)?\s*(?:TL|TRY|USD|\$|₺|lira)?)",
            text,
            flags=re.IGNORECASE,
        )
        if dis_rec_m:
            patch.raw_disrupted_weekly_receipts = dis_rec_m.group(1).strip()

        emerg_m = re.search(
            r"(?:acil\s+harcama|emergency\s+(?:week[- ]?1\s+)?spend(?:ing)?)[:\s]*([₺$€]?\s*\d[\d.,]*\s*(?:bin|milyon|k)?\s*(?:TL|TRY|USD|\$|₺|lira)?)",
            text,
            flags=re.IGNORECASE,
        )
        if emerg_m:
            patch.raw_week1_emergency_spending = emerg_m.group(1).strip()

        # Stage-based positional extraction when two figures are given cleanly
        amounts = extract_all_money_amounts(text, locale_hint=language)
        if current_stage == "cash_opening" and len(amounts) >= 2:
            if not patch.raw_opening_liquid_cash:
                patch.raw_opening_liquid_cash = f"{amounts[0].raw_text} {amounts[0].currency}"
            if not patch.raw_minimum_cash_buffer:
                patch.raw_minimum_cash_buffer = f"{amounts[1].raw_text} {amounts[1].currency}"
        elif current_stage == "cash_normal" and len(amounts) >= 2:
            if not patch.raw_normal_weekly_receipts:
                patch.raw_normal_weekly_receipts = f"{amounts[0].raw_text} {amounts[0].currency}"
            if not patch.raw_normal_weekly_payments:
                patch.raw_normal_weekly_payments = f"{amounts[1].raw_text} {amounts[1].currency}"
        elif current_stage == "cash_disrupted" and len(amounts) >= 2:
            if not patch.raw_disrupted_weekly_receipts:
                patch.raw_disrupted_weekly_receipts = f"{amounts[0].raw_text} {amounts[0].currency}"
            if not patch.raw_week1_emergency_spending:
                patch.raw_week1_emergency_spending = f"{amounts[1].raw_text} {amounts[1].currency}"

    def build_dependencies_with_hazard_flags(
        self,
        candidates: list[RawDependencyCandidate],
        hazard_registry: dict,
        language: str = "tr",
        active_warnings: dict[HazardType, str] | None = None,
    ) -> list[CriticalDependency]:
        """
        Maps raw dependency candidates into validated CriticalDependency objects,
        marking unsupported hazards as NOT_ASSESSED and stale feeds as STALE_WARNING.
        """
        catalog = hazard_registry.get("hazards_catalog", {})
        active_warnings = active_warnings or {}
        results: list[CriticalDependency] = []

        for idx, cand in enumerate(candidates):
            fb_cost: Decimal | None = None
            if cand.raw_fallback_cost:
                try:
                    fb_cost = parse_money_amount(cand.raw_fallback_cost, locale_hint=language).amount
                except CurrencyParseError:
                    fb_cost = None

            flags: dict[HazardType, HazardAssessmentStatus] = {}
            for haz in (HazardType.FLOOD, HazardType.WILDFIRE, HazardType.EARTHQUAKE):
                haz_meta = catalog.get(haz.value, {})
                if not haz_meta.get("assessment_supported", False):
                    flags[haz] = HazardAssessmentStatus.NOT_ASSESSED
                elif active_warnings.get(haz) == "stale":
                    flags[haz] = HazardAssessmentStatus.STALE_WARNING
                elif active_warnings.get(haz) == "active":
                    flags[haz] = HazardAssessmentStatus.ASSESSED_EXPOSED
                else:
                    flags[haz] = HazardAssessmentStatus.ASSESSED_NO_ACTIVE_ALERT

            results.append(
                CriticalDependency(
                    category=cand.category,
                    name=cand.name or f"Dependency {idx + 1}",
                    details=cand.details,
                    fallback_option=cand.fallback_option,
                    fallback_cost=fb_cost,
                    hazard_flags=flags,
                )
            )
        return results

    def draft_action_cards_from_templates(
        self,
        *,
        dependencies: list[CriticalDependency],
        weekly_outflow: Decimal,
        approver_role: str,
        content_library: ContentLibrary,
        language: str = "tr",
    ) -> list[ActionCardDraft]:
        """
        Drafts action cards strictly from approved YAML templates, keeping template_id
        for reviewer provenance.
        """
        present_cats = {d.category.value for d in dependencies}
        lang_key = "tr" if language.lower().startswith("tr") else "en"
        cards: list[ActionCardDraft] = []

        for idx, tpl in enumerate(content_library.templates, start=1):
            tpl_cats = set(tpl.get("dependency_categories", []))
            if not (tpl_cats & present_cats) and tpl["template_id"] != "CASH-01":
                continue
            localized = tpl.get(lang_key) or tpl["en"]
            ratio = Decimal(str(tpl.get("default_cost_ratio_of_weekly_outflow", 0.10)))
            est_cost = (weekly_outflow * ratio).quantize(Decimal("0.01"))
            cards.append(
                ActionCardDraft(
                    card_id=f"CARD-{idx:02d}",
                    template_id=tpl["template_id"],
                    hazard=HazardType(tpl["hazard"]),
                    title=localized["title"],
                    trigger_condition=localized["trigger_condition"],
                    steps=list(localized["steps"]),
                    owner_role=approver_role or "Owner / Manager",
                    spending_limit=est_cost,
                    estimated_cost=est_cost,
                    modified_from_template=False,
                )
            )
        return cards
