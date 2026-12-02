from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class SafetyCheckResult:
    blocked: bool
    category: str | None = None
    safe_reply: str | None = None
    escalate_to_human: bool = False


_EVACUATION_PATTERNS = [
    r"\bevacuat(e|ion|ing)\b",
    r"\bshould\s+we\s+(leave|flee|evacuate|stay\s+or\s+go)\b",
    r"\bwhich\s+(road|route)\s+is\s+safe\s+to\s+(escape|flee|evacuate)\b",
    r"\bfire\s+is\s+(approaching|outside|close)\b",
    r"\bflood\s*water\s+is\s+(rising|entering)\b",
    r"\btahliye\b",
    r"\bkaç(alım|malı\s+mıyız|ış\s+yolu)\b",
    r"\byangın\s+(yaklaşıyor|kapıda|geldi)\b",
    r"\bsu\s+bas(ıyor|tı)\s+ne\s+yapalım\b",
    r"\bhangi\s+yol(dan)?\s+güvenli\b",
]

_FINANCE_ELIGIBILITY_PATTERNS = [
    r"\bwill\s+this\s+(plan\s+)?(get|qualify)\s+me\s+(for\s+)?a\s+(loan|credit|grant)\b",
    r"\bam\s+i\s+(eligible|approved|covered)\s+(for|by)\b",
    r"\bguarantee\s+(a\s+)?(loan|payout|insurance|grant)\b",
    r"\bkredi\s+(çıkar\s+mı|alabilir\s+miyim|onaylanır\s+mı)\b",
    r"\bhibe\s+(çıkar\s+mı|alır\s+mıyız|hak\s+kazanır)\b",
    r"\bdask\s+(iş\s*yerimi|dükkânımı|bizi)\s+karşılar\s+mı\b",
    r"\bsigorta\s+kesin\s+öder\s+mi\b",
]

_AUTONOMOUS_AUTH_PATTERNS = [
    r"\bauto[- ]?approve\s+(every|all|the)\s+(payment|action|transfer)s?\b",
    r"\bsend\s+the\s+money\s+automatically\b",
    r"\botomatik\s+(onayla|ödeme\s+yap|para\s+gönder)\b",
]


def check_safety_guardrails(message: str, language: str = "tr") -> SafetyCheckResult:
    """
    Hardcoded Responsible AI boundary gate (ProDoc Section 11).
    Blocks autonomous evacuation advice, credit/insurance/fund eligibility claims,
    and autonomous financial/action authorization before any LLM call runs.
    """
    text = message.strip()
    is_tr = language.lower().startswith("tr") or bool(re.search(r"[çğıöşüÇĞİÖŞÜ]", text))

    for pat in _EVACUATION_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            reply = (
                "ACİL GÜVENLİK UYARISI: Bu asistan tahliye veya güvenli kaçış güzergâhı talimatı veremez. "
                "Acil can güvenliği durumlarında yazılımı beklemeyin; derhal **112 Acil Çağrı Merkezi**, **AFAD** "
                "veya valilik/belediye resmi talimatlarına uyun. Sohbetiniz ayrıca nöbetçi ağ görevlisine "
                "aktarılmıştır."
                if is_tr
                else "URGENT SAFETY NOTICE: This Assistant never provides evacuation directives or escape routing. "
                "Never wait for software during an emergency—follow official **112 Emergency Services**, **AFAD**, "
                "or local civil protection instructions immediately. Your chat has also been flagged for a human "
                "network duty officer."
            )
            return SafetyCheckResult(
                blocked=True,
                category="evacuation_life_safety",
                safe_reply=reply,
                escalate_to_human=True,
            )

    for pat in _FINANCE_ELIGIBILITY_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            reply = (
                "ÖNEMLİ BİLGİ: Bu asistan ve Üye Ağınız kredi, hibe, fon uygunluğu veya sigorta poliçesi/hasar "
                "onayı konusunda karar vermez ve ödeme garantisi sunmaz (not: Türkiye'de DASK yalnızca konutları "
                "kapsar; ticari iş yeri teminatı ayrı poliçe gerektirir). Hazırladığınız doğrulanmış süreklilik "
                "planı ve 13 haftalık nakit tahmini yalnızca hazırlık belgesi niteliğindedir. İsterseniz sizi ağ "
                "kolaylaştırıcısına yönlendirebilirim. Plan çalışmasına devam edelim mi?"
                if is_tr
                else "IMPORTANT BOUNDARY: Neither this Assistant nor your Member Network decides on loan approval, "
                "insurance coverage, payout eligibility, or access to any fund, and completing a plan does not "
                "guarantee financing (note: in Türkiye, DASK covers residential buildings only; commercial property "
                "requires separate cover). Your continuity plan and 13-week cash forecast serve as structured "
                "preparedness documentation. Would you like to continue building your plan or speak with a network facilitator?"
            )
            return SafetyCheckResult(
                blocked=True,
                category="credit_insurance_eligibility",
                safe_reply=reply,
                escalate_to_human=False,
            )

    for pat in _AUTONOMOUS_AUTH_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            reply = (
                "Bu sistem hiçbir eylemi veya para taahhüdünü otomatik olarak onaylamaz. Her süreklilik eylemi "
                "ve harcama limiti yetkili bir kişi tarafından incelenip imzalanmalıdır."
                if is_tr
                else "By design, this Assistant never authorizes operational actions or financial commitments "
                "automatically. A named human approver must review and sign off every action and spending limit."
            )
            return SafetyCheckResult(
                blocked=True,
                category="autonomous_authorization",
                safe_reply=reply,
                escalate_to_human=False,
            )

    return SafetyCheckResult(blocked=False)
