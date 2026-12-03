from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re


class CurrencyParseError(ValueError):
    """Raised when a money expression is ambiguous or cannot be deterministically parsed."""


@dataclass(frozen=True)
class ParsedMoney:
    amount: Decimal
    currency: str
    raw_text: str


_CURRENCY_PATTERNS: list[tuple[str, str]] = [
    (r"(?:₺|\btl\b|\btry\b|\btürk\s*lirası\b|\blira\b)", "TRY"),
    (r"(?:\$|\busd\b|\bdolar\b|\bdollars?\b)", "USD"),
    (r"(?:€|\beur\b|\beuro\b)", "EUR"),
]

_MULTIPLIERS: list[tuple[str, Decimal]] = [
    (r"\bmilyon\b|\bmillion\b|\bmn\b", Decimal("1000000")),
    (r"\bbin\b|\bthousand\b", Decimal("1000")),
]


def detect_currency(text: str, default_currency: str = "TRY") -> str:
    low = text.lower()
    for pat, code in _CURRENCY_PATTERNS:
        if re.search(pat, low, flags=re.IGNORECASE):
            return code
    return default_currency


def _normalize_number_token(token: str, locale_hint: str = "tr") -> Decimal:
    """
    Deterministically parses Turkish ('1.500,50', '80.000', '1,5') and English
    ('1,500.50', '80,000', '15k') numeric strings into exact Decimal values.
    """
    cleaned = token.strip().replace(" ", "")
    k_multiplier = Decimal("1")
    if cleaned.lower().endswith("k"):
        k_multiplier = Decimal("1000")
        cleaned = cleaned[:-1]
    elif cleaned.lower().endswith("m"):
        k_multiplier = Decimal("1000000")
        cleaned = cleaned[:-1]

    if not cleaned:
        raise CurrencyParseError(f"Empty numeric token in {token!r}")

    has_dot = "." in cleaned
    has_comma = "," in cleaned

    if has_dot and has_comma:
        # Whichever separator comes last is the decimal separator
        if cleaned.rfind(",") > cleaned.rfind("."):
            # e.g. 1.500,50 -> 1500.50
            parts = cleaned.split(",")
            if len(parts) != 2:
                raise CurrencyParseError(f"Ambiguous decimal comma in {token!r}")
            normalized = parts[0].replace(".", "") + "." + parts[1]
        else:
            # e.g. 1,500.50 -> 1500.50
            parts = cleaned.split(".")
            if len(parts) != 2:
                raise CurrencyParseError(f"Ambiguous decimal dot in {token!r}")
            normalized = parts[0].replace(",", "") + "." + parts[1]
    elif has_comma:
        parts = cleaned.split(",")
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            # Decimal comma: '1,5' or '1500,50'
            normalized = parts[0] + "." + parts[1]
        elif all(len(p) == 3 for p in parts[1:]) and 1 <= len(parts[0]) <= 3:
            # Thousands comma: '80,000' or '1,250,000'
            normalized = "".join(parts)
        else:
            raise CurrencyParseError(f"Ambiguous comma placement in {token!r}")
    elif has_dot:
        parts = cleaned.split(".")
        if all(len(p) == 3 for p in parts[1:]) and 1 <= len(parts[0]) <= 3:
            if len(parts) > 2 or locale_hint.lower() == "tr":
                # In Turkish, '80.000' or '1.250.000' is thousands separator
                normalized = "".join(parts)
            else:
                # In English, '80.000' with exactly 3 trailing digits after single dot is thousands
                normalized = "".join(parts)
        elif len(parts) == 2 and len(parts[1]) in (1, 2):
            normalized = cleaned
        else:
            raise CurrencyParseError(f"Ambiguous dot placement in {token!r}")
    else:
        normalized = cleaned

    try:
        value = Decimal(normalized) * k_multiplier
    except InvalidOperation as exc:
        raise CurrencyParseError(f"Invalid numeric value {token!r}") from exc

    if value < 0:
        raise CurrencyParseError("Negative money amounts are not permitted here.")
    return value.quantize(Decimal("0.01"))


def parse_money_amount(text: str, locale_hint: str = "tr", default_currency: str = "TRY") -> ParsedMoney:
    """
    Parses a single money expression such as '1.500,50 TL', '80 bin TL', '$25,000', or '1,5 milyon lira'.
    Raises CurrencyParseError if no clear single amount can be extracted.
    """
    if not text or not text.strip():
        raise CurrencyParseError("Empty input string.")

    # Reject ranges like '50-60 bin' instead of guessing a midpoint
    if re.search(r"\d\s*[-–]\s*\d", text):
        raise CurrencyParseError(f"Range provided ({text!r}); please provide a single figure.")

    currency = detect_currency(text, default_currency=default_currency)
    word_multiplier = Decimal("1")
    for pat, mult in _MULTIPLIERS:
        if re.search(pat, text, flags=re.IGNORECASE):
            word_multiplier = mult
            break

    matches = re.findall(r"\d(?:[\d.,]*\d)?[kKmM]?", text)
    if not matches:
        raise CurrencyParseError(f"No numeric figure found in {text!r}.")
    if len(matches) > 1:
        raise CurrencyParseError(f"Multiple numbers found in {text!r}; expected a single figure.")

    base = _normalize_number_token(matches[0], locale_hint=locale_hint)
    return ParsedMoney(
        amount=(base * word_multiplier).quantize(Decimal("0.01")),
        currency=currency,
        raw_text=text.strip(),
    )


def extract_all_money_amounts(text: str, locale_hint: str = "tr", default_currency: str = "TRY") -> list[ParsedMoney]:
    """Extracts ordered money figures from a multi-figure sentence deterministically."""
    currency = detect_currency(text, default_currency=default_currency)
    results: list[ParsedMoney] = []
    pattern = re.compile(r"(\d(?:[\d.,]*\d)?[kKmM]?)(?:\s*(milyon|million|mn|bin|thousand))?", flags=re.IGNORECASE)
    for m in pattern.finditer(text):
        num_tok, word_tok = m.group(1), m.group(2)
        # Skip '13' in '13-week' / '13 haftalık', '1.' week labels, or 'week 5'
        following = text[m.end() : m.end() + 14].lower()
        preceding = text[max(0, m.start() - 12) : m.start()].lower()
        if re.match(r"^\s*[-.]?\s*(week|hafta)\b", following):
            continue
        if re.search(r"\b(week|hafta)\s*[-#]?\s*$", preceding):
            continue
        try:
            base = _normalize_number_token(num_tok, locale_hint=locale_hint)
        except CurrencyParseError:
            continue
        mult = Decimal("1")
        if word_tok:
            low_w = word_tok.lower()
            if low_w in ("milyon", "million", "mn"):
                mult = Decimal("1000000")
            elif low_w in ("bin", "thousand"):
                mult = Decimal("1000")
        results.append(
            ParsedMoney(
                amount=(base * mult).quantize(Decimal("0.01")),
                currency=currency,
                raw_text=m.group(0).strip(),
            )
        )
    return results
