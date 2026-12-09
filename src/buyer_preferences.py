"""Record buyer-stated deductible preferences separately from premium and cover."""
import re

from .entities import AMOUNT, amount_currency, numeric_value

_LIMIT = re.compile(
    r"\b(?:(?:(?:my|our|the) )?(?:maximum|max|highest) (?:annual )?deductible(?: (?:is|of))?"
    r"|(?:my|our|the) (?:annual )?deductible (?:limit|cap)(?: (?:is|of))?"
    r"|(?:keep|want) (?:my |our |the )?(?:annual )?deductible (?:under|below|at most|within)"
    r"|(?:annual )?deductible (?:must be|should be|of) (?:at most|no more than|under|up to|below))"
    r"\s+(?:₹|rs\.?|inr|[$€£]|usd|eur|gbp)?\s*", re.I,
)
_SUFFIX_LIMIT = re.compile(
    r"\b(?:i|we) can (?:only )?(?:pay|afford|handle) (?:up to|at most|no more than|a maximum of)"
    r"\s+(?:₹|rs\.?|inr|[$€£]|usd|eur|gbp)?\s*", re.I,
)
_ANSWER = re.compile(r"\s*(?:(?:make that|actually|up to|at most|no more than)[, ]+)?(?:₹|rs\.?|inr|[$€£]|usd|eur|gbp)?\s*", re.I)


def deductible_limit(text, *, answering=False):
    normalized = text.replace("’", "'")
    if "?" in normalized:
        return None
    candidates = []
    for prefix in _LIMIT.finditer(normalized):
        candidates.append((prefix.start(), AMOUNT.match(normalized, prefix.end())))
    for prefix in _SUFFIX_LIMIT.finditer(normalized):
        match = AMOUNT.match(normalized, prefix.end())
        if match and re.match(r"\s*(?:(?:inr|rupees?)\s+)?(?:as|for|toward|towards) (?:an? |the |my |our )?(?:annual )?deductible\b",
                              normalized[match.end():], re.I):
            candidates.append((prefix.start(), match))
    if answering:
        prefix = _ANSWER.match(normalized)
        answer = AMOUNT.match(normalized, prefix.end())
        if answer and re.fullmatch(r"\s*(?:(?:inr|rupees?|(?:annual )?deductible)\s*)?[.!]?\s*", normalized[answer.end():], re.I):
            candidates.append((0, answer))
    for start, match in sorted(candidates, key=lambda item: item[0], reverse=True):
        before = normalized[:start]
        if not match or re.search(r"\b(?:if|suppose|imagine|not|don't)\b[^.!?;]*$", before, re.I):
            continue
        if re.search(r"\b(?:their|its|(?:insurer|plan|policy|quote)'s)\s+$", before, re.I):
            continue
        if re.match(r"\s*(?:(?:inr|rupees?)\s+)?(?:per month|monthly|a month)\b", normalized[match.end():], re.I):
            continue
        value = numeric_value(match)
        if 0 <= value <= 10 ** 8:
            return {"value": value, "currency": amount_currency(text, match.start(), match.end()),
                    "kind": "deductible_limit", "period": "unknown", "text": match.group().strip(),
                    "start": match.start(), "end": match.end()}
    return None


def deductible_preference(text, limit):
    if limit is not None:
        return "lower"
    text = text.lower().replace("’", "'")
    if re.search(r"\b(?:deductible (?:does not|doesn't) matter|any deductible is (?:fine|okay)|no deductible limit)\b", text):
        return "flexible"
    if re.search(
        r"\b(?:prefer|want|need|would rather have|looking for) (?:an? |the )?(?:lower|low|smaller) deductible\b"
        r"|\b(?:worried|concerned|hesitant) (?:about|by) (?:an? |the )?(?:high |higher |large |big )?deductible\b"
        r"|\b(?:deductible (?:is )?too high|avoid (?:an? |the )?(?:high|higher|big|large) deductible)\b", text
    ):
        return "lower"
    return None
