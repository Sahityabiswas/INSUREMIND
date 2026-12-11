"""Focused confirmation of uncertain monetary details in a voice turn."""
from difflib import SequenceMatcher
import re

from .buyer_preferences import deductible_limit
from .dialogue_flow import spending_ceiling, spending_target
from .entities import AMOUNT, extract, numeric_value, payment_period


AMOUNT_CONFIDENCE = 0.80
PERIOD_WORDS = re.compile(r"\b(?:monthly|per month|a month|annual(?:ly)?|yearly|per year|a year)\b", re.I)
YES = re.compile(r"(?:yes(?:,? (?:please|correct|that's correct|that is correct))?|correct|that's right|that is right)[.!]?", re.I)


def word_scores(transcript):
    """Map recognizer word scores to tokens after spoken-number normalization."""
    original = transcript.text.lower().split()
    if not transcript.word_confidences or len(original) != len(transcript.word_confidences):
        return []
    tokens = list(re.finditer(r"\S+", transcript.normalized_text.lower()))
    normalized = [token.group() for token in tokens]
    scores = [None] * len(tokens)
    for tag, start, end, target, limit in SequenceMatcher(None, original, normalized, autojunk=False).get_opcodes():
        if tag == "equal":
            scores[target:limit] = transcript.word_confidences[start:end]
        elif tag == "replace":
            scores[target:limit] = [min(transcript.word_confidences[start:end])] * (limit - target)
    return [(token.start(), token.end(), score) for token, score in zip(tokens, scores) if score is not None]


def clarification_prompt(check):
    name = {"coverage": "coverage amount", "deductible_limit": "annual deductible limit",
            "premium_target": "starting budget"}.get(
        check["field"], "premium limit")
    heard = check["heard"]
    if check["issue"] == "payment_period":
        return f"I heard {heard} for the {name}. Is that per month or per year?"
    if check["issue"] == "coverage_unit":
        return f"I heard {heard} for the cover. What is the full coverage amount in rupees, lakh, or crore?"
    period = {"monthly": " per month", "annual": " per year"}.get(check["period"], "")
    return f"Did you say {heard}{period} for the {name}?"


def amount_checks(transcript, threshold=AMOUNT_CONFIDENCE, *, deductible_answer=False):
    text = transcript.normalized_text
    if not re.search(r"\d", text):
        return []
    amounts = extract(text)["amounts"]
    scores = word_scores(transcript)
    ceiling = spending_ceiling(text, include_span=True)
    target = spending_target(text, include_span=True)
    deductible = deductible_limit(text, answering=deductible_answer)
    if deductible and ceiling and deductible["start"] == ceiling["start"]:
        ceiling = None
    for special in (ceiling, deductible, target):
        if special is not None and all(item["start"] != special["start"] for item in amounts):
            amounts = sorted([*amounts, special], key=lambda item: item["start"])
    checks = []
    for index, item in enumerate(amounts):
        field = item["kind"]
        confirmed_limit = ceiling is not None and ceiling["start"] == item["start"]
        confirmed_deductible = deductible is not None and deductible["start"] == item["start"]
        has_target = target is not None and target["start"] == item["start"]
        if field != "coverage" and not (confirmed_limit or confirmed_deductible or has_target):
            continue
        field = ("deductible_limit" if confirmed_deductible else "premium_budget" if confirmed_limit
                 else "premium_target" if has_target else field)
        recurring = field in ("premium_budget", "premium_target")
        start = item["start"]
        end = start + len(item["text"].rstrip())
        left = amounts[index - 1]["end"] if index else 0
        right = amounts[index + 1]["start"] if index + 1 < len(amounts) else len(text)
        cadence_start = end if field == "premium_target" else left
        cadence = next(PERIOD_WORDS.finditer(text, cadence_start, right), None) if recurring else None
        period = (ceiling["period"] if field == "premium_budget" else target["period"] if field == "premium_target"
                  else "unknown" if confirmed_deductible else item["period"])
        low_amount = any(score < threshold for a, b, score in scores if a < end and b > start)
        low_cadence = cadence and any(score < threshold for a, b, score in scores
                                      if a < cadence.end() and b > cadence.start())
        missing_period = confirmed_limit and period == "unknown"
        missing_unit = field == "coverage" and item["value"] < 1000 and item["currency"] == "unspecified"
        if low_amount or low_cadence or missing_period or missing_unit:
            if missing_unit:
                misheard_unit = re.match(r"\s+(?:luck|lucks|lack|lacks|lac|lacs)\b(?=\s+(?:cover|coverage|sum insured)\b)",
                                         text[end:], re.I)
                if misheard_unit:
                    end += misheard_unit.end()
            currency = re.match(r"\s*(?:rupees?|inr)\b", text[end:]) if recurring else None
            issue = "coverage_unit" if missing_unit else "amount" if low_amount else "payment_period"
            checks.append({"field": field, "issue": issue,
                           "heard": item["text"].strip(), "value": item["value"], "span": [start, end],
                           "period": period, "cadence_span": list(cadence.span()) if cadence else None,
                           "period_insert": end + (currency.end() if currency else 0),
                           "require_period": missing_period})
    return checks


def clarification_answer(heard, check, threshold=AMOUNT_CONFIDENCE):
    if not heard or heard["confidence"] < threshold:
        return None
    text = heard["normalized_text"].strip().lower().replace("’", "'")
    if YES.fullmatch(text):
        return (None, None) if check["issue"] == "amount" and not check["require_period"] else None
    period = payment_period(text)
    remainder = PERIOD_WORDS.sub("", text).strip()
    remainder = re.sub(r"^(?:(?:no|actually)[, ]+|(?:it was|it's|it is|that's|that is|i said|i meant)\s+)", "", remainder).strip()
    currency = bool(re.search(r"^(?:inr|rs\.?|₹)\s*|\b(?:rupees?|inr)[.!]?$", remainder))
    remainder = re.sub(r"^(?:inr|rs\.?|₹)\s*|\s*(?:rupees?|inr|cover(?:age)?|premium(?: budget)?)[.!]?$", "", remainder).strip().rstrip(".!")
    match = AMOUNT.fullmatch(remainder)
    if remainder and not match:
        return None
    minimum = 0 if check["field"] == "deductible_limit" else 1
    if match and not minimum <= numeric_value(match) <= 10 ** 12:
        return None
    if check["field"] == "coverage":
        if not match or period != "unknown" or (check["issue"] == "coverage_unit" and numeric_value(match) < 1000 and not currency):
            return None
        return (match.group().strip() + (" rupees" if currency and numeric_value(match) < 1000 else ""), None)
    if check["field"] == "deductible_limit":
        return (match.group().strip(), None) if match and period == "unknown" else None
    if (check["require_period"] or check["issue"] == "payment_period") and period == "unknown":
        return None
    if not match and period == "unknown":
        return None
    if check["issue"] == "amount" and not match:
        return None
    return (match.group().strip() if match else None, None if period == "unknown" else period)


def apply_confirmation(text, checks, answer):
    """Update just the confirmed field and rebase any remaining question spans."""
    current, *pending = checks
    amount, period = answer
    start, end = current["span"]
    edits = [(start, end, amount)] if amount is not None else []
    if period and period != current["period"]:
        cadence = "per month" if period == "monthly" else "per year"
        if current["cadence_span"]:
            a, b = current["cadence_span"]
            # Keep adjectival periods grammatical when they appear before the amount.
            edits.append((a, b, ("monthly" if period == "monthly" else "annual") if b < start else cadence))
        else:
            position = current["period_insert"]
            edits.append((position, position, " " + cadence))
    for a, b, replacement in sorted(edits, reverse=True):
        text = text[:a] + replacement + text[b:]
        delta = len(replacement) - (b - a)
        pending = [
            {**check, **{key: [position + delta for position in check[key]]
                       for key in ("span", "cadence_span") if check[key] and check[key][0] >= b},
             "period_insert": check["period_insert"] + delta if check["period_insert"] >= b else check["period_insert"]}
            for check in pending
        ]
    return text, pending


def spoken_response(response, *, brief=True):
    if not response["validation"]["ok"]:
        return "I cannot verify that response. Please use the text interface for clarification."
    text = response["text"]
    if not brief or len(text.split()) <= 52:
        return text
    reason = response.get("generation_reason")
    facts = response.get("facts") or []
    if reason == "entered_written_quote" and facts:
        if response.get("state", {}).get("compare_policy_gaps"):
            return "The comparison shows the differences and their source clauses. Which term would you like to review?"
        quote = facts[0]
        amount, unit = (quote["monthly_inr"], "for the highest monthly payment") if quote["monthly_inr"] is not None else (
            quote["annual_inr"], "for the first year")
        return f"The first entered quote shows {amount:,} rupees {unit}. Review its budget check and underwriting terms with the advisor."
    if reason == "published_insurer_reference" and facts and facts[0].get("annual_base_premium") is not None:
        rate = facts[0]["annual_base_premium"]
        return f"The first published base rate is {rate:,} rupees per year. The insurer can confirm the written premium and installments."
    return text
