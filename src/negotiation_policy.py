"""Constrained choices for an open family-health price objection."""
from itertools import combinations
from math import log1p

from .advisor_case import quote_options, quote_reply
from .common import ACTIONS
from .state_products import NEGOTIATION_STATE_DIM, encode_negotiation

STRATEGY_TASK = "quote_negotiation"
CLARIFY = "ASK_CLARIFYING_QUESTION"
EXPLAIN = "AFFORDABILITY_FRAMING"
COMPARE = "COMPARE_OPTIONS"
VERIFY = "BUILD_TRUST"
OFFER_REVIEW = "FOLLOW_UP"
STRATEGY_ACTIONS = (CLARIFY, EXPLAIN, COMPARE, VERIFY, OFFER_REVIEW)
LEGACY_QUOTE_STRATEGY_STATE_DIM = NEGOTIATION_STATE_DIM + 13 + len(STRATEGY_ACTIONS)
QUOTE_STRATEGY_STATE_DIM = LEGACY_QUOTE_STRATEGY_STATE_DIM + 9

INELIGIBLE = {"expired", "different_cover_need", "household_needs_check"}
QUESTIONS = {
    "budget": "What premium limit can you comfortably stay within, and is that monthly or annual?",
    "payment_period": "Is that premium limit monthly or annual?",
    "coverage": "What amount of coverage would you like to keep?",
    "deductible_limit": "What is the highest annual deductible you’d be comfortable with?",
    "price_priority": "Would you prefer to keep your coverage target or consider lower cover to reduce the premium?",
}


def _comparison(quotes, period, lower_cover_allowed):
    if period not in ("monthly", "annual"):
        return None
    price = "monthly_inr" if period == "monthly" else "annual_inr"
    priced = [quote for quote in quotes if quote[price] is not None]
    for first, second in combinations(priced, 2):
        if first.get("coverage_basis") != second.get("coverage_basis"):
            continue
        cheaper, dearer = sorted((first, second), key=lambda q: q[price])
        if (dearer["coverage_fit"] is not True or cheaper["budget_fit"] is not True
                or cheaper[price] >= dearer[price]):
            continue
        reduced_cover = cheaper["cover_inr"] < dearer["cover_inr"]
        if reduced_cover and not lower_cover_allowed:
            continue
        deductible = [quote["terms"].get("deductible") for quote in (dearer, cheaper)]
        copay = [quote["terms"].get("copay") for quote in (dearer, cheaper)]
        for field, entries in (("deductible", deductible), ("copay", copay)):
            if all(entries) and entries[0]["value"] != entries[1]["value"]:
                return (dearer, cheaper), field
        if reduced_cover:
            return (dearer, cheaper), "cover"
    return None


def build_strategy(review, priority, used_moves, *, focus=None):
    buyer = review["buyer"]
    budget = buyer.get("premium_budget") or {}
    period, cap = budget.get("period"), budget.get("value")
    has_budget = bool(cap and budget.get("currency") in ("INR", "unspecified"))
    target = buyer.get("coverage_target")
    deductible_limit = buyer.get("deductible_limit")
    prefers_lower_deductible = buyer.get("deductible_preference") == "lower"
    eligible = [quote for quote in review["quotes"] if quote["status"] not in INELIGIBLE]
    same_cover = [quote for quote in eligible if quote["coverage_fit"] is True]
    matching = [quote for quote in same_cover if quote["budget_fit"] is True
                and (not deductible_limit or quote["deductible_fit"] is True)]
    missing_deductible = bool(deductible_limit and any(q["deductible_fit"] is None and q["budget_fit"] is True
                                                    for q in same_cover))
    missing_monthly = period == "monthly" and any(q["monthly_inr"] is None for q in same_cover)
    needs_underwriting = bool(matching and all(q["underwriting"] != "confirmed" for q in matching))
    lower_cover_allowed = priority == "explore_lower_cover"
    pair = _comparison(eligible, period, lower_cover_allowed) if target and has_budget else None
    if (focus == "payment" and len(matching) > 1 and not prefers_lower_deductible
            or focus == "deductible" and deductible_limit and len(matching) == 1):
        pair = None
    question = ("coverage" if target is None else "budget" if not has_budget else
                "payment_period" if period not in ("monthly", "annual") else
                "deductible_limit" if prefers_lower_deductible and not deductible_limit else
                "price_priority" if not priority and not deductible_limit else None)
    evidence = matching or [quote for quote in same_cover
                            if quote["budget_fit"] is False or quote["deductible_fit"] is False]
    if focus in ("payment", "deductible") and evidence:
        price = "monthly_inr" if period == "monthly" else "annual_inr"
        if prefers_lower_deductible:
            evidence = sorted(evidence, key=lambda quote: (
                quote["deductible_fit"] is False, quote["budget_fit"] is False,
                quote["terms"].get("deductible", {"value": float("inf")})["value"], quote[price] or float("inf")))
        else:
            evidence = sorted(evidence, key=lambda quote: quote[price] or float("inf"))
    verify = ("deductible_evidence" if missing_deductible and not matching else
              "monthly_payment" if missing_monthly and not matching else
              "underwriting" if needs_underwriting else "current_quote" if not same_cover else None)
    candidates = {OFFER_REVIEW: {"move": "offer_advisor_review", "facts": []}}
    if question and question not in used_moves:
        candidates[CLARIFY] = {"move": question, "facts": []}
    if verify and verify not in used_moves:
        candidates[VERIFY] = {"move": verify, "facts": []}
    if evidence and "explain_quote" not in used_moves:
        candidates[EXPLAIN] = {"move": "explain_quote", "facts": quote_options({"quotes": evidence[:1]})}
    if pair and "compare_tradeoff" not in used_moves:
        quotes, term = pair
        facts = quote_options({"quotes": quotes})
        if term != "cover":
            for fact, quote in zip(facts, quotes):
                fact["comparison_clause"] = {**quote["terms"][term], "document": quote["document"]}
        candidates[COMPARE] = {"move": "compare_tradeoff", "facts": facts, "comparison_term": term}

    cost_field = "monthly_inr" if period == "monthly" else "annual_inr"
    observed_costs = [q[cost_field] for q in same_cover if has_budget and q["budget_fit"] is not None]
    margin = (cap - min(observed_costs)) / max(cap, min(observed_costs)) if observed_costs else 0.0
    features = [
        bool(eligible), bool(same_cover), bool(matching), any(q["budget_fit"] is False for q in same_cover),
        missing_monthly, needs_underwriting, bool(pair), lower_cover_allowed, priority == "keep_cover",
        bool(observed_costs), margin, len(eligible) / 8, "offer_advisor_review" in used_moves,
        *(action in candidates for action in STRATEGY_ACTIONS),
    ]
    mask = [action in candidates for action in ACTIONS]
    return candidates, features, mask


def encode_quote_strategy(state, features, *, legacy=False):
    observation = [*encode_negotiation(state), *map(float, features)]
    if legacy:
        return observation
    limit = state.get("deductible_limit")
    focus = state.get("sales_focus")
    evidence = [
        limit is not None, log1p(limit["value"]) / log1p(100_000_000) if limit else 0.0,
        state.get("deductible_preference") == "lower",
        *(focus == option for option in ("payment", "value", "deductible", "competing_quote")),
        len(state.get("price_concerns", ())) > 1, bool(limit and limit["currency"] == "other"),
    ]
    return [*observation, *map(float, evidence)]


def rule_strategy(candidates):
    if CLARIFY in candidates and candidates[CLARIFY]["move"] != "price_priority":
        return CLARIFY
    for action in (COMPARE, VERIFY, EXPLAIN, CLARIFY, OFFER_REVIEW):
        if action in candidates:
            return action
    raise ValueError("No permitted negotiation action")


def strategy_reply(action, decision, state):
    move, facts = decision["move"], decision["facts"]
    if action == CLARIFY:
        return QUESTIONS[move]
    if action == EXPLAIN:
        reply = quote_reply(facts, next_step=False)
        quote = facts[0]
        if (state.get("deductible_preference") or quote["deductible_limit_checked"]) and quote.get("deductible_evidence"):
            term = quote["deductible_evidence"]
            reply += f" Its annual deductible is INR {term['value']:,}, documented in {term['document']} ({term['clause']})."
        if quote["status"] == "outside_buyer_limits":
            reply += " An advisor can look for an option within your stated limits."
        return reply
    if action == COMPARE:
        reply = quote_reply(facts, next_step=False)
        terms = [item["comparison_clause"] for item in facts if "comparison_clause" in item]
        if terms:
            term = decision["comparison_term"]
            label = "annual deductible" if term == "deductible" else "co-pay"
            unit = "INR " if term == "deductible" else ""
            suffix = "%" if term == "copay" else ""
            detail = [f"{unit}{item['value']:,}{suffix} in {item['document']} ({item['clause']})" for item in terms]
            reply += f" The documented {label} is {detail[0]} for the first quote and {detail[1]} for the second."
            if term == "deductible":
                reply += " A higher deductible means you cover more eligible costs before the policy starts paying."
        return reply
    if action == VERIFY:
        return {
            "deductible_evidence": "The written quote does not confirm the annual deductible. Let's check the source terms before judging it against your limit.",
            "monthly_payment": "The written quote does not show the highest monthly installment. An advisor can confirm the payment schedule before we judge it against your limit.",
            "underwriting": "The price appears within your stated limits. An advisor can confirm the outstanding underwriting conditions before you decide.",
            "current_quote": "We need a current written quote for your household and coverage target before we can judge the cost.",
        }[move]
    if state.get("advisor_review_already_offered"):
        return "We can leave the decision here. Your coverage and spending limits will guide any later review."
    return "An advisor can check for options within your stated limits. You can decide whether to continue after seeing the written terms."
