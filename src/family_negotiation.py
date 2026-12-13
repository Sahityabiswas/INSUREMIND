"""Buyer-scoped facts and evidence-first moves for family-health conversations."""
import re

from .advisor_case import SANDBOX_QUOTE, quote_options
from .entities import AMOUNT, amount_currency, numeric_value, payment_period
from .spoken_numbers import normalize_english_numbers

PRACTICE_CASE = "family_negotiation"
COMPETITOR = re.compile(
    r"\b(?:another|other|different|competing) (?:company|insurer|provider|offer|quote)\b"
    r"|\b(?:competitor(?:'s)?|their (?:offer|quote|premium)|they (?:offered|quoted))\b", re.I
)
OFFER = re.compile(r"\b(?:offer(?:ed|s|ing)?|quot(?:e|ed|es|ing)|premium|match|beat|cheaper|price)\b", re.I)
AFFIRM = re.compile(r"^\s*(?:yes|yeah|yep|sure|okay|ok|go ahead|right|exactly|definitely|that sounds reasonable|sounds reasonable)\b", re.I)
NEGATE = re.compile(r"^\s*(?:no|nope|probably not)\b", re.I)
CLAUSES = re.compile(r"(?<=[.!?])\s+|,?\s+\b(?:but|while|whereas|instead|however|and\s+(?=(?:i|we)\s))\s*", re.I)
EXISTING = re.compile(r"\b(?:(?:i|we)\s+(?:(?:already|currently)\s+)?(?:have|hold)|existing|currently covered|current (?:cover|policy)|employer (?:cover|insurance))\b", re.I)
DESIRED = re.compile(r"\b(?:want|need|looking for|target is|upgrading to|increase (?:it )?to|raise (?:it )?to|from.+\bto)\b", re.I)
HYPOTHETICAL = re.compile(r"\b(?:what if|how about|suppose|hypothetically|considering)\b", re.I)
EMPLOYER = re.compile(r"\b(?:employer[- ](?:provided\s+)?(?:health\s+)?(?:cover(?:age)?|insurance|policy)|(?:insurance|cover(?:age)?) (?:from|through) (?:my |our )?(?:job|employer|company)|work insurance)\b", re.I)
ALTERNATIVE = re.compile(r"\b(?:super[ -]?top[ -]?up|other options|cheaper alternative|affordable alternative|can(?:not|'t) afford|cannot stretch)\b", re.I)
VALUE = re.compile(r"\b(?:value for (?:my )?money|value for the price|worth (?:it|the premium|the price)|why (?:should|would) (?:i|we) (?:choose|buy|pick)|what (?:do|would) (?:i|we) get)\b", re.I)
CLAIM = re.compile(r"\b(?:claims?\b.{0,65}\b(?:reject\w*|denied|paid|process|eligib\w*)|(?:reject\w*|deny|file|make)\b.{0,35}\bclaims?|claim process|claim procedure)\b", re.I)
TRUST = re.compile(r"\b(?:do not trust|don't trust|distrust|scam|hidden terms|can i trust|can we trust)\b", re.I)
DISCOUNT = re.compile(r"\b(?:discounts?|promo code|promotions?)\b", re.I)
CONDITIONAL = re.compile(r"\b(?:interested|ready|proceed|apply|buy)\b.{0,45}\b(?:if|provided|only when|subject to)\b|\b(?:if|provided|only when)\b.{0,80}\b(?:interested|ready|proceed|apply|buy)\b", re.I)
PRICE_RESISTANCE = re.compile(r"\b(?:too (?:high|expensive|pricey)|(?:premium|price|cost|payment)\b.{0,18}\bhigh|\d[\d,]*(?:\.\d+)? (?:is|seems) high|over (?:my|our|the) budget|can(?:not|'t) afford)\b", re.I)
BUYER_REFUSAL = re.compile(r"\s*(?:no[, ]+)?(?:i|we) (?:do not|don't) want to (?:buy|continue)(?: (?:this|a) (?:plan|policy))?[.!]*\s*", re.I)


def competing_offer(text):
    return bool(COMPETITOR.search(text) and OFFER.search(text))


def _money(amount):
    return f"₹{amount:,.2f}".rstrip("0").rstrip(".")


def format_cover(amount):
    return f"₹{amount / 100_000:g} lakh" if amount >= 100_000 else _money(amount)


def _period_label(period):
    return {"monthly": "a month", "annual": "a year"}.get(period, "")


def _number(clause):
    for match in AMOUNT.finditer(clause):
        value = numeric_value(match)
        currency = amount_currency(clause, match.start(), match.end())
        if 0 < value <= 10 ** 12:
            yield match, value, currency


def _buyer_fact(name, source, **fields):
    return {"display_name": name, "source": source, **fields}


def move(step, text, *, question=None, facts=(), wording=None):
    return {"step": step, "adaptive": True, "text": text, "question": question,
            "facts": list(facts), "wording": wording}


class FamilyNegotiation:
    def __init__(self):
        self.current_cover = None
        self.goal = None
        self.cover_source = None
        self.continuation = None
        self.competitor = None
        self.flexibility = None
        self.review_interest = False
        self.concerns = {}
        self.answer = None

    def snapshot(self, pending):
        return {"current_cover": self.current_cover, "protection_goal": self.goal,
                "cover_source": self.cover_source, "employer_continuation": self.continuation,
                "competitor_offer": self.competitor, "budget_flexibility": self.flexibility,
                "review_interest": self.review_interest, "unresolved_concerns": list(self.concerns),
                "pending_confirmation": pending}

    def observe(self, text, pending, last_period):
        """Keep amounts attached to the speaker and clause that supplied them."""
        self.answer = "yes" if AFFIRM.search(text) else "no" if NEGATE.search(text) else None
        if pending == "protection_goal" and self.answer == "yes":
            self.goal = "unexpected_hospital_expenses"
        if pending == "employer_continuation" and (self.answer or re.search(r"\b(?:not sure|don't know|uncertain)\b", text, re.I)):
            self.continuation = "reported_continuing" if self.answer == "yes" and "probably" not in text.lower() else "unconfirmed"
            self.concerns.pop("employer_continuation", None)
        if pending == "budget_flexibility" and (self.answer or re.search(r"\b(?:maybe|if the benefits|value for)\b", text, re.I)):
            self.flexibility = "firm" if self.answer == "no" else "consider_with_evidence"
        if pending in ("alternative_review", "quote_review") and self.answer:
            self.review_interest = self.answer == "yes"
        if EMPLOYER.search(text):
            self.cover_source = "employer"
            self.concerns["employer_continuation"] = None
        if re.search(r"\b(?:unexpected hospital expenses|hospital bills|large medical bills)\b", text, re.I):
            self.goal = "unexpected_hospital_expenses"
        target, existing_values = None, set()
        for clause in CLAUSES.split(normalize_english_numbers(text)):
            if competing_offer(clause):
                self.concerns["competing_quote"] = None
                cue = OFFER.search(clause)
                prices = [(value, currency) for match, value, currency in _number(clause) if match.start() >= cue.start()
                          and not re.match(r"\s*(?:of\s+)?(?:cover(?:age)?|sum insured)\b", clause[match.end():], re.I)]
                if prices:
                    value, currency = prices[-1]
                    period = payment_period(clause)
                    self.competitor = {"value": value, "currency": currency,
                                       "period": period if period != "unknown" else last_period,
                                       "source": "buyer_reported"}
                continue
            if HYPOTHETICAL.search(clause) or "?" in clause:
                continue
            for match, value, currency in _number(clause):
                prefix = clause[:match.start()]
                after = clause[match.end():]
                cover_words = re.search(r"\b(?:cover(?:age)?|sum insured|hospital plan)\b", clause, re.I)
                if (currency == "other" or value < 1000 and currency == "unspecified"
                        or value < 100_000 and not (cover_words or pending in ("coverage", "existing"))
                        or re.search(r"\b(?:budget|premium|deductible|earn|salary)\b", prefix, re.I)
                        or re.match(r"\s*(?:per |a )?(?:month|year)\b", after, re.I)):
                    continue
                if DESIRED.search(prefix) and (cover_words or existing_values or pending == "coverage"):
                    target = value
                elif EXISTING.search(prefix) and (pending == "existing" or re.search(r"\b(?:cover(?:age)?|insurance|policy|employer)\b", clause, re.I)):
                    self.current_cover = value
                    existing_values.add(value)
        for concern, pattern in (("price", PRICE_RESISTANCE), ("value", VALUE), ("trust", TRUST),
                                 ("claim", CLAIM), ("discount", DISCOUNT)):
            if pattern.search(text):
                self.concerns[concern] = None
        return target, existing_values

    def select(self, text, pending, review, *, comparison_period, ceiling_changed=False):
        buyer = review["buyer"]
        cap = buyer.get("premium_budget") or {}
        quotes = [quote for quote in review["quotes"] if quote["status"] not in ("expired", "different_cover_need", "household_needs_check")]
        primary = next((quote for quote in quotes if quote.get("comparison_role") != "competitor"
                        and quote.get("coverage_basis") != "supplemental"), None)
        active = pending is not None and self.answer is not None
        if competing_offer(text):
            return self.compare_competitor(quotes, primary, comparison_period)
        if CLAIM.search(text) or TRUST.search(text):
            label = "claim" if CLAIM.search(text) else "trust"
            terms = primary["terms"] if primary else {}
            clause = terms.get("claim_eligibility") or terms.get("exclusions")
            evidence = quote_options({"quotes": [primary]}) if clause else []
            details = (f"The written terms state {clause['value'].rstrip('.')} in {clause['clause']}. " if clause else
                       "We can check the written eligibility, waiting periods, and exclusions before you decide. ")
            return move("verify_" + label, "It makes sense to want proof before relying on a policy. " + details
                        + "Which treatment or claim condition would you like to check?", question="claim_evidence", facts=evidence)
        if DISCOUNT.search(text):
            discount = primary["terms"].get("discount") if primary else None
            if discount:
                return move("explain_discount", f"The written quote lists {discount['value'].rstrip('.')} in {discount['clause']}. "
                            "Let’s confirm the payable premium and any conditions on that quote before you decide.",
                            facts=quote_options({"quotes": [primary]}))
            return move("verify_discount", "Any discount needs to appear in the quote for your household. "
                        "We can compare the documented prices and keep your spending limit in place. "
                        "Is there a written discount offer you’d like me to check?", question="discount_evidence")
        if EMPLOYER.search(text) and self.continuation is None:
            return move("verify_employer_cover", "Your employer cover is useful today. Its terms will tell us whether you can rely on it later. "
                        "Does your employer’s policy say whether the cover continues if you change jobs or retire?", question="employer_continuation")
        if VALUE.search(text):
            competing = any(quote.get("comparison_role") == "competitor" for quote in quotes)
            if competing and "competing_quote" in self.concerns:
                return self.compare_competitor(quotes, primary, comparison_period)
            if "competing_quote" in self.concerns or re.search(r"\bwhy (?:should|would)\b", text, re.I):
                claim, copay = 500_000, 20
                share = claim * copay // 100
                example = _buyer_fact("Co-pay illustration", "illustration", copay=copay,
                                      eligible_claim=format_cover(claim), buyer_share=format_cover(share))
                return move("illustrate_claim_cost", "Only consider the higher-priced option if its terms add value for your family. "
                            f"For illustration, a {copay}% co-pay on a {format_cover(claim)} eligible claim would be {format_cover(share)}. "
                            "Shall we check whether either written policy has a co-pay?", question="compare_terms", facts=[example])
            comparable = cap.get("period") in ("monthly", "annual") and cap.get("currency") != "other"
            period = cap.get("period")
            quoted = primary.get("monthly_inr" if period == "monthly" else "annual_inr") if primary and comparable else None
            if quoted and cap.get("value") and quoted > cap["value"]:
                delta = round(quoted - cap["value"], 2)
                facts = quote_options({"quotes": [primary]})
                facts.append(_buyer_fact("Difference from buyer’s stated budget", "budget_comparison", premium_difference=delta))
                opening = f"The written option sits {_money(delta)} {_period_label(period)} above your stated budget. "
            else:
                facts, opening = [], "Value depends on what the policy pays for and what you might have to pay yourself. "
            return move("explain_value", opening + "We can compare the written terms before you consider spending more. "
                        "Which matters more to you, a lower premium or lower costs if you need to claim?", question="value_priority",
                        facts=facts, wording="explain how to compare premium and out of pocket costs")
        if active and pending in ("compare_terms", "claim_evidence"):
            return move("review_evidence", "Let’s compare the written co-pay, room limit, waiting periods, and exclusions. "
                        "We can use whichever quote best meets your requirements once those terms are confirmed.")
        if CONDITIONAL.search(text) or re.fullmatch(r"\s*(?:i am|i'm|we are|we're) interested[.!]?\s*", text, re.I):
            self.review_interest = True
            return self.review_move(review)
        if active and pending == "quote_review":
            return self.review_move(review) if self.answer == "yes" else move(
                "decline_review", "We can leave the decision here. You can return to the quote whenever you’re ready.")
        if active and pending == "alternative_review" and self.answer == "no":
            return move("decline_alternative", "We can set that option aside and keep your coverage goal and budget in place.")
        if ceiling_changed and PRICE_RESISTANCE.search(text) and cap.get("period") in ("monthly", "annual"):
            if re.search(r"\b(?:firm|strict|hard limit|maximum|at most|no more than|cannot (?:stretch|spend|pay)|can't (?:stretch|spend|pay))\b", text, re.I):
                self.flexibility = "firm"
            elif self.flexibility is None:
                return move("clarify_flexibility", "The premium needs to be manageable over time. "
                            "Is this your firm spending limit, or would you like to compare what a higher premium would add?",
                            question="budget_flexibility")
        if active and pending == "protection_goal":
            if self.answer == "no":
                return move("discover_goal", "What would you most like family insurance to protect you from?", question="protection_goal")
            return move("discover_cover", "Let’s use that goal to check for gaps. What cover do you already have for your family?", question="existing")
        return None

    def compare_competitor(self, quotes, primary, period):
        offer = self.competitor
        if offer and offer["period"] != "unknown":
            period = offer["period"]
        price_key = {"monthly": "monthly_inr", "annual": "annual_inr"}.get(period)
        candidates = [quote for quote in quotes if quote.get("comparison_role") == "competitor"
                      and (not offer or offer["currency"] != "other" and (not price_key or quote.get(price_key) == offer["value"]))]
        other = candidates[0] if len(candidates) == 1 else None
        if primary and other:
            facts = quote_options({"quotes": [primary, other]})
            if price_key and all(quote.get(price_key) for quote in (primary, other)):
                first, second = (_money(quote[price_key]) for quote in (primary, other))
                detail = f"For the same household, our written option lists {first} {_period_label(period)} and the competing quote lists {second} {_period_label(period)}. "
                if primary["cover_inr"] != other["cover_inr"]:
                    detail += "The cover amounts differ. "
            else:
                detail = "We need the same payment schedule for both written quotes before calling either one cheaper. "
            for key, label in (("copay", "co-pay"), ("deductible", "deductible"), ("room", "room category"),
                               ("waiting", "waiting period"), ("exclusions", "exclusions")):
                own, rival = primary["terms"].get(key), other["terms"].get(key)
                if own and rival and own["value"] != rival["value"]:
                    unit = "%" if key == "copay" else ""
                    detail += f"The written {label} is {own['value']}{unit} on our option and {rival['value']}{unit} on theirs. "
                    break
            return move("compare_written_offer", detail + "Which difference matters most for your family?",
                        question="value_priority", facts=facts)
        if offer and offer["currency"] != "other":
            label = _period_label(offer["period"])
            opening = f"You mentioned a competing quote of {_money(offer['value'])}{' ' + label if label else ''}. "
            facts = [_buyer_fact("Buyer-reported competing offer", "buyer_reported_offer", reported_premium=offer["value"], payment_period=offer["period"])]
        else:
            opening, facts = "That offer is worth reviewing. ", []
        return move("request_competitor_terms", opening + "The written terms will let us compare the same cover, payment period, and out-of-pocket costs. "
                    "Can you share the quote or its co-pay and room-limit clauses?", question="other_quote", facts=facts,
                    wording="acknowledge the competing offer before requesting comparable written terms")

    @staticmethod
    def review_move(review):
        matching = [quote for quote in review["quotes"] if quote["status"] == "matches_stated_limits"
                    and quote.get("comparison_role") != "competitor"]
        if matching:
            facts = quote_options({"quotes": matching[:1]})
            return move("review_matching_quote", "There’s a written option within the limits you gave. "
                        "Let’s review its premium, deductible, and exclusions together before you decide.", facts=facts)
        pending = next((quote for quote in review["quotes"] if quote.get("coverage_basis") == "supplemental"
                        and quote["status"] == "needs_details" and quote["combined_cover_inr"] is None), None)
        if pending:
            return move("review_pending_quote", "The written top-up terms are available to review. We still need evidence showing "
                        "how the base cover works with them for this household. Can you share the base policy’s benefit schedule?",
                        question="existing_policy_evidence", facts=quote_options({"quotes": [pending]}))
        return move("review_pending_quote", "We can check for a written option that meets your limits. "
                    "Once the price, cover, and conditions are clear, you can decide whether to continue.")
