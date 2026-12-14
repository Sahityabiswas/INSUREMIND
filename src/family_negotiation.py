"""Buyer-scoped facts and evidence-first moves for family-health conversations."""
import re

from .advisor_case import SANDBOX_QUOTE, quote_options
from .entities import AMOUNT, amount_currency, numeric_value, payment_period
from .spoken_numbers import normalize_english_numbers

PRACTICE_CASE = "family_negotiation"
COMPETITOR = re.compile(
    r"\b(?:another|other|different|competing|rival) (?:insurance )?(?:company|insurer|provider)\b"
    r"|\b(?:the other|competing|rival) (?:offer|quote|policy|plan)\b"
    r"|\b(?:competitor(?:['’]s)?|their (?:offer|quote|policy|plan|premium)|they (?:offered|quoted))\b", re.I
)
OUR_OPTION = re.compile(r"\b(?:your|our) (?:insurance )?(?:(?:monthly|annual) )?(?:company|policy|plan|option|quote|offer|premium|price)\b", re.I)
OFFER = re.compile(r"\b(?:offer(?:ed|s|ing)?|quot(?:e|ed|es|ing)|premium|match|beat|cheaper|price|costs?|deductible|co[ -]?pay(?:ment)?|coverage|waiting period|room[ -]?rent)\b", re.I)
COUNTEROFFER = re.compile(
    r"\b(?:counter[ -]?offer|match(?:ing)? (?:this|that|the|it|(?:rs\.?|inr|₹)?\s*\d)|better (?:deal|value)|best (?:available )?option"
    r"|(?:negotiate|reduce|lower) (?:the |your )?(?:price|premium)|(?:flexibility|discount) (?:in|on) (?:the |your )?premium"
    r"|comparable benefits|(?:why|what).{0,55}(?:pay.{0,20}extra|justify|reason to choose|additional benefits))\b", re.I
)
PRICE_PERIOD = r"(?:per\s+(?:month|year)|a\s+(?:month|year)|monthly|annually|yearly)"
REPORTED_TERMS = {
    "copay": re.compile(r"\b(?:no|zero|0\s*%?)\s+(?:co[ -]?pay(?:ment)?)\b|\bco[ -]?pay(?:ment)?\s*(?:is|of|:)?\s*(?:zero|0\s*%)\b", re.I),
    "room": re.compile(r"\b(?:no (?:room[ -]?rent (?:limits?|restrictions?)|restrictions? on room(?: rent)?)|unrestricted room(?: selection)?|any room)\b", re.I),
    "waiting": re.compile(r"\b(\d{1,3})[ -]+months? (?:waiting period )?(?:for |on )?pre[ -]?existing\b|\bpre[ -]?existing[^.;]{0,28}?\b(\d{1,3})[ -]+months?\b", re.I),
}
AFFIRM = re.compile(r"^\s*(?:yes|yeah|yep|sure|okay|ok|go ahead|right|exactly|definitely|that sounds reasonable|sounds reasonable)\b", re.I)
NEGATE = re.compile(r"^\s*(?:no|nope|probably not)\b", re.I)
CLAUSES = re.compile(r"(?<=[.!?])\s+|,?\s+\b(?:but|while|whereas|instead|however|and\s+(?=(?:i|we)\s))\s*", re.I)
EXISTING = re.compile(r"\b(?:(?:i|we)\s+(?:(?:already|currently)\s+)?(?:have|hold)|existing|currently covered|current (?:cover|policy)|employer (?:cover|insurance))\b", re.I)
DESIRED = re.compile(r"\b(?:want|need|looking for|target is|upgrading to|increase (?:it )?to|raise (?:it )?to|change (?:it |the cover )?to|make that|from.+\bto)\b", re.I)
HYPOTHETICAL = re.compile(r"\b(?:what if|how about|suppose|hypothetically|considering)\b", re.I)
EMPLOYER = re.compile(r"\b(?:(?:employer[- ](?:provided\s+)?|employee[- ]provided\s+)(?:health\s+)?(?:cover(?:age)?|insurance|policy)|(?:insurance|cover(?:age)?) (?:from|through) (?:my |our )?(?:job|employer|company|work)|work insurance)\b", re.I)
EXISTING_SUITS = re.compile(r"\b(?:(?:it|that|(?:my|our|the) (?:current |existing )?(?:cover|insurance|plan)) (?:is|works) (?:good enough|enough|well)\b|(?:happy|satisfied) with (?:my|our|the) (?:current |existing |employer )?(?:cover|insurance|plan))", re.I)
CLAIM_COST_CONCERN = re.compile(r"\b(?:unexpected (?:expenses|costs|bills)|out[ -]of[ -]pocket (?:costs?|expenses?))\b", re.I)
BUDGET_CUE = re.compile(r"\b(?:my|our) (?:monthly |annual )?(?:budget|spending limit)\b", re.I)
BUDGET_CONFIRMATION = re.compile(r"\b(?:is (?:fine|okay|manageable)(?: for (?:me|us))?|works for (?:me|us))\b", re.I)
ALTERNATIVE = re.compile(r"\b(?:super[ -]?top[ -]?up|other options|cheaper alternative|affordable alternative|can(?:not|'t) afford|cannot stretch)\b", re.I)
VALUE = re.compile(r"\b(?:value for (?:my )?money|value for the price|worth (?:it|the premium|the price)|why (?:should|would) (?:i|we) (?:choose|buy|pick)|what (?:do|would) (?:i|we) get)\b", re.I)
CLAIM = re.compile(r"\b(?:claims?\b.{0,65}\b(?:reject\w*|denied|paid|process|eligib\w*)|(?:reject\w*|deny|file|make)\b.{0,35}\bclaims?|claim process|claim procedure)\b", re.I)
TRUST = re.compile(r"\b(?:do not trust|don't trust|distrust|scam|hidden terms|can i trust|can we trust)\b", re.I)
DISCOUNT = re.compile(r"\b(?:discounts?|promo code|promotions?)\b", re.I)
CONDITIONAL = re.compile(r"\b(?:interested|ready|proceed|apply|buy)\b.{0,45}\b(?:if|provided|only when|subject to)\b|\b(?:if|provided|only when)\b.{0,80}\b(?:interested|ready|proceed|apply|buy)\b", re.I)
PRICE_RESISTANCE = re.compile(r"\b(?:too (?:high|expensive|pricey)|(?:premium|price|cost|payment)\b.{0,18}\bhigh|\d[\d,]*(?:\.\d+)? (?:is|seems) (?:(?:a )?(?:little|bit|slightly) )?(?:high(?:er)?|expensive|pricey)|over (?:my|our|the) budget|can(?:not|'t) afford)\b", re.I)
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


def _offer_amounts(clause):
    """Classify each amount using its own label and payment period."""
    for match, value, currency in _number(clause):
        before = re.sub(r"(?:[₹$€£]|\b(?:INR|Rs)\.?)\s*$", "", clause[:match.start()], flags=re.I).rstrip()
        after = clause[match.end():].lstrip()
        if re.search(r"\b(?:not|rather than)\s*$", before, re.I) or after.startswith("%"):
            continue
        if (re.match(r"(?:(?:is|of)\s+)?(?:the\s+)?(?:annual\s+)?deductible\b", after, re.I)
                or re.search(r"\bdeductible\s*(?:(?:is|of|at)\s*)?[:=]?\s*$", before, re.I)):
            yield "deductible", value, currency, "unknown"
        elif (re.match(r"(?:(?:of|is)\s+)?(?:the\s+)?(?:family\s+)?(?:cover(?:age)?|sum insured)\b", after, re.I)
              or re.search(r"\b(?:cover(?:age)?|sum insured)\s+(?:is|of)\s*$", before, re.I)):
            yield "cover", value, currency, "unknown"
        elif period := re.match(PRICE_PERIOD + r"\b", after, re.I):
            yield "premium", value, currency, payment_period(period[0])
        elif label := re.search(r"\b(?:(monthly|annual|yearly)\s+)?(?:premium|price|costs?|quoted|offered|for)\s*(?:is|of|at|:)?\s*$", before, re.I):
            yield "premium", value, currency, payment_period(label[1] or "")
        elif re.search(r"\boffer(?:s|ed|ing)?\b.*\b(?:cover(?:age)?|sum insured|policy|plan)\s+(?:on|at)\s*$", before, re.I):
            yield "premium", value, currency, "unknown"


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
        self.competitor_terms = {}
        self.competitor_terms_requested = None
        self.counteroffer_context = None
        self.counteroffer_followups = set()
        self.rating_questions = set()
        self.comparison_summary = None
        self.flexibility = None
        self.review_interest = False
        self.concerns = {}
        self.answer = None

    def snapshot(self, pending):
        return {"current_cover": self.current_cover, "protection_goal": self.goal,
                "cover_source": self.cover_source, "employer_continuation": self.continuation,
                "competitor_offer": self.competitor, "competitor_terms": dict(self.competitor_terms),
                "budget_flexibility": self.flexibility,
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
        elif pending == "employer_continuation" and EXISTING_SUITS.search(text):
            self.continuation = "unconfirmed"
        if pending == "budget_flexibility" and (self.answer or re.search(r"\b(?:maybe|if the benefits|value for)\b", text, re.I)):
            self.flexibility = "firm" if self.answer == "no" else "consider_with_evidence"
        if pending in ("alternative_review", "quote_review") and self.answer:
            self.review_interest = self.answer == "yes"
        if EMPLOYER.search(text):
            self.cover_source = "employer"
            if self.continuation is None:
                self.concerns["employer_continuation"] = None
        if re.search(r"\b(?:unexpected hospital expenses|hospital bills|large medical bills)\b", text, re.I):
            self.goal = "unexpected_hospital_expenses"
        target, existing_values = None, set()
        normalized = normalize_english_numbers(text)
        self.observe_competitor(normalized, pending, last_period)
        for clause in CLAUSES.split(normalized):
            if competing_offer(clause):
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

    def observe_competitor(self, text, pending, last_period):
        if pending == "competitor_deductible" and not (COMPETITOR.search(text) or OUR_OPTION.search(text) or "?" in text):
            amount = list(_number(text))
            if len(amount) == 1 and amount[0][2] != "other" and payment_period(text) != "monthly":
                self.competitor_terms["deductible"] = amount[0][1]
        if not (COMPETITOR.search(text) or self.competitor and pending in ("other_quote", "compare_terms", "competitor_deductible")):
            return
        owner = "competitor" if pending in ("other_quote", "compare_terms", "competitor_deductible") else None
        for clause in CLAUSES.split(text):
            markers = sorted([(m.start(), "competitor") for m in COMPETITOR.finditer(clause)]
                             + [(m.start(), "own") for m in OUR_OPTION.finditer(clause)])
            if markers and re.search(r"\b(?:different|new|second|another) (?:insurance )?(?:insurer|company|offer|quote)\b", clause, re.I):
                # A new price can replace an offer, while reworded mentions keep its stated terms.
                replace_offer = True
            else:
                replace_offer = False
            starts = [(0, owner), *markers]
            for index, (start, side) in enumerate(starts):
                end = starts[index + 1][0] if index + 1 < len(starts) else len(clause)
                fragment = clause[start:end]
                if side != "competitor" or not fragment.strip():
                    continue
                self.concerns["competing_quote"] = None
                amounts = list(_offer_amounts(fragment))
                premium = next((item for item in amounts if item[0] == "premium"), None)
                if premium:
                    _, value, currency, period = premium
                    if replace_offer and self.competitor and self.competitor["value"] != value:
                        self.competitor_terms.clear()
                    previous = self.competitor or {}
                    if period == "unknown":
                        period = previous.get("period", last_period)
                    self.competitor = {"value": value, "currency": currency, "period": period, "source": "buyer_reported"}
                for kind, value, currency, _ in amounts:
                    if kind != "premium" and currency != "other":
                        self.competitor_terms[kind] = value
                for kind, pattern in REPORTED_TERMS.items():
                    if match := pattern.search(fragment):
                        self.competitor_terms[kind] = 0 if kind == "copay" else "unrestricted" if kind == "room" else int(match[1] or match[2])
                if match := re.search(r"\b(\d{1,3}(?:\.\d+)?)\s*%\s*co[ -]?pay(?:ment)?\b", fragment, re.I):
                    value = float(match[1])
                    if value <= 100:
                        self.competitor_terms["copay"] = value
            if markers:
                owner = markers[-1][1]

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
        if self.cover_source == "employer" and EXISTING_SUITS.search(text):
            return move("respect_existing_cover", "If your work policy already covers your family’s needs, keeping it makes sense. "
                        "A separate policy is worth a look if that protection could end when you leave the job. "
                        "Would you like to check independent cover within your budget?", question="independent_review")
        if EMPLOYER.search(text):
            return move("retain_employer_cover", "Your employer policy is our starting point. The reason to compare a separate policy "
                        "would be a documented gap in its benefits or cover that could end when you leave the job.")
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
        current = (offer, dict(self.competitor_terms))
        if self.competitor_terms_requested == current:
            return move("hold_competitor_comparison", "We can use the price you shared. The available terms don’t show which offer provides better value yet.", facts=facts)
        self.competitor_terms_requested = current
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

    def review_estimate(self, buyer, estimate, *, claim_cost=False, initial_followup=False, purpose=None):
        """Keep the buyer's limits in view while pricing or comparing a family option."""
        cap = buyer.get("premium_budget") or {}
        period = cap.get("period")
        limit = cap.get("value") if cap.get("currency") in ("INR", "unspecified") else None
        facts = []
        if not limit:
            return move("confirm_affordable_budget", "Let’s keep the cover you asked for and check what fits. "
                        "What’s the most you can spend each month?", question="budget")
        if period not in ("monthly", "annual"):
            return move("confirm_budget_period", "I have your spending limit. Is that monthly or annual?", question="payment_period")
        label = _period_label(period)
        facts.append(_buyer_fact("Buyer’s spending limit", "buyer_reported", premium_limit=limit, payment_period=period))
        price_key = "monthly_inr" if period == "monthly" else "annual_inr"
        offer = self.competitor or {}
        rival = offer.get("value") if offer.get("period") == period and offer.get("currency") != "other" else None
        if rival is not None:
            facts.append(_buyer_fact("Buyer-reported competing offer", "buyer_reported_offer", reported_premium=rival, payment_period=period))
        if not estimate or estimate.get("above_limit"):
            return None
        question = estimate["question"]
        if question:
            context = (rival, limit, period, buyer["coverage_target"])
            if self.comparison_summary != context:
                self.comparison_summary = context
                summary = f"Your limit is {_money(limit)} {label}. "
                if rival is not None:
                    fit = "fits that limit" if rival <= limit else "is above that limit"
                    summary += f"The {_money(rival)} {label} you mentioned {fit} if it’s for the same family and cover. "
                example = estimate["facts"][0]
                facts.append(example)
                if initial_followup and example[price_key] > limit:
                    difference = round(example[price_key] - limit, 2)
                    facts.append(_buyer_fact("Illustrative amount above budget", "budget_comparison", premium_difference=difference))
                    summary += f"Our earlier example was {_money(difference)} {label} above your limit. "
                else:
                    summary += "I need your household details to price our plan for you. "
            elif claim_cost:
                summary = "The deductible is the amount you may have to cover before the plan pays eligible costs. "
            else:
                summary = "I can keep the comparison open using the cover and limit you gave. "
            if purpose == "value":
                example = estimate["facts"][0]
                if example not in facts:
                    facts.append(example)
                if self.cover_source == "employer":
                    summary = "Keep your work cover if it already fits. An independent policy could protect you if work cover ends when you leave. "
                else:
                    summary = (f"Our sandbox schedule has {example['terms']['copay']['value']:g}% co-pay. The lower-premium tier has a "
                               f"{_money(example['deductible_inr'])} annual deductible. If the other offer has lower costs at claim time, "
                               "its lower premium may be the better value. ")
            elif purpose == "limit":
                summary = f"I’ll use {_money(limit)} {label} as your ceiling and keep the cover target you gave. "
                if rival is not None and rival <= limit:
                    summary += "The rival price you reported fits that ceiling. The written claim terms will tell us whether it’s comparable. "
            elif purpose == "period":
                summary = f"Got it. {_money(limit)} is your {period} limit. "
            elif purpose == "price" and question in self.rating_questions:
                summary = "Let’s set the higher example aside. A lower premium is useful only if the policy still covers the protection you asked for. "
            elif purpose == "independent":
                summary = "We can check independent cover as a backup to what you get through work. "
            if claim_cost and "competitor_deductible" in self.rating_questions and "deductible" not in self.competitor_terms:
                summary = "The competing offer’s written deductible and co-pay are still open. Both matter for what you could pay yourself on a claim. "
            if claim_cost and rival is not None and "deductible" not in self.competitor_terms and "competitor_deductible" not in self.rating_questions:
                self.rating_questions.add("competitor_deductible")
                return move("compare_claim_cost", summary + "What annual deductible does the competing offer list?",
                            question="competitor_deductible", facts=facts)
            if question not in self.rating_questions:
                self.rating_questions.add(question)
                followup = ("How many adults and children should I price the plan for?" if question == "household"
                            else "How old is the oldest adult who needs cover?")
                return move("check_household_price", summary + followup, question=question, facts=facts)
            return move("hold_household_comparison", summary.rstrip(), facts=facts)
        if estimate["example"]:
            return move("explain_household_eligibility", "The household details you gave are outside this sandbox plan’s eligibility. "
                        "We can still use the written terms of the other offer to check who it would cover.", facts=facts)
        deductible_limit = buyer.get("deductible_limit") or {}
        deductible_cap = deductible_limit.get("value", float("inf"))
        eligible = [fact for fact in estimate["facts"] if fact["deductible_inr"] <= deductible_cap]
        if not eligible:
            return move("respect_deductible_limit", "The available sandbox options exceed the deductible limit you gave. "
                        "I’ll keep that requirement in place when comparing the offers.", facts=facts)
        option = min(eligible, key=lambda fact: fact[price_key])
        amount = option[price_key]
        facts.append(option)
        comparison = (f"For your family, our lowest eligible sandbox estimate lists {_money(amount)} {label} "
                      f"for {format_cover(option['cover_inr'])} cover, with a {_money(option['deductible_inr'])} annual deductible. ")
        if amount > limit:
            verdict = "That’s above your limit, so there’s no suitable match in this schedule for the cover you requested."
            if rival is not None and rival <= limit:
                verdict += " If the other insurer confirms comparable cover and claim costs in writing, I’d review that offer first."
            return move("explain_budget_fit", comparison + verdict, facts=facts)
        if rival is not None and rival < amount:
            return move("compare_budget_fit", comparison + "It fits your limit. The reported competing price is lower. "
                        "Our option is worth comparing if its written terms reduce the costs you would face on a claim.", facts=facts)
        return move("recommend_affordable_review", comparison + "That fits the cover and spending limit you gave. "
                    "Would you like me to prepare the written sandbox quote for you to review?",
                    question="prepare_family_quote", facts=facts)

    def counteroffer(self, text, review, estimates, pending):
        """Respond to a price challenge with the best comparable offer and its material trade-offs."""
        offer = self.competitor
        comparing = (competing_offer(text) or pending == "other_quote" and bool(OFFER.search(text))
                     or pending == "competitor_deductible" and "deductible" in self.competitor_terms)
        requested = bool(COUNTEROFFER.search(text) or DISCOUNT.search(text) or self.competitor_terms and VALUE.search(text))
        if not offer or not (comparing and self.competitor_terms or requested):
            return None
        price_key = {"monthly": "monthly_inr", "annual": "annual_inr"}.get(offer["period"])
        if not price_key or offer["currency"] == "other":
            return None
        buyer = review["buyer"]
        target = buyer.get("coverage_target") or self.competitor_terms.get("cover")
        cap = buyer.get("premium_budget") or {}
        limit_key = {"monthly": "monthly_inr", "annual": "annual_inr"}.get(cap.get("period"))
        deductible_limit = buyer.get("deductible_limit") or {}
        quotes = [q for q in review["quotes"] if q.get("comparison_role") != "competitor"
                  and q.get("coverage_basis") != "supplemental"
                  and q["status"] in ("matches_stated_limits", "outside_buyer_limits", "needs_details")
                  and q["underwriting"] == "confirmed" and not q.get("conditions")]
        if any(q.get("comparison_role") == "competitor" for q in review["quotes"] if q["status"] not in (
                "expired", "different_cover_need", "household_needs_check") and q.get(price_key) == offer["value"]):
            return None  # The written comparison takes precedence over buyer-reported terms.
        options = [quote_options({"quotes": [quote]})[0] for quote in quotes] or estimates
        limit_value = deductible_limit.get("value") if deductible_limit.get("currency") in ("INR", "unspecified") else None
        options = [q for q in options if target and q["cover_inr"] >= target and q.get(price_key) is not None
                   and (limit_value is None or q.get("terms", {}).get("deductible", {}).get("value", float("inf")) <= limit_value)]
        if not options:
            return None
        options.sort(key=lambda quote: quote[price_key])
        lowest = options[0]
        at_same_cover = self.competitor_terms.get("cover") == lowest["cover_inr"]
        reported_deductible = self.competitor_terms.get("deductible")
        comparable = next((quote for quote in options if quote.get("terms", {}).get("deductible", {}).get("value")
                           == reported_deductible), None) if reported_deductible is not None and at_same_cover else None
        comparison = comparable or lowest
        own_deductible = comparison.get("terms", {}).get("deductible", {}).get("value")
        own_copay = comparison.get("terms", {}).get("copay", {}).get("value")
        our_payment, their_payment = comparison[price_key], offer["value"]
        difference = round(abs(our_payment - their_payment), 2)
        fits_limit = (not cap.get("value") or cap.get("currency") not in ("INR", "unspecified")
                      or limit_key and comparison.get(limit_key) is not None and comparison[limit_key] <= cap["value"])
        reported_copay = self.competitor_terms.get("copay")
        advantage = (at_same_cover and ((reported_deductible is not None and own_deductible is not None
                     and own_deductible < reported_deductible)
                     or (comparable and own_copay is not None and reported_copay is not None and reported_copay > own_copay)))
        room = comparison.get("terms", {}).get("room", {}).get("value", "").lower()
        waiting = comparison.get("terms", {}).get("waiting", {}).get("value", "")
        waiting_months = REPORTED_TERMS["waiting"].search(waiting)
        other_wait = self.competitor_terms.get("waiting")
        room_disadvantage = self.competitor_terms.get("room") == "unrestricted" and room == "single private room"
        waiting_disadvantage = bool(other_wait and waiting_months and int(waiting_months[1] or waiting_months[2]) > other_wait)
        copay_disadvantage = reported_copay is not None and own_copay is not None and reported_copay < own_copay
        recommend = fits_limit and at_same_cover and not (room_disadvantage or waiting_disadvantage or copay_disadvantage) and (
            comparable and our_payment <= their_payment or advantage)
        facts = [comparison] if lowest is comparison else [comparison, lowest]
        facts.append(_buyer_fact("Buyer-reported competing offer", "buyer_reported_offer", reported_premium=their_payment,
                                 payment_period=offer["period"], **self.competitor_terms,
                                 **({"premium_difference": difference} if difference else {})))
        context = (offer, dict(self.competitor_terms), options, cap)
        can_match = lowest[price_key] <= their_payment
        if context == self.counteroffer_context:
            if recommend:
                return move("review_counteroffer", "The next step is to review the written terms for this option, including who it covers, "
                            "the out-of-pocket costs and the exclusions. You can decide once those details are clear.", facts=facts)
            if DISCOUNT.search(text):
                return move("confirm_counteroffer_discount", "There’s no documented discount on the options I checked. I’d keep the price comparison "
                            "based on the available rates and review the lower-priced offer’s written benefits before deciding.", facts=facts)
            if re.search(r"\bprefer to (?:purchase|buy) from\b", text, re.I):
                return move("respect_competitor_preference", "Given the terms you’ve described and the price you’re willing to pay, reviewing the other offer makes sense. "
                            "Confirm the deductible and exclusions on the written schedule before you decide.", facts=facts)
            if not requested:
                return move("retain_competitor_terms", "I’ve recorded those details for the price comparison. You can use the quote to confirm them "
                            "before you make a decision.", facts=facts)
            if "verdict" not in self.counteroffer_followups:
                self.counteroffer_followups.add("verdict")
                return move("respect_offer_limit", "I can’t match that price with comparable terms from the options we have. "
                            "If the other insurer confirms the benefits you listed in writing, that’s the offer I’d review first.", facts=facts)
            return move("close_price_comparison", "We’ve reached the price decision. I haven’t found a suitable counteroffer for your requirements. "
                        "Keep the quote and benefit schedule together so you can check what you’re agreeing to before you decide.", facts=facts)
        previous = self.counteroffer_context
        self.counteroffer_context = context
        self.counteroffer_followups.clear()
        if previous and previous[0] == offer and previous[2:] == context[2:] and comparable and our_payment > their_payment:
            previous_terms = previous[1]
            if waiting_disadvantage and previous_terms.get("waiting") != other_wait:
                return move("compare_reported_wait", "That waiting period strengthens the competing offer. Our schedule has a longer wait for "
                            "pre-existing conditions, so I can’t justify the extra premium on the terms you’ve shared.", facts=facts)
            if room_disadvantage and previous_terms.get("room") != "unrestricted":
                return move("compare_reported_room", "The room term also matters. Our schedule lists a single private room. If the other insurer "
                            "confirms unrestricted room choice in writing, our plan has no documented advantage on that point.", facts=facts)
        period = _period_label(offer["period"])
        source = "Our sandbox estimate" if comparison["source"] == "sandbox_estimate" else "The saved quote"
        cost = f"{source} shows {_money(our_payment)} {period}"
        if own_deductible is not None:
            cost += f" with a {_money(own_deductible)} annual deductible"
        cost += ". "
        if comparable and difference:
            cost += f"That’s {_money(difference)} {period} {'above' if our_payment > their_payment else 'below'} the price you reported at the same deductible. "
        if recommend:
            detail = "It matches the cover and deductible you reported within your limits. " if comparable else "It reduces what you pay before cover kicks in. "
            if comparable and advantage:
                detail = f"The saved terms list a {own_copay:g}% co-pay, which would reduce claim costs if the competitor’s co-pay is confirmed. "
            if comparison["source"] == "sandbox_estimate" and cap.get("value") and buyer.get("coverage_target"):
                return move("recommend_counteroffer", cost + detail + "Would you like me to prepare a quote so you can review the written terms?",
                            question="prepare_family_quote", facts=facts)
            return move("recommend_counteroffer", cost + detail + "I’d start by reviewing this option’s written terms with you.", facts=facts)
        if lowest is not comparison:
            deductible = lowest.get("terms", {}).get("deductible", {}).get("value")
            if deductible is not None:
                cost += f"The lowest-priced option on our schedule lists {_money(lowest[price_key])} {period} with a {_money(deductible)} annual deductible. "
        if not can_match or comparable and our_payment > their_payment:
            cost = "I checked the available prices and can’t match that offer on comparable terms. " + cost
        if room_disadvantage:
            cost += "Our schedule limits the room to a single private room. "
        if waiting_disadvantage:
            cost += "Our schedule also has a longer wait for pre-existing conditions than the period you reported. "
        if comparable and our_payment > their_payment and not advantage:
            cost += "Based on the terms you reported, I don’t see a documented reason for your family to pay the difference."
        elif reported_deductible is None and pending != "competitor_deductible":
            return move("explain_counteroffer", cost + "What annual deductible does the competing offer list?",
                        question="competitor_deductible", facts=facts)
        else:
            cost += "Any discount would need to appear on the quote for your family."
        return move("explain_counteroffer", cost, facts=facts)
