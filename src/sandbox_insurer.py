"""Local family-health insurer simulation. Quotes and applications stay in the session."""
from datetime import datetime, timedelta, timezone
import re
from uuid import uuid4

from .advisor_case import INDIA_TIME, SANDBOX_QUOTE, SUPPLEMENTAL, quote_options, quote_reply

SALES_TASK = "sandbox_sales"
COVER_LEVELS = (500_000, 1_000_000, 1_500_000, 2_000_000)
PRICE_QUESTION = "price_barrier"
PRICE_ESTIMATE = "estimate_premium"
PLAN_TERMS = "explain_family_cover"
ESTIMATE_SOURCE = "sandbox_estimate"
FAMILY_TERMS = {
    "copay": {"value": 0, "clause": "Cost-sharing"},
    "room": {"value": "Single private room", "clause": "Room eligibility"},
    "waiting": {"value": "30 days for illness and 36 months for pre-existing conditions", "clause": "Waiting periods"},
    "exclusions": {"value": "Routine outpatient care and elective cosmetic procedures", "clause": "General exclusions"},
}
TERM_LABELS = {"waiting": "Waiting periods", "exclusions": "Exclusions",
               "deductible": "Annual deductible", "copay": "Co-pay", "room": "Room category"}

SALES_REPLIES = {
    PRICE_QUESTION: "Is it the premium amount, what the plan covers for that price, or a quote you found elsewhere?",
    "review_or_apply": "Would you like to review the written quote again or start a sandbox application?",
    "ready_for_confirmation": "You can choose a matching quote in Advisor, review its terms, and confirm to submit the sandbox application.",
    "quote_review_needed": "First, let's review a current sandbox quote that fits your coverage and spending limits.",
    "application_pending": "You can check your submitted sandbox application in Advisor.",
    "request_written_quote": "You can review the written sandbox quotes in Advisor before deciding whether to apply.",
    "application_waiting": "Let's wait on the application. What would you need confirmed before you decide?",
    "compare_external_quote": "If you have the other written quote, we can compare its premium, cover, and cost-sharing on the same basis. Any price change needs confirmation from that insurer.",
}

_APPLY = re.compile(
    r"(?:yes[, ]+|please )?(?:(?:i am|i'm|we are|we're) ready to (?:apply|buy)"
    r"|(?:i|we) (?:want|would like) to (?:apply|buy)|let'?s (?:apply|buy)"
    r"|(?:start|open) (?:my |our |the |an? )?(?:sandbox )?application)"
    r"(?: (?:for this quote|for this plan|for this policy|this policy|now))?(?:,? please)?[.!]*"
)
_REVIEW = re.compile(
    r"\b(?:just (?:want to )?(?:read|review|see) (?:the )?(?:written )?quotes?"
    r"|(?:don't|do not|not ready to|don't want to|do not want to) (?:apply|buy|start (?:an |the )?application)"
    r"|(?:show|send) (?:me )?(?:the )?written quotes? (?:first|for review))\b"
)


def normalized(text):
    return " ".join(text.lower().replace("’", "'").strip().split())


def application_intent(text):
    wording = normalized(text)
    if _APPLY.fullmatch(wording):
        return "apply"
    if _REVIEW.search(wording):
        return "review"
    if (re.search(r"\b(?:apply|application|buy)\b", wording)
            and re.search(r"\b(?:if|unless|as long as|when|once|before|until|later|maybe|wait|hold off)\b", wording)):
        return "hold"
    return None


def price_concerns(text, *, answering=False):
    """Extract each concern present in the buyer's words."""
    wording = normalized(text)
    patterns = {
        "competing_quote": r"\b(?:another|other|competing) (?:written )?(?:insurer|offer|quote)\b|cheaper (?:offer|quote)\b",
        "value": (r"\b(?:not (?:sure|clear) (?:what|which)|worth (?:it|the premium|the price)|what (?:do|would) (?:i|we) get"
                  r"|what(?:'s| is) (?:included|covered)|the value)\b"),
        "payment": (r"\b(?:can(?:not|'t) afford|(?:over|above) (?:our|my) budget|(?:monthly|annual) payment"
                    r"|the installment|affordability|price itself)\b"),
    }
    concerns = [focus for focus, pattern in patterns.items() if re.search(pattern, wording)]
    if answering and not concerns and re.fullmatch(r"(?:the )?(?:payment|price|premium|cost)[.!]*", wording):
        concerns.append("payment")
    return concerns


def requested_term(text, question):
    wording = normalized(text)
    if question in ("waiting_period", "exclusions"):
        return "waiting" if question == "waiting_period" else "exclusions"
    if "?" in wording or re.search(r"\b(?:explain|tell me|show me|what)\b", wording):
        for term, pattern in (("deductible", r"\bdeductibles?\b"), ("copay", r"\bco[ -]?pay\b"),
                              ("room", r"\broom (?:type|category|rent)\b")):
            if re.search(pattern, wording):
                return term
    return None


def premium_requested(text):
    wording = normalized(text)
    is_question = "?" in wording or re.search(r"\b(?:what|which|how much|show|tell me|compare|list)\b", wording)
    return bool(is_question and re.search(
        r"\b(?:premiums?|(?:monthly|annual|yearly) (?:payment|price|cost)|how much\b.{0,55}\b(?:cost|pay|charge))\b", wording))


def sales_reply(decision, facts):
    if decision["step"] == PLAN_TERMS:
        facts = facts[0]
        return (f"The sandbox family plan has {facts['display_sum_insured']} of shared hospital cover "
                f"and includes a {facts['terms']['room']['value'].lower()}. The waiting periods are "
                f"{facts['terms']['waiting']['value']}. It excludes {facts['terms']['exclusions']['value'].lower()}.")
    if decision["step"] == PRICE_ESTIMATE:
        if decision.get("asking_only"):
            return decision["follow_up"]
        if decision.get("above_limit"):
            return "The sandbox family plan offers up to ₹20 lakh of shared hospital cover. What coverage amount would you like to compare?"
        cover = facts[0]["display_sum_insured"]
        if decision["example"]:
            opening = f"For example, for two adults and one child with the oldest adult aged 35, the sandbox estimates for {cover} of shared hospital cover are "
        else:
            opening = f"For your household, the sandbox estimates for {cover} of shared hospital cover are "
        prices = " or ".join(
            f"₹{fact['monthly_inr']:,} a month (₹{fact['annual_inr']:,} a year) with a ₹{fact['deductible_inr']:,} annual deductible"
            for fact in facts
        )
        return f"{opening}{prices}. {decision['follow_up']}".strip()
    if decision["step"] == "compare_external_terms":
        text = quote_reply(facts, next_step=False)
        notes = []
        for quote in facts:
            term = quote.get("deductible_evidence")
            if term:
                notes.append(f"{quote['coverage']} lists an annual deductible of INR {term['value']:,} "
                             f"in {term['document']} ({term['clause']}).")
            else:
                notes.append(f"We still need the annual deductible for {quote['coverage']}.")
        if notes:
            text += " " + " ".join(notes)
        return text
    if decision["step"] != "review_term":
        return SALES_REPLIES[decision["step"]]
    term = decision["term"]
    statements = []
    for quote in facts:
        item = quote["terms"][term]
        value = item["value"]
        if term == "deductible":
            value = f"INR {value:,}"
        elif term == "copay":
            value = f"{value}%"
        statements.append(f"{quote['plan']} lists {value} in the {item['clause']} clause.")
    return f"{TERM_LABELS[term]} from the sandbox quote. " + " ".join(statements)


def quote_input_error(buyer):
    if buyer.get("closed"):
        return "The buyer ended this conversation."
    if buyer.get("need") != "FAMILY_HEALTH":
        return "Confirm that the buyer wants family health insurance in Conversation."
    if not buyer.get("coverage_target"):
        return "Confirm the buyer’s coverage target in Conversation."
    if buyer["coverage_target"] > COVER_LEVELS[-1]:
        return "The sandbox product supports cover up to ₹20 lakh."
    budget = buyer.get("premium_budget") or {}
    if not (budget.get("value") and budget.get("period") in ("monthly", "annual")
            and budget.get("currency") in ("INR", "unspecified")):
        return "Confirm the buyer’s INR premium limit and whether it is monthly or annual."
    return household_input_error(buyer["household"])


def household_input_error(household):
    if any(household.get(field) is None for field in ("adults", "children", "eldest_age")):
        return "Confirm the number of adults and children and the eldest adult’s age in Conversation."
    if (household["adults"] not in (1, 2) or household["children"] not in (0, 1, 2)
            or not 18 <= household["eldest_age"] <= 64 or household.get("child_eligible") is False):
        return "This sandbox product supports one or two adults, up to two eligible children, and an eldest adult aged 18–64."
    return None


def _monthly_rate(household, cover, variant):
    age_band = (household["eldest_age"] - 18) // 10
    return (750 + 220 * (household["adults"] - 1) + 100 * household["children"]
            + 100 * age_band + 85 * (cover // 500_000) + (0 if variant == "higher" else 420))


DEDUCTIBLES = {"higher": 20_000, "lower": 5_000}
TOP_UP_LIMIT = TOP_UP_THRESHOLD = 500_000
TOP_UP_MONTHLY = 1_650


def premium_estimate(household, cover):
    """Price a comparison from the sandbox schedule without saving an application quote."""
    level = next((level for level in COVER_LEVELS if level >= (cover or COVER_LEVELS[0])), None)
    decision = {"step": PRICE_ESTIMATE, "facts": []}
    if level is None:
        decision["facts"] = [{"source": ESTIMATE_SOURCE, "cover_inr": COVER_LEVELS[-1],
                              "sum_insured": "20L", "display_sum_insured": "₹20 lakh",
                              "display_name": "Family hospital cover limit"}]
        decision["above_limit"] = True
        return decision
    adult_count, child_count, age = (household.get(key) for key in ("adults", "children", "eldest_age"))
    example = adult_count not in (1, 2) or child_count not in (0, 1, 2) or age is None or not 18 <= age <= 64 or household.get("child_eligible") is False
    rated = {"adults": 2, "children": 1, "eldest_age": 35} if example else household
    for variant, deductible in DEDUCTIBLES.items():
        monthly = _monthly_rate(rated, level, variant)
        decision["facts"].append({
            "source": ESTIMATE_SOURCE, "product_id": f"FAMILY-ESTIMATE-{variant.upper()}",
            "display_name": f"Family hospital cover with a {variant} deductible",
            "sum_insured": f"{level // 100_000}L", "display_sum_insured": f"₹{level // 100_000} lakh",
            "cover_inr": level, "monthly_inr": monthly, "annual_inr": monthly * 12,
            "deductible_inr": deductible, "example_eldest_age": 35 if example else None,
            "terms": {"deductible": {"value": deductible, "clause": "Annual deductible"}, **FAMILY_TERMS},
        })
    question = None
    if example:
        if adult_count is None or child_count is None:
            question = "household"
        elif age is None:
            question = "eldest_age"
    follow_ups = {
        "household": "How many adults and children would you like to cover?",
        "eldest_age": "How old is the oldest adult you’d like to cover?",
    }
    decision.update(example=example, question=question, follow_up=follow_ups.get(question, ""))
    return decision


def family_cover_terms(cover):
    return {"step": PLAN_TERMS, "facts": [{"source": ESTIMATE_SOURCE,
            "display_name": "Family hospital cover", "display_sum_insured": f"₹{cover // 100_000} lakh",
            "cover_inr": cover, "terms": FAMILY_TERMS}]}


def _make_quote(household, cover, variant, *, today):
    monthly = _monthly_rate(household, cover, variant)
    deductible = DEDUCTIBLES[variant]
    return {
        "insurer": "Sandbox Insurer", "plan": f"Family Floater · {variant.title()} deductible",
        "quote_id": "SBQ-" + uuid4().hex[:12].upper(),
        "document": "Sandbox Family Floater quote schedule",
        "expires_on": (today + timedelta(days=7)).isoformat(), "cover_inr": cover,
        "annual_inr": monthly * 12, "monthly_inr": monthly, "underwriting": "confirmed", "profile_checked": True,
        "terms": {
            "cover": {"value": cover, "clause": "Benefit schedule"},
            "deductible": {"value": deductible, "clause": "Annual deductible"},
            **FAMILY_TERMS,
        },
    }


def _make_top_up(household, today):
    quote = _make_quote(household, TOP_UP_LIMIT, "lower", today=today)
    quote.update(plan="Family Super Top-up", document="Fictional Family Super Top-up schedule",
                 monthly_inr=TOP_UP_MONTHLY, annual_inr=TOP_UP_MONTHLY * 12, coverage_basis=SUPPLEMENTAL)
    quote["terms"]["deductible"] = {"value": TOP_UP_THRESHOLD, "clause": "Annual aggregate deductible on eligible expenses"}
    return quote


class SandboxSales:
    """The sandbox application gate is independent of the language model and the policy."""
    def __init__(self, advisor):
        self.advisor = advisor
        self.quote_profile = None
        self.last_reviewed = ()
        self.apply_context = None
        self.approved_quotes = ()
        self.application = None

    def seed_practice(self, buyer, *, today=None):
        today = today or datetime.now(INDIA_TIME).date()
        primary = _make_quote(buyer["household"], 1_000_000, "lower", today=today)
        primary.update(plan="Practice Family Hospital Plan", monthly_inr=2400, annual_inr=28_800)
        self.advisor.add_sandbox_quote(primary, buyer)
        self.advisor.save_policy({"document": "Fictional existing family policy",
                                  "terms": {"cover": {"value": 500_000, "clause": "Family benefit schedule"}}}, buyer)

    def seed_practice_competitor(self, buyer, *, today=None):
        today = today or datetime.now(INDIA_TIME).date()
        competitor = _make_quote(buyer["household"], 1_000_000, "higher", today=today)
        competitor.update(insurer="Practice Competitor", plan="Fictional Family Cover", quote_id="PRACTICE-1800",
                          document="Fictional competitor schedule", monthly_inr=1800, annual_inr=21_600,
                          comparison_role="competitor")
        competitor["terms"]["copay"] = {"value": 20, "clause": "Co-pay on eligible claim amount"}
        self.advisor.save_quote(competitor, buyer)

    def top_up_option(self, buyer, *, written=False, today=None):
        """Return a preview, or a stable written quote for a completed intake."""
        today = today or datetime.now(INDIA_TIME).date()
        if written and not quote_input_error(buyer):
            existing = next((quote for quote in self.advisor.sandbox_quotes.values()
                             if quote.get("coverage_basis") == SUPPLEMENTAL and quote["household"] == buyer["household"]
                             and quote["expires_on"] >= today.isoformat()), None)
            if existing is None:
                existing = self.advisor.add_sandbox_quote(_make_top_up(buyer["household"], today), buyer)
            review = self.advisor.review(buyer, today=today)
            return quote_options({"quotes": [quote for quote in review["quotes"] if quote["quote_id"] == existing["quote_id"]]})[0]
        return {"source": ESTIMATE_SOURCE, "display_name": "Fictional Family Super Top-up", "coverage_basis": SUPPLEMENTAL,
                "sum_insured": f"{TOP_UP_LIMIT // 100_000}L", "display_sum_insured": "₹5 lakh supplemental cover",
                "cover_inr": TOP_UP_LIMIT, "monthly_inr": TOP_UP_MONTHLY, "annual_inr": TOP_UP_MONTHLY * 12,
                "deductible_inr": TOP_UP_THRESHOLD, "deductible_display": "₹5 lakh annual aggregate deductible"}

    def request_quotes(self, buyer, *, today=None):
        if error := quote_input_error(buyer):
            raise ValueError(error)
        cover = next(level for level in COVER_LEVELS if level >= buyer["coverage_target"])
        household = buyer["household"]
        profile = (dict(household), cover)
        today = today or datetime.now(INDIA_TIME).date()
        current = self.advisor.sandbox_quotes.values()
        if self.quote_profile != profile or not current or any(q["expires_on"] < today.isoformat() for q in current):
            quotes = [_make_quote(household, cover, variant, today=today) for variant in ("higher", "lower")]
            self.advisor.replace_sandbox_quotes(quotes, buyer)
            self.quote_profile = profile
            self.last_reviewed = ()
            self.hold()

    @staticmethod
    def matching_quotes(review):
        return [quote for quote in review["quotes"]
                if quote["source"] == SANDBOX_QUOTE and quote["status"] == "matches_stated_limits"]

    def record_review(self, facts):
        seen = tuple(fact["quote_id"] for fact in facts if fact["source"] == SANDBOX_QUOTE)
        if seen:
            self.last_reviewed = seen

    def reviewed_matching(self, review):
        return [quote for quote in self.matching_quotes(review) if quote["quote_id"] in self.last_reviewed]

    def _buyer_context(self, buyer):
        budget = buyer.get("premium_budget") or {}
        policy = self.advisor.current_policy or {}
        basis = policy.get("top_up_basis") or {}
        return (buyer.get("need"), buyer.get("coverage_target"), budget.get("value"),
                budget.get("period"), budget.get("currency"), dict(buyer["household"]),
                buyer.get("deductible_limit"), buyer.get("deductible_preference"), buyer.get("current_cover"),
                buyer.get("employer_continuation"), buyer.get("cover_source"), policy.get("document"),
                policy.get("terms", {}).get("cover"), dict(basis))

    def record_ready(self, review):
        self.approved_quotes = tuple(quote["quote_id"] for quote in self.reviewed_matching(review))
        self.apply_context = self._buyer_context(review["buyer"]) if self.approved_quotes else None

    def hold(self):
        self.apply_context = None
        self.approved_quotes = ()

    def revoke_if_changed(self, buyer):
        if self.apply_context is not None and self.apply_context != self._buyer_context(buyer):
            self.hold()

    def ready_options(self, review):
        buyer = review["buyer"]
        if self.application or quote_input_error(buyer) or self.apply_context != self._buyer_context(buyer):
            return []
        return [quote for quote in self.reviewed_matching(review) if quote["quote_id"] in self.approved_quotes]

    def snapshot(self, review):
        return {"mode": "sandbox", "quote_input_error": quote_input_error(review["buyer"]),
                "matching_quote_count": len(self.matching_quotes(review)),
                "application_choices": self.ready_options(review), "application": self.application}

    def submit(self, buyer, quote_id, consent):
        if buyer["closed"]:
            raise ValueError("The buyer ended this conversation.")
        if consent is not True:
            raise ValueError("Confirm the buyer’s permission for this specific application.")
        if not isinstance(quote_id, str) or not quote_id:
            raise ValueError("Choose a sandbox quote before submitting.")
        if self.application:
            if quote_id == self.application["quote_id"]:
                return self.application
            raise ValueError("This session already has a sandbox application.")
        review = self.advisor.review(buyer)
        quote = next((item for item in self.ready_options(review) if item["quote_id"] == quote_id), None)
        if not quote:
            raise ValueError("Review a current matching sandbox quote and confirm that you’re ready to apply in Conversation.")
        self.application = {
            "mode": "sandbox", "application_id": "SBA-" + uuid4().hex[:12].upper(),
            "quote_id": quote_id, "plan": quote["plan"], "status": "submitted",
            "quote": {key: quote[key] for key in ("cover_inr", "annual_inr", "monthly_inr", "document", "expires_on")}
                     | {key: quote[key] for key in ("coverage_basis", "combined_cover_inr") if key in quote}
                     | {"terms": {field: dict(term) for field, term in quote["terms"].items()}},
            "submitted_at": datetime.now(timezone.utc).isoformat(),
            "policy_reference": None,
        }
        self.hold()
        return self.application

    def simulate_review(self, application_id):
        if not self.application or self.application["application_id"] != application_id:
            raise ValueError("Choose the sandbox application submitted in this session.")
        if self.application["status"] == "submitted":
            self.application = {**self.application, "status": "simulated_issued",
                                "policy_reference": "SBP-" + uuid4().hex[:12].upper()}
        return self.application
