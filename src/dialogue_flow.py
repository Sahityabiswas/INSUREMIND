"""Explicit buyer requests around the learned conversational policy."""
import re

from .entities import AMOUNT, amount_currency, numeric_value, payment_period
from .nlp import live_cues
from .spoken_numbers import number_phrase_at

FIELDS = ("need", "age", "coverage", "existing", "budget")
QUESTIONS = {
    "need": "What type of insurance are you looking for?",
    "age": "What is your age?",
    "coverage": "What total insurance coverage amount would you like?",
    "existing": "Do you already have an insurance policy?",
    "budget": "Which synthetic premium band should I use: low, medium or high?",
}

QUESTION_GUIDANCE = {
    "compare_options": "Contrast the eligible cover amounts and premium bands in one short sentence. If only one matches, say so. Do not list other terms.",
    "waiting_period": "Explain that a waiting period is the time before a specified benefit starts. Use listed waiting periods only for eligible demo options.",
    "exclusions": "Explain that exclusions are situations the policy leaves out. Describe only listed exclusions for eligible demo options.",
    "coverage_details": "Answer the coverage question using the listed eligible facts. If a detail is missing, say it needs checking in the policy terms.",
    "existing_policy_terms": "Explain that the buyer's current policy terms determine the answer. Ask them to check the relevant written term without assuming what their policy covers.",
}

NEGOTIATION_TASKS = {
    "clarify_price_priority", "keep_cover", "compare_lower_cover", "budget_ceiling", "budget_target", "compare_external_offer",
}
PRICE_OBJECTION = re.compile(
    r"\b(?:too (?:expensive|pricey)|(?:costs?|that's|this is|it's) too much(?! cover(?:age)?)"
    r"|can't afford|cannot afford|over (?:my|our) budget|(?:price|premium) (?:is )?too high)\b"
)
PRICE_CONCESSION = re.compile(
    r"\b(?:lower (?:the )?premiums?|(?:something|anything) cheaper|cheaper (?:plans?|options?)"
    r"|better price|(?:any|a) discount)\b"
)
LOWER_COVER = r"(?:less|lower|smaller|reduced)\s+(?:cover(?:age)?|sum insured)"
TRADE_OFF_QUESTION = r"\b(?:give up|lose|sacrifice|change|difference|compare|side by side|what if|show me)\b"
TARGET_PREFIX = re.compile(
    r"(?:\b(?:(?:i|we) (?:was|were|am|are)|i'm|we're) thinking(?: of)?"
    r"|\b(?:i|we) (?:would like|would prefer) to (?:spend|pay)"
    r"|^\s*(?:(?:are you\s+)?was\s+)?thinking(?: of)?)\s+"
    r"(?:(?:about|around|roughly|approximately)\s+)?(?:\u20b9|rs\.?|inr|[$€£]|usd|eur|gbp)?\s*",
    re.I,
)
TARGET_PERIOD = re.compile(
    r"\s*(?:(?:inr|rupees?|usd|eur|gbp|dollars?|euros?|pounds?)\s*)?"
    r"(?P<period>\b(?:monthly|per month|a month|annually|annual|yearly|per year|a year)\b|/\s*(?:mo|month|yr|year)\b)"
    r"(?!\s+(?:ago|later|(?:is|was|would be) too)\b)",
    re.I,
)


def spending_target(text, *, include_span=False):
    """Recognize an informal recurring budget while preserving it as a preference."""
    text = text.replace("’", "'")
    prefix = TARGET_PREFIX.search(text)
    if not prefix or re.search(r"\b(?:if|suppose|imagine)\b[^.!?]*$", text[:prefix.start()], re.I):
        return None
    start = prefix.end()
    match = AMOUNT.match(text, start)
    if match:
        end = match.end()
    else:
        spoken = number_phrase_at(text, start)
        if not spoken:
            return None
        number, end = spoken
        match = AMOUNT.fullmatch(number)
    cadence = TARGET_PERIOD.match(text, end)
    if not match or not cadence or not 0 < (value := numeric_value(match)) <= 10 ** 12:
        return None
    result = {"value": value, "kind": "premium_target", "period": payment_period(cadence.group("period")),
              "currency": amount_currency(text, start, end), "text": text[start:end].strip()}
    if include_span:
        result.update(start=start, end=end)
    return result


def spending_ceiling(text, pending=None, previous_question=None, *, include_span=False):
    """Recognize a buyer's spending limit without interpreting a request for a quote as one."""
    text = text.replace("’", "'")
    period = payment_period(text)
    if pending and pending["period"] == "unknown" and re.fullmatch(
            r"\s*(?:it's |it is |make that )?(?:monthly|per month|a month|annual|annually|yearly|per year|a year)[.!]?\s*", text, re.I):
        return {**pending, "period": period}
    prefix = re.search(
        r"\b(?:(?:i|we) can (?:only )?(?:spend|pay|afford)|(?:i|we) (?:can't|cannot) "
        r"(?:spend|pay|afford) (?:more than|over)|(?:my|our) "
        r"(?:(?:firm|strict|hard) )?(?:(?:monthly|annual|yearly) )?(?:premium )?(?:budget|limit|ceiling|max(?:imum)?) (?:is|of)"
        r"|(?:stay|keep (?:it|the premium)) (?:under|below|within))\s+"
        r"(?:up to |at most |no more than |a maximum of |under |around )?(?:\u20b9|rs\.?|inr|[$€£]|usd|eur|gbp)?\s*",
        text, re.I,
    )
    match = AMOUNT.match(text, prefix.end()) if prefix else None
    if match and re.search(r"\b(?:if|suppose|imagine)\b[^.!?]*$", text[:prefix.start()], re.I):
        return None
    revision = r"(?:(?:actually[, ]+)?make that|actually)[, ]+"
    correction = pending and period != "unknown" and re.match(rf"\s*{revision}", text, re.I)
    if not match and (previous_question == "budget" or correction):
        first = re.match(rf"\s*(?:{revision}|up to |at most )?(?:\u20b9|rs\.?|inr|[$€£]|usd|eur|gbp)?\s*", text, re.I)
        answer = AMOUNT.match(text, first.end())
        if answer and (not text[answer.end():].strip(" .!") or period != "unknown") and "?" not in text:
            match = answer
    if not match or not 0 < (value := numeric_value(match)) <= 10 ** 12:
        return None
    local_period = payment_period(text[prefix.start() if prefix and prefix.end() == match.start() else match.start():])
    result = {"value": value, "kind": "premium_budget", "period": local_period,
              "currency": amount_currency(text, match.start(), match.end()), "text": match.group().strip()}
    if include_span:
        result.update(start=match.start(), end=match.end())
    return result


def asked_question(task, text, reference_question=None):
    """Record the type of question the buyer actually received."""
    if "?" not in text:
        return None
    if reference_question:
        return reference_question
    if task and task.startswith("discovery_"):
        return task.removeprefix("discovery_")
    known = {"clarify_need": "need", "clarify_amount": "amount_kind", "clarify_price_priority": "price_priority",
             "compare_external_offer": "other_quote", "guided_review": "review"}
    if task in known:
        return known[task]
    question = " ".join(text.lower().rsplit("?", 1)[0].split())
    for field, pattern in (
        ("payment_period", r"monthly or annual"),
        ("budget", r"budget|premium limit|can you spend"),
        ("age", r"your age|how old|age range"),
        ("existing", r"(?:already|current|existing).{0,25}(?:policy|cover)"),
        ("coverage", r"(?:how much|what amount of|total).{0,30}cover"),
    ):
        if re.search(pattern, question):
            return field
    return "other"


def negotiation_step(text, cues, question, priority, ceiling, *, awaiting_priority=False):
    """Choose one response to the buyer's current negotiation move."""
    text = text.lower().strip().replace("’", "'")
    outside_offer = re.search(
        r"\b(?:another|other|different|competing) (?:insurer|provider|company|quote|offer)\b"
        r"|\bcompetitor(?:'s)?\b|\btheir (?:quote|offer|premium)\b|\bthey (?:offered|quoted)\b", text
    )
    match_request = re.search(r"\b(?:match|beat) (?:that (?:quote|offer|price)|their (?:quote|offer|price))\b", text)
    if match_request or (outside_offer and re.search(r"\b(?:offer(?:ed|s)?|quot(?:e|ed|es)|match|beat|compare)\b", text)):
        return "compare_external_offer", None
    keep_cover = re.search(
        r"\b(?:keep|maintain) (?:(?:my|our|the|this) )?(?:same |current |existing )?"
        r"(?:(?:\u20b9|rs\.?\s*)?\d[\d,.]*\s*(?:lakhs?|crores?)\s+(?:of )?)?cover(?:age)?\b"
        r"|\bwithout (?:cutting|reducing|changing)(?: (?:my|our|the))? cover(?:age)?\b", text
    )
    if re.search(TRADE_OFF_QUESTION, text) and (
            re.search(LOWER_COVER, text) or re.search(r"\b(?:give up|lose|sacrifice)\b.{0,65}\bcover(?:age)?\b", text)):
        return "compare_lower_cover", "keep_cover" if keep_cover else None
    short_keep = awaiting_priority and re.fullmatch(
        r"(?:the )?(?:(?:same|current|existing|full) )?cover(?:age)?(?:,? please)?[.!]?", text
    )
    if keep_cover or short_keep:
        return "keep_cover", "keep_cover"
    short_spend = awaiting_priority and re.fullmatch(
        r"(?:lower (?:premium|cost|payment)s?|(?:spend|pay) less|(?:a )?cheaper (?:plan|option))"
        r"(?:,? please)?[.!]?", text
    )
    if short_spend or re.search(rf"\b(?:i|we) (?:can|would) (?:accept|consider|take) {LOWER_COVER}\b"
                 r"|\b(?:i'd|we'd|i would|we would) rather (?:spend|pay) less\b", text):
        return "compare_lower_cover", "explore_lower_cover"
    if ceiling and question is None:
        return "budget_ceiling", None
    concession = question in (None, "coverage_details") and PRICE_CONCESSION.search(text)
    if not cues["payment_question"] and (concession or (not question and PRICE_OBJECTION.search(text))):
        return {"keep_cover": "keep_cover", "explore_lower_cover": "compare_lower_cover"}.get(
            priority, "clarify_price_priority"
        ), None
    return None, None


def buyer_question(text):
    text = text.lower().replace("’", "'")
    if "?" not in text and not re.search(r"\b(?:can you|could you|would you|how (?:does|should|do|can)|what|explain|tell me|show me|compare)\b", text):
        return None
    if re.search(r"\b(?:compare|difference between|side by side)\b|\b(?:what if|how about)\b.{0,45}\bcover(?:age)?\b", text):
        return "compare_options"
    if re.search(r"\b(?:my|our) (?:(?:current|existing|health|life|family) )*(?:policy|plan|insurance)\b", text) and re.search(r"\b(?:waiting period|exclusions?|cover(?:age|s|ed)?)\b", text):
        return "existing_policy_terms"
    if re.search(r"\bwaiting periods?\b", text):
        return "waiting_period"
    if re.search(r"\b(?:exclusions?|excluded|left out|doesn't cover|does not cover)\b", text):
        return "exclusions"
    if re.search(r"\b(?:options?|benefits?|what (?:is|does it) cover(?:ed)?|what does (?:it|this plan) include)\b", text):
        return "coverage_details"
    return None


def amount_answer(text, kind):
    """Classify a prior bare amount only when the buyer answers the clarification."""
    text = text.lower().strip().replace("’", "'").rstrip(".!")
    prefix = r"(?:(?:it's|it is|that's|that is|i mean|i meant|for|as|my|the)\s+)*"
    if kind == "coverage":
        return bool(re.fullmatch(prefix + r"(?:desired |total )?(?:coverage|cover|sum insured)(?: amount)?", text))
    if kind == "premium_budget":
        return bool(re.fullmatch(prefix + r"(?:monthly |annual |yearly )?(?:premium|budget|premium budget)(?: per (?:month|year))?", text))
    return False


class DiscoveryFlow:
    def __init__(self):
        self.active = False
        self.pending = None
        self.coverage = None
        self.coverage_unspecified = False
        self.reviewed = None
        self.summary_requested = False

    def observe(self, text, cues, context):
        context = dict(context)
        t = text.lower().strip().rstrip(".!?")
        if cues["cooperative"]:
            self.active = True
        if not self.active:
            return context, False
        answered = False
        if self.pending == "age" and re.fullmatch(r"\d{1,3}(?: years? old)?", t):
            age = int(t.split()[0])
            if 18 <= age <= 100:
                context["age"], answered = age, True
        if self.pending == "coverage":
            amount = cues["amount"]
            if amount is None:
                match = re.fullmatch(r"(?:i (?:want|need)(?: about)?\s+)?(.+?)\s+(?:of )?(?:coverage|cover)", t)
                if match:
                    amount = live_cues(match.group(1))["amount"]
            if amount is not None and cues["amount_kind"] != "premium_budget" and not cues["payment_question"]:
                self.coverage, self.coverage_unspecified, answered = amount, False, True
            elif t in ("not sure", "i am not sure", "unsure", "i don't know", "i do not know", "don't know", "do not know", "skip"):
                self.coverage_unspecified, answered = True, True
        if self.pending == "existing":
            if re.fullmatch(r"(?:no(?: thanks)?|none|not yet|i (?:don't|do not) have (?:any |an? )?(?:insurance|policy|cover)(?: policy)?)", t):
                context["existing"], answered = "none", True
            elif re.fullmatch(r"(?:yes|yes i do|i have (?:an? )?(?:insurance|policy)(?: policy)?)", t):
                context["existing"], answered = "insured-unspecified", True
        if self.pending == "budget":
            match = re.fullmatch(r"(?:a )?(low|medium|mid|high)(?: budget| band| premium band)?", t)
            if match:
                context["budget"], answered = {"medium": "mid"}.get(match.group(1), match.group(1)), True
        if cues["ready_to_proceed"] or (self.pending == "review" and t in ("yes", "yes please", "sure", "please", "send the summary")):
            self.summary_requested = True
        return context, answered

    def missing(self, context):
        return [field for field in FIELDS if
                (field == "coverage" and self.coverage is None and not self.coverage_unspecified) or
                (field != "coverage" and context.get(field) in (None, "unknown"))]

    def signature(self, context):
        return tuple(context.get(field) if field != "coverage" else (self.coverage, self.coverage_unspecified)
                     for field in FIELDS)

    def task(self, context):
        missing = self.missing(context)
        if missing:
            return "discovery_" + missing[0]
        if self.summary_requested:
            return "handoff_summary"
        if self.reviewed != self.signature(context):
            return "guided_review"
        return None

    def replied(self, task, context):
        if task and task.startswith("discovery_"):
            self.pending = task.removeprefix("discovery_")
        elif task in ("guided_review", "handoff_summary"):
            self.reviewed = self.signature(context)
            self.pending = "review" if task == "guided_review" else None
            if task == "handoff_summary":
                self.summary_requested = False

    def snapshot(self, context, task=None):
        missing = self.missing(context)
        return {"active": self.active, "pending_field": task.removeprefix("discovery_") if task and task.startswith("discovery_") else self.pending,
                "completed_fields": [field for field in FIELDS if field not in missing],
                "missing_fields": missing, "coverage_target": self.coverage,
                "phase": "collecting_details" if missing else "summary_ready" if task == "handoff_summary" else "ready_for_review",
                "policy_issued": False}
