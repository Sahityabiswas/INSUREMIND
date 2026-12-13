"""Review written family-health quotes and prepare an advisor handoff."""
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
import re


WRITTEN_QUOTES = "written_quotes"
SANDBOX_QUOTE = "sandbox_quote"
SUPPLEMENTAL = "supplemental"
INDIA_TIME = timezone(timedelta(hours=5, minutes=30))
MAX_QUOTES = 8
TERMS = {
    "cover": ("Sum insured", "higher"),
    "deductible": ("Annual deductible", "lower"),
    "copay": ("Co-pay percentage", "lower"),
    "room": ("Room category", None),
    "waiting": ("Waiting periods", None),
    "exclusions": ("Exclusions", None),
    "claim_eligibility": ("Claim eligibility", None),
    "discount": ("Documented discount", None),
}
HOUSEHOLD_FIELDS = ("adults", "children", "eldest_age", "child_eligible", "rating_zone")


def required_text(data, key, label, limit=160):
    value = data.get(key)
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > limit:
        raise ValueError(f"Enter {label} using 1 to {limit} characters.")
    if any(ord(char) < 32 or ord(char) == 127 for char in value.strip()):
        raise ValueError(f"Enter {label} on one line.")
    return value.strip()


def amount(value, label, *, minimum=1, maximum=100_000_000):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)) or len(str(value)) > 20:
        raise ValueError(f"Enter a valid {label}.")
    try:
        number = Decimal(str(value))
        if (number.is_finite() and minimum <= number <= maximum
                and number == number.quantize(Decimal("0.01"))):
            return int(number) if number == number.to_integral() else float(number)
    except InvalidOperation:
        pass
    raise ValueError(f"Enter a valid {label} with at most two decimal places.")


def document_terms(data):
    if not isinstance(data, dict) or data.keys() - TERMS.keys():
        raise ValueError("Use the listed policy terms and provide a source clause for each.")
    terms = {}
    for key, item in data.items():
        label, _ = TERMS[key]
        if not isinstance(item, dict):
            raise ValueError(f"Enter a value and source clause for {label.lower()}.")
        clause = required_text(item, "clause", f"the source clause for {label.lower()}")
        if key in ("room", "waiting", "exclusions", "claim_eligibility", "discount"):
            value = required_text(item, "value", label.lower())
        else:
            minimum = int(key == "cover")
            maximum = 100 if key == "copay" else 100_000_000
            value = amount(item.get("value"), label.lower(), minimum=minimum, maximum=maximum)
        terms[key] = {"value": value, "clause": clause}
    return terms


def written_quote(data):
    quote = {
        "insurer": required_text(data, "insurer", "the insurer name", 90),
        "plan": required_text(data, "plan", "the plan name", 90),
        "quote_id": required_text(data, "quote_id", "the quote ID", 60),
        "document": required_text(data, "document", "the written quote reference"),
    }
    expires = required_text(data, "expires_on", "the quote expiry date", 10)
    try:
        if date.fromisoformat(expires).isoformat() != expires:
            raise ValueError
    except ValueError:
        raise ValueError("Enter the quote expiry date as YYYY-MM-DD.") from None
    status = data.get("underwriting")
    if status not in ("confirmed", "conditional", "pending"):
        raise ValueError("Select the underwriting status shown on the quote.")
    match = data.get("profile_checked")
    if type(match) is not bool:
        raise ValueError("Indicate whether the quote matches this household.")
    coverage = amount(data.get("cover_inr"), "one-year sum insured")
    annual = amount(data.get("annual_inr"), "total first-year premium")
    monthly = data.get("monthly_inr")
    terms = document_terms(data.get("terms", {}))
    if "cover" in terms and terms["cover"]["value"] != coverage:
        raise ValueError("The sum insured and its documented value must agree.")
    conditions = (required_text(data, "conditions", "the outstanding quote conditions", 320)
                  if data.get("conditions") or status == "conditional" else None)
    role = data.get("comparison_role")
    if role not in (None, "competitor"):
        raise ValueError("Select a standard or competing quote.")
    return {**quote, **({"comparison_role": role} if role else {}), "expires_on": expires, "cover_inr": coverage, "annual_inr": annual,
            "monthly_inr": amount(monthly, "maximum documented monthly payment") if monthly is not None else None,
            "underwriting": status, "profile_checked": match, "conditions": conditions, "terms": terms,
            "source": "entered_written_quote"}


def policy_evidence(data, buyer=None):
    document = required_text(data, "document", "the current policy document reference")
    terms = document_terms(data.get("terms", {}))
    if not terms:
        raise ValueError("Add at least one term from the current policy with its source clause.")
    policy = {"document": document, "terms": terms}
    basis = data.get("top_up_basis")
    if basis is not None:
        if not isinstance(basis, dict) or "cover" not in terms or type(basis.get("independent")) is not bool:
            raise ValueError("Document the current sum insured and whether the base cover is independent of employment.")
        verified_continuation = basis.get("continuation_verified", False)
        if type(verified_continuation) is not bool:
            raise ValueError("Indicate whether the source confirms continuing base cover.")
        policy["top_up_basis"] = {"clause": required_text(basis, "clause", "the compatible base-cover source clause"),
                                  "independent": basis["independent"], "continuation_verified": verified_continuation,
                                  "household": dict((buyer or {}).get("household", {}))}
    return policy


def coverage_differences(policy, quote):
    if not policy:
        return []
    differences = []
    for key, (label, preferred) in TERMS.items():
        current, proposed = policy["terms"].get(key), quote["terms"].get(key)
        if not current and not proposed:
            continue
        if not current or not proposed:
            status = "missing_policy_evidence"
        elif current["value"] == proposed["value"]:
            status = "same_documented_term"
        elif preferred is None:
            status = "different_term_review_needed"
        elif (proposed["value"] > current["value"]) == (preferred == "higher"):
            status = "improves_documented_term"
        else:
            status = "reduces_documented_term"
        differences.append({"label": label, "field": key, "status": status,
                            "current": current, "proposed": proposed})
    return differences


def supplemental_cover(quote, buyer, policy):
    """Count a linked base only when compatible terms cover this household."""
    policy = policy or {}
    basis = policy.get("top_up_basis") or {}
    base = policy.get("terms", {}).get("cover", {}).get("value")
    threshold = quote["terms"]["deductible"]["value"]
    if (base != threshold or basis.get("household") != buyer.get("household")
            or not basis.get("independent") and not basis.get("continuation_verified")):
        return None
    reported = buyer.get("current_cover")
    if reported is not None and reported != base:
        return None
    return base + quote["cover_inr"]


def assess_quote(quote, buyer, today, policy=None):
    budget = buyer.get("premium_budget") or {}
    period, ceiling = budget.get("period"), budget.get("value")
    premium = quote.get("monthly_inr") if period == "monthly" else quote["annual_inr"] if period == "annual" else None
    target = buyer.get("coverage_target")
    supplemental = quote.get("coverage_basis") == SUPPLEMENTAL
    total_cover = supplemental_cover(quote, buyer, policy) if supplemental else quote["cover_inr"]
    coverage_fit = None if target is None or total_cover is None else total_cover >= target
    budget_fit = (None if premium is None or ceiling is None or budget.get("currency") not in ("INR", "unspecified")
                  else premium <= ceiling)
    deductible_limit = buyer.get("deductible_limit")
    deductible = quote["terms"].get("deductible")
    deductible_fit = (deductible["value"] <= deductible_limit["value"]
                      if deductible is not None and deductible_limit
                      and deductible_limit["currency"] in ("INR", "unspecified") else None)
    if date.fromisoformat(quote["expires_on"]) < today:
        status = "expired"
    elif buyer.get("need") not in (None, "FAMILY_HEALTH"):
        status = "different_cover_need"
    elif not quote["profile_checked"] or quote["household"] != buyer.get("household", {}):
        status = "household_needs_check"
    elif False in (coverage_fit, budget_fit, deductible_fit):
        status = "outside_buyer_limits"
    elif coverage_fit is None or budget_fit is None or deductible_limit and deductible_fit is None:
        status = "needs_details"
    elif quote["underwriting"] != "confirmed":
        status = "underwriting_needs_review"
    else:
        status = "matches_stated_limits"
    return {**quote, **({"combined_cover_inr": total_cover} if supplemental else {}),
            "coverage_fit": coverage_fit, "budget_fit": budget_fit, "payment_period_checked": period,
            "deductible_fit": deductible_fit, "deductible_limit_checked": deductible_limit is not None,
            "status": status}


class AdvisorCase:
    def __init__(self):
        self.quotes = {}
        self.sandbox_quotes = {}
        self.current_policy = None

    @property
    def has_quotes(self):
        return bool(self.quotes or self.sandbox_quotes)

    def replace_sandbox_quotes(self, records, buyer):
        quotes = [self._sandbox_quote(data, buyer) for data in records]
        self.sandbox_quotes = {quote["quote_id"]: quote for quote in quotes}

    @staticmethod
    def _sandbox_quote(data, buyer):
        quote = {**written_quote(data), "source": SANDBOX_QUOTE, "household": dict(buyer["household"])}
        if data.get("coverage_basis") == SUPPLEMENTAL:
            if "deductible" not in quote["terms"]:
                raise ValueError("A supplemental quote needs its documented aggregate deductible.")
            quote["coverage_basis"] = SUPPLEMENTAL
        return quote

    def add_sandbox_quote(self, data, buyer):
        quote = self._sandbox_quote(data, buyer)
        self.sandbox_quotes[quote["quote_id"]] = quote
        return quote

    def save_quote(self, data, buyer):
        quote = {**written_quote(data), "household": dict(buyer.get("household", {}))}
        if quote["quote_id"].upper().startswith("SBQ-"):
            raise ValueError("Sandbox quote IDs are assigned by the sandbox insurer.")
        key = (quote["insurer"].casefold(), quote["quote_id"].casefold())
        if key not in self.quotes and len(self.quotes) >= MAX_QUOTES:
            raise ValueError(f"This session holds up to {MAX_QUOTES} written quotes.")
        self.quotes[key] = quote

    def save_policy(self, data, buyer=None):
        self.current_policy = policy_evidence(data, buyer)

    def review(self, buyer, *, today=None):
        today = today or datetime.now(INDIA_TIME).date()
        reviewed = []
        for quote in (*self.quotes.values(), *self.sandbox_quotes.values()):
            gaps = [] if quote.get("coverage_basis") == SUPPLEMENTAL else coverage_differences(self.current_policy, quote)
            reviewed.append({**assess_quote(quote, buyer, today, self.current_policy), "gaps": gaps})
        order = ("matches_stated_limits", "underwriting_needs_review", "needs_details", "outside_buyer_limits",
                 "household_needs_check", "different_cover_need", "expired")
        reviewed.sort(key=lambda q: order.index(q["status"]))
        return {"buyer": buyer, "quotes": reviewed, "current_policy": self.current_policy}

    def handoff(self, buyer, consent):
        if consent is not True:
            raise ValueError("Confirm the buyer's permission to prepare an advisor handoff.")
        if buyer.get("closed"):
            raise ValueError("This buyer ended the conversation. An advisor handoff is unavailable.")
        review = self.review(buyer)
        if not review["quotes"]:
            raise ValueError("Add a written quote before preparing the advisor handoff.")
        checks = ["Verify the written quote and current policy clauses with the source documents."]
        if buyer.get("coverage_target") is None:
            checks.append("Confirm the coverage target.")
        budget = buyer.get("premium_budget") or {}
        if budget.get("period") not in ("annual", "monthly"):
            checks.append("Confirm the premium limit and its payment period.")
        if buyer.get("objections"):
            checks.append("Review the buyer’s recorded concerns.")
        if any(q["underwriting"] != "confirmed" for q in review["quotes"]):
            checks.append("Resolve outstanding underwriting conditions with the partner.")
        if any(q["status"] == "expired" for q in review["quotes"]):
            checks.append("Request a current quote before using any expired option.")
        if not any(q["status"] == "matches_stated_limits" for q in review["quotes"]):
            checks.append("Confirm an option that meets the buyer’s stated limits.")
        return {"version": 1, "prepared_at": datetime.now(timezone.utc).isoformat(),
                "buyer_permission_confirmed": True, **review, "next_checks": checks}


def policy_gaps_requested(text):
    return bool(re.search(r"\b(?:coverage gaps?|where are the gaps|compare my (?:existing|current) (?:policy|cover))\b", text, re.I))


def written_quotes_requested(text, question, payment_question, has_quotes):
    wording = re.search(r"\b(?:saved|entered|written|actual|partner|formal|sandbox)\s+(?:insurer\s+)?quotes?\b", text, re.I)
    installment = "?" in text and re.search(r"\b(?:pay monthly|install?ments?)\b", text, re.I)
    return bool(wording or has_quotes and (payment_question or policy_gaps_requested(text)
                                          or installment or question == "compare_options"))


def quote_options(review, *, with_gaps=False):
    fields = ("plan", "quote_id", "annual_inr", "monthly_inr", "payment_period_checked", "underwriting",
               "coverage_fit", "budget_fit", "deductible_fit", "deductible_limit_checked", "status", "expires_on")
    options = []
    for quote in review["quotes"]:
        if quote["status"] in ("expired", "different_cover_need", "household_needs_check"):
            continue
        option = {key: quote[key] for key in fields} | {
            "product_id": quote["quote_id"], "sum_insured": f"{quote['cover_inr'] / 100_000:g}L",
            "coverage": f"{quote['insurer']} {quote['plan']}", "source": quote["source"],
            "display_name": f"{quote['insurer']} {quote['plan']}",
            "display_sum_insured": f"₹{quote['cover_inr'] / 100_000:g} lakh",
            "cover_inr": quote["cover_inr"],
        }
        option.update({key: quote[key] for key in ("coverage_basis", "combined_cover_inr", "comparison_role") if key in quote})
        option["terms"] = quote["terms"]
        option["quote_document"] = quote["document"]
        if deductible := quote["terms"].get("deductible"):
            option["deductible_evidence"] = {**deductible, "document": quote["document"]}
        if with_gaps:
            option["gaps"] = [gap for gap in quote["gaps"] if gap["status"] != "same_documented_term"]
            option["existing_document"] = (review["current_policy"] or {}).get("document")
            option["quote_document"] = quote["document"]
        options.append(option)
    return options[:2]


def describe_gaps(option):
    if option.get("coverage_basis") == SUPPLEMENTAL:
        if option.get("combined_cover_inr") is None:
            return "The top-up is a separate layer. The written base-cover terms and the matching household need review before the combined cover can be confirmed."
        return "The documented top-up is a separate layer on the compatible base cover. Review its aggregate deductible and covered expenses with the written terms."
    if not option["existing_document"]:
        return "Enter documented terms from your existing policy in Advisor so I can compare the source clauses."
    if not option["gaps"]:
        return "The terms entered so far show no documented difference. Review the full policy and quote with the advisor."
    gaps = sorted(option["gaps"], key=lambda row: row["status"] != "reduces_documented_term")
    sentences = []
    for gap in gaps[:2]:
        current, proposed = gap["current"], gap["proposed"]
        if current is None or proposed is None:
            sentences.append(f"{gap['label']} needs source evidence from both documents.")
            continue
        sentences.append(f"{gap['label']} is {current['value']} in {option['existing_document']} "
                         f"({current['clause']}) and {proposed['value']} in {option['quote_document']} "
                         f"({proposed['clause']}).")
    return " ".join(sentences)


def quote_reply(options, *, compare_gaps=False, monthly_requested=False, next_step=True):
    if not options:
        return "An advisor needs a current written quote for this household before I can compare prices."
    if compare_gaps:
        return describe_gaps(options[0])
    entries = []
    for quote in options:
        label = "sandbox" if quote["source"] == SANDBOX_QUOTE else "entered"
        cover_type = "supplemental cover" if quote.get("coverage_basis") == SUPPLEMENTAL else "cover"
        description = (f"The {label} quote for {quote['coverage']} lists {quote['display_sum_insured']} of {cover_type} "
                       f"and INR {quote['annual_inr']:,} for the first year.")
        if quote.get("coverage_basis") == SUPPLEMENTAL and quote["combined_cover_inr"] is None:
            description += " The source terms for compatible base coverage still need review."
        if quote.get("coverage_basis") == SUPPLEMENTAL:
            description += f" The documented annual aggregate deductible is INR {quote['terms']['deductible']['value']:,}."
        if quote["monthly_inr"] is not None:
            description += f" The highest documented monthly payment shown is INR {quote['monthly_inr']:,}."
        if quote["coverage_fit"] is False:
            description += " Its cover is below your target."
        if quote["budget_fit"] is False:
            description += " It exceeds your limit for that payment period."
        elif (monthly_requested or quote["payment_period_checked"] == "monthly") and quote["monthly_inr"] is None:
            description += " The installment amount needs confirmation."
        if quote["deductible_fit"] is False:
            description += " Its annual deductible exceeds your limit."
        elif quote["deductible_limit_checked"] and quote["deductible_fit"] is None:
            description += " The written deductible still needs checking against your limit."
        if quote["status"] == "matches_stated_limits":
            description += " It matches the limits you gave."
        elif quote["underwriting"] != "confirmed":
            description += " Underwriting still needs review."
        entries.append(description)
    if not next_step:
        return " ".join(entries)
    if all(quote["status"] == "outside_buyer_limits" for quote in options):
        return " ".join(entries) + " An advisor can check for another option that keeps your stated limits."
    return " ".join(entries) + " The advisor can verify the written terms with you."
