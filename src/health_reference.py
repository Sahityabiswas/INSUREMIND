"""Source-backed reference rates for a bounded Indian family floater profile."""
import re


PLAN = {
    "insurer": "Niva Bupa",
    "name": "ReAssure 2.0",
    "uin": "NBHHLIP27054V032627",
    "rate_card_date": "2026-06-10",
    "rate_card": "https://transactions.nivabupa.com/pages/doc/premium_chart/ReAssure2-0-Combined.pdf#page=18",
    "prospectus": "https://transactions.nivabupa.com/pages/doc/prospectus/ReAssure-2.0-Prospectus-cum-Sales-Literature.pdf?v=1.10",
    "policy_wording": "https://transactions.nivabupa.com/pages/doc/policy_wording/ReAssure-2.0-Policy-Wording.pdf?v=1.2",
    "insurer_page": "https://www.nivabupa.com/family-health-insurance-plans/reassurev2-insurance.html",
    "rating_profile": "Family floater for 2 adults and 1 child, using the eldest insured adult’s age and the insurer rating zone",
    "variants": ["Bronze+", "Silver+"],
    "variant_benefits": {
        "Bronze+": "Booster+ carries forward unused base cover, up to 3 times the base sum insured.",
        "Silver+": "Booster+ carries forward unused base cover, up to 5 times the base sum insured.",
    },
    "cover_levels": "5L, 10L, 15L, 20L, 25L, 50L and 100L base sum insured",
    "eligibility": "New applicants aged 18–99 for adults and 91 days–30 years for dependent children. Relationship and underwriting rules apply.",
    "coverage": "Shared base sum insured for eligible hospitalization, including AYUSH under the policy terms",
    "benefits": ["Eligible hospitalization", "60 days before and 180 days after hospitalization", "Home care subject to policy terms"],
    "waiting_period": "30 days for illness with an accident exception, 24 months for specified treatments, and 36 months for accepted pre-existing conditions",
    "exclusions": ["Admissions primarily for diagnostic evaluation", "Cosmetic treatment, subject to policy exceptions"],
    "cost_sharing": "The published base rates exclude optional changes to co-pay, deductible and room type. Check the policy schedule for selected options and limits.",
    "rate_basis": "Published standard annual base premium in INR, before applicable taxes, loadings or discounts",
    "payment_terms": "The prospectus describes monthly, quarterly and half-yearly installments when listed in the policy schedule.",
}

# Only base sum insured levels listed in the matching prospectus are included.
COVER_LEVELS = (500_000, 1_000_000, 1_500_000, 2_000_000, 2_500_000, 5_000_000, 10_000_000)
# June 10 rate card, p. 18, Bronze+ 2A1C (Zone 1).
ZONE_ONE_BRONZE = (
    (18, 25, (19276, 21453, 27633, 30823, 31999, 39527, 48662)),
    (26, 30, (19898, 22136, 28518, 31806, 33022, 40812, 50264)),
    (31, 35, (21140, 23500, 30285, 33767, 35065, 43376, 53460)),
    (36, 40, (21745, 24261, 31323, 34779, 36099, 44808, 55161)),
    (41, 45, (23713, 26367, 33988, 36796, 38350, 47829, 59036)),
    (46, 50, (30358, 33759, 43558, 48412, 50576, 62934, 77665)),
    (51, 55, (37425, 41525, 53895, 59831, 62478, 77683, 95865)),
    (56, 60, (39391, 45748, 60455, 67008, 70029, 87342, 108154)),
    (61, 65, (53569, 62499, 82095, 91740, 95926, 118295, 146130)),
    (66, 70, (68351, 79860, 104624, 117530, 123342, 151360, 186654)),
    (71, 75, (85531, 98932, 129202, 145366, 152693, 188613, 233029)),
    (76, 80, (123400, 140791, 184349, 207164, 216650, 269558, 335974)),
    (81, 85, (133272, 152054, 199097, 223737, 233982, 291123, 362852)),
    (86, 90, (143934, 164218, 215025, 241636, 252701, 314413, 391880)),
    (91, 99, (155449, 177356, 232227, 260967, 272917, 339566, 423231)),
)

ZONE_ONE_SILVER = (
    (18, 25, (20365, 22496, 28853, 32043, 33239, 41024, 50433)),
    (26, 30, (21025, 23214, 29779, 33066, 34302, 42358, 52093)),
    (31, 35, (22342, 24647, 31626, 35108, 36424, 45019, 55405)),
    (36, 40, (23064, 25534, 32711, 36320, 37752, 46568, 57102)),
    (41, 45, (25508, 28195, 36008, 39081, 40680, 50269, 61653)),
    (46, 50, (32608, 36178, 46412, 51512, 53604, 66152, 81028)),
    (51, 55, (40665, 45092, 58031, 64540, 67159, 82703, 101058)),
    (56, 60, (43415, 50293, 65942, 73141, 76156, 94081, 115117)),
    (61, 65, (59325, 68887, 90310, 100678, 104411, 128101, 156416)),
    (66, 70, (75726, 88252, 115846, 129734, 134580, 164591, 201050)),
    (71, 75, (94854, 109925, 144140, 161002, 167456, 206105, 252614)),
    (76, 80, (137015, 157695, 206506, 229923, 239426, 296731, 366723)),
    (81, 85, (147976, 170311, 223026, 248317, 258580, 320469, 396061)),
    (86, 90, (159815, 183936, 240868, 268182, 279267, 346107, 427746)),
    (91, 99, (172600, 198651, 260137, 289637, 301608, 373795, 461965)),
)

ZONE_TWO_BRONZE = (
    (18, 25, (16049, 17874, 22993, 25671, 26635, 32804, 40290)),
    (26, 30, (16559, 18434, 23718, 26477, 27474, 33857, 41602)),
    (31, 35, (17578, 19552, 25166, 28084, 29147, 35958, 44221)),
    (36, 40, (18087, 20206, 26064, 30287, 31419, 38843, 47708)),
    (41, 45, (19698, 21929, 28244, 32686, 34046, 42340, 52144)),
    (46, 50, (25205, 28088, 36230, 40335, 42108, 52235, 64307)),
    (51, 55, (31045, 34535, 44821, 49854, 52022, 64483, 79382)),
    (56, 60, (33144, 38603, 51023, 56646, 59165, 73598, 90949)),
    (61, 65, (45286, 53049, 69706, 78065, 81555, 100204, 123409)),
    (66, 70, (57768, 67842, 88966, 100176, 105022, 128379, 157803)),
    (71, 75, (72092, 83742, 109456, 123382, 129491, 159437, 196466)),
    (76, 80, (103662, 118639, 155432, 174902, 182811, 226919, 282289)),
    (81, 85, (111955, 128130, 167866, 188895, 197436, 245073, 304872)),
    (86, 90, (120912, 138381, 181296, 204006, 213231, 264679, 329262)),
    (91, 99, (130585, 149451, 195799, 220327, 230289, 285853, 355603)),
)

ZONE_TWO_SILVER = (
    (18, 25, (16950, 18739, 24005, 26686, 27666, 34045, 41756)),
    (26, 30, (17492, 19328, 24764, 27524, 28537, 35138, 43116)),
    (31, 35, (18572, 20503, 26278, 29197, 30276, 37320, 45830)),
    (36, 40, (19178, 21261, 27216, 31597, 32807, 40357, 49399)),
    (41, 45, (21183, 23443, 29918, 34709, 36108, 44498, 54457)),
    (46, 50, (27066, 30090, 38594, 42907, 44621, 54903, 67094)),
    (51, 55, (33723, 37488, 48249, 53760, 55907, 68644, 83686)),
    (56, 60, (36518, 42421, 55637, 61809, 64322, 79267, 96804)),
    (61, 65, (50124, 58436, 76635, 85618, 88730, 108480, 132085)),
    (66, 70, (63967, 74919, 98433, 110490, 114530, 139550, 169946)),
    (71, 75, (79914, 92987, 122021, 136558, 141938, 174160, 212933)),
    (76, 80, (115063, 132813, 174014, 194016, 201939, 249713, 308064)),
    (81, 85, (124268, 143438, 187935, 209538, 218094, 269690, 332709)),
    (86, 90, (134210, 154913, 202970, 226301, 235542, 291265, 359326)),
    (91, 99, (144946, 167306, 219208, 244405, 254385, 314566, 388072)),
)

RATE_TABLES = {
    1: (("Bronze+", 18, ZONE_ONE_BRONZE), ("Silver+", 19, ZONE_ONE_SILVER)),
    2: (("Bronze+", 44, ZONE_TWO_BRONZE), ("Silver+", 45, ZONE_TWO_SILVER)),
}

REFERENCE_TASK = "insurer_reference"
REFERENCE_TERMS = {
    "waiting_period", "exclusions", "coverage_details", "existing_policy_terms", "cost_sharing", "eligibility",
    "cashless_claim", "next_steps", "variant_benefits",
}
PROFILE_QUESTIONS = {
    "household": "How many adults and children should the family floater cover?",
    "eldest_age": "How old is the eldest adult you want to insure?",
    "child_age": "How old is the dependent child? For a baby, you can give the age in days or months.",
    "rating_zone": "Which city or insurer rating zone should I use?",
    "payment_period": "Is that premium limit monthly or annual?",
}
_ZONE_ONE = re.compile(
    r"\b(?:delhi(?: ncr)?|mumbai|thane|kolkata|gujarat|ahmedabad|surat|vadodara|rajkot|"
    r"baghpat|bulandshahr|gautam buddh nagar|ghaziabad|hapur|meerut|muzaffarnagar|shamli|"
    r"charkhi dadri|faridabad|gurugram|gurgaon|jhajjar|jind|karnal|mahendragarh|nuh|"
    r"palwal|panipat|rewari|rohtak|sonipat|noida)\b", re.I,
)
_ZONE_TWO = re.compile(r"\b(?:bengaluru|bangalore|chennai|hyderabad|pune|jaipur|lucknow|kochi|"
                       r"bhubaneswar|patna|indore|chandigarh|visakhapatnam|thiruvananthapuram)\b", re.I)
_COUNTS = {"no": 0, "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
_COUNT = r"\d{1,2}|no|zero|one|two|three|four|five|six"


def observe_profile(profile, text, pending=None):
    previous_children = profile.get("children")
    profile = dict(profile)
    t = text.lower().replace("’", "'")
    for field, people in (("adults", "adults?"), ("children", "child(?:ren)?|kids?")):
        matches = set(re.findall(rf"\b({_COUNT})\s+(?:{people})\b", t))
        if len(matches) == 1:
            count = matches.pop()
            profile[field] = int(count) if count.isdecimal() else _COUNTS[count]
        elif len(matches) > 1:
            profile.pop(field, None)
    if re.search(r"\b(?:only myself|just me|only me|individual cover)\b", t):
        profile.update(adults=1, children=0)
    spouse = r"(?:wife|husband|spouse|partner)"
    listed_family = re.search(rf"\b(?:cover|insure|include)\s+(?:myself|me)\s*(?:,|and)\s*my {spouse}"
                              r"\s*,?\s+and\s+(?:my|our) (?:child|son|daughter)\b", t)
    if listed_family:
        profile.update(adults=2, children=1)
    if profile.get("children") != previous_children:
        profile.pop("child_eligible", None)
    age = re.search(
        r"\b(?:eldest|oldest)(?:\s+(?:insured\s+)?(?:adult|member|person))?"
        r"\s*(?:is|aged?|:|=)?\s*(\d{1,3})\b", t)
    if not age and pending == "eldest_age":
        age = re.fullmatch(r"\s*(\d{1,3})(?: years? old)?[.!]?\s*", t)
    if age:
        profile["eldest_age"] = int(age[1]) if 18 <= int(age[1]) <= 120 else None
    elif profile.get("adults") == 2 and (listed_family or pending in ("household", "eldest_age")):
        own_age = re.search(r"\b(?:i am|i'm)\s+(\d{1,3})(?:\s+years? old)?(?=[.,;]|\s+and\b|$)", t)
        spouse_age = re.search(rf"\bmy {spouse}\s+(?:is|aged?)\s+(\d{{1,3}})\b", t)
        if own_age and spouse_age:
            adult_ages = [int(own_age[1]), int(spouse_age[1])]
            if all(18 <= value <= 120 for value in adult_ages):
                profile["eldest_age"] = max(adult_ages)
    child_age = re.search(r"\bchild(?:'s)?\s*[,=:]?\s*(?:is|age(?:d)?)\s+(\d{1,3})\s*(days?|months?|years?)?\b", t)
    if not child_age and pending == "child_age":
        child_age = re.fullmatch(r"\s*(\d{1,3})(?:\s*(days?|months?|years?)(?: old)?)?[.!]?\s*", t)
    if child_age:
        age_value = int(child_age[1])
        unit = (child_age[2] or "years").rstrip("s")
        if unit == "month" and age_value == 3:
            profile["child_eligible"] = None
        else:
            limits = {"day": (91, 30 * 365), "month": (4, 30 * 12), "year": (1, 30)}
            low, high = limits[unit]
            profile["child_eligible"] = low <= age_value <= high
    variants = set(re.findall(r"\b(bronze|silver)\s*\+", t))
    if variants:
        profile["variant"] = variants.pop().title() + "+" if len(variants) == 1 else None
    zones = set(re.findall(r"\b(?:rating )?zone\s*([12])\b", t))
    if not zones:
        zones = {str(zone) for zone, names in ((1, _ZONE_ONE), (2, _ZONE_TWO)) if names.search(t)}
    if len(zones) == 1:
        profile["rating_zone"] = int(zones.pop())
    elif len(zones) > 1:
        profile.pop("rating_zone", None)
    elif pending == "rating_zone" and not t.endswith("?"):
        profile["rating_zone"] = "unknown"
    return profile


def reference_requested(text, need):
    if re.search(r"\b(?:reassure\s*3(?:\.0)?|reassure\s*1(?:\.0)?)\b", text, re.I):
        return False
    return bool(re.search(r"\bre\s*assure\s*2(?:\.0)?\b", text, re.I) or
                need == "FAMILY_HEALTH" and re.search(
                    r"\b(?:niva\s*bupa|published\b[^.!?]{0,35}\b(?:rate|premium)s?|(?:real|actual|official) "
                    r"(?:(?:family )?health|insurer (?:rates?|plan)|premiums?))\b",
                    text, re.I))


def reference_topic(text):
    if re.search(r"\bbooster\b", text, re.I) or all(re.search(rf"\b{variant}\b", text, re.I) for variant in ("bronze", "silver")):
        return "variant_benefits"
    if re.search(r"\b(?:co[ -]?pay(?:ment)?|deductibles?|room rent|room type)\b", text, re.I):
        return "cost_sharing"
    if re.search(r"\b(?:eligible|eligibility|entry age|who can (?:buy|apply))\b", text, re.I):
        return "eligibility"
    if re.search(r"\b(?:cashless|network hospitals?|file a claim|make a claim)\b", text, re.I):
        return "cashless_claim"
    if re.search(r"\b(?:what (?:documents|paperwork)|next steps?|how (?:do|can) (?:i|we) apply)\b", text, re.I):
        return "next_steps"
    return None


def reference_rates(profile, budget=None):
    """Return published rows only for the exact rate-card profile."""
    if (profile.get("adults"), profile.get("children"), profile.get("child_eligible")) != (2, 1, True):
        return []
    age = profile.get("eldest_age")
    zone = profile.get("rating_zone")
    if age is None or zone not in RATE_TABLES:
        return []
    budget = budget or {}
    period = budget.get("period")
    ceiling = None
    if budget.get("value") is not None and budget.get("currency") in ("INR", "unspecified"):
        if period in ("monthly", "annual"):
            ceiling = budget["value"] * (12 if period == "monthly" else 1)
    rates = []
    for variant, page, table in RATE_TABLES[zone]:
        if profile.get("variant") and variant != profile["variant"]:
            continue
        row = next((item for item in table if item[0] <= age <= item[1]), None)
        if row is None:
            continue
        for cover, premium in zip(COVER_LEVELS, row[2]):
            rates.append({**PLAN, "product_id": f"NB-REASSURE2-{variant[:-1].upper()}-{cover // 100_000}L",
                          "variant": variant, "product_type": "FAMILY_HEALTH", "source": "insurer_rate_card",
                          "coverage_amount": cover, "sum_insured": f"{cover // 100_000}L",
                          "annual_base_premium": premium, "annualized_budget": ceiling,
                          "budget_fit": ("within_reference_budget" if premium <= ceiling else "above_reference_budget")
                          if ceiling is not None else "unconfirmed",
                          "rating_zone": zone, "eldest_age": age, "age_band": f"{row[0]}–{row[1]}",
                          "rate_card": PLAN["rate_card"].split("#")[0] + f"#page={page}"})
    return sorted(rates, key=lambda rate: (rate["coverage_amount"], rate["annual_base_premium"]))


def reference_turn(profile, target, budget, topic, requested_cover=None):
    if topic in REFERENCE_TERMS:
        facts = {**PLAN, "product_id": "NB-REASSURE2", "sum_insured": "Family floater",
                 "source": "insurer_policy_wording"}
        return {"topic": topic, "question": None, "facts": [facts]}
    if any(profile.get(field) is not None and profile[field] != count for field, count in (("adults", 2), ("children", 1))):
        return {"topic": "unsupported_household", "question": None, "facts": []}
    if profile.get("rating_zone") == "unknown":
        return {"topic": "unsupported_zone", "question": None, "facts": []}
    if profile.get("eldest_age") is not None and profile["eldest_age"] > 99:
        return {"topic": "unsupported_age", "question": None, "facts": []}
    if profile.get("child_eligible") is False:
        return {"topic": "unsupported_child_age", "question": None, "facts": []}
    incomplete_household = profile.get("adults") is None or profile.get("children") is None
    missing = ("household" if incomplete_household else
               next((field for field, key in (("eldest_age", "eldest_age"), ("child_age", "child_eligible"),
                                              ("rating_zone", "rating_zone")) if profile.get(key) is None), None))
    if missing:
        return {"topic": "collect_profile", "question": missing, "facts": []}
    if budget and budget.get("period") == "unknown" and budget.get("currency") in ("INR", "unspecified"):
        return {"topic": "collect_budget_period", "question": "payment_period", "facts": []}
    rows = reference_rates(profile, budget)
    if topic == "compare_lower_cover" and rows:
        base = next((row for row in rows if row["coverage_amount"] >= target), None) if target else None
        lower = [row for row in rows if (not base or (row["coverage_amount"] < base["coverage_amount"]
                                                     and row["variant"] == base["variant"]))
                 and (requested_cover is None or row["coverage_amount"] == requested_cover)]
        if base:
            rows = [base, lower[-1]] if lower else []
        else:
            rows = lower[:2]
    elif target is not None:
        matched_cover = next((row["coverage_amount"] for row in rows if row["coverage_amount"] >= target), None)
        rows = [row for row in rows if row["coverage_amount"] == matched_cover]
    else:
        rows = rows[:2]
    return {"topic": topic if rows else "unsupported_cover", "question": None, "facts": rows}


def reference_reply(reference):
    topic, facts = reference["topic"], reference["facts"]
    if question := reference["question"]:
        return PROFILE_QUESTIONS[question]
    if topic == "unsupported_household":
        return "The published rates loaded here cover a two-adult, one-child floater. An insurer quote is needed for your household."
    if topic == "unsupported_zone":
        return "I don't have a matched rate table for that location. Please use the insurer's quote page for the location-specific premium."
    if topic == "unsupported_age":
        return "The eldest adult falls outside the published new applicant age range. The insurer can discuss eligibility and options."
    if topic == "unsupported_child_age":
        return "The child's age falls outside the published dependent-child entry range. Ask the insurer about available options for your family."
    if topic == "unsupported_cover":
        return "There is no matching published rate in this reference for that coverage request. A written insurer quote is needed."
    product = facts[0]
    if topic == "waiting_period":
        return f"For the published plan, the standard waiting periods are {product['waiting_period']}. Check the policy wording for exceptions and any portability credit."
    if topic == "exclusions":
        return "Examples in the policy wording include admissions primarily for diagnostic evaluation and cosmetic treatment, subject to the listed exceptions."
    if topic == "existing_policy_terms":
        return "Your insurer's current policy schedule and wording determine your existing cover. We can use those terms to compare it with the published plan."
    if topic == "coverage_details":
        return "These variants use shared family cover for eligible hospitalization. The wording also lists eligible expenses before and after hospitalization and home care, subject to policy conditions."
    if topic == "variant_benefits":
        return " ".join(f"{variant} {benefit}" for variant, benefit in product["variant_benefits"].items()) + (
            " The prospectus sets the carry-forward conditions.")
    if topic == "cost_sharing":
        return product["cost_sharing"]
    if topic == "eligibility":
        return ("The prospectus lists these entry ages. " + product["eligibility"]
                + " The insurer confirms disclosures and acceptance.")
    if topic == "cashless_claim":
        return "Check the hospital in the insurer's current network and request cashless authorization through the hospital. Claim payment depends on authorization and the policy terms."
    if topic == "next_steps":
        return ("Ask the insurer for a written quote and proposal form. Review member ages and relationships, required disclosures, "
                "final premium, installment schedule and applicable terms with the insurer before applying.")
    entries = [f"{row['variant']} with {row['sum_insured']} cover at INR {row['annual_base_premium']:,} per year" for row in facts]
    answer = "For that family profile, the Niva Bupa ReAssure 2.0 rate card lists " + " and ".join(entries) + "."
    if topic == "compare_lower_cover" and len(facts) == 2:
        answer += " The lower option reduces the shared sum insured."
    fits = [row for row in facts if row["budget_fit"] == "within_reference_budget"]
    if not fits and product["budget_fit"] == "above_reference_budget":
        answer += " The listed rates exceed your annual budget equivalent."
    elif len(fits) == len(facts):
        answer += " The listed base rates fit your annual budget equivalent."
    elif fits:
        answer += f" Of those options, only {fits[0]['variant']} at {fits[0]['sum_insured']} fits your annual budget equivalent."
    if topic == "monthly":
        answer += " " + product["payment_terms"] + " Ask the insurer for the installment amount and any charges."
    return answer + " These are published base rates before applicable adjustments. Ask the insurer for a written quote."
