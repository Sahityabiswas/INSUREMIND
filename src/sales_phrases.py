"""Buyer-facing wording adapted from the supplied insurance sales references."""

PAUSE_PHRASES = {
    "take_time": (
        "Take the time you need. I can recap the options and open questions whenever you want to revisit them.",
        "Of course. You can come back to the coverage details when you are ready.",
    ),
    "buyer_busy": (
        "Of course, we can pause here. You can pick this up whenever it suits you.",
        "I understand. We can leave it here for now and continue whenever you are ready.",
    ),
    "family_discussion": (
        "Of course. Take time to discuss it with your family. I can recap the details and questions for you to share.",
        "It makes sense to talk it through together. If it would help, I can summarize the points you want to discuss.",
    ),
}

DISCOVERY_PHRASES = {
    "clarify_need": (
        "I can help narrow down the options. What would you like the insurance to protect?",
    ),
    "initial_discovery": (
        "To narrow down the options, what amount of coverage are you looking for, and do you already have a policy?",
        "So we can focus on what fits, how much cover would you like and what insurance do you already have?",
    ),
}

OBJECTION_PHRASES = {
    "PRICE_TOO_HIGH": (
        "It makes sense to look closely at the cost. What coverage would you want to keep if we explored a lower premium band?",
        "Let's start with what fits your budget. Which part of the cover is most important to you?",
    ),
    "ALREADY_INSURED": (
        "Good to hear you have cover in place. What does your current policy protect, and is there anything you wish it covered?",
        "We can start with what you already have. Is there a particular gap you would like to check?",
    ),
    "NO_NEED": (
        "That's fair. If there's a specific risk you want to check, we can talk through it together.",
    ),
    "DO_NOT_TRUST_INSURER": (
        "It's reasonable to want evidence before deciding. Which policy term or claim condition would you like to check?",
    ),
    "BAD_PAST_EXPERIENCE": (
        "I'm sorry that happened. What could we clarify so you can judge this option on its terms?",
    ),
    "COMPARING_OPTIONS": (
        "Let's compare the same details side by side. What matters most to you about the cover, exclusions, or cost?",
    ),
    "COVERAGE_NOT_CLEAR": (
        "Let's go through it in plain language. Which part of the cover would you like me to explain?",
    ),
    "NEED_MORE_INFORMATION": (
        "Would it help to go over what the policy covers, what it leaves out, or when coverage begins?",
    ),
}

ACTION_PHRASES = {
    "DISCOVER_NEEDS": ("opening", ("I can help you explore the options. Who would you like the cover to protect?",)),
    "DISCOVER_COVERAGE_GAP": ("already_insured", OBJECTION_PHRASES["ALREADY_INSURED"]),
    "VALUE_FRAMING": ("value", ("Let's focus on what you want the cover to do for you. Which benefit would make the biggest difference?",)),
    "RISK_EXPLANATION": ("risk", ("What situation would you most want help with? We can check the policy terms for that situation.",)),
    "HANDLE_OBJECTION": ("objection", ("I hear your concern. What would help you feel clearer about the options?",)),
    "YES_YES_FRAMING": ("objection", ("That's a fair concern. We can work through it at your pace. Which point should we start with?",)),
    "BUILD_TRUST": ("trust", ("We can look at the written terms together. Which detail would help you make an informed decision?",)),
    "EXPLAIN_PRODUCT": ("product_explanation", ("Here's a demo option to help you see what the cover includes and where its limits are.",)),
    "PERSONALIZE": ("product_explanation", ("Based on what you've shared, here's an eligible demo option to review.",)),
    "COMPARE_OPTIONS": ("comparison", ("Let's compare the eligible demo options on cover, premium band, and what each leaves out.",)),
    "OFFER_ALTERNATIVE": ("alternative", ("We can look at another way to meet your needs. Here's an eligible demo option to consider.",)),
    "AFFORDABILITY_FRAMING": ("price_too_high", ("Let's keep your budget in view. Here's an option in the selected demo premium band.",)),
    "ASK_FOR_COMMITMENT": ("next_step", ("Would you like a summary of what to check with an insurer before taking the next step?",)),
    "FOLLOW_UP": ("follow_up", ("Would a short recap help you review the options at your own pace?",)),
}

OBJECTION_ACTIONS = {"ASK_CLARIFYING_QUESTION", "HANDLE_OBJECTION", "YES_YES_FRAMING", "BUILD_TRUST", "FOLLOW_UP"}


def sales_wording(action, state):
    task = state.get("dialogue_task")
    objection = state.get("objection")
    if task in PAUSE_PHRASES:
        return task, PAUSE_PHRASES[task]
    if task == "clarify_need" and objection == "ALREADY_INSURED":
        return "already_insured", ("Good to hear you have cover in place. What kind of insurance would you like to review?",)
    if task:
        return (task, DISCOVERY_PHRASES[task]) if task in DISCOVERY_PHRASES else (None, ())
    if action in OBJECTION_ACTIONS and objection in OBJECTION_PHRASES:
        return objection.lower(), OBJECTION_PHRASES[objection]
    return ACTION_PHRASES.get(action, (None, ()))
