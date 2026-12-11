import pytest

from demo_server import SessionStore
from src.conversation import ConversationSession
from src.dialogue_flow import spending_target
from src.generation import HostedModelError


@pytest.mark.parametrize("policy", ["rule", "ppo"])
def test_cost_negotiation_preserves_the_buyers_limits(policy):
    store = SessionStore()
    session = store.create({"policy": policy, "generator": "template", "nlp_backend": "nb",
                            "age": 35, "budget": "mid"})

    def send(message):
        return store.reply(session["id"], {"message": message, "request_id": message})["response"]

    opening = send("I need family health insurance with coverage of 10 lakh.")
    assert opening["state"]["coverage_target"] == 1_000_000
    price = send("That's too expensive. Can you offer a lower premium?")
    assert price["decision_source"] == "negotiation"
    assert price["decision_reason"] == "clarify_price_priority"
    assert price["state"]["budget"] == "mid"
    assert "coverage" in price["text"].lower() and price["text"].count("?") == 1

    keep = send("Same coverage, please.")
    assert keep["state"]["price_priority"] == "keep_cover"
    assert keep["decision_reason"] == "keep_cover"
    assert "premium limit" in keep["text"].lower()
    cap = send("I can pay up to ₹1,500.")
    assert cap["decision_reason"] == "budget_ceiling"
    assert cap["state"]["premium_budget"]["value"] == 1500
    assert "monthly or annual" in cap["text"].lower()
    frequency = send("Monthly.")
    assert frequency["state"]["premium_budget"]["period"] == "monthly"
    assert "written insurer quote" in frequency["text"].lower()
    assert "1500" not in frequency["text"]

    comparison = send("What would I give up if I chose 5 lakh coverage?")
    assert comparison["decision_reason"] == "compare_lower_cover"
    assert comparison["action"] == "COMPARE_OPTIONS"
    assert [item["product_id"] for item in comparison["facts"]] == ["HLTH-10L", "HLTH-5L"]
    assert "top-up" in comparison["text"] and "below the coverage target" in comparison["text"]
    assert comparison["state"]["coverage_target"] == 1_000_000
    assert comparison["state"]["price_priority"] == "keep_cover"
    assert comparison["state"]["premium_budget"]["value"] == 1500
    assert all(turn["validation"]["ok"] for turn in (price, keep, cap, frequency, comparison))


def test_short_price_preference_progresses_after_a_direct_terms_question():
    agent = ConversationSession("rule", age=35, nlp_backend="nb")
    agent.reply("I need family health insurance with coverage of 10 lakh.")
    assert agent.reply("That is too expensive.")["decision_reason"] == "clarify_price_priority"
    assert agent.reply("What is the waiting period?")["decision_reason"] == "waiting_period"
    alternative = agent.reply("Lower premium, please.")
    assert alternative["decision_reason"] == "compare_lower_cover"
    assert alternative["state"]["price_priority"] == "explore_lower_cover"
    assert alternative["state"]["coverage_target"] == 1_000_000
    assert [item["product_id"] for item in alternative["facts"]] == ["HLTH-10L", "HLTH-5L"]


def test_informal_monthly_budget_stays_relevant_when_openrouter_quota_is_exhausted():
    class ExhaustedQuota:
        def complete(self, *_args):
            raise HostedModelError("openrouter_quota_exhausted", "Free quota is exhausted.")

    agent = ConversationSession("ppo", "openrouter", age=35, nlp_backend="nb")
    agent.generator.client = ExhaustedQuota()
    agent.reply("I need health insurance for my family and my work already covers me.")
    phrases = (
        "are you was thinking about 1500 a month i can state a little bit if there is a good reason",
        "I was thinking about fifteen hundred a month. I could stretch a little if there’s a good reason.",
    )
    first, second = [agent.reply(phrase) for phrase in phrases]
    for result in (first, second):
        assert result["decision_reason"] == "budget_target"
        assert result["generation_reason"] == "openrouter_quota_exhausted"
        assert result["state"]["premium_budget"] is None
        assert result["state"]["preferred_premium_budget"]["value"] == 1500
        assert result["state"]["preferred_premium_budget"]["period"] == "monthly"
        assert "1,500 a month" in result["text"] and "starting budget" in result["text"]
        assert "written quote" in result["text"] and result["validation"]["ok"]
    assert first["text"] != second["text"]
    assert agent.advisor_context()["preferred_premium_budget"]["value"] == 1500
    firm = agent.reply("I can pay up to INR 1800 per month.")
    assert firm["state"]["premium_budget"]["value"] == 1800
    assert firm["state"]["preferred_premium_budget"]["value"] == 1500


@pytest.mark.parametrize("phrase", [
    "Are you thinking about 1500 a month for the quote?",
    "If I was thinking about 1500 a month, could we make it work?",
    "I was thinking about fifteen hundred a month ago.",
    "I was thinking about ten lakh of coverage.",
])
def test_a_question_hypothesis_or_coverage_is_not_a_preferred_premium(phrase):
    assert spending_target(phrase) is None


def test_lower_cover_request_does_not_make_up_an_unlisted_amount():
    agent = ConversationSession("rule", age=35, nlp_backend="nb")
    agent.reply("I need family health insurance with coverage of 10 lakh.")
    comparison = agent.reply("What would I give up if I chose 6 lakh coverage?")
    assert comparison["decision_reason"] == "compare_lower_cover"
    assert not comparison["facts"]
    assert comparison["state"]["coverage_target"] == 1_000_000
    assert comparison["validation"]["ok"]


def test_competing_offer_cannot_turn_into_an_unverified_discount():
    class Client:
        def complete(self, system, payload):
            return {"strategy": payload["strategy"], "text": "We can beat the written quote."}

    agent = ConversationSession("rule", "template", age=35, nlp_backend="nb")
    agent.reply("I need family health insurance with coverage of 10 lakh.")
    agent.generator.provider = "hybrid"
    agent.generator.client = Client()
    result = agent.reply("Another insurer offered me 5 lakh coverage. Can you match their price?")
    assert result["decision_reason"] == "compare_external_offer"
    assert result["generation_route"] == "llm_fallback"
    assert "unverified_concession" in result["llm_rejection_reasons"]
    assert "written quote" in result["text"].lower()
    assert result["state"]["coverage_target"] == 1_000_000
    assert result["validation"]["ok"]


def test_counteroffer_question_and_family_pause_do_not_advance_to_commitment():
    agent = ConversationSession("rule", age=35, nlp_backend="nb")
    agent.reply("I need family health insurance with coverage of 10 lakh.")
    agent.reply("I want to see the options.")
    payment = agent.reply("Can you do ₹1,500 per month?")
    assert payment["decision_reason"] == "no_verified_premium_quote"
    assert payment["state"]["premium_budget"] is None
    conditional = agent.reply("I am ready to buy as long as you can give me a better price.")
    assert conditional["action"] != "ASK_FOR_COMMITMENT"
    assert conditional["state"]["sales_stage"] != "COMMITMENT"
    pause = agent.reply("I need to talk to my spouse before deciding.")
    assert pause["decision_reason"] == "buyer_requested_pause"
    assert pause["action"] == "FOLLOW_UP" and not pause["closed"]
    assert agent.reply("Please stop.")["closed"]
