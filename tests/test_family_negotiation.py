import pytest

from src.conversation import ConversationSession
from src.family_negotiation import PRACTICE_CASE
from src.voice_runtime import voice_conversation
from tests.test_demo import demo_url, request


BUYER_TURNS = (
    "I need health insurance for my family.",
    "Yes, that's my main concern.",
    "Yes. I already have ₹5 lakh coverage, but I want ₹10 lakh.",
    "Yes, but what will it cost?",
    "₹2,400 is too expensive. My budget is ₹2,000.",
    "Maybe, but I want value for money.",
    "Yes, but another company is offering the same coverage for ₹1,800.",
    "Yes, but why should I choose your policy?",
    "Yes, I don't want unexpected expenses.",
    "But I already have employer-provided insurance.",
    "No, probably not.",
    "I still think ₹2,400 is high.",
    "Yes, that sounds reasonable.",
    "Yes, definitely.",
)


def practice(generator="template", case=PRACTICE_CASE, *, voice=False):
    constructor = voice_conversation if voice else ConversationSession
    return constructor(policy="rule", generator=generator, nlp_backend="nb", practice_scenario=case)


@pytest.mark.parametrize("route", ["text", "voice", "providers_unavailable"])
def test_full_practice_conversation_keeps_buyer_facts_and_never_submits(route, monkeypatch):
    agent = practice("openrouter" if route == "providers_unavailable" else "template", voice=route == "voice")
    if route == "providers_unavailable":
        from src.generation import HostedModelError

        def unavailable(*args, **kwargs):
            raise HostedModelError("openrouter_quota_exhausted", "Simulated daily limit")

        def backup_unavailable(*args, **kwargs):
            raise TimeoutError("Simulated Ollama outage")

        monkeypatch.setattr(agent.generator.client, "complete_openrouter", unavailable)
        monkeypatch.setattr(agent.generator.client.backup, "complete", backup_unavailable)
        agent.generator.client.backup.mode = "local"

    replies = [agent.reply(text) for text in BUYER_TURNS]
    assert all(reply["validation"]["ok"] and not reply["fallback_rephrased"] for reply in replies)
    assert all(reply["text"].count("?") <= 1 for reply in replies)
    assert replies[0]["asked_question"] == "protection_goal"
    assert replies[1]["state"]["family_negotiation"]["protection_goal"] == "unexpected_hospital_expenses"
    assert replies[2]["state"]["family_negotiation"]["current_cover"] == 500_000
    assert all(reply["state"]["coverage_target"] == 1_000_000 for reply in replies[2:])
    assert replies[3]["facts"][0]["monthly_inr"] == 2400
    assert all(reply["state"]["premium_budget"]["value"] == 2000 for reply in replies[4:])
    assert replies[4]["state"]["premium_budget"]["period"] == "monthly"
    assert "₹400" in replies[5]["text"]
    assert replies[6]["state"]["family_negotiation"]["competitor_offer"]["value"] == 1800
    assert replies[6]["facts"][0]["source"] == "buyer_reported_offer"
    assert replies[7]["facts"][0]["source"] == "illustration"
    assert "₹1 lakh" in replies[7]["text"] and "For illustration" in replies[7]["text"]
    assert replies[10]["state"]["family_negotiation"]["employer_continuation"] == "unconfirmed"
    assert replies[10]["decision_reason"] == "top_up_preview"
    assert replies[12]["decision_reason"] == "review_top_up"
    assert replies[12]["facts"][0]["monthly_inr"] == 1650
    assert replies[12]["facts"][0]["combined_cover_inr"] is None
    assert replies[13]["decision_reason"] == "review_pending_quote"
    assert not agent.closed and not agent.sandbox.application
    assert not agent.sandbox.ready_options(agent.advisor.review(agent.advisor_context()))


def test_competitor_amount_and_target_survive_same_turn_and_written_terms_can_be_compared():
    agent = practice(case=PRACTICE_CASE + "_written")
    for text in BUYER_TURNS[:4]:
        agent.reply(text)
    result = agent.reply("I still want 15 lakh cover, but another company is offering the same coverage for ₹1,800 per month.")
    assert result["state"]["coverage_target"] == 1_500_000
    assert result["decision_reason"] == "compare_written_offer"
    assert result["validation"]["ok"] and "20%" in result["text"] and "1,800" in result["text"]
    assert {fact["source"] for fact in result["facts"]} == {"sandbox_quote", "entered_written_quote"}


def test_verified_base_cover_and_explicit_application_permission_are_separate():
    agent = practice()
    agent.reply("I already have 5 lakh health cover, but I want 10 lakh total. My firm monthly budget is INR 2000.")
    agent.reply("Could we look at a super top-up?")
    uncertain = agent.reply("Yes, please.")
    assert uncertain["facts"][0]["combined_cover_inr"] is None
    assert agent.reply("I am ready to apply.")["decision_reason"] == "quote_review_needed"
    agent.advisor.save_policy({"document": "Fictional independent base wording",
                               "terms": {"cover": {"value": 500_000, "clause": "Section A"}},
                               "top_up_basis": {"clause": "Compatible family and expenses, section B", "independent": True}},
                              agent.advisor_context())
    agent.reply("Could we look at the super top-up?")
    written = agent.reply("Go ahead.")
    assert written["facts"][0]["combined_cover_inr"] == 1_000_000
    assert not agent.sandbox.ready_options(agent.advisor.review(agent.advisor_context()))
    assert agent.reply("I am ready to apply.")["decision_reason"] == "ready_for_confirmation"
    selected = written["facts"][0]["quote_id"]
    with pytest.raises(ValueError, match="permission"):
        agent.sandbox.submit(agent.advisor_context(), selected, False)
    agent.reply("Actually make that ₹1,300 per month.")
    assert not agent.sandbox.ready_options(agent.advisor.review(agent.advisor_context()))
    assert agent.sandbox.application is None
    agent.reply("Actually, make that ₹2,000 per month.")
    agent.reply("Could we look at the super top-up again?")
    agent.reply("Yes, proceed with the review.")
    assert agent.reply("I am ready to apply.")["decision_reason"] == "ready_for_confirmation"
    application = agent.sandbox.submit(agent.advisor_context(), selected, True)
    assert application["quote"]["coverage_basis"] == "supplemental"
    assert application["quote"]["combined_cover_inr"] == 1_000_000


def test_specific_objections_and_buyer_stop_are_respected():
    agent = practice()
    agent.reply("I need family health insurance. I want 10 lakh cover, and my firm monthly budget is 1200.")
    assert agent.reply("Could I look at the super top-up?")["decision_reason"] == "respect_firm_limit"
    claim = agent.reply("What if my claim is rejected? I don't trust insurance companies.")
    assert claim["decision_reason"] == "verify_claim" and claim["validation"]["ok"]
    discount = agent.reply("Can you give me a discount?")
    assert discount["decision_reason"] == "verify_discount" and not discount["facts"]
    pause = agent.reply("I need time to think. What will it cost?")
    assert pause["decision_reason"] == "buyer_requested_pause"
    assert agent.reply("No, I don't want to buy.")["closed"]


def test_phone_api_creates_the_fictional_practice_session(demo_url):
    session = request(demo_url + "/api/sessions", {"policy": "rule", "generator": "template", "nlp_backend": "nb",
                                                    "practice_scenario": PRACTICE_CASE})
    assert session["settings"]["practice_scenario"] == PRACTICE_CASE
    messages = f"{demo_url}/api/sessions/{session['id']}/messages"
    for index, text in enumerate(BUYER_TURNS[:4]):
        entry = request(messages, {"message": text, "request_id": f"practice-{index}"})
    assert entry["response"]["facts"][0]["monthly_inr"] == 2400
