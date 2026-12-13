import io
import json

import pytest

from src.conversation import ConversationSession
from src.generation import OllamaClient, ResponseGenerator, validate_response
from src.nlp import live_cues


@pytest.mark.parametrize("policy", ["ppo", "rule"])
def test_reported_three_turn_sequence(policy):
    session = ConversationSession(policy, "template", profile="FAMILY_ORIENTED", age=35, budget="low")
    first = session.reply("I need health insurance for my family.")
    assert first["understanding"]["intent"] == "PRODUCT_INQUIRY"
    assert first["understanding"]["objection"] == "NONE"
    assert first["action"] in ("ASK_CLARIFYING_QUESTION", "DISCOVER_COVERAGE_GAP")
    assert first["decision_reason"] == "initial_discovery_mask"
    assert "?" in first["text"] and first["validation"]["ok"]
    amount = session.reply("around 250000")
    assert amount["action"] == "ASK_CLARIFYING_QUESTION"
    assert amount["decision_source"] == "conversation_guard"
    assert amount["state"]["amount_context"] == {"value": 250000, "kind": "unknown", "period": "unknown"}
    assert amount["state"]["budget"] == "low"
    assert "coverage" in amount["text"] and "budget" in amount["text"]
    payment = session.reply("what will be my payment")
    assert payment["decision_reason"] == "no_verified_premium_quote"
    assert payment["understanding"]["objection"] == "NONE"
    assert "cannot calculate" in payment["text"]
    assert "quote" in payment["text"] and "rupee" in payment["text"]
    assert payment["validation"]["ok"] and payment["text"] != amount["text"]
    assert not payment["closed"]


def test_amount_clarification_does_not_guess_a_budget_band():
    session = ConversationSession("rule", "template", age=35, budget="low")
    session.reply("I need family health insurance.")
    session.reply("about 2.5 lakh")
    clarified = session.reply("coverage")
    assert clarified["state"]["amount_context"]["kind"] == "coverage"
    assert clarified["state"]["amount_context"]["value"] == 250000
    assert clarified["state"]["coverage_target"] == 250000
    assert clarified["state"]["budget"] == "low"
    stop = session.reply("Please stop. I am not interested.")
    assert stop["action"] == "RESPECT_REJECTION" and stop["closed"]


def test_buyer_question_can_interrupt_an_unresolved_amount_and_override_policy():
    session = ConversationSession("rule", "template", age=35, budget="mid")
    session.reply("I need family health insurance.")
    session.reply("Around 250000")
    answer = session.reply("What does the waiting period mean for coverage?")
    assert answer["decision_source"] == "buyer_request" and answer["decision_reason"] == "waiting_period"
    assert answer["state"]["amount_context"]["kind"] == "unknown"
    assert "before a specific benefit starts" in answer["text"]
    assert answer["validation"]["ok"]


def test_buyer_can_compare_eligible_catalogue_options_directly():
    session = ConversationSession("ppo", "template", age=35, budget="mid")
    result = session.reply("I want family health insurance. Can you compare the options?")
    assert result["action"] == "COMPARE_OPTIONS" and result["decision_source"] == "buyer_request"
    assert [fact["product_id"] for fact in result["facts"]] == ["HLTH-5L", "HLTH-10L"]
    assert "₹5 lakh" in result["text"] and "₹10 lakh" in result["text"]
    assert "pre-existing conditions during the first two years" in result["text"]
    assert "HLTH-5L" not in result["text"] and "<2y" not in result["text"]
    existing = session.reply("What is the waiting period on my current policy?")
    assert existing["decision_reason"] == "existing_policy_terms" and not existing["facts"]
    assert "written terms of your current policy" in existing["text"]


def test_family_premium_question_returns_a_simulated_example_then_uses_household():
    session = ConversationSession("rule", "template", nlp_backend="nb")
    example = session.reply("I need family health insurance. How much would 10 lakh cover cost per month?")
    assert example["decision_reason"] == "estimate_premium" and example["asked_question"] == "household"
    assert "For example" in example["text"] and "₹10 lakh" in example["text"]
    assert example["validation"]["ok"] and not example["fallback_rephrased"]
    assert session.reply("Two adults and one child")["asked_question"] == "eldest_age"
    priced = session.reply("40")
    assert priced["decision_reason"] == "estimate_premium" and priced["asked_question"] is None
    assert "For your household" in priced["text"] and priced["validation"]["ok"]
    assert [item["monthly_inr"] for item in priced["facts"]] == [1440, 1860]
    assert [item["annual_inr"] for item in priced["facts"]] == [17280, 22320]
    assert all(item["source"] == "sandbox_estimate" for item in priced["facts"])
    assert not session.advisor.has_quotes and session.premium_budget is None
    terms = session.reply("What is covered?")
    assert terms["decision_reason"] == "explain_family_cover" and terms["validation"]["ok"]
    assert "₹10 lakh" in terms["text"] and "single private room" in terms["text"]
    assert "36 months for pre-existing conditions" in terms["text"]


def test_real_family_approval_is_not_suppressed():
    session = ConversationSession("rule", "template", age=35, budget="low")
    response = session.reply("I need family health insurance but must discuss with my family.")
    assert response["understanding"]["objection"] == "NEED_FAMILY_APPROVAL"
    assert response["action"] == "FOLLOW_UP"


@pytest.mark.parametrize("text,amount", [("around 250000", 250000), ("about 2.5 lakh", 250000),
                                         ("INR 2,50,000", 250000), ("I am 35", None), ("what is my payment", None)])
def test_live_amount_cues(text, amount):
    assert live_cues(text)["amount"] == amount


def test_buyer_role_and_echo_are_rejected_with_diagnostics():
    class BuyerClient:
        def complete(self, system, payload):
            assert "insurance adviser, not the buyer" in system
            return {"strategy": payload["strategy"], "text": "I need health insurance for my family. Can you help me find a plan that fits our budget?"}

    response = ResponseGenerator("ollama", BuyerClient()).generate("ASK_CLARIFYING_QUESTION", {},
        customer_text="I need health insurance for my family.")
    assert response["source"] == "template" and response["llm_rejected"]
    assert "buyer_role" in response["llm_rejection_reasons"]
    assert "customer_echo" in response["llm_rejection_reasons"]
    assert response["validation"]["ok"]
    assert validate_response("I can help you review the documented terms.", [])["ok"]


def test_fallback_does_not_repeat_recent_product_response():
    generator = ResponseGenerator("template")
    history = []
    for _ in range(15):
        response = generator.generate("PERSONALIZE", {"need": "FAMILY_HEALTH", "budget": "low", "age": 35}, history)
        assert response["text"] not in history[-5:]
        assert response["validation"]["ok"]
        history.append(response["text"])


def test_payment_guard_rejects_missing_price_limitation():
    class BadPriceClient:
        def complete(self, system, payload):
            return {"strategy": payload["strategy"], "text": "The premium is low and you should proceed."}

    response = ResponseGenerator("ollama", BadPriceClient()).generate("AFFORDABILITY_FRAMING",
        {"need": "FAMILY_HEALTH", "budget": "low", "age": 35, "dialogue_task": "explain_payment"})
    assert "missing_price_limitation" in response["llm_rejection_reasons"]
    assert "cannot calculate" in response["text"] and response["validation"]["ok"]
    numeric = validate_response("No verified quote exists, but your payment is 65 per month.",
        [{"eligibility": "age 18-65"}], task="explain_payment")
    assert "unverified_payment_amount" in numeric["task_violations"] and not numeric["ok"]


def test_supplied_amount_is_allowed_only_for_clarification_not_a_quote():
    for value in ("250000", "250,000", "2,50,000"):
        check = validate_response(f"Does your amount of {value} mean coverage or your premium budget?", [],
            task="clarify_amount", clarification_amount=250000)
        assert check["ok"]
    for quote_text in ("Your premium is 250000.", "Your payment is about \u20b9250000.", "You will pay INR 250000."):
        invented = validate_response(quote_text + " Is that coverage or your budget?", [],
            task="clarify_amount", clarification_amount=250000)
        assert "assumed_payment_quote" in invented["task_violations"] and not invented["ok"]
    wrong_value = validate_response("Does your amount of 350000 mean coverage or premium budget?", [],
        task="clarify_amount", clarification_amount=250000)
    assert not wrong_value["ok"] and wrong_value["unsupported"]
    quote = validate_response("Your monthly payment is 250000.", [], task="explain_payment", clarification_amount=250000)
    assert not quote["ok"]


def test_ollama_uses_roles_and_schema_without_breaking_direct_policy(monkeypatch):
    from src import generation
    requests = []

    def fake_open(request, timeout):
        body = json.loads(request.data)
        requests.append(body)
        content = {"strategy": "CLARIFYING_QUESTION", "text": "What coverage do you need?"} if isinstance(body["format"], dict) else {"action": "DISCOVER_NEEDS"}
        return io.StringIO(json.dumps({"message": {"content": json.dumps(content)}, "done_reason": "stop"}))

    monkeypatch.setattr(generation, "urlopen", fake_open)
    client = OllamaClient("llama3.2:3b")
    client.complete("You are an adviser", {"strategy": "CLARIFYING_QUESTION", "customer_text": "around 250000",
        "dialogue": [{"customer": "I need insurance", "agent": "How much cover?"}], "context": {"need": "FAMILY_HEALTH"}})
    first = requests[0]
    assert [message["role"] for message in first["messages"]] == ["system", "user", "assistant", "user"]
    assert first["messages"][-1]["content"] == "around 250000"
    assert first["format"]["properties"]["strategy"]["enum"] == ["CLARIFYING_QUESTION"]
    assert first["options"]["num_predict"] == 160 and first["options"]["num_ctx"] == 2048
    result = client.complete("Choose an action", {"allowed_actions": ["DISCOVER_NEEDS"]})
    assert requests[1]["format"] == "json" and result["action"] == "DISCOVER_NEEDS"
