import io
import json
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError

import pytest

from demo_server import SessionStore
from src import generation
from src.conversation import ConversationSession
from tests.test_sandbox_sales import OPENING, QUOTE_REVIEW


@pytest.fixture(autouse=True)
def isolated_hosted_environment(monkeypatch, tmp_path):
    for name in ("OPENAI_API_KEY", "OLLAMA_API_KEY", "INSURANCE_HOSTED_API_KEY", "INSURANCE_HOSTED_PROVIDER",
                 "INSURANCE_HOSTED_URL", "INSURANCE_HOSTED_MODEL", "INSURANCE_HOSTED_TIMEOUT", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(generation, "OPENROUTER_KEY_FILE", tmp_path / "openrouter-api-key")


def test_openrouter_has_its_own_model_endpoint_and_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "other-provider-test-key")
    monkeypatch.setenv("INSURANCE_HOSTED_URL", "https://provider.example/v1/chat/completions")
    assert generation.OpenRouterClient().status()["issue"] == "hosted_key_missing"
    generation.OPENROUTER_KEY_FILE.write_text("test-file-key", encoding="utf-8")
    assert generation.OpenRouterClient().status() == {
        "configured": True, "model": "nvidia/nemotron-3.5-lightning:free",
        "provider": "openrouter", "issue": None,
    }
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    buyer_text = "I need health insurance for my family."

    def complete(request, *, timeout):
        assert request.full_url == "https://openrouter.ai/api/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer router-test-key"
        assert timeout == 20
        body = json.loads(request.data)
        assert body["model"] == "nvidia/nemotron-3.5-lightning:free"
        assert "response_format" not in body
        assert len(body["messages"]) == 2
        assert buyer_text not in request.data.decode()
        assert set(json.loads(body["messages"][1]["content"])) == {"strategy", "step"}
        return io.BytesIO(json.dumps({
            "choices": [{"finish_reason": "stop", "message": {
                "content": "Starting with your coverage goal makes the comparison easier."}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        }).encode())

    monkeypatch.setattr(generation, "open_hosted", complete)
    store = SessionStore()
    session = store.create({"generator": "openrouter", "nlp_backend": "nb"})
    result = store.reply(session["id"], {"message": buyer_text, "request_id": "w1"})["response"]
    assert result["source"] == "openrouter" and result["generation_reason"] == "openrouter_model_reply"
    assert result["openrouter_framing"] and result["validation"]["ok"] and result["llm_metrics"]["total_tokens"] == 30
    assert result["text"].startswith("Starting with your coverage goal makes the comparison easier.")
    assert "router-test-key" not in json.dumps(result)


def test_openrouter_stays_active_through_quote_review_and_negotiation(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    calls = []
    wording = iter((
        "Knowing your priorities helps narrow the options.",
        "It helps to review each quote using the same criteria.",
        "Considering what you might pay out of pocket makes the comparison clearer.",
    ))

    def complete(request, *, timeout):
        assert timeout == 20
        body = json.loads(request.data)
        assert len(body["messages"]) == 2
        context = json.loads(body["messages"][1]["content"])
        assert set(context) <= {"strategy", "step", "concern"}
        for private in (OPENING, QUOTE_REVIEW, "2000", "The monthly payment worries me"):
            assert private not in request.data.decode()
        calls.append(context)
        return io.BytesIO(json.dumps({"choices": [{"finish_reason": "stop",
                                                    "message": {"content": next(wording)}}]}).encode())

    monkeypatch.setattr(generation, "open_hosted", complete)
    session = ConversationSession("rule", "openrouter", nlp_backend="nb", strategic_negotiation=True)
    assert session.reply(OPENING)["source"] == "openrouter"
    session.sandbox.request_quotes(session.advisor_context())
    reviewed = session.reply(QUOTE_REVIEW)
    assert reviewed["source"] == "openrouter" and reviewed["facts"] and reviewed["validation"]["ok"]
    result = session.reply("The monthly payment worries me and I am worried about a high deductible.")
    assert len(calls) == 3
    assert calls[-1]["concern"] == "deductible" and calls[-1]["step"] == "deductible limit"
    assert result["decision_source"] == "negotiation_rules"
    assert result["asked_question"] == "deductible_limit"
    assert result["source"] == "openrouter" and result["openrouter_framing"]
    assert result["validation"]["ok"]
    assert "highest annual deductible" in result["text"]
    pause = session.reply("I need time to think.")
    assert not pause["llm_attempted"]
    stop = session.reply("Please stop. I am not interested.")
    assert stop["closed"] and not stop["llm_attempted"]
    assert len(calls) == 3


@pytest.mark.parametrize("wording", [
    "Your premium is 500 rupees.",
    "I see you have existing home and auto coverage.",
    "How much would you like to spend?",
])
def test_openrouter_rejects_unverified_wording(monkeypatch, wording):
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    body = {"choices": [{"finish_reason": "stop", "message": {"content": wording}}]}
    monkeypatch.setattr(generation, "open_hosted", lambda *args, **kwargs: io.BytesIO(json.dumps(body).encode()))
    engine = generation.ResponseGenerator("openrouter", sales_phrases=True)
    result = engine.generate("DISCOVER_NEEDS", {})
    assert result["generation_route"] == "llm_fallback"
    assert result["generation_reason"] == "reply_rejected" and result["validation"]["ok"]
    assert "unverified_openrouter_wording" in result["llm_rejection_reasons"]
    assert wording not in result["text"]


def test_openrouter_rate_limit_leaves_verified_budget_step_available(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")

    def rate_limited(request, *, timeout):
        raise HTTPError(request.full_url, 429, "Too Many Requests", {}, io.BytesIO())

    monkeypatch.setattr(generation, "open_hosted", rate_limited)
    result = generation.ResponseGenerator("openrouter", sales_phrases=True).generate(
        "ASK_CLARIFYING_QUESTION", {"dialogue_task": "budget_ceiling",
                                   "premium_budget": {"value": 1500, "period": "unknown"}})
    assert result["llm_attempted"] and result["generation_route"] == "llm_fallback"
    assert result["generation_reason"] == "hosted_rate_limited"
    assert "monthly or annual" in result["text"] and result["validation"]["ok"]


def test_hosted_buyer_conversation_checks_replies_and_keeps_fixed_turns_local(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-credential")
    replies = {
        "I need health insurance for my family.": "How much health cover would you like for your family?",
        "I already have a 5 lakh family health insurance policy.": "What would you like your current policy to protect better?",
        "Can you compare the eligible health insurance options?": "HLTH-5L and HLTH-10L offer different coverage amounts.",
        "What does the waiting period mean?": "A waiting period is the time before a specific benefit starts.",
        "This sounds too expensive. How should I compare the coverage?": "Compare the benefits you need and weigh them against each premium band.",
    }
    calls = []

    def complete(request, *, timeout):
        assert request.full_url == generation.OPENAI_CHAT_URL
        assert request.get_header("Authorization") == "Bearer test-only-credential"
        assert timeout == 20
        body = json.loads(request.data)
        assert body["model"] == generation.DEFAULT_HOSTED_MODEL
        assert body["store"] is False
        assert body["response_format"]["json_schema"]["schema"]["required"] == ["text"]
        buyer = body["messages"][-1]["content"]
        if calls:
            assert calls[-1] in [message["content"] for message in body["messages"][:-1]]
        calls.append(buyer)
        return io.BytesIO(json.dumps({
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"text": replies[buyer]})}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
        }).encode())

    monkeypatch.setattr(generation, "open_hosted", complete)
    store = SessionStore()
    session = store.create({"generator": "hosted", "nlp_backend": "nb", "age": 35, "budget": "mid"})
    assert generation.HostedClient().status() == {
        "configured": True, "model": generation.DEFAULT_HOSTED_MODEL, "issue": None, "provider": "chat-completions",
    }
    prompts = [*replies, "What will my monthly payment be?", "I need to think about it.", "Please stop."]
    responses = [store.reply(session["id"], {"message": buyer, "request_id": str(index)})["response"]
                 for index, buyer in enumerate(prompts)]
    assert calls == list(replies)
    assert [reply["source"] for reply in responses] == ["hosted"] * 5 + ["template"] * 3
    assert all(reply["validation"]["ok"] for reply in responses)
    assert responses[-1]["closed"]
    assert responses[0]["llm_metrics"]["total_tokens"] == 30
    assert "test-only-credential" not in json.dumps(responses)


def test_hosted_settings_do_not_send_openai_key_to_another_endpoint(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-credential")
    monkeypatch.setenv("INSURANCE_HOSTED_URL", "https://provider.example/v1/chat/completions")
    monkeypatch.setenv("INSURANCE_HOSTED_MODEL", "test-model")
    client = generation.HostedClient()
    assert client.status()["issue"] == "hosted_key_missing"
    monkeypatch.setenv("INSURANCE_HOSTED_API_KEY", "independent-test-credential")
    assert generation.HostedClient().status()["configured"]
    monkeypatch.setenv("INSURANCE_HOSTED_URL", "http://provider.example/v1/chat/completions")
    assert generation.HostedClient().status()["issue"] == "hosted_settings_invalid"


def test_ollama_cloud_uses_native_text_and_local_reply_checks(monkeypatch):
    monkeypatch.setenv("INSURANCE_HOSTED_PROVIDER", "ollama-cloud")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-test-credential")
    assert generation.HostedClient().status()["issue"] == "hosted_key_missing"
    monkeypatch.setenv("OLLAMA_API_KEY", "ollama-test-credential")
    replies = iter(["What would you like your insurance to cover?", "Your premium is 500 rupees."])

    def complete(request, *, timeout):
        assert request.full_url == generation.OLLAMA_CLOUD_CHAT_URL
        assert request.get_header("Authorization") == "Bearer ollama-test-credential"
        body = json.loads(request.data)
        assert body["model"] == generation.DEFAULT_OLLAMA_CLOUD_MODEL
        assert body["stream"] is False and body["think"] is False
        assert "format" not in body and "response_format" not in body
        assert "plain text" in body["messages"][0]["content"]
        return io.BytesIO(json.dumps({"message": {"content": next(replies)}, "done": True,
                                      "prompt_eval_count": 22, "eval_count": 11}).encode())

    monkeypatch.setattr(generation, "open_hosted", complete)
    engine = generation.ResponseGenerator("hosted", sales_phrases=True)
    result = engine.generate("DISCOVER_NEEDS", {})
    assert engine.client.status()["provider"] == "ollama-cloud"
    assert result["source"] == "hosted" and result["validation"]["ok"]
    assert result["llm_metrics"]["total_tokens"] == 33
    rejected = engine.generate("DISCOVER_NEEDS", {})
    assert rejected["generation_reason"] == "reply_rejected" and rejected["validation"]["ok"]
    assert "assumed_payment_quote" in rejected["llm_rejection_reasons"]
    monkeypatch.setenv("INSURANCE_HOSTED_URL", "https://provider.example/v1/chat/completions")
    assert generation.HostedClient().status()["issue"] == "hosted_settings_invalid"


@pytest.mark.parametrize(("error", "reason"), [
    (HTTPError(generation.OPENAI_CHAT_URL, 401, "internal detail", {}, None), "hosted_auth_failed"),
    (HTTPError(generation.OPENAI_CHAT_URL, 402, "internal detail", {}, None), "hosted_credits_required"),
    (HTTPError(generation.OPENAI_CHAT_URL, 429, "internal detail", {}, None), "hosted_rate_limited"),
    (URLError(TimeoutError("internal detail")), "model_timed_out"),
    (IncompleteRead(b"internal detail"), "model_unavailable"),
])
def test_hosted_failures_use_a_checked_template_without_provider_details(monkeypatch, error, reason):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-credential")

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(generation, "open_hosted", fail)
    result = generation.ResponseGenerator("hosted", sales_phrases=True).generate("DISCOVER_NEEDS", {})
    assert result["generation_route"] == "llm_fallback"
    assert result["generation_reason"] == reason
    assert result["validation"]["ok"]
    assert "internal detail" not in result["llm_error_detail"]


def test_hosted_generated_price_still_requires_verified_facts(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-credential")
    reply = {"choices": [{"finish_reason": "stop", "message": {"content": '{"text":"Your premium is 500 rupees."}'}}]}
    monkeypatch.setattr(generation, "open_hosted", lambda *args, **kwargs: io.BytesIO(json.dumps(reply).encode()))
    result = generation.ResponseGenerator("hosted", sales_phrases=True).generate("DISCOVER_NEEDS", {})
    assert result["generation_route"] == "llm_fallback"
    assert result["generation_reason"] == "reply_rejected"
    assert result["validation"]["ok"]
    assert "assumed_payment_quote" in result["llm_rejection_reasons"]
