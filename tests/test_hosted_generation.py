import io
import json
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError

import pytest

from demo_server import SessionStore
from src import generation


@pytest.fixture(autouse=True)
def isolated_hosted_environment(monkeypatch):
    for name in ("OPENAI_API_KEY", "OLLAMA_API_KEY", "INSURANCE_HOSTED_API_KEY", "INSURANCE_HOSTED_PROVIDER",
                 "INSURANCE_HOSTED_URL", "INSURANCE_HOSTED_MODEL", "INSURANCE_HOSTED_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)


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
