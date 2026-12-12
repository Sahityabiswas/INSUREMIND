import io
import json
from email.message import Message
from http.client import IncompleteRead
from threading import Event
from urllib.error import HTTPError, URLError
import wave

import pytest

from demo_server import SessionStore
from src import generation, ollama_backup, openrouter_audio, speech
from src.openrouter_models import FISH_S3, HEYGEN, LIGHTNING, MUSE, SUPER, TRANSCRIBE, ModelRouting, bounded_provider_call
from src.conversation import ConversationSession
from tests.test_sandbox_sales import OPENING, QUOTE_REVIEW


@pytest.fixture(autouse=True)
def isolated_hosted_environment(monkeypatch, tmp_path):
    for name in ("OPENAI_API_KEY", "OLLAMA_API_KEY", "INSURANCE_HOSTED_API_KEY", "INSURANCE_HOSTED_PROVIDER",
                 "INSURANCE_HOSTED_URL", "INSURANCE_HOSTED_MODEL", "INSURANCE_HOSTED_TIMEOUT", "OPENROUTER_API_KEY",
                 "INSUREMIND_OLLAMA_BACKUP", "INSUREMIND_OLLAMA_RELAY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(generation, "OPENROUTER_KEY_FILE", tmp_path / "openrouter-api-key")
    monkeypatch.setattr(generation, "OPENROUTER_ROUTING", ModelRouting())


def test_openrouter_has_its_own_model_endpoint_and_credentials(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "other-provider-test-key")
    monkeypatch.setenv("INSURANCE_HOSTED_URL", "https://provider.example/v1/chat/completions")
    assert generation.OpenRouterClient().status()["issue"] == "hosted_key_missing"
    generation.OPENROUTER_KEY_FILE.write_text("test-file-key", encoding="utf-8")
    status = generation.OpenRouterClient().status()
    assert status["configured"] and status["routing"] == "auto" and status["model"] == LIGHTNING
    assert MUSE in status["conversation_models"] and status["catalog"]["transcription"]
    assert all(model.endswith(":free") for models in status["catalog"].values() for model in models)
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    buyer_text = "I need health insurance for my family."

    def complete(request, *, timeout):
        assert request.full_url == "https://openrouter.ai/api/v1/chat/completions"
        assert request.get_header("Authorization") == "Bearer router-test-key"
        assert 1 <= timeout <= 8
        body = json.loads(request.data)
        assert body["model"] == LIGHTNING
        assert body["provider"]["max_price"] == {"prompt": 0, "completion": 0}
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
    assert result["openrouter_model"] == LIGHTNING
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
        assert 1 <= timeout <= 8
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
    assert len(result["openrouter_attempts"]) == 2
    assert "monthly or annual" in result["text"] and result["validation"]["ok"]


def test_openrouter_switches_models_in_the_same_turn_and_skips_a_cooling_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    requests = []
    second_turn = "Checking the written terms helps avoid surprises later."

    def complete(request, *, timeout):
        body = json.loads(request.data)
        requests.append(body["model"])
        if len(requests) == 1:
            assert body["reasoning"] == {"effort": "none"}
            raise HTTPError(request.full_url, 429, "Too Many Requests", {}, io.BytesIO())
        assert body["reasoning"] == {"effort": "none"}
        text = ("Reviewing your priorities first makes the comparison more useful. I can guarantee you approval."
                if len(requests) == 2 else second_turn)
        return io.BytesIO(json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": text}}]}).encode())

    monkeypatch.setattr(generation, "open_hosted", complete)
    engine = generation.ResponseGenerator("openrouter", sales_phrases=True)
    first = engine.generate("DISCOVER_NEEDS", {})
    assert requests == [LIGHTNING, SUPER]
    assert first["openrouter_model"] == SUPER and first["validation"]["ok"]
    assert [attempt["reason"] for attempt in first["openrouter_attempts"]] == ["hosted_rate_limited", "accepted"]
    assert "guarantee" not in first["text"]
    later = engine.generate("BUILD_TRUST", {}, [first["text"]])
    assert requests[-1] == SUPER
    assert later["source"] == "openrouter" and later["text"].startswith(second_turn)


def test_openrouter_retries_rejected_wording_with_a_comparison_model(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    requests = []

    def complete(request, *, timeout):
        body = json.loads(request.data)
        requests.append(body["model"])
        if body["model"] == MUSE:
            assert body["reasoning"] == {"effort": "low", "exclude": True}
            assert body["max_tokens"] > 96
        text = ("This plan includes guaranteed approval." if len(requests) == 1 else
                "Checking the same terms makes the comparison worthwhile.")
        return io.BytesIO(json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": text}}]}).encode())

    monkeypatch.setattr(generation, "open_hosted", complete)
    result = generation.ResponseGenerator("openrouter", sales_phrases=True).generate("COMPARE_OPTIONS", {})
    assert requests == [SUPER, MUSE]
    assert result["openrouter_model"] == MUSE
    assert [attempt["reason"] for attempt in result["openrouter_attempts"]] == ["reply_rejected", "accepted"]
    assert "guaranteed approval" not in result["text"] and result["validation"]["ok"]


def test_openrouter_shared_free_quota_stops_multiple_requests(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    calls = []

    def complete(request, *, timeout):
        calls.append(request.full_url)
        raise HTTPError(request.full_url, 429, "Too Many Requests", {},
                        io.BytesIO(b'{"error":{"message":"Rate limit exceeded: free-models-per-day."}}'))

    monkeypatch.setattr(generation, "open_hosted", complete)
    engine = generation.ResponseGenerator("openrouter", sales_phrases=True)
    for _ in range(2):
        assert engine.generate("DISCOVER_NEEDS", {})["generation_reason"] == "openrouter_quota_exhausted"
    assert len(calls) == 1


def test_openrouter_quota_switches_to_ollama_and_keeps_the_verified_budget_reply(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    monkeypatch.setenv("INSUREMIND_OLLAMA_BACKUP", "1")
    calls = []

    def rate_limit(request, *, timeout):
        raise HTTPError(request.full_url, 429, "Too Many Requests", {},
                        io.BytesIO(b'{"error":{"message":"Rate limit exceeded: free-models-per-day."}}'))

    def local(context):
        calls.append(context)
        return {"text": "Your starting amount gives us a useful point of comparison.", "model": "llama3.2:3b"}

    monkeypatch.setattr(generation, "open_hosted", rate_limit)
    monkeypatch.setattr(ollama_backup, "local_wording", local)
    agent = ConversationSession("rule", "openrouter", nlp_backend="nb")
    result = agent.reply("I was thinking about fifteen hundred a month.")
    assert result["source"] == "ollama" and result["generation_reason"] == "ollama_backup_reply"
    assert result["ollama_backup"]["primary_reason"] == "openrouter_quota_exhausted"
    assert result["ollama_backup"]["model"] == "llama3.2:3b"
    assert result["validation"]["ok"] and "1,500 a month" in result["text"]
    assert calls and set(calls[0]) == {"strategy", "step"} and "1500" not in json.dumps(calls)
    assert not agent.reply("Please stop. I am not interested.")["llm_attempted"]
    assert len(calls) == 1


def test_invalid_ollama_backup_wording_leaves_the_verified_reply_available(monkeypatch):
    monkeypatch.setenv("INSUREMIND_OLLAMA_BACKUP", "1")
    monkeypatch.setattr(ollama_backup, "local_wording", lambda context: {
        "text": "Your premium is 500 rupees.", "model": "llama3.2:3b"})
    result = ConversationSession("rule", "openrouter", nlp_backend="nb").reply(
        "I was thinking about fifteen hundred a month.")
    assert result["source"] == "template" and result["ollama_backup"]["status"] == "reply_rejected"
    assert "500 rupees" not in result["text"] and result["validation"]["ok"]

def test_openrouter_cooldown_expires():
    now = [100]
    router = ModelRouting(clock=lambda: now[0])
    router.record(LIGHTNING, "hosted_rate_limited", 0.1)
    assert router.candidates((LIGHTNING, MUSE)) == (MUSE,)
    now[0] += 61
    assert router.candidates((LIGHTNING, MUSE)) == (LIGHTNING, MUSE)


def test_openrouter_provider_deadline_bounds_a_slow_response():
    release = Event()
    try:
        with pytest.raises(TimeoutError, match="response deadline"):
            bounded_provider_call(release.wait, 0.05)
    finally:
        release.set()


def test_openrouter_speech_switches_providers_and_preserves_wav(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    models = []

    def open_audio(request, *, timeout):
        assert request.full_url == "https://openrouter.ai/api/v1/audio/speech"
        data = json.loads(request.data)
        models.append(data["model"])
        assert data["response_format"] == "pcm"
        if len(models) == 1:
            raise HTTPError(request.full_url, 503, "Busy", {}, io.BytesIO())
        assert data["voice"] == "nadine"
        result = io.BytesIO(b"\x01\x00" * 441)
        result.headers = Message()
        result.headers["Content-Type"] = "audio/pcm;rate=44100;channels=1"
        return result

    monkeypatch.setattr(openrouter_audio, "open_hosted", open_audio)
    output = tmp_path / "voice.wav"
    assert openrouter_audio.OpenRouterTTS(local=None).synthesize("Checking the terms helps.", output) == str(output)
    assert models == [FISH_S3, HEYGEN]
    with wave.open(str(output), "rb") as result:
        assert result.getframerate() == 44100 and result.getnframes() == 441


def test_openrouter_transcription_fallback_requires_review_and_confirmation(monkeypatch, tmp_path):
    monkeypatch.setenv("INSUREMIND_OPENROUTER_TRANSCRIPTION", "1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    calls = []

    class UnclearRecording:
        def __init__(self, *_args, **_kwargs):
            pass

        def reply_audio(self, *_args, **_kwargs):
            return {"accepted": False, "transcript": None, "response": None, "spoken_text": "Please repeat.",
                    "timing": {"asr_seconds": 0.1, "asr_and_response_seconds": 0.11, "total_seconds": 0.12}}

    def open_audio(request, *, timeout):
        assert request.full_url == "https://openrouter.ai/api/v1/audio/transcriptions"
        body = json.loads(request.data)
        assert body["model"] == TRANSCRIBE and body["input_audio"]["format"] == "wav"
        calls.append(body)
        return io.BytesIO(b'{"text":"My budget is fifteen hundred rupees per month."}')

    monkeypatch.setattr(speech, "VoiceSession", UnclearRecording)
    monkeypatch.setattr(openrouter_audio, "open_hosted", open_audio)
    store = SessionStore()
    store.asr = object()
    session = store.create({"pipeline": "voice", "policy": "rule", "generator": "template", "nlp_backend": "nb"})
    audio = tmp_path / "input.wav"
    speech.write_wav(audio, b"\0" * 3200)
    direct = store.reply_audio(session["id"], audio.read_bytes(), "direct")
    assert direct["transcript"] is None and not calls
    draft = store.reply_audio(session["id"], audio.read_bytes(), "draft", review=True)
    assert len(calls) == 1 and draft["review_reason"] == "hosted_transcription"
    assert draft["entry"] is None and draft["response"] is None and not draft["accepted"]
    assert draft["transcript"]["model"] == TRANSCRIBE and draft["transcript"]["confidence"] is None
    entry = store.reply(session["id"], {"message": draft["draft_text"], "request_id": "confirmed",
                                        "transcript_request_id": "draft"})
    assert entry["turn"] == 1 and entry["voice"]["reviewed"]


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
