from dataclasses import replace
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import json

import pytest

from src.conversation import ConversationSession
from src.speech import Transcript, VoiceSession, write_wav
from src.voice_turns import amount_checks, spoken_response
from tests.test_demo import demo_url, request


def transcript(raw, normalized=None, weak=(), confidence=0.96):
    tokens = raw.split()
    return Transcript(raw, normalized or raw, confidence, 2.0, 0.02, "fixture",
                      word_confidences=tuple(0.50 if index in weak else 0.96 for index in range(len(tokens))))


class ScriptedASR:
    def __init__(self, *inputs):
        self.inputs = iter(inputs)

    def transcribe(self, path):
        return next(self.inputs)


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setattr("src.acoustic_emotion.analyze_audio", lambda path, **kwargs: {"status": "insufficient_audio"})
    path = tmp_path / "buyer.wav"
    write_wav(path, b"\0\0" * 16000)
    return path, tmp_path / "agent.wav"


def test_low_scoring_amount_survives_spoken_number_normalization():
    recognized = transcript("my budget is two thousand per month", "my budget is 2000 per month", weak=(3,))
    check, = amount_checks(recognized)
    assert check["field"] == "premium_budget" and check["issue"] == "amount"
    assert check["value"] == 2000 and check["period"] == "monthly"
    confident = replace(recognized, word_confidences=(0.93,) * 7)
    assert not amount_checks(confident)
    informal, = amount_checks(transcript("I can spend 2000"))
    assert informal["field"] == "premium_budget" and informal["issue"] == "payment_period"


def test_unclear_starting_budget_is_confirmed_as_a_preference(paths):
    incoming, outgoing = paths
    casual = transcript("I was thinking about fifteen hundred a month.",
                        "I was thinking about 1500 a month.", weak=(4, 5))
    agent = ConversationSession("rule", nlp_backend="nb")
    voice = VoiceSession(agent, ScriptedASR(casual, transcript("Yes.")), None)
    draft = voice.reply_audio(incoming, outgoing)
    assert draft["clarification"]["field"] == "premium_target"
    assert "starting budget" in draft["clarification"]["prompt"]
    assert agent.turn == 0
    confirmed = voice.reply_audio(incoming, outgoing, prior_review=draft)
    response = confirmed["response"]
    assert response["state"]["preferred_premium_budget"]["value"] == 1500
    assert response["state"]["premium_budget"] is None
    assert response["validation"]["ok"] and agent.turn == 1


def test_spoken_correction_preserves_other_information_and_creates_one_turn(paths):
    first = "I need family health insurance with ten lakh cover and my budget is two thousand per month"
    normalized = "I need family health insurance with 10 lakh cover and my budget is 2000 per month"
    session = ConversationSession("rule", "template", nlp_backend="nb")
    voice = VoiceSession(session, ScriptedASR(
        transcript(first, normalized, weak=(13,)), transcript("no eighteen hundred per month", "no 1800 per month")), None)
    pending = voice.reply_audio(*paths)
    assert pending["review"] and pending["review_reason"] == "critical_amount"
    assert pending["clarification"]["prompt"].endswith("for the premium limit?")
    assert session.turn == 0
    result = voice.reply_audio(*paths, prior_review=pending)
    assert result["accepted"] and result["confirmed_audio_fields"] == ["premium_budget"]
    assert result["response"]["state"]["coverage_target"] == 1_000_000
    assert result["response"]["state"]["premium_budget"]["value"] == 1800 and session.turn == 1


def test_missing_period_is_confirmed_without_repeating_the_buyer_turn(paths):
    session = ConversationSession("rule", "template", nlp_backend="nb")
    voice = VoiceSession(session, ScriptedASR(
        transcript("I need family health insurance with 10 lakh cover and my budget is 2000"),
        transcript("yes"), transcript("monthly")), None)
    draft = voice.reply_audio(*paths)
    assert draft["clarification"]["issue"] == "payment_period"
    retry = voice.reply_audio(*paths, prior_review=draft)
    assert retry["review"] and session.turn == 0
    complete = voice.reply_audio(*paths, prior_review=retry)
    assert complete["response"]["state"]["premium_budget"]["period"] == "monthly"
    assert complete["response"]["state"]["coverage_target"] == 1_000_000


def test_two_uncertain_fields_are_cleared_in_order(paths):
    session = ConversationSession("rule", "template", nlp_backend="nb")
    spoken = "I need family health insurance with 10 lakh cover and my budget is 2000"
    voice = VoiceSession(session, ScriptedASR(
        transcript(spoken, weak=(6,)), transcript("fifteen lakh", "15 lakh"), transcript("per year")), None)
    draft = voice.reply_audio(*paths)
    assert draft["clarification"]["field"] == "coverage"
    after_cover = voice.reply_audio(*paths, prior_review=draft)
    assert after_cover["clarification"]["field"] == "premium_budget" and session.turn == 0
    final = voice.reply_audio(*paths, prior_review=after_cover)
    state = final["response"]["state"]
    assert state["coverage_target"] == 1_500_000
    assert state["premium_budget"]["value"] == 2000 and state["premium_budget"]["period"] == "annual"


def test_missing_lakh_unit_cannot_be_saved_as_a_small_coverage_target(paths):
    session = ConversationSession("rule", "template", nlp_backend="nb")
    voice = VoiceSession(session, ScriptedASR(
        transcript("I need family health insurance with 10 luck cover"), transcript("yes"),
        transcript("one million", "1000000")), None)
    draft = voice.reply_audio(*paths)
    assert draft["clarification"]["issue"] == "coverage_unit" and session.turn == 0
    retry = voice.reply_audio(*paths, prior_review=draft)
    assert retry["review"] and session.turn == 0
    solved = voice.reply_audio(*paths, prior_review=retry)
    assert solved["response"]["state"]["coverage_target"] == 1_000_000
    assert "luck" not in solved["accepted_text"]


def test_stop_interrupts_pending_confirmation_even_if_speech_review_is_on(paths):
    session = ConversationSession("rule", "template", nlp_backend="nb")
    voice = VoiceSession(session, ScriptedASR(transcript("My budget is 2000"), transcript("Please stop.", confidence=0.20)), None)
    draft = voice.reply_audio(*paths)
    result = voice.reply_audio(*paths, review=True, prior_review=draft)
    assert result["response"]["closed"] and result["accepted_text"] == "Please stop."
    assert result["response"]["state"]["premium_budget"] is None


def test_spoken_quote_summary_preserves_the_source_and_payment_period():
    original = "Full quote comparison and eligibility terms. " * 14
    response = {"text": original, "validation": {"ok": True}, "generation_reason": "entered_written_quote",
                "facts": [{"annual_inr": 22800, "monthly_inr": 1900}]}
    speech = spoken_response(response)
    assert "1,900 rupees" in speech and "monthly payment" in speech and "entered quote" in speech
    assert len(speech.split()) < len(original.split())
    assert spoken_response(response, brief=False) == original


def test_voice_api_holds_draft_speaks_its_question_and_commits_once(demo_url, paths, monkeypatch):
    audio, _ = paths
    scripted = ScriptedASR(transcript("I need family health insurance with 10 lakh cover and my budget is 2000 rupees"),
                           transcript("monthly"))
    monkeypatch.setattr("src.speech.VoskASR", lambda *args: scripted)
    spoken = []

    class TTS:
        def __init__(self, *args):
            pass

        def synthesize(self, text, output):
            spoken.append(text)
            write_wav(output, b"\0\0" * 16000)

    monkeypatch.setattr("src.speech.WindowsTTS", TTS)
    session = request(demo_url + "/api/sessions", {
        "policy": "rule", "generator": "template", "nlp_backend": "nb", "pipeline": "voice"})
    url = demo_url + "/api/sessions/" + session["id"]

    def upload(suffix, identifier):
        req = Request(url + "/audio" + suffix, audio.read_bytes(),
                      headers={"Content-Type": "audio/wav", "X-Request-ID": identifier})
        with urlopen(req, timeout=10) as response:
            return json.load(response)

    pending = upload("", "first")
    assert pending["clarification"]["issue"] == "payment_period"
    assert not request(url)["history"]
    with urlopen(Request(url + "/speech", b'{"transcript_request_id":"first"}',
                         headers={"Content-Type": "application/json"}), timeout=10) as response:
        assert response.read()[:4] == b"RIFF"
    assert spoken == [pending["clarification"]["prompt"]]

    result = upload("?clarify=first", "answer")
    assert result["entry"]["voice"]["confirmed_audio_fields"] == ["premium_budget"]
    assert "2000 rupees per month" in result["entry"]["customer"]
    assert result["entry"]["response"]["state"]["coverage_target"] == 1_000_000
    assert upload("?clarify=first", "answer") == result
    with pytest.raises(HTTPError) as stale:
        upload("?clarify=first", "second-answer")
    assert stale.value.code == 400 and len(request(url)["history"]) == 1

def test_tone_deadline_does_not_delay_policy_or_queue_more_audio(tmp_path, monkeypatch):
    from threading import Event

    from src import acoustic_emotion

    started, release = Event(), Event()
    monkeypatch.setattr(acoustic_emotion, "config", lambda: {"acoustic": {"enabled": True}})

    def blocked_estimate(pcm, duration, config):
        started.set()
        release.wait(5)
        return {"status": "estimated", "label": "ANGRY", "source": "audio_waveform"}

    monkeypatch.setattr(acoustic_emotion, "_predict", blocked_estimate)
    audio, out = tmp_path / "buyer.wav", tmp_path / "agent.wav"
    write_wav(audio, b"\x00\x04" * 16_000)
    session = ConversationSession("rule", "template", nlp_backend="nb")
    asr = ScriptedASR(transcript("I need family health insurance."), transcript("I want more details."),
                      transcript("Please stop."))
    voice = VoiceSession(session, asr, None, tone_deadline=0.02)
    try:
        first = voice.reply_audio(audio, out)
        assert started.wait(1)
        assert first["accepted"] and first["response"]["state"]["communication_style"] == "neutral and non-pressuring"
        assert first["acoustic_emotion"]["status"] == "skipped_deadline"
        assert first["timing"]["tone_wait_seconds"] < 0.5
        assert first["timing"]["asr_seconds"] >= 0 and first["timing"]["decision_seconds"] >= 0
        assert first["timing"]["tts_seconds"] is None
        second = voice.reply_audio(audio, out)
        assert second["acoustic_emotion"]["status"] == "skipped_busy"
        stop = voice.reply_audio(audio, out)
        assert stop["closed"] and stop["timing"]["tone_wait_seconds"] == 0
    finally:
        release.set()
    assert acoustic_emotion._LIVE_SLOT.acquire(timeout=1)
    acoustic_emotion._LIVE_SLOT.release()
    assert first["acoustic_emotion"]["status"] == "skipped_deadline"
