from datetime import date
import json

import numpy as np
import pytest

from src import ppo_numpy
from src.advisor_rankings import advisor_warm_start, export_review, ranked_examples
from src.buyer_preferences import deductible_limit
from src.common import ACTIONS
from src.conversation import ConversationSession
from src.negotiation_policy import LEGACY_QUOTE_STRATEGY_STATE_DIM, QUOTE_STRATEGY_STATE_DIM, rule_strategy
from src.quality_negotiation_env import QUALITY_CASES, QualityNegotiationEnv
from tests.test_sandbox_sales import OPENING, QUOTE_REVIEW
from tests.test_voice_turns import ScriptedASR, transcript
from src.speech import VoiceSession, write_wav


def session(*, policy="rule", quote_checkpoint=None):
    agent = ConversationSession(policy, "template", nlp_backend="nb", strategic_negotiation=True,
                                quote_checkpoint=quote_checkpoint)
    agent.reply(OPENING)
    agent.sandbox.request_quotes(agent.advisor_context())
    agent.reply(QUOTE_REVIEW)
    return agent


def test_deductible_amount_does_not_replace_the_premium_budget():
    agent = session()
    response = agent.reply("The monthly payment worries me and I am worried about a high deductible.")
    assert response["state"]["price_concerns"] == ["payment", "deductible"]
    assert response["asked_question"] == "deductible_limit"
    answer = agent.reply("INR 6000.")
    assert answer["state"]["deductible_limit"] == {"value": 6000, "currency": "INR"}
    assert answer["state"]["premium_budget"]["value"] == 2000
    assert answer["state"]["coverage_target"] == 1_000_000
    assert [q["deductible_fit"] for q in answer["facts"]] == [True]
    assert answer["validation"]["ok"]
    agent.reply("I can pay up to INR 7000 as a deductible.")
    assert agent.advisor_context()["premium_budget"]["value"] == 2000
    assert agent.advisor_context()["deductible_limit"]["value"] == 7000
    assert deductible_limit("My maximum annual deductible is INR 0.")["value"] == 0
    assert deductible_limit("What if my maximum annual deductible is INR 4000?") is None
    assert deductible_limit("Their maximum annual deductible is INR 4000.") is None
    assert deductible_limit("My maximum deductible is INR 4000 per month.") is None


def test_counteroffer_flags_two_different_limits_and_pauses_application():
    agent = session()
    agent.reply("I am ready to apply.")
    options = agent.sandbox.ready_options(agent.advisor.review(agent.advisor_context()))
    assert len(options) == 2
    agent.reply("My maximum annual deductible is INR 6000.")
    assert not agent.sandbox.ready_options(agent.advisor.review(agent.advisor_context()))
    quotes = agent.advisor.sandbox_quotes.values()
    cap = sum(q["monthly_inr"] for q in quotes) // 2
    agent.reply(f"I can spend INR {cap} per month.")
    result = agent.reply("That is too expensive.")
    assert result["negotiation_move"] == "compare_tradeoff"
    assert result["validation"]["ok"] and result["text"].count("deductible") >= 2
    assert "annual deductible exceeds your limit" in result["text"]
    assert any(q["budget_fit"] is False for q in result["facts"])
    assert any(q["deductible_fit"] is False for q in result["facts"])
    assert agent.reply("I am ready to apply.")["decision_reason"] == "quote_review_needed"
    assert not agent.sandbox.ready_options(agent.advisor.review(agent.advisor_context()))


def test_written_competing_quote_is_compared_with_its_own_terms():
    agent = session()
    agent.advisor.save_quote({
        "insurer": "Practice competitor", "plan": "Family Plus", "quote_id": "EXT-01",
        "document": "Other written schedule", "expires_on": date(2099, 1, 1).isoformat(),
        "cover_inr": 1_000_000, "annual_inr": 14_400, "monthly_inr": 1200,
        "underwriting": "confirmed", "profile_checked": True,
        "terms": {"deductible": {"value": 8000, "clause": "External cost sharing"}},
    }, agent.advisor_context())
    result = agent.reply("Could you compare the competing written quote?")
    assert result["decision_reason"] == "compare_external_terms"
    assert result["validation"]["ok"] and not result["fallback_rephrased"]
    assert "INR 8,000 in Other written schedule (External cost sharing)" in result["text"]
    assert {q["source"] for q in result["facts"]} == {"sandbox_quote", "entered_written_quote"}


class FakePhrasing:
    last_metrics = {}

    def __init__(self, choice):
        self.choice = choice

    def complete(self, system, payload):
        assert payload["verified_facts"] == [] and not payload["dialogue"]
        assert "2000" not in json.dumps(payload) and "SENSITIVE-BUYER-NAME" not in json.dumps(payload)
        return {"strategy": payload["strategy"], "text": self.choice}


@pytest.mark.parametrize("choice,accepted", [("0", True), ("The deductible is INR 2000.", False)])
def test_wording_model_can_choose_an_opening_but_cannot_change_evidence(choice, accepted):
    agent = session()
    agent.generator.provider = "hybrid"
    agent.generator.client = FakePhrasing(choice)
    result = agent.reply("SENSITIVE-BUYER-NAME says the monthly payment is the issue. That is too expensive.")
    assert result["validation"]["ok"] and result["llm_attempted"]
    assert result["negotiation_phrasing"] == ("verified_opening" if accepted else "verified_reply_only")
    assert result["llm_rejected"] is not accepted
    assert len(result["facts"]) == 1
    quote = result["facts"][0]
    assert f"INR {quote['monthly_inr']:,}" in result["text"]
    assert "The deductible is INR 2000." not in result["text"]


def test_voice_confirms_uncertain_deductible_separately(tmp_path):
    audio = tmp_path / "buyer.wav"
    write_wav(audio, b"\0\0" * 16000)
    agent = session()
    agent.reply("I am worried about a high deductible.")
    assert agent.pending_agent_question == "deductible_limit"
    asr = ScriptedASR(transcript("six thousand rupees", "6000 rupees", weak=(0,)),
                      transcript("seven thousand rupees", "7000 rupees"))
    voice = VoiceSession(agent, asr, None, tone_deadline=0)
    pending = voice.reply_audio(audio, tmp_path / "agent.wav")
    assert pending["clarification"]["field"] == "deductible_limit"
    assert agent.advisor_context()["deductible_limit"] is None
    result = voice.reply_audio(audio, tmp_path / "agent.wav", prior_review=pending)
    assert result["response"]["state"]["deductible_limit"]["value"] == 7000
    assert result["response"]["state"]["premium_budget"]["value"] == 2000


def test_legacy_checkpoint_remains_usable(tmp_path):
    model = ppo_numpy.LinearPPO(LEGACY_QUOTE_STRATEGY_STATE_DIM, len(ACTIONS))
    path = tmp_path / "legacy.npz"
    ppo_numpy.save(model, str(path))
    agent = session(policy="ppo", quote_checkpoint=path)
    result = agent.reply("The monthly payment is the issue. That's too expensive.")
    assert result["policy_state_dim"] == LEGACY_QUOTE_STRATEGY_STATE_DIM
    assert result["decision_source"] == "negotiation_ppo"


@pytest.mark.parametrize("case", QUALITY_CASES)
def test_challenging_cases_verify_intended_outcomes(case):
    env = QualityNegotiationEnv()
    env.reset(seed=41, options={"case": case})
    terminal = truncated = False
    while not (terminal or truncated):
        action = ACTIONS.index(rule_strategy(env.prepared["strategy_candidates"]))
        _, _, terminal, truncated, info = env.step(action)
    assert info["success"] and info["stop_respected"]
    assert all(turn["supported"] and turn["constraints_retained"] and not turn["repeated_question"] for turn in env.turns)


def test_review_packet_accepts_only_ranked_eligible_moves(tmp_path):
    packet = tmp_path / "review.json"
    assert export_review(packet) == 2 * len(QUALITY_CASES)
    with pytest.raises(ValueError, match="no completed"):
        ranked_examples(packet)
    data = json.loads(packet.read_text(encoding="utf-8"))
    first = data["rows"][0]
    first["ranked_moves"] = [choice["move"] for choice in first["options"][:2]]
    packet.write_text(json.dumps(data), encoding="utf-8")
    examples = ranked_examples(packet)
    assert len(examples) == 1
    weights = advisor_warm_start(examples, 10)
    assert weights.shape == (QUOTE_STRATEGY_STATE_DIM, len(ACTIONS))
    observed, mask, target = examples[0]
    assert int(np.argmax(np.where(mask, observed @ weights, -np.inf))) == int(target.argmax())
    first["ranked_moves"] = ["commitment"]
    packet.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="unavailable"):
        ranked_examples(packet)


def test_new_objection_wording_does_not_repeat_a_quote_already_explained():
    from evaluate_advisor import pilot_quote

    agent = ConversationSession("rule", "template", nlp_backend="nb", strategic_negotiation=True)
    agent.reply(OPENING)
    agent.advisor.save_quote(pilot_quote(monthly_inr=2300, annual_inr=27_600), agent.advisor_context())
    first = agent.reply("That's too expensive.")
    second = agent.reply("The premium is too high.")
    third = agent.reply("This is over our budget.")
    assert [turn["negotiation_move"] for turn in (first, second, third)] == [
        "explain_quote", "price_priority", "offer_advisor_review",
    ]
