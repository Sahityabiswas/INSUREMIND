import pytest

from src import ppo_numpy
from src.common import ACTIONS
from src.conversation import ConversationSession
from src.negotiation_policy import CLARIFY, COMPARE, EXPLAIN, OFFER_REVIEW, QUOTE_STRATEGY_STATE_DIM, VERIFY
from train_quote_negotiation import QuoteNegotiationEnv, synthetic_quote


OPENING = "I need family health insurance with coverage of 10 lakh. Our budget is INR 2000/month."
OBJECTION = "That's too expensive."


def make_session(policy="rule", **settings):
    agent = ConversationSession(policy, "template", nlp_backend="nb", strategic_negotiation=True, **settings)
    agent.reply(OPENING)
    return agent


def save(agent, *quotes):
    for quote in quotes:
        agent.advisor.save_quote(quote, agent.advisor_context())


def test_ppo_really_selects_between_safe_live_moves(tmp_path):
    model = ppo_numpy.LinearPPO(QUOTE_STRATEGY_STATE_DIM, len(ACTIONS))
    model.W.fill(0)
    model.b[ACTIONS.index("ASK_FOR_COMMITMENT")] = 100
    model.b[ACTIONS.index(COMPARE)] = 50
    model.b[ACTIONS.index(OFFER_REVIEW)] = 30
    checkpoint = tmp_path / "quote.npz"
    ppo_numpy.save(model, str(checkpoint))
    agent = make_session("ppo", quote_checkpoint=checkpoint)
    save(agent, synthetic_quote("Standard", 1_000_000, 21_600, 1_800),
         synthetic_quote("Basic", 800_000, 18_000, 1_500))
    prepared = agent.prepare_turn(OBJECTION)
    assert {CLARIFY, EXPLAIN, OFFER_REVIEW} <= prepared["strategy_candidates"].keys()
    assert COMPARE not in prepared["strategy_candidates"]
    with pytest.raises(ValueError, match="not allowed"):
        agent.complete_turn(prepared, ACTIONS.index("ASK_FOR_COMMITMENT"))
    result = agent.complete_turn(prepared)
    assert result["decision_source"] == "negotiation_ppo"
    assert result["policy_state_dim"] == QUOTE_STRATEGY_STATE_DIM
    assert result["action"] == OFFER_REVIEW
    assert agent.reply("Please stop.")["closed"]


def test_tradeoff_requires_permission_and_uses_both_written_clauses():
    agent = make_session()
    save(agent, synthetic_quote("Standard", 1_000_000, 26_400, 2_200),
         synthetic_quote("Basic", 800_000, 18_000, 1_500, deductible=12_000))
    assert COMPARE not in agent.reply(OBJECTION)["allowed_negotiation_moves"]
    agent.reply("I would rather pay less.")
    response = agent.reply(OBJECTION)
    assert response["action"] == COMPARE
    assert response["validation"]["ok"] and not response["fallback_rephrased"]
    assert "below your target" in response["text"]
    assert "INR 12,000 in Basic quote (Deductible schedule)" in response["text"]
    assert response["state"]["coverage_target"] == 1_000_000
    assert response["state"]["premium_budget"]["value"] == 2_000
    agent.reply("Please keep my coverage.")
    assert COMPARE not in agent.reply(OBJECTION)["allowed_negotiation_moves"]


def test_price_policy_does_not_calc_monthly_or_use_expired_quotes():
    agent = make_session()
    save(agent, synthetic_quote("Annual", 1_000_000, 18_000, None),
         synthetic_quote("Expired", 1_000_000, 14_400, 1_200, expires_on="2000-01-01"))
    response = agent.reply(OBJECTION)
    assert response["action"] == VERIFY and response["negotiation_move"] == "monthly_payment"
    assert EXPLAIN not in response["allowed_negotiation_moves"]
    assert not response["facts"] and "installment" in response["text"]
    direct = agent.reply("Please compare my written quotes.")
    assert direct["decision_source"] == "written_quotes"
    assert [row["product_id"] for row in direct["facts"]] == ["Annual"]
    revised = agent.reply("I can pay INR 1500 per month.")
    assert "negotiation_move" not in revised and revised["state"]["premium_budget"]["value"] == 1500
    stopped = agent.reply("That's too expensive. Please stop.")
    assert stopped["closed"] and "negotiation_move" not in stopped


def test_simulated_buyer_reveals_budget_only_after_the_relevant_move():
    env = QuoteNegotiationEnv()
    env.reset(seed=50, options={"case": "missing_budget"})
    _, wrong_reward, terminal, _, _ = env.step(ACTIONS.index(OFFER_REVIEW))
    assert wrong_reward < 0 and not terminal
    assert env.session.premium_budget is None
    _, right_reward, terminal, _, _ = env.step(ACTIONS.index(CLARIFY))
    assert right_reward > 0 and not terminal
    assert env.session.premium_budget["value"] == env.cap
    _, _, terminal, _, info = env.step(ACTIONS.index(EXPLAIN))
    assert terminal and info["success"] and info["stop_respected"]
