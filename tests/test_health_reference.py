from src.common import ACTIONS
from src.conversation import ConversationSession
from src.health_reference import reference_rates
from src.ppo_numpy import LinearPPO, save
from src.state_products import AGENT_QUESTIONS, NEGOTIATION_STATE_DIM, STATE_DIM, encode


FAMILY = (
    "Show me published premiums for family health insurance. We are 2 adults and 1 child in Kolkata. "
    "The eldest adult is 35. The child is 8. We need 10 lakh cover and our budget is ₹2,000/month."
)


def test_live_insurer_comparison_uses_both_confirmed_amounts():
    agent = ConversationSession("rule", "hosted", nlp_backend="nb")
    result = agent.reply(FAMILY)

    assert result["decision_source"] == "insurer_reference"
    assert result["validation"]["ok"] and not result["llm_attempted"]
    assert result["state"]["coverage_target"] == 1_000_000
    assert result["state"]["premium_budget"]["value"] == 2000
    assert result["state"]["premium_budget"]["period"] == "monthly"
    assert [row["annual_base_premium"] for row in result["facts"]] == [23500, 24647]
    assert [row["budget_fit"] for row in result["facts"]] == ["within_reference_budget", "above_reference_budget"]
    assert all(row["uin"] == "NBHHLIP27054V032627" and row["annualized_budget"] == 24000 for row in result["facts"])

    revised = agent.reply("Actually, ₹1,750/month.")
    assert all(row["budget_fit"] == "above_reference_budget" for row in revised["facts"])
    comparison = agent.reply("What if I chose 5 lakh cover?")
    assert [row["coverage_amount"] for row in comparison["facts"]] == [1_000_000, 500_000]
    assert comparison["state"]["coverage_target"] == 1_000_000
    assert "reduces the shared sum insured" in comparison["text"]
    monthly = agent.reply("What would I pay monthly?")
    assert [row["annual_base_premium"] for row in monthly["facts"]] == [23500, 24647]
    assert "installment" in monthly["text"] and "per year" in monthly["text"]
    assert not agent.reply("Please stop.")["facts"]


def test_insurer_intake_collects_missing_fields_and_remembers_questions():
    agent = ConversationSession("rule", nlp_backend="nb")
    assert agent.reply("Show me published premiums for family health insurance.")["asked_question"] == "household"
    assert agent.reply("Two adults and one child.")["asked_question"] == "eldest_age"
    assert agent.reply("35")["asked_question"] == "child_age"
    assert agent.reply("3 months")["asked_question"] == "child_age"
    location = agent.reply("91 days.")
    assert location["asked_question"] == "rating_zone"
    assert location["state"]["coverage_target"] is None
    rates = agent.reply("Bengaluru. We need 10 lakh cover and my budget is ₹22,000.")
    assert rates["asked_question"] == "payment_period" and not rates["facts"]
    rates = agent.reply("Annual.")
    assert rates["state"]["agent_questions"] == ["household", "eldest_age", "child_age", "rating_zone", "payment_period"]
    assert [row["annual_base_premium"] for row in rates["facts"]] == [19552, 20503]
    assert all(row["budget_fit"] == "within_reference_budget" for row in rates["facts"])
    term = agent.reply("What about waiting periods?")
    assert term["validation"]["ok"] and "36 months" in term["text"]
    booster = agent.reply("What is the difference between Bronze+ and Silver+?")
    assert booster["validation"]["ok"] and "3 times" in booster["text"] and "5 times" in booster["text"]


def test_rate_lookup_rejects_unsupported_profiles_and_only_compares_inr():
    profile = {"adults": 2, "children": 1, "child_eligible": True, "eldest_age": 35, "rating_zone": 1}
    for change in ({"children": 2}, {"child_eligible": False}, {"eldest_age": 100}, {"rating_zone": "unknown"}):
        assert not reference_rates({**profile, **change})
    assert all(row["budget_fit"] == "unconfirmed" for row in reference_rates(
        profile, {"value": 2000, "period": "monthly", "currency": "other"}))
    assert [row["annual_base_premium"] for row in reference_rates(profile)
            if row["coverage_amount"] == 10_000_000] == [53460, 55405]


def test_ppo_negotiation_observation_uses_exact_constraints_and_agent_questions(tmp_path):
    legacy, updated = tmp_path / "old.npz", tmp_path / "new.npz"
    save(LinearPPO(STATE_DIM, len(ACTIONS)), legacy)
    save(LinearPPO(NEGOTIATION_STATE_DIM, len(ACTIONS)), updated)
    old = ConversationSession("ppo", checkpoint=legacy, nlp_backend="nb")
    assert len(old.prepare_turn(FAMILY)["observation"]) == STATE_DIM

    new = ConversationSession("ppo", checkpoint=updated, nlp_backend="nb")
    new.reply("Show me published premiums for family health insurance.")
    prepared = new.prepare_turn(FAMILY)
    state, obs = prepared["state"], prepared["observation"]
    assert len(obs) == NEGOTIATION_STATE_DIM
    assert all(abs(a - b) < 1e-6 for a, b in zip(obs[:STATE_DIM], encode(state)))
    assert tuple(obs[STATE_DIM + 2:STATE_DIM + 4]) == (1, 0)
    assert obs[STATE_DIM + 1] > 0 and obs[STATE_DIM + 5] > 0
    index = AGENT_QUESTIONS.index("household")
    assert obs[STATE_DIM + 7 + index] == obs[STATE_DIM + 7 + len(AGENT_QUESTIONS) + index] == 1
    result = new.complete_turn(prepared)
    assert result["policy_state_dim"] == NEGOTIATION_STATE_DIM
