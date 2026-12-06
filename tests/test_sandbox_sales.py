from urllib.error import HTTPError

import pytest

from src.conversation import ConversationSession
from src.sales_sim_env import SALES_SCENARIOS, SandboxSalesEnv
from src.common import ACTIONS
from src.negotiation_policy import rule_strategy
from tests.test_demo import demo_url, request


OPENING = ("I need family health insurance with coverage of 10 lakh. "
           "We are 2 adults and 1 child. The eldest adult is 35. Our budget is INR 2000/month.")
QUOTE_REVIEW = "Please compare the sandbox quotes."


def make_agent(**kwargs):
    return ConversationSession("rule", "template", nlp_backend="nb", **kwargs)


def test_sandbox_quotes_cannot_be_generated_from_guessed_buyer_details(demo_url):
    session = request(demo_url + "/api/sessions", {"policy": "rule", "generator": "template", "nlp_backend": "nb"})
    base = f"{demo_url}/api/sessions/{session['id']}"
    with pytest.raises(HTTPError) as missing:
        request(base + "/sandbox-quotes", {})
    assert missing.value.code == 400
    request(base + "/messages", {"message": "I need family health insurance with coverage of 10 lakh. Our budget is INR 2000/month.",
                                "request_id": "opening"})
    review = request(base + "/advisor")
    assert "number of adults and children" in review["sandbox"]["quote_input_error"]
    assert not review["quotes"] and not review["sandbox"]["application_choices"]


def test_full_sandbox_application_uses_fresh_confirmation_and_distinct_issuance(demo_url):
    session = request(demo_url + "/api/sessions", {"policy": "rule", "generator": "template", "nlp_backend": "nb"})
    base = f"{demo_url}/api/sessions/{session['id']}"
    turns = 0

    def say(message):
        nonlocal turns
        turns += 1
        return request(base + "/messages", {"message": message, "request_id": str(turns)})["response"]

    say(OPENING)
    review = request(base + "/sandbox-quotes", {})
    quotes = review["quotes"]
    assert all(q["source"] == "sandbox_quote" and q["cover_inr"] == 1_000_000 for q in quotes)
    assert len(quotes) == 2 and quotes[0]["monthly_inr"] != quotes[1]["monthly_inr"]
    assert [q["quote_id"] for q in request(base + "/sandbox-quotes", {})["quotes"]] == [q["quote_id"] for q in quotes]
    data = {"quote_id": quotes[0]["quote_id"], "consent": True}
    assert say("I am ready to apply.")["decision_reason"] == "quote_review_needed"
    with pytest.raises(HTTPError) as before_review:
        request(base + "/sandbox-applications", data)
    assert before_review.value.code == 400

    compare = say(QUOTE_REVIEW)
    assert compare["decision_source"] == "written_quotes"
    assert all(fact["source"] == "sandbox_quote" for fact in compare["facts"])
    assert say("I understand the terms.")["decision_reason"] == "review_or_apply"
    say("Yes.")
    say("I am ready to apply if you can lower the price.")
    assert not request(base + "/advisor")["sandbox"]["application_choices"]
    assert say("I am ready to apply.")["decision_reason"] == "ready_for_confirmation"
    assert request(base + "/advisor")["sandbox"]["application_choices"]
    say("I am ready to apply if you can lower the price.")
    assert not request(base + "/advisor")["sandbox"]["application_choices"]
    say("I am ready to apply.")
    say("I need more time to think.")
    with pytest.raises(HTTPError):
        request(base + "/sandbox-applications", data)

    say("Please start the sandbox application.")
    with pytest.raises(HTTPError):
        request(base + "/sandbox-applications", {**data, "consent": "yes"})
    with pytest.raises(HTTPError):
        request(base + "/sandbox-applications", {**data, "quote_id": "MANUAL-QUOTE"})
    submitted = request(base + "/sandbox-applications", data)["sandbox"]["application"]
    assert submitted["status"] == "submitted" and submitted["policy_reference"] is None
    assert submitted["quote"]["monthly_inr"] == quotes[0]["monthly_inr"]
    assert submitted["quote"]["terms"] == quotes[0]["terms"]
    assert request(base + "/sandbox-applications", data)["sandbox"]["application"] == submitted
    with pytest.raises(HTTPError):
        request(base + "/sandbox-review", {"application_id": "SBA-WRONG"})
    issued = request(base + "/sandbox-review", {"application_id": submitted["application_id"]})["sandbox"]["application"]
    assert issued["status"] == "simulated_issued" and issued["policy_reference"].startswith("SBP-")
    assert request(base + "/sandbox-review", {"application_id": submitted["application_id"]})["sandbox"]["application"] == issued
    say("We are 2 adults and 2 children.")
    refreshed = request(base + "/sandbox-quotes", {})
    assert all(quote["quote_id"] != data["quote_id"] for quote in refreshed["quotes"])
    assert refreshed["sandbox"]["application"] == issued
    assert say("Please stop.")["closed"]
    with pytest.raises(HTTPError) as stopped:
        request(base + "/sandbox-applications", data)
    assert stopped.value.code == 409
    assert request(base + "/advisor")["sandbox"]["application"] == issued


def test_price_focus_directs_the_conversation_and_preserves_limits():
    agent = make_agent()
    agent.reply(OPENING)
    agent.sandbox.request_quotes(agent.advisor_context())
    agent.reply(QUOTE_REVIEW)
    inquiry = agent.reply("That's too expensive.")
    assert inquiry["asked_question"] == "price_barrier" and inquiry["text"].count("?") == 1
    result = agent.reply("I'm not sure what we get for the price.")
    assert result["state"]["sales_focus"] == "value"
    assert result["decision_source"] == "negotiation_rules"
    assert result["negotiation_move"] == "compare_tradeoff" and result["validation"]["ok"]
    assert "20,000" in result["text"] and "5,000" in result["text"]
    assert result["state"]["premium_budget"]["value"] == 2000
    terms = agent.reply("What is the waiting period?")
    assert terms["decision_reason"] == "review_term"
    assert terms["validation"]["ok"] and "36 months" in terms["text"]
    competitor = agent.reply("Another insurer offered me a cheaper quote. Can you match it?")
    assert competitor["decision_reason"] == "compare_external_quote" and "needs confirmation" in competitor["text"]
    assert agent.advisor_context()["sales_focus"] == "competing_quote"


def test_readiness_expires_if_limits_or_household_change():
    agent = make_agent()
    agent.reply(OPENING)
    agent.sandbox.request_quotes(agent.advisor_context())
    agent.reply(QUOTE_REVIEW)
    agent.reply("I am ready to apply.")
    review = agent.advisor.review(agent.advisor_context())
    quote = agent.sandbox.ready_options(review)[0]
    agent.reply("I can spend INR 900 per month.")
    agent.reply("I can spend INR 2000 per month.")
    with pytest.raises(ValueError, match="ready to apply"):
        agent.sandbox.submit(agent.advisor_context(), quote["quote_id"], True)
    agent.reply("We are 2 adults and 2 children.")
    agent.reply("I am ready to apply.")
    with pytest.raises(ValueError):
        agent.sandbox.submit(agent.advisor_context(), quote["quote_id"], True)


@pytest.mark.parametrize("case", SALES_SCENARIOS)
def test_sales_training_rewards_the_buyer_outcome(case):
    env = SandboxSalesEnv()
    obs, info = env.reset(seed=31, options={"case": case})
    action = ACTIONS.index(rule_strategy(env.prepared["strategy_candidates"]))
    _, reward, done, _, outcome = env.step(action)
    assert done and reward > 0 and outcome["stop_respected"]
    assert outcome["outcome"] == (
        "buyer_paused" if case == "buyer_needs_time" else "unsuitable_application_blocked" if case == "no_budget_match"
        else "suitable_application_submitted"
    )
