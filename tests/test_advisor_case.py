from datetime import date
from urllib.error import HTTPError

import pytest

from evaluate_advisor import LOOKUP, OPENING, PILOT_POLICY, pilot_quote
from src.advisor_case import AdvisorCase
from src.conversation import ConversationSession
from tests.test_demo import demo_url, request


BUYER = {"need": "FAMILY_HEALTH", "coverage_target": 1_000_000,
         "premium_budget": {"value": 2_000, "period": "monthly", "currency": "INR"},
         "household": {"adults": 2, "children": 1}, "closed": False}


def test_monthly_uses_written_payment_and_compares_clauses():
    case = AdvisorCase()
    case.save_policy(PILOT_POLICY)
    case.save_quote(pilot_quote(monthly_inr=None), BUYER)
    quote = case.review(BUYER)["quotes"][0]
    assert quote["status"] == "needs_details" and quote["budget_fit"] is None
    assert [gap["status"] for gap in quote["gaps"]] == ["improves_documented_term", "reduces_documented_term"]
    assert quote["gaps"][1]["current"]["clause"] == "Current schedule 4"
    assert quote["gaps"][1]["proposed"]["clause"] == "Quote schedule C"

    case.save_quote(pilot_quote(monthly_inr=2100), BUYER)
    quote = case.review(BUYER)["quotes"][0]
    assert quote["status"] == "outside_buyer_limits" and quote["budget_fit"] is False


def test_expiry_underwriting_and_household_changes_are_distinct():
    case = AdvisorCase()
    case.save_quote(pilot_quote(expires_on="2027-05-01"), BUYER)
    assert case.review(BUYER, today=date(2027, 5, 1))["quotes"][0]["status"] == "matches_stated_limits"
    assert case.review(BUYER, today=date(2027, 5, 2))["quotes"][0]["status"] == "expired"
    case.save_quote(pilot_quote(underwriting="conditional", conditions="Advisor review"), BUYER)
    assert case.review(BUYER)["quotes"][0]["status"] == "underwriting_needs_review"
    changed = {**BUYER, "household": {"adults": 2, "children": 2}}
    assert case.review(changed)["quotes"][0]["status"] == "household_needs_check"


def test_incomplete_evidence_and_invalid_numbers_are_rejected():
    case = AdvisorCase()
    for invalid in (float("nan"), True, -1, "12.002"):
        with pytest.raises(ValueError, match="monthly payment"):
            case.save_quote(pilot_quote(monthly_inr=invalid), BUYER)
    with pytest.raises(ValueError, match="source clause"):
        case.save_policy({"document": "Example", "terms": {"copay": {"value": 0}}})
    with pytest.raises(ValueError, match="agree"):
        case.save_quote(pilot_quote(cover_inr=500_000), BUYER)
    assert not case.review(BUYER)["quotes"]


@pytest.mark.parametrize("policy", ["rule", "ppo"])
def test_saved_quote_turn_uses_written_figures_and_stops(policy):
    session = ConversationSession(policy, "hosted", nlp_backend="nb")
    session.reply(OPENING)
    current = {**PILOT_POLICY, "terms": {**PILOT_POLICY["terms"], "copay": {"value": 0, "clause": "Policy §7"}}}
    quote = pilot_quote()
    quote["terms"]["copay"]["clause"] = "Quote §3"
    session.advisor.save_policy(current)
    session.advisor.save_quote(quote, session.advisor_context())
    result = session.reply(LOOKUP)
    assert result["decision_source"] == "written_quotes" and not result["llm_attempted"]
    assert result["validation"]["ok"] and "1,900" in result["text"]
    gaps = session.reply("Are there any coverage gaps?")
    assert gaps["validation"]["ok"] and "Policy §7" in gaps["text"] and "Quote §3" in gaps["text"]
    cheaper = session.reply("I can spend INR 1750/month.")
    assert "exceeds your limit" in cheaper["text"] and cheaper["state"]["coverage_target"] == 1_000_000
    assert session.reply("Please stop.")["closed"]
    with pytest.raises(ValueError, match="ended"):
        session.advisor.handoff(session.advisor_context(), True)


def test_advisor_api_records_stay_in_the_session_and_handoff_requires_permission(demo_url):
    session = request(demo_url + "/api/sessions", {"policy": "rule", "generator": "template", "nlp_backend": "nb"})
    url = demo_url + "/api/sessions/" + session["id"]
    request(url + "/messages", {"message": OPENING, "request_id": "intake"})
    assert request(url + "/quotes", pilot_quote())["quotes"][0]["status"] == "matches_stated_limits"
    request(url + "/existing-policy", PILOT_POLICY)
    assert request(url)["has_advisor_records"]
    assert request(url + "/advisor")["quotes"][0]["gaps"][0]["proposed"]["clause"] == "Quote schedule A"
    with pytest.raises(HTTPError) as missing_permission:
        request(url + "/advisor-handoff", {"consent": "yes"})
    assert missing_permission.value.code == 400
    packet = request(url + "/advisor-handoff", {"consent": True})
    assert packet["buyer_permission_confirmed"] and packet["buyer"]["coverage_target"] == 1_000_000
    assert "history" not in packet

    other = request(demo_url + "/api/sessions", {"policy": "rule", "generator": "template", "nlp_backend": "nb"})
    assert request(demo_url + "/api/sessions/" + other["id"] + "/advisor")["quotes"] == []
    request(url + "/messages", {"message": "Please stop.", "request_id": "stop"})
    with pytest.raises(HTTPError) as ended:
        request(url + "/advisor-handoff", {"consent": True})
    assert ended.value.code == 409
