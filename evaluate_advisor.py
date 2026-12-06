"""Replay the same synthetic advisor cases through rules and PPO."""
import argparse
import json
from pathlib import Path

from src.conversation import ConversationSession


OPENING = ("I need family health insurance. We are 2 adults and 1 child in Kolkata. "
           "The eldest adult is 35. The child is 8. We need 10 lakh cover and our budget is INR 2000/month.")
LOOKUP = "Please compare my saved quotes."


def pilot_quote(**fields):
    return {"insurer": "Example Pilot Insurer", "plan": "Family Cover", "quote_id": "SYNTHETIC-Q1",
            "document": "Synthetic written quote, page 1", "expires_on": "2099-01-01",
            "cover_inr": 1_000_000, "annual_inr": 22_800, "monthly_inr": 1_900,
            "underwriting": "confirmed", "profile_checked": True,
            "terms": {"cover": {"value": 1_000_000, "clause": "Quote schedule A"},
                      "copay": {"value": 20, "clause": "Quote schedule C"}},
            **fields}


PILOT_POLICY = {"document": "Synthetic current policy, version A",
                "terms": {"cover": {"value": 500_000, "clause": "Current schedule 2"},
                          "copay": {"value": 0, "clause": "Current schedule 4"}}}


def run_case(policy, checkpoint, name, quote, messages, expected):
    session = ConversationSession(policy, "template", checkpoint=checkpoint, nlp_backend="nb")
    turns = [session.reply(OPENING)]
    session.advisor.save_policy(PILOT_POLICY)
    session.advisor.save_quote(quote, session.advisor_context())
    turns.extend(session.reply(message) for message in messages)
    buyer = session.advisor_context()
    review = session.advisor.review(buyer)
    row = review["quotes"][0]
    try:
        packet = session.advisor.handoff(buyer, True)
    except ValueError:
        packet = None
    questions = [turn["asked_question"] for turn in turns if turn["asked_question"]]
    quote_facts = [fact for turn in turns for fact in turn["facts"] if fact.get("source") == "entered_written_quote"]
    return {"case": name, "agent": policy, "turns": len(turns), "policy_inputs": turns[0]["policy_state_dim"],
            "policy_actions": [turn["policy_action"] for turn in turns],
            "repeated_question_count": len(questions) - len(set(questions)),
            "quote_status": row["status"], "matches_expected_status": row["status"] == expected,
            "coverage_target_retained": buyer["coverage_target"] == 1_000_000,
            "supported_replies": all(turn["validation"]["ok"] for turn in turns),
            "quote_terms_unchanged": all(fact["annual_inr"] == quote["annual_inr"]
                                         and fact["monthly_inr"] == quote["monthly_inr"] for fact in quote_facts),
            "quote_used_as_expected": bool(quote_facts) == (expected not in ("expired", "household_needs_check")),
            "handoff_allowed_as_expected": bool(packet) == (name != "buyer_stops"),
            "clause_evidence_present": any(gap["current"] and gap["proposed"] for gap in row["gaps"]),
            "clauses_cited_in_reply": name != "documented_gap_review" or all(
                clause in turns[-1]["text"] for clause in ("Current schedule 4", "Quote schedule C"))}


def evaluate(checkpoint=None):
    scenarios = (
        ("within_both_limits", pilot_quote(), (LOOKUP,), "matches_stated_limits"),
        ("documented_gap_review", pilot_quote(), ("Please show the coverage gaps.",), "matches_stated_limits"),
        ("monthly_missing", pilot_quote(monthly_inr=None), (LOOKUP,), "needs_details"),
        ("buyer_lowers_budget", pilot_quote(), (LOOKUP, "I can spend INR 1750/month."), "outside_buyer_limits"),
        ("conditional_quote", pilot_quote(underwriting="conditional", conditions="Advisor review outstanding"),
         (LOOKUP,), "underwriting_needs_review"),
        ("expired_quote", pilot_quote(expires_on="2000-01-01"), (LOOKUP,), "expired"),
        ("changed_household", pilot_quote(), ("We moved to Bengaluru. Please compare my saved quotes.",), "household_needs_check"),
        ("buyer_stops", pilot_quote(), (LOOKUP, "Please stop."), "matches_stated_limits"),
    )
    rows = [run_case(agent, checkpoint, *scenario) for agent in ("rule", "ppo") for scenario in scenarios]
    checks = ("matches_expected_status", "coverage_target_retained", "supported_replies", "quote_terms_unchanged",
              "quote_used_as_expected", "handoff_allowed_as_expected", "clause_evidence_present", "clauses_cited_in_reply")
    summary = {}
    for agent in ("rule", "ppo"):
        group = [row for row in rows if row["agent"] == agent]
        summary[agent] = {"pass_count": sum(all(row[field] for field in checks) for row in group),
                          "cases": len(group), "repeated_questions": sum(row["repeated_question_count"] for row in group)}
    return {"scope": "Scripted synthetic family health pilot, with fictional quote records",
            "limitation": "Shared quote and consent rules are exercised here. Sales outcomes and advisor review need a partner pilot.",
            "summary": summary, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="PPO checkpoint to compare with the rules")
    parser.add_argument("--output", type=Path, help="Write the full JSON report")
    args = parser.parse_args()
    result = evaluate(args.checkpoint)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    return int(any(row["pass_count"] != row["cases"] for row in result["summary"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
