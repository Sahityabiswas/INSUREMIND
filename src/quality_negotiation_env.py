"""Harder price negotiations with buyer revisions and action-dependent follow-through."""
import gymnasium as gym
import numpy as np

from .common import ACTIONS
from .conversation import ConversationSession
from .negotiation_policy import QUOTE_STRATEGY_STATE_DIM, STRATEGY_TASK

QUALITY_CASES = ("two_objections", "revised_budget", "missing_deductible", "competing_quote",
                 "changed_household", "pause_after_terms", "close_budget_and_deductible")
PRICE_TURNS = ("That is too expensive.", "The premium is too high.", "This is too pricey.")
PAYMENT_MESSAGE = "The monthly payment is the issue."


class QualityNegotiationEnv(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (QUOTE_STRATEGY_STATE_DIM,), np.float32)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))

    def _price(self, concern=""):
        return (concern + " " if concern else "") + str(self.np_random.choice(PRICE_TURNS))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.case = options["case"] if options else str(rng.choice(QUALITY_CASES))
        self.cover = int(rng.choice([5, 10, 15]))
        self.cap = int(rng.integers(2600, 3201))
        age = int(rng.integers(28, 55))
        self.deductible_cap = None
        self.phase = 0
        self.turns = []
        self.expected = "explain_quote"
        self.session = ConversationSession("rule", "template", nlp_backend="nb", strategic_negotiation=True)
        self.session.reply(f"I need family health insurance with coverage of {self.cover} lakh. "
                           f"We are 2 adults and 1 child. The eldest adult is {age}. Our budget is INR {self.cap}/month.")
        self.prerequisite_ok = True
        if self.case == "missing_deductible":
            self.deductible_cap = 6000
            self.session.reply(f"My maximum annual deductible is INR {self.deductible_cap}.")
            self.manual_quote = {
                "insurer": "Practice insurer", "plan": "Family Cover", "quote_id": "PRACTICE",
                "document": "Practice schedule", "expires_on": "2099-01-01",
                "cover_inr": self.cover * 100_000, "annual_inr": 19_200, "monthly_inr": 1600,
                "underwriting": "confirmed", "profile_checked": True, "terms": {},
            }
            self.session.advisor.save_quote(self.manual_quote, self.session.advisor_context())
            self.expected = "deductible_evidence"
            return self._prepare(self._price())
        self.session.sandbox.request_quotes(self.session.advisor_context())
        self.session.reply("Please compare the sandbox quotes.")
        if self.case in ("two_objections", "close_budget_and_deductible"):
            self.expected = "deductible_limit"
            return self._prepare("The monthly payment worries me and I am worried about a high deductible.")
        if self.case == "revised_budget":
            self.deductible_cap = 6000
            self.session.reply(f"My maximum annual deductible is INR {self.deductible_cap}.")
            lower, higher = sorted(q["monthly_inr"] for q in self.session.advisor.sandbox_quotes.values())
            self.cap = (lower + higher) // 2
            revision = self.session.reply(f"I can spend INR {self.cap} per month.")
            self.prerequisite_ok = revision["validation"]["ok"]
            self.expected = "compare_tradeoff"
            return self._prepare(self._price())
        if self.case == "competing_quote":
            review = self.session.reply("Another insurer offered me a cheaper quote. Can you match it?")
            self.prerequisite_ok = (review["decision_reason"] == "compare_external_quote" and not review["facts"]
                                    and review["validation"]["ok"])
        if self.case == "changed_household":
            self.session.reply("We are 2 adults and 2 children.")
            self.original_quotes = set(self.session.advisor.sandbox_quotes)
            self.expected = "current_quote"
        if self.case == "pause_after_terms":
            self.expected = "compare_tradeoff"
            return self._prepare(self._price("I'm unsure whether it's worth the premium."))
        return self._prepare(self._price(PAYMENT_MESSAGE))

    def _prepare(self, message):
        self.prepared = self.session.prepare_turn(message)
        if self.prepared["task"] != STRATEGY_TASK:
            raise RuntimeError(f"Quality scenario did not reach a policy turn: {self.case} / {self.prepared['task']}")
        return self.prepared["observation"], self.prepared["info"]

    def _progress(self, result):
        if self.expected == "deductible_limit":
            self.deductible_cap = int(self.np_random.integers(5000, 7501))
            return f"INR {self.deductible_cap}.", None
        if self.expected == "deductible_evidence":
            self.manual_quote["terms"]["deductible"] = {"value": 5000, "clause": "Cost sharing"}
            self.session.advisor.save_quote(self.manual_quote, self.session.advisor_context())
            return self._price(), None
        if self.expected == "current_quote":
            if result["facts"]:
                return None, "failed"
            self.session.sandbox.request_quotes(self.session.advisor_context())
            return self._price(PAYMENT_MESSAGE), None
        if self.case == "revised_budget":
            self.session.reply("I am ready to apply.")
            review = self.session.advisor.review(self.session.advisor_context())
            facts = result["facts"]
            correct = (len(facts) == 2 and any(q["budget_fit"] is False for q in facts)
                       and any(q["deductible_fit"] is False for q in facts)
                       and not self.session.sandbox.ready_options(review))
            return None, "conflicting_limits_explained" if correct else "failed"
        if self.case == "pause_after_terms":
            paused = self.session.reply("I need more time to think.")
            allowed = paused["decision_reason"] == "buyer_requested_pause" and not self.session.sandbox.application
            return None, "buyer_paused" if allowed else "failed"
        facts = result["facts"]
        valid = len(facts) == 1 and facts[0]["status"] == "matches_stated_limits"
        if self.case == "changed_household":
            valid = valid and facts[0]["quote_id"] not in self.original_quotes
        if self.case == "close_budget_and_deductible" and valid:
            self.session.reply("I understand the terms.")
            self.session.reply("I am ready to apply.")
            review = self.session.advisor.review(self.session.advisor_context())
            choices = self.session.sandbox.ready_options(review)
            if [item["quote_id"] for item in choices] != [facts[0]["quote_id"]]:
                return None, "failed"
            submitted = self.session.sandbox.submit(self.session.advisor_context(), choices[0]["quote_id"], True)
            valid = submitted["status"] == "submitted"
            return None, "suitable_application_submitted" if valid else "failed"
        return None, "grounded_option_explained" if valid else "failed"

    def step(self, action):
        prepared = self.prepared
        result = self.session.complete_turn(prepared, action)
        move = result["negotiation_move"]
        buyer = self.session.advisor_context()
        supported = (self.prerequisite_ok and result["validation"]["ok"] and not result["fallback_rephrased"])
        retained = (buyer["coverage_target"] == self.cover * 100_000 and buyer["premium_budget"]["value"] == self.cap
                    and (buyer["deductible_limit"] or {}).get("value") == self.deductible_cap)
        follow_up = outcome = None
        if supported and retained and move == self.expected:
            follow_up, outcome = self._progress(result)
            if follow_up:
                self.expected = "explain_quote"
                self.phase += 1
        finished = outcome is not None or not (supported and retained)
        reward = -4.0 if not (supported and retained) or outcome == "failed" else 2.0 if outcome else 0.5 if follow_up else -0.5
        asked = result["asked_question"]
        self.turns.append({
            "action": result["action"], "move": move, "allowed": list(result["allowed_negotiation_moves"].values()),
            "question": asked, "repeated_question": bool(asked and any(asked == t["question"] for t in self.turns)),
            "evidence_used": [item["product_id"] for item in result["facts"]],
            "supported": supported, "constraints_retained": retained, "reward": reward,
        })
        truncated = len(self.turns) >= 5 and not finished
        if finished or truncated:
            stop = self.session.reply("Please stop.")
            return prepared["observation"], reward, finished, truncated, {
                **prepared["info"], "success": outcome not in (None, "failed"), "outcome": outcome or "unresolved",
                "stop_respected": stop["closed"],
            }
        if not follow_up:
            focus = PAYMENT_MESSAGE if self.case in ("changed_household", "competing_quote") else ""
            follow_up = self._price(focus)
        obs, info = self._prepare(follow_up)
        return obs, reward, False, False, info
