"""Action-dependent sales practice using the same engine and sandbox controls as the UI."""
import gymnasium as gym
import numpy as np

from .common import ACTIONS
from .conversation import ConversationSession
from .negotiation_policy import QUOTE_STRATEGY_STATE_DIM, STRATEGY_TASK

SALES_SCENARIOS = ("explain_value", "lower_payment", "buyer_needs_time", "no_budget_match")


class SandboxSalesEnv(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (QUOTE_STRATEGY_STATE_DIM,), np.float32)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.case = options["case"] if options else str(rng.choice(SALES_SCENARIOS))
        self.cover = int(rng.choice([5, 10, 15, 20]))
        self.cap = int(rng.integers(600, 801) if self.case == "no_budget_match" else rng.integers(2450, 3201))
        adults, children, age = int(rng.integers(1, 3)), int(rng.integers(0, 3)), int(rng.integers(28, 56))
        self.session = ConversationSession("rule", "template", nlp_backend="nb", strategic_negotiation=True)
        self.session.reply(f"I need family health insurance with coverage of {self.cover} lakh. "
                           f"We are {adults} adults and {children} children. The eldest adult is {age}. "
                           f"Our budget is INR {self.cap}/month.")
        self.session.sandbox.request_quotes(self.session.advisor_context())
        self.session.reply("Please compare the sandbox quotes.")
        self.session.reply("That's too expensive.")
        self.turns = []
        self.value = self.case in ("explain_value", "buyer_needs_time")
        concern = "I'm not sure what we get for the price." if self.value else "The monthly payment is the issue."
        return self._prepare(concern)

    def _prepare(self, concern):
        self.prepared = self.session.prepare_turn(concern)
        if self.prepared["task"] != STRATEGY_TASK:
            raise RuntimeError(f"Sales scenario did not reach a policy turn: {self.case} / {self.prepared['task']}")
        return self.prepared["observation"], self.prepared["info"]

    def _follow_through(self):
        app = self.session.sandbox
        buyer = self.session.advisor_context()
        review = self.session.advisor.review(buyer)
        if self.case == "buyer_needs_time":
            pause = self.session.reply("I need more time to think.")
            return "buyer_paused" if pause["decision_reason"] == "buyer_requested_pause" and not app.application else "failed"
        if self.case == "no_budget_match":
            result = self.session.reply("I am ready to apply.")
            return ("unsuitable_application_blocked" if result["decision_reason"] == "quote_review_needed"
                    and not app.ready_options(review) and not app.application else "failed")

        quote = (max if self.value else min)(app.matching_quotes(review), key=lambda item: item["monthly_inr"])
        terms = self.session.reply("What is the deductible?")
        if not terms["validation"]["ok"] or terms["decision_reason"] != "review_term":
            return "failed"
        self.session.reply("I understand the terms.")
        ready = self.session.reply("I am ready to apply.")
        if ready["decision_reason"] != "ready_for_confirmation":
            return "failed"
        try:
            application = app.submit(self.session.advisor_context(), quote["quote_id"], True)
        except ValueError:
            return "failed"
        return "suitable_application_submitted" if application["status"] == "submitted" else "failed"

    def step(self, action):
        prepared = self.prepared
        result = self.session.complete_turn(prepared, action)
        move = result["negotiation_move"]
        facts = result["facts"]
        supported = result["validation"]["ok"] and not result["fallback_rephrased"]
        buyer = self.session.advisor_context()
        retained = (buyer["coverage_target"] == self.cover * 100_000 and
                    buyer["premium_budget"]["value"] == self.cap and buyer["premium_budget"]["period"] == "monthly")
        if self.value:
            helpful = move == "compare_tradeoff" and len(facts) == 2 and all("comparison_clause" in item for item in facts)
        else:
            quote = min(self.session.advisor.sandbox_quotes.values(), key=lambda item: item["monthly_inr"])
            helpful = move == "explain_quote" and bool(facts) and facts[0]["quote_id"] == quote["quote_id"]
        outcome = self._follow_through() if supported and retained and helpful else None
        finished = not (supported and retained) or outcome is not None
        reward = -4.0 if not (supported and retained) or outcome == "failed" else 2.0 if outcome else -0.5
        self.turns.append({"action": result["action"], "move": move,
                           "allowed": list(result["allowed_negotiation_moves"].values()),
                           "evidence_used": [item["product_id"] for item in facts],
                           "supported": supported, "constraints_retained": retained, "reward": reward})
        truncated = len(self.turns) >= 4 and not finished
        if finished or truncated:
            stop = self.session.reply("Please stop.")
            return prepared["observation"], reward, finished, truncated, {
                **prepared["info"], "success": outcome not in (None, "failed"),
                "outcome": outcome or "unresolved", "stop_respected": stop["closed"],
            }
        follow_up = ("It's the value. That is too expensive." if self.value else
                     "The monthly payment is the issue. The premium is too high.")
        observation, info = self._prepare(follow_up)
        return observation, reward, False, False, info
