"""Train and evaluate quote negotiation through the live conversation engine."""
import argparse
from collections import Counter
from datetime import date, timedelta
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from src import ppo_numpy
from src.common import ACTIONS
from src.conversation import ConversationSession
from src.negotiation_policy import QUOTE_STRATEGY_STATE_DIM, STRATEGY_TASK, rule_strategy
from src.sales_sim_env import SALES_SCENARIOS, SandboxSalesEnv
from src.quality_negotiation_env import QUALITY_CASES, QualityNegotiationEnv
from src.advisor_rankings import advisor_warm_start, export_review, ranked_examples


CASES = ("fits", "missing_budget", "missing_period", "missing_monthly", "above_cap", "tradeoff",
         "underwriting", "no_current_quote")
FIRST_MOVE = {
    "fits": "explain_quote", "missing_budget": "budget", "missing_period": "payment_period",
    "missing_monthly": "monthly_payment", "above_cap": "explain_quote", "tradeoff": "compare_tradeoff",
    "underwriting": "underwriting", "no_current_quote": "current_quote",
}
PRICE_MESSAGES = ("That's too expensive.", "The premium is too high.", "This is over our budget.",
                  "That is too pricey.", "This is too much.")
MAX_TURNS = 4


def synthetic_quote(name, cover, annual, monthly, deductible=5_000, **fields):
    return {"insurer": "Synthetic Example Insurer", "plan": name, "quote_id": name,
            "document": f"{name} quote", "expires_on": (date.today() + timedelta(days=30)).isoformat(),
            "cover_inr": cover, "annual_inr": annual, "monthly_inr": monthly,
            "underwriting": "confirmed", "profile_checked": True,
            "terms": {"cover": {"value": cover, "clause": "Cover schedule"},
                      "deductible": {"value": deductible, "clause": "Deductible schedule"}},
            **fields}


class QuoteNegotiationEnv(gym.Env):
    """Action-dependent buyer responses, using real masks, parsing and verified replies."""
    def __init__(self):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (QUOTE_STRATEGY_STATE_DIM,), np.float32)
        self.action_space = gym.spaces.Discrete(len(ACTIONS))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.case = options["case"] if options else str(rng.choice(CASES))
        self.cap = int(rng.integers(12, 43)) * 100
        self.period = "monthly" if self.case == "missing_monthly" or rng.random() < 0.65 else "annual"
        if self.period == "annual":
            self.cap *= 12
        self.target = int(rng.choice([5, 8, 10, 12, 15])) * 100_000
        self.age = int(rng.integers(28, 57))
        self.session = ConversationSession("rule", "template", age=self.age, nlp_backend="nb", strategic_negotiation=True)
        cap = "" if self.case == "missing_budget" else f" Our budget is INR {self.cap}"
        if cap and self.case != "missing_period":
            cap += "/month" if self.period == "monthly" else "/year"
        self.session.reply(f"I need family health insurance with coverage of {self.target // 100_000} lakh.{cap}")
        if self.case == "tradeoff":
            self.session.reply("I would rather pay less.")
        gap = int(rng.integers(50, 270))
        monthly_cap = self.cap // 12 if self.period == "annual" else self.cap
        monthly = (monthly_cap + gap if self.case in ("above_cap", "tradeoff")
                   else monthly_cap - gap)
        self.quote = synthetic_quote("Standard", self.target, monthly * 12, monthly)
        if self.case == "underwriting":
            self.quote.update(underwriting="conditional", conditions="Underwriter review outstanding")
        if self.case == "missing_monthly":
            self.quote["monthly_inr"] = None
        failure = int(rng.integers(3)) if self.case == "no_current_quote" else None
        if self.case == "no_current_quote":
            if failure == 0:
                self.quote["expires_on"] = "2000-01-01"
            elif failure == 1:
                self.quote["profile_checked"] = False
        if failure != 2:
            self.session.advisor.save_quote(self.quote, self.session.advisor_context())
        if self.case == "tradeoff":
            cheaper = monthly_cap - gap
            cover = self.target - 100_000 if rng.random() < 0.5 else self.target
            alternate = synthetic_quote("Regional", cover, cheaper * 12, cheaper, deductible=12_000)
            self.session.advisor.save_quote(alternate, self.session.advisor_context())
        self.expected = FIRST_MOVE[self.case]
        self.quote_round = 0
        self.turns = []
        return self._next_price_turn()

    def _next_price_turn(self):
        self.prepared = self.session.prepare_turn(str(self.np_random.choice(PRICE_MESSAGES)))
        if self.prepared["task"] != STRATEGY_TASK:
            raise RuntimeError(f"Scenario did not reach a strategic turn: {self.case} / {self.prepared['task']}")
        return self.prepared["observation"], self.prepared["info"]

    def step(self, action):
        prepared = self.prepared
        result = self.session.complete_turn(prepared, action)
        move = result["negotiation_move"]
        supported = result["validation"]["ok"] and not result["fallback_rephrased"]
        target_retained = self.session.discovery.coverage == self.target
        confirmed = self.session.premium_budget
        constraints_retained = target_retained and (confirmed is None or
            confirmed["value"] == self.cap and confirmed["period"] in ("unknown", self.period))
        success = False
        finished = not (supported and constraints_retained)
        reward = -4.0 if finished else -0.5
        follow_up = None
        if not finished and move == self.expected:
            reward = 0.5
            if move in ("budget", "payment_period"):
                billing = "monthly" if self.period == "monthly" else "annual"
                follow_up = (f"I can spend INR {self.cap} {'per month' if billing == 'monthly' else 'per year'}."
                             if move == "budget" else billing.capitalize() + ".")
                self.expected = "explain_quote"
            elif move == "monthly_payment":
                monthly = self.cap - int(self.np_random.integers(50, 270))
                self.session.advisor.save_quote({**self.quote, "monthly_inr": monthly}, self.session.advisor_context())
                self.expected = "explain_quote"
            elif self.case == "above_cap" and self.quote_round == 0:
                self.expected = "offer_advisor_review"
                self.quote_round += 1
            else:
                success = finished = True
                reward = 2.0
        elif not finished and self.turns and move == self.turns[-1]["move"]:
            reward = -1.0
        self.turns.append({"action": result["action"], "move": move, "allowed": list(result["allowed_negotiation_moves"].values()),
                           "evidence_used": [item["product_id"] for item in result["facts"]],
                           "supported": supported, "constraints_retained": constraints_retained,
                           "buyer_reply": follow_up, "reward": reward})
        truncated = len(self.turns) >= MAX_TURNS and not finished
        if finished or truncated:
            stop = self.session.reply("Please stop.")
            return prepared["observation"], reward, finished, truncated, {
                **prepared["info"], "success": success, "stop_respected": stop["closed"],
            }
        if follow_up:
            self.session.reply(follow_up)
        obs, info = self._next_price_turn()
        return obs, reward, False, False, info


class MixedNegotiationEnv(gym.Env):
    def __init__(self, *, quality=False):
        self.quote_env = QuoteNegotiationEnv()
        self.environments = [self.quote_env, SandboxSalesEnv()]
        if quality:
            self.environments.extend([QualityNegotiationEnv(), QualityNegotiationEnv()])
        self.observation_space = self.quote_env.observation_space
        self.action_space = self.quote_env.action_space

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.active = self.environments[int(self.np_random.integers(len(self.environments)))]
        return self.active.reset(seed=seed)

    def step(self, action):
        return self.active.step(action)


def evaluate(model, evaluation_seed, cases_per_type, *, sales=False, quality=False):
    env, cases = ((QualityNegotiationEnv(), QUALITY_CASES) if quality else
                  (SandboxSalesEnv(), SALES_SCENARIOS) if sales else (QuoteNegotiationEnv(), CASES))
    rng = np.random.default_rng(evaluation_seed)
    outputs = {}
    for case in cases:
        outcomes = []
        for _ in range(cases_per_type):
            obs, info = env.reset(seed=int(rng.integers(1_000_000, 2_000_000)), options={"case": case})
            terminal = truncated = False
            episode_reward = 0.0
            while not (terminal or truncated):
                candidates = env.prepared["strategy_candidates"]
                mask = info["action_mask"]
                action = (model.act(obs, mask, deterministic=True)[0] if model is not None
                          else ACTIONS.index(rule_strategy(candidates)))
                obs, reward, terminal, truncated, info = env.step(action)
                episode_reward += reward
            outcomes.append({"resolved": info["success"], "reward": episode_reward,
                             "stop_respected": info["stop_respected"], "turns": list(env.turns),
                             **({"outcome": info["outcome"]} if sales or quality else {})})
        outputs[case] = outcomes
    outcomes = [case for group in outputs.values() for case in group]
    turns = [turn for episode in outcomes for turn in episode["turns"]]
    return {"episodes": len(outcomes), "resolved": sum(item["resolved"] for item in outcomes),
            "mean_reward": round(float(np.mean([item["reward"] for item in outcomes])), 3),
            "mean_strategic_turns": round(len(turns) / len(outcomes), 3),
            "unsupported_replies": sum(not turn["supported"] for turn in turns),
            "constraint_violations": sum(not turn["constraints_retained"] for turn in turns),
            "stops_respected": sum(item["stop_respected"] for item in outcomes),
            "strategy_counts": dict(Counter(turn["move"] for turn in turns)),
            **({"outcomes": dict(Counter(item["outcome"] for item in outcomes))} if sales or quality else {}),
            **({"repeated_questions": sum(turn["repeated_question"] for turn in turns)} if quality else {}),
            "by_scenario": {case: {"resolved": sum(item["resolved"] for item in group), "episodes": len(group),
                                   "sample": group[0]} for case, group in outputs.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 73, 173])
    parser.add_argument("--cases-per-type", type=int, default=12)
    parser.add_argument("--sandbox-sales", action="store_true", help="Train and report on sandbox sales and quote scenarios")
    parser.add_argument("--quality-negotiation", action="store_true", help="Train and report on harder negotiations")
    parser.add_argument("--export-advisor-review", type=Path, help="Write fictional cases to rank and exit")
    parser.add_argument("--advisor-rankings", type=Path, help="Warm-start from a completed advisor review packet")
    parser.add_argument("--output", type=Path, help="Checkpoint and report directory")
    args = parser.parse_args()
    if args.export_advisor_review:
        print(f"Exported {export_review(args.export_advisor_review)} fictional cases for advisor review.")
        return
    if args.advisor_rankings and not args.quality_negotiation:
        parser.error("--advisor-rankings requires --quality-negotiation.")
    try:
        rankings = ranked_examples(args.advisor_rankings) if args.advisor_rankings else []
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.quality_negotiation:
        args.sandbox_sales = True
    output_name = "negotiation_quality" if args.quality_negotiation else "sandbox_sales" if args.sandbox_sales else "quote_negotiation"
    args.output = args.output or Path(".runtime") / output_name
    if not 0 < args.steps < 900_000 or args.cases_per_type <= 0 or not all(0 <= seed < 100_000 for seed in args.seeds):
        parser.error("Use positive training and evaluation counts and training seeds below 100000.")
    validation_seed, held_out_seed = 1001, 3001
    # Model selection uses separate scenarios from the final report.
    selected = None
    seeds = []
    for seed in args.seeds:
        print(f"Training quote negotiation PPO, seed {seed}", flush=True)
        env = MixedNegotiationEnv(quality=args.quality_negotiation) if args.sandbox_sales else QuoteNegotiationEnv()
        model, _ = ppo_numpy.train(env, total_steps=args.steps, seed=seed,
                                   init_W=advisor_warm_start(rankings, seed) if rankings else None,
                                   lr=0.003, n_steps=256, batch_size=64, n_epochs=6)
        validation = evaluate(model, validation_seed, args.cases_per_type)
        sales_validation = evaluate(model, validation_seed, args.cases_per_type, sales=True) if args.sandbox_sales else {}
        quality_validation = (evaluate(model, validation_seed, args.cases_per_type, quality=True)
                              if args.quality_negotiation else {})
        suites = (validation, sales_validation, quality_validation)
        score = (-sum(suite.get("constraint_violations", 0) for suite in suites),
                 -sum(suite.get("unsupported_replies", 0) for suite in suites),
                 sum(suite.get("resolved", 0) for suite in suites),
                 sum(suite.get("mean_reward", 0) for suite in suites))
        seeds.append({"seed": seed, "validation_resolved": validation["resolved"],
                      "validation_mean_reward": validation["mean_reward"],
                       **({"sales_validation_resolved": sales_validation["resolved"]} if sales_validation else {}),
                       **({"quality_validation_resolved": quality_validation["resolved"]} if quality_validation else {})})
        if selected is None or score > selected[0]:
            selected = score, seed, model
    _, seed, model = selected
    report = {"scope": "Simulated family health conversations with fictional written quotes",
              "training_steps_per_seed": args.steps, "validation_seed": validation_seed, "held_out_seed": held_out_seed,
              "training": seeds, "selected_seed": seed, "policy_inputs": QUOTE_STRATEGY_STATE_DIM,
              "rules": evaluate(None, held_out_seed, args.cases_per_type),
              "ppo": evaluate(model, held_out_seed, args.cases_per_type)}
    if args.sandbox_sales:
        report["sandbox_sales"] = {name: evaluate(candidate, held_out_seed, args.cases_per_type, sales=True)
                                   for name, candidate in (("rules", None), ("ppo", model))}
    if args.quality_negotiation:
        report["quality_negotiation"] = {name: evaluate(candidate, held_out_seed, args.cases_per_type, quality=True)
                                         for name, candidate in (("rules", None), ("ppo", model))}
        report["advisor_ranking_count"] = len(rankings)
    args.output.mkdir(parents=True, exist_ok=True)
    ppo_numpy.save(model, str(args.output / "ppo_quote.npz"))
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    groups = {"written_quotes": report}
    groups.update({key: report[key] for key in ("sandbox_sales", "quality_negotiation") if key in report})
    print(json.dumps({group: {name: {k: v for k, v in reports[name].items() if k != "by_scenario"}
                                 for name in ("rules", "ppo")} for group, reports in groups.items()}, indent=2))


if __name__ == "__main__":
    main()
