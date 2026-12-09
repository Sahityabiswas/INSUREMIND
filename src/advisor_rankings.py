"""Export fictional negotiation cases for advisor ranking and warm-start PPO from the reviews."""
import json

import numpy as np

from .common import ACTIONS
from .negotiation_policy import QUOTE_STRATEGY_STATE_DIM, strategy_reply
from .ppo_numpy import LinearPPO
from .quality_negotiation_env import QUALITY_CASES, QualityNegotiationEnv

REVIEW_SEED_BASE = 2_000_000


def export_review(path):
    env = QualityNegotiationEnv()
    rows = []
    for index, case in enumerate(QUALITY_CASES):
        for seed in (REVIEW_SEED_BASE + index * 10, REVIEW_SEED_BASE + index * 10 + 1):
            env.reset(seed=seed, options={"case": case})
            prepared = env.prepared
            choices = prepared["strategy_candidates"]
            rows.append({"case": case, "seed": seed, "buyer_message": prepared["text"],
                         "buyer": env.session.advisor_context(),
                         "options": [{"move": option["move"], "reply": strategy_reply(action, option, prepared["state"])}
                                     for action, option in choices.items()],
                         "ranked_moves": []})
    packet = {"version": 1, "instructions": "Rank allowed move IDs in order of preference. Leave unreviewed rows empty.",
              "scope": "Fictional family health cases. No buyer recordings.", "rows": rows}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(packet, indent=2) + "\n", encoding="utf-8")
    return len(rows)


def ranked_examples(path):
    packet = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(packet, dict) or packet.get("version") != 1 or not isinstance(packet.get("rows"), list):
        raise ValueError("Use a version 1 advisor review packet.")
    env = QualityNegotiationEnv()
    examples = []
    seen = set()
    for row in packet["rows"]:
        if not isinstance(row, dict) or not isinstance(row.get("ranked_moves"), list):
            raise ValueError("Each review row requires a ranked_moves list.")
        moves = row["ranked_moves"]
        if not moves:
            continue
        case, seed = row.get("case"), row.get("seed")
        if (not isinstance(case, str) or case not in QUALITY_CASES or type(seed) is not int or seed < REVIEW_SEED_BASE
                or (case, seed) in seen or any(not isinstance(move, str) for move in moves) or len(set(moves)) != len(moves)):
            raise ValueError("Review each synthetic case and seed once with distinct permitted moves.")
        observed, info = env.reset(seed=seed, options={"case": case})
        choices = {option["move"]: action for action, option in env.prepared["strategy_candidates"].items()}
        if any(move not in choices for move in moves):
            raise ValueError(f"The ranking contains an unavailable move for {case}.")
        target = np.zeros(len(ACTIONS))
        for rank, move in enumerate(moves):
            target[ACTIONS.index(choices[move])] = 0.25 ** rank
        target /= target.sum()
        examples.append((observed, info["action_mask"], target))
        seen.add((case, seed))
    if not examples:
        raise ValueError("The review packet contains no completed rankings.")
    return examples


def advisor_warm_start(examples, seed):
    model = LinearPPO(QUOTE_STRATEGY_STATE_DIM, len(ACTIONS), seed=seed)
    observations, masks, targets = map(np.asarray, zip(*examples))
    for _ in range(100):
        error = targets - model.probs(observations, masks)
        model.W += 0.05 * (observations.T @ error) / len(observations)
    return model.W
