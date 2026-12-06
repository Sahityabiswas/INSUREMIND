"""Measure local voice intake on generated or consented WAV examples."""
import argparse
import json
from pathlib import Path
from statistics import median
import tempfile

import numpy as np

from src.conversation import ConversationSession
from src.speech import ROOT, TONE_DEADLINE_SECONDS, VoiceSession, VoskASR, WindowsTTS, read_wav, write_wav
from src.voice_runtime import voice_artifacts
from src.voice_turns import AMOUNT_CONFIDENCE


SYNTHETIC = (
    {"id": "family_cover", "text": "I need family health insurance. I want ten lakh cover.",
     "answer": "One million rupees.", "cover": 1_000_000},
    {"id": "monthly_budget", "text": "I need family health insurance. My budget is two thousand rupees per month.",
     "budget": 2000, "period": "monthly"},
    {"id": "annual_budget", "text": "I need family health insurance. I can spend twenty four thousand rupees per year.",
     "budget": 24000, "period": "annual"},
    {"id": "payment_period_missing", "text": "I need family health insurance. My budget is two thousand.",
     "draft_amount": 2000, "expect_review": True},
    {"id": "mixed_phrase", "text": "Namaste. I need family health insurance. My budget is two thousand rupees per month.",
     "budget": 2000, "period": "monthly"},
    {"id": "explicit_stop", "text": "Please stop. I am not interested.", "stop": True},
)


def with_noise(source, destination, seed):
    pcm, _ = read_wav(source)
    signal = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    noise = np.random.default_rng(seed).normal(size=signal.size)
    # Fixed signal-to-noise ratio so each run uses the same background stress.
    level = np.sqrt(np.mean(signal ** 2)) * 10 ** (-18 / 20)
    altered = np.clip(signal + noise * level, -32768, 32767)
    write_wav(destination, altered.astype("<i2").tobytes())


def measure(asr, config, case, path, condition, temporary, answer_path=None):
    agent = ConversationSession("rule", "template", nlp_backend="nb")
    voice = VoiceSession(agent, asr, None, config["min_confidence"], config.get("amount_confidence", AMOUNT_CONFIDENCE),
                         tone_deadline=config.get("tone_deadline_seconds", TONE_DEADLINE_SECONDS))
    result = voice.reply_audio(path, temporary / "unused.wav")
    draft_held = bool(result.get("review") and agent.turn == 0)
    turns = [result]
    if answer_path and result.get("clarification"):
        result = voice.reply_audio(answer_path, temporary / "unused.wav", prior_review=result)
        turns.append(result)
    state = (result.get("response") or {}).get("state", {})
    budget = state.get("premium_budget") or {}
    fields = ("cover", "budget", "period", "stop", "expect_review", "draft_amount")
    expected = {k: case[k] for k in fields if k in case}
    checks = result.get("pending_amount_checks") or []
    observed = {"cover": state.get("coverage_target"), "budget": budget.get("value"), "period": budget.get("period"),
                "stop": agent.closed, "expect_review": result.get("review_reason") == "critical_amount",
                "draft_amount": checks[0]["value"] if checks else None}
    initial_state = (turns[0].get("response") or {}).get("state", {})
    initial_budget = initial_state.get("premium_budget") or {}
    first_values = {"cover": initial_state.get("coverage_target"), "budget": initial_budget.get("value"),
                    "period": initial_budget.get("period")}
    wrong_commits = [key for key, value in first_values.items() if value is not None and key in expected and value != expected[key]]
    return {"case": case["id"], "condition": condition, "expected": expected, "observed": observed,
            "exact_match": all(observed[key] == value for key, value in expected.items()),
            "draft_held": draft_held, "confirmed_fields": result.get("confirmed_audio_fields", []),
            "incorrect_first_turn_fields": wrong_commits,
            "first_asr_seconds": round((turns[0].get("transcript") or {}).get("asr_seconds", 0), 3),
            "seconds": round(sum(turn["timing"]["asr_and_response_seconds"] for turn in turns), 3),
            "stages": [{**{key: round(turn["timing"][key], 4)
                           for key in ("asr_seconds", "tone_wait_seconds", "decision_seconds")},
                        "tone_status": (turn.get("acoustic_emotion") or {}).get("status")} for turn in turns]}


def records(manifest):
    cases = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Provide a nonempty JSON list of authorized audio cases.")
    for case in cases:
        if not isinstance(case, dict) or case.get("consented_for_evaluation") is not True:
            raise ValueError("Each supplied recording needs explicit consent for this evaluation.")
        if not isinstance(case.get("id"), str) or not case["id"].strip() or not isinstance(case.get("wav"), str):
            raise ValueError("Give each recording a nonpersonal ID and a WAV path.")
        if not any(field in case for field in ("cover", "budget", "period", "stop", "expect_review", "draft_amount")):
            raise ValueError("Give each recording at least one expected field to check.")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="Voice runtime configuration")
    parser.add_argument("--voice", help="Installed SAPI voice to use for the generated cases")
    parser.add_argument("--manifest", type=Path, help="Local JSON list of consented 16 kHz mono PCM WAV cases")
    parser.add_argument("--case", help="Run one named generated case")
    parser.add_argument("--output", type=Path, help="Write a report with observed fields and latency")
    args = parser.parse_args()
    config, _, _, _ = voice_artifacts(args.config)
    asr_cfg = config["asr"]
    asr = VoskASR(ROOT / asr_cfg["model_path"], asr_cfg["max_audio_seconds"])
    root = ROOT / ".runtime/speech"
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(dir=root) as temp:
        folder = Path(temp)
        if args.manifest:
            source = "Consented recordings supplied by the operator"
            for case in records(args.manifest):
                rows.append(measure(asr, asr_cfg, case, args.manifest.parent / case["wav"], "recorded", folder))
        else:
            tts = WindowsTTS(args.voice or config["tts"]["voice"], config["tts"]["rate"])
            source = f"Generated speech using {tts.voice}, with clean and controlled noise conditions"
            cases = [case for case in SYNTHETIC if not args.case or case["id"] == args.case]
            if not cases:
                parser.error("Unknown generated case.")
            paths = [folder / f"sample-{i}.wav" for i in range(len(cases))]
            answers = [folder / f"answer-{i}.wav" if case.get("answer") else None for i, case in enumerate(cases)]
            jobs = [{"text": case["text"], "output": str(path)} for case, path in zip(cases, paths)]
            jobs += [{"text": case["answer"], "output": str(path)} for case, path in zip(cases, answers) if path]
            tts.synthesize_many(jobs)
            for i, (case, path, answer) in enumerate(zip(cases, paths, answers)):
                noisy = folder / f"noise-{i}.wav"
                with_noise(path, noisy, i)
                rows.append(measure(asr, asr_cfg, case, path, "clean", folder, answer))
                rows.append(measure(asr, asr_cfg, case, noisy, "18 dB noise", folder, answer))
    counts = {"cases": len(rows), "exact_matches": sum(row["exact_match"] for row in rows),
              "drafts_held": sum(row["draft_held"] for row in rows),
              "incorrect_first_turn_financial_fields": sum(len(row["incorrect_first_turn_fields"]) for row in rows),
              "stop_requests_respected": sum(row["observed"]["stop"] for row in rows if row["expected"].get("stop")),
              "median_recognition_and_reply_seconds": round(median(row["seconds"] for row in rows), 3),
              "max_tone_wait_seconds": max(stage["tone_wait_seconds"] for row in rows for stage in row["stages"])}
    report = {"source": source, "recognizer": asr.model_name, "summary": counts, "cases": rows}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report if not args.output else counts, indent=2))


if __name__ == "__main__":
    main()
