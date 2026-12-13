"""Local demonstration UI backed by the existing conversation engine."""
import argparse
import csv
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import hashlib
import importlib.util
import mimetypes
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from urllib.error import URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import urlopen
import uuid

from src.common import NEEDS, PROFILES
from src.conversation import ConversationSession
from src.generation import GENERATORS, HostedClient, OllamaClient, OpenRouterClient
from src.negotiation_policy import QUOTE_STRATEGY_STATE_DIM
from src.speech import TONE_DEADLINE_SECONDS
from src.state_products import PRODUCTS, eligible, product_presentation
from src.family_negotiation import PRACTICE_CASE
from src.health_reference import PLAN
from src.voice_runtime import voice_artifacts, voice_conversation
from src.understanding import selected_backend, status as understanding_status

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
MAX_MESSAGE = 2000
SESSION_TTL = 3600
MAX_AUDIO_BYTES = 16000 * 2 * 30 + 4096


class APIError(Exception):
    def __init__(self, status, message, *, code=None):
        super().__init__(message)
        self.status = status
        self.code = code


def now():
    return datetime.now(timezone.utc).isoformat()


def validate_settings(data):
    settings = {"age": data.get("age", 35), "budget": data.get("budget", "low"),
                "profile": data.get("profile", "FAMILY_ORIENTED"),
                "policy": data.get("policy", "ppo"), "generator": data.get("generator", "hybrid"),
                "pipeline": data.get("pipeline", "text"), "nlp_backend": data.get("nlp_backend", selected_backend())}
    if type(settings["age"]) is not int or not 18 <= settings["age"] <= 100:
        raise APIError(400, "Buyer age must be a whole number between 18 and 100.")
    options = {"budget": ("low", "mid", "high", "unknown"), "profile": PROFILES,
               "policy": ("ppo", "rule"), "generator": GENERATORS,
               "pipeline": ("text", "voice"), "nlp_backend": ("transformer", "nb")}
    for key, values in options.items():
        if settings[key] not in values:
            raise APIError(400, f"Invalid {key}.")
    practice = data.get("practice_scenario")
    if practice is not None:
        if practice not in (PRACTICE_CASE, PRACTICE_CASE + "_written"):
            raise APIError(400, "Invalid practice scenario.")
        settings["practice_scenario"] = practice
    return settings


@dataclass
class DemoSession:
    settings: dict
    engine: ConversationSession
    created: str = field(default_factory=now)
    touched: float = field(default_factory=time.monotonic)
    history: list = field(default_factory=list)
    requests: dict = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    voice_draft_id: str | None = None

    def snapshot(self, identifier):
        return {"id": identifier, "settings": self.settings, "created": self.created,
                "closed": self.engine.closed, "history": self.history,
                "has_advisor_records": bool(self.engine.advisor.has_quotes or self.engine.advisor.current_policy or self.engine.sandbox.application)}


class SessionStore:
    def __init__(self):
        self.sessions = {}
        self.lock = threading.Lock()
        self.speech_lock = threading.Lock()
        self.tts_lock = threading.Lock()
        self.asr = None

    def create(self, data):
        settings = validate_settings(data)
        arguments = {key: value for key, value in settings.items() if key != "pipeline"}
        try:
            engine = voice_conversation(**arguments) if settings["pipeline"] == "voice" else ConversationSession(**arguments)
        except (RuntimeError, OSError, ValueError) as exc:
            raise APIError(503, f"Agent artifacts unavailable: {exc}") from exc
        if settings["generator"] in ("ollama", "hybrid"):
            engine.generator.client = OllamaClient(model=os.environ.get("INSURANCE_LLM_MODEL", "llama3.2:3b"),
                                                   profile="voice" if settings["generator"] == "hybrid" else "standard")
        record = DemoSession(settings, engine)
        with self.lock:
            expired = [key for key, value in self.sessions.items()
                       if time.monotonic() - value.touched > SESSION_TTL and not value.lock.locked()]
            for key in expired:
                del self.sessions[key]
            if len(self.sessions) >= 100:
                raise APIError(503, "Too many active sessions. Restart the demo server to clear them.")
            identifier = uuid.uuid4().hex
            self.sessions[identifier] = record
        return record.snapshot(identifier)

    def get(self, identifier):
        with self.lock:
            record = self.sessions.get(identifier)
            if record is None or time.monotonic() - record.touched > SESSION_TTL:
                raise APIError(404, "Session expired. Start a new conversation.")
            record.touched = time.monotonic()
        return record

    def advisor_case(self, identifier, operation="review", data=None):
        record = self.get(identifier)
        if not record.lock.acquire(blocking=False):
            raise APIError(409, "A response is still being generated for this session.")
        try:
            case = record.engine.advisor
            sandbox = record.engine.sandbox
            buyer = record.engine.advisor_context()
            if operation != "review" and buyer["closed"]:
                raise APIError(409, "The buyer ended this conversation.")
            if operation == "quotes":
                case.save_quote(data, buyer)
            elif operation == "existing-policy":
                case.save_policy(data, buyer)
            elif operation == "advisor-handoff":
                return case.handoff(buyer, data.get("consent"))
            elif operation == "sandbox-quotes":
                sandbox.request_quotes(buyer)
            elif operation == "sandbox-applications":
                sandbox.submit(buyer, data.get("quote_id"), data.get("consent"))
            elif operation == "sandbox-review":
                sandbox.simulate_review(data.get("application_id"))
            review = case.review(buyer)
            return {**review, "sandbox": sandbox.snapshot(review)}
        except ValueError as error:
            raise APIError(400, str(error)) from error
        finally:
            record.lock.release()

    def reply(self, identifier, data):
        text, request_id = data.get("message"), data.get("request_id")
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_MESSAGE:
            raise APIError(400, f"Message must contain 1 to {MAX_MESSAGE} characters.")
        transcript_id = data.get("transcript_request_id")
        if transcript_id is not None and (not isinstance(transcript_id, str) or not 1 <= len(transcript_id) <= 80):
            raise APIError(400, "Invalid transcript reference.")
        fingerprint = "text:" + hashlib.sha256(json.dumps([text.strip(), transcript_id]).encode()).hexdigest()
        with self.turn_record(identifier, request_id, fingerprint) as (record, previous):
            if previous is not None:
                return previous
            voice = None
            if transcript_id is not None:
                draft = record.requests.get(transcript_id, {}).get("result", {})
                if record.voice_draft_id != transcript_id or not draft.get("review") or not draft.get("transcript"):
                    raise APIError(400, "That transcript is unavailable in this session. Please record again.")
                voice = {"transcript": draft["transcript"], "reviewed": True, "timing": dict(draft.get("timing", {})),
                         "acoustic_emotion": draft.get("acoustic_emotion"),
                          "confirmed_audio_fields": draft.get("confirmed_audio_fields", []),
                         "corrected": text.strip() != draft["transcript"]["normalized_text"]}
            started = time.monotonic()
            result = record.engine.reply(text.strip(), acoustic=voice.get("acoustic_emotion") if voice else None)
            if voice:
                voice["timing"]["decision_seconds"] = time.monotonic() - started
            entry = self.append_entry(record, text.strip(), result, request_id, started, voice)
            record.voice_draft_id = None
            self.remember(record, request_id, fingerprint, entry)
            return entry

    @contextmanager
    def turn_record(self, identifier, request_id, fingerprint):
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 80:
            raise APIError(400, "A request identifier is required.")
        record = self.get(identifier)
        if not record.lock.acquire(blocking=False):
            raise APIError(409, "A response is still being generated for this session.")
        try:
            if request_id in record.requests:
                previous = record.requests[request_id]
                if previous["fingerprint"] != fingerprint:
                    raise APIError(409, "This request identifier was already used for another input.")
                yield record, previous["result"]
                return
            if record.engine.closed:
                raise APIError(409, "This conversation has ended. Start a new session.")
            if len(record.history) >= 40:
                raise APIError(409, "This demo session reached 40 turns. Start a new session.")
            if len(record.requests) >= 80:
                raise APIError(409, "This session reached its input-attempt limit. Start a new session.")
            yield record, None
        finally:
            record.lock.release()

    @staticmethod
    def append_entry(record, text, response, request_id, started, voice=None):
        entry = {"turn": len(record.history) + 1, "customer": text, "response": response,
                 "request_id": request_id, "timestamp": now(), "input_mode": "voice" if voice else "text",
                 "duration_ms": round((time.monotonic() - started) * 1000)}
        if voice:
            entry["voice"] = voice
        record.history.append(entry)
        return entry

    @staticmethod
    def remember(record, request_id, fingerprint, result):
        record.requests[request_id] = {"fingerprint": fingerprint, "result": result}
        record.touched = time.monotonic()

    def reply_audio(self, identifier, audio, request_id, review=False, clarification_id=None):
        from src.openrouter_audio import OpenRouterAudio, audio_enabled
        from src.openrouter_models import TRANSCRIBE
        from src.speech import SpeechError, VoskASR, VoiceSession, normalize_spoken_text, read_wav
        from src.voice_turns import AMOUNT_CONFIDENCE
        if clarification_id is not None and (not isinstance(clarification_id, str) or not 1 <= len(clarification_id) <= 80):
            raise APIError(400, "Invalid voice confirmation reference.")
        fingerprint = ("preview:" if review else "audio:") + hashlib.sha256(audio).hexdigest() + ":" + (clarification_id or "")
        with self.turn_record(identifier, request_id, fingerprint) as (record, previous):
            if previous is not None:
                return previous
            if record.settings["pipeline"] != "voice":
                raise APIError(409, "Select the voice-trained pipeline and apply the profile first.")
            prior_review = None
            if clarification_id is not None:
                prior_review = record.requests.get(clarification_id, {}).get("result", {})
                if record.voice_draft_id != clarification_id or not prior_review.get("pending_amount_checks"):
                    raise APIError(400, "That voice question is unavailable. Please record the full turn again.")
            if not self.speech_lock.acquire(blocking=False):
                raise APIError(503, "Speech recognition is busy. Please retry.", code="recognition_busy")
            try:
                config, _, _, _ = voice_artifacts()
                folder = ROOT / ".runtime/speech"
                folder.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=folder) as tmp:
                    incoming, outgoing = Path(tmp) / "buyer.wav", Path(tmp) / "agent.wav"
                    incoming.write_bytes(audio)
                    # Reject bad uploads before loading speech models or advancing the conversation.
                    try:
                        _, audio_seconds = read_wav(incoming, config["asr"]["max_audio_seconds"])
                    except SpeechError as exc:
                        raise APIError(400, str(exc)) from exc
                    if self.asr is None:
                        self.asr = VoskASR(ROOT / config["asr"]["model_path"], config["asr"]["max_audio_seconds"])
                    started = time.monotonic()
                    cfg = config["asr"]
                    voice = VoiceSession(record.engine, self.asr, None, cfg["min_confidence"],
                                         cfg.get("amount_confidence", AMOUNT_CONFIDENCE),
                                          tone_deadline=cfg.get("tone_deadline_seconds", TONE_DEADLINE_SECONDS))
                    result = voice.reply_audio(incoming, outgoing, review=review and prior_review is None,
                                               prior_review=prior_review)
                    if (review and prior_review is None and not result["accepted"] and not result.get("pending_amount_checks")
                            and audio_enabled("transcription")):
                        draft_started = time.monotonic()
                        text = OpenRouterAudio().transcribe_for_review(audio)
                        if text:
                            normalized = normalize_spoken_text(text)
                            duration = time.monotonic() - draft_started
                            result.update(review=True, review_reason="hosted_transcription", draft_text=normalized,
                                          transcript={"text": text, "normalized_text": normalized, "confidence": None,
                                                      "model": TRANSCRIBE, "number_normalizer": None,
                                                      "audio_seconds": audio_seconds, "asr_seconds": duration})
                            result["timing"]["asr_seconds"] += duration
                            result["timing"]["asr_and_response_seconds"] += duration
                            result["timing"]["total_seconds"] += duration
                result.pop("audio_path", None)
                entry = None
                if result["response"] is not None:
                    confirmed = result.get("confirmed_audio_fields", [])
                    entry = self.append_entry(record, result["accepted_text"], result["response"],
                                              request_id, started,
                                              {"transcript": result["transcript"], "timing": result["timing"],
                                               "acoustic_emotion": result.get("acoustic_emotion"),
                                                "confirmed_audio_fields": confirmed,
                                                "reviewed": bool(confirmed), "corrected": result["accepted_text"] != result["transcript"]["normalized_text"],
                                               "spoken_text": result["spoken_text"]})
                result["entry"] = entry
                if result.get("review") and result.get("transcript"):
                    result["request_id"] = request_id
                    record.voice_draft_id = request_id
                else:
                    record.voice_draft_id = None
                self.remember(record, request_id, fingerprint, result)
                return result
            except (SpeechError, ImportError) as exc:
                raise APIError(503, f"Speech recognition unavailable: {exc}") from exc
            finally:
                self.speech_lock.release()

    def speak(self, identifier, turn=None, transcript_request_id=None, *, include_timing=False):
        from src.speech import SpeechError, configured_tts
        from src.voice_turns import spoken_response
        record = self.get(identifier)
        with record.lock:
            if isinstance(transcript_request_id, str) and turn is None:
                draft = record.requests.get(transcript_request_id, {}).get("result", {})
                if record.voice_draft_id != transcript_request_id or not draft.get("clarification"):
                    raise APIError(400, "Choose an active voice confirmation question.")
                text = draft["clarification"]["prompt"]
            else:
                if type(turn) is not int or not 1 <= turn <= len(record.history) or transcript_request_id is not None:
                    raise APIError(400, "Choose an existing response turn.")
                entry = record.history[turn - 1]
                text = spoken_response(entry["response"], brief=bool(entry.get("voice")))
        if not self.tts_lock.acquire(blocking=False):
            raise APIError(503, "Speech synthesis is busy. Please retry playback.", code="synthesis_busy")
        try:
            config, _, _, _ = voice_artifacts()
            folder = ROOT / ".runtime/speech"
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                path = Path(tmp) / "agent.wav"
                started = time.perf_counter()
                configured_tts(config["tts"]).synthesize(text, path)
                synthesis_ms = (time.perf_counter() - started) * 1000
                audio = path.read_bytes()
                return (audio, synthesis_ms) if include_timing else audio
        except (SpeechError, OSError) as exc:
            raise APIError(503, f"Speech output unavailable: {exc}") from exc
        finally:
            self.tts_lock.release()


def runtime_status():
    from src.openrouter_audio import audio_enabled
    from src.speech import SpeechError, configured_tts

    config, output, checkpoint, nlp_path = voice_artifacts()
    checkpoints = {backend: voice_artifacts(backend=backend)[2].relative_to(ROOT).as_posix() for backend in ("nb", "transformer")}
    asr_ready = (ROOT / config["asr"]["model_path"] / "am/final.mdl").is_file()
    recognizer_available = importlib.util.find_spec("vosk") is not None
    quote_checkpoint = os.environ.get("INSURANCE_QUOTE_PPO_CHECKPOINT")
    try:
        configured_tts(config["tts"])
        tts_available = True
    except SpeechError:
        tts_available = False
    return {"ppo_ready": (ROOT / "results/checkpoints/ppo.npz").is_file(),
             "quote_negotiation": {"configured": bool(quote_checkpoint),
                                   "checkpoint_present": bool(quote_checkpoint and (ROOT / quote_checkpoint).is_file()),
                                   "policy_state_dim": QUOTE_STRATEGY_STATE_DIM},
            "understanding": understanding_status(),
            "voice": {"ppo_ready": checkpoint.is_file(), "nlp_ready": nlp_path.is_file(),
                      "asr_ready": asr_ready and recognizer_available, "tts_available": tts_available,
                      "openrouter_speech": audio_enabled("speech"),
                      "openrouter_transcription": audio_enabled("transcription"),
                      "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
                      "checkpoints": checkpoints,
                      "results_dir": output.relative_to(ROOT).as_posix(),
                      "environment": config["training"]["environment_version"],
                      "max_audio_seconds": config["asr"]["max_audio_seconds"],
                      "min_confidence": config["asr"]["min_confidence"],
                       "tone_deadline_seconds": config["asr"].get("tone_deadline_seconds", TONE_DEADLINE_SECONDS)}}


def recorded_results(pipeline):
    if pipeline == "understanding":
        from src.understanding import config
        path = ROOT / config()["model_dir"] / "evaluation.json"
        if not path.is_file():
            raise APIError(404, "No transformer evaluation found. Run python train_understanding.py first.")
        return {"pipeline": pipeline, "source": path.relative_to(ROOT).as_posix(),
                "evaluation": json.loads(path.read_text(encoding="utf-8"))}
    if pipeline == "text":
        path = ROOT / "results/metrics/rl_comparison.csv"
        if not path.is_file():
            raise APIError(404, "No text evaluation found. Run python run_all.py first.")
        with path.open(newline="", encoding="utf-8") as source:
            metrics = [{key: value if key == "agent" else float(value) for key, value in row.items()}
                       for row in csv.DictReader(source)]
        return {"pipeline": pipeline, "metrics": metrics, "source": path.relative_to(ROOT).as_posix()}
    if pipeline != "voice":
        raise APIError(400, "Invalid evaluation pipeline.")
    _, output, _, _ = voice_artifacts()
    evaluation = output / "evaluation.json"
    provenance = output / "evaluation_provenance.json"
    if not evaluation.is_file() or not provenance.is_file():
        raise APIError(404, "No voice evaluation found. Run python train_voice.py first.")
    data = json.loads(evaluation.read_text(encoding="utf-8"))
    training = json.loads(provenance.read_text(encoding="utf-8"))["config"]["training"]
    run_path = output / "run.json"
    run = json.loads(run_path.read_text(encoding="utf-8")) if run_path.is_file() else {}
    if run.get("quick"):
        training = {**training, **run["effective_training"], "smoke_test": True}
    speech = output / "speech_metrics.json"
    return {"pipeline": pipeline, "aggregate": data["aggregate"], "training": training,
            "source": evaluation.relative_to(ROOT).as_posix(),
            "speech": json.loads(speech.read_text(encoding="utf-8")) if speech.is_file() else None}


def model_status():
    model = os.environ.get("INSURANCE_LLM_MODEL", "llama3.2:3b")
    try:
        with urlopen("http://localhost:11434/api/tags", timeout=2) as response:
            names = [item["name"] for item in json.load(response).get("models", [])]
    except (OSError, ValueError, KeyError, URLError):
        return {"online": False, "ready": False, "loaded": False, "model": model, "models": []}
    loaded = False
    try:
        with urlopen("http://localhost:11434/api/ps", timeout=2) as response:
            loaded = any(item.get("name") == model for item in json.load(response).get("models", []))
    except (OSError, ValueError, KeyError, URLError):
        pass
    return {"online": True, "ready": model in names, "loaded": loaded, "model": model, "models": names}


def prepare_local_model():
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        status = model_status()
        if status["online"]:
            if status["ready"] and not status["loaded"]:
                try:
                    OllamaClient(status["model"], profile="voice").prepare()
                except (OSError, ValueError, KeyError) as error:
                    print(f"Local model warm-up failed: {type(error).__name__}", flush=True)
            return
        time.sleep(1)


def start_local_ollama(*, cpu_only=False):
    executable = ROOT / ".runtime" / "ollama" / "ollama.exe"
    if model_status()["online"] or not executable.is_file():
        return
    runtime = ROOT / ".runtime"
    for folder in ("models", "tmp"):
        (runtime / folder).mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(OLLAMA_MODELS=str(runtime / "models"), TEMP=str(runtime / "tmp"),
                       TMP=str(runtime / "tmp"), TMPDIR=str(runtime / "tmp"))
    if cpu_only:
        environment.update(OLLAMA_LLM_LIBRARY="cpu", OLLAMA_VULKAN="false", CUDA_VISIBLE_DEVICES="-1",
                           HIP_VISIBLE_DEVICES="-1", GGML_VK_VISIBLE_DEVICES="-1")
    with (runtime / "ollama-server.log").open("a", encoding="utf-8") as log:
        subprocess.Popen([str(executable), "serve"], stdout=log, stderr=subprocess.STDOUT, env=environment,
                         creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)


class DemoServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler=None):
        super().__init__(address, handler or DemoHandler)
        self.store = SessionStore()


class DemoHandler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def send_content(self, status, content, kind="application/json; charset=utf-8", *, server_timing=None):
        if kind.startswith("application/json"):
            content = json.dumps(content, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Permissions-Policy", "microphone=(self)")
        if server_timing:
            self.send_header("Server-Timing", server_timing)
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; "
                         "style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; media-src 'self' blob:; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(content)

    def validate_origin(self):
        port = self.server.server_port
        hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        if self.headers.get("Host") not in hosts:
            raise APIError(403, "Only local demo requests are allowed.")
        origin = self.headers.get("Origin")
        if origin and origin not in [f"http://{host}" for host in hosts]:
            raise APIError(403, "Cross-origin requests are not allowed.")

    def read_json(self):
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            raise APIError(415, "Requests must use application/json.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16384:
                raise APIError(413, "Request body is too large or empty.")
            raw = self.rfile.read(length)
            self.body_consumed = True
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise APIError(400, "Expected a JSON object.")
            return data
        except (ValueError, UnicodeError):
            raise APIError(400, "Invalid JSON request.") from None

    def read_audio(self):
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "audio/wav":
            raise APIError(415, "Audio requests must use audio/wav.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise APIError(400, "Invalid audio length.") from None
        if not 44 < length <= MAX_AUDIO_BYTES:
            raise APIError(413, "Audio must be a PCM WAV of at most 30 seconds.")
        audio = self.rfile.read(length)
        self.body_consumed = True
        if len(audio) != length:
            raise APIError(400, "Incomplete audio upload.")
        return audio

    def dispatch(self, method):
        self.body_consumed = False
        try:
            self.validate_origin()
            parsed = urlparse(self.path)
            path = parsed.path
            if method == "GET":
                parts = path.strip("/").split("/")
                if path == "/api/status":
                    self.send_content(200, {"ollama": model_status(), "hosted": HostedClient().status(),
                                           "openrouter": OpenRouterClient().status(), **runtime_status(),
                                           "profiles": PROFILES, "needs": NEEDS, "max_message": MAX_MESSAGE})
                elif path == "/api/products":
                    query = parse_qs(parsed.query)
                    try:
                        age = int(query.get("age", ["35"])[0])
                    except ValueError:
                        raise APIError(400, "Invalid age.") from None
                    budget = query.get("budget", ["low"])[0]
                    need = query.get("need", ["GENERAL_FINANCIAL_PROTECTION"])[0]
                    validate_settings({"age": age, "budget": budget})
                    if need not in NEEDS:
                        raise APIError(400, "Invalid need.")
                    self.send_content(200, {"products": [{**product, **product_presentation(product),
                                                          "eligible": eligible(product, need, budget, age)}
                                                           for product in PRODUCTS],
                                            "insurer_reference": PLAN if need in (
                                                "GENERAL_FINANCIAL_PROTECTION", "FAMILY_HEALTH") else None})
                elif path == "/api/results":
                    self.send_content(200, recorded_results(parse_qs(parsed.query).get("pipeline", ["text"])[0]))
                elif len(parts) == 4 and parts[:2] == ["api", "sessions"] and parts[3] == "advisor":
                    self.send_content(200, self.server.store.advisor_case(parts[2]))
                elif path.startswith("/api/sessions/"):
                    identifier = path.removeprefix("/api/sessions/")
                    record = self.server.store.get(identifier)
                    with record.lock:
                        self.send_content(200, record.snapshot(identifier))
                else:
                    assets = {"/": WEB / "index.html", "/styles.css": WEB / "styles.css", "/app.js": WEB / "app.js",
                              "/audio.js": WEB / "audio.js", "/audio-worklet.js": WEB / "audio-worklet.js",
                              "/vendor/lucide.min.js": WEB / "vendor/lucide.min.js",
                              "/assets/reward-curve.png": ROOT / "results/metrics/ppo_seed_42_reward_curve.png"}
                    if path == "/favicon.ico":
                        self.send_content(204, b"", "image/x-icon")
                    elif path in assets and assets[path].is_file():
                        file = assets[path]
                        kind = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                        if file.suffix == ".js":
                            kind = "text/javascript"
                        self.send_content(200, file.read_bytes(), kind)
                    else:
                        raise APIError(404, "Not found.")
            elif method == "POST":
                parts = path.strip("/").split("/")
                if len(parts) == 4 and parts[:2] == ["api", "sessions"] and parts[3] == "audio":
                    audio = self.read_audio()
                    query = parse_qs(parsed.query)
                    review = query.get("review", ["0"])[0] == "1"
                    clarification_id = query.get("clarify", [None])[0]
                    self.send_content(200, self.server.store.reply_audio(parts[2], audio, self.headers.get("X-Request-ID"),
                                                                       review, clarification_id))
                    return
                data = self.read_json()
                if path == "/api/sessions":
                    self.send_content(201, self.server.store.create(data))
                elif len(parts) == 4 and parts[:2] == ["api", "sessions"] and parts[3] == "messages":
                    self.send_content(200, self.server.store.reply(parts[2], data))
                elif len(parts) == 4 and parts[:2] == ["api", "sessions"] and parts[3] == "speech":
                    audio, synthesis_ms = self.server.store.speak(parts[2], data.get("turn"),
                                                                  data.get("transcript_request_id"), include_timing=True)
                    self.send_content(200, audio, "audio/wav", server_timing=f"tts;dur={synthesis_ms:.1f}")
                elif (len(parts) == 4 and parts[:2] == ["api", "sessions"]
                      and parts[3] in ("quotes", "existing-policy", "advisor-handoff",
                                       "sandbox-quotes", "sandbox-applications", "sandbox-review")):
                    self.send_content(200, self.server.store.advisor_case(parts[2], parts[3], data))
                else:
                    raise APIError(404, "Not found.")
        except APIError as error:
            # Windows can reset the connection if a rejected request has an unread body.
            if method == "POST" and not self.body_consumed:
                self.close_connection = True
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if 0 < length <= 16384:
                        self.rfile.read(length)
                except (OSError, ValueError):
                    pass
            payload = {"error": str(error)}
            if error.code:
                payload["code"] = error.code
            self.send_content(error.status, payload)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as error:
            print(f"Demo request failed: {type(error).__name__}: {error}", flush=True)
            self.send_content(500, {"error": "The agent could not complete this request. Check the demo server log."})

    def do_GET(self):
        self.dispatch("GET")

    def do_POST(self):
        self.dispatch("POST")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-start-ollama", action="store_true")
    parser.add_argument("--ollama-cpu", action="store_true", help="Skip GPU discovery when starting project-local Ollama")
    args = parser.parse_args()
    if not args.no_start_ollama:
        os.environ.setdefault("INSUREMIND_OLLAMA_BACKUP", "1")
        start_local_ollama(cpu_only=args.ollama_cpu)
    try:
        server = DemoServer(("127.0.0.1", args.port))
    except OSError as error:
        parser.error(f"Cannot use port {args.port}: {error}. Try --port {args.port + 1}.")
    print(f"Insurance demo: http://127.0.0.1:{server.server_port}", flush=True)
    if not args.no_start_ollama:
        threading.Thread(target=prepare_local_model, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
