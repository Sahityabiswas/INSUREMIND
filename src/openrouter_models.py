"""Verified free OpenRouter model roles and short-lived routing preferences."""
from queue import Empty, Queue
from threading import BoundedSemaphore, Lock, Thread
import time


LIGHTNING = "nvidia/nemotron-3.5-lightning:free"
MUSE = "meta/muse-ember-1.1:free"
FLINT = "recursive/flint-v1.1:free"
FLINT_LATEST = "~recursive/flint-latest:free"
LIQUID = "liquid/lfm-3-1.7b:free"
SUPER = "nvidia/nemotron-3.5-super-vl:free"
ULTRA = "nvidia/nemotron-3-ultra-550b-a55b:free"
OMNI = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
GEMMA_26 = "google/gemma-4-26b-a4b-it:free"
GEMMA_31 = "google/gemma-4-31b-it:free"
TRANSCRIBE = "fish-audio/transcribe-2-pro:free"
FISH_S3 = "fish-audio/s3-pro:free"
FISH_S21 = "fish-audio/s2.1-pro-free:free"
HEYGEN = "heygen/heygen-voice-1-turbo:free"

CONVERSATION_MODELS = (LIGHTNING, SUPER, MUSE, GEMMA_26, FLINT, LIQUID, GEMMA_31, OMNI, ULTRA)
COMPARISON_MODELS = (SUPER, MUSE, GEMMA_31, GEMMA_26, LIGHTNING, ULTRA, FLINT, OMNI, LIQUID)
REASONING_REQUIRED = frozenset({MUSE, FLINT, LIQUID})
OPENROUTER_CATALOG = {
    "conversation": (*CONVERSATION_MODELS, FLINT_LATEST),
    "tool_selection": ("scaledown/toolcall:free",),
    "transcription": (TRANSCRIBE,),
    "speech": (FISH_S3, FISH_S21, HEYGEN),
    "decisions": (
        "antdigital/lingdt-decision-fast-1.0:free",
        "perplexity/pplx-decider-flash-v1.3:free",
        "perplexity/pplx-decider-v1.3:free",
        "~perplexity/pplx-decider-flash-latest:free",
        "~perplexity/pplx-decider-latest:free",
        "respan/span-01-lite:free",
    ),
    "embeddings": ("nvidia/nemotron-3.5-embed-1b:free", "nvidia/nemotron-3.5-embed-8b:free"),
    "rerank": ("nvidia/nemotron-3.5-rerank-8b:free",),
}
OPENROUTER_ALIASES = {
    FLINT_LATEST: FLINT,
    "~perplexity/pplx-decider-flash-latest:free": "perplexity/pplx-decider-flash-v1.3:free",
    "~perplexity/pplx-decider-latest:free": "perplexity/pplx-decider-v1.3:free",
}
OPENROUTER_ENDPOINTS = {
    "conversation": "/api/v1/chat/completions",
    "tool_selection": "/api/v1/chat/completions",
    "transcription": "/api/v1/audio/transcriptions",
    "speech": "/api/v1/audio/speech",
    "decisions": "/api/alpha/decisions",
    "embeddings": "/api/v1/embeddings",
    "rerank": "/api/v1/rerank",
}
PROVIDER_SLOTS = BoundedSemaphore(8)


def bounded_provider_call(operation, timeout):
    """Bound caller latency even when a provider keeps an HTTP connection active."""
    if not PROVIDER_SLOTS.acquire(blocking=False):
        raise TimeoutError("The free provider request slots are busy.")
    outcome = Queue(maxsize=1)

    def run():
        try:
            outcome.put((operation(), None))
        except Exception as error:
            outcome.put((None, error))
        finally:
            PROVIDER_SLOTS.release()

    try:
        Thread(target=run, daemon=True).start()
    except RuntimeError:
        PROVIDER_SLOTS.release()
        raise
    try:
        value, error = outcome.get(timeout=timeout)
    except Empty:
        raise TimeoutError("The free provider exceeded its response deadline.") from None
    if error is not None:
        raise error
    return value


def wording_parameters(model):
    if model == MUSE:
        return {"max_tokens": 1536, "reasoning": {"effort": "low", "exclude": True}}
    if model in REASONING_REQUIRED:
        return {"max_tokens": 1024, "reasoning": {"exclude": True}}
    return {"max_tokens": 96, "reasoning": {"effort": "none"}}


class ModelRouting:
    """Prefer responsive models and let unavailable ones recover after a cooldown."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = Lock()
        self.cooldowns = {}
        self.latencies = {}
        self.quota_until = 0

    def candidates(self, preferred):
        now = self.clock()
        with self.lock:
            if now < self.quota_until:
                return ()
            eligible = [(index, model) for index, model in enumerate(preferred)
                        if now >= self.cooldowns.get(model, 0)]
            scores = self.latencies.copy()
        eligible.sort(key=lambda item: scores.get(item[1], 2.5) + item[0] * 0.55)
        return tuple(model for _, model in eligible)

    def record(self, model, outcome, seconds):
        now = self.clock()
        with self.lock:
            if outcome == "accepted":
                self.latencies[model] = 0.65 * self.latencies.get(model, 2.5) + 0.35 * min(seconds, 8)
            elif outcome == "openrouter_quota_exhausted":
                self.quota_until = now + 60
            elif outcome not in ("hosted_auth_failed", "hosted_credits_required"):
                wait = 60 if outcome == "hosted_rate_limited" else 10 if outcome == "reply_rejected" else 25
                self.cooldowns[model] = now + wait

    def quota_exhausted(self):
        with self.lock:
            return self.clock() < self.quota_until


OPENROUTER_ROUTING = ModelRouting()
