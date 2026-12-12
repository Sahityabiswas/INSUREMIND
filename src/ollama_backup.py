"""Wording-only backup using loopback Ollama or a private HTTPS relay."""
import json
import os
import re
from urllib.request import Request

from .common import ACTION_TO_STRATEGY
from .openrouter_models import bounded_provider_call


OLLAMA_WORDING_MODEL = "llama3.2:3b"
OLLAMA_WORDING_TIMEOUT = 38
WORDING_PROMPT = (
    "Write one short, natural sentence for an insurance adviser to say before a verified reply. "
    "Explain why the upcoming step helps, or briefly acknowledge a concern when one is provided. "
    "Use roughly eight to sixteen words and finish with a period. "
    "The next question or policy details will be supplied separately. "
    "Do not ask anything, give advice, invent any buyer detail, recite a policy fact, give figures, "
    "promise any outcome, announce agreement, or try to close a sale. Return only the sentence."
)
RELAY_URL = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com/wording")
RELAY_KEY = re.compile(r"[A-Za-z0-9_-]{32,128}")
CONCERNS = {"payment", "value", "deductible", "competing_quote"}


def validate_context(context):
    if not isinstance(context, dict) or set(context) - {"strategy", "step", "concern"}:
        raise ValueError("Invalid wording context.")
    strategy, step, concern = context.get("strategy"), context.get("step"), context.get("concern")
    if (not isinstance(strategy, str) or strategy not in ACTION_TO_STRATEGY.values()
            or not isinstance(step, str) or not re.fullmatch(r"[a-z][a-z '\-]{1,119}", step)
            or concern is not None and (not isinstance(concern, str) or concern not in CONCERNS)):
        raise ValueError("Invalid wording context.")


def local_wording(context):
    from .generation import OllamaClient

    validate_context(context)
    model = os.environ.get("INSURANCE_LLM_MODEL") or OLLAMA_WORDING_MODEL
    port = int(os.environ.get("INSUREMIND_OLLAMA_PORT", "11434"))
    if not 1 <= port <= 65535:
        raise ValueError("Invalid local Ollama port.")
    client = OllamaClient(model, endpoint=f"http://127.0.0.1:{port}/api/chat",
                         timeout=OLLAMA_WORDING_TIMEOUT - 3, profile="voice", context_tokens=1024)
    payload = {"strategy": context["strategy"], "task": context["step"], "phrasing_only": True,
               "context": {"concern": context.get("concern")}}
    result = client.complete(WORDING_PROMPT, payload)
    return {"text": result["text"], "model": model}


class OllamaBackup:
    def __init__(self):
        self.url = self.key = None
        self.mode = "local" if os.environ.get("INSUREMIND_OLLAMA_BACKUP") == "1" else None
        settings = os.environ.get("INSUREMIND_OLLAMA_RELAY", "")
        if settings:
            try:
                value = json.loads(settings)
                url, key = value["url"], value["key"]
                if RELAY_URL.fullmatch(url) and RELAY_KEY.fullmatch(key):
                    self.url, self.key, self.mode = url, key, "relay"
            except (ValueError, KeyError, TypeError):
                pass

    def complete(self, context):
        if self.mode == "local":
            return bounded_provider_call(lambda: local_wording(context), OLLAMA_WORDING_TIMEOUT)
        if self.mode == "relay":
            return bounded_provider_call(lambda: self.request_relay(context), OLLAMA_WORDING_TIMEOUT)
        raise RuntimeError("Ollama backup is unconfigured.")

    def request_relay(self, context):
        from .generation import open_hosted

        validate_context(context)
        request = Request(self.url, json.dumps(context).encode(), {
            "Authorization": "Bearer " + self.key, "Content-Type": "application/json",
        })
        with open_hosted(request, timeout=OLLAMA_WORDING_TIMEOUT) as result:
            content = result.read(4097)
        if len(content) > 4096:
            raise ValueError("Oversized Ollama reply.")
        reply = json.loads(content)
        if (not isinstance(reply, dict) or not isinstance(reply.get("text"), str)
                or not isinstance(reply.get("model"), str) or not re.fullmatch(r"[\w.:/-]{1,80}", reply["model"])):
            raise ValueError("Invalid Ollama reply.")
        return reply
