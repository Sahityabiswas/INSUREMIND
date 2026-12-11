"""Optional free OpenRouter audio paths for explicitly enabled research demos."""
import base64
from http.client import HTTPException
import json
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request
import wave

from .generation import OpenRouterClient, open_hosted
from .openrouter_models import (FISH_S21, FISH_S3, HEYGEN, OPENROUTER_ENDPOINTS, TRANSCRIBE,
                                bounded_provider_call)


def audio_enabled(kind):
    return os.environ.get(f"INSUREMIND_OPENROUTER_{kind.upper()}") == "1"


class OpenRouterAudio(OpenRouterClient):
    def call_audio(self, kind, body, timeout, limit):
        request = Request("https://openrouter.ai" + OPENROUTER_ENDPOINTS[kind], json.dumps(body).encode(), {
            "Content-Type": "application/json", "Authorization": "Bearer " + self._key,
        })
        def read():
            with open_hosted(request, timeout=timeout) as response:
                return response.read(limit + 1), response.headers if kind == "speech" else None
        return bounded_provider_call(read, timeout)

    def transcribe_for_review(self, wav):
        if not self._key or not self.routing.candidates((TRANSCRIBE,)) or len(wav) > 964096:
            return None
        started = time.monotonic()
        try:
            data, _ = self.call_audio("transcription", {"model": TRANSCRIBE, "input_audio": {
                    "data": base64.b64encode(wav).decode("ascii"), "format": "wav",
            }}, 8, 128000)
            text = json.loads(data)["text"].strip()
            if not text or len(text) > 2000 or len(data) > 128000:
                raise ValueError("Invalid review transcript.")
        except HTTPError as error:
            with error:
                self.routing.record(TRANSCRIBE, self.http_error_reason(error), time.monotonic() - started)
            return None
        except (OSError, HTTPException, KeyError, TypeError, ValueError, AttributeError):
            self.routing.record(TRANSCRIBE, "hosted_invalid_response", time.monotonic() - started)
            return None
        self.routing.record(TRANSCRIBE, "accepted", time.monotonic() - started)
        return text


class OpenRouterTTS(OpenRouterAudio):
    def __init__(self, local):
        super().__init__()
        self.local = local

    def synthesize(self, text, output):
        if not self._key or len(text) > 2500:
            return self.local.synthesize(text, output)
        deadline = time.monotonic() + 10
        for model in self.routing.candidates((FISH_S3, HEYGEN, FISH_S21))[:2]:
            started = time.monotonic()
            remaining = deadline - started
            if remaining < 1:
                break
            body = {"model": model, "input": text, "response_format": "pcm"}
            if model == HEYGEN:
                body["voice"] = "nadine"
            try:
                pcm, headers = self.call_audio("speech", body, min(6, remaining), 5 * 1024 * 1024)
                content_type = headers.get_content_type()
                rate = int(headers.get_param("rate") or 0)
                channels = int(headers.get_param("channels") or 0)
                if (content_type != "audio/pcm" or rate not in (16000, 22050, 24000, 44100, 48000) or channels != 1
                        or not 0 < len(pcm) <= 5 * 1024 * 1024 or len(pcm) % 2):
                    raise ValueError("Unexpected PCM speech format.")
            except HTTPError as error:
                with error:
                    reason = self.http_error_reason(error)
                self.routing.record(model, reason, time.monotonic() - started)
                if reason in ("hosted_auth_failed", "hosted_credits_required", "openrouter_quota_exhausted"):
                    break
            except (OSError, HTTPException, ValueError):
                self.routing.record(model, "hosted_invalid_response", time.monotonic() - started)
            else:
                self.routing.record(model, "accepted", time.monotonic() - started)
                path = Path(output).resolve()
                with wave.open(str(path), "wb") as wav:
                    wav.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
                    wav.writeframes(pcm)
                return str(path)
        return self.local.synthesize(text, output)
