"""Local audio adapters and a voice session using the project's real conversation core."""
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
import wave

import numpy as np

from .spoken_numbers import normalize_english_numbers
from .voice_turns import (
    AMOUNT_CONFIDENCE, amount_checks, apply_confirmation, clarification_answer, clarification_prompt, spoken_response,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 16000
TONE_DEADLINE_SECONDS = 0.25


class SpeechError(RuntimeError):
    pass


class NoSpeechError(SpeechError):
    pass


def read_wav(path, max_seconds=30):
    try:
        with wave.open(str(path), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getcomptype()) != (1, 2, SAMPLE_RATE, "NONE"):
                raise SpeechError("Audio must be uncompressed 16 kHz mono 16-bit PCM WAV")
            frames = audio.getnframes()
            if not 0 < frames <= SAMPLE_RATE * max_seconds:
                raise SpeechError(f"Audio must contain between 0 and {max_seconds} seconds")
            pcm = audio.readframes(frames)
            if len(pcm) != frames * 2:
                raise SpeechError("Truncated WAV audio")
            return pcm, frames / SAMPLE_RATE
    except (wave.Error, EOFError) as exc:
        raise SpeechError(f"Invalid WAV file: {exc}") from exc


def write_wav(path, pcm):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(SAMPLE_RATE)
        audio.writeframes(pcm)


@lru_cache(maxsize=1)
def _native_number_normalizer():
    try:
        from text_to_num import alpha2digit
    except (ImportError, OSError):
        return None
    return alpha2digit


def normalize_spoken_text(text):
    text = text.strip()
    native = _native_number_normalizer()
    text = native(text, "en", threshold=0) if native else normalize_english_numbers(text)
    # Keep the numeric value and the original transcript; do not infer premium units.
    return re.sub(r"\s+", " ", text)


@dataclass(frozen=True)
class Transcript:
    text: str
    normalized_text: str
    confidence: float
    audio_seconds: float
    asr_seconds: float
    model: str
    number_normalizer: str | None = None
    word_confidences: tuple[float, ...] = ()


class VoskASR:
    def __init__(self, model_path=None, max_seconds=30):
        path = Path(model_path or ROOT / ".runtime/speech/vosk-model-small-en-us-0.15").resolve()
        if not (path / "am/final.mdl").is_file():
            raise SpeechError(f"Speech model missing at {path}. Run python setup_voice.py --download-model")
        try:
            import vosk
            vosk.SetLogLevel(-1)
            self.model = vosk.Model(str(path))
        except (ImportError, OSError) as exc:
            raise SpeechError(f"Cannot load Vosk. Install requirements-voice.txt: {exc}") from exc
        self.model_name, self.max_seconds = path.name, max_seconds

    def record_utterance(self, path, max_seconds=8, device=None):
        """Use Vosk's speech endpoint detector, with an explicit maximum capture window."""
        import sounddevice as sd
        from vosk import KaldiRecognizer
        if not 1 <= max_seconds <= min(30, self.max_seconds):
            raise ValueError("Recording duration must be within the configured audio limit")
        recognizer = KaldiRecognizer(self.model, SAMPLE_RATE)
        chunks, frames = [], 0
        try:
            with sd.RawInputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", device=device,
                                   blocksize=1600) as stream:
                while frames < int(max_seconds * SAMPLE_RATE):
                    size = min(1600, int(max_seconds * SAMPLE_RATE) - frames)
                    data, overflow = stream.read(size)
                    if overflow:
                        raise SpeechError("Microphone audio overflowed; please retry with other applications closed")
                    chunk = bytes(data)
                    chunks.append(chunk)
                    frames += size
                    if recognizer.AcceptWaveform(chunk) and json.loads(recognizer.Result()).get("text"):
                        break
        except Exception as exc:
            raise SpeechError(f"Microphone capture failed: {exc}") from exc
        write_wav(path, b"".join(chunks))
        return frames / SAMPLE_RATE

    def transcribe(self, path):
        from vosk import KaldiRecognizer
        pcm, duration = read_wav(path, self.max_seconds)
        if np.max(np.abs(np.frombuffer(pcm, dtype="<i2").astype(float))) < 32:
            raise NoSpeechError("No audible speech detected")
        start = time.perf_counter()
        recognizer = KaldiRecognizer(self.model, SAMPLE_RATE)
        recognizer.SetWords(True)
        parts, words = [], []
        for offset in range(0, len(pcm), 8000):
            if recognizer.AcceptWaveform(pcm[offset:offset + 8000]):
                result = json.loads(recognizer.Result())
                parts.append(result.get("text", ""))
                words.extend(result.get("result", []))
        result = json.loads(recognizer.FinalResult())
        parts.append(result.get("text", ""))
        words.extend(result.get("result", []))
        text = " ".join(part for part in parts if part).strip()
        if not text:
            raise NoSpeechError("The recognizer could not identify speech; please repeat")
        return Transcript(text, normalize_spoken_text(text),
                          float(np.mean([w["conf"] for w in words])) if words else 0.0,
                          duration, time.perf_counter() - start, self.model_name,
                          "text2num" if _native_number_normalizer() else "python_fallback",
                          tuple(float(word["conf"]) for word in words))


class WindowsTTS:
    def __init__(self, voice="Microsoft Zira Desktop", rate=0):
        if os.name != "nt":
            raise SpeechError("The installed TTS backend uses Windows SAPI")
        if not -10 <= rate <= 10:
            raise ValueError("TTS rate must be between -10 and 10")
        self.voice, self.rate = voice, rate

    def synthesize_many(self, jobs):
        payload = []
        for job in jobs:
            if not isinstance(job["text"], str) or not job["text"].strip() or len(job["text"]) > 8000:
                raise SpeechError("TTS needs 1-8000 characters of plain text")
            output = Path(job["output"]).resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            payload.append({"text": job["text"], "output": str(output),
                            "voice": job.get("voice", self.voice), "rate": job.get("rate", self.rate)})
        if not payload:
            return
        folder = ROOT / ".runtime/speech"
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            manifest = Path(tmp) / "jobs.json"
            manifest.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")
            powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
            try:
                completed = subprocess.run([str(powershell), "-NoProfile", "-NonInteractive", "-File",
                    str(Path(__file__).with_name("speech_sapi.ps1")), "-Jobs", str(manifest)],
                    capture_output=True, text=True, timeout=max(60, len(payload) * 15),
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise SpeechError(f"Windows synthesis unavailable: {exc}") from exc
            if completed.returncode:
                raise SpeechError(f"Windows synthesis failed: {completed.stderr.strip()}")
        for job in payload:
            read_wav(job["output"], max_seconds=300)

    def synthesize(self, text, output):
        self.synthesize_many([{"text": text, "output": str(output)}])
        return str(Path(output).resolve())


class EspeakTTS:
    def __init__(self):
        self.executable = shutil.which("espeak-ng")
        if not self.executable:
            raise SpeechError("eSpeak NG is not installed.")

    def synthesize(self, text, output):
        if not isinstance(text, str) or not text.strip() or len(text) > 8000:
            raise SpeechError("TTS needs 1-8000 characters of plain text")
        path = Path(output).resolve()
        try:
            subprocess.run([self.executable, "-v", "en-us", "-w", str(path), "--stdin"],
                           input=text, encoding="utf-8", capture_output=True, timeout=20, check=True)
        except (OSError, subprocess.SubprocessError) as exc:
            raise SpeechError("eSpeak NG could not prepare speech.") from exc
        return str(path)


def configured_tts(config):
    backend = os.environ.get("INSURANCE_TTS_BACKEND", config["backend"])
    if backend == "espeak":
        local = EspeakTTS()
    elif backend == "windows_sapi":
        local = WindowsTTS(config["voice"], config["rate"])
    else:
        raise SpeechError("Unknown speech synthesis backend.")
    if os.environ.get("INSUREMIND_OPENROUTER_SPEECH") == "1":
        from .openrouter_audio import OpenRouterTTS
        return OpenRouterTTS(local)
    return local


def record_microphone(path, seconds=8, device=None):
    """Explicit, bounded capture. Caller starts it only after a user command."""
    import sounddevice as sd
    if not 1 <= seconds <= 30:
        raise ValueError("Recording duration must be between 1 and 30 seconds")
    try:
        audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1,
                       dtype="int16", device=device, blocking=True)
        write_wav(path, audio.astype("<i2").tobytes())
    except Exception as exc:
        raise SpeechError(f"Microphone capture failed: {exc}") from exc
    finally:
        sd.stop()


def play_audio(path, device=None):
    import sounddevice as sd
    pcm, _ = read_wav(path, max_seconds=300)
    try:
        sd.play(np.frombuffer(pcm, dtype="<i2"), SAMPLE_RATE, device=device, blocking=True)
    except Exception as exc:
        raise SpeechError(f"Audio playback failed: {exc}") from exc
    finally:
        sd.stop()


def recognize_audio(asr, path, min_confidence=0.55, amount_confidence=AMOUNT_CONFIDENCE, *,
                    is_confirmation=False, tone_deadline=TONE_DEADLINE_SECONDS, deductible_answer=False):
    from .nlp import stop_requested
    from .acoustic_emotion import analyze_audio
    asr_started = time.perf_counter()
    try:
        transcript = asr.transcribe(path)
        asr_seconds = time.perf_counter() - asr_started
        stop = stop_requested(transcript.normalized_text)
        heard = transcript.confidence >= min_confidence
        checks = (amount_checks(transcript, amount_confidence, deductible_answer=deductible_answer)
                  if heard and not stop and not is_confirmation else [])
        accepted = stop or (heard and not checks)
        data = asdict(transcript)
        data.pop("word_confidences")
        acoustic = {"status": "skipped_stop", "source": "audio_waveform"} if stop else None
        tone_seconds = 0.0
        if not stop and not is_confirmation and accepted:
            tone_started = time.perf_counter()
            acoustic = analyze_audio(path, deadline_seconds=tone_deadline) if tone_deadline else {
                "status": "disabled", "source": "audio_waveform", "used_for_policy": False,
            }
            tone_seconds = time.perf_counter() - tone_started
        elif checks:
            acoustic = {"status": "skipped_confirmation", "source": "audio_waveform"}
        return {"accepted": accepted, "transcript": data, "acoustic_emotion": acoustic,
                "pending_amount_checks": checks, "asr_seconds": asr_seconds, "tone_wait_seconds": tone_seconds,
                "spoken_text": clarification_prompt(checks[0]) if checks else None if accepted else
                "I could not hear that clearly. Please repeat or use the text interface."}
    except NoSpeechError:
        return {"accepted": False, "transcript": None,
                "asr_seconds": time.perf_counter() - asr_started, "tone_wait_seconds": 0.0,
                "spoken_text": "I did not catch any speech. Please repeat or use the text interface."}


class VoiceSession:
    def __init__(self, conversation, asr, tts, min_confidence=0.55, amount_confidence=AMOUNT_CONFIDENCE, *,
                 tone_deadline=TONE_DEADLINE_SECONDS):
        if not 0 <= min_confidence <= 1 or not 0 <= amount_confidence <= 1:
            raise ValueError("Confidence threshold must be in [0, 1]")
        self.conversation, self.asr, self.tts = conversation, asr, tts
        self.min_confidence = min_confidence
        if not 0 <= tone_deadline <= 1:
            raise ValueError("Voice tone deadline must be between 0 and 1 seconds")
        self.amount_confidence = amount_confidence
        self.tone_deadline = tone_deadline

    def interpret(self, audio_path, *, review=False, prior_review=None):
        from .nlp import stop_requested
        recognized = recognize_audio(self.asr, audio_path, self.min_confidence, self.amount_confidence,
                                      is_confirmation=prior_review is not None, tone_deadline=self.tone_deadline,
                                      deductible_answer=getattr(self.conversation, "pending_agent_question", None) == "deductible_limit")
        heard = recognized["transcript"]
        if heard and stop_requested(heard["normalized_text"]):
            return recognized
        if prior_review is not None:
            checks = prior_review["pending_amount_checks"]
            answer = clarification_answer(heard, checks[0], self.amount_confidence)
            confirmed = list(prior_review.get("confirmed_audio_fields", []))
            draft_text = prior_review["draft_text"]
            if answer is not None:
                confirmed.append(checks[0]["field"])
                draft_text, checks = apply_confirmation(draft_text, checks, answer)
            recognized.update(transcript=prior_review["transcript"], acoustic_emotion=prior_review.get("acoustic_emotion"),
                              draft_text=draft_text, confirmed_audio_fields=confirmed, pending_amount_checks=checks,
                              accepted=not checks, spoken_text=clarification_prompt(checks[0]) if checks else None)
        checks = recognized.get("pending_amount_checks", [])
        if recognized["transcript"] and (review or checks or not recognized["accepted"]):
            recognized.setdefault("draft_text", recognized["transcript"]["normalized_text"])
            recognized.update(review=True, review_reason="critical_amount" if checks else
                              "user_requested" if recognized["accepted"] else "low_confidence")
            if checks:
                recognized["clarification"] = {"field": checks[0]["field"], "issue": checks[0]["issue"],
                                                "prompt": clarification_prompt(checks[0])}
        return recognized

    def reply_audio(self, audio_path, output_path, *, review=False, prior_review=None):
        if self.conversation.closed:
            raise RuntimeError("This conversation is closed")
        if Path(audio_path).resolve() == Path(output_path).resolve():
            raise ValueError("Input audio and response audio must have different paths")
        start = time.perf_counter()
        recognized = self.interpret(audio_path, review=review, prior_review=prior_review)
        accepted, transcript = recognized["accepted"], recognized["transcript"]
        response, text = None, recognized["spoken_text"]
        accepted_text = recognized.get("draft_text", transcript["normalized_text"] if transcript else None)
        decision_seconds = 0.0
        if accepted and not recognized.get("review"):
            decision_started = time.perf_counter()
            acoustic = recognized.get("acoustic_emotion")
            response = self.conversation.reply(accepted_text, acoustic=acoustic)
            text = spoken_response(response)
            decision_seconds = time.perf_counter() - decision_started
        generation_seconds = time.perf_counter() - start
        tts_start = time.perf_counter()
        audio, tts_error = None, None
        try:
            if self.tts is not None and text:
                audio = self.tts.synthesize(text, output_path)
        except (SpeechError, OSError) as exc:
            tts_error = str(exc)
        return {**recognized, "accepted_text": accepted_text if response is not None else None,
                "response": response, "spoken_text": text, "audio_path": audio,
                "tts_error": tts_error, "closed": self.conversation.closed,
                "timing": {"asr_and_response_seconds": generation_seconds,
                           "asr_seconds": recognized["asr_seconds"], "tone_wait_seconds": recognized["tone_wait_seconds"],
                            "decision_seconds": decision_seconds,
                            "tts_seconds": time.perf_counter() - tts_start if self.tts is not None and text else None,
                           "total_seconds": time.perf_counter() - start}}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
