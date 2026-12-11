import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from cloud_demo import CloudDemoServer
from src import generation, speech


def test_cloud_demo_requires_pairing_and_keeps_provider_key_on_server(monkeypatch):
    monkeypatch.setenv("INSURANCE_NLP_BACKEND", "nb")
    monkeypatch.setenv("INSURANCE_ENTITY_BACKEND", "regex")
    monkeypatch.setenv("OPENROUTER_API_KEY", "separate-provider-fixture")
    monkeypatch.setattr(generation, "OPENROUTER_KEY_FILE", None)
    pairing = "test-phone-pairing-key-only-for-pytest"
    origin = "https://insuremind.example"

    with CloudDemoServer(("127.0.0.1", 0), origin, pairing) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"

        def request(path, *, authorized=False, headers=None, data=None):
            request_headers = dict(headers or {})
            if authorized:
                request_headers["Authorization"] = f"Bearer {pairing}"
            if data is not None:
                request_headers["Content-Type"] = "application/json"
            body = json.dumps(data).encode() if data is not None else None
            with urlopen(Request(base + path, data=body, headers=request_headers), timeout=15) as response:
                return response.read()

        try:
            assert json.loads(request("/healthz")) == {"ok": True}
            landing = request("/")
            assert b'name="insuremind-cloud"' in landing
            assert pairing.encode() not in landing and b"separate-provider-fixture" not in landing
            with pytest.raises(HTTPError) as missing:
                request("/api/status")
            assert missing.value.code == 401
            with pytest.raises(HTTPError) as wrong_origin:
                request("/api/status", authorized=True, headers={"Origin": "https://elsewhere.example"})
            assert wrong_origin.value.code == 403
            status = request("/api/status", authorized=True)
            assert json.loads(status)["openrouter"]["configured"]
            assert pairing.encode() not in status and b"separate-provider-fixture" not in status
            session = json.loads(request("/api/sessions", authorized=True, headers={"Origin": origin},
                                         data={"pipeline": "text", "generator": "template", "nlp_backend": "nb"}))
            advisor_path = f"/api/sessions/{session['id']}/advisor"
            with pytest.raises(HTTPError) as denied:
                request(advisor_path, headers={"Authorization": "Bearer wrong"})
            assert denied.value.code == 401
            assert json.loads(request(advisor_path, authorized=True))["buyer"]
        finally:
            server.shutdown()
            thread.join(timeout=3)


def test_espeak_passes_reply_via_stdin(monkeypatch, tmp_path):
    monkeypatch.setenv("INSURANCE_TTS_BACKEND", "espeak")
    monkeypatch.setattr(speech.shutil, "which", lambda name: "/usr/bin/espeak-ng" if name == "espeak-ng" else None)
    output = tmp_path / "reply.wav"

    def fake_tts(command, **kwargs):
        assert command == ["/usr/bin/espeak-ng", "-v", "en-us", "-w", str(output), "--stdin"]
        assert kwargs["input"] == "Please confirm your premium limit."
        assert kwargs["check"] and kwargs["timeout"] == 20
        speech.write_wav(output, b"\0" * 3200)

    monkeypatch.setattr(speech.subprocess, "run", fake_tts)
    tts = speech.configured_tts({"backend": "windows_sapi"})
    assert tts.synthesize("Please confirm your premium limit.", output) == str(output)
    assert speech.read_wav(output)[1] == pytest.approx(0.1)
