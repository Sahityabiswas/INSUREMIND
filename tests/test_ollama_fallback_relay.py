import json
from threading import Thread
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

import ollama_fallback_relay
from src.common import ACTION_TO_STRATEGY


def test_relay_requires_its_key_and_only_accepts_generic_wording(monkeypatch):
    key = "test-pairing-credential-for-wording-only"
    called = []

    def wording(context):
        called.append(context)
        return {"text": "Checking your needs helps us understand what matters most.", "model": "llama3.2:3b"}

    monkeypatch.setattr(ollama_fallback_relay, "local_wording", wording)
    with ollama_fallback_relay.create_server(0, key) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        context = {"strategy": ACTION_TO_STRATEGY["DISCOVER_NEEDS"], "step": "establish the coverage goal"}

        def request(path, body, token=None):
            headers = {"Content-Type": "application/json"}
            if token:
                headers["Authorization"] = "Bearer " + token
            target = f"http://127.0.0.1:{server.server_port}" + path
            with urlopen(Request(target, json.dumps(body).encode(), headers=headers), timeout=10) as result:
                return json.load(result)

        try:
            with pytest.raises(HTTPError) as denied:
                request("/wording", context)
            assert denied.value.code == 401
            with pytest.raises(HTTPError) as other_path:
                request("/api/chat", context, key)
            assert other_path.value.code == 404
            with pytest.raises(HTTPError) as unexpected:
                request("/wording", {**context, "buyer_message": "Raw message"}, key)
            assert unexpected.value.code == 400
            assert request("/wording", context, key)["model"] == "llama3.2:3b"
            assert called == [context]
        finally:
            server.shutdown()
            thread.join(timeout=4)
