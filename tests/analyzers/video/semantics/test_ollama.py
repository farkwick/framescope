import pytest

from framescope.infrastructure.models import ModelUnavailable, Runtime
from framescope.infrastructure.models.providers.ollama import OllamaVision


def test_local_only(monkeypatch):
    for meta in [
        {"capabilities": ["vision"], "remote_host": "example.org"},
        {"capabilities": ["completion"]},
    ]:
        monkeypatch.setattr(OllamaVision, "_post", lambda *args, response=meta: response)
        with pytest.raises(ModelUnavailable):
            Runtime().vision()
    with pytest.raises(ValueError):
        Runtime().vision("test:cloud")


def test_markers_and_incomplete(monkeypatch):
    def post(self, route, payload):
        if route == "/api/show":
            return {"capabilities": ["vision"]}
        assert payload["images"] == ["YQ==", "Yg=="]
        assert "[img-0][img-1]" in payload["prompt"]
        return {"done": True, "done_reason": "length", "response": "{}"}

    monkeypatch.setattr(OllamaVision, "_post", post)
    with pytest.raises(ModelUnavailable, match="Incomplete"):
        Runtime().vision().generate([b"a", b"b"], "test", {})
