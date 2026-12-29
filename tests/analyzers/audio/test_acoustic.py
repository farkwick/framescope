import numpy as np

from framescope.analyzers.audio.events import classify
from framescope.media.audio import Block


class Matcher:
    model = "stub"

    def __init__(self, labels):
        self.labels = labels
        self.calls = 0

    def scores(self, wave48, prompts):
        self.calls += 1
        return np.array([float(any(label in p for label in self.labels)) for p in prompts])


def test_candidates():
    m = Matcher(["short sound", "footsteps"])
    b = Block(1500000, 16000, 0, np.ones((1, 16000), np.float32))
    out = list(classify(b, m))
    assert [f.data["label"] for f in out] == ["effect", "footsteps"]
    assert out[0].span == b.span
    assert not list(classify(Block(0, 16000, 0, b.samples * 0), m))
    assert m.calls == 1


def test_music_tags_are_conditional():
    m = Matcher(["instrumental music", "acoustic piano", "jazz music"])
    result = list(classify(Block(0, 48000, 0, np.ones((1, 48000), np.float32)), m))
    assert [f.data["label"] for f in result][:3] == ["music", "piano", "jazz"]
    assert m.calls == 1


def test_affect_follows_source_not_loudness():
    b = Block(0, 48000, 0, np.ones((1, 48000), np.float32) * 0.1)
    for label, prompt, topic in [
        ("a person speaking", "excited voice", "vocal_delivery"),
        ("instrumental music", "tense music", "music_affect"),
    ]:
        out = list(classify(b, Matcher([label, prompt])))
        assert out[-1].topic == "audio.semantic." + topic
        assert sum("affect" in f.topic or "delivery" in f.topic for f in out) == 1


def test_ambiguous_source_stops_cascade():
    out = list(classify(Block(0, 48000, 0, np.ones((1, 48000), np.float32)), Matcher([])))
    assert len(out) == 1 and out[0].data["review"]


def test_invalid_model_output_fails_closed():
    import pytest

    class Invalid(Matcher):
        def scores(self, wave48, prompts):
            return np.full(len(prompts), np.nan)

    with pytest.raises(ValueError, match="Invalid audio"):
        list(classify(Block(0, 48000, 0, np.ones((1, 48000), np.float32)), Invalid([])))
