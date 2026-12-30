import json
from functools import partial
from itertools import pairwise

import numpy as np
import pytest
from typer.testing import CliRunner

from framescope.analyzers.video.shots.external import (
    AdaptiveShots,
    HybridShots,
    TransNetShots,
    additions,
    load_transnet,
)
from framescope.core import TimeSpan
from framescope.interfaces.cli import app
from framescope.pipeline import Image, VideoAnalysis


class Dummy:
    def __init__(self, cuts=(), ramps=()):
        self.cuts = cuts
        self.ramps = ramps
        self.base = 0

    def run(self, names, feed):
        assert names == ["534", "535"]
        x = feed["input"]
        assert x.shape == (1, 100, 27, 48, 3) and x.dtype == np.float32
        single = np.zeros((1, 100, 1))
        many = np.zeros_like(single)
        for i in range(100):
            n = i + self.base - 25
            single[0, i, 0] = 0.9 if n in self.cuts else 0
            many[0, i, 0] = 0.8 if n in self.ramps else 0
        self.base += 50
        return single, many


@pytest.mark.parametrize("count", [1, 2, 49, 50, 51, 74, 75, 76, 100, 125, 151])
def test_window_padding_and_vfr(count):
    session = Dummy(cuts=[count - 2])
    processor = TransNetShots(session)
    ts = [-7000 + 10000 * i + i * i for i in range(count + 1)]
    for i in range(count):
        processor.push(
            Image(i, TimeSpan(start_us=ts[i], end_us=ts[i + 1]), np.zeros((8, 8, 3), np.uint8))
        )
        assert len(processor.buffer) < 100
    rows = list(processor.finish())
    assert len(processor.scores) == count
    assert session.base == 50 * ((count + 49) // 50)
    shots = [r.span for r in rows if r.topic == "video.shot" and r.span]
    assert len(shots) == min(count, 2)
    assert shots[0].start_us == ts[0] and shots[-1].end_us == ts[-1]
    assert shots[-1].start_us == ts[-2]
    assert all(a.end_us == b.start_us for a, b in pairwise(shots))


def test_ramp_across_windows(make_video):
    factory = partial(TransNetShots, Dummy(cuts=[49], ramps=range(47, 54)))
    rows = list(VideoAnalysis(factory).analyze(make_video([50] * 80)))
    transitions = [r for r in rows if r.topic == "video.transition"]
    assert len(transitions) == 1
    assert transitions[0].data["type"] == "gradual"
    assert transitions[0].data["boundary_us"] == 50 * 40000


def test_hybrid_merge(make_video):
    assert list(
        additions([(10, 12), (32, 40)], [(9, 9), (14, 14), (15, 29), (30, 32), (43, 43)])
    ) == [2, 4]
    factory = partial(HybridShots, Dummy(cuts=[10, 19]))
    rows = list(VideoAnalysis(factory).analyze(make_video([0] * 10 + [200] * 20)))
    cuts = [r.data for r in rows if r.topic == "video.transition"]
    assert [c["source_detector"] for c in cuts] == ["builtin", "transnetv2"]
    assert [c["boundary_us"] for c in cuts] == [400000, 800000]


def test_adaptive(make_video):
    pytest.importorskip("scenedetect")
    path = make_video([0] * 25 + [255] * 20)
    rows = list(VideoAnalysis(AdaptiveShots).analyze(path))
    assert [r.data["boundary_us"] for r in rows if r.topic == "video.transition"] == [1000000]


def test_cli_hybrid(make_video, monkeypatch):
    monkeypatch.setattr(
        "framescope.analyzers.video.shots.external.load_transnet", lambda **kw: Dummy(cuts=[2])
    )
    result = CliRunner().invoke(
        app, ["analyze", str(make_video([120] * 7)), "--shot-detector", "hybrid", "--events"]
    )
    assert result.exit_code == 0, result.output
    analyses = json.loads(result.output)["analyses"]
    assert analyses[-1]["analyzer"] == "temporal.events"
    cuts = [r for a in analyses for r in a["findings"] if r["topic"] == "video.transition"]
    assert len(cuts) == 1 and cuts[0]["data"]["boundary_us"] == 120000


def test_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAMESCOPE_MODEL_DIR", str(tmp_path))
    for args, msg in [
        (["--shot-detector", "transnetv2"], "not registered"),
        (["--shot-detector", "bad"], "Unknown"),
        (["--shot-dml", "0"], "requires"),
    ]:
        result = CliRunner().invoke(app, ["analyze", "missing.mp4", *args])
        assert result.exit_code == 1 and msg in result.output
    fake = tmp_path / "fake.onnx"
    fake.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="hash"):
        load_transnet(fake)


def test_sdk_factory_reuses_weights_not_state(monkeypatch):
    from framescope.analyzers.video.shots import shot_factory

    calls = []

    def load(**kw):
        calls.append(kw)
        return Dummy()

    monkeypatch.setattr("framescope.analyzers.video.shots.external.load_transnet", load)
    factory = shot_factory("hybrid", dml=2)
    first, second = factory(), factory()
    assert first is not second and calls == [{"dml": 2}]
    with pytest.raises(ValueError, match="nonnegative"):
        shot_factory("fusion", dml=-1)


def test_video_preference_does_not_enable_decode(make_video, monkeypatch):
    path = str(make_video([100] * 8))
    monkeypatch.setenv("FRAMESCOPE_SHOT_DETECTOR", "hybrid")
    monkeypatch.setenv("FRAMESCOPE_SHOT_DML", "1")
    calls = []

    def load(**kw):
        calls.append(kw)
        return Dummy(cuts=[2])

    monkeypatch.setattr("framescope.analyzers.video.shots.external.load_transnet", load)
    for args in ([], ["--video", "--shot-detector", "builtin"], ["--events"]):
        r = CliRunner().invoke(app, ["analyze", path, *args])
        assert r.exit_code == 0, r.output
        items = json.loads(r.output)["analyses"]
        assert any(a["analyzer"] == "video.analysis" for a in items) == bool(args)
        cuts = [f for a in items for f in a["findings"] if f["topic"] == "video.transition"]
        assert len(cuts) == int("--events" in args)
    assert calls == [{"dml": 1}]
