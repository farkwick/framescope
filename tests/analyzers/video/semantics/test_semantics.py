import json

import pytest
from typer.testing import CliRunner

from framescope.analyzers.video.semantics import Semantics
from framescope.analyzers.video.semantics.description import describe
from framescope.analyzers.video.shots import Shots
from framescope.core import Finding, TimeSpan
from framescope.interfaces.cli import app
from framescope.media import VideoReader
from framescope.pipeline import VideoAnalysis


class Fake:
    model = "test"

    def __init__(self):
        self.calls = []

    def generate(self, images, prompt, schema):
        assert all(jpeg.startswith(b"\xff\xd8") for jpeg in images)
        assert schema["additionalProperties"] is False
        self.calls.append(len(images))
        return json.dumps(
            {"scene": "林间骑行", "subjects": ["bike"], "action": "moving", "uncertain": []}
        )


def test_cut_and_short_shot(make_video):
    model = Fake()
    path = make_video([0, 0, 0, 255, 255], times=[100, 150, 200, 240, 400])
    events = list(VideoAnalysis(Shots, enrich=Semantics(model)).analyze(path))
    windows = [e for e in events if e.topic == "video.semantics.window"]
    assert model.calls == [1, 3, 1, 2]
    assert [x.data["shot"] for x in windows] == [1, 2]
    assert windows[0].span == TimeSpan(start_us=100000, end_us=240000)
    assert all(e.kind == "inference" for e in windows)
    assert "jpeg" not in windows[0].model_dump_json()


def test_long_and_single(make_video):
    model = Fake()
    events = list(
        VideoAnalysis(Shots, enrich=Semantics(model, window_us=120000)).analyze(
            make_video([0] * 7)
        )
    )
    assert model.calls == [1, 3, 1, 3, 1]
    assert events[-1].topic == "video.semantics.frame"
    with pytest.raises(ValueError):
        Semantics(model, window_us=0)


def test_join_by_source_time(make_video):
    path = make_video([0] * 10)
    span = TimeSpan(start_us=0, end_us=400000)
    events = [
        Finding(topic="video.shot", kind="inference", span=span, data={}),
        Finding(
            topic="video.motion.interval",
            kind="inference",
            span=span,
            data={"peak_us": 120000, "peak_px_s": 90, "state": "moving"},
        ),
        Finding(
            topic="video.objects.frame",
            kind="inference",
            span=TimeSpan(start_us=120000, end_us=160000),
            data={"instances": [{"label": "car"}]},
        ),
    ]
    results = list(Semantics(Fake())(VideoReader(path), events))
    assert results[:3] == events
    assert results[3].data["evidence"] == [
        {
            "primary_motion_to_next": None,
            "frame": 3,
            "time_us": 120000,
            "selection": "motion_peak",
            "motion_peak_px_s": 90.0,
            "detected": ["car"],
        }
    ]
    with pytest.raises(ValueError, match="Shots"):
        list(Semantics(Fake())(VideoReader(path), []))


def test_reject_invalid_output(monkeypatch):
    model = Fake()
    monkeypatch.setattr(model, "generate", lambda *_: '{"scene":"x"}')
    with pytest.raises(RuntimeError, match="Invalid structured"):
        describe(model, [b"jpeg"])


def test_cli(make_video, monkeypatch):
    model = Fake()
    monkeypatch.setattr("framescope.interfaces.cli.Runtime.vision", lambda *a, **kw: model)
    args = ["analyze", str(make_video([0, 0, 0]))]
    result = CliRunner().invoke(app, args + ["--semantics"])
    assert result.exit_code == 0 and "video.semantics.window" in result.output
    assert model.calls == [1, 3]
    assert "林间骑行" in result.stdout_bytes.decode("utf8")
    assert CliRunner().invoke(app, args + ["--ollama-port", "11435"]).exit_code == 1


def test_primary_motion_uses_track_and_start_time(make_video):
    path = make_video([10, 10, 10, 10])
    span = TimeSpan(start_us=80000, end_us=120000)
    events = [
        Finding(
            topic="video.shot",
            kind="inference",
            span=TimeSpan(start_us=0, end_us=160000),
            data={},
        ),
        Finding(
            topic="video.shot_scale.frame",
            kind="inference",
            span=span,
            data={"track_id": 2, "label": "car", "scale": "full", "area_fraction": 0.3},
        ),
    ]
    for track, direction in [(2, "left"), (1, "right")]:
        events.append(
            Finding(
                topic="video.subject_motion.step",
                kind="inference",
                span=span,
                data={
                    "track_id": track,
                    "state": "moving",
                    "direction": direction,
                    "speed_px_s": 45,
                    "screen_px_s": [3, 0],
                },
            )
        )
    data = list(Semantics(Fake())(VideoReader(path), events))[-1].model_dump()["data"][
        "evidence"
    ]
    assert data[1]["primary_motion_to_next"]["direction"] == "left"
    assert data[0]["primary_motion_to_next"] is None
