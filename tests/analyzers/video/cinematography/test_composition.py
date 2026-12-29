from functools import partial

import numpy as np
import pytest
from typer.testing import CliRunner

from framescope.analyzers.video.objects import Objects
from framescope.interfaces.cli import app
from framescope.pipeline import VideoAnalysis


class Fixture:
    device = "cpu"
    inputs = ("input",)
    outputs = ("boxes", "labels", "masks")

    def run(self, inputs):
        labels = np.full((1, 100, 91), -10, np.float32)
        labels[0, 0, 1] = 3
        masks = np.full((1, 100, 78, 78), -5, np.float32)
        masks[0, 0, 20:58, 20:58] = 5
        return {"boxes": np.full((1, 100, 4), 0.5), "labels": labels, "masks": masks}

    def close(self):
        pass


def test_cut_track_and_missing_pose(make_video):
    path = make_video([10, 10, 240, 240])
    events = list(VideoAnalysis(partial(Objects, Fixture(), composition=True)).analyze(path))
    frames = [e.data for e in events if e.topic == "video.composition.frame"]
    assert [f["shot"] for f in frames] == [1, 1, 2, 2]
    assert [f["primary_track_id"] for f in frames] == [1, 1, 2, 2]
    assert all(not f["primary_changed"] for f in frames)
    assert len([e for e in events if e.topic == "video.composition.track"]) == 2
    subjects = frames[0]["subjects"]
    assert isinstance(subjects, list) and isinstance(subjects[0], dict)
    assert subjects[0]["headroom"] is None and subjects[0]["look_room"] is None
    empty = list(
        VideoAnalysis(partial(Objects, Fixture(), composition=True, threshold=0.999)).analyze(
            path
        )
    )
    assert empty[-1].data["with_subject"] == 0
    assert all(
        e.data["primary_track_id"] is None
        for e in empty
        if e.topic == "video.composition.frame"
    )
    plain = VideoAnalysis(partial(Objects, Fixture(), track=True)).analyze(path)
    assert not any(e.topic.startswith("video.composition") for e in plain)


def test_cli_control(make_video, monkeypatch, tmp_path):
    with pytest.raises(ValueError):
        Objects(Fixture(), composition=True, interval_us=10)
    monkeypatch.setenv("FRAMESCOPE_MODEL_DIR", str(tmp_path / "empty"))
    args = ["analyze", str(make_video([0])), "--composition"]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1 and "not registered" in result.output
    result = CliRunner().invoke(app, [*args, "--objects-ms", "200"])
    assert result.exit_code == 1 and "requires --objects-ms 0" in result.output


def test_cinematography(make_video):
    path = make_video([10, 10, 240, 240])
    events = list(VideoAnalysis(partial(Objects, Fixture(), cinematography=True)).analyze(path))
    assert [f.data["shot"] for f in events if f.topic == "video.shot_scale.frame"] == [
        1,
        1,
        2,
        2,
    ]
    assert [f.data["mode"] for f in events if f.topic == "video.camera_motion.step"] == [
        "unknown",
        "cut",
        "unknown",
    ]
    assert not any(f.topic.startswith("video.composition") for f in events)
    with pytest.raises(ValueError):
        Objects(Fixture(), cinematography=True, interval_us=100)
