import numpy as np
import pytest
from typer.testing import CliRunner

from framescope.core import Report
from framescope.interfaces.cli import app
from framescope.media import VideoReader


@pytest.mark.parametrize("details", [True, False])
def test_shared_pass(make_video, monkeypatch, details):
    source = np.random.default_rng(94).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    path = make_video([np.roll(source, i, axis=1) for i in range(6)])
    calls = 0
    original = VideoReader.frames

    def counted(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(VideoReader, "frames", counted)
    args = ["analyze", str(path), "--video"]
    if details:
        args.append("--details")
    res = CliRunner().invoke(app, args)
    assert res.exit_code == 0, res.output
    assert calls == 1
    report = Report.model_validate_json(res.stdout)
    topics = [f.topic for f in report.analyses[-1].findings]
    for name in ("motion", "camera", "color", "lighting", "saliency"):
        assert "video." + name in topics
    for name in (
        "motion.flow",
        "camera.transform",
        "color.frame",
        "lighting.frame",
        "quality.frame",
    ):
        assert ("video." + name in topics) == details


def test_details_needs_video():
    result = CliRunner().invoke(app, ["analyze", "test.mp4", "--details"])
    assert result.exit_code == 1 and "requires --video" in result.output
