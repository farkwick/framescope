import cv2
import numpy as np
from typer.testing import CliRunner

from framescope.analyzers.video.quality import Quality
from framescope.core import Report, TimeSpan
from framescope.interfaces.cli import app
from framescope.pipeline import VideoAnalysis


def test_risk_spans(make_video):
    path = make_video([100, 0, 0, 0, 15, 255, 255])
    result = list(VideoAnalysis(Quality).analyze(path))
    risks = [(r.data["type"], r.span) for r in result[2:]]
    assert risks == [
        ("black", TimeSpan(start_us=40000, end_us=160000)),
        ("duplicate", TimeSpan(start_us=80000, end_us=160000)),
        ("underexposure", TimeSpan(start_us=160000, end_us=200000)),
        ("overexposure", TimeSpan(start_us=200000, end_us=280000)),
        ("white", TimeSpan(start_us=200000, end_us=280000)),
        ("duplicate", TimeSpan(start_us=240000, end_us=280000)),
    ]


def test_blur_and_noise(make_video):
    y, x = np.indices((64, 96))
    sharp = np.repeat((((x // 16 + y // 16) % 2) * 255).astype("uint8")[:, :, None], 3, axis=2)
    blurred = cv2.GaussianBlur(sharp, (19, 19), 4)
    noise = np.random.default_rng(5).normal(128, 36, sharp.shape).clip(0, 255).astype("uint8")
    result = list(VideoAnalysis(Quality).analyze(make_video([sharp, blurred, noise])))
    assert [(r.data["type"], r.span.start_us) for r in result[2:] if r.span] == [
        ("blur", 40000),
        ("noise", 80000),
    ]


def test_cli_video(make_video):
    path = make_video([0, 0, 200, 200])
    res = CliRunner().invoke(app, ["analyze", str(path), "--video"])
    assert res.exit_code == 0, res.output
    report = Report.model_validate_json(res.stdout)
    assert len(report.analyses) == 2
    topics = {f.topic for f in report.analyses[1].findings}
    assert {"video.timeline", "video.shot", "video.appearance", "video.quality.risk"} <= topics
