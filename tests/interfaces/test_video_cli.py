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


def test_large_redirected_report_preserves_all_utf8_fields(make_video):
    path = make_video([20, 20, 180, 180])
    result = CliRunner().invoke(
        app, ["analyze", str(path), "--events", "--scopes", "--max-width", "48"]
    )
    assert result.exit_code == 0, result.output[:300]
    report = Report.model_validate_json(result.stdout)
    rows = [e for a in report.analyses for e in a.findings]
    assert next(e for e in rows if e.topic == "video.timeline").data["max_width"] == 48
    assert sum(e.topic == "event.shot_review" for e in rows) == 2
    assert any(e.topic == "video.scopes" for e in rows)


def test_review_offline_escapes_source_and_refuses_overwrite(make_video, tmp_path):
    import json

    cli = CliRunner()
    path = make_video([20, 20, 180, 180])
    payload = json.loads(cli.invoke(app, ["analyze", str(path), "--events"]).stdout)
    payload["source"] = "</script><script>unsafe()</script>"
    source = tmp_path / "analysis.json"
    source.write_text(json.dumps(payload), encoding="utf8")
    page = tmp_path / "report.html"
    args = ["review", str(source), "--output", str(page)]
    assert cli.invoke(app, args).exit_code == 0
    text = page.read_text(encoding="utf8")
    assert payload["source"] not in text and "__REPORT__" not in text
    assert cli.invoke(app, args).exit_code != 0
    assert page.read_text(encoding="utf8") == text
