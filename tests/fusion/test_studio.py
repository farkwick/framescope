import json
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from framescope.analyzers.video.semantics.cues import read_cues
from framescope.core import Analysis, Finding, Report, TimeSpan
from framescope.fusion.studio import Studio
from framescope.infrastructure.models.registry import ModelUnavailable
from framescope.interfaces.cli import app
from framescope.interfaces.review import render_review


def f(topic, start, end, **data):
    return Finding(
        topic=topic, kind="observation", span=TimeSpan(start_us=start, end_us=end), data=data
    )


def report(*items):
    return Report(
        source="fixture.mp4", analyses=(Analysis(analyzer="test", version="1", findings=items),)
    )


def layer(*items):
    return Studio().fuse(report(*items)).analyses[-1].findings


def sem(start, scene, clothing="blue", gaze="left"):
    return f(
        "video.semantics.frame",
        start,
        start + 1,
        description={"scene": scene, "subjects": ["person"]},
        elements={
            "people": [{"clothing": clothing, "gaze": gaze, "appearance": "unknown"}],
            "objects": [{"name": "bag"}],
        },
        cues=[{"aspect": "mood", "candidate": "calm", "evidence": "still water"}],
    )


def test_cut_and_recurrence():
    original = report(
        f("video.shot", 0, 1000000),
        f("video.shot", 1000000, 3000000),
        f("video.shot", 3000000, 4000000),
        sem(0, "river"),
        sem(1000000, "street", gaze="right"),
        sem(3000000, "river"),
        f("video.transition", 1000000, 1040000, boundary_us=1000000, type="hard_cut"),
        f("video.motion.interval", 500000, 1500000, state="moving"),
        f("audio.beat", 880000, 880001),
        f("audio.onset", 1120001, 1120002),
        f("video.camera_motion.step", 950000, 1000000, direction="left", mode="horizontal"),
        f("video.camera_motion.step", 1000000, 1050000, direction="left", mode="horizontal"),
        f("video.saliency.frame", 950000, 1000000, center=[0.3, 0.3]),
        f("video.saliency.frame", 1000000, 1050000, center=[0.3, 0.4]),
    )
    fused = Studio().fuse(original)
    assert fused == Studio().fuse(fused) and fused.analyses[:-1] == original.analyses
    shot, cut, second, _, third, summary = fused.analyses[-1].findings
    assert shot.model_dump()["data"]["activity"]["motion_coverage"] == 0.5
    assert second.model_dump()["data"]["activity"]["motion_coverage"] == 0.25
    assert third.model_dump()["data"]["role"] == "return_candidate"
    assert cut.model_dump()["data"]["transition"] == "hard_cut"
    assert (
        cut.model_dump()["data"]["beat"]["offset_us"] == -120000
        and cut.model_dump()["data"]["onset"] is None
    )
    assert set(cut.model_dump()["data"]["editing_candidates"]) == {
        "near_beat",
        "direction_match",
        "graphic_match_candidate",
    }
    assert cut.model_dump()["data"]["continuity"]["shared_objects"] == ["bag"]
    assert cut.model_dump()["data"]["continuity"]["appearance_pairs"] == [
        {
            "from_index": 0,
            "to_index": 0,
            "matching_attributes": ["clothing"],
            "changes": ["gaze"],
        }
    ]
    assert summary.model_dump()["data"]["curve"][0]["visual_mood"] == "calm"
    assert Studio(0).fuse(original).analyses[-1].findings[1].data["beat"] is None


def test_no_fabrication_from_gaps_or_whole_video_luma():
    a, b, s = layer(
        f("video.shot", 0, 5),
        f("video.shot", 7, 12),
        f("video.lighting", 0, 12, grid_luma=[0.8] * 9),
        f("video.semantics.frame", 4, 9, description={"scene": "leak"}),
    )
    assert a.model_dump()["data"]["lighting"] == b.model_dump()["data"]["lighting"] == {}
    assert (
        a.model_dump()["data"]["energy"] is None
        and a.model_dump()["data"]["art"]["scenes"] == []
    )
    assert b.model_dump()["data"]["role"] == "gap" and s.model_dump()["data"]["cuts"] == 0


def test_spatial_contrast_and_tone():
    a, c, b, _ = layer(
        f("video.shot", 0, 10),
        f("video.shot", 10, 20),
        f(
            "video.lighting.shot",
            0,
            10,
            grid_luma=[0.2, 0.5, 0.8] * 3,
            mean_luma=0.6,
            shadow_fraction=0.1,
            highlight_fraction=0.1,
        ),
        f(
            "video.lighting.shot",
            10,
            20,
            grid_luma=[0.1] * 9,
            mean_luma=0.1,
            shadow_fraction=0.8,
            highlight_fraction=0.1,
        ),
        f("video.color", 0, 10, palette=[{"hex": "#ffffff"}]),
    )
    assert a.model_dump()["data"]["lighting"]["brighter_region"] == "right"
    assert b.model_dump()["data"]["lighting"]["key"] == "low"
    assert c.model_dump()["data"]["continuity"]["luma_change"] == -0.5
    assert "tonal_shift" in c.model_dump()["data"]["editing_candidates"]
    assert a.model_dump()["data"]["color"]["palette"] == ["#ffffff"]


def test_ambiguous_and_stale_samples():
    _, c, _, _ = layer(
        f("video.shot", 0, 1000000),
        f("video.shot", 1000000, 2000000),
        sem(0, "room", "unknown"),
        sem(1000000, "room", "unknown"),
        f("video.saliency.frame", 0, 1, center=[0.3, 0.3]),
        f("video.saliency.frame", 1000000, 1000001, center=[0.3, 0.3]),
    )
    assert c.model_dump()["data"]["continuity"]["appearance_pairs"] == []
    assert c.model_dump()["data"]["continuity"]["center_shift"] is None
    assert c.model_dump()["data"]["continuity"]["scene_candidate"]


def test_invalid_time_and_evidence():
    with pytest.raises(ValueError, match="Overlapping"):
        layer(f("video.shot", 0, 10), f("video.shot", 9, 20))
    with pytest.raises(ValueError, match="video.shot"):
        layer()
    with pytest.raises(ValueError, match="tolerance"):
        Studio(-1)
    a = report(f("video.shot", 0, 10))
    with pytest.raises(ValueError, match="duplicate"):
        Studio().fuse(Report(source="x", analyses=a.analyses * 2))


def test_filter_empty_or_repeated_candidates():
    m = Mock()
    cue = {"aspect": "angle", "candidate": "low viewpoint", "evidence": "horizon below subject"}
    m.generate.return_value = json.dumps(
        {
            "cues": [
                cue,
                cue,
                {**cue, "aspect": "mood", "candidate": "未知"},
                {**cue, "aspect": "light", "candidate": "主辅光"},
                {**cue, "aspect": "perspective", "candidate": "中景"},
            ]
        }
    )
    status, cues = read_cues(m, b"test")
    assert status == "available" and [c.model_dump() for c in cues] == [cue]
    m.generate.side_effect = ModelUnavailable("offline")
    assert read_cues(m, b"test") == ("failed", [])


def test_studio_cli_and_html(make_video, tmp_path):
    path = make_video([0, 0, 0, 255, 255], times=[100, 150, 200, 240, 400])
    cli = CliRunner()
    response = cli.invoke(app, ["analyze", str(path), "--studio"])
    assert response.exit_code == 0, response.exception
    result = Report.model_validate_json(response.stdout_bytes)
    a, _, b, _ = result.analyses[-1].findings
    assert (
        a.model_dump()["data"]["lighting"]["luma"] < 0.05
        and b.model_dump()["data"]["lighting"]["luma"] > 0.95
    )
    assert a.model_dump()["data"]["candidates"] == []
    assert a.span and a.span.start_us == 100000
    file = tmp_path / "report.json"
    file.write_bytes(response.stdout_bytes)
    rebuilt = cli.invoke(app, ["events", str(file), "--studio"])
    assert rebuilt.exit_code == 0
    assert Report.model_validate_json(rebuilt.stdout_bytes) == result
    out = tmp_path / "review.html"
    render_review(result, out)
    text = out.read_text(encoding="utf8")
    assert "studio.summary" in text and "production_notes" in text
    a.data["sources"] = {"shot": ["bad#42"]}
    with pytest.raises(ValueError, match="Broken studio"):
        render_review(result, tmp_path / "broken.html")


def test_offline_cue_screen_and_brightness_review():
    shot, _ = layer(
        f("video.shot", 0, 10),
        f("video.lighting.shot", 0, 10, grid_luma=[0.2, 0.5, 0.8] * 3),
        f(
            "video.semantics.frame",
            0,
            1,
            cues=[
                {"aspect": "perspective", "candidate": "中景", "evidence": "树"},
                {"aspect": "angle"},
                {"aspect": "light", "candidate": "左侧", "evidence": "边缘阴影"},
            ],
        ),
    )
    cues = shot.model_dump()["data"]["candidates"]
    assert len(cues) == 1 and cues[0]["brightness_check"] == "review"


def test_duration_weighted_moves_and_direction_return():
    shot, _ = layer(
        f("video.shot", 0, 100),
        f("video.camera_motion.segment", 0, 10, mode="fixed"),
        f("video.camera_motion.segment", 10, 90, mode="horizontal"),
        f("video.camera_motion.segment", 90, 100, mode="fixed"),
    )
    camera = shot.model_dump()["data"]["camera"]
    assert camera["mode"] == "horizontal"
    assert camera["sequence"] == ["fixed", "horizontal", "fixed"]
