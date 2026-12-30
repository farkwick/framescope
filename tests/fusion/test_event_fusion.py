import json

import numpy as np
import pytest
from typer.testing import CliRunner

from framescope import Analysis, Finding, Report, TimeSpan
from framescope.fusion import TemporalEvents
from framescope.interfaces.cli import app


def row(topic, start, end, **data):
    return Finding(
        topic=topic, span=TimeSpan(start_us=start, end_us=end), kind="inference", data=data
    )


def report(*rows):
    return Report(
        source="example", analyses=(Analysis(analyzer="fixture", version="1", findings=rows),)
    )


def events(r, tolerance=120000):
    return [
        f.model_dump()
        for f in TemporalEvents(tolerance_us=tolerance).fuse(r).analyses[-1].findings[:-1]
    ]


def action():
    return row(
        "video.action.interval",
        100000,
        420000,
        track_id=1,
        peak_us=300000,
        peak_diagonals_s=0.5,
        open_start=True,
        open_end=False,
    )


def test_track_scope_and_evidence():
    r = report(
        row("video.shot", 0, 500000),
        action(),
        row("video.tracking.track", 0, 430000, track_id=1, label="dog", shot=1),
        row("video.action.phase", 100000, 420000, track_id=1, phase="sustained"),
        row("video.action.phase", 100000, 420000, track_id=2, phase="accelerating"),
        row(
            "video.action.moment",
            300000,
            310000,
            peak=True,
            turn=False,
            track_id=1,
            impact_candidate=True,
        ),
        row(
            "video.semantics.window",
            0,
            500000,
            shot=1,
            evidence=[{"time_us": 0}, {"time_us": 420000}],
            description={"action": "not sampled"},
        ),
        row(
            "video.semantics.detail",
            0,
            500000,
            shot=1,
            evidence=[{"time_us": 120000}],
            description={"action": "scene"},
        ),
        row(
            "video.tracking.gap",
            430000,
            480000,
            track_id=1,
            recovered=True,
            occlusion_candidate=False,
        ),
    )
    a, g = events(r)
    d = a["data"]
    assert d["label"] == "dog" and d["source"] == "fixture#1" and d["open_start"]
    assert [x["phase"] for x in d["phases"]] == ["sustained"]
    assert d["moments"][0]["impact_candidate"]
    assert [c["action"] for c in d["context"]] == ["scene"]
    assert g["topic"] == "event.track_gap" and g["data"]["recovered"]
    fused = TemporalEvents().fuse(r)
    assert TemporalEvents().fuse(fused) == fused and fused.analyses[:-1] == r.analyses


@pytest.mark.parametrize(
    "offset,expected",
    [(-120000, True), (0, True), (120000, True), (120001, False), (-120001, False)],
)
def test_alignment(offset, expected):
    r = report(
        row("video.shot", 0, 500000),
        action(),
        row("audio.beat", 300000 + offset, 310000 + offset),
    )
    links = events(r)[0]["data"]["audio_matches"]
    assert [f["offset_us"] for f in links] == ([offset] if expected else [])


def test_cut_gap_and_word_ownership():
    r = report(
        row("video.shot", 0, 500000),
        row("video.shot", 500000, 800000),
        row("video.motion.interval", 250000, 600000, state="moving", peak_us=490000),
        row("audio.beat", 500000, 510000),
        row("audio.onset", 420000, 430000, relative_strength=1.0),
        row("audio.gap", 450000, 470000),
        row("audio.speech.segment", 500000, 620000, text="test"),
        row("audio.speech.word", 510000, 530000, segment_start_us=500000),
        row("audio.speech.word", 510000, 530000, segment_start_us=495000),
    )
    results = events(r)
    a, b = [e for e in results if e["topic"] == "event.motion"]
    assert a["span"]["end_us"] == b["span"]["start_us"] == 500000
    assert not a["data"]["audio_matches"] and not a["data"]["speech"]
    assert b["data"]["peak_us"] is None and len(b["data"]["speech"]) == 1
    assert next(e for e in results if e["topic"] == "event.speech")["data"]["words"] == [
        "fixture#7"
    ]


def test_no_events():
    assert events(report()) == []
    with pytest.raises(ValueError):
        TemporalEvents(tolerance_us=-1)


def test_cli(make_video, tmp_path):
    path = make_video([10, 10, 200, 200])
    cli = CliRunner()
    result = cli.invoke(app, ["analyze", str(path), "--events"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)
    assert [a["analyzer"] for a in data["analyses"]] == [
        "media.ffprobe",
        "video.analysis",
        "temporal.events",
    ]
    saved = tmp_path / "test.json"
    saved.write_text(result.output, encoding="utf8")
    second = cli.invoke(app, ["events", str(saved), "--tolerance-ms", "10"])
    assert second.exit_code == 0
    assert (
        json.loads(second.output)["analyses"][-1]["findings"][-1]["data"]["audio_tolerance_us"]
        == 10000
    )


def test_low_contrast_edit(make_video):
    from framescope.analyzers.video.shots import Shots
    from framescope.pipeline import VideoAnalysis

    a = np.full((64, 96, 3), 100, np.uint8)
    a[:, :48] = 140
    b = a[:, ::-1].copy()
    for frames, count in [([a, a, b, b], 2), ([a, a, a + 40, a + 40], 1), ([a, a, b, a, a], 1)]:
        result = VideoAnalysis(Shots).analyze(make_video(frames))
        assert sum(f.topic == "video.shot" for f in result) == count


def test_valid_second_nearest_on_same_side_of_gap():
    r = report(
        row("video.shot", 0, 500000),
        action(),
        row("audio.gap", 305000, 315000),
        row("audio.beat", 320000, 330000),
        row("audio.beat", 240000, 250000),
    )
    assert events(r)[0]["data"]["audio_matches"][0]["offset_us"] == -60000


def test_visual_sound_windows_do_not_create_sync_evidence():
    r = report(
        row("video.shot", 0, 500000),
        action(),
        row("audio.semantic.event", 300000, 900000, label="impact", review=True),
        row("audio.dialogue.turn", 500000, 800000, speaker="SPK_01"),
    )
    result = events(r)
    assert {x["topic"] for x in result} == {"event.action", "event.shot_audio"}
    a = next(x["data"] for x in result if x["topic"] == "event.action")
    assert a["audio_matches"] == []
    assert len(a["audio_context"]) == 1
    match = a["audio_context"][0]
    assert match["overlap_us"] == 120000 and match["review"] and match["label"] == "impact"


def test_alignment_reports_offsets_and_excludes_only_missing_audio():
    r = report(
        row("video.timeline", 0, 1000000, estimated_end=True),
        row("audio.timeline", -80000, 900000),
        row("audio.silence", 0, 300000),
        row("audio.gap", -50000, 10000),
        row("audio.gap", 400000, 450000),
        row("audio.gap", 430000, 480000),
    )
    data = TemporalEvents().fuse(r).analyses[-1].findings[-1].data
    assert data["timeline_alignment"] == {
        "audio_start_minus_video_us": -80000,
        "audio_end_minus_video_us": -100000,
        "video_end_estimated": True,
        "overlap_us": 900000,
        "gap_in_overlap_us": 90000,
        "video_audio_coverage": 0.81,
    }
    assert (
        TemporalEvents().fuse(report()).analyses[-1].findings[-1].data["timeline_alignment"]
        is None
    )


@pytest.mark.parametrize(
    "label,review,gap,expected",
    [
        ("impact", False, False, True),
        ("dog", False, False, False),
        ("impact", True, False, False),
        ("impact", False, True, False),
    ],
)
def test_impact_requires_onset_and_supported_semantics(label, review, gap, expected):
    rows = [
        row("video.shot", 0, 500000),
        action(),
        row(
            "video.action.moment",
            300000,
            310000,
            peak=True,
            turn=False,
            track_id=1,
            impact_candidate=True,
        ),
        row("audio.onset", 325000, 330000, relative_strength=1),
        row("audio.semantic.event", 0, 500000, label=label, review=review),
    ]
    if gap:
        rows.append(row("audio.gap", 310000, 315000))
    event = next(e for e in events(report(*rows)) if e["topic"] == "event.action")
    match = event["data"]["moments"][0]["audio_impact_match"]
    assert bool(match) == expected
    if expected:
        assert match["offset_us"] == 25000
        assert match["semantic_source"] == "fixture#4"


def test_shot_review_clips_evidence_and_preserves_original():
    source = report(
        row("video.shot", 0, 500),
        row("video.shot", 500, 1000),
        row("video.color", 0, 500),
        row("video.color", 500, 1000),
        row("audio.dropout", 490, 510),
        row("video.quality.risk", 500, 700),
    )
    first, second = [
        e["data"]["evidence"] for e in events(source) if e["topic"] == "event.shot_review"
    ]
    assert [x["source"] for x in first] == ["fixture#2", "fixture#4"]
    assert first[-1]["end_us"] == 500
    assert second[-1]["start_us"] == 500
    assert second[1]["source"] == "fixture#5"
    assert TemporalEvents().fuse(TemporalEvents().fuse(source)) == TemporalEvents().fuse(source)
