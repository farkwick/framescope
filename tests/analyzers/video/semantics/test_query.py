import json
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from framescope.analyzers.video.semantics.query import VisualQuery
from framescope.core import TimeSpan
from framescope.interfaces.cli import app


def session(*responses):
    model = Mock(model="local")
    model.generate.side_effect = [json.dumps(x, ensure_ascii=False) for x in responses]
    return model


def test_find_keeps_pts_shot_boundaries_and_stops_at_first(make_video):
    video = make_video([0, 0, 200, 200, 10, 10], [100, 122, 165, 198, 240, 310])
    model = session(
        {"status": "absent", "evidence": "dark"}, {"status": "match", "evidence": "bright"}
    )
    rows = list(VisualQuery(model, "变亮", find=True, first=True).analyze(video))
    assert len(rows) == 3 and model.generate.call_count == 2
    assert rows[1].span == TimeSpan(start_us=165000, end_us=240000)
    assert rows[1].data["frames"] == [
        {"frame": 2, "time_us": 165000},
        {"frame": 3, "time_us": 198000},
    ]
    assert rows[-1].data["matches"] == 1


def test_cross_window_answer_and_no_images_in_report(make_video, monkeypatch):
    video = make_video([10] * 6)
    model = session(*[{"status": "answered", "answer": a} for a in ("猫", "狗", "猫和狗")])
    monkeypatch.setattr("framescope.interfaces.cli.Runtime.vision", lambda *a, **kw: model)
    result = CliRunner().invoke(
        app, ["ask", str(video), "看见哪些动物？", "--window-ms", "120"]
    )
    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)["analyses"][0]["findings"]
    assert rows[-1]["data"]["answer"] == "猫和狗"
    assert [len(c.args[0]) for c in model.generate.call_args_list] == [3, 3, 0]
    assert "看见哪些动物" in model.generate.call_args.args[1]
    assert "jpeg" not in result.stdout


def test_single_and_uncertain(make_video):
    video = make_video([20, 40, 60])
    model = session({"status": "uncertain", "answer": "遮挡"})
    rows = list(VisualQuery(model, "颜色", frame=1).analyze(video))
    assert rows[0].span == TimeSpan(start_us=40000, end_us=80000)
    assert rows[-1].data["status"] == "uncertain"
    with pytest.raises(ValueError, match="exceeds"):
        list(VisualQuery(model, "颜色", frame=3).analyze(video))
    assert model.generate.call_count == 1


@pytest.mark.parametrize(
    "status,expected", [("absent", "not_found"), ("uncertain", "uncertain")]
)
def test_invalid_output_cannot_become_a_hit(make_video, status, expected):
    model = session({"status": "match"}, {"status": status, "evidence": "未见"})
    rows = list(VisualQuery(model, "花", find=True).analyze(make_video([10] * 2)))
    assert rows[-1].data["status"] == expected and rows[-1].data["matches"] == 0
    assert model.generate.call_count == 2
    with pytest.raises(ValueError):
        list(VisualQuery(session({}, {}), "花", find=True).analyze(make_video([10] * 2)))


def test_invalid_modes():
    with pytest.raises(ValueError):
        VisualQuery(session(), "人", first=True)
    with pytest.raises(ValueError):
        VisualQuery(session(), "人", frame=0, find=True)
    with pytest.raises(ValueError):
        VisualQuery(session(), "人", window_ms=0)


def test_locate_report(make_video, monkeypatch):
    model = session({"boxes": [[20, 10, 500, 750]]})
    monkeypatch.setattr("framescope.interfaces.cli.Runtime.vision", lambda *a, **kw: model)
    result = CliRunner().invoke(
        app, ["locate", str(make_video([10, 20])), "人", "--frame", "1"]
    )
    assert result.exit_code == 0, result.output
    row = json.loads(result.stdout)["analyses"][0]["findings"][0]
    assert row["span"]["start_us"] == 40000
    assert row["data"]["boxes_xyxy"] == [[0.02, 0.01, 0.5, 0.75]]
    assert row["data"]["width"] == 96


@pytest.mark.parametrize(
    "boxes,expected",
    [([], "unconfirmed"), ([[0, 0, 300, 300], [400, 400, 800, 800]], "ambiguous")],
)
def test_target_does_not_lock_on_failed_crop(make_video, monkeypatch, boxes, expected):
    model = session({"boxes": [[300, 300, 500, 500]]}, {"boxes": boxes})
    monkeypatch.setattr("framescope.interfaces.cli.Runtime.vision", lambda *a, **kw: model)
    result = CliRunner().invoke(
        app, ["target", str(make_video([10, 10])), "--query", "左边的狗", "--refine-location"]
    )
    assert result.exit_code == 0, result.output
    row = json.loads(result.stdout)["analyses"][0]["findings"][1]["data"]
    assert row["state"] == expected and row["location_checks"][0]["status"] == expected
    assert "track_id" not in row
