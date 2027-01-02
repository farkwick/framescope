import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from framescope.analyzers.video.objects import Instance
from framescope.analyzers.video.targets import Target
from framescope.analyzers.video.targets.tracking import aligned
from framescope.interfaces.cli import app


def scene(x, background=0):
    rgb = np.full((64, 96, 3), background, np.uint8)
    rgb[20:44, x : x + 20] = [230, 35, 25]
    return rgb


def box(x):
    return (x / 96, 20 / 64, (x + 20) / 96, 44 / 64)


def test_target_cli_moves_and_preserves_pts(make_video, tmp_path):
    video = make_video([scene(x) for x in (10, 12, 14, 16)], [0, 45, 92, 130])
    dest = tmp_path / "masks"
    args = [
        "target",
        str(video),
        "--start-frame",
        "1",
        "--box",
        *map(str, box(12)),
        "--mask-dir",
        str(dest),
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    frames = json.loads(result.output)["analyses"][0]["findings"][1:]
    assert [f["span"]["start_us"] for f in frames] == [45000, 92000, 130000]
    for f, x in zip(frames, (12, 14, 16), strict=True):
        data = f["data"]
        assert data["track_id"] == 1
        assert data["box_xyxy"] == pytest.approx(box(x), abs=0.02)
        mask = cv2.imdecode(np.frombuffer((dest / data["mask"]).read_bytes(), np.uint8), 0)
        assert mask is not None and mask.shape == (64, 96) and mask[30, x + 10] == 255
    assert CliRunner().invoke(app, args).exit_code != 0


def test_cross_shot_reacquisition_and_ambiguity(make_video):
    video = make_video([scene(10)] * 3 + [scene(62, 200)] * 3)
    calls = []

    def locate(rgb, query):
        calls.append(query)
        return [box(62 if rgb[0, 0, 0] else 10)]

    initial = list(Target(query="红块", locate=locate).analyze(video))
    assert initial[0].data["link_shots"] is False
    assert [f.data["frame"] for f in initial[1:]] == [0, 1, 2]
    assert calls == ["红块"]
    calls.clear()
    frames = list(Target(query="红块", locate=locate, link_shots=True).analyze(video))[1:]
    assert calls == ["红块", "红块"]
    assert [f.data["track_id"] for f in frames] == [1, 1, 1, 2, 2, 2]
    assert frames[3].data["state"] == "linked"
    assert frames[3].data["entity_id"] == frames[0].data["entity_id"]
    assert frames[3].data["similarities"] == pytest.approx([1])
    output = list(Target(query="块", locate=lambda *_: [box(10), box(62)]).analyze(video))
    assert len(output) == 2 and output[-1].data["state"] == "ambiguous"
    assert "track_id" not in output[-1].data


def test_disappearance_and_retry(make_video):
    video = make_video([scene(10), scene(10), 0, 0, scene(50), scene(50)])

    def locate(rgb, query):
        return [box(50)] if rgb[25, 55, 0] else []

    frames = list(Target(box=box(10), query="red", locate=locate, retry_ms=40).analyze(video))[
        1:
    ]
    assert [f.data["state"] for f in frames] == [
        "initialized",
        "tracked",
        "lost",
        "lost",
        "recovered",
        "tracked",
    ]
    assert "box_xyxy" not in frames[2].data


def test_target_rejects_invalid_input(make_video):
    with pytest.raises(ValueError, match="box"):
        Target()
    with pytest.raises(ValueError, match="normalized"):
        Target(box=(0.4, 0.1, 0.1, 0.8))
    with pytest.raises(ValueError, match="exceeds"):
        list(Target(box=box(10), start_frame=3).analyze(make_video([scene(10)] * 2)))


def test_detector_correction_requires_unambiguous_overlap():
    mask = scene(10)[:, :, 0] > 0
    detection = Instance(1, 0.9, (10 / 96, 20 / 64, 20 / 96, 24 / 64), mask)
    assert aligned(box(10), [detection]) is mask
    assert aligned(box(55), [detection]) is None
    assert aligned(box(10), [detection, detection]) is None
