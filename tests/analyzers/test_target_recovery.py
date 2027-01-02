from unittest.mock import Mock

import numpy as np
import pytest

from framescope.analyzers.video import targets
from framescope.analyzers.video.objects import Instance
from framescope.analyzers.video.targets import Target
from framescope.analyzers.video.targets.recovery import Anchor
from framescope.analyzers.video.targets.tracking import bounds


def detection(x=40, category=2, size=120):
    mask = np.zeros((size, size), bool)
    mask[40:60, x : x + 20] = True
    return Instance(category, 0.91, (x / size, 40 / size, 20 / size, 20 / size), mask)


def test_local_recovery_rejects_ambiguous_stale_and_distant():
    rgb = np.zeros((120, 120, 3), np.uint8)
    rgb[:] = [220, 40, 10]
    anchor = Anchor.from_detection(0, rgb, detection(), None)
    good = detection(43)
    assert anchor.recover(40_000, rgb, [good]) is good
    assert anchor.recover(40_000, rgb, [good, detection(37)]) is None
    assert anchor.recover(40_000, rgb, [detection(85)]) is None
    assert anchor.recover(40_000, rgb, [detection(category=3)]) is None
    assert anchor.recover(40_000, 255 - rgb, [good]) is None
    assert anchor.recover(650_001, rgb, [good]) is None


def test_crop_maps_to_full_resolution_and_respects_expiry(monkeypatch):
    rgb = np.zeros((120, 120, 3), np.uint8)
    obj = detection()
    anchor = Anchor.from_detection(0, rgb, obj, None)

    def detect(session, crop):
        assert crop.shape == (64, 64, 3)
        mask = np.zeros((64, 64), bool)
        mask[22:42, 22:42] = True
        return [Instance(2, 0.82, (22 / 64, 22 / 64, 20 / 64, 20 / 64), mask)]

    stub = Mock(side_effect=detect)
    monkeypatch.setattr(targets.recovery, "detect", stub)
    result = anchor.search_crop(500_000, rgb, Mock())
    assert result is not None and result.box == pytest.approx(obj.box)
    np.testing.assert_array_equal(result.mask, obj.mask)
    assert anchor.search_crop(700_000, rgb, Mock()) is None
    stub.assert_called_once()


def test_detection_recovery_runs_between_text_retries(make_video, monkeypatch):
    mask = np.zeros((64, 96), bool)
    mask[10:30, 20:40] = True
    frame = np.zeros((64, 96, 3), np.uint8)
    frame[mask] = 255
    obj = Instance(1, 0.95, (20 / 96, 10 / 64, 20 / 96, 20 / 64), mask)
    video = make_video([frame, 0, frame])
    monkeypatch.setattr(targets, "detect", Mock(side_effect=[[obj], [], [obj]]))
    locate = Mock(return_value=[])
    frames = list(
        Target(query="box", locate=locate, box=bounds(mask), detector=Mock()).analyze(video)
    )[1:]
    assert [f.data["state"] for f in frames] == ["initialized", "lost", "recovered"]
    assert "mask_source" not in frames[1].data
    assert frames[2].data["local_recovery"] is True
    assert frames[2].data["mask_source"] == "rf_detr"
    assert frames[2].data["track_id"] == 2
    locate.assert_called_once()


def test_refinement_requires_detector():
    with pytest.raises(ValueError, match="requires --objects"):
        Target(box=(0, 0, 1, 1), refine_masks=True)
