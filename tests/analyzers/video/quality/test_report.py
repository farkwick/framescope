from functools import partial

import cv2
import numpy as np
import pytest

from framescope.analyzers.video.camera import Camera, geometry
from framescope.analyzers.video.quality import Quality, QualityThresholds
from framescope.pipeline import VideoAnalysis


def test_native_lattice(make_video):
    pattern = ((np.arange(96) // 8) % 2 * 24 + 100).astype(np.uint8)
    pixels = np.tile(pattern[None, :, None], (64, 1, 3))
    path = make_video([pixels])
    for width in (48, 96):
        results = list(VideoAnalysis(Quality, max_width=width).analyze(path))
        risk = next(f for f in results if f.data.get("type") == "blockiness")
        assert risk.data["value"] == 24 and risk.data["metric"] == "block_excess"


def test_local_evidence(make_video):
    a = np.full((64, 96, 3), 100, np.uint8)
    a[:22, :32] = 255
    path = make_video([a, a])
    out = list(VideoAnalysis(partial(Quality, per_frame=True)).analyze(path))
    risk = next(r for r in out if r.data.get("type") == "local_highlight")
    assert risk.data["cells"] == [0] and risk.data["frames"] == 2
    frames = [f for f in out if f.topic == "video.quality.frame"]
    regions = frames[0].data["regions"]
    assert len(frames) == 2 and isinstance(regions, list) and len(regions) == 9


def test_motion_and_cast(make_video):
    gray = np.random.default_rng(6).integers(0, 255, (64, 96), dtype=np.uint8)
    blur = cv2.blur(gray, (13, 1))
    path = make_video([np.repeat(blur[:, :, None], 3, axis=2), (155, 115, 104)])
    events = list(VideoAnalysis(Quality).analyze(path))
    assert {"motion_blur", "color_cast"} <= {str(f.data.get("type")) for f in events}
    for f in events[2:]:
        assert f.span and {"region", "metric", "value", "threshold"} <= f.data.keys()


def test_single_fit(make_video, monkeypatch):
    a = np.random.default_rng(7).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    calls = 0
    original = geometry.estimate

    def count(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(geometry, "estimate", count)
    list(VideoAnalysis(Quality, Camera).analyze(make_video([a, np.roll(a, 2, 1), a])))
    assert calls == 2


def test_invalid_thresholds():
    with pytest.raises(ValueError):
        QualityThresholds(freeze_us=0)
    with pytest.raises(ValueError):
        QualityThresholds(block_excess=float("nan"))
