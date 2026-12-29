from functools import partial

import cv2
import numpy as np
import pytest

from framescope.analyzers.video.camera import Camera
from framescope.pipeline import VideoAnalysis


@pytest.mark.parametrize(
    "angle,scale,dx,pattern",
    [(0, 1, 3, "right"), (3, 1, 0, "counterclockwise"), (0, 1.05, 0, "expand")],
)
def test_transform(make_video, angle, scale, dx, pattern):
    a = np.random.default_rng(8).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    matrix = cv2.getRotationMatrix2D((47.5, 31.5), angle, scale)
    matrix[0, 2] += dx
    b = cv2.warpAffine(a, matrix, (96, 64), borderMode=cv2.BORDER_REFLECT)
    result = list(VideoAnalysis(partial(Camera, per_frame=True)).analyze(make_video([a, b])))
    assert result[-1].data["pattern"] == pattern
    fit = result[-2].data
    assert fit["scale"] == pytest.approx(scale, abs=0.012)
    assert fit["rotation_deg"] == pytest.approx(-angle, abs=0.5)
    assert fit["dx_px"] == pytest.approx(dx, abs=0.3)


def test_unknown(make_video):
    _, measurement, summary = VideoAnalysis(Camera).analyze(make_video([10, 10, 255]))
    assert summary.data["pair_counts"] == {"unknown": 1, "discontinuity": 1}
    assert measurement.data["mean_velocity_change_px_s"] is None


def test_jitter(make_video):
    a = np.random.default_rng(11).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    for offsets, expected in [([0, 1, 2, 3, 4], False), ([0, 2, 0, 2, 0], True)]:
        path = make_video([np.roll(a, x, 1) for x in offsets])
        _, _, summary = VideoAnalysis(Camera).analyze(path)
        assert summary.data["shake_candidate"] is expected
