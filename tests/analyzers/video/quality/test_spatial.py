import cv2
import numpy as np
import pytest

from framescope.analyzers.video.quality.spatial import measure
from framescope.core import TimeSpan
from framescope.pipeline import Image


def metrics(gray):
    return measure(
        Image(0, TimeSpan(start_us=0, end_us=1), np.repeat(gray[:, :, None], 3, axis=2))
    )


def test_focus():
    sharp = np.random.default_rng(6).integers(0, 255, (96, 144), dtype=np.uint8)
    original, _ = metrics(sharp)
    soft, _ = metrics(cv2.GaussianBlur(sharp, (15, 15), 3))
    smear, _ = metrics(cv2.blur(sharp, (13, 1)))
    assert original["tenengrad"] > soft["tenengrad"]
    assert smear["anisotropy"] > 0.6
    assert min(smear["axis_deg"], 180 - smear["axis_deg"]) < 5
    assert abs(soft["anisotropy"]) < 0.25
    assert original["noise_sigma"] > soft["noise_sigma"]


def test_exposure_regions():
    gray = np.full((60, 90), 110, dtype=np.uint8)
    gray[:20, :30] = 255
    data, grid = metrics(gray)
    assert data["clipped_fraction"] == pytest.approx(1 / 9)
    assert grid[0]["clipped_fraction"] == 1 and grid[1]["clipped_fraction"] == 0
