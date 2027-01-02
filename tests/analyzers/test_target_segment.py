import cv2
import numpy as np
import pytest

from framescope.analyzers.video.targets.segment import segment


@pytest.mark.parametrize("width", [120, 1200])
def test_box_segment_preserves_hole_and_excludes_distractor(width):
    y, x = np.ogrid[:width, :width]
    radius = np.hypot(x - width / 2, y - width / 2)
    truth = (radius < width / 4) & (radius > width / 10)
    rgb = np.zeros((width, width, 3), dtype=np.uint8)
    rgb[truth | (x < width / 12)] = [242, 74, 8]
    mask = segment(rgb, (0.2, 0.2, 0.8, 0.8))
    assert mask.dtype == bool and mask.shape == truth.shape
    assert (mask & truth).sum() / (mask | truth).sum() > 0.97
    assert not mask[:, : width // 5].any()


def test_prior_can_shrink_and_expand_at_frame_edge():
    rgb = np.zeros((80, 90, 3), dtype=np.uint8)
    rgb[20:60, :30] = [14, 192, 24]
    prior = np.zeros((80, 90), dtype=bool)
    prior[22:62, :30] = True
    initial = prior.copy()
    mask = segment(rgb, (0, 0.1, 0.5, 0.9), prior)
    np.testing.assert_array_equal(mask, rgb[:, :, 1] != 0)
    np.testing.assert_array_equal(prior, initial)
    assert not segment(np.zeros_like(rgb), (0, 0.1, 0.5, 0.9), prior).any()


def test_bad_or_absent_seeds_do_not_invent_a_target():
    rgb = np.zeros((50, 50, 3), dtype=np.uint8)
    rgb[10:40, 10:40] = 210
    assert not segment(rgb, (0.5, 0.5, 0.4, 0.9)).any()
    assert not segment(rgb, (0, 0, 0.01, 0.01)).any()
    assert not segment(rgb, (0, 0, 1, 1), np.zeros((50, 50), dtype=bool)).any()
    assert segment(rgb, (0, 0, 1, 1))[25, 25]
    with pytest.raises(ValueError, match="dimensions"):
        segment(rgb, (0, 0, 1, 1), np.zeros((30, 30), dtype=bool))


def test_grabcut_failure_returns_empty(monkeypatch):
    def fail(*args):
        raise cv2.error("cannot fit")

    monkeypatch.setattr(cv2, "grabCut", fail)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    assert not segment(rgb, (0.1, 0.1, 0.9, 0.9)).any()
