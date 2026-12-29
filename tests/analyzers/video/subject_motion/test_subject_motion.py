import numpy as np
import pytest

from framescope.analyzers.video.subject_motion.analysis import (
    SubjectMotion,
    displacement,
    measure,
)
from framescope.core import TimeSpan
from framescope.pipeline import Image


def span(i):
    return TimeSpan(start_us=i * 40000, end_us=(i + 1) * 40000)


def test_transform_and_follow():
    assert displacement((60, 50), (100, 100), (0, 0, 90, 2, 1, 0)) == pytest.approx((-10, 20))
    a = (50.0, 50.0)
    follow = measure(1, 1, span(0), a, a, (100, 100), (-4, 0, 0, 1, 1, 0), None)
    assert follow.velocity == (100, 0) and follow.following
    reverse = measure(1, 2, span(1), a, (42, 50), (100, 100), (0, 0, 0, 1, 1, 0), follow)
    assert reverse.turn and reverse.acceleration == pytest.approx(2500)
    assert measure(1, 1, span(0), a, a, (100, 100), None, None).speed is None


def test_actual_pan_and_missing():
    motion = SubjectMotion()
    base = np.random.default_rng(12).integers(40, 150, (100, 160, 3), dtype=np.uint8)
    prev = None
    for i in range(6):
        im = Image(i, span(i), np.roll(base, -3 * i, axis=1))
        motion.push(prev, im, [np.zeros((100, 160), bool)])
        prev = im
    results = list(
        motion.finish([[1]] * 4 + [[], [1]], [[(0.5, 0.5)]] * 4 + [[], [(0.5, 0.5)]])
    )
    assert results[0].data == {"pairs": 3, "compensated": 3}
    assert results[-1].data["follow_candidate"]
    assert results[1].data["speed_px_s"] == pytest.approx(75, abs=3)
    assert results[1].data["direction"] == "right"
