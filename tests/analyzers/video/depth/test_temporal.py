import numpy as np
import pytest

from framescope.analyzers.video.depth.temporal import stabilize
from framescope.core import TimeSpan
from framescope.pipeline import Image


def frame(i, tone=60, step=40000):
    return Image(
        i,
        TimeSpan(start_us=i * step, end_us=(i + 1) * step),
        np.full((40, 60, 3), tone, np.uint8),
    )


def test_stable_areas_only():
    history = np.full((40, 60), 0.4, np.float32)
    relative = history + 0.04
    relative[:, 30:] = 0.8
    out, fraction = stabilize(frame(0), frame(1), history, relative)
    assert 0 < fraction < 0.5
    assert 0.4 < out[10, 10] < 0.44
    np.testing.assert_array_equal(out[:, 29:], relative[:, 29:])
    assert relative[10, 10] == pytest.approx(0.44)
    assert out.dtype == np.float32


def test_discontinuity_and_appearance_change():
    history = np.full((40, 60), 0.4, np.float32)
    relative = history + 0.02
    for current in [frame(2), frame(1, 240), frame(1, step=150000), frame(1, 90)]:
        out, fraction = stabilize(frame(0), current, history, relative)
        np.testing.assert_array_equal(out, relative)
        assert fraction == 0
