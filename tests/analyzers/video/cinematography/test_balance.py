import numpy as np
import pytest

from framescope.analyzers.video.cinematography.composition.balance import balance


def test_balance_empty_and_odd():
    a = np.zeros((51, 101), np.float32)
    assert balance(a, a > 0, None)["visual_center"] is None
    a[25, 50] = 1
    d = balance(a, a > 0, (0.5, 0.5))
    assert d["left"] == d["top"] == 0.5
    assert d["visual_center"] == pytest.approx([0.5, 0.5])
    a[25, 10] = 1
    d = balance(a, np.zeros_like(a, bool), (0.5, 0.5))
    assert d["outside_subject_share"] == 1
    ratio = d["peak_competition"]
    assert d["left"] == 0.75 and isinstance(ratio, float) and ratio > 0.5
