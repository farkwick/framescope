import numpy as np
import pytest

from framescope.analyzers.video.cinematography.composition.layout import arrangement, subject


def test_mask_margins_and_order():
    m = np.zeros((30, 60), bool)
    m[:10, :20] = True
    a = subject(m, (1 / 6, 1 / 6), 0.2, "person")
    b = subject(m[::-1, ::-1], (5 / 6, 5 / 6), 0.4, "person")
    assert a.describe()["grid_cell"] == 0 and b.describe()["grid_cell"] == 8
    assert a.room["right"] == pytest.approx(2 / 3)
    assert b.describe()["edge_contacts"] == ["right", "bottom"]
    assert arrangement([a, b])["order"] == [2, 1]
    assert arrangement([a, b])["center"] == pytest.approx([0.5, 0.5])
    assert arrangement([])["center"] is None
    with pytest.raises(ValueError):
        subject(~np.ones_like(m), (0.5, 0.5), 1, "person")
