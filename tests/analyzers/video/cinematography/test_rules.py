import numpy as np

from framescope.analyzers.video.cinematography.composition import rules
from framescope.analyzers.video.cinematography.composition.layout import Subject


def test_rules(monkeypatch):
    gray = np.zeros((90, 120), np.uint8)
    assert rules.symmetry(gray)["left_right"] is None
    gray[:, 20:100] = 255
    assert rules.symmetry(gray)["left_right"] == 1
    a = Subject((1 / 3, 1 / 3), (0.25, 0.25, 0.4, 0.4), 0.02, 0.6, "car")
    b = Subject((0.75, 0.75), (0.7, 0.7, 0.8, 0.8), 0.01, 0.2, "car")
    monkeypatch.setattr(
        rules,
        "lines",
        lambda _: [
            (0.1, 0.1, 0.1, 0.9),
            (0.8, 0.1, 0.8, 0.9),
            (0.1, 0.1, 0.8, 0.1),
            (0.0, 0.0, 0.24, 0.24),
            (0.4, 0.27, 0.65, 0.02),
        ],
    )
    response = np.zeros_like(gray, dtype=np.float32)
    response[28:32, 38:42] = 1
    d = rules.rules(gray, response, response > 0, [a, b], 0)
    assert d["thirds_distance"] == 0
    candidates = d["candidates"]
    assert isinstance(candidates, list)
    assert set(candidates) == {
        "thirds_intersection",
        "symmetry",
        "negative_space",
        "diagonal",
        "leading_lines",
        "frame_within_frame",
    }
    assert "thirds_distance" not in rules.rules(gray, response, response > 0, [], None)
