from functools import partial

import numpy as np
import pytest

from framescope.analyzers.video.color import Color
from framescope.pipeline import VideoAnalysis


def test_shot_palette(make_video):
    red = (255, 0, 0)
    blue = (0, 0, 255)
    _, a, warm, b, cool = VideoAnalysis(Color).analyze(make_video([red, red, blue, blue]))
    assert a.data["palette"] == [{"hex": "#FF0000", "fraction": 1}]
    assert b.data["palette"] == [{"hex": "#0000FF", "fraction": 1}]
    assert warm.data["temperature"] == "warm" and cool.data["temperature"] == "cool"
    assert a.data["mean_adjacent_change"] == b.data["mean_adjacent_change"] == 0
    assert a.span and a.span.end_us == 80000


def test_complementary(make_video):
    a = np.full((64, 96, 3), (255, 0, 0), dtype=np.uint8)
    a[:, 48:] = (0, 255, 255)
    _, metrics, relationship = VideoAnalysis(Color).analyze(make_video([a]))
    assert metrics.data["hue_separation_deg"] == 180
    assert relationship.data["relationship"] == "complementary"


def test_neutral_and_change(make_video):
    a = np.full((64, 96, 3), 100, dtype=np.uint8)
    b = a.copy()
    b[:, :24] = (255, 0, 0)
    _, first, second, summary, _ = VideoAnalysis(partial(Color, per_frame=True)).analyze(
        make_video([a, b])
    )
    assert first.data["warm_balance"] == 0
    assert second.data["mean_adjacent_change"] == pytest.approx(0.25)
    assert summary.data["hue_separation_deg"] is None
