from functools import partial

import pytest

from framescope.analyzers.video.appearance import Appearance
from framescope.pipeline import VideoAnalysis


def test_color(make_video):
    results = list(
        VideoAnalysis(partial(Appearance, per_frame=True)).analyze(
            make_video([(255, 0, 0), 128])
        )
    )
    _, summary, red, gray = results
    assert red.data["saturation"] == 1 and red.data["rgb_mean"] == [1, 0, 0]
    assert gray.data["saturation"] == gray.data["contrast"] == 0
    assert gray.data["hue_histogram"] == [0] * 12
    assert summary.data["hue_histogram"] == [0.5] + [0] * 11


def test_time_weighting(make_video):
    path = make_video([0, 255, 0], [0, 40, 120])
    timeline, summary = VideoAnalysis(Appearance).analyze(path)
    assert timeline.data["max_interval_us"] == 80000
    assert summary.data["brightness"] == pytest.approx(0.5)
    assert summary.data["luma_histogram"] == [0.5] + [0] * 14 + [0.5]
