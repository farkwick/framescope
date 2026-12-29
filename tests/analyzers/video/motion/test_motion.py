from functools import partial

import numpy as np
import pytest

from framescope.analyzers.video.motion import Motion
from framescope.pipeline import VideoAnalysis


def test_direction_and_timing(make_video):
    a = np.random.default_rng(42).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    path = make_video(
        [a, np.roll(a, 2, 1), np.roll(a, 4, 1), np.roll(a, 4, 1)], [0, 40, 120, 160]
    )
    results = list(VideoAnalysis(partial(Motion, per_frame=True)).analyze(path))
    samples = [f.data for f in results if f.topic == "video.motion.flow"]
    assert samples[0]["dx_px_s"] == pytest.approx(50, abs=4)
    assert samples[1]["dx_px_s"] == pytest.approx(25, abs=3)
    assert float(str(samples[1]["speed_change_px_s2"])) < 0
    assert [f.data["state"] for f in results if f.topic.endswith(".interval")] == [
        "moving",
        "still",
    ]
    hist = results[1].data["direction_fractions"]
    assert isinstance(hist, list) and isinstance(hist[0], float) and hist[0] > 0.6


def test_skip_cuts(make_video):
    _, summary, *events = VideoAnalysis(Motion).analyze(make_video([0, 255, 255]))
    assert summary.data["measured_us"] == 40000
    assert len(events) == 1 and events[0].data["state"] == "still"
    assert events[0].span and events[0].span.start_us == 40000
