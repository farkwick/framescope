from functools import partial

import numpy as np
import pytest

from framescope.analyzers.video.lighting import Lighting
from framescope.pipeline import VideoAnalysis


def test_regions(make_video):
    a = np.zeros((64, 96, 3), dtype=np.uint8)
    a[:, 32:64] = 128
    a[:, 64:] = 255
    _, summary, key = VideoAnalysis(Lighting).analyze(make_video([a]))
    for name in ["shadow", "midtone", "highlight", "near_black", "near_white"]:
        assert summary.data[name + "_fraction"] == pytest.approx(1 / 3)
    assert summary.data["spatial_contrast"] == pytest.approx(1)
    assert summary.data["p95_p05_range"] == 1
    assert key.data["candidate"] == "mixed"


@pytest.mark.parametrize(
    "values,key",
    [([10, 20, 30], "low"), ([205, 225, 245], "high"), ([0, 0, 255, 255], "mixed")],
)
def test_no_flicker(make_video, values, key):
    _, _summary, style = VideoAnalysis(Lighting).analyze(make_video(values))
    assert style.data["candidate"] == key


def test_flicker(make_video):
    result = list(
        VideoAnalysis(partial(Lighting, per_frame=True)).analyze(
            make_video([100, 125, 100, 125, 100, 100])
        )
    )
    risks = [f for f in result if f.topic == "video.lighting.flicker"]
    assert len(risks) == 1 and risks[0].span and risks[0].span.end_us == 200000
    assert len([f for f in result if f.topic.endswith(".frame")]) == 6
