import numpy as np

from framescope.analyzers.video.quality.temporal import Continuity
from framescope.core import TimeSpan
from framescope.pipeline import Image, VideoAnalysis


def test_freeze_and_flash(make_video):
    events = list(VideoAnalysis(Continuity).analyze(make_video([90] * 14 + [180])))[1:]
    assert len(events) == 1 and events[0].data["type"] == "freeze"
    assert events[0].span and events[0].span.end_us == 560000
    events = list(VideoAnalysis(Continuity).analyze(make_video([90, 115] * 3)))[1:]
    assert len(events) == 1 and events[0].data["type"] == "flicker"


def test_interval(make_video):
    path = make_video([10, 20, 30, 40, 50, 60], [0, 40, 80, 120, 160, 320])
    _, risk = VideoAnalysis(Continuity).analyze(path)
    assert risk.data["type"] == "cadence_gap" and risk.span and risk.span.start_us == 160000


def test_stability(make_video):
    a = np.random.default_rng(11).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    for offsets, expected in [([0, 1, 2, 3, 4], []), ([0, 2, 0, 2, 0], ["shake"])]:
        path = make_video([np.roll(a, x, 1) for x in offsets])
        events = list(VideoAnalysis(Continuity).analyze(path))[1:]
        assert [e.data["type"] for e in events] == expected


def test_duplicate_requires_native_agreement():
    check = Continuity()
    rgb = np.zeros((16, 16, 3), np.uint8)
    native = np.zeros((64, 64, 3), np.uint8)
    changed = native.copy()
    changed[0, 0, 0] = 1
    for i, pixels in enumerate([native, changed, changed, None]):
        check.push(Image(i, TimeSpan(start_us=i * 40000, end_us=(i + 1) * 40000), rgb, pixels))
        assert check.duplicate == (i == 2)
