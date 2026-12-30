import itertools

import numpy as np
import pytest

from framescope.analyzers.video.shots.external import AutoShots
from framescope.analyzers.video.shots.spatial import (
    FastHybridShots,
    TransitionForest,
    features,
    thumbnail,
)
from framescope.core import TimeSpan
from framescope.pipeline import Image


def frame(i):
    return Image(
        i,
        TimeSpan(start_us=i * 40000, end_us=(i + 1) * 40000),
        np.full((27, 48, 3), i % 48, np.uint8),
    )


class Forest(TransitionForest):
    def __init__(self):
        self.seen = []

    def predict(self, x):
        self.seen.append(x)
        scores = np.zeros((len(x), 9), np.float32)
        scores[:, 0] = 1
        return scores


@pytest.mark.parametrize("count", [1, 255, 256, 257, 488, 502])
def test_chunked_features_match_full_video(count):
    model = Forest()
    detector = FastHybridShots(model)
    frames = [frame(i) for i in range(count)]
    for image in frames:
        detector.push(image)
        assert len(detector.frames) < 256
    list(detector.finish())
    expected = features(np.stack([thumbnail(im.rgb) for im in frames]))
    np.testing.assert_allclose(np.concatenate(model.seen), expected, atol=1e-4)


def test_autoshot_threshold_and_coordinate():
    class Session:
        def run(self, names, feed):
            assert names == ["single", "many"]
            assert feed["input"].shape == (1, 100, 27, 48, 3)
            point = np.zeros((1, 100, 1))
            point[0, 28, 0] = 0.31
            return point, np.zeros_like(point)

    detector = AutoShots(Session())
    for i in range(7):
        detector.push(frame(i))
    cuts = [f.data for f in detector.finish() if f.topic == "video.transition"]
    assert len(cuts) == 1
    assert cuts[0]["detector"] == "autoshot"
    assert cuts[0]["boundary_us"] == 160000


def test_subtype_and_sustained_motion():
    class Slide(Forest):
        def predict(self, x):
            scores = super().predict(x)
            scores[7:14, 0] = 0
            scores[7:14, 2] = 1
            scores[25:62, 0] = 0
            scores[25:62, 2] = 1
            return scores

    det = FastHybridShots(Slide())
    for i in range(70):
        det.push(Image(i, frame(i).span, frame(0).rgb))
    cuts = [r for r in det.finish() if r.topic == "video.transition"]
    assert len(cuts) == 1 and cuts[0].data["subtype"] == "slide"
    assert cuts[0].data["boundary_us"] == 400000


def test_fusion_filters_weak_and_conflicting_candidates():
    from framescope.analyzers.video.shots.spatial import FusionShots

    class Session:
        def run(self, names, feed):
            assert names == ["single", "many"]
            x = np.zeros((1, 100, 1))
            y = np.zeros_like(x)
            x[0, 26, 0] = 0.84
            x[0, 30, 0] = 0.99
            x[0, 41, 0] = 0.96
            y[0, 46:50, 0] = 0.97
            y[0, 54:59, 0] = 0.99
            return x, y

    class Fixed(Forest):
        def __init__(self, label):
            super().__init__()
            self.label = label

        def predict(self, x):
            votes = super().predict(x)
            votes[8:13, 0] = 0
            votes[8:13, self.label] = 1
            return votes

    detector = FusionShots(Session(), Fixed(2), Fixed(4))
    assert not list(detector.finish())
    for i in range(40):
        detector.push(frame(i))
    rows = list(detector.finish())
    transitions = [r.data for r in rows if r.topic == "video.transition"]
    assert [r["boundary_us"] for r in transitions] == [400000, 680000, 1240000]
    assert transitions[0]["subtype"] == "iris"
    assert [r["source_detector"] for r in transitions] == [
        "fast-hybrid",
        "autoshot",
        "autoshot",
    ]
    assert all(r["detector"] == "fusion" for r in transitions)
    shots = [r.span for r in rows if r.topic == "video.shot" and r.span]
    assert shots[0].start_us == 0 and shots[-1].end_us == 1600000
    assert all(a.end_us == b.start_us for a, b in itertools.pairwise(shots))


def test_fusion_quiet_windows_and_resume():
    from framescope.analyzers.video.shots.spatial import FusionShots

    class Session:
        calls = 0

        def run(self, names, feed):
            self.calls += 1
            return np.zeros((1, 100, 1)), np.zeros((1, 100, 1))

    session = Session()
    primary = Forest()
    detector = FusionShots(session, primary, Forest())
    for i in range(255):
        im = frame(i)
        rgb = np.full_like(im.rgb, 20 if i < 120 else 220)
        rgb[0:2, 0:2] = i % 255
        detector.push(Image(i, im.span, rgb))
    rows = list(detector.finish())
    assert len(detector.scores) == 255 and sum(map(len, primary.seen)) == 255
    assert session.calls == 2 and detector.skipped_windows == 4
    assert [r.data["boundary_us"] for r in rows if r.topic == "video.transition"] == [4800000]


def test_fusion_checks_partial_window_for_gradual_change():
    from framescope.analyzers.video.shots.spatial import FusionShots

    class Session:
        def run(self, names, feed):
            return np.zeros((1, 100, 1)), np.zeros((1, 100, 1))

    detector = FusionShots(Session(), Forest(), Forest())
    for i in range(15):
        detector.push(frame(i))
    list(detector.finish())
    assert detector.skipped_windows == 0
