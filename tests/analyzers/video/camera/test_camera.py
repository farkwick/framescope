import itertools
from functools import partial

import cv2
import numpy as np
import pytest

from framescope.analyzers.video.camera import Camera
from framescope.pipeline import VideoAnalysis


@pytest.mark.parametrize(
    "angle,scale,dx,pattern",
    [(0, 1, 3, "right"), (3, 1, 0, "counterclockwise"), (0, 1.05, 0, "expand")],
)
def test_transform(make_video, angle, scale, dx, pattern):
    a = np.random.default_rng(8).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    matrix = cv2.getRotationMatrix2D((47.5, 31.5), angle, scale)
    matrix[0, 2] += dx
    b = cv2.warpAffine(a, matrix, (96, 64), borderMode=cv2.BORDER_REFLECT)
    result = list(VideoAnalysis(partial(Camera, per_frame=True)).analyze(make_video([a, b])))
    assert result[-1].data["pattern"] == pattern
    fit = result[-2].data
    assert fit["scale"] == pytest.approx(scale, abs=0.012)
    assert fit["rotation_deg"] == pytest.approx(-angle, abs=0.5)
    assert fit["dx_px"] == pytest.approx(dx, abs=0.3)


def test_unknown(make_video):
    _, measurement, summary = VideoAnalysis(Camera).analyze(make_video([10, 10, 255]))
    assert summary.data["pair_counts"] == {"unknown": 1, "discontinuity": 1}
    assert measurement.data["mean_velocity_change_px_s"] is None


def test_jitter(make_video):
    a = np.random.default_rng(11).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    for offsets, expected in [([0, 1, 2, 3, 4], False), ([0, 2, 0, 2, 0], True)]:
        path = make_video([np.roll(a, x, 1) for x in offsets])
        _, _, summary = VideoAnalysis(Camera).analyze(path)
        assert summary.data["shake_candidate"] is expected


def test_rates_follow_elapsed_time_and_skip_selected_cut():
    from framescope.core import TimeSpan
    from framescope.pipeline import Image

    camera = Camera(per_frame=True)
    camera.bind_shots(
        [TimeSpan(start_us=0, end_us=100000), TimeSpan(start_us=100000, end_us=200000)]
    )
    times = [0, 20000, 60000, 100000, 160000, 200000]
    for i, (a, b) in enumerate(itertools.pairwise(times)):
        image = Image(i, TimeSpan(start_us=a, end_us=b), np.zeros((24, 32, 3), np.uint8))
        if i:
            dt = (a - times[i - 1]) / 1e6
            image.pair_cache[("camera.similarity", i - 1)] = (10 * dt, 0, 0, 1, 1, 0)
        camera.push(image)
    measurement, summary, *rows = camera.finish()
    assert measurement.data["fit_fraction"] == 1
    assert measurement.data["comparisons"] == 1
    assert summary.data["pair_counts"] == {"right": 3, "discontinuity": 1}
    assert [
        r.data["vx_px_s"] for r in rows if r.topic == "video.camera.transform"
    ] == pytest.approx([10] * 3)


@pytest.mark.parametrize("lost,accepted", [(8, True), (11, False)])
def test_marginal_flow_requires_broad_round_trip_support(monkeypatch, lost, accepted):
    from framescope.analyzers.video.camera.geometry import estimate

    points = np.array([[[x, y]] for y in range(5, 96, 10) for x in (5, 35, 65, 95)], np.float32)
    monkeypatch.setattr(cv2, "goodFeaturesToTrack", lambda *a, **kw: points)
    forward = points.copy()
    forward[::2, 0, 0] += 3
    forward[1::2, 0, 0] -= 6
    reverse = points.copy()
    reverse[1 : lost * 2 : 2] += 5
    sequence = iter((forward, reverse))
    monkeypatch.setattr(
        cv2,
        "calcOpticalFlowPyrLK",
        lambda *a: (next(sequence), np.ones((40, 1), np.uint8), None),
    )
    gray = np.zeros((100, 100), np.uint8)
    result = estimate(gray, gray)
    if accepted:
        assert result and result[0] == pytest.approx(3)
    else:
        assert result is None
