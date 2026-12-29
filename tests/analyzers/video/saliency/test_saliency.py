from functools import partial

import cv2
import numpy as np
import pytest

from framescope.analyzers.video.motion import Motion
from framescope.analyzers.video.saliency import Maps, Saliency
from framescope.pipeline import VideoAnalysis


def test_empty_cut(make_video):
    _, s, a, b = VideoAnalysis(Saliency).analyze(make_video([0, 255]))
    assert s.data["located_frames"] == 0
    assert a.data["center"] is b.data["motion_peak"] is None


def test_static_and_competition(make_video):
    a = np.full((64, 96, 3), 70, dtype=np.uint8)
    cv2.circle(a, (22, 31), 8, (255, 90, 10), -1)
    b = a.copy()
    cv2.circle(b, (73, 31), 8, (255, 90, 10), -1)
    _, _, one, onset, two = VideoAnalysis(partial(Saliency, per_frame=True)).analyze(
        make_video([a, b, b])
    )
    assert one.data["center"] == pytest.approx([0.235, 0.5], abs=0.04)
    assert onset.data["motion_peak"] is not None
    assert two.data["competition_candidate"] is True


def test_shared_flow(make_video, monkeypatch):
    path = make_video(
        [
            np.roll(
                np.random.default_rng(1).integers(0, 255, (64, 96, 3), dtype=np.uint8), i, 1
            )
            for i in range(5)
        ]
    )
    original = cv2.calcOpticalFlowFarneback
    calls = 0

    def track(*args):
        nonlocal calls
        calls += 1
        return original(*args)

    monkeypatch.setattr(cv2, "calcOpticalFlowFarneback", track)
    maps: list[Maps] = []
    list(
        VideoAnalysis(
            Motion, partial(Saliency, on_maps=lambda image, m: maps.append(m))
        ).analyze(path)
    )
    assert calls == 4 and len(maps) == 5
    assert maps[1].compensation == "similarity"
    assert maps[1].motion is not None and maps[1].motion.mean() < 0.05


def test_moving_target(make_video):
    seq = []
    for x in range(20, 68, 3):
        a = np.full((64, 96, 3), 45, dtype=np.uint8)
        cv2.circle(a, (x, 34), 7, (240, 175, 0), -1)
        seq.append(a)
    _, summary, *frames = VideoAnalysis(partial(Saliency, per_frame=True)).analyze(
        make_video(seq)
    )
    assert summary.data["located_frames"] == len(seq)
    assert frames[-1].data["center"] == pytest.approx([65 / 96, 34 / 64], abs=0.07)
    assert frames[1].data["motion_peak"] != 0


def test_sampling(make_video):
    _, summary, *frames = VideoAnalysis(Saliency).analyze(make_video([100] * 30))
    assert len(frames) == 3 and summary.data["samples"] == 3


def test_texture_to_uniform(make_video):
    a = np.random.default_rng(2).integers(80, 175, (64, 96, 3), dtype=np.uint8)
    result = list(
        VideoAnalysis(partial(Saliency, per_frame=True)).analyze(make_video([a, 128]))
    )
    last = result[-1].data
    assert last["center"] is None and last["motion_peak"] is None
