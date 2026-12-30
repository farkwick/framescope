import cv2
import numpy as np
import pytest

from framescope.analyzers.video.cinematography.movement import movements
from framescope.analyzers.video.cinematography.scale import Frame
from framescope.analyzers.video.subject_motion import SubjectMotion
from framescope.core import TimeSpan
from framescope.pipeline import Image


@pytest.mark.parametrize(
    "dx,dy,scale,mode,direction",
    [
        (0, 0, 1, "fixed", None),
        (-3, 0, 1, "horizontal", "right"),
        (0, 2, 1, "vertical", "up"),
        (0, 0, 1.015, "push_in", None),
        (0, 0, 0.985, "pull_out", None),
    ],
)
def test_real_flow(dx, dy, scale, mode, direction):
    rgb = cv2.GaussianBlur(
        np.random.default_rng(42).integers(0, 256, (180, 320, 3), np.uint8), (5, 5), 1
    )
    matrix = cv2.getRotationMatrix2D((159.5, 89.5), 0, scale)
    matrix[:, 2] += [dx, dy]
    motion = SubjectMotion(include_empty=True)
    frames = []
    prev = None
    for i, pixels in enumerate([rgb, cv2.warpAffine(rgb, matrix, (320, 180))]):
        span = TimeSpan(start_us=i * 40000, end_us=(i + 1) * 40000)
        image = Image(i, span, pixels)
        motion.push(prev, image, [])
        frames.append(Frame(i, span, 1, None, None))
        prev = image
    result = next(movements(frames, motion)).data
    assert (result["mode"], result["direction"]) == (mode, direction)


def test_follow_whip_unknown_cut():
    motion = SubjectMotion()
    frames = []
    for i in range(7):
        span = TimeSpan(start_us=i * 40000, end_us=(i + 1) * 40000)
        frames.append(Frame(i, span, 1 if i < 5 else 2, 1, None))
        motion.pairs.append(
            (i, span, (320, 180), (-12.0, 0.0, 0.0, 1.0, 1.0, 0.0) if i != 4 else None)
        )
    list(motion.finish([[1]] * 7, [[(0.5, 0.5)]] * 7))
    events = list(movements(frames, motion))
    segments = [e for e in events if e.topic == "video.camera_motion.segment"]
    assert [(s.data["frame"], s.data["end_frame"]) for s in segments] == [(0, 3), (5, 6)]
    d = [x.data for x in events if x.topic == "video.camera_motion.step"]
    assert d[1]["whip_candidate"] and d[1]["follow_candidate"]
    assert d[3]["mode"] == "unknown" and d[4]["mode"] == "cut"
    assert d[5]["window_pairs"] == 1 and not d[5]["whip_candidate"]


@pytest.mark.parametrize("angle,roll", [(1, "clockwise"), (-1, "counterclockwise")])
def test_roll_direction_from_pixels(angle, roll):
    rgb = cv2.GaussianBlur(
        np.random.default_rng(87).integers(0, 256, (180, 320, 3), np.uint8), (5, 5), 1
    )
    matrix = cv2.getRotationMatrix2D((159.5, 89.5), angle, 1)
    frames = []
    motion = SubjectMotion(include_empty=True)
    prev = None
    for i, pixels in enumerate([rgb, cv2.warpAffine(rgb, matrix, (320, 180))]):
        span = TimeSpan(start_us=i * 40000, end_us=(i + 1) * 40000)
        image = Image(i, span, pixels)
        motion.push(prev, image, [])
        frames.append(Frame(i, span, 1, None, None))
        prev = image
    step, segment = movements(frames, motion)
    assert step.data["mode"] == "roll" and step.data["direction"] is None
    assert step.data["roll_candidate"] == segment.data["roll_candidate"] == roll
    assert segment.data["mean_rotation_deg_s"] == pytest.approx(-angle * 25, abs=1)


def test_compound_motion_preserves_time_weighted_measurements():
    motion = SubjectMotion()
    frames = []
    for i, (start, end) in enumerate([(0, 20000), (20000, 100000), (100000, 160000)]):
        span = TimeSpan(start_us=start, end_us=end)
        frames.append(Frame(i, span, 1, None, None))
        fit = [None, (-2.0, 0.0, 0.2, 1.002, 0.9, 0.0), (-16.0, 0.0, 0.8, 1.008, 0.7, 0.0)][i]
        motion.pairs.append((i, span, (1000, 500), fit))
    a, b, s = movements(frames, motion)
    assert s.span == TimeSpan(start_us=0, end_us=100000)
    assert s.data["pairs"] == 2
    assert s.data["mean_background_x_widths_s"] == pytest.approx(-0.18)
    assert s.data["mean_inlier_fraction"] == pytest.approx(0.74)
    for finding in (a, b, s):
        assert finding.data["direction"] == "right"
        assert finding.data["scale_candidate"] == "push_in"
        assert finding.data["roll_candidate"] == "counterclockwise"
