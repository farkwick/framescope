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
    d = [x.data for x in movements(frames, motion)]
    assert d[1]["whip_candidate"] and d[1]["follow_candidate"]
    assert d[3]["mode"] == "unknown" and d[4]["mode"] == "cut"
    assert d[5]["window_pairs"] == 1 and not d[5]["whip_candidate"]
