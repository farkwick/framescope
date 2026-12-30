from math import exp

import pytest

from framescope.analyzers.video.cinematography.composition.layout import Subject
from framescope.analyzers.video.cinematography.movement import movements
from framescope.analyzers.video.cinematography.scale import Frame
from framescope.analyzers.video.subject_motion import SubjectMotion
from framescope.core import TimeSpan


def analyze(
    *,
    dx=0.0,
    speed=0.0,
    scale=0.0,
    growth=0.0,
    clip=False,
    split=None,
    missing=None,
    cut=None,
    shake=False,
    off_axis=False,
    fps=25,
):
    frames = []
    motion = SubjectMotion()
    for i in range(round(0.48 * fps) + 1):
        t = i / fps
        span = TimeSpan(start_us=round(t * 1e6), end_us=round((i + 1) / fps * 1e6))
        center = 0.5 + speed * t + (0.2 * exp(scale * t) if off_axis else 0)
        item = Subject(
            (center, 0.5),
            (0 if clip else 0.2, 0.2, 0.8, 0.8),
            0.05 * exp(2 * growth * t),
            1,
            "car",
        )
        frames.append(
            Frame(
                i,
                span,
                1 + int(cut is not None and i >= cut),
                1 + int(split is not None and i >= split),
                item,
            )
        )
        vx = dx + ((-1) ** i * 0.15 if shake else 0)
        fit = (
            (vx * 1000 / fps, 0.0, 0.0, exp(scale / fps), 0.9, 0.0)
            if i and i != missing
            else None
        )
        motion.pairs.append((i, span, (1000, 500), fit))
    return [
        r for r in movements(frames, motion) if r.topic.endswith((".subject", ".stability"))
    ]


@pytest.mark.parametrize("fps", [24, 30, 60])
def test_motion_relationships(fps):
    stable, following = analyze(dx=-0.2, fps=fps)
    assert stable.data["stability"] == "smooth"
    assert following.data["relation"] == "follow_candidate"
    assert analyze(fps=fps)[1].data["relation"] == "screen_locked"
    assert analyze(speed=0.15, fps=fps)[1].data["relation"] == "independent_candidate"
    assert analyze(dx=-0.2, speed=-0.2, fps=fps)[1].data["relation"] == "mixed"
    assert analyze(dx=-0.2, shake=True, fps=fps)[0].data["stability"] == "shake_candidate"


@pytest.mark.parametrize("scale", [0.5, -0.5])
def test_relative_scale_and_background_compensation(scale):
    shared = analyze(scale=scale, growth=scale, off_axis=True)[1].data
    assert shared["scale_relation"] == "shared_scale"
    assert shared["compensated_drift"] == pytest.approx(0, abs=1e-6)
    assert shared["relation"] != "independent_candidate"
    assert analyze(scale=scale)[1].data["scale_relation"] == "differential_scale"
    clipped = analyze(scale=scale, clip=True)[1].data
    assert clipped["subject_log_scale"] is None and clipped["scale_relation"] is None
    assert analyze(growth=scale)[1].data["scale_relation"] is None


def test_subject_and_camera_intervals_have_separate_boundaries():
    stable, left, right = analyze(split=6)
    assert stable.data["pairs"] == 12
    assert [item.data["track_id"] for item in (left, right)] == [1, 2]
    for rows in (analyze(missing=6), analyze(cut=6)):
        assert len(rows) == 4
        assert [(r.data["frame"], r.data["end_frame"]) for r in rows] == [(0, 5), (6, 12)] * 2


def test_loose_framing_and_changing_direction():
    subject = analyze(dx=-0.3, speed=0.1)[1].data
    assert subject["relation"] == "partial_follow_candidate"
    assert subject["screen_locked"] is False
    assert analyze(shake=True)[1].data["relation"] == "screen_locked"


@pytest.mark.parametrize(
    "growth,expected", [(0.3, "shared_scale"), (0.0, "differential_scale")]
)
def test_scale_evidence_from_pixels_and_masks(growth, expected):
    import cv2
    import numpy as np

    from framescope.analyzers.video.cinematography.composition.layout import subject
    from framescope.pipeline import Image

    texture = cv2.GaussianBlur(
        np.random.default_rng(56).integers(0, 256, (240, 400, 3), dtype=np.uint8), (5, 5), 1
    )
    motion = SubjectMotion(include_empty=True)
    frames = []
    previous = None
    for i in range(13):
        matrix = cv2.getRotationMatrix2D((199.5, 119.5), 0, exp(0.3 * i / 25))
        pixels = cv2.warpAffine(texture, matrix, (400, 240))
        radius = round(50 * exp(growth * i / 25))
        mask = np.zeros((240, 400), dtype=bool)
        mask[120 - radius : 120 + radius, 200 - radius : 200 + radius] = True
        pixels[mask] = 180
        span = TimeSpan(start_us=i * 40000, end_us=(i + 1) * 40000)
        image = Image(i, span, pixels)
        motion.push(previous, image, [mask])
        frames.append(Frame(i, span, 1, 1, subject(mask, (0.5, 0.5), 1, "car")))
        previous = image
    (item,) = [
        e.data for e in movements(frames, motion) if e.topic == "video.camera_motion.subject"
    ]
    assert item["scale_relation"] == expected
    assert item["background_log_scale"] == pytest.approx(0.12, abs=0.01)
