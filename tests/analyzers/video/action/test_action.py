import pytest
from typer.testing import CliRunner

from framescope.analyzers.video.action import analyze
from framescope.analyzers.video.action.analysis import articulation
from framescope.analyzers.video.pose.analysis import Skeleton
from framescope.analyzers.video.pose.model import Joint
from framescope.analyzers.video.subject_motion.analysis import Step
from framescope.core import TimeSpan
from framescope.interfaces.cli import app


def span(i):
    return TimeSpan(start_us=40000 * i, end_us=40000 * (i + 1))


def run(speeds, turn=None):
    steps = [
        Step(
            1,
            i + 1,
            span(i),
            (0, 0),
            None,
            (speed, 0) if speed is not None else None,
            None,
            i == turn,
            False,
            "moving",
        )
        for i, speed in enumerate(speeds)
    ]
    return list(
        analyze(
            {1: steps},
            {},
            {s.frame: (60, 80) for s in steps},
            {(s.frame, 1): 0.4 for s in steps},
        )
    )


def test_phases_reversal_and_peak():
    events = run([0, 0, 0, 10, 50, 100, 10, 0, 0, 0], turn=4)
    phases = [e.data["phase"] for e in events if e.topic == "video.action.phase"]
    assert phases[0] == "preparation_candidate" and phases[-1] == "settling_candidate"
    assert "accelerating" in phases and "decelerating" in phases
    assert any(e.data.get("turn") and e.span == span(4) for e in events)
    assert any(e.data.get("impact_candidate") and e.span == span(5) for e in events)
    assert events[-1].data["intervals"] == 1


def test_periodic_and_pause():
    events = run([0, 0, 50, 0, 0, 0] * 4)
    assert any(e.data.get("period_us") == 240000 for e in events)
    assert any(e.data.get("phase") == "pause" for e in events)


def test_unknown_splits_and_stationary():
    events = run([50, 50, None, 50, 50])
    assert events[-1].data["intervals"] == 2
    assert events[-1].data["unknown_pairs"] == 1
    assert len(run([0] * 12)) == 1


def test_limb_motion_relative_to_torso():
    def skeleton(i, offset, limbs):
        joints = tuple(
            Joint(10 + offset + (4 if k in limbs else 0), 15, 0.9, "usable") for k in range(17)
        )
        return Skeleton(i, span(i), (60, 80), joints)

    a = skeleton(0, 0, [])
    assert articulation(a, skeleton(1, 6, [9])) == 0
    b = skeleton(1, 6, [9, 10])
    assert articulation(a, b) == pytest.approx(100)
    assert articulation(None, b) is None
    step = Step(1, 1, span(0), (0, 0), (0, 0), (0, 0), None, False, False, "still")
    events = list(analyze({1: [step]}, {1: {0: a, 1: b}}, {1: (60, 80)}, {}))
    assert events[-1].data["moments"] == 1


def test_requires_consecutive_frames(make_video):
    result = CliRunner().invoke(
        app, ["analyze", str(make_video([0])), "--action", "--objects-ms", "100"]
    )
    assert result.exit_code == 1 and "requires --objects-ms 0" in result.output
