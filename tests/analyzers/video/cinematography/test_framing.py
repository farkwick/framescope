import pytest

from framescope.analyzers.video.cinematography.composition.framing import framing
from framescope.analyzers.video.cinematography.composition.layout import Subject
from framescope.analyzers.video.pose.analysis import Skeleton
from framescope.analyzers.video.pose.model import Joint
from framescope.analyzers.video.subject_motion.analysis import Step
from framescope.core import TimeSpan


def test_pose_and_motion():
    span = TimeSpan(start_us=0, end_us=40000)
    a = Subject((0.8, 0.5), (0.6, 0.1, 0.96, 0.95), 0.1, 0.5, "person")
    assert framing(a, None, None)["headroom"] is None
    joints = [Joint(80, 20, 0.9, "usable") for _ in range(17)]
    joints[0] = Joint(90, 21, 0.9, "usable")
    joints[1] = Joint(85, 20, 0.9, "usable")
    joints[15] = Joint(80, 110, 0.9, "outside")
    joints[14] = Joint(75, 99, 0.9, "usable")
    pose = Skeleton(1, span, (100, 100), tuple(joints))
    step = Step(1, 1, span, (0, 0), (-100, 0), (100, 0), None, False, True, "moving")
    f = framing(a, step, pose)
    assert f["lead_room"] == pytest.approx(0.04)
    assert f["headroom"] == 0.1 and f["footroom"] is None
    assert f["look_side_candidate"] == "right"
    assert f["near_edge_joints"] == ["right_knee"] and f["outside_joints"] == ["left_ankle"]
