import numpy as np
import pytest

from framescope.analyzers.video.pose import Pose
from framescope.analyzers.video.pose.analysis import angle
from framescope.analyzers.video.pose.model import Joint, infer
from framescope.core import TimeSpan
from framescope.pipeline import Image


class Fake:
    device = "cpu"
    inputs = ("input",)
    outputs = ("simcc_x", "simcc_y")

    def run(self, inputs):
        assert inputs["input"].shape == (1, 3, 256, 192)
        x = np.zeros((1, 17, 384), np.float32)
        y = np.zeros((1, 17, 512), np.float32)
        x[:, :, 192] = y[:, :, 256] = 0.8
        x[0, 1, 192] = 0.1
        x[0, 2, 0] = 1
        return {"simcc_x": x, "simcc_y": y}

    def close(self):
        pass


def test_multiperson_and_empty():
    pose = Pose(Fake())
    box = (0.0, 0.0, 0.5, 1.0)
    image = Image(0, TimeSpan(start_us=0, end_us=40), np.zeros((100, 100, 3), np.uint8))
    pose.push(image, {0: box, 2: (0.5, 0.0, 0.5, 1.0)})
    pose.push(image, {})
    a, b, summary = pose.finish([[8, 3, 5], []])
    assert a.data["track_id"] == 8 and b.data["track_id"] == 5 and b.data["instance"] == 3
    assert summary.data["persons"] == 2
    j = pose.tracks[8][0].joints
    assert (j[0].x, j[0].y) == (25.0, 50.0)
    assert j[1].status == "low_score" and j[2].status == "outside"


def test_angle_and_invalid():
    a = Joint(0, 1, 1, "usable")
    b = Joint(0, 0, 1, "usable")
    c = Joint(1, 0, 1, "usable")
    assert angle(a, b, c) == 90
    assert angle(a, b, b) is None
    assert angle(a, b, Joint(1, 0, 0.1, "low_score")) is None
    with pytest.raises(ValueError):
        infer(Fake(), np.zeros((16, 16, 3), np.uint8), (0, 0, 0, 0.2))
