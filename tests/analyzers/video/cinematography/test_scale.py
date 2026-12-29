from framescope.analyzers.video.cinematography.composition.layout import Subject
from framescope.analyzers.video.cinematography.scale import Frame, classify, scales
from framescope.analyzers.video.pose.analysis import Skeleton
from framescope.analyzers.video.pose.model import Joint
from framescope.core import TimeSpan


def item(w, label="car"):
    return Subject(
        (0.5, 0.5), (0.5 - w / 2, 0.5 - w / 2, 0.5 + w / 2, 0.5 + w / 2), w * w, 1, label
    )


def test_sizes_and_pose():
    assert [classify(item(w), None)[0] for w in (0.2, 0.4, 0.6, 0.8, 0.96)] == list(range(5))
    p = Skeleton(
        0,
        TimeSpan(start_us=0, end_us=100),
        (100, 100),
        tuple(Joint(50, 50, 1, "usable") for _ in range(17)),
    )
    assert classify(item(0.9, "person"), p) == (1, "full_body")


def test_temporal_guards():
    frames = [
        Frame(
            i,
            TimeSpan(start_us=i * 100, end_us=i * 100 + 100),
            1 if i < 6 else 2,
            t,
            item(w) if t else None,
        )
        for i, (t, w) in enumerate(
            [(1, 0.2), (1, 0.9), (1, 0.2), (1, 0.6), (None, 0), (1, 0.8), (1, 0.2), (2, 0.9)]
        )
    ]
    a = [f.data for f in scales(frames, {})]
    assert a[1]["raw_scale"] == "close" and a[1]["scale"] == "wide"
    assert a[3]["change"] == "tighter"
    assert a[4]["scale"] is None
    assert all(x["change"] is None for x in a[4:])
