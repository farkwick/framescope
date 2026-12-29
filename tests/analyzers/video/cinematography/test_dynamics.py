from framescope.analyzers.video.cinematography.composition.dynamics import Point, intervals
from framescope.core import TimeSpan


def test_split_and_duration():
    def point(i):
        return Point(
            i,
            TimeSpan(start_us=i * 100000, end_us=(i + 1) * 100000),
            (0.1, 0.1),
            {"left": i * 0.01},
            0.04,
            True,
            ("center",) if i == 0 else (),
            ("short_lead", "off_center"),
        )

    events = list(intervals(7, [point(i) for i in (0, 1, 2, 3, 4, 6)]))
    tracks = [x for x in events if x.topic.endswith("track")]
    assert len(tracks) == 2 and tracks[0].data["pattern_changes"] == 1
    assert tracks[0].data["entry_candidate"] and tracks[1].data["center_rms"] is None
    assert sum(x.data.get("reason") == "off_center" for x in events) == 1
    assert sum(x.data.get("reason") == "short_lead" for x in events) == 2
