import pytest

from framescope.analyzers.video.semantics.events import Observation, select
from framescope.analyzers.video.semantics.sampling import windows
from framescope.core import TimeSpan
from framescope.media import VideoReader


def span(i):
    return TimeSpan(start_us=i * 40000, end_us=(i + 1) * 40000)


def test_gap_and_recovery():
    frames = [Observation(span(i), 1, {1: (0.4, 0.5)}) for i in range(20)]
    for i in [3, 4, 12]:
        frames[i] = Observation(span(i), None, {})
    selected = select(frames)
    assert [selected[i * 40000] for i in (3, 5, 12, 13)] == [
        "track_gap",
        "detection_return",
    ] * 2
    assert len(selected) <= 4


def test_turn_and_straight():
    frames = [Observation(span(i), 1, {1: (0.4, 0.3 + 0.02 * abs(i - 8))}) for i in range(17)]
    assert select(frames)[320000] == "trajectory_turn"
    assert not select(frames[:8])


def test_motion_only_peaks(make_video):
    reader = VideoReader(make_video([0] * 30))
    shot = TimeSpan(start_us=0, end_us=1200000)
    for speeds in [(12.0, 24.0), (24.0, 12.0)]:
        _, samples = next(
            windows(reader, [shot], dict(zip([320000, 800000], speeds, strict=True)), 4000000)
        )
        assert [s.index for s in samples] == [0, 8, 20, 29]
        assert sum(s.reason == "secondary_peak" for s in samples) == 1


@pytest.mark.parametrize("limit", [2, 3, 4, 7])
def test_batch_limits_and_coverage(limit):
    from framescope.analyzers.video.semantics.analysis import batches
    from framescope.analyzers.video.semantics.sampling import Sample

    samples = [Sample(i, span(i), b"", "turn") for i in range(7)]
    groups = list(batches(samples, samples[2], limit))
    assert {s.index for _, group in groups for s in group} == set(range(7))
    for _, group in groups:
        assert len(group) <= limit
        assert [s.index for s in group] == sorted({s.index for s in group})


def test_no_events_across_shot_boundary():
    from framescope.analyzers.video.semantics.events import plan

    frames = [Observation(span(i), 1, {1: (0.3, 0.2)}) for i in range(8)]
    frames[4] = Observation(span(4), None, {})
    shots = [TimeSpan(start_us=0, end_us=160000), TimeSpan(start_us=160000, end_us=320000)]
    assert "track_gap" not in plan(frames, shots, 4000000).values()
