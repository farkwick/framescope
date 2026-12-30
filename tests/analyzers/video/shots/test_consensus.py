import numpy as np
import pytest

from framescope.analyzers.video.shots import shot_factory
from framescope.analyzers.video.shots.consensus import ConsensusShots, boundaries
from framescope.core import TimeSpan
from framescope.pipeline import Image


def test_weak_tails_are_bounded_and_do_not_move_boundary():
    scores = [(0.0, 0.12)] * 30
    scores[8:12] = [(0.0, 0.8)] * 4
    assert boundaries(scores, scores) == [(10, 3, 16, 0.8)]
    assert boundaries([(0.0, 0.12)] * 30, [(0.0, 0.12)] * 30) == []
    assert boundaries([], []) == []
    with pytest.raises(ValueError, match="Incomplete"):
        boundaries(scores, [])


def test_hard_cut_separates_adjacent_ramps():
    scores = [(0.0, 0.8)] * 4 + [(0.0, 0.1), (0.95, 0.99), (0.0, 0.1)] + [(0.0, 0.8)] * 4
    cuts = boundaries(scores, scores)
    assert [(a, b, c) for a, b, c, _ in cuts] == [(2, 0, 4), (6, 6, 6), (9, 7, 10)]


class Window:
    def __init__(self):
        self.calls = 0

    def run(self, names, feed):
        x = np.zeros((1, 100, 1))
        y = np.zeros_like(x)
        start = 25 - self.calls * 50
        y[0, max(0, start + 47) : max(0, start + 55), 0] = 0.8
        self.calls += 1
        return x, y


def test_consensus_vfr_cross_window_and_factory(monkeypatch):
    a, t = Window(), Window()
    monkeypatch.setattr(
        "framescope.analyzers.video.shots.external.load_autoshot", lambda **kw: a
    )
    monkeypatch.setattr(
        "framescope.analyzers.video.shots.external.load_transnet", lambda **kw: t
    )
    processor = shot_factory("consensus", dml=1)()
    assert isinstance(processor, ConsensusShots)
    assert not list(processor.finish())
    pts = [i * 30000 + i * i - 7200 for i in range(82)]
    for i in range(81):
        processor.push(
            Image(
                i,
                TimeSpan(start_us=pts[i], end_us=pts[i + 1]),
                np.full((27, 48, 3), i, np.uint8),
            )
        )
    start, edit, end = list(processor.finish())
    assert edit.span == TimeSpan(start_us=pts[47], end_us=pts[54])
    assert edit.data["boundary_us"] == pts[51]
    assert start.span == TimeSpan(start_us=pts[0], end_us=pts[51])
    assert end.span == TimeSpan(start_us=pts[51], end_us=pts[-1])
    assert a.calls == t.calls == 2


def test_only_autoshot_skips_quiet_windows():
    a, t = Window(), Window()
    detector = ConsensusShots(a, t)
    for i in range(51):
        detector.push(
            Image(i, TimeSpan(start_us=i, end_us=i + 1), np.zeros((27, 48, 3), np.uint8))
        )
    list(detector.finish())
    assert a.calls == 0 and t.calls == 2
    assert len(detector.scores) == len(detector.trans.scores) == 51
