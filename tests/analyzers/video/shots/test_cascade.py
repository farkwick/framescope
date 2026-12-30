import numpy as np
import pytest

from framescope.analyzers.video.shots import shot_factory
from framescope.analyzers.video.shots.cascade import CascadeShots, Cut, refine
from framescope.core import TimeSpan
from framescope.pipeline import Image


class Session:
    def __init__(self, review=False):
        self.calls = 0
        self.review = review

    def run(self, names, feed):
        assert names == (["single", "many"] if self.review else ["534", "535"])
        self.calls += 1
        single = np.zeros((1, 100, 1))
        many = np.zeros_like(single)
        if self.review or self.calls % 3 == 2:
            single[0, 35, 0] = 0.95 if self.review else 0.3
        return single, many


def frames(n):
    for i in range(n):
        yield Image(
            i,
            TimeSpan(start_us=i * i, end_us=(i + 1) ** 2),
            np.full((27, 48, 3), i % 256, np.uint8),
        )


def test_model_loading_is_lazy_and_cached(monkeypatch):
    trans, auto = Session(), Session(True)
    calls = []

    def load(**kwargs):
        calls.append(kwargs)
        return auto

    monkeypatch.setattr(
        "framescope.analyzers.video.shots.external.load_transnet", lambda **kw: trans
    )
    monkeypatch.setattr("framescope.analyzers.video.shots.external.load_autoshot", load)
    factory = shot_factory("cascade", dml=1)
    assert not calls
    for run in range(2):
        detector = factory()
        assert isinstance(detector, CascadeShots)
        for im in frames(115):
            detector.push(im)
        edits = [r for r in detector.finish() if r.topic == "video.transition"]
        assert len(edits) == 1
        assert edits[0].data["boundary_us"] == 61**2
        assert edits[0].data["detector"] == "cascade"
        assert edits[0].data["source_detector"] == "joint"
        assert detector.reviewed_windows == 1 and detector.skipped_windows == 2
        assert len(detector.review.scores) == 115
        assert len(detector.review.buffer) == 0
    assert calls == [{"dml": 1}] and auto.calls == 2


def test_quiet_video_and_partial_window_do_not_load_second_model():
    model = CascadeShots(Session(), lambda: pytest.fail("unexpected model load"))
    assert list(model.finish()) == []
    for im in frames(83):
        model.push(Image(im.index, im.span, np.zeros_like(im.rgb)))
    assert len(list(model.finish())) == 1
    assert model.skipped_windows == 2


def test_weak_shoulders_never_shift_cut_or_cross_next_edit():
    p: list[Cut] = [(8, 7, 9, 0.8), (13, 13, 13, 0.9)]
    scores = [(0.0, 0.25)] * 22
    cuts = refine(p, scores, [(0.0, 0.0)] * 22)
    assert cuts == [(8, 2, 12, 0.8), p[1]]


def test_unconfirmed_gradual_and_nearby_duplicates_rejected():
    auto = [(0.0, 0.0)] * 25
    auto[9:14] = [(0.0, 0.98)] * 5
    trans = [(0.0, 0.18)] * 25
    assert not refine([], trans, auto)
    trans[10] = (0.25, 0.18)
    assert len(refine([], trans, auto)) == 1
    assert refine([(12, 12, 12, 0.9)], trans, auto) == [(12, 12, 12, 0.9)]


def test_refinement_reports_primary_source():
    model = CascadeShots(None, lambda: None)
    model.times = list(range(12))
    model.end = 12
    model.scores = (
        [(0.0, 0.0)] * 4 + [(0.0, 0.3), (0.0, 0.8), (0.0, 0.9), (0.0, 0.3)] + [(0.0, 0.0)] * 4
    )
    model.review.scores = [(0.0, 0.0)] * 12
    _, edit, _ = list(model.finish())
    assert edit.data["span_refined"] is True and edit.data["source_detector"] == "transnetv2"
    assert edit.data["boundary_us"] == 6
    assert edit.span == TimeSpan(start_us=4, end_us=7)
