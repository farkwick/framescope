from functools import partial
from itertools import permutations

import numpy as np
import pytest
from typer.testing import CliRunner

from framescope.analyzers.video.objects import Objects
from framescope.analyzers.video.tracking import Tracker
from framescope.analyzers.video.tracking.association import Observation, assign
from framescope.core import TimeSpan
from framescope.interfaces.cli import app
from framescope.pipeline import Image, VideoAnalysis


def obj(x, color=0, category=17, score=1.0):
    return Observation(category, (x - 0.08, 0.35, 0.16, 0.3), np.eye(2)[color], (x, 0.5), score)


def run(seq, *, brightness=None, times=None, gap=800000):
    tracker = Tracker(max_gap_us=gap)
    times = times or [100000 * i for i in range(len(seq) + 1)]
    for i, obs in enumerate(seq):
        image = Image(
            i,
            TimeSpan(start_us=times[i], end_us=times[i + 1]),
            np.full((64, 96, 3), brightness[i] if brightness else 80, np.uint8),
        )
        tracker.push(image, obs)
    return tracker.finish({17: "cat", 18: "dog"})


def test_global_assignment():
    assert assign(np.array([[0.1, 0.2], [0.15, 1]])) == {0: 1, 1: 0}
    rng = np.random.default_rng(14)
    for m, n in [(1, 3), (3, 1), (4, 4), (3, 4)]:
        costs = rng.random((m, n))
        matches = assign(costs)
        actual = sum(costs[i, j] for i, j in matches.items()) + 0.65 * (m - len(matches))
        expected = min(
            sum(costs[i, j] if j < n else 0.65 for i, j in enumerate(perm))
            for perm in permutations(range(n + m), m)
        )
        assert actual == pytest.approx(expected)


def test_crossing_and_reorder():
    seq = []
    for i in range(8):
        pair = [obj(0.15 + i * 0.1), obj(0.85 - i * 0.1)]
        seq.append(pair[::-1] if i % 2 else pair)
    ids, events = run(seq)
    assert ids == [[1, 2], [2, 1]] * 4
    assert events[0].data["tracks"] == 2


def test_appearance_and_category():
    ids, _ = run([[obj(0.5), obj(0.5, 1)], [obj(0.5, 1), obj(0.5)], [obj(0.5, category=18)]])
    assert ids == [[1, 2], [2, 1], [3]]


def test_missing_and_return():
    ids, reports = run(
        [
            [obj(0.2), obj(0.4, 1)],
            [obj(0.3), obj(0.4, 1)],
            [obj(0.4, 1)],
            [obj(0.5), obj(0.4, 1)],
        ]
    )
    assert ids == [[1, 2], [1, 2], [2], [1, 2]]
    gap = next(e for e in reports if e.topic == "video.tracking.gap")
    assert gap.span == TimeSpan(start_us=200000, end_us=300000)
    assert gap.data["occlusion_candidate"] and gap.data["recovered"]
    track = next(
        e for e in reports if e.topic == "video.tracking.track" and e.data["track_id"] == 1
    )
    points = track.data["trajectory"]
    assert isinstance(points, list) and len(points) == 3
    assert isinstance(points[-1], dict) and points[-1]["state"] == "recovered"


def test_timeout_and_cut():
    ids, reports = run([[obj(0.5)], [], [], [], [obj(0.5)]], gap=150000)
    assert ids[-1] == [2]
    assert any(e.data.get("end_reason") == "timeout" for e in reports)
    ids, reports = run([[obj(0.5)]] * 4, brightness=[0, 0, 255, 255])
    assert ids == [[1], [1], [2], [2]]
    assert any(e.data.get("end_reason") == "cut" for e in reports)


def test_vfr_and_skipped_detection():
    ids, reports = run(
        [[obj(0.25)], None, [obj(0.37)], [obj(0.4)]],
        times=[-50000, -10000, 70000, 100000, 150000],
    )
    assert ids == [[1], [1], [1]]
    assert reports[0].data["recoveries"] == 0
    points = reports[-1].data["trajectory"]
    assert isinstance(points, list) and isinstance(points[1], dict)
    assert points[1]["box_speed_norm_s"] == pytest.approx(1)
    assert run([[], []])[1][0].data["tracks"] == 0


class Detector:
    device = "cpu"
    inputs = ("input",)
    outputs = ("box", "scores", "mask")

    def __init__(self, change_at: int | None = None):
        self.change_at = change_at
        self.calls = 0

    def run(self, inputs):
        self.calls += 1
        scores = np.full((1, 100, 91), -10, np.float32)
        if self.calls == self.change_at:
            scores[0, 0, 18] = 0.5
        else:
            scores[0, 0, 17] = 3
        return {
            "box": np.full((1, 100, 4), 0.5),
            "scores": scores,
            "mask": np.ones((1, 100, 78, 78), np.float32),
        }

    def close(self):
        pass


def test_object_integration(make_video):
    fake = Detector()
    results = list(
        VideoAnalysis(partial(Objects, fake, track=True)).analyze(make_video([80] * 3))
    )
    assert fake.calls == 3
    assert [
        f.data["primary_track_id"] for f in results if f.topic == "video.objects.frame"
    ] == [1] * 3


def test_offline_cli(monkeypatch, tmp_path, make_video):
    path = make_video([30])
    monkeypatch.setenv("FRAMESCOPE_MODEL_DIR", str(tmp_path / "empty"))
    runner = CliRunner()
    missing = runner.invoke(app, ["analyze", str(path), "--track"])
    assert missing.exit_code == 1 and "not registered" in missing.output
    assert runner.invoke(app, ["analyze", str(path), "--track-gap-ms", "40"]).exit_code == 1


def test_isolated_weak_class_change_keeps_observation():
    middle = obj(0.51, category=18, score=0.62)
    ids, events = run([[obj(0.5)], [middle], [obj(0.52)]])
    assert ids == [[1], [1], [1]]
    assert events[0].data["class_bridges"] == 1
    assert events[-1].data["category_id"] == 17
    points = events[-1].data["trajectory"]
    assert isinstance(points, list) and isinstance(points[1], dict)
    assert points[1]["observed_category_id"] == 18


def test_no_bridge_on_ambiguous_or_unrelated_detections():
    weak = obj(0.5, category=18, score=0.6)
    cat = obj(0.5)
    for seq in [
        [[cat], [weak], [weak]],
        [[cat], [obj(0.5, category=18)], [cat]],
        [[cat], [weak], [cat, cat]],
        [[cat], [weak], [obj(0.5, color=1)]],
        [[cat], [weak], None, [cat]],
        [[cat], [weak, weak], [cat]],
        [[cat], [weak], [obj(0.85)]],
    ]:
        assert run(seq)[1][0].data["class_bridges"] == 0
    assert run([[cat], [weak], [cat]], brightness=[0, 0, 255])[0] == [[1], [2], [3]]
    assert run([[cat], [weak], [cat]], times=[0, 200000, 400000, 600000])[0] == [[1], [2], [1]]


def test_temporal_label_keeps_raw_score(make_video):
    events = VideoAnalysis(partial(Objects, Detector(change_at=2), track=True)).analyze(
        make_video([80] * 3)
    )
    frames = [e for e in events if e.topic == "video.objects.frame"]
    items = frames[1].data["instances"]
    assert isinstance(items, list) and isinstance(items[0], dict)
    item = items[0]
    assert item["label"] == "dog" and item["score"] == pytest.approx(0.622459)
    assert item["suggested_label"] == "cat" and item["class_source"] == "temporal"
    assert item["class_review"] is True


def test_selected_shots_control_tracking_and_color_in_any_order(make_video):
    from framescope.analyzers.video.color import Color
    from framescope.analyzers.video.shots.external import TransNetShots

    class Split:
        def run(self, names, feed):
            scores = np.zeros((1, 100, 1))
            scores[0, 26, 0] = 0.98
            return scores, np.zeros_like(scores)

    # Similar frames avoid triggering the built-in detector.
    path = make_video([80, 81, 82, 83], times=[0, 35, 90, 140])
    rows = list(
        VideoAnalysis(
            Color, partial(Objects, Detector(), track=True), partial(TransNetShots, Split())
        ).analyze(path)
    )
    spans = [r.span for r in rows if r.topic == "video.shot"]
    assert len(spans) == 2 and spans[1] and spans[1].start_us == 90000
    assert [r.span for r in rows if r.topic == "video.color"] == spans
    assert [r.data["primary_track_id"] for r in rows if r.topic == "video.objects.frame"] == [
        1,
        1,
        2,
        2,
    ]
    assert [r.data["shot"] for r in rows if r.topic == "video.tracking.track"] == [1, 2]


def test_unsampled_last_cut_stops_track_at_boundary():
    _, reports = run([[obj(0.5)], None, None, None], brightness=[0, 0, 255, 255])
    assert [r.data["end_reason"] for r in reports if r.topic == "video.tracking.track"] == [
        "cut"
    ]


def test_support_preserves_original_observations(make_video):
    class Weak(Detector):
        def run(self, inputs):
            result = super().run(inputs)
            if self.calls == 3:
                result["scores"][0, 0, 17] = -1
                result["box"][0, 0, 0] = 0.53
            return result

    path = make_video([80] * 5)
    detector = Weak()
    rows = list(VideoAnalysis(partial(Objects, detector, track_support=True)).analyze(path))
    baseline = list(VideoAnalysis(partial(Objects, Weak(), track=True)).analyze(path))
    assert detector.calls == 5
    assert [r for r in rows if r.topic != "video.tracking.support"] == baseline
    (item,) = [r.data for r in rows if r.topic == "video.tracking.support"]
    assert item["frame"] == 2 and item["track_id"] == 1
    assert item["anchor_frames"] == [1, 3]
    assert item["score"] == pytest.approx(0.26894, abs=1e-5)
    assert item["box"] == pytest.approx([0.28, 0.25, 0.5, 0.5])


def test_support_requires_unique_contiguous_same_shot_evidence():
    from framescope.analyzers.video.tracking.support import support_events

    cat = obj(0.5)
    weak = obj(0.5, score=0.3)

    def check(sequence, candidates, *, cut=False, step=40000):
        tracker = Tracker()
        for i, obs in enumerate(sequence):
            image = Image(
                i,
                TimeSpan(start_us=i * step, end_us=(i + 1) * step),
                np.full((64, 96, 3), 255 if cut and i >= 3 else 0, np.uint8),
            )
            tracker.push(image, obs)
        ids, _ = tracker.finish({17: "cat"})
        return [
            e.data["frame"]
            for e in support_events(tracker.samples, ids, candidates, {17: "cat"})
        ]

    seq = [[cat], [cat], [], [cat], [cat]]
    assert check(seq, {2: [weak, weak]}) == [2]
    assert check(seq, {2: [weak]}, cut=True) == []
    assert check(seq, {2: [weak]}, step=320000) == []
    assert check(seq, {2: [obj(0.5, color=1, score=0.3)]}) == []
    assert check(seq, {2: [obj(0.5, category=18, score=0.3)]}) == []
    assert check(seq, {2: [obj(0.45, score=0.3), obj(0.55, score=0.3)]}) == []
    assert check([[cat, cat], [cat, cat], [], [cat, cat], [cat, cat]], {2: [weak]}) == []
    assert check([[cat], [cat], [], None, [cat], [cat]], {2: [weak]}) == []
    long = [[cat], [cat], [], [], [], [], [], [cat], [cat]]
    assert check(long, {2: [weak], 4: [weak], 6: [weak]}) == [2, 6]
    assert check([[cat], [], [cat]], {1: [weak]}) == []
