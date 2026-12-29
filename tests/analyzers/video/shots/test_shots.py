import itertools

import pytest

from framescope.analyzers.video.shots import Shots
from framescope.pipeline import VideoAnalysis


@pytest.mark.parametrize(
    "values,label",
    [
        ([10, 10, 10, 230, 230], "hard_cut"),
        ([0, 35, 70, 105, 140, 175], "fade_in"),
        ([175, 140, 105, 70, 35, 0], "fade_out"),
        ([(230 - i, 0, i) for i in range(0, 220, 30)], "gradual"),
        ([10, 10, 255, 10, 10], None),
        ([90] * 5, None),
        ([60], None),
    ],
)
def test_shots(make_video, values, label):
    result = list(VideoAnalysis(Shots).analyze(make_video(values)))
    transitions = [r for r in result if r.topic == "video.transition"]
    shots = [r.span for r in result if r.topic == "video.shot" and r.span]
    assert [t.data["type"] for t in transitions] == ([label] if label else [])
    assert shots[0].start_us == 0 and shots[-1].end_us == 40000 * len(values)
    assert all(a.end_us == b.start_us for a, b in itertools.pairwise(shots))
    if label == "hard_cut":
        assert shots[1].start_us == 120000
