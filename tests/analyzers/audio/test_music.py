import numpy as np

from framescope.analyzers.audio.music import sections
from framescope.analyzers.audio.signal import features
from framescope.media.audio import Block


def test_structure():
    tone = np.sin(np.arange(16000) * 2 * np.pi * 400 / 8000)
    seq = np.concatenate([tone * 0.02, tone * 0.5, tone * 0, tone * 0.25])
    events = list(sections(list(features(Block(200000, 8000, 0, seq[None, :])))))
    assert [e.span.start_us for e in events if e.span] == [200000, 2200000, 4200000, 6200000]
    assert events[1].data["relative_energy"] == 1
    assert events[2].data["peak_window_start_us"] is None


def test_continuous_across_split():
    f = list(features(Block(0, 8000, 0, np.ones((1, 8 * 8000)))))
    assert len(list(sections(f[:30] + f[30:]))) == 1
    assert not list(sections([]))
