import numpy as np

from framescope.analyzers.audio.spatial import spatial
from framescope.media.audio import Block


def test_stereo_states():
    x = np.linspace(-1, 1, 16000)
    for s, c, flag in [(1, 1, False), (-1, -1, True), (0, None, False)]:
        out = next(spatial(Block(10, 16000, 0, np.stack([x, x * s]))))
        assert out.data["correlation"] == c
        assert out.data["mono_cancellation_risk"] == flag
        assert out.data["weak_channel"] == ("right" if not s else None)
    assert not list(spatial(Block(0, 16000, 0, x[None, :])))
