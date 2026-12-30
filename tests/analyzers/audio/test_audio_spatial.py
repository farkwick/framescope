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


def test_surround_pairs_only_for_known_layout():
    x = np.sin(np.arange(48000) * 0.05)
    channels = np.stack([x, -x, x * 0.1, x * 0.2, x, x / 2, x * 0, x])
    names = ("FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR")
    rows = list(spatial(Block(-200, 48000, 0, channels, names)))
    assert all(e.topic == "audio.channel_pair" for e in rows)
    pairs = {e.data["pair"]: e.data for e in rows}
    assert set(pairs) == {"FL/FR", "BL/BR", "SL/SR"}
    assert pairs["FL/FR"]["negative_correlation"] and pairs["FL/FR"]["mono_cancellation_risk"]
    assert pairs["BL/BR"]["right_minus_left_db"] == -6.021
    assert pairs["SL/SR"]["weak_channel"] == "left"
    assert pairs["SL/SR"]["correlation"] is None
    assert not list(spatial(Block(0, 48000, 0, channels)))
