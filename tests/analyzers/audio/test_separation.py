import wave

import numpy as np
import pytest

from framescope.analyzers.audio.separation import analyze_stems
from framescope.media.audio import Block


class Stub:
    model = "stub"

    def split(self, stereo44):
        x = stereo44
        return {"vocals": x * 0.25, "other": x * 0.75}


def test_stems(tmp_path):
    b = Block(1000000, 16000, 1, np.ones((1, 16000), np.float32) * 0.1)
    out = list(analyze_stems(b, Stub(), tmp_path))
    assert len(out) == 2 and out[0].span == b.span
    with wave.open(str(out[0].data["path"])) as f:
        assert f.getnframes() == 44100 and f.getnchannels() == 2
    with pytest.raises(FileExistsError):
        list(analyze_stems(b, Stub(), tmp_path))


def test_cinema_alignment_and_overlap():
    from framescope.infrastructure.models.cinema import SIZE, Tiger

    class Identity:
        def run(self, names, inputs):
            x = inputs["mix_spec"]
            assert x.shape == (1, 2, 1025, 1034)
            return [np.concatenate([x, x * 0, x * 0], axis=1)]

    model = Tiger.__new__(Tiger)
    model.session = Identity()
    mono = np.random.default_rng(33).normal(size=SIZE + 313).astype(np.float32)
    result = model.split(np.stack([mono, mono]))
    assert np.allclose(result["dialogue"][0], mono, atol=2e-6)
    assert not result["effects"].any()
