import numpy as np
import pytest

from framescope.analyzers.audio.signal import features, spectrum
from framescope.media.audio import Block


@pytest.mark.parametrize("hz,band", [(100, 0), (1000, 1), (5000, 2)])
def test_bands(hz, band):
    wave = np.sin(2 * np.pi * hz * np.arange(16000) / 16000)
    b = Block(500000, 16000, 0, np.stack([wave, -wave]))
    result = spectrum(list(features(b)))
    assert result.span == b.span
    assert result.data["power_centroid_hz"] == pytest.approx(hz, abs=1)
    bands = result.data["energy_fractions"]
    assert isinstance(bands, list) and float(str(bands[band])) > 0.99


def test_no_energy():
    assert (
        spectrum(list(features(Block(0, 8000, 0, np.zeros((1, 12)))))).data["energy_fractions"]
        is None
    )
