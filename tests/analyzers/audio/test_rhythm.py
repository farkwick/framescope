import numpy as np
import pytest

from framescope.analyzers.audio.rhythm import rhythm
from framescope.media.audio import Block


@pytest.mark.parametrize("period", [0.375, 0.4, 0.5, 0.625])
def test_pulse(period):
    signal = np.zeros(10 * 16000, np.float32)
    expected = np.arange(0.25, 9.9, period)
    for t in expected:
        i = round(t * 16000)
        signal[i : i + 32] = 0.8
    results = list(rhythm(Block(700000, 16000, 0, np.stack([signal, -signal]))))
    assert results[0].data["bpm_candidate"] == pytest.approx(60 / period, abs=0.5)
    times = [x.span.start_us for x in results if x.topic == "audio.beat" and x.span]
    assert np.allclose(times, 700000 + expected * 1e6, atol=11000)


def test_no_false_grid():
    a = np.zeros((1, 16000), np.float32)
    assert next(rhythm(Block(0, 16000, 0, a))).data["onsets"] == 0
    a[0, 4000:4100] = 1
    assert next(rhythm(Block(0, 16000, 0, a))).data["bpm_candidate"] is None


def test_quantized_fast_pulse():
    from framescope.analyzers.audio.rhythm import Attack, pulse

    tempo, beats = pulse([Attack(round(i * 37.5) * 10000, 1.0) for i in range(80)])
    assert tempo == pytest.approx(160, abs=0.2)
    assert len(beats) == 80
