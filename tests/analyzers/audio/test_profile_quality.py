import numpy as np
import pytest

from framescope.analyzers.audio.quality.profile import Transients, profile_quality
from framescope.analyzers.audio.separation import RATE, dialogue_balance
from framescope.analyzers.audio.signal import features
from framescope.core import TimeSpan
from framescope.media.audio import Block


def inspect(samples, rate=48000):
    b = Block(-100000, rate, 0, samples[None].astype(np.float32))
    return list(profile_quality(list(features(b))))


def test_noise_estimate_excludes_digital_silence_and_tones():
    rate = 48000
    t = np.arange(4 * rate) / rate
    x = np.random.default_rng(56).normal(0, 0.001, len(t))
    x[:rate] = 0
    x[rate * 2 :] += 0.1 * np.sqrt(2) * np.sin(2 * np.pi * 1000 * t[2 * rate :])
    (noise,) = inspect(x)
    assert noise.data["noise_floor_dbfs"] == pytest.approx(-60, abs=0.25)
    assert noise.data["estimated_snr_db"] == pytest.approx(40, abs=0.25)
    assert not inspect(np.zeros_like(x))
    (flat,) = inspect(np.sin(2 * np.pi * 1000 * t))
    assert flat.data["noise_floor_dbfs"] is None
    assert flat.data["estimated_snr_db"] is None


def test_high_tone_requires_persistent_narrow_peak():
    tone = 0.1 * np.sin(2 * np.pi * 6000 * np.arange(24000) / 48000)
    (found,) = inspect(tone)
    assert found.topic == "audio.high_tone"
    assert found.span == TimeSpan(start_us=-100000, end_us=400000)
    assert found.data["frequency_hz"] == 6000
    assert not inspect(tone[:19200])


@pytest.mark.parametrize("rate", [44100, 48000])
def test_isolated_peak_dropout_and_gap(rate):
    x = np.full((2, 2 * rate), 0.02, np.float32)
    x[0, rate - 1] = 0.8
    x[1, rate - rate // 50 : rate + rate // 50] = 0
    t = Transients()
    assert not list(t.push(Block(0, rate, 0, x[:, :rate])))
    peak, gap = list(t.push(Block(1000000, rate, 0, x[:, rate:])))
    assert peak.topic == "audio.impulse" and peak.data["channel"] == 0
    assert peak.span and peak.span.end_us == 1000000
    assert gap.topic == "audio.dropout" and gap.data["channel"] == 1
    assert gap.span == TimeSpan(start_us=980000, end_us=1020000)
    assert not list(t.push(Block(2000000, rate, 0, x[:, -rate // 2 :])))
    t = Transients()
    list(t.push(Block(0, rate, 0, x[:, :rate])))
    assert not list(t.push(Block(1100000, rate, 0, x[:, rate:])))


def test_balance_only_compares_active_dialogue_with_concurrent_bed():
    tone = 0.1 * np.sin(np.arange(RATE) * 2 * np.pi * 1000 / RATE)[None]
    voice = tone.copy()
    voice[:, RATE // 2 :] = 0
    bed = tone * 2
    bed[:, RATE // 2 :] *= 3
    block = Block(300000, RATE, 1, voice)
    stems = {"dialogue": voice, "music": bed, "effects": tone * 0}
    (result,) = dialogue_balance(block, stems, "fixture")
    assert result.data["active_windows"] == 5
    assert result.data["dialogue_minus_background_db"] == pytest.approx(-6.021)
    assert result.data["speech_band_margin_db"] == pytest.approx(-6.021)
    assert result.data["dialogue_minus_music_db"] == pytest.approx(-6.021)
    assert result.data["dialogue_minus_effects_db"] is None
    assert result.data["masking_candidate"]
    stems["music"] *= 0
    assert next(dialogue_balance(block, stems, "fixture")).data["masking_candidate"] is None
    stems["dialogue"] *= 0
    assert not list(dialogue_balance(block, stems, "fixture"))
