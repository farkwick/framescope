import wave

import numpy as np
import pytest

from framescope.analyzers.audio.levels import Levels
from framescope.media.audio import AudioReader


def write(path, data, rate=16000):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(data.shape[1])
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(data.astype("<i2").tobytes())
    return path


def test_stereo_native(tmp_path):
    data = np.zeros((16000, 2))
    data[4000:12000, 0] = 16384
    data[4000:12000, 1] = -16384
    data[9000, 0] = 32767
    path = write(tmp_path / "stereo.wav", data)
    (b,) = AudioReader(path).blocks()
    assert b.samples.shape == (2, 16000)
    a = Levels(True)
    events = [*a.push(b), *a.finish()]
    assert events[-1].data["near_full_scale_samples"] == 1
    assert events[-1].data["rms_dbfs"] == pytest.approx(-9.03, abs=0.01)
    assert len([f for f in events if f.topic == "audio.energy"]) == 10
    assert all(f.topic != "audio.silence" for f in events)
    with pytest.raises(ValueError, match="No matching"):
        list(AudioReader(path, 2).blocks())


def test_silence_spans_buffer(tmp_path):
    data = np.ones((31 * 8000, 1)) * 1000
    data[29 * 8000 :] = 0
    blocks = list(AudioReader(write(tmp_path / "long.wav", data, 8000)).blocks())
    assert len(blocks) == 2 and blocks[1].start_us == 30_000_000
    assert len(blocks[1].mono16()) == 16000
    a = Levels(False)
    results = [x for b in blocks for x in a.push(b)] + list(a.finish())
    assert results[0].topic == "audio.silence"
    assert (
        results[0].span
        and results[0].span.start_us == 29_000_000
        and results[0].span.end_us == 31_000_000
    )


def test_empty_track(make_video):
    with pytest.raises(ValueError, match="No matching"):
        list(AudioReader(make_video([10])).blocks())


def test_per_channel_metrics_are_sample_weighted_with_source_pts():
    from framescope.media.audio import Block

    levels = Levels(False)
    first = np.array([[0, 0.5, -0.5], [0, 0, 0], [0, 0, 0]], np.float32)
    last = np.array([[0.5], [-1], [0]], np.float32)
    list(levels.push(Block(-2000, 1000, 0, first)))
    list(levels.push(Block(9000, 1000, 0, last)))
    channels = list(levels.finish())[-1].data["channels"]
    assert isinstance(channels, list)
    a, b, c = channels
    assert isinstance(a, dict) and isinstance(b, dict) and isinstance(c, dict)
    assert a["peak_us"] == -1000 and a["dc_offset"] == 0.125
    assert b["peak_us"] == 9000 and b["near_full_scale_samples"] == 1
    assert b["crest_factor_db"] == 6.021 and b["rms_dbfs"] == -6.021
    assert c["peak_us"] is c["peak_dbfs"] is c["crest_factor_db"] is None


def test_clip_runs_preserve_channel_polarity_and_gaps():
    from framescope.media.audio import Block

    levels = Levels(False)

    def feed(start, values):
        data = np.array([values, [0] * len(values)], np.float32)
        return list(levels.push(Block(start, 1000, 0, data)))

    feed(-2000, [0, 1, 1])
    feed(1000, [1, 1])
    feed(3000, [1, -1, -1, -1, 1, -1, 1, 1])
    feed(12000, [1, 1, 0])
    items = list(levels.finish())
    (longest,) = [e for e in items if e.topic == "audio.clipping.longest"]
    assert longest.span and (longest.span.start_us, longest.span.end_us) == (-1000, 4000)
    assert longest.data == {"channel": 0, "samples": 5, "runs": 2}
    channels = items[-1].data["channels"]
    assert isinstance(channels, list) and isinstance(channels[0], dict)
    assert channels[0]["clip_candidate_samples"] == 8
