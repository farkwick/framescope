import shutil
import wave
from fractions import Fraction

import av
import numpy as np
import pytest

from framescope.analyzers.audio import AudioAnalysis


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="optional meter")
@pytest.mark.parametrize("seconds", [2, 3])
def test_lra_uses_decoded_samples_across_gap(tmp_path, seconds):
    path = tmp_path / "gap.mka"
    rate = 16000
    tone = (5000 * np.sin(2 * np.pi * np.arange(rate) / 16)).astype(np.int16)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("pcm_s16le", rate=rate)
        stream.codec_context.layout = "mono"
        for i in range(seconds):
            frame = av.AudioFrame.from_ndarray(tone[None, :], format="s16", layout="mono")
            frame.sample_rate = rate
            frame.time_base = Fraction(1, rate)
            frame.pts = (i + 5 if i else 0) * rate
            for packet in stream.encode(frame):
                out.mux(packet)
    rows = {f.topic: f for f in AudioAnalysis(meter=True).analyze(path)}
    meter = rows["audio.loudness"]
    assert meter.span and meter.span.end_us == (seconds + 5) * 1_000_000
    assert rows["audio.timeline"].data["samples_per_channel"] == seconds * rate
    assert meter.data["integrated_lufs"] is not None
    assert (meter.data["lra_lu"] is not None) == (seconds >= 3)


@pytest.mark.parametrize("video_dir", ["--depth-dir", "--masks-dir"])
@pytest.mark.parametrize("audio,video", [("out", "out"), ("out/a", "out"), ("out", "out/v")])
def test_reject_overlapping_outputs_before_loading_models(tmp_path, video_dir, audio, video):
    from typer.testing import CliRunner

    from framescope.interfaces.cli import app

    args = [
        "analyze",
        "input.mp4",
        "--film-stems",
        "missing.onnx",
        "--stems-dir",
        str(tmp_path / audio),
        video_dir,
        str(tmp_path / video),
    ]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1 and "separate output directories" in result.output
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="optional meter")
@pytest.mark.parametrize("amplitude", [0, 0.1])
def test_meter(tmp_path, amplitude):
    x = amplitude * np.sin(2 * np.pi * np.arange(48000 * 4) / 48)
    p = tmp_path / "ref.wav"
    with wave.open(str(p), "wb") as f:
        f.setparams((1, 2, 48000, 0, "NONE", "NONE"))
        f.writeframes((32767 * x).astype("<i2").tobytes())
    data = next(
        f.data for f in AudioAnalysis(meter=True).analyze(p) if f.topic == "audio.loudness"
    )
    if amplitude:
        assert data["integrated_lufs"] == pytest.approx(-23, abs=0.2)
        assert data["true_peak_dbtp"] == pytest.approx(-20, abs=0.2)
        assert data["max_momentary_lufs"] == pytest.approx(-23, abs=0.2)
        assert data["max_short_term_lufs"] == pytest.approx(-23, abs=0.2)
        assert data["peak_to_loudness_db"] == pytest.approx(3, abs=0.2)
        if float(str(data["lra_lu"])) > 0.3:
            assert data["lra_review"] == "outside_observed_short_term_range"
    else:
        assert data["integrated_lufs"] is None and data["true_peak_dbtp"] is None
        assert data["max_momentary_lufs"] is data["max_short_term_lufs"] is None
        assert data["peak_to_loudness_db"] is None


def test_profile_cli(tmp_path):
    import json

    from typer.testing import CliRunner

    from framescope.interfaces.cli import app

    p = tmp_path / "tone.wav"
    with wave.open(str(p), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        f.writeframes((5000 * np.sin(np.arange(32000) * 0.3)).astype("<i2").tobytes())
    result = CliRunner().invoke(app, ["analyze", str(p), "--audio-profile"])
    assert result.exit_code == 0
    topics = {f["topic"] for f in json.loads(result.output)["analyses"][-1]["findings"]}
    assert {"audio.spectrum", "audio.structure.section", "audio.rhythm"} <= topics
    for flags in [
        ["--speaker-model", "bad"],
        ["--stems-dir", "test"],
        ["--music-stems", "a", "--film-stems", "b"],
    ]:
        assert CliRunner().invoke(app, ["analyze", str(p), *flags]).exit_code == 1


def test_named_surround_pcm_decode(tmp_path):
    path = tmp_path / "channels.wav"
    rate = 48000
    tone = (10000 * np.sin(2 * np.pi * np.arange(rate) / 48)).astype(np.int16)
    samples = np.stack([tone, -tone, tone * 0, tone * 0, tone, tone // 2])
    with av.open(str(path), "w") as out:
        stream = out.add_stream("pcm_s16le", rate=rate)
        stream.codec_context.layout = "5.1"
        frame = av.AudioFrame.from_ndarray(samples, format="s16p", layout="5.1")
        frame.sample_rate = rate
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    rows = list(AudioAnalysis(profile=True).analyze(path))
    timeline = rows[-1].data
    assert timeline["layout_known"]
    assert timeline["channel_names"] == ["FL", "FR", "FC", "LFE", "BL", "BR"]
    pairs = {r.data["pair"]: r.data for r in rows if r.topic == "audio.channel_pair"}
    assert pairs["FL/FR"]["correlation"] == -1
    assert pairs["BL/BR"]["right_minus_left_db"] == pytest.approx(-6.021, abs=0.002)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="optional meter")
def test_inter_sample_peak_is_not_a_clipped_sample(tmp_path):
    p = tmp_path / "isp.wav"
    # A quarter-rate sine sampled halfway between its extrema.
    x = np.tile([26000, 26000, -26000, -26000], 48000)
    with wave.open(str(p), "wb") as f:
        f.setparams((1, 2, 48000, 0, "NONE", "NONE"))
        f.writeframes(x.astype("<i2").tobytes())
    data = {e.topic: e.data for e in AudioAnalysis(meter=True).analyze(p)}
    assert data["audio.levels"]["near_full_scale_samples"] == 0
    assert "audio.clipping.longest" not in data
    assert data["audio.loudness"]["above_full_scale"]
