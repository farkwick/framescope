import shutil
import wave

import numpy as np
import pytest

from framescope.analyzers.audio import AudioAnalysis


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
    else:
        assert data["integrated_lufs"] is None and data["true_peak_dbtp"] is None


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
