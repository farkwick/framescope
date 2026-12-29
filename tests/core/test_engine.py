import shutil
import wave
from pathlib import Path

import pytest
from typer.testing import CliRunner

from framescope import Engine, Finding, Report, TimeSpan
from framescope.interfaces.cli import app


class Example:
    name = "example.motion"
    version = "1"

    def analyze(self, source: Path):
        yield Finding(
            topic="motion",
            kind="inference",
            confidence=0.7,
            data={"bytes": source.stat().st_size},
            span=TimeSpan(start_us=0, end_us=100),
        )


def test_custom_analyzers(tmp_path: Path):
    source = tmp_path / "example.bin"
    source.write_bytes(b"abc")
    other = Example()
    other.name = "other"
    report = Engine([Example(), other]).analyze(source)
    assert [a.analyzer for a in report.analyses] == ["example.motion", "other"]
    assert report.analyses[0].findings[0].data == {"bytes": 3}
    assert Report.model_validate_json(report.model_dump_json()) == report


def test_invalid_inputs():
    with pytest.raises(ValueError, match="Duplicate"):
        Engine([Example(), Example()])
    with pytest.raises(ValueError):
        TimeSpan(start_us=20, end_us=20)
    with pytest.raises(ValueError):
        Finding(topic="x", kind="inference", confidence=1.1, data={})


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe unavailable")
def test_cli(tmp_path: Path):
    source = tmp_path / "测试 audio.wav"
    with wave.open(str(source), "wb") as out:
        out.setparams((1, 2, 8000, 0, "NONE", "none"))
        out.writeframes(bytes(16000))
    result = CliRunner().invoke(app, ["analyze", str(source)])
    assert result.exit_code == 0, result.output
    report = Report.model_validate_json(result.stdout)
    assert report.source == source.name
    data = report.analyses[0].findings[0].data
    assert isinstance(data["streams"], list)
    stream = data["streams"][0]
    assert isinstance(stream, dict) and stream["sample_rate"] == "8000"
