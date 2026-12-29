import json
from fractions import Fraction

import av
import numpy as np
import pytest
from typer.testing import CliRunner

from framescope.analyzers.audio import AudioAnalysis
from framescope.infrastructure.models import ModelUnavailable, Runtime, Segment, Word
from framescope.interfaces.cli import app


def fixture(path):
    with av.open(str(path), "w") as out:
        streams = [out.add_stream("pcm_s16le", rate=16000) for _ in range(2)]
        for stream in streams:
            stream.codec_context.layout = "mono"
        for t in (8000, 24000):
            for j, s in enumerate(streams):
                frame = av.AudioFrame.from_ndarray(
                    np.full((1, 8000), 1000 * j, np.int16), format="s16", layout="mono"
                )
                frame.pts = t
                frame.sample_rate = 16000
                frame.time_base = Fraction(1, 16000)
                for packet in s.encode(frame):
                    out.mux(packet)
    return path


class Fake:
    model = "local"

    def transcribe(self, mono16, language):
        assert len(mono16) == 8000 and language == "zh"
        yield Segment(
            0.1, 0.6, "你好", "zh", (Word(0.1, 0.3, "你", 0.8), Word(0.3, 0.6, "好", 0.9))
        )


def test_stream_gaps_and_words(tmp_path):
    source = fixture(tmp_path / "two.mka")
    data = list(AudioAnalysis(stream_index=1, speech=Fake(), language="zh").analyze(source))
    assert data[-1].data["stream_index"] == 1
    assert data[-1].data["samples_per_channel"] == 16000

    def spans(topic):
        return [(x.span.start_us, x.span.end_us) for x in data if x.topic == topic and x.span]

    assert spans("audio.gap") == [(1000000, 1500000)]
    assert spans("audio.speech.segment") == [(600000, 1000000), (1600000, 2000000)]
    assert spans("audio.speech.word")[-1] == (1800000, 2000000)
    silent = list(AudioAnalysis(speech=Fake()).analyze(source))
    assert not any(f.topic.startswith("audio.speech") for f in silent)
    assert len([f for f in silent if f.topic == "audio.silence"]) == 2


def test_cli(tmp_path):
    args = ["analyze", str(fixture(tmp_path / "two.mka"))]
    cli = CliRunner()
    result = cli.invoke(app, [*args, "--audio", "--audio-stream", "1", "--details"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.output)["analyses"][1]
    assert data["analyzer"] == "audio.analysis"
    assert sum(1 for x in data["findings"] if x["topic"] == "audio.energy") == 10
    assert cli.invoke(app, [*args, "--rhythm"]).exit_code == 0
    assert cli.invoke(app, [*args, "--language", "zh"]).exit_code == 1
    assert cli.invoke(app, [*args, "--audio-stream", "1"]).exit_code == 1
    with pytest.raises(ModelUnavailable):
        Runtime().speech(tmp_path)
