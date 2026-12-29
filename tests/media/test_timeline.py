from fractions import Fraction

import av
import pytest

from framescope.media import VideoReader
from framescope.media.timeline import audio_sample_at, timeline, to_us


def test_vfr(make_video):
    reader = VideoReader(make_video([20, 40, 80, 100], [500, 540, 620, 650]))
    frames = list(timeline(reader.frames()))
    assert [f.span.start_us for f in frames] == [500000, 540000, 620000, 650000]
    assert frames[1].span.end_us == 620000
    assert frames[1].dts_us == 540000
    assert reader.at_us(619999).pts == 540
    assert reader.at_us(620000).pts == 620
    with pytest.raises(IndexError):
        reader.at_us(499999)
    with pytest.raises(IndexError):
        reader.at_us(800000)


def test_mapping():
    assert to_us(30000, Fraction(1001, 30000)) == 1001000000
    assert to_us(-3, Fraction(1, 90000)) == -33
    assert audio_sample_at(620000, 500000, 48000) == 5760
    assert audio_sample_at(0, 10000, 48000) == -480


def test_bad_pts():
    frame = av.VideoFrame()
    with pytest.raises(ValueError, match="Missing"):
        list(timeline([frame]))
    frame.pts = 0
    frame.time_base = Fraction(1, 25)
    with pytest.raises(ValueError, match="Non-increasing"):
        list(timeline([frame, frame]))
    second = av.VideoFrame()
    second.pts = 1
    second.time_base = Fraction(1, 25)
    last = list(timeline([frame, second]))[-1]
    assert last.estimated_end and last.span.end_us == 80000


def test_reordered_mp4(tmp_path):
    import shutil
    import subprocess

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg tools unavailable")
    from framescope.analyzers.metadata import MediaMetadata, MediaProbe
    from framescope.analyzers.video.shots import Shots
    from framescope.pipeline import VideoAnalysis

    path = tmp_path / "b_frames.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=30000/1001",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=sample_rate=48000",
            "-t",
            "2",
            "-map",
            "1:a",
            "-map",
            "0:v",
            "-c:v",
            "mpeg4",
            "-bf",
            "2",
            "-g",
            "12",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )
    metadata = MediaMetadata.model_validate(next(MediaProbe().analyze(path)).data["normalized"])
    audio, video = metadata.streams
    assert audio.audio and audio.start_us is not None and video.index == 1
    reader = VideoReader(path, stream_index=1)
    frames = list(timeline(reader.frames()))
    assert len(frames) == 60 and any(f.frame.pict_type == 3 for f in frames)
    target = frames[45]
    assert reader.at_us(target.span.start_us).pts == target.frame.pts
    assert (
        audio_sample_at(target.span.start_us, audio.start_us, audio.audio.sample_rate_hz or 0)
        == 72072
    )
    report = list(VideoAnalysis(Shots).analyze(path))
    assert report[0].span and report[0].span.end_us == 2_002_000
