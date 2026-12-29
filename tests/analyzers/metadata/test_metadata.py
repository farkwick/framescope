import shutil
import subprocess
from pathlib import Path

import pytest

from framescope import Engine
from framescope.analyzers.metadata import MediaMetadata, MediaProbe


def test_sparse_metadata():
    raw = {
        "format": {"duration": "N/A", "size": "56"},
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "avg_frame_rate": "0/0",
                "sample_aspect_ratio": "0:1",
                "color_space": "unknown",
                "disposition": {"attached_pic": 1},
            },
            {"index": 1, "codec_type": "subtitle", "tags": {"language": "eng"}},
            {"index": 2, "codec_type": "audio", "sample_rate": "N/A", "bits_per_sample": 0},
        ],
    }
    metadata = MediaMetadata.from_probe(raw)
    assert metadata.duration_us is None and metadata.size_bytes == 56
    image, sub, audio = metadata.streams
    assert image.is_attached_picture and image.video
    assert image.video.average_fps is image.video.sample_aspect_ratio is None
    assert image.video.color_space is image.video.frame_count is None
    assert sub.language == "eng" and sub.video is sub.audio is None
    assert audio.audio and audio.audio.bits_per_sample is audio.audio.sample_rate_hz is None


def test_timestamps_and_rotation():
    stream = MediaMetadata.from_probe(
        {
            "streams": [
                {
                    "index": 0,
                    "codec_type": "video",
                    "time_base": "1/90000",
                    "start_pts": -9000,
                    "duration_ts": 3003,
                    "duration": "0.033",
                    "tags": {"rotate": "180"},
                    "side_data_list": [{"rotation": -90}],
                }
            ]
        }
    ).streams[0]
    assert stream.start_us == -100000 and stream.duration_us == 33367
    assert stream.video and stream.video.rotation_deg == -90


def test_missing_tool(tmp_path: Path):
    with pytest.raises(RuntimeError, match="Install FFmpeg"):
        Engine([MediaProbe(str(tmp_path / "missing.exe"))]).analyze(__file__)


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe unavailable")
def test_invalid_media(tmp_path: Path):
    path = tmp_path / "invalid.mp4"
    path.write_bytes(b"invalid")
    with pytest.raises(RuntimeError, match="could not read"):
        Engine([MediaProbe()]).analyze(path)


@pytest.fixture
def ffmpeg():
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg tools unavailable")

    def generate(*args: str | Path):
        subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *args], check=True)

    return generate


def inspect_media(path: Path) -> MediaMetadata:
    finding = Engine([MediaProbe()]).analyze(path).analyses[0].findings[0]
    return MediaMetadata.model_validate(finding.data["normalized"])


def test_multitrack_video(tmp_path: Path, ffmpeg):
    source = tmp_path / "source.mp4"
    target = tmp_path / "旋转 video.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "color=size=160x90:rate=30000/1001",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=48000:cl=stereo",
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-map",
        "1:a",
        "-t",
        "0.4",
        "-c:v",
        "mpeg4",
        "-c:a",
        "aac",
        "-metadata:s:a:1",
        "language=eng",
        source,
    )
    options = subprocess.check_output(["ffmpeg", "-hide_banner", "-h", "full"])
    if b"-display_rotation" in options:
        ffmpeg("-display_rotation:v:0", "90", "-i", source, "-map", "0", "-c", "copy", target)
    else:
        ffmpeg("-i", source, "-map", "0", "-c", "copy", "-metadata:s:v:0", "rotate=90", target)
    metadata = inspect_media(target)
    assert "mp4" in metadata.format_names
    assert metadata.size_bytes == target.stat().st_size
    assert metadata.bit_rate_bps and metadata.duration_us
    video, first, second = metadata.streams
    assert video.video and video.video.average_fps == pytest.approx(30000 / 1001)
    assert (video.video.width, video.video.height) == (160, 90)
    assert video.video.rotation_deg == 90
    assert first.audio and first.audio.sample_rate_hz == 48000
    assert second.audio and second.audio.channels == 2 and second.language == "eng"


def test_image(tmp_path: Path, ffmpeg):
    path = tmp_path / "still.png"
    ffmpeg("-f", "lavfi", "-i", "color=size=64x48", "-frames:v", "1", path)
    stream = inspect_media(path).streams[0]
    assert stream.codec == "png" and stream.video
    assert (stream.video.width, stream.video.height) == (64, 48)


def test_color_and_time_fallback():
    raw = {
        "format": {"duration": "1.125", "start_time": "0.0"},
        "streams": [
            {
                "index": 0,
                "codec_type": "video",
                "duration": "1.125",
                "time_base": "0/0",
                "color_space": "bt2020nc",
                "color_primaries": "bt2020",
                "color_transfer": "smpte2084",
                "color_range": "tv",
                "bits_per_raw_sample": "10",
                "pix_fmt": "yuv420p10le",
            }
        ],
    }
    metadata = MediaMetadata.from_probe(raw)
    stream = metadata.streams[0]
    assert metadata.duration_us == stream.duration_us == 1125000
    assert metadata.start_us == 0 and stream.start_us is None
    assert stream.bits_per_raw_sample == 10
    video = stream.video
    assert video and video.color_transfer == "smpte2084"
    assert video.color_space == "bt2020nc" and video.color_primaries == "bt2020"
    assert video.color_range == "tv" and video.pixel_format == "yuv420p10le"
