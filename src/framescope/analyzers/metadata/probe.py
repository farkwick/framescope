import json
import subprocess
from collections.abc import Iterator
from pathlib import Path

from framescope.core import Finding

from .models import MediaMetadata


class MediaProbe:
    name = "media.ffprobe"
    version = "2"

    def __init__(self, executable: str = "ffprobe"):
        self.executable = executable

    def analyze(self, source: Path) -> Iterator[Finding]:
        fields = (
            "format=format_name,format_long_name,start_time,duration,size,bit_rate:"
            "stream=index,codec_type,codec_name,codec_tag_string,profile,level,width,height,"
            "sample_aspect_ratio,display_aspect_ratio,pix_fmt,field_order,avg_frame_rate,"
            "r_frame_rate,nb_frames,time_base,start_pts,start_time,duration_ts,duration,"
            "bit_rate,sample_rate,channels,channel_layout,sample_fmt,bits_per_sample,"
            "bits_per_raw_sample,color_space,color_range,color_primaries,color_transfer,"
            "chroma_location:stream_tags=language,rotate:stream_disposition=default,forced,"
            "attached_pic:stream_side_data=rotation"
        )
        try:
            result = subprocess.run(
                [
                    self.executable,
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file",
                    "-show_entries",
                    fields,
                    "-of",
                    "json",
                    str(source),
                ],
                capture_output=True,
                check=True,
                timeout=30,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("Install FFmpeg and add ffprobe to PATH") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"ffprobe could not read {source.name}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("ffprobe timed out after 30 seconds") from exc
        raw = json.loads(result.stdout)
        metadata = MediaMetadata.from_probe(raw)
        if not metadata.streams:
            raise RuntimeError(f"No media streams found in {source.name}")
        raw["normalized"] = metadata.model_dump(mode="json")
        yield Finding(topic="media.metadata", kind="observation", data=raw)
