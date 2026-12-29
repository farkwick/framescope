from fractions import Fraction
from typing import Any, Self

from framescope.core import Contract


def _integer(value: Any, minimum: int | None = None) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if minimum is None or number >= minimum else None


def _ratio(value: Any) -> Fraction | None:
    try:
        number = Fraction(str(value).replace(":", "/"))
    except (ValueError, ZeroDivisionError):
        return None
    return number if number > 0 else None


def _time_us(item: dict, key: str, ticks: str | None = None) -> int | None:
    base = _ratio(item.get("time_base"))
    count = _integer(item.get(ticks)) if ticks else None
    if base and count is not None:
        seconds = base * count
    else:
        try:
            seconds = Fraction(str(item.get(key)))
        except (ValueError, ZeroDivisionError):
            return None
    if key == "duration" and seconds < 0:
        return None
    return round(seconds * 1_000_000)


def _text(value: Any) -> str | None:
    return None if value in (None, "", "N/A", "unknown", "unspecified") else value


class VideoProperties(Contract):
    width: int | None
    height: int | None
    rotation_deg: int | None
    sample_aspect_ratio: str | None
    display_aspect_ratio: str | None
    pixel_format: str | None
    field_order: str | None
    average_fps: float | None
    frame_count: int | None
    color_range: str | None
    color_space: str | None
    color_transfer: str | None
    color_primaries: str | None

    @classmethod
    def from_probe(cls, stream: dict) -> Self:
        get = stream.get
        rotation = next(
            (s["rotation"] for s in get("side_data_list", []) if "rotation" in s),
            get("tags", {}).get("rotate"),
        )
        fps = _ratio(get("avg_frame_rate"))
        return cls(
            width=_integer(get("width"), 1),
            height=_integer(get("height"), 1),
            rotation_deg=_integer(rotation),
            sample_aspect_ratio=get("sample_aspect_ratio")
            if _ratio(get("sample_aspect_ratio"))
            else None,
            display_aspect_ratio=get("display_aspect_ratio")
            if _ratio(get("display_aspect_ratio"))
            else None,
            pixel_format=_text(get("pix_fmt")),
            field_order=_text(get("field_order")),
            average_fps=float(fps) if fps else None,
            frame_count=_integer(get("nb_frames"), 1),
            color_range=_text(get("color_range")),
            color_space=_text(get("color_space")),
            color_transfer=_text(get("color_transfer")),
            color_primaries=_text(get("color_primaries")),
        )


class AudioProperties(Contract):
    sample_rate_hz: int | None
    channels: int | None
    channel_layout: str | None
    sample_format: str | None
    bits_per_sample: int | None


class StreamMetadata(Contract):
    index: int
    type: str
    codec: str | None
    profile: str | None
    language: str | None
    is_default: bool
    is_attached_picture: bool
    bit_rate_bps: int | None
    bits_per_raw_sample: int | None
    start_us: int | None
    duration_us: int | None
    video: VideoProperties | None
    audio: AudioProperties | None

    @classmethod
    def from_probe(cls, stream: dict) -> Self:
        get = stream.get
        kind = get("codec_type", "unknown")
        flags = get("disposition", {})
        language = get("tags", {}).get("language")
        audio = None
        if kind == "audio":
            audio = AudioProperties(
                sample_rate_hz=_integer(get("sample_rate"), 1),
                channels=_integer(get("channels"), 1),
                channel_layout=_text(get("channel_layout")),
                sample_format=_text(get("sample_fmt")),
                bits_per_sample=_integer(get("bits_per_sample"), 1),
            )
        return cls(
            index=stream["index"],
            type=kind,
            codec=_text(get("codec_name")),
            profile=_text(get("profile")),
            language=None if language == "und" else _text(language),
            is_default=flags.get("default") == 1,
            is_attached_picture=flags.get("attached_pic") == 1,
            bit_rate_bps=_integer(get("bit_rate"), 1),
            bits_per_raw_sample=_integer(get("bits_per_raw_sample"), 1),
            start_us=_time_us(stream, "start_time", "start_pts"),
            duration_us=_time_us(stream, "duration", "duration_ts"),
            video=VideoProperties.from_probe(stream) if kind == "video" else None,
            audio=audio,
        )


class MediaMetadata(Contract):
    format_names: tuple[str, ...]
    size_bytes: int | None
    bit_rate_bps: int | None
    start_us: int | None
    duration_us: int | None
    streams: tuple[StreamMetadata, ...]

    @classmethod
    def from_probe(cls, raw: dict) -> Self:
        container = raw.get("format", {})
        names = _text(container.get("format_name"))
        return cls(
            format_names=tuple(names.split(",")) if names else (),
            size_bytes=_integer(container.get("size"), 0),
            bit_rate_bps=_integer(container.get("bit_rate"), 1),
            start_us=_time_us(container, "start_time"),
            duration_us=_time_us(container, "duration"),
            streams=tuple(StreamMetadata.from_probe(s) for s in raw.get("streams", [])),
        )
