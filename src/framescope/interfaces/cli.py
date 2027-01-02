import os
import sys
from contextlib import ExitStack
from functools import partial
from itertools import combinations
from pathlib import Path
from typing import Annotated, cast

import typer

from framescope.analyzers.metadata import MediaProbe
from framescope.core import Analyzer, Engine, Report
from framescope.infrastructure.models import Device, Runtime

from .models import app as models_app

app = typer.Typer(no_args_is_help=True)
app.add_typer(models_app, name="models")


def _validate_output_dirs(directories: dict[str, Path | None]) -> None:
    paths: dict[str, Path] = {}
    for option, path in directories.items():
        if path is None:
            continue
        if path.exists():
            raise ValueError(f"--{option} must be a new directory")
        paths[option] = path.resolve()
    for (left, a), (right, b) in combinations(paths.items(), 2):
        if a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError(f"Choose separate output directories for --{left} and --{right}")


@app.command()
def analyze(
    source: Path,
    studio: bool = typer.Option(
        False,
        "--studio",
        help="Build shot, continuity, editing and production notes. Includes --events.",
    ),
    events: bool = typer.Option(
        False,
        "--events",
        help="Fuse available video motion and audio events. Add --action for subject phases.",
    ),
    audio: bool = typer.Option(
        False, "--audio", help="Measure audio levels, silence and near-full-scale intervals."
    ),
    loudness: bool = typer.Option(
        False, "--loudness", help="Measure integrated LUFS, LRA and true peak with FFmpeg."
    ),
    speaker_model: Annotated[
        Path | None,
        typer.Option(
            "--speaker-model", help="Local speaker embedding ONNX, requires --speech-model."
        ),
    ] = None,
    film_stems: Annotated[
        Path | None,
        typer.Option(
            "--film-stems", help="Local TIGER DnR ONNX for dialogue, music and effects."
        ),
    ] = None,
    music_stems: Annotated[
        Path | None, typer.Option("--music-stems", help="Local HTDemucs safetensors.")
    ] = None,
    stems_dir: Annotated[
        Path | None,
        typer.Option("--stems-dir", help="Save separated WAV segments into a new directory."),
    ] = None,
    audio_model: Annotated[
        Path | None,
        typer.Option("--audio-model", help="Local CLAP directory for sound candidates."),
    ] = None,
    audio_profile: bool = typer.Option(
        False, "--audio-profile", help="Analyze spectral energy and music dynamics."
    ),
    rhythm: bool = typer.Option(
        False, "--rhythm", help="Estimate audio onsets, pulse and tempo."
    ),
    audio_stream: int | None = typer.Option(
        None, "--audio-stream", min=0, help="Absolute audio stream index."
    ),
    speech_model: Annotated[
        Path | None,
        typer.Option(
            "--speech-model",
            help="Local Faster Whisper model directory. Enables transcription.",
        ),
    ] = None,
    language: str | None = typer.Option(
        None, "--language", help="Speech language code, e.g. zh. Default: auto."
    ),
    video: bool = typer.Option(False, "--video", help="Decode and analyze the video stream."),
    shot_detector: str | None = typer.Option(
        None,
        "--shot-detector",
        help="builtin, adaptive, autoshot, transnetv2, hybrid, fast-hybrid, fusion, consensus or cascade. Non-default enables video.",
    ),
    shot_dml: int | None = typer.Option(
        None, "--shot-dml", min=0, help="DirectML adapter index for neural shots (default CPU)."
    ),
    max_width: int = typer.Option(
        640,
        "--max-width",
        min=32,
        help="Analysis image width ceiling. Native color samples retain source resolution.",
    ),
    scopes: bool = typer.Option(
        False, "--scopes", help="Sample native signal levels and RGB scopes. Enables video."
    ),
    details: bool = typer.Option(
        False, "--details", help="Include frame measurements or 100 ms audio energy."
    ),
    stream_index: int | None = typer.Option(None, "--stream-index", min=0),
    depth: bool = typer.Option(
        False, "--depth", help="Enable local relative depth and spatial analysis."
    ),
    depth_dir: Annotated[
        Path | None,
        typer.Option("--depth-dir", help="Save maps to a new directory. Enables depth."),
    ] = None,
    stabilize_depth: bool = typer.Option(
        False, "--stabilize-depth", help="Enable per-frame motion-compensated relative depth."
    ),
    depth_ms: Annotated[
        int | None,
        typer.Option(
            "--depth-ms",
            min=0,
            help="Sample interval in ms, 0 for every frame. Default 500, or 0 with stabilization.",
        ),
    ] = None,
    objects: bool = typer.Option(
        False, "--objects", help="Run object detection and instance segmentation."
    ),
    masks_dir: Annotated[
        Path | None,
        typer.Option(
            "--masks-dir", help="Export binary masks in a new directory. Enables objects."
        ),
    ] = None,
    objects_ms: Annotated[
        int | None,
        typer.Option(
            "--objects-ms",
            min=0,
            help="Sample interval in ms. Defaults to 0 with --track, otherwise 500.",
        ),
    ] = None,
    refine_masks: bool = typer.Option(
        False, "--refine-masks", help="Recheck sparse masks on enlarged crops. Enables objects."
    ),
    semantics: bool = typer.Option(
        False, "--semantics", help="Describe selected frames and shot windows via local Ollama."
    ),
    basic_semantics: bool = typer.Option(
        False,
        "--basic-semantics",
        help="Use only the original four semantic fields. Requires --semantics.",
    ),
    vision_model: str = typer.Option("qwen3-vl:4b", "--vision-model"),
    ollama_port: int = typer.Option(11434, "--ollama-port", min=1, max=65535),
    cinematography: bool = typer.Option(
        False,
        "--cinematography",
        help="Estimate subject scale and camera motion. Add --pose for human framing.",
    ),
    composition: bool = typer.Option(
        False,
        "--composition",
        help="Analyze composition per frame and track. Add --pose for person framing.",
    ),
    action: bool = typer.Option(
        False,
        "--action",
        help="Analyze within-shot action timing. Enables subject motion. Add --pose for limb motion.",
    ),
    pose: bool = typer.Option(
        False,
        "--pose",
        help="Estimate 17 body joints for each detected person. Enables tracking.",
    ),
    subject_motion: bool = typer.Option(
        False,
        "--subject-motion",
        help="Measure per-frame motion relative to the background. Enables tracking.",
    ),
    track: bool = typer.Option(
        False, "--track", help="Track instances within each shot. Enables objects."
    ),
    track_support: bool = typer.Option(
        False,
        "--track-support",
        help="Report low-score evidence inside short gaps. Enables tracking.",
    ),
    track_gap_ms: int = typer.Option(
        800,
        "--track-gap-ms",
        min=0,
        help="Maximum time between the last observation end and a new detection.",
    ),
    score: float = typer.Option(
        0.5, "--score", help="Object confidence threshold, strictly between 0 and 1."
    ),
    device: str = typer.Option("auto", "--device", help="Inference backend: auto, cpu, cuda."),
):
    """Inspect a local media file and print a JSON report."""
    try:
        if shot_detector is not None or shot_dml is not None:
            from framescope.analyzers.video.shots import validate_detector

            validate_detector(
                shot_detector or os.getenv("FRAMESCOPE_SHOT_DETECTOR", "builtin"), shot_dml
            )
        video = video or scopes or max_width != 640 or shot_detector not in (None, "builtin")
        _validate_output_dirs(
            {"stems-dir": stems_dir, "masks-dir": masks_dir, "depth-dir": depth_dir}
        )
        analyzers: list[Analyzer] = [MediaProbe()]
        metadata = None
        events = events or studio
        if events:
            metadata = Engine(analyzers).analyze(source)
            analyzers = []
            streams = metadata.analyses[0].findings[0].data["streams"]
            assert isinstance(streams, list)
            for stream in streams:
                if not isinstance(stream, dict):
                    continue
                flags = stream.get("disposition")
                if stream.get("codec_type") == "video" and not (
                    isinstance(flags, dict) and flags.get("attached_pic")
                ):
                    video = True
                if stream.get("codec_type") == "audio":
                    rhythm = True
            if not (video or rhythm):
                raise ValueError("No audio or video streams for events")
            action = action or cinematography or composition or subject_motion
        rhythm = rhythm or audio_profile
        if music_stems and film_stems:
            raise ValueError("Select one separation model per run")
        if stems_dir and not (music_stems or film_stems):
            raise ValueError("--stems-dir requires --music-stems or --film-stems")
        audio = (
            film_stems is not None
            or music_stems is not None
            or audio
            or audio_model is not None
            or loudness
            or rhythm
            or speech_model is not None
        )
        if speaker_model and not speech_model:
            raise ValueError("--speaker-model requires --speech-model")
        if language is not None and speech_model is None:
            raise ValueError("--language requires --speech-model")
        if audio_stream is not None and not audio:
            raise ValueError("--audio-stream requires audio analysis")
        if audio:
            from framescope.analyzers.audio import AudioAnalysis
            from framescope.infrastructure.models.acoustic import Clap
            from framescope.infrastructure.models.cinema import Tiger
            from framescope.infrastructure.models.speaker import SherpaSpeaker
            from framescope.infrastructure.models.stems import HTDemucs

            separator = None
            if music_stems:
                separator = HTDemucs(music_stems)
            elif film_stems:
                separator = Tiger(film_stems)
            speech = Runtime().speech(speech_model) if speech_model else None
            analyzers.append(
                AudioAnalysis(
                    stream_index=audio_stream,
                    details=details,
                    beats=rhythm,
                    profile=audio_profile,
                    meter=loudness,
                    separator=separator,
                    stems_dir=stems_dir,
                    matcher=Clap(audio_model) if audio_model else None,
                    speaker=SherpaSpeaker(speaker_model) if speaker_model else None,
                    speech=speech,
                    language=language,
                )
            )
        enrichment = None
        if basic_semantics and not semantics:
            raise ValueError("--basic-semantics requires --semantics")
        if semantics:
            from framescope.analyzers.video.semantics import Semantics

            enrichment = Semantics(
                Runtime().vision(vision_model, port=ollama_port),
                elements=not basic_semantics,
                studio=studio,
            )
            video = True
        elif vision_model != "qwen3-vl:4b" or ollama_port != 11434:
            raise ValueError("--vision-model and --ollama-port require --semantics")
        depth = depth or depth_dir is not None or stabilize_depth
        if depth_ms is None:
            depth_ms = 0 if stabilize_depth else 500
        if stabilize_depth and depth_ms:
            raise ValueError("--stabilize-depth requires --depth-ms 0")
        subject_motion = subject_motion or action or composition or cinematography
        track = track or track_support or subject_motion or pose
        if subject_motion and objects_ms:
            raise ValueError("--subject-motion requires --objects-ms 0")
        objects = objects or masks_dir is not None or track or refine_masks
        if not track and track_gap_ms != 800:
            raise ValueError("--track-gap-ms requires --track")
        if not depth and depth_ms != 500:
            raise ValueError("--depth-ms requires --depth")
        if not objects and (objects_ms is not None or score != 0.5):
            raise ValueError("--objects-ms and --score require --objects")
        if objects_ms is None:
            objects_ms = 0 if track else 500
        if track and objects_ms > track_gap_ms:
            raise ValueError("Use --objects-ms no larger than --track-gap-ms")
        if not 0 < score < 1:
            raise ValueError("--score must be between 0 and 1, exclusive")
        if not (depth or objects) and device != "auto":
            raise ValueError("--device requires --objects or --depth")
        with ExitStack() as stack:
            if video or depth or objects:
                from framescope.analyzers.video.appearance import Appearance
                from framescope.analyzers.video.camera import Camera
                from framescope.analyzers.video.color import Color
                from framescope.analyzers.video.lighting import Lighting
                from framescope.analyzers.video.motion import Motion
                from framescope.analyzers.video.quality import Quality
                from framescope.analyzers.video.saliency import Saliency
                from framescope.analyzers.video.shots import shot_factory
                from framescope.pipeline import VideoAnalysis

                detector = (
                    shot_detector
                    if shot_detector is not None
                    else os.getenv("FRAMESCOPE_SHOT_DETECTOR", "builtin")
                )
                if (
                    shot_detector is None
                    and shot_dml is None
                    and "FRAMESCOPE_SHOT_DML" in os.environ
                ):
                    shot_dml = int(os.environ["FRAMESCOPE_SHOT_DML"])
                create_shots = shot_factory(detector, dml=shot_dml)
                processors = []
                if scopes:
                    from framescope.analyzers.video.color.scopes import Scopes

                    processors.append(Scopes)
                if objects:
                    from framescope.analyzers.video.objects import MODEL_KEY as OBJECT_KEY
                    from framescope.analyzers.video.objects import Objects

                    model = stack.enter_context(
                        Runtime().open(OBJECT_KEY, device=cast(Device, device))
                    )
                    pose_session = None
                    if pose:
                        from framescope.analyzers.video.pose import MODEL_KEY as POSE_KEY

                        pose_session = stack.enter_context(
                            Runtime().open(POSE_KEY, device=cast(Device, device))
                        )
                    processors.append(
                        partial(
                            Objects,
                            model,
                            pose_session=pose_session,
                            interval_us=objects_ms * 1000,
                            threshold=score,
                            directory=masks_dir,
                            details=details,
                            track=track,
                            track_support=track_support,
                            subject_motion=subject_motion,
                            composition=composition,
                            cinematography=cinematography,
                            action=action,
                            refine_masks=refine_masks,
                            max_gap_us=track_gap_ms * 1000,
                        )
                    )
                if depth:
                    from framescope.analyzers.video.depth import MODEL_KEY, Depth

                    session = stack.enter_context(
                        Runtime().open(MODEL_KEY, device=cast(Device, device))
                    )
                    processors.append(
                        partial(
                            Depth,
                            session,
                            interval_us=depth_ms * 1000,
                            directory=depth_dir,
                            stabilize_depth=stabilize_depth,
                        )
                    )

                analyzers.append(
                    VideoAnalysis(
                        create_shots,
                        partial(Appearance, per_frame=details),
                        partial(Quality, per_frame=details),
                        partial(Motion, per_frame=details),
                        partial(Camera, per_frame=details or studio),
                        partial(Color, per_frame=details),
                        partial(Lighting, per_frame=details, per_shot=studio),
                        partial(Saliency, per_frame=details),
                        *processors,
                        stream_index=stream_index,
                        max_width=max_width,
                        enrich=enrichment,
                    )
                )
            elif details and not audio:
                raise ValueError("--details requires --video or --audio")
            elif stream_index is not None:
                raise ValueError("--stream-index requires --video")
            report = Engine(analyzers).analyze(source)
            if metadata is not None:
                from framescope.fusion import TemporalEvents

                report = TemporalEvents().fuse(
                    Report(source=report.source, analyses=metadata.analyses + report.analyses)
                )
                if studio:
                    from framescope.fusion.studio import Studio

                    report = Studio().fuse(report)
    except (ValueError, OSError, RuntimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    _output(report)


@app.command()
def target(
    source: Path,
    query: str = typer.Option("", "--query", help="Describe one target in natural language."),
    box: tuple[float, float, float, float] | None = typer.Option(
        None, "--box", help="Initial normalized LEFT TOP RIGHT BOTTOM."
    ),
    start_frame: int = typer.Option(0, min=0),
    retry_ms: int = typer.Option(500, min=0),
    mask_dir: Annotated[
        Path | None, typer.Option(help="New directory for binary PNG masks.")
    ] = None,
    objects: bool = typer.Option(False, "--objects", help="Use RF-DETR masks and proposals."),
    refine_masks: bool = typer.Option(
        False, "--refine-masks", help="Recheck sparse masks on a crop."
    ),
    vision_model: str = typer.Option("qwen3-vl:2b"),
    ollama_port: int = typer.Option(11434, min=1, max=65535),
):
    """Locate, segment and follow one target. Text enables re-identification after cuts."""
    from framescope.analyzers.video.targets import Target
    from framescope.analyzers.video.targets.ground import Grounder

    try:
        _validate_output_dirs({"mask-dir": mask_dir})
        locate = (
            Grounder(vision_model, f"http://127.0.0.1:{ollama_port}") if query.strip() else None
        )
        with ExitStack() as stack:
            from framescope.analyzers.video.objects import MODEL_KEY

            analysis = Target(
                query=query,
                locate=locate,
                box=box,
                start_frame=start_frame,
                retry_ms=retry_ms,
                directory=mask_dir,
                detector=stack.enter_context(Runtime().open(MODEL_KEY)) if objects else None,
                refine_masks=refine_masks,
            )
            _output(Engine([analysis]).analyze(source))
    except (OSError, ValueError, RuntimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


@app.command("events")
def fuse_events(
    source: Path,
    studio: bool = typer.Option(
        False, "--studio", help="Rebuild shot interpretation and production notes."
    ),
    tolerance_ms: int = typer.Option(120, "--tolerance-ms", min=0),
):
    """Build a temporal layer from an existing FrameScope JSON report offline."""
    from framescope.fusion import TemporalEvents

    try:
        report = Report.model_validate_json(source.read_bytes())
        result = TemporalEvents(tolerance_us=tolerance_ms * 1000).fuse(report)
        if studio:
            from framescope.fusion.studio import Studio

            result = Studio(tolerance_us=tolerance_ms * 1000).fuse(result)
        _output(result)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        typer.echo(f"Cannot fuse report: {exc}", err=True)
        raise typer.Exit(1) from exc


def _output(report: Report) -> None:
    if sys.stdout.isatty():
        typer.echo(report.model_dump_json(indent=2))
        return
    # Serialize one finding at a time to avoid a second report-sized allocation.
    buffer = bytearray(report.model_dump_json(exclude={"analyses"})[:-1].encode())
    buffer.extend(b',"analyses":[')
    for i, analysis in enumerate(report.analyses):
        if i:
            buffer.extend(b",")
        buffer.extend(analysis.model_dump_json(exclude={"findings"})[:-1].encode())
        buffer.extend(b',"findings":[')
        for j, finding in enumerate(analysis.findings):
            if j:
                buffer.extend(b",")
            buffer.extend(finding.model_dump_json().encode())
            if len(buffer) >= 65536:
                typer.echo(bytes(buffer), nl=False)
                buffer.clear()
        buffer.extend(b"]}")
    buffer.extend(b"]}")
    typer.echo(bytes(buffer))


@app.command()
def schema():
    """Print the JSON Schema of a report."""
    import json

    typer.echo(json.dumps(Report.model_json_schema(), indent=2))


@app.command()
def review(
    source: Path,
    output: Annotated[Path, typer.Option("--output", "-o")],
    media: Annotated[Path | None, typer.Option("--media")] = None,
):
    """Create an offline HTML review. Optional video must be beside the output."""
    from .review import render_review

    try:
        render_review(Report.model_validate_json(source.read_bytes()), output, media)
    except (ValueError, OSError, TypeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
