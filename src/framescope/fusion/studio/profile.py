"""Shot-local evidence selection. No pixel data or identity inference."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import groupby
from math import isfinite
from statistics import mean
from typing import Any, TypeGuard

from pydantic import ValidationError

from framescope.analyzers.video.semantics.cues import Cue, usable
from framescope.core import Report

from ..temporal.index import Row, Series

Data = dict[str, Any]
TOPICS = {
    "video.shot",
    "video.transition",
    "video.color",
    "video.color.relationship",
    "video.lighting",
    "video.lighting.shot",
    "video.camera_motion.segment",
    "video.camera_motion.step",
    "video.camera.pattern",
    "video.shot_scale.frame",
    "video.composition.frame",
    "video.semantics.frame",
    "video.semantics.window",
    "video.saliency.frame",
    "video.action.moment",
    "video.motion.interval",
    "audio.timeline",
    "audio.beat",
    "audio.onset",
    "audio.semantic.music_affect",
    "audio.speech.segment",
}


def index(report: Report) -> dict[str, Series]:
    groups: dict[str, list[Row]] = defaultdict(list)
    seen = set()
    for analysis in report.analyses:
        name = analysis.analyzer
        if name in seen:
            raise ValueError("Ambiguous evidence references: duplicate analyzer")
        seen.add(name)
        for n, f in enumerate(analysis.findings):
            if f.span and f.topic in TOPICS:
                groups[f.topic].append(Row(f"{name}#{n}", f.topic, f.span, f.data))
    return {key: Series(groups[key]) for key in TOPICS}


def number(x: Any) -> TypeGuard[float]:
    return type(x) in (float, int) and isfinite(x)


def words(items: Any) -> list[str]:
    if not isinstance(items, list):
        return []
    return list(
        dict.fromkeys(
            x.strip()
            for x in items
            if isinstance(x, str)
            and x.strip().lower()
            not in {"", "unknown", "none", "未知", "不明", "无", "无法判断", "不确定"}
        )
    )


def records(items: Any) -> list[Data]:
    return [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []


def common(items: Iterable[Any]) -> str | None:
    counts = Counter(
        x for x in items if isinstance(x, str) and x not in ("unknown", "discontinuity", "")
    )
    return counts.most_common(1)[0][0] if counts else None


def light(data: Data) -> Data:
    grid = data.get("grid_luma")
    if not isinstance(grid, list) or len(grid) != 9 or not all(number(x) for x in grid):
        return {}
    dx = mean(grid[2::3]) - mean(grid[::3])
    dy = mean(grid[6:]) - mean(grid[:3])
    side = "balanced"
    if max(abs(dx), abs(dy)) >= 0.08:
        side = (
            ("right" if dx > 0 else "left")
            if abs(dx) >= abs(dy)
            else ("bottom" if dy > 0 else "top")
        )
    shadow, high = data.get("shadow_fraction"), data.get("highlight_fraction")
    key = None
    if number(shadow) and number(high):
        key = "low" if shadow >= 0.6 else "high" if high >= 0.6 else "mixed"
    return {
        "brighter_region": side,
        "right_minus_left": round(dx, 4),
        "bottom_minus_top": round(dy, 4),
        "key": key,
        "luma": data.get("mean_luma"),
        "tonal_range": data.get("p95_p05_range"),
    }


def position(row: Row) -> list[float] | None:
    layout = row.data.get("layout")
    center = layout.get("center") if isinstance(layout, dict) else row.data.get("center")
    if (
        isinstance(center, list)
        and len(center) == 2
        and all(number(x) and 0 <= x <= 1 for x in center)
    ):
        return [float(x) for x in center if number(x)]
    return None


def profile(shot: Row, ordinal: int, db: dict[str, Series]) -> Data:
    span = shot.span
    duration = span.end_us - span.start_us
    refs: Data = {"shot": [shot.ref]}

    def select(topic: str, group: str, *, overlap: bool = False) -> list[Row]:
        rows = [r for r in db[topic].overlap(span) if overlap or r.inside(span)]
        if rows:
            # Small, reproducible reference samples even for long frame sequences.
            picks = sorted({0, len(rows) // 2, len(rows) - 1})
            refs.setdefault(group, []).extend(rows[i].ref for i in picks)
        return rows

    def first(topic: str, group: str) -> Data:
        rows = select(topic, group)
        return rows[0].data if rows else {}

    color = first("video.color", "color")
    relation = first("video.color.relationship", "color")
    palette = [x["hex"] for x in records(color.get("palette")) if isinstance(x.get("hex"), str)]
    lights = first("video.lighting.shot", "lighting") or first("video.lighting", "lighting")
    scales = select("video.shot_scale.frame", "camera")
    moves = select("video.camera_motion.segment", "camera") or select(
        "video.camera_motion.step", "camera"
    )
    pattern = not moves
    if pattern:
        moves = select("video.camera.pattern", "camera")
    modes = [r.data.get("pattern" if pattern else "mode") for r in moves]
    durations: Counter[str] = Counter()
    for mode, row in zip(modes, moves, strict=True):
        if isinstance(mode, str) and mode not in {"", "unknown", "discontinuity"}:
            durations[mode] += row.span.end_us - row.span.start_us
    directions = [r.data.get("pattern" if pattern else "direction") for r in moves]
    layout = select("video.composition.frame", "composition")
    samples = [(r, p) for r in layout if (p := position(r)) is not None]
    basis = "subjects"
    if not samples:
        basis = "saliency"
        samples = [
            (r, p)
            for r in select("video.saliency.frame", "composition")
            if (p := position(r)) is not None
        ]
    centers = [p for _, p in samples]
    framing = {}
    if centers:
        x, y = (mean(p[i] for p in centers) for i in (0, 1))
        framing = {
            "basis": basis,
            "center": [round(x, 3), round(y, 3)],
            "placement": "left" if x < 0.4 else "right" if x > 0.6 else "center",
            "first": centers[0]
            if samples[0][0].span.start_us - span.start_us < 250000
            else None,
            "last": centers[-1] if span.end_us - samples[-1][0].span.end_us < 250000 else None,
        }
    frames = select("video.semantics.frame", "visual")
    windows = select("video.semantics.window", "action")
    scenes = []
    subjects: list[str] = []
    setting: list[str] = []
    people: list[Data] = []
    props: list[Data] = []
    interactions: list[str] = []
    effects: list[str] = []
    cues: list[Data] = []
    for row in frames:
        d = row.data
        desc = d.get("description")
        if isinstance(desc, dict):
            scenes.append(desc.get("scene"))
            subjects.extend(words(desc.get("subjects")))
        for c in records(d.get("cues")):
            try:
                cue = Cue.model_validate(c)
            except ValidationError:
                continue
            if usable(cue):
                cues.append({**c, "source": row.ref})
        e = d.get("elements")
        if isinstance(e, dict):
            setting.extend(words(e.get("setting")))
            people.extend({**person, "source": row.ref} for person in records(e.get("people")))
            props.extend({**obj, "source": row.ref} for obj in records(e.get("objects")))
            interactions.extend(words(e.get("interactions")))
            effects.extend(words(e.get("effects")))
    actions = [
        d.get("action") for r in windows if isinstance((d := r.data.get("description")), dict)
    ]
    moments = select("video.action.moment", "action")
    motion = select("video.motion.interval", "action", overlap=True)
    moving = sum(
        min(span.end_us, r.span.end_us) - max(span.start_us, r.span.start_us)
        for r in motion
        if r.data.get("state") == "moving"
    )
    observed = sum(
        min(span.end_us, r.span.end_us) - max(span.start_us, r.span.start_us)
        for r in motion
        if r.data.get("state") in ("still", "moving")
    )
    beats = select("audio.beat", "audio")
    onsets = select("audio.onset", "audio")
    speech = select("audio.speech.segment", "audio", overlap=True)
    affect = select("audio.semantic.music_affect", "audio", overlap=True)
    audio_covers = any(
        r.span.start_us <= span.start_us and r.span.end_us >= span.end_us
        for r in db["audio.timeline"].overlap(span)
    )
    spatial = light(lights)
    for cue_data in cues:
        cue_data["basis"] = "visual_candidate"
        if cue_data["aspect"] == "light" and spatial:
            side = spatial["brighter_region"]
            claimed = {"左侧": "left", "右侧": "right", "上方": "top", "下方": "bottom"}.get(
                cue_data["candidate"]
            )
            if claimed and side != "balanced":
                cue_data["brightness_check"] = "same_side" if claimed == side else "review"
    return {
        "shot": ordinal,
        "duration_us": duration,
        "sources": refs,
        "camera": {
            "scale": common(r.data.get("scale") for r in scales),
            "subject": common(r.data.get("label") for r in scales),
            "basis": "image_pattern"
            if pattern and moves
            else "camera_motion"
            if moves
            else None,
            "mode": durations.most_common(1)[0][0] if durations else None,
            "direction": common(directions),
            "sequence": [
                v for v, _ in groupby(modes) if v and v not in ("unknown", "discontinuity")
            ][:12],
            "entry": directions[0]
            if directions and moves[0].span.start_us - span.start_us < 250000
            else None,
            "exit": directions[-1]
            if directions and span.end_us - moves[-1].span.end_us < 250000
            else None,
            "composition": framing,
        },
        "lighting": spatial,
        "color": {
            "temperature": relation.get("temperature"),
            "relationship": relation.get("relationship"),
            "palette": palette[:6],
            "contrast": color.get("rgb_contrast"),
        },
        "art": {
            "scenes": words(scenes)[:6],
            "subjects": words(subjects)[:12],
            "setting": words(setting)[:12],
            "objects": props[:12],
            "effects": words(effects)[:6],
        },
        "performance": {
            "people": people[:12],
            "interactions": words(interactions)[:8],
            "actions": words(actions)[:8],
        },
        "candidates": cues[:7],
        "activity": {
            "moving_fraction": round(moving / observed, 3) if observed else None,
            "motion_coverage": round(min(observed / duration, 1), 3),
            "action_peaks": len(moments),
            "onsets": len(onsets),
            "beats": len(beats),
            "speech_segments": len(speech),
            "music_mood": common(
                r.data.get("label") for r in affect if r.data.get("review") is False
            ),
        },
        "coverage": {
            "semantic_frames": len(frames),
            "camera_samples": len(moves),
            "composition_samples": len(centers),
            "onset_analysis": bool(onsets) or (audio_covers and bool(db["audio.onset"].rows)),
            "cues_status": frames[0].data.get("cues_status") if frames else None,
        },
    }
