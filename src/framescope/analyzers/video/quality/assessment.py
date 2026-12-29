from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite

import cv2
from pydantic import JsonValue

from framescope.core import Finding, TimeSpan
from framescope.pipeline import Image

from .compression import artifacts
from .spatial import measure
from .temporal import Continuity


@dataclass(frozen=True)
class QualityThresholds:
    black_fraction: float = 0.98
    clipped_fraction: float = 0.65
    blur_variance: float = 40
    noise_sigma: float = 12
    freeze_us: int = 500000
    block_excess: float = 5
    ringing_fraction: float = 0.25
    banding_fraction: float = 0.4
    channel_spread: float = 30

    def __post_init__(self):
        fractions = (
            self.black_fraction,
            self.clipped_fraction,
            self.ringing_fraction,
            self.banding_fraction,
        )
        positive = (
            self.blur_variance,
            self.noise_sigma,
            self.block_excess,
            self.channel_spread,
        )
        if (
            not all(0 < v <= 1 for v in fractions)
            or not all(isfinite(v) and v >= 0 for v in positive)
            or self.freeze_us <= 0
        ):
            raise ValueError("Invalid quality threshold")


@dataclass
class Run:
    start: int
    evidence: dict[str, JsonValue]
    frames: int = 1


class Quality:
    """Aggregate independent observations and contiguous technical risk candidates."""

    def __init__(
        self, thresholds: QualityThresholds = QualityThresholds(), *, per_frame: bool = False
    ):
        self.limits = thresholds
        self.per_frame = per_frame
        self.temporal = Continuity(thresholds.freeze_us)
        self.active: dict[str, Run] = {}
        self.risks: list[Finding] = []
        self.details: list[Finding] = []
        self.start = self.end = self.frames = 0
        self.totals: Counter[str] = Counter()

    def _close(self, key: str):
        run = self.active.pop(key)
        self.risks.append(
            Finding(
                topic="video.quality.risk",
                kind="inference",
                span=TimeSpan(start_us=run.start, end_us=self.end),
                data={"type": key, "frames": run.frames, **run.evidence},
            )
        )

    def _flags(self, m: dict[str, float], grid: list[dict[str, float]], duplicate: bool):
        flags: dict[str, dict[str, JsonValue]] = {}
        t = self.limits

        def add(key: str, metric: str, threshold: float, **extra: JsonValue):
            flags[key] = {
                "metric": metric,
                "value": m[metric],
                "threshold": threshold,
                "region": "frame",
                **extra,
            }

        if m["black_fraction"] >= t.black_fraction:
            add("black", "black_fraction", t.black_fraction)
        elif m["dark_fraction"] >= t.clipped_fraction:
            add("underexposure", "dark_fraction", t.clipped_fraction)
        if m["bright_fraction"] >= t.clipped_fraction:
            add("overexposure", "bright_fraction", t.clipped_fraction)
        if m["white_fraction"] >= t.black_fraction:
            add("white", "white_fraction", t.black_fraction)
        if m["anisotropy"] > 0.7 and m["directional_excess"] > 0.12 and m["contrast"] >= 10:
            add(
                "motion_blur",
                "anisotropy",
                0.7,
                axis_deg=m["axis_deg"],
                directional_excess=m["directional_excess"],
            )
        elif m["contrast"] >= 10 and m["laplacian_variance"] < t.blur_variance:
            add(
                "blur",
                "laplacian_variance",
                t.blur_variance,
                candidate="defocus" if m["anisotropy"] < 0.35 else "unspecified",
            )
        for key, metric, threshold in (
            ("noise", "noise_sigma", t.noise_sigma),
            ("blockiness", "block_excess", t.block_excess),
            ("ringing", "ringing_fraction", t.ringing_fraction),
            ("banding", "banding_fraction", t.banding_fraction),
        ):
            if m[metric] > threshold:
                add(key, metric, threshold)
        if m["midtone_fraction"] >= 0.35 and m["channel_spread"] > t.channel_spread:
            add(
                "color_cast",
                "channel_spread",
                t.channel_spread,
                midtone_fraction=m["midtone_fraction"],
            )
        if duplicate:
            flags["duplicate"] = {
                "metric": "rgb_equal",
                "value": True,
                "threshold": True,
                "region": "frame",
            }
        for key, metric, threshold in (
            ("local_highlight", "clipped_fraction", t.clipped_fraction),
            ("local_shadow", "crushed_fraction", t.clipped_fraction),
            ("local_noise", "noise_sigma", t.noise_sigma),
            ("local_blur", "laplacian_variance", t.blur_variance),
        ):
            if len(grid) != 9:
                continue
            values = {
                i: r[metric]
                for i, r in enumerate(grid)
                if (
                    r["contrast"] >= 10 and r[metric] < threshold
                    if key == "local_blur"
                    else r[metric] > threshold
                )
            }
            if 0 < len(values) < len(grid) and key.removeprefix("local_") not in flags:
                flags[key] = {
                    "region": "grid_3x3",
                    "cells": list(values),
                    "metric": metric,
                    "threshold": threshold,
                    "value": min(values.values())
                    if key == "local_blur"
                    else max(values.values()),
                }
        return flags

    def push(self, image: Image) -> None:
        if not self.frames:
            self.start = image.span.start_us
        m, grid = measure(image)
        native = image.native_rgb
        m.update(
            artifacts(
                image.gray if native is None else cv2.cvtColor(native, cv2.COLOR_RGB2GRAY)
            )
        )
        self.totals.update(m)
        self.temporal.push(image)
        flags = self._flags(m, grid, self.temporal.duplicate)
        for key in sorted(self.active):
            if key not in flags or any(
                self.active[key].evidence.get(k) != flags[key].get(k)
                for k in ("cells", "candidate")
            ):
                self._close(key)
        for key, evidence in flags.items():
            if key in self.active:
                self.active[key].frames += 1
            else:
                self.active[key] = Run(image.span.start_us, evidence)
        if self.per_frame:
            self.details.append(
                Finding(
                    topic="video.quality.frame",
                    kind="observation",
                    span=image.span,
                    data={**m, "regions": [{**r} for r in grid]},
                )
            )
        self.end = image.span.end_us
        self.frames += 1

    def finish(self) -> Iterator[Finding]:
        for key in sorted(self.active):
            self._close(key)
        self.risks.extend(self.temporal.finish())
        metrics = {
            f"mean_{key}": value / self.frames
            for key, value in self.totals.items()
            if key != "axis_deg"
        }
        yield Finding(
            topic="video.quality",
            kind="observation",
            span=TimeSpan(start_us=self.start, end_us=self.end),
            data={**metrics},
        )
        yield from sorted(self.risks, key=lambda r: r.span.start_us if r.span else 0)
        yield from self.details
