"""Alternative shot processors. Frame numbers are mapped back to source PTS."""

from bisect import bisect_left
from collections.abc import Iterator
from hashlib import file_digest
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from framescope.core import Finding, TimeSpan
from framescope.infrastructure.models import ModelStore, Registry
from framescope.infrastructure.models.acceleration import automatic_session, run_onnx
from framescope.pipeline import Image

from .detector import Shots

MODEL_KEY = "transnetv2@4b2cef0e"
MODEL_SHA256 = "c4d54a682bace32f25136ef83ca2c9d403e8f8193775efeb995172a0d95a8e0c"


class _Boundaries:
    provides_shots = True
    name: str

    def __init__(self):
        self.times: list[int] = []
        self.end = 0

    def _record(self, image: Image):
        self.times.append(image.span.start_us)
        self.end = image.span.end_us

    def _events(self, cuts: list[tuple[int, int, int, float | None]]) -> Iterator[Finding]:
        if not self.times:
            return
        start = self.times[0]
        for point, left, right, score in cuts:
            boundary = self.times[point]
            if boundary <= start:
                continue
            yield self._shot(start, boundary)
            gradual = left != right
            yield Finding(
                topic="video.transition",
                kind="inference",
                span=TimeSpan(
                    start_us=self.times[left],
                    end_us=self.times[right]
                    if gradual
                    else self.times[point + 1]
                    if point + 1 < len(self.times)
                    else self.end,
                ),
                data={
                    "type": "gradual" if gradual else "hard_cut",
                    "boundary_us": boundary,
                    "detector": self.name,
                    "score": score,
                },
            )
            start = boundary
        yield self._shot(start, self.end)

    def _shot(self, start: int, end: int) -> Finding:
        return Finding(
            topic="video.shot",
            kind="inference",
            span=TimeSpan(start_us=start, end_us=end),
            data={"detector": self.name},
        )


class AdaptiveShots(_Boundaries):
    """PySceneDetect AdaptiveDetector, hard cuts only."""

    name = "pyscenedetect"

    def __init__(self):
        super().__init__()
        try:
            from scenedetect import AdaptiveDetector, FrameTimecode
        except ImportError as exc:
            raise RuntimeError("Install the shots extra for PySceneDetect") from exc
        self.clock = FrameTimecode
        self.detector = AdaptiveDetector()
        self.points: list[int] = []

    def push(self, image: Image):
        # All thresholds are frame counts. The synthetic clock never enters the report.
        t = self.clock(len(self.times), fps=30.0)
        self._record(image)
        cuts = self.detector.process_frame(t, cv2.cvtColor(image.rgb, cv2.COLOR_RGB2BGR))
        self.points.extend(c.frame_num for c in cuts)

    def finish(self) -> Iterator[Finding]:
        yield from self._events([(p, p, p, None) for p in self.points])


def load_transnet(path: Path | None = None, *, dml: int | None = None) -> Any:
    return _load(path, MODEL_KEY, MODEL_SHA256, ["534", "535"], dml)


def load_autoshot(path: Path | None = None, *, dml: int | None = None) -> Any:
    return _load(
        path,
        "autoshot@77c82ff8-onnx1",
        "399f2afb004bbbe9b5e93b23881fbb58fec8056f383f49abfa9f6b43e5c366d1",
        ["single", "many"],
        dml,
    )


def _load(path: Path | None, key: str, digest: str, outputs: list[str], dml: int | None) -> Any:
    if path is None:
        registry = Registry()
        manifest = registry.get(key)
        if manifest.sha256 != digest:
            raise ValueError("Unexpected shot detector manifest")
        path = ModelStore(registry).require(manifest)
    else:
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Unexpected shot detector model hash")
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Install the onnx extra for shot detector") from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    providers: list[Any] = ["CPUExecutionProvider"]
    if dml is not None:
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("DirectML requires onnxruntime-directml")
        options.enable_mem_pattern = False
        providers.insert(0, ("DmlExecutionProvider", {"device_id": dml}))
    try:
        session = (
            automatic_session(ort, str(path), options)
            if dml is None
            else ort.InferenceSession(str(path), options, providers=providers)
        )
    except Exception as exc:
        raise RuntimeError(f"Cannot load shot detector: {exc}") from exc
    if dml is not None and "DmlExecutionProvider" not in session.get_providers():
        raise RuntimeError("DirectML initialization failed")
    session.disable_fallback()
    if (
        [i.name for i in session.get_inputs()] != ["input"]
        or session.get_inputs()[0].shape != [1, 100, 27, 48, 3]
        or [o.name for o in session.get_outputs()] != outputs
    ):
        raise ValueError("Expected the documented shot detector ONNX export")
    return session


class TransNetShots(_Boundaries):
    """Local 100-frame ONNX inference, 25 frames of context per side."""

    name = "transnetv2"
    skip_quiet = False
    outputs = ("534", "535")
    threshold = 0.5

    def __init__(self, session: Any):
        super().__init__()
        self.session = session
        self.skipped_windows = 0
        self.buffer: list[np.ndarray] = []
        self.scores: list[tuple[float, float]] = []

    def push(self, image: Image):
        small = image.shot_thumbnail
        if not self.times:
            self.buffer.extend([small] * 25)
        self._record(image)
        self.buffer.append(small)
        if len(self.buffer) == 100:
            self._window(50)

    @staticmethod
    def quiet_window(frames: list[np.ndarray]) -> bool:
        # Check the entire window including both context regions.
        first = frames[0]
        for frame in frames[1:]:
            delta = cv2.absdiff(first, frame)
            if (
                sum(cv2.mean(delta)[:3]) >= 21
                or np.count_nonzero(delta.sum(axis=2, dtype=np.uint16) > 24)
                >= 0.10 * delta.shape[0] * delta.shape[1]
            ):
                return False
        return True

    def _window(self, count: int):
        if self.skip_quiet and self.quiet_window(self.buffer):
            self.skipped_windows += 1
            self.scores.extend([(0.0, 0.0)] * count)
            del self.buffer[:count]
            return
        batch = self.buffer + [self.buffer[-1]] * (100 - len(self.buffer))
        try:
            outputs = run_onnx(
                self.session, list(self.outputs), {"input": np.asarray(batch, np.float32)[None]}
            )
        except Exception as exc:
            raise RuntimeError(f"{self.name} inference failed: {exc}") from exc
        if any(
            x.shape != (1, 100, 1) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1
            for x in outputs
        ):
            raise ValueError("Invalid shot detector probabilities")
        self.scores.extend(
            (float(a), float(b))
            for a, b in zip(
                outputs[0][0, 25 : 25 + count, 0], outputs[1][0, 25 : 25 + count, 0]
            )
        )
        del self.buffer[:count]

    def _flush_scores(self) -> None:
        while len(self.scores) < len(self.times):
            self._window(min(50, len(self.times) - len(self.scores)))

    def finish(self) -> Iterator[Finding]:
        self._flush_scores()
        yield from self._events(self._cuts())

    def _cuts(self) -> list[tuple[int, int, int, float | None]]:
        cuts: list[tuple[int, int, int, float | None]] = []
        # Local classification rule: consecutive many-hot responses indicate a ramp.
        i = 0
        while i < len(self.scores):
            single, many = self.scores[i]
            if single <= self.threshold and many <= 0.5:
                i += 1
                continue
            j = i + 1
            while j < len(self.scores) and (
                self.scores[j][0] > self.threshold or self.scores[j][1] > 0.5
            ):
                j += 1
            strong = [k for k in range(i, j) if self.scores[k][1] > 0.5]
            peak = max(range(i, j), key=lambda k: self.scores[k][0])
            if len(strong) >= 2:
                left, right = strong[0], strong[-1]
                point = (left + right + 1) // 2
                cuts.append((point, left, right, max(self.scores[k][1] for k in strong)))
            elif self.scores[peak][0] > self.threshold and peak + 1 < len(self.times):
                # The single-frame head marks the last frame of the outgoing shot.
                cuts.append((peak + 1, peak + 1, peak + 1, self.scores[peak][0]))
            i = j
        return cuts


class AutoShots(TransNetShots):
    """AutoShot uses the upstream point threshold and local interval rules."""

    name = "autoshot"
    outputs = ("single", "many")
    threshold = 0.296


def additions(native: list[tuple[int, int]], neural: list[tuple[int, int]]) -> Iterator[int]:
    """Keep the native boundaries and insert only isolated neural detections."""
    ends = [right for _, right in native]
    for i, (left, right) in enumerate(neural):
        j = bisect_left(ends, left - 2)
        if j == len(native) or native[j][0] > right + 2:
            yield i


class _MergeShots(TransNetShots):
    primary_name: str
    secondary_name: str

    def _merge(
        self, primary: Iterator[Finding], secondary: Iterator[Finding]
    ) -> Iterator[Finding]:
        index = {t: i for i, t in enumerate(self.times)}

        def collect(rows: Iterator[Finding], source: str):
            result = []
            for row in rows:
                if row.topic != "video.transition" or row.span is None:
                    continue
                left = index[row.span.start_us]
                right = left if row.data["type"] == "hard_cut" else index[row.span.end_us]
                result.append(
                    (
                        (left, right),
                        row.model_copy(
                            update={
                                "data": {
                                    **row.data,
                                    "detector": self.name,
                                    "source_detector": source,
                                }
                            }
                        ),
                    )
                )
            return result

        native = collect(primary, self.primary_name)
        neural = collect(secondary, self.secondary_name)
        chosen = additions([x[0] for x in native], [x[0] for x in neural])
        events = [row for _, row in native] + [neural[i][1] for i in chosen]
        start = self.times[0]
        for row in sorted(events, key=lambda r: r.span.start_us if r.span else 0):
            point = row.data["boundary_us"]
            if not isinstance(point, int) or point <= start:
                raise ValueError("Invalid hybrid boundary")
            yield self._shot(start, point)
            yield row
            start = point
        yield self._shot(start, self.end)


class HybridShots(_MergeShots):
    """Retain native cuts and supplement them with separated neural transitions."""

    name = "hybrid"
    primary_name = "builtin"
    secondary_name = "transnetv2"

    def __init__(self, session: Any):
        super().__init__(session)
        self.native = Shots()

    def push(self, image: Image):
        self.native.push(image)
        super().push(image)

    def finish(self) -> Iterator[Finding]:
        if not self.times:
            return
        yield from self._merge(self.native.finish(), super().finish())
