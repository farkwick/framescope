"""TransNetV2 shot detection. Frame numbers are mapped back to source PTS."""

from collections.abc import Iterator
from hashlib import file_digest
from pathlib import Path
from typing import Any

import numpy as np

from framescope.core import Finding, TimeSpan
from framescope.infrastructure.models import ModelStore, Registry
from framescope.infrastructure.models.acceleration import automatic_session, run_onnx
from framescope.pipeline import Image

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


def load_transnet(path: Path | None = None, *, dml: int | None = None) -> Any:
    if path is None:
        registry = Registry()
        manifest = registry.get(MODEL_KEY)
        if manifest.sha256 != MODEL_SHA256:
            raise ValueError("Unexpected shot detector manifest")
        path = ModelStore(registry).require(manifest)
    else:
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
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
        or [o.name for o in session.get_outputs()] != ["534", "535"]
    ):
        raise ValueError("Expected the documented shot detector ONNX export")
    return session


class TransNetShots(_Boundaries):
    """Local 100-frame ONNX inference, 25 frames of context per side."""

    name = "transnetv2"
    outputs = ("534", "535")
    threshold = 0.5

    def __init__(self, session: Any):
        super().__init__()
        self.session = session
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

    def _window(self, count: int):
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
