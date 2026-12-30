"""CPU transition features over a local 25-frame neighborhood."""

from pathlib import Path

import cv2
import numpy as np

from framescope.infrastructure.models import ModelStore, Registry
from framescope.pipeline import Image

from .detector import Shots
from .external import AutoShots, _Boundaries, _MergeShots

CLASSES = ("none", "hard_cut", "slide", "wipe", "iris", "dissolve", "fade", "pixelize", "other")
RADIUS = 12


def features(rgb: np.ndarray) -> np.ndarray:
    """One feature row per frame. No file, label, FPS or absolute position inputs."""
    n = len(rgb)
    x = np.pad(rgb.astype(np.float32), ((RADIUS, RADIUS), (0, 0), (0, 0), (0, 0)), mode="edge")

    def at(i):
        return x[RADIUS + i : RADIUS + i + n]

    delta = np.abs(np.diff(x, axis=0)).mean(axis=3)
    strength = delta.mean(axis=(1, 2))
    local = np.lib.stride_tricks.sliding_window_view(strength, 24)
    color = x.mean(axis=(1, 2))
    change = np.abs(np.diff(color, axis=0)).mean(axis=1)
    parts = [local, np.lib.stride_tricks.sliding_window_view(change, 24)]
    cols = []
    for region in (local[:, :6], local[:, 6:18], local[:, 10:14], local[:, 18:]):
        cols.extend([region.mean(1), region.std(1), region.max(1), region.min(1)])
    for r in (1, 3, 6, 10):
        d = np.abs(at(-r) - at(r)).mean(axis=-1)
        avg = d.mean(axis=(1, 2))
        total = local[:, 12 - r : 12 + r].sum(axis=1)
        cols.extend(
            [
                avg,
                avg / (1 + total),
                d.std(axis=(1, 2)),
                d.max(axis=(1, 2)),
                np.abs(at(-r).mean(axis=(1, 2)) - at(r).mean(axis=(1, 2))).mean(1),
            ]
        )
        # Distinguish linear blends from non-linear motion.
        cols.append(np.abs(at(0) - (at(-r) + at(r)) * 0.5).mean(axis=(1, 2, 3)))
    for i in (-5, -2, 0, 2, 5):
        d = delta[11 + i : 11 + i + n]
        total = d.mean(axis=(1, 2))
        cols.extend(
            [
                d.std(axis=(1, 2)),
                d.max(axis=(1, 2)),
                (d > 20).mean(axis=(1, 2)),
                d[:, 2:7, 4:12].mean(axis=(1, 2)),
                at(i).std(axis=(1, 2, 3)),
                color[12 + i : 12 + i + n].mean(axis=1),
            ]
        )
        for ax in (1, 2):
            p = d.mean(axis=ax)
            cols.extend(
                [
                    p.std(1),
                    p.max(1),
                    p[:, 0],
                    p[:, -1],
                    (p @ np.linspace(-1, 1, p.shape[1], dtype=np.float32)) / (1 + p.sum(1)),
                ]
            )
        cols.append(change[11 + i : 11 + i + n] / (1 + total))
    return np.column_stack([*parts, *cols]).astype(np.float32)


def thumbnail(frame: np.ndarray):
    return cv2.resize(frame, (16, 9), interpolation=cv2.INTER_AREA)


class TransitionForest:
    """Read numerical arrays only; inference does not require scikit-learn."""

    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            self.roots = data["roots"]
            self.feature = data["feature"]
            self.left = data["left"]
            self.right = data["right"]
            self.threshold = data["threshold"]
            self.prob = data["prob"]
        size = len(self.feature)
        if (
            self.roots.shape != (64,)
            or self.prob.shape != (size, len(CLASSES))
            or not np.isfinite(self.prob).all()
            or not np.isfinite(self.threshold).all()
            or any(
                a.shape != (size,)
                for a in [self.feature, self.left, self.right, self.threshold]
            )
            or self.feature.max() >= 173
            or self.feature.min() < -2
            or any(
                a.dtype != np.int32 or a.min() < -1 or a.max() >= size
                for a in [self.left, self.right, self.roots]
            )
        ):
            raise ValueError("Invalid transition forest")

    def predict(self, x: np.ndarray) -> np.ndarray:
        rows = np.arange(len(x))[:, None]
        idx = np.broadcast_to(self.roots, (len(x), len(self.roots)))
        for _ in range(13):
            column = self.feature[idx]
            child = np.where(
                x[rows, column] <= self.threshold[idx], self.left[idx], self.right[idx]
            )
            idx = np.where(column < 0, idx, child)
        return self.prob[idx].mean(axis=1)


def load_spatial(key: str = "transition-forest@1") -> TransitionForest:
    registry = Registry()
    model = registry.get(key)
    return TransitionForest(ModelStore(registry).require(model))


class FastHybridShots(_Boundaries):
    """Combine native cuts with a local spatial/temporal classifier."""

    name = "fast-hybrid"

    def __init__(self, forest: TransitionForest, subtype_model: TransitionForest | None = None):
        super().__init__()
        self.native = Shots()
        self.forest = forest
        self.subtype_model = subtype_model
        self.subtype_votes: list[np.ndarray] = []
        self.frames: list[np.ndarray] = []
        self.votes: list[np.ndarray] = []

    def push(self, image: Image):
        self._record(image)
        self.native.push(image)
        self.frames.append(thumbnail(image.shot_thumbnail))
        if len(self.frames) == 256:
            self._flush(False)

    def _flush(self, final: bool):
        left = RADIUS if self.votes else 0
        right = len(self.frames) if final else len(self.frames) - RADIUS
        f = features(np.stack(self.frames))[left:right]
        self.votes.append(self.forest.predict(f))
        if self.subtype_model is not None:
            self.subtype_votes.append(self.subtype_model.predict(f))
        self.frames = self.frames[right - RADIUS :] if not final else []

    def finish(self):
        if not self.times:
            return
        self._flush(True)
        votes = np.concatenate(self.votes)
        if len(votes) != len(self.times):
            raise ValueError("Incomplete frame scores")
        types = np.concatenate(self.subtype_votes) if self.subtype_votes else votes
        probability = votes[:, 2:].sum(1)
        index = {t: i for i, t in enumerate(self.times)}
        cuts = []
        blocked = np.zeros(len(self.times), dtype=bool)
        ramps = np.zeros_like(blocked)
        native_ramps = {}
        for row in self.native.finish():
            if row.topic != "video.transition" or row.span is None:
                continue
            left = index[row.span.start_us]
            point = row.data["boundary_us"]
            assert isinstance(point, int)
            if row.data["type"] == "hard_cut":
                cuts.append((left, left, left, None))
                blocked[max(0, left - 2) : left + 3] = True
            else:
                right = index[row.span.end_us]
                ramps[left : right + 1] = True
                native_ramps[left, right] = index[point]
        for i in np.flatnonzero(votes[:, 1] >= 0.65):
            j = int(i)
            if j > 0 and not blocked[j] and not ramps[j]:
                cuts.append((j, j, j, float(votes[j, 1])))
                blocked[max(0, j - 2) : j + 3] = True
        hits = probability >= 0.62
        hits[1:-1] |= hits[:-2] & hits[2:]
        bounds = np.flatnonzero(np.diff(np.r_[False, hits, False])).reshape(-1, 2)
        for a, b in bounds:
            # Suppress sustained movement and uncertain "other" events.
            if not 3 <= b - a <= 31 or probability[a:b].max() < 0.74:
                continue
            if votes[a:b, 2:].mean(axis=0).argmax() == len(CLASSES) - 3:
                continue
            if not blocked[a:b].any():
                ramps[a:b] = True
        for j, _, _, _ in cuts:
            ramps[j] = False
        for a, b in np.flatnonzero(np.diff(np.r_[False, ramps, False])).reshape(-1, 2):
            left, right = int(a), int(b) - 1
            if left == right:
                continue
            point = native_ramps.get((left, right), (left + right + 1) // 2)
            cuts.append((point, left, right, float(probability[a:b].max())))
        for row in self._events(sorted(cuts)):
            if row.topic == "video.transition" and row.data["type"] == "gradual" and row.span:
                l = index[row.span.start_us]
                r = index[row.span.end_us]
                distribution = types[l : r + 1, 2:].mean(0)
                top = int(distribution.argmax())
                subtype = CLASSES[top + 2] if distribution[top] >= 0.28 else "unknown"
                row = row.model_copy(
                    update={
                        "data": {
                            **row.data,
                            "subtype": subtype,
                            "subtype_vote": float(distribution[top]),
                        }
                    }
                )
            yield row


class FusionShots(_MergeShots):
    """Prefer spatial candidates. Only insert isolated, strong AutoShot responses."""

    name = "fusion"
    skip_quiet = True
    outputs = AutoShots.outputs
    threshold = AutoShots.threshold
    primary_name = "fast-hybrid"
    secondary_name = "autoshot"

    def __init__(self, session, forest: TransitionForest, subtypes: TransitionForest):
        super().__init__(session)
        self.primary = FastHybridShots(forest, subtypes)

    def push(self, image: Image):
        self.primary.push(image)
        super().push(image)

    def finish(self):
        if not self.times:
            return
        candidates = (
            row
            for row in super().finish()
            if row.topic == "video.transition"
            and isinstance(row.data["score"], (int, float))
            and row.data["score"] >= (0.85 if row.data["type"] == "hard_cut" else 0.98)
        )
        yield from self._merge(self.primary.finish(), candidates)
