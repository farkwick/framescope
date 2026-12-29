"""Frame-local descriptors and deterministic, one-to-one track association."""

from dataclasses import dataclass
from math import hypot, log

import cv2
import numpy as np

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Observation:
    category: int
    box: Box
    appearance: np.ndarray
    center: tuple[float, float]
    score: float = 1.0


def describe(
    rgb: np.ndarray, mask: np.ndarray, category: int, box: Box, score: float = 1.0
) -> Observation:
    # A small RGB histogram per mask; never retain image crops or full-resolution masks.
    m = mask.astype(np.uint8)
    hist = cv2.calcHist([rgb], [0, 1, 2], m, [5, 5, 5], [0, 256, 0, 256, 0, 256]).ravel()
    hist = np.sqrt(hist / max(1.0, float(hist.sum())))
    moments = cv2.moments(m)
    h, w = mask.shape
    center = (
        (moments["m10"] / moments["m00"] + 0.5) / w,
        (moments["m01"] / moments["m00"] + 0.5) / h,
    )
    return Observation(category, box, hist, center, score)


def iou(a: Box, b: Box) -> float:
    x, y, w, h = a
    u, v, s, t = b
    overlap = max(0.0, min(x + w, u + s) - max(x, u)) * max(0.0, min(y + h, v + t) - max(y, v))
    return overlap / max(w * h + s * t - overlap, 1e-9)


def cost(predicted: Box, appearance: np.ndarray, obs: Observation, dt: float) -> float:
    x, y, w, h = predicted
    u, v, s, t = obs.box
    distance = hypot(x + w / 2 - u - s / 2, y + h / 2 - v - t / 2)
    radius = min(0.38, 0.035 + 0.48 * hypot(w, h) + 0.28 * dt)
    size = abs(log(max(s * t, 1e-9) / max(w * h, 1e-9)))
    similarity = min(1.0, float(np.dot(appearance, obs.appearance)))
    if distance > radius or size > 1.55 or similarity < 0.08:
        return 2.0
    return (
        0.38 * distance / radius
        + 0.22 * (1 - iou(predicted, obs.box))
        + 0.32 * (1 - similarity)
        + 0.08 * size / 1.55
    )


def assign(costs: np.ndarray, limit: float = 0.65) -> dict[int, int]:
    """Rectangular Hungarian matching. Each row may instead pay a fixed miss cost."""
    rows, cols = costs.shape
    if not rows or not cols:
        return {}
    table = np.full((rows, cols + rows), limit)
    table[:, :cols] = np.where(costs < limit, costs, 2.0)
    n = table.shape[1]
    u = np.zeros(rows + 1)
    v = np.zeros(n + 1)
    owner = np.zeros(n + 1, dtype=int)
    parent = np.zeros(n + 1, dtype=int)
    for row in range(1, rows + 1):
        owner[0] = row
        j = 0
        used = np.zeros(n + 1, bool)
        best = np.full(n + 1, np.inf)
        while owner[j]:
            used[j] = True
            i = owner[j]
            free = np.flatnonzero(~used)
            reduced = table[i - 1, free - 1] - u[i] - v[free]
            better = free[reduced < best[free]]
            parent[better] = j
            best[free] = np.minimum(best[free], reduced)
            j = int(free[best[free].argmin()])
            delta = best[j]
            u[owner[used]] += delta
            v[used] -= delta
            best[free] -= delta
        while j:
            owner[j] = owner[parent[j]]
            j = parent[j]
    return {int(owner[j]) - 1: j - 1 for j in range(1, cols + 1) if owner[j]}
