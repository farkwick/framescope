"""Conservative appearance matching for candidates across shot boundaries."""

from dataclasses import dataclass
from math import exp

import cv2
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Appearance:
    aspect: float
    coverage: NDArray[np.float32]
    colors: NDArray[np.float32]
    points: np.ndarray | None = None
    descriptors: np.ndarray | None = None


def describe(rgb: NDArray[np.uint8], mask: NDArray[np.bool_]) -> Appearance:
    """Keep a fixed-size grid of foreground colors and fractional cell coverage."""
    if rgb.shape != (*mask.shape, 3) or mask.ndim != 2:
        raise ValueError("Expected an RGB frame and matching 2-D mask")
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    size = (24, 24)
    if not w or not h:
        return Appearance(0, np.zeros(size, np.float32), np.zeros((*size, 3), np.float32))
    region = np.s_[y : y + h, x : x + w]
    foreground = mask[region].astype(np.float32)
    # Exclude background even in cells straddling holes or the outer boundary.
    coverage = np.asarray(
        cv2.resize(foreground, size, interpolation=cv2.INTER_AREA), np.float32
    )
    colors = cv2.resize(rgb[region] * foreground[..., None], size, interpolation=cv2.INTER_AREA)
    colors /= np.maximum(coverage[..., None], 1e-6)
    if min(w, h) < 32:
        return Appearance(w / h, coverage, colors)
    gray = cv2.cvtColor(rgb[region], cv2.COLOR_RGB2GRAY)
    # SIFT's mask tests the keypoint center, not its descriptor footprint.
    # Remove background texture before resizing or constructing its pyramid.
    gray[~mask[region]] = round(float(gray[mask[region]].mean()))
    interior = cv2.erode(foreground.astype(np.uint8), np.ones((7, 7), np.uint8))
    if max(w, h) > 640:
        ratio = 640 / max(w, h)
        dims = (max(1, round(w * ratio)), max(1, round(h * ratio)))
        gray = cv2.resize(gray, dims, interpolation=cv2.INTER_AREA)
        interior = cv2.resize(interior, dims, interpolation=cv2.INTER_NEAREST)
    keypoints, descriptors = cv2.SIFT.create(nfeatures=400).detectAndCompute(gray, interior)
    points = np.array([p.pt for p in keypoints], np.float32) / max(gray.shape)
    return Appearance(w / h, coverage, colors, points, descriptors)


def _geometric_match(a: Appearance, b: Appearance) -> float:
    if a.descriptors is None or b.descriptors is None or a.points is None or b.points is None:
        return 0.0
    if min(len(a.points), len(b.points)) < 8:
        return 0.0

    def distinctive(src: np.ndarray, dst: np.ndarray) -> dict[int, int]:
        pairs = cv2.BFMatcher().knnMatch(src, dst, k=2)
        return {m.queryIdx: m.trainIdx for m, n in pairs if m.distance < 0.72 * n.distance}

    forward = distinctive(a.descriptors, b.descriptors)
    reverse = distinctive(b.descriptors, a.descriptors)
    matches = {i: j for i, j in forward.items() if reverse.get(j) == i}
    if len(matches) < 8:
        return 0.0
    src = a.points[list(matches)]
    dst = b.points[list(matches.values())]
    _, inliers = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=0.025)
    if inliers is None or inliers.sum() < 8 or inliers.mean() < 0.6:
        return 0.0
    good = inliers.ravel() > 0
    # A stripe or a shared logo can fill one axis but say little about identity.
    for points, item in ((src, a), (dst, b)):
        area = cv2.contourArea(cv2.convexHull(points[good]))
        extent = np.array([min(item.aspect, 1.0), min(1 / item.aspect, 1.0)])
        if area < 0.15 * extent.prod() or (np.ptp(points[good], axis=0) < extent / 3).any():
            return 0.0
    return float(inliers.mean())


def _similarity(a: Appearance, b: Appearance) -> float:
    overlap = np.minimum(a.coverage, b.coverage)
    mass = float(overlap.sum())
    if not mass:
        return 0.0
    shape = mass / float(np.maximum(a.coverage, b.coverage).sum())
    aspect = min(a.aspect, b.aspect) / max(a.aspect, b.aspect)
    weights = overlap[..., None] / mass
    mean_a = (a.colors * weights).sum(axis=(0, 1))
    mean_b = (b.colors * weights).sum(axis=(0, 1))
    distance = float(np.linalg.norm(mean_a - mean_b))
    # Compare centered local patterns, preserving matches under small exposure changes.
    # The stabilizer avoids amplifying codec noise on flat regions (8-bit RGB).
    x, y = a.colors - mean_a, b.colors - mean_b
    error = float((weights * (x - y) ** 2).sum())
    energy = float((weights * (x**2 + y**2)).sum())
    if energy < 3 * 2 * 5**2:
        # Uniform, near-identical silhouettes have very little independent evidence.
        # A distinct flat color is useful only with a tight shape and color match.
        if distance > 6 or shape < 0.95 or aspect < 0.95:
            return 0.0
        if min(np.ptp(mean_a), np.ptp(mean_b)) < 12 and mass > 0.95 * overlap.size:
            return 0.0
    texture = max(0.0, 1 - error / (energy + 3 * 10**2))
    layout = shape**1.5 * aspect * exp(-distance / 100) * texture
    geometry = _geometric_match(a, b)
    return min(1.0, max(layout, geometry**0.5 * exp(-distance / 200)))


def associate(
    reference: Appearance, candidates: list[Appearance]
) -> tuple[int | None, list[float]]:
    """Return an unambiguous appearance candidate and ordered scores, not probabilities."""
    scores = [_similarity(reference, candidate) for candidate in candidates]
    ranked = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    if not ranked or scores[ranked[0]] < 0.70:
        return None, scores
    if len(ranked) > 1 and scores[ranked[0]] - scores[ranked[1]] < 0.10:
        return None, scores
    return ranked[0], scores
