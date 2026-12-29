"""Bounded second pass for sparse masks at low detector resolution."""

from dataclasses import replace

import numpy as np

from framescope.infrastructure.models import Session

from .model import Instance, detect


def refine(session: Session, rgb: np.ndarray, item: Instance, threshold: float) -> Instance:
    height, width = rgb.shape[:2]
    x, y, w, h = np.array(item.box) * [width, height, width, height]
    side = int(max(w, h) * 1.5)
    left = max(0, int(x + (w - side) / 2))
    top = max(0, int(y + (h - side) / 2))
    region = np.s_[top : top + side, left : left + side]
    crop = rgb[region]
    # Compare only the crop, but include all original pixels in the union.
    original_area = int(item.mask.sum())
    original_crop = item.mask[region]
    candidate = None
    for other in detect(session, crop, max(threshold, item.score - 0.2)):
        if other.category != item.category:
            continue
        intersection = int((original_crop & other.mask).sum())
        union = original_area + int(other.mask.sum()) - intersection
        overlap = intersection / union
        if overlap < 0.45:
            continue
        if candidate is not None:
            return item
        candidate = other.mask, overlap, other.score
    if candidate is None:
        return item
    local_mask, overlap, score = candidate
    mask = np.zeros_like(item.mask)
    mask[region] = local_mask
    return replace(item, mask=mask, refinement_iou=overlap, refinement_score=score)


def refine_sparse(
    session: Session, rgb: np.ndarray, items: list[Instance], threshold: float
) -> int:
    """Spend at most two extra inferences per frame, highest scores first."""
    height, width = rgb.shape[:2]
    attempts = 0
    for index, item in enumerate(items):
        _, _, w, h = item.box
        size = max(w * width, h * height)
        if not 24 <= size <= min(width, height) * 0.55:
            continue
        if item.mask.mean() > 0.55 * w * h:
            continue
        items[index] = refine(session, rgb, item, threshold)
        attempts += 1
        if attempts == 2:
            break
    return attempts
