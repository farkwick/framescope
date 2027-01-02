"""Box-guided GrabCut with optional motion-propagated foreground evidence."""

import math

import cv2
import numpy as np
from numpy.typing import NDArray


def segment(
    rgb: NDArray[np.uint8],
    box: tuple[float, float, float, float],
    prior: NDArray[np.bool_] | None = None,
) -> NDArray[np.bool_]:
    """Segment a normalized xyxy box. No usable evidence yields an empty mask."""
    h, w = rgb.shape[:2]
    result = np.zeros((h, w), dtype=bool)
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        return result
    if prior is not None and prior.shape != result.shape:
        raise ValueError("Prior mask must match the image dimensions")
    x, y = math.floor(x1 * w), math.floor(y1 * h)
    right, bottom = math.ceil(x2 * w), math.ceil(y2 * h)
    # Keep a background band around the requested box even for tight selections.
    pad = max(3, min(right - x, bottom - y) // 5)
    left, top = max(0, x - pad), max(0, y - pad)
    roi = np.s_[top : bottom + pad, left : right + pad]
    crop = rgb[roi]
    ch, cw = crop.shape[:2]
    if min(ch, cw) < 3:
        return result
    labels = np.zeros((ch, cw), dtype=np.uint8)
    inside = np.s_[y - top : bottom - top, x - left : right - left]
    labels[inside] = cv2.GC_PR_FGD
    if prior is not None:
        # Soft seeds can shrink or disappear when the target is occluded.
        labels[inside] = np.where(prior[roi][inside], cv2.GC_PR_FGD, cv2.GC_PR_BGD)
    elif (cw, ch) == (right - x, bottom - y):
        # A full-frame prompt has no exterior from which to learn the background.
        labels[[0, -1], :] = labels[:, [0, -1]] = cv2.GC_PR_BGD

    scale = min(1.0, 512 / max(ch, cw))
    if scale < 1:
        size = max(1, round(cw * scale)), max(1, round(ch * scale))
        crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
        labels = cv2.resize(labels, size, interpolation=cv2.INTER_NEAREST)
    seeds = labels == cv2.GC_PR_FGD
    count = np.count_nonzero(seeds)
    # Each GrabCut class needs at least five samples to initialize its GMM.
    if min(count, labels.size - count) < 5:
        return result
    background = np.zeros((1, 65), dtype=np.float64)
    foreground = np.zeros_like(background)
    try:
        cv2.grabCut(
            crop,
            labels,
            (0, 0, 0, 0),
            background,
            foreground,
            2 if prior is None else 1,
            cv2.GC_INIT_WITH_MASK,
        )
    except cv2.error:
        return result
    mask = labels == cv2.GC_PR_FGD
    if not (mask & seeds).any() or mask.all():
        return result
    if scale < 1:
        mask = cv2.resize(mask.astype(np.uint8), (cw, ch), interpolation=cv2.INTER_NEAREST) > 0
    result[y:bottom, x:right] = mask[inside]
    return result
