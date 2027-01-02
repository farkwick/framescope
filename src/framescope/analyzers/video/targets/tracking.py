"""Propagate one visible foreground, never across a cut."""

import cv2
import numpy as np

from framescope.analyzers.video.objects import Instance
from framescope.analyzers.video.tracking.association import iou

from .segment import segment

Box = tuple[float, float, float, float]


def bounds(mask: np.ndarray) -> Box:
    h, w = mask.shape
    x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
    return x / w, y / h, (x + width) / w, (y + height) / h


def aligned(box: Box, objects: list[Instance]) -> np.ndarray | None:
    x, y, right, bottom = box
    scores = [iou((x, y, right - x, bottom - y), obj.box) for obj in objects]
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    if not order or scores[order[0]] < 0.55:
        return None
    if len(order) > 1 and scores[order[0]] - scores[order[1]] < 0.12:
        return None
    return objects[order[0]].mask


def advance(
    previous: np.ndarray, rgb: np.ndarray, mask: np.ndarray, objects: list[Instance]
) -> np.ndarray | None:
    if previous.shape != rgb.shape:
        return None
    h, w = mask.shape
    x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
    margin = max(32, max(width, height) // 2)
    left, top = max(0, x - margin), max(0, y - margin)
    region = np.s_[top : y + height + margin, left : x + width + margin]
    rh, rw = mask[region].shape
    scale = min(1.0, 640 / max(rh, rw))
    size = (round(rw * scale), round(rh * scale))
    if min(size) < 8:
        return None

    def gray(frame: np.ndarray) -> np.ndarray:
        return cv2.resize(
            cv2.cvtColor(frame[region], cv2.COLOR_RGB2GRAY), size, interpolation=cv2.INTER_AREA
        )

    # Backward mapping avoids holes in the warped binary mask.
    flow = cv2.calcOpticalFlowFarneback(
        gray(rgb), gray(previous), None, 0.5, 4, 21, 4, 7, 1.5, 0
    )
    field = cv2.resize(flow, (rw, rh))
    field[:, :, 0] *= rw / size[0]
    field[:, :, 1] *= rh / size[1]
    field[:, :, 0] += np.arange(rw, dtype=np.float32)
    field[:, :, 1] += np.arange(rh, dtype=np.float32)[:, None]
    warped = cv2.remap(mask[region].astype(np.uint8), field, None, cv2.INTER_NEAREST)
    if not warped.any():
        return None
    prior = np.zeros_like(mask)
    prior[region] = warped
    x1, y1, x2, y2 = bounds(prior)
    refined = aligned((x1, y1, x2, y2), objects)
    if refined is None:
        dx, dy = max(2 / w, (x2 - x1) * 0.08), max(2 / h, (y2 - y1) * 0.08)
        refined = segment(
            rgb,
            (max(0.0, x1 - dx), max(0.0, y1 - dy), min(1.0, x2 + dx), min(1.0, y2 + dy)),
            prior,
        )
    union = np.count_nonzero(refined | prior)
    if np.count_nonzero(refined & prior) < 0.4 * union:
        return None
    # Reject a stale prior over newly exposed background.
    old, new = previous[mask], rgb[refined]
    delta = np.abs(old.mean(axis=0) - new.mean(axis=0))
    if delta.mean() > 40 or delta.max() > 80:
        return None
    return refined
