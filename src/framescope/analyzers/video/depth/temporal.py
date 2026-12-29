"""Motion-compensated temporal smoothing of relative, never metric, depth."""

import cv2
import numpy as np

from framescope.analyzers.video.motion.flow import shared_flow
from framescope.pipeline import Image


def stabilize(
    previous: Image, current: Image, history: np.ndarray, relative: np.ndarray
) -> tuple[np.ndarray, float]:
    dt = current.span.start_us - previous.span.start_us
    if (
        current.index != previous.index + 1
        or not 0 < dt <= 125_000
        or current.discontinuous_from(previous)
        or min(relative.shape) < 8
    ):
        return relative, 0.0
    # Warp history into current coordinates. Never store reverse flow on older frames.
    back = cv2.calcOpticalFlowFarneback(
        current.gray, previous.gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
    )
    h, w = relative.shape
    y, x = np.indices((h, w), dtype=np.float32)
    x += back[:, :, 0]
    y += back[:, :, 1]
    valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)

    def warp(a: np.ndarray) -> np.ndarray:
        return cv2.remap(a, x, y, cv2.INTER_LINEAR)

    residual = warp(shared_flow(previous, current)) + back
    valid &= np.sum(residual**2, axis=2) < 1.0
    valid &= cv2.absdiff(warp(previous.rgb), current.rgb).max(axis=2) <= 16
    prior = warp(history)
    diff = np.abs(relative - prior)
    valid &= diff < 0.12
    # Keep thin boundaries and disocclusions sharp.
    valid &= cv2.morphologyEx(relative, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) < 0.10
    weight = valid * (0.5 * np.maximum(0, 1 - diff / 0.12))
    return relative + weight * (prior - relative), float(valid.mean())
