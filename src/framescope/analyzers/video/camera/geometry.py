from collections.abc import Iterator
from math import atan2, degrees, hypot
from typing import cast

import cv2
import numpy as np

from framescope.core import Finding
from framescope.pipeline import Image


def estimate(a: np.ndarray, b: np.ndarray, background: np.ndarray | None = None):
    """Fit a similarity transform with sparse LK tracks and RANSAC."""
    if min(a.shape) < 16:
        return None
    points = cv2.goodFeaturesToTrack(a, 300, 0.01, 5, mask=background)
    if points is None or len(points) < 8:
        return None
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    valid = status.ravel() == 1
    src, dst = points[valid].reshape(-1, 2), tracked[valid].reshape(-1, 2)
    if len(src) < 8:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.5
    )
    if matrix is None or inliers is None or inliers.sum() < 6 or inliers.mean() < 0.55:
        return None
    h, w = a.shape
    coverage = cv2.contourArea(cv2.convexHull(src[inliers.ravel() == 1])) / (h * w)
    if coverage < 0.1:
        return None
    scale = hypot(matrix[0, 0], matrix[1, 0])
    if not 0.5 < scale < 2:
        return None
    center = np.array([(w - 1) / 2, (h - 1) / 2])
    dx, dy = matrix[:, :2] @ center + matrix[:, 2] - center
    angle = degrees(atan2(matrix[1, 0], matrix[0, 0]))
    aligned = cv2.warpAffine(a, matrix, (w, h))
    mask = cv2.warpAffine(np.ones_like(a), matrix, (w, h), flags=cv2.INTER_NEAREST)
    residual = cv2.mean(cv2.absdiff(aligned, b), mask=mask)[0] / 255
    return float(dx), float(dy), angle, scale, float(inliers.mean()), residual


Transform = tuple[float, float, float, float, float, float]


def shared_estimate(previous: Image, current: Image) -> Transform | None:
    key = ("camera.similarity", previous.index)
    if key not in current.pair_cache:
        current.pair_cache[key] = estimate(previous.gray, current.gray)
    return cast(Transform | None, current.pair_cache[key])


class Camera:
    def __init__(self, *, per_frame: bool = False):
        self.previous: Image | None = None
        self.velocity: tuple[float, float] | None = None
        self.per_frame = per_frame
        self.details: list[Finding] = []
        self.modes: dict[str, int] = {}
        self.jitter = 0.0
        self.samples = 0

    def push(self, image: Image) -> None:
        prev, self.previous = self.previous, image
        if prev is None:
            return
        cut = image.discontinuous_from(prev)
        fit = None if cut else shared_estimate(prev, image)
        dt = (prev.span.end_us - prev.span.start_us) / 1e6
        if fit is None:
            self.velocity = None
            mode = "discontinuity" if cut else "unknown"
        else:
            dx, dy, angle, scale, inliers, residual = fit
            vx, vy = dx / dt, dy / dt
            if self.velocity is not None:
                self.jitter += hypot(vx - self.velocity[0], vy - self.velocity[1])
                self.samples += 1
            self.velocity = vx, vy
            if abs(scale - 1) > 0.008:
                mode = "expand" if scale > 1 else "contract"
            elif abs(angle) > 0.35:
                mode = "clockwise" if angle > 0 else "counterclockwise"
            elif hypot(dx, dy) < 0.35:
                mode = "stable"
            elif abs(dx) >= abs(dy):
                mode = "right" if dx > 0 else "left"
            else:
                mode = "down" if dy > 0 else "up"
            if self.per_frame:
                self.details.append(
                    Finding(
                        topic="video.camera.transform",
                        kind="observation",
                        span=prev.span,
                        data={
                            "dx_px": dx,
                            "dy_px": dy,
                            "rotation_deg": angle,
                            "scale": scale,
                            "inlier_fraction": inliers,
                            "compensated_error": residual,
                        },
                    )
                )
        self.modes[mode] = self.modes.get(mode, 0) + 1
        if self.per_frame:
            self.details.append(
                Finding(
                    topic="video.camera.pattern",
                    kind="inference",
                    span=prev.span,
                    data={"pattern": mode},
                )
            )

    def finish(self) -> Iterator[Finding]:
        jitter = self.jitter / self.samples if self.samples else None
        yield Finding(
            topic="video.camera",
            kind="observation",
            data={"mean_velocity_change_px_s": jitter, "comparisons": self.samples},
        )
        yield Finding(
            topic="video.camera.patterns",
            kind="inference",
            data={
                "pair_counts": {k: v for k, v in self.modes.items()},
                "shake_candidate": jitter > 25
                if jitter is not None and self.samples >= 3
                else None,
            },
        )
        yield from self.details
