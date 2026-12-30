from collections.abc import Iterator
from math import atan2, degrees, hypot, log
from struct import Struct
from typing import cast

import cv2
import numpy as np

from framescope.core import Finding, TimeSpan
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
    if matrix is None or inliers is None or inliers.sum() < 6:
        return None
    if inliers.mean() < 0.55:
        # Retry marginal fits on broadly supported, cycle-consistent LK tracks.
        # Never rescue a tiny moving patch by discarding most of the image.
        if len(src) < 24 or inliers.mean() < 0.4:
            return None
        back, ok, _ = cv2.calcOpticalFlowPyrLK(b, a, dst.reshape(-1, 1, 2), None)
        reliable = (ok.ravel() == 1) & (np.linalg.norm(back.reshape(-1, 2) - src, axis=1) < 1)
        if reliable.mean() < 0.75:
            return None
        src, dst = src[reliable], dst[reliable]
        matrix, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.5
        )
        if matrix is None or inliers is None or inliers.mean() < 0.6:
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


# Two source timestamps, discontinuity flag, fit presence and six doubles.
_PENDING = Struct("=qq??6d")


class Camera:
    def __init__(self, *, per_frame: bool = False):
        self.previous: Image | None = None
        self.velocity: tuple[float, float] | None = None
        self.per_frame = per_frame
        self.details: list[Finding] = []
        self.modes: dict[str, int] = {}
        self.jitter = 0.0
        self.samples = 0
        self.shots: list[TimeSpan] | None = None
        self.pending = bytearray()

    def bind_shots(self, spans: list[TimeSpan]) -> None:
        self.shots = spans

    def push(self, image: Image) -> None:
        prev, self.previous = self.previous, image
        if prev is None:
            return
        cut = image.discontinuous_from(prev)
        fit = None if cut else shared_estimate(prev, image)
        if self.shots is None:
            self._record(prev.span, cut, fit)
        else:
            # Keep measurements only. Offline shot boundaries arrive at finish.
            self.pending.extend(
                _PENDING.pack(
                    prev.span.start_us,
                    prev.span.end_us,
                    cut,
                    fit is not None,
                    *(fit or (0.0,) * 6),
                )
            )

    def _record(self, span: TimeSpan, cut: bool, fit: Transform | None) -> None:
        dt = (span.end_us - span.start_us) / 1e6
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
            if abs(log(scale) / dt) > 0.20:
                mode = "expand" if scale > 1 else "contract"
            elif abs(angle / dt) > 8.75:
                mode = "clockwise" if angle > 0 else "counterclockwise"
            elif hypot(vx, vy) < 8.75:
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
                        span=span,
                        data={
                            "dx_px": dx,
                            "dy_px": dy,
                            "rotation_deg": angle,
                            "scale": scale,
                            "vx_px_s": vx,
                            "vy_px_s": vy,
                            "rotation_deg_s": angle / dt,
                            "log_scale_s": log(scale) / dt,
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
                    span=span,
                    data={"pattern": mode},
                )
            )

    def finish(self) -> Iterator[Finding]:
        if self.shots is not None:
            boundaries = {s.start_us for s in self.shots[1:]}
            for start, end, cut, valid, *values in _PENDING.iter_unpack(self.pending):
                discontinuity = cut or end in boundaries
                fit = cast(Transform, tuple(values)) if valid and not discontinuity else None
                self._record(TimeSpan(start_us=start, end_us=end), discontinuity, fit)
            self.pending.clear()
        eligible = sum(self.modes.values()) - self.modes.get("discontinuity", 0)
        measured = eligible - self.modes.get("unknown", 0)
        jitter = self.jitter / self.samples if self.samples else None
        yield Finding(
            topic="video.camera",
            kind="observation",
            data={
                "mean_velocity_change_px_s": jitter,
                "comparisons": self.samples,
                "measured_pairs": measured,
                "eligible_pairs": eligible,
                "fit_fraction": measured / eligible if eligible else None,
            },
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
