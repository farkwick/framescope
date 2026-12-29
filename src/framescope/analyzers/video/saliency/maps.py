from dataclasses import dataclass
from math import cos, radians, sin

import cv2
import numpy as np

from framescope.analyzers.video.camera.geometry import shared_estimate
from framescope.analyzers.video.motion.flow import shared_flow
from framescope.pipeline import Image


@dataclass(frozen=True)
class Maps:
    static: np.ndarray
    motion: np.ndarray | None
    combined: np.ndarray
    compensation: str


def _smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(a, (0, 0), sigma)


def _spectrum(gray: np.ndarray) -> np.ndarray:
    spectrum = np.fft.fft2(gray - gray.mean())
    log = np.log(np.maximum(np.abs(spectrum), 1e-5))
    residual = log - cv2.blur(log, (3, 3))
    energy = (
        np.abs(np.fft.ifft2(np.exp(np.clip(residual, -6, 6) + 1j * np.angle(spectrum)))) ** 2
    )
    smoothed = _smooth(energy.astype(np.float32), 3)
    return smoothed / max(float(smoothed.max()), 1e-8)


def _static(rgb: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) / 255
    luma = lab[:, :, 0]
    texture = np.abs(cv2.Laplacian(luma, cv2.CV_32F))
    features = np.dstack((lab, _smooth(texture, 2)))
    response = np.zeros_like(luma)
    for scale in (3, 10, 24):
        difference = np.abs(features - _smooth(features, scale))
        response += (
            difference[:, :, 0]
            + 1.3 * np.hypot(difference[:, :, 1], difference[:, :, 2])
            + 0.45 * difference[:, :, 3]
        )
    response = _smooth(response / 3, 2.4)
    if response.max() < 0.008:
        return np.zeros_like(response)
    weighted = response * (0.85 + 0.3 * _spectrum(luma))
    return np.clip(weighted / max(0.1, float(weighted.max())), 0, 1)


def _motion(prev: Image, current: Image, w: int, h: int) -> tuple[np.ndarray, str]:
    height, width = prev.gray.shape
    flow = cv2.resize(shared_flow(prev, current), (w, h), interpolation=cv2.INTER_AREA)
    y, x = np.indices((h, w), dtype=np.float32)
    sx, sy = width / w, height / h
    xx, yy = (x + 0.5) * sx - width / 2, (y + 0.5) * sy - height / 2
    fit = shared_estimate(prev, current)
    if fit:
        dx, dy, angle, scale, _, _ = fit
        c = cos(radians(angle)) * scale - 1
        s = sin(radians(angle)) * scale
        gx, gy = dx + c * xx - s * yy, dy + s * xx + c * yy
        mode = "similarity"
    else:
        gx, gy = np.median(flow, axis=(0, 1))
        mode = "median"
    # Project residuals into the current frame. Exclude newly exposed borders.
    fx, fy = flow[:, :, 0], flow[:, :, 1]
    px = np.rint(x + fx / sx).astype(int)
    py = np.rint(y + fy / sy).astype(int)
    valid = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    dt = (prev.span.end_us - prev.span.start_us) / 1e6
    speed = np.maximum(np.hypot(fx - gx, fy - gy) - 0.35, 0) / dt
    weights = np.clip(speed / 45, 0, 1)
    result = np.zeros((h, w), np.float32)
    np.maximum.at(result, (py[valid], px[valid]), weights[valid])
    return _smooth(result, 2.2), mode


def compute(image: Image, previous: Image | None) -> Maps:
    key = ("saliency", previous.index if previous else -1)
    if key not in image.pair_cache:
        image.pair_cache[key] = _compute(image, previous)
    result = image.pair_cache[key]
    assert isinstance(result, Maps)
    return result


def _compute(image: Image, previous: Image | None) -> Maps:
    height, width = image.gray.shape
    scale = min(1.0, 192 / max(height, width))
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    static = _static(cv2.resize(image.rgb, (w, h), interpolation=cv2.INTER_AREA))
    if previous is None or image.discontinuous_from(previous) or min(width, height) < 8:
        return Maps(static, None, static, "unavailable")
    # Flat frames cannot support optical flow, even when a cut has low RGB contrast.
    if not static.any():
        return Maps(static, None, static, "flat")
    motion, mode = _motion(previous, image, w, h)
    return Maps(static, motion, np.maximum(static * 0.80, motion), mode)
