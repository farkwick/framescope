"""Spatial signal measurements in 8-bit analysis coordinates."""

import cv2
import numpy as np

from framescope.pipeline import Image


def _gradients(gray: np.ndarray):
    x = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    y = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return x, y


def _axis(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    xx, yy, xy = float((x * x).mean()), float((y * y).mean()), float((x * y).mean())
    # Least gradient energy is the possible smear axis, modulo 180 degrees.
    return float(np.hypot(xx - yy, 2 * xy) / (xx + yy + 1e-9)), float(
        (np.degrees(np.arctan2(2 * xy, xx - yy)) / 2 + 90) % 180
    )


def measure(image: Image) -> tuple[dict[str, float], list[dict[str, float]]]:
    gray = image.gray
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    x, y = _gradients(gray)
    energy = x * x + y * y
    anisotropy, angle = _axis(x, y)
    coarse = cv2.GaussianBlur(gray, (7, 7), 1.5)
    cx, cy = _gradients(coarse)
    coarse_axis, _ = _axis(cx, cy)
    means = cv2.mean(image.rgb)[:3]
    # Estimate chromatic bias on weakly saturated midtones only.
    spread = np.ptp(image.rgb, axis=2)
    mid = (spread <= 65) & (gray >= 32) & (gray <= 223)
    neutral = cv2.mean(image.rgb, mask=mid.astype(np.uint8))[:3]
    metrics = {
        "luma": image.mean_luma,
        "laplacian_variance": float(lap.var()),
        "tenengrad": float(energy.mean()),
        "coarse_tenengrad": float((cx * cx + cy * cy).mean()),
        "anisotropy": anisotropy,
        "axis_deg": angle,
        "directional_excess": anisotropy - coarse_axis,
        "contrast": float(gray.std()),
        "noise_sigma": float(np.median(np.abs(lap))) / (0.67449 * 20**0.5),
        "black_fraction": float((gray <= 8).mean()),
        "white_fraction": float((gray >= 247).mean()),
        "dark_fraction": float((gray <= 16).mean()),
        "bright_fraction": float((gray >= 245).mean()),
        "crushed_fraction": float((gray <= 4).mean()),
        "clipped_fraction": float((gray >= 251).mean()),
        "midtone_fraction": float(mid.mean()),
        "channel_spread": max(neutral) - min(neutral),
        "red_mean": means[0],
        "green_mean": means[1],
        "blue_mean": means[2],
    }
    grid = []
    for rows in np.array_split(np.arange(gray.shape[0]), min(3, gray.shape[0])):
        for cols in np.array_split(np.arange(gray.shape[1]), min(3, gray.shape[1])):
            area = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
            pixels = gray[area]
            grid.append(
                {
                    "tenengrad": float(energy[area].mean()),
                    "contrast": float(pixels.std()),
                    "laplacian_variance": float(lap[area].var()),
                    "noise_sigma": float(np.median(np.abs(lap[area]))) / (0.67449 * 20**0.5),
                    "crushed_fraction": float((pixels <= 4).mean()),
                    "clipped_fraction": float((pixels >= 251).mean()),
                }
            )
    return metrics, grid
