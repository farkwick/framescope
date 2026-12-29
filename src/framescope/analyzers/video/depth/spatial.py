"""Per-frame relative depth bands. These describe image statistics, not object identities."""

import cv2
import numpy as np
from pydantic import JsonValue

from framescope.analyzers.video.saliency.maps import compute
from framescope.pipeline import Image

BANDS = ("far", "middle", "near")


def layers(
    image: Image, previous: Image | None, relative: np.ndarray
) -> tuple[dict[str, JsonValue], np.ndarray, np.ndarray]:
    h, w = relative.shape
    labels = np.digitize(relative, [1 / 3, 2 / 3]).astype(np.uint8)
    # Compare opposite sides of a small neighbourhood to find depth breaks.
    kernel = np.ones((5, 5), np.uint8)
    edges = (cv2.morphologyEx(relative, cv2.MORPH_GRADIENT, kernel) > 0.20).astype(np.uint8)
    maps = compute(image, previous)
    sal = cv2.resize(maps.combined**2, (w, h))
    motion = cv2.resize(maps.motion, (w, h)) if maps.motion is not None else None
    total = float(sal.sum())
    lap = cv2.Laplacian(image.gray, cv2.CV_32F)
    stats: dict[str, JsonValue] = {}
    occupied = 0
    for idx, name in enumerate(BANDS):
        mask = labels == idx
        area = float(mask.mean())
        if not area:
            stats[name] = None
            continue
        occupied += int(area >= 0.05)
        # Exclude depth discontinuities from texture statistics.
        inside = mask & (edges == 0)
        stats[name] = {
            "area_fraction": area,
            "mean_luma": float(image.gray[mask].mean() / 255),
            "mean_rgb": [float(v) for v in cv2.mean(image.rgb, mask.view(np.uint8))[:3]],
            "laplacian_variance": float(lap[inside].var()) if inside.sum() >= 16 else None,
            "saliency_share": float(sal[mask].sum() / total) if total > 0 else None,
            "motion_response": float(motion[mask].mean()) if motion is not None else None,
        }
    center_band = None
    if total > 0:
        m = cv2.moments(maps.combined**2)
        x = min(w - 1, int((m["m10"] / m["m00"] + 0.5) * w / maps.combined.shape[1]))
        y = min(h - 1, int((m["m01"] / m["m00"] + 0.5) * h / maps.combined.shape[0]))
        center_band = BANDS[int(labels[y, x])]
    data: dict[str, JsonValue] = {
        "bands": stats,
        "occupied_bands": occupied,
        "saliency_center_band": center_band,
        "edge_fraction": float(edges.mean()),
        "relative_std": float(relative.std()),
        "grid_nearness": [
            float(v) for v in cv2.resize(relative, (3, 3), interpolation=cv2.INTER_AREA).ravel()
        ],
    }
    return data, labels, edges
