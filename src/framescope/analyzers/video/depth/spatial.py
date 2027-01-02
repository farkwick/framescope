"""Per-frame relative depth bands. These describe image statistics, not object identities."""

import cv2
import numpy as np
from pydantic import JsonValue

from framescope.pipeline import Image

BANDS = ("far", "middle", "near")


def layers(
    image: Image, relative: np.ndarray
) -> tuple[dict[str, JsonValue], np.ndarray, np.ndarray]:
    labels = np.digitize(relative, [1 / 3, 2 / 3]).astype(np.uint8)
    # Compare opposite sides of a small neighbourhood to find depth breaks.
    kernel = np.ones((5, 5), np.uint8)
    edges = (cv2.morphologyEx(relative, cv2.MORPH_GRADIENT, kernel) > 0.20).astype(np.uint8)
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
        }
    data: dict[str, JsonValue] = {
        "bands": stats,
        "occupied_bands": occupied,
        "edge_fraction": float(edges.mean()),
        "relative_std": float(relative.std()),
        "grid_nearness": [
            float(v) for v in cv2.resize(relative, (3, 3), interpolation=cv2.INTER_AREA).ravel()
        ],
    }
    return data, labels, edges
