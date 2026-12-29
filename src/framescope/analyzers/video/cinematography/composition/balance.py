import cv2
import numpy as np
from pydantic import JsonValue


def balance(
    response: np.ndarray, occupied: np.ndarray, primary: tuple[float, float] | None
) -> dict[str, JsonValue]:
    h, w = response.shape
    total = float(response.sum(dtype=np.float64))
    result: dict[str, JsonValue] = {
        "geometric_center": [0.5, 0.5],
        "visual_center": None,
        "left": None,
        "right": None,
        "top": None,
        "bottom": None,
        "distance_to_primary": None,
        "outside_subject_share": None,
        "peak_competition": None,
    }
    if total <= 1e-9:
        return result
    m = cv2.moments(response)
    x = (m["m10"] / total + 0.5) / w
    y = (m["m01"] / total + 0.5) / h

    # Share the middle row/column equally on odd-sized inputs.
    def half(a: np.ndarray) -> float:
        n = len(a) // 2
        middle = 0.5 * a[n].sum(dtype=np.float64) if len(a) % 2 else 0
        return float((a[:n].sum(dtype=np.float64) + middle) / total)

    left, top = half(response.T), half(response)
    small = cv2.resize(response, (96, 54), interpolation=cv2.INTER_AREA)
    _, labels = cv2.connectedComponents((small >= 0.25 * small.max()).astype(np.uint8))
    masses = np.sort(
        np.bincount(labels.ravel().astype(np.int32, copy=False), weights=small.ravel())[1:]
    )
    result.update(
        {
            "visual_center": [x, y],
            "left": left,
            "right": 1 - left,
            "top": top,
            "bottom": 1 - top,
            "distance_to_primary": float(np.hypot(x - primary[0], y - primary[1]))
            if primary
            else None,
            "outside_subject_share": float(response[~occupied].sum(dtype=np.float64) / total)
            if primary
            else None,
            "peak_competition": float(masses[-2] / masses[-1]) if len(masses) > 1 else 0.0,
        }
    )
    return result
