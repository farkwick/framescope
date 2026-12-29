"""Depth Anything V2 Small: larger relative disparity means nearer to the viewer."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from framescope.infrastructure.models import Session

MODEL_KEY = "depth-anything-v2-small@4472b736"
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class DepthMap:
    raw: np.ndarray
    relative: np.ndarray | None
    low: float
    high: float
    reason: str | None = None


def preprocess(rgb: np.ndarray) -> np.ndarray:
    """Bound the longer side at 518 and align both dimensions to ViT patches."""
    h, w = rgb.shape[:2]
    if min(h, w) < 14:
        raise ValueError("Depth requires an image of at least 14 x 14 pixels")
    scale = 37 / max(h, w)
    size = (14 * max(1, round(w * scale)), 14 * max(1, round(h * scale)))
    pixels = cv2.resize(rgb, size, interpolation=cv2.INTER_CUBIC)
    tensor = (pixels.astype(np.float32) / 255 - _MEAN) / _STD
    return np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])


def estimate(session: Session, rgb: np.ndarray) -> DepthMap:
    inputs = preprocess(rgb)
    prediction = session.run({"pixel_values": inputs}).get("predicted_depth")
    if (
        prediction is None
        or prediction.shape != (1, *inputs.shape[2:])
        or not np.isfinite(prediction).all()
    ):
        raise ValueError("Invalid predicted_depth tensor")
    h, w = rgb.shape[:2]
    raw = cv2.resize(prediction[0].astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    low, high = map(float, np.percentile(raw, [2, 98]))
    if all(
        high_c - low_c < 5 for low_c, high_c, *_ in (cv2.minMaxLoc(c) for c in cv2.split(rgb))
    ):
        return DepthMap(raw, None, low, high, "flat_input")
    if high - low <= 1e-5 * max(abs(low), abs(high), 1.0):
        return DepthMap(raw, None, low, high, "flat_prediction")
    return DepthMap(raw, np.clip((raw - low) / (high - low), 0, 1), low, high)


def save_map(folder: Path, index: int, depth: DepthMap) -> dict[str, str]:
    """Preserve float predictions and a lossless near-white relative map."""
    stem = f"{index:08d}"
    raw = folder / f"{stem}.npy"
    with raw.open("xb") as stream:
        np.save(stream, depth.raw, allow_pickle=False)
    paths = {"raw": raw.name}
    if depth.relative is not None:
        png = folder / f"{stem}.png"
        ok, encoded = cv2.imencode(".png", np.rint(depth.relative * 65535).astype(np.uint16))
        if not ok:
            raise RuntimeError("Depth PNG encoding failed")
        with png.open("xb") as stream:
            stream.write(encoded.tobytes())
        paths["relative"] = png.name
    return paths
