"""Adapter for the pinned RF-DETR Seg Nano ONNX export."""

from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np

from framescope.infrastructure.models import Session

MODEL_KEY = "rf-detr-seg-nano@f888a9d1"
# Sparse COCO category IDs, including the unused slots.
_NAMES = [
    "-",
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "-",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "-",
    "backpack",
    "umbrella",
    "-",
    "-",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "-",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "-",
    "dining table",
    "-",
    "-",
    "toilet",
    "-",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "-",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]
LABELS = {i: name for i, name in enumerate(_NAMES) if name != "-"}
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass(frozen=True)
class Instance:
    category: int
    score: float
    box: tuple[float, float, float, float]
    mask: np.ndarray
    refinement_iou: float | None = None
    refinement_score: float | None = None
    alternative: tuple[int, float] | None = None


def preprocess(rgb: np.ndarray) -> np.ndarray:
    resized = cv2.resize(rgb, (312, 312), interpolation=cv2.INTER_LINEAR)
    x = (resized.astype(np.float32) / 255 - _MEAN) / _STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def decode(
    outputs: Mapping[str, np.ndarray], width: int, height: int, threshold: float
) -> list[Instance]:
    if not 0 < threshold < 1:
        raise ValueError("Expected score threshold between 0 and 1")
    # This conversion has permuted tensor names. Require the exact three shapes.
    arrays = {value.shape: value for value in outputs.values()}
    if len(outputs) != 3 or set(arrays) != {(1, 100, 4), (1, 100, 91), (1, 100, 78, 78)}:
        raise ValueError("Unexpected RF-DETR output shapes")
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise ValueError("Non-finite RF-DETR output")
    boxes = arrays[1, 100, 4][0]
    logits = arrays[1, 100, 91][0]
    masks = arrays[1, 100, 78, 78][0]
    valid = np.array(list(LABELS))
    ranked = np.argsort(-logits[:, valid], axis=1, kind="stable")
    classes = valid[ranked[:, 0]]
    second = valid[ranked[:, 1]]
    scores = 1 / (1 + np.exp(-np.clip(logits[np.arange(100), classes], -60, 60)))
    results: list[Instance] = []
    # One best valid category per DETR query. Preserve overlapping instances.
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < threshold:
            break
        cx, cy, w, h = map(float, boxes[i])
        x1, y1 = max(0.0, cx - w / 2), max(0.0, cy - h / 2)
        x2, y2 = min(1.0, cx + w / 2), min(1.0, cy + h / 2)
        if x2 <= x1 or y2 <= y1:
            continue
        mask = cv2.resize(masks[i], (width, height), interpolation=cv2.INTER_LINEAR) > 0
        if mask.any():
            runner_up = int(second[i])
            confidence = float(1 / (1 + np.exp(-np.clip(logits[i, runner_up], -60, 60))))
            results.append(
                Instance(
                    int(classes[i]),
                    float(scores[i]),
                    (x1, y1, x2 - x1, y2 - y1),
                    mask,
                    alternative=(runner_up, confidence),
                )
            )
    return results


def detect(session: Session, rgb: np.ndarray, threshold: float = 0.5) -> list[Instance]:
    h, w = rgb.shape[:2]
    return decode(session.run({"input": preprocess(rgb)}), w, h, threshold)
