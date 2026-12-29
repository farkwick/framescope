"""RTMPose-m top-down 2D inference, COCO order, source-image pixel coordinates."""

from dataclasses import dataclass

import cv2
import numpy as np

from framescope.infrastructure.models import Session

MODEL_KEY = "rtmpose-m@45e294d0"
NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
MIN_SCORE = 0.3


@dataclass(frozen=True)
class Joint:
    x: float
    y: float
    score: float
    status: str

    @property
    def valid(self) -> bool:
        return self.status == "usable"


def infer(
    session: Session, rgb: np.ndarray, box: tuple[float, float, float, float]
) -> tuple[Joint, ...]:
    h, w = rgb.shape[:2]
    x, y, bw, bh = box
    scale = max(bw * w / 192, bh * h / 256) * 1.25
    if min(bw, bh) <= 0 or not np.isfinite(box).all():
        raise ValueError("Invalid person box")
    left = (x + bw / 2) * w - 96 * scale
    top = (y + bh / 2) * h - 128 * scale
    matrix = np.array([[scale, 0, left], [0, scale, top]], np.float32)
    crop = cv2.warpAffine(
        rgb, matrix, (192, 256), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    )
    tensor = (
        crop.astype(np.float32) - np.array([123.675, 116.28, 103.53], np.float32)
    ) / np.array([58.395, 57.12, 57.375], np.float32)
    outputs = session.run({"input": np.ascontiguousarray(tensor.transpose(2, 0, 1)[None])})
    axes = []
    for name, n in (("simcc_x", 384), ("simcc_y", 512)):
        a = outputs.get(name)
        if a is None or a.shape != (1, 17, n) or not np.isfinite(a).all():
            raise ValueError(f"Invalid RTMPose {name}")
        axes.append(a[0])
    xs, ys = axes
    joints = []
    for u, v in zip(xs, ys, strict=True):
        px = left + int(u.argmax()) * scale / 2
        py = top + int(v.argmax()) * scale / 2
        score = float(min(u.max(), v.max()))
        status = "usable" if score >= MIN_SCORE else "low_score"
        if not (0 <= px < w and 0 <= py < h):
            status = "outside"
        joints.append(Joint(px, py, score, status))
    return tuple(joints)
