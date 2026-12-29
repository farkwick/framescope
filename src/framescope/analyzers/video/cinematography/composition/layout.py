from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np
from pydantic import JsonValue


@dataclass(frozen=True)
class Subject:
    center: tuple[float, float]
    bounds: tuple[float, float, float, float]
    area: float
    prominence: float
    label: str

    @property
    def room(self) -> dict[str, float]:
        l, t, r, b = self.bounds
        return {"left": l, "right": 1 - r, "top": t, "bottom": 1 - b}

    def describe(self) -> dict[str, JsonValue]:
        x, y = self.center
        return {
            "center": [x, y],
            "offset": [x - 0.5, y - 0.5],
            "area": self.area,
            "label": self.label,
            "room": {**self.room},
            "prominence": self.prominence,
            "grid_cell": min(2, int(y * 3)) * 3 + min(2, int(x * 3)),
            "edge_contacts": [k for k, v in self.room.items() if v == 0],
        }


def subject(mask: np.ndarray, center: tuple[float, float], rank: float, label: str) -> Subject:
    h, w = mask.shape
    x, y, bw, bh = cv2.boundingRect(mask.view(np.uint8))
    if not bw or not bh:
        raise ValueError("Empty subject mask")
    return Subject(
        center, (x / w, y / h, (x + bw) / w, (y + bh) / h), float(mask.mean()), rank, label
    )


def arrangement(items: list[Subject]) -> dict[str, JsonValue]:
    ranked = sorted(range(len(items)), key=lambda i: -items[i].prominence)
    if not ranked:
        return {"order": [], "center": None, "spread": None, "competition": None}
    total = sum(s.area for s in items)
    x, y = (sum(s.area * s.center[i] for s in items) / total for i in (0, 1))
    spread = sum(s.area * hypot(s.center[0] - x, s.center[1] - y) for s in items) / total
    return {
        "order": [i + 1 for i in ranked],
        "center": [x, y],
        "spread": spread,
        "competition": items[ranked[1]].prominence / items[ranked[0]].prominence
        if len(ranked) > 1 and items[ranked[0]].prominence > 0
        else None,
    }
