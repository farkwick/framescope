"""Text-conditioned box proposals from the existing local vision provider."""

import json
from typing import Annotated
from urllib.parse import urlsplit

import cv2
import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from framescope.analyzers.video.tracking.association import iou
from framescope.infrastructure.models import Runtime
from framescope.infrastructure.models.runtime import IncompleteVisionOutput

_Coordinate = Annotated[int, Field(strict=True, ge=0, le=1000)]


class _Regions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    boxes: list[Annotated[list[_Coordinate], Field(min_length=4, max_length=4)]]

    def normalized(self) -> list[tuple[float, float, float, float]]:
        boxes = []
        seen = []
        for x1, y1, x2, y2 in self.boxes:
            if x1 >= x2 or y1 >= y2:
                raise ValueError("Target model returned a degenerate or reversed box")
            # Suppress near-identical repetitions only. Distinct overlapping
            # instances must reach the caller for ambiguity handling.
            region = (x1, y1, x2 - x1, y2 - y1)
            if any(iou(region, other) >= 0.97 for other in seen):
                continue
            seen.append(region)
            boxes.append((x1 / 1000, y1 / 1000, x2 / 1000, y2 / 1000))
        return boxes


class Grounder:
    """Propose normalized xyxy boxes in the supplied RGB frame. No identity decisions."""

    def __init__(self, model: str, url: str = "http://127.0.0.1:11434"):
        endpoint = urlsplit(url)
        if (
            endpoint.scheme != "http"
            or endpoint.hostname not in ("127.0.0.1", "localhost")
            or endpoint.username is not None
            or endpoint.path not in ("", "/")
            or endpoint.query
            or endpoint.fragment
            or endpoint.port is None
        ):
            raise ValueError("Expected local Ollama URL http://127.0.0.1:PORT")
        self.session = Runtime().vision(model, port=endpoint.port)

    def __call__(
        self, rgb: NDArray[np.uint8], query: str
    ) -> list[tuple[float, float, float, float]]:
        if not query.strip():
            raise ValueError("Target description cannot be empty")
        if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size or rgb.dtype != np.uint8:
            raise ValueError("Expected a nonempty RGB uint8 frame")
        scale = 1024 / max(rgb.shape[:2])
        if scale < 1:
            h, w = rgb.shape[:2]
            size = max(1, round(w * scale)), max(1, round(h * scale))
            frame = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        else:
            frame = rgb
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("Could not encode target frame")
        prompt = (
            "Locate every visible instance matching this description: "
            + json.dumps(query.strip(), ensure_ascii=False)
            + '. Return JSON {"boxes":[[x1,y1,x2,y2], ...]}. Use one tight bounding box '
            "per match, top-left then bottom-right, integer coordinates normalized to "
            '0-1000. If no match is visible return {"boxes":[]}.'
        )

        def request(instruction: str) -> list[tuple[float, float, float, float]]:
            text = self.session.generate(
                [encoded.tobytes()], instruction, _Regions.model_json_schema()
            )
            return _Regions.model_validate_json(text).normalized()

        try:
            return request(prompt)
        except (IncompleteVisionOutput, ValueError):
            # Change the prompt on the single retry. Repeating a deterministic
            # malformed generation verbatim would stall the whole analysis.
            return request(
                prompt + " Output compact JSON only. No duplicates. Require x1<x2 and y1<y2."
            )
