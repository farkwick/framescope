"""Short-gap recovery uses local motion only inside one shot."""

from dataclasses import dataclass
from math import hypot

import numpy as np

from framescope.analyzers.video.objects import Instance, detect
from framescope.analyzers.video.tracking.association import Observation, cost, describe, iou
from framescope.infrastructure.models import Session


@dataclass
class Anchor:
    time_us: int
    observation: Observation
    velocity: tuple[float, float] = (0.0, 0.0)

    @classmethod
    def from_detection(cls, now: int, rgb: np.ndarray, obj: Instance, old: "Anchor | None"):
        current = describe(rgb, obj.mask, obj.category, obj.box, obj.score)
        if old is None or now - old.time_us > 500_000:
            return cls(now, current)
        dt = (now - old.time_us) / 1e6
        u, v = old.observation.center
        x, y = current.center
        vx, vy = old.velocity
        return cls(now, current, (0.5 * (vx + (x - u) / dt), 0.5 * (vy + (y - v) / dt)))

    def recover(self, now: int, rgb: np.ndarray, objects: list[Instance]) -> Instance | None:
        dt = (now - self.time_us) / 1e6
        if not 0 < dt <= 0.65:
            return None
        prev = self.observation
        x, y, w, h = prev.box
        vx, vy = self.velocity
        # Limit extrapolation after a disappearance. Never emit the prediction itself.
        t = min(dt, 0.16)
        predicted = (x + t * vx, y + t * vy, w, h)
        scores = []
        for obj in objects:
            if obj.category != prev.category:
                continue
            obs = describe(rgb, obj.mask, obj.category, obj.box, obj.score)
            similarity = float(obs.appearance @ prev.appearance)
            dx = obs.center[0] - prev.center[0] - t * vx
            dy = obs.center[1] - prev.center[1] - t * vy
            if similarity < 0.52 or hypot(dx, dy) > 0.45 * hypot(w, h) + 0.04 * dt:
                continue
            if iou(predicted, obj.box) < 0.12 and similarity < 0.82:
                continue
            scores.append((cost(predicted, prev.appearance, obs, dt), obj))
        scores.sort(key=lambda pair: pair[0])
        if not scores or scores[0][0] > 0.47:
            return None
        if len(scores) > 1 and scores[1][0] - scores[0][0] < 0.10:
            return None
        return scores[0][1]

    def search_crop(self, now: int, rgb: np.ndarray, session: Session) -> Instance | None:
        """Try one local detection if a small object vanished from the full-frame pass."""
        if not 0 < now - self.time_us <= 650_000:
            return None
        height, width = rgb.shape[:2]
        x, y, w, h = self.observation.box
        size = max(64, round(2.5 * max(w * width, h * height)))
        if size >= min(height, width):
            return None
        left = min(width - size, max(0, round((x + w / 2) * width - size / 2)))
        top = min(height - size, max(0, round((y + h / 2) * height - size / 2)))
        region = np.s_[top : top + size, left : left + size]
        candidates = []
        for obj in detect(session, rgb[region]):
            if obj.category != self.observation.category:
                continue
            mask = np.zeros((height, width), bool)
            mask[region] = obj.mask
            u, v, s, t = obj.box
            box = (
                (left + u * size) / width,
                (top + v * size) / height,
                s * size / width,
                t * size / height,
            )
            candidates.append(Instance(obj.category, obj.score, box, mask))
        return self.recover(now, rgb, candidates)
