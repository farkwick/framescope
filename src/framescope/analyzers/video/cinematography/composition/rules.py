"""Geometric candidates only. Scores describe proximity, not aesthetics."""

from math import atan2, degrees, hypot

import cv2
import numpy as np
from pydantic import JsonValue

from .layout import Subject


def lines(gray: np.ndarray) -> list[tuple[float, float, float, float]]:
    h, w = gray.shape
    if min(h, w) < 16:
        return []
    segments = cv2.HoughLinesP(
        cv2.Canny(gray, 60, 150),
        1,
        np.pi / 180,
        threshold=max(12, round(min(w, h) * 0.10)),
        minLineLength=min(w, h) * 0.22,
        maxLineGap=4,
    )
    if segments is None:
        return []
    return [
        (float(x / w), float(y / h), float(u / w), float(v / h))
        for x, y, u, v in segments.reshape(-1, 4)[:80].tolist()
    ]


def symmetry(gray: np.ndarray) -> dict[str, JsonValue]:
    small = cv2.resize(gray, (96, 54), interpolation=cv2.INTER_AREA).astype(np.float32)
    small -= small.mean()
    norm = float(np.sum(small**2))

    def score(mirror: np.ndarray) -> float | None:
        if norm < small.size * 25:
            return None
        return max(0.0, min(1.0, float((small * mirror).sum()) / norm))

    return {"left_right": score(small[:, ::-1]), "top_bottom": score(small[::-1])}


def rules(
    gray: np.ndarray,
    response: np.ndarray,
    occupied: np.ndarray,
    items: list[Subject],
    primary: int | None,
) -> dict[str, JsonValue]:
    sym = symmetry(gray)
    segments = lines(gray)
    tags: list[JsonValue] = []
    if any(isinstance(v, float) and v >= 0.8 for v in sym.values()):
        tags.append("symmetry")
    data: dict[str, JsonValue] = {"symmetry": sym, "candidates": tags}
    if primary is None:
        return data
    main = items[primary]
    x, y = main.center
    tx, ty = (1 / 3 if a < 0.5 else 2 / 3 for a in (x, y))
    center_distance = hypot(x - 0.5, y - 0.5)
    third_distance = hypot(x - tx, y - ty)
    data.update(
        {
            "center_distance": center_distance,
            "thirds_distance": third_distance,
            "thirds_anchor": [tx, ty],
            "thirds_line_distance": min(abs(x - tx), abs(y - ty)),
        }
    )
    if center_distance <= 0.08:
        tags.append("center")
    if third_distance <= 0.08:
        tags.append("thirds_intersection")
    elif min(abs(x - tx), abs(y - ty)) <= 0.04:
        tags.append("thirds_line")
    # Largest contiguous quiet region on a low-resolution grid, excluding all masks.
    masses = cv2.resize(response, (24, 16), interpolation=cv2.INTER_AREA)
    blocked = cv2.resize(occupied.astype(np.float32), (24, 16), interpolation=cv2.INTER_AREA)
    quiet = (blocked < 0.01) & (masses < max(1e-7, float(masses.mean()) * 0.35))
    n, _, stats, _ = cv2.connectedComponentsWithStats(quiet.astype(np.uint8), connectivity=4)
    negative = float(stats[1:, cv2.CC_STAT_AREA].max()) / quiet.size if n > 1 else 0.0
    data["quiet_fraction"] = negative
    if negative >= 0.35 and main.area <= 0.35 and response.max() > 0:
        tags.append("negative_space")
    l, t, r, b = main.bounds
    sides = set()
    leads: list[JsonValue] = []
    angles = []
    diagonal = 0.0
    total = 0.0
    for ax, ay, bx, by in segments:
        dx, dy = bx - ax, by - ay
        length = hypot(dx, dy)
        if length < 0.12:
            continue
        angle = degrees(atan2(dy, dx)) % 180
        total += length
        if abs(angle - 45) < 15 or abs(angle - 135) < 15:
            diagonal += length
        if abs(dx) < 0.12 * abs(dy) and min(ay, by) < y < max(ay, by):
            if max(ax, bx) < l:
                sides.add("left")
            if min(ax, bx) > r:
                sides.add("right")
        if abs(dy) < 0.12 * abs(dx) and min(ax, bx) < x < max(ax, bx):
            if max(ay, by) < t:
                sides.add("top")
            if min(ay, by) > b:
                sides.add("bottom")
        projection = ((x - ax) * dx + (y - ay) * dy) / length**2
        distance = abs(dx * (y - ay) - dy * (x - ax)) / length
        if (
            distance < 0.055
            and (projection < 0 or projection > 1)
            and min(hypot(x - ax, y - ay), hypot(x - bx, y - by)) < 0.3
            and all(min(abs(angle - a), 180 - abs(angle - a)) > 18 for a in angles)
        ):
            leads.append([ax, ay, bx, by])
            angles.append(angle)
    pair = sorted(items, key=lambda s: -s.prominence)[:2]
    diagonal_pair = False
    if len(pair) == 2:
        u, v = pair[1].center
        diagonal_pair = (
            hypot(u - x, v - y) > 0.25 and abs(degrees(atan2(abs(v - y), abs(u - x))) - 45) < 15
        )
    if diagonal_pair or (total >= 0.5 and diagonal / total > 0.5):
        tags.append("diagonal")
    if len(leads) >= 2:
        tags.append("leading_lines")
    if len(sides) >= 3:
        tags.append("frame_within_frame")
    data.update(
        {
            "diagonal_pair": diagonal_pair,
            "diagonal_share": diagonal / total if total else None,
            "leading_segments": leads,
            "frame_sides": sorted(sides),
        }
    )
    return data
