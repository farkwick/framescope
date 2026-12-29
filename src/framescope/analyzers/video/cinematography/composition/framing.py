from math import hypot

from pydantic import JsonValue

from framescope.analyzers.video.pose.analysis import Skeleton
from framescope.analyzers.video.pose.model import NAMES
from framescope.analyzers.video.subject_motion.analysis import Step

from .layout import Subject


def framing(item: Subject, step: Step | None, pose: Skeleton | None) -> dict[str, JsonValue]:
    room = item.room
    side = None
    if step and step.state == "moving" and step.velocity:
        vx, vy = step.velocity
        if abs(vx) >= abs(vy):
            side = "right" if vx > 0 else "left"
        else:
            side = "bottom" if vy > 0 else "top"
    data: dict[str, JsonValue] = {"lead_side": side, "lead_room": room[side] if side else None}
    if item.label != "person":
        return data
    data.update(
        {
            "headroom": None,
            "footroom": None,
            "look_side_candidate": None,
            "look_room": None,
            "near_edge_joints": None,
            "outside_joints": None,
        }
    )
    if pose is None:
        return data
    w, h = pose.size
    joints = pose.joints
    data["outside_joints"] = [
        n for n, p in zip(NAMES, joints, strict=True) if p.status == "outside"
    ]
    data["near_edge_joints"] = [
        n
        for i, (n, p) in enumerate(zip(NAMES, joints, strict=True))
        if i >= 5 and p.valid and min(p.x / w, p.y / h, 1 - p.x / w, 1 - p.y / h) < 0.035
    ]
    if any(j.valid for j in joints[:5]):
        data["headroom"] = room["top"]
    if all(j.valid for j in joints[15:17]):
        data["footroom"] = room["bottom"]
    nose, left, right = joints[:3]
    if nose.valid and left.valid and right.valid:
        gap = hypot(left.x - right.x, left.y - right.y)
        delta = nose.x - (left.x + right.x) / 2
        if gap >= 4 and abs(delta) > 0.35 * gap and abs(left.y - right.y) < 0.5 * gap:
            look = "right" if delta > 0 else "left"
            data["look_side_candidate"] = look
            data["look_room"] = room[look]
    return data
