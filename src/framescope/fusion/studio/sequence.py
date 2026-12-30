"""Conservative comparisons; never transfer tracking IDs between shots."""

from math import dist
from statistics import median

from framescope.core import TimeSpan

from ..temporal.index import Series
from .profile import Data, number, words


def overlap(a: list, b: list) -> list[str]:
    other = {x.casefold() for x in words(b)}
    return [x for x in words(a) if x.casefold() in other]


def continuity(a: Data, b: Data) -> Data:
    left, right = a["art"], b["art"]
    common_scene = overlap(left["scenes"], right["scenes"])
    setting = overlap(left["setting"], right["setting"])
    subjects = overlap(left["subjects"], right["subjects"])
    objects = overlap(
        [o.get("name") for o in left["objects"]], [o.get("name") for o in right["objects"]]
    )
    people = []
    for i, p in enumerate(a["performance"]["people"]):
        for j, q in enumerate(b["performance"]["people"]):
            match = [k for k in ("clothing", "appearance") if overlap([p.get(k)], [q.get(k)])]
            if not match:
                continue
            people.append(
                {
                    "from_index": i,
                    "to_index": j,
                    "matching_attributes": match,
                    "changes": [
                        k
                        for k in ("pose", "expression", "gaze", "clothing")
                        if words([p.get(k)]) and words([q.get(k)]) and p[k] != q[k]
                    ],
                }
            )
    before, after = a["camera"], b["camera"]
    same_basis = before["basis"] == after["basis"]
    x, y = before["exit"], after["entry"]
    motion = None
    if (
        same_basis
        and x in ("left", "right", "up", "down")
        and y in ("left", "right", "up", "down")
    ):
        motion = (
            "aligned"
            if x == y
            else "reversed"
            if (x in ("left", "right")) == (y in ("left", "right"))
            else "axis_change"
        )
    u, v = before["composition"], after["composition"]
    shift = (
        round(dist(u["last"], v["first"]), 3)
        if u and v and u["last"] and v["first"] and u["basis"] == v["basis"]
        else None
    )

    def delta(k: str):
        p, q = a["lighting"].get(k), b["lighting"].get(k)
        return round(q - p, 4) if number(p) and number(q) else None

    ta, tb = a["color"]["temperature"], b["color"]["temperature"]
    # Only mark scene continuity as supported by multiple cues when independent
    # semantic attributes agree. Similar colors alone are insufficient.
    scene_signals = [
        key
        for key, found in (("scene", common_scene), ("setting", setting), ("objects", objects))
        if found
    ]
    scene_match = bool(common_scene or len(setting) >= 2 or (setting and objects))
    return {
        "scene_support": ("multiple" if len(scene_signals) > 1 else "single")
        if scene_match
        else "insufficient",
        "scene_signals": scene_signals,
        "shared_scenes": common_scene,
        "shared_setting": setting,
        "shared_subjects": subjects,
        "shared_objects": objects,
        "appearance_pairs": people[:8],
        "ambiguous_pairs": len(people) > 1,
        "scene_candidate": scene_match,
        "motion": motion,
        "center_shift": shift,
        "luma_change": delta("luma"),
        "temperature_change": ta != tb if ta and tb else None,
        "shared_actions": overlap(a["performance"]["actions"], b["performance"]["actions"]),
    }


def near(db: dict[str, Series], topic: str, at: int, tolerance: int) -> Data | None:
    span = TimeSpan(start_us=at - tolerance, end_us=at + tolerance + 1)
    row = min(
        (r for r in db[topic].overlap(span) if abs(r.span.start_us - at) <= tolerance),
        key=lambda r: abs(r.span.start_us - at),
        default=None,
    )
    if not row:
        return None
    return {"source": row.ref, "offset_us": row.span.start_us - at}


def cut(a: Data, b: Data, at: int, db: dict[str, Series], tolerance_us: int) -> Data:
    link = continuity(a, b)
    transition = next(
        (
            r
            for r in db["video.transition"].overlap(TimeSpan(start_us=at - 1, end_us=at + 1))
            if r.data.get("boundary_us") == at
        ),
        None,
    )
    beat = near(db, "audio.beat", at, tolerance_us)
    onset = near(db, "audio.onset", at, tolerance_us)
    moment = near(db, "video.action.moment", at, 160000)
    cues = []
    if beat:
        cues.append("near_beat")
    if moment:
        cues.append("near_action")
    if link["motion"] == "aligned":
        cues.append("direction_match")
    if (
        link["center_shift"] is not None
        and link["center_shift"] <= 0.12
        and link["shared_subjects"]
    ):
        cues.append("graphic_match_candidate")
    if link["shared_actions"] and (link["shared_subjects"] or link["appearance_pairs"]):
        cues.append("action_match_candidate")
    if link["temperature_change"] or abs(link["luma_change"] or 0) >= 0.16:
        cues.append("tonal_shift")
    return {
        "from_shot": a["shot"],
        "to_shot": b["shot"],
        "boundary_us": at,
        "transition": transition.data.get("type") if transition else None,
        "transition_source": transition.ref if transition else None,
        "duration_ratio": round(b["duration_us"] / a["duration_us"], 3),
        "continuity": link,
        "editing_candidates": cues,
        "beat": beat,
        "onset": onset,
        "action": moment,
        "sources": [a["sources"]["shot"][0], b["sources"]["shot"][0]],
    }


def sequence(profiles: list[Data], cuts: dict[int, Data]) -> Data:
    typical = median(p["duration_us"] for p in profiles)
    durations = [p["duration_us"] for p in profiles]
    seen: dict[tuple[str, str], int] = {}
    sections = []
    curve = []
    for p in profiles:
        n = p["shot"]
        a = p["activity"]
        ratio = p["duration_us"] / typical
        pace = "fast" if ratio < 0.7 else "held" if ratio > 1.4 else "typical"
        p["pace"] = pace
        # A small set of independent cues, not an emotion probability.
        signals = []
        if len(profiles) >= 3:
            signals.append(1 / (1 + ratio))
        if number(a["moving_fraction"]) and a["motion_coverage"] >= 0.5:
            signals.append(a["moving_fraction"])
        if p["coverage"]["onset_analysis"]:
            signals.append(min(1, a["onsets"] * 250000 / p["duration_us"]))
        energy = round(sum(signals) / len(signals), 3) if len(signals) >= 2 else None
        mood = next(
            (c.get("candidate") for c in p["candidates"] if c.get("aspect") == "mood"), None
        )
        p["energy"] = energy
        curve.append(
            {"shot": n, "energy": energy, "visual_mood": mood, "music_mood": a["music_mood"]}
        )
        keys = [("scene", s) for s in p["art"]["scenes"]]
        keys.extend(
            ("clothing", s)
            for s in words([x.get("clothing") for x in p["performance"]["people"]])
        )
        keys.extend(("prop", s) for s in words([x.get("name") for x in p["art"]["objects"]]))
        p["recurrences"] = [
            {"basis": k, "value": v, "from_shot": seen[k, v]}
            for k, v in keys
            if (k, v) in seen and seen[k, v] < n - 1
        ]
        for key in keys:
            seen[key] = n
        incoming = cuts.get(n)
        if incoming:
            link = incoming["continuity"]
            if link["scene_candidate"]:
                role = "continuation"
            elif any(item["basis"] != "prop" for item in p["recurrences"]):
                role = "return_candidate"
            elif (
                "tonal_shift" in incoming["editing_candidates"] and not link["shared_subjects"]
            ):
                role = "contrast_candidate"
            else:
                role = "undetermined"
        else:
            role = "opening" if n == 1 else "gap"
        p["role"] = role
        if role != "continuation":
            sections.append({"start_shot": n, "basis": role, "end_shot": n})
        else:
            sections[-1]["end_shot"] = n
    return {
        "shots": len(profiles),
        "cuts": len(cuts),
        "median_shot_us": typical,
        "mean_shot_us": round(sum(durations) / len(durations)),
        "sections": sections,
        "curve": curve,
        "style": {
            "temperature_changes": sum(
                c["continuity"]["temperature_change"] is True for c in cuts.values()
            ),
            "temperature_pairs": sum(
                c["continuity"]["temperature_change"] is not None for c in cuts.values()
            ),
            "design_candidates": words(
                [
                    c.get("candidate")
                    for p in profiles
                    for c in p["candidates"]
                    if c.get("aspect") == "design"
                ]
            ),
            "lighting_pairs": sum(
                c["continuity"]["luma_change"] is not None for c in cuts.values()
            ),
        },
        "near_beat_cuts": sum(bool(c["beat"]) for c in cuts.values()),
        "limitations": [
            "Visual similarity does not establish identity.",
            "Energy measures activity, not a person's feelings.",
            "Camera, light, style and narrative interpretations are hypotheses.",
        ],
    }
