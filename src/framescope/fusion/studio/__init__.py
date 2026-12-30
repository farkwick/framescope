"""Offline cinematic analysis derived from versioned FrameScope findings."""

from itertools import pairwise

from framescope.core import Analysis, Finding, Report

from .profile import Data, index, number, profile
from .sequence import cut, sequence

SIDES = {"left": "左侧", "right": "右侧", "top": "上方", "bottom": "下方", "balanced": "较均衡"}
SCALES = {
    "wide": "远景",
    "full": "全景",
    "medium": "中景",
    "close": "近景",
    "extreme_close": "特写",
}
MOVES = {
    "push_in": "推近",
    "pull_out": "拉远",
    "horizontal": "水平运动",
    "vertical": "垂直运动",
    "fixed": "固定",
    "roll": "滚转",
    "stable": "稳定",
    "expand": "放大",
    "contract": "缩小",
    "left": "左移",
    "right": "右移",
    "up": "上移",
    "down": "下移",
    "clockwise": "顺时针旋转",
    "counterclockwise": "逆时针旋转",
}


def notes(p: Data, incoming: Data | None) -> list[Data]:
    items = []

    def add(area: str, text: str, *groups: str) -> None:
        refs = [r for g in groups for r in p["sources"].get(g, [])]
        items.append({"area": area, "text": text, "sources": refs})

    camera = p["camera"]
    if camera["scale"] in SCALES:
        add("摄影", f"以{SCALES[camera['scale']]}为构图参考，先匹配主体占画比例。", "camera")
    mode = camera["mode"]
    if mode in MOVES:
        basis = "画面整体运动" if camera["basis"] == "image_pattern" else "运镜候选"
        add("运动", f"{basis}为{MOVES[mode]}，复拍时对照背景位移。", "camera")
    comp = camera["composition"]
    if comp:
        basis = "主体面积重心" if comp["basis"] == "subjects" else "视觉显著中心"
        add(
            "构图",
            f"{basis}平均位于画宽 {comp['center'][0]:.0%}、画高 {comp['center'][1]:.0%} 处。",
            "composition",
        )
    light = p["lighting"]
    if light:
        side = light["brighter_region"]
        text = "画面各侧亮度接近" if side == "balanced" else f"画面{SIDES[side]}较亮"
        add("光影", text + "，先匹配亮度分布，再检查阴影与反光。", "lighting")
    palette = p["color"]["palette"]
    if palette:
        add("调色", "用主色 " + "、".join(palette[:3]) + " 对照画面配色。", "color")
    if p["art"]["setting"]:
        add("美术", "置景参考为" + "、".join(p["art"]["setting"][:3]) + "。", "visual")
    if incoming:
        link = incoming["continuity"]
        checks = []
        if link["motion"] == "reversed":
            checks.append("检查切点前后的反向运动")
        if number(link["center_shift"]) and link["center_shift"] > 0.35:
            checks.append("检查视觉重心跳变")
        if abs(link["luma_change"] or 0) > 0.16:
            checks.append("核对亮度跳变")
        if link["appearance_pairs"]:
            checks.append("对照人物外观与服装，不确认身份")
        if checks:
            items.append(
                {
                    "area": "衔接",
                    "text": "，".join(checks) + "。",
                    "sources": incoming["sources"],
                }
            )
    return items


class Studio:
    name = "studio.analysis"
    version = "1"

    def __init__(self, tolerance_us: int = 120000):
        if tolerance_us < 0:
            raise ValueError("Expected non-negative beat tolerance")
        self.tolerance_us = tolerance_us

    def fuse(self, report: Report) -> Report:
        base = tuple(a for a in report.analyses if a.analyzer != self.name)
        db = index(report.model_copy(update={"analyses": base}))
        shots = db["video.shot"].rows
        if not shots:
            raise ValueError("Studio requires video.shot findings")
        profiles = [profile(s, i, db) for i, s in enumerate(shots, 1)]
        cuts = {}
        for n, (left, right) in enumerate(pairwise(shots), 2):
            if left.span.end_us > right.span.start_us:
                raise ValueError("Overlapping video shots")
            if left.span.end_us == right.span.start_us:
                cuts[n] = cut(
                    profiles[n - 2], profiles[n - 1], right.span.start_us, db, self.tolerance_us
                )
        summary = sequence(profiles, cuts)
        summary["audio_tolerance_us"] = self.tolerance_us
        rows = []
        for n, (shot, p) in enumerate(zip(shots, profiles, strict=True), 1):
            incoming = cuts.get(n)
            p["production_notes"] = notes(p, incoming)
            if incoming:
                rows.append(
                    Finding(topic="studio.cut", kind="inference", span=shot.span, data=incoming)
                )
            rows.append(Finding(topic="studio.shot", kind="inference", span=shot.span, data=p))
        rows.append(Finding(topic="studio.summary", kind="inference", data=summary))
        layer = Analysis(analyzer=self.name, version=self.version, findings=tuple(rows))
        return report.model_copy(update={"analyses": (*base, layer)})
