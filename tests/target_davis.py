"""Opt-in local regression: python -m pytest tests/target_davis.py -qs

Requires the local DAVIS cache, matching field15 clips and verified RF-DETR weights.
Only the initial box is supplied. Missing predictions count as zero, not skipped.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from framescope.analyzers.video.objects import MODEL_KEY
from framescope.analyzers.video.targets import Target
from framescope.analyzers.video.targets.tracking import bounds
from framescope.infrastructure.models import Runtime


def labels(path: Path) -> np.ndarray:
    # These five sequences use the first three foreground DAVIS palette entries.
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    return image[:, :, 2] // 128 + 2 * (image[:, :, 1] // 128)


@pytest.mark.parametrize(
    "clip,identity,min_iou,min_hits",
    [
        ("bmx-trees", 1, 0.35, 10),
        ("bmx-trees", 2, 0.68, 60),
        ("dogs-jump", 1, 0.78, 55),
        ("dogs-jump", 2, 0.85, 62),
        ("dogs-jump", 3, 0.76, 56),
        ("libby", 1, 0.74, 44),
        ("drift-chicane", 1, 0.81, 48),
        ("car-shadow", 1, 0.92, 40),
    ],
)
def test_target_davis(tmp_path, clip, identity, min_iou, min_hits):
    annotations = Path("output/davis-cache") / clip
    source = Path("output/field15") / clip / "source.mp4"
    dest = tmp_path / "masks"
    box = bounds(labels(annotations / "00000.png") == identity)
    scores = []
    with Runtime().open(MODEL_KEY, device="cpu") as session:
        target = Target(detector=session, box=box, directory=dest, refine_masks=True)
        for finding in target.analyze(source):
            if finding.topic != "video.target.frame":
                continue
            assert finding.data["frame"] == len(scores)
            gt = labels(annotations / f"{len(scores):05}.png")
            truth = gt == identity
            assert truth.any()
            name = finding.data.get("mask")
            if not isinstance(name, str):
                scores.append(0.0)
                continue
            raw = np.frombuffer((dest / name).read_bytes(), np.uint8)
            decoded = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
            assert decoded is not None and decoded.shape == truth.shape
            mask = decoded > 0
            value = float((mask & truth).sum() / (mask | truth).sum())
            for rival in np.unique(gt[mask]):
                if rival and rival != identity:
                    other = gt == rival
                    assert (other & mask).sum() / (other | mask).sum() <= max(0.3, value)
            scores.append(value)
    hits = sum(x >= 0.5 for x in scores)
    assert len(scores) == len(list(annotations.glob("*.png")))
    print(clip, identity, len(scores), hits, float(np.mean(scores)))
    assert np.mean(scores) >= min_iou and hits >= min_hits
