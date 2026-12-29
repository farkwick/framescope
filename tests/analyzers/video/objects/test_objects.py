from functools import partial

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from framescope.analyzers.video.objects import Objects
from framescope.analyzers.video.objects.model import LABELS, decode, preprocess
from framescope.interfaces.cli import app
from framescope.pipeline import VideoAnalysis


def outputs():
    scores = np.full((1, 100, 91), -15, np.float32)
    scores[0, :3, 17] = [5, 4, 3]
    scores[0, 0, 0] = 10
    boxes = np.zeros((1, 100, 4), np.float32)
    boxes[0, :3] = [[0.1, 0.5, 0.4, 1], [0.6, 0.5, 0.6, 1], [0.5, 0.5, 1, 1]]
    masks = np.full((1, 100, 78, 78), -4, np.float32)
    masks[0, 0, 15:30, :18] = 4
    masks[0, 1, 20:60, 15:66] = 4
    return {"pred_logits": masks, "pred_masks": boxes, "pred_boxes": scores}


class Fake:
    device = "cpu"
    inputs = ("input",)
    outputs = ("pred_masks", "pred_boxes", "pred_logits")

    def run(self, inputs):
        return outputs()

    def close(self):
        pass


def test_transform_and_decode():
    x = preprocess(np.full((18, 54, 3), (255, 0, 0), np.uint8))
    assert x.shape == (1, 3, 312, 312) and x.dtype == np.float32
    assert x[0, :, 0, 0] == pytest.approx(
        [0.515 / 0.229, -0.456 / 0.224, -0.406 / 0.225], abs=1e-5
    )
    assert len(LABELS) == 80 and LABELS[90] == "toothbrush"
    a, b = decode(outputs(), 120, 40, 0.5)
    assert a.mask.shape == (40, 120) and a.category == b.category == 17
    assert a.box == pytest.approx((0, 0, 0.3, 1))
    assert (a.mask & b.mask).any()
    assert len(decode(outputs(), 60, 60, 0.99)) == 1
    assert not decode(outputs(), 60, 60, 0.999)


def test_bad_outputs():
    with pytest.raises(ValueError, match="shapes"):
        decode({}, 10, 10, 0.5)
    bad = outputs()
    bad["pred_logits"][0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        decode(bad, 10, 10, 0.5)


def test_masks_and_sampling(make_video, tmp_path):
    folder = tmp_path / "实例"
    path = make_video([0, 0, 255, 255])
    _, summary, first, second = VideoAnalysis(
        partial(Objects, Fake(), directory=folder, details=True)
    ).analyze(path)
    assert summary.data["instance_count"] == 4
    assert first.data["primary_candidate"] == 2 and second.data["frame"] == 2
    items = first.data["instances"]
    assert isinstance(items, list) and isinstance(items[0], dict) and items[0]["contours"]
    assert len(list(folder.glob("*.png"))) == 4
    mask = cv2.imdecode(np.frombuffer((folder / "00000000-001.png").read_bytes(), np.uint8), 0)
    assert mask is not None and mask.shape == (64, 96) and set(np.unique(mask)) == {0, 255}


def test_empty(make_video):
    _, _, result = VideoAnalysis(partial(Objects, Fake(), threshold=0.999)).analyze(
        make_video([0])
    )
    assert result.data["instances"] == [] and result.data["primary_candidate"] is None


def test_args_and_offline(make_video, monkeypatch, tmp_path):
    monkeypatch.setenv("FRAMESCOPE_MODEL_DIR", str(tmp_path / "empty"))
    path = make_video([0])

    def run(*args):
        return CliRunner().invoke(app, ["analyze", str(path), *args])

    assert "not registered" in run("--objects").output
    assert run("--score", "0.4").exit_code == 1
    assert run("--objects", "--score", "1").exit_code == 1
    assert run("--masks-dir", str(tmp_path)).exit_code == 1
    assert (
        "separate"
        in run(
            "--masks-dir", str(tmp_path / "maps"), "--depth-dir", str(tmp_path / "maps")
        ).output
    )


def test_refinement_budget_and_rejection(monkeypatch):
    from framescope.analyzers.video.objects import refinement
    from framescope.analyzers.video.objects.model import Instance

    rgb = np.zeros((120, 120, 3), np.uint8)
    mask = np.zeros((120, 120), bool)
    mask[40:80, 50:70] = True
    base = Instance(17, 0.85, (1 / 3, 1 / 3, 1 / 3, 1 / 3), mask)
    crop = np.zeros((60, 60), bool)
    crop[10:50, 20:39] = True
    candidate = Instance(17, 0.9, base.box, crop)
    items = [base] * 3
    monkeypatch.setattr(refinement, "detect", lambda *_: [candidate])
    assert refinement.refine_sparse(Fake(), rgb, items, 0.5) == 2
    assert items[2] is base and items[0].refinement_iou == pytest.approx(0.95)
    assert items[0].mask.sum() == 760 and items[0].mask[40, 50]
    for detections in [[], [candidate, candidate], [Instance(18, 0.95, base.box, crop)]]:
        monkeypatch.setattr(refinement, "detect", lambda *_, items=detections: items)
        assert refinement.refine(Fake(), rgb, base, 0.5) is base


def test_close_scores_need_review(make_video):
    class Ambiguous(Fake):
        def run(self, inputs):
            out = outputs()
            out["pred_boxes"][0, 0, 18] = 4.8
            return out

    _, _, event = VideoAnalysis(partial(Objects, Ambiguous(), threshold=0.5)).analyze(
        make_video([30])
    )
    entries = event.data["instances"]
    assert isinstance(entries, list) and isinstance(entries[0], dict)
    assert entries[0]["label"] == "cat" and entries[0]["alternative_label"] == "dog"
    assert entries[0]["class_review"]


def test_optional_modes_cli(make_video, monkeypatch, tmp_path):
    monkeypatch.setenv("FRAMESCOPE_MODEL_DIR", str(tmp_path / "empty"))
    path = make_video([30])
    for arg in ["--refine-masks", "--stabilize-depth"]:
        result = CliRunner().invoke(app, ["analyze", str(path), arg])
        assert result.exit_code == 1 and "not registered" in result.output
    result = CliRunner().invoke(
        app, ["analyze", str(path), "--stabilize-depth", "--depth-ms", "500"]
    )
    assert result.exit_code == 1 and "requires --depth-ms 0" in result.output


def test_crop_agreement_counts_original_pixels_outside_crop(monkeypatch):
    from framescope.analyzers.video.objects import refinement
    from framescope.analyzers.video.objects.model import Instance

    rgb = np.zeros((120, 120, 3), np.uint8)
    mask = np.zeros((120, 120), bool)
    mask[40:60, 40:60] = True
    mask[:25, :25] = True
    base = Instance(17, 0.85, (1 / 3, 1 / 3, 1 / 3, 1 / 3), mask)
    crop = mask[30:90, 30:90].copy()
    candidate = Instance(17, 0.9, base.box, crop)
    monkeypatch.setattr(refinement, "detect", lambda *_: [candidate])
    # Crop-only IoU is 1, but full-frame IoU is 400/1025, below the threshold.
    assert refinement.refine(Fake(), rgb, base, 0.5) is base
