from functools import partial

import numpy as np
import pytest
from typer.testing import CliRunner

from framescope.analyzers.video.depth import Depth
from framescope.analyzers.video.depth.spatial import layers
from framescope.core import TimeSpan
from framescope.interfaces.cli import app
from framescope.pipeline import Image, VideoAnalysis


def test_fusion():
    rgb = np.full((60, 90, 3), 50, np.uint8)
    rgb[:, 30:60] = 100
    rgb[:, 60:] = 220
    rgb[20:40, 70:80] = (255, 0, 0)
    frame = Image(0, TimeSpan(start_us=0, end_us=1), rgb)
    data, labels, edges = layers(
        frame,
        None,
        np.repeat(np.arange(3, dtype=np.float32)[None, :] / 2, 30, axis=1).repeat(60, axis=0),
    )
    assert data["occupied_bands"] == 3
    assert labels[0, 0] == 0 and labels[-1, -1] == 2
    assert edges[:, 30].all() and not edges[:, 15].any()
    stats = data["bands"]
    assert isinstance(stats, dict)
    assert all(
        isinstance(r, dict)
        and r["area_fraction"] == pytest.approx(1 / 3)
        and r["motion_response"] is None
        for r in stats.values()
    )


def test_sampling_and_reset(make_video, tmp_path):
    class Fake:
        inputs = ("pixel_values",)
        outputs = ("predicted_depth",)
        device = "cpu"

        def run(self, inputs):
            _, _, h, w = inputs["pixel_values"].shape
            return {"predicted_depth": np.tile(np.linspace(0, 1, w), (1, h, 1))}

        def close(self):
            pass

    fake = Fake()
    a = np.zeros((64, 96, 3), np.uint8)
    a[:, 40:50] = 100
    folder = tmp_path / "maps"
    path = make_video([a, a, a, 255 - a, 255 - a, 255 - a, 128])
    _, summary, *events = VideoAnalysis(
        partial(Depth, fake, interval_us=80000, directory=folder)
    ).analyze(path)
    assert [e.data["frame"] for e in events] == [0, 2, 3, 5, 6]
    assert events[1].data["layout_change"] == 0
    assert "layout_change" not in events[2].data
    assert events[-1].data["reason"] == "flat_input"
    assert summary.data["valid_samples"] == 4
    assert len(list(folder.glob("*.npy"))) == 5 and len(list(folder.glob("*.png"))) == 12


def test_offline_and_existing_folder(tmp_path, monkeypatch, make_video):
    monkeypatch.setenv("FRAMESCOPE_MODEL_DIR", str(tmp_path / "empty"))
    path = make_video([0, 120])
    runner = CliRunner()
    result = runner.invoke(app, ["analyze", str(path), "--depth"])
    assert result.exit_code == 1 and "not registered" in result.output
    result = runner.invoke(app, ["analyze", str(path), "--depth-dir", str(tmp_path)])
    assert result.exit_code == 1 and "new directory" in result.output
