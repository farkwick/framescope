from collections.abc import Mapping

import cv2
import numpy as np
import pytest

from framescope.analyzers.video.depth.model import estimate, preprocess, save_map


class Ramp:
    device = "cpu"
    inputs = ("pixel_values",)
    outputs = ("predicted_depth",)

    def run(self, inputs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        _, _, h, w = inputs["pixel_values"].shape
        return {"predicted_depth": np.tile(np.linspace(0, 4, w, dtype=np.float32), (1, h, 1))}

    def close(self):
        pass


def test_input_and_output(tmp_path):
    rgb = np.full((90, 160, 3), (255, 0, 0), np.uint8)
    x = preprocess(rgb)
    assert x.shape == (1, 3, 294, 518) and x.dtype == np.float32
    assert x[0, :, 0, 0] == pytest.approx(
        [0.515 / 0.229, -0.456 / 0.224, -0.406 / 0.225], abs=1e-5
    )
    assert preprocess(rgb.transpose(1, 0, 2)).shape == (1, 3, 518, 294)
    rgb[:, 80:] = 0
    depth = estimate(Ramp(), rgb)
    assert depth.relative is not None and depth.relative.shape == (90, 160)
    assert depth.relative[0, 0] == 0 and depth.relative[0, -1] == 1
    files = save_map(tmp_path, 5, depth)
    np.testing.assert_array_equal(np.load(tmp_path / files["raw"]), depth.raw)
    png = cv2.imread(str(tmp_path / files["relative"]), cv2.IMREAD_UNCHANGED)
    assert png is not None and png.dtype == np.uint16 and png[0, -1] == 65535
    with pytest.raises(FileExistsError):
        save_map(tmp_path, 5, depth)


def test_flat():
    depth = estimate(Ramp(), np.zeros((32, 32, 3), np.uint8))
    assert depth.relative is None and depth.reason == "flat_input"


def test_bad_prediction():
    class Bad(Ramp):
        def run(self, inputs):
            return {"predicted_depth": np.full((1, 518, 518), np.nan)}

    with pytest.raises(ValueError, match="predicted_depth"):
        estimate(Bad(), np.zeros((32, 32, 3), np.uint8))
