import av
import numpy as np
import pytest

from framescope.analyzers.video.color.scopes import Scopes, source_values
from framescope.pipeline import VideoAnalysis


@pytest.mark.parametrize("bits,fmt", [(8, "yuv420p"), (10, "yuv420p10le"), (12, "yuv420p12be")])
def test_native_range_with_padding(bits, fmt):
    frame = av.VideoFrame(20, 10, fmt)
    frame.color_range = 1
    p = frame.planes[0]
    dtype = np.dtype("u1" if bits == 8 else ">u2" if bits == 12 else "<u2")
    a = np.ndarray((10, 20), dtype=dtype, buffer=p, strides=(p.line_size, dtype.itemsize))
    low, high = 16 << (bits - 8), 235 << (bits - 8)
    a[:] = [low - 1, low, high, high + 1] * 5
    data = source_values(frame)
    assert data["bit_depth"] == bits
    assert data["luma_min"] == low - 1 and data["luma_max"] == high + 1
    assert data["below_range_fraction"] == data["above_range_fraction"] == 0.25
    frame.color_range = 2
    assert source_values(frame)["above_range_fraction"] == 0
    frame.color_range = 0
    assert source_values(frame)["above_range_fraction"] is None


def test_transfer_metadata():
    f = av.VideoFrame(32, 16, "yuv420p10le")
    assert source_values(f)["transfer"] is None
    if not hasattr(f, "color_trc"):
        pytest.skip("Decoder does not expose transfer metadata")
    for code, name in ((16, "PQ"), (18, "HLG"), (1, "BT709")):
        f.color_trc = code
        assert source_values(f)["transfer"] == name


def test_scope_counts_and_axes(make_video):
    _, scope, sample = VideoAnalysis(Scopes).analyze(
        make_video([np.full((64, 96, 3), (255, 0, 0), np.uint8)] * 2)
    )
    assert sample.span and sample.span.start_us == 0
    wave = np.array(scope.data["waveform"])
    rgb = np.array(scope.data["rgb_parade"])
    vec = np.array(scope.data["vectorscope"])
    assert wave.sum() == vec.sum() == rgb[0].sum() == 64 * 96
    assert rgb[0, -1].sum() == rgb[1, 0].sum() == rgb[2, 0].sum() == wave.sum()
    assert wave[13].sum() == wave.sum() and vec[-1, :32].sum() == wave.sum()
