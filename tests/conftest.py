from fractions import Fraction

import av
import numpy as np
import pytest


@pytest.fixture
def make_video(tmp_path):
    def make(values, times=None):
        path = tmp_path / f"测试 clip {len(list(tmp_path.glob('*.mkv')))}.mkv"
        base = Fraction(1, 1000)
        with av.open(str(path), "w") as out:
            stream = out.add_stream("ffv1", rate=25)
            (
                stream.codec_context.width,
                stream.codec_context.height,
                stream.codec_context.pix_fmt,
            ) = 96, 64, "bgr0"
            stream.codec_context.time_base = base
            for i, value in enumerate(values):
                pixels = np.broadcast_to(np.asarray(value, dtype=np.uint8), (64, 96, 3)).copy()
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts = times[i] if times is not None else i * 40
                frame.time_base = base
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        return path

    return make
