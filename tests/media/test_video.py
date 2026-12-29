import pytest

from framescope.media import VideoReader


def test_decode_and_sample(make_video):
    reader = VideoReader(make_video([0, 40, 80, 120, 160]))
    assert [f.pts for f in reader.frames()] == [0, 40, 80, 120, 160]
    assert [f.pts for f in reader.frames(step=2)] == [0, 80, 160]
    assert reader.frame(3).to_ndarray(format="rgb24").mean() == 120
    assert reader.frame(0).pts == 0
    with pytest.raises(IndexError):
        reader.frame(5)
    with pytest.raises(ValueError):
        list(reader.frames(step=0))
    with pytest.raises(ValueError):
        list(VideoReader(reader.source, 9).frames())


def test_bad_input(tmp_path):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"broken")
    with pytest.raises(RuntimeError):
        list(VideoReader(path).frames())


def test_adaptive_sampling(make_video):
    reader = VideoReader(make_video([0, 0, 0, 255, 255, 255, 255]))
    assert [item.span.start_us for item in reader.adaptive(max_gap_us=80000)] == [
        0,
        80000,
        120000,
        200000,
    ]
