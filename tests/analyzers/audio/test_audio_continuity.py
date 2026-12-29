import numpy as np

from framescope.analyzers.audio.rhythm import Rhythm
from framescope.media.audio import Block


def block(times, duration, start=0):
    samples = np.zeros((1, 16000 * duration), np.float32)
    for s in times:
        i = round(s * 16000)
        samples[0, i : i + 100] = np.hanning(100)
    return Block(start, 16000, 0, samples)


def test_local_tempo():
    b = block([*np.arange(0.1, 10, 0.5), *np.arange(10.1, 20, 0.4)], 20)
    result = [x.data for x in Rhythm().push(b) if x.topic == "audio.rhythm"]
    assert [(x["bpm_candidate"], x["beats"]) for x in result] == [(120, 20), (150, 25)]


def test_tail_only_contiguous():
    r = Rhythm()
    for i in range(2):
        list(r.push(block(np.arange(0.1, 30, 0.5), 30, i * 30000000)))
    for start, count in [(60000000, 4), (64000000, 0)]:
        assert next(r.push(block(np.arange(0.1, 2, 0.5), 2, start))).data["beats"] == count


def test_no_invented_beats_across_silence_or_incompatible_tail():
    for times in [[0.1, 0.49, 0.71, 1.52], [1.1, 1.6]]:
        r = Rhythm()
        list(r.push(block(np.arange(0.1, 30, 0.5), 30)))
        data = next(r.push(block(times, 2, 30000000))).data
        assert data["beats"] == 0
