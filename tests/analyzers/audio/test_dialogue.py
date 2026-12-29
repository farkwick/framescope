import numpy as np

from framescope.analyzers.audio.dialogue import Turns
from framescope.core import Finding, TimeSpan
from framescope.media.audio import Block


class Fake:
    model = "test"

    def embedding(self, mono16):
        return np.array([1.0, np.sign(mono16[0])])


def test_anonymous_turns():
    b = Block(1000000, 16000, 0, np.repeat([[1.0, -1.0, 1.0]], 16000, axis=1))
    items = [
        Finding(
            topic="audio.speech.segment",
            kind="inference",
            span=TimeSpan(start_us=i * 1000000, end_us=(i + 1) * 1000000),
            data={},
        )
        for i in [1, 2, 3]
    ]
    result = list(Turns(Fake()).analyze(b, items))
    assert [x.data["speaker"] for x in result] == ["SPK_01", "SPK_02", "SPK_01"]
