"""Online, per-recording anonymous groups for ASR-delimited speech turns."""

import itertools

import numpy as np

from framescope.core import Finding, TimeSpan
from framescope.infrastructure.models.speaker import Embedder
from framescope.media.audio import Block


class Turns:
    def __init__(self, model: Embedder, threshold: float = 0.5):
        self.model = model
        self.threshold = threshold
        self.centers: list[np.ndarray] = []
        self.end: int | None = None

    def analyze(self, b: Block, items: list[Finding]):
        samples = b.mono16()
        for row in items:
            if row.topic != "audio.speech.segment" or not row.span:
                continue
            span = row.span
            words = [
                x.span
                for x in items
                if x.topic == "audio.speech.word"
                and x.span
                and x.data.get("segment_start_us") == span.start_us
            ]
            starts = [span.start_us] + [
                n.start_us
                for w, n in itertools.pairwise(words)
                if n.start_us - w.end_us >= 500000
            ]
            ends = [
                w.end_us
                for w, n in itertools.pairwise(words)
                if n.start_us - w.end_us >= 500000
            ] + [span.end_us]
            for start, end in zip(starts, ends):
                length = end - start
                if length <= 0:
                    continue
                wave = samples[
                    round((start - b.start_us) * 0.016) : round((end - b.start_us) * 0.016)
                ]
                vector = self.model.embedding(wave) if len(wave) >= 12800 else None
                label = None
                if (
                    vector is not None
                    and np.isfinite(vector).all()
                    and np.linalg.norm(vector) > 0
                ):
                    vector = vector / np.linalg.norm(vector)
                    sims = [float(c @ vector / np.linalg.norm(c)) for c in self.centers]
                    if sims and max(sims) >= self.threshold:
                        k = int(np.argmax(sims))
                        self.centers[k] += vector
                    else:
                        k = len(sims)
                        self.centers.append(vector.copy())
                    label = f"SPK_{k + 1:02d}"
                count = sum(start <= w.start_us < end for w in words)
                yield Finding(
                    topic="audio.dialogue.turn",
                    kind="inference",
                    span=TimeSpan(start_us=start, end_us=end),
                    data={
                        "speaker": label,
                        "model": self.model.model,
                        "segment_start_us": span.start_us,
                        "pause_before_us": max(0, start - self.end)
                        if self.end is not None
                        else None,
                        "tokens_per_s": round(count * 1e6 / length, 2) if count else None,
                        "threshold": self.threshold,
                    },
                )
                self.end = end
