"""Window-level proposals, not sample-accurate labels or calibrated probabilities."""

from collections.abc import Iterator

import numpy as np

from framescope.core import Finding, TimeSpan
from framescope.infrastructure.models.acoustic import AudioMatcher
from framescope.media.audio import Block

from ..emotion import MUSIC, VOICE
from ..music.labels import GENRES, INSTRUMENTS

SOURCES = {
    "speech": "a person speaking",
    "music": "instrumental music playing",
    "singing": "a person singing a song",
    "environment": "outdoor ambient sounds",
    "effect": "a short sound effect",
    "other": "background noise",
}
EVENTS = {
    "footsteps": "footsteps on the ground",
    "impact": "an impact or collision",
    "traffic": "traffic and car engines",
    "crowd": "crowd cheering and applause",
    "wind": "wind blowing",
    "water": "rain and water",
    "dog": "a dog barking",
    "click": "repeated clicks or beeps",
    "whoosh": "a whooshing sound",
    "mechanical": "mechanical rattling",
    "other": "other ambient noise",
}


def classify(b: Block, model: AudioMatcher) -> Iterator[Finding]:
    groups = {
        "source": SOURCES,
        "event": EVENTS,
        "instrument": INSTRUMENTS,
        "genre": GENRES,
        "music_affect": MUSIC,
        "vocal_delivery": VOICE,
    }
    prompts = tuple("The sound of " + v for group in groups.values() for v in group.values())
    samples = b.mono(48000)
    step = 3 * 48000
    for start in range(0, len(samples), step):
        wave = samples[start : start + step]
        if len(wave) < 4800 or np.mean(wave**2) < 1e-7:
            continue
        scores = model.scores(wave, prompts)
        if scores.shape != (len(prompts),) or not np.isfinite(scores).all():
            raise ValueError("Invalid audio similarity scores")
        span = TimeSpan(
            start_us=b.start_us + round(start * 1e6 / 48000),
            end_us=min(b.span.end_us, b.start_us + round((start + len(wave)) * 1e6 / 48000)),
        )
        offset = 0
        source = None
        for name, group in groups.items():
            values = scores[offset : offset + len(group)]
            offset += len(group)
            if name == "event" and source not in ("environment", "effect", "other"):
                continue
            if name == "vocal_delivery" and source != "speech":
                continue
            if name in ("instrument", "genre", "music_affect") and source not in (
                "music",
                "singing",
            ):
                continue
            best, second = np.argsort(-values, kind="stable")[:2]
            label = list(group)[best]
            margin = float(values[best] - values[second])
            review = margin < 0.03
            if name == "source":
                source = label
            yield Finding(
                topic="audio.semantic." + name,
                kind="inference",
                span=span,
                data={
                    "label": label,
                    "alternative": list(group)[second],
                    "similarity": round(float(values[best]), 5),
                    "margin": round(margin, 5),
                    "model": model.model,
                    "review": review,
                },
            )
            if name == "source" and review:
                break
