"""Joint temporal decoding for real edits using two local neural models."""

from collections.abc import Iterator
from typing import Any

import numpy as np

from framescope.core import Finding
from framescope.pipeline import Image

from .external import AutoShots, TransNetShots


def boundaries(
    auto: list[tuple[float, float]], trans: list[tuple[float, float]]
) -> list[tuple[int, int, int, float | None]]:
    """Grow gradual spans from corroborated cores. Keep strong hard cuts separate."""
    if len(auto) != len(trans):
        raise ValueError("Incomplete neural scores")
    n = len(auto)
    if not n:
        return []
    a, b = np.asarray(auto).T
    c, d = np.asarray(trans).T
    single = (a + c) / 2
    ramp = (b + d) / 2
    # Single heads indicate the outgoing frame. Protect sharp, isolated
    # peaks from being swallowed by a neighboring weak ramp.
    hard = (
        (single >= 0.65) & (single >= np.r_[0, single[:-1]]) & (single > np.r_[single[1:], 0])
    )
    strong = ramp >= 0.35
    hard &= ~(np.r_[False, strong[:-1]] & np.r_[strong[1:], False])
    blocked = hard | np.r_[False, hard[:-1]]
    active = ((ramp >= 0.08) | (single >= 0.45)) & ~blocked
    active[1:-1] |= active[:-2] & active[2:] & ~blocked[1:-1]
    cuts: list[tuple[int, int, int, float | None]] = []
    for pos in np.flatnonzero(hard[:-1]):
        point = int(pos) + 1
        cuts.append((point, point, point, float(single[pos])))
    for i, j in np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2):
        l, r = int(i), int(j)
        peak = l + int(single[l:r].argmax())
        core = np.flatnonzero(strong[l:r]) + l
        strength = float(ramp[l:r].max())
        if len(core) >= 2 and strength >= 0.50:
            mid = int((core[0] + core[-1] + 1) // 2)
            # Weak outer evidence can refine duration but cannot move the cut.
            left = max(l, int(core[0]) - 5)
            right = min(r - 1, int(core[-1]) + 5)
            cuts.append((mid, left, right, strength))
        elif peak + 1 < n and single[peak] >= 0.45:
            cuts.append((peak + 1, peak + 1, peak + 1, float(single[peak])))
    return sorted(cuts)


class ConsensusShots(AutoShots):
    name = "consensus"
    skip_quiet = True

    def __init__(self, auto: Any, trans: Any):
        super().__init__(auto)
        self.trans = TransNetShots(trans)

    def push(self, image: Image):
        self.trans.push(image)
        super().push(image)

    def finish(self) -> Iterator[Finding]:
        self._flush_scores()
        self.trans._flush_scores()
        yield from self._events(boundaries(self.scores, self.trans.scores))
