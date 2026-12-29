"""Local pulse candidates from signal attacks. Do not infer bars or song structure."""

import itertools
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from framescope.core import Finding, TimeSpan
from framescope.media.audio import Block


@dataclass(frozen=True)
class Attack:
    time: int
    strength: float


def attacks(b: Block) -> list[Attack]:
    # Positive spectral change on overlapping 20 ms windows. Combine channel
    # magnitudes after the transform so opposite polarities cannot cancel.
    hop = max(2, round(b.rate * 0.01))
    a = np.pad(b.samples, ((0, 0), (hop, 2 * hop)))
    windows = np.lib.stride_tricks.sliding_window_view(a, 2 * hop, axis=1)[:, ::hop, :]
    weight = np.hanning(2 * hop).astype(np.float32)
    flux = np.zeros(windows.shape[1])
    for channel in windows:
        spec = np.abs(np.fft.rfft(channel * weight, axis=-1)) / hop
        delta = np.diff(np.log1p(100 * spec), axis=0, prepend=0)
        flux += np.maximum(delta, 0).sum(axis=1)
    top = float(flux.max())
    if top < 0.01:
        return []
    local = np.lib.stride_tricks.sliding_window_view(np.pad(flux, 10), 21)
    threshold = np.median(local, axis=1) * 1.8 + 0.06 * top
    found: list[Attack] = []
    for pos in np.flatnonzero((flux >= threshold) & (flux == local[:, 8:13].max(axis=1))):
        i = int(pos)
        if i * hop >= b.samples.shape[1]:
            continue
        attack = Attack(b.time(i * hop), float(flux[i] / top))
        if found and attack.time - found[-1].time < 70000:
            if attack.strength > found[-1].strength:
                found[-1] = attack
        else:
            found.append(attack)
    return found


def pulse(events: list[Attack]) -> tuple[float | None, list[Attack]]:
    if len(events) < 6:
        return None, []
    times = np.array([e.time for e in events])
    weights = np.array([e.strength for e in events])
    periods = []
    for lag in range(1, min(5, len(events))):
        delta = times[lag:] - times[:-lag]
        periods.extend(delta[(delta >= 325000) & (delta <= 1010000)].tolist())
    if not periods:
        return None, []
    # Vote for observed intervals, then fit an onset-supported phase.
    intervals = np.array(periods)
    counts = np.bincount(np.rint(intervals / 10000).astype(int), minlength=102)
    best = 0.0
    chosen: list[Attack] = []
    tempo = None
    for tick in np.argsort(-np.convolve(counts, [1, 2, 1], mode="same"))[:6]:
        period = int(tick) * 10000
        if not 330000 <= period <= 1000000:
            continue
        nearby = intervals[np.abs(intervals - period) <= 15000]
        if not len(nearby):
            continue
        seed = float(nearby.mean())
        for idx in np.argsort(-weights)[:8]:
            grid = np.rint((times - times[idx]) / seed)
            mask = np.abs(times - times[idx] - grid * seed) <= 35000
            if mask.sum() < 6:
                continue
            step, origin = np.polyfit(grid[mask], times[mask], 1)
            if not 320000 < step < 1020000:
                continue
            grid = np.rint((times - origin) / step)
            mask = np.abs(times - origin - grid * step) <= 35000
            selected = np.flatnonzero(mask)
            if len(selected) < 6:
                continue
            coverage = len(selected) / (grid[selected[-1]] - grid[selected[0]] + 1)
            score = float(weights[mask].sum() / weights.sum() * coverage)
            if coverage >= 0.75 and score >= 0.42 and score > best:
                best = score
                tempo = round(60e6 / float(step), 2)
                chosen = [events[int(i)] for i in selected]
    return tempo, chosen


def boundaries(events: list[Attack]) -> list[int]:
    """Require sustained, regular intervals on both sides of a tempo change."""
    gaps = np.diff([x.time for x in events])
    cuts = [0]
    for i in range(5, len(gaps) - 4):
        if i - cuts[-1] < 6 or len(events) - i < 6:
            continue
        left, right = gaps[i - 5 : i], gaps[i : i + 5]
        x, y = float(np.median(left)), float(np.median(right))
        if min(x, y) < 320000 or max(x, y) > 1020000 or abs(x - y) < 0.08 * max(x, y):
            continue
        if max(abs(left - x)) <= 35000 and max(abs(right - y)) <= 35000:
            cuts.append(i)
    return cuts + [len(events)]


class Rhythm:
    def __init__(self):
        self.tail: list[Attack] = []
        self.end: int | None = None
        self.padding: np.ndarray | None = None

    def push(self, b: Block) -> Iterator[Finding]:
        if self.end != b.start_us:
            self.tail = []
            self.padding = None
        # Keep a short spectral history to avoid creating an onset at a block edge.
        pad = self.padding
        if pad is not None:
            joined = Block(
                b.time(-pad.shape[1]),
                b.rate,
                b.stream,
                np.concatenate((pad, b.samples), axis=1),
            )
            events = [e for e in attacks(joined) if e.time >= b.start_us]
        else:
            events = attacks(b)
        self.padding = b.samples[:, -max(2, round(b.rate * 0.15)) :].copy()
        self.end = b.span.end_us
        if self.tail and events and events[0].time - self.tail[-1].time < 70000:
            events.pop(0)
        cuts = boundaries(events)
        for i, j in itertools.pairwise(cuts):
            part = events[i:j]
            start = b.start_us if not i else part[0].time
            end = self.end if j == len(events) else events[j].time
            bpm, beats = pulse(part)
            if i == 0 and 0 < len(part) < 6 and self.tail:
                old, _ = pulse(self.tail)
                if old and part[0].time - self.tail[-1].time <= 1.5 * 60e6 / old:
                    candidate, grid = pulse(self.tail + part)
                    linked = [e for e in grid if e.time >= start]
                    if (
                        len(linked) == len(part)
                        and candidate
                        and abs(candidate - old) < old * 0.04
                    ):
                        bpm, beats = candidate, linked
            yield Finding(
                topic="audio.rhythm",
                span=TimeSpan(start_us=start, end_us=end),
                kind="inference",
                data={"bpm_candidate": bpm, "onsets": len(part), "beats": len(beats)},
            )
            for kind, items in (("onset", part), ("beat", beats)):
                for e in items:
                    yield Finding(
                        topic="audio." + kind,
                        kind="inference",
                        span=TimeSpan(start_us=e.time, end_us=min(end, e.time + 10000)),
                        data={"relative_strength": round(e.strength, 5)},
                    )
            self.tail = beats[-12:]


def rhythm(b: Block) -> Iterator[Finding]:
    yield from Rhythm().push(b)
