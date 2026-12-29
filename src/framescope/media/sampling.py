"""Fixed cadence on the source PTS grid, including negative start times."""


class SampleClock:
    def __init__(self, interval_us: int):
        if interval_us < 0:
            raise ValueError("Negative sampling interval")
        self.interval_us = interval_us
        self.next_us: int | None = None

    def due(self, start_us: int, *, reset: bool = False) -> bool:
        if not self.interval_us:
            return True
        target = start_us if reset or self.next_us is None else self.next_us
        if start_us < target:
            return False
        # Skip missed slots without accumulating frame rounding or emitting duplicates.
        steps = (start_us - target) // self.interval_us + 1
        self.next_us = target + steps * self.interval_us
        return True
