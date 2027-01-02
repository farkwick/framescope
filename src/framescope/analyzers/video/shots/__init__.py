from collections.abc import Callable
from functools import partial

from framescope.pipeline import Processor

from .detector import Shots

__all__ = ["Shots", "shot_factory", "validate_detector"]

DETECTORS = ("builtin", "transnetv2")


def validate_detector(name: str, dml: int | None) -> None:
    if name not in DETECTORS:
        raise ValueError("Unknown --shot-detector. Use " + ", ".join(DETECTORS))
    if dml is not None:
        if name != "transnetv2":
            raise ValueError("--shot-dml requires --shot-detector transnetv2")
        if dml < 0:
            raise ValueError("DirectML device index must be nonnegative")


def shot_factory(name: str = "builtin", *, dml: int | None = None) -> Callable[[], Processor]:
    """Load detector weights once. Each call creates fresh per-video state."""
    validate_detector(name, dml)
    if name == "builtin":
        return Shots
    from .external import TransNetShots, load_transnet

    return partial(TransNetShots, load_transnet(dml=dml))
