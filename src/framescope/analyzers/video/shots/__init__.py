from collections.abc import Callable
from functools import cache, partial

from framescope.pipeline import Processor

from .detector import Shots

__all__ = ["Shots", "shot_factory", "validate_detector"]

DETECTORS = (
    "builtin",
    "adaptive",
    "autoshot",
    "transnetv2",
    "hybrid",
    "fast-hybrid",
    "fusion",
    "consensus",
    "cascade",
)
NEURAL = ("autoshot", "transnetv2", "hybrid", "fusion", "consensus", "cascade")


def validate_detector(name: str, dml: int | None) -> None:
    if name not in DETECTORS:
        raise ValueError("Unknown --shot-detector. Use " + ", ".join(DETECTORS))
    if dml is not None:
        if name not in NEURAL:
            raise ValueError("--shot-dml requires --shot-detector " + ", ".join(NEURAL))
        if dml < 0:
            raise ValueError("DirectML device index must be nonnegative")


def shot_factory(name: str = "builtin", *, dml: int | None = None) -> Callable[[], Processor]:
    """Load detector weights once. Each call creates fresh per-video state."""
    validate_detector(name, dml)
    if name == "builtin":
        return Shots
    from . import external

    if name == "adaptive":
        return external.AdaptiveShots
    if name in ("hybrid", "transnetv2"):
        cls = external.HybridShots if name == "hybrid" else external.TransNetShots
        return partial(cls, external.load_transnet(dml=dml))
    if name == "autoshot":
        return partial(external.AutoShots, external.load_autoshot(dml=dml))
    if name == "cascade":
        from .cascade import CascadeShots

        load_auto = cache(partial(external.load_autoshot, dml=dml))
        return partial(CascadeShots, external.load_transnet(dml=dml), load_auto)
    if name == "consensus":
        from .consensus import ConsensusShots

        return partial(
            ConsensusShots, external.load_autoshot(dml=dml), external.load_transnet(dml=dml)
        )
    from .spatial import FastHybridShots, FusionShots, load_spatial

    forest = load_spatial()
    if name == "fast-hybrid":
        return partial(FastHybridShots, forest)
    subtypes = load_spatial("subtype-forest@1")
    return partial(FusionShots, external.load_autoshot(dml=dml), forest, subtypes)
