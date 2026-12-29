from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from .contracts import Analysis, Finding, Report


class Analyzer(Protocol):
    name: str
    version: str

    def analyze(self, source: Path) -> Iterable[Finding]: ...


class Engine:
    def __init__(self, analyzers: Iterable[Analyzer]):
        self._analyzers = tuple(analyzers)
        if not self._analyzers:
            raise ValueError("Provide at least one analyzer")
        names = [item.name for item in self._analyzers]
        if len(set(names)) != len(names):
            raise ValueError("Duplicate analyzer name")

    def analyze(self, source: str | Path) -> Report:
        path = Path(source).resolve(strict=True)
        if not path.is_file():
            raise ValueError("Expected a local file")
        results = []
        for item in self._analyzers:
            results.append(
                Analysis(
                    analyzer=item.name,
                    version=item.version,
                    findings=tuple(item.analyze(path)),
                )
            )
        return Report(source=path.name, analyses=tuple(results))
