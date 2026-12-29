"""Immutable versioned manifests. No provider or network access on discovery."""

import os
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, TypeAdapter, field_validator

Token = Annotated[str, Field(pattern=r"^[a-z0-9]([a-z0-9._-]*[a-z0-9])?$", max_length=80)]
_token = TypeAdapter(Token)


class ModelUnavailable(RuntimeError):
    """The requested optional model cannot currently be used."""


class Manifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    name: Token
    version: Token
    task: Token
    backend: Token = "onnx"
    license: str = Field(min_length=1)
    sha256: str = Field(pattern="^[0-9a-f]{64}$")
    size_bytes: int = Field(gt=0, strict=True)
    url: HttpUrl | None = None

    @field_validator("url")
    @classmethod
    def https_only(cls, url: HttpUrl | None):
        if url and (url.scheme != "https" or url.username or url.password):
            raise ValueError("Expected HTTPS URL without embedded credentials")
        return url

    @property
    def key(self) -> str:
        return f"{self.name}@{self.version}"


class Registry:
    def __init__(self, root: Path | None = None):
        self.root = (
            (
                root
                or Path(
                    os.environ.get("FRAMESCOPE_MODEL_DIR")
                    or Path.home() / ".framescope" / "models"
                )
            )
            .expanduser()
            .resolve()
        )

    def _path(self, key: str) -> Path:
        name, sep, version = key.partition("@")
        if not sep:
            raise ValueError("Expected name@version")
        return (
            self.root
            / "registry"
            / f"m-{_token.validate_python(name)}@{_token.validate_python(version)}.json"
        )

    def get(self, key: str) -> Manifest:
        path = self._path(key)
        if not path.is_file():
            raise ModelUnavailable(f"Model not registered: {key}")
        manifest = Manifest.model_validate_json(path.read_bytes())
        if manifest.key != key:
            raise ValueError(f"Manifest identity mismatch: {key}")
        return manifest

    def list(self, task: str | None = None) -> list[Manifest]:
        records = [
            self.get(path.stem[2:])
            for path in sorted((self.root / "registry").glob("m-*.json"))
        ]
        return [m for m in records if task is None or m.task == task]

    def register(self, model: Manifest) -> None:
        path = self._path(model.key)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x", encoding="utf8") as file:
                file.write(model.model_dump_json(indent=2))
        except FileExistsError:
            if self.get(model.key) != model:
                raise ValueError(
                    f"Conflicting manifest for {model.key}, register a new version"
                ) from None
