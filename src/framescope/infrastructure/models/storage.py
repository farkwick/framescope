"""Single-file artifacts, addressed by digest. Only explicit installs may use the network."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from .registry import Manifest, ModelUnavailable, Registry


class _HTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("Refusing non-HTTPS model redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(url: str):
    return build_opener(_HTTPSRedirect()).open(url, timeout=30)


class ModelStore:
    def __init__(self, registry: Registry):
        self.registry = registry

    def _path(self, m: Manifest) -> Path:
        return self.registry.root / "weights" / m.sha256

    def status(self, m: Manifest) -> Literal["missing", "invalid", "verified"]:
        path = self._path(m)
        if not path.is_file():
            return "missing"
        if path.stat().st_size != m.size_bytes:
            return "invalid"
        with path.open("rb") as stream:
            return (
                "verified"
                if hashlib.file_digest(stream, "sha256").hexdigest() == m.sha256
                else "invalid"
            )

    def require(self, m: Manifest) -> Path:
        state = self.status(m)
        if state != "verified":
            raise ModelUnavailable(
                f"{m.key}: {state} weights. Run framescope models install {m.key}"
            )
        return self._path(m)

    def install(self, key: str, source: Path | None = None, *, offline: bool = False) -> Path:
        m = self.registry.get(key)
        path = self._path(m)
        if self.status(m) == "verified":
            return path
        if source is None and (offline or m.url is None):
            raise ModelUnavailable(f"{key}: local model file required, use --source")
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = None
        try:
            digest = hashlib.sha256()
            size = 0
            with (
                source.open("rb") if source is not None else _download(str(m.url)) as stream,
                NamedTemporaryFile(dir=path.parent, delete=False) as temp,
            ):
                pending = Path(temp.name)
                while chunk := stream.read(1024 * 1024):
                    size += len(chunk)
                    if size > m.size_bytes:
                        raise ValueError(f"{key}: artifact larger than manifest")
                    digest.update(chunk)
                    temp.write(chunk)
            if size != m.size_bytes or digest.hexdigest() != m.sha256:
                raise ValueError(f"{key}: size or SHA-256 mismatch")
            os.replace(pending, path)
            return path
        finally:
            if pending is not None:
                pending.unlink(missing_ok=True)
