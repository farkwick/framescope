"""Build and run a local ONNX smoke test without downloading any weights."""

from base64 import b64decode
from hashlib import sha256
from pathlib import Path

import numpy as np

from framescope.infrastructure.models import Manifest, Registry, Runtime

# Generated Add(x, x) graph. Float vector input x, output y, opset 13.
GRAPH = b64decode(
    "CAg6PAoOCgF4CgF4EgF5IgNBZGQSBmRvdWJsZVoQCgF4EgsKCQgBEgUKAxIBbmIQCgF5EgsKCQgBEgUKAxIBbkIECgAQDQ=="
)


def main():
    root = Path("output/model-demo")
    root.mkdir(parents=True, exist_ok=True)
    source = root / "double.onnx"
    source.write_bytes(GRAPH)
    model = Manifest(
        name="double",
        version="1",
        task="smoke-test",
        license="Apache-2.0",
        sha256=sha256(GRAPH).hexdigest(),
        size_bytes=len(GRAPH),
    )
    (root / "double.json").write_text(model.model_dump_json(indent=2), encoding="utf8")
    runtime = Runtime(Registry(root / "cache"))
    runtime.registry.register(model)
    runtime.store.install(model.key, source, offline=True)
    with runtime.open(model.key, device="cpu") as session:
        x = np.array([-1, 0, 2.5], dtype=np.float32)
        y = session.run({"x": x})["y"]
        np.testing.assert_array_equal(y, x * 2)
        print(model.key, session.device, x.tolist(), "->", y.tolist())


if __name__ == "__main__":
    main()
