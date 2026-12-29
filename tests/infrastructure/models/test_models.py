import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import HttpUrl
from typer.testing import CliRunner

from framescope.infrastructure.models import (
    Manifest,
    ModelUnavailable,
    Registry,
    Runtime,
    storage,
)
from framescope.infrastructure.models.providers import onnx
from framescope.interfaces.cli import app


@pytest.fixture
def demo(tmp_path):
    # Use the same tiny graph as the standalone SDK example.
    import runpy

    data = runpy.run_path(str(Path(__file__).resolve().parents[3] / "examples/models/demo.py"))[
        "GRAPH"
    ]
    path = tmp_path / "示例.onnx"
    path.write_bytes(data)
    m = Manifest(
        name="double",
        version="1",
        license="Apache-2.0",
        task="test",
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
        url=HttpUrl("https://example.invalid/demo.onnx"),
    )
    runtime = Runtime(Registry(tmp_path / "cache"))
    runtime.registry.register(m)
    return runtime, m, path


def test_versions(demo):
    rt, m, _ = demo
    other = m.model_copy(update={"version": "2"})
    rt.registry.register(other)
    rt.registry.register(m)
    assert Registry(rt.registry.root).list("test") == [m, other]
    assert rt.registry.list("depth") == []
    with pytest.raises(ValueError, match="Conflicting"):
        rt.registry.register(m.model_copy(update={"license": "MIT"}))
    with pytest.raises(ModelUnavailable):
        rt.registry.get("unknown@1")


@pytest.mark.parametrize("key", ["../evil@1", "test@../1", "test", "test@", "test@1:2"])
def test_unsafe_keys(demo, key):
    rt, _, _ = demo
    with pytest.raises(ValueError):
        rt.registry.get(key)


def test_http_rejected(demo):
    _, m, _ = demo
    with pytest.raises(ValueError):
        Manifest.model_validate({**m.model_dump(), "url": "http://example.invalid/file"})


def test_offline_and_corrupt(demo, monkeypatch):
    rt, m, path = demo
    monkeypatch.setattr(storage, "_download", lambda url: pytest.fail("network access"))
    with pytest.raises(ModelUnavailable):
        rt.store.install(m.key, offline=True)
    with pytest.raises(ModelUnavailable, match="missing"), rt.open(m.key):
        pass
    cached = rt.store.install(m.key, path, offline=True)
    assert rt.store.install(m.key) == cached
    cached.write_bytes(bytes(m.size_bytes))
    assert rt.store.status(m) == "invalid"
    with pytest.raises(ModelUnavailable, match="invalid"), rt.open(m.key):
        pass
    rt.store.install(m.key, path)
    assert rt.store.status(m) == "verified"


def test_download(demo, monkeypatch):
    rt, m, path = demo
    for payload in [b"x", bytes(m.size_bytes), bytes(m.size_bytes + 1)]:
        monkeypatch.setattr(storage, "_download", lambda url, body=payload: io.BytesIO(body))
        with pytest.raises(ValueError):
            rt.store.install(m.key)
        assert not list((rt.registry.root / "weights").iterdir())
    monkeypatch.setattr(storage, "_download", lambda url: io.BytesIO(path.read_bytes()))
    assert rt.store.install(m.key).read_bytes() == path.read_bytes()


def test_cli(demo, monkeypatch, tmp_path):
    _, m, path = demo
    monkeypatch.setenv("FRAMESCOPE_MODEL_DIR", str(tmp_path / "cli"))
    manifest = tmp_path / "model.json"
    manifest.write_text(m.model_dump_json())

    def run(*args):
        return CliRunner().invoke(app, ["models", *args])

    assert run("register", str(manifest)).exit_code == 0
    assert json.loads(run("list").stdout)[0]["status"] == "missing"
    assert run("verify", m.key).exit_code == 1
    assert run("install", m.key, "--offline", "--source", str(path)).exit_code == 0
    assert run("verify", m.key).exit_code == 0
    assert json.loads(run("list", "--task", "test").stdout)[0]["status"] == "verified"


def test_optional_runtime(demo, monkeypatch):
    rt, m, path = demo
    rt.store.install(m.key, path)

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr(onnx, "import_module", missing)
    with pytest.raises(ModelUnavailable, match="onnx"), rt.open(m.key):
        pass


def test_provider_cleanup(demo):
    rt, m, path = demo
    rt.store.install(m.key, path)
    closed = []
    session = SimpleNamespace(close=lambda: closed.append(True))
    rt.providers["onnx"] = SimpleNamespace(load=lambda *args: session)
    with pytest.raises(ValueError, match="stop"), rt.open(m.key):
        raise ValueError("stop")
    assert closed == [True]


def test_no_silent_cuda_fallback(demo, monkeypatch):
    rt, m, path = demo
    rt.store.install(m.key, path)
    fake = SimpleNamespace(
        get_available_providers=lambda: ["CPUExecutionProvider", "CUDAExecutionProvider"],
        InferenceSession=lambda *args, **kwargs: SimpleNamespace(
            get_providers=lambda: ["CPUExecutionProvider"],
            get_inputs=list,
            get_outputs=list,
            disable_fallback=lambda: None,
        ),
    )
    monkeypatch.setattr(onnx, "_ort", lambda: fake)
    with (
        pytest.raises(ModelUnavailable, match="could not be activated"),
        rt.open(m.key, device="cuda"),
    ):
        pass
    with rt.open(m.key) as session:
        assert session.device == "cpu"


def test_real_inference(demo):
    pytest.importorskip("onnxruntime")
    rt, m, path = demo
    rt.store.install(m.key, path, offline=True)
    with rt.open(m.key, device="cpu") as session:
        assert session.inputs == ("x",) and session.outputs == ("y",)
        for values in [[2, 3], [-1, 0, 0.5]]:
            x = np.array(values, dtype=np.float32)
            np.testing.assert_array_equal(session.run({"x": x})["y"], x * 2)
        with pytest.raises(ValueError, match="Expected inputs"):
            session.run({})
        with pytest.raises(ValueError, match="inference failed"):
            session.run({"x": np.array([1], dtype=np.int64)})
    with pytest.raises(RuntimeError, match="closed"):
        session.run({})
