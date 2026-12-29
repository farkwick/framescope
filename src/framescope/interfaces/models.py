import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import typer

from framescope.infrastructure.models import Manifest, ModelStore, Registry, Runtime

app = typer.Typer(no_args_is_help=True, help="Manage versioned local model files.")


@contextmanager
def _command() -> Iterator[Registry]:
    try:
        yield Registry()
    except (OSError, ValueError, RuntimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


@app.command()
def register(manifest: Path):
    """Register a trusted JSON manifest without downloading weights."""
    with _command() as registry:
        model = Manifest.model_validate_json(manifest.read_bytes())
        registry.register(model)
        typer.echo(model.key)


@app.command("list")
def list_models(task: str | None = None):
    """List manifests and integrity status, optionally filtered by task."""
    with _command() as registry:
        store = ModelStore(registry)
        typer.echo(
            json.dumps(
                [
                    {**m.model_dump(mode="json"), "key": m.key, "status": store.status(m)}
                    for m in registry.list(task)
                ],
                indent=2,
            )
        )


@app.command()
def install(key: str, source: Path | None = None, offline: bool = False):
    """Install name@version from --source or its registered HTTPS URL."""
    with _command() as registry:
        typer.echo(str(ModelStore(registry).install(key, source, offline=offline)))


@app.command()
def verify(key: str):
    """Check file size and SHA-256 without network access."""
    with _command() as registry:
        ModelStore(registry).require(registry.get(key))
        typer.echo(f"{key}: verified")


@app.command()
def inspect(key: str, device: str = "auto"):
    """Load a verified model locally and report the active device and tensor names."""
    from typing import cast

    from framescope.infrastructure.models import Device

    with (
        _command() as registry,
        Runtime(registry).open(key, device=cast(Device, device)) as session,
    ):
        typer.echo(
            json.dumps(
                {
                    "key": key,
                    "device": session.device,
                    "inputs": session.inputs,
                    "outputs": session.outputs,
                }
            )
        )


@app.command()
def schema():
    """Print the model manifest JSON Schema."""
    typer.echo(json.dumps(Manifest.model_json_schema(), indent=2))
