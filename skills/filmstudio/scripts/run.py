"""Run the installed local FrameScope environment from any workspace."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

root = Path(os.environ.get("FRAMESCOPE_ROOT", Path.home() / "Desktop/work/framescope"))
tools = root.parent / "cutbox/local-tools"
env = dict(os.environ, PYTHONUTF8="1", HF_HUB_OFFLINE="1", OLLAMA_NO_CLOUD="1")


def serve():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    host = f"127.0.0.1:{port}"
    server = subprocess.Popen(
        [tools / "ollama/ollama.exe", "serve"],
        env=dict(env, OLLAMA_HOST=host, OLLAMA_MODELS=str(tools / "models/ollama")),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return server, port


def run():
    if sys.argv[1:] == ["--version"]:
        python = root / ".venv/Scripts/python.exe"
        subprocess.run(
            [
                python,
                "-c",
                "from importlib.metadata import version;print(version('framescope'))",
            ],
            cwd=root,
            env=env,
            check=True,
        )
        return
    if len(sys.argv) < 3:
        raise SystemExit("Usage: run.py INPUT OUTPUT [options] or run.py --version")
    source, dest, *flags = sys.argv[1:]
    src = Path(source).resolve(strict=True)
    out = Path(dest).resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".html":
        if src.suffix.lower() != ".json" or (
            flags and (len(flags) != 2 or flags[0] != "--media")
        ):
            raise SystemExit("Usage: run.py REPORT.json REVIEW.html [--media VIDEO]")
        if flags:
            flags[1] = str(Path(flags[1]).resolve(strict=True))
        subprocess.run(
            [root / ".venv/Scripts/framescope.exe", "review", src, "--output", out, *flags],
            cwd=root,
            env=env,
            check=True,
        )
        print(out)
        return
    mode = "events" if src.suffix.lower() == ".json" else "analyze"
    if flags and flags[0] in ("--ask", "--locate", "--target"):
        mode = flags.pop(0)[2:]
    if "--speech" in flags:
        i = flags.index("--speech")
        speech = tools / "models/whisper/small"
        if not (speech / "model.bin").is_file():
            cache = Path.home() / ".cache/huggingface/hub/models--Systran--faster-whisper-small"
            ref = cache / "refs/main"
            if ref.is_file():
                speech = cache / "snapshots" / ref.read_text().strip()
        flags[i : i + 1] = ["--speech-model", str(speech)]
    for option in ("--masks-dir", "--mask-dir", "--depth-dir", "--speech-model"):
        if option in flags and flags.index(option) + 1 < len(flags):
            i = flags.index(option) + 1
            flags[i] = str(Path(flags[i]).resolve())
    binary = root / ".venv/Scripts/framescope.exe"
    server = None
    try:
        uses_vision = mode in ("ask", "locate") or "--semantics" in flags or "--query" in flags
        if uses_vision and not any(f.split("=", 1)[0] == "--ollama-port" for f in flags):
            server, port = serve()
            client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError("Local Ollama exited during startup")
                try:
                    with client.open(f"http://127.0.0.1:{port}/api/tags", timeout=1) as r:
                        models = [m["name"] for m in json.load(r)["models"]]
                        print("Local models:", models)
                        if not any(f.split("=", 1)[0] == "--vision-model" for f in flags):
                            choices = ["qwen3-vl:4b", "qwen3-vl:2b"]
                            if mode != "analyze":
                                choices.reverse()
                            for name in choices:
                                if name in models:
                                    flags.extend(["--vision-model", name])
                                    break
                    break
                except OSError:
                    time.sleep(0.2)
            else:
                raise TimeoutError("Local Ollama unavailable")
            flags.extend(["--ollama-port", str(port)])
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            path = Path(tmp) / "report.json"
            with path.open("wb") as f:
                subprocess.run(
                    [binary, mode, src, *flags], cwd=root, env=env, stdout=f, check=True
                )
            data = json.loads(path.read_bytes())
            for a in data["analyses"]:
                print(a.get("analyzer"), len(a["findings"]))
            path.rename(out)
            print(out)
    finally:
        if server is not None and server.poll() is None:
            subprocess.run(
                ["taskkill", "/PID", str(server.pid), "/T", "/F"],
                check=False,
                stdout=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )


if __name__ == "__main__":
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    run()
