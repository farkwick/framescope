"""Optional local accelerators. Keep explicit device requests strict."""

import logging
import os
import sys
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def preload(ort: Any) -> None:
    if sys.platform == "win32":
        # cuDNN loads additional engine DLLs by name on the first convolution.
        for package, pattern in (("nvidia", "*/bin"), ("torch", "lib")):
            spec = find_spec(package)
            for root in (spec.submodule_search_locations if spec else None) or ():
                for folder in Path(root).glob(pattern):
                    paths = os.get_exec_path()
                    if str(folder) not in paths:
                        os.environ["PATH"] = os.pathsep.join([str(folder), *paths])
    if hasattr(ort, "preload_dlls"):
        # Keep native dependency diagnostics out of CLI JSON.
        with redirect_stdout(sys.stderr):
            ort.preload_dlls()


def automatic_session(ort: Any, path: str, options: Any) -> Any:
    cpu = "CPUExecutionProvider"
    cuda = "CUDAExecutionProvider"
    if cuda in ort.get_available_providers():
        try:
            preload(ort)
            session = ort.InferenceSession(path, options, providers=[cuda, cpu])
            if cuda not in session.get_providers():
                log.warning("CUDA unavailable for %s, using CPU", path)
            return session
        except Exception as exc:  # noqa: BLE001 - ORT native exceptions vary
            log.warning("CUDA initialization failed for %s, using CPU: %s", path, exc)
    return ort.InferenceSession(path, options, providers=[cpu])


def prefer_cuda(torch: Any, model: Any) -> str:
    if torch.cuda.is_available():
        try:
            model.to("cuda")
            return "cuda"
        except RuntimeError as exc:
            log.warning("CUDA model load failed, using CPU: %s", exc)
            model.to("cpu")
    return "cpu"


def run_onnx(session: Any, outputs: list[str], inputs: dict, *, auto: bool = True) -> Any:
    """A CUDA session can still fail when cuDNN runs its first kernel."""
    try:
        return session.run(outputs, inputs)
    except Exception as exc:
        if (
            not auto
            or not any(
                marker in str(exc).lower()
                for marker in ("cuda", "cudnn", "cublas", "ep_fail", "out of memory")
            )
            or "CUDAExecutionProvider" not in session.get_providers()
        ):
            raise
        log.warning("CUDA execution failed, retrying on CPU: %.240s", exc)
    session.set_providers(["CPUExecutionProvider"])
    return session.run(outputs, inputs)
