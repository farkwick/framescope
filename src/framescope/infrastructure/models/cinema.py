"""TIGER DnR ONNX, mono 44.1 kHz. Model contract: huggingface.co/audiojs/tiger-dnr."""

from importlib import import_module
from pathlib import Path

import numpy as np

from .acceleration import automatic_session, run_onnx

SIZE = 529200
FFT = 2048
HOP = 512
WINDOW = np.hanning(FFT + 1)[:-1].astype(np.float32)


def transform(x: np.ndarray) -> np.ndarray:
    padded = np.pad(x, (FFT // 2, FFT // 2), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, FFT)[::HOP]
    spectrum = np.fft.rfft(windows * WINDOW, axis=1).T
    return np.stack([spectrum.real, spectrum.imag]).astype(np.float32)


def inverse(pair: np.ndarray) -> np.ndarray:
    frames = np.fft.irfft((pair[0] + 1j * pair[1]).T, axis=1) * WINDOW
    x = np.zeros(SIZE + FFT, np.float32)
    scale = np.zeros_like(x)
    weight = WINDOW**2
    for n, frame in enumerate(frames):
        i = n * HOP
        x[i : i + FFT] += frame
        scale[i : i + FFT] += weight
    return (x / np.maximum(scale, 1e-7))[FFT // 2 : FFT // 2 + SIZE]


class Tiger:
    def __init__(self, path: Path):
        if not path.is_file():
            raise ValueError("Missing TIGER DnR ONNX file")
        try:
            ort = import_module("onnxruntime")
        except ImportError as exc:
            raise RuntimeError("Install ONNX Runtime for film separation") from exc
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.model = "tiger-dnr:" + path.name
        self.session = automatic_session(ort, str(path), opts)
        if self.session.get_inputs()[0].name != "mix_spec":
            raise ValueError("Expected TIGER mix_spec ONNX")

    def split(self, stereo44: np.ndarray) -> dict[str, np.ndarray]:
        mono = stereo44.mean(axis=0)
        size = len(mono)
        overlap = 44100
        out = np.zeros((3, size), np.float32)
        for start in range(0, size, SIZE - overlap):
            end = min(start + SIZE, size)
            data = transform(np.pad(mono[start:end], (0, SIZE - (end - start))))
            specs = run_onnx(self.session, ["stems_spec"], {"mix_spec": data[None]})[0][0]
            chunks = np.stack([inverse(pair) for pair in np.split(specs, 3)])[:, : end - start]
            if start:
                ramp = np.linspace(0, 1, overlap, dtype=np.float32)
                chunks[:, :overlap] *= ramp
                chunks[:, :overlap] += out[:, start : start + overlap] * (1 - ramp)
            out[:, start:end] = chunks
            if end == size:
                break
        return dict(zip(("dialogue", "music", "effects"), np.split(out, 3)))
