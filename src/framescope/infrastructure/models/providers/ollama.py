"""Vision generation via a local Ollama instance. No proxy, redirects or pulls."""

import json
from base64 import b64encode
from http.client import HTTPConnection, HTTPException
from typing import Any

from ..registry import ModelUnavailable
from ..runtime import IncompleteVisionOutput


class OllamaVision:
    # Conservative limit for this adapter's 4096-token context.
    max_images = 3

    def __init__(self, model: str = "qwen3-vl:4b", *, port: int = 11434, timeout: float = 180):
        if (
            not model.strip()
            or "cloud" in model.lower()
            or not 1 <= port <= 65535
            or timeout <= 0
        ):
            raise ValueError("Expected a local model, valid port and positive timeout")
        self.model = model
        self.port = port
        self.timeout = timeout

    def _post(self, route: str, payload: dict[str, Any]) -> dict[str, Any]:
        conn = HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            conn.request(
                "POST",
                route,
                json.dumps({"model": self.model, **payload}).encode(),
                {"Content-Type": "application/json"},
            )
            with conn.getresponse() as response:
                if response.status != 200:
                    raise ModelUnavailable(
                        f"Ollama {self.model} {route}: HTTP {response.status}"
                    )
                data = json.loads(response.read(2_000_000))
                if not isinstance(data, dict) or "error" in data:
                    raise ModelUnavailable("Invalid Ollama response")
                return data
        except (OSError, HTTPException, ValueError) as exc:
            raise ModelUnavailable(
                f"Check local Ollama on port {self.port} and model {self.model}"
            ) from exc
        finally:
            conn.close()

    def check(self) -> None:
        meta = self._post("/api/show", {})
        capabilities = meta.get("capabilities")
        if (
            meta.get("remote_host")
            or meta.get("remote_model")
            or not isinstance(capabilities, list)
            or "vision" not in capabilities
        ):
            raise ModelUnavailable("Ollama requires a locally installed vision model")

    def generate(self, images: list[bytes], prompt: str, schema: dict[str, Any]) -> str:
        extra = {}
        # Local Qwen3-VL thinking variants may exhaust the structured output
        # budget even with think=False. Close the reasoning prefix explicitly.
        if self.model.split(":")[0] == "qwen3-vl":
            markers = "".join(f"[img-{i}]" for i in range(len(images)))
            prompt = f"<|im_start|>user\n{markers}{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            extra["raw"] = True
        data = self._post(
            "/api/generate",
            {
                **extra,
                "images": [b64encode(image).decode("ascii") for image in images],
                "prompt": prompt,
                "format": schema,
                "stream": False,
                "think": False,
                "options": {
                    "temperature": 0,
                    "num_ctx": 4096,
                    "num_batch": 128,
                    "num_predict": 420,
                },
            },
        )
        text = data.get("response")
        if (
            data.get("done") is not True
            or data.get("done_reason") == "length"
            or not isinstance(text, str)
        ):
            raise IncompleteVisionOutput("Incomplete Ollama vision output")
        return text
