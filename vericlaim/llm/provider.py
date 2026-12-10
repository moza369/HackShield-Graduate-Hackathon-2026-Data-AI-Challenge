"""Local LLM provider (Ollama) and its configuration.

Design rules:
* local only: the host must be a loopback address, so claim text never leaves
  the machine;
* standard library only (urllib): no new dependency;
* every failure is a ``ProviderError`` with a ``kind`` (unavailable, timeout,
  http_error, invalid_response); callers fall back to deterministic extraction;
* the provider returns raw text and timing. It does not interpret anything.
"""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Literal, Optional, Protocol

Mode = Literal["off", "fallback", "crosscheck"]
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


@dataclass(frozen=True)
class LLMConfig:
    """``mode``: off (default) | fallback (call the LLM only when regex extraction
    fails or is ambiguous) | crosscheck (call it on every readable estimate and
    compare)."""

    mode: Mode = "off"
    model: str = "qwen3.5:4b"
    host: str = "http://127.0.0.1:11434"
    timeout_s: float = 90.0            # first call loads the model (~50 s on CPU, measured earlier)
    connect_timeout_s: float = 2.0     # health check
    max_chars: int = 8000              # longer documents are not sent

    @classmethod
    def from_env(cls, **overrides) -> "LLMConfig":
        env = {
            "mode": os.environ.get("VERICLAIM_LLM_MODE"),
            "model": os.environ.get("VERICLAIM_LLM_MODEL"),
            "host": os.environ.get("VERICLAIM_OLLAMA_HOST"),
            "timeout_s": os.environ.get("VERICLAIM_LLM_TIMEOUT"),
        }
        values = {k: v for k, v in env.items() if v}
        if "timeout_s" in values:
            values["timeout_s"] = float(values["timeout_s"])
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    @property
    def enabled(self) -> bool:
        return self.mode != "off"


class ProviderError(Exception):
    def __init__(self, kind: str, message: str):
        self.kind = kind                 # unavailable | timeout | http_error | invalid_response | refused_host
        super().__init__(message)


@dataclass
class Generation:
    text: str
    latency_ms: float
    meta: dict[str, Any] = field(default_factory=dict)


class Provider(Protocol):
    name: str

    def model_info(self) -> dict[str, Any]: ...

    def generate(self, prompt: str, schema: dict[str, Any]) -> Generation: ...


def check_loopback(host_url: str) -> None:
    host = urllib.parse.urlparse(host_url).hostname
    if host not in LOOPBACK_HOSTS:
        raise ProviderError("refused_host", f"LLM host must be local (loopback); got {host!r}")


class OllamaProvider:
    name = "ollama"

    def __init__(self, config: LLMConfig):
        check_loopback(config.host)
        self.config = config
        self._info: Optional[dict[str, Any]] = None

    def _request(self, path: str, payload: Optional[dict], timeout: float) -> dict:
        url = self.config.host.rstrip("/") + path
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                     method="POST" if data else "GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = resp.read()
        except urllib.error.HTTPError as e:
            raise ProviderError("http_error", f"Ollama HTTP {e.code} on {path}") from e
        except (socket.timeout, TimeoutError) as e:
            raise ProviderError("timeout", f"Ollama did not answer within {timeout:g} s") from e
        except urllib.error.URLError as e:
            if isinstance(e.reason, (socket.timeout, TimeoutError)):
                raise ProviderError("timeout", f"Ollama did not answer within {timeout:g} s") from e
            raise ProviderError("unavailable", f"Ollama unreachable at {self.config.host} ({e.reason})") from e
        except OSError as e:
            raise ProviderError("unavailable", f"Ollama unreachable at {self.config.host} ({e})") from e
        try:
            return json.loads(body)
        except json.JSONDecodeError as e:
            raise ProviderError("invalid_response", f"Ollama returned non-JSON on {path}") from e

    def model_info(self) -> dict[str, Any]:
        """Name, digest and size of the configured model, from /api/tags."""
        if self._info is None:
            tags = self._request("/api/tags", None, self.config.connect_timeout_s)
            match = next((m for m in tags.get("models", []) if m.get("name") == self.config.model), None)
            if match is None:
                raise ProviderError("unavailable", f"model {self.config.model} is not installed in Ollama")
            details = match.get("details") or {}
            self._info = {"provider": self.name, "model": match["name"], "digest": match.get("digest", ""),
                          "parameter_size": details.get("parameter_size"),
                          "quantization": details.get("quantization_level"), "size_bytes": match.get("size")}
        return self._info

    def generate(self, prompt: str, schema: dict[str, Any]) -> Generation:
        payload = {"model": self.config.model, "prompt": prompt, "format": schema, "stream": False,
                   "think": False, "options": {"temperature": 0, "seed": 0}}
        t0 = time.perf_counter()
        out = self._request("/api/generate", payload, self.config.timeout_s)
        latency = (time.perf_counter() - t0) * 1000
        if not isinstance(out.get("response"), str):
            raise ProviderError("invalid_response", "Ollama response has no text")
        return Generation(text=out["response"], latency_ms=round(latency, 1),
                          meta={k: out.get(k) for k in ("total_duration", "load_duration", "eval_count")})
