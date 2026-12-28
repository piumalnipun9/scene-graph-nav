"""A language model behind an Ollama server (scripts/llm.sh). Nothing leaves the machine the server runs on."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, model: str = "qwen3.5:4b", url: str = "http://127.0.0.1:11500", context: int = 12288,
                 timeout_s: float = 30.0):
        self.model, self.url, self.context, self.timeout_s = model, url.rstrip("/"), context, timeout_s
        self.seconds: list[float] = []

    def chat(self, messages: list[dict], schema: dict | None = None, most: int = 300) -> dict:
        """-> the model's message: {"role", "content"}"""
        body = {"model": self.model, "messages": messages, "stream": False, "think": False, "keep_alive": -1,
                "options": {"temperature": 0, "seed": 0, "num_ctx": self.context, "num_predict": most}}
        if schema:
            body["format"] = schema
        t = time.perf_counter()
        try:
            r = urllib.request.Request(self.url + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(r, timeout=self.timeout_s) as f:
                m = json.load(f)["message"]
        except urllib.error.HTTPError as e:
            raise LLMError(f"{self.model}: {e.read().decode(errors='replace')[:300]}") from None
        except (OSError, ValueError, KeyError) as e:
            raise LLMError(f"{self.url}: {e!r}") from None
        self.seconds.append(time.perf_counter() - t)
        m["content"] = (m.get("content") or "").split("</think>")[-1].strip()
        return m
