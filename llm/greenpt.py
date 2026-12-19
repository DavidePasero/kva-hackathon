"""Minimal GreenPT client (OpenAI-compatible chat completions), standard library only.

Key: GREEN_PT_API_KEY in the environment or in the repo's .env (git-ignored). Model: GREEN_PT_MODEL,
default below. Replies are forced to JSON objects.
"""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://api.eu.greenpt.ai/v1"
DEFAULT_MODEL = "qwen3-235b-a22b-instruct-2507"     # ~1.3 s per call, reliable JSON (checked 2026-12-19)
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_env(path: Path = ENV_FILE) -> dict:
    """KEY=VALUE lines of a .env file (no shell expansion); the process environment wins."""
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                values[k.strip()] = v.strip().strip('"').strip("'")
    values.update({k: v for k, v in os.environ.items() if k in values or k.startswith("GREEN_PT_")})
    return values


class LLMError(RuntimeError):
    pass


class GreenPT:
    def __init__(self, api_key: str | None = None, model: str | None = None, base_url: str = BASE_URL,
                 timeout: float = 60.0):
        env = load_env()
        self.api_key = api_key or env.get("GREEN_PT_API_KEY", "")
        if not self.api_key:
            raise LLMError("GREEN_PT_API_KEY missing: put it in .env")
        self.model = model or env.get("GREEN_PT_MODEL") or DEFAULT_MODEL
        self.base_url, self.timeout = base_url.rstrip("/"), timeout
        self.calls, self.seconds = 0, 0.0

    def chat_json(self, system: str, user: str, temperature: float = 0.0, retries: int = 2) -> dict:
        """One chat completion whose reply must be a JSON object; retried on network or parse errors."""
        body = json.dumps({"model": self.model, "temperature": temperature,
                           "response_format": {"type": "json_object"},
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode()
        last = None
        for attempt in range(retries + 1):
            req = urllib.request.Request(f"{self.base_url}/chat/completions", data=body, method="POST",
                                         headers={"Authorization": f"Bearer {self.api_key}",
                                                  "Content-Type": "application/json"})
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    reply = json.load(r)
                text = reply["choices"][0]["message"]["content"]
                return json.loads(text[text.find("{"): text.rfind("}") + 1])
            except (urllib.error.URLError, TimeoutError, KeyError, ValueError) as e:
                last = e
                time.sleep(1.0 + attempt)
            finally:
                self.calls += 1
                self.seconds += time.perf_counter() - t0
        raise LLMError(f"GreenPT call failed after {retries + 1} attempts: {last}")


LISTEN_URL = "https://api.greenpt.ai/v1/listen"     # GreenPT speech-to-text (Deepgram-compatible)


def transcribe(audio: bytes, content_type: str = "audio/wav", language: str = "en", model: str = "green-s",
               api_key: str | None = None, timeout: float = 300.0) -> str:
    """Speech -> text with GreenPT. Raw audio body, `Authorization: Token <key>`; returns the transcript."""
    key = api_key or load_env().get("GREEN_PT_API_KEY", "")
    if not key:
        raise LLMError("GREEN_PT_API_KEY missing: put it in .env")
    url = f"{LISTEN_URL}?model={model}&language={language}&smart_format=true&punctuate=true"
    req = urllib.request.Request(url, data=audio, method="POST",
                                 headers={"Authorization": f"Token {key}", "Content-Type": content_type})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            reply = json.load(r)
    except urllib.error.HTTPError as e:
        raise LLMError(f"transcription failed: HTTP {e.code} {e.read()[:200]!r}") from e
    return reply["results"]["channels"][0]["alternatives"][0]["transcript"]
