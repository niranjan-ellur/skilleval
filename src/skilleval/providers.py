"""Model providers.

Model specs look like ``provider:model``:

    hf:meta-llama/Llama-3.1-8B-Instruct   Hugging Face Inference Providers (uses HF_TOKEN)
    gemini:gemini-3.8-flash         Google Gemini API, OpenAI-compatible (uses GEMINI_API_KEY)
    openai:gpt-4.1-mini            OpenAI (uses OPENAI_API_KEY)
    ollama:llama3.1                local Ollama, OpenAI-compatible endpoint
    compat:my-model@https://host/v1  any OpenAI-compatible server (SKILLEVAL_API_KEY)

Each key variable also accepts a fallback in <NAME>_BACKUP (e.g. GEMINI_API_KEY_BACKUP),
used automatically once the primary key runs out of quota.
    mock:lexical                   deterministic offline model for tests and demos
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

ENDPOINTS = {
    "hf": ("https://router.huggingface.co/v1", "HF_TOKEN"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
}


@dataclass
class Completion:
    text: str
    total_tokens: int
    duration_ms: int


class FatalProviderError(RuntimeError):
    """Auth, billing, bad-request or unknown-model failure: retrying this model is pointless."""


class Provider:
    spec: str

    def complete(self, system: str, prompt: str) -> Completion:  # pragma: no cover
        raise NotImplementedError


class OpenAICompatible(Provider):
    """OpenAI-compatible chat completions client.

    ``api_key`` may be a list: when a key hits an auth, billing or quota error
    (401/402/403, or 429 that persists through retries) the client switches to the
    next key and keeps going. Later calls start from the key that last worked.
    """

    FALLBACK_CODES = (401, 402, 403, 429)

    def __init__(self, spec: str, base_url: str, model: str, api_key: str | list[str] | None,
                 temperature: float | None = None, max_tokens: int = 1024, retries: int = 4,
                 timeout: float = 180):
        self.spec, self.base_url, self.model = spec, base_url.rstrip("/"), model
        keys = api_key if isinstance(api_key, list) else [api_key]
        self.api_keys = [k for k in keys if k] or [None]
        self._key_idx = 0
        self._lock = threading.Lock()
        self.temperature, self.max_tokens, self.retries = temperature, max_tokens, retries
        self.timeout = timeout

    def _post(self, payload: dict, key: str | None) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "application/json",
                   "User-Agent": "skilleval/0.1"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=json.dumps(payload).encode(), headers=headers
        )
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                    status = resp.status
                try:
                    return json.loads(raw)
                except json.JSONDecodeError:
                    snippet = raw[:200].decode(errors="replace") or "<empty body>"
                    raise RuntimeError(f"{self.spec}: HTTP {status} non-JSON response from {self.base_url}: {snippet}")
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.retries:
                    wait = float(exc.headers.get("Retry-After") or min(60, 5 * 2 ** attempt))
                    time.sleep(min(wait, 60))
                    continue
                body = exc.read().decode(errors="replace")[:300]
                # 429 after all retries usually means a used-up quota
                err = FatalProviderError if exc.code in (400, 401, 402, 403, 404, 429) else RuntimeError
                e = err(f"{self.spec}: HTTP {exc.code}: {body}")
                e.status = exc.code
                raise e from exc
        raise RuntimeError(f"{self.spec}: no response")  # pragma: no cover

    def complete(self, system: str, prompt: str) -> Completion:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        payload = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        start = time.monotonic()
        while True:
            idx = self._key_idx
            try:
                data = self._post(payload, self.api_keys[idx])
                break
            except FatalProviderError as exc:
                if getattr(exc, "status", None) not in self.FALLBACK_CODES:
                    raise
                with self._lock:
                    if self._key_idx == idx:  # another thread may have switched already
                        if idx + 1 >= len(self.api_keys):
                            raise
                        self._key_idx = idx + 1
                        print(f"{self.spec}: key {idx + 1} failed with HTTP {exc.status}; "
                              f"switching to backup key {idx + 2}", file=sys.stderr)
        if "choices" not in data:
            raise RuntimeError(f"{self.spec}: unexpected response: {json.dumps(data)[:200]}")
        text = data["choices"][0]["message"].get("content") or ""
        tokens = (data.get("usage") or {}).get("total_tokens") or 0
        return Completion(text, int(tokens), int((time.monotonic() - start) * 1000))


_WORD = re.compile(r"[a-z0-9][a-z0-9_.\-/]*")
_STOP = set("""a an and are as at be by can do does for from has have how i if in into is it its
me my of on or our should so that the their them then there this to us use was we what when which
who will with you your""".split())


def content_words(text: str) -> set[str]:
    return {w.strip(".-/") for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


class MockLexical(Provider):
    """Deterministic stand-in for a model: answers by quoting the context lines that
    best overlap the question. It knows nothing on its own, so it makes skill effects
    easy to see in demos and tests without network access or API keys."""

    def __init__(self, spec: str = "mock:lexical"):
        self.spec = spec

    def complete(self, system: str, prompt: str) -> Completion:
        start = time.monotonic()
        if "Reply with only the skill name" in prompt:
            text = self._pick_skill(prompt)
        else:
            q = content_words(prompt)
            scored = []
            for line in (system or "").splitlines():
                line = line.strip(" -*#\t")
                if not line:
                    continue
                overlap = len(q & content_words(line))
                if overlap >= 2:
                    scored.append((overlap, line))
            scored.sort(key=lambda x: -x[0])
            text = "\n".join(l for _, l in scored[:3]) or "I don't have specific guidance for that; I'd follow general best practices."
        tokens = (len(system) + len(prompt) + len(text)) // 4
        return Completion(text, tokens, int((time.monotonic() - start) * 1000))

    @staticmethod
    def _pick_skill(prompt: str) -> str:
        task_part, _, menu = prompt.partition("Available skills:")
        q = content_words(task_part)
        best, best_score = "none", 1
        for line in menu.splitlines():
            m = re.match(r"\s*-\s*([\w\-.]+):\s*(.*)", line)
            if m:
                score = len(q & content_words(m.group(2) + " " + m.group(1).replace("-", " ")))
                if score > best_score:
                    best, best_score = m.group(1), score
        return best


def get_provider(spec: str, temperature: float | None = None, max_tokens: int = 1024,
                 timeout: float = 180) -> Provider:
    kind, sep, model = spec.partition(":")
    if not sep or not model:
        raise ValueError(f"bad model spec {spec!r}; expected provider:model, e.g. hf:meta-llama/Llama-3.1-8B-Instruct")
    if kind == "mock":
        return MockLexical(spec)
    if kind == "compat":
        model, _, base = model.partition("@")
        if not base:
            raise ValueError("compat spec needs a base URL: compat:model@https://host/v1")
        return OpenAICompatible(spec, base, model, os.environ.get("SKILLEVAL_API_KEY"), temperature, max_tokens,
                                timeout=timeout)
    if kind not in ENDPOINTS:
        raise ValueError(f"unknown provider {kind!r}; use one of {sorted(ENDPOINTS) + ['compat', 'mock']}")
    base, env = ENDPOINTS[kind]
    keys = [os.environ.get(env), os.environ.get(f"{env}_BACKUP")] if env else []
    keys = [k for k in keys if k]
    if env and not keys:
        raise ValueError(f"{spec}: set {env} to use this provider")
    return OpenAICompatible(spec, base, model, keys or None, temperature, max_tokens, timeout=timeout)
