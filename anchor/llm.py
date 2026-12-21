"""Minimal HTTP clients for the three LLM backbones.

API keys are read from environment variables and never written to disk.

  haiku  Claude Haiku 5.5 through the Anthropic Messages API   (ANTHROPIC_API_KEY)
  gpt    GPT-6 Luna through the OpenAI Chat Completions API    (OPENAI_API_KEY)
  qwen   Qwen3.8-Flash through the OpenAI-compatible DashScope
         endpoint, thinking mode off                          (DASHSCOPE_API_KEY,
                                                               DASHSCOPE_BASE_URL)
"""
import os
import time

import httpx

BACKBONES = {
    "haiku": {"provider": "anthropic", "model": "claude-haiku-5-5", "max_tokens": 4000},
    "gpt": {"provider": "openai", "model": "gpt-6-luna"},
    "qwen": {"provider": "dashscope", "model": "qwen3.8-flash", "max_tokens": 1000, "temperature": 0.0,
             "extra": {"enable_thinking": False}},
}
DASHSCOPE_DEFAULT_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"


def _env(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"set the environment variable {name}")
    return value


class Client:
    def __init__(self, backbone, model=None, timeout=180.0, retries=5):
        if backbone not in BACKBONES:
            raise ValueError(f"unknown backbone {backbone!r}, expected one of {sorted(BACKBONES)}")
        self.cfg = dict(BACKBONES[backbone])
        if model:
            self.cfg["model"] = model
        self.retries = retries
        self.http = httpx.Client(timeout=timeout)
        provider = self.cfg["provider"]
        if provider == "anthropic":
            self.url = "https://api.anthropic.com/v1/messages"
            self.headers = {"x-api-key": _env("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01"}
        elif provider == "openai":
            self.url = "https://api.openai.com/v1/chat/completions"
            self.headers = {"Authorization": f"Bearer {_env('OPENAI_API_KEY')}"}
        else:
            base = os.environ.get("DASHSCOPE_BASE_URL", DASHSCOPE_DEFAULT_URL).rstrip("/")
            self.url = base + "/chat/completions"
            self.headers = {"Authorization": f"Bearer {_env('DASHSCOPE_API_KEY')}"}

    def _payload(self, prompt):
        c = self.cfg
        msg = [{"role": "user", "content": prompt}]
        if c["provider"] == "anthropic":
            return {"model": c["model"], "max_tokens": c["max_tokens"], "messages": msg}
        body = {"model": c["model"], "messages": msg}
        if "max_tokens" in c:
            body["max_tokens"] = c["max_tokens"]
        if "temperature" in c:
            body["temperature"] = c["temperature"]
        body.update(c.get("extra", {}))
        return body

    def _text(self, reply):
        if self.cfg["provider"] == "anthropic":
            return "".join(b.get("text", "") for b in reply.get("content", []))
        return reply["choices"][0]["message"].get("content") or ""

    def complete(self, prompt):
        """Return (answer text, usage dict).  The text is empty if every attempt fails."""
        error = ""
        for attempt in range(self.retries):
            try:
                r = self.http.post(self.url, headers=self.headers, json=self._payload(prompt))
                if r.status_code == 400:
                    # requests refused by a content filter are not retried
                    return "", {"error": r.text[:200]}
                r.raise_for_status()
                reply = r.json()
                return self._text(reply), reply.get("usage", {})
            except (httpx.HTTPError, KeyError, ValueError) as e:
                error = f"{type(e).__name__}: {e}"[:200]
                time.sleep(min(60, 2 ** attempt))
        return "", {"error": error}
