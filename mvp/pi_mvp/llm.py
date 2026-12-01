"""LLM access for the MVP: OpenRouter (OpenAI-compatible chat completions with tool calling), and a FakeLLM for tests.

Rules this module enforces:
  - The API key comes from Settings (environment), is sent only in the Authorization header, and is never logged.
  - Every call is appended to an audit log (var/llm_audit.jsonl): time, model, latency, token usage, a SHA-256 of the
    request body, and the tool names offered. Prompts and answers are NOT written, so no data is copied to disk.
  - temperature 0 by default; bounded retries on 429/5xx; a hard timeout.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class LLMError(RuntimeError):
    pass


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMResponse:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    usage: dict = field(default_factory=dict)


def assistant_message(resp: LLMResponse) -> dict:
    """The assistant turn to append to the conversation (OpenAI format), including any tool calls."""
    msg: dict = {"role": "assistant", "content": resp.content or ""}
    if resp.tool_calls:
        msg["tool_calls"] = [{"id": c.id, "type": "function",
                              "function": {"name": c.name, "arguments": json.dumps(c.arguments)}} for c in resp.tool_calls]
    return msg


def tool_message(call_id: str, content: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


class OpenRouterClient:
    def __init__(self, api_key: str, model: str, timeout: float = 90.0, max_tokens: int = 2000,
                 audit_path: Path | None = None, transport: httpx.BaseTransport | None = None):
        if not api_key:
            raise LLMError("OPENROUTER_API_KEY is not set")
        self._key = api_key
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.audit_path = audit_path
        # "deny" asks OpenRouter to use only providers that do not collect data; set PI_OR_DATA_COLLECTION="" to disable
        self.data_collection = os.environ.get("PI_OR_DATA_COLLECTION", "deny") or None
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def chat(self, messages: list[dict], tools: list[dict] | None = None, model: str | None = None,
             json_mode: bool = False, temperature: float = 0.0, max_tokens: int | None = None) -> LLMResponse:
        body: dict = {"model": model or self.model, "messages": messages, "temperature": temperature,
                      "max_tokens": max_tokens or self.max_tokens}
        if self.data_collection:                    # OpenRouter provider routing: skip providers that store data
            body["provider"] = {"data_collection": self.data_collection}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                   "HTTP-Referer": "https://github.com/pavankolla03/Prec_Intelligence", "X-Title": "Precision Intelligence MVP"}
        raw = json.dumps(body, sort_keys=True).encode()
        t0, status, data = time.time(), None, None
        for attempt in range(3):
            try:
                r = self._client.post(OPENROUTER_URL, content=raw, headers=headers)
                status = r.status_code
                if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if r.status_code >= 400:
                    raise LLMError(f"OpenRouter HTTP {r.status_code}: {r.text[:300]}")
                data = r.json()
                break
            except httpx.HTTPError as e:
                status = f"transport:{type(e).__name__}"
                if attempt == 2:
                    self._audit(body, raw, t0, status, None)
                    raise LLMError(f"OpenRouter request failed: {e}") from e
                time.sleep(1.5 * (attempt + 1))
        if data is None:
            self._audit(body, raw, t0, status, None)
            raise LLMError(f"OpenRouter returned no data (status {status})")
        if "error" in data:
            self._audit(body, raw, t0, status, None)
            raise LLMError(f"OpenRouter error: {str(data['error'])[:300]}")
        msg = data["choices"][0]["message"]
        calls = []
        for c in msg.get("tool_calls") or []:
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {"_unparsed": c["function"].get("arguments")}
            calls.append(ToolCall(c.get("id") or f"call_{len(calls)}", c["function"]["name"], args))
        resp = LLMResponse(msg.get("content"), calls, data.get("model", body["model"]), data.get("usage") or {})
        self._audit(body, raw, t0, status, resp)
        return resp

    def _audit(self, body: dict, raw: bytes, t0: float, status, resp: LLMResponse | None) -> None:
        if not self.audit_path:
            return
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": body["model"], "status": status,
               "latency_ms": int((time.time() - t0) * 1000), "request_sha256": hashlib.sha256(raw).hexdigest(),
               "n_messages": len(body["messages"]), "tools": [t["function"]["name"] for t in body.get("tools", [])],
               "usage": resp.usage if resp else None, "tool_calls": [c.name for c in resp.tool_calls] if resp else None}
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


class FakeLLM:
    """Test double. Give it a list of LLMResponse (served in order) or a responder(messages, tools) -> LLMResponse."""

    def __init__(self, script: list[LLMResponse] | None = None,
                 responder: Callable[[list[dict], list[dict] | None], LLMResponse] | None = None, model: str = "fake"):
        self.script = list(script or [])
        self.responder = responder
        self.model = model
        self.calls: list[dict] = []

    def chat(self, messages, tools=None, model=None, json_mode=False, temperature=0.0, max_tokens=None) -> LLMResponse:
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools, "model": model, "json_mode": json_mode})
        if self.responder:
            return self.responder(messages, tools)
        if not self.script:
            raise LLMError("FakeLLM script exhausted")
        return self.script.pop(0)


def make_llm(settings, fast: bool = False):
    """The configured client, or None in offline mode (deterministic router, no AI)."""
    if settings.llm_provider == "openrouter":
        return OpenRouterClient(settings.openrouter_api_key, settings.model_fast if fast else settings.model_main,
                                settings.request_timeout, settings.max_output_tokens, settings.var_dir / "llm_audit.jsonl")
    if settings.llm_provider == "offline":
        return None
    raise LLMError(f"unknown PI_LLM_PROVIDER {settings.llm_provider!r} (use offline or openrouter)")
