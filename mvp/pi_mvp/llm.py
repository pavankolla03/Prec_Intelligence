"""LLM access for the MVP: OpenRouter (OpenAI-compatible chat completions with tool calling), and a FakeLLM for tests.

Rules this module enforces:
  - The API key comes from Settings (environment), is sent only in the Authorization header, and is never logged.
  - Every call is appended to an audit log (var/llm_audit.jsonl): time, model, latency, token usage, a SHA-256 of the
    request body, and the tool names offered. Prompts and answers are NOT written, so no data is copied to disk.
  - temperature 0 by default; bounded retries on 429/5xx; a hard timeout.
  - A reply cut off at the token limit (finish_reason "length", or no content after spending the budget on reasoning)
    is retried once with a larger budget and low reasoning effort; if it is still cut off, the response says so
    (LLMResponse.truncated) and the caller must not present it as a finished answer.
  - Data protection fails closed: with any database other than the synthetic demo, requests must carry
    provider.data_collection = "deny" (OpenRouter then uses only providers that do not store or train on prompts).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
RETRY_MAX_TOKENS = 16_000              # budget for the one retry of a reply cut off at the token limit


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
    finish_reason: str | None = None          # "stop", "tool_calls", "length" (cut off at the token limit) ...

    @property
    def truncated(self) -> bool:
        """True when the reply was cut off at the token limit (or spent it all on reasoning and said nothing)."""
        if self.finish_reason == "length":
            return True
        details = (self.usage or {}).get("completion_tokens_details") or {}
        spent = (self.usage or {}).get("completion_tokens") or 0
        reasoning = details.get("reasoning_tokens") or 0 if isinstance(details, dict) else 0
        return not (self.content or "").strip() and not self.tool_calls and reasoning > 0 and reasoning >= spent


def assistant_message(resp: LLMResponse) -> dict:
    """The assistant turn to append to the conversation (OpenAI format), including any tool calls."""
    msg: dict = {"role": "assistant", "content": resp.content or ""}
    if resp.tool_calls:
        msg["tool_calls"] = [{"id": c.id, "type": "function",
                              "function": {"name": c.name, "arguments": json.dumps(c.arguments)}} for c in resp.tool_calls]
    return msg


def tool_message(call_id: str, content: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


class _Secret:
    """Holds the API key without ever printing it."""
    __slots__ = ("_value",)

    def __init__(self, value: str):
        self._value = value

    def get(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "<hidden>"

    __str__ = __repr__


class OpenRouterClient:
    def __init__(self, api_key: str, model: str, timeout: float = 90.0, max_tokens: int = 2000,
                 audit_path: Path | None = None, transport: httpx.BaseTransport | None = None):
        if not api_key:
            raise LLMError("OPENROUTER_API_KEY is not set")
        self._secret = _Secret(api_key)             # shows as <hidden> in repr(), vars() and tracebacks
        self.model = model
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.audit_path = audit_path
        # "deny" asks OpenRouter to use only providers that do not collect data. make_llm refuses any other value
        # unless the database is the synthetic demo (see make_llm).
        self.data_collection = os.environ.get("PI_OR_DATA_COLLECTION", "deny").strip() or None
        self._client = httpx.Client(timeout=timeout, transport=transport)

    def __repr__(self) -> str:
        return f"OpenRouterClient(model={self.model!r})"

    def chat(self, messages: list[dict], tools: list[dict] | None = None, model: str | None = None,
             json_mode: bool = False, temperature: float = 0.0, max_tokens: int | None = None) -> LLMResponse:
        """One chat completion. A reply cut off at the token limit is retried once with a larger budget and low
        reasoning effort; the returned response's `truncated` says whether it is still cut off."""
        resp = self._chat_once(messages, tools, model, json_mode, temperature, max_tokens or self.max_tokens)
        if resp.truncated:
            bigger = max(RETRY_MAX_TOKENS, 2 * (max_tokens or self.max_tokens))
            retry = self._chat_once(messages, tools, model, json_mode, temperature, bigger,
                                    reasoning={"effort": "low"}, retry=True)
            retry.usage = _add_usage(resp.usage, retry.usage)
            return retry
        return resp

    def _chat_once(self, messages: list[dict], tools: list[dict] | None, model: str | None, json_mode: bool,
                   temperature: float, max_tokens: int, reasoning: dict | None = None,
                   retry: bool = False) -> LLMResponse:
        body: dict = {"model": model or self.model, "messages": messages, "temperature": temperature,
                      "max_tokens": max_tokens}
        if reasoning:                               # OpenRouter's unified reasoning control (ignored by other models)
            body["reasoning"] = reasoning
        if self.data_collection:                    # OpenRouter provider routing: skip providers that store data
            body["provider"] = {"data_collection": self.data_collection}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Authorization": f"Bearer {self._secret.get()}", "Content-Type": "application/json",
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
                    self._audit(body, raw, t0, status, None, retry)
                    raise LLMError(f"OpenRouter request failed: {type(e).__name__}") from None
                time.sleep(1.5 * (attempt + 1))
        if data is None:
            self._audit(body, raw, t0, status, None, retry)
            raise LLMError(f"OpenRouter returned no data (status {status})")
        if "error" in data:
            self._audit(body, raw, t0, status, None, retry)
            raise LLMError(f"OpenRouter error: {str(data['error'])[:300]}")
        choice = data["choices"][0]
        msg = choice.get("message") or {}
        calls = []
        for c in msg.get("tool_calls") or []:
            try:
                args = json.loads(c["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {"_unparsed": c["function"].get("arguments")}
            calls.append(ToolCall(c.get("id") or f"call_{len(calls)}", c["function"]["name"], args))
        resp = LLMResponse(msg.get("content"), calls, data.get("model", body["model"]), data.get("usage") or {},
                           choice.get("finish_reason"))
        self._audit(body, raw, t0, status, resp, retry)
        return resp

    def _audit(self, body: dict, raw: bytes, t0: float, status, resp: LLMResponse | None, retry: bool = False) -> None:
        if not self.audit_path:
            return
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": body["model"], "status": status,
               "latency_ms": int((time.time() - t0) * 1000), "request_sha256": hashlib.sha256(raw).hexdigest(),
               "n_messages": len(body["messages"]), "tools": [t["function"]["name"] for t in body.get("tools", [])],
               "max_tokens": body.get("max_tokens"), "retry": retry,
               "usage": resp.usage if resp else None, "tool_calls": [c.name for c in resp.tool_calls] if resp else None,
               "finish_reason": resp.finish_reason if resp else None,
               "truncated": resp.truncated if resp else None}
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def _add_usage(a: dict | None, b: dict | None) -> dict:
    """Token usage of two calls added up (numbers only), so a retry's cost is not hidden."""
    out = dict(b or {})
    for key, value in (a or {}).items():
        if isinstance(value, (int, float)) and not isinstance(value, bool) and isinstance(out.get(key, 0), (int, float)):
            out[key] = out.get(key, 0) + value
    return out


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


def is_synthetic_db(db_url: str) -> bool:
    """True only for the generated demo database: a SQLite file named ccs_demo.db (as pi_mvp.data.ccs_demo writes it)
    whose projects are ALL labelled SYNTHETIC. The name alone is not enough: a real export saved under that name has
    unlabelled project names and is treated as real data."""
    if not db_url.startswith("sqlite:///"):
        return False
    raw = db_url[len("sqlite:///"):]
    raw = raw[len("file:"):] if raw.startswith("file:") else raw
    path = Path(raw.split("?")[0])
    if path.name != "ccs_demo.db" or not path.is_file():
        return False
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            names = [r[0] or "" for r in con.execute("SELECT name FROM projects")]
        finally:
            con.close()
    except sqlite3.Error:
        return False
    return bool(names) and all("SYNTHETIC" in n.upper() for n in names)


def make_llm(settings, fast: bool = False):
    """The configured client, or None in offline mode (deterministic router, no AI).

    Free OpenRouter models (ids ending ':free') are served only by providers that may train on prompts, which needs
    data_collection='allow'. That is permitted ONLY with the synthetic demo database. With any other database the
    request must carry data_collection='deny' exactly: any other setting (allow, empty, a typo) is refused unless
    PI_ALLOW_TRAINING_PROVIDERS_WITH_REAL_DATA=1 is set deliberately (fail closed)."""
    if settings.llm_provider == "openrouter":
        model = settings.model_fast if fast else settings.model_main
        client = OpenRouterClient(settings.openrouter_api_key, model, settings.request_timeout,
                                  settings.max_output_tokens, settings.var_dir / "llm_audit.jsonl")
        if model.endswith(":free"):
            client.data_collection = "allow"
        if client.data_collection != "deny" and not is_synthetic_db(settings.db_url) \
                and os.environ.get("PI_ALLOW_TRAINING_PROVIDERS_WITH_REAL_DATA") != "1":
            raise LLMError("refused: with real data, requests must ask OpenRouter for providers that do not collect "
                           "or train on prompts (PI_OR_DATA_COLLECTION=deny); this setting does not (free models need "
                           "data_collection=allow, which is only permitted with the synthetic demo database). Use a "
                           "paid model with PI_OR_DATA_COLLECTION=deny for real data.")
        return client
    if settings.llm_provider == "offline":
        return None
    raise LLMError(f"unknown PI_LLM_PROVIDER {settings.llm_provider!r} (use offline or openrouter)")
