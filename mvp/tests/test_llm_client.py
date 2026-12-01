"""OpenRouter client against a mock transport: request format, tool-call parsing, retries, audit log hygiene."""
import json

import httpx
import pytest

from pi_mvp.llm import FakeLLM, LLMError, LLMResponse, OpenRouterClient, ToolCall, assistant_message, tool_message

KEY = "sk-or-test-NOT-A-REAL-KEY-1234567890"


def _reply(tool=False):
    msg = {"role": "assistant", "content": None if tool else "Done."}
    if tool:
        msg["tool_calls"] = [{"id": "c1", "type": "function",
                              "function": {"name": "loss_outlook", "arguments": json.dumps({"project_id": "P15"})}}]
    return {"model": "anthropic/claude-sonnet-5.5", "choices": [{"message": msg}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20}}


def test_request_shape_tool_parsing_and_audit(tmp_path):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=_reply(tool=True))

    audit = tmp_path / "audit.jsonl"
    c = OpenRouterClient(KEY, "anthropic/claude-sonnet-5.5", audit_path=audit, transport=httpx.MockTransport(handler))
    tools = [{"type": "function", "function": {"name": "loss_outlook", "parameters": {"type": "object"}}}]
    r = c.chat([{"role": "user", "content": "Where will P15 lose money?"}], tools=tools)
    assert seen["auth"] == f"Bearer {KEY}"
    assert seen["body"]["temperature"] == 0.0 and seen["body"]["tools"] == tools
    assert seen["body"]["provider"] == {"data_collection": "deny"}
    assert r.tool_calls == [ToolCall("c1", "loss_outlook", {"project_id": "P15"})]
    log = audit.read_text()
    assert KEY not in log and "lose money" not in log                 # metadata only: no key, no prompt
    rec = json.loads(log.splitlines()[0])
    assert rec["tools"] == ["loss_outlook"] and rec["tool_calls"] == ["loss_outlook"] and rec["usage"]["prompt_tokens"] == 100


def test_retries_then_succeeds_and_errors_raise(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    calls = {"n": 0}

    def flaky(request):
        calls["n"] += 1
        return httpx.Response(429, json={"error": "rate"}) if calls["n"] < 2 else httpx.Response(200, json=_reply())

    c = OpenRouterClient(KEY, "m", transport=httpx.MockTransport(flaky))
    assert c.chat([{"role": "user", "content": "hi"}]).content == "Done." and calls["n"] == 2
    bad = OpenRouterClient(KEY, "m", transport=httpx.MockTransport(lambda r: httpx.Response(401, text="no auth")))
    with pytest.raises(LLMError):
        bad.chat([{"role": "user", "content": "hi"}])
    with pytest.raises(LLMError):
        OpenRouterClient("", "m")


def test_message_helpers_and_fake():
    resp = LLMResponse(None, [ToolCall("c9", "list_projects", {})])
    m = assistant_message(resp)
    assert m["tool_calls"][0]["function"]["name"] == "list_projects" and m["tool_calls"][0]["id"] == "c9"
    assert tool_message("c9", "{}") == {"role": "tool", "tool_call_id": "c9", "content": "{}"}
    f = FakeLLM(script=[LLMResponse("a"), LLMResponse("b")])
    assert f.chat([]).content == "a" and f.chat([]).content == "b" and len(f.calls) == 2
    with pytest.raises(LLMError):
        f.chat([])
