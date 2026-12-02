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


def test_free_models_and_training_providers_only_with_synthetic_db(tmp_path, monkeypatch, demo_db):
    from pi_mvp.config import Settings
    from pi_mvp.llm import make_llm
    monkeypatch.delenv("PI_ALLOW_TRAINING_PROVIDERS_WITH_REAL_DATA", raising=False)
    monkeypatch.delenv("PI_OR_DATA_COLLECTION", raising=False)
    demo = Settings.from_env(db_url=f"sqlite:///{demo_db}", llm_provider="openrouter",
                             openrouter_api_key=KEY, model_main="vendor/model:free", var_dir=tmp_path)
    assert make_llm(demo).data_collection == "allow"                      # free model on synthetic data: allowed
    real = Settings.from_env(db_url="postgresql+psycopg://ro@db.example.co:5432/postgres", llm_provider="openrouter",
                             openrouter_api_key=KEY, model_main="vendor/model:free", var_dir=tmp_path)
    with pytest.raises(LLMError, match="synthetic demo"):
        make_llm(real)                                                     # free model on real data: refused
    paid = Settings.from_env(db_url="postgresql+psycopg://ro@db.example.co:5432/postgres", llm_provider="openrouter",
                             openrouter_api_key=KEY, model_main="anthropic/claude-sonnet-5.5", var_dir=tmp_path)
    assert make_llm(paid).data_collection == "deny"                       # paid model on real data: no collection


def _length_reply(content, reasoning=1900):
    return {"model": "m", "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 2000,
                      "completion_tokens_details": {"reasoning_tokens": reasoning}}}


def test_a_reply_cut_off_at_the_token_limit_is_retried_with_more_room(tmp_path):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return httpx.Response(200, json=_length_reply("This lands on top of P15's existing baseline: ₹43"))
        return httpx.Response(200, json={"model": "m", "choices": [{"message": {"content": "Full answer."},
                                                                     "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 50, "completion_tokens": 300}})

    audit = tmp_path / "audit.jsonl"
    c = OpenRouterClient(KEY, "m", max_tokens=2000, audit_path=audit, transport=httpx.MockTransport(handler))
    r = c.chat([{"role": "user", "content": "hi"}])
    assert r.content == "Full answer." and r.finish_reason == "stop" and not r.truncated
    assert bodies[0]["max_tokens"] == 2000 and "reasoning" not in bodies[0]
    assert bodies[1]["max_tokens"] >= 8000 and bodies[1]["reasoning"] == {"effort": "low"}
    assert r.usage["completion_tokens"] == 2300 and r.usage["prompt_tokens"] == 100       # both calls counted
    recs = [json.loads(line) for line in audit.read_text().splitlines()]
    assert [(x["finish_reason"], x["retry"], x["truncated"]) for x in recs] == [("length", False, True),
                                                                               ("stop", True, False)]


def test_a_reply_still_cut_off_after_the_retry_says_so():
    c = OpenRouterClient(KEY, "m", transport=httpx.MockTransport(lambda r: httpx.Response(200, json=_length_reply(""))))
    r = c.chat([{"role": "user", "content": "hi"}])
    assert r.truncated and r.finish_reason == "length"
    empty = LLMResponse("", [], "m", {"completion_tokens": 2000, "completion_tokens_details": {"reasoning_tokens": 2000}})
    assert empty.truncated                                    # spent the budget on reasoning and said nothing
    assert not LLMResponse("ok", finish_reason="stop").truncated and not LLMResponse(None, [ToolCall("a", "b", {})]).truncated


def test_the_key_never_shows_in_repr_vars_or_settings():
    from pi_mvp.config import Settings
    c = OpenRouterClient(KEY, "m")
    assert KEY not in repr(c) and KEY not in str(vars(c)) and "m" in repr(c)
    s = Settings.from_env(llm_provider="offline", openrouter_api_key=KEY)
    assert KEY not in repr(s) and KEY not in str(s)
    with pytest.raises(AssertionError) as e:
        assert s.llm_provider == "nope", s
    assert KEY not in str(e.value)


def test_real_data_needs_data_collection_deny_exactly(tmp_path, monkeypatch, demo_db):
    """Fail closed: an empty or mistyped PI_OR_DATA_COLLECTION with a real database is refused, not sent without a
    provider preference."""
    from pi_mvp.config import Settings
    from pi_mvp.llm import make_llm
    monkeypatch.delenv("PI_ALLOW_TRAINING_PROVIDERS_WITH_REAL_DATA", raising=False)
    real = dict(db_url="postgresql+psycopg://ro@db.client.example:5432/erp", llm_provider="openrouter",
                openrouter_api_key=KEY, model_main="anthropic/claude-sonnet-5.5", var_dir=tmp_path)
    for value in ("", "  ", "allow", "denny"):
        monkeypatch.setenv("PI_OR_DATA_COLLECTION", value)
        with pytest.raises(LLMError, match="PI_OR_DATA_COLLECTION=deny"):
            make_llm(Settings.from_env(**real))
    monkeypatch.setenv("PI_OR_DATA_COLLECTION", "")                    # the demo database may opt out
    assert make_llm(Settings.from_env(**{**real, "db_url": f"sqlite:///{demo_db}"})).data_collection is None
    monkeypatch.setenv("PI_ALLOW_TRAINING_PROVIDERS_WITH_REAL_DATA", "1")               # a deliberate override
    assert make_llm(Settings.from_env(**real)).data_collection is None


def test_synthetic_db_is_recognised_by_content_not_by_name(tmp_path, demo_db):
    import shutil
    import sqlite3

    from pi_mvp.llm import is_synthetic_db
    assert is_synthetic_db(f"sqlite:///{demo_db}")
    assert is_synthetic_db(f"sqlite:///file:{demo_db}?mode=ro&uri=true")
    real = tmp_path / "exports" / "ccs_demo.db"                         # a real export saved under the demo's name
    real.parent.mkdir()
    shutil.copy(demo_db, real)
    con = sqlite3.connect(real)
    con.execute("UPDATE projects SET name = 'Acme Towers' WHERE id = 'P03'")
    con.commit()
    con.close()
    assert not is_synthetic_db(f"sqlite:///{real}")
    assert not is_synthetic_db(f"sqlite:///{tmp_path}/missing/ccs_demo.db")
    assert not is_synthetic_db("postgresql://h/ccs_demo.db")
    other = tmp_path / "other.db"
    shutil.copy(demo_db, other)
    assert not is_synthetic_db(f"sqlite:///{other}")
