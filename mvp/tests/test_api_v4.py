"""API v4: swarm runs with the SSE event stream, factors, effects, towers, what-if, catalogue stats, validation."""
import json

import pytest
from fastapi.testclient import TestClient

from pi_mvp import api as api_mod
from pi_mvp.api import create_app


@pytest.fixture(scope="module")
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def _sse(client, run_id: str) -> list[dict]:
    events = []
    with client.stream("GET", f"/api/swarm/{run_id}/events", headers={"accept": "text/event-stream"}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        kind = None
        for line in r.iter_lines():
            if line.startswith("event:"):
                kind = line.split(":", 1)[1].strip()
            elif line.startswith("data:") and kind != "end":
                events.append(json.loads(line[5:]))
    return events


def test_swarm_run_streams_events_until_done_and_returns_one_answer(client):
    r = client.post("/api/swarm", json={"question": "Why is T3 selling slower than T1?", "project_id": "P15",
                                        "max_agents": 4, "rounds": 2})
    assert r.status_code == 200
    run = r.json()
    assert len(run["run_id"]) == 32 and run["mode"] == "offline" and "P15" in run["question"]
    events = _sse(client, run["run_id"])
    kinds = [e["kind"] for e in events]
    assert kinds[0] == "plan" and kinds[-1] == "done" and "finding" in kinds and "answer" in kinds
    assert [e["seq"] for e in events] == sorted(e["seq"] for e in events)
    res = client.get(f"/api/swarm/{run['run_id']}").json()
    assert res["status"] == "done" and res["grounded"] and res["answer_md"] and len(res["findings"]) >= 3
    later = client.get(f"/api/swarm/{run['run_id']}/events?after=3", headers={"accept": "application/json"}).json()
    assert later["done"] and later["events"][0]["seq"] == 4


def test_swarm_rejects_bad_input_and_unknown_runs(client):
    assert client.post("/api/swarm", json={"question": ""}).status_code == 400
    assert client.post("/api/swarm", json={"question": "x", "rounds": 5}).status_code == 400
    assert client.post("/api/swarm", json={"question": "x", "project_id": "P99"}).status_code == 400
    assert client.get("/api/swarm/" + "0" * 32).status_code == 404
    assert client.get("/api/swarm/../../etc/passwd").status_code == 404
    assert client.get("/api/swarm/notahexid/events").status_code == 404


def test_swarm_concurrency_limit(client, monkeypatch):
    monkeypatch.setattr(api_mod, "MAX_RUNNING_SWARMS", 0)
    assert client.post("/api/swarm", json={"question": "Why are sales slow?"}).status_code == 429


def test_swarm_refuses_cross_site_posts(client):
    r = client.post("/api/swarm", json={"question": "x"}, headers={"origin": "http://attacker.example"})
    assert r.status_code == 403


def test_factors_filters_and_detail(client):
    all_ = client.get("/api/factors").json()
    assert all_["n"] == len(all_["factors"]) > 150 and len(all_["domains"]) == 10
    measured = client.get("/api/factors?measurable=true").json()["factors"]
    assert measured and all(f["measurable"] and f["variables"] for f in measured)
    assert any(f["agreement"] for f in measured)
    vastu = client.get("/api/factors?q=vastu&domain=product_design").json()["factors"]
    assert vastu[0]["id"] == "F-PRD-VASTU"
    assert client.get("/api/factors?target=nonsense").status_code == 400
    d = client.get("/api/factors/F-MAC-EBLR").json()
    assert d["tool"] == "factor_detail" and d["data"]["estimates"][0]["agreement"] == "supported"
    assert client.get("/api/factors/F-NOT-THERE").status_code == 400


def test_effects_towers_whatif_stats_validation(client):
    e = client.get("/api/effects/schedule").json()
    assert e["tool"] == "all_effects" and e["data"]["effects"]
    assert client.get("/api/effects/profit").status_code == 400
    t = client.get("/api/towers?target=price_realisation").json()
    assert len(t["data"]["towers"]) == len(t["data"]["table"]) == 45
    assert "monthly_bookings" in t["data"]["table"][0]
    p = client.get("/api/towers/P15/T3").json()
    assert p["tool"] == "tower_profile" and p["data"]["attribution"]["parts"]
    assert client.get("/api/towers/P15/T9").status_code == 400
    w = client.post("/api/whatif", json={"changes": {"home_loan_rate": 1, "F-SHK-URBFLOOD": 1}}).json()
    assert w["tool"] == "what_if" and w["project_id"] == "P15" and w["data"]["impacts"]["cost"]
    assert client.post("/api/whatif", json={"changes": {}}).status_code == 400
    assert client.post("/api/whatif", json={"changes": {"bogus": 1}}).status_code == 400
    s = client.get("/api/catalogue/stats").json()
    assert s["n_factors"] > 150 and s["n_measurable"] > 10
    v = client.get("/api/validation").json()
    assert v["tool"] == "validation_report"


def test_new_ui_assets_are_served(client):
    assert client.get("/ui/charts.js").headers["content-type"].startswith("text/javascript")
    assert '<script src="/ui/charts.js" defer></script>' in client.get("/").text
