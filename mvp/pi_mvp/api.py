"""HTTP API and web-UI host for the Precision Intelligence MVP.

How it works, in plain words:

- The API does no arithmetic of its own. Each endpoint checks its input, calls one deterministic tool through the
  shared registry (``pi_mvp.services.call_tool``) or one language module (agent, scenario parser, memory notes,
  ontology), and returns that output unchanged. So every number the UI shows comes from an engine.
- The language model is created once from ``Settings`` (``make_llm``): the main model answers questions, the fast
  model parses scenarios, distils memory notes and drafts the ontology. With no key, or a misconfigured provider,
  the app runs offline and says so in ``/api/health``; the same tools answer through a deterministic router.
- Errors are JSON ``{"error": message}``: 400 for bad input (including a tool's ValueError or KeyError), 502 when the
  model call fails, 503 when a module is not installed, and 500 with a generic message when a tool or module fails
  unexpectedly (details go to the server log).

Safety rules enforced here:

- Bind to 127.0.0.1 (see ``cli.py``). Requests whose Host header is not local are refused, which blocks DNS
  rebinding; cross-site POSTs (an Origin header from another site) are refused, which blocks request forgery.
- The UI is served from a fixed allow-list of files in the package, so no request path can read any other file.
- Every JSON response is scrubbed of the OpenRouter key and the database password, and non-finite numbers become
  null so the browser can always parse the reply. Validation errors never echo the submitted values.
"""
from __future__ import annotations

import importlib
import json
import logging
import math
import os
import re
import threading
import uuid
from collections import OrderedDict, defaultdict
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from types import ModuleType
from typing import Annotated, Any, Literal
from urllib.parse import parse_qs, unquote, urlsplit

from fastapi import APIRouter, Depends, FastAPI, Query, Request
from fastapi import Path as Path_
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.base import BaseHTTPMiddleware

from pi_mvp.config import Settings
from pi_mvp.data.repository import Repository
from pi_mvp.llm import LLMError, make_llm
from pi_mvp.services import TOOL_SPECS, call_tool

log = logging.getLogger("pi_mvp.api")

UI_DIR = Path(__file__).resolve().parent / "ui"
UI_ASSETS = {"app.js": "text/javascript; charset=utf-8", "charts.js": "text/javascript; charset=utf-8",
             "styles.css": "text/css; charset=utf-8"}
NO_CACHE = {"Cache-Control": "no-cache"}
DEMO_DB_NAME = "ccs_demo.db"
DEFAULT_HOSTS = ("127.0.0.1", "localhost", "::1", "testserver")       # "testserver" is Starlette's TestClient
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                               "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
}
ID_PATTERN = r"^[A-Za-z0-9_-]{1,32}$"
TOWER_PATTERN = r"^[A-Za-z0-9 _-]{1,16}$"
MONTH_PATTERN = r"^\d{4}-(0[1-9]|1[0-2])$"
MAX_KEPT_OUTPUTS = 12          # tool outputs kept per conversation (earlier turns ground a follow-up's numbers)
MAX_CONVERSATIONS = 200        # conversations kept in memory, least recently used dropped first
MAX_BODY_BYTES = 64_000
MAX_RUNNING_SWARMS = 3         # swarm runs at once; more get 429
MAX_KEPT_SWARMS = 50           # finished runs kept in memory, oldest dropped first
RUN_ID_PATTERN = r"^[a-f0-9]{32}$"
TARGETS = ("cost", "schedule", "sales_velocity", "price_realisation", "cash")

_PARAMS = {t["name"]: t["parameters"] for t in TOOL_SPECS}
SCENARIO_KEYS = tuple(_PARAMS["run_scenario"]["properties"])


class ApiError(Exception):
    """An error with an HTTP status and a message that is safe to show to the user."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


# --------------------------------------------------------------------------------------------- request bodies
class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Turn(_Strict):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class AskRequest(_Strict):
    question: str = Field(min_length=1, max_length=2000)
    history: list[Turn] = Field(default_factory=list, max_length=12)
    # the server keeps each conversation's tool outputs under this id, so a follow-up may restate their numbers
    conversation_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{8,64}$")


class ScenarioRequest(_Strict):
    """Either ``text`` (parsed by ``scenario_parser``), or the structured spec. Explicit fields override parsed ones."""

    text: str | None = Field(default=None, max_length=2000)
    project_id: str | None = Field(default=None, pattern=ID_PATTERN)
    brent_change_pct: float | None = None
    steel_inputs_change_pct: float | None = None
    start_month: str | None = Field(default=None, pattern=MONTH_PATTERN)
    hold_months: int | None = Field(default=None, ge=0, le=60)
    fade_months: int | None = Field(default=None, ge=0, le=60)


# --------------------------------------------------------------------------------------------- small helpers
def sqlite_path(db_url: str) -> Path | None:
    """The file behind a ``sqlite:///`` URL (plain or ``file:...?mode=ro`` form), or None for other databases."""
    if not db_url.startswith("sqlite:///"):
        return None
    raw = db_url[len("sqlite:///"):]
    raw = raw[len("file:"):] if raw.startswith("file:") else raw
    return Path(unquote(raw.split("?", 1)[0]))


def ensure_demo_db(settings: Settings) -> Path | None:
    """Build the synthetic demo database if the configured SQLite file is the demo file and is missing."""
    path = sqlite_path(settings.db_url)
    if path is None or path.exists():
        return None
    if path.name != DEMO_DB_NAME:
        raise FileNotFoundError(f"SQLite database not found: {path.name}")
    from pi_mvp.data.ccs_demo import build_demo_db
    log.info("building the synthetic demo database")
    return build_demo_db(path)


def make_llms(settings: Settings, llm: Any = None, llm_fast: Any = None) -> tuple[Any, Any, str | None]:
    """(main model, fast model, warning). Injected clients win; a misconfigured provider degrades to offline."""
    if llm is not None:
        return llm, llm_fast if llm_fast is not None else llm, None
    try:
        return make_llm(settings), make_llm(settings, fast=True), None
    except LLMError as e:
        log.warning("language model disabled, running offline: %s", e)
        return None, None, f"AI disabled, running offline: {e}"


def _secrets(settings: Settings) -> tuple[str, ...]:
    """Strings that must never appear in a response: the API key and the database password."""
    found = [settings.openrouter_api_key or ""]
    try:
        parts = urlsplit(settings.db_url)
        passwords = [parts.password or ""]
        query = parse_qs(parts.query)
    except ValueError:
        passwords, query = [], {}
    for key in ("password", "sslpassword", "sslkey", "passfile"):      # libpq also takes these as query parameters
        passwords += query.get(key, [])
    for password in passwords:
        if password:
            found += [password, unquote(password)]
    return tuple(sorted({s for s in found if len(s) >= 6}, key=len, reverse=True))


def _finite(value: Any) -> Any:
    """Replace NaN and infinities with None, recursively, so the JSON is valid for browsers."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def render_json(content: Any, secrets: Iterable[str] = ()) -> bytes:
    text = json.dumps(_finite(content), ensure_ascii=False, separators=(",", ":"))
    for s in secrets:
        text = text.replace(s, "***").replace(json.dumps(s)[1:-1], "***")
    return text.encode("utf-8")


def _response_class(secrets: tuple[str, ...]) -> type[JSONResponse]:
    class SafeJSONResponse(JSONResponse):
        def render(self, content: Any) -> bytes:
            return render_json(content, secrets)
    return SafeJSONResponse


def _clean_tool_error(message: str) -> str:
    """'KeyError: "unknown project 'P99'"' -> "unknown project 'P99'" (the registry prefixes the exception type)."""
    m = re.match(r"^(KeyError|ValueError): (.*)$", message, re.S)
    if not m:
        return message
    text = m.group(2)
    if m.group(1) == "KeyError" and len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        text = text[1:-1]
    return text


def _module(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError as e:
        log.warning("module %s unavailable: %s", name, e)
        raise ApiError(503, f"{name} is not available in this build") from e


def _enum(tool: str, param: str) -> list[str]:
    return list(_PARAMS[tool]["properties"][param].get("enum", []))


def _check_enum(value: str | None, tool: str, param: str) -> str | None:
    """The allowed value, matched without regard to case ('2bhk' -> '2BHK'); 400 for anything else."""
    allowed = _enum(tool, param)
    if value is None or not allowed or value in allowed:
        return value
    match = [a for a in allowed if a.lower() == value.strip().lower()]
    if not match:
        raise ApiError(400, f"{param} must be one of {', '.join(allowed)}")
    return match[0]


def _hostname(host_header: str) -> str:
    try:
        return (urlsplit("//" + host_header).hostname or "").lower()
    except ValueError:
        return ""


def _allowed_hosts(explicit: Iterable[str] | None) -> frozenset[str] | None:
    """Hosts the app answers to. PI_ALLOWED_HOSTS (comma-separated) adds names; '*' turns the check off."""
    if explicit is not None:
        names = list(explicit)
    else:
        extra = [h.strip() for h in os.environ.get("PI_ALLOWED_HOSTS", "").split(",") if h.strip()]
        names = [*DEFAULT_HOSTS, *extra]
    return None if "*" in names else frozenset(n.lower().strip("[]") for n in names)


class SwarmRequest(_Strict):
    question: str = Field(min_length=1, max_length=1000)
    project_id: str | None = Field(default=None, pattern=ID_PATTERN)
    max_agents: int = Field(default=6, ge=1, le=10)
    rounds: int = Field(default=2, ge=1, le=2)


class WhatIfRequest(_Strict):
    changes: dict[str, float] = Field(min_length=1, max_length=20)
    project_id: str | None = Field(default=None, pattern=ID_PATTERN)
    horizon_months: int = Field(default=12, ge=1, le=60)


# --------------------------------------------------------------------------------------------- backend
class Backend:
    """What every endpoint needs: settings, the read-only repository and the language-model clients."""

    def __init__(self, settings: Settings, llm: Any = None, llm_fast: Any = None):
        self.settings = settings
        ensure_demo_db(settings)
        self.repo = Repository(settings.db_url)
        self.llm, self.llm_fast, self.llm_warning = make_llms(settings, llm, llm_fast)
        self.response_class = _response_class(_secrets(settings))
        self._conversations: OrderedDict[str, list[dict]] = OrderedDict()     # id -> recent tool outputs
        self._conversations_lock = threading.Lock()
        self._swarms: OrderedDict[str, Any] = OrderedDict()                   # run id -> Blackboard
        self._swarms_lock = threading.Lock()

    # ---- plumbing
    @property
    def mode(self) -> str:
        return "ai" if self.llm is not None else "offline"

    def json(self, content: Any, status: int = 200) -> JSONResponse:
        return self.response_class(content, status_code=status)

    def tool(self, name: str, **args: Any) -> dict:
        """Run one registry tool. Its ValueError/KeyError (returned as {"error"}) becomes a 400."""
        args = {k: v for k, v in args.items() if v is not None}
        try:
            out = call_tool(self.repo, self.settings, name, args)
        except ImportError as e:
            log.warning("tool %s unavailable: %s", name, e)
            raise ApiError(503, f"the {name} tool is not available in this build") from e
        if "error" in out and "headline" not in out:
            if out.get("internal"):                     # a failure inside the tool, not bad input; logged there
                raise ApiError(500, "internal error; see the server log")
            raise ApiError(400, _clean_tool_error(str(out["error"])))
        return out

    @staticmethod
    def call(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Call a language module, mapping model failures to 502 and bad input to 400."""
        try:
            return fn(*args, **kwargs)
        except LLMError as e:
            raise ApiError(502, f"AI service error: {str(e)[:300]}") from e
        except (KeyError, ValueError) as e:
            raise ApiError(400, _clean_tool_error(f"{type(e).__name__}: {e}")) from e

    def check_project(self, pid: str) -> str:
        if not re.match(ID_PATTERN, pid or ""):
            raise ApiError(400, "project_id must be a short id such as P15")
        ids = [p["id"] for p in self.repo.projects()]
        if pid not in ids:
            raise ApiError(400, f"unknown project {pid!r}; known projects: {', '.join(ids)}")
        return pid

    def default_project(self) -> str:
        live = self.repo.live_project_ids()
        return live[0] if live else self.repo.projects()[-1]["id"]

    # ---- endpoints
    def health(self) -> dict:
        try:
            tables, live = len(self.repo.table_names), self.repo.live_project_ids()
        except SQLAlchemyError as e:
            log.warning("database check failed: %s", type(e).__name__)
            raise ApiError(503, "database unavailable") from e
        return {"status": "ok", **self.settings.public(), "tables": tables, "live_projects": live,
                "mode": self.mode, "model": getattr(self.llm, "model", None), "warning": self.llm_warning}

    def meta(self) -> dict:
        """Bootstrap data for the UI: projects with their towers and typologies, and the allowed enum values."""
        towers: dict[str, set[str]] = defaultdict(set)
        types: dict[str, set[str]] = defaultdict(set)
        for u in self.repo.units():
            towers[u["project"]].add(u["tower"])
            types[u["project"]].add(u["typology"])
        keys = ("id", "name", "status", "start_date", "end_date", "budget", "data_date", "target_handover",
                "launch_date")
        projects = [{**{k: p.get(k) for k in keys}, "towers": sorted(towers[p["id"]]),
                     "typologies": sorted(types[p["id"]])} for p in self.repo.projects()]
        return {"projects": projects, "default_project": self.default_project(),
                "kinds": _enum("find_similar_cases", "kind"), "typologies": _enum("sales_diagnosis", "typology"),
                "tools": [t["name"] for t in TOOL_SPECS]}

    def ask(self, req: AskRequest) -> dict:
        question = req.question.strip()
        if not question:
            raise ApiError(400, "question is empty")
        agent = _module("pi_mvp.agent")
        history = [t.model_dump() for t in req.history] or None
        cid = req.conversation_id or uuid.uuid4().hex
        with self._conversations_lock:
            prior = list(self._conversations.get(cid, [])) if history else []
        kwargs: dict[str, Any] = {"llm": self.llm, "history": history}
        if prior:
            kwargs["prior_outputs"] = prior
        result = self.call(agent.ask, question, self.repo, self.settings, **kwargs)
        self._remember(cid, result.get("tool_outputs") or [] if isinstance(result, dict) else [])
        return {**result, "conversation_id": cid} if isinstance(result, dict) else result

    def _remember(self, cid: str, outputs: list[dict]) -> None:
        """Keep a conversation's recent tool outputs on the server (bounded), never trusting client-sent text."""
        with self._conversations_lock:
            kept = (self._conversations.pop(cid, []) + [o for o in outputs if isinstance(o, dict)])[-MAX_KEPT_OUTPUTS:]
            self._conversations[cid] = kept
            while len(self._conversations) > MAX_CONVERSATIONS:
                self._conversations.popitem(last=False)

    def scenario(self, req: ScenarioRequest) -> dict:
        spec: dict[str, Any] = {}
        provenance: dict[str, Any] = {"parsed_by": "form", "assumptions": []}
        text = (req.text or "").strip()
        if text:
            parser = _module("pi_mvp.scenario_parser")
            parsed = self.call(parser.parse_scenario, text, llm=self.llm_fast)
            spec = {k: v for k, v in parsed.items() if k in SCENARIO_KEYS and v is not None}
            provenance = {"parsed_by": parsed.get("parsed_by", "rules"), "assumptions": parsed.get("assumptions") or []}
        spec.update(req.model_dump(exclude_none=True, exclude={"text"}))
        if "brent_change_pct" not in spec:
            raise ApiError(400, "give a scenario text or brent_change_pct")
        unsupported = [a for a in provenance["assumptions"] if "not a scenario driver" in str(a)]
        if unsupported and not spec.get("brent_change_pct") and not spec.get("steel_inputs_change_pct"):
            raise ApiError(400, "Only Brent (oil) and steel raw-material shocks are modelled; cement, bitumen, diesel "
                                "and other material shocks are not modelled yet. " + " ".join(unsupported))
        spec["project_id"] = self.check_project(spec.get("project_id") or self.default_project())
        out = self.tool("run_scenario", **spec)
        return {**out, "request": {"spec": spec, **provenance}}

    def cases(self, kind: str, project_id: str | None, k: int | None, situation: dict | None = None) -> dict:
        kind = _check_enum(kind, "find_similar_cases", "kind")
        pid = self.check_project(project_id) if project_id else None
        return self.tool("find_similar_cases", kind=kind, project_id=pid, k=k, situation=situation or None)

    def sales(self, pid: str, tower: str | None, typology: str | None) -> dict:
        typology = _check_enum(typology, "sales_diagnosis", "typology")
        return self.tool("sales_diagnosis", project_id=self.check_project(pid), tower=tower, typology=typology)

    def memory_search(self, q: str, kind: str | None, k: int | None) -> dict:
        query = q.strip()
        if not query:
            raise ApiError(400, "q (the search text) is empty")
        kind = _check_enum(kind, "search_memory", "kind")
        return self.tool("search_memory", query=query, kind=kind, k=k)

    def memory_build(self) -> dict:
        notes = _module("pi_mvp.memory_notes")
        return self.call(notes.build_memory, self.repo, self.settings, llm=self.llm_fast)

    def ontology_profile(self) -> dict:
        return self.call(_module("pi_mvp.ontology").profile_schema, self.settings.db_url)

    def ontology_draft(self) -> dict:
        ontology = _module("pi_mvp.ontology")
        profile = self.call(ontology.profile_schema, self.settings.db_url)
        layer = self.call(ontology.draft_semantic_layer, profile, llm=self.llm_fast)
        saved = ontology.save_draft(layer, self.settings)
        return {**layer, "saved_as": Path(saved).name}


    # ---- v4: swarm, factors, towers, what-if
    def start_swarm(self, req: SwarmRequest) -> dict:
        question = " ".join(req.question.split())
        if not question:
            raise ApiError(400, "question is empty")
        if req.project_id:
            pid = self.check_project(req.project_id)
            if not re.search(rf"\b{pid}\b", question, re.I):
                question = f"{question} (project {pid})"
        blackboard = _module("pi_mvp.swarm.blackboard")
        orchestrator = _module("pi_mvp.swarm.orchestrator")
        with self._swarms_lock:
            if sum(1 for b in self._swarms.values() if not b.done) >= MAX_RUNNING_SWARMS:
                raise ApiError(429, "too many swarm runs at once; wait for one to finish")
            board = blackboard.Blackboard(question)
            self._swarms[board.run_id] = board
            while len(self._swarms) > MAX_KEPT_SWARMS:
                oldest = next(iter(self._swarms))
                if not self._swarms[oldest].done:
                    break
                self._swarms.popitem(last=False)

        def work() -> None:
            try:
                orchestrator.run_swarm(question, self.repo, self.settings, llm=self.llm, max_agents=req.max_agents,
                                       rounds=req.rounds, board=board)
            except Exception as e:                          # noqa: BLE001 - logged; the client sees a generic error
                log.exception("swarm run failed")
                board.result = {"run_id": board.run_id, "error": "the swarm run failed; see the server log",
                                "kind": type(e).__name__}
                if not board.done:
                    board.post_event("orchestrator", "done", {"run_id": board.run_id})

        threading.Thread(target=work, name=f"swarm-{board.run_id[:8]}", daemon=True).start()
        return {"run_id": board.run_id, "question": question, "mode": self.mode,
                "model": getattr(self.llm, "model", None)}

    def board(self, run_id: str) -> Any:
        if not re.match(RUN_ID_PATTERN, run_id or ""):
            raise ApiError(404, "unknown run")
        with self._swarms_lock:
            board = self._swarms.get(run_id)
        if board is None:
            raise ApiError(404, "unknown run")
        return board

    def swarm_result(self, run_id: str) -> dict:
        board = self.board(run_id)
        if board.result is None:
            return {"run_id": run_id, "status": "running", "events": len(board.events())}
        return {"status": "done" if "error" not in board.result else "failed", **board.result}

    def swarm_events(self, run_id: str, after: int, accept: str) -> Response:
        board = self.board(run_id)
        secrets = _secrets(self.settings)
        if "application/json" in (accept or "") and "text/event-stream" not in (accept or ""):
            return self.json({"run_id": run_id, "done": board.done, "events": board.events(after)})

        def stream():
            for e in board.stream(after, timeout=120.0):
                body = render_json(e, secrets).decode("utf-8")
                yield f"id: {e['seq']}\nevent: {e['kind']}\ndata: {body}\n\n"
            yield "event: end\ndata: {}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={**NO_CACHE, "X-Accel-Buffering": "no"})

    def factors(self, q: str, domain: str | None, target: str | None, priority: str | None,
                measurable: bool | None) -> dict:
        catalogue = _module("pi_mvp.knowledge.catalogue")
        datamap = _module("pi_mvp.factors.datamap")
        try:
            hits = catalogue.search(q or "", target=target, domain=domain, priority=priority, k=1000)
        except ValueError as e:
            raise ApiError(400, str(e)) from e
        agreement = self._agreement_by_factor()
        out = []
        for h in hits:
            f = catalogue.factor(h["id"])
            links = datamap.CATALOGUE_LINKS.get(h["id"], [])
            if measurable is not None and bool(links) != measurable:
                continue
            out.append({"id": f["id"], "name": f["name"], "domain": f["domain"], "priority": f["priority"],
                        "affects": {t: {"direction": a.get("direction"), "strength": a.get("strength")}
                                    for t, a in f["affects"].items()},
                        "measurable": bool(links), "variables": links, "agreement": agreement.get(f["id"], []),
                        "n_evidence": len(f.get("evidence") or [])})
        return {"n": len(out), "factors": out, "domains": catalogue.domains()}

    def _agreement_by_factor(self) -> dict[str, list[dict]]:
        effects = _module("pi_mvp.factors.effects")
        out: dict[str, list[dict]] = defaultdict(list)
        for target in TARGETS:
            for e in effects.all_effects(self.repo, target):
                out[e["factor_id"]].append({"variable": e["variable"], "target": target,
                                            "agreement": e["agreement"]})
        return out

    def towers(self, target: str) -> dict:
        towers = _module("pi_mvp.factors.towers")
        out = self.tool("tower_compare", target=target, k=100)
        rows = {t["key"]: t for t in towers.tower_table(self.repo)}
        out["data"]["table"] = [{k: v for k, v in rows[f"{t['project_id']}-{t['tower']}"].items() if k != "factors"}
                                for t in out["data"]["towers"]]
        return out

    def catalogue_stats(self) -> dict:
        catalogue = _module("pi_mvp.knowledge.catalogue")
        datamap = _module("pi_mvp.factors.datamap")
        return {**catalogue.stats(), "domains": catalogue.domains(), "n_measurable": len(datamap.CATALOGUE_LINKS),
                "n_variables": len(datamap.DATA_MAP)}


# --------------------------------------------------------------------------------------------- routes
def _backend(request: Request) -> Backend:
    return request.app.state.backend


Api = Annotated[Backend, Depends(_backend)]
router = APIRouter(prefix="/api")
ui_router = APIRouter(include_in_schema=False)


@router.get("/health", response_model=None)
def health(b: Api) -> dict:
    return b.health()


@router.get("/settings", response_model=None)
def public_settings(b: Api) -> dict:
    return b.settings.public()


@router.get("/meta", response_model=None)
def meta(b: Api) -> dict:
    return b.meta()


@router.get("/projects", response_model=None)
def projects(b: Api) -> dict:
    return b.tool("list_projects")


@router.post("/ask", response_model=None)
def ask(req: AskRequest, b: Api) -> dict:
    return b.ask(req)


@router.post("/scenario", response_model=None)
def scenario(req: ScenarioRequest, b: Api) -> dict:
    return b.scenario(req)


@router.get("/loss/{pid}", response_model=None)
def loss(pid: str, b: Api) -> dict:
    return b.tool("loss_outlook", project_id=b.check_project(pid))


@router.get("/delivery/{pid}", response_model=None)
def delivery(pid: str, b: Api, runs: Annotated[int | None, Query(ge=100, le=5000)] = None) -> dict:
    return b.tool("delivery_outlook", project_id=b.check_project(pid), runs=runs)


@router.get("/sales/{pid}", response_model=None)
def sales(pid: str, b: Api, tower: Annotated[str | None, Query(max_length=16)] = None,
          typology: Annotated[str | None, Query(max_length=8)] = None) -> dict:
    if tower and not re.match(TOWER_PATTERN, tower):
        raise ApiError(400, "tower must be a short label such as T2")
    return b.sales(pid, tower or None, typology or None)


@router.get("/cases", response_model=None)
def cases(b: Api, kind: Annotated[str, Query(max_length=40)],
          project_id: Annotated[str | None, Query(max_length=32)] = None,
          k: Annotated[int | None, Query(ge=1, le=30)] = None,
          stage: Annotated[float | None, Query(ge=0, le=1)] = None,
          steel_3m: Annotated[float | None, Query(ge=-0.8, le=3)] = None,
          brent_3m: Annotated[float | None, Query(ge=-0.8, le=3)] = None,
          sales_vs_plan: Annotated[float | None, Query(ge=0, le=5)] = None,
          spi: Annotated[float | None, Query(ge=0, le=3)] = None,
          labour_gap: Annotated[float | None, Query(ge=0, le=1)] = None,
          monsoon: Annotated[int | None, Query(ge=0, le=1)] = None) -> dict:
    """Past cases like a situation: today's data for the project, with any feature the user is seeing overridden
    ("we are seeing a 15% steel rise": steel_3m=0.15). Changes are fractions."""
    given = {"stage": stage, "steel_3m": steel_3m, "brent_3m": brent_3m, "sales_vs_plan": sales_vs_plan, "spi": spi,
             "labour_gap": labour_gap, "monsoon": monsoon}
    return b.cases(kind, project_id or None, k, {f: v for f, v in given.items() if v is not None})


@router.get("/memory/search", response_model=None)
def memory_search(b: Api, q: Annotated[str, Query(max_length=500)],
                  kind: Annotated[str | None, Query(max_length=40)] = None,
                  k: Annotated[int | None, Query(ge=1, le=20)] = None) -> dict:
    return b.memory_search(q, kind or None, k)


@router.post("/memory/build", response_model=None)
def memory_build(b: Api) -> dict:
    return b.memory_build()


@router.get("/ontology/profile", response_model=None)
def ontology_profile(b: Api) -> dict:
    return b.ontology_profile()


@router.post("/ontology/draft", response_model=None)
def ontology_draft(b: Api) -> dict:
    return b.ontology_draft()


@router.post("/swarm", response_model=None)
def swarm_start(req: SwarmRequest, b: Api) -> dict:
    return b.start_swarm(req)


@router.get("/swarm/{run_id}/events", response_model=None)
def swarm_events(run_id: str, request: Request, b: Api, after: Annotated[int, Query(ge=0, le=100_000)] = 0) -> Response:
    return b.swarm_events(run_id, after, request.headers.get("accept", ""))


@router.get("/swarm/{run_id}", response_model=None)
def swarm_result(run_id: str, b: Api) -> dict:
    return b.swarm_result(run_id)


@router.get("/factors", response_model=None)
def factors(b: Api, q: Annotated[str, Query(max_length=200)] = "",
            domain: Annotated[str | None, Query(max_length=40)] = None,
            target: Annotated[str | None, Query(max_length=40)] = None,
            priority: Annotated[str | None, Query(max_length=10)] = None,
            measurable: bool | None = None) -> dict:
    return b.factors(q, domain, target, priority, measurable)


@router.get("/factors/{factor_id}", response_model=None)
def factor(factor_id: Annotated[str, Path_(pattern=r"^[A-Za-z0-9_-]{1,60}$")], b: Api) -> dict:
    return b.tool("factor_detail", factor_id=factor_id)


@router.get("/effects/{target}", response_model=None)
def effects(target: str, b: Api) -> dict:
    if target not in TARGETS:
        raise ApiError(400, f"target must be one of {', '.join(TARGETS)}")
    return b.tool("all_effects", target=target)


@router.get("/towers", response_model=None)
def towers(b: Api, target: Annotated[str, Query(max_length=40)] = "sales_velocity") -> dict:
    return b.towers(target)


@router.get("/towers/{pid}/{tower}", response_model=None)
def tower(pid: str, tower: Annotated[str, Path_(pattern=TOWER_PATTERN)], b: Api) -> dict:
    return b.tool("tower_profile", project_id=b.check_project(pid), tower=tower)


@router.post("/whatif", response_model=None)
def whatif(req: WhatIfRequest, b: Api) -> dict:
    pid = b.check_project(req.project_id or b.default_project())
    return b.tool("what_if", changes=req.changes, project_id=pid, horizon_months=req.horizon_months)


@router.get("/validation", response_model=None)
def validation(b: Api) -> dict:
    return b.tool("validation_report")


@router.get("/catalogue/stats", response_model=None)
def catalogue_stats(b: Api) -> dict:
    return b.catalogue_stats()


@ui_router.get("/")
def index() -> FileResponse:
    return FileResponse(UI_DIR / "index.html", media_type="text/html; charset=utf-8", headers=NO_CACHE)


@ui_router.get("/ui/{name}")
def asset(name: str) -> FileResponse:
    media = UI_ASSETS.get(name)                      # allow-list: no other file in the package can be read
    if media is None:
        raise ApiError(404, "not found")
    return FileResponse(UI_DIR / name, media_type=media, headers=NO_CACHE)


# --------------------------------------------------------------------------------------------- app factory
def _validation_message(exc: RequestValidationError) -> str:
    """Field and reason only; the submitted values are never echoed."""
    parts = []
    for err in exc.errors()[:5]:
        loc = ".".join(str(p) for p in err.get("loc", ()) if p not in ("body", "query", "path"))
        if not loc and err.get("type") == "model_attributes_type":
            parts.append("body: send a JSON object with Content-Type: application/json")
        else:
            parts.append(f"{loc or 'request'}: {err.get('msg', 'invalid')}")
    return "invalid request: " + "; ".join(parts)


def _install_error_handlers(app: FastAPI, backend: Backend) -> None:
    async def api_error(_: Request, exc: ApiError) -> Response:
        return backend.json({"error": exc.message}, exc.status)

    async def invalid(_: Request, exc: RequestValidationError) -> Response:
        return backend.json({"error": _validation_message(exc)}, 400)

    async def http_error(_: Request, exc: StarletteHTTPException) -> Response:
        resp = backend.json({"error": str(exc.detail)}, exc.status_code)
        resp.headers.update(exc.headers or {})
        return resp

    app.add_exception_handler(ApiError, api_error)
    app.add_exception_handler(RequestValidationError, invalid)
    app.add_exception_handler(StarletteHTTPException, http_error)


def _guard(backend: Backend, hosts: frozenset[str] | None
           ) -> Callable[[Request, Callable[[Request], Awaitable[Response]]], Awaitable[Response]]:
    """Host allow-list, cross-site POST refusal, security headers, and a last-resort 500 without internals."""
    async def dispatch(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        host_header = request.headers.get("host", "")
        origin = request.headers.get("origin")
        if hosts is not None and _hostname(host_header) not in hosts:
            response = backend.json({"error": "host not allowed"}, 400)
        elif request.method not in SAFE_METHODS and origin and urlsplit(origin).netloc != host_header:
            response = backend.json({"error": "cross-site request refused"}, 403)
        else:
            try:
                response = await call_next(request)
            except Exception:                               # noqa: BLE001 - logged here, generic message out
                log.exception("unhandled error on %s %s", request.method, request.url.path)
                response = backend.json({"error": "internal error; see the server log"}, 500)
        response.headers.update(SECURITY_HEADERS)
        return response
    return dispatch


def create_app(settings: Settings | None = None, *, llm: Any = None, llm_fast: Any = None,
               allowed_hosts: Iterable[str] | None = None) -> FastAPI:
    """The FastAPI app. ``llm``/``llm_fast`` inject model clients (tests); otherwise ``make_llm(settings)``."""
    backend = Backend(settings or Settings.from_env(), llm=llm, llm_fast=llm_fast)
    app = FastAPI(title="Precision Intelligence MVP", version="0.1.0", docs_url=None, redoc_url=None,
                  openapi_url="/api/openapi.json", default_response_class=backend.response_class,
                  max_body_size=MAX_BODY_BYTES)
    app.state.backend = backend
    _install_error_handlers(app, backend)
    app.add_middleware(BaseHTTPMiddleware, dispatch=_guard(backend, _allowed_hosts(allowed_hosts)))
    app.include_router(router)
    app.include_router(ui_router)
    return app
