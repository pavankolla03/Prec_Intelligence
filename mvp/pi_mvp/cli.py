"""Command line for the MVP: build the synthetic demo database, ask one question, or serve the API and web UI.

    python -m pi_mvp.cli demo-db [--path FILE] [--if-missing]
    python -m pi_mvp.cli ask "Will P15 hand over on time?" [--json]
    python -m pi_mvp.cli swarm "question" [--live] [--agents 6] [--rounds 2]
    python -m pi_mvp.cli serve [--host 127.0.0.1] [--port 8765]

Settings come from the environment (and the optional, git-ignored mvp/.env); see pi_mvp/config.py. With no
OpenRouter key the answers come from the offline router, which uses the same deterministic tools. The server binds
to 127.0.0.1 unless told otherwise, so it is reachable only from this machine.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from pi_mvp.config import Settings

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def _demo_path(settings: Settings, explicit: str | None) -> Path:
    from pi_mvp.api import DEMO_DB_NAME, sqlite_path
    if explicit:
        return Path(explicit)
    return sqlite_path(settings.db_url) or settings.var_dir / DEMO_DB_NAME


def cmd_demo_db(args: argparse.Namespace, settings: Settings) -> int:
    """Build (or rebuild) the synthetic demo SQLite database. Deterministic: the same seed gives the same data."""
    from pi_mvp.data.ccs_demo import build_demo_db
    path = _demo_path(settings, args.path)
    if args.if_missing and path.exists():
        print(f"demo database already present: {path}")
        return 0
    print(f"built demo database: {build_demo_db(path)}")
    return 0


def _footer(result: dict) -> str:
    mode = {"llm": f"AI ({result.get('model')})",
            "offline-fallback": f"composed from tool outputs ({result.get('fallback') or 'AI reply unusable'})"
            }.get(result.get("mode"), "offline")
    problems = [*(result.get("ungrounded") or []),
                *(f"{x} (opposite meaning)" for x in result.get("wrong_direction") or []),
                *(f"{x} (wrong case kind)" for x in result.get("mislabelled") or [])]
    grounded = "grounded" if result.get("grounded") else f"UNGROUNDED {problems}"
    tools = ", ".join(step.get("tool", "?") for step in result.get("tool_trace") or []) or "none"
    return f"-- mode: {mode} | {grounded} | tools: {tools}"


def cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    """Answer one question with the agent and print the Markdown answer (or the full JSON with --json)."""
    from pi_mvp.api import ensure_demo_db, make_llms
    from pi_mvp.data.repository import Repository
    ensure_demo_db(settings)
    llm, _, warning = make_llms(settings)
    if warning:
        print(warning, file=sys.stderr)
    agent = importlib.import_module("pi_mvp.agent")
    result = agent.ask(args.question, Repository(settings.db_url), settings, llm=llm)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        print(result.get("answer_md", ""))
        print()
        print(_footer(result))
    return 0


def cmd_swarm(args: argparse.Namespace, settings: Settings) -> int:
    """Answer one question with the agent swarm. Offline agents unless --live (then the configured model)."""
    from pi_mvp.api import ensure_demo_db, make_llms
    from pi_mvp.data.repository import Repository
    from pi_mvp.swarm.orchestrator import run_swarm
    ensure_demo_db(settings)
    llm = None
    if args.live:
        llm, _, warning = make_llms(settings)
        if warning:
            print(warning, file=sys.stderr)
    progress = (lambda e: print(f"  [{e['agent']}] {e['kind']}", file=sys.stderr)) if args.verbose else None
    result = run_swarm(args.question, Repository(settings.db_url), settings, llm=llm, max_agents=args.agents,
                       rounds=args.rounds, on_event=progress)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    print(result["answer_md"])
    print()
    domains = len({f["domain"] for f in result["findings"]})
    mode = f"AI ({result['model']})" if result["mode"] == "llm" else "offline agents"
    grounded = "grounded" if result["grounded"] else f"UNGROUNDED {result['ungrounded']}"
    degraded = f" | offline fallback: {', '.join(result['degraded'])}" if result["degraded"] else ""
    print(f"-- swarm: {mode} | {grounded} | {len(result['findings'])} findings from {domains} domains | "
          f"{result['usage']['llm_calls']} LLM calls | {result['elapsed_s']}s{degraded}")
    return 0


def cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    """Start uvicorn with the API and the web UI."""
    import uvicorn

    from pi_mvp.api import create_app
    if args.host not in LOOPBACK:
        print(f"warning: serving on {args.host}; other machines can reach this app. Add the name they use to "
              "PI_ALLOWED_HOSTS, and expose it only on a trusted network.", file=sys.stderr)
    app = create_app(settings)
    print(f"Precision Intelligence on http://{args.host}:{args.port}  (mode: {app.state.backend.mode})", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m pi_mvp.cli", description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo-db", help="build the synthetic demo database")
    demo.add_argument("--path", help="SQLite file to write (default: the configured demo database)")
    demo.add_argument("--if-missing", action="store_true", help="do nothing if the file already exists")
    demo.set_defaults(func=cmd_demo_db)

    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true", help="print the full result as JSON")
    ask.set_defaults(func=cmd_ask)

    swarm = sub.add_parser("swarm", help="answer one question with the agent swarm")
    swarm.add_argument("question")
    swarm.add_argument("--live", action="store_true", help="use the configured model (default: offline agents)")
    swarm.add_argument("--agents", type=int, default=6, help="domain agents (default 6)")
    swarm.add_argument("--rounds", type=int, default=2, choices=(1, 2), help="rounds (default 2)")
    swarm.add_argument("--verbose", action="store_true", help="print the event stream to stderr")
    swarm.add_argument("--json", action="store_true", help="print the full result as JSON")
    swarm.set_defaults(func=cmd_swarm)

    serve = sub.add_parser("serve", help="serve the API and the web UI")
    serve.add_argument("--host", default=DEFAULT_HOST, help=f"interface to bind (default {DEFAULT_HOST})")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port (default {DEFAULT_PORT})")
    serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None, settings: Settings | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args, settings or Settings.from_env())


if __name__ == "__main__":
    raise SystemExit(main())
