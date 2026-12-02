"""The shared blackboard of one swarm run: an append-only event log plus the findings agents post.

Thread-safe (one lock and a condition). Events: {seq, ts, agent, kind, payload}, kind one of KINDS. Findings:
{id, agent, domain, round, kind, claim, target, direction, factor_ids, variables, numbers, tool_refs, evidence,
confidence, check, grounded, conflicts_with}. `stream(after)` yields events as they arrive until the run is done,
so the API can relay them as Server-Sent Events.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Iterator

KINDS = ("plan", "thinking", "tool_call", "tool_result", "finding", "check", "answer", "error", "done")
EVIDENCE = ("research", "data", "both")
CONFIDENCE = ("high", "medium", "low")
FINDING_KINDS = ("outlook", "effect", "research", "link")    # outlook: a project-level result (what-if, tower ...)
MAX_EVENTS = 5000


class Blackboard:
    def __init__(self, question: str = "", run_id: str | None = None):
        self.run_id = run_id or uuid.uuid4().hex                # 128 random bits: not guessable
        self.question = question
        self.started = time.time()
        self._events: list[dict] = []
        self._findings: list[dict] = []
        self._outputs: list[dict] = []
        self._cond = threading.Condition()
        self.done = False
        self.result: dict | None = None

    # ---------------------------------------------------------------------------------------------- events
    def post_event(self, agent: str, kind: str, payload: dict | None = None) -> int:
        if kind not in KINDS:
            raise ValueError(f"unknown event kind {kind!r}")
        with self._cond:
            if len(self._events) >= MAX_EVENTS and kind not in ("answer", "done", "error"):
                return -1
            seq = len(self._events) + 1
            self._events.append({"seq": seq, "ts": round(time.time() - self.started, 3), "agent": agent,
                                 "kind": kind, "payload": payload or {}})
            if kind == "done":
                self.done = True
            self._cond.notify_all()
            return seq

    def events(self, after_seq: int = 0) -> list[dict]:
        with self._cond:
            return [dict(e) for e in self._events[max(0, int(after_seq)):]]

    def stream(self, after_seq: int = 0, timeout: float = 120.0, poll: float = 1.0) -> Iterator[dict]:
        """Yield events after `after_seq` as they arrive; stop after the done event or `timeout` seconds of silence."""
        seq, idle = int(after_seq), 0.0
        while True:
            with self._cond:
                if len(self._events) <= seq and not self.done:
                    self._cond.wait(poll)
                new = [dict(e) for e in self._events[seq:]]
                finished = self.done
            if new:
                idle = 0.0
                for e in new:
                    seq = e["seq"]
                    yield e
            elif finished:
                return
            else:
                idle += poll
                if idle >= timeout:
                    return

    # ---------------------------------------------------------------------------------------------- tool outputs
    def add_output(self, output: dict) -> int:
        """Keep a tool output (for grounding and the cross-check); returns its index."""
        with self._cond:
            self._outputs.append(output)
            return len(self._outputs) - 1

    def outputs(self) -> list[dict]:
        with self._cond:
            return list(self._outputs)

    # ---------------------------------------------------------------------------------------------- findings
    def add_finding(self, agent: str, domain: str, claim: str, *, round_no: int = 1, target: str | None = None,
                    direction: str | None = None, factor_ids: list[str] | None = None,
                    variables: list[str] | None = None, numbers: list[str] | None = None,
                    tool_refs: list[int] | None = None, evidence: str = "data", confidence: str = "medium",
                    builds_on: list[str] | None = None, kind: str = "effect") -> dict:
        claim = " ".join(str(claim or "").split())[:600]
        if not claim:
            raise ValueError("a finding needs a claim")
        with self._cond:
            finding = {"id": f"F{len(self._findings) + 1}", "agent": agent, "domain": domain, "round": round_no,
                       "kind": kind if kind in FINDING_KINDS else "effect",
                       "claim": claim, "target": target, "direction": direction if direction in ("+", "-") else None,
                       "factor_ids": [str(f) for f in (factor_ids or [])][:6],
                       "variables": [str(v) for v in (variables or [])][:6],
                       "numbers": [str(n) for n in (numbers or [])][:8], "tool_refs": list(tool_refs or []),
                       "evidence": evidence if evidence in EVIDENCE else "research",
                       "confidence": confidence if confidence in CONFIDENCE else "low",
                       "builds_on": list(builds_on or []), "check": "untested", "grounded": None,
                       "conflicts_with": []}
            self._findings.append(finding)
        self.post_event(agent, "finding", finding)
        return finding

    def findings(self) -> list[dict]:
        with self._cond:
            return [dict(f) for f in self._findings]

    def update_finding(self, fid: str, **fields: object) -> None:
        with self._cond:
            for f in self._findings:
                if f["id"] == fid:
                    f.update(fields)

    def summary(self, exclude_agent: str | None = None, limit: int = 20) -> list[dict]:
        """A compact view of the board for an agent to read (no tool data)."""
        return [{k: f[k] for k in ("id", "agent", "domain", "kind", "claim", "target", "direction", "factor_ids", "variables",
                                   "evidence", "confidence", "check")}
                for f in self.findings() if f["agent"] != exclude_agent][:limit]
