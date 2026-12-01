"""Construction rules engine: versioned decision tables, safe expressions, explainable results.

A rule is a TOML file reviewed and approved by a domain expert (QS / project controls lead):
  id, version, status, effective_from, subject (project | cost_code | material | activity | invoice_line)
  inputs      the metric names the rule needs (validated against every row expression)
  [[row]]     decision table, hit policy FIRST (top-most matching row wins, like DMN 'F')
  impact      expression giving the INR impact used for ranking alerts
  recommendation  text template filled with the inputs ({wastage_pct:.1%})
  [[test]]    embedded test cases; a rule cannot be approved unless its tests pass
Expressions use a whitelisted subset of Python syntax (comparisons, boolean logic, arithmetic, abs/min/
max/round). No attribute access, indexing, imports, lambdas or comprehensions, so rule text cannot run
arbitrary code. Every evaluation records inputs, matched row and a SHA-256 evidence hash.
"""
from __future__ import annotations

import ast
import hashlib
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .lineage import sha256_of

SAFE_NODES = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd,
              ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Compare, ast.Eq, ast.NotEq,
              ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Name, ast.Load, ast.Constant,
              ast.Call, ast.Tuple, ast.List, ast.IfExp)
SAFE_FUNCS = {"abs": abs, "min": min, "max": max, "round": round}
SEVERITIES = ("low", "medium", "high", "critical")


class RuleError(ValueError):
    pass


def compile_expr(src: str):
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as e:
        raise RuleError(f"syntax error in '{src}': {e.msg}") from None
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, SAFE_NODES):
            raise RuleError(f"'{type(node).__name__}' is not allowed in rule expressions: {src}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_FUNCS or node.keywords:
                raise RuleError(f"only abs/min/max/round may be called: {src}")
        if isinstance(node, ast.Name) and node.id not in SAFE_FUNCS:
            names.add(node.id)
    return compile(tree, "<rule>", "eval"), names


def eval_expr(code, ctx: dict) -> Any:
    return eval(code, {"__builtins__": {}}, {**SAFE_FUNCS, **ctx})  # noqa: S307 (AST-whitelisted)


@dataclass
class Row:
    label: str
    when: str
    severity: str
    code: Any = field(repr=False, default=None)


@dataclass
class Rule:
    id: str
    version: int
    title: str
    module: str
    subject: str
    status: str
    effective_from: str
    owner: str
    description: str
    inputs: list[str]
    rows: list[Row]
    impact: str | None
    recommendation: str
    tests: list[dict]
    body_sha256: str
    source_text: str = field(repr=False, default="")
    impact_code: Any = field(repr=False, default=None)


@dataclass
class RuleResult:
    rule_id: str
    version: int
    title: str
    subject_ref: str
    fired: bool
    severity: str | None
    row_label: str | None
    impact_inr: float | None
    recommendation: str | None
    inputs: dict
    evidence_sha256: str

    def as_dict(self) -> dict:
        return asdict(self)


def load_rule(path: str | Path) -> Rule:
    text = Path(path).read_text(encoding="utf-8")
    d = tomllib.loads(text)
    rows = []
    for r in d.get("row", []):
        if r["severity"] not in SEVERITIES:
            raise RuleError(f"{d['id']}: unknown severity {r['severity']}")
        code, names = compile_expr(r["when"])
        missing = names - set(d["inputs"])
        if missing:
            raise RuleError(f"{d['id']} row '{r['label']}' uses undeclared inputs {sorted(missing)}")
        rows.append(Row(r["label"], r["when"], r["severity"], code))
    if not rows:
        raise RuleError(f"{d['id']}: a rule needs at least one row")
    impact_code = None
    if d.get("impact"):
        impact_code, names = compile_expr(d["impact"])
        if names - set(d["inputs"]):
            raise RuleError(f"{d['id']}: impact uses undeclared inputs {sorted(names - set(d['inputs']))}")
    return Rule(d["id"], int(d["version"]), d["title"], d["module"], d["subject"], d["status"],
                str(d["effective_from"]), d["owner"], d.get("description", "").strip(), list(d["inputs"]), rows,
                d.get("impact"), d.get("recommendation", ""), d.get("test", []),
                hashlib.sha256(text.encode("utf-8")).hexdigest(), text, impact_code)


class _SafeFormat(dict):
    def __missing__(self, key):
        return "{" + key + "}"


def evaluate(rule: Rule, ctx: dict, subject_ref: str = "") -> RuleResult:
    missing = [k for k in rule.inputs if k not in ctx]
    if missing:
        raise RuleError(f"{rule.id}: missing inputs {missing} for {subject_ref}")
    inputs = {k: ctx[k] for k in rule.inputs}
    if any(v is None for v in inputs.values()):
        # Unknown data never fires silently: report as not evaluable.
        return RuleResult(rule.id, rule.version, rule.title, subject_ref, False, None, "not evaluable (missing data)",
                          None, None, inputs, sha256_of([rule.id, rule.version, subject_ref, inputs]))
    for row in rule.rows:
        if eval_expr(row.code, inputs):
            impact = float(eval_expr(rule.impact_code, inputs)) if rule.impact_code is not None else None
            try:
                rec = rule.recommendation.format_map(_SafeFormat({**ctx}))
            except (ValueError, TypeError):
                rec = rule.recommendation
            return RuleResult(rule.id, rule.version, rule.title, subject_ref, True, row.severity, row.label, impact, rec,
                              inputs, sha256_of([rule.id, rule.version, rule.body_sha256, subject_ref, inputs, row.label]))
    return RuleResult(rule.id, rule.version, rule.title, subject_ref, False, None, None, None, None, inputs,
                      sha256_of([rule.id, rule.version, rule.body_sha256, subject_ref, inputs, None]))


def run_tests(rule: Rule) -> list[tuple[str, bool, str]]:
    results = []
    for t in rule.tests:
        r = evaluate(rule, t["inputs"], subject_ref=f"test:{t['name']}")
        ok = r.fired == t["expect_fired"] and (not t["expect_fired"] or r.severity == t.get("expect_severity"))
        results.append((t["name"], ok, f"fired={r.fired} severity={r.severity}"))
    return results


class RuleBook:
    """All rule files in a directory; picks the latest approved version effective at a date."""

    def __init__(self, directory: str | Path):
        self.rules: list[Rule] = [load_rule(p) for p in sorted(Path(directory).glob("*.toml"))]
        keys = [(r.id, r.version) for r in self.rules]
        if len(keys) != len(set(keys)):
            raise RuleError("duplicate rule id+version")

    def active(self, as_of: str, subject: str | None = None) -> list[Rule]:
        best: dict[str, Rule] = {}
        for r in self.rules:
            if r.status != "approved" or r.effective_from > as_of or (subject and r.subject != subject):
                continue
            if r.id not in best or r.version > best[r.id].version:
                best[r.id] = r
        return [best[k] for k in sorted(best)]

    def test_all(self) -> dict[str, list[tuple[str, bool, str]]]:
        return {f"{r.id} v{r.version}": run_tests(r) for r in self.rules}
