"""Data-quality checks and a 0-100 score that gates which analytics may run.

Gate policy (configurable): score >= 80 -> forecasts published; 60-80 -> published with a warning;
< 60 -> forecasts suppressed (rule DQ-001), only descriptive variances shown.
Issues are recorded, never silently "fixed": the client confirms, corrects or waives each one.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date

PENALTY = {"blocker": 25, "error": 10, "warning": 3, "info": 0}


@dataclass(frozen=True)
class DQIssue:
    check_code: str
    severity: str
    entity: str
    entity_ref: str
    message: str

    def as_dict(self) -> dict:
        return asdict(self)


def check_project(project: dict, budget_total: float, budget_lines: dict[str, float], txns: list[dict],
                  progress_series: dict[str, list[tuple[date, float]]], as_of: date,
                  stock_max_age_days: int = 45) -> tuple[list[DQIssue], float]:
    issues: list[DQIssue] = []
    pid = project["project_code"]
    for f in ("built_up_area_sqft", "start_date", "planned_finish_date", "quality_grade"):
        if project.get(f) in (None, ""):
            issues.append(DQIssue("DQ-REQ-FIELD", "error", "project", pid, f"missing {f}"))
    s = sum(budget_lines.values())
    if budget_total and abs(s - budget_total) / budget_total > 0.005:
        issues.append(DQIssue("DQ-BUDGET-SUM", "error", "budget", pid,
                              f"budget lines sum to {s:,.0f} but approved total is {budget_total:,.0f}"))
    seen_docs: dict[tuple, int] = {}
    last_count: dict[str, date] = {}
    for t in txns:
        ref = t.get("doc_no") or "?"
        if t["qty"] < 0:
            issues.append(DQIssue("DQ-NEG-QTY", "error", "material_txn", ref, f"negative quantity for {t['material']}"))
        if not (project["start_date"] <= t["txn_date"] <= as_of):
            issues.append(DQIssue("DQ-DATE-RANGE", "warning", "material_txn", ref,
                                  f"{t['txn_date']} outside project window {project['start_date']}..{as_of}"))
        if t["txn_type"] == "RECEIPT":
            if t.get("rate") is None:
                issues.append(DQIssue("DQ-RATE-MISSING", "warning", "material_txn", ref, "receipt without rate"))
            key = (t.get("supplier"), t.get("doc_no"), t["material"])
            seen_docs[key] = seen_docs.get(key, 0) + 1
        if t["txn_type"] == "STOCK_COUNT":
            last_count[t["material"]] = max(last_count.get(t["material"], t["txn_date"]), t["txn_date"])
    for (sup, doc, mat), k in seen_docs.items():
        if k > 1 and doc:
            issues.append(DQIssue("DQ-DUP-DOC", "error", "material_txn", f"{sup}/{doc}",
                                  f"document {doc} from {sup} recorded {k} times for {mat}"))
    for mat, d in last_count.items():
        if (as_of - d).days > stock_max_age_days:
            issues.append(DQIssue("DQ-STOCK-STALE", "warning", "stock", mat, f"last stock count {d} is older than {stock_max_age_days} days"))
    for code, series in progress_series.items():
        vals = [v for _, v in sorted(series)]
        if any(b < a - 1e-9 for a, b in zip(vals, vals[1:])):
            issues.append(DQIssue("DQ-PROGRESS-MONO", "error", "progress", code, "cumulative % complete decreases over time"))
    score = max(0.0, 100.0 - sum(PENALTY[i.severity] for i in issues))
    return issues, score
