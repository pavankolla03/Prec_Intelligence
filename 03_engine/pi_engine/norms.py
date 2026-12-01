"""Engineering consumption norms: what a piece of work *should* consume.

theoretical_qty(material) = sum over activities of executed_qty(activity) x norm(activity, material)
allowable_qty(material)   = sum over activities of executed_qty x norm x (1 + allowable_wastage%)

Norms are versioned (norm_set name + version) and every value carries its source, so a variance can
always be traced to "IS 10067 constant" vs "CPWD DSR coefficient" vs "client mix design".
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Norm:
    activity: str
    material: str
    qty: float
    uom: str
    allowable_wastage_pct: float
    kind: str
    source: str


@dataclass(frozen=True)
class ActivityDef:
    code: str
    name: str
    unit: str
    cost_code: str


@dataclass
class NormSet:
    name: str
    version: str
    status: str
    activities: dict[str, ActivityDef]
    norms: list[Norm]

    def for_activity(self, activity: str) -> list[Norm]:
        return [n for n in self.norms if n.activity == activity]

    def requirement(self, executed: dict[str, float]) -> dict[str, dict]:
        """Theoretical and allowable material quantities for executed work (activity -> qty)."""
        out: dict[str, dict] = {}
        for activity, qty in executed.items():
            if activity not in self.activities:
                raise KeyError(f"activity '{activity}' is not defined in norm set {self.name} v{self.version}")
            for n in self.for_activity(activity):
                rec = out.setdefault(n.material, {"theoretical": 0.0, "allowable": 0.0, "uom": n.uom,
                                                  "by_activity": {}, "sources": set()})
                theo = qty * n.qty
                rec["theoretical"] += theo
                rec["allowable"] += theo * (1 + n.allowable_wastage_pct / 100.0)
                rec["by_activity"][activity] = rec["by_activity"].get(activity, 0.0) + theo
                rec["sources"].add(n.source)
        for rec in out.values():
            rec["allowable_pct"] = (rec["allowable"] / rec["theoretical"] - 1) if rec["theoretical"] > 0 else 0.0
            rec["sources"] = sorted(rec["sources"])
        return out


def load_norms(path: str | Path) -> NormSet:
    data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    acts = {a["code"]: ActivityDef(a["code"], a["name"], a["unit"], a["cost_code"]) for a in data["activity"]}
    norms = [Norm(n["activity"], n["material"], float(n["qty"]), n["uom"], float(n["allowable_wastage_pct"]),
                  n["kind"], n["source"]) for n in data["norm"]]
    seen = set()
    for n in norms:
        if n.activity not in acts:
            raise ValueError(f"norm references unknown activity {n.activity}")
        key = (n.activity, n.material)
        if key in seen:
            raise ValueError(f"duplicate norm {key}")
        seen.add(key)
    return NormSet(data["name"], str(data["version"]), data["status"], acts, norms)
