"""Pattern memory: "has this happened before, what did we do, what worked, and what should we do now?" (D18 §5.1).

This is case-based reasoning (CBR) without AI.
  - A case is an episode from a past project:
      - the situation at onset (a signature of standardised features: stage, steel and Brent 3-month changes, CPI,
        SPI, sales vs plan, collection delay, labour gap, monsoon);
      - the action the team took;
      - the measured outcome six months later;
      - the consultant's takeaway.
  - Search. Given a situation, the engine:
      - finds the nearest cases by weighted distance on z-scores;
      - reports how often the pattern recurred (cases and projects above a similarity threshold);
      - groups the neighbours by action, with outcome statistics, so the comparison is "what happened when we did X
        vs Y in situations like this";
      - shows which features matched and which differed, so the user can judge the analogy.
  - Validation. Leave-one-project-out: each case's outcome is predicted from its neighbours in OTHER projects that
    took the same action, and the error is compared with the same-action average over all other projects. If
    similarity does not beat the plain average, the engine says so.

This is what MeMo and Auto Ontology promise ("recall what we know"), done so that every answer IS the past cases,
traceable to their projects and months (D17).
"""
from __future__ import annotations

import statistics
from collections import defaultdict

import numpy as np


class CaseBase:
    def __init__(self, cases: list[dict], features: list[str], weights: dict[str, float] | None = None):
        self.cases = cases
        self.features = features
        self.w = np.array([(weights or {}).get(f, 1.0) for f in features])
        M = np.array([[c["features"][f] for f in features] for c in cases])
        self.mu = M.mean(axis=0)
        self.sd = np.where(M.std(axis=0) > 1e-12, M.std(axis=0), 1.0)
        self.Z = (M - self.mu) / self.sd

    def z(self, situation: dict) -> np.ndarray:
        return (np.array([situation[f] for f in self.features]) - self.mu) / self.sd

    def weights_for(self, profile: dict[str, float] | None) -> np.ndarray:
        """A situation profile (feature → weight; unlisted features get 0.1) or the default weights."""
        return self.w if profile is None else np.array([profile.get(f, 0.1) for f in self.features])

    def _dist(self, zq: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        w = self.w if w is None else w
        return np.sqrt(((self.Z - zq) ** 2 * w).sum(axis=1) / w.sum())

    def search(self, situation: dict, k: int = 5, kind: str | None = None, exclude_project: str | None = None,
               profile: dict[str, float] | None = None) -> list[dict]:
        zq = self.z(situation)
        w = self.weights_for(profile)
        d = self._dist(zq, w)
        out = []
        for i in np.argsort(d):
            c = self.cases[i]
            if (kind and c["kind"] != kind) or (exclude_project and c["project"] == exclude_project):
                continue
            key = [j for j in range(len(self.features)) if w[j] >= 1.0] or list(range(len(self.features)))
            diff = {j: abs(self.Z[i][j] - zq[j]) for j in key}           # in standard deviations, key features only
            ranked = sorted(key, key=lambda j: diff[j])
            out.append({**c, "similarity": float(1 / (1 + d[i])),
                        "matches_on": [self.features[j] for j in ranked[:3] if diff[j] <= 1.0],
                        "differs_on": [self.features[j] for j in ranked[::-1][:2] if diff[j] > 1.0]})
            if len(out) >= k:
                break
        return out

    def repeated(self, situation: dict, threshold: float = 0.55, kind: str | None = None,
                 profile: dict[str, float] | None = None) -> dict:
        d = self._dist(self.z(situation), self.weights_for(profile))
        hits = [c for c, di in zip(self.cases, d) if 1 / (1 + di) >= threshold and (not kind or c["kind"] == kind)]
        return {"cases": len(hits), "projects": sorted({c["project"] for c in hits})}

    @staticmethod
    def by_action(neighbours: list[dict]) -> list[dict]:
        groups = defaultdict(list)
        for n in neighbours:
            groups[n["action"]].append(n)
        rows = []
        for action, ns in groups.items():
            vals = sorted(n["outcome"] for n in ns)
            best = max(ns, key=lambda n: n["similarity"])
            rows.append({"action": action, "n": len(ns), "median": statistics.median(vals), "min": vals[0],
                         "max": vals[-1], "unit": ns[0]["unit"], "projects": sorted({n["project"] for n in ns}),
                         "takeaway": best["takeaway"], "closest": f"{best['project']} {best['month']}"})
        return sorted(rows, key=lambda r: r["median"])


def lopo_validation(cb: CaseBase, k: int = 3, profiles: dict[str, dict[str, float]] | None = None) -> dict:
    """Leave-one-project-out, per kind of pattern: does the outcome of the k most similar same-action cases from
    OTHER projects predict a case's outcome better than the same-action average over all other projects?
    profiles: per-kind situation profiles; None = the case base's default (equal) weights."""
    per = defaultdict(lambda: {"knn": [], "base": []})
    for c in cb.cases:
        others = [o for o in cb.cases if o["project"] != c["project"] and o["kind"] == c["kind"] and o["action"] == c["action"]]
        if len(others) < k + 2:
            continue
        nb = [n for n in cb.search(c["features"], k=len(cb.cases), kind=c["kind"], exclude_project=c["project"],
                                   profile=(profiles or {}).get(c["kind"]))
              if n["action"] == c["action"]][:k]
        per[c["kind"]]["knn"].append(abs(statistics.mean(n["outcome"] for n in nb) - c["outcome"]))
        per[c["kind"]]["base"].append(abs(statistics.mean(o["outcome"] for o in others) - c["outcome"]))
    by_kind = {}
    for kind, e in per.items():
        mk, mb = statistics.mean(e["knn"]), statistics.mean(e["base"])
        by_kind[kind] = {"n": len(e["knn"]), "mae_similar": mk, "mae_average": mb, "improvement": 1 - mk / mb,
                         "share_better": float(np.mean(np.array(e["knn"]) < np.array(e["base"])))}
    return {"by_kind": by_kind, "n": sum(v["n"] for v in by_kind.values()),
            "improvement": statistics.mean(v["improvement"] for v in by_kind.values())}
