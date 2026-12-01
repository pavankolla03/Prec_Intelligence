"""Reference-class forecasting with similarity weighting and honest small-sample statistics.

Idea (Kahneman & Lovallo; Flyvbjerg 2006): forecast a new project from the *distribution of outcomes
of comparable past projects*, not from its own optimistic plan. With ~15 projects we must:
  1. refuse dissimilar comparisons (comparability gates: structural system, contract scope),
  2. weight comparables by similarity (Gower distance over type, grade, size, floors, location),
  3. report the effective sample size  n_eff = (sum w)^2 / sum w^2  (Kish),
  4. widen intervals for small n_eff, and say plainly what 15 data points cannot tell us
     (e.g. the worst of 15 projects exceeds the true P90 with probability only 1 - 0.9^15 = 79%).
Metric is usually log(final cost / approved budget) so that ratios combine multiplicatively.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist

ND = NormalDist()

# attribute -> (kind, weight[, ordered levels])
DEFAULT_SPEC: dict[str, tuple] = {
    "project_type": ("cat", 3.0),
    "quality_grade": ("ord", 2.0, ("standard", "premium", "luxury")),
    "built_up_area_sqft": ("lognum", 2.0),
    "floors_above_ground": ("num", 1.0),
    "location_zone": ("cat", 0.5),
}
DEFAULT_GATES = ("structural_system", "contract_scope")


@dataclass(frozen=True)
class Comparable:
    project_id: str
    attrs: dict
    value: float


@dataclass
class RefClassResult:
    metric: str
    n_total: int
    n_used: int
    excluded: list[tuple[str, str]]
    similarity: dict[str, float]
    weights: dict[str, float]
    n_eff: float
    mean: float
    sd: float
    predictive_sd: float
    p10: float
    p50: float
    p90: float
    empirical: dict[float, float]
    warnings: list[str] = field(default_factory=list)
    values: dict[str, float] = field(default_factory=dict)


def attribute_ranges(rows: list[dict], spec: dict) -> dict[str, float]:
    ranges = {}
    for key, s in spec.items():
        vals = [r[key] for r in rows if r.get(key) is not None]
        if not vals or s[0] not in ("num", "lognum"):
            continue
        if s[0] == "lognum":
            vals = [math.log(v) for v in vals]
        ranges[key] = (max(vals) - min(vals)) or 1.0
    return ranges


def gower_similarity(a: dict, b: dict, spec: dict, ranges: dict) -> float:
    num = den = 0.0
    for key, s in spec.items():
        if a.get(key) is None or b.get(key) is None:
            continue
        kind, w = s[0], s[1]
        if kind == "cat":
            d = 0.0 if a[key] == b[key] else 1.0
        elif kind == "ord":
            levels = s[2]
            d = abs(levels.index(a[key]) - levels.index(b[key])) / (len(levels) - 1)
        elif kind == "num":
            d = min(1.0, abs(a[key] - b[key]) / ranges.get(key, 1.0))
        elif kind == "lognum":
            d = min(1.0, abs(math.log(a[key]) - math.log(b[key])) / ranges.get(key, 1.0))
        else:
            raise ValueError(f"unknown attribute kind {kind}")
        num += w * d
        den += w
    return 1.0 - num / den if den > 0 else 0.0


def kish_n_eff(weights: list[float]) -> float:
    s, s2 = sum(weights), sum(w * w for w in weights)
    return s * s / s2 if s2 > 0 else 0.0


def weighted_quantile(values: list[float], weights: list[float], q: float) -> float:
    pairs = sorted(zip(values, weights))
    total = sum(w for _, w in pairs)
    cum, pos = 0.0, []
    for _, w in pairs:
        pos.append((cum + w / 2) / total)
        cum += w
    xs = [v for v, _ in pairs]
    if q <= pos[0]:
        return xs[0]
    if q >= pos[-1]:
        return xs[-1]
    for i in range(1, len(pos)):
        if q <= pos[i]:
            t = (q - pos[i - 1]) / (pos[i] - pos[i - 1])
            return xs[i - 1] + t * (xs[i] - xs[i - 1])
    return xs[-1]


def _binom_cdf(k: int, n: int, p: float = 0.5) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, k + 1))


def median_ci_ranks(n: int, conf: float = 0.90) -> tuple[int, int, float]:
    """Distribution-free CI for the median: (X_(r), X_(n-r+1)) has coverage 1 - 2 P(Bin(n,.5) <= r-1)."""
    best = (1, n, 1 - 2 * _binom_cdf(0, n))
    for r in range(1, n // 2 + 1):
        cov = 1 - 2 * _binom_cdf(r - 1, n)
        if cov >= conf:
            best = (r, n - r + 1, cov)
    return best


def prob_sample_max_exceeds_quantile(n: int, p: float) -> float:
    """P(max of n draws > true p-quantile) = 1 - p^n."""
    return 1 - p ** n


def reference_class(target: dict, comparables: list[Comparable], metric: str = "log_cost_ratio",
                    spec: dict | None = None, gates: tuple[str, ...] = DEFAULT_GATES,
                    bandwidth: float = 0.20, external_prior: tuple[float, float, float] | None = None) -> RefClassResult:
    """external_prior = (mean, sd, pseudo_n): published/expert reference data, tagged EXPERT upstream."""
    spec = spec or DEFAULT_SPEC
    excluded, pool = [], []
    for c in comparables:
        reason = next((f"{g} differs ({c.attrs.get(g)} vs {target.get(g)})" for g in gates
                       if g in target and c.attrs.get(g) != target[g]), None)
        (excluded.append((c.project_id, reason)) if reason else pool.append(c))
    if len(pool) < 2:
        raise ValueError("fewer than 2 comparable projects after comparability gates")
    ranges = attribute_ranges([target] + [c.attrs for c in pool], spec)
    sims = {c.project_id: gower_similarity(target, c.attrs, spec, ranges) for c in pool}
    w = {pid: math.exp(-(1 - s) / bandwidth) for pid, s in sims.items()}
    vals = [c.value for c in pool]
    ws = [w[c.project_id] for c in pool]
    W, W2 = sum(ws), sum(x * x for x in ws)
    mean = sum(wi * v for wi, v in zip(ws, vals)) / W
    denom = W - W2 / W
    var = sum(wi * (v - mean) ** 2 for wi, v in zip(ws, vals)) / denom if denom > 0 else 0.0
    n_eff = kish_n_eff(ws)
    warnings = []
    if external_prior is not None:
        m_e, sd_e, k = external_prior
        mean = (n_eff * mean + k * m_e) / (n_eff + k)
        var = (n_eff * var + k * sd_e ** 2) / (n_eff + k)
        warnings.append(f"blended with external prior (mean {m_e:+.3f}, sd {sd_e:.3f}, weight {k:g} projects)")
    sd = math.sqrt(var)
    # Small-sample honesty: Student-t-like inflation of the predictive variance (df = n_eff - 1).
    df = max(n_eff - 1, 1.0)
    inflate = df / (df - 2) if df > 2.5 else 3.0
    pred_sd = sd * math.sqrt((1 + 1 / n_eff) * inflate)
    z10, z90 = ND.inv_cdf(0.10), ND.inv_cdf(0.90)
    if n_eff < 5:
        warnings.append(f"only {n_eff:.1f} effective comparables: interval is wide and partly assumption-driven")
    warnings.append(f"tails: the worst of {len(pool)} comparables exceeds the true P90 with probability only "
                    f"{prob_sample_max_exceeds_quantile(len(pool), 0.9):.0%}, so P90 relies on a log-normal assumption")
    return RefClassResult(metric, len(comparables), len(pool), excluded, sims, w, n_eff, mean, sd, pred_sd,
                          mean + z10 * pred_sd, mean, mean + z90 * pred_sd,
                          {q: weighted_quantile(vals, ws, q) for q in (0.1, 0.5, 0.9)}, warnings,
                          {c.project_id: c.value for c in pool})
