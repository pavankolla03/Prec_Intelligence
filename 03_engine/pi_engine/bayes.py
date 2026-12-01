"""Bayesian updating for small-data construction forecasting (closed form, fully auditable).

1. Partial pooling (empirical Bayes / James-Stein): cost-code overrun ratios estimated from few
   projects are shrunk toward the all-code mean in proportion to their unreliability:
       B_j = v_j / (v_j + tau^2),   theta_j = (1 - B_j) * ybar_j + B_j * mu
2. Bayesian EAC: blend the reference-class prior for r = log(final cost / BAC) with the CPI-based
   observation r_obs = log(EAC_cpi / BAC) = -log(CPI). How much to trust the observation at x% complete
   is NOT assumed: it is measured by back-testing historical projects (bias b(x), variance v(x)):
       y = r_obs + b(x)
       posterior variance  v1 = 1 / (1/v0 + 1/v(x))
       posterior mean      m1 = v1 * (m0/v0 + y/v(x))
       weight on progress  w  = v0 / (v0 + v(x))
   Only the *latest* observation is used (monthly CPIs are strongly autocorrelated; multiplying their
   likelihoods would double-count the same evidence).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import NormalDist, mean

ND = NormalDist()


def normal_update(m0: float, v0: float, y: float, vy: float) -> tuple[float, float, float]:
    v1 = 1.0 / (1.0 / v0 + 1.0 / vy)
    return v1 * (m0 / v0 + y / vy), v1, v0 / (v0 + vy)


@dataclass(frozen=True)
class PoolResult:
    group: str
    n: int
    raw_mean: float
    shrunk_mean: float
    shrink_factor: float
    post_sd: float
    predictive_sd: float


def partial_pool(groups: dict[str, list[float]]) -> dict[str, PoolResult]:
    stats = {g: v for g, v in groups.items() if len(v) >= 1}
    dof = sum(len(v) - 1 for v in stats.values())
    if dof <= 0:
        raise ValueError("need at least one group with 2+ observations")
    within = sum(sum((x - mean(v)) ** 2 for x in v) for v in stats.values()) / dof
    means = {g: mean(v) for g, v in stats.items()}
    samp = {g: within / len(v) for g, v in stats.items()}
    m_bar = mean(means.values())
    between = sum((m - m_bar) ** 2 for m in means.values()) / max(len(means) - 1, 1)
    tau2 = max(0.0, between - mean(samp.values()))
    prec = {g: 1.0 / (samp[g] + tau2) for g in stats}
    mu = sum(means[g] * prec[g] for g in stats) / sum(prec.values())
    out = {}
    for g in stats:
        b = samp[g] / (samp[g] + tau2) if (samp[g] + tau2) > 0 else 1.0
        post_var = (1 - b) * samp[g] + b * (1.0 / sum(prec.values()))
        out[g] = PoolResult(g, len(stats[g]), means[g], (1 - b) * means[g] + b * mu, b,
                            math.sqrt(post_var), math.sqrt(within + post_var))
    return out


@dataclass
class ErrorCalibration:
    """How wrong log(EAC_cpi/BAC) was, historically, at each fraction complete."""
    grid: list[float]
    bias: list[float]
    var: list[float]
    n: list[int]
    projects: list[str]

    def at(self, x: float) -> tuple[float, float]:
        g = self.grid
        if x <= g[0]:
            return self.bias[0], self.var[0]
        if x >= g[-1]:
            return self.bias[-1], self.var[-1]
        for i in range(1, len(g)):
            if x <= g[i]:
                t = (x - g[i - 1]) / (g[i] - g[i - 1])
                return (self.bias[i - 1] + t * (self.bias[i] - self.bias[i - 1]),
                        self.var[i - 1] + t * (self.var[i] - self.var[i - 1]))
        return self.bias[-1], self.var[-1]


def calibrate_cpi_errors(trajectories: dict[str, list[tuple[float, float]]], finals: dict[str, float],
                         grid: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
                         window: float = 0.08, shrink_k: float = 4.0, min_var: float = 0.0004) -> ErrorCalibration:
    """trajectories[pid] = [(fraction complete, r_obs)], finals[pid] = realised log(final/BAC).
    One error per project per grid point keeps observations independent across projects."""
    bias, var, ns = [], [], []
    for gpt in grid:
        errs = []
        for pid, traj in trajectories.items():
            if pid not in finals or not traj:
                continue
            x, r = min(traj, key=lambda p: abs(p[0] - gpt))
            if abs(x - gpt) <= window:
                errs.append(finals[pid] - r)
        n = len(errs)
        ns.append(n)
        if n >= 2:
            m = mean(errs)
            s2 = sum((e - m) ** 2 for e in errs) / (n - 1)
            b = m * n / (n + shrink_k)                    # shrink the bias toward zero
            bias.append(b)
            infl = (n - 1) / (n - 3) if n > 4 else 2.0    # Student-t predictive tails approximated by a wider normal
            var.append(max(min_var, s2 * (1 + 1 / n) * infl + (m - b) ** 2))
        elif n == 1:
            bias.append(0.0)
            var.append(max(min_var, errs[0] ** 2))
        else:
            bias.append(float("nan"))
            var.append(float("nan"))
    for arr in (bias, var):                                # fill gaps from the nearest calibrated point
        for i, v in enumerate(arr):
            if math.isnan(v):
                donors = [(abs(i - j), arr[j]) for j in range(len(arr)) if not math.isnan(arr[j])]
                if not donors:
                    raise ValueError("no calibration data")
                arr[i] = min(donors)[1]
    for i in range(1, len(var)):                           # error must not grow as the project completes
        var[i] = min(var[i], var[i - 1])
    return ErrorCalibration(list(grid), bias, var, ns, sorted(trajectories))


@dataclass
class EACForecast:
    model_version: str
    pct_complete: float
    cpi: float
    r_obs: float
    bias: float
    obs_var: float
    prior_mean: float
    prior_var: float
    post_mean: float
    post_var: float
    weight_on_progress: float
    bac: float
    ac: float
    p10: float
    p50: float
    p90: float
    mean: float
    prob_over_budget: float
    prob_over_contingency: float
    contingency_pct: float

    def explanation(self) -> dict:
        d = asdict(self)
        d["sentence"] = (
            f"At {self.pct_complete:.0%} complete the project's CPI is {self.cpi:.3f}. Back-tests of past projects at "
            f"this stage show CPI-based forecasts err by about ±{math.sqrt(self.obs_var):.1%} (log scale) with a "
            f"systematic bias of {self.bias:+.1%}; comparable projects alone predict {math.exp(self.prior_mean) - 1:+.1%} "
            f"±{math.sqrt(self.prior_var):.1%}. The forecast therefore puts {self.weight_on_progress:.0%} weight on current "
            f"performance and {1 - self.weight_on_progress:.0%} on history.")
        return d


class BayesianEAC:
    MODEL_ID = "bayes-eac-1.0.0"

    def __init__(self, calibration: ErrorCalibration):
        self.cal = calibration

    def forecast(self, bac: float, ev: float, ac: float, prior_mean: float, prior_var: float,
                 contingency_pct: float = 0.0) -> EACForecast:
        if not (bac > 0 and ev > 0 and ac > 0):
            raise ValueError("BAC, EV and AC must be positive for a CPI-based update")
        x = ev / bac
        cpi = ev / ac
        r_obs = -math.log(cpi)
        b, v = self.cal.at(x)
        m1, v1, w = normal_update(prior_mean, prior_var, r_obs + b, v)
        sd = math.sqrt(v1)

        def q(p: float) -> float:
            return max(ac, bac * math.exp(m1 + ND.inv_cdf(p) * sd))

        return EACForecast(self.MODEL_ID, x, cpi, r_obs, b, v, prior_mean, prior_var, m1, v1, w, bac, ac,
                           q(0.10), q(0.50), q(0.90), bac * math.exp(m1 + v1 / 2),
                           1 - ND.cdf((0.0 - m1) / sd), 1 - ND.cdf((math.log1p(contingency_pct) - m1) / sd),
                           contingency_pct)
