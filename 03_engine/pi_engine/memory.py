"""Statistical memory: what the engine has learned across projects and months, kept as sufficient statistics.

D17 §6.2. This takes MeMo's principle ("memory as a model") and does it with statistics, not a neural network:
  - knowledge is held in a compact model that grows by merging, not retraining;
  - queries cost the same however much history has accumulated.
For numeric project knowledge, sufficient statistics plus conjugate models do this exactly:
  - Moments (n, mean, M2) of a quantity, or of its logarithm, for delays and lags.
    Chan, Golub & LeVeque (1983) give the exact pairwise merge.
  - Counts (events, trials) for rates, e.g. the share of work orders that overrun. Beta-binomial posterior.
Each contribution is keyed by (subject, contribution_id), e.g.
    ("collection_delay_days|CLP", "PQ|2026-10")
This gives four guarantees, all tested:
  - Re-running a close replaces its contribution instead of double counting (provisional → final).
  - Merging is order-free and equals the computation on all raw rows pooled together.
  - Unlearning is exact: remove a project's contributions, e.g. when a client withdraws benchmark consent (DPDP, D07).
  - Every remembered figure lists the contributions behind it (audit).
No AI and no GPU: only arithmetic, and scipy.special for the t and beta quantiles.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

from scipy.special import betaincinv, stdtrit      # t and beta quantiles (scipy.special imports fast)


@dataclass(frozen=True)
class Moments:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0                     # sum of squared deviations from the mean

    @classmethod
    def of(cls, xs) -> "Moments":
        n, mean, m2 = 0, 0.0, 0.0
        for x in xs:                    # Welford's update
            n += 1
            d = x - mean
            mean += d / n
            m2 += d * (x - mean)
        return cls(n, mean, m2)

    def merge(self, o: "Moments") -> "Moments":
        if o.n == 0:
            return self
        if self.n == 0:
            return o
        n = self.n + o.n
        d = o.mean - self.mean
        return Moments(n, self.mean + d * o.n / n, self.m2 + o.m2 + d * d * self.n * o.n / n)

    def unmerge(self, o: "Moments") -> "Moments":
        """Exact inverse of merge: self = a.merge(o) → returns a."""
        if o.n == 0:
            return self
        na = self.n - o.n
        if na < 0:
            raise ValueError("cannot remove more observations than were merged")
        if na == 0:
            return Moments()
        mean_a = (self.n * self.mean - o.n * o.mean) / na
        d = o.mean - mean_a
        return Moments(na, mean_a, max(0.0, self.m2 - o.m2 - d * d * na * o.n / self.n))

    @property
    def var(self) -> float:
        return self.m2 / (self.n - 1) if self.n > 1 else float("nan")

    def predictive(self, q: float) -> float:
        """Quantile of the next observation: Student-t predictive under a normal model with a flat prior."""
        if self.n < 2:
            return float("nan")
        return self.mean + float(stdtrit(self.n - 1, q)) * math.sqrt(self.var * (1 + 1 / self.n))


@dataclass(frozen=True)
class Counts:
    events: int = 0
    trials: int = 0

    def merge(self, o: "Counts") -> "Counts":
        return Counts(self.events + o.events, self.trials + o.trials)

    def unmerge(self, o: "Counts") -> "Counts":
        if o.trials > self.trials or o.events > self.events:
            raise ValueError("cannot remove more than was merged")
        return Counts(self.events - o.events, self.trials - o.trials)

    def rate(self, q: float | None = None, a0: float = 1.0, b0: float = 1.0) -> float:
        """Posterior mean (q=None) or quantile of the rate under a Beta(a0, b0) prior (default uniform)."""
        a, b = a0 + self.events, b0 + self.trials - self.events
        return a / (a + b) if q is None else float(betaincinv(a, b, q))


_KINDS = {"moments": Moments, "counts": Counts}


class Memory:
    """Subject → contributions → statistic. Persisted as JSON next to the close snapshot (kb.memory_stat in production)."""

    def __init__(self) -> None:
        self.items: dict[str, dict[str, Moments | Counts]] = {}

    def put(self, subject: str, contribution: str, stat: Moments | Counts) -> None:
        """Add or replace one contribution (idempotent per close)."""
        cur = self.items.setdefault(subject, {})
        if cur and type(next(iter(cur.values()))) is not type(stat):
            raise TypeError(f"{subject}: mixed statistic kinds")
        cur[contribution] = stat

    def forget(self, prefix: str) -> int:
        """Remove every contribution whose id starts with prefix (e.g. a project code). Returns how many were removed."""
        n = 0
        for subj in self.items.values():
            for cid in [c for c in subj if c.startswith(prefix)]:
                del subj[cid]
                n += 1
        return n

    def get(self, subject: str) -> Moments | Counts:
        contribs = self.items.get(subject, {})
        if not contribs:
            raise KeyError(subject)
        vals = [contribs[k] for k in sorted(contribs)]
        out = vals[0]
        for v in vals[1:]:
            out = out.merge(v)
        return out

    def sources(self, subject: str) -> list[str]:
        return sorted(self.items.get(subject, {}))

    def save(self, path: str | Path) -> None:
        data = {s: {c: {"kind": "moments" if isinstance(v, Moments) else "counts", **asdict(v)} for c, v in cs.items()}
                for s, cs in self.items.items()}
        Path(path).write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Memory":
        m = cls()
        for s, cs in json.loads(Path(path).read_text(encoding="utf-8")).items():
            for c, v in cs.items():
                kind = v.pop("kind")
                m.put(s, c, _KINDS[kind](**v))
        return m


def log_delays(days) -> Moments:
    """Delays (days, ≥ 0) are right-skewed: remember the moments of log(1 + days)."""
    return Moments.of(math.log1p(max(0.0, float(d))) for d in days)


def delay_quantile(m: Moments, q: float) -> float:
    return math.expm1(m.predictive(q))
