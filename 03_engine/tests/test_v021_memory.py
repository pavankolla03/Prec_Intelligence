"""Statistical memory (D17 §6.2): merging is exact, order-free, idempotent per close, and can be undone exactly."""
import math
import random

import pytest

from pi_engine.memory import Counts, Memory, Moments, delay_quantile, log_delays


def _close(a: Moments, b: Moments) -> bool:
    return a.n == b.n and math.isclose(a.mean, b.mean, rel_tol=1e-12, abs_tol=1e-12) and \
        math.isclose(a.m2, b.m2, rel_tol=1e-9, abs_tol=1e-9)


def test_merge_equals_pooled_and_is_order_free():
    rng = random.Random(3)
    xs = [rng.lognormvariate(3.5, 0.6) for _ in range(500)]
    parts = [xs[:37], xs[37:200], xs[200:201], xs[201:]]
    pooled = Moments.of(xs)
    for _ in range(5):
        rng.shuffle(parts)
        m = Moments()
        for p in parts:
            m = m.merge(Moments.of(p))
        assert _close(m, pooled)


def test_unmerge_is_exact_unlearning():
    a, b = Moments.of([10, 20, 35, 41]), Moments.of([5, 90, 12])
    assert _close(a.merge(b).unmerge(b), a)
    mem = Memory()
    mem.put("delay|CLP", "P01|2026-09", a)
    mem.put("delay|CLP", "P02|2026-09", b)
    assert mem.forget("P02|") == 1
    assert _close(mem.get("delay|CLP"), a)
    with pytest.raises(ValueError):
        a.unmerge(a.merge(b))


def test_rerunning_a_close_replaces_its_contribution():
    mem = Memory()
    mem.put("delay|CLP", "PQ|2026-10", Moments.of([30, 40]))       # provisional close
    mem.put("delay|CLP", "PQ|2026-10", Moments.of([30, 40, 50]))   # final close, same id
    assert mem.get("delay|CLP").n == 3
    assert mem.sources("delay|CLP") == ["PQ|2026-10"]


def test_counts_rate_and_interval():
    c = Counts(6, 20).merge(Counts(7, 22))
    assert c == Counts(13, 42)
    assert math.isclose(c.rate(), 14 / 44)
    lo, hi = c.rate(0.05), c.rate(0.95)
    assert lo < 13 / 42 < hi


def test_delay_predictive_and_persistence(tmp_path):
    rng = random.Random(9)
    days = [rng.gammavariate(2.0, 22.0) for _ in range(2000)]
    m = log_delays(days)
    p10, p50, p90 = (delay_quantile(m, q) for q in (0.1, 0.5, 0.9))
    assert p10 < p50 < p90
    emp = sorted(days)
    assert abs(p50 - emp[len(emp) // 2]) / emp[len(emp) // 2] < 0.15   # log-normal approximation of the median
    mem = Memory()
    mem.put("collection_delay_days|CLP", "PQ|2026-10", m)
    mem.put("wo_overrun|MAS", "PQ|2026-10", Counts(3, 9))
    mem.save(tmp_path / "memory.json")
    back = Memory.load(tmp_path / "memory.json")
    assert _close(back.get("collection_delay_days|CLP"), m) and back.get("wo_overrun|MAS") == Counts(3, 9)
