"""Run the Precision Intelligence reference engine end to end on SYNTHETIC data (fully offline).

    .venv/bin/python demo.py            # regenerate data, analyse live project P16, run the back-test

Outputs (03_engine/out/):
  intelligence_brief_P16.md   what a project manager / owner receives
  backtest_report.md          leave-one-project-out validation of the forecasting method
  rule_tests.md               embedded decision-table tests (a rule cannot be approved if these fail)
  db/*.csv                    snapshots, model registry, forecast ledger and rule evaluations in PostgreSQL layout
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pi_engine.io_csv import load_dataset  # noqa: E402
from pi_engine.lineage import inr, pct  # noqa: E402
from pi_engine.norms import load_norms  # noqa: E402
from pi_engine.pipeline import analyse, to_db_rows  # noqa: E402
from pi_engine.report import backtest_report, brief  # noqa: E402
from pi_engine.rules import RuleBook  # noqa: E402
from pi_engine.synth import LIVE, generate  # noqa: E402
from pi_engine.validation import lopo_backtest  # noqa: E402


def main() -> None:
    data_dir, out_dir = HERE / "data" / "synthetic", HERE / "out"
    (out_dir / "db").mkdir(parents=True, exist_ok=True)
    norms = load_norms(HERE / "norms" / "consumption_norms_v1.toml")
    rulebook = RuleBook(HERE / "rules")
    tests = rulebook.test_all()
    failed = [(r, n) for r, ts in tests.items() for n, ok, _ in ts if not ok]
    lines = ["# Rule test results", ""] + [f"- {'PASS' if ok else 'FAIL'} — {r}: {n} ({detail})" for r, ts in tests.items() for n, ok, detail in ts]
    (out_dir / "rule_tests.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if failed:
        raise SystemExit(f"rule tests failed: {failed}")
    generate(data_dir, norms)
    ds = load_dataset(data_dir)
    bt = lopo_backtest(ds)
    res = analyse(ds, LIVE, norms, rulebook)
    (out_dir / f"intelligence_brief_{LIVE}.md").write_text(brief(res, ds.cost_code_names), encoding="utf-8")
    (out_dir / "backtest_report.md").write_text(backtest_report(bt), encoding="utf-8")
    for table, (header, rows) in to_db_rows(ds, res, rulebook, bt).items():
        with (out_dir / "db" / f"{table}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows([["" if v is None else v for v in r] for r in rows])
    fc = res["forecast"]
    print(f"rule tests: {sum(len(t) for t in tests.values())} passed")
    print(f"{LIVE} as of {res['as_of']}: CPI {res['evm'].cpi:.3f}, EV {pct(res['evm'].pct_complete)} complete")
    print(f"  forecast final cost P10/P50/P90 = {inr(fc.p10)} / {inr(fc.p50)} / {inr(fc.p90)}; "
          f"P(over budget) = {pct(fc.prob_over_budget, 0)}; weight on current CPI = {fc.weight_on_progress:.0%}")
    print(f"  alerts fired: {len(res['alerts'])} -> " + ", ".join(f"{a.rule_id}:{a.severity}" for a in res["alerts"]))
    for m, a in bt["overall"].items():
        print(f"  back-test {m:16s} MAPE {pct(a['mape'])}  bias {a['bias']:+.1%}  coverage {pct(a['coverage_80'], 0)}")
    print(f"outputs written to {out_dir}")


if __name__ == "__main__":
    main()
