"""Run the v4 validation and write var/validation_v4.md.

    cd mvp && ../03_engine/.venv/bin/python scripts/validate_v4.py [--out PATH]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

import pi_mvp  # noqa: E402,F401  (puts the engine on sys.path)
from pi_mvp.config import Settings  # noqa: E402
from pi_mvp.data.repository import Repository  # noqa: E402
from pi_mvp.factors import validation  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="report path (default: <var_dir>/validation_v4.md)")
    args = parser.parse_args(argv)
    settings = Settings.from_env(llm_provider="offline")
    report = validation.build_report(Repository(settings.db_url))
    path = validation.write_report(report, args.out or Path(settings.var_dir) / "validation_v4.md")
    print("\n".join(validation.verdict(report)))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
