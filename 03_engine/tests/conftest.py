import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pi_engine.io_csv import load_dataset  # noqa: E402
from pi_engine.norms import load_norms  # noqa: E402
from pi_engine.rules import RuleBook  # noqa: E402
from pi_engine.synth import generate  # noqa: E402


@pytest.fixture(scope="session")
def norms():
    return load_norms(ROOT / "norms" / "consumption_norms_v1.toml")


@pytest.fixture(scope="session")
def rulebook():
    return RuleBook(ROOT / "rules")


@pytest.fixture(scope="session")
def dataset(tmp_path_factory, norms):
    d = tmp_path_factory.mktemp("synthetic")
    generate(d, norms)
    return load_dataset(d)
