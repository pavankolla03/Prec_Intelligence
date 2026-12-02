import os
import sys
from pathlib import Path

import pytest

MVP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MVP))

import pi_mvp  # noqa: E402,F401  (adds 03_engine to sys.path if needed)
from pi_mvp.config import Settings  # noqa: E402
from pi_mvp.data.ccs_demo import build_demo_db  # noqa: E402
from pi_mvp.data.repository import Repository  # noqa: E402

_ORIG_KEY = os.environ.get("OPENROUTER_API_KEY")         # captured before the offline fixture clears it
# Importing pi_mvp.config does not read mvp/.env; Settings.from_env does. Tests build Settings with explicit values,
# and the session fixture below removes any key from the environment, so offline tests never see a real key.


@pytest.fixture(scope="session")
def demo_db(tmp_path_factory) -> Path:
    return build_demo_db(tmp_path_factory.mktemp("ccs") / "ccs_demo.db")


@pytest.fixture(scope="session")
def settings(demo_db, tmp_path_factory) -> Settings:
    for k in ("OPENROUTER_API_KEY", "PI_LLM_PROVIDER", "PI_DB_URL"):
        os.environ.pop(k, None)
    return Settings.from_env(db_url=f"sqlite:///{demo_db}", llm_provider="offline", openrouter_api_key=None,
                             var_dir=tmp_path_factory.mktemp("var"))


@pytest.fixture(scope="session")
def repo(settings) -> Repository:
    return Repository(settings.db_url)


def live_key() -> str | None:
    """Real key for tests marked live, only when PI_RUN_LIVE=1 is set (skipped otherwise). Read from the environment
    or parsed from mvp/.env into a local value: it is never put into os.environ, so no other test can pick it up."""
    if os.environ.get("PI_RUN_LIVE") != "1":
        return None
    if _ORIG_KEY:
        return _ORIG_KEY
    path = MVP / ".env"
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key.strip() == "OPENROUTER_API_KEY" and value.strip():
            return value.strip().strip('"').strip("'")
    return None
