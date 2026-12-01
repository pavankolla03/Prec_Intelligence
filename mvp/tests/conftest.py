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
    """Real key from the environment or mvp/.env, for tests marked live (skipped otherwise)."""
    from pi_mvp.config import _load_dotenv
    if _ORIG_KEY:
        return _ORIG_KEY
    _load_dotenv(MVP / ".env")
    return os.environ.get("OPENROUTER_API_KEY") or None
