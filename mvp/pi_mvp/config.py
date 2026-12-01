"""Settings from the environment (and an optional, git-ignored mvp/.env). No secret is ever logged or written."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

MVP_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VAR = MVP_ROOT / "var"


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if v.strip():
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class Settings:
    db_url: str
    llm_provider: str                 # "offline" | "openrouter" | "fake"
    openrouter_api_key: str | None
    model_main: str
    model_fast: str
    max_tool_rounds: int
    request_timeout: float
    max_output_tokens: int
    var_dir: Path

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        _load_dotenv(MVP_ROOT / ".env")
        key = os.environ.get("OPENROUTER_API_KEY") or None
        var = Path(os.environ.get("PI_VAR_DIR") or DEFAULT_VAR)
        s = cls(
            db_url=os.environ.get("PI_DB_URL") or f"sqlite:///{var / 'ccs_demo.db'}",
            llm_provider=(os.environ.get("PI_LLM_PROVIDER") or ("openrouter" if key else "offline")).lower(),
            openrouter_api_key=key,
            model_main=os.environ.get("PI_MODEL_MAIN") or "anthropic/claude-sonnet-5.5",
            model_fast=os.environ.get("PI_MODEL_FAST") or "anthropic/claude-haiku-5.5",
            max_tool_rounds=int(os.environ.get("PI_MAX_TOOL_ROUNDS") or 6),
            request_timeout=float(os.environ.get("PI_LLM_TIMEOUT") or 90),
            max_output_tokens=int(os.environ.get("PI_MAX_OUTPUT_TOKENS") or 2000),
            var_dir=var,
        )
        for k, v in overrides.items():
            setattr(s, k, v)
        s.var_dir.mkdir(parents=True, exist_ok=True)
        return s

    def public(self) -> dict:
        """Settings safe to show in the UI or logs (no key)."""
        return {"llm_provider": self.llm_provider, "model_main": self.model_main, "model_fast": self.model_fast,
                "key_present": bool(self.openrouter_api_key), "db": self.db_url.split("@")[-1]}
