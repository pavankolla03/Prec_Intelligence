"""Precision Intelligence MVP. Engines compute every number; the LLM layer only routes questions and explains."""
import sys
from pathlib import Path

_ENGINE = Path(__file__).resolve().parents[2] / "03_engine"
try:                                   # the deterministic engine (03_engine/pi_engine)
    import pi_engine  # noqa: F401
except ImportError:                    # pragma: no cover - repo layout fallback
    sys.path.insert(0, str(_ENGINE))
