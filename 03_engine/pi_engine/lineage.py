"""Lineage tags, hashing and Indian number formatting.

Every number the engine shows carries a kind, so a reader always knows what they are looking at:
  ACTUAL      recorded in a source document (invoice, GRN, RA bill, stock count)
  CALCULATED  deterministic function of actuals (CPI, wastage %, variance)
  FORECAST    probabilistic estimate of an unknown/future value (EAC P50, P(overrun))
  ASSUMPTION  configured parameter not yet calibrated on data (a norm, a price escalation rate)
  EXPERT      judgement entered by a named person
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any


class Kind(str, Enum):
    ACTUAL = "ACTUAL"
    CALCULATED = "CALCULATED"
    FORECAST = "FORECAST"
    ASSUMPTION = "ASSUMPTION"
    EXPERT = "EXPERT"


@dataclass(frozen=True)
class Fact:
    value: Any
    kind: Kind
    unit: str = ""
    basis: str = ""  # formula, source document, or model version

    def as_dict(self) -> dict:
        return {"value": self.value, "kind": self.kind.value, "unit": self.unit, "basis": self.basis}


def inr(x: float | None, digits: int = 2) -> str:
    """Format rupees the way Indian finance teams read them (lakh / crore)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    sign = "-" if x < 0 else ""
    a = abs(x)
    if a >= 1e7:
        return f"{sign}₹{a / 1e7:.{digits}f} Cr"
    if a >= 1e5:
        return f"{sign}₹{a / 1e5:.{digits}f} L"
    return f"{sign}₹{a:,.0f}"


def pct(x: float | None, digits: int = 1) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if digits == 0 and x > 0.995:
        return ">99%"
    if digits == 0 and 0 < x < 0.005:
        return "<1%"
    return f"{x * 100:.{digits}f}%"


def sha256_of(obj: Any) -> str:
    """Stable content hash used for evidence, inputs and training-set fingerprints."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()
