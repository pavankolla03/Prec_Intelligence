"""Shared number formatting (Indian lakh/crore) so tool outputs and answers print figures the same way."""
from __future__ import annotations


def inr(x: float | None, digits: int = 2) -> str:
    """₹ in crore (≥ 1 Cr), lakh (≥ 1 L) or rupees. Negative values get a leading minus."""
    if x is None:
        return "n/a"
    sign = "-" if x < 0 else ""
    a = abs(x)
    if a >= 1e7:
        return f"{sign}₹{a / 1e7:.{digits}f} Cr"
    if a >= 1e5:
        return f"{sign}₹{a / 1e5:.{1 if digits >= 1 else 0}f} L"
    return f"{sign}₹{a:,.0f}"


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x * 100:.{digits}f}%"


def table(title: str, columns: list[str], rows: list[list]) -> dict:
    """The one table shape every service returns (the UI and the answer composer render it)."""
    return {"title": title, "columns": columns, "rows": rows}
