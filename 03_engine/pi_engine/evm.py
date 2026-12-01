"""Earned value management and earned schedule (deterministic, no ML).

Definitions (ANSI/EIA-748 / PMI practice; Earned Schedule after Lipke 2003):
  CV = EV - AC          SV = EV - PV          CPI = EV / AC          SPI = EV / PV
  EAC_cpi      = AC + (BAC - EV) / CPI   (= BAC / CPI)       future work at today's cost efficiency
  EAC_budget   = AC + (BAC - EV)                            future work exactly at budget rates
  EAC_cpi_spi  = AC + (BAC - EV) / (CPI x SPI)              cost and schedule pressure combined
  ETC = EAC - AC        VAC = BAC - EAC       TCPI_bac = (BAC - EV) / (BAC - AC)
Earned schedule: ES = C + (EV - PV_C) / (PV_{C+1} - PV_C), where C = last period with PV_C <= EV.
  SPI(t) = ES / AT      SV(t) = ES - AT       IEAC(t) = PD / SPI(t)
SPI (cost-based) drifts to 1.0 at completion even for late projects; SPI(t) does not, so schedule
forecasts use earned schedule.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

NAN = float("nan")


@dataclass(frozen=True)
class EVMResult:
    bac: float
    pv: float
    ev: float
    ac: float
    cv: float
    sv: float
    cpi: float
    spi: float
    eac_cpi: float
    eac_budget: float
    eac_cpi_spi: float
    etc_cpi: float
    vac_cpi: float
    tcpi_bac: float
    pct_complete: float   # EV / BAC
    pct_planned: float    # PV / BAC
    pct_spent: float      # AC / BAC

    def as_dict(self) -> dict:
        return asdict(self)


def evm(bac: float, pv: float, ev: float, ac: float) -> EVMResult:
    if bac <= 0:
        raise ValueError("BAC must be positive")
    if min(pv, ev, ac) < 0:
        raise ValueError("PV, EV and AC must be non-negative")
    cpi = ev / ac if ac > 0 else NAN
    spi = ev / pv if pv > 0 else NAN
    eac_cpi = ac + (bac - ev) / cpi if cpi and cpi > 0 else NAN
    eac_budget = ac + (bac - ev)
    eac_cpi_spi = ac + (bac - ev) / (cpi * spi) if (cpi > 0 and spi > 0) else NAN
    tcpi = (bac - ev) / (bac - ac) if bac != ac else math.inf
    return EVMResult(bac, pv, ev, ac, ev - ac, ev - pv, cpi, spi, eac_cpi, eac_budget, eac_cpi_spi,
                     eac_cpi - ac, bac - eac_cpi, tcpi, ev / bac, pv / bac, ac / bac)


def earned_schedule(pv_cumulative: Sequence[float], ev: float, actual_time: float) -> dict:
    """pv_cumulative[k] = cumulative PV at the end of period k+1 of the baseline (PV(0) = 0)."""
    pv = [0.0] + [float(x) for x in pv_cumulative]
    if any(b < a - 1e-9 for a, b in zip(pv, pv[1:])):
        raise ValueError("PV curve must be non-decreasing")
    planned_duration = len(pv) - 1
    c = 0
    for k in range(planned_duration + 1):
        if pv[k] <= ev + 1e-9:
            c = k
    if c >= planned_duration:
        es = float(planned_duration)
    else:
        step = pv[c + 1] - pv[c]
        es = c + ((ev - pv[c]) / step if step > 0 else 0.0)
    spi_t = es / actual_time if actual_time > 0 else NAN
    return {"es": es, "at": actual_time, "spi_t": spi_t, "sv_t": es - actual_time,
            "planned_duration": planned_duration,
            "ieac_t": planned_duration / spi_t if spi_t and spi_t > 0 else NAN}
