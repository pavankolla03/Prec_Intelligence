"""MS Project (MSP) schedules via MSPDI XML: read, validate budget links, convert, and write (for tests and demos).

MSPDI is the XML MS Project produces with File > Save As > XML, readable offline with no MS Project licence.
Binary .mpp files can be converted to MSPDI with MPXJ (LGPL, Java), which runs as a sidecar in production.
Conventions agreed with planners (D16 §6):
  - Custom field Text1 = budget code (category/head/sub-head) and Text2 = work location. These link
    activities to budget lines deterministically.
  - A baseline is saved after approval, and the status date is set at each monthly update.
Format details handled:
  - Durations are ISO-8601 (PT80H0M0S) in working hours, converted with the project's MinutesPerDay.
  - LinkLag is in tenths of a minute.
  - Link types: 0=FF, 1=FS, 2=SF, 3=SS.
  - Summary tasks are skipped; custom fields are resolved through the project's ExtendedAttribute definitions.
XML is parsed with defusedxml (client files are untrusted input).
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from defusedxml import ElementTree as SafeET

from .cashflow import SchedActivity
from .cpm import Activity

NS = "http://schemas.microsoft.com/project"
Q = "{" + NS + "}"
FIELD_IDS = {"Text1": "188743731", "Text2": "188743734", "Text3": "188743737"}
LINK_TYPES = {"0": "FF", "1": "FS", "2": "SF", "3": "SS"}


@dataclass
class MspTask:
    uid: int
    name: str
    start: datetime
    finish: datetime
    duration_days: float
    pct_complete: float = 0.0
    milestone: bool = False
    summary: bool = False
    outline_level: int = 1
    baseline_start: datetime | None = None
    baseline_finish: datetime | None = None
    actual_start: datetime | None = None
    actual_finish: datetime | None = None
    remaining_days: float | None = None
    preds: list[tuple[int, str, float]] = field(default_factory=list)   # (pred uid, type, lag days)
    fields: dict[str, str] = field(default_factory=dict)                # "Text1" -> value


@dataclass
class MspProject:
    name: str
    start: datetime
    status_date: datetime | None
    minutes_per_day: int
    tasks: list[MspTask]


def _dt(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


def _hours(iso: str | None) -> float:
    if not iso:
        return 0.0
    m = re.fullmatch(r"-?PT(\d+(?:\.\d+)?)H(\d+(?:\.\d+)?)M(\d+(?:\.\d+)?)S", iso.strip())
    if not m:
        raise ValueError(f"unsupported MSPDI duration {iso!r}")
    h, mi, s = (float(x) for x in m.groups())
    return h + mi / 60 + s / 3600


def _t(el, tag: str) -> str | None:
    x = el.find(Q + tag)
    return x.text if x is not None else None


def read_mspdi(path: str | Path) -> MspProject:
    root = SafeET.parse(str(path)).getroot()
    mpd = int(_t(root, "MinutesPerDay") or 480)
    hpd = mpd / 60
    id_to_field = {}
    for ea in root.findall(f"{Q}ExtendedAttributes/{Q}ExtendedAttribute"):
        fid, fname = _t(ea, "FieldID"), _t(ea, "FieldName")
        if fid and fname:
            id_to_field[fid] = fname
    tasks = []
    for t in root.findall(f"{Q}Tasks/{Q}Task"):
        if _t(t, "UID") in (None, "0") or _t(t, "IsNull") == "1":
            continue                                                    # UID 0 is the project summary task
        base = next((b for b in t.findall(f"{Q}Baseline") if _t(b, "Number") == "0"), None)
        preds = []
        for pl in t.findall(f"{Q}PredecessorLink"):
            lag_tenths = float(_t(pl, "LinkLag") or 0)
            preds.append((int(_t(pl, "PredecessorUID")), LINK_TYPES.get(_t(pl, "Type") or "1", "FS"), lag_tenths / 10 / mpd))
        fields = {}
        for ea in t.findall(f"{Q}ExtendedAttribute"):
            fname = id_to_field.get(_t(ea, "FieldID") or "", _t(ea, "FieldID") or "")
            if _t(ea, "Value") is not None:
                fields[fname] = _t(ea, "Value")
        rem = _t(t, "RemainingDuration")
        tasks.append(MspTask(
            uid=int(_t(t, "UID")), name=_t(t, "Name") or "", start=_dt(_t(t, "Start")), finish=_dt(_t(t, "Finish")),
            duration_days=_hours(_t(t, "Duration")) / hpd, pct_complete=float(_t(t, "PercentComplete") or 0) / 100,
            milestone=_t(t, "Milestone") == "1", summary=_t(t, "Summary") == "1",
            outline_level=int(_t(t, "OutlineLevel") or 1),
            baseline_start=_dt(_t(base, "Start")) if base is not None else None,
            baseline_finish=_dt(_t(base, "Finish")) if base is not None else None,
            actual_start=_dt(_t(t, "ActualStart")), actual_finish=_dt(_t(t, "ActualFinish")),
            remaining_days=_hours(rem) / hpd if rem else None, preds=preds, fields=fields))
    return MspProject(_t(root, "Name") or "", _dt(_t(root, "StartDate")), _dt(_t(root, "StatusDate")), mpd, tasks)


def budget_links(p: MspProject, code_field: str = "Text1", location_field: str = "Text2") -> dict:
    """Which work tasks carry a budget code and location; orphans are tasks the cash flow cannot price."""
    links, orphans = {}, []
    for t in p.tasks:
        if t.summary or t.milestone:
            continue
        code, loc = t.fields.get(code_field), t.fields.get(location_field)
        if code:
            links[t.uid] = (code, loc or "")
        else:
            orphans.append(t.uid)
    return {"links": links, "orphans": orphans}


def to_sched(p: MspProject) -> dict[str, SchedActivity]:
    return {str(t.uid): SchedActivity(str(t.uid), t.start.date(), t.finish.date()) for t in p.tasks if not t.summary}


def to_cpm(p: MspProject) -> tuple[dict[str, Activity], list[str]]:
    """Convert to CPM activities (day offsets from project start). Non-FS links are reported, not silently changed."""
    start = p.start
    issues, acts = [], {}
    for t in p.tasks:
        if t.summary:
            continue
        preds = []
        for uid, typ, lag in t.preds:
            if typ != "FS":
                issues.append(f"task {t.uid}: {typ} link from {uid} treated as FS (CPM engine supports FS + lag)")
            preds.append((str(uid), lag))
        off = lambda d: (d - start).total_seconds() / 86400 if d else None   # noqa: E731
        acts[str(t.uid)] = Activity(str(t.uid), t.name, t.duration_days, preds, t.pct_complete, t.remaining_days,
                                    off(t.actual_start), off(t.actual_finish))
    return acts, issues


def _iso_hours(days: float, mpd: int) -> str:
    total_min = round(days * mpd)
    return f"PT{total_min // 60}H{total_min % 60}M0S"


def write_mspdi(p: MspProject, path: str | Path) -> None:
    ET.register_namespace("", NS)
    root = ET.Element(Q + "Project")

    def sub(parent, tag, text=None):
        e = ET.SubElement(parent, Q + tag)
        if text is not None:
            e.text = str(text)
        return e
    sub(root, "Name", p.name)
    sub(root, "StartDate", p.start.isoformat(timespec="seconds"))
    if p.status_date:
        sub(root, "StatusDate", p.status_date.isoformat(timespec="seconds"))
    sub(root, "MinutesPerDay", p.minutes_per_day)
    eas = sub(root, "ExtendedAttributes")
    for name, fid in FIELD_IDS.items():
        ea = sub(eas, "ExtendedAttribute")
        sub(ea, "FieldID", fid)
        sub(ea, "FieldName", name)
    tasks = sub(root, "Tasks")
    for t in p.tasks:
        e = sub(tasks, "Task")
        sub(e, "UID", t.uid)
        sub(e, "ID", t.uid)
        sub(e, "Name", t.name)
        sub(e, "Start", t.start.isoformat(timespec="seconds"))
        sub(e, "Finish", t.finish.isoformat(timespec="seconds"))
        sub(e, "Duration", _iso_hours(t.duration_days, p.minutes_per_day))
        sub(e, "PercentComplete", round(t.pct_complete * 100))
        sub(e, "Milestone", int(t.milestone))
        sub(e, "Summary", int(t.summary))
        sub(e, "OutlineLevel", t.outline_level)
        if t.actual_start:
            sub(e, "ActualStart", t.actual_start.isoformat(timespec="seconds"))
        if t.actual_finish:
            sub(e, "ActualFinish", t.actual_finish.isoformat(timespec="seconds"))
        if t.remaining_days is not None:
            sub(e, "RemainingDuration", _iso_hours(t.remaining_days, p.minutes_per_day))
        for uid, typ, lag in t.preds:
            pl = sub(e, "PredecessorLink")
            sub(pl, "PredecessorUID", uid)
            sub(pl, "Type", {v: k for k, v in LINK_TYPES.items()}[typ])
            sub(pl, "LinkLag", round(lag * p.minutes_per_day * 10))
            sub(pl, "LagFormat", 7)
        if t.baseline_start:
            b = sub(e, "Baseline")
            sub(b, "Number", 0)
            sub(b, "Start", t.baseline_start.isoformat(timespec="seconds"))
            sub(b, "Finish", t.baseline_finish.isoformat(timespec="seconds"))
        for fname, val in t.fields.items():
            x = sub(e, "ExtendedAttribute")
            sub(x, "FieldID", FIELD_IDS[fname])
            sub(x, "Value", val)
    ET.ElementTree(root).write(str(path), encoding="utf-8", xml_declaration=True)
