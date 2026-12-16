"""Training load: Performance Management Chart (CTL / ATL / TSB).

Each activity carries a TSS (``fit_parser.analyze_activity``: rTSS for runs,
HR-based TSS otherwise). Daily TSS is summed and smoothed with the classic
exponentially weighted averages (TrainingPeaks / Banister):

- CTL "fitness"  : 42-day constant — chronic load;
- ATL "fatigue"  : 7-day constant  — acute load;
- TSB "form"     : CTL - ATL of the previous day, i.e. the freshness you start
  the day with (before today's session).

``X_today = X_yesterday + (TSS_today - X_yesterday) / days``

CTL starts at 0, so the series needs history before the displayed window to
settle: the CLI seeds it with SEED_DAYS of activities (3 time constants, ~95 %
of the initial bias gone). The CLI computes; reading the curve is the LLM's job.
"""

import datetime as dt
from collections import defaultdict
from pathlib import Path

from .fit_parser import analyze_activity, parse_fit


CTL_DAYS = 42
ATL_DAYS = 7
SEED_DAYS = 3 * CTL_DAYS


def _to_date(date_int: int) -> dt.date:
    return dt.datetime.strptime(str(date_int), "%Y%m%d").date()


def daily_tss(files: list[Path]) -> tuple[dict[dt.date, float], list[dict]]:
    """Sum TSS per day over FIT files.

    Returns ``(tss by date, activities)`` where each activity is a short row
    (date, sport, duration, TSS, method, IF). Activities without a TSS (no HR,
    no speed, or no threshold configured) are kept with ``tss = None``.
    """
    per_day: dict[dt.date, float] = defaultdict(float)
    rows = []
    for f in files:
        m = analyze_activity(parse_fit(f), f.name)
        if not m or not m.get("date_int"):
            continue
        day = _to_date(m["date_int"])
        if m.get("tss") is not None:
            per_day[day] += m["tss"]
        rows.append({
            "date": m["date"],
            "filename": m["filename"],
            "sport": m["sport"],
            "duration": m["duration"],
            "tss": m.get("tss"),
            "tss_method": m.get("tss_method"),
            "intensity_factor": m.get("intensity_factor"),
        })
    return dict(per_day), rows


def compute_pmc(tss_by_day: dict[dt.date, float], first: dt.date, end: dt.date) -> list[dict]:
    """Daily CTL / ATL / TSB from ``first`` to ``end`` (inclusive)."""
    ctl = atl = 0.0
    out = []
    day = first
    while day <= end:
        tsb = ctl - atl  # form going into the day
        tss = tss_by_day.get(day, 0.0)
        ctl += (tss - ctl) / CTL_DAYS
        atl += (tss - atl) / ATL_DAYS
        out.append({
            "date": day.isoformat(),
            "tss": round(tss, 1),
            "ctl": round(ctl, 1),
            "atl": round(atl, 1),
            "tsb": round(tsb, 1),
        })
        day += dt.timedelta(days=1)
    return out


def compute_load(files: list[Path], start: dt.date, end: dt.date,
                 seed_start: dt.date) -> dict:
    """PMC over ``[start, end]``, seeded from ``seed_start``.

    ``files`` must cover ``[seed_start, end]``. Returns the daily series for
    the displayed window, a weekly roll-up (ISO weeks, Monday start: TSS
    total, end-of-week CTL/ATL/TSB, CTL ramp vs the previous week) and the
    current state.
    """
    tss_by_day, activities = daily_tss(files)
    first_activity = min(tss_by_day) if tss_by_day else None
    series_start = min(seed_start, first_activity) if first_activity else seed_start
    series = compute_pmc(tss_by_day, series_start, end)
    by_date = {r["date"]: r for r in series}

    daily = [r for r in series if r["date"] >= start.isoformat()]

    weekly = []
    week_start = start - dt.timedelta(days=start.weekday())
    while week_start <= end:
        week_end = min(week_start + dt.timedelta(days=6), end)
        days = [r for r in series if week_start.isoformat() <= r["date"] <= week_end.isoformat()]
        last = by_date[week_end.isoformat()]
        prev = by_date.get((week_start - dt.timedelta(days=1)).isoformat())
        weekly.append({
            "week_start": week_start.isoformat(),
            "tss": round(sum(r["tss"] for r in days)),
            "ctl": last["ctl"],
            "atl": last["atl"],
            "tsb": last["tsb"],
            "ctl_ramp": round(last["ctl"] - prev["ctl"], 1) if prev else None,
            "partial": week_end < week_start + dt.timedelta(days=6),
        })
        week_start += dt.timedelta(days=7)

    today = by_date[end.isoformat()]
    week_ago = by_date.get((end - dt.timedelta(days=7)).isoformat())
    current = {
        "date": end.isoformat(),
        "ctl": today["ctl"],
        "atl": today["atl"],
        # Form for tomorrow = today's CTL - ATL (after today's session).
        "tsb": today["tsb"],
        "tsb_tomorrow": round(today["ctl"] - today["atl"], 1),
        "ctl_ramp_7d": round(today["ctl"] - week_ago["ctl"], 1) if week_ago else None,
    }

    seeded_days = (start - series_start).days
    return {
        "period": {"start": start.isoformat(), "end": end.isoformat()},
        "seed": {
            "from": series_start.isoformat(),
            "days_before_start": seeded_days,
            # CTL is underestimated if the data doesn't reach back to the seed
            # start (first activity more than two weeks into the seed window).
            "sufficient": first_activity is not None
            and (first_activity - seed_start).days <= 14,
            "first_activity": first_activity.isoformat() if first_activity else None,
        },
        "constants": {"ctl_days": CTL_DAYS, "atl_days": ATL_DAYS},
        "current": current,
        "weekly": weekly,
        "daily": daily,
        "activities": [a for a in activities if a["date"] >= start.isoformat()],
        "unscored": sum(1 for a in activities
                        if a["tss"] is None and a["date"] >= start.isoformat()),
    }
