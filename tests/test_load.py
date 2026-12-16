"""Aerobic decoupling (Pa:HR), rTSS / hrTSS and the PMC on synthetic data.

No real FIT files are committed (personal data), so activities are built as
the dict ``parse_fit`` returns: 1 Hz records + one session.
"""

import datetime as dt

import pytest

from vertical_sync import fit_parser
from vertical_sync.analysis import assess_activity, assess_load
from vertical_sync.load import ATL_DAYS, CTL_DAYS, compute_pmc


T0 = dt.datetime(2026, 11, 1, 8, 0, 0)


def _activity(duration_s, speed, hr, sport="running", altitude=None):
    """speed / hr / altitude: constants or callables of the elapsed second."""
    f = lambda v, t: v(t) if callable(v) else v  # noqa: E731
    records, dist = [], 0.0
    for t in range(duration_s):
        v = f(speed, t)
        dist += v
        records.append({
            "timestamp": T0 + dt.timedelta(seconds=t),
            "enhanced_speed": v,
            "distance": dist,
            "enhanced_altitude": f(altitude, t) if altitude is not None else 200.0,
            "heart_rate": f(hr, t),
        })
    session = {
        "sport": sport, "total_distance": dist, "total_timer_time": duration_s,
        "total_ascent": 0, "total_descent": 0, "avg_heart_rate": 145,
        "max_heart_rate": 160, "enhanced_avg_speed": dist / duration_s,
        "start_time": T0,
    }
    return {"records": records, "sessions": [session], "laps": []}


def _analyze(fit):
    return fit_parser.analyze_activity(fit, "20261101_run.fit")


@pytest.fixture(autouse=True)
def _profile(monkeypatch):
    # Pin the profile instead of depending on config/athlete*.toml.
    monkeypatch.setattr(fit_parser, "THRESHOLD_PACE_S_PER_KM", 250)  # 4:10/km = 4 m/s
    monkeypatch.setattr(fit_parser, "HR_THRESHOLD", 170)
    monkeypatch.setattr(fit_parser, "HR_REST", 50)


def test_steady_run_is_coupled():
    m = _analyze(_activity(5400, 3.0, 145))
    assert m["aerobic_decoupling_pct"] == pytest.approx(0.0, abs=0.1)
    assert m["aerobic_decoupling"]["warmup_excluded_s"] == 600


def test_hr_drift_at_same_pace_decouples():
    # HR rises linearly 140 -> 160 at constant pace.
    m = _analyze(_activity(5400, 3.0, lambda t: 140 + 20 * t / 5400))
    dec = m["aerobic_decoupling_pct"]
    assert 5 < dec < 10
    assert m["aerobic_decoupling"]["second_half"]["avg_hr"] > m["aerobic_decoupling"]["first_half"]["avg_hr"]
    assert any(o["category"] == "aerobic_fitness" and "Pa:HR" in o["detail"]
               for o in assess_activity(m))


def test_slowing_at_same_hr_decouples_but_drift_does_not_see_it():
    m = _analyze(_activity(5400, lambda t: 3.2 if t < 2700 else 2.8, 145))
    assert m["aerobic_decoupling_pct"] > 10
    assert m["cardiac_drift_pct"] == 0.0


def test_climb_is_grade_adjusted():
    # Same HR, slower on a steady 10% climb in the 2nd half: GAP keeps the
    # effort equal, so decoupling must stay far below the raw pace drop.
    def speed(t):
        return 3.0 if t < 3000 else 2.0

    def alt(t):
        return 200.0 if t < 3000 else 200.0 + 0.10 * 2.0 * (t - 3000)

    m = _analyze(_activity(5400, speed, 145, altitude=alt))
    assert abs(m["aerobic_decoupling_pct"]) < 15


def test_short_run_has_no_decoupling():
    m = _analyze(_activity(1800, 3.0, 145))
    assert m["aerobic_decoupling_pct"] is None


def test_rtss_one_hour_at_threshold_is_100():
    m = _analyze(_activity(3600, 4.0, 170))
    assert m["tss_method"] == "rTSS"
    assert m["intensity_factor"] == pytest.approx(1.0, abs=0.01)
    assert m["tss"] == pytest.approx(100, abs=1)


def test_rtss_easy_run():
    # 1 h at 75% of threshold speed -> IF 0.75 -> ~56 rTSS.
    m = _analyze(_activity(3600, 3.0, 140))
    assert m["tss"] == pytest.approx(56.2, abs=1)


def test_ngp_weights_surges():
    # Alternating 2 min fast / 2 min slow: NGP > average speed.
    m = _analyze(_activity(3600, lambda t: 4.5 if (t // 120) % 2 else 2.5, 150))
    assert m["intensity_factor"] > 3.5 / 4.0


def test_cycling_falls_back_to_hr_tss():
    m = _analyze(_activity(3600, 8.0, 170, sport="cycling"))
    assert m["tss_method"] == "hrTSS"
    assert m["tss"] == pytest.approx(100, abs=1)
    assert m["aerobic_decoupling_pct"] is None


def test_pmc_constant_load_converges_and_tsb_is_previous_day():
    days = [dt.date(2026, 1, 1) + dt.timedelta(days=i) for i in range(300)]
    series = compute_pmc({d: 60.0 for d in days}, days[0], days[-1])
    assert series[-1]["ctl"] == pytest.approx(60, abs=0.5)
    assert series[-1]["atl"] == pytest.approx(60, abs=0.1)
    first = series[0]
    assert first["tsb"] == 0  # nothing before day 1
    assert first["ctl"] == pytest.approx(60 / CTL_DAYS, abs=0.1)
    assert first["atl"] == pytest.approx(60 / ATL_DAYS, abs=0.1)
    assert series[1]["tsb"] == pytest.approx(first["ctl"] - first["atl"], abs=0.1)


def _load(tsb, ramp, date="2026-03-01", sufficient=True):
    return {
        "current": {"date": date, "ctl": 50, "atl": 50 - tsb, "tsb": tsb,
                    "tsb_tomorrow": tsb, "ctl_ramp_7d": ramp},
        "seed": {"sufficient": sufficient, "from": "2025-10-01"},
        "unscored": 0,
    }


def test_assess_load_flags(monkeypatch):
    from vertical_sync import analysis
    monkeypatch.setattr(analysis, "RACE", {})
    cats = lambda obs: {(o["type"], o["category"]) for o in obs}  # noqa: E731
    assert ("weakness", "fatigue") in cats(assess_load(_load(-35, 2)))
    assert ("weakness", "load") in cats(assess_load(_load(-15, 9)))
    assert ("info", "load") in cats(assess_load(_load(0, 2, sufficient=False)))

    monkeypatch.setattr(analysis, "RACE", {"date": "2026-03-05"})
    obs = assess_load(_load(-12, 0))
    assert ("info", "taper") in cats(obs) and ("weakness", "taper") in cats(obs)
