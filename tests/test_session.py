"""Quality-session analysis (`vs session`) on a synthetic structured workout."""

import datetime as dt

import pytest

from vertical_sync.fit_parser import parse_fit
from vertical_sync.session import analyze_session, repeated_steps, step_target

import synth


@pytest.fixture
def s(interval_fit):
    return analyze_session(parse_fit(interval_fit), interval_fit.name, vdot=50.0)


def test_structure(s):
    assert s["workout"] == "5x3' T"
    assert s["vdot"] == 50.0
    assert len(s["reps"]) == 5
    assert [r["set"] for r in s["reps"]] == [1] * 5
    assert len(s["recoveries"]) == 4
    assert [r["after_rep"] for r in s["recoveries"]] == [1, 2, 3, 4]
    assert [o["phase"] for o in s["warmup_cooldown"]] == ["warmup", "cooldown"]
    assert s["summary"]["work_time_s"] == 900
    assert s["summary"]["work_time"] == "0:15:00"


def test_reps_against_pace_target(s):
    reps = s["reps"]
    assert [r["pace"] for r in reps] == synth.INTERVAL_REP_PACES
    assert reps[0]["target"]["range"] == "3:45-3:55"
    assert [r["in_target"] for r in reps] == [True, True, True, True, False]
    # 4:02 is 7 s/km slower than the slow end of the target.
    assert reps[4]["target_delta_s_per_km"] == 7
    assert all(r["compared_on"] == "pace" for r in reps)  # flat reps
    assert all(r["nearest_vdot_zone"] is None for r in reps)  # target given
    assert s["summary"]["targets"] == "pace"
    assert (s["summary"]["in_target"], s["summary"]["with_target"]) == (4, 5)


def test_set_kpis(s):
    (st,) = s["sets"]
    assert st["reps"] == 5
    assert st["mean_pace"] == "3:52"
    # Last two reps slower than the first two -> negative fade.
    assert st["fade_pct"] == pytest.approx(-2.7, abs=0.2)
    assert st["pace_cv_pct"] > 0
    assert st["end_hr_drift_bpm"] == 0  # every rep ends capped at 172


def test_hr_recovery(s):
    # Recovery HR falls 172 -> 140 bpm over the first 60 s.
    for r in s["recoveries"]:
        assert r["kind"] == "recovery"
        assert r["hr_start"] == pytest.approx(171, abs=1)
        assert r["hr_drop_60s"] == pytest.approx(30, abs=2)
    assert s["summary"]["hr_drop_60s_mean"] == pytest.approx(30, abs=2)


def test_open_target_uses_nearest_vdot_zone(tmp_path):
    path = synth.interval_session(tmp_path / "20260302_open.fit", open_target=True)
    s = analyze_session(parse_fit(path), path.name, vdot=50.0)
    assert s["summary"]["targets"] == "open"
    assert s["summary"]["in_target"] is None
    # 3:50/km at VDOT 50 sits next to I pace (~3:55).
    zone = s["reps"][0]["nearest_vdot_zone"]
    assert zone["zone"] == "I"
    assert zone["delta_s_per_km"] < 0


def test_short_active_lap_is_skipped(tmp_path):
    path = synth.interval_session(tmp_path / "20260302_skip.fit", short_rep=True)
    s = analyze_session(parse_fit(path), path.name)
    assert s["summary"]["reps"] == 5
    assert s["summary"]["skipped_reps"] == 1


def test_unstructured_run_is_not_a_session(tmp_path):
    path = synth.steady_run(tmp_path / "20260302_Footing.fit", synth.T0, 30, "5:00", 145)
    assert analyze_session(parse_fit(path), path.name) is None


# --- unit level --------------------------------------------------------------

def test_step_target_pace_and_raw_mm_s():
    pace = step_target({"target_type": "speed", "custom_target_speed_low": 4.0,
                        "custom_target_speed_high": 4.2})
    assert pace["type"] == "pace"
    assert (pace["fast_s_per_km"], pace["slow_s_per_km"]) == (238, 250)
    # Unresolved subfield: raw mm/s.
    raw = step_target({"target_type": "speed", "custom_target_value_low": 4000,
                       "custom_target_value_high": 4200})
    assert raw["range"] == pace["range"]
    assert step_target({"target_type": "open"}) is None
    assert step_target(None) is None


@pytest.mark.parametrize("lo, hi, expected", [
    (150, 175, (150, 175, "150-175 bpm")),   # plain bpm
    (1, 145, (0, 145, "<145 bpm")),          # "below 145"
    (80, 90, (152, 171, "152-171 bpm")),     # % of HR max (example profile: 190)
])
def test_step_target_hr(lo, hi, expected):
    t = step_target({"target_type": "heart_rate", "custom_target_heart_rate_low": lo,
                     "custom_target_heart_rate_high": hi})
    assert (t["low_bpm"], t["high_bpm"], t["range"]) == expected


def test_repeated_steps():
    steps = [{"message_index": i} for i in range(5)]
    steps[3] = {"message_index": 3, "duration_type": "repeat_until_steps_cmplt", "duration_step": 1}
    assert repeated_steps(steps) == {1, 2}
    assert repeated_steps([{"message_index": 0, "duration_type": "time"}]) is None


def _lap(start, seconds, intensity, step, speed=4.0, ascent=0, descent=0, hr=165):
    return {"start_time": start, "total_elapsed_time": seconds, "total_timer_time": seconds,
            "total_distance": speed * seconds, "enhanced_avg_speed": speed,
            "total_ascent": ascent, "total_descent": descent,
            "avg_heart_rate": hr, "intensity": intensity, "wkt_step_index": step}


def test_two_sets_and_between_sets_recovery():
    """2 x (2 x 60 s) with an active-tagged R3 between the sets (Garmin
    template): the out-of-repeat active step is a recovery, not a rep."""
    t = synth.T0
    laps, i = [], 0
    for step, intensity, sec in [(0, "active", 60), (1, "recovery", 60), (0, "active", 60),
                                 (1, "recovery", 60), (3, "active", 180),
                                 (4, "active", 60), (5, "recovery", 60), (4, "active", 60)]:
        laps.append(_lap(t + dt.timedelta(seconds=i), sec, intensity, step))
        i += sec
    steps = [{"message_index": k} for k in range(7)]
    steps[2] = {"message_index": 2, "duration_type": "repeat_until_steps_cmplt", "duration_step": 0}
    steps[6] = {"message_index": 6, "duration_type": "repeat_until_steps_cmplt", "duration_step": 4}
    s = analyze_session({"laps": laps, "records": [], "workout_steps": steps}, "x.fit")

    assert [r["set"] for r in s["reps"]] == [1, 1, 2, 2]
    assert [r["kind"] for r in s["recoveries"]] == ["recovery", "recovery", "between_sets", "recovery"]
    assert s["summary"]["sets"] == 2


def test_hilly_rep_is_compared_on_gap():
    # 60 s at 3 m/s gaining 18 m (10 % net grade): GAP much faster than pace.
    lap = _lap(synth.T0, 60, "active", 0, speed=3.0, ascent=18)
    s = analyze_session({"laps": [lap], "records": [], "workout_steps": []}, "x.fit", vdot=50)
    rep = s["reps"][0]
    assert rep["vert_pct"] == 10.0
    assert rep["compared_on"] == "gap"
    assert rep["gap_s_per_km"] < rep["pace_s_per_km"] - 60
