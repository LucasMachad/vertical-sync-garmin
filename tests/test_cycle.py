"""Training-cycle tracking (`vs cycle`) over two synthetic weeks."""

import datetime as dt

import pytest

from vertical_sync.cycle import _week_start, _zone_of, compute_cycle
from vertical_sync.vdot import training_paces

import synth

MON = synth.T0  # Monday 2026-03-02


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("fit")
    day = lambda n: MON + dt.timedelta(days=n)
    return sorted([
        # Week 1 (2026-03-02): easy footing, interval session, long run, a ride.
        synth.steady_run(tmp_path / "20260302_Footing.fit", day(0), 50, "5:00", 145),
        synth.interval_session(tmp_path / "20260304_5x3_T.fit", day(2)),
        synth.steady_run(tmp_path / "20260308_Sortie_longue.fit", day(6), 110, "5:00", 150),
        synth.steady_run(tmp_path / "20260307_Velo.fit", day(5), 30, "2:00", 130, sport="cycling"),
        # Week 2 (2026-03-09): one footing with a hard finish (no workout).
        synth.steady_run(tmp_path / "20260310_Footing.fit", day(8), 40, "5:00", 145),
        synth.steady_run(tmp_path / "20260312_Tempo.fit", day(10), 30, "4:20", 170),
    ])


@pytest.fixture(scope="module")
def cycle(files):
    return compute_cycle(files, vdot=50.0)


def test_weeks(cycle):
    assert [w["week_start"] for w in cycle["weeks"]] == ["2026-03-02", "2026-03-09"]
    w1, w2 = cycle["weeks"]
    assert w1["runs"] == 3  # the ride is ignored
    assert w2["runs"] == 2
    # Interval session: 10' @ 5:20, 5 x 3' at the rep paces, 4 x 2' @ 6:00, 10' @ 5:30.
    reps_m = sum(180 * synth.pace_to_speed(p) for p in synth.INTERVAL_REP_PACES)
    session_m = 600 * synth.pace_to_speed("5:20") + reps_m + 480 * synth.pace_to_speed("6:00") \
        + 600 * synth.pace_to_speed("5:30")
    assert w1["km"] == pytest.approx(10 + 22 + session_m / 1000, abs=0.1)
    assert w2["km"] == pytest.approx(8 + 30 * 60 * synth.pace_to_speed("4:20") / 1000, abs=0.1)


def test_long_run(cycle):
    lr = cycle["weeks"][0]["long_run"]
    assert lr["date"] == "2026-03-08"
    assert lr["duration_s"] == 110 * 60
    assert lr["km"] == pytest.approx(22.0, abs=0.01)


def test_intensity_distribution(cycle):
    w1, w2 = cycle["weeks"]
    for w in (w1, w2):
        assert w["z12_pct"] + w["z3_pct"] + w["z45_pct"] == pytest.approx(100, abs=0.5)
    # Week 2: 40' at 145 bpm (Z2) + 30' at 170 bpm (Z4).
    assert w2["z12_pct"] == pytest.approx(40 / 70 * 100, abs=0.5)
    assert w2["z45_pct"] == pytest.approx(30 / 70 * 100, abs=0.5)


def test_quality_volume_by_vdot_zone(cycle):
    w1, w2 = cycle["weeks"]
    assert w1["quality_sessions"] == 1
    # Five 3' reps at 3:49-4:02/km: all nearest the VDOT 50 I pace.
    assert w1["quality_by_zone_s"] == {"R": 0, "I": 900, "T": 0, "M": 0}
    assert w1["quality_time"] == "0:15:00"
    # The hard run without workout laps counts as quality (Z4-Z5 >= 25 %),
    # but its reps can't be measured.
    assert w2["quality_sessions"] == 1
    assert w2["quality_time_s"] == 0


def test_easy_ef_only_on_footings(cycle):
    w1, w2 = cycle["weeks"]
    # Footing (10 km) and long run (22 km > 20 km window): only the footing.
    assert w1["easy_runs_ef"] == 1
    assert w1["easy_ef"] == pytest.approx(3.333 * 60 / 145, abs=0.01)
    assert w2["easy_runs_ef"] == 1  # the 8 km footing; the tempo is quality


def test_quality_session_row(cycle):
    (q,) = cycle["quality_sessions"]
    assert q["date"] == "2026-03-04"
    assert q["workout"] == "5x3' T"
    assert q["reps"] == 5
    assert q["work_time_s"] == 900
    assert q["rep_pace"] == "3:52"
    assert (q["in_target"], q["with_target"]) == (4, 5)
    assert q["fade_pct"] == [pytest.approx(-2.7, abs=0.2)]
    assert q["rep_ef"] > 0


def test_paces_header(cycle):
    assert cycle["vdot"] == 50.0
    assert set(cycle["paces"]) == {"M", "T", "I", "R"}


def test_without_vdot_no_zone_split(files):
    c = compute_cycle(files, vdot=None)
    assert c["paces"] is None
    assert sum(c["weeks"][0]["quality_by_zone_s"].values()) == 0
    assert c["weeks"][0]["quality_sessions"] == 1


def test_week_start_is_monday():
    assert _week_start(20260302) == dt.date(2026, 3, 2)
    assert _week_start(20260308) == dt.date(2026, 3, 2)
    assert _week_start(20260309) == dt.date(2026, 3, 9)


def test_zone_of():
    paces = training_paces(50.0)
    assert _zone_of(paces["T"]["s_per_km"], paces) == "T"
    assert _zone_of(paces["R"]["s_per_km"] - 10, paces) == "R"
    # Slower than M pace + 15 s: not quality.
    assert _zone_of(paces["M"]["s_per_km"] + 16, paces) is None
