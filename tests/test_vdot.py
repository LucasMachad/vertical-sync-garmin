"""VDOT (Daniels–Gilbert): equations, predictions, training paces, parsing."""

import pytest

from vertical_sync import vdot as v


def test_velocity_for_vo2_inverts_vo2_cost():
    for speed in (150.0, 200.0, 268.0, 350.0):
        assert v.velocity_for_vo2(v.vo2_cost(speed)) == pytest.approx(speed)


@pytest.mark.parametrize("distance, time, expected", [
    # Daniels' Running Formula tables.
    (5000, "19:57", 50.0),
    (10000, "41:21", 50.0),
    (21097.5, "1:31:35", 50.0),
    (42195, "3:10:49", 50.0),
    (10000, "35:22", 60.0),
])
def test_vdot_from_performance_matches_daniels_tables(distance, time, expected):
    assert v.vdot_from_performance(distance, v.parse_time(time)) == pytest.approx(expected, abs=0.3)


@pytest.mark.parametrize("dist", [1500, v.MILE_M, 5000, 10000, 21097.5, v.MARATHON_M])
def test_predict_time_is_inverse_of_vdot(dist):
    t = v.predict_time(50.0, dist)
    assert v.vdot_from_performance(dist, t) == pytest.approx(50.0, abs=1e-6)


def test_predictions_get_slower_with_distance():
    times = [v.predict_time(50, d) for d in v.PREDICTION_DISTANCES.values()]
    paces = [t / d for t, d in zip(times, v.PREDICTION_DISTANCES.values())]
    assert paces == sorted(paces)


def test_training_paces_vdot_50():
    p = v.training_paces(50.0)
    # Daniels VDOT 50: T 4:15/km, I 3:55/km, M ~4:31/km, R ~3:40/km.
    assert p["T"]["s_per_km"] == pytest.approx(255, abs=4)
    assert p["I"]["s_per_km"] == pytest.approx(235, abs=4)
    assert p["M"]["s_per_km"] == pytest.approx(271, abs=4)
    assert p["R"]["s_per_km"] == pytest.approx(220, abs=5)
    # Zones are ordered E (slowest) > M > T > I > R (fastest).
    assert (p["E"]["slow_s_per_km"] > p["E"]["fast_s_per_km"] > p["M"]["s_per_km"]
            > p["T"]["s_per_km"] > p["I"]["s_per_km"] > p["R"]["s_per_km"])


def test_threshold_pace_round_trip():
    t_pace = v.training_paces(50.0)["T"]["s_per_km"]
    assert v.vdot_from_threshold_pace(t_pace) == pytest.approx(50.0, abs=0.3)


@pytest.mark.parametrize("raw, metres", [
    ("10k", 10000), ("semi", 21097.5), ("Marathon", v.MARATHON_M), ("mile", v.MILE_M),
    ("5000m", 5000), ("15km", 15000), ("8k", 8000), ("12.5", 12500),
])
def test_parse_distance(raw, metres):
    assert v.parse_distance(raw) == pytest.approx(metres)


@pytest.mark.parametrize("raw, seconds", [("41:21", 2481), ("1:31:35", 5495), ("95", 95)])
def test_parse_time(raw, seconds):
    assert v.parse_time(raw) == seconds


def test_formatting():
    assert v.format_pace_s(255) == "4:15"
    assert v.format_pace_s(239.6) == "4:00"
    assert v.format_time_s(2481) == "41:21"
    assert v.format_time_s(5495) == "1:31:35"


def test_vdot_report_threshold_check():
    rep = v.vdot_report(50.0, "10k 41:21", threshold_pace_s_per_km=270)
    assert rep["vdot"] == 50.0
    assert [p["distance"] for p in rep["predictions"]] == list(v.PREDICTION_DISTANCES)
    tenk = next(p for p in rep["predictions"] if p["distance"] == "10k")
    assert tenk["time"] == v.format_time_s(tenk["time_s"])
    assert rep["paces"]["T"]["pace"] == v.format_pace_s(rep["paces"]["T"]["s_per_km"])

    check = rep["threshold_check"]
    # A config threshold slower than the VDOT T pace -> positive gap, lower VDOT.
    assert check["diff_s_per_km"] == 270 - rep["paces"]["T"]["s_per_km"] > 0
    assert check["vdot_implied_by_config"] < 50.0

    assert v.vdot_report(50.0, "x")["threshold_check"] is None
