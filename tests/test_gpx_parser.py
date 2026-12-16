"""GPX race-route terrain profile (`vs course`)."""

import pytest

from vertical_sync.gpx_parser import _segments, analyze_gpx, parse_gpx

import synth

# 2.5 km at +12 % (+300 m), 2.5 km at -12 % (-300 m), 5 km flat: 10 km, 300 D+.
LEGS = [(2500, 0.12), (2500, -0.12), (5000, 0.0)]


@pytest.fixture
def route(tmp_path):
    return analyze_gpx(synth.gpx_route(tmp_path / "course.gpx", LEGS))


def test_totals(route):
    assert route["source"] == "course.gpx"
    assert route["points"] == 201  # 50 m spacing
    assert route["distance_km"] == pytest.approx(10.0, abs=0.02)
    # The 5-point smoothing rounds the sharp summit off by ~7 m.
    assert route["ascent_m"] == pytest.approx(300, abs=10)
    assert route["descent_m"] == pytest.approx(300, abs=10)
    assert route["vertical_ratio_m_km"] == pytest.approx(30, abs=1)
    assert route["km_effort"] == pytest.approx(13.0, abs=0.1)
    assert route["elevation"]["min"] == 500
    assert route["elevation"]["max"] == pytest.approx(800, abs=10)


def test_per_km_tags(route):
    types = [k["type"] for k in route["per_km"]]
    assert types[:2] == ["climb", "climb"]
    assert types[3:5] == ["descent", "descent"]
    assert set(types[6:]) == {"flat"}
    assert route["per_km"][0]["ascent_m"] == pytest.approx(120, abs=5)


def test_segments_are_one_climb_then_one_descent(route):
    segs = route["segments"]
    assert [s["type"] for s in segs] == ["climb", "descent"]
    climb, descent = segs
    assert climb["start_km"] == 0.0
    assert climb["end_km"] == pytest.approx(2.5, abs=0.1)
    assert climb["net_m"] == pytest.approx(300, abs=10)
    assert climb["avg_grade_pct"] == pytest.approx(12.0, abs=0.5)
    # The trailing flat is absorbed into the descent (no counter-move >= 25 m).
    assert descent["end_km"] == pytest.approx(10.0, abs=0.05)
    assert descent["net_m"] == pytest.approx(-300, abs=10)


def test_gradient_distribution(route):
    bands = {b["range"]: b for b in route["gradient_distribution"]}
    assert bands["10% a 20%"]["pct"] == pytest.approx(25, abs=2)
    assert bands["-20% a -10%"]["pct"] == pytest.approx(25, abs=2)
    assert sum(b["pct"] for b in bands.values()) == pytest.approx(100, abs=0.5)


def test_small_bumps_do_not_make_segments():
    # Alternating +/-20 m bumps stay below the 25 m swing threshold.
    import numpy as np
    ele = np.array([0, 20, 0, 20, 0, 20, 0], dtype=float)
    cum = np.arange(len(ele)) * 200.0
    assert [s["type"] for s in _segments(cum, ele)] == ["climb"]


def test_gpx_1_0_and_planned_times_are_ignored(tmp_path):
    plain = analyze_gpx(synth.gpx_route(tmp_path / "a.gpx", LEGS))
    other = analyze_gpx(synth.gpx_route(tmp_path / "b.gpx", LEGS, version="1.0", with_time=True))
    for key in ("distance_km", "ascent_m", "descent_m", "segments", "per_km"):
        assert plain[key] == other[key]


def test_missing_elevation_inherits_previous(tmp_path):
    path = tmp_path / "gaps.gpx"
    path.write_text(
        '<gpx xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>'
        '<trkpt lat="45.0" lon="4.8"><ele>300</ele></trkpt>'
        '<trkpt lat="45.001" lon="4.8"></trkpt>'
        '<trkpt lon="4.8"><ele>999</ele></trkpt>'
        '<trkpt lat="45.002" lon="4.8"><ele>bad</ele></trkpt>'
        "</trkseg></trk></gpx>"
    )
    assert parse_gpx(path) == [(45.0, 4.8, 300.0), (45.001, 4.8, 300.0), (45.002, 4.8, 300.0)]


def test_too_short_route_is_none(tmp_path):
    path = tmp_path / "one.gpx"
    path.write_text('<gpx><trk><trkseg><trkpt lat="45" lon="4"><ele>1</ele></trkpt></trkseg></trk></gpx>')
    assert analyze_gpx(path) is None
