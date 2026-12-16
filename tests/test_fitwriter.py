"""The synthetic FIT encoder round-trips through the real parser."""

import datetime as dt

from vertical_sync.fit_parser import analyze_activity, parse_fit

import synth


def test_steady_run_round_trip(tmp_path):
    path = synth.steady_run(tmp_path / "20260302_Footing_1.fit", synth.T0, 50, "5:00", 145)
    data = parse_fit(path)

    assert len(data["records"]) == 3000
    rec = data["records"][1]
    assert rec["heart_rate"] == 145
    assert rec["enhanced_speed"] == 3.333
    assert abs(rec["enhanced_altitude"] - 200.0) < 0.2
    assert rec["timestamp"] == synth.T0 + dt.timedelta(seconds=1)

    m = analyze_activity(data, path.name)
    assert m["sport"] == "running"
    assert m["date"] == "2026-03-02"
    assert m["distance_km"] == 10.0
    assert m["duration_s"] == 3000
    assert m["avg_pace"] == "5:00"
    assert m["hr_zones"]["Z2"]["pct"] == 100.0
