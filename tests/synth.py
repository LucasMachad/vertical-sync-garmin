"""Synthetic activities and routes for the tests.

Each builder writes a small, fully controlled file (FIT via ``fitwriter``, GPX
as plain XML) whose expected metrics can be worked out by hand: constant
speeds, step HR, straight-line routes with known grades.
"""

import datetime as dt
from pathlib import Path

from fitwriter import FitWriter

T0 = dt.datetime(2026, 3, 2, 7, 0, tzinfo=dt.timezone.utc)


def pace_to_speed(pace: str) -> float:
    """'3:50' (min/km) -> m/s."""
    m, s = pace.split(":")
    return 1000 / (int(m) * 60 + int(s))


class _Track:
    """Accumulates 1 Hz records and laps for one activity."""

    def __init__(self, start: dt.datetime, altitude: float = 200.0):
        self.t = start
        self.dist = 0.0
        self.alt = altitude
        self.records: list[dict] = []
        self.laps: list[dict] = []
        self.ascent = 0.0
        self.descent = 0.0

    def segment(self, seconds: int, speed: float, hr, grade: float = 0.0,
                intensity: str | None = None, step: int | None = None) -> None:
        """Append ``seconds`` of running at ``speed``; ``hr`` is an int or a
        callable of the second index. Closes one lap over the segment."""
        start, d0 = self.t, self.dist
        up = down = 0.0
        hrs = []
        for i in range(seconds):
            h = hr(i) if callable(hr) else hr
            hrs.append(h)
            self.records.append({"timestamp": self.t, "distance": self.dist,
                                 "heart_rate": h, "enhanced_speed": speed,
                                 "enhanced_altitude": self.alt})
            dz = speed * grade
            self.alt += dz
            up += max(dz, 0)
            down += max(-dz, 0)
            self.dist += speed
            self.t += dt.timedelta(seconds=1)
        self.ascent += up
        self.descent += down
        self.laps.append({
            "start_time": start, "timestamp": self.t,
            "total_elapsed_time": seconds, "total_timer_time": seconds,
            "total_distance": self.dist - d0, "enhanced_avg_speed": speed,
            "avg_heart_rate": round(sum(hrs) / len(hrs)), "max_heart_rate": max(hrs),
            "total_ascent": round(up), "total_descent": round(down),
            "intensity": intensity, "wkt_step_index": step,
        })

    def write(self, path: Path, sport: str = "running", workout: str | None = None,
              steps: list[dict] | None = None, laps: bool = True) -> Path:
        w = FitWriter()
        w.add("file_id", type="activity", manufacturer="garmin", time_created=self.records[0]["timestamp"])
        if workout:
            w.add("workout", wkt_name=workout, sport=sport)
            for s in steps or []:
                w.add("workout_step", **s)
        for r in self.records:
            w.add("record", **r)
        if laps:
            for lap in self.laps:
                w.add("lap", **lap)
        duration = len(self.records)
        hrs = [r["heart_rate"] for r in self.records]
        w.add("session", start_time=self.records[0]["timestamp"], timestamp=self.t,
              sport=sport, total_elapsed_time=duration, total_timer_time=duration,
              total_distance=self.dist, enhanced_avg_speed=self.dist / duration,
              avg_heart_rate=round(sum(hrs) / len(hrs)), max_heart_rate=max(hrs),
              total_ascent=round(self.ascent), total_descent=round(self.descent))
        return w.write(path)


def steady_run(path: Path, start: dt.datetime, minutes: float, pace: str, hr: int,
               sport: str = "running", grade: float = 0.0) -> Path:
    """Constant-pace, constant-HR run (one lap, no workout)."""
    tr = _Track(start)
    tr.segment(int(minutes * 60), pace_to_speed(pace), hr, grade=grade)
    return tr.write(path, sport=sport, laps=False)


def recovery_hr(i: int) -> int:
    """HR during a recovery jog: 172 bpm falling linearly to 140 over 60 s."""
    return max(140, round(172 - 32 * i / 60))


# Garmin structured workout "5x3' T": warmup, 5 x (3 min @ 3:45-3:55/km,
# 2 min jog), cooldown. Step 3 repeats steps 1..2.
INTERVAL_STEPS = [
    {"message_index": 0, "duration_type": "time", "target_type": "open", "intensity": "warmup"},
    {"message_index": 1, "duration_type": "time", "target_type": "speed",
     "custom_target_speed_low": pace_to_speed("3:55"),
     "custom_target_speed_high": pace_to_speed("3:45"), "intensity": "active"},
    {"message_index": 2, "duration_type": "time", "target_type": "open", "intensity": "recovery"},
    {"message_index": 3, "duration_type": "repeat_until_steps_cmplt", "duration_step": 1,
     "target_value": 5, "intensity": "active"},
    {"message_index": 4, "duration_type": "time", "target_type": "open", "intensity": "cooldown"},
]

# Rep paces: four in the 3:45-3:55 target, the last one faded to 4:02.
INTERVAL_REP_PACES = ["3:50", "3:50", "3:49", "3:51", "4:02"]


def interval_session(path: Path, start: dt.datetime = T0, open_target: bool = False,
                     short_rep: bool = False) -> Path:
    """Structured interval session (one FIT lap per workout step)."""
    tr = _Track(start)
    tr.segment(600, pace_to_speed("5:20"), 140, intensity="warmup", step=0)
    for n, pace in enumerate(INTERVAL_REP_PACES):
        tr.segment(180, pace_to_speed(pace), lambda i, n=n: min(172, 155 + i // 10 + n),
                   intensity="active", step=1)
        if n < len(INTERVAL_REP_PACES) - 1:
            tr.segment(120, pace_to_speed("6:00"), recovery_hr, intensity="recovery", step=2)
    if short_rep:
        # An extra active step skipped with the lap button after 4 s.
        tr.segment(4, pace_to_speed("3:50"), 150, intensity="active", step=1)
    tr.segment(600, pace_to_speed("5:30"), 140, intensity="cooldown", step=4)

    steps = [dict(s) for s in INTERVAL_STEPS]
    if open_target:
        steps[1] = {"message_index": 1, "duration_type": "time", "target_type": "open",
                    "intensity": "active"}
    return tr.write(path, workout="5x3' T", steps=steps)


def gpx_route(path: Path, legs: list[tuple[float, float]], spacing_m: float = 50.0,
              start_ele: float = 500.0, version: str = "1.1",
              with_time: bool = False) -> Path:
    """Straight route due north. ``legs`` = [(length_m, grade), ...]."""
    m_per_deg_lat = 6_371_000.0 * 3.141592653589793 / 180
    lat, ele = 45.0, start_ele
    pts = [(lat, ele)]
    for length, grade in legs:
        n = round(length / spacing_m)
        for _ in range(n):
            lat += spacing_m / m_per_deg_lat
            ele += spacing_m * grade
            pts.append((lat, ele))

    ns = {"1.1": "http://www.topografix.com/GPX/1/1",
          "1.0": "http://www.topografix.com/GPX/1/0"}[version]
    lines = [f'<?xml version="1.0" encoding="UTF-8"?>',
             f'<gpx version="{version}" creator="tests" xmlns="{ns}">',
             "<trk><name>test</name><trkseg>"]
    for i, (la, el) in enumerate(pts):
        time = f"<time>2026-06-20T{6 + i // 3600:02d}:{i // 60 % 60:02d}:{i % 60:02d}Z</time>" if with_time else ""
        lines.append(f'<trkpt lat="{la:.7f}" lon="4.8000000"><ele>{el:.2f}</ele>{time}</trkpt>')
    lines += ["</trkseg></trk>", "</gpx>"]
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return Path(path)
