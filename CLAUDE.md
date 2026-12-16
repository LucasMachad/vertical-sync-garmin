# Vertical Sync

Trail running training tool, three layers:

| Layer | Role | Where | LLM? |
|-------|------|-------|------|
| **Sense** | Deterministic FIT analysis, JSON output | CLI `vs` + `config/athlete.toml` | no |
| **Reason** | Interpretation, plans, debriefs, decisions | LLM via `.claude/skills/` | yes |
| **Remember** | Versioned markdown training memory | `coach/` | — |

The CLI **computes** (metrics, plan comparison, `analysis.py` flags). The LLM
**interprets and decides**. The CLI never calls an LLM; `analysis.py`
observations are *inputs* for the LLM, not final verdicts.

This repo is a **public template**: all personal data (the athlete profile, the
plan, the journal) is gitignored and rebuilt from `templates/`. The concrete race
goal lives in `config/athlete.toml` (`[race]`), not in this file.

## CLI (`vs`)

Entry point: `vs` (installed via `uv sync`, defined in `pyproject.toml` as `vertical_sync.cli:cli`).

All analysis commands support `--json` for structured AI-readable output.

| Command | Purpose |
|---------|---------|
| `vs list [--json]` | List available FIT files |
| `vs analyze <date...> [--merge] [--json]` | Analyze an activity (date YYYYMMDD or file path). `--merge` stitches multiple files into one activity (a run split across recordings) |
| `vs profile <date> [--json]` | Pace + HR profile by gradient bucket for one activity |
| `vs course <file.gpx> [--json]` | Terrain profile of a race route from a GPX track: distance, D+/D−, per-km profile, major climb/descent segments, gradient distribution (planned timestamps ignored — geometry only, for pacing) |
| `vs week --start X --end Y [--json]` | Weekly analysis with summary + plan comparison |
| `vs assess [--start X --end Y] [--json]` | Strengths/weaknesses assessment |
| `vs load [--start X --end Y] [--json]` | Training load (PMC): per-activity TSS (rTSS = moving h × IF² × 100, IF = NGP / config threshold pace; HR-based TSS for non-running or no-GPS activities), daily CTL (42 d) / ATL (7 d) / TSB (form going into the day), weekly roll-up + CTL ramp. Seeded 126 days before `--start` (default: last 6 weeks). `assess_load` flags TSB < −30, ramp > 8 pts/week, taper window before the `[race]` date |
| `vs efficiency [--start X --end Y] [--json]` | Efficiency factor (GAP/HR) trend over easy footing runs (quality sessions excluded by measured Z4-Z5 intensity) |
| `vs cycle --start X [--end Y] [--json]` | Training-cycle tracking per ISO week (running only): volume, time in Z1-2 / Z3 / Z4-5, quality rep time bucketed by VDOT pace (M/T/I/R), longest run, easy-footing EF. Plus one row per quality session (rep pace, HR, rep EF, target compliance, HR recovery) — compare like-for-like only (short reps read a high rep EF from HR lag). `assess_cycle` flags grey-zone weeks, 80/20 share, weeks without a ≥ 1h30 run, EF trend |
| `vs session <date> [--json]` | Quality-session execution for a Garmin structured workout (1 lap = 1 step; active laps = reps, sets by workout step). Per rep: pace, GAP (lap barometric net grade, used on hilly reps), HR, end-of-rep HR, compliance with the step's pace/HR target or nearest VDOT pace when open. Per set: pace CV, fade, end-HR drift. HR drop over 60 s on recoveries ≥ 90 s. Plus `assess_session` observations |
| `vs vdot [--distance D --time T] [--json]` | VDOT (Daniels–Gilbert): race-time predictions (1500m → marathon) + E/M/T/I/R training paces. From a race/time trial, else `[speed] vdot` in `config/athlete.toml`, else estimated from `threshold_pace_s_per_km`; T pace cross-checked against the config threshold |
| `vs plan [--week N] [--json]` | Training plan targets (read from `coach/plan/*.md`) |
| `vs recovery [--start X --end Y] [--json]` | Resting HR (daily) + overnight HRV history from Garmin (default: last 14 days) |
| `vs weight [--start X --end Y] [--weekly] [--json]` | Weight + body composition (body fat %, muscle %, lean mass) from a Renpho smart scale (default: last 90 days; `--weekly` = mean per ISO week to smooth daily noise) |
| `vs download --start X --end Y` | Download FIT files from Garmin Connect |
| `vs login` | Test Garmin Connect connection |
| `vs pdf [--week N]` | Generate training plan PDF (full block, or a one-page sheet for week N) |

## Architecture

```
src/vertical_sync/
├── config.py       # Loads athlete.toml + coach/plan frontmatter, paths, constants
├── fit_parser.py   # FIT parsing, metric extraction, weekly summary
├── gpx_parser.py   # GPX route parsing → race-course terrain profile (for pacing)
├── vdot.py         # Daniels VDOT: race predictions + training pace zones
├── session.py      # Quality-session analysis: reps, targets, execution KPIs
├── cycle.py        # Training-cycle tracking: weekly intensity, quality volume, progression
├── load.py         # Training load: daily TSS → CTL / ATL / TSB (PMC)
├── analysis.py     # Strengths/weaknesses assessment (activity + week level)
└── cli.py          # Click CLI commands + output formatting
```

- **config.py**: loads the physiological profile + HR zones + race target from
  `config/athlete.toml` (falls back to `athlete.example.toml` on a fresh clone),
  and the weekly plan targets from `coach/plan/*.md` TOML frontmatter. No
  hardcoded personal data.
- **fit_parser.py**: `parse_fit()`, `analyze_activity()`, `compute_week_summary()`, `find_fit_files()`.
  Per activity: GAP, EF, HR-only cardiac drift, **aerobic decoupling Pa:HR**
  (NGP/HR first vs second half, first 10 min excluded, ≥ 30 min left), NGP, IF and TSS.
- **analysis.py**: `assess_activity()`, `assess_week()`, `assess_session()`, `assess_cycle()` and `assess_load()` return typed observations (strength/weakness/info)
- **cli.py**: Click commands, human + JSON output modes

## Coach memory & skills

`coach/` is the **Remember** layer (gitignored personal data; schema documented
in `docs/coach-memory.md`, public templates in `templates/`):

```
coach/
├── athlete.md          # persistent profile: strengths, weaknesses, injuries, gear, reference perfs
├── plan/YYYY-MM-DD.md  # one week each: TOML frontmatter targets (CLI reads these) + prose
├── journal/YYYY-race.md # dated log, newest on top, one file per block
└── races/<race>.md     # race-day cheatsheet + post-race debrief
```

Two skills orchestrate the loop (`.claude/skills/`):

- **`/debrief`** — run the CLI for numbers, interpret, write a dated journal
  entry, promote durable facts to `athlete.md` / `config/athlete.toml`.
- **`/plan-block`** — build or adjust the weekly plan files toward the race goal,
  reading the profile + journal.

Boundaries: deterministic numbers (HR zones, threshold pace, race target) →
`config/athlete.toml`. Plan targets → week-file frontmatter (single source of
truth). Interpretation and prose → the LLM and the markdown bodies.

## Adding Features

1. New **metric**: add extraction in `fit_parser.py:analyze_activity()`, it flows to JSON automatically
2. New **assessment criterion**: add `obs.append(...)` in `analysis.py`
3. New **CLI command**: add `@cli.command()` in `cli.py`

## Data Source

Training data comes from **Garmin Connect**. It uses reverse-engineered
endpoints — there is no official consumer API.

Key libraries:
- **garminconnect** (Python) - Garmin Connect mobile API wrapper (tokens cached in `~/.garminconnect`)
- **renpho-api** (Python) - unofficial Renpho smart-scale cloud API wrapper (weight + body composition; creds in `.env`, powers `vs weight`)
- **fitdecode** - .FIT file parsing
- **click** - CLI framework

## Tests

`uv run pytest` — synthetic activities only (no FIT file is committed).

## Stack

- Python 3.12+, uv
- FIT file analysis (fitdecode + pandas)
- Garmin unofficial API (garminconnect)
- CLI: click
