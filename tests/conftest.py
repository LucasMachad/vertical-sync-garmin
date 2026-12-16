"""Shared fixtures: a fixed athlete profile and synthetic activity files."""

import tomllib

import pytest

from vertical_sync import config, fit_parser, session

import synth

EXAMPLE = tomllib.loads((config.CONFIG_DIR / "athlete.example.toml").read_text(encoding="utf-8"))


@pytest.fixture(scope="session", autouse=True)
def example_athlete():
    """Pin the HR zones and HR max to the committed example profile, so the
    results don't depend on a local (gitignored) config/athlete.toml."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fit_parser, "HR_ZONES", EXAMPLE["hr_zones"])
        mp.setattr(session, "HR_MAX", EXAMPLE["profile"]["hr_max"])
        yield


@pytest.fixture
def interval_fit(tmp_path):
    return synth.interval_session(tmp_path / "20260302_5x3_T_1.fit")
