"""Data integrity and clock-invariant tests for all processed county-week panels."""

from __future__ import annotations

import pandas as pd
import pytest

from snap_outage.config import DATA_PROC_DIR
from snap_outage.timing import load_weeks


@pytest.mark.parametrize(
    "filename,expected_cycles",
    [
        ("county_weeks_2023_2025.csv", 24),
        ("county_weeks_2023_2025_midnight.csv", 24),
        ("county_weeks_2019_2025.csv", 72),
        ("county_weeks_2019_2025_midnight.csv", 72),
    ],
)
def test_panel_invariants(filename: str, expected_cycles: int) -> None:
    df = load_weeks(DATA_PROC_DIR / filename)
    assert df["fips"].nunique() == 29
    assert df["cycle"].nunique() == expected_cycles
    assert len(df) == 29 * expected_cycles * 4
    assert not df.duplicated(["fips", "cycle", "week"]).any()
    assert df["week_n"].between(0, 672).all()
    assert df["first72_n"].between(0, 288).all()
    assert df["day1_n"].between(0, 96).all()
    assert (df["week_n"] >= df["first72_n"]).all()
    # Unreported weeks must remain NaN (never imputed as zero)
    assert df.loc[df["week_n"] == 0, "week_ch"].isna().all()
    assert (df["week_ch"].dropna() >= 0).all()
    # Exact 168 elapsed UTC hours between consecutive weeks within every county-cycle
    starts = pd.to_datetime(df["start_utc"], utc=True)
    for (_, _), grp in df.assign(ts=starts).groupby(["fips", "cycle"]):
        diffs = grp.sort_values("week")["ts"].diff().dropna()
        assert (diffs == pd.Timedelta(hours=168)).all()
