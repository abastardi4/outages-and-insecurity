"""Numerical contract tests for the two-year timing, FY2025 OR, and monthly ML results."""

from __future__ import annotations

import pandas as pd
import pytest

from snap_outage.config import (
    BASELINE_TEST_START,
    BASELINE_TRAIN_END,
    DATA_PROC_DIR,
)
from snap_outage.ml_online import run_fy2025_monthly_ml
from snap_outage.optimization import choose_primary_lists
from snap_outage.prepare import load_reference_counties
from snap_outage.timing import (
    compare_weeks,
    load_weeks,
    state_timing_summary,
    summarize_counties,
)
from snap_outage.validation import (
    capacity_sweep,
    evaluate_picks,
    leave_one_test_month_out,
    split_history,
)


@pytest.fixture(scope="module")
def panel_2yr() -> pd.DataFrame:
    return load_weeks(DATA_PROC_DIR / "county_weeks_2023_2025.csv")


def test_panel_headline_counts(panel_2yr: pd.DataFrame) -> None:
    assert len(panel_2yr) == 2784
    assert panel_2yr["fips"].nunique() == 29
    assert panel_2yr["cycle"].nunique() == 24
    assert int(panel_2yr["week_n"].sum()) == 418_373
    assert int(panel_2yr["blank_rows"].sum()) == 6_267
    cycles = compare_weeks(panel_2yr)
    assert len(cycles) == 685


def test_state_and_county_timing_results(panel_2yr: pd.DataFrame) -> None:
    ref = load_reference_counties()
    cycles = compare_weeks(panel_2yr)
    state = state_timing_summary(cycles, drop_cycle="2024-04")

    assert state.loc["NH", "all_cycles_pct"] == pytest.approx(39.9, abs=0.06)
    assert state.loc["NH", "without_2024-04_pct"] == pytest.approx(20.1, abs=0.06)
    assert state.loc["RI", "all_cycles_pct"] == pytest.approx(26.2, abs=0.06)
    assert state.loc["RI", "without_2024-04_pct"] == pytest.approx(26.3, abs=0.06)
    assert state.loc["VT", "all_cycles_pct"] == pytest.approx(23.2, abs=0.06)
    assert state.loc["VT", "without_2024-04_pct"] == pytest.approx(11.6, abs=0.06)

    counties = summarize_counties(cycles, reference=ref)
    focus = counties[counties["above_state"]]
    assert len(focus) == 15
    assert int((focus["share_pct"] > 25.0).sum()) == 7
    assert int((focus["lowest_pct"] > 25.0).sum()) == 2
    assert set(focus[focus["lowest_pct"] > 25.0]["county"]) == {"Carroll", "Belknap"}

    assert focus.loc["33003", "share_pct"] == pytest.approx(69.02081, abs=1e-4)
    assert focus.loc["33003", "lowest_pct"] == pytest.approx(35.38343, abs=1e-4)
    assert int(focus.loc["33003", "w1_largest"]) == 4
    assert focus.loc["33001", "share_pct"] == pytest.approx(51.75362, abs=1e-4)
    assert focus.loc["33001", "lowest_pct"] == pytest.approx(28.21541, abs=1e-4)
    assert int(focus.loc["33001", "w1_largest"]) == 8


def test_fy2025_decision_rules_and_july_reversal(panel_2yr: pd.DataFrame) -> None:
    ref = load_reference_counties()
    focus_fips = ref.loc[ref["above_state"], "fips"].tolist()
    all_tr, w1_tr, test = split_history(
        panel_2yr, focus_fips, train_end=BASELINE_TRAIN_END, test_start=BASELINE_TEST_START
    )
    assert len(w1_tr) == 10
    assert len(test) == 12

    picks = choose_primary_lists(all_tr, w1_tr, k=3)
    assert set(picks["All four weeks"]) == {"33003", "44007", "33017"}
    assert set(picks["First week only"]) == {"33003", "33001", "33017"}
    assert set(picks["Omit largest month"]) == {"33003", "33009", "44007"}

    _, scores = evaluate_picks(picks, test)
    assert scores["All four weeks"] == pytest.approx(61.35517, abs=1e-4)
    assert scores["Omit largest month"] == pytest.approx(58.35953, abs=1e-4)
    assert scores["First week only"] == pytest.approx(41.79334, abs=1e-4)

    omit = leave_one_test_month_out(picks, test)
    assert omit.loc["2025-07", "All four weeks"] == pytest.approx(49.10354, abs=1e-4)
    assert omit.loc["2025-07", "Omit largest month"] == pytest.approx(44.83222, abs=1e-4)
    assert omit.loc["2025-07", "First week only"] == pytest.approx(57.73275, abs=1e-4)
    assert omit.idxmax(axis=1).loc["2025-07"] == "First week only"

    cap = capacity_sweep(all_tr, w1_tr, test, range(1, 6), include_all_rules=False)
    assert cap.loc[1, "Omit largest month"] == pytest.approx(4.19546, abs=1e-4)
    assert cap.loc[5, "All four weeks"] == pytest.approx(80.99113, abs=1e-4)
    assert cap.loc[5, "First week only"] == pytest.approx(48.69338, abs=1e-4)


def test_fy2025_monthly_ml_results(panel_2yr: pd.DataFrame) -> None:
    ref = load_reference_counties()
    focus_fips = ref.loc[ref["above_state"], "fips"].tolist()
    _, w1_tr, test = split_history(
        panel_2yr, focus_fips, train_end=BASELINE_TRAIN_END, test_start=BASELINE_TEST_START
    )
    _, summary = run_fy2025_monthly_ml(panel_2yr, focus_fips, w1_tr.index, test, k=3)
    by_m = summary.set_index("method")["test_pct"]
    assert by_m["Last three first weeks"] == pytest.approx(55.7, abs=0.1)
    assert by_m["Decision tree"] == pytest.approx(53.1, abs=0.1)
