"""Anti-leakage, tie-audit, incomplete-target Hedge, win-accounting, and CLI smoke tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from snap_outage.config import DATA_DIR, DATA_PROC_DIR, REPO_ROOT
from snap_outage.ml_online import rank_with_tie_audit, run_expanding_ml_and_online_learning
from snap_outage.prepare import load_reference_counties
from snap_outage.timing import load_weeks
from snap_outage.validation import annual_win_stats, evaluate_picks, split_history


def test_split_history_rejects_temporal_leakage_and_invalid_picks() -> None:
    weeks = load_weeks(DATA_PROC_DIR / "county_weeks_2023_2025.csv")
    ref = load_reference_counties()
    focus_fips = ref.loc[ref["above_state"], "fips"].tolist()
    with pytest.raises(ValueError, match="Temporal leakage"):
        split_history(weeks, focus_fips, train_end="2024-09", test_start="2024-10")

    _, _, te = split_history(weeks, focus_fips, train_end="2024-08", test_start="2024-10")
    with pytest.raises(ValueError, match="duplicate"):
        evaluate_picks({"bad": [focus_fips[0], focus_fips[0], focus_fips[1]]}, te, k=3)
    with pytest.raises(ValueError, match="ineligible"):
        evaluate_picks({"bad": ["99999", focus_fips[0], focus_fips[1]]}, te, k=3)
    with pytest.raises(ValueError, match="expected 3"):
        evaluate_picks({"bad": [focus_fips[0], focus_fips[1]]}, te, k=3)


def test_tied_third_place_cutoff_and_column_shuffle() -> None:
    # 1 county strictly above cutoff, 3 counties tied at cutoff for 2 remaining slots
    scores = pd.Series(
        {"50001": 10.0, "44001": 10.0, "33001": 10.0, "33003": 20.0, "50009": 5.0}
    )
    secondary = pd.Series(
        {"50001": 500.0, "44001": 100.0, "33001": 300.0, "33003": 50.0, "50009": 999.0}
    )
    actual = pd.Series(
        {"50001": 100.0, "44001": 40.0, "33001": 70.0, "33003": 200.0, "50009": 10.0}
    )
    # Shuffle input order and verify identical results under every declared policy
    shuffled = scores.iloc[[4, 0, 2, 1, 3]]
    r_asc = rank_with_tie_audit(shuffled, k=3, actual=actual, tie_policy="ascending_fips")
    r_desc = rank_with_tie_audit(shuffled, k=3, actual=actual, tie_policy="descending_fips")
    r_hist = rank_with_tie_audit(
        shuffled, k=3, actual=actual, secondary=secondary, tie_policy="prior_w1_mean"
    )

    assert r_asc.split_tie and r_asc.n_tied_at_cutoff == 3 and r_asc.slots_remaining == 2
    assert r_asc.selected_fips == ["33003", "33001", "44001"]
    assert r_desc.selected_fips == ["33003", "50001", "44001"]
    assert r_hist.selected_fips == ["33003", "50001", "33001"]
    # Analytical tie-averaged ch = 200 + 2 * mean(100, 40, 70) = 200 + 2 * 70 = 340
    assert r_asc.tie_averaged_ch == pytest.approx(340.0)
    assert r_hist.tie_averaged_ch == pytest.approx(340.0)


def test_annual_win_stats_toy_ties() -> None:
    df = pd.DataFrame(
        {
            "A": [50.0, 40.0, 30.0],
            "B": [50.0, 35.0, 30.0],
            "C": [20.0, 30.0, 30.0],
        }
    )
    co, out, split, _ = annual_win_stats(df, ["A", "B", "C"])
    assert co.to_dict() == {"A": 3, "B": 2, "C": 1}
    assert out.to_dict() == {"A": 1, "B": 0, "C": 0}
    assert split["A"] == pytest.approx(0.5 + 1.0 + 1.0 / 3.0)
    assert split["B"] == pytest.approx(0.5 + 0.0 + 1.0 / 3.0)
    assert split["C"] == pytest.approx(1.0 / 3.0)
    assert float(split.sum()) == pytest.approx(3.0)


def test_future_outcome_overwrite_invariance_and_incomplete_target_guard() -> None:
    weeks = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")
    ref = load_reference_counties()
    focus = sorted(ref.loc[ref["above_state"], "fips"].tolist())

    # Base run across 2021-01..2021-04 (spans incomplete 2021-02 where Caledonia VT lacks W1)
    base = run_expanding_ml_and_online_learning(
        weeks, focus, eval_start="2021-01", eval_end="2021-04", k=3
    )
    assert len(base.monthly) == 4
    assert bool(base.monthly.loc["2021-02", "outcome_eligible"]) is False
    assert pd.isna(base.monthly.loc["2021-02", "eligible_total"])
    assert bool(base.hedge_weights.loc["2021-02", "updated_after_month"]) is False

    # Incomplete 2021-02 must NOT update Hedge weights going into 2021-03
    expert_cols = [
        "Expanding All-4-Weeks",
        "Expanding W1 Only",
        "Expanding Gamma-1 Robust",
        "Expanding CVaR-50%",
        "Last 3 First Weeks",
        "Expanding Log-W1",
    ]
    assert np.allclose(
        base.hedge_weights.loc["2021-02", expert_cols].to_numpy(dtype=float),
        base.hedge_weights.loc["2021-03", expert_cols].to_numpy(dtype=float),
        atol=0.0,
    )

    # Overwrite 2021-03 and 2021-04 W1 outcomes with 1e12: earlier decisions AND 2021-03 pre-outcome weights must stay identical
    corrupted = weeks.copy()
    mask_future = (corrupted["week"] == 1) & (corrupted["cycle"].isin(["2021-03", "2021-04"]))
    corrupted.loc[mask_future, "week_ch"] = 1e12
    pert = run_expanding_ml_and_online_learning(
        corrupted, focus, eval_start="2021-01", eval_end="2021-04", k=3
    )

    assert np.allclose(
        base.hedge_weights.loc["2021-03", expert_cols].to_numpy(dtype=float),
        pert.hedge_weights.loc["2021-03", expert_cols].to_numpy(dtype=float),
        atol=0.0,
    )
    for cyc in ("2021-01", "2021-02", "2021-03"):
        b_picks = base.decision_ledger[base.decision_ledger["cycle"] == cyc].set_index("method")["selected_fips"]
        p_picks = pert.decision_ledger[pert.decision_ledger["cycle"] == cyc].set_index("method")["selected_fips"]
        assert b_picks.equals(p_picks), f"Future overwrite altered decisions in {cyc}"

    # Verify a recorded numeric 0.0 is preserved as eligible (not treated as missing)
    zero_case = weeks.copy()
    z_mask = (zero_case["week"] == 1) & (zero_case["cycle"] == "2021-03") & (zero_case["fips"] == focus[0])
    zero_case.loc[z_mask, "week_ch"] = 0.0
    z_res = run_expanding_ml_and_online_learning(
        zero_case, focus, eval_start="2021-03", eval_end="2021-03", k=3
    )
    assert bool(z_res.monthly.loc["2021-03", "outcome_eligible"]) is True
    assert bool(z_res.hedge_weights.loc["2021-03", "updated_after_month"]) is True


def test_cli_runs_outside_checkout_with_explicit_dirs(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "snap_outage.cli",
            "run-all",
            "--data-dir",
            str(DATA_DIR),
            "--output-dir",
            str(tmp_path),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "results" / "summary.json").exists()
    assert (tmp_path / "figures" / "month_sensitivity.png").exists()
    assert len(list((tmp_path / "figures").glob("*.png"))) == 4

    # Missing data directory must fail cleanly with FileNotFoundError message
    bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "snap_outage.cli",
            "run-all",
            "--data-dir",
            str(tmp_path / "missing_data"),
            "--output-dir",
            str(tmp_path / "out_bad"),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0
    assert "Study data directories not found" in bad.stderr
