"""Anti-leakage, county & Hedge tie audits, reference-stack ML fixtures, and CLI smoke tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import sklearn

from snap_outage.config import DATA_DIR, DATA_PROC_DIR, REPO_ROOT
from snap_outage.ml_online import (
    HEDGE_DEFAULT_EXPERTS,
    rank_with_tie_audit,
    run_expanding_ml_and_online_learning,
    select_hedge_top_expert,
)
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
    scores = pd.Series(
        {"50001": 10.0, "44001": 10.0, "33001": 10.0, "33003": 20.0, "50009": 5.0}
    )
    secondary = pd.Series(
        {"50001": 500.0, "44001": 100.0, "33001": 300.0, "33003": 50.0, "50009": 999.0}
    )
    actual = pd.Series(
        {"50001": 100.0, "44001": 40.0, "33001": 70.0, "33003": 200.0, "50009": 10.0}
    )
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
    assert r_asc.tie_averaged_ch == pytest.approx(340.0)
    assert r_hist.tie_averaged_ch == pytest.approx(340.0)


def test_hedge_expert_tie_same_set_and_competing_sets() -> None:
    actual = pd.Series({"01001": 100.0, "02001": 50.0, "03001": 10.0})
    weights = np.array([0.4, 0.4, 0.2])
    names = ["E1", "E2", "E3"]

    # Case A: Tied leaders propose the exact same set (not a competing split tie)
    same_picks = {"E1": ["01001", "02001"], "E2": ["02001", "01001"], "E3": ["02001", "03001"]}
    res_same = select_hedge_top_expert(weights, names, same_picks, actual=actual, expert_priority=["E1", "E2", "E3"])
    assert res_same.n_top_experts == 2
    assert res_same.n_distinct_top_lists == 1
    assert res_same.expert_split_tie is False
    assert res_same.chosen_ch == pytest.approx(150.0)
    assert res_same.mean_top_expert_ch == pytest.approx(150.0)

    # Case B: Tied leaders propose competing county sets (split tie depends on priority order)
    diff_picks = {"E1": ["01001", "02001"], "E2": ["02001", "03001"], "E3": ["01001", "03001"]}
    res_p1 = select_hedge_top_expert(weights, names, diff_picks, actual=actual, expert_priority=["E1", "E2", "E3"])
    res_p2 = select_hedge_top_expert(weights, names, diff_picks, actual=actual, expert_priority=["E2", "E1", "E3"])
    assert res_p1.n_top_experts == 2 and res_p1.n_distinct_top_lists == 2 and res_p1.expert_split_tie is True
    assert res_p1.chosen_expert == "E1" and res_p1.chosen_ch == pytest.approx(150.0)
    assert res_p2.chosen_expert == "E2" and res_p2.chosen_ch == pytest.approx(60.0)
    assert res_p1.mean_top_expert_ch == pytest.approx(105.0)
    assert res_p2.mean_top_expert_ch == pytest.approx(105.0)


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

    base = run_expanding_ml_and_online_learning(
        weeks, focus, eval_start="2021-01", eval_end="2021-04", k=3
    )
    assert len(base.monthly) == 4
    assert bool(base.monthly.loc["2021-02", "outcome_eligible"]) is False
    assert pd.isna(base.monthly.loc["2021-02", "eligible_total"])
    assert bool(base.hedge_weights.loc["2021-02", "updated_after_month"]) is False

    # Incomplete 2021-02 must NOT update Hedge weights going into 2021-03
    assert np.allclose(
        base.hedge_weights.loc["2021-02", HEDGE_DEFAULT_EXPERTS].to_numpy(dtype=float),
        base.hedge_weights.loc["2021-03", HEDGE_DEFAULT_EXPERTS].to_numpy(dtype=float),
        atol=0.0,
    )

    corrupted = weeks.copy()
    mask_future = (corrupted["week"] == 1) & (corrupted["cycle"].isin(["2021-03", "2021-04"]))
    corrupted.loc[mask_future, "week_ch"] = 1e12
    pert = run_expanding_ml_and_online_learning(
        corrupted, focus, eval_start="2021-01", eval_end="2021-04", k=3
    )

    assert np.allclose(
        base.hedge_weights.loc["2021-03", HEDGE_DEFAULT_EXPERTS].to_numpy(dtype=float),
        pert.hedge_weights.loc["2021-03", HEDGE_DEFAULT_EXPERTS].to_numpy(dtype=float),
        atol=0.0,
    )
    for cyc in ("2021-01", "2021-02", "2021-03"):
        b_picks = base.decision_ledger[base.decision_ledger["cycle"] == cyc].set_index("method")["selected_fips"]
        p_picks = pert.decision_ledger[pert.decision_ledger["cycle"] == cyc].set_index("method")["selected_fips"]
        assert b_picks.equals(p_picks), f"Future overwrite altered decisions in {cyc}"

    # Recorded numeric 0.0 survives as eligible
    zero_case = weeks.copy()
    z_mask = (zero_case["week"] == 1) & (zero_case["cycle"] == "2021-03") & (zero_case["fips"] == focus[0])
    zero_case.loc[z_mask, "week_ch"] = 0.0
    z_res = run_expanding_ml_and_online_learning(
        zero_case, focus, eval_start="2021-03", eval_end="2021-03", k=3
    )
    assert bool(z_res.monthly.loc["2021-03", "outcome_eligible"]) is True
    assert bool(z_res.hedge_weights.loc["2021-03", "updated_after_month"]) is True


def test_full_expanding_ml_hedge_ties_and_reference_stack_contract(tmp_path: Path) -> None:
    """Compatibility test (all stacks) + exact reference-stack ML fixture check (sklearn 1.8.0)."""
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
    assert len(list((tmp_path / "figures").glob("*.png"))) == 4

    # Compatibility checks across ALL supported Python/sklearn versions:
    hw = pd.read_csv(tmp_path / "results" / "hedge_online_weights.csv").set_index("cycle")
    hw_sc = hw[hw["outcome_eligible"]]
    assert len(hw_sc) == 59
    assert int((hw_sc["n_top_experts"] == 1).sum()) == 16
    assert int((hw_sc["n_top_experts"] > 1).sum()) == 43
    assert int(hw_sc["expert_split_tie"].sum()) == 3
    assert hw_sc.index[hw_sc["expert_split_tie"]].tolist() == ["2020-10", "2020-12", "2024-05"]

    ho = pd.read_csv(tmp_path / "results" / "hedge_tie_orders.csv")
    assert len(ho) == 720
    assert float(ho["pooled_coverage_pct"].min()) == pytest.approx(41.3137, abs=1e-3)
    assert float(ho["pooled_coverage_pct"].max()) == pytest.approx(45.0609, abs=1e-3)

    ml_sum = pd.read_csv(tmp_path / "results" / "expanding_ml_online_summary.csv").set_index("method")
    assert float(ml_sum.loc["Prior W1 Mean Only", "pooled_coverage_pct"]) == pytest.approx(45.6424, abs=1e-3)
    assert float(ml_sum.loc["Online: Hedge Top-Expert", "pooled_coverage_pct"]) == pytest.approx(44.9712, abs=1e-3)
    assert float(ml_sum.loc["Online: Hedge Top-Expert (tie-avg)", "pooled_coverage_pct"]) == pytest.approx(
        43.7993, abs=1e-3
    )

    ledger = pd.read_csv(tmp_path / "results" / "expanding_ml_online_ledger.csv")
    # Every decision selects 3 distinct valid counties
    assert ledger["selected_fips"].apply(lambda s: len(set(s.split("|"))) == 3).all()

    # Exact reference-environment ML fixture check (frozen values for scikit-learn 1.8.0;
    # compares regenerated tmp_path outputs against immutable fixture under tests/fixtures/)
    if sklearn.__version__ == "1.8.0":
        fixture_path = REPO_ROOT / "tests" / "fixtures" / "reference_ml_selections_py314_sklearn180.csv"
        expected = pd.read_csv(fixture_path).sort_values(["cycle", "method"]).reset_index(drop=True)
        regen_scored = ledger[ledger["outcome_eligible"]].copy()
        regen_scored["selected_fips_sorted"] = regen_scored["selected_fips"].apply(
            lambda s: "|".join(sorted(str(s).split("|")))
        )
        regen_cmp = (
            regen_scored[["cycle", "method", "selected_fips_sorted", "selected_ch", "eligible_total"]]
            .sort_values(["cycle", "method"])
            .reset_index(drop=True)
        )
        assert len(regen_cmp) == len(expected) == 59 * 17
        assert (regen_cmp["cycle"] == expected["cycle"]).all()
        assert (regen_cmp["method"] == expected["method"]).all()
        assert (regen_cmp["selected_fips_sorted"] == expected["selected_fips_sorted"]).all()
        assert np.allclose(
            regen_cmp["selected_ch"].to_numpy(dtype=float),
            expected["selected_ch"].to_numpy(dtype=float),
            rtol=1e-10,
            atol=1e-6,
        )
        assert np.allclose(
            regen_cmp["eligible_total"].to_numpy(dtype=float),
            expected["eligible_total"].to_numpy(dtype=float),
            rtol=1e-10,
            atol=1e-6,
        )

        apr_row = ledger[
            (ledger["cycle"] == "2024-04")
            & (ledger["method"] == "ML: Decision Tree (log1p, +prior mean)")
        ]
        assert len(apr_row) == 1
        assert set(apr_row.iloc[0]["selected_fips"].split("|")) == {"33003", "44007", "50025"}
        assert float(
            ml_sum.loc["ML: Decision Tree (log1p, +prior mean)", "pooled_coverage_pct"]
        ) == pytest.approx(43.4662139251, abs=1e-6)
        ab = pd.read_csv(tmp_path / "results" / "ml_tree_ablation.csv").set_index("target_scale")
        assert int(ab.loc["log1p", "months_identical_to_prior_mean"]) == 44
        assert int(ab.loc["raw", "months_identical_to_prior_mean"]) == 45

    # Missing data directory must fail cleanly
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
