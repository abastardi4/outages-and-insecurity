"""Numerical contract tests for timing, FY2025 splits, 5-year rolling backtest, and stability audits."""

from __future__ import annotations

import pandas as pd
import pytest

from snap_outage.config import DATA_PROC_DIR, SHORT_TEST_START, SHORT_TRAIN_END
from snap_outage.ml_online import run_fy2025_monthly_ml
from snap_outage.optimization import choose_primary_lists, compute_oracle
from snap_outage.prepare import load_reference_counties
from snap_outage.timing import (
    anchor_sensitivity,
    compare_weeks,
    load_weeks,
    state_timing_summary,
    summarize_counties,
)
from snap_outage.validation import (
    capacity_sweep,
    common_calendar_screening_comparison,
    common_date_calendar_controls,
    cross_week_prediction_matrix,
    eligibility_crossover_audit,
    evaluate_picks,
    leave_one_test_month_out,
    normalization_cross_evaluation,
    paired_month_deletion_sensitivity,
    rolling_5yr_decision_diagnostics,
    rolling_multiyear_backtest,
    split_history,
    state_matched_screen_benchmark,
)


@pytest.fixture(scope="module")
def panel_2yr() -> pd.DataFrame:
    return load_weeks(DATA_PROC_DIR / "county_weeks_2023_2025.csv")


@pytest.fixture(scope="module")
def panel_6yr() -> pd.DataFrame:
    return load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")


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


def test_anchor_intersection_invariant(panel_6yr: pd.DataFrame) -> None:
    mid = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025_midnight.csv")
    anc = anchor_sensitivity(panel_6yr, mid)
    assert bool(anc["identical_cycle_set"].all())
    assert float(anc["diff_share_pp"].abs().max()) == pytest.approx(3.5475, abs=1e-3)


def test_fy2025_10m_train_decision_rules_and_oracle_no_july(panel_2yr: pd.DataFrame) -> None:
    ref = load_reference_counties()
    focus_fips = ref.loc[ref["above_state"], "fips"].tolist()
    all_tr, w1_tr, test = split_history(
        panel_2yr, focus_fips, train_end=SHORT_TRAIN_END, test_start=SHORT_TEST_START
    )
    assert len(w1_tr) == 10
    assert len(test) == 12

    picks = choose_primary_lists(all_tr, w1_tr, k=3)
    assert set(picks["All four weeks"]) == {"33003", "44007", "33017"}
    assert set(picks["First week only"]) == {"33003", "33001", "33017"}
    assert set(picks["Omit largest month"]) == {"33003", "33009", "44007"}

    _, scores = evaluate_picks(picks, test, k=3)
    assert scores["All four weeks"] == pytest.approx(61.35517, abs=1e-4)
    assert scores["Omit largest month"] == pytest.approx(58.35953, abs=1e-4)
    assert scores["First week only"] == pytest.approx(41.79334, abs=1e-4)

    omit = leave_one_test_month_out(picks, test, k=3)
    assert omit.loc["2025-07", "All four weeks"] == pytest.approx(49.10354, abs=1e-4)
    assert omit.loc["2025-07", "Omit largest month"] == pytest.approx(44.83222, abs=1e-4)
    assert omit.loc["2025-07", "First week only"] == pytest.approx(57.73275, abs=1e-4)
    assert omit.idxmax(axis=1).loc["2025-07"] == "First week only"

    o_all, o_all_cov = compute_oracle(test, k=3)
    o_nj, o_nj_cov = compute_oracle(test.drop(index="2025-07"), k=3)
    assert set(o_all) == set(o_nj) == {"44007", "33003", "33001"}
    assert o_all_cov == pytest.approx(69.60458, abs=1e-4)
    assert o_nj_cov == pytest.approx(60.64803, abs=1e-4)

    cap = capacity_sweep(all_tr, w1_tr, test, range(1, 6), include_all_rules=False)
    assert cap.loc[1, "Omit largest month"] == pytest.approx(4.19546, abs=1e-4)
    assert cap.loc[5, "All four weeks"] == pytest.approx(80.99113, abs=1e-4)
    assert cap.loc[5, "First week only"] == pytest.approx(48.69338, abs=1e-4)


def test_rolling_5yr_scored_counts_picks_and_win_accounting(panel_6yr: pd.DataFrame) -> None:
    ref = load_reference_counties()
    focus = sorted(ref.loc[ref["above_state"], "fips"].tolist())
    all_ids = sorted(ref["fips"].tolist())
    mcc = ref.set_index("fips")["customers_modeled"]

    r_abs = rolling_multiyear_backtest(panel_6yr, focus, k=3, normalize_per_1k=None)
    r_per1k = rolling_multiyear_backtest(panel_6yr, focus, k=3, normalize_per_1k=mcc)
    r_all29 = rolling_multiyear_backtest(panel_6yr, all_ids, k=3, normalize_per_1k=None)

    assert int(r_abs.summary["n_scored"].iloc[0]) == 59
    assert int(r_abs.summary["n_excluded"].iloc[0]) == 1
    assert r_abs.fold_audit.loc[0, "excluded_test_cycles"] == "2021-02"

    assert int(r_all29.summary["n_scored"].iloc[0]) == 52
    assert int(r_all29.summary["n_excluded"].iloc[0]) == 8

    p_abs = r_abs.annual_picks.pivot(index="eval_year", columns="rule", values="selected_fips_sorted")
    assert (p_abs["First week only"] == p_abs["Hybrid 50/50 shrinkage"]).all()
    assert (
        p_abs.loc[["FY2022", "FY2023", "FY2024"], "First week only"]
        == p_abs.loc[["FY2022", "FY2023", "FY2024"], "All four weeks"]
    ).all()

    for res in (r_abs, r_per1k, r_all29):
        dep = res.summary[res.summary["rule"] != "Ex-post Oracle"]
        assert float(dep["years_split_credit"].sum()) == pytest.approx(5.0, abs=1e-9)

    s_per1k = r_per1k.summary.set_index("rule")
    for rule in ("All four weeks", "Log-dampened W1", "Median monthly W1"):
        assert int(s_per1k.loc[rule, "years_co_best"]) == 5
        assert int(s_per1k.loc[rule, "years_outright_best"]) == 0


def test_paired_deletion_calendar_controls_eligibility_crossover_and_screens(
    panel_6yr: pd.DataFrame,
) -> None:
    ref = load_reference_counties()
    focus = sorted(ref.loc[ref["above_state"], "fips"].tolist())
    all_ids = sorted(ref["fips"].tolist())
    mcc = ref.set_index("fips")["customers_modeled"]
    mid = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025_midnight.csv")
    cd = pd.read_csv(DATA_PROC_DIR / "common_date_windows_2019_2025.csv", dtype={"fips": str})
    cd["fips"] = cd["fips"].str.zfill(5)

    # Paired deletions + 3 explicit no-op cycles
    paired = paired_month_deletion_sensitivity(panel_6yr, focus, k=3)
    assert len(paired["delete_test"]) == 59
    assert int(paired["delete_test"]["reversal"].sum()) == 0
    assert len(paired["delete_train"]) == 48
    assert paired["delete_train"].loc[paired["delete_train"]["reversal"], "cycle_removed"].tolist() == [
        "2020-08",
        "2023-03",
    ]
    assert len(paired["delete_both"]) == 72
    assert paired["delete_both"].loc[paired["delete_both"]["no_op"], "cycle_removed"].tolist() == [
        "2020-01",
        "2020-09",
        "2021-02",
    ]

    # Common-date calendar controls (state SNAP vs Common 1st vs Common 5th)
    cd_sum, _, _ = common_date_calendar_controls(panel_6yr, cd, focus, k=3)
    cd_idx = cd_sum.set_index("calendar")
    assert cd_idx.loc["common_day_1", "coverage_pct"] == pytest.approx(44.4749, abs=1e-2)
    assert cd_idx.loc["state_schedule", "coverage_pct"] == pytest.approx(45.0850, abs=1e-2)
    assert cd_idx.loc["common_day_5", "coverage_pct"] == pytest.approx(50.0610, abs=1e-2)
    assert cd_idx.loc["common_day_5", "april_2024_share_of_diff_pct"] == pytest.approx(97.11, abs=0.1)
    assert cd_idx.loc["common_day_5", "excl_2024_04_pct"] == pytest.approx(44.79, abs=0.05)

    # Cross-week controls & common-target contrast vs All four weeks (+4.85 pp)
    w1_ctrl, mat_4x4 = cross_week_prediction_matrix(panel_6yr, focus, mcc, k=3)
    cw = w1_ctrl.set_index("predictor")["future_w1_pooled_pct"]
    assert cw["Week 1 only"] == pytest.approx(45.08495, abs=1e-3)
    assert cw["All four weeks"] == pytest.approx(40.25222, abs=1e-3)
    assert float(mat_4x4.set_index("predictor").loc["Week 1 only", "contrast_vs_all4_pp"]) == pytest.approx(
        4.85, abs=0.02
    )

    # 2x2 eligibility crossover: changing test mask alone must NEVER alter any annual pick
    ec_sum, ec_picks = eligibility_crossover_audit(panel_6yr, focus, all_ids, k=3)
    for tr_pool in (15, 29):
        p15 = ec_picks[
            (ec_picks["train_availability_pool"] == tr_pool)
            & (ec_picks["test_availability_pool"] == 15)
        ].set_index(["eval_year", "rule"])["selected_fips_sorted"]
        p29 = ec_picks[
            (ec_picks["train_availability_pool"] == tr_pool)
            & (ec_picks["test_availability_pool"] == 29)
        ].set_index(["eval_year", "rule"])["selected_fips_sorted"]
        assert p15.equals(p29)

    ec_idx = ec_sum.set_index(["train_availability_pool", "test_availability_pool"])
    assert ec_idx.loc[(15, 15), "gamma1_robust_pct"] == pytest.approx(33.851, abs=0.01)
    assert ec_idx.loc[(29, 15), "gamma1_robust_pct"] == pytest.approx(51.894, abs=0.01)
    assert ec_idx.loc[(29, 15), "first_week_only_pct"] == pytest.approx(50.31, abs=0.02)

    # 5-yr capacity sweep, lookbacks, midnight, week_n>=2, and 1,711 eval pairs
    roll_cap, roll_diag, paired_two = rolling_5yr_decision_diagnostics(panel_6yr, mid, focus, k=3)
    cap_idx = roll_cap.set_index("k")
    assert cap_idx.loc[5, "pooled_gap_pp"] == pytest.approx(4.02, abs=0.02)
    assert cap_idx.loc[5, "mean_monthly_gap_pp"] == pytest.approx(-1.61, abs=0.02)
    diag_idx = roll_diag.set_index("scenario")
    assert diag_idx.loc["midnight_anchor", "pooled_gap_pp"] == pytest.approx(4.74, abs=0.02)
    assert diag_idx.loc["min_2_slots_per_week", "all4_pooled_pct"] == pytest.approx(25.91, abs=0.02)
    assert len(paired_two) == 1711
    assert int(paired_two["reversal"].sum()) == 0
    assert float(paired_two["diff_w1_minus_all4_pp"].min()) == pytest.approx(0.85, abs=0.01)

    # Normalization cross-eval, common-calendar screening, and 2,059,200 state-matched screens
    nc, _ = normalization_cross_evaluation(panel_6yr, focus, mcc, k=3)
    nc_idx = nc.set_index(["train_unit", "rule"])
    assert nc_idx.loc[("per_1k_mcc_2022", "All four weeks"), "raw_coverage_pct"] == pytest.approx(30.079, abs=1e-2)
    assert nc_idx.loc[("per_1k_mcc_2022", "All four weeks"), "summed_rate_coverage_pct"] == pytest.approx(48.426, abs=1e-2)

    cc = common_calendar_screening_comparison(panel_6yr, focus, all_ids, k=3).set_index(
        ["candidate_pool", "rule"]
    )
    assert cc.loc[("screened_15", "First week only"), "screened15_subgroup_coverage_pct"] == pytest.approx(
        50.2516, abs=1e-2
    )

    sm = state_matched_screen_benchmark(panel_6yr, ref, focus, k=3).set_index(
        ["rule", "benchmark_pool"]
    )
    assert int(sm.loc[("First week only", "all_same_state_counts"), "n_groups"]) == 2_059_200
    assert sm.loc[("First week only", "all_same_state_counts"), "pct_groups_higher"] == pytest.approx(
        46.33, abs=0.02
    )
    assert sm.loc[("All four weeks", "all_same_state_counts"), "pct_groups_higher"] == pytest.approx(
        60.17, abs=0.02
    )


def test_fy2025_monthly_ml_results(panel_2yr: pd.DataFrame) -> None:
    ref = load_reference_counties()
    focus_fips = ref.loc[ref["above_state"], "fips"].tolist()
    _, w1_tr, test = split_history(
        panel_2yr, focus_fips, train_end=SHORT_TRAIN_END, test_start=SHORT_TEST_START
    )
    _, summary = run_fy2025_monthly_ml(panel_2yr, focus_fips, w1_tr.index, test, k=3)
    by_m = summary.set_index("method")["test_pct"]
    assert by_m["Last three first weeks"] == pytest.approx(55.68, abs=0.05)
    assert by_m["Decision tree"] == pytest.approx(53.11, abs=0.05)
    assert by_m["Decision tree (tie-averaged)"] == pytest.approx(38.94, abs=0.05)
