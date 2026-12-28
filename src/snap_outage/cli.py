"""End-to-end CLI runner for the SNAP issuance and power outage preparedness study."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn

from snap_outage.config import (
    DATA_DIR,
    DEFAULT_ANCHOR_HOUR,
    EXTENDED_START_CYCLE,
    EXTENDED_END_CYCLE,
    SHORT_START_CYCLE,
    SHORT_END_CYCLE,
    REPO_ROOT,
    SHORT_TEST_START,
    SHORT_TRAIN_END,
    STUDY_TZ,
)
from snap_outage.figures import (
    plot_county_timing,
    plot_decision_comparison,
    plot_ml_and_cross_week,
    plot_month_sensitivity,
)
from snap_outage.ml_online import (
    HEDGE_DEFAULT_EXPERTS,
    run_expanding_ml_and_online_learning,
    run_fy2025_monthly_ml,
)
from snap_outage.optimization import (
    choose_primary_lists,
    compute_oracle,
    solver_metadata,
)
from snap_outage.prepare import load_reference_counties, rebuild_reference_tables
from snap_outage.timing import (
    anchor_sensitivity,
    audit_peaks_above_mcc,
    compare_weeks,
    load_weeks,
    nonparametric_timing_tests,
    state_timing_summary,
    summarize_counties,
    window_sensitivity,
)
from snap_outage.validation import (
    build_cycle_eligibility_table,
    capacity_sweep,
    common_calendar_screening_comparison,
    common_date_calendar_controls,
    cross_week_prediction_matrix,
    eligibility_crossover_audit,
    eligibility_crossover_event_sensitivity,
    evaluate_picks,
    leave_one_test_month_out,
    list_stability_audit,
    normalization_cross_evaluation,
    paired_month_deletion_sensitivity,
    rolling_5yr_decision_diagnostics,
    rolling_multiyear_backtest,
    shared_mask_calendar_comparison,
    split_history_with_audit,
    state_matched_screen_benchmark,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def _source_digest() -> str:
    """Deterministic SHA-256 over all installed snap_outage Python modules (works inside wheels)."""
    pkg_dir = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for py_file in sorted(pkg_dir.glob("*.py")):
        h.update(py_file.name.encode("utf-8"))
        h.update(b"\0")
        h.update(py_file.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _git_provenance() -> dict[str, object]:
    """Return Git HEAD commit and clean/dirty state if inside a checkout, else None."""
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if rev.returncode != 0:
            return {"git_commit": None, "git_dirty": None}
        st = subprocess.run(
            ["git", "status", "--porcelain", "--", "src/", "data/", "pyproject.toml"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        dirty = bool(st.stdout.strip()) if st.returncode == 0 else None
        return {"git_commit": rev.stdout.strip(), "git_dirty": dirty}
    except OSError:
        return {"git_commit": None, "git_dirty": None}


def validate_reference_panel_agreement(
    ref: pd.DataFrame, weeks_2yr: pd.DataFrame, weeks_6yr: pd.DataFrame
) -> None:
    """Verify exact agreement of county FIPS, food-insecurity rates, and issuance days across inputs."""
    if ref["fips"].isna().any() or not ref["fips"].is_unique:
        raise ValueError("Missing or duplicate FIPS in county reference")
    if ref[["food_pct", "state_food_pct"]].isna().any().any():
        raise ValueError("Missing food_pct or state_food_pct in county reference")

    keys = ["fips", "cycle", "week"]
    reference = ref.set_index("fips")
    for label, panel, start, end in [
        ("2yr", weeks_2yr, SHORT_START_CYCLE, SHORT_END_CYCLE),
        ("6yr", weeks_6yr, EXTENDED_START_CYCLE, EXTENDED_END_CYCLE),
    ]:
        expected = pd.MultiIndex.from_product(
            [reference.index, pd.period_range(start, end, freq="M").astype(str), (1, 2, 3, 4)],
            names=keys,
        )
        observed = pd.MultiIndex.from_frame(panel[keys])
        if not observed.is_unique or len(observed) != len(expected) or not observed.isin(expected).all():
            raise ValueError(f"Missing, duplicate or unexpected county-week key in {label} panel")

        # A missing reading has a row with a null measurement. A missing key is a data error.
        for col in ("state", "county", "food_pct", "state_food_pct", "issue_day"):
            expected_values = panel["fips"].map(reference[col])
            mismatch = panel[col].isna() | expected_values.isna() | panel[col].ne(expected_values)
            if mismatch.any():
                row = panel.loc[mismatch, keys].iloc[0].to_dict()
                raise ValueError(f"{col} mismatch in {label} panel at {row}")

    above = ref["food_pct"].gt(ref["state_food_pct"])
    if ref["above_state"].isna().any() or not ref["above_state"].eq(above).all():
        raise ValueError("above_state mismatch with the strict above-state rate rule")

    short = weeks_2yr.set_index(keys).sort_index()
    long = weeks_6yr.set_index(keys).reindex(short.index)
    try:
        pd.testing.assert_frame_equal(short, long, check_exact=True, check_like=True, check_dtype=False)
    except AssertionError as err:
        raise ValueError("Overlapping 2yr and 6yr panel values differ") from err


def _sanitize_for_json(obj: object) -> object:
    """Recursively convert NaN/Inf/numpy scalars into strict JSON-safe Python primitives."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if pd.isna(obj):
        return None
    return obj


def records_for_json(frame: pd.DataFrame) -> list[dict[str, object]]:
    """Convert a DataFrame to strict JSON-safe records (missing numeric entries -> None)."""
    clean = frame.astype(object).where(frame.notna(), None)
    return [_sanitize_for_json(rec) for rec in clean.to_dict(orient="records")]


def run_all(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
) -> dict:
    """Execute all study phases in Gurobi and write CSV tables, figures, and strict JSON."""
    data_root = Path(data_dir).resolve() if data_dir is not None else DATA_DIR
    out_root = Path(output_dir).resolve() if output_dir is not None else REPO_ROOT
    ref_dir = data_root / "reference"
    proc_dir = data_root / "processed"
    results_dir = out_root / "results"
    figures_dir = out_root / "figures"

    if not ref_dir.exists() or not proc_dir.exists():
        raise FileNotFoundError(
            f"Study data directories not found under {data_root}. "
            "Pass --data-dir pointing to the repository's data/ directory."
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    smeta = solver_metadata()
    print(f"Solver: {smeta['solver']} {smeta['version']}")

    ref = load_reference_counties(data_dir=data_root)
    mcc_series = ref.set_index("fips")["customers_modeled"]
    labels = (ref.set_index("fips")["county"] + ", " + ref.set_index("fips")["state"]).to_dict()
    # Derive cohort strictly from the authoritative reference table
    all_fips = sorted(ref["fips"].astype(str).tolist())

    path_2yr = proc_dir / "county_weeks_2023_2025.csv"
    path_2yr_mid = proc_dir / "county_weeks_2023_2025_midnight.csv"
    path_6yr = proc_dir / "county_weeks_2019_2025.csv"
    path_6yr_mid = proc_dir / "county_weeks_2019_2025_midnight.csv"
    path_common_dates = proc_dir / "common_date_windows_2019_2025.csv"

    weeks_2yr = load_weeks(path_2yr)
    weeks_6yr = load_weeks(path_6yr)
    weeks_6yr_mid = load_weeks(path_6yr_mid)
    common_dates_df = pd.read_csv(path_common_dates, dtype={"fips": str})
    common_dates_df["fips"] = common_dates_df["fips"].str.zfill(5)

    validate_reference_panel_agreement(ref, weeks_2yr, weeks_6yr)
    focus_fips = sorted(ref.loc[ref["above_state"], "fips"].astype(str).tolist())

    # Phase 2: Timing exposure, sensitivity checks, and MCC peak audit
    cycles_2yr = compare_weeks(weeks_2yr)
    state_2yr = state_timing_summary(cycles_2yr, drop_cycle="2024-04")
    counties_2yr = summarize_counties(cycles_2yr, reference=ref)
    focus_2yr = counties_2yr[counties_2yr["above_state"]].copy()
    win72_2yr = window_sensitivity(weeks_2yr)
    tests_2yr = nonparametric_timing_tests(counties_2yr)

    cycles_6yr = compare_weeks(weeks_6yr)
    state_6yr = state_timing_summary(cycles_6yr, drop_cycle="2024-04")
    counties_6yr = summarize_counties(cycles_6yr, reference=ref)
    focus_6yr = counties_6yr[counties_6yr["above_state"]].copy()
    anchor_6yr = anchor_sensitivity(weeks_6yr, weeks_6yr_mid)
    tests_6yr = nonparametric_timing_tests(counties_6yr)
    peaks_above_mcc = audit_peaks_above_mcc(weeks_6yr, ref)

    state_2yr.to_csv(results_dir / "state_timing_2yr.csv")
    state_6yr.to_csv(results_dir / "state_timing_6yr.csv")
    counties_2yr.to_csv(results_dir / "county_results_2yr.csv")
    counties_6yr.to_csv(results_dir / "county_results_6yr.csv")
    win72_2yr.to_csv(results_dir / "window_72h_2yr.csv")
    anchor_6yr.to_csv(results_dir / "anchor_sensitivity_6yr.csv")
    peaks_above_mcc.to_csv(results_dir / "peak_above_mcc_audit.csv", index=False)

    # Phase 3A: FY2025 (10-month training history) fixed-list evaluation and sensitivity
    sp_short = split_history_with_audit(
        weeks_2yr, focus_fips, train_end=SHORT_TRAIN_END, test_start=SHORT_TEST_START
    )
    all_tr_2, w1_tr_2, test_2 = sp_short.all_weeks_train, sp_short.first_train, sp_short.test
    picks_base = choose_primary_lists(all_tr_2, w1_tr_2, k=3)
    hours_base, scores_base = evaluate_picks(picks_base, test_2, k=3)
    oracle_2_sel, oracle_2_cov = compute_oracle(test_2, k=3)
    test_2_no_jul = test_2.drop(index="2025-07")
    oracle_2_nj_sel, oracle_2_nj_cov = compute_oracle(test_2_no_jul, k=3)

    omit_base = leave_one_test_month_out(picks_base, test_2, k=3)
    shortlists_base = pd.DataFrame(
        [
            {
                "rule": r,
                "selected_fips": "|".join(ids),
                "counties": " / ".join(labels[c] for c in ids),
                "train_cycles": sp_short.n_train_used,
                "test_cycles": sp_short.n_test_scored,
                "test_ch": float(hours_base[r].sum()),
                "test_pct": float(scores_base[r]),
                "excl_2025_07_pct": float(omit_base.loc["2025-07", r]),
            }
            for r, ids in picks_base.items()
        ]
        + [
            {
                "rule": "Ex-post Oracle",
                "selected_fips": "|".join(oracle_2_sel),
                "counties": " / ".join(labels[c] for c in oracle_2_sel),
                "train_cycles": sp_short.n_train_used,
                "test_cycles": sp_short.n_test_scored,
                "test_ch": float(test_2[oracle_2_sel].to_numpy().sum()),
                "test_pct": float(oracle_2_cov),
                "excl_2025_07_pct": float(oracle_2_nj_cov),
            }
        ]
    )
    test_months_base = hours_base.copy()
    test_months_base["Ex-post Oracle"] = test_2[oracle_2_sel].sum(axis=1)
    test_months_base["eligible_total"] = test_2.sum(axis=1)
    cap_base = capacity_sweep(all_tr_2, w1_tr_2, test_2, range(1, 6), include_all_rules=False)

    sp_short_29 = split_history_with_audit(
        weeks_2yr, all_fips, train_end=SHORT_TRAIN_END, test_start=SHORT_TEST_START
    )
    picks_29 = choose_primary_lists(sp_short_29.all_weeks_train, sp_short_29.first_train, k=3)
    _, scores_29 = evaluate_picks(picks_29, sp_short_29.test, k=3)
    unscreened_2yr = pd.DataFrame(
        {
            "rule": list(picks_29.keys()),
            "selected_fips": ["|".join(ids) for ids in picks_29.values()],
            "counties": [" / ".join(labels[c] for c in ids) for ids in picks_29.values()],
            "train_cycles": sp_short_29.n_train_used,
            "test_cycles": sp_short_29.n_test_scored,
            "excluded_test_cycles": ",".join(sp_short_29.excluded_test_cycles),
            "test_pct": [float(scores_29[r]) for r in picks_29],
        }
    )

    shortlists_base.to_csv(results_dir / "fy2025_shortlists.csv", index=False)
    test_months_base.to_csv(results_dir / "fy2025_test_months.csv")
    omit_base.to_csv(results_dir / "fy2025_omit_each_month.csv")
    cap_base.to_csv(results_dir / "fy2025_capacity_test.csv")
    unscreened_2yr.to_csv(results_dir / "fy2025_unscreened_29.csv", index=False)

    # Phase 3B: Five-year rolling backtest (FY2021-FY2025) across 3 cohorts/objectives
    roll_abs = rolling_multiyear_backtest(
        weeks_6yr,
        focus_fips,
        k=3,
        normalize_per_1k=None,
        cohort_label="screened_15_raw",
        county_labels=labels,
    )
    roll_rate = rolling_multiyear_backtest(
        weeks_6yr,
        focus_fips,
        k=3,
        normalize_per_1k=mcc_series,
        cohort_label="screened_15_per1k",
        county_labels=labels,
    )
    roll_all29 = rolling_multiyear_backtest(
        weeks_6yr,
        all_fips,
        k=3,
        normalize_per_1k=None,
        cohort_label="unscreened_29_raw",
        county_labels=labels,
    )

    roll_abs.yearly.to_csv(results_dir / "rolling_5yr_yearly_abs.csv", index=False)
    roll_abs.monthly.to_csv(results_dir / "rolling_5yr_monthly_abs.csv")
    roll_abs.summary.to_csv(results_dir / "rolling_5yr_summary_abs.csv", index=False)
    roll_abs.annual_picks.to_csv(results_dir / "rolling_5yr_annual_picks_abs.csv", index=False)
    roll_abs.fold_audit.to_csv(results_dir / "rolling_5yr_fold_audit_abs.csv", index=False)

    roll_rate.yearly.to_csv(results_dir / "rolling_5yr_yearly_per1k.csv", index=False)
    roll_rate.summary.to_csv(results_dir / "rolling_5yr_summary_per1k.csv", index=False)
    roll_rate.annual_picks.to_csv(results_dir / "rolling_5yr_annual_picks_per1k.csv", index=False)

    roll_all29.yearly.to_csv(results_dir / "rolling_5yr_yearly_unscreened29.csv", index=False)
    roll_all29.summary.to_csv(results_dir / "rolling_5yr_summary_unscreened29.csv", index=False)
    roll_all29.annual_picks.to_csv(results_dir / "rolling_5yr_annual_picks_unscreened29.csv", index=False)
    roll_all29.fold_audit.to_csv(results_dir / "rolling_5yr_fold_audit_unscreened29.csv", index=False)

    full_ledger = pd.concat(
        [roll_abs.decision_ledger, roll_rate.decision_ledger, roll_all29.decision_ledger],
        ignore_index=True,
    )
    full_ledger.to_csv(results_dir / "rolling_5yr_decision_ledger.csv", index=False)

    # Phase 3C: Paired deletion, calendar/cross-week controls, eligibility crossover, diagnostics, screen benchmark
    paired_del = paired_month_deletion_sensitivity(weeks_6yr, focus_fips, k=3)
    paired_del["delete_test"].to_csv(results_dir / "paired_delete_test.csv", index=False)
    paired_del["delete_train"].to_csv(results_dir / "paired_delete_train.csv", index=False)
    paired_del["delete_both"].to_csv(results_dir / "paired_delete_both.csv", index=False)

    w1_controls, matrix_4x4 = cross_week_prediction_matrix(
        weeks_6yr, focus_fips, mcc_series, k=3, county_labels=labels
    )
    w1_controls.to_csv(results_dir / "cross_week_controls_w1.csv", index=False)
    matrix_4x4.to_csv(results_dir / "cross_week_matrix_4x4.csv", index=False)

    cd_summary, cd_detail, cd_month = common_date_calendar_controls(
        weeks_6yr, common_dates_df, focus_fips, k=3, county_labels=labels
    )
    cd_summary.to_csv(results_dir / "common_date_controls_summary.csv", index=False)
    cd_detail.to_csv(results_dir / "common_date_controls_detail.csv", index=False)
    cd_month.to_csv(results_dir / "common_date_controls_by_month.csv", index=False)

    cal_shared = shared_mask_calendar_comparison(
        weeks_6yr, common_dates_df, focus_fips, k=3
    )
    cal_shared.to_csv(results_dir / "calendar_controls_shared_mask.csv", index=False)

    norm_cross, norm_cross_annual = normalization_cross_evaluation(
        weeks_6yr, focus_fips, mcc_series, k=3, county_labels=labels
    )
    norm_cross.to_csv(results_dir / "normalization_cross_eval.csv", index=False)
    norm_cross_annual.to_csv(results_dir / "normalization_cross_eval_annual.csv", index=False)

    common_cal = common_calendar_screening_comparison(weeks_6yr, focus_fips, all_fips, k=3)
    common_cal.to_csv(results_dir / "common_calendar_screening.csv", index=False)

    cycle_elig = build_cycle_eligibility_table(weeks_6yr, focus_fips, all_fips)
    cycle_elig.to_csv(results_dir / "cycle_eligibility_audit.csv", index=False)

    elig_cross_sum, elig_cross_picks = eligibility_crossover_audit(
        weeks_6yr, focus_fips, all_fips, k=3, county_labels=labels
    )
    elig_cross_sum.to_csv(results_dir / "eligibility_crossover.csv", index=False)
    elig_cross_picks.to_csv(results_dir / "eligibility_crossover_picks.csv", index=False)

    list_stab_sum, list_stab_det = list_stability_audit(
        weeks_6yr, focus_fips, all_fips, k=3, county_labels=labels
    )
    list_stab_sum.to_csv(results_dir / "list_stability_summary.csv", index=False)
    list_stab_det.to_csv(results_dir / "list_stability_details.csv", index=False)

    elig_all_rules, elig_event_sens, gamma1_pairs = eligibility_crossover_event_sensitivity(
        weeks_6yr, focus_fips, all_fips, k=3
    )
    elig_all_rules.to_csv(results_dir / "eligibility_all_rules_59m.csv", index=False)
    elig_event_sens.to_csv(results_dir / "eligibility_event_sensitivity.csv", index=False)
    gamma1_pairs.to_csv(results_dir / "gamma1_crossover_pair_deletions.csv", index=False)

    roll_cap, roll_diag, paired_two = rolling_5yr_decision_diagnostics(
        weeks_6yr, weeks_6yr_mid, focus_fips, k=3
    )
    roll_cap.to_csv(results_dir / "rolling_5yr_capacity_sweep.csv", index=False)
    roll_diag.to_csv(results_dir / "rolling_5yr_sensitivity_diagnostics.csv", index=False)
    paired_two.to_csv(results_dir / "paired_two_eval_months.csv", index=False)

    state_screens = state_matched_screen_benchmark(weeks_6yr, ref, focus_fips, k=3)
    state_screens.to_csv(results_dir / "state_matched_screens.csv", index=False)

    # Phase 4: Monthly ML (2-yr short & 59-scored expanding) and Online Hedge
    ml_fy25_monthly, ml_fy25_summary = run_fy2025_monthly_ml(
        weeks_2yr, focus_fips, w1_tr_2.index, test_2, k=3
    )
    ml_exp = run_expanding_ml_and_online_learning(
        weeks_6yr,
        focus_fips,
        eval_start="2020-10",
        eval_end="2025-09",
        k=3,
        eta=2.0,
        expert_priority=HEDGE_DEFAULT_EXPERTS,
    )

    ml_fy25_monthly.to_csv(results_dir / "fy2025_monthly_ml.csv")
    ml_fy25_summary.to_csv(results_dir / "fy2025_monthly_ml_summary.csv", index=False)
    ml_exp.monthly.to_csv(results_dir / "expanding_ml_online_monthly.csv")
    ml_exp.summary.to_csv(results_dir / "expanding_ml_online_summary.csv", index=False)
    ml_exp.decision_ledger.to_csv(results_dir / "expanding_ml_online_ledger.csv", index=False)
    ml_exp.county_scores.to_csv(results_dir / "expanding_ml_county_scores.csv", index=False)
    ml_exp.tie_sensitivity.to_csv(results_dir / "ml_tie_sensitivity.csv", index=False)
    ml_exp.tree_ablation.to_csv(results_dir / "ml_tree_ablation.csv", index=False)
    ml_exp.hedge_weights.to_csv(results_dir / "hedge_online_weights.csv")
    ml_exp.hedge_tie_orders.to_csv(results_dir / "hedge_tie_orders.csv", index=False)

    # Figures (4 clean graphics with 100% programmatic annotations)
    abs_map = roll_abs.summary.set_index("rule")["pooled_coverage_pct"]
    baseline_diff_pp = float(abs_map["First week only"] - abs_map["All four weeks"])

    plot_county_timing(focus_2yr, focus_6yr, figures_dir / "county_timing.png")
    plot_decision_comparison(
        scores_base, omit_base.loc["2025-07"], roll_cap, figures_dir / "decision_comparison.png"
    )
    plot_month_sensitivity(
        paired_del["delete_test"],
        paired_del["delete_train"],
        baseline_diff_pp,
        figures_dir / "month_sensitivity.png",
    )
    plot_ml_and_cross_week(
        w1_controls,
        cd_summary,
        ml_exp.summary,
        ml_exp.tie_sensitivity,
        figures_dir / "ml_and_cross_week.png",
    )

    # Export ALL 13 storm audit rows (including focal Providence July 2025 row 13)
    storm_audit_path = ref_dir / "storm_week_slot_audit.csv"
    storm_audit_records = (
        records_for_json(pd.read_csv(storm_audit_path, dtype={"fips": str}))
        if storm_audit_path.exists()
        else []
    )

    input_files = [
        ref_dir / "county_food_insecurity.csv",
        ref_dir / "eagle_i_coverage_nh_ri_vt.csv",
        ref_dir / "eagle_i_dqi_fema1.csv",
        storm_audit_path,
        path_2yr,
        path_2yr_mid,
        path_6yr,
        path_6yr_mid,
        path_common_dates,
    ]
    input_sha256 = {p.name: _sha256(p) for p in input_files if p.exists()}

    hw_scored = ml_exp.hedge_weights[ml_exp.hedge_weights["outcome_eligible"]]
    git_info = _git_provenance()

    summary = {
        "provenance": {
            "git_commit": git_info["git_commit"],
            "git_dirty": git_info["git_dirty"],
            "source_sha256": _source_digest(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                "gurobipy": smeta["version"],
                "pandas": pd.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "scikit_learn": sklearn.__version__,
                "matplotlib": matplotlib.__version__,
            },
            "study_tz": STUDY_TZ,
            "default_anchor_hour": DEFAULT_ANCHOR_HOUR,
            "ml_random_seeds": {"fy2025_tree": 0, "expanding_ml": 42},
            "hedge_expert_priority": HEDGE_DEFAULT_EXPERTS,
            "input_sha256": input_sha256,
        },
        "solver": smeta,
        "panel_2yr": {
            "county_weeks": int(len(weeks_2yr)),
            "numeric_snapshots_full_panel": int(weeks_2yr["week_n"].sum()),
            "numeric_snapshots_matched4": int(weeks_2yr.loc[weeks_2yr["matched4"], "week_n"].sum()),
            "blank_rows": int(weeks_2yr["blank_rows"].sum()),
            "matched4_cycles": int(len(cycles_2yr)),
            "single_reading_matched_weeks": int(
                ((weeks_2yr["matched4"]) & (weeks_2yr["week_n"] == 1)).sum()
            ),
            "above_state_counties": int(len(focus_2yr)),
            "above_25_all_cycles": int((focus_2yr["share_pct"] > 25.0).sum()),
            "above_25_loo_min": int((focus_2yr["lowest_pct"] > 25.0).sum()),
            "nonparametric_tests": tests_2yr,
        },
        "panel_6yr": {
            "county_weeks": int(len(weeks_6yr)),
            "numeric_snapshots_full_panel": int(weeks_6yr["week_n"].sum()),
            "numeric_snapshots_matched4": int(weeks_6yr.loc[weeks_6yr["matched4"], "week_n"].sum()),
            "blank_rows": int(weeks_6yr["blank_rows"].sum()),
            "matched4_cycles": int(len(cycles_6yr)),
            "single_reading_matched_weeks": int(
                ((weeks_6yr["matched4"]) & (weeks_6yr["week_n"] == 1)).sum()
            ),
            "peaks_above_2022_mcc": int(len(peaks_above_mcc)),
            "above_25_all_cycles": int((focus_6yr["share_pct"] > 25.0).sum()),
            "above_25_loo_min": int((focus_6yr["lowest_pct"] > 25.0).sum()),
            "anchor_identical_cycle_set": bool(anchor_6yr["identical_cycle_set"].all()),
            "anchor_max_abs_shift_pp": float(anchor_6yr["diff_share_pp"].abs().max()),
            "nonparametric_tests": tests_6yr,
        },
        "fy2025_10m_train_or": {
            "train_cycles": sp_short.n_train_used,
            "test_cycles": sp_short.n_test_scored,
            "denominator_total_ch": sp_short.denominator_total,
            **{r: round(float(scores_base[r]), 4) for r in scores_base.index},
            "Ex-post Oracle": round(float(oracle_2_cov), 4),
        },
        "fy2025_10m_train_excl_jul2025": {
            **{r: round(float(omit_base.loc["2025-07", r]), 4) for r in scores_base.index},
            "Ex-post Oracle": round(float(oracle_2_nj_cov), 4),
            "Ex-post Oracle_same_trio": sorted(oracle_2_sel) == sorted(oracle_2_nj_sel),
        },
        "fy2025_10m_train_ml": records_for_json(ml_fy25_summary),
        "rolling_5yr_abs": records_for_json(roll_abs.summary),
        "rolling_5yr_per1k": records_for_json(roll_rate.summary),
        "rolling_5yr_unscreened29": records_for_json(roll_all29.summary),
        "rolling_5yr_capacity_sweep": records_for_json(roll_cap),
        "rolling_5yr_sensitivity_diagnostics": records_for_json(roll_diag),
        "paired_two_eval_months_summary": {
            "n_pairs": int(len(paired_two)),
            "n_reversals": int(paired_two["reversal"].sum()),
            "min_diff_pp": round(float(paired_two["diff_w1_minus_all4_pp"].min()), 4),
            "min_pair": [
                str(paired_two.iloc[0]["cycle_a"]),
                str(paired_two.iloc[0]["cycle_b"]),
            ],
        },
        "paired_month_deletion": {
            mode: {
                "n_runs": int(len(df)),
                "n_no_op_runs": int(df["no_op"].sum()),
                "no_op_cycles": df.loc[df["no_op"], "cycle_removed"].tolist(),
                "n_reversals": int(df["reversal"].sum()),
                "min_diff_pp": round(float(df["diff_w1_minus_all4_pp"].min()), 4),
                "max_diff_pp": round(float(df["diff_w1_minus_all4_pp"].max()), 4),
                "reversal_cycles": df.loc[df["reversal"], "cycle_removed"].tolist(),
            }
            for mode, df in paired_del.items()
        },
        "common_date_controls": records_for_json(cd_summary),
        "calendar_controls_shared_mask": records_for_json(cal_shared),
        "cross_week_controls_w1": records_for_json(w1_controls),
        "cross_week_matrix_4x4": records_for_json(matrix_4x4),
        "eligibility_crossover": records_for_json(elig_cross_sum),
        "list_stability": records_for_json(list_stab_sum),
        "eligibility_all_rules_59m": records_for_json(elig_all_rules),
        "eligibility_event_sensitivity": records_for_json(elig_event_sens),
        "gamma1_crossover_pairs_summary": {
            "n_pairs": int(len(gamma1_pairs)),
            "n_reversals": int(gamma1_pairs["reversal"].sum()),
            "min_diff_pp": round(float(gamma1_pairs["strict_minus_original_pp"].min()), 4),
            "min_pair": [
                str(gamma1_pairs.iloc[0]["cycle_a"]),
                str(gamma1_pairs.iloc[0]["cycle_b"]),
            ],
        },
        "normalization_cross_eval": records_for_json(norm_cross),
        "common_calendar_screening": records_for_json(common_cal),
        "state_matched_screens": records_for_json(state_screens),
        "expanding_ml_online": records_for_json(ml_exp.summary),
        "ml_tie_sensitivity": records_for_json(ml_exp.tie_sensitivity),
        "ml_tree_ablation": records_for_json(ml_exp.tree_ablation),
        "hedge_tie_summary": {
            "n_scored": int(len(hw_scored)),
            "months_single_leader": int((hw_scored["n_top_experts"] == 1).sum()),
            "months_w1_sole_leader": int(
                ((hw_scored["n_top_experts"] == 1) & (hw_scored["chosen_expert"] == "Expanding W1 Only")).sum()
            ),
            "months_tied_leaders": int((hw_scored["n_top_experts"] > 1).sum()),
            "months_tied_same_set": int(
                ((hw_scored["n_top_experts"] > 1) & (hw_scored["n_distinct_top_lists"] == 1)).sum()
            ),
            "months_tied_competing_sets": int(hw_scored["expert_split_tie"].sum()),
            "competing_set_cycles": hw_scored.index[hw_scored["expert_split_tie"]].tolist(),
            "n_priority_orders": int(len(ml_exp.hedge_tie_orders)),
            "min_order_pct": round(float(ml_exp.hedge_tie_orders["pooled_coverage_pct"].min()), 4),
            "max_order_pct": round(float(ml_exp.hedge_tie_orders["pooled_coverage_pct"].max()), 4),
            "published_order_pct": round(
                float(
                    ml_exp.summary.set_index("method").loc[
                        "Online: Hedge Top-Expert", "pooled_coverage_pct"
                    ]
                ),
                4,
            ),
            "tied_leader_equal_avg_pct": round(
                float(
                    ml_exp.summary.set_index("method").loc[
                        "Online: Hedge Top-Expert (tie-avg)", "pooled_coverage_pct"
                    ]
                ),
                4,
            ),
        },
        "storm_week_slot_audit": storm_audit_records,
    }

    sanitized = _sanitize_for_json(summary)
    payload = json.dumps(sanitized, indent=2, allow_nan=False) + "\n"
    (results_dir / "summary.json").write_text(payload, encoding="utf-8")
    print(
        f"Done. Wrote {len(list(results_dir.glob('*')))} files to {results_dir} "
        f"and {len(list(figures_dir.glob('*.png')))} figures to {figures_dir}."
    )
    return sanitized


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SNAP Issuance Timing & Power Outage Preparedness CLI"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run-all", help="Execute full study and write tables and figures")
    p_run.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to data/ directory containing reference/ and processed/ CSVs (defaults to repo checkout)",
    )
    p_run.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Target directory where results/ and figures/ will be written (defaults to repo checkout)",
    )

    p_ref = sub.add_parser(
        "rebuild-reference",
        help="Download and verify CHR, MCC, coverage_history, and DQI reference tables",
    )
    p_ref.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Target data/ directory (writes into <data-dir>/reference/)",
    )

    args = parser.parse_args()
    if args.cmd == "run-all":
        run_all(data_dir=args.data_dir, output_dir=args.output_dir)
    elif args.cmd == "rebuild-reference":
        digests = rebuild_reference_tables(args.data_dir / "reference")
        print("Rebuilt reference tables:", json.dumps(digests, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
