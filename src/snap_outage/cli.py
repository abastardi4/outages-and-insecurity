"""Reproducible end-to-end runner for the SNAP issuance and power outage study."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from snap_outage.config import (
    BASELINE_TEST_START,
    BASELINE_TRAIN_END,
    DATA_PROC_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
)
from snap_outage.figures import (
    plot_county_timing,
    plot_decision_comparison,
    plot_rolling_validation,
)
from snap_outage.ml_online import (
    run_baseline_monthly_ml,
    run_expanding_ml_and_online_learning,
)
from snap_outage.optimization import (
    SolverChoice,
    choose_baseline_lists,
    choose_extended_lists,
    compute_oracle,
    solver_metadata,
)
from snap_outage.prepare import load_reference_counties
from snap_outage.timing import (
    anchor_sensitivity,
    compare_weeks,
    load_weeks,
    nonparametric_timing_tests,
    state_timing_summary,
    summarize_counties,
    window_sensitivity,
)
from snap_outage.validation import (
    capacity_sweep,
    evaluate_picks,
    leave_one_test_month_out,
    rolling_multiyear_backtest,
    split_history,
)


def run_all(solver: SolverChoice = "auto") -> dict:
    """Run all four study phases and emit compact, directly referenced tables and 3 figures."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    smeta = solver_metadata(solver)
    print(f"MILP solver: {smeta['backend']} {smeta['version']} ({smeta['license_mode']})")

    ref = load_reference_counties()
    mcc_series = ref.set_index("fips")["customers_modeled"]
    labels = (ref.set_index("fips")["county"] + ", " + ref.set_index("fips")["state"]).to_dict()

    # Load verified 2-year baseline and 6-year longitudinal panels
    weeks_2yr = load_weeks(DATA_PROC_DIR / "county_weeks_2023_2025.csv")
    weeks_6yr = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")
    weeks_6yr_mid = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025_midnight.csv")

    # Phase 2: Timing exposure and sensitivity (2-year baseline + 6-year check)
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

    state_2yr.to_csv(RESULTS_DIR / "state_timing_2yr.csv")
    state_6yr.to_csv(RESULTS_DIR / "state_timing_6yr.csv")
    counties_2yr.to_csv(RESULTS_DIR / "county_results_2yr.csv")
    counties_6yr.to_csv(RESULTS_DIR / "county_results_6yr.csv")
    win72_2yr.to_csv(RESULTS_DIR / "window_72h_2yr.csv")
    anchor_6yr.to_csv(RESULTS_DIR / "anchor_sensitivity_6yr.csv")

    # Phase 3: Baseline FY2025 OR evaluation (exact reproduction + MILP extensions)
    focus_fips = list(focus_2yr.index)
    all_tr_2, w1_tr_2, test_2 = split_history(
        weeks_2yr, focus_fips, train_end=BASELINE_TRAIN_END, test_start=BASELINE_TEST_START
    )
    picks_base = choose_baseline_lists(all_tr_2, w1_tr_2, k=3, solver=solver)
    hours_base, scores_base = evaluate_picks(picks_base, test_2)
    shortlists_base = pd.DataFrame(
        {
            "rule": list(picks_base.keys()),
            "counties": [" / ".join(labels[c] for c in ids) for ids in picks_base.values()],
            "test_ch": [float(hours_base[r].sum()) for r in picks_base],
            "test_pct": [float(scores_base[r]) for r in picks_base],
        }
    )
    test_months_base = hours_base.copy()
    test_months_base["eligible_total"] = test_2.sum(axis=1)
    omit_base = leave_one_test_month_out(picks_base, test_2)
    cap_base = capacity_sweep(all_tr_2, w1_tr_2, test_2, range(1, 6), extended=False, solver=solver)

    # Unscreened all-29-county check on FY2025 baseline
    all_tr_29, w1_tr_29, test_29 = split_history(
        weeks_2yr, list(counties_2yr.index), train_end=BASELINE_TRAIN_END, test_start=BASELINE_TEST_START
    )
    picks_29 = choose_baseline_lists(all_tr_29, w1_tr_29, k=3, solver=solver)
    _, scores_29 = evaluate_picks(picks_29, test_29)
    unscreened_2yr = pd.DataFrame(
        {
            "rule": list(picks_29.keys()),
            "counties": [" / ".join(labels[c] for c in ids) for ids in picks_29.values()],
            "train_cycles": len(w1_tr_29),
            "test_cycles": len(test_29),
            "test_pct": [float(scores_29[r]) for r in picks_29],
        }
    )

    shortlists_base.to_csv(RESULTS_DIR / "baseline_shortlists.csv", index=False)
    test_months_base.to_csv(RESULTS_DIR / "baseline_test_months.csv")
    omit_base.to_csv(RESULTS_DIR / "baseline_omit_each_month.csv")
    cap_base.to_csv(RESULTS_DIR / "baseline_capacity_test.csv")
    unscreened_2yr.to_csv(RESULTS_DIR / "baseline_unscreened_29.csv", index=False)

    # Phase 3B: 5-year expanding rolling backtest (FY2021-FY2025)
    yearly_abs, _, summary_abs = rolling_multiyear_backtest(
        weeks_6yr, focus_fips, k=3, normalize_per_1k=None, solver=solver
    )
    yearly_rate, _, summary_rate = rolling_multiyear_backtest(
        weeks_6yr, focus_fips, k=3, normalize_per_1k=mcc_series, solver=solver
    )
    _, _, summary_all29 = rolling_multiyear_backtest(
        weeks_6yr, list(ref["fips"]), k=3, normalize_per_1k=None, solver=solver
    )

    yearly_abs.to_csv(RESULTS_DIR / "rolling_5yr_yearly_abs.csv", index=False)
    summary_abs.to_csv(RESULTS_DIR / "rolling_5yr_summary_abs.csv", index=False)
    summary_rate.to_csv(RESULTS_DIR / "rolling_5yr_summary_per1k.csv", index=False)
    summary_all29.to_csv(RESULTS_DIR / "rolling_5yr_summary_unscreened29.csv", index=False)

    # Phase 4: Monthly ML (baseline 12-month + 60-month expanding) & Online Hedge
    ml_base_monthly, ml_base_summary = run_baseline_monthly_ml(
        weeks_2yr, focus_fips, w1_tr_2.index, test_2, k=3
    )
    _, ml_60m_summary, hedge_weights = run_expanding_ml_and_online_learning(
        weeks_6yr, focus_fips, eval_start="2020-10", eval_end="2025-09", k=3, eta=2.0, solver=solver
    )

    ml_base_monthly.to_csv(RESULTS_DIR / "baseline_monthly_ml.csv")
    ml_base_summary.to_csv(RESULTS_DIR / "baseline_monthly_ml_summary.csv", index=False)
    ml_60m_summary.to_csv(RESULTS_DIR / "expanding_60m_ml_online_summary.csv", index=False)
    hedge_weights.to_csv(RESULTS_DIR / "hedge_online_weights.csv")

    # Three clean figures
    plot_county_timing(focus_2yr, focus_6yr, FIGURES_DIR / "county_timing.png")
    plot_decision_comparison(
        scores_base, omit_base.loc["2025-07"], cap_base, FIGURES_DIR / "decision_comparison.png"
    )
    plot_rolling_validation(
        summary_abs, summary_rate, ml_60m_summary, FIGURES_DIR / "rolling_validation.png"
    )

    _, oracle_2_cov = compute_oracle(test_2, k=3)
    summary = {
        "solver": smeta,
        "panel_2yr": {
            "county_weeks": int(len(weeks_2yr)),
            "numeric_snapshots": int(weeks_2yr["week_n"].sum()),
            "blank_rows": int(weeks_2yr["blank_rows"].sum()),
            "matched4_cycles": int(len(cycles_2yr)),
            "above_state_counties": int(len(focus_2yr)),
            "above_25_all_cycles": int((focus_2yr["share_pct"] > 25.0).sum()),
            "above_25_loo_min": int((focus_2yr["lowest_pct"] > 25.0).sum()),
            "nonparametric_tests": tests_2yr,
        },
        "panel_6yr": {
            "county_weeks": int(len(weeks_6yr)),
            "numeric_snapshots": int(weeks_6yr["week_n"].sum()),
            "blank_rows": int(weeks_6yr["blank_rows"].sum()),
            "matched4_cycles": int(len(cycles_6yr)),
            "above_25_all_cycles": int((focus_6yr["share_pct"] > 25.0).sum()),
            "above_25_loo_min": int((focus_6yr["lowest_pct"] > 25.0).sum()),
            "nonparametric_tests": tests_6yr,
        },
        "baseline_2yr_or": {
            **{r: round(float(scores_base[r]), 4) for r in scores_base.index},
            "Ex-post Oracle": round(float(oracle_2_cov), 4),
        },
        "baseline_2yr_excl_jul2025": {
            r: round(float(omit_base.loc["2025-07", r]), 4) for r in scores_base.index
        },
        "baseline_2yr_ml": {
            row["method"]: round(float(row["test_pct"]), 4)
            for _, row in ml_base_summary.iterrows()
        },
        "rolling_5yr_abs_top4": summary_abs.head(4).to_dict(orient="records"),
        "rolling_5yr_per1k_top4": summary_rate.head(4).to_dict(orient="records"),
        "expanding_60m_ml_online_top5": ml_60m_summary.head(5).to_dict(orient="records"),
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done. Wrote {len(list(RESULTS_DIR.glob('*')))} files to {RESULTS_DIR} and 3 figures to {FIGURES_DIR}.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SNAP Issuance & Power Outage Preparedness CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run-all", help="Execute full study and generate all tables and figures")
    p_run.add_argument("--solver", choices=["auto", "gurobi", "highs"], default="auto")
    args = parser.parse_args()
    if args.cmd == "run-all":
        run_all(solver=args.solver)


if __name__ == "__main__":
    main()
