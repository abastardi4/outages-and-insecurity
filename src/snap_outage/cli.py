"""End-to-end reproducible runner for all analyses, tables, and publication figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from snap_outage.clustering import run_geometry_clustering_audit
from snap_outage.config import (
    BASELINE_TEST_START,
    BASELINE_TRAIN_END,
    DATA_PROC_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
)
from snap_outage.figures import (
    plot_baseline_decision_reversal,
    plot_clustering_archetypes,
    plot_county_timing_dumbbell,
    plot_ml_and_online_learning,
    plot_rolling_5yr_or_comparison,
    plot_size_normalization_and_shrinkage,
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
    compute_shrinkage_frontier,
    detect_solver,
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
    """Execute the full verified research pipeline and emit all results/ & figures/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    active_solver = detect_solver(solver)
    print(f"Active exact MILP solver backend: {active_solver}")

    ref = load_reference_counties()
    mcc_series = ref.set_index("fips")["customers_modeled"]
    labels = (ref.set_index("fips")["county"] + ", " + ref.set_index("fips")["state"]).to_dict()

    # ------------------------------------------------------------------
    # 1. Load 2-year baseline and 6-year longitudinal panels
    # ------------------------------------------------------------------
    weeks_2yr = load_weeks(DATA_PROC_DIR / "county_weeks_2023_2025.csv")
    weeks_6yr = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")
    weeks_2yr_mid = load_weeks(DATA_PROC_DIR / "county_weeks_2023_2025_midnight.csv")
    weeks_6yr_mid = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025_midnight.csv")

    # ------------------------------------------------------------------
    # 2. Phase 2 — Exploratory timing analysis (2-year & 6-year)
    # ------------------------------------------------------------------
    cycles_2yr = compare_weeks(weeks_2yr)
    state_2yr = state_timing_summary(cycles_2yr, drop_cycle="2024-04")
    counties_2yr = summarize_counties(cycles_2yr, reference=ref)
    focus_2yr = counties_2yr[counties_2yr["above_state"]].copy()
    win72_2yr = window_sensitivity(weeks_2yr)
    anchor_2yr = anchor_sensitivity(weeks_2yr, weeks_2yr_mid)
    tests_2yr = nonparametric_timing_tests(counties_2yr)

    cycles_6yr = compare_weeks(weeks_6yr)
    state_6yr = state_timing_summary(cycles_6yr, drop_cycle="2024-04")
    counties_6yr = summarize_counties(cycles_6yr, reference=ref)
    focus_6yr = counties_6yr[counties_6yr["above_state"]].copy()
    win72_6yr = window_sensitivity(weeks_6yr)
    anchor_6yr = anchor_sensitivity(weeks_6yr, weeks_6yr_mid)
    tests_6yr = nonparametric_timing_tests(counties_6yr)

    state_2yr.to_csv(RESULTS_DIR / "state_timing_2yr.csv")
    counties_2yr.to_csv(RESULTS_DIR / "county_results_2yr.csv")
    win72_2yr.to_csv(RESULTS_DIR / "window_72h_sensitivity_2yr.csv")
    anchor_2yr.to_csv(RESULTS_DIR / "anchor_sensitivity_2yr.csv")

    state_6yr.to_csv(RESULTS_DIR / "state_timing_6yr.csv")
    counties_6yr.to_csv(RESULTS_DIR / "county_results_6yr.csv")
    win72_6yr.to_csv(RESULTS_DIR / "window_72h_sensitivity_6yr.csv")
    anchor_6yr.to_csv(RESULTS_DIR / "anchor_sensitivity_6yr.csv")

    # ------------------------------------------------------------------
    # 3. Phase 3 — Baseline 2-year OR evaluation (exact reproduction + extended OR)
    # ------------------------------------------------------------------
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

    # Extended OR rules on baseline 2-year split
    picks_ext_2 = choose_extended_lists(all_tr_2, w1_tr_2, k=3, solver=solver)
    hours_ext_2, scores_ext_2 = evaluate_picks(picks_ext_2, test_2)
    omit_ext_2 = leave_one_test_month_out(picks_ext_2, test_2)
    oracle_2_sel, oracle_2_cov = compute_oracle(test_2, k=3)
    ext_2_df = pd.DataFrame(
        {
            "rule": list(picks_ext_2.keys()) + ["Ex-post Oracle"],
            "counties": [" / ".join(labels[c] for c in ids) for ids in picks_ext_2.values()]
            + [" / ".join(labels[c] for c in oracle_2_sel)],
            "test_pct": [float(scores_ext_2[r]) for r in picks_ext_2] + [float(oracle_2_cov)],
            "excl_2025_07_pct": [float(omit_ext_2.loc["2025-07", r]) for r in picks_ext_2]
            + [float(100.0 * test_2.drop(index="2025-07")[oracle_2_sel].to_numpy().sum() / test_2.drop(index="2025-07").to_numpy().sum())],
            "loo_min_pct": [float(omit_ext_2[r].min()) for r in picks_ext_2] + [np.nan],
        }
    ).sort_values("test_pct", ascending=False)

    # Unscreened all-29-county check
    all_tr_29, w1_tr_29, test_29 = split_history(
        weeks_2yr, list(counties_2yr.index), train_end=BASELINE_TRAIN_END, test_start=BASELINE_TEST_START
    )
    picks_29 = choose_baseline_lists(all_tr_29, w1_tr_29, k=3, solver=solver)
    hours_29, scores_29 = evaluate_picks(picks_29, test_29)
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
    ext_2_df.to_csv(RESULTS_DIR / "baseline_extended_or.csv", index=False)
    unscreened_2yr.to_csv(RESULTS_DIR / "baseline_unscreened_29.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Multi-Year 5-Year Rolling Backtest (FY2021-FY2025): Absolute & Per-1k-MCC
    # ------------------------------------------------------------------
    yearly_abs, monthly_abs, summary_abs = rolling_multiyear_backtest(
        weeks_6yr, focus_fips, k=3, normalize_per_1k=None, solver=solver
    )
    yearly_rate, monthly_rate, summary_rate = rolling_multiyear_backtest(
        weeks_6yr, focus_fips, k=3, normalize_per_1k=mcc_series, solver=solver
    )
    # Also unscreened all-29 5-year rolling backtest
    yearly_all29, _, summary_all29 = rolling_multiyear_backtest(
        weeks_6yr, list(ref["fips"]), k=3, normalize_per_1k=None, solver=solver
    )

    # Bias-variance shrinkage frontier (both 2-yr baseline & 5-yr rolling pooled)
    lambdas = np.linspace(0.0, 1.0, 21)
    sh_2yr = compute_shrinkage_frontier(all_tr_2, w1_tr_2, test_2, k=3, lambdas=lambdas)
    # 5-year pooled shrinkage frontier
    sh_5yr_rows = []
    for lam in lambdas:
        num = 0.0
        den = 0.0
        for yr in [2021, 2022, 2023, 2024, 2025]:
            atr, wtr, te = split_history(
                weeks_6yr, focus_fips, train_end=f"{yr - 1}-08", test_start=f"{yr - 1}-10", test_end=f"{yr}-09"
            )
            sc = lam * wtr.sum() + (1.0 - lam) * (atr.sum() / 4.0)
            sel = (
                pd.DataFrame({"s": sc.to_numpy(dtype=float), "f": sc.index.astype(str)})
                .sort_values(["s", "f"], ascending=[False, True])
                .head(3)["f"]
                .tolist()
            )
            num += float(te[sel].to_numpy().sum())
            den += float(te.to_numpy().sum())
        sh_5yr_rows.append({"lambda_w1": round(float(lam), 4), "pooled_5yr_pct": 100.0 * num / den})
    shrinkage_df = pd.DataFrame(sh_5yr_rows).merge(
        sh_2yr[["lambda_w1", "test_coverage_pct"]].rename(columns={"test_coverage_pct": "baseline_2yr_pct"}),
        on="lambda_w1",
    )

    yearly_abs.to_csv(RESULTS_DIR / "rolling_5yr_yearly_abs.csv", index=False)
    monthly_abs.to_csv(RESULTS_DIR / "rolling_5yr_monthly_abs.csv")
    summary_abs.to_csv(RESULTS_DIR / "rolling_5yr_summary_abs.csv", index=False)
    yearly_rate.to_csv(RESULTS_DIR / "rolling_5yr_yearly_per1k.csv", index=False)
    summary_rate.to_csv(RESULTS_DIR / "rolling_5yr_summary_per1k.csv", index=False)
    yearly_all29.to_csv(RESULTS_DIR / "rolling_5yr_yearly_unscreened29.csv", index=False)
    summary_all29.to_csv(RESULTS_DIR / "rolling_5yr_summary_unscreened29.csv", index=False)
    shrinkage_df.to_csv(RESULTS_DIR / "shrinkage_frontier.csv", index=False)

    # ------------------------------------------------------------------
    # 5. Phase 4 — Machine Learning (2-yr baseline + 60-month expanding) & Online Hedge
    # ------------------------------------------------------------------
    ml_base_monthly, ml_base_summary = run_baseline_monthly_ml(
        weeks_2yr, focus_fips, w1_tr_2.index, test_2, k=3
    )
    ml_60m_monthly, ml_60m_summary, hedge_weights = run_expanding_ml_and_online_learning(
        weeks_6yr, focus_fips, eval_start="2020-10", eval_end="2025-09", k=3, eta=2.0, solver=solver
    )
    ml_base_monthly.to_csv(RESULTS_DIR / "baseline_monthly_ml.csv")
    ml_base_summary.to_csv(RESULTS_DIR / "baseline_monthly_ml_summary.csv", index=False)
    ml_60m_monthly.to_csv(RESULTS_DIR / "expanding_60m_ml_online.csv")
    ml_60m_summary.to_csv(RESULTS_DIR / "expanding_60m_ml_online_summary.csv", index=False)
    hedge_weights.to_csv(RESULTS_DIR / "hedge_online_weights.csv")

    # ------------------------------------------------------------------
    # 6. Phase 5 — Exact MILP County Archetype Clustering Across Geometries
    # ------------------------------------------------------------------
    k_sweep, assign_6yr, ari_6yr, prof_6yr = run_geometry_clustering_audit(
        counties_6yr, k_range=range(2, 7), focal_k=4, solver=solver
    )
    k_sweep.to_csv(RESULTS_DIR / "clustering_k_sweep_6yr.csv", index=False)
    assign_6yr.to_csv(RESULTS_DIR / "clustering_assignments_6yr.csv")
    ari_6yr.to_csv(RESULTS_DIR / "clustering_geometry_ari_6yr.csv")
    prof_6yr.to_csv(RESULTS_DIR / "clustering_profiles_6yr.csv", index=False)

    # ------------------------------------------------------------------
    # 7. Generate Publication-Quality Figures
    # ------------------------------------------------------------------
    plot_county_timing_dumbbell(focus_2yr, focus_6yr, FIGURES_DIR / "fig1_county_timing_2yr_vs_6yr.png")
    plot_baseline_decision_reversal(
        scores_base, omit_base.loc["2025-07"], cap_base, FIGURES_DIR / "fig2_baseline_reversal_and_capacity.png"
    )
    plot_rolling_5yr_or_comparison(yearly_abs, summary_abs, FIGURES_DIR / "fig3_rolling_5yr_or_comparison.png")
    plot_size_normalization_and_shrinkage(
        summary_abs, summary_rate, shrinkage_df, FIGURES_DIR / "fig4_mcc_normalization_and_shrinkage.png"
    )
    plot_ml_and_online_learning(ml_60m_summary, hedge_weights, FIGURES_DIR / "fig5_ml_and_hedge_online.png")
    plot_clustering_archetypes(assign_6yr, ari_6yr, FIGURES_DIR / "fig6_exact_milp_clustering_geometries.png")

    # ------------------------------------------------------------------
    # 8. Machine-Readable Master Summary JSON
    # ------------------------------------------------------------------
    summary = {
        "solver_used": active_solver,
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
            r: round(float(scores_base[r]), 4) for r in scores_base.index
        },
        "baseline_2yr_excl_jul2025": {
            r: round(float(omit_base.loc["2025-07", r]), 4) for r in scores_base.index
        },
        "baseline_2yr_ml": {
            row["method"]: round(float(row["test_pct"]), 4)
            for _, row in ml_base_summary.iterrows()
        },
        "rolling_5yr_abs_top3": summary_abs.head(4).to_dict(orient="records"),
        "rolling_5yr_per1k_top3": summary_rate.head(4).to_dict(orient="records"),
        "expanding_60m_ml_online_top5": ml_60m_summary.head(6).to_dict(orient="records"),
        "clustering_euclidean_vs_mahalanobis_ari": round(
            float(ari_6yr.loc["euclidean", "mahalanobis"]), 4
        ),
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Completed full research pipeline. Outputs written to {RESULTS_DIR} and {FIGURES_DIR}.")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SNAP Issuance & Power Outage Preparedness CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run-all", help="Execute full analysis suite and generate all figures")
    p_run.add_argument("--solver", choices=["auto", "gurobi", "highs"], default="auto")
    args = parser.parse_args()
    if args.cmd == "run-all":
        run_all(solver=args.solver)


if __name__ == "__main__":
    main()
