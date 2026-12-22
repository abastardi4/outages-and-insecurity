"""Phase 3B: Chronological validation, sensitivity audits, and 5-year rolling backtest."""

from __future__ import annotations

import numpy as np
import pandas as pd

from snap_outage.config import BASELINE_TEST_START, BASELINE_TRAIN_END
from snap_outage.optimization import (
    SolverChoice,
    choose_baseline_lists,
    choose_extended_lists,
    compute_oracle,
)


def split_history(
    data: pd.DataFrame,
    fips_list: list[str] | pd.Index,
    train_end: str = BASELINE_TRAIN_END,
    test_start: str = BASELINE_TEST_START,
    train_start: str | None = None,
    test_end: str | None = None,
    measure: str = "week_ch",
    normalize_per_1k: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronologically split county-week panel into strictly separated train/test matrices.

    Verifies that the final timestamp of the last training week occurs on or before
    the earliest timestamp of the first evaluation cycle (zero temporal leakage).
    """
    selected = data[data["fips"].isin(list(fips_list))].copy()
    if normalize_per_1k is not None:
        denom = selected["fips"].map(normalize_per_1k) / 1000.0
        selected = selected.copy()
        selected[measure] = selected[measure] / denom

    mat = selected.pivot(index="cycle", columns=["week", "fips"], values=measure).sort_index()
    train_slice = mat.loc[train_start:train_end] if train_start else mat.loc[:train_end]
    train = train_slice.dropna()
    test_slice = mat.loc[test_start:test_end] if test_end else mat.loc[test_start:]
    test = test_slice[1].dropna()

    # Enforce strict chronological separation across all states (including NH's 5th-of-month shift)
    starts = pd.to_datetime(selected["start_utc"], utc=True)
    training_end = starts[selected["cycle"].isin(train.index)].max() + pd.Timedelta(days=7)
    eval_start = starts[selected["cycle"].isin(test.index)].min()
    if not (training_end <= eval_start):
        raise ValueError(
            f"Temporal leakage detected: training_end={training_end} > eval_start={eval_start}"
        )

    all_weeks = train[1] + train[2] + train[3] + train[4]
    return all_weeks, train[1], test


def evaluate_picks(
    picks: dict[str, list[str]], evaluation: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:
    """Compute monthly and overall held-out first-week coverage (%) for each rule."""
    hours = pd.DataFrame(
        {name: evaluation[ids].sum(axis=1) for name, ids in picks.items()}
    )
    total = float(evaluation.to_numpy().sum())
    scores = 100.0 * hours.sum() / total
    return hours, scores


def leave_one_test_month_out(
    picks: dict[str, list[str]], evaluation: pd.DataFrame
) -> pd.DataFrame:
    """Recompute coverage (%) after omitting each evaluation month in turn."""
    rows = {
        month: evaluate_picks(picks, evaluation.drop(index=month))[1]
        for month in evaluation.index
    }
    return pd.DataFrame(rows).T


def capacity_sweep(
    all_train: pd.DataFrame,
    first_train: pd.DataFrame,
    test: pd.DataFrame,
    capacities: range = range(1, 6),
    extended: bool = False,
    solver: SolverChoice = "auto",
) -> pd.DataFrame:
    """Evaluate all rules across county selection capacities k=1..5."""
    chooser = choose_extended_lists if extended else choose_baseline_lists
    rows = {}
    for k in capacities:
        picks = chooser(all_train, first_train, k=k, solver=solver)
        _, scores = evaluate_picks(picks, test)
        _, oracle_cov = compute_oracle(test, k=k)
        scores = scores.copy()
        if extended:
            scores["Ex-post Oracle"] = oracle_cov
        rows[k] = scores
    df = pd.DataFrame(rows).T
    df.index.name = "counties"
    return df


def rolling_multiyear_backtest(
    weeks_multiyear: pd.DataFrame,
    fips_list: list[str] | pd.Index,
    eval_years: list[int] | None = None,
    k: int = 3,
    normalize_per_1k: pd.Series | None = None,
    solver: SolverChoice = "auto",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Expanding-window multi-year chronological backtest across 5 full test years (FY2021-FY2025).

    For each evaluation year Y (cycles `(Y-1)-10` through `Y-09`):
    - Trains ONLY on strictly prior completed 4-week cycles up through `(Y-1)-08`,
      preserving the exact 1-month September separation buffer so NH's 28-day window
      never overlaps October evaluation data.
    - Evaluates all baseline and extended OR methods on the 12 unseen cycles of year Y.
    """
    if eval_years is None:
        eval_years = [2021, 2022, 2023, 2024, 2025]

    yearly_rows = []
    monthly_frames = []
    picks_rows = []

    for yr in eval_years:
        train_end = f"{yr - 1}-08"
        test_start = f"{yr - 1}-10"
        test_end = f"{yr}-09"
        all_tr, w1_tr, te = split_history(
            weeks_multiyear,
            fips_list,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            normalize_per_1k=normalize_per_1k,
        )
        picks = choose_extended_lists(all_tr, w1_tr, k=k, solver=solver)
        hours, scores = evaluate_picks(picks, te)
        oracle_sel, oracle_cov = compute_oracle(te, k=k)

        hours_df = hours.copy()
        hours_df["Ex-post Oracle"] = te[oracle_sel].sum(axis=1)
        hours_df["eligible_total"] = te.sum(axis=1)
        hours_df["eval_year"] = f"FY{yr}"
        monthly_frames.append(hours_df)

        row = {
            "eval_year": f"FY{yr}",
            "train_cycles": len(w1_tr),
            "test_cycles": len(te),
            "eligible_total": float(te.to_numpy().sum()),
        }
        for name, val in scores.items():
            row[name] = float(val)
        row["Ex-post Oracle"] = float(oracle_cov)
        yearly_rows.append(row)

        for name, sel in picks.items():
            picks_rows.append(
                {
                    "eval_year": f"FY{yr}",
                    "rule": name,
                    "selected_fips": ",".join(sel),
                    "coverage_pct": float(scores[name]),
                }
            )

    yearly_df = pd.DataFrame(yearly_rows)
    monthly_df = pd.concat(monthly_frames)
    picks_df = pd.DataFrame(picks_rows)

    # Compute pooled 60-month summary across all test years
    rule_cols = [c for c in monthly_df.columns if c not in ("eligible_total", "eval_year")]
    pooled_total = float(monthly_df["eligible_total"].sum())
    pooled_cov = {
        c: 100.0 * float(monthly_df[c].sum()) / pooled_total for c in rule_cols
    }
    # Monthly win rate & average monthly coverage (equal-weighted across months)
    monthly_pct = monthly_df[rule_cols].div(monthly_df["eligible_total"], axis=0) * 100.0
    # Leave-one-test-month-out worst-case pooled coverage across all 60 months
    non_oracle = [c for c in rule_cols if c != "Ex-post Oracle"]
    loo_min = {}
    for c in rule_cols:
        vals = []
        for idx in monthly_df.index:
            sub = monthly_df.drop(index=idx)
            vals.append(100.0 * float(sub[c].sum()) / float(sub["eligible_total"].sum()))
        loo_min[c] = min(vals)

    summary_rows = []
    for c in rule_cols:
        year_vals = yearly_df[c].to_numpy(dtype=float)
        summary_rows.append(
            {
                "rule": c,
                "pooled_60m_coverage_pct": pooled_cov[c],
                "mean_yearly_coverage_pct": float(np.mean(year_vals)),
                "min_yearly_coverage_pct": float(np.min(year_vals)),
                "std_yearly_coverage_pct": float(np.std(year_vals, ddof=1)),
                "mean_monthly_coverage_pct": float(monthly_pct[c].mean()),
                "median_monthly_coverage_pct": float(monthly_pct[c].median()),
                "loo_min_60m_pct": loo_min[c],
                "years_best_non_oracle": int(
                    (yearly_df[non_oracle].idxmax(axis=1) == c).sum()
                )
                if c in non_oracle
                else np.nan,
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values(
        "pooled_60m_coverage_pct", ascending=False
    )
    return yearly_df, monthly_df, summary_df
