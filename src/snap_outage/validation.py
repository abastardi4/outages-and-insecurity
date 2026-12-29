"""Phase 3B: Chronological validation, paired sensitivity audits, and cross-week benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from snap_outage.config import SHORT_TEST_START, SHORT_TRAIN_END
from snap_outage.optimization import (
    _top_k_from_scores,
    choose_all_rules,
    choose_primary_lists,
    compute_oracle,
    solve_gamma_robust_milp,
)


@dataclass(frozen=True)
class SplitAudit:
    """Chronologically separated train/test matrices with full calendar completeness audit."""

    all_weeks_train: pd.DataFrame
    first_train: pd.DataFrame
    train_by_week: dict[int, pd.DataFrame]
    test: pd.DataFrame
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    latest_train_timestamp_utc: str
    earliest_test_timestamp_utc: str
    n_train_scheduled: int
    n_train_used: int
    excluded_train_cycles: list[str]
    n_test_scheduled: int
    n_test_scored: int
    n_test_excluded: int
    excluded_test_cycles: list[str]
    excluded_test_reasons: dict[str, list[str]]
    zero_total_test_cycles: list[str]
    denominator_total: float
    target_unit: str


@dataclass(frozen=True)
class RollingBacktestResult:
    """Complete outputs from an expanding-window multi-year rolling backtest."""

    yearly: pd.DataFrame
    monthly: pd.DataFrame
    summary: pd.DataFrame
    annual_picks: pd.DataFrame
    fold_audit: pd.DataFrame
    decision_ledger: pd.DataFrame


def split_history_with_audit(
    data: pd.DataFrame,
    fips_list: list[str] | pd.Index,
    train_end: str = SHORT_TRAIN_END,
    test_start: str = SHORT_TEST_START,
    train_start: str | None = None,
    test_end: str | None = None,
    measure: str = "week_ch",
    normalize_per_1k: pd.Series | None = None,
    target_week: int = 1,
) -> SplitAudit:
    """Chronologically split county-week panel with explicit calendar accounting and leakage checks."""
    ordered_fips = sorted(pd.Index(fips_list).astype(str).unique())
    if not ordered_fips:
        raise ValueError("fips_list must contain at least one county FIPS code")
    if target_week not in (1, 2, 3, 4):
        raise ValueError(f"target_week must be in 1..4, got {target_week}")

    selected = data[data["fips"].isin(ordered_fips)].copy()
    if selected.empty:
        raise ValueError("No panel observations match the requested county FIPS codes")

    target_unit = "customer_hours"
    if normalize_per_1k is not None:
        denom = selected["fips"].map(normalize_per_1k) / 1000.0
        if denom.isna().any() or not np.isfinite(denom).all() or (denom <= 0).any():
            raise ValueError("Normalization denominators must be finite and strictly positive")
        selected[measure] = selected[measure] / denom
        target_unit = "customer_hours_per_1k_mcc_2022"

    mat = selected.pivot(index="cycle", columns=["week", "fips"], values=measure).sort_index()
    if mat.empty:
        raise ValueError("Pivoted county-week matrix is empty")

    eff_train_start = train_start if train_start is not None else str(mat.index.min())
    eff_test_end = test_end if test_end is not None else str(mat.index.max())

    expected_train = pd.period_range(eff_train_start, train_end, freq="M").astype(str)
    expected_test = pd.period_range(test_start, eff_test_end, freq="M").astype(str)
    if len(expected_train) == 0:
        raise ValueError(f"Empty training schedule: {eff_train_start}..{train_end}")
    if len(expected_test) == 0:
        raise ValueError(f"Empty evaluation schedule: {test_start}..{eff_test_end}")

    full_cols = pd.MultiIndex.from_product([[1, 2, 3, 4], ordered_fips], names=["week", "fips"])
    train_slice = mat.reindex(index=expected_train, columns=full_cols)
    train_complete = train_slice.notna().all(axis=1)
    train = train_slice.loc[train_complete]
    excluded_train = expected_train[~train_complete.to_numpy()].tolist()

    target_slice = mat[target_week].reindex(index=expected_test, columns=ordered_fips)
    test_complete = target_slice.notna().all(axis=1)
    test = target_slice.loc[test_complete]
    excluded_test = expected_test[~test_complete.to_numpy()].tolist()
    if len(test) + len(excluded_test) != len(expected_test):
        raise ValueError("Scheduled test month accounting mismatch")

    excluded_reasons = {
        cyc: target_slice.columns[target_slice.loc[cyc].isna()].tolist()
        for cyc in excluded_test
    }

    if train.empty:
        raise ValueError(
            f"No complete training cycles in {eff_train_start}..{train_end} for {len(ordered_fips)} counties"
        )
    if test.empty:
        raise ValueError(
            f"No complete evaluation cycles in {test_start}..{eff_test_end} for {len(ordered_fips)} counties"
        )

    starts = pd.to_datetime(selected["start_utc"], utc=True)
    training_end = starts[selected["cycle"].isin(train.index)].max() + pd.Timedelta(days=7)
    eval_mask = selected["cycle"].isin(test.index) & (selected["week"] == target_week)
    eval_start = starts[eval_mask].min()
    if not (training_end <= eval_start):
        raise ValueError(
            f"Temporal leakage detected: training_end={training_end} > eval_start={eval_start}"
        )

    denom_total = float(test.to_numpy().sum())
    if denom_total <= 0.0:
        raise ValueError("Pooled evaluation denominator is zero")

    zero_total_cycles = test.index[test.sum(axis=1) <= 0.0].tolist()
    train_by_week = {w: train[w].copy() for w in (1, 2, 3, 4)}
    all_weeks = train[1] + train[2] + train[3] + train[4]

    return SplitAudit(
        all_weeks_train=all_weeks,
        first_train=train[1].copy(),
        train_by_week=train_by_week,
        test=test,
        train_start=eff_train_start,
        train_end=train_end,
        test_start=test_start,
        test_end=eff_test_end,
        latest_train_timestamp_utc=training_end.isoformat(),
        earliest_test_timestamp_utc=eval_start.isoformat(),
        n_train_scheduled=int(len(expected_train)),
        n_train_used=int(len(train)),
        excluded_train_cycles=excluded_train,
        n_test_scheduled=int(len(expected_test)),
        n_test_scored=int(len(test)),
        n_test_excluded=int(len(excluded_test)),
        excluded_test_cycles=excluded_test,
        excluded_test_reasons=excluded_reasons,
        zero_total_test_cycles=zero_total_cycles,
        denominator_total=denom_total,
        target_unit=target_unit,
    )


def split_history(
    data: pd.DataFrame,
    fips_list: list[str] | pd.Index,
    train_end: str = SHORT_TRAIN_END,
    test_start: str = SHORT_TEST_START,
    train_start: str | None = None,
    test_end: str | None = None,
    measure: str = "week_ch",
    normalize_per_1k: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronologically split county-week panel into strictly separated train/test matrices."""
    res = split_history_with_audit(
        data=data,
        fips_list=fips_list,
        train_end=train_end,
        test_start=test_start,
        train_start=train_start,
        test_end=test_end,
        measure=measure,
        normalize_per_1k=normalize_per_1k,
        target_week=1,
    )
    return res.all_weeks_train, res.first_train, res.test


def evaluate_picks(
    picks: dict[str, list[str]],
    evaluation: pd.DataFrame,
    k: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Compute monthly and pooled held-out coverage (%) for validated k-county shortlists."""
    if not picks:
        raise ValueError("picks must contain at least one selection rule")
    if evaluation.empty:
        raise ValueError("evaluation matrix is empty")
    eligible = set(evaluation.columns.astype(str))
    total = float(evaluation.to_numpy().sum())
    if total <= 0.0:
        raise ValueError("Pooled evaluation denominator is zero")

    validated: dict[str, list[str]] = {}
    expected_k = k
    for name, ids in picks.items():
        id_list = [str(c) for c in ids]
        if not id_list:
            raise ValueError(f"Rule '{name}' selected zero counties")
        if len(set(id_list)) != len(id_list):
            raise ValueError(f"Rule '{name}' selected duplicate FIPS codes: {id_list}")
        invalid = [c for c in id_list if c not in eligible]
        if invalid:
            raise ValueError(f"Rule '{name}' selected ineligible FIPS codes: {invalid}")
        if expected_k is None:
            expected_k = len(id_list)
        elif len(id_list) != expected_k:
            raise ValueError(
                f"Rule '{name}' selected {len(id_list)} counties, expected {expected_k}"
            )
        validated[name] = id_list

    hours = pd.DataFrame(
        {name: evaluation[ids].sum(axis=1) for name, ids in validated.items()}
    )
    scores = 100.0 * hours.sum() / total
    return hours, scores


def leave_one_test_month_out(
    picks: dict[str, list[str]],
    evaluation: pd.DataFrame,
    k: int | None = None,
) -> pd.DataFrame:
    """Recompute pooled coverage (%) after omitting each scored evaluation month in turn."""
    rows = {
        month: evaluate_picks(picks, evaluation.drop(index=month), k=k)[1]
        for month in evaluation.index
    }
    return pd.DataFrame(rows).T


def capacity_sweep(
    all_train: pd.DataFrame,
    first_train: pd.DataFrame,
    test: pd.DataFrame,
    capacities: range = range(1, 6),
    include_all_rules: bool = False,
) -> pd.DataFrame:
    """Evaluate selection rules across county capacities k=1..5."""
    chooser = choose_all_rules if include_all_rules else choose_primary_lists
    rows = {}
    for k in capacities:
        picks = chooser(all_train, first_train, k=k)
        _, scores = evaluate_picks(picks, test, k=k)
        _, oracle_cov = compute_oracle(test, k=k)
        scores = scores.copy()
        if include_all_rules:
            scores["Ex-post Oracle"] = oracle_cov
        rows[k] = scores
    df = pd.DataFrame(rows).T
    df.index.name = "counties"
    return df


def annual_win_stats(
    yearly_df: pd.DataFrame,
    non_oracle_cols: list[str],
    tol: float = 1e-9,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.DataFrame]:
    """Compute tolerance-based tie-inclusive co-wins, outright wins, and split credit."""
    scores = yearly_df[non_oracle_cols]
    is_best = scores.sub(scores.max(axis=1), axis=0).abs().le(tol)
    co_wins = is_best.sum()
    n_tied = is_best.sum(axis=1)
    outright = is_best.loc[n_tied.eq(1)].sum().reindex(non_oracle_cols, fill_value=0).astype(int)
    split_credit = is_best.div(n_tied, axis=0).sum()
    if not np.isclose(float(split_credit.sum()), float(len(scores)), atol=1e-9):
        raise RuntimeError(
            f"Split win credit sum {split_credit.sum()} != number of years {len(scores)}"
        )
    return co_wins.astype(int), outright, split_credit.astype(float), is_best


def _format_counties(fips_list: list[str], county_labels: dict[str, str] | None) -> str:
    if county_labels is None:
        return " / ".join(fips_list)
    return " / ".join(county_labels.get(f, f) for f in fips_list)


def rolling_multiyear_backtest(
    weeks_multiyear: pd.DataFrame,
    fips_list: list[str] | pd.Index,
    eval_years: list[int] | None = None,
    k: int = 3,
    normalize_per_1k: pd.Series | None = None,
    cohort_label: str = "screened_15",
    county_labels: dict[str, str] | None = None,
) -> RollingBacktestResult:
    """Expanding-window five-year rolling chronological test (FY2021-FY2025)."""
    if eval_years is None:
        eval_years = [2021, 2022, 2023, 2024, 2025]

    yearly_rows = []
    monthly_frames = []
    pick_rows = []
    audit_rows = []
    ledger_rows = []

    n_scheduled_total = 0
    n_scored_total = 0
    n_excluded_total = 0
    target_unit = "customer_hours"

    for yr in eval_years:
        train_end = f"{yr - 1}-08"
        test_start = f"{yr - 1}-10"
        test_end = f"{yr}-09"
        split = split_history_with_audit(
            weeks_multiyear,
            fips_list,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            normalize_per_1k=normalize_per_1k,
            target_week=1,
        )
        target_unit = split.target_unit
        n_scheduled_total += split.n_test_scheduled
        n_scored_total += split.n_test_scored
        n_excluded_total += split.n_test_excluded

        picks = choose_all_rules(split.all_weeks_train, split.first_train, k=k)
        hours, scores = evaluate_picks(picks, split.test, k=k)
        oracle_sel, oracle_cov = compute_oracle(split.test, k=k)

        distinct_sets = {tuple(sorted(sel)) for sel in picks.values()}
        n_distinct = len(distinct_sets)

        hours_df = hours.copy()
        hours_df["Ex-post Oracle"] = split.test[oracle_sel].sum(axis=1)
        hours_df["eligible_total"] = split.test.sum(axis=1)
        hours_df["eval_year"] = f"FY{yr}"
        hours_df["target_unit"] = target_unit
        monthly_frames.append(hours_df)

        row: dict[str, object] = {
            "eval_year": f"FY{yr}",
            "train_start": split.train_start,
            "train_end": split.train_end,
            "test_start": split.test_start,
            "test_end": split.test_end,
            "n_train_scheduled": split.n_train_scheduled,
            "train_cycles": split.n_train_used,
            "n_test_scheduled": split.n_test_scheduled,
            "test_cycles": split.n_test_scored,
            "n_test_excluded": split.n_test_excluded,
            "excluded_test_cycles": ",".join(split.excluded_test_cycles),
            "eligible_total": split.denominator_total,
            "n_distinct_shortlists": n_distinct,
        }
        for name, val in scores.items():
            row[name] = float(val)
        row["Ex-post Oracle"] = float(oracle_cov)
        yearly_rows.append(row)

        max_non_oracle = float(scores.max())
        all_picks_with_oracle = {**picks, "Ex-post Oracle": oracle_sel}
        all_scores_with_oracle = {**{n: float(v) for n, v in scores.items()}, "Ex-post Oracle": float(oracle_cov)}

        for name, sel in all_picks_with_oracle.items():
            sel_sorted = sorted(sel)
            eval_burden = float(hours_df[name].sum())
            is_best_yr = (
                bool(abs(all_scores_with_oracle[name] - max_non_oracle) <= 1e-9)
                if name != "Ex-post Oracle"
                else False
            )
            pick_rows.append(
                {
                    "eval_year": f"FY{yr}",
                    "cohort": cohort_label,
                    "target_unit": target_unit,
                    "train_start": split.train_start,
                    "train_end": split.train_end,
                    "latest_train_timestamp_utc": split.latest_train_timestamp_utc,
                    "n_train_used": split.n_train_used,
                    "n_test_scheduled": split.n_test_scheduled,
                    "n_test_scored": split.n_test_scored,
                    "rule": name,
                    "k": k,
                    "selected_fips": "|".join(sel),
                    "selected_fips_sorted": "|".join(sel_sorted),
                    "selected_counties": _format_counties(sel, county_labels),
                    "selected_counties_sorted": _format_counties(sel_sorted, county_labels),
                    "eval_selected_burden": eval_burden,
                    "eval_eligible_total": split.denominator_total,
                    "eval_coverage_pct": all_scores_with_oracle[name],
                    "tied_for_best_non_oracle": is_best_yr,
                }
            )

        expected_test = pd.period_range(test_start, test_end, freq="M").astype(str)
        scored_set = set(split.test.index)
        for cyc in expected_test:
            elig = cyc in scored_set
            for name, sel in all_picks_with_oracle.items():
                ledger_rows.append(
                    {
                        "cohort": cohort_label,
                        "eval_year": f"FY{yr}",
                        "train_start": split.train_start,
                        "train_end": split.train_end,
                        "latest_train_timestamp_utc": split.latest_train_timestamp_utc,
                        "test_cycle": cyc,
                        "rule": name,
                        "k": k,
                        "selected_fips": "|".join(sel),
                        "outcome_eligible": elig,
                        "selected_burden": float(hours_df.loc[cyc, name]) if elig else np.nan,
                        "eligible_total": float(hours_df.loc[cyc, "eligible_total"]) if elig else np.nan,
                        "target_unit": target_unit,
                    }
                )

        excl_detail = "; ".join(
            f"{cyc}:{'|'.join(missing)}" for cyc, missing in split.excluded_test_reasons.items()
        )
        audit_rows.append(
            {
                "eval_year": f"FY{yr}",
                "cohort": cohort_label,
                "target_unit": target_unit,
                "train_start": split.train_start,
                "train_end": split.train_end,
                "n_train_scheduled": split.n_train_scheduled,
                "n_train_used": split.n_train_used,
                "excluded_train_cycles": ",".join(split.excluded_train_cycles),
                "n_test_scheduled": split.n_test_scheduled,
                "n_test_scored": split.n_test_scored,
                "n_test_excluded": split.n_test_excluded,
                "excluded_test_cycles": ",".join(split.excluded_test_cycles),
                "excluded_test_details": excl_detail,
                "latest_train_timestamp_utc": split.latest_train_timestamp_utc,
                "earliest_test_timestamp_utc": split.earliest_test_timestamp_utc,
                "eligible_total": split.denominator_total,
                "n_distinct_non_oracle_shortlists": n_distinct,
            }
        )

    yearly_df = pd.DataFrame(yearly_rows)
    monthly_df = pd.concat(monthly_frames)
    annual_picks_df = pd.DataFrame(pick_rows)
    fold_audit_df = pd.DataFrame(audit_rows)
    decision_ledger_df = pd.DataFrame(ledger_rows)

    rule_cols = [
        c for c in monthly_df.columns if c not in ("eligible_total", "eval_year", "target_unit")
    ]
    non_oracle = [c for c in rule_cols if c != "Ex-post Oracle"]
    pooled_total = float(monthly_df["eligible_total"].sum())
    pooled_cov = {
        c: 100.0 * float(monthly_df[c].sum()) / pooled_total for c in rule_cols
    }
    pos_mask = monthly_df["eligible_total"] > 0
    monthly_pct = (
        monthly_df.loc[pos_mask, rule_cols]
        .div(monthly_df.loc[pos_mask, "eligible_total"], axis=0)
        * 100.0
    )

    co_wins, outright_wins, split_credit, _ = annual_win_stats(yearly_df, non_oracle)

    loo_min = {}
    for c in rule_cols:
        if len(monthly_df) > 1:
            vals = []
            for idx in monthly_df.index:
                rem = monthly_df.drop(index=idx)
                rem_den = float(rem["eligible_total"].sum())
                if rem_den > 0.0:
                    vals.append(100.0 * float(rem[c].sum()) / rem_den)
            loo_min[c] = float(min(vals)) if vals else np.nan
        else:
            loo_min[c] = np.nan

    summary_rows = []
    for c in rule_cols:
        year_vals = yearly_df[c].to_numpy(dtype=float)
        is_deployable = c in non_oracle
        summary_rows.append(
            {
                "rule": c,
                "pooled_coverage_pct": pooled_cov[c],
                "mean_yearly_coverage_pct": float(np.mean(year_vals)),
                "min_yearly_coverage_pct": float(np.min(year_vals)),
                "std_yearly_coverage_pct": float(np.std(year_vals, ddof=1)) if len(year_vals) > 1 else 0.0,
                "mean_monthly_coverage_pct": float(monthly_pct[c].mean()),
                "median_monthly_coverage_pct": float(monthly_pct[c].median()),
                "loo_min_pct": loo_min[c],
                "years_co_best": int(co_wins[c]) if is_deployable else np.nan,
                "years_outright_best": int(outright_wins[c]) if is_deployable else np.nan,
                "years_split_credit": float(split_credit[c]) if is_deployable else np.nan,
                "n_scheduled": int(n_scheduled_total),
                "n_scored": int(n_scored_total),
                "n_excluded": int(n_excluded_total),
                "denominator_total": pooled_total,
                "target_unit": target_unit,
            }
        )
    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(["pooled_coverage_pct", "rule"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return RollingBacktestResult(
        yearly=yearly_df,
        monthly=monthly_df,
        summary=summary_df,
        annual_picks=annual_picks_df,
        fold_audit=fold_audit_df,
        decision_ledger=decision_ledger_df,
    )


def paired_month_deletion_sensitivity(
    weeks_multiyear: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    k: int = 3,
    eval_years: list[int] | None = None,
) -> dict[str, pd.DataFrame]:
    """Paired W1-vs-All4 sensitivity under evaluation deletion, training deletion, and joint deletion."""
    if eval_years is None:
        eval_years = [2021, 2022, 2023, 2024, 2025]

    ordered_fips = sorted(pd.Index(focus_fips).astype(str).unique())
    sub = weeks_multiyear[weeks_multiyear["fips"].isin(ordered_fips)].copy()
    all_calendar = sorted(sub["cycle"].unique())

    folds: list[tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str]]] = []
    for yr in eval_years:
        split = split_history_with_audit(
            weeks_multiyear,
            ordered_fips,
            train_end=f"{yr - 1}-08",
            test_start=f"{yr - 1}-10",
            test_end=f"{yr}-09",
        )
        base_w1 = _top_k_from_scores(split.first_train.sum(), k)
        base_all4 = _top_k_from_scores(split.all_weeks_train.sum(), k)
        folds.append(
            (f"FY{yr}", split.all_weeks_train, split.first_train, split.test, base_w1, base_all4)
        )

    train_months = sorted(set().union(*(set(a.index) for _, a, _, _, _, _ in folds)))
    test_months = sorted(set().union(*(set(e.index) for _, _, _, e, _, _ in folds)))

    baseline_delta = sum(
        float(e[pick_w1].to_numpy().sum() - e[pick_all4].to_numpy().sum())
        for _, _, _, e, pick_w1, pick_all4 in folds
    )

    def _run_trial(drop_cycle: str, mode: str) -> dict[str, object]:
        w1_num = 0.0
        all4_num = 0.0
        denom = 0.0
        n_scored = 0
        changed_w1: list[str] = []
        changed_all4: list[str] = []
        in_train = any(drop_cycle in a.index for _, a, _, _, _, _ in folds)
        in_test = any(drop_cycle in e.index for _, _, _, e, _, _ in folds)

        for fy, a, b, e, base_w1, base_all4 in folds:
            a_use = a.drop(index=drop_cycle, errors="ignore") if mode in ("train", "both") else a
            b_use = b.drop(index=drop_cycle, errors="ignore") if mode in ("train", "both") else b
            e_use = e.drop(index=drop_cycle, errors="ignore") if mode in ("test", "both") else e

            if mode == "test":
                sel_w1, sel_all4 = base_w1, base_all4
            else:
                sel_w1 = _top_k_from_scores(b_use.sum(), k)
                sel_all4 = _top_k_from_scores(a_use.sum(), k)
                if set(sel_w1) != set(base_w1):
                    changed_w1.append(fy)
                if set(sel_all4) != set(base_all4):
                    changed_all4.append(fy)

            w1_num += float(e_use[sel_w1].to_numpy().sum())
            all4_num += float(e_use[sel_all4].to_numpy().sum())
            denom += float(e_use.to_numpy().sum())
            n_scored += int(len(e_use))

        w1_pct = 100.0 * w1_num / denom
        all4_pct = 100.0 * all4_num / denom
        diff_pp = w1_pct - all4_pct
        return {
            "cycle_removed": drop_cycle,
            "mode": mode,
            "in_train": in_train,
            "in_test": in_test,
            "no_op": bool((not in_train) and (not in_test)),
            "n_scored_months": n_scored,
            "first_week_only_pct": w1_pct,
            "all_four_weeks_pct": all4_pct,
            "diff_w1_minus_all4_pp": diff_pp,
            "reversal": bool(baseline_delta * diff_pp < 0.0),
            "n_folds_changed_w1": len(changed_w1),
            "n_folds_changed_all4": len(changed_all4),
            "changed_years_w1": ",".join(changed_w1),
            "changed_years_all4": ",".join(changed_all4),
        }

    return {
        "delete_test": pd.DataFrame([_run_trial(m, "test") for m in test_months]),
        "delete_train": pd.DataFrame([_run_trial(m, "train") for m in train_months]),
        "delete_both": pd.DataFrame([_run_trial(m, "both") for m in all_calendar]),
    }


def cross_week_prediction_matrix(
    weeks_multiyear: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    mcc_series: pd.Series,
    k: int = 3,
    eval_years: list[int] | None = None,
    county_labels: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare historical cycle-week predictors on future W1 (59m) and on a common 4x4 matrix."""
    if eval_years is None:
        eval_years = [2021, 2022, 2023, 2024, 2025]

    ordered_fips = sorted(pd.Index(focus_fips).astype(str).unique())
    mcc_sub = mcc_series.reindex(ordered_fips).astype(float)
    if mcc_sub.isna().any():
        raise ValueError("Missing 2022 MCC counts for one or more focus counties")

    predictor_names = [
        "Week 1 only",
        "All four weeks",
        "Week 2 only",
        "Week 3 only",
        "County size (2022 MCC)",
        "Week 4 only",
        "Weeks 2-4 combined",
    ]

    def _predictor_scores(split: SplitAudit) -> dict[str, pd.Series]:
        w = split.train_by_week
        return {
            "Week 1 only": w[1].sum(),
            "All four weeks": split.all_weeks_train.sum(),
            "Week 2 only": w[2].sum(),
            "Week 3 only": w[3].sum(),
            "County size (2022 MCC)": mcc_sub,
            "Week 4 only": w[4].sum(),
            "Weeks 2-4 combined": (w[2] + w[3] + w[4]).sum(),
        }

    # Part 1: Future Week 1 negative controls on exact 59-month rolling test calendar
    w1_num = {p: 0.0 for p in predictor_names}
    w1_yearly: dict[str, list[float]] = {p: [] for p in predictor_names}
    w1_picks_summary: dict[str, list[str]] = {p: [] for p in predictor_names}
    w1_denom_total = 0.0
    w1_n_scored = 0

    # Part 2: Common 4-week evaluation calendar across all 4 future target weeks
    mat_num: dict[tuple[str, int], float] = {
        (p, tw): 0.0 for p in predictor_names for tw in (1, 2, 3, 4)
    }
    mat_denom = {tw: 0.0 for tw in (1, 2, 3, 4)}
    n_common_4w_months = 0

    for yr in eval_years:
        train_end = f"{yr - 1}-08"
        test_start = f"{yr - 1}-10"
        test_end = f"{yr}-09"

        splits_by_tw = {
            tw: split_history_with_audit(
                weeks_multiyear,
                ordered_fips,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
                target_week=tw,
            )
            for tw in (1, 2, 3, 4)
        }
        sp1 = splits_by_tw[1]
        pred_scores = _predictor_scores(sp1)
        picks_yr = {p: _top_k_from_scores(pred_scores[p], k) for p in predictor_names}

        w1_denom_total += sp1.denominator_total
        w1_n_scored += sp1.n_test_scored
        for p in predictor_names:
            sel = picks_yr[p]
            num = float(sp1.test[sel].to_numpy().sum())
            w1_num[p] += num
            w1_yearly[p].append(100.0 * num / sp1.denominator_total)
            w1_picks_summary[p].append(f"FY{yr}: {_format_counties(sel, county_labels)}")

        common_idx = splits_by_tw[1].test.index
        for tw in (2, 3, 4):
            common_idx = common_idx.intersection(splits_by_tw[tw].test.index)
        n_common_4w_months += int(len(common_idx))
        for tw in (1, 2, 3, 4):
            te_common = splits_by_tw[tw].test.loc[common_idx]
            mat_denom[tw] += float(te_common.to_numpy().sum())
            for p in predictor_names:
                mat_num[(p, tw)] += float(te_common[picks_yr[p]].to_numpy().sum())

    w1_rows = []
    for p in predictor_names:
        w1_rows.append(
            {
                "predictor": p,
                "future_w1_pooled_pct": 100.0 * w1_num[p] / w1_denom_total,
                "future_w1_mean_yearly_pct": float(np.mean(w1_yearly[p])),
                "n_scored_months": int(w1_n_scored),
                "denominator_total_ch": w1_denom_total,
                "annual_selections": "; ".join(w1_picks_summary[p]),
            }
        )
    w1_controls_df = (
        pd.DataFrame(w1_rows)
        .sort_values(["future_w1_pooled_pct", "predictor"], ascending=[False, True])
        .reset_index(drop=True)
    )

    mat_rows = []
    for p in predictor_names:
        vals = {tw: 100.0 * mat_num[(p, tw)] / mat_denom[tw] for tw in (1, 2, 3, 4)}
        all4_num = sum(mat_num[(p, tw)] for tw in (1, 2, 3, 4))
        all4_den = sum(mat_denom[tw] for tw in (1, 2, 3, 4))
        mat_rows.append(
            {
                "predictor": p,
                "future_w1_pct": vals[1],
                "future_w2_pct": vals[2],
                "future_w3_pct": vals[3],
                "future_w4_pct": vals[4],
                "future_all4_pooled_pct": 100.0 * all4_num / all4_den,
                "w1_minus_w234_mean_pp": vals[1] - float(np.mean([vals[2], vals[3], vals[4]])),
                "n_common_test_months": int(n_common_4w_months),
            }
        )
    matrix_4x4_df = pd.DataFrame(mat_rows)
    all4_ref = matrix_4x4_df.set_index("predictor").loc["All four weeks"]
    for tw in (1, 2, 3, 4):
        matrix_4x4_df[f"vs_all4_on_w{tw}_pp"] = (
            matrix_4x4_df[f"future_w{tw}_pct"] - float(all4_ref[f"future_w{tw}_pct"])
        )
    matrix_4x4_df["contrast_vs_all4_pp"] = matrix_4x4_df["vs_all4_on_w1_pp"] - (
        matrix_4x4_df[["vs_all4_on_w2_pp", "vs_all4_on_w3_pp", "vs_all4_on_w4_pp"]].mean(axis=1)
    )
    return w1_controls_df, matrix_4x4_df


def normalization_cross_evaluation(
    weeks_multiyear: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    mcc_series: pd.Series,
    k: int = 3,
    eval_years: list[int] | None = None,
    county_labels: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train rules under raw hours and per-1k-2022-MCC rates, then score every list on both metrics."""
    if eval_years is None:
        eval_years = [2021, 2022, 2023, 2024, 2025]

    ordered_fips = sorted(pd.Index(focus_fips).astype(str).unique())
    mcc_sub = mcc_series.reindex(ordered_fips).astype(float)
    annual_rows = []

    for yr in eval_years:
        train_end = f"{yr - 1}-08"
        test_start = f"{yr - 1}-10"
        test_end = f"{yr}-09"
        sp_raw = split_history_with_audit(
            weeks_multiyear, ordered_fips, train_end=train_end, test_start=test_start, test_end=test_end
        )
        sp_rate = split_history_with_audit(
            weeks_multiyear,
            ordered_fips,
            train_end=train_end,
            test_start=test_start,
            test_end=test_end,
            normalize_per_1k=mcc_sub,
        )
        if not sp_raw.test.index.equals(sp_rate.test.index):
            raise RuntimeError("Raw and normalized calendars unexpectedly diverged")

        for train_unit, sp in [("raw", sp_raw), ("per_1k_mcc_2022", sp_rate)]:
            picks = choose_all_rules(sp.all_weeks_train, sp.first_train, k=k)
            for rule, sel in picks.items():
                sel_sorted = sorted(sel)
                raw_num = float(sp_raw.test[sel].to_numpy().sum())
                rate_num = float(sp_rate.test[sel].to_numpy().sum())
                annual_rows.append(
                    {
                        "eval_year": f"FY{yr}",
                        "train_unit": train_unit,
                        "rule": rule,
                        "selected_fips": "|".join(sel_sorted),
                        "selected_counties": _format_counties(sel_sorted, county_labels),
                        "raw_numerator": raw_num,
                        "raw_denominator": sp_raw.denominator_total,
                        "raw_coverage_pct": 100.0 * raw_num / sp_raw.denominator_total,
                        "rate_numerator": rate_num,
                        "rate_denominator": sp_rate.denominator_total,
                        "summed_rate_coverage_pct": 100.0 * rate_num / sp_rate.denominator_total,
                        "n_scored": sp_raw.n_test_scored,
                    }
                )

    annual_df = pd.DataFrame(annual_rows)
    grouped = (
        annual_df.groupby(["train_unit", "rule"], as_index=False)
        .agg(
            raw_numerator=("raw_numerator", "sum"),
            raw_denominator=("raw_denominator", "sum"),
            rate_numerator=("rate_numerator", "sum"),
            rate_denominator=("rate_denominator", "sum"),
            n_scored=("n_scored", "sum"),
            n_distinct_annual_lists=("selected_fips", "nunique"),
        )
    )
    grouped["raw_coverage_pct"] = 100.0 * grouped["raw_numerator"] / grouped["raw_denominator"]
    grouped["summed_rate_coverage_pct"] = 100.0 * grouped["rate_numerator"] / grouped["rate_denominator"]
    grouped = grouped.sort_values(
        ["train_unit", "raw_coverage_pct", "rule"], ascending=[True, False, True]
    ).reset_index(drop=True)
    return grouped, annual_df


def common_calendar_screening_comparison(
    weeks_multiyear: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    all_fips: list[str] | pd.Index,
    k: int = 3,
    eval_years: list[int] | None = None,
) -> pd.DataFrame:
    """Compare 15-county screened vs. 29-county unscreened policies on the identical 52-month calendar."""
    if eval_years is None:
        eval_years = [2021, 2022, 2023, 2024, 2025]

    focus_sorted = sorted(pd.Index(focus_fips).astype(str).unique())
    all_sorted = sorted(pd.Index(all_fips).astype(str).unique())
    focus_set = set(focus_sorted)

    agg: dict[tuple[str, str], dict[str, float]] = {}
    n_scored_total = 0
    denom_all29_total = 0.0
    denom_focus15_total = 0.0

    for yr in eval_years:
        sp29 = split_history_with_audit(
            weeks_multiyear,
            all_sorted,
            train_end=f"{yr - 1}-08",
            test_start=f"{yr - 1}-10",
            test_end=f"{yr}-09",
        )
        n_scored_total += sp29.n_test_scored
        te29 = sp29.test
        te15 = sp29.test[focus_sorted]
        denom_all29_total += float(te29.to_numpy().sum())
        denom_focus15_total += float(te15.to_numpy().sum())

        picks_29 = choose_all_rules(sp29.all_weeks_train, sp29.first_train, k=k)
        oracle_29, _ = compute_oracle(te29, k=k)
        picks_29["Ex-post Oracle"] = oracle_29

        picks_15 = choose_all_rules(
            sp29.all_weeks_train[focus_sorted], sp29.first_train[focus_sorted], k=k
        )
        oracle_15, _ = compute_oracle(te15, k=k)
        picks_15["Ex-post Oracle"] = oracle_15

        for cohort, picks in [("screened_15", picks_15), ("unscreened_29", picks_29)]:
            for rule, sel in picks.items():
                key = (cohort, rule)
                if key not in agg:
                    agg[key] = {"all29_num": 0.0, "focus15_num": 0.0, "in_focus_count": 0.0, "folds": 0.0}
                agg[key]["all29_num"] += float(te29[sel].to_numpy().sum())
                in_focus = [f for f in sel if f in focus_set]
                agg[key]["focus15_num"] += float(te15[in_focus].to_numpy().sum()) if in_focus else 0.0
                agg[key]["in_focus_count"] += float(len(in_focus))
                agg[key]["folds"] += 1.0

    rows = []
    for (cohort, rule), d in agg.items():
        rows.append(
            {
                "candidate_pool": cohort,
                "rule": rule,
                "common_test_months": int(n_scored_total),
                "all29_coverage_pct": 100.0 * d["all29_num"] / denom_all29_total,
                "screened15_subgroup_coverage_pct": 100.0 * d["focus15_num"] / denom_focus15_total,
                "avg_selected_in_screened15": d["in_focus_count"] / d["folds"],
                "all29_denominator_ch": denom_all29_total,
                "screened15_denominator_ch": denom_focus15_total,
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(
            ["candidate_pool", "all29_coverage_pct", "rule"], ascending=[True, False, True]
        )
        .reset_index(drop=True)
    )


def common_date_calendar_controls(
    weeks_multiyear: pd.DataFrame,
    common_date_df: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    k: int = 3,
    eval_years: list[int] | None = None,
    county_labels: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare state-specific SNAP historical ranking against common-1st and common-5th calendars.

    Uses one shared complete training-month mask across all three historical calendars,
    always evaluating on the exact same 59 study-defined SNAP issuance weeks and denominator.
    """
    if eval_years is None:
        eval_years = [2021, 2022, 2023, 2024, 2025]

    ordered_fips = sorted(pd.Index(focus_fips).astype(str).unique())
    sub = weeks_multiyear[weeks_multiyear["fips"].isin(ordered_fips)].copy()
    mat = sub.pivot(index="cycle", columns=["week", "fips"], values="week_ch").sort_index()
    w_complete_4 = mat.dropna().index

    cd = common_date_df[common_date_df["fips"].isin(ordered_fips)].copy()
    cd["fips"] = cd["fips"].astype(str).str.zfill(5)

    cal_cols = {
        "common_day_1": "common_day_1_w1_ch",
        "state_schedule": "state_schedule_w1_ch",
        "common_day_5": "common_day_5_w1_ch",
    }
    pivots = {
        name: cd.pivot(index="cycle", columns="fips", values=col)
        .reindex(columns=ordered_fips)
        .sort_index()
        for name, col in cal_cols.items()
    }

    # Single shared eligible training mask across all three calendars
    shared_train_idx = w_complete_4
    for p in pivots.values():
        shared_train_idx = shared_train_idx.intersection(p.dropna().index)

    detail_rows = []
    picks_by_cal_yr: dict[tuple[str, int], list[str]] = {}
    test_frames: dict[int, pd.DataFrame] = {}

    for yr in eval_years:
        te = mat[1].reindex(columns=ordered_fips).loc[f"{yr - 1}-10" : f"{yr}-09"].dropna()
        test_frames[yr] = te
        denom_yr = float(te.to_numpy().sum())
        for cal_name, p in pivots.items():
            hist = p.loc[shared_train_idx].loc[: f"{yr - 1}-08"]
            sel = _top_k_from_scores(hist.sum(), k)
            picks_by_cal_yr[(cal_name, yr)] = sel
            num_yr = float(te[sel].to_numpy().sum())
            detail_rows.append(
                {
                    "calendar": cal_name,
                    "eval_year": f"FY{yr}",
                    "n_train_shared": int(len(hist)),
                    "n_test_scored": int(len(te)),
                    "selected_fips": "|".join(sel),
                    "selected_counties": _format_counties(sel, county_labels),
                    "selected_ch": num_yr,
                    "eligible_total_ch": denom_yr,
                    "coverage_pct": 100.0 * num_yr / denom_yr,
                }
            )

    month_rows = []
    for yr in eval_years:
        te = test_frames[yr]
        for cyc, row in te.iterrows():
            c_state = float(row[picks_by_cal_yr[("state_schedule", yr)]].sum())
            c_day1 = float(row[picks_by_cal_yr[("common_day_1", yr)]].sum())
            c_day5 = float(row[picks_by_cal_yr[("common_day_5", yr)]].sum())
            month_rows.append(
                {
                    "cycle": str(cyc),
                    "eval_year": f"FY{yr}",
                    "eligible_total_ch": float(row.sum()),
                    "state_schedule_ch": c_state,
                    "common_day_1_ch": c_day1,
                    "common_day_5_ch": c_day5,
                    "common_day_5_minus_state_ch": c_day5 - c_state,
                    "common_day_1_minus_state_ch": c_day1 - c_state,
                }
            )

    detail_df = pd.DataFrame(detail_rows)
    by_month_df = pd.DataFrame(month_rows)
    total_den = float(by_month_df["eligible_total_ch"].sum())
    no_apr = by_month_df[by_month_df["cycle"] != "2024-04"]
    den_no_apr = float(no_apr["eligible_total_ch"].sum())

    train_counts_str = "/".join(
        str(int(x))
        for x in detail_df[detail_df["calendar"] == "state_schedule"]["n_train_shared"].tolist()
    )
    state_ch_tot = float(by_month_df["state_schedule_ch"].sum())
    state_apr = float(by_month_df.loc[by_month_df["cycle"] == "2024-04", "state_schedule_ch"].sum())

    summary_rows = []
    for cal_name, label, col_m in [
        ("common_day_1", "First of month in all states", "common_day_1_ch"),
        ("state_schedule", "State SNAP schedule (RI/VT 1st, NH 5th)", "state_schedule_ch"),
        ("common_day_5", "Fifth of month in all states", "common_day_5_ch"),
    ]:
        ch_tot = float(by_month_df[col_m].sum())
        ch_no_apr = float(no_apr[col_m].sum())
        net_vs_state = ch_tot - state_ch_tot
        apr_vs_state = float(by_month_df.loc[by_month_df["cycle"] == "2024-04", col_m].sum()) - state_apr
        apr_share = (
            100.0 * apr_vs_state / net_vs_state if abs(net_vs_state) > 1e-9 else np.nan
        )
        summary_rows.append(
            {
                "calendar": cal_name,
                "description": label,
                "shared_train_counts": train_counts_str,
                "n_test_scored": int(len(by_month_df)),
                "selected_ch": ch_tot,
                "denominator_ch": total_den,
                "coverage_pct": 100.0 * ch_tot / total_den,
                "excl_2024_04_pct": 100.0 * ch_no_apr / den_no_apr,
                "net_diff_vs_state_ch": net_vs_state,
                "april_2024_diff_vs_state_ch": apr_vs_state,
                "april_2024_share_of_diff_pct": apr_share,
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    return summary_df, detail_df, by_month_df


def build_cycle_eligibility_table(
    weeks_multiyear: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    all_fips: list[str] | pd.Index,
) -> pd.DataFrame:
    """Build per-cycle eligibility audit separating 15-county vs. 29-county train and test masks."""
    f15 = sorted(pd.Index(focus_fips).astype(str).unique())
    f29 = sorted(pd.Index(all_fips).astype(str).unique())
    mat = (
        weeks_multiyear[weeks_multiyear["fips"].isin(f29)]
        .pivot(index="cycle", columns=["week", "fips"], values="week_ch")
        .sort_index()
    )
    rows = []
    for cyc in mat.index:
        def _missing(fips_sub: list[str], weeks_req: list[int]) -> list[str]:
            miss = []
            for f in fips_sub:
                if any(pd.isna(mat.loc[cyc, (w, f)]) for w in weeks_req):
                    miss.append(f)
            return miss

        m_tr15 = _missing(f15, [1, 2, 3, 4])
        m_te15 = _missing(f15, [1])
        m_tr29 = _missing(f29, [1, 2, 3, 4])
        m_te29 = _missing(f29, [1])
        rows.append(
            {
                "cycle": str(cyc),
                "train_complete_15": len(m_tr15) == 0,
                "test_complete_15": len(m_te15) == 0,
                "train_complete_29": len(m_tr29) == 0,
                "test_complete_29": len(m_te29) == 0,
                "missing_train_15_fips": "|".join(m_tr15),
                "missing_test_15_fips": "|".join(m_te15),
                "missing_train_29_fips": "|".join(m_tr29),
                "missing_test_29_fips": "|".join(m_te29),
            }
        )
    return pd.DataFrame(rows)


def _select_annual_lists_from_mask(
    mat_15: pd.DataFrame,
    train_cycles_allowed: pd.Index,
    k: int,
    eval_years: list[int],
) -> dict[tuple[int, str], tuple[list[str], int]]:
    """Pure selector: consumes ONLY allowed training cycles and 15-county history."""
    out: dict[tuple[int, str], tuple[list[str], int]] = {}
    for yr in eval_years:
        tr = mat_15.loc[mat_15.index.isin(train_cycles_allowed)].loc[: f"{yr - 1}-08"]
        fw = tr[1]
        all4 = tr[1] + tr[2] + tr[3] + tr[4]
        picks = {
            "First week only": _top_k_from_scores(fw.sum(), k),
            "All four weeks": _top_k_from_scores(all4.sum(), k),
            "Omit largest month": solve_gamma_robust_milp(fw, k=k, gamma=1).selected_fips,
        }
        for rule, sel in picks.items():
            out[(yr, rule)] = (sel, int(len(tr)))
    return out


def _score_frozen_annual_lists(
    w1_15: pd.DataFrame,
    test_cycles_allowed: pd.Index,
    frozen_picks: dict[tuple[int, str], tuple[list[str], int]],
    eval_years: list[int],
    train_pool: int,
    test_pool: int,
    county_labels: dict[str, str] | None = None,
) -> list[dict[str, object]]:
    """Pure scorer: evaluates frozen annual selections on an explicit test mask."""
    rows = []
    for yr in eval_years:
        te = w1_15.loc[w1_15.index.isin(test_cycles_allowed)].loc[f"{yr - 1}-10" : f"{yr}-09"]
        den = float(te.to_numpy().sum())
        for rule in ("First week only", "All four weeks", "Omit largest month"):
            sel, n_tr = frozen_picks[(yr, rule)]
            num = float(te[sel].to_numpy().sum())
            rows.append(
                {
                    "train_availability_pool": train_pool,
                    "test_availability_pool": test_pool,
                    "eval_year": f"FY{yr}",
                    "rule": rule,
                    "n_train": n_tr,
                    "n_test": int(len(te)),
                    "selected_fips": "|".join(sel),
                    "selected_fips_sorted": "|".join(sorted(sel)),
                    "selected_counties_sorted": _format_counties(sorted(sel), county_labels),
                    "selected_ch": num,
                    "denominator_ch": den,
                    "coverage_pct": 100.0 * num / den,
                }
            )
    return rows


def eligibility_crossover_audit(
    weeks_multiyear: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    all_fips: list[str] | pd.Index,
    k: int = 3,
    eval_years: list[int] | None = None,
    county_labels: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """2x2 crossover separating training-history availability from test-date availability.

    Always restricts candidate selection AND scoring denominator strictly to the 15 screened counties.
    """
    if eval_years is None:
        eval_years = [2021, 2022, 2023, 2024, 2025]

    f15 = sorted(pd.Index(focus_fips).astype(str).unique())
    elig = build_cycle_eligibility_table(weeks_multiyear, f15, all_fips).set_index("cycle")
    mat_15 = (
        weeks_multiyear[weeks_multiyear["fips"].isin(f15)]
        .pivot(index="cycle", columns=["week", "fips"], values="week_ch")
        .reindex(columns=pd.MultiIndex.from_product([[1, 2, 3, 4], f15]))
        .sort_index()
    )
    w1_15 = mat_15[1]

    train_masks = {
        15: elig.index[elig["train_complete_15"]],
        29: elig.index[elig["train_complete_29"]],
    }
    test_masks = {
        15: elig.index[elig["test_complete_15"]],
        29: elig.index[elig["test_complete_29"]],
    }

    # Selector runs ONLY once per training availability mask (independent of test mask)
    frozen_by_train = {
        tr_pool: _select_annual_lists_from_mask(mat_15, tr_idx, k, eval_years)
        for tr_pool, tr_idx in train_masks.items()
    }

    pick_rows = []
    for tr_pool in (15, 29):
        for te_pool in (15, 29):
            pick_rows.extend(
                _score_frozen_annual_lists(
                    w1_15,
                    test_masks[te_pool],
                    frozen_by_train[tr_pool],
                    eval_years,
                    tr_pool,
                    te_pool,
                    county_labels=county_labels,
                )
            )
    picks_df = pd.DataFrame(pick_rows)
    grouped = (
        picks_df.groupby(["train_availability_pool", "test_availability_pool", "rule"], as_index=False)
        .agg(
            n_scored=("n_test", "sum"),
            selected_ch=("selected_ch", "sum"),
            denominator_ch=("denominator_ch", "sum"),
        )
    )
    grouped["pooled_coverage_pct"] = 100.0 * grouped["selected_ch"] / grouped["denominator_ch"]
    summary_wide = (
        grouped.pivot(
            index=["train_availability_pool", "test_availability_pool", "n_scored", "denominator_ch"],
            columns="rule",
            values="pooled_coverage_pct",
        )
        .reset_index()
        .rename(
            columns={
                "First week only": "first_week_only_pct",
                "All four weeks": "all_four_weeks_pct",
                "Omit largest month": "gamma1_robust_pct",
            }
        )
    )
    summary_wide.columns.name = None
    return summary_wide, picks_df


def rolling_5yr_decision_diagnostics(
    weeks_multiyear: pd.DataFrame,
    weeks_midnight: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    k: int = 3,
    eval_years: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Headline 5-year capacity sweep (k=1..5), lookback/clock/threshold diagnostics, and 1,711 eval pairs."""
    if eval_years is None:
        eval_years = [2021, 2022, 2023, 2024, 2025]

    f15 = sorted(pd.Index(focus_fips).astype(str).unique())

    def _pivot_15(df: pd.DataFrame, field: str = "week_ch") -> pd.DataFrame:
        return (
            df[df["fips"].isin(f15)]
            .pivot(index="cycle", columns=["week", "fips"], values=field)
            .reindex(columns=pd.MultiIndex.from_product([[1, 2, 3, 4], f15]))
            .sort_index()
        )

    mat = _pivot_15(weeks_multiyear, "week_ch")
    counts = _pivot_15(weeks_multiyear, "week_n")
    mat_mid = _pivot_15(weeks_midnight, "week_ch")

    def _eval_spec(
        panel_mat: pd.DataFrame,
        k_val: int = 3,
        lookback: int | None = None,
        min_slots: int = 1,
        cnt_mat: pd.DataFrame | None = None,
        label: str = "baseline",
    ) -> tuple[dict[str, object], pd.DataFrame]:
        use_mat = panel_mat if (cnt_mat is None or min_slots <= 1) else panel_mat.where(cnt_mat >= min_slots)
        tr_all = use_mat.dropna()
        te_all = use_mat[1].dropna()

        m_rows = []
        n_trains = []
        years_diff = 0
        for yr in eval_years:
            hist = tr_all.loc[: f"{yr - 1}-08"]
            if lookback is not None:
                hist = hist.tail(lookback)
            n_trains.append(int(len(hist)))
            te = te_all.loc[f"{yr - 1}-10" : f"{yr}-09"]
            w1_sel = _top_k_from_scores(hist[1].sum(), k_val)
            all4_sel = _top_k_from_scores((hist[1] + hist[2] + hist[3] + hist[4]).sum(), k_val)
            if set(w1_sel) != set(all4_sel):
                years_diff += 1
            for cyc, row in te.iterrows():
                m_rows.append(
                    {
                        "cycle": str(cyc),
                        "eval_year": f"FY{yr}",
                        "w1_ch": float(row[w1_sel].sum()),
                        "all4_ch": float(row[all4_sel].sum()),
                        "den_ch": float(row.sum()),
                    }
                )
        mdf = pd.DataFrame(m_rows)
        den = float(mdf["den_ch"].sum())
        w1_p = 100.0 * float(mdf["w1_ch"].sum()) / den
        a4_p = 100.0 * float(mdf["all4_ch"].sum()) / den
        w1_mm = float((100.0 * mdf["w1_ch"] / mdf["den_ch"]).mean())
        a4_mm = float((100.0 * mdf["all4_ch"] / mdf["den_ch"]).mean())
        diffs = mdf["w1_ch"] - mdf["all4_ch"]
        rec = {
            "scenario": label,
            "k": int(k_val),
            "n_test_scored": int(len(mdf)),
            "train_counts": "/".join(map(str, n_trains)),
            "years_differ": int(years_diff),
            "w1_pooled_pct": w1_p,
            "all4_pooled_pct": a4_p,
            "pooled_gap_pp": w1_p - a4_p,
            "w1_mean_monthly_pct": w1_mm,
            "all4_mean_monthly_pct": a4_mm,
            "mean_monthly_gap_pp": w1_mm - a4_mm,
            "months_w1_ahead": int((diffs > 1e-9).sum()),
            "months_w1_behind": int((diffs < -1e-9).sum()),
            "months_tied": int((diffs.abs() <= 1e-9).sum()),
        }
        return rec, mdf

    # 1. Headline 5-year capacity sweep k = 1..5
    cap_rows = []
    base_monthly: pd.DataFrame | None = None
    for kv in range(1, 6):
        rec, mdf = _eval_spec(mat, k_val=kv, label=f"capacity_{kv}")
        cap_rows.append(rec)
        if kv == k:
            base_monthly = mdf
    capacity_df = pd.DataFrame(cap_rows)

    # 2. Lookback caps, midnight clock, and minimum numeric-slot threshold
    diag_rows = []
    for lb in (6, 10, 12, 18, 24, 30, 36, 42, 48):
        rec, _ = _eval_spec(mat, k_val=k, lookback=lb, label=f"lookback_last_{lb}")
        diag_rows.append(rec)
    rec_mid, _ = _eval_spec(mat_mid, k_val=k, label="midnight_anchor")
    diag_rows.append(rec_mid)
    for thr in (2, 4, 8):
        rec_thr, _ = _eval_spec(
            mat, k_val=k, min_slots=thr, cnt_mat=counts, label=f"min_{thr}_slots_per_week"
        )
        diag_rows.append(rec_thr)
    diagnostics_df = pd.DataFrame(diag_rows)

    # 3. Exhaustive pairs of evaluation months removed simultaneously with fixed annual lists
    if base_monthly is None:
        raise RuntimeError("Baseline monthly table missing for pairwise deletion audit")
    bm = base_monthly.copy()
    bm["diff_ch"] = bm["w1_ch"] - bm["all4_ch"]
    tot_diff = float(bm["diff_ch"].sum())
    tot_den = float(bm["den_ch"].sum())
    pair_rows = []
    cycles_arr = bm["cycle"].tolist()
    diff_arr = bm["diff_ch"].to_numpy(dtype=float)
    den_arr = bm["den_ch"].to_numpy(dtype=float)
    for i, j in combinations(range(len(bm)), 2):
        rem_diff = tot_diff - diff_arr[i] - diff_arr[j]
        rem_den = tot_den - den_arr[i] - den_arr[j]
        d_pp = 100.0 * rem_diff / rem_den
        pair_rows.append(
            {
                "cycle_a": cycles_arr[i],
                "cycle_b": cycles_arr[j],
                "diff_w1_minus_all4_pp": d_pp,
                "reversal": bool(tot_diff * d_pp < 0.0),
            }
        )
    paired_two_df = pd.DataFrame(pair_rows).sort_values("diff_w1_minus_all4_pp").reset_index(drop=True)
    return capacity_df, diagnostics_df, paired_two_df


def state_matched_screen_benchmark(
    weeks_multiyear: pd.DataFrame,
    ref_df: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    k: int = 3,
    eval_years: list[int] | None = None,
) -> pd.DataFrame:
    """Exhaustively benchmark all 2,059,200 state-matched 15-county screens on the 52-month calendar."""
    if eval_years is None:
        eval_years = [2021, 2022, 2023, 2024, 2025]

    ref_idx = ref_df.set_index("fips")
    all29 = sorted(ref_idx.index.astype(str).tolist())
    focus_set = set(pd.Index(focus_fips).astype(str))
    mat29 = (
        weeks_multiyear[weeks_multiyear["fips"].isin(all29)]
        .pivot(index="cycle", columns=["week", "fips"], values="week_ch")
        .reindex(columns=pd.MultiIndex.from_product([[1, 2, 3, 4], all29]))
        .sort_index()
    )

    state_counts = {
        st: sum(1 for f in focus_set if ref_idx.at[f, "state"] == st)
        for st in ("NH", "RI", "VT")
    }

    def _state_masks(state: str, take: int) -> np.ndarray:
        idx = [i for i, f in enumerate(all29) if ref_idx.at[f, "state"] == state]
        return np.array(
            [sum(1 << i for i in sel) for sel in combinations(idx, take)],
            dtype=np.int64,
        )

    nh_m = _state_masks("NH", state_counts["NH"])
    ri_m = _state_masks("RI", state_counts["RI"])
    vt_m = _state_masks("VT", state_counts["VT"])
    groups = (nh_m[:, None, None] | ri_m[None, :, None] | vt_m[None, None, :]).reshape(-1)
    actual_mask = sum(1 << all29.index(f) for f in focus_set)
    is_actual = groups == actual_mask
    if int(is_actual.sum()) != 1:
        raise RuntimeError("Actual screened cohort not found uniquely among state-matched subsets")

    prov_bit = 1 << all29.index("44007")
    has_prov = (groups & prov_bit) != 0

    rows = []
    for rule_name, use_w1 in [("First week only", True), ("All four weeks", False)]:
        num = np.zeros(len(groups), dtype=np.float64)
        den = 0.0
        for yr in eval_years:
            hist = mat29.loc[: f"{yr - 1}-08"].dropna()
            te = mat29[1].loc[f"{yr - 1}-10" : f"{yr}-09"].dropna()
            score = hist[1].sum() if use_w1 else (hist[1] + hist[2] + hist[3] + hist[4]).sum()
            ordered = _top_k_from_scores(score, len(all29))
            totals = te.sum()
            den += float(totals.sum())
            slots = np.zeros(len(groups), dtype=np.int8)
            for f in ordered:
                bit = 1 << all29.index(f)
                pick = ((groups & bit) != 0) & (slots < k)
                num += pick * float(totals[f])
                slots += pick
                if int(slots.min()) == k:
                    break

        ref_num = float(num[is_actual][0])
        for grp_label, mask in [
            ("all_same_state_counts", np.ones(len(groups), dtype=bool)),
            ("containing_providence", has_prov),
        ]:
            vals = num[mask]
            n_tot = int(len(vals))
            n_higher = int((vals > ref_num + 1e-9).sum())
            n_same = int((np.abs(vals - ref_num) <= 1e-9).sum())
            n_lower = n_tot - n_higher - n_same
            rows.append(
                {
                    "rule": rule_name,
                    "benchmark_pool": grp_label,
                    "n_groups": n_tot,
                    "actual_screen_all29_pct": 100.0 * ref_num / den,
                    "median_group_all29_pct": 100.0 * float(np.median(vals)) / den,
                    "n_higher": n_higher,
                    "n_same": n_same,
                    "n_lower": n_lower,
                    "pct_groups_higher": 100.0 * n_higher / n_tot,
                    "denominator_all29_ch": den,
                }
            )
    return pd.DataFrame(rows)


def list_stability_audit(
    weeks_multiyear: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    all_fips: list[str] | pd.Index,
    k: int = 3,
    eval_years: list[int] | None = None,
    county_labels: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure direct county-list turnover under single historical-cycle deletion and history-mask changes."""
    if eval_years is None:
        eval_years = [2021, 2022, 2023, 2024, 2025]

    f15 = sorted(pd.Index(focus_fips).astype(str).unique())
    f29 = sorted(pd.Index(all_fips).astype(str).unique())
    mat_29 = (
        weeks_multiyear[weeks_multiyear["fips"].isin(f29)]
        .pivot(index="cycle", columns=["week", "fips"], values="week_ch")
        .reindex(columns=pd.MultiIndex.from_product([[1, 2, 3, 4], f29]))
        .sort_index()
    )
    mat_15 = mat_29.reindex(columns=pd.MultiIndex.from_product([[1, 2, 3, 4], f15]))
    masks = {
        15: mat_15.dropna().index,
        29: mat_29.dropna().index,
    }
    rules = ["First week only", "All four weeks", "Omit largest month"]

    def _choose_three(tr_frame: pd.DataFrame) -> dict[str, list[str]]:
        fw = tr_frame[1]
        all4 = tr_frame[1] + tr_frame[2] + tr_frame[3] + tr_frame[4]
        return {
            "First week only": sorted(_top_k_from_scores(fw.sum(), k)),
            "All four weeks": sorted(_top_k_from_scores(all4.sum(), k)),
            "Omit largest month": sorted(solve_gamma_robust_milp(fw, k=k, gamma=1).selected_fips),
        }

    detail_rows: list[dict[str, object]] = []
    baseline_picks: dict[tuple[int, int, str], list[str]] = {}

    for pool in (15, 29):
        elig_idx = masks[pool]
        for yr in eval_years:
            fy = f"FY{yr}"
            tr = mat_15.loc[elig_idx].loc[: f"{yr - 1}-08"]
            orig = _choose_three(tr)
            for r in rules:
                baseline_picks[(pool, yr, r)] = orig[r]

            for omitted in tr.index:
                rev = _choose_three(tr.drop(index=omitted))
                for r in rules:
                    prev_set = set(orig[r])
                    repl_set = set(rev[r])
                    lost = sorted(prev_set - repl_set)
                    added = sorted(repl_set - prev_set)
                    detail_rows.append(
                        {
                            "train_availability_pool": int(pool),
                            "rule": r,
                            "eval_year": fy,
                            "omitted_cycle": str(omitted),
                            "original_fips": "|".join(orig[r]),
                            "revised_fips": "|".join(rev[r]),
                            "original_counties": _format_counties(orig[r], county_labels),
                            "revised_counties": _format_counties(rev[r], county_labels),
                            "lost_counties": _format_counties(lost, county_labels) if lost else "",
                            "added_counties": _format_counties(added, county_labels) if added else "",
                            "replacements": int(len(lost)),
                            "retained": int(len(prev_set & repl_set)),
                            "changed": bool(prev_set != repl_set),
                        }
                    )

    details_df = pd.DataFrame(detail_rows)

    cross_pool_years: dict[str, int] = {}
    cross_pool_swaps: dict[str, int] = {}
    for r in rules:
        diff_yrs = 0
        diff_swaps = 0
        for yr in eval_years:
            p15 = set(baseline_picks[(15, yr, r)])
            p29 = set(baseline_picks[(29, yr, r)])
            if p15 != p29:
                diff_yrs += 1
                diff_swaps += len(p15 - p29)
        cross_pool_years[r] = diff_yrs
        cross_pool_swaps[r] = diff_swaps

    summary_rows: list[dict[str, object]] = []
    for pool in (15, 29):
        for r in rules:
            sub = details_df[
                (details_df["train_availability_pool"] == pool) & (details_df["rule"] == r)
            ]
            n_opps = int(len(sub))
            n_changed = int(sub["changed"].sum())
            summary_rows.append(
                {
                    "train_availability_pool": int(pool),
                    "rule": r,
                    "eligible_year_deletions": n_opps,
                    "changed_lists": n_changed,
                    "pct_changed": 100.0 * n_changed / n_opps,
                    "max_replacements": int(sub["replacements"].max()),
                    "total_replacements": int(sub["replacements"].sum()),
                    "distinct_train_cycles": int(sub["omitted_cycle"].nunique()),
                    "cycles_changing_any_year": int(
                        sub.loc[sub["changed"], "omitted_cycle"].nunique()
                    ),
                    "years_changed_vs_other_pool": int(cross_pool_years[r]),
                    "total_swaps_vs_other_pool": int(cross_pool_swaps[r]),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, details_df


def eligibility_crossover_event_sensitivity(
    weeks_multiyear: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    all_fips: list[str] | pd.Index,
    k: int = 3,
    eval_years: list[int] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare all 10 rules under 15- vs. 29-county history masks and decompose the Gamma=1 gain by event."""
    if eval_years is None:
        eval_years = [2021, 2022, 2023, 2024, 2025]

    if (not eval_years or len(set(eval_years)) != len(eval_years)
            or not set(eval_years).issubset(range(2021, 2026))):
        raise ValueError("eval_years must be a nonempty subset of FY2021–FY2025 without duplicates")

    f15 = sorted(pd.Index(focus_fips).astype(str).unique())
    f29 = sorted(pd.Index(all_fips).astype(str).unique())
    mat_29 = (
        weeks_multiyear[weeks_multiyear["fips"].isin(f29)]
        .pivot(index="cycle", columns=["week", "fips"], values="week_ch")
        .reindex(columns=pd.MultiIndex.from_product([[1, 2, 3, 4], f29]))
        .sort_index()
    )
    mat_15 = mat_29.reindex(columns=pd.MultiIndex.from_product([[1, 2, 3, 4], f15]))
    masks = {
        15: mat_15.dropna().index,
        29: mat_29.dropna().index,
    }
    w1_test_all = mat_15[1].dropna()

    monthly_rows: list[dict[str, object]] = []
    annual_sets: dict[tuple[int, int, str], str] = {}

    for pool in (15, 29):
        for yr in eval_years:
            hist = mat_15.loc[masks[pool]].loc[: f"{yr - 1}-08"]
            te = w1_test_all.loc[f"{yr - 1}-10" : f"{yr}-09"]
            all4_tr = hist[1] + hist[2] + hist[3] + hist[4]
            picks = choose_all_rules(all4_tr, hist[1], k=k)
            for rule, sel in picks.items():
                sel_sorted = sorted(sel)
                annual_sets[(pool, yr, rule)] = "|".join(sel_sorted)
                for cyc, row in te.iterrows():
                    monthly_rows.append(
                        {
                            "train_availability_pool": int(pool),
                            "eval_year": f"FY{yr}",
                            "cycle": str(cyc),
                            "rule": rule,
                            "captured_ch": float(row[sel_sorted].sum()),
                            "denominator_ch": float(row.sum()),
                        }
                    )

    mdf = pd.DataFrame(monthly_rows)
    all_rules_list = sorted(mdf["rule"].unique())

    # Part 1: All 10 deployable rules compared on identical 59 scored months
    agg = (
        mdf.groupby(["rule", "train_availability_pool"], as_index=False)
        .agg(
            n_scored=("cycle", "size"),
            captured_ch=("captured_ch", "sum"),
            denominator_ch=("denominator_ch", "sum"),
        )
    )
    piv_ch = agg.pivot(index="rule", columns="train_availability_pool", values="captured_ch")
    piv_den = agg.pivot(index="rule", columns="train_availability_pool", values="denominator_ch")
    piv_n = agg.pivot(index="rule", columns="train_availability_pool", values="n_scored")

    all_rules_rows: list[dict[str, object]] = []
    for r in all_rules_list:
        den = float(piv_den.at[r, 15])
        ch15 = float(piv_ch.at[r, 15])
        ch29 = float(piv_ch.at[r, 29])
        p15 = 100.0 * ch15 / den
        p29 = 100.0 * ch29 / den
        yrs_diff = sum(
            1 for yr in eval_years if annual_sets[(15, yr, r)] != annual_sets[(29, yr, r)]
        )
        all_rules_rows.append(
            {
                "rule": r,
                "n_scored": int(piv_n.at[r, 15]),
                "denominator_ch": den,
                "original_15_ch": ch15,
                "strict_29_ch": ch29,
                "net_diff_ch": ch29 - ch15,
                "original_15_pct": p15,
                "strict_29_pct": p29,
                "strict_minus_original_pp": p29 - p15,
                "years_with_different_list": int(yrs_diff),
            }
        )
    all_rules_df = pd.DataFrame(all_rules_rows)
    all_rules_df["rank_original_15"] = (
        all_rules_df["original_15_pct"].rank(ascending=False, method="min").astype(int)
    )
    all_rules_df["rank_strict_29"] = (
        all_rules_df["strict_29_pct"].rank(ascending=False, method="min").astype(int)
    )
    all_rules_df = all_rules_df.sort_values(
        ["strict_29_pct", "rule"], ascending=[False, True]
    ).reset_index(drop=True)

    # Part 2: Event concentration (none, 2024-04, 2020-12, both) for the 3 primary rules
    focus_rules = ["First week only", "All four weeks", "Omit largest month"]
    event_rows: list[dict[str, object]] = []
    # These cycles are post-hoc diagnostics for the published study.
    # A subset run should only report omissions it can actually score.
    available = set(mdf["cycle"])
    events = [m for m in ("2024-04", "2020-12") if m in available]
    omissions = [list(group) for n in range(len(events) + 1)
                 for group in combinations(events, n)]
    for r in focus_rules:
        sub = mdf[mdf["rule"] == r]
        cap_piv = sub.pivot(index="cycle", columns="train_availability_pool", values="captured_ch")
        den_ser = sub[sub["train_availability_pool"] == 15].set_index("cycle")["denominator_ch"]
        for omit in omissions:
            rem_cap = cap_piv.drop(index=omit)
            rem_den = den_ser.drop(index=omit)
            d_sum = float(rem_den.sum())
            c15 = float(rem_cap[15].sum())
            c29 = float(rem_cap[29].sum())
            p15 = 100.0 * c15 / d_sum
            p29 = 100.0 * c29 / d_sum
            event_rows.append(
                {
                    "rule": r,
                    "omitted_cycles": "|".join(omit) if omit else "none",
                    "n_scored_remaining": int(len(rem_den)),
                    "denominator_ch": d_sum,
                    "original_15_ch": c15,
                    "strict_29_ch": c29,
                    "net_diff_ch": c29 - c15,
                    "original_15_pct": p15,
                    "strict_29_pct": p29,
                    "strict_minus_original_pp": p29 - p15,
                }
            )
    event_sens_df = pd.DataFrame(event_rows)

    # Part 3: All 1,711 evaluation-cycle pairs for strict-minus-original Gamma=1 (lists held fixed)
    g1 = mdf[mdf["rule"] == "Omit largest month"]
    g_piv = g1.pivot(index="cycle", columns="train_availability_pool", values="captured_ch").sort_index()
    g_den = g1[g1["train_availability_pool"] == 15].set_index("cycle")["denominator_ch"].reindex(g_piv.index)
    cycles_arr = g_piv.index.tolist()
    c15_arr = g_piv[15].to_numpy(dtype=float)
    c29_arr = g_piv[29].to_numpy(dtype=float)
    den_arr = g_den.to_numpy(dtype=float)
    tot_15 = float(c15_arr.sum())
    tot_29 = float(c29_arr.sum())
    tot_den = float(den_arr.sum())

    # Strict history can trail on a subset of years. A tie is not a reversal.
    baseline_delta = tot_29 - tot_15
    pair_rows: list[dict[str, object]] = []
    for i, j in combinations(range(len(cycles_arr)), 2):
        rem_den = tot_den - den_arr[i] - den_arr[j]
        p15 = 100.0 * (tot_15 - c15_arr[i] - c15_arr[j]) / rem_den
        p29 = 100.0 * (tot_29 - c29_arr[i] - c29_arr[j]) / rem_den
        diff_pp = p29 - p15
        pair_rows.append(
            {
                "cycle_a": cycles_arr[i],
                "cycle_b": cycles_arr[j],
                "original_15_pct": p15,
                "strict_29_pct": p29,
                "strict_minus_original_pp": diff_pp,
                "reversal": bool(baseline_delta * diff_pp < 0.0),
            }
        )
    gamma1_pairs_df = (
        pd.DataFrame(pair_rows)
        .sort_values(["strict_minus_original_pp", "cycle_a", "cycle_b"])
        .reset_index(drop=True)
    )
    return all_rules_df, event_sens_df, gamma1_pairs_df


def shared_mask_calendar_comparison(
    weeks_multiyear: pd.DataFrame,
    common_date_df: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    k: int = 3,
    eval_years: list[int] | None = None,
) -> pd.DataFrame:
    """Compare nonoverlapping week predictors on both the original (10/19/28/38/48) and shared (10/17/26/36/46) masks."""
    if eval_years is None:
        eval_years = [2021, 2022, 2023, 2024, 2025]

    f15 = sorted(pd.Index(focus_fips).astype(str).unique())
    mat_15 = (
        weeks_multiyear[weeks_multiyear["fips"].isin(f15)]
        .pivot(index="cycle", columns=["week", "fips"], values="week_ch")
        .reindex(columns=pd.MultiIndex.from_product([[1, 2, 3, 4], f15]))
        .sort_index()
    )
    cd = common_date_df[common_date_df["fips"].isin(f15)].copy()
    cd["fips"] = cd["fips"].astype(str).str.zfill(5)
    windows = cd.pivot(index="cycle", columns="fips")

    orig_mask = mat_15.dropna().index
    shared_mask = orig_mask.intersection(windows.dropna().index)

    rows: list[dict[str, object]] = []
    for mask_name, eligible in [("original", orig_mask), ("shared", shared_mask)]:
        by_pred: dict[str, dict[str, object]] = {}
        for yr in eval_years:
            tr = mat_15.loc[eligible].loc[: f"{yr - 1}-08"]
            te = mat_15[1].loc[f"{yr - 1}-10" : f"{yr}-09"].dropna()
            preds: dict[str, pd.Series] = {f"Week {w}": tr[w].sum() for w in (1, 2, 3, 4)}
            preds["Weeks 2-4"] = preds["Week 2"] + preds["Week 3"] + preds["Week 4"]
            preds["All four"] = preds["Week 1"] + preds["Weeks 2-4"]
            if mask_name == "shared":
                preds["Day 1 everywhere"] = (
                    windows["common_day_1_w1_ch"].reindex(columns=f15).loc[tr.index].sum()
                )
                preds["Day 5 everywhere"] = (
                    windows["common_day_5_w1_ch"].reindex(columns=f15).loc[tr.index].sum()
                )
            for name, scores in preds.items():
                sel = _top_k_from_scores(scores, k)
                entry = by_pred.setdefault(
                    name, {"train_counts": [], "n_scored": 0, "captured_ch": 0.0, "denominator_ch": 0.0}
                )
                entry["train_counts"].append(int(len(tr)))  # type: ignore[union-attr]
                entry["n_scored"] = int(entry["n_scored"]) + int(len(te))
                entry["captured_ch"] = float(entry["captured_ch"]) + float(te[sel].to_numpy().sum())
                entry["denominator_ch"] = float(entry["denominator_ch"]) + float(te.to_numpy().sum())

        for name, entry in by_pred.items():
            cap = float(entry["captured_ch"])
            den = float(entry["denominator_ch"])
            rows.append(
                {
                    "mask": mask_name,
                    "predictor": name,
                    "train_counts": "/".join(map(str, entry["train_counts"])),  # type: ignore[arg-type]
                    "n_scored": int(entry["n_scored"]),
                    "captured_ch": cap,
                    "denominator_ch": den,
                    "coverage_pct": 100.0 * cap / den,
                }
            )

    return (
        pd.DataFrame(rows)
        .sort_values(["mask", "coverage_pct", "predictor"], ascending=[True, False, True])
        .reset_index(drop=True)
    )
