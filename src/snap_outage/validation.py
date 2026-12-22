"""Phase 3B: Chronological validation, paired sensitivity audits, and cross-week benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from snap_outage.config import SHORT_TEST_START, SHORT_TRAIN_END
from snap_outage.optimization import (
    _top_k_from_scores,
    choose_all_rules,
    choose_primary_lists,
    compute_oracle,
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
            "n_scored_months": n_scored,
            "first_week_only_pct": w1_pct,
            "all_four_weeks_pct": all4_pct,
            "diff_w1_minus_all4_pp": diff_pp,
            "reversal": bool(diff_pp < 0.0),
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
