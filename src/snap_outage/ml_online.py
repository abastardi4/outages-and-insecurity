"""Phase 4: Dynamic Monthly Machine Learning, Tie Diagnostics, and Online Learning (Hedge).

Implements:
1. Two-year monthly updating comparison (Last three first weeks vs. shallow Decision Tree
   across Oct 2024 - Sep 2025, 10-month training history), with explicit tie auditing.
2. Expanding-window causal monthly ML benchmark across Oct 2020 - Sep 2025 (60 scheduled
   months, 59 evaluable months after excluding incomplete target months without zero-filling),
   comparing both log1p(y) and raw y targets, auditing county tie-breaking sensitivity, and
   including a direct Prior-W1-Mean-Only ablation baseline.
3. Deterministic online policy selection via Hedge multiplicative weights (Top-Expert under
   an explicit configurable priority order and Weighted County Vote), separating exact expert-
   weight ties from county cutoff ties, auditing all 720 priority orders, and reporting both
   tied-leader equal averaging and the full weighted-average expert payout diagnostic.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from snap_outage.optimization import solve_cvar_milp, solve_gamma_robust_milp

HEDGE_DEFAULT_EXPERTS: list[str] = [
    "Expanding All-4-Weeks",
    "Expanding W1 Only",
    "Expanding Gamma-1 Robust",
    "Expanding CVaR-50%",
    "Last 3 First Weeks",
    "Expanding Log-W1",
]
WEIGHT_TIE_TOL: float = 1e-12


@dataclass(frozen=True)
class TieAuditResult:
    """Shortlist selection and exact county-cutoff tie diagnostics for one decision month."""

    selected_fips: list[str]
    score_cutoff: float
    n_tied_at_cutoff: int
    slots_remaining: int
    split_tie: bool
    tie_policy: str
    selected_ch: float
    tie_averaged_ch: float


@dataclass(frozen=True)
class HedgeExpertTieResult:
    """Exact expert-weight tie resolution for Hedge Top-Expert using one tolerance."""

    chosen_expert: str
    chosen_fips: list[str]
    max_weight: float
    n_top_experts: int
    n_distinct_top_lists: int
    expert_split_tie: bool
    tied_experts: list[str]
    chosen_ch: float
    mean_top_expert_ch: float


@dataclass(frozen=True)
class ExpandingMLOnlineResult:
    """Complete outputs from the expanding-window monthly ML and online Hedge study."""

    monthly: pd.DataFrame
    summary: pd.DataFrame
    hedge_weights: pd.DataFrame
    hedge_tie_orders: pd.DataFrame
    tie_sensitivity: pd.DataFrame
    tree_ablation: pd.DataFrame
    decision_ledger: pd.DataFrame
    county_scores: pd.DataFrame


def select_hedge_top_expert(
    weights: np.ndarray,
    expert_names: list[str],
    expert_picks: dict[str, list[str]],
    actual: pd.Series | None = None,
    expert_priority: list[str] | None = None,
    tol: float = WEIGHT_TIE_TOL,
) -> HedgeExpertTieResult:
    """Resolve Hedge Top-Expert ties using one consistent tolerance and explicit priority order."""
    w = np.asarray(weights, dtype=float)
    if len(w) != len(expert_names) or len(w) == 0:
        raise ValueError("weights and expert_names must be non-empty and equal length")
    priority = list(expert_priority) if expert_priority is not None else list(expert_names)
    if set(priority) != set(expert_names) or len(priority) != len(expert_names):
        raise ValueError("expert_priority must be a permutation of expert_names")
    rank_map = {name: idx for idx, name in enumerate(priority)}

    max_w = float(np.max(w))
    tied_indices = [i for i, val in enumerate(w) if abs(float(val) - max_w) <= tol]
    tied_names = [expert_names[i] for i in tied_indices]
    distinct_lists = {tuple(sorted(expert_picks[name])) for name in tied_names}
    chosen_name = min(tied_names, key=lambda name: rank_map[name])
    chosen_fips = list(expert_picks[chosen_name])

    chosen_ch = np.nan
    mean_top_ch = np.nan
    if actual is not None and actual.notna().all():
        chosen_ch = float(actual[chosen_fips].sum())
        mean_top_ch = float(np.mean([float(actual[expert_picks[name]].sum()) for name in tied_names]))

    return HedgeExpertTieResult(
        chosen_expert=chosen_name,
        chosen_fips=chosen_fips,
        max_weight=max_w,
        n_top_experts=len(tied_names),
        n_distinct_top_lists=len(distinct_lists),
        expert_split_tie=len(distinct_lists) > 1,
        tied_experts=tied_names,
        chosen_ch=chosen_ch,
        mean_top_expert_ch=mean_top_ch,
    )


def rank_with_tie_audit(
    scores: pd.Series,
    k: int,
    actual: pd.Series | None = None,
    secondary: pd.Series | None = None,
    tie_policy: str = "ascending_fips",
) -> TieAuditResult:
    """Rank counties by `scores` with explicit tie-policy resolution and analytical tie averaging."""
    idx = scores.index.astype(str)
    s = pd.Series(scores.to_numpy(dtype=float), index=idx)
    if not np.isfinite(s.to_numpy()).all():
        raise ValueError("Model scores contain NaN or infinite values")
    if not (1 <= k <= len(s)):
        raise ValueError(f"k={k} out of range for {len(s)} counties")

    cutoff = float(s.nlargest(k).iloc[-1])
    above = s > cutoff
    tied = s == cutoff
    n_above = int(above.sum())
    n_tied = int(tied.sum())
    remaining = k - n_above
    split_tie = remaining < n_tied

    frame = pd.DataFrame({"score": s, "fips_tie": idx})
    if tie_policy == "ascending_fips":
        chosen = frame.sort_values(["score", "fips_tie"], ascending=[False, True]).head(k)["fips_tie"].tolist()
    elif tie_policy == "descending_fips":
        chosen = frame.sort_values(["score", "fips_tie"], ascending=[False, False]).head(k)["fips_tie"].tolist()
    elif tie_policy in ("prior_w1_mean", "last3_w1_sum"):
        if secondary is None:
            raise ValueError(f"secondary Series is required for tie_policy='{tie_policy}'")
        sec = pd.Series(secondary.reindex(idx).to_numpy(dtype=float), index=idx)
        if not np.isfinite(sec.to_numpy()).all():
            raise ValueError(f"secondary scores for '{tie_policy}' contain NaN or inf")
        frame["secondary"] = sec
        chosen = (
            frame.sort_values(["score", "secondary", "fips_tie"], ascending=[False, False, True])
            .head(k)["fips_tie"]
            .tolist()
        )
    else:
        raise ValueError(f"Unknown tie_policy: {tie_policy}")

    selected_ch = np.nan
    tie_avg_ch = np.nan
    if actual is not None:
        act = pd.Series(actual.reindex(idx).to_numpy(dtype=float), index=idx)
        if act.notna().all():
            selected_ch = float(act.loc[chosen].sum())
            tie_avg_ch = float(act.loc[above].sum() + remaining * act.loc[tied].mean())

    return TieAuditResult(
        selected_fips=chosen,
        score_cutoff=cutoff,
        n_tied_at_cutoff=n_tied,
        slots_remaining=int(remaining),
        split_tie=bool(split_tie),
        tie_policy=tie_policy,
        selected_ch=selected_ch,
        tie_averaged_ch=tie_avg_ch,
    )


def run_fy2025_monthly_ml(
    weeks: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    train_cycles: pd.Index,
    test: pd.DataFrame,
    k: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate monthly priority updates on FY2025 (10-month training history, Oct 2024 - Sep 2025)."""
    ordered_fips = sorted(pd.Index(focus_fips).astype(str).unique())
    past = (
        weeks[(weeks["week"] == 1) & weeks["fips"].isin(ordered_fips)]
        .pivot(index="cycle", columns="fips", values="week_ch")
        .reindex(columns=ordered_fips)
        .sort_index()
    )
    if not past.notna().all().all():
        raise ValueError("Missing week-1 observations in two-year focus panel")
    past.index = pd.PeriodIndex(past.index, freq="M")

    def features(month: str) -> pd.DataFrame:
        target = pd.Period(month, freq="M")
        prior = past.loc[target - 3 : target - 1]
        if len(prior) != 3 or not (prior.index.max() < target):
            raise ValueError(f"Expected 3 strictly prior months before {month}")
        return pd.DataFrame(
            {
                "previous": prior.iloc[-1],
                "last_three": prior.sum(),
                "largest": prior.max(),
            }
        )

    learning_months = list(train_cycles)[3:]
    X = pd.concat([features(m) for m in learning_months], keys=learning_months)
    y = pd.concat(
        [past.loc[pd.Period(m, freq="M")] for m in learning_months], keys=learning_months
    )
    if not X.index.equals(y.index):
        raise ValueError("Feature/target index alignment failure in FY2025 monthly ML")

    tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=10, random_state=0)
    tree.fit(X, np.log1p(y))

    rows = []
    for month in test.index:
        x = features(month)
        actual_row = test.loc[month, ordered_fips]
        scores = pd.Series(tree.predict(x), index=x.index)
        recent_res = rank_with_tie_audit(
            x["last_three"], k=k, actual=actual_row, tie_policy="ascending_fips"
        )
        learned_res = rank_with_tie_audit(
            scores,
            k=k,
            actual=actual_row,
            secondary=x["last_three"],
            tie_policy="last3_w1_sum",
        )
        rows.append(
            {
                "cycle": month,
                "Last three first weeks": recent_res.selected_ch,
                "Decision tree": learned_res.selected_ch,
                "Decision tree (tie-averaged)": learned_res.tie_averaged_ch,
                "tree_split_tie": learned_res.split_tie,
                "tree_n_tied": learned_res.n_tied_at_cutoff,
                "recent_fips": "|".join(recent_res.selected_fips),
                "tree_fips": "|".join(learned_res.selected_fips),
                "eligible_total": float(actual_row.sum()),
            }
        )

    monthly = pd.DataFrame(rows).set_index("cycle")
    total_all = float(monthly["eligible_total"].sum())
    no_jul = monthly.drop(index="2025-07") if "2025-07" in monthly.index else monthly
    total_no_jul = float(no_jul["eligible_total"].sum())

    summary_rows = []
    for col, tie_pol, split_cnt in [
        ("Last three first weeks", "ascending_fips", 0),
        ("Decision tree", "last3_w1_sum", int(monthly["tree_split_tie"].sum())),
        ("Decision tree (tie-averaged)", "analytical_equal_tie_avg", int(monthly["tree_split_tie"].sum())),
    ]:
        comp_col = "Decision tree" if col == "Last three first weeks" else "Last three first weeks"
        summary_rows.append(
            {
                "method": col,
                "tie_policy": tie_pol,
                "test_pct": 100.0 * float(monthly[col].sum()) / total_all,
                "excl_2025_07_pct": 100.0 * float(no_jul[col].sum()) / total_no_jul,
                "strict_monthly_wins_vs_comp": int((monthly[col] > monthly[comp_col]).sum()),
                "ties_vs_comp": int((monthly[col] == monthly[comp_col]).sum()),
                "n_split_ties": split_cnt,
            }
        )
    return monthly, pd.DataFrame(summary_rows)


def _causal_month_features(
    w1_panel: pd.DataFrame,
    all4_panel: pd.DataFrame,
    target_period: pd.Period,
) -> pd.DataFrame:
    """Build strictly leak-free features on the original monthly grid without zero-filling missingness."""
    p_w1_recent = w1_panel.loc[target_period - 3 : target_period - 1]
    p_w1_hist = w1_panel.loc[: target_period - 1]
    p_all4_hist = all4_panel.loc[: target_period - 2]
    p_all4_recent = all4_panel.loc[target_period - 4 : target_period - 2]

    if len(p_w1_recent) != 3 or not (p_w1_recent.index.max() < target_period):
        raise ValueError(f"Expected 3 calendar months prior to {target_period}")
    if len(p_all4_recent) < 1 or not (p_all4_recent.index.max() <= target_period - 2):
        raise ValueError(f"All-4-week lag window violates causality for {target_period}")

    month_num = target_period.month
    sin_m = float(np.sin(2.0 * np.pi * month_num / 12.0))
    cos_m = float(np.cos(2.0 * np.pi * month_num / 12.0))

    same_cal = p_w1_hist[p_w1_hist.index.month == month_num]
    hist_w1_mean = p_w1_hist.mean()
    same_cal_mean = same_cal.mean().fillna(hist_w1_mean) if len(same_cal) > 0 else hist_w1_mean

    prev_w1 = p_w1_hist.ffill().iloc[-1]
    prev_w1_missing = p_w1_recent.iloc[-1].isna().astype(float)
    last3_w1_n_obs = p_w1_recent.notna().sum().astype(float)
    last3_w1_sum = p_w1_recent.sum(min_count=1).fillna(hist_w1_mean)
    last3_w1_max = p_w1_recent.max().fillna(hist_w1_mean)
    last3_all4_sum = p_all4_recent.sum(min_count=1).fillna(p_all4_hist.mean())

    feats = pd.DataFrame(
        {
            "prev_w1": prev_w1,
            "prev_w1_missing": prev_w1_missing,
            "last3_w1_sum": last3_w1_sum,
            "last3_w1_n_obs": last3_w1_n_obs,
            "last3_w1_max": last3_w1_max,
            "hist_w1_mean": hist_w1_mean,
            "hist_w1_median": p_w1_hist.median(),
            "hist_w1_log_mean": np.log1p(p_w1_hist).mean(),
            "hist_all4_mean": p_all4_hist.mean(),
            "last3_all4_sum": last3_all4_sum,
            "same_month_w1_mean": same_cal_mean,
            "sin_month": sin_m,
            "cos_month": cos_m,
        }
    )
    if not np.isfinite(feats.to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite causal features for {target_period}")
    return feats


def _build_ml_models() -> dict[str, object]:
    """Instantiate the four scikit-learn regressors with fixed seeds."""
    return {
        "Decision Tree": DecisionTreeRegressor(
            max_depth=3, min_samples_leaf=15, random_state=42
        ),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=4, min_samples_leaf=10, random_state=42
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=60, max_depth=2, learning_rate=0.05, random_state=42
        ),
    }


def evaluate_hedge_priority_orders(
    monthly_df: pd.DataFrame,
    hedge_weights_df: pd.DataFrame,
    expert_names: list[str] = HEDGE_DEFAULT_EXPERTS,
    tol: float = WEIGHT_TIE_TOL,
) -> pd.DataFrame:
    """Enumerate all 720 fixed expert priority orders for exact Hedge weight ties."""
    scored = monthly_df[monthly_df["outcome_eligible"]].copy()
    w_scored = hedge_weights_df.loc[scored.index, expert_names].to_numpy(dtype=float)
    pay_mat = scored[expert_names].to_numpy(dtype=float)
    den = float(scored["eligible_total"].sum())

    orders = np.array(list(itertools.permutations(range(len(expert_names)))), dtype=np.int8)
    cum = np.zeros(len(orders), dtype=np.float64)
    follow_w1 = np.zeros(len(orders), dtype=np.int32)
    w1_idx = expert_names.index("Expanding W1 Only")

    for t in range(len(scored)):
        wt = w_scored[t]
        max_w = float(wt.max())
        tied_ids = np.flatnonzero(np.abs(wt - max_w) <= tol)
        first_pos = np.isin(orders, tied_ids).argmax(axis=1)
        chosen = orders[np.arange(len(orders)), first_pos]
        cum += pay_mat[t, chosen]
        follow_w1 += (chosen == w1_idx).astype(np.int32)

    rows = [
        {
            "priority_indices": "|".join(map(str, order)),
            "priority_first_expert": expert_names[int(order[0])],
            "pooled_coverage_pct": 100.0 * float(tot) / den,
            "months_choosing_w1": int(cnt),
        }
        for order, tot, cnt in zip(orders, cum, follow_w1)
    ]
    return (
        pd.DataFrame(rows)
        .sort_values(["pooled_coverage_pct", "priority_indices"], ascending=[False, True])
        .reset_index(drop=True)
    )


def run_expanding_ml_and_online_learning(
    weeks_multiyear: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    eval_start: str = "2020-10",
    eval_end: str = "2025-09",
    k: int = 3,
    eta: float = 2.0,
    expert_priority: list[str] | None = None,
) -> ExpandingMLOnlineResult:
    """Run expanding-window monthly ML (log1p & raw targets, tie/ablation audits) and Hedge."""
    ordered_fips = sorted(pd.Index(focus_fips).astype(str).unique())
    sub = weeks_multiyear[weeks_multiyear["fips"].isin(ordered_fips)].copy()

    full_calendar = pd.period_range(sub["cycle"].min(), sub["cycle"].max(), freq="M")
    w1_panel = (
        sub[sub["week"] == 1]
        .pivot(index="cycle", columns="fips", values="week_ch")
        .reindex(index=full_calendar.astype(str), columns=ordered_fips)
    )
    w_all = sub.pivot(index="cycle", columns=["week", "fips"], values="week_ch").reindex(
        index=full_calendar.astype(str),
        columns=pd.MultiIndex.from_product([[1, 2, 3, 4], ordered_fips]),
    )
    all4_panel = w_all[1] + w_all[2] + w_all[3] + w_all[4]

    w1_panel.index = full_calendar
    all4_panel.index = full_calendar
    complete_target = w1_panel.notna().all(axis=1)

    eval_periods = list(pd.period_range(eval_start, eval_end, freq="M"))
    if not eval_periods:
        raise ValueError(f"Empty evaluation range {eval_start}..{eval_end}")

    feat_cache: dict[pd.Period, pd.DataFrame] = {
        p: _causal_month_features(w1_panel, all4_panel, p) for p in full_calendar[4:]
    }

    hedge_experts = list(HEDGE_DEFAULT_EXPERTS)
    priority_order = list(expert_priority) if expert_priority is not None else list(hedge_experts)
    weights = np.ones(len(hedge_experts), dtype=float) / len(hedge_experts)

    hedge_weight_records = []
    monthly_rows = []
    ledger_rows = []
    county_score_rows = []
    tie_records: list[dict[str, object]] = []
    ablation_records: list[dict[str, object]] = []

    for target in eval_periods:
        # Step 1: Make ALL decisions strictly from prior history BEFORE inspecting target outcome
        hist_w1 = w1_panel.loc[: target - 1].dropna()
        hist_all4 = all4_panel.loc[: target - 2].dropna()
        x_now = feat_cache[target].copy()
        prior_w1_mean = x_now["hist_w1_mean"]

        prior_mean_pick = rank_with_tie_audit(
            prior_w1_mean, k=k, tie_policy="ascending_fips"
        ).selected_fips

        expert_scores: dict[str, pd.Series | None] = {
            "Expanding All-4-Weeks": hist_all4.sum(),
            "Expanding W1 Only": hist_w1.sum(),
            "Expanding Gamma-1 Robust": None,
            "Expanding CVaR-50%": None,
            "Last 3 First Weeks": x_now["last3_w1_sum"],
            "Expanding Log-W1": np.log1p(hist_w1).sum(),
        }
        expert_picks: dict[str, list[str]] = {
            "Expanding All-4-Weeks": rank_with_tie_audit(
                hist_all4.sum(), k=k, tie_policy="ascending_fips"
            ).selected_fips,
            "Expanding W1 Only": rank_with_tie_audit(
                hist_w1.sum(), k=k, tie_policy="ascending_fips"
            ).selected_fips,
            "Expanding Gamma-1 Robust": solve_gamma_robust_milp(
                hist_w1, k=k, gamma=1
            ).selected_fips,
            "Expanding CVaR-50%": solve_cvar_milp(
                hist_w1, k=k, alpha=0.50
            ).selected_fips,
            "Last 3 First Weeks": rank_with_tie_audit(
                x_now["last3_w1_sum"], k=k, tie_policy="ascending_fips"
            ).selected_fips,
            "Expanding Log-W1": rank_with_tie_audit(
                np.log1p(hist_w1).sum(), k=k, tie_policy="ascending_fips"
            ).selected_fips,
        }

        vote_scores = pd.Series(0.0, index=ordered_fips)
        for w_e, name in zip(weights, hedge_experts):
            for f in expert_picks[name]:
                vote_scores[f] += float(w_e)

        # Fit supervised ML models ONLY on complete prior target months (< target)
        train_periods = [p for p in feat_cache if p < target and bool(complete_target.loc[p])]
        X_tr = pd.concat([feat_cache[p] for p in train_periods], keys=train_periods)
        y_tr_raw = pd.concat([w1_panel.loc[p] for p in train_periods], keys=train_periods)
        if y_tr_raw.isna().any():
            raise RuntimeError(f"NaN leaked into supervised training labels before {target}")
        y_tr_log = np.log1p(y_tr_raw)

        ml_preds: dict[tuple[str, str], pd.Series] = {}
        for scale_label, y_target in [("log1p", y_tr_log), ("raw", y_tr_raw)]:
            for m_name, model in _build_ml_models().items():
                model.fit(X_tr, y_target)
                ml_preds[(m_name, scale_label)] = pd.Series(
                    model.predict(x_now), index=x_now.index
                )

        # Step 2: Reveal target outcome eligibility (never zero-fill missing targets!)
        actual_row = w1_panel.loc[target]
        eligible = bool(complete_target.loc[target])
        missing_fips = actual_row.index[actual_row.isna()].tolist()
        denom = float(actual_row.sum()) if eligible else np.nan

        top_tie_res = select_hedge_top_expert(
            weights,
            hedge_experts,
            expert_picks,
            actual=actual_row if eligible else None,
            expert_priority=priority_order,
            tol=WEIGHT_TIE_TOL,
        )
        vote_audit = rank_with_tie_audit(
            vote_scores,
            k=k,
            actual=actual_row if eligible else None,
            secondary=prior_w1_mean,
            tie_policy="prior_w1_mean",
        )
        prior_mean_audit = rank_with_tie_audit(
            prior_w1_mean,
            k=k,
            actual=actual_row if eligible else None,
            tie_policy="ascending_fips",
        )
        weighted_expert_avg_ch = (
            float(
                sum(
                    float(w_e) * float(actual_row[expert_picks[name]].sum())
                    for w_e, name in zip(weights, hedge_experts)
                )
            )
            if eligible
            else np.nan
        )

        # Record pre-decision Hedge weights and explicit expert-tie fields
        w_rec: dict[str, object] = {
            "cycle": str(target),
            "outcome_eligible": eligible,
            "chosen_expert": top_tie_res.chosen_expert,
            "n_top_experts": top_tie_res.n_top_experts,
            "n_distinct_top_lists": top_tie_res.n_distinct_top_lists,
            "expert_split_tie": top_tie_res.expert_split_tie,
            "tied_experts": "|".join(top_tie_res.tied_experts),
            "top_expert_fips": "|".join(top_tie_res.chosen_fips),
            "vote_fips": "|".join(vote_audit.selected_fips),
            "mean_top_expert_ch": top_tie_res.mean_top_expert_ch,
            "weighted_expert_avg_ch": weighted_expert_avg_ch,
            "updated_after_month": bool(eligible and denom > 0.0),
        }
        for name, w_e in zip(hedge_experts, weights):
            w_rec[name] = float(w_e)
        hedge_weight_records.append(w_rec)

        row: dict[str, object] = {
            "cycle": str(target),
            "outcome_eligible": eligible,
            "n_missing_counties": len(missing_fips),
            "missing_fips": "|".join(missing_fips),
            "eligible_total": denom,
            "Prior W1 Mean Only": prior_mean_audit.selected_ch,
        }

        ledger_rows.append(
            {
                "cycle": str(target),
                "outcome_eligible": eligible,
                "method": "Prior W1 Mean Only",
                "category": "Baseline",
                "target_scale": "raw_history",
                "tie_policy": "ascending_fips",
                "selected_fips": "|".join(prior_mean_pick),
                "score_cutoff": prior_mean_audit.score_cutoff,
                "n_tied_at_cutoff": prior_mean_audit.n_tied_at_cutoff,
                "slots_remaining": prior_mean_audit.slots_remaining,
                "split_tie": prior_mean_audit.split_tie,
                "n_top_experts": np.nan,
                "n_distinct_top_lists": np.nan,
                "expert_split_tie": False,
                "selected_ch": prior_mean_audit.selected_ch,
                "tie_averaged_ch": prior_mean_audit.tie_averaged_ch,
                "eligible_total": denom,
            }
        )

        # Score base experts
        for name, sel in expert_picks.items():
            val = float(actual_row[sel].sum()) if eligible else np.nan
            row[name] = val
            sc = expert_scores[name]
            if sc is not None:
                ea = rank_with_tie_audit(
                    sc, k=k, actual=actual_row if eligible else None, tie_policy="ascending_fips"
                )
                cutoff_v, n_tied_v, rem_v, split_v, tie_avg_v = (
                    ea.score_cutoff,
                    ea.n_tied_at_cutoff,
                    ea.slots_remaining,
                    ea.split_tie,
                    ea.tie_averaged_ch,
                )
            else:
                cutoff_v, n_tied_v, rem_v, split_v, tie_avg_v = (np.nan, 0, 0, False, val)
            ledger_rows.append(
                {
                    "cycle": str(target),
                    "outcome_eligible": eligible,
                    "method": name,
                    "category": "Baseline",
                    "target_scale": "raw_history" if "Log" not in name else "log1p_history",
                    "tie_policy": "ascending_fips",
                    "selected_fips": "|".join(sel),
                    "score_cutoff": cutoff_v,
                    "n_tied_at_cutoff": n_tied_v,
                    "slots_remaining": rem_v,
                    "split_tie": split_v,
                    "n_top_experts": np.nan,
                    "n_distinct_top_lists": np.nan,
                    "expert_split_tie": False,
                    "selected_ch": val,
                    "tie_averaged_ch": tie_avg_v,
                    "eligible_total": denom,
                }
            )

        # Score Hedge policies with distinct expert-tie vs. county-tie accounting
        row["Online: Hedge Top-Expert"] = top_tie_res.chosen_ch
        row["Online: Hedge Top-Expert (tie-avg)"] = top_tie_res.mean_top_expert_ch
        row["Online: Hedge Weighted Vote"] = vote_audit.selected_ch
        row["Online: Hedge Weighted Avg (diagnostic)"] = weighted_expert_avg_ch

        ledger_rows.append(
            {
                "cycle": str(target),
                "outcome_eligible": eligible,
                "method": "Online: Hedge Top-Expert",
                "category": "Online",
                "target_scale": "monthly_coverage_reward",
                "tie_policy": "declared_expert_priority",
                "selected_fips": "|".join(top_tie_res.chosen_fips),
                "score_cutoff": top_tie_res.max_weight,
                "n_tied_at_cutoff": 0,
                "slots_remaining": 0,
                "split_tie": False,
                "n_top_experts": top_tie_res.n_top_experts,
                "n_distinct_top_lists": top_tie_res.n_distinct_top_lists,
                "expert_split_tie": top_tie_res.expert_split_tie,
                "selected_ch": top_tie_res.chosen_ch,
                "tie_averaged_ch": top_tie_res.mean_top_expert_ch,
                "eligible_total": denom,
            }
        )
        ledger_rows.append(
            {
                "cycle": str(target),
                "outcome_eligible": eligible,
                "method": "Online: Hedge Weighted Vote",
                "category": "Online",
                "target_scale": "monthly_coverage_reward",
                "tie_policy": "prior_w1_mean",
                "selected_fips": "|".join(vote_audit.selected_fips),
                "score_cutoff": vote_audit.score_cutoff,
                "n_tied_at_cutoff": vote_audit.n_tied_at_cutoff,
                "slots_remaining": vote_audit.slots_remaining,
                "split_tie": vote_audit.split_tie,
                "n_top_experts": np.nan,
                "n_distinct_top_lists": np.nan,
                "expert_split_tie": False,
                "selected_ch": vote_audit.selected_ch,
                "tie_averaged_ch": vote_audit.tie_averaged_ch,
                "eligible_total": denom,
            }
        )

        # Score ML models across BOTH target scales and ALL tie policies
        for (m_name, scale_label), preds in ml_preds.items():
            res_prior = rank_with_tie_audit(
                preds,
                k=k,
                actual=actual_row if eligible else None,
                secondary=prior_w1_mean,
                tie_policy="prior_w1_mean",
            )
            res_asc = rank_with_tie_audit(
                preds,
                k=k,
                actual=actual_row if eligible else None,
                tie_policy="ascending_fips",
            )
            res_desc = rank_with_tie_audit(
                preds,
                k=k,
                actual=actual_row if eligible else None,
                tie_policy="descending_fips",
            )

            col_prior = f"ML: {m_name} ({scale_label}, +prior mean)"
            col_tavg = f"ML: {m_name} ({scale_label}, tie-avg)"
            row[col_prior] = res_prior.selected_ch
            row[col_tavg] = res_prior.tie_averaged_ch

            ledger_rows.append(
                {
                    "cycle": str(target),
                    "outcome_eligible": eligible,
                    "method": col_prior,
                    "category": f"ML ({scale_label})",
                    "target_scale": scale_label,
                    "tie_policy": "prior_w1_mean",
                    "selected_fips": "|".join(res_prior.selected_fips),
                    "score_cutoff": res_prior.score_cutoff,
                    "n_tied_at_cutoff": res_prior.n_tied_at_cutoff,
                    "slots_remaining": res_prior.slots_remaining,
                    "split_tie": res_prior.split_tie,
                    "n_top_experts": np.nan,
                    "n_distinct_top_lists": np.nan,
                    "expert_split_tie": False,
                    "selected_ch": res_prior.selected_ch,
                    "tie_averaged_ch": res_prior.tie_averaged_ch,
                    "eligible_total": denom,
                }
            )

            if m_name == "Decision Tree":
                ablation_records.append(
                    {
                        "cycle": str(target),
                        "outcome_eligible": eligible,
                        "target_scale": scale_label,
                        "same_trio_as_prior_mean": set(res_prior.selected_fips) == set(prior_mean_pick),
                        "prior_mean_fips": "|".join(prior_mean_pick),
                        "tree_plus_prior_fips": "|".join(res_prior.selected_fips),
                        "prior_mean_ch": prior_mean_audit.selected_ch,
                        "tree_plus_prior_ch": res_prior.selected_ch,
                        "tree_tie_averaged_ch": res_prior.tie_averaged_ch,
                        "eligible_total": denom,
                    }
                )

            for pol_name, pol_res, ch_val in [
                ("prior_w1_mean", res_prior, res_prior.selected_ch),
                ("tie_averaged", res_prior, res_prior.tie_averaged_ch),
                ("ascending_fips", res_asc, res_asc.selected_ch),
                ("descending_fips", res_desc, res_desc.selected_ch),
            ]:
                sel_list = [] if pol_name == "tie_averaged" else pol_res.selected_fips
                tie_records.append(
                    {
                        "cycle": str(target),
                        "outcome_eligible": eligible,
                        "model": m_name,
                        "target_scale": scale_label,
                        "tie_policy": pol_name,
                        "split_tie": pol_res.split_tie,
                        "n_tied_at_cutoff": pol_res.n_tied_at_cutoff,
                        "selected_ch": ch_val,
                        "eligible_total": denom,
                        "nh_slots": sum(f.startswith("33") for f in sel_list) if sel_list else np.nan,
                        "ri_slots": sum(f.startswith("44") for f in sel_list) if sel_list else np.nan,
                        "vt_slots": sum(f.startswith("50") for f in sel_list) if sel_list else np.nan,
                    }
                )

            chosen_set = set(res_prior.selected_fips)
            for f in ordered_fips:
                county_score_rows.append(
                    {
                        "cycle": str(target),
                        "fips": f,
                        "model": m_name,
                        "target_scale": scale_label,
                        "predicted_score": float(preds.loc[f]),
                        "selected_prior_mean_tie": f in chosen_set,
                        "actual_w1_ch": float(actual_row.loc[f]) if pd.notna(actual_row.loc[f]) else np.nan,
                    }
                )

        if eligible:
            oracle_sel = rank_with_tie_audit(
                actual_row, k=k, actual=actual_row, tie_policy="ascending_fips"
            ).selected_fips
            row["Monthly Hindsight Oracle"] = float(actual_row[oracle_sel].sum())
        else:
            row["Monthly Hindsight Oracle"] = np.nan

        monthly_rows.append(row)

        # Step 3: Update Hedge multiplicative weights ONLY when target is complete and denom > 0
        if eligible and denom > 0.0:
            rewards = np.array(
                [float(actual_row[expert_picks[name]].sum()) / denom for name in hedge_experts],
                dtype=float,
            )
            weights = weights * np.exp(eta * rewards)
            weights = weights / weights.sum()

    monthly_df = pd.DataFrame(monthly_rows).set_index("cycle")
    hedge_weights_df = pd.DataFrame(hedge_weight_records).set_index("cycle")
    decision_ledger_df = pd.DataFrame(ledger_rows)
    county_scores_df = pd.DataFrame(county_score_rows)
    hedge_tie_orders_df = evaluate_hedge_priority_orders(
        monthly_df, hedge_weights_df, expert_names=hedge_experts, tol=WEIGHT_TIE_TOL
    )

    scored = monthly_df[monthly_df["outcome_eligible"]].copy()
    n_scheduled = int(len(monthly_df))
    n_scored = int(len(scored))
    n_excluded = n_scheduled - n_scored
    if n_scored == 0:
        raise ValueError("Zero evaluable target months in expanding ML/online benchmark")

    meta_cols = {"outcome_eligible", "n_missing_counties", "missing_fips", "eligible_total"}
    method_cols = [c for c in scored.columns if c not in meta_cols]
    total_ch = float(scored["eligible_total"].sum())
    if total_ch <= 0.0:
        raise ValueError("Pooled denominator is zero in expanding ML/online benchmark")

    pos_scored = scored[scored["eligible_total"] > 0]
    monthly_pct = pos_scored[method_cols].div(pos_scored["eligible_total"], axis=0) * 100.0
    best_expert_pooled = max(
        100.0 * float(scored[c].sum()) / total_ch for c in hedge_experts
    )

    ledger_scored = decision_ledger_df[decision_ledger_df["outcome_eligible"]]
    split_counts = ledger_scored.groupby("method")["split_tie"].sum().to_dict()
    exp_split_counts = ledger_scored.groupby("method")["expert_split_tie"].sum().to_dict()
    med_tied = ledger_scored.groupby("method")["n_tied_at_cutoff"].median().to_dict()
    cat_map = decision_ledger_df.drop_duplicates("method").set_index("method")["category"].to_dict()
    scale_map = decision_ledger_df.drop_duplicates("method").set_index("method")["target_scale"].to_dict()
    tpol_map = decision_ledger_df.drop_duplicates("method").set_index("method")["tie_policy"].to_dict()

    summary_rows = []
    for c in method_cols:
        pooled = 100.0 * float(scored[c].sum()) / total_ch
        if len(scored) > 1:
            loo_vals = []
            for idx in scored.index:
                rem = scored.drop(index=idx)
                rem_den = float(rem["eligible_total"].sum())
                if rem_den > 0.0:
                    loo_vals.append(100.0 * float(rem[c].sum()) / rem_den)
            loo_min_val = float(min(loo_vals)) if loo_vals else np.nan
        else:
            loo_min_val = np.nan

        if c == "Monthly Hindsight Oracle":
            cat, tscale, tpol = "Oracle", "hindsight", "ascending_fips"
            sp_cnt, esp_cnt, m_td = 0, 0, np.nan
        elif c == "Online: Hedge Weighted Avg (diagnostic)":
            cat, tscale, tpol = "Online diagnostic", "monthly_coverage_reward", "expected_payout"
            sp_cnt, esp_cnt, m_td = 0, 0, np.nan
        elif c == "Online: Hedge Top-Expert (tie-avg)":
            cat, tscale, tpol = "Online diagnostic", "monthly_coverage_reward", "equal_avg_tied_leaders"
            sp_cnt, esp_cnt, m_td = 0, int(exp_split_counts.get("Online: Hedge Top-Expert", 0)), np.nan
        elif c.endswith(", tie-avg)"):
            base_m = c.replace(", tie-avg)", ", +prior mean)")
            cat = "ML (tie-averaged diagnostic)"
            tscale = scale_map.get(base_m, "unknown")
            tpol = "analytical_equal_tie_avg"
            sp_cnt = int(split_counts.get(base_m, 0))
            esp_cnt = 0
            m_td = float(med_tied.get(base_m, np.nan))
        else:
            cat = cat_map.get(c, "Baseline")
            tscale = scale_map.get(c, "raw")
            tpol = tpol_map.get(c, "ascending_fips")
            sp_cnt = int(split_counts.get(c, 0))
            esp_cnt = int(exp_split_counts.get(c, 0))
            m_td = float(med_tied.get(c, np.nan))

        summary_rows.append(
            {
                "method": c,
                "category": cat,
                "target_scale": tscale,
                "tie_policy": tpol,
                "n_scheduled": n_scheduled,
                "n_scored": n_scored,
                "n_excluded": n_excluded,
                "denominator_total": total_ch,
                "pooled_coverage_pct": pooled,
                "mean_monthly_pct": float(monthly_pct[c].mean()),
                "median_monthly_pct": float(monthly_pct[c].median()),
                "loo_min_pct": loo_min_val,
                "delta_vs_best_expert_pp": pooled - best_expert_pooled,
                "n_county_split_ties": sp_cnt,
                "n_expert_split_ties": esp_cnt,
                "median_cutoff_tie_group": m_td,
            }
        )

    summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(["pooled_coverage_pct", "method"], ascending=[False, True])
        .reset_index(drop=True)
    )

    tie_raw = pd.DataFrame(tie_records)
    tie_scored = tie_raw[tie_raw["outcome_eligible"]].copy()
    tie_scored["month_pct"] = np.where(
        tie_scored["eligible_total"] > 0,
        100.0 * tie_scored["selected_ch"] / tie_scored["eligible_total"],
        np.nan,
    )
    tie_rows = []
    for (m_name, sc_lbl, pol), grp in tie_scored.groupby(
        ["model", "target_scale", "tie_policy"], sort=True
    ):
        den = float(grp["eligible_total"].sum())
        tie_rows.append(
            {
                "model": m_name,
                "target_scale": sc_lbl,
                "tie_policy": pol,
                "n_scored": int(len(grp)),
                "n_split_ties": int(grp["split_tie"].sum()),
                "median_cutoff_tie_group": float(grp["n_tied_at_cutoff"].median()),
                "pooled_coverage_pct": 100.0 * float(grp["selected_ch"].sum()) / den,
                "mean_monthly_pct": float(grp["month_pct"].mean()),
                "nh_slots": float(grp["nh_slots"].sum()) if pol != "tie_averaged" else np.nan,
                "ri_slots": float(grp["ri_slots"].sum()) if pol != "tie_averaged" else np.nan,
                "vt_slots": float(grp["vt_slots"].sum()) if pol != "tie_averaged" else np.nan,
            }
        )
    tie_sensitivity_df = (
        pd.DataFrame(tie_rows)
        .sort_values(["model", "target_scale", "pooled_coverage_pct"], ascending=[True, True, False])
        .reset_index(drop=True)
    )

    ab_raw = pd.DataFrame(ablation_records)
    ab_scored = ab_raw[ab_raw["outcome_eligible"]].copy()
    ab_rows = []
    for sc_lbl, grp in ab_scored.groupby("target_scale", sort=True):
        den = float(grp["eligible_total"].sum())
        ab_rows.append(
            {
                "target_scale": sc_lbl,
                "n_scored": int(len(grp)),
                "months_identical_to_prior_mean": int(grp["same_trio_as_prior_mean"].sum()),
                "prior_mean_only_pct": 100.0 * float(grp["prior_mean_ch"].sum()) / den,
                "tree_plus_prior_mean_pct": 100.0 * float(grp["tree_plus_prior_ch"].sum()) / den,
                "tree_tie_averaged_pct": 100.0 * float(grp["tree_tie_averaged_ch"].sum()) / den,
                "delta_tree_vs_prior_mean_pp": 100.0
                * float(grp["tree_plus_prior_ch"].sum() - grp["prior_mean_ch"].sum())
                / den,
            }
        )
    tree_ablation_df = pd.DataFrame(ab_rows)

    return ExpandingMLOnlineResult(
        monthly=monthly_df,
        summary=summary_df,
        hedge_weights=hedge_weights_df,
        hedge_tie_orders=hedge_tie_orders_df,
        tie_sensitivity=tie_sensitivity_df,
        tree_ablation=tree_ablation_df,
        decision_ledger=decision_ledger_df,
        county_scores=county_scores_df,
    )
