"""Phase 4: Dynamic Monthly Machine Learning & Online Learning (Hedge Meta-Selector).

Implements:
1. Exact reproduction of the baseline monthly ML experiment (Last 3 first weeks vs.
   shallow DecisionTreeRegressor on Oct 2024 - Sep 2025).
2. Expanded leak-free rolling ML benchmark across the 6-year longitudinal panel
   (Oct 2019 - Sep 2025, 60 held-out test months!) using strictly causal features
   (never reading weeks 2-4 of cycle t-1 because NH's cycle t-1 overlaps month t).
3. Online Learning via Hedge / Multiplicative Weights over transparent decision rules
   (Step 10 of the research plan) — learning purely from observed monthly coverage
   without inventing intervention rewards or synthetic costs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from snap_outage.optimization import SolverChoice, solve_cvar_milp, solve_gamma_robust_milp


def run_baseline_monthly_ml(
    weeks: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    train_cycles: pd.Index,
    test: pd.DataFrame,
    k: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exact reproduction of Cell 22-23 in SNAP_Outage_Study.ipynb + July-2025 check."""
    past = (
        weeks[(weeks["week"] == 1) & weeks["fips"].isin(list(focus_fips))]
        .pivot(index="cycle", columns="fips", values="week_ch")
        .sort_index()
    )
    assert past.notna().all().all()
    past.index = pd.PeriodIndex(past.index, freq="M")

    def features(month: str) -> pd.DataFrame:
        target = pd.Period(month, freq="M")
        prior = past.loc[target - 3 : target - 1]
        assert len(prior) == 3 and prior.index.max() < target
        return pd.DataFrame(
            {
                "previous": prior.iloc[-1],
                "last_three": prior.sum(),
                "largest": prior.max(),
            }
        )

    learning_months = list(train_cycles)[3:]
    X = pd.concat([features(m) for m in learning_months], keys=learning_months)
    y = pd.concat([past.loc[pd.Period(m, freq="M")] for m in learning_months], keys=learning_months)
    assert X.index.equals(y.index)

    tree = DecisionTreeRegressor(max_depth=2, min_samples_leaf=10, random_state=0)
    tree.fit(X, np.log1p(y))

    rows = []
    for month in test.index:
        x = features(month)
        x["score"] = tree.predict(x)
        x["fips_tie"] = x.index
        recent = x.sort_values(["last_three", "fips_tie"], ascending=[False, True]).head(k).index
        learned = (
            x.sort_values(["score", "last_three", "fips_tie"], ascending=[False, False, True])
            .head(k)
            .index
        )
        rows.append(
            {
                "cycle": month,
                "Last three first weeks": float(test.loc[month, recent].sum()),
                "Decision tree": float(test.loc[month, learned].sum()),
                "eligible_total": float(test.loc[month].sum()),
            }
        )

    monthly = pd.DataFrame(rows).set_index("cycle")
    total_all = float(monthly["eligible_total"].sum())
    no_jul = monthly.drop(index="2025-07") if "2025-07" in monthly.index else monthly
    total_no_jul = float(no_jul["eligible_total"].sum())

    summary_rows = []
    for col in ["Last three first weeks", "Decision tree"]:
        other = "Decision tree" if col == "Last three first weeks" else "Last three first weeks"
        summary_rows.append(
            {
                "method": col,
                "test_pct": 100.0 * float(monthly[col].sum()) / total_all,
                "excl_2025_07_pct": 100.0 * float(no_jul[col].sum()) / total_no_jul,
                "strict_monthly_wins": int((monthly[col] > monthly[other]).sum()),
                "ties": int((monthly[col] == monthly[other]).sum()),
            }
        )
    return monthly, pd.DataFrame(summary_rows)


def _causal_month_features(
    w1_panel: pd.DataFrame,
    all4_panel: pd.DataFrame,
    target_period: pd.Period,
) -> pd.DataFrame:
    """Build strictly leak-free features for target month `target_period`.

    Timing safety:
    - Week 1 of cycle `target - 1` finishes by day 12 of `target - 1`, so it is
      strictly available before `target` begins.
    - All-4-week totals of cycle `target - 1` can spill into early `target` in NH
      (5th + 28 days = 2nd/3rd of next month), so all-4-week features stop at `target - 2`.
    """
    p_w1_recent = w1_panel.loc[target_period - 3 : target_period - 1]
    p_w1_hist = w1_panel.loc[: target_period - 1]
    p_all4_hist = all4_panel.loc[: target_period - 2]
    p_all4_recent = all4_panel.loc[target_period - 4 : target_period - 2]

    assert len(p_w1_recent) == 3 and p_w1_recent.index.max() < target_period
    assert len(p_all4_recent) >= 1 and p_all4_recent.index.max() <= target_period - 2

    month_num = target_period.month
    sin_m = np.sin(2.0 * np.pi * month_num / 12.0)
    cos_m = np.cos(2.0 * np.pi * month_num / 12.0)

    # Same-calendar-month historical mean (seasonality without leakage)
    same_cal = p_w1_hist[p_w1_hist.index.month == month_num]
    same_cal_mean = (
        same_cal.mean() if len(same_cal) > 0 else p_w1_hist.mean()
    )

    feats = pd.DataFrame(
        {
            "prev_w1": p_w1_recent.iloc[-1].fillna(0.0),
            "last3_w1_sum": p_w1_recent.sum(),
            "last3_w1_max": p_w1_recent.max().fillna(0.0),
            "hist_w1_mean": p_w1_hist.mean().fillna(0.0),
            "hist_w1_median": p_w1_hist.median().fillna(0.0),
            "hist_w1_log_mean": np.log1p(p_w1_hist.fillna(0.0)).mean(),
            "hist_all4_mean": p_all4_hist.mean().fillna(0.0),
            "last3_all4_sum": p_all4_recent.sum(),
            "same_month_w1_mean": same_cal_mean.fillna(0.0),
            "sin_month": sin_m,
            "cos_month": cos_m,
        }
    )
    return feats


def run_expanding_ml_and_online_learning(
    weeks_multiyear: pd.DataFrame,
    focus_fips: list[str] | pd.Index,
    eval_start: str = "2020-10",
    eval_end: str = "2025-09",
    k: int = 3,
    eta: float = 2.0,
    solver: SolverChoice = "auto",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run expanding-window monthly ML + Hedge Online Learning across 60 unseen months.

    Returns:
      - monthly_ch: DataFrame of realized monthly customer-hours for every rule/model
      - summary_df: Aggregate 60-month coverage, mean/median monthly coverage, and regret
      - hedge_weights_df: Monthly trajectory of Hedge online expert weights
    """
    sub = weeks_multiyear[weeks_multiyear["fips"].isin(list(focus_fips))].copy()
    w1_panel = sub[sub["week"] == 1].pivot(index="cycle", columns="fips", values="week_ch").sort_index()
    w_all = sub.pivot(index="cycle", columns=["week", "fips"], values="week_ch").sort_index()
    all4_panel = w_all[1] + w_all[2] + w_all[3] + w_all[4]

    w1_panel.index = pd.PeriodIndex(w1_panel.index, freq="M")
    all4_panel.index = pd.PeriodIndex(all4_panel.index, freq="M")

    # Pre-compute causal features for all months after the initial 4-month warm-up
    all_periods = w1_panel.index
    first_usable_pos = 4
    feat_cache: dict[pd.Period, pd.DataFrame] = {}
    for p in all_periods[first_usable_pos:]:
        feat_cache[p] = _causal_month_features(w1_panel, all4_panel, p)

    eval_periods = [
        p for p in all_periods if pd.Period(eval_start, freq="M") <= p <= pd.Period(eval_end, freq="M")
    ]

    # Online Hedge pool of transparent OR/heuristic experts
    hedge_experts = [
        "Expanding All-4-Weeks",
        "Expanding W1 Only",
        "Expanding Gamma-1 Robust",
        "Expanding CVaR-50%",
        "Last 3 First Weeks",
        "Expanding Log-W1",
    ]
    weights = np.ones(len(hedge_experts), dtype=float) / len(hedge_experts)
    hedge_weight_records = []

    monthly_rows = []
    for target in eval_periods:
        actual_row = w1_panel.loc[target].fillna(0.0)
        denom = float(actual_row.sum())
        fips_cols = list(w1_panel.columns)

        # Strictly prior completed history for OR experts
        hist_w1 = w1_panel.loc[: target - 1].dropna()
        hist_all4 = all4_panel.loc[: target - 2].dropna()

        def _pick_top(series: pd.Series) -> list[str]:
            df = pd.DataFrame({"s": series.to_numpy(dtype=float), "f": series.index.astype(str)})
            return df.sort_values(["s", "f"], ascending=[False, True]).head(k)["f"].tolist()

        x_now = feat_cache[target].copy()
        expert_picks: dict[str, list[str]] = {
            "Expanding All-4-Weeks": _pick_top(hist_all4.sum()),
            "Expanding W1 Only": _pick_top(hist_w1.sum()),
            "Expanding Gamma-1 Robust": solve_gamma_robust_milp(
                hist_w1, k=k, gamma=1, solver=solver
            ).selected_fips,
            "Expanding CVaR-50%": solve_cvar_milp(
                hist_w1, k=k, alpha=0.50, solver=solver
            ).selected_fips,
            "Last 3 First Weeks": _pick_top(x_now["last3_w1_sum"]),
            "Expanding Log-W1": _pick_top(np.log1p(hist_w1).sum()),
        }

        # Hedge online meta-selection BEFORE observing target outcome:
        # 1) Hedge Weighted-Vote shortlist: pick top-k counties by weighted expert vote
        # 2) Hedge Best-Weight expert: follow highest-weight expert
        vote_scores = pd.Series(0.0, index=fips_cols)
        for w_e, name in zip(weights, hedge_experts):
            for f in expert_picks[name]:
                vote_scores[f] += w_e
        hedge_vote_pick = _pick_top(vote_scores)
        hedge_top_expert_pick = expert_picks[hedge_experts[int(np.argmax(weights))]]

        # Record pre-observation weights
        w_rec = {"cycle": str(target)}
        for name, w_e in zip(hedge_experts, weights):
            w_rec[name] = float(w_e)
        hedge_weight_records.append(w_rec)

        # Expanding ML training set: all months < target with causal features available
        train_periods = [p for p in feat_cache if p < target]
        X_tr = pd.concat([feat_cache[p] for p in train_periods], keys=train_periods)
        y_tr = pd.concat([w1_panel.loc[p].fillna(0.0) for p in train_periods], keys=train_periods)
        y_tr_log = np.log1p(y_tr)

        ml_models = {
            "ML: Decision Tree": DecisionTreeRegressor(
                max_depth=3, min_samples_leaf=15, random_state=42
            ),
            "ML: Ridge (log1p)": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
            "ML: Random Forest": RandomForestRegressor(
                n_estimators=100, max_depth=4, min_samples_leaf=10, random_state=42
            ),
            "ML: Gradient Boosting": GradientBoostingRegressor(
                n_estimators=60, max_depth=2, learning_rate=0.05, random_state=42
            ),
        }

        ml_picks: dict[str, list[str]] = {}
        for m_name, model in ml_models.items():
            model.fit(X_tr, y_tr_log)
            preds = pd.Series(model.predict(x_now), index=x_now.index)
            ml_picks[m_name] = _pick_top(preds)

        # Evaluate realized customer-hours on target month
        row: dict[str, float | str] = {"cycle": str(target), "eligible_total": denom}
        for name, sel in expert_picks.items():
            row[name] = float(actual_row[sel].sum())
        row["Online: Hedge Consensus"] = float(actual_row[hedge_vote_pick].sum())
        row["Online: Hedge Top-Expert"] = float(actual_row[hedge_top_expert_pick].sum())
        for name, sel in ml_picks.items():
            row[name] = float(actual_row[sel].sum())
        oracle_sel = _pick_top(actual_row)
        row["Monthly Hindsight Oracle"] = float(actual_row[oracle_sel].sum())
        monthly_rows.append(row)

        # Update Hedge weights AFTER observing realized monthly fractional coverage in [0, 1]
        if denom > 0:
            rewards = np.array(
                [float(actual_row[expert_picks[name]].sum()) / denom for name in hedge_experts],
                dtype=float,
            )
            weights = weights * np.exp(eta * rewards)
            weights = weights / weights.sum()

    monthly_df = pd.DataFrame(monthly_rows).set_index("cycle")
    hedge_weights_df = pd.DataFrame(hedge_weight_records).set_index("cycle")

    method_cols = [c for c in monthly_df.columns if c != "eligible_total"]
    total_ch = float(monthly_df["eligible_total"].sum())
    monthly_pct = monthly_df[method_cols].div(monthly_df["eligible_total"], axis=0) * 100.0
    non_oracle_experts = [c for c in hedge_experts]
    best_expert_pooled = max(
        100.0 * float(monthly_df[c].sum()) / total_ch for c in non_oracle_experts
    )

    summary_rows = []
    for c in method_cols:
        pooled = 100.0 * float(monthly_df[c].sum()) / total_ch
        # Worst-case LOO across 60 months
        loo_vals = []
        for idx in monthly_df.index:
            sub_df = monthly_df.drop(index=idx)
            loo_vals.append(
                100.0 * float(sub_df[c].sum()) / float(sub_df["eligible_total"].sum())
            )
        summary_rows.append(
            {
                "method": c,
                "pooled_60m_pct": pooled,
                "mean_monthly_pct": float(monthly_pct[c].mean()),
                "median_monthly_pct": float(monthly_pct[c].median()),
                "loo_min_60m_pct": float(min(loo_vals)),
                "gap_vs_best_expert_pp": pooled - best_expert_pooled,
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values("pooled_60m_pct", ascending=False)
    return monthly_df, summary_df, hedge_weights_df
