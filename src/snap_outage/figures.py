"""Four clean, programmatically annotated graphics for the SNAP outage preparedness study."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from snap_outage.config import PALETTE


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 220,
            "font.size": 9.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_county_timing(
    focus_2yr: pd.DataFrame,
    focus_6yr: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 1: County first-week outage share and single-cycle omission floor (2-yr vs 6-yr)."""
    _apply_style()
    r2 = focus_2yr.sort_values(["share_pct", "county"], ascending=[True, False])
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.7), sharey=True)
    y = np.arange(len(r2))
    labels = (r2["county"] + ", " + r2["state"]).tolist()

    def _loo_subtitle(df: pd.DataFrame) -> str:
        survivors = df[df["lowest_pct"] > 25.0].sort_values("lowest_pct", ascending=False)
        names = ", ".join(survivors["county"].tolist()) if len(survivors) else "none"
        return f"{len(survivors)} of {len(df)} stay >25% (LOO floor): {names}"

    def _panel(ax, df: pd.DataFrame, title: str, subtitle: str) -> None:
        df_ord = df.loc[r2.index]
        ax.axvline(25, ls="--", color=PALETTE["slate"], lw=1.2)
        ax.hlines(
            y, df_ord["lowest_pct"], df_ord["share_pct"], color=PALETTE["light_gray"], lw=3.2, zorder=1
        )
        ax.scatter(
            df_ord["share_pct"], y, color=PALETTE["navy"], s=52, label="All matched cycles", zorder=3
        )
        ax.scatter(
            df_ord["lowest_pct"],
            y,
            color=PALETTE["teal"],
            s=46,
            marker="D",
            label="Lowest share after omitting one cycle",
            zorder=3,
        )
        ax.set_xlim(0, 76)
        ax.set_ylim(-0.95, len(r2) - 0.15)
        ax.set_xticks([0, 10, 20, 25, 30, 40, 50, 60, 70])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(PALETTE["grid_gray"])
        ax.tick_params(axis="both", length=0, pad=6)
        ax.set_xlabel("First-week share of reported electric customer-hours (%)", labelpad=8)
        ax.set_title(
            f"{title}\n{subtitle}", loc="left", color=PALETTE["navy"], fontsize=9.6, pad=10
        )
        ax.text(
            26.0, -0.70, "25% of elapsed time", color=PALETTE["slate"], fontsize=8.3, va="bottom"
        )

    _panel(
        axes[0],
        r2,
        "A. Two-Year Window (Oct 2023 – Sep 2025; Regular-Only SNAP)",
        _loo_subtitle(focus_2yr),
    )
    axes[0].set_yticks(y, labels)
    axes[0].legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.28),
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["grid_gray"],
        fontsize=8.4,
    )

    _panel(
        axes[1],
        focus_6yr,
        "B. Six-Year Window (Oct 2019 – Sep 2025)",
        _loo_subtitle(focus_6yr),
    )

    fig.subplots_adjust(left=0.125, right=0.98, top=0.87, bottom=0.115, wspace=0.12)
    fig.text(
        0.02,
        0.012,
        "Source: EAGLE-I v4 (ORNL) & March 2026 County Health Rankings (2023 modeled food insecurity; retrospective 15-county cohort). Units: electric customer-hours.",
        fontsize=8.1,
        color=PALETTE["slate"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_decision_comparison(
    scores_all: pd.Series,
    scores_no_jul: pd.Series,
    rolling_cap_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 2: FY2025 (10-month train) July cycle reversal and 5-year headline capacity sweep."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.10, 1.05]}
    )

    rules = list(scores_all.index)
    y = np.arange(len(rules))[::-1]
    ax1.barh(
        y + 0.17,
        scores_all.values,
        height=0.29,
        color=PALETTE["navy"],
        label="All 12 scored months (Oct 2024 – Sep 2025)",
    )
    ax1.barh(
        y - 0.17,
        scores_no_jul.loc[rules].values,
        height=0.29,
        color=PALETTE["orange"],
        label="Excluding July 2025 cycle (all 15 counties)",
    )
    for offset, vals in [(0.17, scores_all.values), (-0.17, scores_no_jul.loc[rules].values)]:
        for pos, val in zip(y, vals):
            ax1.text(
                val + 1.0,
                pos + offset,
                f"{val:.1f}%",
                va="center",
                fontsize=9.0,
                color=PALETTE["navy"],
            )
    ax1.set_yticks(y, rules)
    ax1.set_xlim(0, 76)
    ax1.set_ylim(-0.55, len(rules) - 0.35)
    ax1.set_xlabel("Share of eligible first-week customer-hours (%)")
    ax1.set_title(
        "A. FY2025 (10-Mo. Train): Coverage & July 2025 Cycle Omission",
        loc="left",
        color=PALETTE["navy"],
        fontsize=9.9,
        pad=42,
    )
    ax1.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.01), ncol=1, frameon=False, fontsize=8.4)
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(length=0, pad=6)

    # Panel B: Headline 5-year capacity sweep (k = 1..5, 59 scored months)
    ks = rolling_cap_df["k"].to_numpy()
    w1_p = rolling_cap_df["w1_pooled_pct"].to_numpy()
    a4_p = rolling_cap_df["all4_pooled_pct"].to_numpy()
    gap_p = rolling_cap_df["pooled_gap_pp"].to_numpy()
    gap_m = rolling_cap_df["mean_monthly_gap_pp"].to_numpy()
    n_sc = int(rolling_cap_df["n_test_scored"].iloc[0])

    ax2.plot(ks, w1_p, marker="^", lw=2.3, ms=6.8, color=PALETTE["teal"], label="First week only (pooled)")
    ax2.plot(ks, a4_p, marker="o", lw=2.1, ms=6.2, color=PALETTE["navy"], label="All four weeks (pooled)")
    for kv, yw, ya, gp, gm in zip(ks, w1_p, a4_p, gap_p, gap_m):
        top_y = max(yw, ya)
        lbl = f"{gp:+.1f} pp\n(eq-mo {gm:+.1f})"
        if kv == 1:
            ax2.text(kv + 0.14, top_y + 3.0, lbl, ha="center", va="bottom", fontsize=7.6, color=PALETTE["slate"])
        elif kv == 2:
            ax2.text(kv + 0.12, min(yw, ya) - 3.5, lbl, ha="center", va="top", fontsize=7.6, color=PALETTE["slate"])
        else:
            ax2.text(kv, top_y + 3.0, lbl, ha="center", va="bottom", fontsize=7.6, color=PALETTE["slate"])
    ax2.set_xticks(ks)
    ax2.set_xlim(0.7, 5.35)
    ax2.set_ylim(0, 78)
    ax2.set_xlabel("Selection capacity (k counties selected annually)")
    ax2.set_ylabel(f"Pooled {n_sc}-month first-week coverage (%)")
    ax2.set_title(
        f"B. Headline 5-Yr Capacity Sweep (k = 1–5; {n_sc} Scored Months)",
        loc="left",
        color=PALETTE["navy"],
        fontsize=9.9,
        pad=42,
    )
    ax2.grid(axis="y", ls=":", color=PALETTE["grid_gray"])
    ax2.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor=PALETTE["grid_gray"], fontsize=8.4
    )

    fig.tight_layout(w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_month_sensitivity(
    delete_test_df: pd.DataFrame,
    delete_train_df: pd.DataFrame,
    baseline_diff_pp: float,
    out_path: Path,
) -> None:
    """Figure 3: Paired W1-minus-All4 sensitivity under evaluation vs. training cycle deletion."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), sharey=True)

    y_min = min(
        float(delete_test_df["diff_w1_minus_all4_pp"].min()),
        float(delete_train_df["diff_w1_minus_all4_pp"].min()),
        -8.0,
    ) - 1.8
    y_max = max(
        float(delete_test_df["diff_w1_minus_all4_pp"].max()),
        float(delete_train_df["diff_w1_minus_all4_pp"].max()),
    ) + 2.5

    def _scatter_panel(
        ax,
        df: pd.DataFrame,
        title: str,
        xlabel: str,
        annotate_cycles: list[tuple[str, tuple[float, float], str]],
    ) -> None:
        df_s = df.sort_values("cycle_removed").reset_index(drop=True)
        x = np.arange(len(df_s))
        vals = df_s["diff_w1_minus_all4_pp"].to_numpy(dtype=float)
        rev = df_s["reversal"].to_numpy(dtype=bool)

        ax.axhline(0.0, color="#222222", lw=1.1, ls="-", zorder=1)
        ax.axhline(
            baseline_diff_pp,
            color=PALETTE["teal"],
            lw=1.15,
            ls="--",
            label=f"Baseline 59-month lead ({baseline_diff_pp:+.2f} pp)",
            zorder=1,
        )
        ax.scatter(
            x[~rev],
            vals[~rev],
            color=PALETTE["navy"],
            s=34,
            alpha=0.88,
            label="First week leads (diff >= 0)",
            zorder=3,
        )
        if rev.any():
            ax.scatter(
                x[rev],
                vals[rev],
                color=PALETTE["orange"],
                s=58,
                marker="D",
                label=f"Ranking reversal ({int(rev.sum())} of {len(df_s)})",
                zorder=4,
            )

        for cyc, offset, tag in annotate_cycles:
            hit = df_s[df_s["cycle_removed"] == cyc]
            if not hit.empty:
                xi = int(hit.index[0])
                yi = float(hit["diff_w1_minus_all4_pp"].iloc[0])
                ax.annotate(
                    f"{tag} ({yi:+.2f} pp)",
                    xy=(xi, yi),
                    xytext=(xi + offset[0], yi + offset[1]),
                    fontsize=8.3,
                    fontweight="bold" if yi < 0 else "normal",
                    color=PALETTE["orange"] if yi < 0 else PALETTE["navy"],
                    arrowprops={"arrowstyle": "->", "color": PALETTE["slate"], "lw": 0.9},
                    zorder=5,
                )

        jan_idx = [i for i, c in enumerate(df_s["cycle_removed"]) if c.endswith("-01")]
        tick_idx = ([0] + jan_idx) if (not jan_idx or jan_idx[0] >= 7) else jan_idx
        ax.set_xticks(tick_idx)
        ax.set_xticklabels([df_s.loc[i, "cycle_removed"] for i in tick_idx], fontsize=8.3)
        ax.set_ylim(y_min, y_max)
        ax.grid(axis="y", ls=":", color=PALETTE["grid_gray"])
        ax.set_xlabel(xlabel)
        n_rev = int(rev.sum())
        lo, hi = float(vals.min()), float(vals.max())
        ax.set_title(
            f"{title}\n{len(df_s)} cycle deletions · {n_rev} reversal{'s' if n_rev != 1 else ''} · range {lo:+.2f} to {hi:+.2f} pp",
            loc="left",
            color=PALETTE["navy"],
            fontsize=9.9,
            pad=10,
        )

    test_min_cyc = str(
        delete_test_df.loc[delete_test_df["diff_w1_minus_all4_pp"].idxmin(), "cycle_removed"]
    )
    train_sorted = delete_train_df.sort_values("diff_w1_minus_all4_pp")
    reversals = train_sorted[train_sorted["reversal"]]["cycle_removed"].tolist()
    train_max_cyc = str(train_sorted.iloc[-1]["cycle_removed"])

    ann_a = [(test_min_cyc, (4.5, -3.5), test_min_cyc)]
    ann_b: list[tuple[str, tuple[float, float], str]] = []
    for idx_r, r_cyc in enumerate(reversals):
        dx, dy = (3.2, -0.4) if idx_r == 0 else (2.0, -2.8)
        ann_b.append((r_cyc, (dx, dy), r_cyc))
    ann_b.append((train_max_cyc, (2.2, -0.6), train_max_cyc))

    _scatter_panel(
        ax1,
        delete_test_df,
        "A. Delete One Evaluation Cycle (Annual Lists Fixed)",
        "Evaluation cycle removed (chronological)",
        ann_a,
    )
    ax1.set_ylabel("Paired difference: First week only minus All four weeks (pp)")
    ax1.legend(
        loc="upper right", frameon=True, facecolor="white", edgecolor=PALETTE["grid_gray"], fontsize=8.3
    )

    _scatter_panel(
        ax2,
        delete_train_df,
        "B. Delete One Training Cycle (Reselect Lists, Eval Fixed)",
        "Historical training cycle removed (chronological)",
        ann_b,
    )
    ax2.legend(
        loc="upper left", frameon=True, facecolor="white", edgecolor=PALETTE["grid_gray"], fontsize=8.3
    )

    fig.subplots_adjust(left=0.065, right=0.985, top=0.85, bottom=0.145, wspace=0.09)
    fig.text(
        0.02,
        0.015,
        "Paired 5-year rolling evaluation (FY2021–FY2025, 15 screened counties, k=3). Each point deletes one cycle across all affected folds (0/1,711 eval pairs reverse).",
        fontsize=8.1,
        color=PALETTE["slate"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_ml_and_cross_week(
    w1_controls_df: pd.DataFrame,
    common_date_df: pd.DataFrame,
    ml_summary: pd.DataFrame,
    tie_sensitivity: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 4: Calendar & cross-week controls and within-model ML/Hedge tie sensitivity."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 5.8), gridspec_kw={"width_ratios": [0.96, 1.12]}
    )

    # Panel A: Combine common-date controls (Common 5th, Common 1st) with week-of-cycle controls
    cd_map = common_date_df.set_index("calendar")
    cw_rows = [
        ("Common 5th in all states*", float(cd_map.loc["common_day_5", "coverage_pct"]), PALETTE["orange"]),
        ("State SNAP schedule (Week 1)", float(cd_map.loc["state_schedule", "coverage_pct"]), PALETTE["teal"]),
        ("Common 1st in all states", float(cd_map.loc["common_day_1", "coverage_pct"]), PALETTE["gold"]),
    ]
    for rec in w1_controls_df.itertuples():
        if rec.predictor == "Week 1 only":
            continue
        col = PALETTE["navy"] if rec.predictor == "All four weeks" else PALETTE["light_gray"]
        cw_rows.append((str(rec.predictor), float(rec.future_w1_pooled_pct), col))
    cw_df = pd.DataFrame(cw_rows, columns=["label", "pct", "color"]).sort_values("pct", ascending=True)
    n_scored_cw = int(w1_controls_df["n_scored_months"].iloc[0])

    y1 = np.arange(len(cw_df))
    ax1.barh(y1, cw_df["pct"], height=0.58, color=cw_df["color"].tolist())
    for pos, val in zip(y1, cw_df["pct"]):
        ax1.text(val + 0.7, pos, f"{val:.2f}%", va="center", fontsize=8.4, color=PALETTE["navy"])
    ax1.set_yticks(y1, cw_df["label"], fontsize=8.7)
    ax1.set_xlim(0, float(cw_df["pct"].max()) + 13.0)
    ax1.set_xlabel(f"Pooled future issuance-week coverage (%, {n_scored_cw} scored months)")
    ax1.set_title(
        f"A. Historical Calendar & Cross-Week Controls ({n_scored_cw} Months)\nNon-W1 weeks lag W1, but Common 5th exceeds exact state alignment",
        loc="left",
        color=PALETTE["navy"],
        fontsize=9.5,
        pad=10,
    )
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(length=0, pad=5)

    # Panel B: Within-model tie-breaking comparison (no cross-scale "same fitted tree" conflation)
    m_map = ml_summary.set_index("method")["pooled_coverage_pct"]
    n_scored_ml = int(ml_summary["n_scored"].iloc[0])

    def _tie_val(model: str, scale: str, pol: str) -> float:
        hit = tie_sensitivity[
            (tie_sensitivity["model"] == model)
            & (tie_sensitivity["target_scale"] == scale)
            & (tie_sensitivity["tie_policy"] == pol)
        ]
        return float(hit["pooled_coverage_pct"].iloc[0])

    # Keep grouped logically: Baselines/Hedge at top, Raw Tree group, Log Tree group
    ordered_bars = [
        ("Prior W1 Mean Only (tiebreaker)", float(m_map["Prior W1 Mean Only"]), PALETTE["navy"]),
        ("Hedge Top-Expert (declared priority)", float(m_map["Online: Hedge Top-Expert"]), PALETTE["orange"]),
        ("Hedge Top-Expert (tied-leader avg)", float(m_map["Online: Hedge Top-Expert (tie-avg)"]), PALETTE["gold"]),
        ("Raw Tree: asc FIPS tie", _tie_val("Decision Tree", "raw", "ascending_fips"), PALETTE["teal"]),
        ("Raw Tree: +prior mean tie", _tie_val("Decision Tree", "raw", "prior_w1_mean"), PALETTE["teal"]),
        ("Raw Tree: equal tie-averaged", _tie_val("Decision Tree", "raw", "tie_averaged"), PALETTE["light_gray"]),
        ("Raw Tree: desc FIPS (diagnostic)", _tie_val("Decision Tree", "raw", "descending_fips"), PALETTE["slate"]),
        ("Log Tree: +prior mean tie", _tie_val("Decision Tree", "log1p", "prior_w1_mean"), PALETTE["purple"]),
        ("Log Tree: asc FIPS tie", _tie_val("Decision Tree", "log1p", "ascending_fips"), PALETTE["purple"]),
        ("Log Tree: equal tie-averaged", _tie_val("Decision Tree", "log1p", "tie_averaged"), PALETTE["light_gray"]),
        ("Log Tree: desc FIPS (diagnostic)", _tie_val("Decision Tree", "log1p", "descending_fips"), PALETTE["slate"]),
    ][::-1]
    bar_df = pd.DataFrame(ordered_bars, columns=["label", "pct", "color"])
    y2 = np.arange(len(bar_df))
    ax2.barh(y2, bar_df["pct"], height=0.60, color=bar_df["color"].tolist())
    # Subtle horizontal dividers between Baselines/Hedge, Raw Tree, and Log Tree groups
    ax2.axhline(3.5, color=PALETTE["grid_gray"], lw=0.9, ls="--")
    ax2.axhline(7.5, color=PALETTE["grid_gray"], lw=0.9, ls="--")
    for pos, val in zip(y2, bar_df["pct"]):
        ax2.text(val + 0.6, pos, f"{val:.2f}%", va="center", fontsize=8.3, color=PALETTE["navy"])
    ax2.set_yticks(y2, bar_df["label"], fontsize=8.6)
    ax2.set_xlim(0, float(bar_df["pct"].max()) + 9.5)
    ax2.set_xlabel(f"Pooled monthly coverage (%, {n_scored_ml} scored months; scikit-learn reference)")
    ax2.set_title(
        f"B. Within-Model Tie Sensitivity: Hedge, Raw Tree & Log Tree ({n_scored_ml}m)\nTie rules shift each fixed model; neither tree beats its own tiebreaker",
        loc="left",
        color=PALETTE["navy"],
        fontsize=9.5,
        pad=10,
    )
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(length=0, pad=5)

    fig.subplots_adjust(left=0.16, right=0.985, top=0.86, bottom=0.145, wspace=0.56)
    apr_sh = float(cd_map.loc["common_day_5", "april_2024_share_of_diff_pct"])
    d5_no_apr = float(cd_map.loc["common_day_5", "excl_2024_04_pct"])
    st_no_apr = float(cd_map.loc["state_schedule", "excl_2024_04_pct"])
    fig.text(
        0.02,
        0.015,
        f"*Common 5th advantage over state SNAP schedule is {apr_sh:.1f}% April 2024 (excl. Apr 2024: {d5_no_apr:.2f}% vs. {st_no_apr:.2f}%). Common-date controls share 10/17/26/36/46 train months.",
        fontsize=8.0,
        color=PALETTE["slate"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
