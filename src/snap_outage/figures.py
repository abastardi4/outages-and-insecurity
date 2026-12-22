"""Publication-quality visualizations for the SNAP Issuance & Outage Preparedness study."""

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
            "font.size": 9.8,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_county_timing_dumbbell(
    focus_2yr: pd.DataFrame,
    focus_6yr: pd.DataFrame | None,
    out_path: Path,
) -> None:
    """Figure 1: County first-week share and leave-one-month-out floor (2-yr vs 6-yr)."""
    _apply_style()
    r2 = focus_2yr.sort_values("share_pct")
    ncols = 2 if focus_6yr is not None else 1
    fig, axes = plt.subplots(
        1,
        ncols,
        figsize=(13.6 if ncols == 2 else 9.0, 6.8),
        sharey=True,
        gridspec_kw={"wspace": 0.12} if ncols == 2 else None,
    )
    if ncols == 1:
        axes = [axes]

    y = np.arange(len(r2))
    labels = (r2["county"] + ", " + r2["state"]).tolist()

    def _draw_panel(ax, df, title, subtitle):
        df_ord = df.loc[r2.index]
        ax.axvline(25, ls="--", color=PALETTE["slate"], lw=1.2)
        ax.hlines(
            y,
            df_ord["lowest_pct"],
            df_ord["share_pct"],
            color=PALETTE["light_gray"],
            lw=3.2,
            zorder=1,
        )
        ax.scatter(
            df_ord["share_pct"],
            y,
            color=PALETTE["navy"],
            s=52,
            label="All matched cycles",
            zorder=3,
        )
        ax.scatter(
            df_ord["lowest_pct"],
            y,
            color=PALETTE["teal"],
            s=46,
            marker="D",
            label="Lowest share after omitting 1 cycle",
            zorder=3,
        )
        ax.set_xlim(0, 76)
        ax.set_ylim(-0.9, len(r2) - 0.2)
        ax.set_xticks([0, 10, 20, 25, 30, 40, 50, 60, 70])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(PALETTE["grid_gray"])
        ax.tick_params(axis="both", length=0, pad=6)
        ax.set_xlabel("First-week share of reported customer-hours (%)", labelpad=8)
        ax.set_title(
            f"{title}\n{subtitle}",
            loc="left",
            color=PALETTE["navy"],
            fontsize=10.5,
            pad=10,
        )
        ax.text(
            26.0,
            -0.65,
            "25% equal-time reference",
            color=PALETTE["slate"],
            fontsize=8.3,
            va="bottom",
        )

    _draw_panel(
        axes[0],
        r2,
        "A. Baseline 2-Year Window (Oct 2023 – Sep 2025)",
        "2 of 15 counties stay >25% after any single-month drop",
    )
    axes[0].set_yticks(y, labels)
    axes[0].legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.30),
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["grid_gray"],
        fontsize=8.5,
    )

    if focus_6yr is not None:
        _draw_panel(
            axes[1],
            focus_6yr,
            "B. Longitudinal 6-Year Window (Oct 2019 – Sep 2025)",
            "4 of 15 stay >25%: Providence, Carroll, Bennington, Belknap",
        )

    fig.suptitle(
        "First-Week SNAP Outage Concentration Across 15 Higher-Food-Insecurity Counties",
        x=0.02,
        ha="left",
        fontsize=13.0,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.975,
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.86, bottom=0.11, wspace=0.12)
    fig.text(
        0.02,
        0.012,
        "Source: EAGLE-I v4 (ORNL) & March 2026 County Health Rankings (2023 Map the Meal Gap). Units: electric customer-hours.",
        fontsize=8.2,
        color=PALETTE["slate"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_baseline_decision_reversal(
    scores_all: pd.Series,
    scores_no_jul: pd.Series,
    capacities_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 2: Baseline 3-rule reversal without July 2025 + Capacity sweep k=1..5."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.0, 5.0), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    rules = list(scores_all.index)
    y = np.arange(len(rules))[::-1]
    ax1.barh(
        y + 0.17,
        scores_all.values,
        height=0.29,
        color=PALETTE["navy"],
        label="All 12 test cycles (Oct 2024 – Sep 2025)",
    )
    ax1.barh(
        y - 0.17,
        scores_no_jul.loc[rules].values,
        height=0.29,
        color=PALETTE["orange"],
        label="Excluding July 2025 (Providence storm)",
    )
    for offset, vals in [(0.17, scores_all.values), (-0.17, scores_no_jul.loc[rules].values)]:
        for pos, val in zip(y, vals):
            ax1.text(
                val + 1.0,
                pos + offset,
                f"{val:.1f}%",
                va="center",
                fontsize=9.3,
                color=PALETTE["navy"],
            )
    ax1.set_yticks(y, rules)
    ax1.set_xlim(0, 76)
    ax1.set_ylim(-0.55, len(rules) - 0.35)
    ax1.set_xlabel("Share of eligible first-week customer-hours (%)")
    ax1.set_title(
        "A. Single-Month Winner Reversal (k = 3)",
        loc="left",
        color=PALETTE["navy"],
        pad=42,
    )
    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.01),
        ncol=1,
        frameon=False,
        fontsize=8.6,
    )
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(length=0, pad=6)

    colors = {
        "All four weeks": PALETTE["navy"],
        "Omit largest month": PALETTE["teal"],
        "First week only": PALETTE["orange"],
    }
    markers = {"All four weeks": "o", "Omit largest month": "s", "First week only": "^"}
    ks = capacities_df.index.to_numpy()
    for col in ["All four weeks", "Omit largest month", "First week only"]:
        if col in capacities_df.columns:
            ax2.plot(
                ks,
                capacities_df[col].to_numpy(),
                marker=markers[col],
                lw=2.2,
                ms=6.5,
                color=colors[col],
                label=col,
            )
    ax2.set_xticks(ks)
    ax2.set_ylim(0, 92)
    ax2.set_xlabel("County selection capacity (k)")
    ax2.set_ylabel("Held-out first-week coverage (%)")
    ax2.set_title(
        "B. Performance Across Capacities (k = 1 to 5)",
        loc="left",
        color=PALETTE["navy"],
        pad=32,
    )
    ax2.grid(axis="y", ls=":", color=PALETTE["grid_gray"])
    ax2.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["grid_gray"],
        fontsize=8.6,
    )

    fig.tight_layout(w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_rolling_5yr_or_comparison(
    yearly_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 3: Multi-year rolling backtest (FY2021-FY2025) across extended OR methods."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    df_s = summary_df[summary_df["rule"] != "Ex-post Oracle"].sort_values(
        "pooled_60m_coverage_pct"
    )
    oracle_val = float(
        summary_df.loc[
            summary_df["rule"] == "Ex-post Oracle", "pooled_60m_coverage_pct"
        ].iloc[0]
    )
    y = np.arange(len(df_s))
    ax1.barh(
        y + 0.16,
        df_s["pooled_60m_coverage_pct"],
        height=0.28,
        color=PALETTE["navy"],
        label="Pooled 60-month coverage",
    )
    ax1.barh(
        y - 0.16,
        df_s["loo_min_60m_pct"],
        height=0.28,
        color=PALETTE["teal"],
        label="Worst-case LOO-month coverage",
    )
    ax1.axvline(
        oracle_val,
        ls="--",
        color=PALETTE["orange"],
        lw=1.4,
        label=f"Ex-post fixed Oracle ({oracle_val:.1f}%)",
    )
    for pos, v in zip(y, df_s["pooled_60m_coverage_pct"]):
        ax1.text(v + 0.7, pos + 0.16, f"{v:.1f}%", va="center", fontsize=8.4, color=PALETTE["navy"])
    ax1.set_yticks(y, df_s["rule"])
    ax1.set_xlim(0, max(oracle_val + 8, 72))
    ax1.set_xlabel("First-week outage burden covered (%)")
    ax1.set_title(
        "A. 5-Year Pooled & LOO-Min Coverage (FY2021–FY2025)",
        loc="left",
        color=PALETTE["navy"],
        pad=12,
    )
    ax1.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["grid_gray"],
        fontsize=8.0,
    )
    ax1.spines["left"].set_visible(False)

    years = yearly_df["eval_year"].tolist()
    x = np.arange(len(years))
    highlight = [
        ("All four weeks", PALETTE["navy"], "o", "-"),
        ("First week only", PALETTE["orange"], "^", "--"),
        ("Omit largest month", PALETTE["teal"], "s", "-"),
        ("CVaR-50% lower tail", PALETTE["purple"], "D", "-."),
        ("Hybrid 50/50 shrinkage", PALETTE["gold"], "P", "-"),
    ]
    for name, color, mk, ls in highlight:
        if name in yearly_df.columns:
            ax2.plot(
                x,
                yearly_df[name].values,
                marker=mk,
                ls=ls,
                lw=2.0,
                ms=6,
                color=color,
                label=name,
            )
    ax2.plot(
        x,
        yearly_df["Ex-post Oracle"].values,
        ls=":",
        lw=1.6,
        color=PALETTE["slate"],
        label="Ex-post Oracle",
    )
    ax2.set_xticks(x, years)
    ax2.set_ylim(0, 92)
    ax2.set_ylabel("Annual held-out first-week coverage (%)")
    ax2.set_title(
        "B. Annual Generalization Across 5 Test Years",
        loc="left",
        color=PALETTE["navy"],
        pad=12,
    )
    ax2.grid(axis="y", ls=":", color=PALETTE["grid_gray"])
    ax2.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["grid_gray"],
        fontsize=7.9,
        ncol=2,
    )

    fig.tight_layout(w_pad=2.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_size_normalization_and_shrinkage(
    abs_summary: pd.DataFrame,
    rate_summary: pd.DataFrame,
    shrinkage_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 4: Absolute Customer-Hours vs. Per-1,000-Customer Rate + Shrinkage Frontier."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1))

    key_rules = [
        "All four weeks",
        "Hybrid 50/50 shrinkage",
        "Omit largest month",
        "CVaR-50% lower tail",
        "Log-dampened W1",
        "First week only",
    ]
    a_map = abs_summary.set_index("rule")["pooled_60m_coverage_pct"]
    r_map = rate_summary.set_index("rule")["pooled_60m_coverage_pct"]
    rules = [r for r in key_rules if r in a_map.index and r in r_map.index]
    y = np.arange(len(rules))[::-1]
    ax1.barh(
        y + 0.16,
        [a_map[r] for r in rules],
        height=0.28,
        color=PALETTE["navy"],
        label="Absolute customer-hours",
    )
    ax1.barh(
        y - 0.16,
        [r_map[r] for r in rules],
        height=0.28,
        color=PALETTE["gold"],
        label="Per-1,000-customer rate (ORNL MCC)",
    )
    for pos, r in zip(y, rules):
        ax1.text(a_map[r] + 0.8, pos + 0.16, f"{a_map[r]:.1f}%", va="center", fontsize=8.5, color=PALETTE["navy"])
        ax1.text(r_map[r] + 0.8, pos - 0.16, f"{r_map[r]:.1f}%", va="center", fontsize=8.5, color="#8A5A00")
    ax1.set_yticks(y, rules)
    ax1.set_xlim(0, 62)
    ax1.set_xlabel("Pooled 5-year test coverage (%)")
    ax1.set_title(
        "A. Volume vs. Size-Normalized (MCC) Evaluation",
        loc="left",
        color=PALETTE["navy"],
        pad=42,
    )
    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.01),
        ncol=1,
        frameon=False,
        fontsize=8.5,
    )
    ax1.spines["left"].set_visible(False)

    ax2.plot(
        shrinkage_df["lambda_w1"],
        shrinkage_df["pooled_5yr_pct"],
        marker="o",
        lw=2.2,
        ms=5,
        color=PALETTE["teal"],
        label="5-Year Rolling Pooled (FY2021–FY2025)",
    )
    if "baseline_2yr_pct" in shrinkage_df.columns:
        ax2.plot(
            shrinkage_df["lambda_w1"],
            shrinkage_df["baseline_2yr_pct"],
            marker="s",
            ls="--",
            lw=1.8,
            ms=4.5,
            color=PALETTE["orange"],
            label="2-Year Baseline (FY2025)",
        )
    ax2.set_ylim(38, 65)
    ax2.set_xlabel(r"First-week weight $\lambda$  (0 = All 4 weeks, 1 = First week only)")
    ax2.set_ylabel("Held-out first-week coverage (%)")
    ax2.set_title(
        "B. Bias–Variance Trade-Off Across Calendar Weighting",
        loc="left",
        color=PALETTE["navy"],
        pad=32,
    )
    ax2.grid(axis="y", ls=":", color=PALETTE["grid_gray"])
    ax2.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["grid_gray"],
        fontsize=8.4,
    )

    fig.tight_layout(w_pad=2.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_ml_and_online_learning(
    ml_summary: pd.DataFrame,
    hedge_weights: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 5: 60-Month Expanding ML & Hedge Online Learning Performance + Weight Trajectory."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.05, 1.15]}
    )

    df_m = ml_summary[ml_summary["method"] != "Monthly Hindsight Oracle"].sort_values(
        "pooled_60m_pct"
    )
    y = np.arange(len(df_m))
    bar_colors = [
        PALETTE["orange"]
        if "Online:" in m
        else (PALETTE["purple"] if "ML:" in m else PALETTE["navy"])
        for m in df_m["method"]
    ]
    ax1.barh(y, df_m["pooled_60m_pct"], height=0.58, color=bar_colors)
    for pos, v in zip(y, df_m["pooled_60m_pct"]):
        ax1.text(v + 0.6, pos, f"{v:.1f}%", va="center", fontsize=8.5, color=PALETTE["navy"])
    ax1.set_yticks(y, df_m["method"])
    ax1.set_xlim(0, df_m["pooled_60m_pct"].max() + 10)
    ax1.set_xlabel("Pooled 60-month first-week coverage (%)")
    ax1.set_title(
        "A. Monthly Dynamic Selection (60 Unseen Months)",
        loc="left",
        color=PALETTE["navy"],
        pad=12,
    )
    ax1.spines["left"].set_visible(False)

    x = np.arange(len(hedge_weights))
    palette_seq = [
        PALETTE["navy"],
        PALETTE["orange"],
        PALETTE["teal"],
        PALETTE["purple"],
        PALETTE["gold"],
        PALETTE["slate"],
    ]
    for col, col_c in zip(hedge_weights.columns, palette_seq):
        ax2.plot(x, hedge_weights[col].values, lw=2.0, color=col_c, label=col)
    tick_pos = np.arange(0, len(hedge_weights), 12)
    ax2.set_xticks(tick_pos, [hedge_weights.index[i] for i in tick_pos])
    ax2.set_ylim(-0.02, 0.72)
    ax2.set_ylabel("Hedge expert weight")
    ax2.set_xlabel("Evaluation cycle (month)")
    ax2.set_title(
        "B. Hedge Expert Weights Across 60 Months",
        loc="left",
        color=PALETTE["navy"],
        pad=12,
    )
    ax2.grid(axis="y", ls=":", color=PALETTE["grid_gray"])
    ax2.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["grid_gray"],
        fontsize=7.9,
        ncol=2,
    )

    fig.tight_layout(w_pad=2.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_clustering_archetypes(
    assign_df: pd.DataFrame,
    ari_mat: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 6: Exact MILP k-Medoids Archetypes (Severity vs. Consistency) + Geometry ARI."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.35, 0.85]}
    )

    colors = [
        PALETTE["navy"],
        PALETTE["teal"],
        PALETTE["orange"],
        PALETTE["purple"],
        PALETTE["gold"],
    ]
    for cid in sorted(assign_df["cluster_mahalanobis"].unique()):
        sub = assign_df[assign_df["cluster_mahalanobis"] == cid]
        med = sub[sub["is_medoid_mahalanobis"]]
        med_label = (
            f"Cluster {cid} (exemplar: {med.iloc[0]['county']}, {med.iloc[0]['state']})"
            if len(med)
            else f"Cluster {cid}"
        )
        sizes = 40 + 2.2 * sub["w1_ch_per_1k"].clip(upper=80)
        ax1.scatter(
            sub["w1_win_pct"],
            sub["share_pct"],
            s=sizes,
            color=colors[cid % len(colors)],
            alpha=0.84,
            edgecolors="white",
            linewidth=0.8,
            label=med_label,
            zorder=3,
        )
        if len(med):
            ax1.scatter(
                med["w1_win_pct"],
                med["share_pct"],
                s=165,
                facecolors="none",
                edgecolors=colors[cid % len(colors)],
                linewidth=2.0,
                zorder=4,
            )

    ax1.axhline(25, ls="--", color=PALETTE["slate"], lw=1.0)
    ax1.axvline(25, ls="--", color=PALETTE["slate"], lw=1.0)

    offsets = {
        "44007": (6, -3),   # Providence, RI
        "33003": (6, 2),    # Carroll, NH
        "44003": (6, -3),   # Kent, RI
        "50003": (6, 3),    # Bennington, VT
        "44001": (5, 4),    # Bristol, RI
        "33001": (-56, 7),  # Belknap, NH
        "50011": (-58, 5),  # Franklin, VT
    }
    notable = list(offsets.keys())
    for fips in notable:
        if fips in assign_df.index:
            row = assign_df.loc[fips]
            dx, dy = offsets[fips]
            ax1.annotate(
                f"{row['county']}, {row['state']}",
                (row["w1_win_pct"], row["share_pct"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=8.3,
                color=PALETTE["navy"],
            )

    ax1.set_xlim(9, 38.5)
    ax1.set_ylim(6, 61)
    ax1.set_xlabel("Consistency: Cycles where Week 1 was largest (%)")
    ax1.set_ylabel("Severity concentration: Pooled Week-1 share (%)")
    ax1.set_title(
        "A. Exact Mahalanobis k-Medoids Archetypes (29 Counties, 6-Yr)",
        loc="left",
        color=PALETTE["navy"],
        pad=12,
    )
    ax1.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=PALETTE["grid_gray"],
        fontsize=8.0,
    )
    ax1.grid(ls=":", color=PALETTE["grid_gray"], alpha=0.7)

    geoms = list(ari_mat.index)
    vals = ari_mat.to_numpy(dtype=float)
    im = ax2.imshow(vals, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax2.set_xticks(np.arange(len(geoms)), [g.capitalize() for g in geoms], rotation=20, ha="right")
    ax2.set_yticks(np.arange(len(geoms)), [g.capitalize() for g in geoms])
    for i in range(len(geoms)):
        for j in range(len(geoms)):
            txt_color = "white" if vals[i, j] > 0.6 else PALETTE["navy"]
            ax2.text(
                j,
                i,
                f"{vals[i, j]:.2f}",
                ha="center",
                va="center",
                color=txt_color,
                fontweight="bold",
                fontsize=10,
            )
    ax2.set_title(
        "B. Cross-Geometry Agreement\n(Adjusted Rand Index, k = 4)",
        loc="left",
        color=PALETTE["navy"],
        pad=12,
    )
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="ARI")

    fig.tight_layout(w_pad=2.2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
