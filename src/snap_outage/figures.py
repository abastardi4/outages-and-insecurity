"""Three clean graphics for the SNAP issuance and power outage study."""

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


def plot_county_timing(
    focus_2yr: pd.DataFrame,
    focus_6yr: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 1: County first-week outage share and single-month omission floor (2-yr vs 6-yr)."""
    _apply_style()
    r2 = focus_2yr.sort_values("share_pct")
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.6), sharey=True)
    y = np.arange(len(r2))
    labels = (r2["county"] + ", " + r2["state"]).tolist()

    def _panel(ax, df: pd.DataFrame, title: str, subtitle: str) -> None:
        df_ord = df.loc[r2.index]
        ax.axvline(25, ls="--", color=PALETTE["slate"], lw=1.2)
        ax.hlines(y, df_ord["lowest_pct"], df_ord["share_pct"], color=PALETTE["light_gray"], lw=3.2, zorder=1)
        ax.scatter(df_ord["share_pct"], y, color=PALETTE["navy"], s=52, label="All matched cycles", zorder=3)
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
        ax.set_ylim(-0.9, len(r2) - 0.2)
        ax.set_xticks([0, 10, 20, 25, 30, 40, 50, 60, 70])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(PALETTE["grid_gray"])
        ax.tick_params(axis="both", length=0, pad=6)
        ax.set_xlabel("First-week share of reported customer-hours (%)", labelpad=8)
        ax.set_title(f"{title}\n{subtitle}", loc="left", color=PALETTE["navy"], fontsize=10.5, pad=10)
        ax.text(26.0, -0.65, "25% equal-time reference", color=PALETTE["slate"], fontsize=8.3, va="bottom")

    _panel(
        axes[0],
        r2,
        "A. 2-Year Baseline (Oct 2023 – Sep 2025)",
        "Only Carroll and Belknap stay above 25% after omitting any single cycle",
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

    _panel(
        axes[1],
        focus_6yr,
        "B. 6-Year Window (Oct 2019 – Sep 2025)",
        "4 of 15 stay >25%: Providence, Carroll, Bennington, Belknap",
    )

    fig.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.11, wspace=0.12)
    fig.text(
        0.02,
        0.012,
        "Source: EAGLE-I v4 (ORNL) and March 2026 County Health Rankings (2023 Map the Meal Gap). Units: electric customer-hours.",
        fontsize=8.2,
        color=PALETTE["slate"],
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_decision_comparison(
    scores_all: pd.Series,
    scores_no_jul: pd.Series,
    capacities_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 2: FY2025 baseline winner reversal (July 2025) and capacity sweep (k=1..5)."""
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
            ax1.text(val + 1.0, pos + offset, f"{val:.1f}%", va="center", fontsize=9.3, color=PALETTE["navy"])
    ax1.set_yticks(y, rules)
    ax1.set_xlim(0, 76)
    ax1.set_ylim(-0.55, len(rules) - 0.35)
    ax1.set_xlabel("Share of eligible first-week customer-hours (%)")
    ax1.set_title("A. Three-County Test Coverage & July 2025 Reversal", loc="left", color=PALETTE["navy"], pad=42)
    ax1.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.01), ncol=1, frameon=False, fontsize=8.6)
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
        ax2.plot(ks, capacities_df[col].to_numpy(), marker=markers[col], lw=2.2, ms=6.5, color=colors[col], label=col)
    ax2.set_xticks(ks)
    ax2.set_ylim(0, 92)
    ax2.set_xlabel("Selection capacity (k counties)")
    ax2.set_ylabel("Held-out first-week coverage (%)")
    ax2.set_title("B. Held-Out Coverage Across Capacities (k = 1 to 5)", loc="left", color=PALETTE["navy"], pad=42)
    ax2.grid(axis="y", ls=":", color=PALETTE["grid_gray"])
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=PALETTE["grid_gray"], fontsize=8.6)

    fig.tight_layout(w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_rolling_validation(
    summary_abs: pd.DataFrame,
    summary_rate: pd.DataFrame,
    ml_summary: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 3: 5-year rolling OR (absolute vs per-1k MCC) and 60-month ML vs Online Hedge."""
    _apply_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )

    rules = [
        "All four weeks",
        "First week only",
        "Omit largest month",
        "Omit 2 largest (G=2)",
        "CVaR-50% lower tail",
        "Minimax rel. regret",
        "Log-dampened W1",
    ]
    a_map = summary_abs.set_index("rule")["pooled_60m_coverage_pct"]
    r_map = summary_rate.set_index("rule")["pooled_60m_coverage_pct"]
    y = np.arange(len(rules))[::-1]
    ax1.barh(y + 0.16, [a_map[r] for r in rules], height=0.28, color=PALETTE["navy"], label="Absolute customer-hours (15 screened)")
    ax1.barh(y - 0.16, [r_map[r] for r in rules], height=0.28, color=PALETTE["gold"], label="Per-1,000-customer rate (ORNL MCC)")
    for pos, r in zip(y, rules):
        ax1.text(a_map[r] + 0.8, pos + 0.16, f"{a_map[r]:.1f}%", va="center", fontsize=8.4, color=PALETTE["navy"])
        ax1.text(r_map[r] + 0.8, pos - 0.16, f"{r_map[r]:.1f}%", va="center", fontsize=8.4, color="#8A5A00")
    ax1.set_yticks(y, rules)
    ax1.set_xlim(0, 62)
    ax1.set_xlabel("Pooled 5-year test coverage (%, FY2021–FY2025)")
    ax1.set_title("A. Annual Rules: Absolute Volume vs. Rate-Normalized", loc="left", color=PALETTE["navy"], pad=42)
    ax1.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.01), ncol=1, frameon=False, fontsize=8.5)
    ax1.spines["left"].set_visible(False)

    keep_ml = [
        "Expanding W1 Only",
        "Online: Hedge Top-Expert",
        "Online: Hedge Consensus",
        "Expanding All-4-Weeks",
        "Last 3 First Weeks",
        "ML: Decision Tree",
        "ML: Random Forest",
        "ML: Gradient Boosting",
        "ML: Ridge (log1p)",
    ]
    df_m = ml_summary[ml_summary["method"].isin(keep_ml)].sort_values("pooled_60m_pct")
    y2 = np.arange(len(df_m))
    bar_colors = [
        PALETTE["orange"]
        if "Online:" in m
        else (PALETTE["purple"] if "ML:" in m else PALETTE["navy"])
        for m in df_m["method"]
    ]
    ax2.barh(y2, df_m["pooled_60m_pct"], height=0.56, color=bar_colors)
    for pos, v in zip(y2, df_m["pooled_60m_pct"]):
        ax2.text(v + 0.6, pos, f"{v:.1f}%", va="center", fontsize=8.5, color=PALETTE["navy"])
    ax2.set_yticks(y2, df_m["method"])
    ax2.set_xlim(0, df_m["pooled_60m_pct"].max() + 9)
    ax2.set_xlabel("Pooled 60-month test coverage (%, Oct 2020 – Sep 2025)")
    ax2.set_title("B. Monthly Updating: ML vs. Online Hedge", loc="left", color=PALETTE["navy"], pad=42)
    ax2.spines["left"].set_visible(False)

    fig.tight_layout(w_pad=2.4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
