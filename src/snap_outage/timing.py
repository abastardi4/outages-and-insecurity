"""Phase 2: SNAP-relative timing analysis, sensitivity checks, and data quality audits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PIVOT_KEYS = ["state", "county", "fips", "food_pct", "state_food_pct", "cycle"]


def load_weeks(path: Path | str) -> pd.DataFrame:
    """Load a county-week panel preserving 5-digit FIPS codes as text."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Processed county-week panel not found: {p}")
    df = pd.read_csv(p, dtype={"fips": str})
    df["fips"] = df["fips"].str.zfill(5)
    return df


def compare_weeks(data: pd.DataFrame, measure: str = "week_ch") -> pd.DataFrame:
    """Pivot weekly measures to county-cycles requiring all 4 weeks to be observed."""
    table = (
        data.pivot(index=PIVOT_KEYS, columns="week", values=measure)
        .dropna()
        .reset_index()
    )
    table["total"] = table[[1, 2, 3, 4]].sum(axis=1)
    table["largest"] = table[1] > table[[2, 3, 4]].max(axis=1)
    return table


def pooled_first_week_share(table: pd.DataFrame, group: str | list[str]) -> pd.Series:
    """Compute pooled first-week share (%) = 100 * sum(W1) / sum(W1..W4)."""
    grouped = table.groupby(group)
    return 100.0 * grouped[1].sum() / grouped["total"].sum()


def _gini(values: np.ndarray) -> float:
    """Compute Gini concentration coefficient for nonnegative monthly burdens."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr) & (arr >= 0)]
    if len(arr) == 0 or arr.sum() == 0:
        return 0.0
    arr = np.sort(arr)
    n = len(arr)
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(idx * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)


def state_timing_summary(
    cycles: pd.DataFrame, drop_cycle: str = "2024-04"
) -> pd.DataFrame:
    """State-level pooled first-week share, focal storm omission, and LOO bounds."""
    all_share = pooled_first_week_share(cycles, "state")
    no_drop = pooled_first_week_share(cycles[cycles["cycle"] != drop_cycle], "state")
    dropped = pd.DataFrame(
        {
            m: pooled_first_week_share(cycles[cycles["cycle"] != m], "state")
            for m in sorted(cycles["cycle"].unique())
        }
    )
    return pd.DataFrame(
        {
            "all_cycles_pct": all_share,
            f"without_{drop_cycle}_pct": no_drop,
            "loo_min_pct": dropped.min(axis=1),
            "loo_min_omitted": dropped.idxmin(axis=1),
            "loo_max_pct": dropped.max(axis=1),
            "matched_county_cycles": cycles.groupby("state").size(),
            "w1_largest_pct": 100.0 * cycles.groupby("state")["largest"].mean(),
        }
    )


def summarize_counties(
    table: pd.DataFrame, reference: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Compute per-county timing concentration, LOO bounds, and per-cycle intensity metrics."""
    info = (
        table.drop_duplicates("fips")
        .set_index("fips")[["state", "county", "food_pct", "state_food_pct"]]
        .copy()
    )
    info["above_state"] = info["food_pct"] > info["state_food_pct"]
    info["cycles"] = table.groupby("fips").size()
    info["w1_largest"] = table.groupby("fips")["largest"].sum().astype(int)
    info["w1_win_pct"] = 100.0 * info["w1_largest"] / info["cycles"]
    info["w1_ch"] = table.groupby("fips")[1].sum()
    info["all4_ch"] = table.groupby("fips")["total"].sum()
    info["share_pct"] = pooled_first_week_share(table, "fips")

    dropped = pd.DataFrame(
        {
            m: pooled_first_week_share(table[table["cycle"] != m], "fips")
            for m in sorted(table["cycle"].unique())
        }
    )
    info["lowest_pct"] = dropped.min(axis=1)
    info["highest_pct"] = dropped.max(axis=1)
    info["omitted_cycle"] = dropped.idxmin(axis=1)

    info["w1_median_ch"] = table.groupby("fips")[1].median()
    info["w1_max_month_ch"] = table.groupby("fips")[1].max()
    info["w1_top1_month_share_pct"] = (
        100.0 * info["w1_max_month_ch"] / info["w1_ch"].replace(0, np.nan)
    )
    info["w1_month_gini"] = table.groupby("fips")[1].apply(lambda s: _gini(s.to_numpy()))

    if reference is not None and "customers_modeled" in reference.columns:
        cust_map = reference.set_index("fips")["customers_modeled"]
        info["customers_modeled_2022"] = info.index.map(cust_map)
        info["w1_ch_per_1k"] = info["w1_ch"] / (info["customers_modeled_2022"] / 1000.0)
        info["w1_ch_per_1k_per_cycle"] = info["w1_ch_per_1k"] / info["cycles"]
        info["all4_ch_per_1k"] = info["all4_ch"] / (info["customers_modeled_2022"] / 1000.0)

    return info.sort_values(["share_pct", "county"], ascending=[False, True])


def window_sensitivity(weeks: pd.DataFrame) -> pd.DataFrame:
    """Compare full 7-day vs. first-72-hour shares on identical matched cycles."""
    c7 = compare_weeks(weeks, "week_ch")
    c72 = compare_weeks(weeks, "first72_ch")
    same = c7.merge(c72[["fips", "cycle"]], on=["fips", "cycle"], validate="one_to_one")
    s72 = summarize_counties(c72)
    return pd.DataFrame(
        {
            "state": s72["state"],
            "county": s72["county"],
            "above_state": s72["above_state"],
            "matched_72h_cycles": s72["cycles"],
            "share_7d_same_cycles_pct": pooled_first_week_share(same, "fips"),
            "share_72h_pct": s72["share_pct"],
            "lowest_72h_pct": s72["lowest_pct"],
            "omitted_72h_cycle": s72["omitted_cycle"],
        }
    ).sort_values(["share_72h_pct", "county"], ascending=[False, True])


def anchor_sensitivity(
    weeks_6am: pd.DataFrame, weeks_midnight: pd.DataFrame
) -> pd.DataFrame:
    """Compare 6 a.m. Eastern vs. midnight Eastern cycle anchor on common matched county-cycles."""
    c6 = compare_weeks(weeks_6am)
    c0 = compare_weeks(weeks_midnight)
    common = c6[["fips", "cycle"]].merge(c0[["fips", "cycle"]], on=["fips", "cycle"], how="inner")
    c6_common = c6.merge(common, on=["fips", "cycle"], validate="one_to_one")
    c0_common = c0.merge(common, on=["fips", "cycle"], validate="one_to_one")

    s6 = summarize_counties(c6_common)
    s0 = summarize_counties(c0_common)
    return pd.DataFrame(
        {
            "state": s6["state"],
            "county": s6["county"],
            "above_state": s6["above_state"],
            "common_matched_cycles": s6["cycles"],
            "identical_cycle_set": len(common) == len(c6) == len(c0),
            "share_6am_pct": s6["share_pct"],
            "share_midnight_pct": s0["share_pct"],
            "diff_share_pp": s0["share_pct"] - s6["share_pct"],
            "lowest_6am_pct": s6["lowest_pct"],
            "lowest_midnight_pct": s0["lowest_pct"],
            "diff_lowest_pp": s0["lowest_pct"] - s6["lowest_pct"],
            "w1_largest_6am": s6["w1_largest"],
            "w1_largest_midnight": s0["w1_largest"],
        }
    ).sort_values(["share_6am_pct", "county"], ascending=[False, True])


def audit_peaks_above_mcc(weeks: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Identify county-weeks whose peak recorded count exceeds static 2022 modeled accounts."""
    merged = weeks.merge(
        reference[["fips", "customers_modeled"]], on="fips", validate="many_to_one"
    )
    over = merged[merged["week_peak"] > merged["customers_modeled"]].copy()
    over["peak_to_mcc_ratio"] = over["week_peak"] / over["customers_modeled"]
    cols = [
        "fips",
        "state",
        "county",
        "cycle",
        "week",
        "week_peak",
        "customers_modeled",
        "peak_to_mcc_ratio",
    ]
    return over[cols].sort_values(["fips", "cycle", "week"]).reset_index(drop=True)


def nonparametric_timing_tests(county_summary: pd.DataFrame) -> dict[str, float]:
    """Descriptive rank & group-median summaries (exploratory nominal p-values)."""
    above = county_summary[county_summary["above_state"]]
    at_or_below = county_summary[~county_summary["above_state"]]

    rho_share, p_share = stats.spearmanr(
        county_summary["food_pct"], county_summary["share_pct"]
    )
    rho_win, p_win = stats.spearmanr(
        county_summary["food_pct"], county_summary["w1_win_pct"]
    )
    u_stat, p_u = stats.mannwhitneyu(
        above["share_pct"], at_or_below["share_pct"], alternative="two-sided"
    )
    total_wins = int(county_summary["w1_largest"].sum())
    total_cycles = int(county_summary["cycles"].sum())
    res = {
        "n_counties": int(len(county_summary)),
        "n_above_state": int(len(above)),
        "n_at_or_below_state": int(len(at_or_below)),
        "spearman_food_vs_w1_share_rho": float(rho_share),
        "spearman_food_vs_w1_share_nominal_p": float(p_share),
        "spearman_food_vs_w1_winrate_rho": float(rho_win),
        "spearman_food_vs_w1_winrate_nominal_p": float(p_win),
        "mannwhitney_above_vs_at_or_below_u": float(u_stat),
        "mannwhitney_above_vs_at_or_below_nominal_p": float(p_u),
        "median_share_above_state_pct": float(above["share_pct"].median()),
        "median_share_at_or_below_state_pct": float(at_or_below["share_pct"].median()),
        "pooled_w1_win_rate_pct": float(100.0 * total_wins / total_cycles),
    }
    if "w1_ch_per_1k" in county_summary.columns:
        rho_rate, p_rate = stats.spearmanr(
            county_summary["food_pct"], county_summary["w1_ch_per_1k"]
        )
        rho_pc, p_pc = stats.spearmanr(
            county_summary["food_pct"], county_summary["w1_ch_per_1k_per_cycle"]
        )
        res["spearman_food_vs_per1k_w1_total_rho"] = float(rho_rate)
        res["spearman_food_vs_per1k_w1_total_nominal_p"] = float(p_rate)
        res["spearman_food_vs_per1k_w1_per_cycle_rho"] = float(rho_pc)
        res["spearman_food_vs_per1k_w1_per_cycle_nominal_p"] = float(p_pc)
    return res
