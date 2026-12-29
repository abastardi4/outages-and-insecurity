"""Regression cases for the 6 a.m. input panels and published contrasts."""
import re

import pandas as pd
import pytest

from snap_outage.cli import validate_reference_panel_agreement
from snap_outage.config import DATA_PROC_DIR, REPO_ROOT, RESULTS_DIR
from snap_outage.prepare import load_reference_counties
from snap_outage.timing import load_weeks
from snap_outage.validation import (
    eligibility_crossover_event_sensitivity,
    list_stability_audit,
    shared_mask_calendar_comparison,
)


@pytest.mark.parametrize(
    "mutation,message",
    [
        ("later_rate", "food_pct mismatch"),
        ("missing", "county-week key"),
        ("duplicate", "county-week key"),
        ("total", "Overlapping"),
        ("eligibility", "above_state mismatch"),
    ],
)
def test_panel_guard(mutation, message):
    ref = load_reference_counties()
    short = load_weeks(DATA_PROC_DIR / "county_weeks_2023_2025.csv")
    long = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")
    if mutation == "later_rate":
        idx = short.index[short["fips"].duplicated()][0]
        short.loc[idx, "food_pct"] += 1
    elif mutation == "missing":
        short = short.drop(index=1)
    elif mutation == "duplicate":
        short = pd.concat([short, short.iloc[[1]]], ignore_index=True)
    elif mutation == "total":
        short.loc[short["week_ch"].first_valid_index(), "week_ch"] += 0.25
    elif mutation == "eligibility":
        ref.loc[0, "above_state"] = not bool(ref.loc[0, "above_state"])
    with pytest.raises(ValueError, match=message):
        validate_reference_panel_agreement(ref, short, long)


def test_published_contrasts():
    """Check every printed contrast using the same-target differences from the CSV."""
    matrix = pd.read_csv(RESULTS_DIR / "cross_week_matrix_4x4.csv").set_index("predictor")
    cols = [f"future_w{i}_pct" for i in range(1, 5)]
    delta = matrix[cols] - matrix.loc["All four weeks", cols]
    contrast = delta.iloc[:, 0] - delta.iloc[:, 1:].mean(axis=1)
    lines = (REPO_ROOT / "docs" / "findings.md").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("| Historical Predictor"))
    seen = set()
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        cells = [v.strip().replace("**", "") for v in line.strip("|").split("|")]
        key = cells[0].replace("–", "-")
        assert key not in seen
        seen.add(key)
        number = re.match(r"[-+]?\d+\.\d+", cells[-1])
        assert number is not None
        assert matrix.at[key, "contrast_vs_all4_pp"] == pytest.approx(contrast[key], abs=1e-9)
        assert float(number.group()) == round(contrast[key], 2), key
    assert seen == set(matrix.index)


def test_list_stability_audit_exact_counts():
    """Verify direct county-list turnover rates across 143 (pool 15) and 93 (pool 29) deletions."""
    ref = load_reference_counties()
    focus = sorted(ref.loc[ref["above_state"], "fips"].tolist())
    all29 = sorted(ref["fips"].tolist())
    weeks_6yr = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")

    summary, details = list_stability_audit(weeks_6yr, focus, all29, k=3)
    assert len(details) == (143 + 93) * 3
    idx = summary.set_index(["train_availability_pool", "rule"])

    assert int(idx.loc[(15, "First week only"), "changed_lists"]) == 9
    assert int(idx.loc[(15, "First week only"), "cycles_changing_any_year"]) == 4
    assert int(idx.loc[(15, "All four weeks"), "changed_lists"]) == 9
    assert int(idx.loc[(15, "All four weeks"), "cycles_changing_any_year"]) == 5
    assert int(idx.loc[(15, "Omit largest month"), "changed_lists"]) == 18
    assert int(idx.loc[(15, "Omit largest month"), "cycles_changing_any_year"]) == 9
    assert int(idx.loc[(15, "Omit largest month"), "total_replacements"]) == 20
    assert int(idx.loc[(15, "Omit largest month"), "max_replacements"]) == 2

    assert int(idx.loc[(29, "First week only"), "changed_lists"]) == 5
    assert int(idx.loc[(29, "All four weeks"), "changed_lists"]) == 15
    assert int(idx.loc[(29, "Omit largest month"), "changed_lists"]) == 8

    assert int(idx.loc[(15, "First week only"), "years_changed_vs_other_pool"]) == 3
    assert int(idx.loc[(15, "All four weeks"), "years_changed_vs_other_pool"]) == 4
    assert int(idx.loc[(15, "Omit largest month"), "years_changed_vs_other_pool"]) == 4


def test_eligibility_crossover_event_sensitivity_and_pairs():
    """Verify Gamma=1 ranks #1 of 10 on strict history and two evaluation months drive the entire +18.04 pp gain."""
    ref = load_reference_counties()
    focus = sorted(ref.loc[ref["above_state"], "fips"].tolist())
    all29 = sorted(ref["fips"].tolist())
    weeks_6yr = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")

    all_rules, event_sens, g1_pairs = eligibility_crossover_event_sensitivity(
        weeks_6yr, focus, all29, k=3
    )
    assert len(all_rules) == 10
    assert all_rules.iloc[0]["rule"] == "Omit largest month"
    assert int(all_rules.iloc[0]["rank_strict_29"]) == 1
    assert float(all_rules.iloc[0]["strict_29_pct"]) == pytest.approx(51.89116, abs=1e-4)

    g1_ev = event_sens[event_sens["rule"] == "Omit largest month"].set_index("omitted_cycles")
    assert float(g1_ev.loc["none", "strict_minus_original_pp"]) == pytest.approx(18.04023, abs=1e-4)
    assert float(g1_ev.loc["2024-04", "strict_minus_original_pp"]) == pytest.approx(8.38879, abs=1e-4)
    assert float(g1_ev.loc["2020-12", "strict_minus_original_pp"]) == pytest.approx(13.81524, abs=1e-4)
    assert float(g1_ev.loc["2024-04|2020-12", "strict_minus_original_pp"]) == pytest.approx(-0.57695, abs=1e-4)
    assert float(g1_ev.loc["none", "net_diff_ch"]) == pytest.approx(980386.75, abs=1e-6)
    assert float(g1_ev.loc["2024-04|2020-12", "net_diff_ch"]) == pytest.approx(-17168.50, abs=1e-6)

    assert len(g1_pairs) == 1711
    assert int(g1_pairs["reversal"].sum()) == 1
    assert str(g1_pairs.iloc[0]["cycle_a"]) == "2020-12"
    assert str(g1_pairs.iloc[0]["cycle_b"]) == "2024-04"


def test_shared_mask_calendar_comparison():
    """Verify shared-mask calendar control moves only Week 4 (24.77% -> 23.90%)."""
    ref = load_reference_counties()
    focus = sorted(ref.loc[ref["above_state"], "fips"].tolist())
    weeks_6yr = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")
    cd = pd.read_csv(DATA_PROC_DIR / "common_date_windows_2019_2025.csv", dtype={"fips": str})
    cd["fips"] = cd["fips"].str.zfill(5)

    cal = shared_mask_calendar_comparison(weeks_6yr, cd, focus, k=3).set_index(["mask", "predictor"])
    assert float(cal.loc[("original", "Week 4"), "coverage_pct"]) == pytest.approx(24.7669, abs=1e-3)
    assert float(cal.loc[("shared", "Week 4"), "coverage_pct"]) == pytest.approx(23.8965, abs=1e-3)
    assert float(cal.loc[("shared", "Week 1"), "coverage_pct"]) == pytest.approx(45.0850, abs=1e-3)
    assert float(cal.loc[("shared", "Day 5 everywhere"), "coverage_pct"]) == pytest.approx(50.0610, abs=1e-3)
    assert float(cal.loc[("shared", "Day 1 everywhere"), "coverage_pct"]) == pytest.approx(44.4750, abs=1e-3)


@pytest.mark.parametrize(
    "year,events,n",
    [
        (2021, {"none", "2020-12"}, 11),
        (2022, {"none"}, 12),
        (2024, {"none", "2024-04"}, 12),
        (2025, {"none"}, 12),
    ],
)
def test_event_subset_omissions_and_relative_reversals(year, events, n):
    ref = load_reference_counties()
    focus = sorted(ref.loc[ref["above_state"], "fips"].tolist())
    weeks = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")
    scores, omissions, pairs = eligibility_crossover_event_sensitivity(
        weeks, focus, ref["fips"], eval_years=[year]
    )
    assert set(scores.n_scored) == {n}
    assert set(omissions.omitted_cycles) == events
    assert len(omissions) == 3 * len(events)
    assert len(pairs) == n * (n - 1) // 2
    baseline = scores.set_index("rule").at["Omit largest month", "strict_minus_original_pp"]
    if year == 2022:
        assert baseline < 0
    elif year == 2025:
        assert baseline == 0
    delta = pairs.strict_minus_original_pp
    expected = ((baseline < 0) & (delta > 0)) | ((baseline > 0) & (delta < 0))
    assert (pairs.reversal == expected).all()


@pytest.mark.parametrize("years", [[], [2024, 2024], [2020], [2026]])
def test_invalid_event_years(years):
    with pytest.raises(ValueError, match="eval_years"):
        eligibility_crossover_event_sensitivity(pd.DataFrame(), [], [], eval_years=years)


def test_negative_baseline_reversals():
    from snap_outage.validation import (
        paired_month_deletion_sensitivity,
        rolling_5yr_decision_diagnostics,
    )
    ref = load_reference_counties()
    ids = ref.loc[ref.above_state, "fips"].tolist()
    w = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")
    midnight = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025_midnight.csv")
    audit = paired_month_deletion_sensitivity(w, ids, k=2)
    cap, _, pairs = rolling_5yr_decision_diagnostics(w, midnight, ids, k=2)
    assert cap.loc[cap.k == 2, "pooled_gap_pp"].item() < 0
    assert len(pairs) == 1711
    for frame, expected in [(audit["delete_test"], 0), (audit["delete_train"], 3),
                            (audit["delete_both"], 3), (pairs, 2)]:
        assert (frame.reversal == (frame.diff_w1_minus_all4_pp > 0)).all()
        assert frame.reversal.sum() == expected
