"""Exactness, lexicographic tie-breaking, near-tie, and 75-fold enumeration tests for Gurobi MILPs."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from snap_outage.config import DATA_PROC_DIR, SHORT_TEST_START, SHORT_TRAIN_END
from snap_outage.optimization import (
    choose_all_rules,
    exact_lower_cvar,
    solve_cvar_milp,
    solve_gamma_robust_bruteforce,
    solve_gamma_robust_milp,
    solve_minimax_regret_milp,
)
from snap_outage.prepare import load_reference_counties
from snap_outage.timing import load_weeks
from snap_outage.validation import split_history


@pytest.fixture(scope="module")
def train_w1() -> pd.DataFrame:
    weeks = load_weeks(DATA_PROC_DIR / "county_weeks_2023_2025.csv")
    ref = load_reference_counties()
    focus_fips = ref.loc[ref["above_state"], "fips"].tolist()
    _, w1_tr, _ = split_history(
        weeks, focus_fips, train_end=SHORT_TRAIN_END, test_start=SHORT_TEST_START
    )
    return w1_tr


@pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("gamma", [0, 1, 2, 3])
def test_gamma_robust_milp_matches_bruteforce(train_w1: pd.DataFrame, k: int, gamma: int) -> None:
    milp_res = solve_gamma_robust_milp(train_w1, k=k, gamma=gamma)
    bf_res = solve_gamma_robust_bruteforce(train_w1, k=k, gamma=gamma)
    assert len(milp_res.selected_fips) == k
    assert milp_res.objective_value == pytest.approx(bf_res.objective_value, rel=1e-9, abs=1e-6)
    assert set(milp_res.selected_fips) == set(bf_res.selected_fips)


@pytest.mark.parametrize("alpha", [0.25, 0.50])
def test_cvar_milp_matches_bruteforce(train_w1: pd.DataFrame, alpha: float) -> None:
    k = 3
    milp_res = solve_cvar_milp(train_w1, k=k, alpha=alpha)
    W = train_w1.to_numpy(dtype=float)
    _, N = W.shape

    best_val = -np.inf
    for sub in combinations(range(N), k):
        val = exact_lower_cvar(W[:, list(sub)].sum(axis=1), alpha=alpha)
        if val > best_val:
            best_val = val

    chosen_idx = [list(train_w1.columns).index(c) for c in milp_res.selected_fips]
    chosen_val = exact_lower_cvar(W[:, chosen_idx].sum(axis=1), alpha=alpha)
    assert chosen_val == pytest.approx(best_val, rel=1e-8, abs=1e-5)
    assert milp_res.objective_value == pytest.approx(best_val, rel=1e-8, abs=1e-5)


def test_minimax_relative_regret_milp_matches_bruteforce(train_w1: pd.DataFrame) -> None:
    k = 3
    milp_res = solve_minimax_regret_milp(train_w1, k=k, relative=True)
    W = train_w1.to_numpy(dtype=float)
    _, N = W.shape
    y_star = np.sort(W, axis=1)[:, -k:].sum(axis=1)

    best_regret = np.inf
    for sub in combinations(range(N), k):
        monthly = W[:, list(sub)].sum(axis=1)
        reg = float(np.max(1.0 - monthly / y_star))
        if reg < best_regret:
            best_regret = reg

    chosen_idx = [list(train_w1.columns).index(c) for c in milp_res.selected_fips]
    chosen_reg = float(np.max(1.0 - W[:, chosen_idx].sum(axis=1) / y_star))
    assert chosen_reg == pytest.approx(best_regret, rel=1e-8, abs=1e-6)
    assert milp_res.objective_value == pytest.approx(best_regret, rel=1e-8, abs=1e-6)


def test_lexicographic_tie_breaking_independent_of_column_order() -> None:
    equal = pd.DataFrame(
        np.ones((6, 5)), columns=["05001", "04001", "03001", "02001", "01001"]
    )
    for fn, kwargs in [
        (solve_gamma_robust_milp, {"k": 2, "gamma": 1}),
        (solve_cvar_milp, {"k": 2, "alpha": 0.50}),
        (solve_minimax_regret_milp, {"k": 2, "relative": True}),
    ]:
        res = fn(equal, **kwargs)
        assert res.selected_fips == ["01001", "02001"]


@pytest.mark.parametrize(
    "base,diff,expected_fips",
    [
        (1_000_000_000.0, 0.25, "00002"),
        (1_000_000.0, 0.0005, "00002"),
        (1.0, 1e-7, "00002"),
        (1.0, 0.0, "00001"),
        (1000.0, 0.25, "00002"),
    ],
)
def test_gamma_milp_preserves_strict_optimum_on_near_ties(
    base: float, diff: float, expected_fips: str
) -> None:
    q = pd.DataFrame([[base, base + diff]], columns=["00001", "00002"])
    milp_res = solve_gamma_robust_milp(q, k=1, gamma=0)
    bf_res = solve_gamma_robust_bruteforce(q, k=1, gamma=0)
    assert milp_res.selected_fips == [expected_fips]
    assert milp_res.selected_fips == bf_res.selected_fips
    assert milp_res.objective_gap == pytest.approx(0.0, abs=1e-12)


def test_cvar_unperturbed_objective_and_odd_length_fixture() -> None:
    res_even = solve_cvar_milp(pd.DataFrame([[1e6], [1.0]], columns=["01001"]), k=1, alpha=0.50)
    assert res_even.selected_fips == ["01001"]
    assert res_even.objective_value == pytest.approx(1.0, abs=1e-12)

    res_odd = solve_cvar_milp(
        pd.DataFrame([[10.0], [20.0], [100.0]], columns=["01001"]), k=1, alpha=0.50
    )
    assert res_odd.objective_value == pytest.approx(40.0 / 3.0, abs=1e-12)


def test_optimization_input_validation() -> None:
    good = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], columns=["01001", "02001"])
    with pytest.raises(ValueError):
        solve_gamma_robust_milp(pd.DataFrame(), k=1, gamma=0)
    with pytest.raises(ValueError):
        solve_gamma_robust_milp(good, k=0, gamma=0)
    with pytest.raises(ValueError):
        solve_gamma_robust_milp(good, k=3, gamma=0)
    with pytest.raises(ValueError):
        solve_gamma_robust_milp(good, k=1, gamma=2)
    with pytest.raises(ValueError):
        solve_cvar_milp(good.replace(1.0, -1.0), k=1, alpha=0.5)
    with pytest.raises(ValueError):
        solve_cvar_milp(good.replace(1.0, np.nan), k=1, alpha=0.5)
    with pytest.raises(ValueError):
        solve_minimax_regret_milp(pd.DataFrame(np.zeros((2, 2)), columns=["01001", "02001"]), k=1)


def test_all_75_annual_gurobi_solves_match_exhaustive_enumeration() -> None:
    weeks = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")
    ref = load_reference_counties().set_index("fips")
    focus = sorted(ref.index[ref["above_state"]].tolist())
    all_ids = sorted(ref.index.tolist())

    checked = 0
    for cohort_ids, norm in [(focus, False), (focus, True), (all_ids, False)]:
        for yr in range(2021, 2026):
            all_tr, w1_tr, _ = split_history(
                weeks,
                cohort_ids,
                train_end=f"{yr - 1}-08",
                test_start=f"{yr - 1}-10",
                test_end=f"{yr}-09",
                normalize_per_1k=ref["customers_modeled"] if norm else None,
            )
            picks = choose_all_rules(all_tr, w1_tr, k=3)
            z = w1_tr.to_numpy(dtype=float)
            M, N = z.shape
            combos = np.array(list(combinations(range(N), 3)))
            monthly = z[:, combos].sum(axis=2)
            ordered = np.sort(monthly, axis=0)
            ceilings = np.sort(z, axis=1)[:, -3:].sum(axis=1)

            exact_vals = {
                "Omit largest month": ordered[:-1].sum(axis=0),
                "Omit 2 largest (G=2)": ordered[:-2].sum(axis=0),
                "Omit 3 largest (G=3)": ordered[:-3].sum(axis=0),
                "CVaR-50% lower tail": (
                    ordered[: M // 2].sum(axis=0) + (M % 2) * 0.5 * ordered[M // 2]
                )
                / (0.5 * M),
                "Minimax rel. regret": (
                    monthly[ceilings > 0] / ceilings[ceilings > 0, None]
                ).min(axis=0),
            }
            for rule, arr in exact_vals.items():
                idx = sorted(w1_tr.columns.get_loc(f) for f in picks[rule])
                chosen_val = float(arr[(combos == idx).all(axis=1)][0])
                assert chosen_val == pytest.approx(float(arr.max()), rel=1e-9, abs=1e-8)
                checked += 1

    assert checked == 75
