"""Exactness tests verifying MILP solutions match exhaustive brute-force optima."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from snap_outage.config import BASELINE_TEST_START, BASELINE_TRAIN_END, DATA_PROC_DIR
from snap_outage.optimization import (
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
        weeks, focus_fips, train_end=BASELINE_TRAIN_END, test_start=BASELINE_TEST_START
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
    M, N = W.shape

    def exact_lower_cvar(monthly: np.ndarray) -> float:
        # Exact Rockafellar-Uryasev lower CVaR for uniform discrete scenarios
        s = np.sort(monthly)
        q = alpha * M
        full = int(np.floor(q))
        frac = q - full
        total = s[:full].sum() + (frac * s[full] if full < M else 0.0)
        return float(total / q)

    best_val = -np.inf
    for sub in combinations(range(N), k):
        val = exact_lower_cvar(W[:, list(sub)].sum(axis=1))
        if val > best_val:
            best_val = val

    chosen_idx = [list(train_w1.columns).index(c) for c in milp_res.selected_fips]
    chosen_val = exact_lower_cvar(W[:, chosen_idx].sum(axis=1))
    assert chosen_val == pytest.approx(best_val, rel=1e-8, abs=1e-5)


def test_minimax_relative_regret_milp_matches_bruteforce(train_w1: pd.DataFrame) -> None:
    k = 3
    milp_res = solve_minimax_regret_milp(train_w1, k=k, relative=True)
    W = train_w1.to_numpy(dtype=float)
    M, N = W.shape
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
