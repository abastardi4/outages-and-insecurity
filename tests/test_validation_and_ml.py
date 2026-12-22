"""Anti-leakage, solver parity (Gurobi vs HiGHS), and online Hedge invariant tests."""

from __future__ import annotations

import numpy as np
import pytest

from snap_outage.config import BASELINE_TEST_START, BASELINE_TRAIN_END, DATA_PROC_DIR
from snap_outage.ml_online import run_expanding_ml_and_online_learning
from snap_outage.optimization import (
    detect_solver,
    solve_cvar_milp,
    solve_gamma_robust_milp,
    solve_minimax_regret_milp,
)
from snap_outage.prepare import load_reference_counties
from snap_outage.timing import load_weeks
from snap_outage.validation import split_history


def test_split_history_rejects_temporal_leakage() -> None:
    weeks = load_weeks(DATA_PROC_DIR / "county_weeks_2023_2025.csv")
    ref = load_reference_counties()
    focus_fips = ref.loc[ref["above_state"], "fips"].tolist()
    # Including September 2024 overlaps NH's 28-day window with Oct 1 RI/VT test start
    with pytest.raises(ValueError, match="Temporal leakage"):
        split_history(weeks, focus_fips, train_end="2024-09", test_start="2024-10")


def test_gurobi_and_highs_produce_identical_optima() -> None:
    if detect_solver("auto") != "gurobi":
        pytest.skip("gurobipy not active in this environment")
    weeks = load_weeks(DATA_PROC_DIR / "county_weeks_2023_2025.csv")
    ref = load_reference_counties()
    focus_fips = ref.loc[ref["above_state"], "fips"].tolist()
    _, w1_tr, _ = split_history(
        weeks, focus_fips, train_end=BASELINE_TRAIN_END, test_start=BASELINE_TEST_START
    )
    for gamma in (1, 2):
        g = solve_gamma_robust_milp(w1_tr, k=3, gamma=gamma, solver="gurobi")
        h = solve_gamma_robust_milp(w1_tr, k=3, gamma=gamma, solver="highs")
        assert g.solver == "gurobi" and h.solver == "highs"
        assert g.objective_value == pytest.approx(h.objective_value, rel=1e-9, abs=1e-6)
        assert set(g.selected_fips) == set(h.selected_fips)

    gc = solve_cvar_milp(w1_tr, k=3, alpha=0.50, solver="gurobi")
    hc = solve_cvar_milp(w1_tr, k=3, alpha=0.50, solver="highs")
    assert gc.objective_value == pytest.approx(hc.objective_value, rel=1e-9, abs=1e-6)

    gr = solve_minimax_regret_milp(w1_tr, k=3, relative=True, solver="gurobi")
    hr = solve_minimax_regret_milp(w1_tr, k=3, relative=True, solver="highs")
    assert gr.objective_value == pytest.approx(hr.objective_value, rel=1e-9, abs=1e-6)


def test_hedge_online_weights_simplex_invariants() -> None:
    weeks = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")
    ref = load_reference_counties()
    focus_fips = ref.loc[ref["above_state"], "fips"].tolist()
    monthly, summary, weights = run_expanding_ml_and_online_learning(
        weeks, focus_fips, eval_start="2024-10", eval_end="2025-09", k=3
    )
    assert len(monthly) == 12
    assert len(weights) == 12
    assert np.allclose(weights.sum(axis=1).to_numpy(), 1.0, atol=1e-12)
    assert (weights.to_numpy() > 0).all()
    assert "Online: Hedge Consensus" in set(summary["method"])
