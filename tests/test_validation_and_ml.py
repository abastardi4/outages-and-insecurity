"""Anti-leakage, Gurobi solver status, and online Hedge invariant tests."""

from __future__ import annotations

import numpy as np
import pytest

from snap_outage.config import BASELINE_TEST_START, BASELINE_TRAIN_END, DATA_PROC_DIR
from snap_outage.ml_online import run_expanding_ml_and_online_learning
from snap_outage.optimization import (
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
    with pytest.raises(ValueError, match="Temporal leakage"):
        split_history(weeks, focus_fips, train_end="2024-09", test_start="2024-10")


def test_gurobi_milps_solve_to_optimality() -> None:
    weeks = load_weeks(DATA_PROC_DIR / "county_weeks_2023_2025.csv")
    ref = load_reference_counties()
    focus_fips = ref.loc[ref["above_state"], "fips"].tolist()
    _, w1_tr, _ = split_history(
        weeks, focus_fips, train_end=BASELINE_TRAIN_END, test_start=BASELINE_TEST_START
    )
    for res in (
        solve_gamma_robust_milp(w1_tr, k=3, gamma=1),
        solve_gamma_robust_milp(w1_tr, k=3, gamma=2),
        solve_cvar_milp(w1_tr, k=3, alpha=0.50),
        solve_minimax_regret_milp(w1_tr, k=3, relative=True),
    ):
        assert res.solver == "gurobi"
        assert res.status == "optimal"
        assert len(res.selected_fips) == 3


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
