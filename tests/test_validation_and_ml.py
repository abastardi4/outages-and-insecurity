"""Anti-leakage, online Hedge invariants, and exact MILP k-Medoids verification tests."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from snap_outage.clustering import (
    build_county_feature_matrix,
    compute_distance_matrix,
    solve_k_medoids_milp,
)
from snap_outage.config import DATA_PROC_DIR
from snap_outage.ml_online import run_expanding_ml_and_online_learning
from snap_outage.prepare import load_reference_counties
from snap_outage.timing import compare_weeks, load_weeks, summarize_counties
from snap_outage.validation import split_history


def test_split_history_rejects_temporal_leakage() -> None:
    weeks = load_weeks(DATA_PROC_DIR / "county_weeks_2023_2025.csv")
    ref = load_reference_counties()
    focus_fips = ref.loc[ref["above_state"], "fips"].tolist()
    # Including September 2024 in training overlaps NH's 28-day window with Oct 1 RI/VT test start
    with pytest.raises(ValueError, match="Temporal leakage"):
        split_history(weeks, focus_fips, train_end="2024-09", test_start="2024-10")


def test_exact_k_medoids_milp_matches_bruteforce() -> None:
    weeks = load_weeks(DATA_PROC_DIR / "county_weeks_2019_2025.csv")
    ref = load_reference_counties()
    summary = summarize_counties(compare_weeks(weeks), reference=ref)
    X = build_county_feature_matrix(summary)
    # Test on the 15 above-state counties so brute force over C(15, 3) = 455 is instant
    sub_idx = summary[summary["above_state"]].index.tolist()
    X_sub = X.loc[sub_idx]
    for geom in ("euclidean", "mahalanobis"):
        D = compute_distance_matrix(X_sub, geom)
        sol = solve_k_medoids_milp(D, sub_idx, k=3, geometry=geom)
        best_bf = min(
            float(D[:, list(meds)].min(axis=1).sum())
            for meds in combinations(range(len(sub_idx)), 3)
        )
        assert sol.objective == pytest.approx(best_bf, rel=1e-9, abs=1e-6)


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
