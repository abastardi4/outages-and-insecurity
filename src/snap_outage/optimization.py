"""Phase 3: Exact Operations Research and Robust Optimization Suite (Gurobi).

All optimization models are formulated as Mixed-Integer Linear Programs (MILPs)
and solved to 0.0% optimality gap in Gurobi (`gurobipy`).

Selection rules:
1. All four weeks            : Historical ranking across weeks 1-4.
2. First week only           : Historical ranking across week 1 only (Gamma=0).
3. Omit largest month (G=1)  : Exact Gamma-robust MILP omitting the subset's largest month.
4. Multi-storm robust (G=2,3): Exact Gamma-robust MILP omitting the subset's Gamma largest months.
5. CVaR-50% lower tail       : Exact Rockafellar-Uryasev lower-tail monthly coverage MILP.
6. Minimax relative regret   : Exact MILP minimizing worst-case monthly fractional regret vs top-k.
7. Hybrid 50/50 shrinkage    : Equal blend of week-1 and average-week burden.
8. Log-dampened W1           : Ranking by sum_m log(1 + W_{i,m,1}).
9. Median monthly W1         : Ranking by county median monthly first-week burden.
10. Ex-post Oracle           : Hindsight top-k ceiling on the evaluation window.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import gurobipy as gp
import numpy as np
import pandas as pd


def solver_metadata() -> dict[str, str]:
    """Return Gurobi solver version for run provenance."""
    ver = ".".join(str(v) for v in gp.gurobi.version())
    return {"solver": "gurobi", "version": ver}


@dataclass(frozen=True)
class SelectionResult:
    name: str
    selected_fips: list[str]
    objective_value: float
    solver: str
    status: str


def _canonical_tie_weights(fips_list: list[str], scale: float) -> np.ndarray:
    """Tiny deterministic lexicographic perturbation matching ascending FIPS tie-breaking."""
    n = len(fips_list)
    eps = max(scale, 1.0) * 1e-12
    return np.array([(n - i) * eps for i in range(n)], dtype=float)


def solve_gamma_robust_milp(
    first_train: pd.DataFrame,
    k: int,
    gamma: int = 1,
) -> SelectionResult:
    """Exact Gurobi MILP maximizing total first-week burden after deleting the Gamma largest months.

    Formulation (LP dual of inner adversary deleting up to Gamma months):
        max_{x, theta, u}  sum_m sum_i W_{i,m} x_i - gamma * theta - sum_m u_m
        s.t.  sum_i x_i = k,  x_i in {0, 1}
              theta + u_m - sum_i W_{i,m} x_i >= 0   for all m = 1..M
              theta >= 0, u_m >= 0
    """
    cols = list(first_train.columns)
    W = first_train.to_numpy(dtype=float)  # shape (M, N)
    M, N = W.shape
    if not (1 <= k <= N):
        raise ValueError(f"k={k} must be between 1 and {N}")
    if not (0 <= gamma < M):
        raise ValueError(f"gamma={gamma} must satisfy 0 <= gamma < M={M}")

    totals = W.sum(axis=0)
    tie = _canonical_tie_weights(cols, float(totals.max()))

    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model("gamma_robust", env=env) as model:
            model.setParam("MIPGap", 0.0)
            model.setParam("IntFeasTol", 1e-9)
            x = model.addVars(N, vtype=gp.GRB.BINARY, name="x")
            theta = model.addVar(lb=0.0, name="theta")
            u = model.addVars(M, lb=0.0, name="u")

            model.addConstr(gp.quicksum(x[i] for i in range(N)) == k, name="card")
            for m in range(M):
                model.addConstr(
                    theta + u[m] >= gp.quicksum(W[m, i] * x[i] for i in range(N)),
                    name=f"adv_{m}",
                )
            obj = (
                gp.quicksum((totals[i] + tie[i]) * x[i] for i in range(N))
                - gamma * theta
                - gp.quicksum(u[m] for m in range(M))
            )
            model.setObjective(obj, gp.GRB.MAXIMIZE)
            model.optimize()
            if model.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"Gurobi status {model.Status}")
            chosen = [cols[i] for i in range(N) if x[i].X > 0.5]

    raw_monthly = W[:, [cols.index(c) for c in chosen]].sum(axis=1)
    exact_obj = (
        float(raw_monthly.sum() - np.sort(raw_monthly)[-gamma:].sum())
        if gamma > 0
        else float(raw_monthly.sum())
    )
    return SelectionResult(f"Gamma-{gamma} robust", chosen, exact_obj, "gurobi", "optimal")


def solve_gamma_robust_bruteforce(
    first_train: pd.DataFrame, k: int, gamma: int = 1
) -> SelectionResult:
    """Reference exhaustive enumeration for verifying exact MILP optimality."""
    cols = list(first_train.columns)
    W = first_train.to_numpy(dtype=float)
    best_score = -np.inf
    best_subset: list[str] = []
    for subset in combinations(range(len(cols)), k):
        monthly = W[:, list(subset)].sum(axis=1)
        removed = np.sort(monthly)[-gamma:].sum() if gamma > 0 else 0.0
        score = float(monthly.sum() - removed)
        if score > best_score:
            best_score = score
            best_subset = [cols[i] for i in subset]
    return SelectionResult(
        f"Gamma-{gamma} brute-force", best_subset, best_score, "bruteforce", "optimal"
    )


def solve_cvar_milp(
    first_train: pd.DataFrame,
    k: int,
    alpha: float = 0.50,
) -> SelectionResult:
    """Exact Gurobi Rockafellar-Uryasev MILP maximizing lower-tail CVaR_alpha of monthly burden."""
    cols = list(first_train.columns)
    W = first_train.to_numpy(dtype=float)
    M, N = W.shape
    if not (0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")

    tie = _canonical_tie_weights(cols, float(W.max()))

    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model("cvar_coverage", env=env) as model:
            model.setParam("MIPGap", 0.0)
            x = model.addVars(N, vtype=gp.GRB.BINARY, name="x")
            eta = model.addVar(lb=-gp.GRB.INFINITY, name="eta")
            v = model.addVars(M, lb=0.0, name="v")

            model.addConstr(gp.quicksum(x[i] for i in range(N)) == k)
            for m in range(M):
                model.addConstr(
                    v[m] >= eta - gp.quicksum(W[m, i] * x[i] for i in range(N))
                )
            obj = (
                eta
                - (1.0 / (alpha * M)) * gp.quicksum(v[m] for m in range(M))
                + gp.quicksum(tie[i] * x[i] for i in range(N))
            )
            model.setObjective(obj, gp.GRB.MAXIMIZE)
            model.optimize()
            if model.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"Gurobi CVaR status {model.Status}")
            chosen = [cols[i] for i in range(N) if x[i].X > 0.5]
            obj_val = float(model.ObjVal)

    return SelectionResult(
        f"CVaR-{int(round(alpha * 100))}%", chosen, obj_val, "gurobi", "optimal"
    )


def solve_minimax_regret_milp(
    first_train: pd.DataFrame,
    k: int,
    relative: bool = True,
) -> SelectionResult:
    """Exact Gurobi MILP minimizing worst-case monthly regret vs. each month's top-k ceiling."""
    cols = list(first_train.columns)
    W = first_train.to_numpy(dtype=float)
    M, N = W.shape
    top_k_monthly = np.sort(W, axis=1)[:, -k:].sum(axis=1)
    mask = top_k_monthly > 0 if relative else np.ones(M, dtype=bool)
    W_eff = W[mask]
    y_star = top_k_monthly[mask]
    M_eff = len(y_star)

    scale = 1.0 if relative else float(y_star.max())
    tie = _canonical_tie_weights(cols, scale)

    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model("minimax_regret", env=env) as model:
            model.setParam("MIPGap", 0.0)
            x = model.addVars(N, vtype=gp.GRB.BINARY, name="x")
            R = model.addVar(lb=0.0, name="R")

            model.addConstr(gp.quicksum(x[i] for i in range(N)) == k)
            for m in range(M_eff):
                denom = y_star[m] if relative else 1.0
                rhs = 1.0 if relative else y_star[m]
                model.addConstr(
                    R + gp.quicksum((W_eff[m, i] / denom) * x[i] for i in range(N)) >= rhs
                )
            model.setObjective(
                R - gp.quicksum(tie[i] * x[i] for i in range(N)), gp.GRB.MINIMIZE
            )
            model.optimize()
            if model.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"Gurobi minimax regret status {model.Status}")
            chosen = [cols[i] for i in range(N) if x[i].X > 0.5]
            regret_val = float(R.X)

    label = "Minimax rel. regret" if relative else "Minimax abs. regret"
    return SelectionResult(label, chosen, regret_val, "gurobi", "optimal")


def _top_k_from_scores(scores: pd.Series, k: int) -> list[str]:
    """Deterministic top-k selection breaking ties by ascending FIPS."""
    df = pd.DataFrame(
        {"score": scores.to_numpy(dtype=float), "fips_tie": scores.index.astype(str)}
    )
    return (
        df.sort_values(["score", "fips_tie"], ascending=[False, True])
        .head(k)["fips_tie"]
        .tolist()
    )


def choose_primary_lists(
    all_weeks_train: pd.DataFrame,
    first_train: pd.DataFrame,
    k: int = 3,
) -> dict[str, list[str]]:
    """Select priority shortlists under the three primary decision rules."""
    top_all = _top_k_from_scores(all_weeks_train.sum(), k)
    top_first = _top_k_from_scores(first_train.sum(), k)
    robust = solve_gamma_robust_milp(first_train, k=k, gamma=1).selected_fips
    return {
        "All four weeks": top_all,
        "First week only": top_first,
        "Omit largest month": robust,
    }


def choose_all_rules(
    all_weeks_train: pd.DataFrame,
    first_train: pd.DataFrame,
    k: int = 3,
) -> dict[str, list[str]]:
    """Select shortlists across the full suite of ranking and Gurobi robust MILP rules."""
    picks = choose_primary_lists(all_weeks_train, first_train, k=k)
    M = len(first_train)

    if M >= 4:
        picks["Omit 2 largest (G=2)"] = solve_gamma_robust_milp(
            first_train, k=k, gamma=2
        ).selected_fips
    if M >= 6:
        picks["Omit 3 largest (G=3)"] = solve_gamma_robust_milp(
            first_train, k=k, gamma=3
        ).selected_fips

    picks["CVaR-50% lower tail"] = solve_cvar_milp(
        first_train, k=k, alpha=0.50
    ).selected_fips
    picks["Minimax rel. regret"] = solve_minimax_regret_milp(
        first_train, k=k, relative=True
    ).selected_fips

    hybrid_scores = 0.5 * first_train.sum() + 0.5 * (all_weeks_train.sum() / 4.0)
    picks["Hybrid 50/50 shrinkage"] = _top_k_from_scores(hybrid_scores, k)
    picks["Log-dampened W1"] = _top_k_from_scores(np.log1p(first_train).sum(), k)
    picks["Median monthly W1"] = _top_k_from_scores(first_train.median(), k)
    return picks


def compute_oracle(test: pd.DataFrame, k: int = 3) -> tuple[list[str], float]:
    """Hindsight optimal fixed k-county list and coverage (%) on the test matrix."""
    sel = _top_k_from_scores(test.sum(), k)
    cov = 100.0 * float(test[sel].to_numpy().sum()) / float(test.to_numpy().sum())
    return sel, cov
