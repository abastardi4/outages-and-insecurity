"""Phase 3: Exact Operations Research and Robust Optimization Suite (Gurobi).

All optimization models are formulated as Mixed-Integer Linear Programs (MILPs)
and solved to 0.0% optimality gap in Gurobi (`gurobipy`), with deterministic
lexicographic tie-breaking by ascending FIPS code (without perturbing the
primary objective value returned).

Selection rules:
1. All four weeks            : Historical ranking across weeks 1-4.
2. First week only           : Historical ranking across week 1 only (Gamma=0).
3. Omit largest month (G=1)  : Exact Gamma-robust MILP omitting the subset's largest month.
4. Multi-storm robust (G=2,3): Exact Gamma-robust MILP omitting the subset's Gamma largest months.
5. CVaR-50% lower tail       : Exact Rockafellar-Uryasev MILP maximizing the mean of the
                               quietest (smallest) 50% of monthly totals for the chosen list.
6. Minimax relative regret   : Exact MILP minimizing worst-case monthly fractional shortfall vs top-k.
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


def _validate_matrix(first_train: pd.DataFrame, k: int) -> tuple[list[str], np.ndarray]:
    """Sort columns by ascending FIPS and validate dimensions, finiteness, and nonnegativity."""
    if first_train.empty:
        raise ValueError("Training matrix is empty")
    ordered_cols = sorted(first_train.columns.astype(str))
    if len(set(ordered_cols)) != len(ordered_cols):
        raise ValueError("Duplicate county FIPS codes in training matrix")
    df_sorted = first_train.copy()
    df_sorted.columns = df_sorted.columns.astype(str)
    W = df_sorted[ordered_cols].to_numpy(dtype=float)
    M, N = W.shape
    if M < 1:
        raise ValueError("Training matrix must contain at least one monthly cycle")
    if not (1 <= k <= N):
        raise ValueError(f"k={k} must be between 1 and {N}")
    if not np.isfinite(W).all():
        raise ValueError("Training matrix contains NaN or infinite values")
    if (W < 0).any():
        raise ValueError("Training matrix contains negative outage values")
    return ordered_cols, W


def _lexicographic_fix_gurobi(
    model: gp.Model,
    x: gp.tupledict,
    N: int,
    k: int,
    primary_expr: gp.LinExpr,
    opt_val: float,
    sense: int,
) -> list[int]:
    """Resolve exact primary-objective ties deterministically by ascending FIPS index.

    Constrains the primary objective within a tight numerical tolerance of `opt_val`,
    then sequentially checks whether each county i=0..N-1 can be fixed to x[i]=1 while
    remaining optimal. Preserves the exact unperturbed primary optimum and guarantees
    true lexicographic ascending-FIPS ordering regardless of input column order.
    """
    tol = max(abs(opt_val), 1.0) * 1e-9
    if sense == gp.GRB.MAXIMIZE:
        model.addConstr(primary_expr >= opt_val - tol, name="lex_preserve_opt")
    else:
        model.addConstr(primary_expr <= opt_val + tol, name="lex_preserve_opt")

    # Fast check: check whether any strictly lexicographically earlier optimal solution exists
    # by sequentially fixing x[i] = 1 when feasible until k variables are selected.
    model.setObjective(0.0, gp.GRB.MINIMIZE)
    chosen_idx: list[int] = []
    for i in range(N):
        if len(chosen_idx) == k:
            x[i].LB = 0.0
            x[i].UB = 0.0
            continue
        x[i].LB = 1.0
        x[i].UB = 1.0
        model.optimize()
        if model.Status == gp.GRB.OPTIMAL:
            chosen_idx.append(i)
        else:
            x[i].LB = 0.0
            x[i].UB = 0.0
    if len(chosen_idx) != k:
        raise RuntimeError(f"Lexicographic tie resolution selected {len(chosen_idx)} != {k} counties")
    return chosen_idx


def exact_lower_cvar(monthly: np.ndarray, alpha: float) -> float:
    """Exact Rockafellar-Uryasev lower-tail CVaR_alpha for uniform discrete monthly totals."""
    s = np.sort(np.asarray(monthly, dtype=float))
    M = len(s)
    q = alpha * M
    full = int(np.floor(q))
    frac = q - full
    total = float(s[:full].sum()) + (float(frac * s[full]) if full < M and frac > 0 else 0.0)
    return float(total / q)


def solve_gamma_robust_milp(
    first_train: pd.DataFrame,
    k: int,
    gamma: int = 1,
) -> SelectionResult:
    """Exact Gurobi MILP maximizing total first-week burden after deleting the Gamma largest months."""
    cols, W = _validate_matrix(first_train, k)
    M, N = W.shape
    if not (0 <= gamma < M):
        raise ValueError(f"gamma={gamma} must satisfy 0 <= gamma < M={M}")

    totals = W.sum(axis=0)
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
            primary_expr = (
                gp.quicksum(totals[i] * x[i] for i in range(N))
                - gamma * theta
                - gp.quicksum(u[m] for m in range(M))
            )
            model.setObjective(primary_expr, gp.GRB.MAXIMIZE)
            model.optimize()
            if model.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"Gurobi Gamma-{gamma} status {model.Status}")
            opt_val = float(model.ObjVal)
            chosen_idx = _lexicographic_fix_gurobi(
                model, x, N, k, primary_expr, opt_val, gp.GRB.MAXIMIZE
            )

    chosen = [cols[i] for i in chosen_idx]
    raw_monthly = W[:, chosen_idx].sum(axis=1)
    exact_obj = (
        float(raw_monthly.sum() - np.sort(raw_monthly)[-gamma:].sum())
        if gamma > 0
        else float(raw_monthly.sum())
    )
    return SelectionResult(f"Gamma-{gamma} robust", chosen, exact_obj, "gurobi", "optimal")


def solve_gamma_robust_bruteforce(
    first_train: pd.DataFrame, k: int, gamma: int = 1
) -> SelectionResult:
    """Reference exhaustive enumeration with ascending-FIPS tie-breaking."""
    cols, W = _validate_matrix(first_train, k)
    M, N = W.shape
    if not (0 <= gamma < M):
        raise ValueError(f"gamma={gamma} must satisfy 0 <= gamma < M={M}")
    best_score = -np.inf
    best_subset: list[str] = []
    for subset in combinations(range(N), k):
        monthly = W[:, list(subset)].sum(axis=1)
        removed = np.sort(monthly)[-gamma:].sum() if gamma > 0 else 0.0
        score = float(monthly.sum() - removed)
        if score > best_score + 1e-9:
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
    """Exact Gurobi Rockafellar-Uryasev MILP maximizing the smallest alpha-fraction of monthly totals."""
    cols, W = _validate_matrix(first_train, k)
    M, N = W.shape
    if not (0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")

    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model("cvar_coverage", env=env) as model:
            model.setParam("MIPGap", 0.0)
            model.setParam("IntFeasTol", 1e-9)
            x = model.addVars(N, vtype=gp.GRB.BINARY, name="x")
            eta = model.addVar(lb=-gp.GRB.INFINITY, name="eta")
            v = model.addVars(M, lb=0.0, name="v")

            model.addConstr(gp.quicksum(x[i] for i in range(N)) == k)
            for m in range(M):
                model.addConstr(
                    v[m] >= eta - gp.quicksum(W[m, i] * x[i] for i in range(N))
                )
            primary_expr = eta - (1.0 / (alpha * M)) * gp.quicksum(v[m] for m in range(M))
            model.setObjective(primary_expr, gp.GRB.MAXIMIZE)
            model.optimize()
            if model.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"Gurobi CVaR status {model.Status}")
            opt_val = float(model.ObjVal)
            chosen_idx = _lexicographic_fix_gurobi(
                model, x, N, k, primary_expr, opt_val, gp.GRB.MAXIMIZE
            )

    chosen = [cols[i] for i in chosen_idx]
    exact_obj = exact_lower_cvar(W[:, chosen_idx].sum(axis=1), alpha=alpha)
    return SelectionResult(
        f"CVaR-{int(round(alpha * 100))}%", chosen, exact_obj, "gurobi", "optimal"
    )


def solve_minimax_regret_milp(
    first_train: pd.DataFrame,
    k: int,
    relative: bool = True,
) -> SelectionResult:
    """Exact Gurobi MILP minimizing worst-case monthly regret vs. each month's top-k ceiling."""
    cols, W = _validate_matrix(first_train, k)
    M, N = W.shape
    top_k_monthly = np.sort(W, axis=1)[:, -k:].sum(axis=1)
    mask = top_k_monthly > 0 if relative else np.ones(M, dtype=bool)
    if not mask.any():
        raise ValueError("No training months with positive top-k burden for relative regret")
    W_eff = W[mask]
    y_star = top_k_monthly[mask]
    M_eff = len(y_star)

    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model("minimax_regret", env=env) as model:
            model.setParam("MIPGap", 0.0)
            model.setParam("IntFeasTol", 1e-9)
            x = model.addVars(N, vtype=gp.GRB.BINARY, name="x")
            R = model.addVar(lb=0.0, name="R")

            model.addConstr(gp.quicksum(x[i] for i in range(N)) == k)
            for m in range(M_eff):
                denom = y_star[m] if relative else 1.0
                rhs = 1.0 if relative else y_star[m]
                model.addConstr(
                    R + gp.quicksum((W_eff[m, i] / denom) * x[i] for i in range(N)) >= rhs
                )
            primary_expr = gp.LinExpr(R)
            model.setObjective(primary_expr, gp.GRB.MINIMIZE)
            model.optimize()
            if model.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"Gurobi minimax regret status {model.Status}")
            opt_val = float(model.ObjVal)
            chosen_idx = _lexicographic_fix_gurobi(
                model, x, N, k, primary_expr, opt_val, gp.GRB.MINIMIZE
            )

    chosen = [cols[i] for i in chosen_idx]
    monthly_sel = W_eff[:, chosen_idx].sum(axis=1)
    exact_regret = (
        float(np.max(1.0 - monthly_sel / y_star))
        if relative
        else float(np.max(y_star - monthly_sel))
    )
    label = "Minimax rel. regret" if relative else "Minimax abs. regret"
    return SelectionResult(label, chosen, exact_regret, "gurobi", "optimal")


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
    total = float(test.to_numpy().sum())
    if total <= 0:
        raise ValueError("Evaluation denominator is zero; cannot compute Oracle coverage")
    sel = _top_k_from_scores(test.sum(), k)
    cov = 100.0 * float(test[sel].to_numpy().sum()) / total
    return sel, cov
