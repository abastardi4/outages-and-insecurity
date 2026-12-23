"""Phase 3: Exact Operations Research and Robust Optimization Suite (Gurobi).

All optimization models are formulated as Mixed-Integer Linear Programs (MILPs)
and solved to 0.0% relative optimality gap in Gurobi (`gurobipy`), with deterministic
lexicographic tie-breaking by ascending FIPS code (without perturbing returned
primary objective values).

For raw quarter-hour Gamma-robust instances, values are scaled to exact integer
quarter-hours during optimization and tie resolution so any quarter-hour objective
difference (even 0.25 against 1e9) is strictly preserved. For continuous/normalized
objectives (per-1k rates, CVaR, minimax regret), primary optimality is preserved
within `max(abs(opt_val) * 1e-12, 1e-9)` and verified directly against the
unperturbed selected objective.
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
    tie_tolerance: float = 0.0
    objective_gap: float = 0.0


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


def _is_quarter_hour_integer(W: np.ndarray) -> bool:
    """Return True if all entries are exact quarter-hour multiples within float64 precision."""
    scaled = 4.0 * W
    rounded = np.round(scaled)
    return bool(np.all(np.abs(scaled - rounded) <= 1e-9) and float(np.max(rounded)) <= 1e13)


def _configure_tight_gurobi(model: gp.Model) -> None:
    """Apply tight numerical tolerances to Gurobi MILP solves."""
    model.setParam("MIPGap", 0.0)
    model.setParam("MIPGapAbs", 0.0)
    model.setParam("IntFeasTol", 1e-9)
    model.setParam("FeasibilityTol", 1e-9)
    model.setParam("OptimalityTol", 1e-9)


def _lexicographic_fix_gurobi(
    model: gp.Model,
    x: gp.tupledict,
    N: int,
    k: int,
    primary_expr: gp.LinExpr,
    opt_val: float,
    sense: int,
    tol: float,
) -> list[int]:
    """Resolve exact primary-objective ties deterministically by ascending FIPS index.

    Constrains `primary_expr` within `tol` of `opt_val`, then sequentially tests fixing
    each county i=0..N-1 to x[i]=1. Only OPTIMAL and INFEASIBLE statuses are accepted;
    any other solver status raises RuntimeError.
    """
    if sense == gp.GRB.MAXIMIZE:
        model.addConstr(primary_expr >= opt_val - tol, name="lex_preserve_opt")
    else:
        model.addConstr(primary_expr <= opt_val + tol, name="lex_preserve_opt")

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
        elif model.Status == gp.GRB.INFEASIBLE:
            x[i].LB = 0.0
            x[i].UB = 0.0
        else:
            raise RuntimeError(
                f"Unexpected Gurobi status {model.Status} during lexicographic tie resolution at idx={i}"
            )
    if len(chosen_idx) != k:
        raise RuntimeError(
            f"Lexicographic tie resolution selected {len(chosen_idx)} != {k} counties"
        )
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


def _exact_gamma_obj(W: np.ndarray, chosen_idx: list[int], gamma: int) -> float:
    raw_monthly = W[:, chosen_idx].sum(axis=1)
    if gamma > 0:
        return float(raw_monthly.sum() - np.sort(raw_monthly)[-gamma:].sum())
    return float(raw_monthly.sum())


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

    exact_qh = _is_quarter_hour_integer(W)
    W_model = np.round(4.0 * W) if exact_qh else W
    totals = W_model.sum(axis=0)

    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model("gamma_robust", env=env) as model:
            _configure_tight_gurobi(model)
            x = model.addVars(N, vtype=gp.GRB.BINARY, name="x")
            theta = model.addVar(lb=0.0, name="theta")
            u = model.addVars(M, lb=0.0, name="u")

            model.addConstr(gp.quicksum(x[i] for i in range(N)) == k, name="card")
            for m in range(M):
                model.addConstr(
                    theta + u[m] >= gp.quicksum(W_model[m, i] * x[i] for i in range(N)),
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

            prim_idx = [i for i in range(N) if x[i].X > 0.5]
            if exact_qh:
                opt_val = float(round(_exact_gamma_obj(W_model, prim_idx, gamma)))
                # Exact integer quarter-hours: any strictly worse subset differs by >= 1.0
                tol = 0.25
                reported_tol = 0.0
            else:
                opt_val = _exact_gamma_obj(W_model, prim_idx, gamma)
                tol = max(abs(opt_val) * 1e-12, 1e-9)
                reported_tol = tol

            chosen_idx = _lexicographic_fix_gurobi(
                model, x, N, k, primary_expr, opt_val, gp.GRB.MAXIMIZE, tol=tol
            )

    chosen = [cols[i] for i in chosen_idx]
    exact_obj = _exact_gamma_obj(W, chosen_idx, gamma)
    prim_exact = _exact_gamma_obj(W, prim_idx, gamma)
    obj_gap = max(0.0, prim_exact - exact_obj)
    if exact_qh and obj_gap > 0.0:
        raise RuntimeError(
            f"Quarter-hour Gamma-{gamma} tie resolution lost optimality: gap={obj_gap}"
        )
    if not exact_qh and obj_gap > max(reported_tol * 10.0, 1e-8):
        raise RuntimeError(
            f"Continuous Gamma-{gamma} tie resolution exceeded tolerance: gap={obj_gap} > {reported_tol}"
        )
    return SelectionResult(
        f"Gamma-{gamma} robust",
        chosen,
        exact_obj,
        "gurobi",
        "optimal",
        tie_tolerance=reported_tol,
        objective_gap=obj_gap,
    )


def solve_gamma_robust_bruteforce(
    first_train: pd.DataFrame, k: int, gamma: int = 1
) -> SelectionResult:
    """Reference exhaustive enumeration with strict ascending-FIPS tie-breaking."""
    cols, W = _validate_matrix(first_train, k)
    M, N = W.shape
    if not (0 <= gamma < M):
        raise ValueError(f"gamma={gamma} must satisfy 0 <= gamma < M={M}")
    exact_qh = _is_quarter_hour_integer(W)
    W_use = np.round(4.0 * W) if exact_qh else W

    best_score = -np.inf
    best_subset: list[str] = []
    for subset in combinations(range(N), k):
        monthly = W_use[:, list(subset)].sum(axis=1)
        removed = np.sort(monthly)[-gamma:].sum() if gamma > 0 else 0.0
        score = float(monthly.sum() - removed)
        if exact_qh:
            better = score > best_score
        else:
            better = score > best_score + max(abs(best_score) * 1e-12, 1e-12) if np.isfinite(best_score) else True
        if better:
            best_score = score
            best_subset = [cols[i] for i in subset]
    final_obj = best_score * 0.25 if exact_qh else best_score
    return SelectionResult(
        f"Gamma-{gamma} brute-force", best_subset, final_obj, "bruteforce", "optimal"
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
            _configure_tight_gurobi(model)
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
            prim_idx = [i for i in range(N) if x[i].X > 0.5]
            prim_exact = exact_lower_cvar(W[:, prim_idx].sum(axis=1), alpha=alpha)
            opt_val = float(model.ObjVal)
            tol = max(abs(opt_val) * 1e-12, 1e-9)
            chosen_idx = _lexicographic_fix_gurobi(
                model, x, N, k, primary_expr, opt_val, gp.GRB.MAXIMIZE, tol=tol
            )

    chosen = [cols[i] for i in chosen_idx]
    exact_obj = exact_lower_cvar(W[:, chosen_idx].sum(axis=1), alpha=alpha)
    obj_gap = max(0.0, prim_exact - exact_obj)
    return SelectionResult(
        f"CVaR-{int(round(alpha * 100))}%",
        chosen,
        exact_obj,
        "gurobi",
        "optimal",
        tie_tolerance=tol,
        objective_gap=obj_gap,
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
            _configure_tight_gurobi(model)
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
            prim_idx = [i for i in range(N) if x[i].X > 0.5]
            prim_sel = W_eff[:, prim_idx].sum(axis=1)
            prim_exact = (
                float(np.max(1.0 - prim_sel / y_star))
                if relative
                else float(np.max(y_star - prim_sel))
            )
            opt_val = float(model.ObjVal)
            tol = max(abs(opt_val) * 1e-12, 1e-9)
            chosen_idx = _lexicographic_fix_gurobi(
                model, x, N, k, primary_expr, opt_val, gp.GRB.MINIMIZE, tol=tol
            )

    chosen = [cols[i] for i in chosen_idx]
    monthly_sel = W_eff[:, chosen_idx].sum(axis=1)
    exact_regret = (
        float(np.max(1.0 - monthly_sel / y_star))
        if relative
        else float(np.max(y_star - monthly_sel))
    )
    obj_gap = max(0.0, exact_regret - prim_exact)
    label = "Minimax rel. regret" if relative else "Minimax abs. regret"
    return SelectionResult(
        label,
        chosen,
        exact_regret,
        "gurobi",
        "optimal",
        tie_tolerance=tol,
        objective_gap=obj_gap,
    )


def _top_k_from_scores(scores: pd.Series, k: int) -> list[str]:
    """Deterministic top-k selection breaking exact ties by ascending FIPS."""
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
