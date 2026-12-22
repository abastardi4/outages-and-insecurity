"""Phase 3: Exact Operations Research & Robust Optimization Suite (Gurobi + HiGHS).

Every optimization problem is formulated as an exact Mixed-Integer Linear Program
(MILP) with zero optimality gap. When `gurobipy` is installed with an active license
(e.g., Virginia Tech academic license), the Gurobi solver backend is used automatically;
otherwise the identical exact MILP is solved via SciPy's HiGHS MILP solver.

Implemented selection rules (all 100% data-derived, zero fabricated costs):
1. All four weeks            : Traditional historical ranking across weeks 1-4.
2. First week only           : SNAP-specific ranking across week 1 only (Gamma=0).
3. Omit largest month (G=1)  : Exact Gamma-robust MILP omitting the subset's single worst month.
4. Multi-storm robust (G=2,3): Exact Gamma-robust MILP omitting the subset's Gamma largest months.
5. CVaR-50% / CVaR-25%       : Exact Rockafellar-Uryasev lower-tail monthly coverage MILP.
6. Minimax relative regret   : Exact MILP minimizing worst-case monthly fractional regret vs top-k.
7. Hybrid shrinkage (lambda) : Convex combination lambda*W1 + (1-lambda)*(All4 / 4).
8. Log-dampened W1           : Ranking by sum_m log(1 + W_{i,m,1}) to smoothly dampen storms.
9. Median monthly W1         : Ranking by county median first-week burden (consistency focus).
10. Ex-post Oracle           : Hindsight upper bound on the evaluation window.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

SolverChoice = Literal["auto", "gurobi", "highs"]


def detect_solver(prefer: SolverChoice = "auto") -> str:
    """Detect whether Gurobi with an active license is available; else return 'highs'."""
    if prefer == "highs":
        return "highs"
    try:
        import gurobipy as gp  # type: ignore

        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
        return "gurobi"
    except Exception:
        if prefer == "gurobi":
            raise RuntimeError(
                "Requested solver='gurobi', but gurobipy or a valid Gurobi license was not found."
            )
        return "highs"


def solver_metadata(prefer: SolverChoice = "auto") -> dict[str, str]:
    """Return exact solver backend, version, and license mode for run provenance."""
    import os

    backend = detect_solver(prefer)
    if backend == "gurobi":
        import gurobipy as gp  # type: ignore

        ver = ".".join(str(v) for v in gp.gurobi.version())
        lic_env = os.environ.get("GRB_LICENSE_FILE", "")
        mode = "external_license_file" if lic_env else "gurobipy_builtin_size_limited"
        return {"backend": "gurobi", "version": ver, "license_mode": mode}
    import scipy

    return {"backend": "highs", "version": scipy.__version__, "license_mode": "open_source_scipy"}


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
    solver: SolverChoice = "auto",
) -> SelectionResult:
    """Exact MILP maximizing total first-week burden after deleting the subset's Gamma largest months.

    Formulation (exact dual of inner adversary deleting up to Gamma months):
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

    backend = detect_solver(solver)
    totals = W.sum(axis=0)  # shape (N,)
    tie = _canonical_tie_weights(cols, float(totals.max()))

    if backend == "gurobi":
        import gurobipy as gp  # type: ignore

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
                exact_obj = float(raw_monthly.sum() - np.sort(raw_monthly)[-gamma:].sum()) if gamma > 0 else float(raw_monthly.sum())
                return SelectionResult(f"Gamma-{gamma} robust", chosen, exact_obj, "gurobi", "optimal")

    # Exact HiGHS MILP via scipy.optimize.milp (minimization -> negate objective)
    # Variables: [x_0..x_{N-1}, theta, u_0..u_{M-1}]
    n_vars = N + 1 + M
    c = np.zeros(n_vars, dtype=float)
    c[:N] = -(totals + tie)
    c[N] = float(gamma)
    c[N + 1 :] = 1.0

    integrality = np.zeros(n_vars, dtype=int)
    integrality[:N] = 1

    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)
    ub[:N] = 1.0

    # Constraint 1: sum_i x_i == k
    A_card = np.zeros((1, n_vars), dtype=float)
    A_card[0, :N] = 1.0
    # Constraint 2: theta + u_m - sum_i W_{m,i} x_i >= 0
    A_adv = np.zeros((M, n_vars), dtype=float)
    A_adv[:, :N] = -W
    A_adv[:, N] = 1.0
    A_adv[:, N + 1 :] = np.eye(M, dtype=float)

    A = np.vstack([A_card, A_adv])
    cl = np.concatenate([[float(k)], np.zeros(M, dtype=float)])
    cu = np.concatenate([[float(k)], np.full(M, np.inf, dtype=float)])

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, cl, cu),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success:
        raise RuntimeError(f"HiGHS MILP failed: {res.message}")
    chosen = [cols[i] for i in range(N) if res.x[i] > 0.5]
    raw_monthly = W[:, [cols.index(c) for c in chosen]].sum(axis=1)
    exact_obj = (
        float(raw_monthly.sum() - np.sort(raw_monthly)[-gamma:].sum())
        if gamma > 0
        else float(raw_monthly.sum())
    )
    return SelectionResult(f"Gamma-{gamma} robust", chosen, exact_obj, "highs", "optimal")


def solve_gamma_robust_bruteforce(
    first_train: pd.DataFrame, k: int, gamma: int = 1
) -> SelectionResult:
    """Reference exhaustive enumeration for unit-testing exact MILP equivalence."""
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
    return SelectionResult(f"Gamma-{gamma} brute-force", best_subset, best_score, "bruteforce", "optimal")


def solve_cvar_milp(
    first_train: pd.DataFrame,
    k: int,
    alpha: float = 0.50,
    solver: SolverChoice = "auto",
) -> SelectionResult:
    """Exact Rockafellar-Uryasev MILP maximizing lower-tail CVaR_alpha of monthly burden.

    Maximizes the average monthly first-week burden across the worst alpha-fraction of
    training months (rewards consistent protection across non-extreme months):
        max_{x, eta, v >= 0}  eta - (1 / (alpha * M)) * sum_m v_m
        s.t.  sum_i x_i = k,  x_i in {0, 1}
              v_m - eta + sum_i W_{m,i} x_i >= 0   for all m
    """
    cols = list(first_train.columns)
    W = first_train.to_numpy(dtype=float)
    M, N = W.shape
    if not (0 < alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")

    backend = detect_solver(solver)
    tie = _canonical_tie_weights(cols, float(W.max()))

    if backend == "gurobi":
        import gurobipy as gp  # type: ignore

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
                    model.addConstr(v[m] >= eta - gp.quicksum(W[m, i] * x[i] for i in range(N)))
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
                return SelectionResult(f"CVaR-{int(round(alpha*100))}%", chosen, float(model.ObjVal), "gurobi", "optimal")

    # HiGHS MILP: vars = [x_0..x_{N-1}, eta, v_0..v_{M-1}]
    n_vars = N + 1 + M
    c = np.zeros(n_vars, dtype=float)
    c[:N] = -tie
    c[N] = -1.0
    c[N + 1 :] = 1.0 / (alpha * M)

    integrality = np.zeros(n_vars, dtype=int)
    integrality[:N] = 1

    lb = np.zeros(n_vars, dtype=float)
    lb[N] = -np.inf
    ub = np.full(n_vars, np.inf, dtype=float)
    ub[:N] = 1.0

    A_card = np.zeros((1, n_vars), dtype=float)
    A_card[0, :N] = 1.0
    A_cvar = np.zeros((M, n_vars), dtype=float)
    A_cvar[:, :N] = W
    A_cvar[:, N] = -1.0
    A_cvar[:, N + 1 :] = np.eye(M, dtype=float)

    A = np.vstack([A_card, A_cvar])
    cl = np.concatenate([[float(k)], np.zeros(M, dtype=float)])
    cu = np.concatenate([[float(k)], np.full(M, np.inf, dtype=float)])

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, cl, cu),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success:
        raise RuntimeError(f"HiGHS CVaR MILP failed: {res.message}")
    chosen = [cols[i] for i in range(N) if res.x[i] > 0.5]
    return SelectionResult(
        f"CVaR-{int(round(alpha*100))}%",
        chosen,
        float(-res.fun),
        "highs",
        "optimal",
    )


def solve_minimax_regret_milp(
    first_train: pd.DataFrame,
    k: int,
    relative: bool = True,
    solver: SolverChoice = "auto",
) -> SelectionResult:
    """Exact MILP minimizing worst-case monthly regret vs. each month's top-k hindsight ceiling."""
    cols = list(first_train.columns)
    W = first_train.to_numpy(dtype=float)
    M, N = W.shape
    top_k_monthly = np.sort(W, axis=1)[:, -k:].sum(axis=1)
    # Keep months with positive hindsight ceiling when using relative regret
    mask = top_k_monthly > 0 if relative else np.ones(M, dtype=bool)
    W_eff = W[mask]
    y_star = top_k_monthly[mask]
    M_eff = len(y_star)

    backend = detect_solver(solver)
    scale = 1.0 if relative else float(y_star.max())
    tie = _canonical_tie_weights(cols, scale)

    if backend == "gurobi":
        import gurobipy as gp  # type: ignore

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
                model.setObjective(R - gp.quicksum(tie[i] * x[i] for i in range(N)), gp.GRB.MINIMIZE)
                model.optimize()
                if model.Status != gp.GRB.OPTIMAL:
                    raise RuntimeError(f"Gurobi minimax regret status {model.Status}")
                chosen = [cols[i] for i in range(N) if x[i].X > 0.5]
                label = "Minimax rel. regret" if relative else "Minimax abs. regret"
                return SelectionResult(label, chosen, float(R.X), "gurobi", "optimal")

    # HiGHS MILP: vars = [x_0..x_{N-1}, R]
    n_vars = N + 1
    c = np.zeros(n_vars, dtype=float)
    c[:N] = -tie
    c[N] = 1.0

    integrality = np.zeros(n_vars, dtype=int)
    integrality[:N] = 1
    lb = np.zeros(n_vars, dtype=float)
    ub = np.full(n_vars, np.inf, dtype=float)
    ub[:N] = 1.0

    A_card = np.zeros((1, n_vars), dtype=float)
    A_card[0, :N] = 1.0
    A_reg = np.zeros((M_eff, n_vars), dtype=float)
    for m in range(M_eff):
        denom = y_star[m] if relative else 1.0
        A_reg[m, :N] = W_eff[m] / denom
        A_reg[m, N] = 1.0
    rhs = np.ones(M_eff, dtype=float) if relative else y_star

    A = np.vstack([A_card, A_reg])
    cl = np.concatenate([[float(k)], rhs])
    cu = np.concatenate([[float(k)], np.full(M_eff, np.inf, dtype=float)])

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, cl, cu),
        options={"mip_rel_gap": 0.0},
    )
    if not res.success:
        raise RuntimeError(f"HiGHS minimax regret MILP failed: {res.message}")
    chosen = [cols[i] for i in range(N) if res.x[i] > 0.5]
    label = "Minimax rel. regret" if relative else "Minimax abs. regret"
    return SelectionResult(label, chosen, float(res.x[N]), "highs", "optimal")


def _top_k_from_scores(scores: pd.Series, k: int) -> list[str]:
    """Deterministic top-k selection breaking ties by ascending FIPS."""
    df = pd.DataFrame({"score": scores.to_numpy(dtype=float), "fips_tie": scores.index.astype(str)})
    return df.sort_values(["score", "fips_tie"], ascending=[False, True]).head(k)["fips_tie"].tolist()


def choose_baseline_lists(
    all_weeks_train: pd.DataFrame,
    first_train: pd.DataFrame,
    k: int = 3,
    solver: SolverChoice = "auto",
) -> dict[str, list[str]]:
    """Exact reproduction of the three primary decision rules from the baseline study."""
    top_all = _top_k_from_scores(all_weeks_train.sum(), k)
    top_first = _top_k_from_scores(first_train.sum(), k)
    robust = solve_gamma_robust_milp(first_train, k=k, gamma=1, solver=solver).selected_fips
    return {
        "All four weeks": top_all,
        "First week only": top_first,
        "Omit largest month": robust,
    }


def choose_extended_lists(
    all_weeks_train: pd.DataFrame,
    first_train: pd.DataFrame,
    k: int = 3,
    solver: SolverChoice = "auto",
) -> dict[str, list[str]]:
    """Full operations research rule suite combining baseline and generalized robust MILPs."""
    picks = choose_baseline_lists(all_weeks_train, first_train, k=k, solver=solver)
    M = len(first_train)

    if M >= 4:
        picks["Omit 2 largest (G=2)"] = solve_gamma_robust_milp(
            first_train, k=k, gamma=2, solver=solver
        ).selected_fips
    if M >= 6:
        picks["Omit 3 largest (G=3)"] = solve_gamma_robust_milp(
            first_train, k=k, gamma=3, solver=solver
        ).selected_fips

    picks["CVaR-50% lower tail"] = solve_cvar_milp(
        first_train, k=k, alpha=0.50, solver=solver
    ).selected_fips
    picks["Minimax rel. regret"] = solve_minimax_regret_milp(
        first_train, k=k, relative=True, solver=solver
    ).selected_fips

    # Bias-variance shrinkage hybrid: 50% W1 + 50% (All4 / 4)
    hybrid_scores = 0.5 * first_train.sum() + 0.5 * (all_weeks_train.sum() / 4.0)
    picks["Hybrid 50/50 shrinkage"] = _top_k_from_scores(hybrid_scores, k)

    # Smooth storm-dampening & median consistency rules
    picks["Log-dampened W1"] = _top_k_from_scores(np.log1p(first_train).sum(), k)
    picks["Median monthly W1"] = _top_k_from_scores(first_train.median(), k)
    return picks


def compute_shrinkage_frontier(
    all_weeks_train: pd.DataFrame,
    first_train: pd.DataFrame,
    test: pd.DataFrame,
    k: int = 3,
    lambdas: np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate bias-variance shrinkage lambda * W1 + (1 - lambda) * (All4 / 4)."""
    if lambdas is None:
        lambdas = np.linspace(0.0, 1.0, 21)
    total = float(test.to_numpy().sum())
    rows = []
    for lam in lambdas:
        scores = lam * first_train.sum() + (1.0 - lam) * (all_weeks_train.sum() / 4.0)
        sel = _top_k_from_scores(scores, k)
        cov = 100.0 * float(test[sel].to_numpy().sum()) / total
        rows.append(
            {
                "lambda_w1": round(float(lam), 4),
                "selected_fips": ",".join(sel),
                "test_coverage_pct": cov,
            }
        )
    return pd.DataFrame(rows)


def compute_oracle(test: pd.DataFrame, k: int = 3) -> tuple[list[str], float]:
    """Hindsight optimal fixed k-county list and coverage (%) on the test matrix."""
    sel = _top_k_from_scores(test.sum(), k)
    cov = 100.0 * float(test[sel].to_numpy().sum()) / float(test.to_numpy().sum())
    return sel, cov
