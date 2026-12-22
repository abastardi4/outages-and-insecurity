"""Phase 5: Exact MILP County Archetype Clustering Across Non-Euclidean Geometries.

Formalizes Finding 1 (Severity vs. Consistency vs. First-Week Concentration) by solving
exact globally optimal k-Medoids MILPs (Gurobi or SciPy HiGHS, 0% optimality gap) under
three distinct inner-product / metric geometries:
  1. Standardized Euclidean  : d^2(x, y) = (x - y)^T (x - y)
  2. Mahalanobis inner prod. : d^2(x, y) = (x - y)^T Sigma^{-1} (x - y)
  3. Manhattan (L1) / Cosine : scale-robust L1 and angular similarity geometries

Every clustering feature is purely observed from EAGLE-I, ORNL MCC, and CHR 2023.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.metrics import adjusted_rand_score, silhouette_score

from snap_outage.optimization import SolverChoice, detect_solver

CLUSTER_FEATURES = [
    "share_pct",               # Pooled first-week outage share (%)
    "lowest_pct",              # Leave-one-month-out minimum first-week share (%)
    "w1_win_pct",              # Consistency: % of cycles where Week 1 was largest
    "w1_month_gini",           # Severity concentration across months (Gini)
    "log_w1_ch_per_1k",        # Log(1 + first-week customer-hours per 1,000 modeled customers)
    "food_pct",                # Published 2023 county food insecurity rate (%)
]


@dataclass(frozen=True)
class ClusteringSolution:
    geometry: str
    k: int
    medoid_fips: list[str]
    labels: dict[str, int]
    objective: float
    silhouette: float
    solver: str


def build_county_feature_matrix(county_summary: pd.DataFrame) -> pd.DataFrame:
    """Assemble standardized purely observed county feature matrix for clustering."""
    df = county_summary.copy()
    if "w1_ch_per_1k" not in df.columns:
        raise ValueError("county_summary must include customers_modeled / w1_ch_per_1k")
    df["log_w1_ch_per_1k"] = np.log1p(df["w1_ch_per_1k"].clip(lower=0.0))
    X = df[CLUSTER_FEATURES].copy()
    assert X.notna().all().all(), "Missing values in clustering feature matrix"
    return X


def compute_distance_matrix(X: pd.DataFrame, geometry: str) -> np.ndarray:
    """Compute pairwise N x N county dissimilarity matrix for a named geometry."""
    arr = X.to_numpy(dtype=float)
    # Standardize to mean 0, std 1 before metric computation
    mu = arr.mean(axis=0)
    sd = arr.std(axis=0, ddof=0)
    Z = (arr - mu) / np.where(sd > 0, sd, 1.0)

    if geometry == "euclidean":
        D = squareform(pdist(Z, metric="euclidean"))
    elif geometry == "mahalanobis":
        cov = np.cov(Z, rowvar=False)
        # Mild ridge regularization (1e-3 * I) ensures strict positive-definiteness
        inv_cov = np.linalg.inv(cov + 1e-3 * np.eye(cov.shape[0]))
        D = cdist(Z, Z, metric="mahalanobis", VI=inv_cov)
    elif geometry == "manhattan":
        D = squareform(pdist(Z, metric="cityblock"))
    elif geometry == "cosine":
        D = squareform(pdist(Z, metric="cosine"))
        D = np.clip(D, 0.0, None)
    else:
        raise ValueError(f"Unknown geometry: {geometry}")
    np.fill_diagonal(D, 0.0)
    return D


def solve_k_medoids_milp(
    D: np.ndarray,
    fips_index: list[str],
    k: int,
    geometry: str,
    solver: SolverChoice = "auto",
) -> ClusteringSolution:
    """Exact globally optimal k-Medoids MILP (p-median) in Gurobi or HiGHS.

    Variables:
      y_j in {0, 1}   for j = 0..N-1  (county j chosen as cluster exemplar/medoid)
      z_{i,j} in [0,1] for i,j = 0..N-1 (county i assigned to medoid j)
    Objective: min sum_{i,j} D_{ij} z_{ij}
    Constraints:
      sum_j y_j == k
      sum_j z_{ij} == 1   for all i
      z_{ij} - y_j <= 0   for all i, j
    """
    N = D.shape[0]
    backend = detect_solver(solver)
    eps = max(float(D.max()), 1.0) * 1e-10
    medoid_tie = np.array([(j + 1) * eps for j in range(N)], dtype=float)

    if backend == "gurobi":
        import gurobipy as gp  # type: ignore

        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            with gp.Model(f"kmedoids_{geometry}", env=env) as model:
                model.setParam("MIPGap", 0.0)
                y = model.addVars(N, vtype=gp.GRB.BINARY, name="y")
                z = model.addVars(N, N, lb=0.0, ub=1.0, name="z")
                model.addConstr(gp.quicksum(y[j] for j in range(N)) == k)
                for i in range(N):
                    model.addConstr(gp.quicksum(z[i, j] for j in range(N)) == 1.0)
                    for j in range(N):
                        model.addConstr(z[i, j] <= y[j])
                obj = gp.quicksum(D[i, j] * z[i, j] for i in range(N) for j in range(N)) + gp.quicksum(
                    medoid_tie[j] * y[j] for j in range(N)
                )
                model.setObjective(obj, gp.GRB.MINIMIZE)
                model.optimize()
                if model.Status != gp.GRB.OPTIMAL:
                    raise RuntimeError(f"Gurobi k-medoids failed: status {model.Status}")
                medoid_idx = [j for j in range(N) if y[j].X > 0.5]
                chosen_solver = "gurobi"
    else:
        # HiGHS MILP: vars = [y_0..y_{N-1}, z_{0,0}..z_{N-1,N-1}]
        n_vars = N + N * N
        c = np.zeros(n_vars, dtype=float)
        c[:N] = medoid_tie
        c[N:] = D.ravel()

        integrality = np.zeros(n_vars, dtype=int)
        integrality[:N] = 1

        lb = np.zeros(n_vars, dtype=float)
        ub = np.ones(n_vars, dtype=float)

        # Build sparse constraint matrix via scipy.sparse for speed
        from scipy import sparse

        rows_idx = []
        cols_idx = []
        vals = []
        cl = []
        cu = []
        r = 0

        # 1) sum_j y_j == k
        for j in range(N):
            rows_idx.append(r)
            cols_idx.append(j)
            vals.append(1.0)
        cl.append(float(k))
        cu.append(float(k))
        r += 1

        # 2) sum_j z_{ij} == 1 for each i
        for i in range(N):
            base = N + i * N
            for j in range(N):
                rows_idx.append(r)
                cols_idx.append(base + j)
                vals.append(1.0)
            cl.append(1.0)
            cu.append(1.0)
            r += 1

        # 3) z_{ij} - y_j <= 0 for each i, j
        for i in range(N):
            base = N + i * N
            for j in range(N):
                rows_idx.append(r)
                cols_idx.append(base + j)
                vals.append(1.0)
                rows_idx.append(r)
                cols_idx.append(j)
                vals.append(-1.0)
                cl.append(-np.inf)
                cu.append(0.0)
                r += 1

        A = sparse.csc_matrix((vals, (rows_idx, cols_idx)), shape=(r, n_vars))
        res = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A, np.array(cl), np.array(cu)),
            options={"mip_rel_gap": 0.0},
        )
        if not res.success:
            raise RuntimeError(f"HiGHS k-medoids MILP failed: {res.message}")
        medoid_idx = [j for j in range(N) if res.x[j] > 0.5]
        chosen_solver = "highs"

    # Assign each county deterministically to its nearest selected medoid
    assign_sub = D[:, medoid_idx]
    nearest_pos = np.argmin(assign_sub, axis=1)
    # Canonicalize cluster IDs by descending mean first-week share / medoid index
    exact_obj = float(np.sum(assign_sub[np.arange(N), nearest_pos]))
    sil = float(silhouette_score(D, nearest_pos, metric="precomputed")) if 1 < k < N else np.nan

    medoid_fips = [fips_index[j] for j in medoid_idx]
    labels = {fips_index[i]: int(nearest_pos[i]) for i in range(N)}
    return ClusteringSolution(
        geometry=geometry,
        k=k,
        medoid_fips=medoid_fips,
        labels=labels,
        objective=exact_obj,
        silhouette=sil,
        solver=chosen_solver,
    )


def run_geometry_clustering_audit(
    county_summary: pd.DataFrame,
    k_range: range = range(2, 7),
    focal_k: int = 4,
    geometries: tuple[str, ...] = ("euclidean", "mahalanobis", "manhattan", "cosine"),
    solver: SolverChoice = "auto",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare exact global k-Medoids across multiple inner-product/metric geometries.

    Returns:
      - k_sweep_df: Silhouette & objective across k=2..6 for each geometry
      - assignments_df: Per-county cluster labels and medoid flags at focal_k
      - ari_matrix_df: Pairwise Adjusted Rand Index between geometries at focal_k
      - profiles_df: Mean feature profile and exemplar county of each Mahalanobis & Euclidean cluster
    """
    X = build_county_feature_matrix(county_summary)
    fips_list = list(X.index)

    dist_mats = {g: compute_distance_matrix(X, g) for g in geometries}
    sweep_rows = []
    focal_solutions: dict[str, ClusteringSolution] = {}

    for g in geometries:
        for k in k_range:
            sol = solve_k_medoids_milp(dist_mats[g], fips_list, k=k, geometry=g, solver=solver)
            sweep_rows.append(
                {
                    "geometry": g,
                    "k": k,
                    "objective": sol.objective,
                    "silhouette": sol.silhouette,
                    "medoids": ",".join(sol.medoid_fips),
                    "solver": sol.solver,
                }
            )
            if k == focal_k:
                focal_solutions[g] = sol

    k_sweep_df = pd.DataFrame(sweep_rows)

    # Build county assignment table at focal_k
    assign_df = county_summary[
        ["state", "county", "food_pct", "above_state", "share_pct", "lowest_pct", "w1_win_pct", "w1_month_gini", "w1_ch_per_1k"]
    ].copy()
    for g in geometries:
        sol = focal_solutions[g]
        assign_df[f"cluster_{g}"] = assign_df.index.map(sol.labels)
        assign_df[f"is_medoid_{g}"] = assign_df.index.isin(sol.medoid_fips)

    # Pairwise Adjusted Rand Index across geometries
    ari_mat = pd.DataFrame(index=list(geometries), columns=list(geometries), dtype=float)
    for g1 in geometries:
        l1 = [focal_solutions[g1].labels[f] for f in fips_list]
        for g2 in geometries:
            l2 = [focal_solutions[g2].labels[f] for f in fips_list]
            ari_mat.loc[g1, g2] = float(adjusted_rand_score(l1, l2))

    # Build human-readable archetype profiles for Euclidean and Mahalanobis
    prof_rows = []
    for g in ("euclidean", "mahalanobis"):
        if g not in focal_solutions:
            continue
        sol = focal_solutions[g]
        col = f"cluster_{g}"
        for cid in sorted(assign_df[col].unique()):
            sub = assign_df[assign_df[col] == cid]
            med_fips = sol.medoid_fips[cid]
            med_row = assign_df.loc[med_fips]
            prof_rows.append(
                {
                    "geometry": g,
                    "cluster_id": cid,
                    "n_counties": int(len(sub)),
                    "n_above_state_fi": int(sub["above_state"].sum()),
                    "exemplar_county": f"{med_row['county']}, {med_row['state']}",
                    "mean_share_pct": float(sub["share_pct"].mean()),
                    "mean_lowest_pct": float(sub["lowest_pct"].mean()),
                    "mean_w1_win_pct": float(sub["w1_win_pct"].mean()),
                    "mean_month_gini": float(sub["w1_month_gini"].mean()),
                    "mean_w1_ch_per_1k": float(sub["w1_ch_per_1k"].mean()),
                    "mean_food_pct": float(sub["food_pct"].mean()),
                }
            )
    profiles_df = pd.DataFrame(prof_rows)
    return k_sweep_df, assign_df, ari_mat, profiles_df
