# Does SNAP Issuance Timing Improve Power Outage Preparedness in Food-Insecure Communities?

**An Operations Research, Robust Optimization, Online Learning, and Exact-Clustering Study Across 29 New England Counties (2019–2025)**

[![Tests](https://img.shields.io/badge/tests-34%20passing-brightgreen)](#verification--testing)
[![Data](https://img.shields.io/badge/EAGLE--I%20v4-MD5%20verified-blue)](docs/sources.md)
[![Solver](https://img.shields.io/badge/MILP-Gurobi%20%2F%20HiGHS%20exact-183452)](src/snap_outage/optimization.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Research Question

When households receive Supplemental Nutrition Assistance Program (SNAP) benefits, a large share of monthly grocery purchasing occurs in the first week after issuance—USDA FY 2022 redemption data (Table B.16) report **46.4%** redeemed within seven days in New Hampshire, **44.8%** in Rhode Island, and **58.4%** in Vermont (**56.3%** nationwide).

This study tests a focused, data-derived Operations Research question without fabricating pantry inventories, household spoilage quantities, or dollar savings:

> **Can the timing of SNAP benefit issuance improve how regional food assistance organizations prioritize counties for power outage preparedness reviews—and how do exact robust optimization, size normalization, machine learning, online learning, and exact clustering behave when tested across both 2-year and 6-year historical outage archives?**

All three study states (**New Hampshire: 5th**, **Rhode Island: 1st**, **Vermont: 1st**) use a **single statewide monthly SNAP issuance date**, eliminating the need to estimate caseload splits across staggered calendars, and maintained **87%–100% EAGLE-I utility coverage** across 2019–2025.

---

## Key Empirical & Operations Research Findings

### 1. Exact Reproduction of the 2-Year Baseline (Oct 2023 – Sep 2025) & 6-Year Longitudinal Expansion (Oct 2019 – Sep 2025)

We independently rebuilt the baseline 2-year panel from Figshare EAGLE-I v4 CSVs (verifying all published MD5 checksums; **2,784 county-weeks, 418,373 numeric snapshots, 685 matched 4-week county-cycles**, matching the baseline archive cell-for-cell) and expanded it to **6 full years (Oct 2019 – Sep 2025: 8,352 county-weeks, 1,173,130 numeric snapshots, 2,045 matched county-cycles)** plus a **midnight-anchor (`anchor=0`)** sensitivity check.

| Metric | 2-Year Baseline (Oct 2023 – Sep 2025) | 6-Year Panel (Oct 2019 – Sep 2025) |
|---|---:|---:|
| Matched 4-week county-cycles | 685 | 2,045 |
| Numeric 15-minute snapshots | 418,373 | 1,173,130 |
| NH pooled first-week share (excl. Apr 2024) | 39.9% (20.1%) | 25.4% (19.1%) |
| RI pooled first-week share (LOO min) | 26.2% (12.8%, Jul 2025) | 39.3% (22.2%, Aug 2020) |
| VT pooled first-week share (excl. Apr 2024) | 23.2% (11.6%) | 23.1% (19.8%) |
| Above-state-FI counties > 25% (all cycles) | 7 / 15 | 8 / 15 |
| Above-state-FI counties > 25% (after **every** single-month drop) | **2 / 15** (Carroll NH, Belknap NH) | **4 / 15** (Providence RI, Carroll NH, Bennington VT, Belknap NH) |
| Pooled week-1 win frequency (all 29 counties) | 22.5% | 24.5% |
| Spearman $\rho$: food insecurity vs. W1 share ($p$-value) | $-0.21$ ($p = 0.28$) | $+0.03$ ($p = 0.87$) |
| Spearman $\rho$: food insecurity vs. per-1k-customer W1 burden | $+0.28$ ($p = 0.14$) | $+0.31$ ($p = 0.11$) |

![County Timing Concentration: 2-Year vs 6-Year](figures/fig1_county_timing_2yr_vs_6yr.png)

- **Single-storm distortion vs. multi-year persistence:** In 2023–2025, April 2024's snowstorm drove New Hampshire's pooled share to 39.9%; over 6 years, NH reverts to **25.4%** while Rhode Island rises to **39.3%** (driven partly by August 2020's Tropical Storm Isaias). Non-parametric rank tests show **no systematic correlation** between food insecurity rates and first-week outage *timing* ($\rho = 0.03, p = 0.87$), confirming that timing concentration is storm-driven rather than caused by the SNAP calendar.
- **Anchor robustness (`6 a.m.` vs. `midnight` Eastern):** Shifting the cycle clock by 6 hours changes 6-year county shares by at most $\pm 3.6$ pp (median absolute shift $< 1$ pp) and leaves the exact same 4 counties strictly above 25% under leave-one-month-out.

---

### 2. Baseline Winner Reversal vs. 5-Year Rolling Operations Research Evaluation (Exact Gurobi / HiGHS MILP)

In the single FY2025 baseline test year (10 training cycles, $k=3$), **`All four weeks` (61.4%)** beat **`Omit largest month` ($\Gamma=1$ Robust MILP, 58.4%)** and **`First week only` (41.8%)**—yet removing **July 2025** alone flipped the winner to **`First week only` (57.7%)** over **`All four weeks` (49.1%)**.

![Baseline Reversal and Capacity Sweep](figures/fig2_baseline_reversal_and_capacity.png)

To test whether that single-year result generalizes, we generalized the resource selection problem into exact Mixed-Integer Linear Programs (`src/snap_outage/optimization.py`, auto-using **Gurobi** when licensed and **SciPy HiGHS** otherwise at 0% MIP gap) and ran an **expanding-window 5-year rolling backtest (FY2021–FY2025, 60 unseen months)** with strict 1-month temporal buffers:

| Selection Rule ($k=3$, 15 Above-State-FI Counties) | 5-Yr Pooled Absolute (%) | 5-Yr LOO-Min Absolute (%) | 5-Yr Pooled Per-1k MCC (%) | 5-Yr Std Per-1k MCC (%) | 5-Yr Pooled All-29 Unscreened (%) |
|---|---:|---:|---:|---:|---:|
| *Ex-post Fixed Oracle (hindsight ceiling)* | *61.3%* | *52.5%* | *58.5%* | *4.0%* | *41.5%* |
| **First week only** | **45.1%** | **43.2%** | 44.0% | 14.0% | 21.0% |
| **Hybrid 50/50 shrinkage** ($\lambda=0.5$) | **45.1%** | **43.2%** | 44.0% | 14.0% | 22.7% |
| **Log-dampened W1** ($\sum \log(1+W)$) | 43.5% | 41.5% | **48.4%** | **4.0%** | 19.5% |
| **Minimax Relative Regret MILP** | 41.8% | 39.7% | 46.4% | 6.4% | 23.4% |
| **All four weeks** | 40.3% | 37.4% | **48.4%** | **4.0%** | 22.8% |
| **Omit 2 largest ($\Gamma=2$ MILP)** | 37.8% | 35.6% | 45.1% | 8.8% | 24.2% |
| **Omit largest month ($\Gamma=1$ MILP)** | 33.9% | 31.5% | 47.9% | 5.0% | **27.3%** |
| **Median monthly W1** | 28.7% | 25.9% | **48.4%** | **4.0%** | 25.4% |
| **CVaR-50% Lower-Tail MILP** | 28.5% | 25.7% | 26.3% | 12.4% | 17.0% |

![5-Year Rolling OR Comparison](figures/fig3_rolling_5yr_or_comparison.png)

**Why different OR methods win under different objectives (a core OR insight):**
1. **Training horizon matters:** Once training history expands from 10 months to 48 months (FY2025 rolling test), `First week only`, `Omit largest month`, and `Hybrid 50/50` all reach the exact **69.6% ex-post Oracle ceiling**.
2. **Objective scale flips the optimal algorithm:** Under **absolute customer-hours**, deleting storm months ($\Gamma=1$, CVaR-50%) drops extreme-tail counties that dominate total volume, so `First week only` / `Hybrid 50/50` lead (45.1% vs. 40.3%). Once normalized by official ORNL Modeled Customer Counts (**`MCC.csv`**, per-1,000-customer outage hours), **`All four weeks`, `Log-dampened W1`, and `Median monthly W1` tie for #1 at 48.4% across all 5 test years** with less than one-third the year-to-year volatility ($\sigma = 4.0\%$ vs. $14.0\%$).
3. **Removing the food-insecurity screen (all 29 counties):** Across all 29 counties over 5 years, **`Omit largest month` ($\Gamma=1$ MILP) ranks #1 overall (27.3% pooled, 26.0% LOO-min)**, beating both `All four weeks` (22.8%) and `First week only` (21.0%).

![MCC Normalization and Shrinkage Frontier](figures/fig4_mcc_normalization_and_shrinkage.png)

---

### 3. Machine Learning vs. Online Learning (Hedge) Over 60 Unseen Months

Reproducing the baseline 12-month ML test confirms `Last three first weeks` (**55.7%**) edges out a shallow `DecisionTreeRegressor` (**53.1%**), winning 5 months to 1 (6 ties). Expanding to **60 unseen evaluation months (Oct 2020 – Sep 2025)** with strictly leak-free features confirms a striking negative finding for supervised regression—and a strong positive finding for **Online Learning**:

- Every supervised ML model trained on short-term lag + seasonal features **underperforms cumulative historical ranking**: `Decision Tree` (**31.1%**), `Random Forest` (**29.0%**), `Gradient Boosting` (**27.7%**), and `Ridge` (**27.4%**) trail `Expanding W1 Only` (**45.7%**) and `Expanding All-4-Weeks` (**40.6%**) because regional weather shocks are nearly memoryless month-to-month.
- **Online Learning (Hedge / Multiplicative Weights)** over transparent OR experts—requiring zero synthetic intervention rewards—achieves **45.0% pooled coverage**, tracking the best hindsight expert within **0.67 percentage points** (`LOO-min 43.2%`).

![Expanding 60-Month ML and Hedge Online Learning](figures/fig5_ml_and_hedge_online.png)

---

### 4. Exact MILP County Archetype Clustering Across Non-Euclidean Geometries

To formalize the study's **Severity vs. Consistency** distinction (e.g., Carroll NH's 49.6% single-month concentration vs. Belknap NH's 36.1% win rate), we solved **exact globally optimal $k$-Medoids MILPs** (0% gap) on six observed county indicators (`share_pct`, `lowest_pct`, `w1_win_pct`, `w1_month_gini`, `log_w1_ch_per_1k`, `food_pct`) across four geometries: **Euclidean**, **Mahalanobis** ($\Sigma^{-1}$ inner product), **Manhattan ($L_1$)**, and **Cosine**.

- **Metric choice dramatically changes county archetypes:** Exact Euclidean vs. Mahalanobis $k$-Medoids ($k=4$) yield an **Adjusted Rand Index of just `0.07`** (while Manhattan vs. Cosine agree strongly at `ARI = 0.68`). Because timing concentration features are correlated, Euclidean distance double-counts them, whereas the Mahalanobis inner product isolates the extreme coastal storm pair (**Kent & Providence, RI**: mean W1 share 48.0%, Gini 0.90) from high-per-customer rural counties (**Windsor, VT** exemplar: 25,807 ch/1k) and low-exposure counties (**Hillsborough, NH** exemplar: 5,927 ch/1k).

![Exact MILP County Clustering Across Geometries](figures/fig6_exact_milp_clustering_geometries.png)

---

## Repository Structure

```text
outages-and-insecurity/
├── README.md                          # Project overview, verified findings, quickstart
├── LICENSE                            # MIT License
├── pyproject.toml / requirements.txt  # Python 3.10+ dependencies (optional gurobipy)
├── Makefile                           # Reproducible make targets
├── docs/
│   ├── sources.md                     # Primary public data links, MD5 checksums, field dictionary
│   └── methodology_and_paper.md       # Full APA-7 / ISE research paper draft
├── data/
│   ├── reference/                     # Official CHR 2023 food insecurity + ORNL MCC / coverage / DQI
│   └── processed/                     # Verified 2-yr & 6-yr county-week panels (6 a.m. & midnight anchors)
├── src/snap_outage/
│   ├── config.py                      # Canonical constants, Figshare v4 manifest, SNAP schedule
│   ├── prepare.py                     # Streaming MD5-verified Figshare + CHR data pipeline
│   ├── timing.py                      # Phase 2 EDA, LOO sensitivity, 72h & anchor checks, rank tests
│   ├── optimization.py                # Phase 3 Exact Gurobi / HiGHS MILP suite (Gamma, CVaR, Regret)
│   ├── validation.py                  # Anti-leakage splits, capacity sweeps, 5-year rolling backtest
│   ├── ml_online.py                   # Phase 4 Supervised ML + Hedge Online Learning
│   ├── clustering.py                  # Phase 5 Exact MILP k-Medoids across 4 geometries
│   ├── figures.py                     # Publication-grade figure generator
│   └── cli.py                         # One-command full pipeline runner
├── notebooks/
│   └── SNAP_Outage_Study.ipynb        # Self-contained, executed interactive notebook (Colab-ready)
├── results/                           # All reproducible CSV tables and summary.json
├── figures/                           # All 6 high-DPI publication figures
└── tests/                             # 34 pytest verification tests (reproduction, MILP exactness, anti-leakage)
```

---

## Quickstart & Reproduction

### 1. Run the complete analysis suite (using included verified processed panels)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run all 5 phases (baseline 2-yr + 6-yr longitudinal + exact MILPs + ML/Hedge + clustering + figures)
PYTHONPATH=src python3 -m snap_outage.cli run-all
```

### 2. Using a Virginia Tech / Academic Gurobi License

All MILP models in `src/snap_outage/optimization.py` and `src/snap_outage/clustering.py` automatically detect **Gurobi (`gurobipy`)** and solve to `MIPGap = 0.0`, falling back seamlessly to **SciPy HiGHS** (`mip_rel_gap = 0.0`) when Gurobi is absent. All models in this study contain 30–870 variables, so `gurobipy` solves every model cleanly even off-campus; for larger national extensions using the Virginia Tech floating token server (requires VT Wi-Fi or VT VPN), place VT's `gurobi.lic` (`TOKENSERVER=gurobi.software.vt.edu`) locally and point `GRB_LICENSE_FILE` to it:

```bash
pip install gurobipy
export GRB_LICENSE_FILE="$HOME/gurobi.lic"   # when connected to VT Wi-Fi or VT VPN
PYTHONPATH=src python3 -m snap_outage.cli run-all --solver gurobi
```

### 3. Rebuild processed panels from raw public Figshare v4 + CHR files

Streaming mode verifies all 7 published Figshare MD5 checksums on the fly without writing ~8.5 GB of temporary CSVs to disk:

```bash
PYTHONPATH=src python3 -m snap_outage.prepare --stream --start-year 2019 --end-year 2025 --also-midnight
```

### 4. Verification & Testing

```bash
PYTHONPATH=src pytest -v
```

The 34 automated tests verify:
- **Cell-for-cell numerical reproduction** of the 2-year baseline study (418,373 snapshots, 685 matched cycles, 69.0% Carroll, 51.8% Belknap, 61.4% / 58.4% / 41.8% fixed rules, July 2025 reversal to 57.7%, and 55.7% / 53.1% monthly ML).
- **Zero-gap exactness** of every MILP formulation ($\Gamma$-robust for $\Gamma=0..3, k=1..5$; CVaR-$\alpha$; Minimax Relative Regret; and Exact $k$-Medoids) against exhaustive brute-force enumeration.
- **Strict temporal anti-leakage guards** and **168-hour DST-safe clock invariants** across all 4 panels.

---

## Key Limitations & Scope Boundaries

Consistent with EAGLE-I and County Health Rankings documentation:
1. **Customer accounts are not households:** EAGLE-I counts electric customer accounts including commercial and industrial meters. All results are reported strictly in electric customer-hours or per-1,000 modeled electric customers.
2. **No fabricated food spoilage or dollar savings:** Public county outage and food-insecurity files cannot establish how many SNAP households lost power, how much food spoiled, or how much an intervention would save. None of those quantities are estimated.
3. **Reporting gaps:** Missing 15-minute intervals may reflect zero outages or reporting dropouts; blank weeks are never imputed as zero.
4. **Modeled food insecurity screen:** County Health Rankings Measure 139 (Feeding America Map the Meal Gap 2023) is a published retrospective modeled estimate; every core optimization comparison is therefore also reported across all 29 counties without the food-insecurity screen.
5. **Spatial correlation:** Regional New England storms hit multiple counties simultaneously, so county-cycles are not statistically independent trials—motivating our leave-one-month-out and multi-year rolling evaluations.
