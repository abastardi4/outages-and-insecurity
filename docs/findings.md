# Results

All figures and tables below are generated directly by `PYTHONPATH=src python3 -m snap_outage.cli run-all` using **Gurobi 14.0.0** (`MIPGap = 0.0`) on verified EAGLE-I v4 and March 2026 County Health Rankings data. No household impacts, spoiled groceries, or monetary savings are estimated.

---

## 1. Timing Exposure: Two-Year Baseline vs. Six-Year History

### Exact Baseline Reproduction (October 2023 – September 2025)

Rebuilding from the MD5-verified 2023–2025 Figshare EAGLE-I CSVs reproduces the baseline dataset cell-for-cell: **2,784 county-weeks**, **418,373 numeric 15-minute snapshots**, **6,267 explicit blank rows**, and **685 matched 4-week county-cycles** across 29 counties.

- **Single storms dominate state shares:** Over 2023–2025, New Hampshire's pooled first-week share is **39.9%**, but removing April 2024 alone (when a major Nor'easter hit around NH's April 5 issuance date) drops it to **20.1%**. Vermont drops from **23.2%** to **11.6%** without April 2024; Rhode Island stays near **26.2%** without April 2024 but drops to **12.8%** without July 2025.
- **Severity versus consistency at the county level:** Among the 15 counties strictly above their state food-insecurity rate, 7 exceed the 25% reference across all matched cycles, but only **Carroll, NH** (**69.0%**, LOO minimum **35.4%**) and **Belknap, NH** (**51.8%**, LOO minimum **28.2%**) stay above 25% after removing every individual month. Notably, Carroll's first week was its largest week in only **4 of 24 cycles** (high severity, low frequency), whereas Belknap's first week was largest in **8 of 24 cycles**.
- **72-hour window check:** Restricting each week to its first 72 hours yields 607 matched county-cycles; Strafford (84.3%, LOO min 45.2%), Carroll (80.8%, LOO min 41.4%), and Belknap (68.5%, LOO min 36.4%) stay above 25% after every single-month omission ([window_72h_2yr.csv](../results/window_72h_2yr.csv)).

### What Changes Over Six Full Years (October 2019 – September 2025)

Expanding to 72 monthly SNAP cycles (**8,352 county-weeks**, **1,173,130 numeric snapshots**, **2,045 matched county-cycles**) provides an essential reality check on two-year storm noise:

| State | 2-Yr Share (%) | 2-Yr Excl. Apr 2024 (%) | 6-Yr Share (%) | 6-Yr LOO Min (%) | 6-Yr LOO Omitted Cycle | 6-Yr W1 Largest Rate (%) |
|---|---:|---:|---:|---:|---|---:|
| New Hampshire | 39.9 | 20.1 | 25.4 | 19.1 | 2024-04 | 23.5 |
| Rhode Island | 26.2 | 26.3 | 39.3 | 22.2 | 2020-08 | 27.2 |
| Vermont | 23.2 | 11.6 | 23.1 | 17.2 | 2019-11 | 24.3 |

![County timing concentration across 2-year and 6-year windows](../figures/county_timing.png)

1. **New Hampshire reverts to 25.4%**—almost exactly the 25% equal-time baseline—while **Rhode Island jumps to 39.3%** because Tropical Storm Isaias hit in early August 2020 (dropping August 2020 pulls RI to 22.2%).
2. **Four of 15 higher-food-insecurity counties stay strictly above 25% under every single-month omission over six years:** **Providence, RI** (55.7%, LOO min 33.4%), **Carroll, NH** (44.9%, LOO min 29.5%), **Bennington, VT** (37.6%, LOO min 32.1%), and **Belknap, NH** (34.5%, LOO min 25.9%) ([county_results_6yr.csv](../results/county_results_6yr.csv)).
3. **No statistical link between food insecurity and first-week timing:** Across all 29 counties over six years, Spearman correlation between food insecurity rate and first-week share is near zero ($\rho = +0.031, p = 0.875$; Mann–Whitney U test comparing above- vs. below-state counties $p = 0.266$), and pooled Week-1 win frequency is **24.5%** (versus 25% by chance). Per-1,000-customer first-week burden shows a modest positive rank correlation with food insecurity ($\rho = +0.306, p = 0.107$), reflecting higher per-customer outage intensity in rural counties (Carroll NH: 57,763 ch/1k; Essex VT: 45,758 ch/1k; Windham VT: 44,742 ch/1k versus Chittenden VT: 1,657 ch/1k).
4. **Midnight anchor check (`anchor = 0` vs. `anchor = 6`):** Shifting the cycle start back 6 hours to midnight Eastern changes 6-year county shares by at most $\pm 3.55$ percentage points (median absolute difference $0.75$ pp), and the exact same four higher-food-insecurity counties remain strictly above 25% under LOO ([anchor_sensitivity_6yr.csv](../results/anchor_sensitivity_6yr.csv)).

---

## 2. Operations Research: Baseline Reversal and Five-Year Rolling Backtest

### Baseline FY2025 Evaluation (10 Training Cycles, 12 Test Cycles, $k = 3$)

| Rule | Selected Counties | FY2025 Coverage (%) | Excl. July 2025 (%) | Worst LOO Test Month (%) |
|---|---|---:|---:|---:|
| All four weeks | Carroll, NH / Providence, RI / Strafford, NH | **61.4** | 49.1 | 49.1 |
| Omit largest month ($\Gamma = 1$ MILP) | Carroll, NH / Grafton, NH / Providence, RI | 58.4 | 44.8 | 44.8 |
| First week only | Carroll, NH / Belknap, NH / Strafford, NH | 41.8 | **57.7** | 21.3 |
| *Ex-post Fixed Oracle* | *Providence, RI / Carroll, NH / Belknap, NH* | *69.6* | *60.7* | — |

The winner flips completely when July 2025 is omitted because `All four weeks` and `Omit largest month` included Providence County, RI (which logged 186,989.5 first-week customer-hours in July 2025 alone), while `First week only` omitted Providence. Across capacities $k = 1..5$, `All four weeks` leads on the full FY2025 window at every capacity (`19.2%`, `54.2%`, `61.4%`, `76.8%`, `81.0%`), whereas `Omit largest month` lags sharply at $k = 1$ (`4.2%`) and $k = 2$ (`23.4%`) before catching up at $k = 3..5$ ([baseline_capacity_test.csv](../results/baseline_capacity_test.csv)).

Removing the food-insecurity screen on FY2025 (all 29 counties; 6 common training cycles, 10 test cycles) produces the same ordering on a larger denominator: `All four weeks` **37.1%**, `Omit largest month` **29.2%**, `First week only` **25.0%** ([baseline_unscreened_29.csv](../results/baseline_unscreened_29.csv)).

### Expanding Five-Year Rolling Backtest (FY2021–FY2025, 60 Unseen Months, $k = 3$)

Testing across five separate unseen years reveals three structural mechanisms that a single test year cannot expose:

| Rule ($k = 3$) | 5-Yr Pooled Absolute (%) | 5-Yr LOO-Min Absolute (%) | 5-Yr Pooled Per-1k MCC (%) | 5-Yr Annual Std Per-1k (%) | 5-Yr Pooled All-29 Unscreened (%) |
|---|---:|---:|---:|---:|---:|
| *Ex-post Fixed Oracle* | *61.3* | *52.5* | *58.5* | *4.0* | *41.5* |
| First week only | **45.1** | **43.2** | 44.0 | 14.0 | 21.0 |
| Hybrid 50/50 shrinkage | **45.1** | **43.2** | 44.0 | 14.0 | 22.7 |
| Log-dampened W1 | 43.5 | 41.5 | **48.4** | **4.0** | 19.5 |
| Minimax relative regret MILP | 41.8 | 39.7 | 46.4 | 6.4 | 23.4 |
| All four weeks | 40.3 | 37.4 | **48.4** | **4.0** | 22.8 |
| Omit 2 largest ($\Gamma = 2$ MILP) | 37.8 | 35.6 | 45.1 | 8.8 | 24.2 |
| Omit largest month ($\Gamma = 1$ MILP) | 33.9 | 31.5 | 47.9 | 5.0 | **27.3** |
| Median monthly W1 | 28.7 | 25.9 | **48.4** | **4.0** | 25.4 |
| CVaR-50% lower tail MILP | 28.5 | 25.7 | 26.3 | 12.4 | 17.0 |

![Five-year rolling OR and 60-month ML/Online comparison](../figures/rolling_validation.png)

1. **History length changes the bias–variance balance:** With only 10 training cycles in the baseline FY2025 split, `First week only` missed Providence, RI and scored 41.8%. Once the expanding training window reaches 48 cycles in FY2025, `First week only`, `Omit largest month`, and `Hybrid 50/50` all select the exact hindsight Oracle trio (**69.6%**) ([rolling_5yr_yearly_abs.csv](../results/rolling_5yr_yearly_abs.csv)).
2. **Volume versus per-customer rate flips which rules win:** On raw customer-hours, rare hurricane/snowstorm spikes in high-customer counties dominate total volume, so deleting large months ($\Gamma = 1$, CVaR-50%) hurts pooled coverage (**33.9%** and **28.5%** vs. **45.1%** for `First week only`). Once normalized per 1,000 modeled customers (`MCC.csv`), **`All four weeks`, `Log-dampened W1`, and `Median monthly W1` tie for first at 48.4%**, winning all five test years with tiny annual dispersion ($\sigma = 4.0\%$ vs. $14.0\%$ for `First week only`) ([rolling_5yr_summary_per1k.csv](../results/rolling_5yr_summary_per1k.csv)).
3. **Unscreened 29-county robustness:** Across all 29 counties over five years, **`Omit largest month` ($\Gamma = 1$ MILP) ranks #1 overall (27.3% pooled, 26.0% LOO-min)**, outperforming both `All four weeks` (22.8%) and `First week only` (21.0%) ([rolling_5yr_summary_unscreened29.csv](../results/rolling_5yr_summary_unscreened29.csv)).

---

## 3. Monthly Machine Learning vs. Online Learning (Hedge)

### Baseline 12-Month Check (FY2025)
- **Last three first weeks:** **55.7%** overall (**41.7%** excluding July 2025); strictly beats the tree in **5 of 12 months** (6 ties).
- **Decision tree (`max_depth=2`):** **53.1%** overall (**38.1%** excluding July 2025); strictly beats the baseline in **1 of 12 months** ([baseline_monthly_ml_summary.csv](../results/baseline_monthly_ml_summary.csv)).

### 60-Month Expanding Benchmark (October 2020 – September 2025)

| Monthly Strategy ($k = 3$) | Pooled 60-Month Coverage (%) | Mean Monthly (%) | Median Monthly (%) | Worst LOO Month (%) |
|---|---:|---:|---:|---:|
| *Monthly Hindsight Oracle* | *74.1* | *65.2* | *62.8* | *71.4* |
| Expanding W1 Only | **45.7** | 41.1 | 40.0 | **43.8** |
| **Online: Hedge Top-Expert** | **45.0** | 40.7 | 40.0 | **43.2** |
| **Online: Hedge Consensus** | **45.0** | 40.7 | 37.9 | **43.0** |
| Expanding Log-W1 | 43.5 | 39.4 | 37.5 | 41.5 |
| Expanding All-4-Weeks | 40.6 | 39.4 | 37.5 | 37.9 |
| Last 3 First Weeks | 36.0 | 31.5 | 26.1 | 32.2 |
| Expanding Gamma-1 Robust | 33.6 | 40.1 | 38.3 | 31.3 |
| ML: Decision Tree | 31.1 | 29.8 | 23.7 | 28.6 |
| ML: Random Forest | 29.0 | 36.0 | 31.2 | 26.1 |
| ML: Gradient Boosting | 27.7 | 36.0 | 32.4 | 24.9 |
| ML: Ridge ($\log(1+y)$) | 27.4 | 35.3 | 33.2 | 24.7 |

Even with 60 evaluation months and up to five years of expanding training history, **every supervised ML model trails cumulative historical ranking by 14 to 18 percentage points**. Short-horizon lag regressors chase transient storm spikes in a system where month-to-month extreme weather is nearly memoryless. By contrast, **Hedge online learning** adapts purely from observed monthly coverage and finishes within **0.67 percentage points** of the best fixed hindsight expert (**45.0%** vs. **45.7%**) ([expanding_60m_ml_online_summary.csv](../results/expanding_60m_ml_online_summary.csv)).

---

## 4. Limitations

1. **Commercial and residential accounts are combined:** EAGLE-I counts electric customer accounts across all sectors. Customer-hours cannot be converted into household counts or SNAP recipient impacts.
2. **Missing observations remain ambiguous:** Absent 15-minute records can represent either zero outages or utility scraper outages. Screening on `matched4` removes wholly empty weeks, but partial-week dropouts remain possible.
3. **Modeled retrospective food-insecurity screen:** County Health Rankings Measure 139 (Feeding America Map the Meal Gap 2023) is model-derived and released retrospectively. All multi-year benchmarks are therefore reported both with and without this screen.
4. **Spatial storm correlation:** Multi-county storms hit neighboring New England counties simultaneously; 2,045 matched county-cycles are not 2,045 independent experiments. Leave-one-month-out and multi-year rolling evaluations are used specifically to avoid treating correlated counties as independent trials.
5. **No causal or economic claims:** Neither food spoilage, retail disruption, nor intervention savings can be identified from these files.
