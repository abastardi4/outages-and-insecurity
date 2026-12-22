# SNAP Issuance Timing and Power Outage Preparedness

Can the monthly SNAP issuance calendar improve how food-assistance organizations prioritize counties for power outage preparedness?

In a retrospective study of 29 counties across New Hampshire, Rhode Island, and Vermont—three states where regular monthly SNAP benefits are issued on a single statewide date (the 5th in NH; the 1st in RI and VT)—15 counties had published 2023 County Health Rankings food-insecurity rates strictly above their respective state benchmarks. Combining 15-minute electricity outage records from Oak Ridge National Laboratory's EAGLE-I v4 archive (2019–2025) with modeled 2022 electric account counts (`MCC.csv`), I measured outage exposure in equal 168-hour weeks anchored to regular issuance and evaluated historical rankings, exact Gurobi MILP robust optimization models, supervised machine learning, and online multiplicative-weights selection on chronologically separated future outage months.

Across 59 evaluable months in the five-year expanding rolling test (FY2021–FY2025, selecting $k = 3$ of the 15 screened counties each year), **first-week-only** and **hybrid 50/50** rankings each covered **45.1%** of recorded first-week electric customer-hours, compared with **40.3%** for **all four weeks**. However, the two rules selected identical counties in three of five fiscal years, and their pooled comparison behaves very differently when removing evaluation months versus historical training months:

![Paired evaluation vs. training-month deletion sensitivity](figures/month_sensitivity.png)

Holding annual county lists fixed and deleting each of the 59 scored evaluation months in turn never reverses the lead (**0 of 59 reversals**, range `+1.94` to `+7.17` percentage points; December 2020 alone accounts for 64.9% of the five-year difference). Deleting one historical month at a time from the training folds and reselecting the lists reverses the ordering in **2 of 48 runs** (August 2020: `-6.19 pp`; March 2023: `-2.38 pp`; range `-6.19` to `+19.18 pp`).

Four additional checks clarify what drives the rankings:

- **Cross-week negative controls:** Holding dates, candidates, and capacity fixed across the 59 scored future first weeks, ranking by historical Week 1 (**45.1%**) beats All four weeks (**40.3%**), Week 2 (**34.2%**), Week 3 (**31.1%**), static 2022 account counts (**30.6%**), Week 4 (**24.8%**), and Weeks 2–4 combined (**23.2%**). On the 51 common complete-4-week test months, historical Week 1 covers **45.9%** of future Week 1 versus **34.5%** on average across future Weeks 2–4.
- **Short vs. long FY2025 training history:** On the same 12 FY2025 test months, a 10-month training history favors All four weeks (**61.4%**) over First week only (**41.8%**) because Providence, RI recorded 186,989.5 customer-hours during a July 2025 storm (removing July 2025 flips the winner to First week only at **57.7%** vs. **49.1%**; slot-level auditing shows 44 absent slots, 39 blank slots, and 15 repeated peak readings during that storm). With 48 training months, First week only, Hybrid 50/50, and $\Gamma=1$ robust MILP all select the FY2025 hindsight Oracle trio (**69.6%**).
- **Rate normalization vs. raw customer-hours:** Normalizing training scores by modeled 2022 accounts (`MCC.csv`) shifts selection toward smaller, higher-rate counties (`Carroll, NH / Essex, VT / Windham, VT`), raising summed county-rate coverage to **48.4%** while lowering raw customer-hour coverage to **30.1%**.
- **Monthly ML sensitivity and online Hedge:** On the 59 complete expanding months (excluding February 2021 without zero-imputation), shallow decision trees produce split ties crossing the 3rd slot in 58 of 59 log-target months (median tie group: 8 counties), causing identical fitted predictions to span **24.0%** (descending FIPS) to **43.5%** (prior-mean tiebreaker) with **25.1%** analytical tie-averaged coverage (**29.7%** on raw targets). Deterministic Hedge online selection follows `Expanding W1 Only` on 55 of 59 scored months and finishes within **0.67 pp** (**45.0%** vs. **45.6%**).

All outage figures are strictly **recorded electric customer-hours** (or customer-hours per 1,000 modeled 2022 accounts). EAGLE-I aggregates residential and commercial accounts; these results describe historical outage exposure around regular issuance dates and do not estimate household food loss, SNAP recipient outages, dollar savings, or intervention effects.

## Write-up

- [Methods](docs/methods.md): study clock, missingness rules, timing metrics, exact Gurobi MILP formulations, rolling chronological splits, paired sensitivity, cross-week controls, and ML/online protocols.
- [Results](docs/findings.md): timing concentration, storm-week data quality audit, FY2025 short vs. long splits, five-year selections and paired month-deletion sensitivity, 4×4 cross-week matrix, normalization cross-evaluation, common-calendar screening, and ML tie/target sensitivity.
- [Data](docs/data_dictionary.md): public sources, verified Figshare v4 MD5 checksums, column schemas, and complete table inventory.

## Files and Setup

`src/snap_outage/` contains the data preparation, timing analysis, Gurobi MILP optimization, validation, ML/online learning, plotting, and CLI modules. `data/` holds the reference tables, storm-week slot audit, and 2-year and 6-year processed panels. `results/` holds all generated CSV tables and strict RFC 8259 `summary.json` (including environment and SHA-256 provenance). `figures/` holds four graphics (`county_timing.png`, `decision_comparison.png`, `month_sensitivity.png`, `ml_and_cross_week.png`). `notebooks/SNAP_Outage_Study.ipynb` runs the full study interactively. `tests/` verifies data integrity, exhaustive MILP optimality across all 75 annual folds, anti-leakage guarantees, tie accounting, strict JSON, Python 3.10+ notebook compatibility, and out-of-checkout CLI execution.

Requirements: Python 3.10+ (tested on 3.10+ syntax), a working Gurobi (`gurobipy`) installation, and the cloned repository with its supplied CSVs in `data/` (no multi-GB raw downloads are needed to run the analysis).

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m snap_outage.cli run-all
```

If running an installed wheel outside the repository checkout, pass `--data-dir /path/to/repo/data --output-dir /path/to/output`. On Unix/macOS with Make installed, `make run` and `make test` invoke the same commands (`make rebuild-reference` and `make rebuild-6yr` rebuild raw CSVs from public sources via `curl`).
