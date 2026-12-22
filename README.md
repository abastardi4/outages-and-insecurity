# SNAP Issuance Timing and Power Outage Preparedness

Can the monthly SNAP issuance calendar improve how food assistance organizations prioritize counties for power outage preparedness?

I examined 29 counties across New Hampshire, Rhode Island, and Vermont—three states where all regular SNAP recipients share a single statewide monthly issuance date (the 5th in NH; the 1st in RI and VT). Combining 15-minute county electricity outage records from Oak Ridge National Laboratory's EAGLE-I v4 archive with County Health Rankings food-insecurity estimates, the analysis measures outage burden in equal 168-hour weeks starting at issuance and compares simple historical rankings, exact robust optimization models solved in Gurobi, machine learning, and online learning on held-out future months.

On the two-year baseline (October 2023 through September 2025; 685 matched county-cycles across 418,373 snapshots), choosing three of the 15 counties above their state's food-insecurity rate produces a sharp reversal when a single storm month is removed:

![FY2025 decision comparison and capacity sweep](figures/decision_comparison.png)

Across all 12 test cycles (October 2024 through September 2025), ranking by all four weeks covers **61.4%** of eligible first-week customer-hours, beating $\Gamma=1$ robust optimization (**58.4%**) and first-week-only ranking (**41.8%**). Removing July 2025—when Providence County, RI recorded 186,989.5 first-week customer-hours—flips the winner to first-week-only (**57.7%** versus **49.1%**).

Extending the panel to six full years (October 2019 through September 2025; 2,045 matched cycles across 1,173,130 snapshots) and running an expanding five-year rolling test (FY2021–FY2025) clarifies why. Over five unseen years, first-week-only ranking leads on raw customer-hours (**45.1%** versus **40.3%** for all four weeks), whereas normalizing by county customer count (ORNL `MCC.csv`) flips the advantage back to lower-variance rules (**48.4%** for all four weeks, log-dampened first week, and median monthly burden across all five years). On 60 unseen monthly updates, supervised machine learning models consistently lag simple cumulative rules (**27.4%–31.1%** versus **45.7%**), while Hedge online learning tracks the best expert within 0.7 percentage points (**45.0%**).

None of these figures estimate spoiled groceries, affected SNAP households, or dollar savings. EAGLE-I records electric customer accounts, including businesses, and the results measure only observed calendar coincidence and outage-burden coverage.

## Write-up

- [Methods](docs/methods.md): study clock, missingness rules, timing metrics, exact Gurobi MILP formulations, rolling chronological splits, and monthly ML/online learning.
- [Results](docs/findings.md): two-year baseline verification, six-year persistence, single-month reversals, size normalization, ML versus online learning, and limitations.
- [Data](docs/data_dictionary.md): public sources, MD5 checksums, exact fields, and table inventory.

## Files

`src/snap_outage/` contains the data preparation, timing analysis, Gurobi/HiGHS MILP optimization, validation, ML/online learning, and plotting code. `data/` holds the reference county table and the verified 2-year and 6-year processed panels. `results/` holds the generated summary CSVs and `summary.json`. `figures/` holds three graphics summarizing county timing, baseline reversals, and multi-year validation. `notebooks/SNAP_Outage_Study.ipynb` runs the full study interactively. `tests/` verifies baseline numerical reproduction, exact MILP optimality (Gurobi vs. HiGHS vs. brute force), data invariants, and anti-leakage splits.

The code uses Python 3.10+; dependencies are in `pyproject.toml` and `requirements.txt`. `gurobipy` is used automatically when available (including with Virginia Tech's floating license via `GRB_LICENSE_FILE` when on VT Wi-Fi/VPN), with an identical exact SciPy HiGHS fallback. Run `make run` to rebuild all tables and figures and `make test` to run all checks.
