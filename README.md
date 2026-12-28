# How Stable Are County Outage Priorities During SNAP Issuance Weeks?

*A retrospective operations research study of 29 counties across New Hampshire, Rhode Island, and Vermont (2019–2025).*

When regional food-assistance planners have capacity to prioritize only a few counties for power-outage preparedness around monthly SNAP issuance, how stable is that shortlist when extreme storms, incomplete utility feeds, training-history boundaries, capacity limits, and algorithmic tie-breaking interact?

I combined 15-minute county electricity outage records from Oak Ridge National Laboratory's EAGLE-I v4 archive (2019–2025) with modeled 2022 electric account counts (`MCC.csv`) and March 2026 County Health Rankings food-insecurity estimates (2023 modeled rates) across NH, RI, and VT—three states where regular monthly SNAP benefits are issued on a single statewide date (the 5th in NH; the 1st in RI and VT). Outage exposure is measured in equal 168-hour weeks starting at issuance, and historical rankings, exact Gurobi MILP robust optimization models, supervised machine learning, and online multiplicative-weights selection are evaluated on chronologically separated future outage months.

> **Main retrospective cohort note:** Both the 15-county food-insecurity screen (2023 modeled rates, released March 2026) and `MCC.csv` (2022 modeled accounts) define fixed retrospective inputs relative to FY2021–FY2025. Only the outage histories respect historical cutoffs throughout, so unscreened 29-county benchmarks are reported alongside the screened cohort.

Within the 15 counties retrospectively classified as strictly above their state's 2023 food-insecurity rate, selecting three counties each year using first-week outage history accounted for **45.08%** of recorded first-week electric customer-hours across **59 scored months** in FY2021–FY2025, compared with **40.25%** using all four weeks (`+4.83 pp`, or `262,632.50` of `5,434,446.75` customer-hours). `First week only` and `Hybrid 50/50` chose identical counties in **5 of 5** raw folds (so the hybrid adds no independent replication), while `First week only` and `All four weeks` chose identical counties in **3 of 5** folds. The measured advantage depends sharply on which historical cycles enter the decision:

![Paired evaluation vs. training-cycle deletion sensitivity](figures/month_sensitivity.png)

- **Evaluation vs. training-cycle deletion:** Holding the five annual lists fixed, deleting any individual scored evaluation cycle (**0 of 59 reversals**, range `+1.94` to `+7.17 pp`) or any pair of evaluation cycles (**0 of 1,711 pairs**, minimum `+0.85 pp`) never reverses the ordering. Deleting one historical cycle at a time from the training folds and reselecting reverses the ordering in **2 of 48 runs** (`2020-08`: `-6.19 pp`; `2023-03`: `-2.38 pp`; range `-6.19` to `+19.18 pp`).
- **Training-history eligibility swings robust optimization by +18.04 pp:** Holding the 15 candidate counties and all 59 scored evaluation months fixed, requiring all 29 counties (rather than only the 15 candidates) to be observed for a historical training month to enter the sample lifts `First week only` from `45.08%` to `50.31%`, `All four weeks` from `40.25%` to `43.75%`, and **$\Gamma=1$ robust optimization (`Omit largest month`) from `33.85%` to `51.89%`**—turning it from underperformer to winner on the exact same 59 test outcomes.
- **Calendar alignment is not uniquely successful:** Across identical training and evaluation dates, historical Week 1 (**45.08%**) beats all nonoverlapping weeks (Week 2 `34.20%`, Week 3 `31.09%`, Week 4 `24.77%`, Weeks 2–4 `23.17%`), but a common **5th-of-the-month** calendar in all three states reaches **50.06%** (with April 2024 alone contributing `97.1%` of that lead; excluding April 2024 leaves `44.79%` vs. `44.58%`) and a common **1st-of-the-month** calendar reaches **44.47%**. The SNAP calendar clearly defines the target week of concern; whether state-specific alignment improves training rankings remains open.
- **Capacity, lookback, and food-insecurity screen constraints:** Across capacities $k = 1..5$ on the 59-month benchmark, the `W1` minus `All4` pooled gap is `0.00`, `-0.40`, `+4.83`, `+0.54`, and `+4.02 pp`, while at $k = 5$ the equal-month-weighted gap flips to `-1.61 pp`. Limiting training to rolling windows of 10, 18, or 24 months also flips the sign (`-0.30`, `-8.32`, `-1.53 pp`). Benchmarking all **2,059,200** state-matched 15-county subsets on the 52-month 29-county calendar shows `46.33%` of alternative subsets yield higher all-29 coverage under `W1` (`60.17%` under `All4`): the food-insecurity screen is a normative priority choice for vulnerable counties rather than a strong predictor of total regional outages.

![FY2025 short-history reversal and headline 5-year capacity sweep](figures/decision_comparison.png)
- **Tie-breaking and dependency sensitivity in ML and Hedge:** On the 59 complete expanding months (excluding February 2021 without zero-imputation), neither `log1p` (`43.47%`) nor `raw` (`43.35%`) decision trees with historical-mean tie-breaking beat ranking by that **prior mean alone (`45.64%`)**, and tie-averaged tree scores stay below `30%` (`25.12%` log, `29.73%` raw). Moreover, changing only `scikit-learn` from `1.7.2` to `1.8.0` shifts the log-tree score from `29.96%` to `43.47%` via a single county swap in April 2024. In online Hedge, multiple experts tie for the highest weight in **43 of 59** scored months (3 with competing county lists), spanning **41.31%–45.06%** across all 720 fixed priority orders (`44.97%` under the declared order; `43.80%` equal-averaged across tied leaders).

Coverage measures strictly **recorded electric customer-hours** (or customer-hours per 1,000 modeled 2022 accounts). EAGLE-I combines residential and commercial accounts; this study has no observations of households receiving assistance, outages among SNAP recipients specifically, or food losses avoided by an intervention.

## Write-up

- [Methods](docs/methods.md): study clock, missingness rules, exact Gurobi MILP formulations (with exact integer quarter-hour tie preservation), eligibility separation, calendar controls, and ML/Hedge tie protocols.
- [Results](docs/findings.md): timing exposure, storm-week slot audit, FY2025 short vs. long splits, five-year capacity and sensitivity diagnostics, 2×2 eligibility crossover, common-date and 4×4 cross-week controls, state-matched screen benchmark, normalization cross-evaluation, and ML/Hedge sensitivity.
- [Data](docs/data_dictionary.md): public sources, verified Figshare v4 MD5 and CHR SHA-256 digests, column schemas, and full table inventory.

## Files and Reproducibility

`src/snap_outage/` contains the data preparation, timing analysis, Gurobi MILP optimization, validation, ML/online learning, plotting, and CLI modules. `data/` holds the verified reference tables, storm-week slot audit, and processed panels (including `common_date_windows_2019_2025.csv`). `results/` holds all generated CSV tables and strict RFC 8259 `summary.json` (with Git commit, `source_sha256`, environment versions, seeds, and input CSV SHA-256 hashes). `figures/` holds four graphics (`county_timing.png`, `decision_comparison.png`, `month_sensitivity.png`, `ml_and_cross_week.png`). `notebooks/SNAP_Outage_Study.ipynb` executes end-to-end on Python 3.10+. `tests/` verifies data integrity, exhaustive MILP optimality across all 75 annual folds plus near-tie solver fixtures, anti-leakage guarantees, eligibility separation, Hedge and tree tie audits, strict JSON, and out-of-checkout CLI runs.

Requirements: Python 3.10+, a working Gurobi (`gurobipy`) installation, and the cloned repository with its committed `data/` CSVs (no multi-GB raw downloads are needed). Annual OR results reproduce across Python 3.10–3.14; to reproduce the committed ML numbers exactly (including `scikit-learn==1.8.0`), install from `requirements-reference.txt`:

```bash
python -m pip install -r requirements-reference.txt
python -m pip install --no-deps -e .
python -m pytest -q
python -m snap_outage.cli run-all
```

For general compatibility installs, use `python -m pip install -e ".[dev]"`. When running an installed wheel outside the checkout, pass `--data-dir /path/to/repo/data --output-dir /path/to/output`. On Unix/macOS with Make installed, `make run` and `make test` invoke the same commands (`make rebuild-reference` and `make rebuild-6yr` rebuild panels from public sources via `curl`).
