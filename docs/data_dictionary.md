# Data and Artifacts

All calculations use strictly public government and research releases. Raw multi-GB EAGLE-I annual CSVs are never committed to Git; `src/snap_outage/prepare.py` streams them directly from Figshare v4 (via `curl`), verifies every published MD5 checksum on the fly, and builds the compact county-week panels deterministically. Running the analysis on the committed `data/` panels requires no external downloads.

---

## 1. Primary Sources and Provenance

### EAGLE-I v4 Historical Outages (Oak Ridge National Laboratory)
- **Dataset DOI:** [Brelsford et al., EAGLE-I v4 (Figshare)](https://doi.org/10.6084/m9.figshare.24237376.v4)
- **Data descriptor:** [Brelsford et al., *Scientific Data* (2024)](https://doi.org/10.1038/s41597-024-03095-5) ([OSTI PDF](https://www.osti.gov/servlets/purl/2324037))
- **Fields used:** `fips_code` (5-digit text), `run_start_time` (UTC), and `sum` (2023) or `customers_out` (2019–2022, 2024–2025).
- **Verified Figshare v4 MD5 checksums:**

| File | Figshare ID | Size | Published MD5 |
|---|---:|---:|---|
| `eaglei_outages_2019.csv` | `42547885` | 1,102.8 MB | `0ff77af0106486eb7bdc6c5051bd916a` |
| `eaglei_outages_2020.csv` | `42547894` | 1,170.7 MB | `3b1e76e7ff0445da2b9a2fe4819c0e88` |
| `eaglei_outages_2021.csv` | `42547891` | 1,141.1 MB | `b5a5912be793ca22dddcc73ca2c3379d` |
| `eaglei_outages_2022.csv` | `42547897` | 1,187.6 MB | `0cd04f23ac90ec4ec20ce3a63dcfa25a` |
| `eaglei_outages_2023.csv` | `44574907` | 1,199.8 MB | `4ef3f9290884b4151a43333d28f67369` |
| `eaglei_outages_2024.csv` | `53581661` | 1,444.8 MB | `13183facf56c196c061a238303c87973` |
| `eaglei_outages_2025.csv` | `62164877` | 1,402.3 MB | `cd2feb1282a42fb048cb6885398bc1cc` |
| `MCC.csv` (Modeled Customer Counts, as of 2022) | `42547708` | 40 KB | `7e30d47d44cae46b3342cdabf7c84b7f` |
| `coverage_history.csv` (2018–2022) | `42547714` | 12 KB | `33ef0c8549a95bcc1ef52b61c2463271` |
| `DQI.csv` (2018–2022) | `42547705` | 4 KB | `fca42544e0c3ee4a191985d1c6c19bc4` |

ORNL's `coverage_history.csv` reports state-level minimum and maximum utility coverage values in NH, RI, and VT ranging from **87% to 100%** during **2019–2022** (after NH rose from 17%–88% in 2018). This supplement stops in 2022 and does not establish coverage for 2023–2025. `MCC.csv` provides static 2022 modeled electric customer counts.

### County Food Insecurity (County Health Rankings & Roadmaps)
- **Source:** [March 2026 Supplemental Analytic CSV](https://www.countyhealthrankings.org/sites/default/files/media/document/analytic_supplement_20260325%5B1%5D.csv) and [Codebook](https://www.countyhealthrankings.org/sites/default/files/media/document/Analytic_Dataset_Codebook_Supplemental_Release_20260325%5B1%5D.pdf).
- **Verified SHA-256:** Recorded in [data/reference/reference_provenance.json](../data/reference/reference_provenance.json) by `python -m snap_outage.cli rebuild-reference`.
- **Fields used:** `fipscode`, `state`, `county`, and `v139_rawvalue` $\times 100$ rounded to 0.1 percentage points (Feeding America's modeled 2023 all-age food-insecurity rate). State rows `33000`, `44000`, and `50000` supply the state benchmarks (`NH: 10.7%`, `RI: 12.3%`, `VT: 12.2%`). Two counties (`Merrimack, NH` and `Washington, VT`) equal their state benchmark and are placed in the at-or-below group.

### SNAP Issuance Schedule and Context
- **Regular issuance dates:** [USDA Monthly Issuance Schedule — All States](https://www.fna.usda.gov/sites/default/files/resource-files/Monthly-Issuance-Schedule-All-States.pdf) (NH: 5th; RI: 1st; VT: 1st) and [NH DHHS Form 800a, p. 5](https://www.dhhs.nh.gov/sites/g/files/ehbemt476/files/documents2/bfa-form-800a-bfa-programs-and-services-guide.pdf#page=5) (6:00 a.m. deposit time).
- **Pandemic emergency allotment end:** [Rhode Island DHS Notice](https://dhs.ri.gov/press-releases/ri-dhs-announces-federal-government-will-end-covid-19-snap-emergency-allotments?language=en) (return to regular-only issuance in March 2023).
- **Motivating context only (never used in calculations):** [USDA FY 2022 Redemption Study, Table B.16](https://fns-prod.azureedge.us/sites/default/files/resource-files/snap-benefit-redemption-fy22-appendices-atoe.pdf#page=149) (7-day redemption: NH 46.4%, RI 44.8%, VT 58.4%, U.S. 56.3%); [Rhode Island Energy 2025 Electric Service Quality Report, p. 16](https://ripuc.ri.gov/sites/g/files/xkgbur841/files/2026-05/3628-NECO%202025%20Electric%20SQ%20Results%20-%20PUC%205-1-2026.pdf#page=16) (contextual documentation of the July 3–6, 2025 storm).

---

## 2. Processed County-Week Column Definitions

Every file in `data/processed/` shares the exact 23-column schema keyed on `(fips, cycle, week)`:

| Column | Meaning |
|---|---|
| `fips`, `state`, `county` | Five-digit FIPS text code, state abbreviation, and county name |
| `food_pct`, `state_food_pct` | Published 2023 county and state modeled food-insecurity rates (percentage points) |
| `issue_day`, `cycle` | Regular monthly issuance day (`1` or `5`) and cycle month (`YYYY-MM`) |
| `week`, `start_utc` | SNAP-relative week (`1`–`4`) and exact UTC window start (168h spacing) |
| `blank_rows` | Rows present in raw EAGLE-I for that week with a blank outage count |
| `week_n`, `first72_n`, `day1_n`, `days2_7_n` | Count of numeric 15-minute snapshots in the full week, first 72h, day 1, and days 2–7 |
| `week_ch`, `first72_ch`, `day1_ch`, `days2_7_ch` | Sum of numeric customer counts $\times 0.25$ hours; `NaN` when `_n == 0` (recorded zeros stay `0.0`) |
| `day1_peak`, `week_peak`, `day1_last_hour_ch` | Peak snapshot counts and final hour of day 1 customer-hours |
| `matched4`, `matched72` | True when all four weeks (or all four 72-hour windows) in that county-cycle have $\ge 1$ numeric reading |

---

## 3. Table Inventory

### Reference & Processed Data (`data/`)

| File | Rows | Meaning |
|---|---:|---|
| [data/reference/county_food_insecurity.csv](../data/reference/county_food_insecurity.csv) | 29 | 29 NH/RI/VT counties with CHR 2023 food insecurity, state benchmark, issuance day, and static 2022 ORNL `MCC.csv` accounts |
| [data/reference/eagle_i_coverage_nh_ri_vt.csv](../data/reference/eagle_i_coverage_nh_ri_vt.csv) | 15 | ORNL state utility coverage history (2018–2022 only) for NH, RI, and VT |
| [data/reference/eagle_i_dqi_fema1.csv](../data/reference/eagle_i_dqi_fema1.csv) | 5 | ORNL Data Quality Index (2018–2022) for FEMA Region 1 |
| [data/reference/storm_week_slot_audit.csv](../data/reference/storm_week_slot_audit.csv) | 13 | Quarter-hour slot completeness, absent/blank runs, bracketing counts, and repeated peak runs for the largest W1 storm weeks (incl. Providence Jul 2025) |
| [data/reference/reference_provenance.json](../data/reference/reference_provenance.json) | — | MD5 digests for ORNL supplements and SHA-256 digest for the CHR March 2026 CSV |
| [data/processed/county_weeks_2023_2025.csv](../data/processed/county_weeks_2023_2025.csv) | 2,784 | Two-year regular-SNAP panel (Oct 2023 – Sep 2025, 6 a.m. ET; 418,373 full / 416,959 matched snapshots; 685 matched cycles) |
| [data/processed/county_weeks_2023_2025_midnight.csv](../data/processed/county_weeks_2023_2025_midnight.csv) | 2,784 | Midnight-anchor (`anchor = 0`) two-year sensitivity panel |
| [data/processed/county_weeks_2019_2025.csv](../data/processed/county_weeks_2019_2025.csv) | 8,352 | Six-year panel (Oct 2019 – Sep 2025, 6 a.m. ET; 1,173,130 full / 1,167,769 matched snapshots; 2,045 matched cycles) |
| [data/processed/county_weeks_2019_2025_midnight.csv](../data/processed/county_weeks_2019_2025_midnight.csv) | 8,352 | Midnight-anchor (`anchor = 0`) six-year sensitivity panel |

### Saved Analysis Tables (`results/`)

| File(s) | Meaning |
|---|---|
| `state_timing_2yr.csv`, `state_timing_6yr.csv` | State-level pooled first-week shares, April 2024 omission, LOO minima, and win rates |
| `county_results_2yr.csv`, `county_results_6yr.csv` | County-level first-week share, LOO floor, win count, Gini concentration, cumulative and per-cycle per-1k 2022 MCC burden |
| `window_72h_2yr.csv`, `anchor_sensitivity_6yr.csv` | 72-hour vs. 7-day sensitivity and 6 a.m. vs. midnight anchor comparison (with explicit cycle-set intersection check) |
| `peak_above_mcc_audit.csv` | 9 county-weeks where recorded `week_peak` exceeds static 2022 `MCC.csv` modeled accounts |
| `fy2025_shortlists.csv`, `fy2025_test_months.csv`, `fy2025_omit_each_month.csv`, `fy2025_capacity_test.csv`, `fy2025_unscreened_29.csv` | FY2025 (10-month training) shortlists (including programmatic ex-post Oracle), monthly test totals, single-month omission, capacity sweep ($k=1..5$), and unscreened 29-county check |
| `rolling_5yr_summary_{abs,per1k,unscreened29}.csv`, `rolling_5yr_yearly_{abs,per1k,unscreened29}.csv`, `rolling_5yr_monthly_abs.csv` | Five-year expanding backtest summaries (with exact `n_scheduled`, `n_scored`, `n_excluded`, co-wins, outright wins, split credit), annual coverage, and monthly raw totals |
| `rolling_5yr_annual_picks_{abs,per1k,unscreened29}.csv`, `rolling_5yr_fold_audit_{abs,unscreened29}.csv`, `rolling_5yr_decision_ledger.csv` | Exact annual county shortlists, fold-level exclusion logs, distinct shortlist counts, and full policy-by-month decision ledger |
| `paired_delete_{test,train,both}.csv` | Paired `First week only` minus `All four weeks` deletion sensitivity (59 eval runs, 48 training runs, 72 joint runs) |
| `cross_week_controls_w1.csv`, `cross_week_matrix_4x4.csv` | Negative controls predicting future Week 1 (59m) and full 4×4 cross-week prediction matrix (51 common complete-4-week test months) |
| `normalization_cross_eval.csv`, `normalization_cross_eval_annual.csv` | Cross-evaluation scoring raw-trained and per-1k-trained shortlists on both raw hours and summed county rates |
| `common_calendar_screening.csv` | Screened 15-county vs. unscreened 29-county rules compared on the identical 52-month 29-county calendar |
| `fy2025_monthly_ml.csv`, `fy2025_monthly_ml_summary.csv` | FY2025 (10-month training) monthly updating check with split-tie audit and analytical tie-averaged tree score |
| `expanding_ml_online_{summary,monthly,ledger}.csv`, `expanding_ml_county_scores.csv`, `ml_tie_sensitivity.csv`, `hedge_online_weights.csv` | 59-scored / 60-scheduled expanding monthly ML (both `log1p` and `raw` targets), full county-by-month raw scores, 4-way tie-breaking audit, and Hedge pre-decision weights |
| `summary.json` | Strict RFC 8259 JSON summary (`allow_nan=False`, `null` for inapplicable fields) with Git commit, package versions, seeds, and input CSV SHA-256 provenance |
