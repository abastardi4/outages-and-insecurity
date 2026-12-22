# Data and Artifacts

All calculations use strictly public government and research releases. Raw multi-GB EAGLE-I annual CSVs are never committed to Git; `src/snap_outage/prepare.py` streams them directly from Figshare v4, verifies every published MD5 checksum on the fly, and rebuilds the compact county-week panels deterministically.

---

## 1. Primary Sources and Provenance

### EAGLE-I v4 Historical Outages (Oak Ridge National Laboratory)
- **Dataset DOI:** [Brelsford et al., EAGLE-I v4 (Figshare)](https://doi.org/10.6084/m9.figshare.24237376.v4)
- **Data descriptor:** [Brelsford et al., *Scientific Data* (2024)](https://doi.org/10.1038/s41597-024-03095-5)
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
| `MCC.csv` (Modeled Customer Counts) | `42547708` | 40 KB | `7e30d47d44cae46b3342cdabf7c84b7f` |
| `coverage_history.csv` | `42547714` | 12 KB | `33ef0c8549a95bcc1ef52b61c2463271` |
| `DQI.csv` | `42547705` | 4 KB | `fca42544e0c3ee4a191985d1c6c19bc4` |

ORNL's `coverage_history.csv` documents utility coverage in NH jumping from 17%–88% in 2018 to **87%–99%** in 2019–2022, while RI remained **98%–99%** and VT remained **97%–100%**. The six-year panel therefore starts in October 2019.

### County Food Insecurity (County Health Rankings & Roadmaps)
- **Source:** [March 2026 Supplemental Analytic CSV](https://www.countyhealthrankings.org/sites/default/files/media/document/analytic_supplement_20260325%5B1%5D.csv) and [Codebook](https://www.countyhealthrankings.org/sites/default/files/media/document/Analytic_Dataset_Codebook_Supplemental_Release_20260325%5B1%5D.pdf).
- **Fields used:** `fipscode`, `state`, `county`, and `v139_rawvalue` $\times 100$ rounded to 0.1 percentage points (Feeding America's 2023 modeled all-age food-insecurity rate). State rows `33000`, `44000`, and `50000` supply the state benchmarks (`NH: 10.7%`, `RI: 12.3%`, `VT: 12.2%`).

### SNAP Issuance Schedule and Redemption Context
- **Issuance schedule:** [USDA Monthly Issuance Schedule — All States](https://www.fna.usda.gov/sites/default/files/resource-files/Monthly-Issuance-Schedule-All-States.pdf) (NH: 5th; RI: 1st; VT: 1st) and [NH DHHS Form 800a, p. 5](https://www.dhhs.nh.gov/sites/g/files/ehbemt476/files/documents2/bfa-form-800a-bfa-programs-and-services-guide.pdf#page=5) (6:00 a.m. deposit time).
- **Motivating redemption rates (not used in calculations):** [USDA FY 2022 Redemption Study, Table B.16, pp. 149–150](https://fns-prod.azureedge.us/sites/default/files/resource-files/snap-benefit-redemption-fy22-appendices-atoe.pdf#page=149) (7-day redemption: NH 46.4%, RI 44.8%, VT 58.4%, U.S. 56.3%); Goldin, Homonoff, & Meckel ([NBER WP 28221](https://www.nber.org/papers/w28221)).

---

## 2. Processed County-Week Column Definitions

Every file in `data/processed/` shares the exact 23-column schema keyed on `(fips, cycle, week)`:

| Column | Meaning |
|---|---|
| `fips`, `state`, `county` | Five-digit FIPS text code, state abbreviation, and county name |
| `food_pct`, `state_food_pct` | Published 2023 county and state food-insecurity rates (percentage points) |
| `issue_day`, `cycle` | Regular monthly issuance day (`1` or `5`) and cycle month (`YYYY-MM`) |
| `week`, `start_utc` | SNAP-relative week (`1`–`4`) and exact UTC window start |
| `blank_rows` | Rows present in raw EAGLE-I for that week with a blank outage count |
| `week_n`, `first72_n`, `day1_n`, `days2_7_n` | Count of numeric 15-minute snapshots in the full week, first 72h, day 1, and days 2–7 |
| `week_ch`, `first72_ch`, `day1_ch`, `days2_7_ch` | Sum of numeric customer counts $\times 0.25$ hours; `NaN` when `_n == 0` |
| `day1_peak`, `week_peak`, `day1_last_hour_ch` | Peak snapshot counts and final hour of day 1 customer-hours |
| `matched4`, `matched72` | True when all four weeks (or all four 72-hour windows) in that county-cycle have $\ge 1$ numeric reading |

---

## 3. Table Inventory

### Reference & Processed Data (`data/`)

| File | Rows | Meaning |
|---|---:|---|
| [data/reference/county_food_insecurity.csv](../data/reference/county_food_insecurity.csv) | 29 | 29 NH/RI/VT counties with CHR 2023 food insecurity, state benchmark, issuance day, and ORNL `MCC.csv` modeled customers |
| [data/reference/eagle_i_coverage_nh_ri_vt.csv](../data/reference/eagle_i_coverage_nh_ri_vt.csv) | 15 | ORNL utility coverage history (2018–2022) for NH, RI, and VT |
| [data/reference/eagle_i_dqi_fema1.csv](../data/reference/eagle_i_dqi_fema1.csv) | 5 | ORNL Data Quality Index (2018–2022) for FEMA Region 1 |
| [data/processed/county_weeks_2023_2025.csv](../data/processed/county_weeks_2023_2025.csv) | 2,784 | Exact 2-year baseline panel (Oct 2023 – Sep 2025, 6 a.m. Eastern; 418,373 snapshots, 685 matched cycles) |
| [data/processed/county_weeks_2023_2025_midnight.csv](../data/processed/county_weeks_2023_2025_midnight.csv) | 2,784 | Midnight-anchor (`anchor = 0`) 2-year sensitivity panel |
| [data/processed/county_weeks_2019_2025.csv](../data/processed/county_weeks_2019_2025.csv) | 8,352 | Expanded 6-year panel (Oct 2019 – Sep 2025, 6 a.m. Eastern; 1,173,130 snapshots, 2,045 matched cycles) |
| [data/processed/county_weeks_2019_2025_midnight.csv](../data/processed/county_weeks_2019_2025_midnight.csv) | 8,352 | Midnight-anchor (`anchor = 0`) 6-year sensitivity panel |

### Saved Analysis Tables (`results/`)

| File | Meaning |
|---|---|
| `state_timing_2yr.csv`, `state_timing_6yr.csv` | State-level pooled first-week shares, April 2024 omission, LOO minima, and win rates |
| `county_results_2yr.csv`, `county_results_6yr.csv` | County-level first-week share, LOO floor, omitted cycle, win count, Gini concentration, and per-1k MCC burden |
| `window_72h_2yr.csv` | Matched 72-hour vs. 7-day sensitivity across counties |
| `anchor_sensitivity_6yr.csv` | 6 a.m. vs. midnight cycle anchor comparison across 72 cycles |
| `baseline_shortlists.csv`, `baseline_test_months.csv` | FY2025 fixed three-county lists and month-by-month test customer-hours |
| `baseline_omit_each_month.csv`, `baseline_capacity_test.csv` | Single-test-month omission reversal table and capacity sweep ($k = 1..5$) |
| `baseline_unscreened_29.csv` | FY2025 comparison across all 29 counties without the food-insecurity screen |
| `rolling_5yr_yearly_abs.csv`, `rolling_5yr_summary_abs.csv` | Five-year rolling backtest (FY2021–FY2025) on absolute customer-hours |
| `rolling_5yr_summary_per1k.csv` | Five-year rolling backtest normalized per 1,000 modeled electric customers (`MCC.csv`) |
| `rolling_5yr_summary_unscreened29.csv` | Five-year rolling backtest across all 29 unscreened counties |
| `baseline_monthly_ml.csv`, `baseline_monthly_ml_summary.csv` | FY2025 monthly updating comparison (`Last three first weeks` vs. `DecisionTreeRegressor`) |
| `expanding_60m_ml_online_summary.csv`, `hedge_online_weights.csv` | 60-month causal ML and Hedge online-learning benchmark and weight trajectory |
| `summary.json` | Machine-readable provenance receipt (solver version, license mode, headline counts, and top results) |
