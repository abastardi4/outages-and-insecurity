# Primary Data Sources, Provenance, and Exact Fields

All quantitative outputs in this repository come strictly from official public government and research releases. No outage counts, food-bank inventories, household spoilage volumes, or intervention dollar savings are fabricated or imputed.

## 1. EAGLE-I Historical Electricity Outages (v4, Oak Ridge National Laboratory)

- **DOI / Landing page:** [Brelsford et al., EAGLE-I v4 (Figshare)](https://doi.org/10.6084/m9.figshare.24237376.v4)
- **Data descriptor paper:** [Brelsford et al., *Scientific Data* (2024)](https://doi.org/10.1038/s41597-024-03095-5)
- **File manifest API:** [https://api.figshare.com/v2/articles/24237376/versions/4](https://api.figshare.com/v2/articles/24237376/versions/4)
- **Granularity:** County-level 15-minute snapshots (`fips_code`, `run_start_time` in UTC, `customers_out` in 2019–2022 & 2024–2025, `sum` in 2023).
- **Published MD5 checksums verified during streaming extraction:**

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

- **Known limitations (Brelsford et al., 2024):**
  - Electric customer counts include commercial, industrial, and residential accounts.
  - Missing timestamps can represent either zero outages or data collection gaps; unreported intervals are never imputed as zero.
  - Utility coverage in New Hampshire jumped to 87–99% starting in 2019 (after 17–88% in 2018), while Rhode Island (98–99%) and Vermont (97–100%) maintained near-complete coverage across 2019–2025; hence the longitudinal expansion begins in October 2019.

## 2. County Food Insecurity (County Health Rankings & Roadmaps / Feeding America)

- **Data page:** [County Health Rankings & Roadmaps Data Documentation](https://www.countyhealthrankings.org/health-data/methodology-and-sources/data-documentation)
- **March 2026 supplemental analytic CSV:** [`analytic_supplement_20260325[1].csv`](https://www.countyhealthrankings.org/sites/default/files/media/document/analytic_supplement_20260325%5B1%5D.csv)
- **Codebook:** [`Analytic_Dataset_Codebook_Supplemental_Release_20260325[1].pdf`](https://www.countyhealthrankings.org/sites/default/files/media/document/Analytic_Dataset_Codebook_Supplemental_Release_20260325%5B1%5D.pdf)
- **Measure definition:** [Food Insecurity (`v139_rawvalue`)](https://www.countyhealthrankings.org/health-data/community-conditions/health-infrastructure/health-promotion-and-harm-reduction/food-insecurity)
- **Fields used:** `fipscode` (5-digit text), `state`, `county`, `v139_rawvalue` multiplied by 100 and rounded to 0.1 percentage points (2023 modeled all-age food insecurity rate from Feeding America's Map the Meal Gap). State rows `33000`, `44000`, and `50000` supply the state benchmarks (`NH: 10.7%`, `RI: 12.3%`, `VT: 12.2%`).
- **Limitation:** These are published modeled estimates released retrospectively in March 2026 and do not identify individual SNAP participants; therefore all main optimization benchmarks are also repeated on all 29 counties without the food-insecurity screen.

## 3. SNAP Monthly Issuance Schedules & Benefit Redemption Research

- **USDA Regular SNAP Issuance Schedule:** [Monthly Issuance Schedule — All States (PDF)](https://www.fna.usda.gov/sites/default/files/resource-files/Monthly-Issuance-Schedule-All-States.pdf)
  - New Hampshire (`33`): **5th** of every month ([NH DHHS Form 800a Program Guide, p. 5](https://www.dhhs.nh.gov/sites/g/files/ehbemt476/files/documents2/bfa-form-800a-bfa-programs-and-services-guide.pdf#page=5) documents 6:00 a.m. issuance).
  - Rhode Island (`44`): **1st** of every month.
  - Vermont (`50`): **1st** of every month.
  - Single-day statewide issuance avoids estimating how SNAP caseloads are distributed across staggered calendar issuance windows.
- **USDA FY 2022 Benefit Redemption Patterns:** [Appendices A–E, Table B.16, PDF pp. 149–150](https://fns-prod.azureedge.us/sites/default/files/resource-files/snap-benefit-redemption-fy22-appendices-atoe.pdf#page=149)
  - Average share of monthly SNAP benefits redeemed within 7 days of issuance: **NH 46.4%**, **RI 44.8%**, **VT 58.4%**, **U.S. 56.3%**. These statistics motivate the 7-day first-week window; they are not multiplied into any outage metric.
- **Economics literature:** Goldin, J., Homonoff, T., & Meckel, K. (2022), *Issuance and Incidence: SNAP Benefit Cycles and Grocery Prices* ([NBER Working Paper 28221](https://www.nber.org/papers/w28221)); Hastings, J., & Washington, E. (2010), *The First of the Month Effect: Consumer Behavior and Store Responses*, *AEJ: Economic Policy*.
- **Weather event context:** [New Hampshire Public Radio (April 2, 2024)](https://www.nhpr.org/nh-news/2024-04-02/storm-watch-heavy-snow-expected-for-much-of-nh-with-gusty-winds-possible-outages) documents the April 2024 Nor'easter coinciding with NH's SNAP issuance window. No outage is attributed to a storm based solely on news reports; all sensitivity tests drop every monthly cycle symmetrically.
