# Results

The CLI command `python -m snap_outage.cli run-all` generated the underlying CSVs and figures with Gurobi 14.0.0 and scikit-learn 1.8.0 in the reference environment. The annual coverage results agreed across the tested configurations. All figures describe recorded electric customer-hours or customer-hours per 1,000 modeled 2022 accounts. The study cannot measure household food spoilage, SNAP recipient impacts or monetary savings.

---

## 1. Timing Exposure and Data Quality Audits

### Two-Year Regular-Only Window (October 2023 – September 2025)

The 24-cycle post-emergency-allotment panel contains **2,784 county-weeks**, **418,373 full-panel numeric 15-minute snapshots** (**416,959** within the **685 matched 4-week county-cycles**), **6,267 explicit blank rows**, and **6 single-reading matched county-weeks**.

- **Single storms dominate state shares:** Over 2023–2025, New Hampshire's pooled first-week share is **39.9%**, dropping to **20.1%** without April 2024 (a major Nor'easter coinciding with NH's April 5 issuance). Vermont drops from **23.2%** to **11.6%** without April 2024; Rhode Island is **26.2%** overall, **26.3%** without April 2024, and falls to **12.8%** without July 2025.
- **Severity versus recurrence:** Among the 15 counties strictly above their state's 2023 food-insecurity rate, 7 exceed the 25% equal-elapsed-time reference overall, while **2 of 15** stay strictly above 25% after every single-cycle omission: **Carroll, NH** (**69.0%**, LOO minimum **35.4%**, Week 1 largest in 4/24 cycles) and **Belknap, NH** (**51.8%**, LOO minimum **28.2%**, Week 1 largest in 8/24 cycles).
- **72-hour check:** Across 607 matched 72-hour county-cycles, Strafford (84.3%, LOO min 45.2%), Carroll (80.8%, LOO min 41.4%), and Belknap (68.5%, LOO min 36.4%) stay above 25% under every single-cycle omission ([window_72h_2yr.csv](../results/window_72h_2yr.csv)).

### Six-Year Longitudinal Window (October 2019 – September 2025)

Across 72 monthly cycles (**8,352 county-weeks**, **1,173,130 full-panel numeric snapshots**, **1,167,769** in **2,045 matched county-cycles**, **18,912 explicit blank rows**, and **18 single-reading matched county-weeks**):

| State | 2-Yr Share (%) | 2-Yr Excl. Apr 2024 (%) | 6-Yr Share (%) | 6-Yr LOO Min (%) | 6-Yr LOO Omitted Cycle | 6-Yr W1 Largest Rate (%) |
|---|---:|---:|---:|---:|---|---:|
| New Hampshire | 39.9 | 20.1 | 25.4 | 19.1 | 2024-04 | 23.5 |
| Rhode Island | 26.2 | 26.3 | 39.3 | 22.2 | 2020-08 | 27.2 |
| Vermont | 23.2 | 11.6 | 23.1 | 17.2 | 2019-11 | 24.3 |

![County timing concentration across 2-year and 6-year windows](../figures/county_timing.png)

1. **Four of 15 screened counties stay strictly above 25% under every single-cycle omission over six years:** **Providence, RI** (55.7%, LOO min 33.4%), **Carroll, NH** (44.9%, LOO min 29.5%), **Bennington, VT** (37.6%, LOO min 32.1%), and **Belknap, NH** (34.5%, LOO min 25.9%) ([county_results_6yr.csv](../results/county_results_6yr.csv)).
2. **Descriptive association with 2023 food insecurity:** Across all 29 counties over six years, the rank correlation between published 2023 food insecurity and pooled first-week share was **$\rho = +0.031$** (exploratory nominal $p = 0.875$; Mann–Whitney comparing 15 above-state vs. 14 at-or-below-state counties, medians **25.9%** vs. **23.3%**, nominal $p = 0.266$; pooled Week-1 largest frequency **24.5%** vs. **25% of elapsed time**). This descriptive association was weak; the sample is small and neighboring counties share storms, so the analysis cannot rule out modest associations or identify individual SNAP recipient risk. Per-1,000-modeled-2022-account first-week burden shows a modest positive rank correlation both cumulatively (**$\rho = +0.306$**, nominal $p = 0.107$) and per matched cycle (**$\rho = +0.313$**, nominal $p = 0.098$; matched counts range from 59 to 72).
3. **Midnight vs. 6 a.m. anchor check:** Both six-year clocks match the **exact same 2,045 county-cycles** (`identical_cycle_set = True`). Shifting to midnight changes county first-week shares by at most **3.55 pp** (median **0.75 pp**) and preserves the same four screened counties above 25% under LOO ([anchor_sensitivity_6yr.csv](../results/anchor_sensitivity_6yr.csv)).

### Storm-Week Slot Audit and Static 2022 MCC Bounds

Auditing the raw 15-minute records for the **top 12 Week-1 county-weeks plus the focal Providence July 2025 week** ([storm_week_slot_audit.csv](../data/reference/storm_week_slot_audit.csv), exported in full in `results/summary.json`):

1. **Providence, RI July 2025 Week 1 (`186,989.5` customer-hours):** Out of 672 possible quarter-hour slots, **488** are numeric, **39** are explicit blanks, and **145 total slots are absent**:
   - July 3, 9:15 p.m. through July 4, 8:00 a.m. Eastern: **44 consecutive absent slots (11.0 h)** between counts of `2,369` and `21,067`.
   - July 4, 8:15 a.m. through 11:45 a.m. Eastern: **15 identical consecutive peak readings of `21,067`**, contributing **79,001.25 customer-hours (42.25%** of the week's total).
   - July 4, noon through 9:30 p.m. Eastern: **39 consecutive explicit blank slots (9.75 h)**, resuming at `7,302` at 9:45 p.m.
   - None of the other 12 largest Week-1 storm weeks exhibit repeated peak runs (`longest_repeated_peak_slots = 1`, peak share `0.6%–4.1%`) or multi-hour blank runs. Rhode Island Energy's service quality report documents a July 3–6 storm contextually, and flat readings do not prove a stale scraper, but this reporting gap warrants disclosure whenever interpreting the short FY2025 split.
2. **Static 2022 MCC denominator:** In **9 county-weeks** across 2019–2025, `week_peak` exceeds static 2022 `MCC.csv` accounts (e.g., Grand Isle, VT: `3,099` vs. `2,040` [1.52×]; Windham, VT: `16,122` vs. `15,121` in August 2020) ([peak_above_mcc_audit.csv](../results/peak_above_mcc_audit.csv)). Normalized figures are strictly **customer-hours per 1,000 modeled 2022 accounts**.

---

## 2. Headline Five-Year Stability, Decisions, and Constraints

### Annual Selections and Five-Year Overlap (`k = 3`, 59 Scored Months)

Across 60 scheduled months in FY2021–FY2025, the 15-county screened rolling test scores **59 months** (omitting `2021-02`, where Caledonia, VT lacks Week 1; denominator `5,434,446.75` ch). In this annual design, `First week only` ranks counties by historical Week 1 totals over historical months qualifying on **all four weeks** (it does not use months missing Weeks 2–4). `First week only` (**45.08%**) and `Hybrid 50/50` (**45.08%**) chose **identical counties in all 5 of 5 raw folds** (the hybrid adds no independent replication and is counted separately only in method inventories), while `First week only` and `All four weeks` (**40.25%**) chose **identical counties in 3 of 5 folds**, so the entire `+4.83 pp` pooled difference (`262,632.50` ch; `+1.99 pp` equal-month mean) comes from only two annual choices ([rolling_5yr_annual_picks_abs.csv](../results/rolling_5yr_annual_picks_abs.csv)):

| Fiscal Year | Train / Scored Months | Distinct Non-Oracle Lists | All Four Weeks | First Week Only | W1 Minus All4 (pp) |
|---|---:|---:|---|---|---:|
| FY2021 | 10 / 11 | 6 | Grafton, NH / Providence, RI / Windham, VT | Carroll, NH / Providence, RI / Windham, VT | **+14.08** |
| FY2022 | 19 / 12 | 4 | Carroll, NH / Providence, RI / Windham, VT | *Identical* | 0.00 |
| FY2023 | 28 / 12 | 5 | Carroll, NH / Providence, RI / Windham, VT | *Identical* | 0.00 |
| FY2024 | 38 / 12 | 3 | Carroll, NH / Providence, RI / Windham, VT | *Identical* | 0.00 |
| FY2025 (48-mo. train) | 48 / 12 | 4 | Carroll, NH / Providence, RI / Windham, VT | Belknap, NH / Carroll, NH / Providence, RI | **+12.15** |

December 2020 alone contributed **170,453 ch (64.9%** of the five-year difference), and the three largest evaluation months accounted for **50.4%** of the 59-month denominator. Holding these five annual lists fixed, `First week only` led in **16 months**, trailed in **7 months**, and tied in **36 months**.

### Paired Cycle Deletions: Evaluation vs. Training History

| Paired Cycle-Deletion Procedure (`First week only` minus `All four weeks`) | Trials (No-Ops) | Reversals | Range (pp) | Reversal Cycles |
|---|---:|---:|---:|---|
| Delete 1 scored evaluation cycle, lists held fixed | 59 (0) | **0** | `+1.94` to `+7.17` | None (min at `2020-12`) |
| Delete every pair of scored evaluation cycles, lists held fixed | 1,711 (0) | **0** | `+0.85` min | None (min at `2020-12` & `2025-03`) |
| Delete 1 training cycle from every fold containing it, reselect, eval fixed | 48 (0) | **2** | `-6.19` to `+19.18` | `2020-08` (`-6.19`), `2023-03` (`-2.38`) |
| Delete 1 scheduled calendar cycle from train & eval wherever present, reselect | 72 (3*) | **2** | `-6.19` to `+19.32` | `2020-08` (`-6.19`), `2023-03` (`-2.38`) |

*\*Three scheduled cycles (`2020-01`, `2020-09`, `2021-02`) enter neither eligible set and are explicitly flagged as no-op trials in [paired_delete_both.csv](../results/paired_delete_both.csv).* Note that each trial deletes an entire monthly cycle across counties (which can span multiple storms), and the 1,711 evaluation pairs share events rather than forming independent replications.

![Paired evaluation vs. training-cycle deletion sensitivity](../figures/month_sensitivity.png)

### Direct County-List Stability Under Historical Perturbations

Coverage sensitivity shows when rule rankings flip, whereas a direct stability check asks whether the **three selected counties themselves** change when one eligible historical cycle is deleted from a training fold and the rule is refit ([list_stability_summary.csv](../results/list_stability_summary.csv), [list_stability_details.csv](../results/list_stability_details.csv)). Across the five annual folds (`10 + 19 + 28 + 38 + 48 = 143` within-fold deletion opportunities spanning 48 distinct historical cycles under the original 15-county history requirement):

| Rule ($k = 3$, Original 15-County History) | Changed Annual Lists (of 143) | Share (%) | Distinct Cycles Changing Any Year (of 48) | Total County Replacements (Max / List) |
|---|---:|---:|---:|---:|
| First week only | 9 / 143 | 6.29 | 4 / 48 | 9 (1) |
| All four weeks | 9 / 143 | 6.29 | 5 / 48 | 9 (1) |
| Omit largest month ($\Gamma = 1$ MILP) | **18 / 143** | **12.59** | **9 / 48** | **20 (2)** |

Because individual historical months appear in multiple expanding annual folds, the 143 fold-cycle deletion opportunities are descriptive counts rather than independent observations; counting distinct cycles whose deletion alters at least one annual list yields **4/48**, **5/48**, and **9/48**, respectively, with `Omit largest month` triggering **20 total county replacements** (up to two counties in a single list). Under the stricter 29-reporter history requirement (keeping the same 15 candidate counties; `7 + 11 + 17 + 26 + 32 = 93` fold-cycle opportunities across 32 distinct cycles), list-change rates are **5/93** (5.38%, `2/32` cycles, 6 replacements) for `First week only`, **15/93** (16.13%, `10/32` cycles, 15 replacements) for `All four weeks`, and **8/93** (8.60%, `3/32` cycles, 10 replacements) for `Omit largest month`. Changing the history eligibility rule itself (`15` vs. `29` reporters) alters the selected county list in **3 of 5** years for `First week only`, **4 of 5** years for `All four weeks`, and **4 of 5** years for `Omit largest month` (5 total swaps). Protecting the *optimization objective* against losing one large month does not automatically make the *selected county list* more stable under historical data perturbations.

As a supplemental matched-opportunity check joining `list_stability_details.csv` one-to-one on `(eval_year, rule, omitted_cycle)` to retain only the **93 removable fold-cycles present under both requirements** ([matched_turnover.csv](../figures/presentation/matched_turnover.csv)):

| Rule ($k = 3$, Matched Removable Opportunities) | Original History (All 143) | Original History (Same 93) | Stricter History (Same 93) |
|---|---:|---:|---:|
| First week only | 9 | 6 | 5 |
| All four weeks | 9 | 6 | 15 |
| Omit largest month ($\Gamma = 1$ MILP) | 18 | 14 | 8 |

Under the original history requirement the robust rule changes most often even on the same 93 removable fold-cycles (`14` vs. `6`), whereas under the stricter requirement `All four weeks` changes most often (`15` vs. `8` and `5`); note that the shared 93 trials still reuse months across folds and rest on different underlying histories.

### Decision Constraints: Five-Year Capacity, Lookback, Clock, and Reporting Threshold

Repeating the capacity sweep on the **headline five-year rolling design** (59 scored months; [rolling_5yr_capacity_sweep.csv](../results/rolling_5yr_capacity_sweep.csv)) alongside the short FY2025 (10-month training) July-cycle omission check ([fy2025_shortlists.csv](../results/fy2025_shortlists.csv)):

| Counties Selected Annually ($k$) | First Week Only (%) | All Four Weeks (%) | Pooled Gap (pp) | Equal-Month Gap (pp) |
|---:|---:|---:|---:|---:|
| 1 | 14.15 | 14.15 | 0.00 | 0.00 |
| 2 | 21.74 | 22.14 | -0.40 | +0.11 |
| 3 | **45.08** | 40.25 | **+4.83** | +1.99 |
| 4 | 55.70 | 55.16 | +0.54 | +0.56 |
| 5 | 64.26 | 60.24 | +4.02 | **-1.61** |

![FY2025 10-month training reversal and headline 5-year capacity sweep](../figures/decision_comparison.png)

Additional five-year decision diagnostics ([rolling_5yr_sensitivity_diagnostics.csv](../results/rolling_5yr_sensitivity_diagnostics.csv)):
- **Short vs. long FY2025 history:** On the exact same 12 FY2025 evaluation cycles, training on 10 months (`2023-11`–`2024-08`) favors `All four weeks` (**61.4%**) over `Omit largest month` (**58.4%**) and `First week only` (**41.8%**, ex-post Oracle **69.6%**). Omitting the **July 2025 cycle across all 15 counties** reverses the winner to `First week only` (**57.7%** vs. **49.1%**; ex-post Oracle **60.6%**, exact `60.6480%`). With 48 expanding training months, `First week only`, `Hybrid 50/50`, and `Omit largest month` all select the FY2025 hindsight Oracle trio (**69.6%**).
- **Rolling lookback caps ($k = 3$, same 59 scored months):** Capping training to the most recent `10`, `18`, or `24` eligible cycles flips the pooled `W1` minus `All4` gap to **-0.30 pp**, **-8.32 pp**, and **-1.53 pp** (full set of caps `6..48` exported in `rolling_5yr_sensitivity_diagnostics.csv`). Expanding history stays the primary specification; these caps are shown strictly as sensitivity rather than tuned post-hoc.
- **Midnight clock on five-year rolling decisions:** Switching the decision analysis to the midnight panel yields **44.78%** (`W1`) vs. **40.04%** (`All4`), a **+4.74 pp** gap closely matching the 6:00 a.m. anchor.
- **Minimum numeric-slot sensitivity (`week_n >= 2`):** Requiring at least 2 numeric readings per county-week leaves all 59 evaluation dates unchanged (training counts `9/18/27/35/44`), keeps `W1` at **45.08%**, and drops `All4` to **25.91%**. This drop traces to a single county-week: Essex, VT had 1 numeric reading in Week 2 of December 2022, so removing December 2022 shifts FY2024 `All4` from Carroll to Cheshire in the 3rd slot. Because low snapshot counts can occur during quiet weather, higher slot thresholds are a sensitivity check rather than an automatic quality improvement.

---

## 3. History-vs.-Evaluation Eligibility Crossover (The +18.04 pp Robust Swing)

Holding **candidate selection and the scoring denominator strictly on the 15 screened counties**, crossing training-cycle completeness (`15` vs. `29` counties observed) against test-cycle completeness (`15` vs. `29` counties observed) isolates the effect of training eligibility from scoring fewer months ([eligibility_crossover.csv](../results/eligibility_crossover.csv), [eligibility_crossover_picks.csv](../results/eligibility_crossover_picks.csv)):

| Training Availability Required | Test Availability Required | Scored Months | First Week Only (%) | All Four Weeks (%) | Omit Largest Month, $\Gamma = 1$ (%) |
|---|---|---:|---:|---:|---:|
| 15 counties (`10/19/28/38/48` train) | 15 counties | 59 | 45.08 | 40.25 | **33.85** |
| 15 counties (`10/19/28/38/48` train) | 29 counties | 52 | 45.58 | 41.00 | 33.08 |
| 29 counties (`7/11/17/26/32` train) | 15 counties | 59 | **50.31** | 43.75 | **51.89** |
| 29 counties (`7/11/17/26/32` train) | 29 counties | 52 | 50.25 | 44.27 | **51.95** |

With county lists held fixed, scoring seven fewer months increases first-week coverage from **45.08% to 45.58%**. Requiring complete history across 29 counties and selecting again adds **4.67 points** on those same 52 months. On all 59 scored months, that history requirement raises coverage for the robust rule from **33.85% to 51.89%**—ranking **#1 among all 10 evaluated annual rules** on the stricter 29-reporter history (ahead of `First week only` at `50.31%`, `Hybrid 50/50` at `50.06%`, and `All four weeks` at `43.75%`, while `Log-dampened W1` drops from `43.47%` [#3] to `31.01%` [#10]; [eligibility_all_rules_59m.csv](../results/eligibility_all_rules_59m.csv)). Note that the `+18.04 pp` increase compares the robust rule **to itself** under two different sets of training dates rather than against `First week only`. As an exploratory sensitivity check directly comparing the two leading rules on that stricter 29-county history (same 15 candidates and 59 scored months), `Omit largest month` (`51.89%`) leads `First week only` (`50.31%`) by **`+1.58 pp`** (`85,945.75` recorded customer-hours), with both methods choosing identical counties in FY2022–FY2025 so FY2021 contributes the entire lead; holding both annual lists fixed and omitting December 2020 alone (`131,208.50` customer-hours of that lead) flips the difference to **`-0.95 pp`**, the sole reversal among all 59 single-month omissions ([strict_head_to_head.csv](../figures/presentation/strict_head_to_head.csv)). For the within-rule `+18.04 pp` crossover itself, FY2024 accounts for most of the shift: replacing Windham with Carroll while retaining Belknap and Providence increased the recorded hours in that year's selected counties from `563,834.50` to `1,295,216.75`.

Decomposing the `+18.04 pp` (`+980,386.75` ch) $\Gamma = 1$ crossover gain by evaluation cycle—holding the original-history and strict-history annual county lists fixed—shows that **two evaluation months account for the entire increase** ([eligibility_event_sensitivity.csv](../results/eligibility_event_sensitivity.csv), [gamma1_crossover_pair_deletions.csv](../results/gamma1_crossover_pair_deletions.csv)):

| Evaluation Cycles Omitted ($\Gamma = 1$, Fixed Annual Lists) | Original 15-County History (%) | Strict 29-County History (%) | Strict Minus Original (pp) |
|---|---:|---:|---:|
| None (all 59 scored months) | 33.85 | 51.89 | +18.04 |
| April 2024 (`2024-04`) | 39.12 | 47.51 | +8.39 |
| December 2020 (`2020-12`) | 38.04 | 51.86 | +13.82 |
| Both (`2024-04` and `2020-12`) | 47.02 | 46.44 | **-0.58** |

April 2024 accounts for **`673,260.00` customer-hours** and December 2020 accounts for **`324,295.25` customer-hours** of the increase in recorded customer-hours in selected counties under stricter history. Together (`997,555.25` ch) they exceed the full 59-month increase of `980,386.75` ch; the remaining 57 scored months combined favor the original 15-county history by **`17,168.50` customer-hours** (`47.02%` vs. `46.44%`, `-0.58 pp`). Across all **1,711** omitted evaluation-cycle pairs for this strict-versus-original $\Gamma = 1$ contrast, **exactly 1 pair reverses** (`2020-12` and `2024-04`; this contrast is separate from the `0/1,711` evaluation-pair check for `First week only` vs. `All four weeks` under fixed training eligibility). Because these two evaluation months were identified retrospectively, the pair count is descriptive rather than a significance test: the robust rule's realized coverage is highly sensitive to which historical months qualify for training, and its observed increase under stricter eligibility concentrates in two evaluation months rather than establishing that stricter reporting filters reliably improve future performance.

---

## 4. Calendar Controls, Cross-Week Matrix, and Food-Insecurity Screen

### Common-Date Calendar Controls (Direct Test of State-Specific Alignment)

Comparing historical ranking windows anchored at 6:00 a.m. Eastern on a **single shared training mask** (`10/17/26/36/46` training months) while always scoring on the exact same **59 study-defined issuance weeks** (`5,434,446.75` ch denominator; [common_date_controls_summary.csv](../results/common_date_controls_summary.csv)):

| Historical Ranking Calendar (6:00 a.m. ET) | Selected Hours (59m) | Future Issuance-Week Share (%) | Excl. April 2024 (%) | April 2024 Share of Diff vs. State |
|---|---:|---:|---:|---:|
| First of the month in every state | 2,416,968.00 | 44.47 | 43.67 | — |
| State SNAP schedule (RI/VT 1st, NH 5th) | 2,450,117.75 | 45.08 | 44.58 | Baseline |
| Fifth of the month in every state | 2,720,537.00 | **50.06** | 44.79 | **97.1%** |

In FY2024, the common-5th calendar substituted `Belknap, NH` for `Windham, VT`; in April 2024 alone those counties recorded `334,917.75` vs. `72,307.25` customer-hours (`262,610.50` ch = **97.1%** of the common-5th rule's `270,419.25` ch net lead; excluding April 2024 leaves `44.79%` vs. `44.58%`, a `+0.21 pp` gap).

### Nonoverlapping Cross-Week Controls and 4×4 Common-Target Contrast

On the 59 future Week-1 months ([cross_week_controls_w1.csv](../results/cross_week_controls_w1.csv)) and 51 common complete-4-week test months ([cross_week_matrix_4x4.csv](../results/cross_week_matrix_4x4.csv)):

| Historical Predictor | Future W1 (59m, %) | Future W1 (51m, %) | Future W2 (51m, %) | Future W3 (51m, %) | Future W4 (51m, %) | Contrast vs. All4 (W1 vs. W2–4, pp) |
|---|---:|---:|---:|---:|---:|---:|
| **Week 1 only** | **45.08** | **45.91** | 28.44 | 37.75 | 37.26 | **+4.85** *(+11.43 cross-target)* |
| All four weeks | 40.25 | 40.77 | 28.54 | 37.46 | 36.55 | 0.00 *(+6.58 cross-target)* |
| Week 2 only | 34.20 | 34.46 | **30.50** | 20.13 | 28.50 | +1.50 |
| Week 3 only | 31.09 | 31.00 | 25.14 | 33.31 | 25.04 | -3.41 |
| County size (2022 MCC) | 30.56 | 30.68 | 21.18 | 34.53 | 34.61 | -6.01 |
| Week 4 only | 24.77 | 23.84 | 27.47 | 26.64 | 33.03 | -11.79 |
| Weeks 2–4 combined | 23.17 | 22.13 | 21.90 | **39.20** | 34.01 | -16.15 |

First-week history outperformed the other nonoverlapping week rankings in this sample (`+5.15 pp` over `All four weeks` on future W1 vs. `-0.10`, `+0.29`, and `+0.71 pp` on future W2–W4, yielding a **+4.85 pp** common-target contrast). Note that the nonoverlapping cross-week table uses the standard **`10/19/28/38/48`** training-month counts whereas the common-date calendar table above uses the slightly tighter **`10/17/26/36/46`** shared mask (both score the same 59 issuance weeks). Recomputing every nonoverlapping week predictor on that shared `10/17/26/36/46` training mask ([calendar_controls_shared_mask.csv](../results/calendar_controls_shared_mask.csv)) leaves `Week 1` (`45.08%`), `All four` (`40.25%`), `Week 2` (`34.20%`), `Week 3` (`31.09%`), and `Weeks 2–4` (`23.17%`) unchanged, moving only `Week 4` from `24.77%` to **`23.90%`**, alongside `Day 5 everywhere` (`50.06%`) and `Day 1 everywhere` (`44.47%`). Because the common fifth outperformed actual state alignment, a universal timing claim is unwarranted.

### What the Food-Insecurity Screen Contributes (Common 52-Month Calendar & 2,059,200 Benchmark)

On the identical 52-month 29-county calendar ([common_calendar_screening.csv](../results/common_calendar_screening.csv)), restricting candidates to the 15 above-state food-insecure counties increased overall 29-county coverage for **6 of 10** evaluated annual rules (`First week only`: `+6.37 pp`, `27.36%` vs. `20.99%`; `All four weeks`: `+1.30 pp`, `24.11%` vs. `22.81%`; `Omit largest month`: `+1.02 pp`, `28.28%` vs. `27.26%`) and lowered overall coverage for **4 of 10** rules (most notably `Median monthly W1`: `-8.35 pp`, `17.05%` vs. `25.40%`), while mechanically concentrating all 3 picks inside the 15-county subgroup (`50.25%` vs. `16.81%` under `W1`).

I compared all **2,059,200** possible groups of 7 NH, 1 RI and 7 VT counties, including the study group, on the same 52-month calendar and all-29 denominator ([state_matched_screens.csv](../results/state_matched_screens.csv)).

| Rule (52 Common Months, All-29 Denominator) | Actual Food-Insecurity Screen (%) | Median Across 2,059,200 Groups (%) | Groups Achieving Higher Coverage |
|---|---:|---:|---|
| First week only | 27.36 | 26.57 | **954,096 of 2,059,200 (46.33%)** *(85.00% among 411,840 containing Providence)* |
| All four weeks | 24.11 | 25.03 | **1,238,952 of 2,059,200 (60.17%)** *(72.72% among 411,840 containing Providence)* |

This descriptive benchmark (overlapping dependent subsets, not $p$-values) clarifies the screen's role: it is well justified when an organization **wants to prioritize counties with higher food insecurity**, but provides little basis for claiming that this screen is an exceptional predictor of total regional outage hours.

---

## 5. Monthly ML Sensitivity, Prior-Mean Ablation, and Online Hedge Ties

![Calendar/cross-week controls and within-model tie sensitivity](../figures/ml_and_cross_week.png)

### Tree Tie-Breaking, Prior-Mean Ablation, and `scikit-learn` Version Sensitivity (59 Scored Months)

On the 59 complete expanding months (excluding February 2021 without zero-filling; [ml_tie_sensitivity.csv](../results/ml_tie_sensitivity.csv), [ml_tree_ablation.csv](../results/ml_tree_ablation.csv)), shallow decision trees split ties at the 3rd slot in **58 of 59** `log1p` months (median cutoff tie group: **8 counties**) and **56 of 59** `raw` months (median: **11 counties**). Comparing tie policies **within each fixed fitted model** (using the reference environment `scikit-learn==1.8.0`):

| Model & Target Scale (`scikit-learn==1.8.0`, 59 Scored Months) | `+prior mean` Tie (%) | `asc FIPS` Tie (%) | Analytical `tie-avg` (%) | `desc FIPS` Diagnostic (%) | Split Ties (of 59) |
|---|---:|---:|---:|---:|---:|
| **Prior W1 Mean Only** *(tiebreaker baseline alone)* | **45.64** | 45.64 | 45.64 | 45.64 | 0 |
| Decision Tree (`log1p`) | 43.47 | 28.14 | 25.12 | 23.98 | 58 |
| Decision Tree (`raw`) | 43.35 | 43.65 | 29.73 | 26.66 | 56 |
| Gradient Boosting (`raw`) | 39.09 | 39.44 | 31.89 | 24.00 | 25 |
| Gradient Boosting (`log1p`) | 27.72 | 27.65 | 27.09 | 26.39 | 17 |
| Random Forest (`raw` / `log1p`) | 27.43 / 25.46 | 27.43 / 25.46 | 27.43 / 25.46 | 27.43 / 25.46 | 0 / 0 |
| Ridge (`log1p` / `raw`) | 27.59 / 23.99 | 27.59 / 23.99 | 27.59 / 23.99 | 27.59 / 23.99 | 0 / 0 |

Three findings stand out:
1. **Neither tree adds value over its own tiebreaker:** Ranking solely by the observed historical mean `Prior W1 Mean Only` achieves **45.64%**. Placing the `log1p` tree ahead of that tiebreaker lowers coverage to **43.47%** (keeping the exact same trio in **44 of 59** months); the `raw` tree achieves **43.35%** (**45 of 59** identical). Across all four Ridge and Random Forest runs (`0/59` split ties), coverage stays within **24.0%–27.6%**.
2. **Large `scikit-learn` version dependence:** Holding Python, data, features, and seed (`random_state=42`) fixed while switching `scikit-learn` from `1.7.2` to `1.8.0` shifts the `log1p` decision tree (`+prior mean`) from **29.96%** to **43.47%** (`+13.51 pp`), traced to one county swap in April 2024 (`Caledonia, VT` -> `Carroll, NH`, moving that month from `84,204.25` to `818,134.50` ch). All reported ML scores therefore require specifying the exact `scikit-learn` release (`requirements-reference.txt`).
3. **FY2025 (10-month training) monthly check:** `Last three first weeks` scores **55.68%** (`41.71%` excl. July 2025) vs. `Decision tree` (`last_three` tiebreaker) at **53.11%** (`38.08%` excl. July 2025; `10/12` split ties; analytical tie-average **38.94%**) ([fy2025_monthly_ml_summary.csv](../results/fy2025_monthly_ml_summary.csv)).

### Online Hedge Expert Ties and Priority-Order Sensitivity

Auditing exact Hedge weight ties (`tol = 1e-12`) across the 59 scored months ([hedge_online_weights.csv](../results/hedge_online_weights.csv), [hedge_tie_orders.csv](../results/hedge_tie_orders.csv)):
- A single expert strictly led in **16 of 59** scored months (`Expanding W1 Only` was sole leader in **13**).
- Multiple experts shared the exact maximum weight in **43 of 59** scored months: **40** proposed the identical 3-county set, and **3** (`2020-10`, `2020-12`, `2024-05`) proposed competing sets.
- Under the declared default priority order, **Hedge Top-Expert** chose `Expanding W1 Only` in **55 of 59** scored months (including 42 shared leads) and achieved **44.97%** pooled (**40.36%** mean monthly; `-0.67 pp` vs. `Expanding W1 Only`).
- Across **all 720 fixed priority orders** for exact weight ties (holding weights and payoffs fixed), pooled coverage ranges from **41.31% to 45.06%**. Equal averaging across tied leading experts yields **43.80%** pooled (distinct from the full 6-expert weighted average diagnostic of **39.75%** pooled / **39.13%** mean monthly). **Hedge Weighted Vote** scores **44.92%** pooled (**40.28%** mean monthly).

---

## 6. Supporting Five-Year Leaderboard and Normalization Cross-Evaluation

Full five-year rolling rule leaderboard across the three cohorts ([rolling_5yr_summary_abs.csv](../results/rolling_5yr_summary_abs.csv), [rolling_5yr_summary_per1k.csv](../results/rolling_5yr_summary_per1k.csv), [rolling_5yr_summary_unscreened29.csv](../results/rolling_5yr_summary_unscreened29.csv)):

| Rule ($k = 3$) | 15-County Raw (59m, %) | LOO-Min Raw (%) | Co-Wins / Outright / Split | 15-County Per-1k Rate (59m, %) | 29-County Unscreened (52m, %) |
|---|---:|---:|---:|---:|---:|
| *Ex-post Fixed Oracle* | *61.33* | *52.47* | *—* | *58.54* | *41.47* |
| First week only | **45.08** | **43.16** | 3 / 0 / 0.73 | 43.98 | 20.99 |
| Hybrid 50/50 shrinkage | **45.08** | **43.16** | 3 / 0 / 0.73 | 43.98 | 22.68 |
| Log-dampened W1 | 43.47 | 41.46 | 2 / 0 / 0.40 | **48.43** | 19.48 |
| Minimax rel. regret MILP | 41.80 | 39.70 | 1 / 0 / 0.20 | 46.39 | 23.37 |
| All four weeks | 40.25 | 37.40 | 2 / 0 / 0.40 | **48.43** | 22.81 |
| Omit 2 largest ($\Gamma = 2$ MILP) | 37.76 | 35.60 | 1 / 1 / 1.00 | 45.05 | 24.18 |
| Omit 3 largest ($\Gamma = 3$ MILP) | 36.16 | 33.94 | 0 / 0 / 0.00 | 44.65 | 17.94 |
| Omit largest month ($\Gamma = 1$ MILP) | 33.85 | 31.48 | 2 / 1 / 1.33 | 47.85 | **27.26** |
| Median monthly W1 | 28.74 | 25.94 | 1 / 0 / 0.20 | **48.43** | 25.40 |
| CVaR-50% lower tail MILP | 28.47 | 25.66 | 0 / 0 / 0.00 | 26.29 | 16.96 |

Scoring both raw-trained and rate-trained shortlists on both raw customer-hours and summed county rates per 1,000 modeled 2022 accounts ([normalization_cross_eval.csv](../results/normalization_cross_eval.csv)):

| Training Unit & Rule (59 Scored Months) | Share of Raw Hours (%) | Share of Summed County Rates (%) | Distinct Annual Trios |
|---|---:|---:|---:|
| Raw: First week only (and Hybrid 50/50) | **45.08** | 40.82 | 2 |
| Raw: All four weeks | 40.25 | 35.68 | 2 |
| Per-1k 2022 MCC: All four weeks / Log-W1 / Median-W1 | 30.08 | **48.43** | 1 |
| Per-1k 2022 MCC: Omit largest month ($\Gamma = 1$) | 30.13 | 47.85 | 2 |
| Per-1k 2022 MCC: First week only (and Hybrid 50/50) | 26.08 | 43.98 | 2 |

Under per-1k normalization, `All four weeks`, `Log-dampened W1`, and `Median monthly W1` all chose **Carroll, NH / Essex, VT / Windham, VT** in **all five folds** (tying for co-best every year with 0 outright wins), while normalized `First week only` differed only in FY2021 (`Orleans, VT` vs. `Carroll, NH`).

---

## 7. Limitations

1. **Combined electric accounts:** EAGLE-I combines residential, commercial, and industrial accounts. Customer-hours cannot be converted into affected SNAP households, spoiled food, or economic losses.
2. **Incomplete reporting and storm-week gaps:** Missing 15-minute readings remain ambiguous between zero outages and utility feed failures. Matched cycles include 18 single-reading weeks across six years, and Providence's July 2025 storm week contains 44 consecutive absent slots (145 total), 39 consecutive blank slots, and 15 repeated peak readings.
3. **Retrospective cohorts and static denominators:** Both the 2023 food-insecurity screen (March 2026 release) and the 2022 `MCC.csv` customer counts are retrospective modeled inputs relative to earlier rolling folds; 9 county-weeks record peaks above static 2022 `MCC`.
4. **Coverage documentation stops in 2022:** ORNL's `coverage_history.csv` documents 87%–100% state coverage in NH, RI, and VT for 2019–2022 only and does not establish 2023–2025 coverage.
5. **Small sample and spatial dependence:** Neighboring counties share regional storms; matched county-cycles and deletion pairs are not independent trials, and cross-county rank-test $p$-values are exploratory.
6. **Pandemic emergency supplements:** The six-year panel spans COVID-19 emergency SNAP allotments (ended March 2023), whereas the two-year panel reflects regular-only issuance.
7. **Exploratory post-hoc audit scope and future freeze:** All sensitivity sweeps (calendar controls, eligibility crossover, lookbacks, state-matched screens, and tie-order enumeration) were performed on the 2019–2025 dataset itself. Any prospective test on future weather years should freeze the source revision, candidate definition, capacity, history rule, clock, primary metric, missingness policy, and tie priority before observing future outcomes.
