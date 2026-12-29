# Presentation Graphics

This directory documents the nine presentation-ready charts in [figures/presentation/](../figures/presentation/), their standalone generator [scripts/build_presentation_visuals.py](../scripts/build_presentation_visuals.py), and the two supplemental comparison tables produced alongside them.

The chart builder reads strictly from committed `data/` and `results/` files without invoking Gurobi, downloading raw archives, or altering the main study pipeline.

---

## 1. Rebuilding the Gallery

From the repository root in the reference environment (`Python 3.14.0`, `scikit-learn==1.8.0`):

```bash
python scripts/build_presentation_visuals.py --repo . --out figures/presentation
```

Do not pass Python optimization flags (`-O`) that disable validation assertions. Each run writes:
- **9 wide figures** (`2400 × 1000` pixels at 200 DPI) in **PNG** (for predictable PowerPoint rendering), **SVG** (outlined text for scalable artwork; not editable chart workbooks), and companion **CSV** (for rebuilding native editable charts).
- **2 supplemental tables:** [strict_head_to_head.csv](../figures/presentation/strict_head_to_head.csv) and [matched_turnover.csv](../figures/presentation/matched_turnover.csv).
- **1 provenance manifest:** [manifest.json](../figures/presentation/manifest.json), recording the study's `study_commit`, `study_source_digest`, per-chart input SHA-256 hashes, and accessibility alt text.

---

## 2. Figure Index

| Stem | Files | Source Table(s) | Unit / Scope | Caption & Alt Text |
|---|---|---|---|---|
| `01_county_screen` | [PNG](../figures/presentation/01_county_screen.png) · [SVG](../figures/presentation/01_county_screen.svg) · [CSV](../figures/presentation/01_county_screen.csv) | `data/reference/county_food_insecurity.csv` | Counties (count) | 15 of 29 counties qualified strictly above their state's 2023 food-insecurity benchmark: 7 of 10 in NH, 1 of 5 in RI, and 7 of 14 in VT. |
| `02_annual_coverage` | [PNG](../figures/presentation/02_annual_coverage.png) · [SVG](../figures/presentation/02_annual_coverage.svg) · [CSV](../figures/presentation/02_annual_coverage.csv) | `results/rolling_5yr_summary_abs.csv` | Pooled % of 15-county Week 1 customer-hours (59 months) | Annual three-county lists covered 45.08% (`Week 1 history`), 40.25% (`All four weeks`), and 33.85% (`Robust rule`) of recorded Week 1 customer-hours. |
| `03_county_swaps` | [PNG](../figures/presentation/03_county_swaps.png) · [SVG](../figures/presentation/03_county_swaps.svg) · [CSV](../figures/presentation/03_county_swaps.csv) | `results/rolling_5yr_annual_picks_abs.csv`, `data/reference/county_food_insecurity.csv` | County sets by fiscal year | Only two annual lists differed: `Week 1` picked Carroll instead of Grafton in FY2021 and Belknap instead of Windham in FY2025; FY2022–FY2024 matched identically. |
| `04_list_turnover` | [PNG](../figures/presentation/04_list_turnover.png) · [SVG](../figures/presentation/04_list_turnover.svg) · [CSV](../figures/presentation/04_list_turnover.csv) | `results/list_stability_summary.csv` | Share (%) of 143 within-fold deletions (original history) | Removing one historical training month changed 9/143 annual lists (6.29%) for each simple rule and 18/143 (12.59%) for the robust rule. |
| `05_history_rule` | [PNG](../figures/presentation/05_history_rule.png) · [SVG](../figures/presentation/05_history_rule.svg) · [CSV](../figures/presentation/05_history_rule.csv) | `results/eligibility_all_rules_59m.csv` | Pooled % & change (pp), 15 candidates / 59 scored months | Requiring observations from all 29 counties in training raised `Robust rule` coverage from 33.85% to 51.89% (`+18.04 pp`), `Week 1` from 45.08% to 50.31%, and `All four` from 40.25% to 43.75%. |
| `06_two_months` | [PNG](../figures/presentation/06_two_months.png) · [SVG](../figures/presentation/06_two_months.svg) · [CSV](../figures/presentation/06_two_months.csv) | `results/eligibility_event_sensitivity.csv` | Strict minus original robust coverage (pp), fixed lists | Two evaluation months explain the entire `+18.04 pp` robust gain under stricter training; omitting both April 2024 and December 2020 yields `-0.58 pp`. |
| `07_strict_head_to_head` | [PNG](../figures/presentation/07_strict_head_to_head.png) · [SVG](../figures/presentation/07_strict_head_to_head.svg) · [CSV](../figures/presentation/07_strict_head_to_head.csv) | `results/eligibility_crossover_picks.csv`, `data/processed/county_weeks_2019_2025.csv`, `data/reference/county_food_insecurity.csv` | Robust minus Week 1 coverage (pp), strict 29-county training | *Exploratory comparison:* On stricter training history, the `+1.58 pp` lead of the robust rule over `Week 1` comes solely from FY2021; omitting December 2020 flips the gap to `-0.95 pp`. |
| `08_monthly_methods` | [PNG](../figures/presentation/08_monthly_methods.png) · [SVG](../figures/presentation/08_monthly_methods.svg) · [CSV](../figures/presentation/08_monthly_methods.csv) | `results/ml_tree_ablation.csv`, `results/expanding_ml_online_summary.csv` | Pooled % (59 monthly decisions, `scikit-learn 1.8.0`) | Monthly `Prior mean` reached 45.64%, `Hedge leader` 44.97%, `Tree, log target` 43.47%, and `Tree, raw target` 43.35%. |
| `09_screen_benchmark` | [PNG](../figures/presentation/09_screen_benchmark.png) · [SVG](../figures/presentation/09_screen_benchmark.svg) · [CSV](../figures/presentation/09_screen_benchmark.csv) | `results/state_matched_screens.csv` | Share (%) of 2,059,200 state-matched groups (52m, all-29 denom.) | 46.33% of all 2,059,200 state-matched groups achieved higher all-29 regional coverage under `Week 1` and 60.17% under `All four weeks` (descriptive benchmark, not a $p$-value). |

---

## 3. Supplemental Tables

- **[strict_head_to_head.csv](../figures/presentation/strict_head_to_head.csv):** Month-by-month comparison (59 scored months, denominator `5,434,446.75` customer-hours) of `Omit largest month` (`51.89%`) minus `First week only` (`50.31%`) when both require complete 29-county training history. The two rules pick identical counties in FY2022–FY2025; FY2021 supplies the entire `85,945.75`-hour (`+1.58 pp`) lead, and omitting December 2020 (`131,208.50` hours of that lead) is the sole single-month omission that reverses the sign (`-0.95 pp`).
- **[matched_turnover.csv](../figures/presentation/matched_turnover.csv):** One-to-one matched comparison joining `results/list_stability_details.csv` on `(eval_year, rule, omitted_cycle)` across the 93 removable fold-cycles present in both the 15-county and 29-county history requirements (`Week 1`: `6` vs. `5` changes; `All four`: `6` vs. `15`; `Robust`: `14` vs. `8`). The shared 93 trials still reuse historical months and compare rules fitted on different underlying histories.
