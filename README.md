# Outages and Insecurity

*How stable are county outage priorities during SNAP issuance weeks? A retrospective operations research study of 29 counties across New Hampshire, Rhode Island, and Vermont (2019–2025).*

When regional planners can prioritize only three counties for power-outage preparedness around monthly SNAP issuance, how stable is that shortlist when extreme outage months, incomplete utility feeds, training-history boundaries, capacity limits, and tie-breaking interact?

I combined 15-minute county electricity outage records from Oak Ridge National Laboratory's EAGLE-I v4 archive (2019–2025) with static 2022 modeled electric account counts (`MCC.csv`) and March 2026 County Health Rankings food-insecurity estimates (2023 modeled rates) across NH, RI, and VT—three states with a single monthly regular SNAP issuance date (5th in NH; 1st in RI and VT). Outage exposure is measured in equal 168-hour weeks anchored at 6:00 a.m. Eastern, and evaluated annual rules (rankings and exact Gurobi MILP robust formulations) are tested on chronologically separated future outage months.

> **Retrospective scope:** Both the 15-county food-insecurity screen (2023 modeled rates released March 2026) and `MCC.csv` (2022 modeled accounts) are fixed retrospective inputs relative to FY2021–FY2025; only the outage records respect historical cutoffs. Coverage measures strictly **recorded electric customer-hours** across combined utility account types (or per 1,000 modeled 2022 accounts). The study does not observe SNAP households, household outages, spoiled food, or averted harm.

### Key Findings

**1. Protecting the historical objective does not stabilize the selected counties.** Removing one eligible training month at a time across the five annual folds (`143` fold-cycle deletion opportunities reusing `48` historical months under the original 15-county history requirement) changed the selected three-county set in **9/143** refits (**6.29%**, `4/48` distinct months) for `First week only`, **9/143** (**6.29%**, `5/48` months) for `All four weeks`, and **18/143** (**12.59%**, `9/48` months, `20` total county swaps) for the robust rule (`Omit largest month`, $\Gamma = 1$ MILP). Changing the training-history requirement itself (`15` vs. `29` counties observed) changed annual lists in **3/5**, **4/5**, and **4/5** years.

![County-list turnover under single historical-cycle deletion](figures/presentation/04_list_turnover.png)

**2. First-week history led all-four-week history by +4.83 pp, from two annual swaps.** Within the 15 counties strictly above their state's 2023 food-insecurity rate, ranking counties by Week 1 totals over historical months qualifying on **all four weeks** covered **45.08%** (`2,450,117.75` of `5,434,446.75` recorded Week 1 customer-hours across **59 scored months**, omitting February 2021 where Caledonia, VT lacked Week 1), versus **40.25%** (`2,187,485.25` customer-hours) using all four weeks (`+4.83 pp` pooled; `+1.99 pp` equal-month mean). The two rules picked identical trios in FY2022–FY2024 and differed only in FY2021 and FY2025 (`Hybrid 50/50` duplicated `First week only` in all 5 original folds).

**3. Three distinct comparisons separate rule choice from training-history sensitivity:**

| Comparison (15 Screened Candidates, 59 Scored Months) | Result | Sensitivity to Omitting Evaluation Months or History |
|---|---|---|
| `First week only` vs. `All four weeks` *(original 15-county history)* | **45.08% vs. 40.25% (`+4.83 pp`)** | `0/59` and `0/1,711` eval-deletion reversals (fixed lists); **`2/48`** training-deletion reversals (`2020-08`, `2023-03`) |
| `Omit largest month` ($\Gamma = 1$) vs. **itself** *(strict 29- vs. original 15-county history)* | **51.89% vs. 33.85% (`+18.04 pp`)** | Two evaluation months (`2024-04` and `2020-12`) account for the entire increase; omitting both gives **`-0.58 pp`** (`1/1,711` pairs) |
| `Omit largest month` ($\Gamma = 1$) vs. `First week only` *(both on strict 29-county history; exploratory)* | **51.89% vs. 50.31% (`+1.58 pp`)** | Identical lists in FY2022–FY2025; FY2021 supplies the entire lead; omitting `2020-12` alone flips the gap to **`-0.95 pp`** (`1/59` months) |

**4. Timing controls, screen benchmark, and monthly ML checks:**
- **Calendar controls:** On the standard `10/19/28/38/48` training counts, historical Week 1 (`45.08%`) led Weeks 2–4 (`34.20%`, `31.09%`, `24.77%`) and Weeks 2–4 combined (`23.17%`). On the separate `10/17/26/36/46` shared common-date mask (which moves only Week 4 to `23.90%`), starting on the **5th everywhere** reached **50.06%** vs. **45.08%** for the state schedule (`44.79%` vs. `44.58%` without April 2024) and **44.47%** for the 1st everywhere—making a universal state-specific timing claim unwarranted.
- **Food-insecurity screen (52-month all-29 denominator):** Across all **2,059,200** state-matched 15-county groups (including the actual study group), **46.33%** achieved higher all-29 regional coverage under `First week only` (**60.17%** under `All four weeks`). The screen reflects a normative priority choice for above-state food-insecure counties rather than an exceptional regional outage predictor.
- **Monthly ML and Hedge (separate monthly update schedule, `scikit-learn==1.8.0`):** Neither `log1p` (`43.47%`) nor `raw` (`43.35%`) decision trees with prior-mean tie-breaking beat ranking by that **prior mean alone (`45.64%`)**, and online Hedge Top-Expert scored **44.97%** (`43.80%` equal-averaged across tied leaders). Full tie-policy audits, dependency sensitivity, capacity sweeps, and all 10 evaluated annual rules are in [Results](docs/findings.md).

## Write-up

- [Methods](docs/methods.md): study clock, missingness rules, exact Gurobi MILP formulations, eligibility separation, calendar controls, and ML/Hedge tie protocols.
- [Results](docs/findings.md): full timing exposure, storm-week slot audit, direct list stability (including matched 93-opportunity turnover), eligibility crossover and event decomposition, strict head-to-head comparison, capacity/lookback sweeps, calendar controls, screen benchmark, and ML/Hedge sensitivity.
- [Data](docs/data_dictionary.md): public sources, verified Figshare v4 MD5 and CHR SHA-256 digests, column schemas, and complete table inventory.
- [Presentation Graphics](docs/presentation.md): gallery index, units, alt text, supplemental CSVs, and regeneration command for all nine charts in `figures/presentation/`.

## Files and Reproducibility

`src/snap_outage/` contains the data preparation, timing, Gurobi MILP optimization, validation, ML/online learning, plotting, and CLI modules. `scripts/build_presentation_visuals.py` regenerates the nine presentation figures (`figures/presentation/`), two supplemental tables, and SHA-256 manifest directly from committed outputs. `data/` holds verified reference tables and processed panels; `results/` holds all 59 study CSVs and strict RFC 8259 `summary.json`; `figures/` holds the four research figures and `figures/presentation/` holds the slide gallery. `notebooks/SNAP_Outage_Study.ipynb` executes end-to-end on Python 3.10+. `tests/` verifies data integrity, exhaustive optimality across 75 MILP solves (15 cohort-year combinations), near-tie solver fixtures, anti-leakage checks, relative reversal handling, eligibility separation, Hedge and tree tie audits, strict JSON, and out-of-checkout CLI runs.

Use the supplied data files and a working Gurobi installation. The reference analysis uses **Python 3.14.0** with `scikit-learn 1.8.0`. The reference tests check selected counties and realized coverage; individual ML prediction scores may differ slightly across platforms.

```bash
python -m pip install -r requirements-reference.txt
python -m pip install --no-deps -e .
python -m pytest -q
python -m snap_outage.cli run-all
python scripts/build_presentation_visuals.py --repo . --out figures/presentation
```

For a **Python 3.10+ compatibility install**, use `python -m pip install -e ".[dev]"` (the reference pins require Python 3.14.0, and compatible `scikit-learn` versions can change monthly ML tree splits). Outside a checkout, pass `--data-dir /path/to/repo/data --output-dir /path/to/output` to `snap_outage.cli run-all`.
