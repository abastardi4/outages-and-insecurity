# Methods

This document explains how raw 15-minute outage records become SNAP-relative weekly tables, how each decision rule is formulated and solved in Gurobi, how chronological evaluation and eligibility masks prevent leakage, and how calendar controls, history-vs-evaluation crossovers, capacity/lookback sensitivity, supervised ML tie/version audits, and online Hedge priority orders are evaluated.

---

## 1. Study Geography and Single-Day SNAP Clock

### Why New Hampshire, Rhode Island, and Vermont

Most U.S. states stagger regular monthly SNAP deposits across 10 to 28 days of the month based on case numbers or surnames. Testing whether outages cluster around issuance in a staggered state would require estimating caseload shares by issuance day.

New Hampshire (regular issuance on the **5th**), Rhode Island (**1st**), and Vermont (**1st**) each issue regular monthly SNAP benefits on a **single statewide date** (USDA Monthly Issuance Schedule: NH p. 22, RI p. 38, VT p. 42). All three states sit in Eastern Time (`America/New_York`) and share New England weather regimes. For **2019–2022**, ORNL's published state-level coverage supplement (`coverage_history.csv`) reports minimum and maximum utility coverage values ranging from **87% to 100%** across these three states; that supplement stops in 2022 and does not establish coverage for 2023–2025, nor can state-level annual summaries verify that a specific county feed operated at a given hour.

### Pandemic Emergency Allotments and Window Scope

During the COVID-19 pandemic, states issued supplemental emergency allotments on separate schedules outside regular issuance dates; federal emergency allotments ended after February 2023, returning regular-only issuance in March 2023 (Rhode Island DHS notice). Accordingly, the study separates two windows:
- **Two-year regular-only window (`2023-10` through `2025-09`):** 24 monthly cycles wholly after pandemic emergency allotments ended.
- **Six-year longitudinal window (`2019-10` through `2025-09`):** 72 monthly cycles enabling five expanding annual rolling tests (`FY2021`–`FY2025`), while noting that 2019–early 2023 overlapped pandemic emergency supplements.

USDA FY 2022 Table B.16 7-day redemption shares (NH 46.4%, RI 44.8%, VT 58.4%, U.S. 56.3%) provide motivating context for studying the first week after regular issuance; those state-level FY 2022 figures are never extrapolated to counties or years and never enter any calculation.

### Exact 28-Day SNAP-Relative Calendar and Common-Date Controls

Every monthly cycle $m$ is anchored to the regular statewide issuance date using a common analysis clock:

1. **Cycle start:** 6:00 a.m. local Eastern time (`anchor = 6`) on the 5th of month $m$ in New Hampshire and the 1st of month $m$ in Rhode Island and Vermont. New Hampshire's DHHS program guide (Form 800a, p. 5) documents 6:00 a.m. benefit availability; applying 6:00 a.m. Eastern across all three states provides a uniform analysis clock.
2. **Exact 168-hour weeks:** Each localized cycle start is converted to UTC before slicing into four consecutive windows of exactly 168 elapsed hours (672 fifteen-minute slots each): Week 1 $[0, 168)$, Week 2 $[168, 336)$, Week 3 $[336, 504)$, Week 4 $[504, 672)$. Converting to UTC before adding elapsed hours keeps every week exactly 168 hours long across Daylight Saving Time transitions.
3. **Remainder days discarded:** Days after hour 672 (day 28) until the next issuance date are excluded so all four weeks have equal duration; Week 1 accounts for **exactly 25% of elapsed cycle time**.
4. **Anchor and common-date panels:** `prepare.py` also builds midnight-anchored panels (`anchor = 0`, 12:00 a.m. Eastern) and `data/processed/common_date_windows_2019_2025.csv` containing exact 168-hour first-week customer-hours anchored at 6:00 a.m. Eastern on the **1st of every month in all three states**, the **actual state-specific SNAP schedule** (verified bit-for-bit against `county_weeks_2019_2025.csv` Week 1), and the **5th of every month in all three states**.

### Outage Burden Unit and Missingness Policy

For county $i$, cycle $m$, and week $w \in \{1, 2, 3, 4\}$, reported outage burden is discrete **recorded electric customer-hours**:

```text
W_{i,m,w} = sum_{t in window(i,m,w)} 0.25 * C_{i,t}
```

where $C_{i,t} \ge 0$ is the numeric electric customer count without power in 15-minute snapshot $t$.

One consistent missing-data policy applies across timing, optimization, supervised ML, and online learning:
- **Distinct missingness categories:** Following the EAGLE-I data descriptor (Brelsford et al., 2024), absent timestamps, explicit blank counts (`customers_out` empty), recorded numeric zeros (`0`), and weeks with zero numeric readings are kept distinct. A missing observation cannot establish zero outages; summing visible snapshots measures recorded burden, not complete service history.
- **No outcome zero-imputation:** Missing timestamps and empty weeks are never filled with zero. Weeks with `week_n == 0` stay `NaN`; recorded numeric zeros (`week_n > 0`, `week_ch == 0.0`) remain `0.0`.
- **Matched four-week timing requirement:** Timing summaries include county-cycles (`matched4 = True`) with at least one numeric reading in all four weeks (described as **matched**, not fully covered; 18 matched six-year county-weeks contain exactly one numeric reading). Both full-panel and matched-cycle snapshot totals are reported separately.
- **Event-level slot auditing:** For the top 12 Week-1 county-weeks plus the focal Providence July 2025 week, `prepare.py` writes `numeric_slots`, `blank_slots`, `absent_slots`, longest consecutive absent/blank runs with bracketing counts, and longest repeated peak runs into `data/reference/storm_week_slot_audit.csv`. Readings are never interpolated, forward-filled, capped, or rescaled by $672 / n$.
- **Timestamp alignment:** Across 2019–2025, four timestamps in November 2020 and March 2023 fired one minute late (`:16`, `:31`, `:46`) with zero slot collisions. `prepare.py` validates jitter $\le 1$ minute, floors to the 15-minute slot, and validates zero duplicate `(fips, time)` keys.

---

## 2. Exploratory Timing Metrics and Retrospective Cohort

### First-Week Concentration ($R_i$)

For county $i$ across its matched cycles $\mathcal{M}_i$:

```text
R_i = 100 * ( sum_{m in M_i} W_{i,m,1} ) / ( sum_{m in M_i} sum_{w=1..4} W_{i,m,w} )
```

Week 1 is **25% of elapsed time**. Single-cycle sensitivity is evaluated via leave-one-cycle-out minimum share (`lowest_pct`), Week-1 largest-week counts (`w1_largest`), matched 72-hour windows (`matched72`), and midnight-anchor cycle-set intersection (`anchor_sensitivity`).

### Retrospective Food-Insecurity Screen and Modeled Denominators

The 15-county screened cohort consists of counties whose published 2023 County Health Rankings all-age food-insecurity rate (`v139_rawvalue * 100`) is **strictly above their state's benchmark** (`NH > 10.7%`, `RI > 12.3%`, `VT > 12.2%`). Two counties (`Merrimack, NH` at 10.7% and `Washington, VT` at 12.2%) equal their state benchmark and belong to the **at-or-below** group (14 counties).

Both the March 2026 food-insecurity estimates (2023 vintage) and ORNL's `MCC.csv` (2022 modeled electric accounts) are **retrospective modeled inputs** relative to FY2021–FY2025 rather than direct measurements available in 2020. Chronological separation ("unseen") applies strictly to the future outage records conditional on this fixed cohort. Every core optimization benchmark is therefore reported alongside the unscreened 29-county cohort, and the two simple ranking rules (`First week only` and `All four weeks`) are additionally benchmarked exhaustively across all **2,059,200** state-matched 15-county groups (including the actual study group) on the 52-month all-29 denominator. Cross-county Spearman $\rho$ and Mann–Whitney $U$ statistics are reported as **descriptive** with exploratory nominal $p$-values because $N = 29$ is small and neighboring counties share storms.

---

## 3. Operations Research Problem and Exact Gurobi MILPs

### Decision Setup

Before each evaluation period, a policy selects a fixed subset $S \subseteq \mathcal{I}$ of $|S| = k$ distinct eligible counties ($k = 3$ focal scenario; $k \in \{1..5\}$ tested on both the headline 5-year and short FY2025 designs) using **only strictly prior training cycles**. On scored evaluation months $\mathcal{M}_{\text{test}}$, pooled coverage is:

```text
Coverage(S) = 100 * ( sum_{m in M_test} sum_{i in S} W_{i,m,1} )
                    / ( sum_{m in M_test} sum_{i in I} W_{i,m,1} )
```

Because pooled coverage weights heavy storm months proportionally while equal-month mean coverage weights every month identically, both metrics are reported alongside capacity sweeps and online policies.

### Exact Gurobi MILP Formulations and Strict Tie Resolution

Every robust optimization rule in `src/snap_outage/optimization.py` is formulated as a Mixed-Integer Linear Program (MILP) and solved in **Gurobi (`gurobipy`)** with `MIPGap = 0.0`, `MIPGapAbs = 0.0`, `IntFeasTol = 1e-9`, `FeasibilityTol = 1e-9`, and `OptimalityTol = 1e-9`.

To prevent tolerance drift on large-magnitude near ties while ensuring deterministic ascending-FIPS tie-breaking:
1. Input columns are sorted strictly by ascending 5-digit FIPS code and validated for finiteness, nonnegativity, non-emptiness, and valid $k$.
2. For raw quarter-hour $\Gamma$-robust instances (every entry an exact multiple of `0.25`), `solve_gamma_robust_milp()` scales inputs to **exact integer quarter-hours** ($4 W$) during optimization and tie resolution. Because any strictly suboptimal integer solution differs by at least `1` quarter-hour, constraining the lexicographic pass within `0.25` quarter-hours guarantees zero loss of primary optimality even on synthetic near ties such as `1,000,000,000.0` vs. `1,000,000,000.25`.
3. For continuous/normalized objectives (per-1k rates, CVaR, minimax regret), primary optimality is constrained within `tol = max(|opt_val| * 1e-12, 1e-9)`, and `SelectionResult` returns both `tie_tolerance` and independently recomputed `objective_gap`.
4. During sequential lexicographic variable fixing (`x[i] = 1` in ascending FIPS order), only `GRB.OPTIMAL` and `GRB.INFEASIBLE` statuses are accepted; any other solver status raises `RuntimeError`. Returned objective values are always recomputed directly from the unperturbed selected monthly totals (including the exact fractional quantile formula for odd-length CVaR).

#### 1. Generalized $\Gamma$-Robust MILP ($\Gamma \in \{0, 1, 2, 3\}$)
Maximizes total first-week training burden after deleting the subset's $\Gamma$ largest combined monthly totals:

```text
maximize_{x, theta, u}   sum_m sum_i W_{i,m,1} x_i  -  Gamma * theta  -  sum_m u_m
subject to:
    sum_i x_i = k
    theta + u_m >= sum_i W_{i,m,1} x_i    for every training month m = 1..M
    x_i in {0, 1},   theta >= 0,   u_m >= 0
```

Setting $\Gamma = 0$ equals `First week only`; $\Gamma = 1$ equals `Omit largest month`.

#### 2. CVaR-50% Lower-Tail MILP
Uses the Rockafellar–Uryasev linear formulation to maximize the mean of the **quietest (smallest) $\alpha = 50\%$ of monthly totals** for the chosen list:

```text
maximize_{x, eta, v >= 0}   eta  -  (1 / (alpha * M)) * sum_m v_m
subject to:
    sum_i x_i = k
    v_m >= eta - sum_i W_{i,m,1} x_i       for every training month m = 1..M
    x_i in {0, 1}
```

Maximizing lower-tail coverage rewards steady quiet-month performance; an agency minimizing uncovered severe-storm burden would specify a distinct upper-tail loss objective.

#### 3. Minimax Relative Regret MILP
Let $y_m^* = \max_{|S|=k} \sum_{i \in S} W_{i,m,1}$ denote month $m$'s hindsight top-$k$ ceiling. Minimizes worst monthly fractional shortfall $R$ across months with $y_m^* > 0$:

```text
minimize_{x, R >= 0}   R
subject to:
    sum_i x_i = k
    R + (1 / y_m^*) * sum_i W_{i,m,1} x_i >= 1    for every month m with y_m^* > 0
    x_i in {0, 1}
```

#### 4. Additional Ranking Rules and Hindsight Ceiling
- **All four weeks:** $\sum_m \sum_{w=1}^4 W_{i,m,w}$.
- **Hybrid 50/50 shrinkage:** $0.5 \sum_m W_{i,m,1} + 0.5 \sum_m (W_{i,m,\text{all}} / 4)$ (effective weights: 62.5% Week 1, 12.5% each Week 2–4).
- **Log-dampened W1:** $\sum_m \log(1 + W_{i,m,1})$.
- **Median monthly W1:** $\text{median}_m(W_{i,m,1})$.
- **Ex-post Fixed Oracle:** Hindsight top-$k$ fixed list on the evaluation window.

---

## 4. Chronological Splits, Eligibility Separation, and Stability Audits

### Strict Temporal Separation and Calendar Accounting

At CLI startup, `validate_reference_panel_agreement()` verifies exact agreement of county FIPS, food-insecurity rates, issuance days, and cycle coverage across the reference table and both processed panels, and derives `focus_fips` directly from `data/reference/county_food_insecurity.csv`.

In `split_history_with_audit()`, every fold constructs expected monthly calendars from `pd.period_range(start, end, freq="M")`, logs every omitted cycle and missing FIPS, enforces the September separation buffer (preventing NH's September 5 28-day cycle from overlapping RI/VT's October 1 start), and asserts `latest_train_timestamp_utc <= earliest_test_timestamp_utc`.

- **FY2025 (10-month training history):** Nov 2023 – Aug 2024 training (10 complete cycles; Oct 2023 omitted due to Essex VT missing weeks 2–3), Oct 2024 – Sep 2025 testing (12 scored months).
- **Five-year expanding rolling backtest (FY2021–FY2025):** Trains on complete 4-week cycles from `2019-10` through `(Y-1)-08`, evaluates on `(Y-1)-10` through `Y-09`. Thus the annual `First week only` rule ranks counties by Week 1 totals over historical months qualifying on **all four weeks** (not every historical month with a Week 1 reading). Across 60 scheduled months, **59 months are scored** for the 15-county screened cohort (omitting `2021-02`, where Caledonia, VT lacks Week 1) and **52 months are scored** for the 29-county unscreened cohort (omitting 8 incomplete months).

### Annual Win Accounting
`annual_win_stats()` identifies all evaluated annual rules within `1e-9` of each fiscal year's maximum and reports `years_co_best` (tie-inclusive), `years_outright_best` (sole wins), and `years_split_credit` ($1/m_y$ split among $m_y$ tied rules, summing to `5.0`), alongside `n_distinct_shortlists` per year.

### Diagnostic Audits in `validation.py`
All diagnostics below are exploratory stability audits on the 2019–2025 historical record (none provide an independent future weather year), and every deletion audit defines a strict sign reversal relative to the undeleted baseline (`baseline_delta * post_deletion_delta < 0`, so moves to or from a tie are not counted as reversals):
1. **Paired cycle deletions and direct county-list stability (`paired_month_deletion_sensitivity`, `rolling_5yr_decision_diagnostics`, & `list_stability_audit`):** Paired `First week only` minus `All four weeks` difference across (a) all 59 individual evaluation-cycle deletions with fixed lists, (b) all $\binom{59}{2} = 1,711$ evaluation-cycle pairs with fixed lists, (c) all 48 historical training-cycle deletions with reselection, and (d) all 72 scheduled calendar cycles (explicitly labeling the 3 no-op cycles `2020-01`, `2020-09`, `2021-02` that enter neither eligible set). `list_stability_audit()` directly counts annual county-list changes and total county replacements across every eligible within-fold historical deletion (`143` opportunities across 48 distinct months on the 15-county history; `93` opportunities across 32 distinct months on the 29-county history) for `First week only`, `All four weeks`, and `Omit largest month` ($\Gamma = 1$ MILP), plus cross-history turnover across the five annual folds.
2. **2×2 History-vs-Evaluation Eligibility Crossover and event decomposition (`build_cycle_eligibility_table`, `eligibility_crossover_audit`, & `eligibility_crossover_event_sensitivity`):** Keeps candidate selection and the scoring denominator strictly on the 15 screened counties while independently crossing training-cycle completeness requirement (`15` vs. `29` counties observed) against test-cycle completeness requirement (`15` vs. `29` counties observed). The pure selector consumes only the training mask; the pure scorer consumes only frozen picks and the test mask. `eligibility_crossover_event_sensitivity()` extends the history comparison across all 10 evaluated annual rules on the 59 scored months, decomposes the strict-versus-original $\Gamma = 1$ contrast by removing available focal cycles (`2024-04`, `2020-12`, and their subsets within the requested `eval_years`), and checks all $\binom{N}{2}$ omitted evaluation-cycle pairs (`1,711` across all five years).
3. **Common-date and cross-week calendar controls (`common_date_calendar_controls`, `cross_week_prediction_matrix`, & `shared_mask_calendar_comparison`):** Compares (a) historical **Common 1st**, **State SNAP schedule**, and **Common 5th** calendars on a single shared training mask (`10/17/26/36/46` training months) and identical 59 scored issuance weeks (including excluding April 2024), (b) nonoverlapping historical Weeks 1–4, All-4, Weeks 2–4, and 2022 MCC on the standard `10/19/28/38/48` mask across 59 future Week-1 months and the 51 common complete-4-week test months (reporting both cross-target difference and the **common-target contrast vs. `All four weeks`**), and (c) every nonoverlapping week predictor re-evaluated on the shared `10/17/26/36/46` mask alongside the common-date controls.
4. **Headline decision constraints (`rolling_5yr_decision_diagnostics`):** Five-year capacity sweep ($k = 1..5$, pooled and equal-month gaps), rolling training lookback caps (`6..48` eligible months), midnight-anchor rolling decisions, and stricter reporting thresholds (`week_n >= 2`, treated strictly as sensitivity rather than feed-quality proof because low record counts can reflect quiet periods).
5. **Normalization cross-evaluation & exhaustive screen benchmark (`normalization_cross_evaluation`, `common_calendar_screening_comparison`, `state_matched_screen_benchmark`):** Separates raw vs. per-1k-2022-MCC training from scoring, compares 15-screened vs. 29-unscreened policies on the identical 52-month calendar, and exhaustively evaluates all **2,059,200** state-matched 15-county groups (`7` NH, `1` RI, `7` VT, including the actual study group) for the two simple ranking rules (`First week only` and `All four weeks`) on the 52-month all-29 denominator as a descriptive benchmark (not a $p$-value, as groups overlap and differ in customer counts).

---

## 5. Monthly Machine Learning and Online Learning (Hedge)

### Causal Feature Grid Without Outcome Zero-Filling

In `run_expanding_ml_and_online_learning()`, all 60 scheduled months (`2020-10`–`2025-09`) remain on the original monthly calendar grid:
- Week-1 features stop at $t - 1$; all-4-week features stop at $t - 2$ (preventing NH cycle spillover).
- Missing historical readings are never replaced with zero: `prev_w1` carries forward the latest observed prior reading alongside `prev_w1_missing` and `last3_w1_n_obs`; `hist_w1_log_mean` averages $\log(1+W)$ over observed readings only; missing same-month history falls back to observed historical mean.
- A single target eligibility mask marks `2021-02` (`Caledonia, VT` missing Week 1) as `outcome_eligible = False`: decisions are still issued from prior data, while scoring, future supervised training labels, and Hedge weight updates are withheld.

### Target Scales, Tie-Breaking Audit, Prior-Mean Ablation, and Dependency Pinning

Four supervised models (`DecisionTreeRegressor`, `Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`, `random_state=42`) are evaluated under both `log1p(y)` and raw `y` targets:
- As the **primary tie rule in this revised retrospective analysis** (not a prospectively preregistered rule), `prior_w1_mean` breaks tied county predictions before residual ascending FIPS, alongside exact analytical equal-tie averaging (`tie_averaged_ch`) and ascending/descending FIPS sensitivity diagnostics.
- To measure what the fitted tree adds beyond its tiebreaker, **`Prior W1 Mean Only`** (ranking solely by the identical observed-history mean `hist_w1_mean`) is evaluated directly alongside `ml_tree_ablation.csv`.
- Fixed random seeds do **not** guarantee identical tree splits across `scikit-learn` versions; the committed ML numbers are generated and pinned against `requirements-reference.txt` (`scikit-learn==1.8.0`), and version sensitivity (`1.7.2` vs. `1.8.0`) is documented explicitly.

### Deterministic Online Selection via Hedge and Expert-Tie Auditing

These datasets do not observe food-bank actions and their consequences, so the study evaluates full-information ranking policies rather than reinforcement learning. **Hedge** maintains multiplicative weights over six causal base policies (`Expanding All-4-Weeks`, `Expanding W1 Only`, `Expanding Gamma-1 Robust`, `Expanding CVaR-50%`, `Last 3 First Weeks`, `Expanding Log-W1`) with uniform initial weights $p_a^{(1)} = 1/6$ and post-outcome updates $p_a^{(t+1)} \propto p_a^{(t)} \exp(\eta r_a^{(t)})$ ($\eta = 2.0$, observed monthly fractional coverage $r_a^{(t)} \in [0, 1]$, withheld on incomplete or zero-total targets).

Because multiple experts share identical historical picks and therefore identical weights on many months, `select_hedge_top_expert()` separates **expert-weight ties** from **county-cutoff ties** using a single equality tolerance (`1e-12`) and an explicit configurable priority order (`HEDGE_DEFAULT_EXPERTS`):
- Logs `n_top_experts`, `n_distinct_top_lists`, `expert_split_tie` (`n_distinct_top_lists > 1`), `chosen_expert`, and `mean_top_expert_ch` (equal average across tied leading experts, reported separately from the 6-expert expected `Weighted Avg diagnostic`).
- `evaluate_hedge_priority_orders()` enumerates all **720 fixed priority orders** across the six experts to quantify tie-order sensitivity directly.
- **Hedge Weighted Vote** (top-$k$ counties ranked by summed weights of selecting experts, breaking ties by `prior_w1_mean`) is retained as a separate deterministic strategy.
