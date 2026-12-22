# Methods

This document explains how raw 15-minute outage records become SNAP-relative weekly tables, how each decision rule is formulated and solved in Gurobi, how chronological evaluation and common missing-data rules prevent leakage, and how paired sensitivity, cross-week controls, normalization trade-offs, monthly ML, and online Hedge selection are evaluated.

---

## 1. Study Geography and Single-Day SNAP Clock

### Why New Hampshire, Rhode Island, and Vermont

Most U.S. states stagger regular monthly SNAP deposits across 10 to 28 days of the month based on case numbers or surnames. Testing whether outages cluster around issuance in a staggered state would require estimating caseload shares by issuance day.

New Hampshire (regular issuance on the **5th**), Rhode Island (**1st**), and Vermont (**1st**) each issue regular monthly SNAP benefits on a **single statewide date** (USDA Monthly Issuance Schedule). All three states sit in Eastern Time (`America/New_York`) and share New England weather regimes. For **2019–2022**, ORNL's published state-level coverage supplement (`coverage_history.csv`) reports minimum and maximum utility coverage values ranging from **87% to 100%** across these three states; that supplement stops in 2022 and does not establish coverage for 2023–2025, nor can state-level annual summaries verify that a specific county feed operated at a given hour.

### Pandemic Emergency Allotments and Window Scope

During the COVID-19 pandemic, states issued supplemental emergency allotments on separate schedules outside regular issuance dates; federal emergency allotments ended after February 2023, returning regular-only issuance in March 2023 (e.g., Rhode Island DHS return-to-regular notice). Accordingly, the study reports two distinct windows:
- **Two-year regular-only window (`2023-10` through `2025-09`):** 24 monthly cycles wholly after pandemic emergency allotments ended.
- **Six-year longitudinal window (`2019-10` through `2025-09`):** 72 monthly cycles enabling five expanding annual rolling tests (`FY2021`–`FY2025`) while explicitly noting that 2019–early 2023 overlapped pandemic emergency supplements.

USDA FY 2022 Table B.16 7-day redemption shares (NH 46.4%, RI 44.8%, VT 58.4%, U.S. 56.3%) provide motivating context for examining the first week after regular issuance; those state-level FY 2022 figures are never extrapolated to specific counties or years and never enter any calculation.

### Exact 28-Day SNAP-Relative Calendar

Every monthly cycle $m$ is anchored to the regular statewide issuance date using a common analysis clock:

1. **Cycle start:** 6:00 a.m. local Eastern time (`anchor = 6`) on the 5th of month $m$ in New Hampshire and the 1st of month $m$ in Rhode Island and Vermont. New Hampshire's DHHS program guide (Form 800a, p. 5) documents 6:00 a.m. availability; applying 6:00 a.m. Eastern across all three states provides a uniform analysis clock.
2. **Exact 168-hour weeks:** Each localized cycle start is converted to UTC before slicing into four consecutive windows of exactly 168 elapsed hours (672 fifteen-minute slots each):
   - Week 1: hours $[0, 168)$
   - Week 2: hours $[168, 336)$
   - Week 3: hours $[336, 504)$
   - Week 4: hours $[504, 672)$
   Converting to UTC before adding elapsed hours keeps every week exactly 168 hours long across Daylight Saving Time transitions.
3. **Remainder days discarded:** Days after hour 672 (day 28) until the next month's issuance date are excluded so all four weeks have identical duration. By construction, Week 1 accounts for **exactly 25% of elapsed cycle time**.
4. **Anchor sensitivity check:** The pipeline builds a parallel midnight-anchored panel (`anchor = 0`, 12:00 a.m. Eastern) and checks explicitly via cycle-set intersection whether both clocks share identical matched county-cycles.

### Outage Burden Unit and Missingness Policy

For county $i$, cycle $m$, and week $w \in \{1, 2, 3, 4\}$, reported outage burden is discrete **recorded electric customer-hours**:

```text
W_{i,m,w} = sum_{t in window(i,m,w)} 0.25 * C_{i,t}
```

where $C_{i,t} \ge 0$ is the numeric electric customer count without power in 15-minute snapshot $t$.

One consistent missing-data policy applies across timing, optimization, supervised ML, and online learning:
- **Distinct missingness categories:** Following the EAGLE-I data descriptor (Brelsford et al., 2024, p. 6), absent timestamps, explicit blank counts (`customers_out` empty), numeric zeros (`0`), and weeks with zero numeric readings are kept distinct. A missing observation cannot establish zero outages; summing visible snapshots measures recorded burden, not complete service history.
- **No outcome zero-imputation:** Missing timestamps and empty weeks are never filled with zero. Weeks with `week_n == 0` stay `NaN`; recorded numeric zeros (`week_n > 0`, `week_ch == 0.0`) remain `0.0`.
- **Matched four-week timing requirement:** Timing summaries include county-cycles (`matched4 = True`) with at least one numeric reading in all four weeks (reported as **matched**, not fully covered; 18 matched six-year county-weeks contain exactly one numeric reading). Both full-panel and matched-cycle snapshot totals are reported separately.
- **Event-level slot auditing:** For the largest Week-1 storm events (including Providence, RI July 2025), `prepare.py` logs `numeric_slots`, `blank_slots`, `absent_slots`, longest absent/blank runs with bracketing counts, and longest repeated peak runs into `data/reference/storm_week_slot_audit.csv`. Readings are never interpolated, forward-filled, capped, or rescaled by $672 / n$.
- **Timestamp alignment:** Across 2019–2025, four timestamps in November 2020 and March 2023 fired one minute late (`:16`, `:31`, `:46`) with zero slot collisions. `prepare.py` validates jitter $\le 1$ minute (raising `ValueError` otherwise), floors to the 15-minute slot, and validates zero duplicate `(fips, time)` keys.

---

## 2. Exploratory Timing Metrics and Retrospective Cohort

### First-Week Concentration ($R_i$)

For county $i$ across its matched cycles $\mathcal{M}_i$:

```text
R_i = 100 * ( sum_{m in M_i} W_{i,m,1} ) / ( sum_{m in M_i} sum_{w=1..4} W_{i,m,w} )
```

Because Week 1 is one-fourth of the 28-day window, **25%** is the **equal-elapsed-time reference**. To separate single-storm severity from recurrence, we compute:
1. **Leave-one-cycle-out (LOO) minimum share (`lowest_pct`):** Recompute $R_i$ after omitting each cycle $m$ in turn.
2. **First-week largest count (`w1_largest`):** Count matched cycles where Week 1 strictly exceeds Weeks 2, 3, and 4.
3. **72-hour and midnight-anchor checks:** Repeat on the first 72 hours of each week (`matched72 = True`) and on the midnight anchor (`anchor = 0`).

### Retrospective Food-Insecurity Screen

The 15-county screened cohort consists of counties whose published 2023 County Health Rankings all-age food-insecurity rate (`v139_rawvalue * 100`) is **strictly above their state's benchmark** (`NH > 10.7%`, `RI > 12.3%`, `VT > 12.2%`). Two counties (`Merrimack, NH` at 10.7% and `Washington, VT` at 12.2%) equal their state benchmark and belong to the **at-or-below** group (14 counties).

Because the March 2026 supplemental release contains modeled 2023 estimates published after the FY2021–FY2025 outage folds, the 15-county group is a **retrospective cohort** (not a real-time 2020 screen and not a county SNAP participation rate). Chronological separation ("unseen") applies strictly to the future outage records conditional on this fixed cohort. Cross-county rank correlations (Spearman $\rho$ and Mann–Whitney $U$) are treated as **descriptive** with exploratory nominal $p$-values because $N = 29$ is small and neighboring counties share storms. Per-1,000-account intensity is reported both cumulatively (`w1_ch_per_1k`) and averaged per matched cycle (`w1_ch_per_1k_per_cycle`) because matched counts range from 59 to 72.

---

## 3. Operations Research Problem and Exact Gurobi MILPs

### Decision Setup

Before each evaluation period, a policy selects a fixed subset $S \subseteq \mathcal{I}$ of $|S| = k$ distinct eligible counties ($k = 3$ primary; $k \in \{1..5\}$ capacity sweep) using **only strictly prior training cycles**. On scored evaluation months $\mathcal{M}_{\text{test}}$, pooled coverage is:

```text
Coverage(S) = 100 * ( sum_{m in M_test} sum_{i in S} W_{i,m,1} )
                    / ( sum_{m in M_test} sum_{i in I} W_{i,m,1} )
```

### Exact Gurobi MILP Formulations and Lexicographic Tie-Breaking

Every robust optimization rule in `src/snap_outage/optimization.py` is formulated as a Mixed-Integer Linear Program (MILP) and solved to **0.0% relative gap (`MIPGap = 0.0`, `IntFeasTol = 1e-9`)** in **Gurobi (`gurobipy`)**.

To guarantee deterministic, input-order-invariant solutions without perturbing returned objective values:
1. Input columns are sorted strictly by ascending 5-digit FIPS code and validated for finiteness, nonnegativity, non-emptiness, and valid $k$.
2. Gurobi solves the **unperturbed** primary MILP to obtain primary optimum $z^*$.
3. A sequential lexicographic pass constrains the primary objective within $\max(|z^*|, 1) \times 10^{-9}$ of $z^*$ and tests fixing $x_i = 1$ in ascending FIPS order when optimal feasibility is preserved.
4. Returned objective values are recomputed directly from the selected counties' unperturbed monthly totals (including the exact fractional quantile formula for odd-length CVaR).

#### 1. Generalized $\Gamma$-Robust MILP ($\Gamma \in \{0, 1, 2, 3\}$)
Selects $S$ ($|S|=k$) maximizing total first-week training burden after deleting that subset's $\Gamma$ largest combined monthly totals. Taking the LP dual of the inner adversarial deletion yields:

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

Note the operational meaning: maximizing lower-tail coverage rewards steady performance in quiet months; an agency focused on minimizing uncovered burden during severe storms would specify a different upper-tail loss objective.

#### 3. Minimax Relative Regret MILP
Let $y_m^* = \max_{|S|=k} \sum_{i \in S} W_{i,m,1}$ denote month $m$'s hindsight top-$k$ ceiling. Minimizes the worst monthly fractional shortfall $R$ over all months with $y_m^* > 0$:

```text
minimize_{x, R >= 0}   R
subject to:
    sum_i x_i = k
    R + (1 / y_m^*) * sum_i W_{i,m,1} x_i >= 1    for every month m with y_m^* > 0
    x_i in {0, 1}
```

#### 4. Additional Ranking Rules and Hindsight Ceiling
- **All four weeks:** $\sum_{m} \sum_{w=1}^4 W_{i,m,w}$.
- **Hybrid 50/50 shrinkage:** $0.5 \sum_m W_{i,m,1} + 0.5 \sum_m (W_{i,m,\text{all}} / 4)$, which gives Week 1 an effective weight of 62.5% and each of Weeks 2–4 a weight of 12.5%.
- **Log-dampened W1:** $\sum_m \log(1 + W_{i,m,1})$.
- **Median monthly W1:** $\text{median}_m(W_{i,m,1})$.
- **Ex-post Fixed Oracle:** Hindsight top-$k$ fixed list on the evaluation window.

---

## 4. Chronological Splits, Calendar Accounting, and Experimental Designs

### Strict Temporal Separation and Calendar Accounting

In `split_history_with_audit()`, every fold derives expected monthly calendars directly from `pd.period_range(start, end, freq="M")`, drops training cycles lacking any complete 4-week reading and evaluation cycles lacking any county's Week-1 reading, logs every excluded month and missing FIPS, and verifies programmatically that the final UTC timestamp of the last training week is $\le$ the earliest UTC timestamp of the first scored evaluation week (enforcing a September separation buffer because NH's September 5 cycle runs into October 3, overlapping RI/VT's October 1 start).

- **FY2025 (10-month training history):** Trains on Nov 2023 – Aug 2024 (10 complete cycles; Oct 2023 excluded because Essex VT lacks weeks 2–3), evaluates on Oct 2024 – Sep 2025 (12 scored months).
- **Five-year expanding rolling backtest (FY2021–FY2025):** Each fiscal year `Y` trains on all complete 4-week cycles from `2019-10` through `(Y-1)-08` and evaluates on `(Y-1)-10` through `Y-09`. Across 60 scheduled months, **59 months are scored** for the 15-county screened cohort (omitting February 2021, where Caledonia, VT had zero numeric Week-1 readings) and **52 months are scored** for the 29-county unscreened cohort (omitting 8 incomplete months).

### Annual Win Accounting
Deployable rules frequently select identical trios and tie on annual coverage. Rather than crediting the first column via `idxmax()`, `annual_win_stats()` identifies all deployable rules within `1e-9` of each year's maximum and reports three metrics separately: `years_co_best` (tie-inclusive wins), `years_outright_best` (sole wins), and `years_split_credit` ($1 / m_y$ credit when $m_y$ rules tie, summing strictly to 5.0 across the five years), alongside `n_distinct_shortlists` per year.

### Paired Month-Deletion Sensitivity
Comparing each rule's standalone LOO minimum can pair different omitted months. `paired_month_deletion_sensitivity()` computes the exact paired difference (`First week only` minus `All four weeks`, in percentage points) on the same remaining months under three procedures:
1. **Evaluation-month deletion (`delete_test`, 59 runs):** Hold the five annual shortlists fixed; omit each scored test month one at a time.
2. **Training-month deletion (`delete_train`, 48 runs):** Omit each historical training month from every fold containing it, reselect both lists, and evaluate on all 59 fixed test months.
3. **Joint deletion (`delete_both`, 72 runs):** Omit each month in the 2019–2025 calendar from both training and evaluation wherever present and reselect.

### Cross-Week Negative Controls and 4×4 Prediction Matrix
To test whether historical Week 1 carries timing-specific information beyond general outage volume or single-week variance, `cross_week_prediction_matrix()` holds dates, candidates, and $k=3$ fixed while ranking by historical `Week 1`, `All four weeks`, `Week 2`, `Week 3`, `Week 4`, `Weeks 2–4 combined`, and static `2022 MCC` account counts. It evaluates (a) all 7 predictors on all 59 scored future Week-1 months and (b) the full **4×4 cross-week matrix** predicting future Weeks 1, 2, 3, and 4 on the exact same **51 common complete-4-week test months**.

### Normalization Cross-Evaluation and Common-Calendar Screening
- **Normalization cross-evaluation:** `normalization_cross_evaluation()` trains every rule on raw customer-hours AND on **customer-hours per 1,000 modeled 2022 accounts** (`MCC.csv`), then scores every resulting annual list on **both** raw customer-hours and summed county rates—separating how normalization changes county selection from how it changes the scoring denominator.
- **Common-calendar screening comparison:** `common_calendar_screening_comparison()` restricts both the 15-county screened and 29-county unscreened cohorts to the identical 29-county complete calendar (52 scored months) and scores both shortlists on all 29 counties and on the 15-county subgroup.

---

## 5. Monthly Machine Learning and Online Learning (Hedge)

### Causal Feature Grid Without Outcome Zero-Filling

In `run_expanding_ml_and_online_learning()`, all 60 scheduled months (`2020-10`–`2025-09`) are retained on the original monthly calendar grid so lags never shift across dropped rows:
- Week-1 features stop at $t - 1$ (finished by day 12 of month $t - 1$). All-4-week features stop at $t - 2$ (preventing NH spillover into month $t$).
- Missing historical readings are never replaced with zero: `prev_w1` carries forward the latest observed prior reading alongside explicit availability features (`prev_w1_missing`, `last3_w1_n_obs`); `hist_w1_log_mean` averages $\log(1 + W)$ over observed readings only; missing same-calendar-month history falls back to observed historical mean.
- A single target eligibility mask (`complete_target = w1_panel.notna().all(axis=1)`) marks February 2021 (`Caledonia, VT` missing Week 1) as `outcome_eligible = False`. At decision time, every model still issues predictions from prior data; once outcome availability is observed, scoring, future supervised training labels, and Hedge weight updates are withheld for incomplete targets.

### Target Scales and Tie-Breaking Audit

Because shallow trees assign identical predicted values to every county in the same leaf, `rank_with_tie_audit()` evaluates four supervised models (`DecisionTreeRegressor`, `Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`) under **both $\log(1+y)$ and raw $y$ targets**, predeclaring `prior_w1_mean` (expanding historical Week-1 mean, with ascending FIPS only for residual ties) as the primary deployable secondary key, while logging:
- Exact analytical **tie-averaged coverage**: $\sum_{i : \hat{y}_i > c} y_i + r \cdot \overline{y}_{\hat{y}_i = c}$, where $c$ is the $k$-th score and $r$ is the number of remaining slots in the tied group (no random simulation).
- Sensitivity across `prior_w1_mean`, `tie_averaged`, `ascending_fips`, and `descending_fips` (diagnostic only), plus `n_split_ties`, median cutoff tie-group size, and state slot counts (NH/RI/VT).

### Deterministic Online Selection via Hedge

These datasets do not observe food-bank actions and their consequences, so the study evaluates full-information ranking policies rather than reinforcement learning. **Hedge** maintains multiplicative weights over six causal base policies (`Expanding All-4-Weeks`, `Expanding W1 Only`, `Expanding Gamma-1 Robust`, `Expanding CVaR-50%`, `Last 3 First Weeks`, `Expanding Log-W1`):
1. Initialize $p_a^{(1)} = 1/6$.
2. Before month $t$, issue two distinct deterministic shortlists: **Hedge Top-Expert** (the highest-weight expert's 3 counties) and **Hedge Weighted Vote** (top-3 counties ranked by summed weights of selecting experts, breaking ties by `prior_w1_mean`). Because both rules are deterministic rather than randomized sampling from $p^{(t)}$, the study also reports the expected **Weighted Expert Average diagnostic** $\sum_a p_a^{(t)} y_a^{(t)}$.
3. After month $t$ completes (only when `outcome_eligible = True` and total burden $> 0$), compute each expert's observed monthly fractional coverage $r_a^{(t)} \in [0, 1]$ and update $p_a^{(t+1)} \propto p_a^{(t)} \exp(\eta r_a^{(t)})$ with $\eta = 2.0$. Because the reward weights every month equally while pooled coverage weights heavy storm months proportionally, both **pooled** and **mean monthly** coverage are reported alongside the signed difference `delta_vs_best_expert_pp`.
