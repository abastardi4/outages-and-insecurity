# Methods

This document explains every step of the study—how raw 15-minute outage records become SNAP-relative weekly tables, how each optimization rule is formulated and solved in Gurobi, how future evaluation avoids temporal leakage, and how monthly machine learning and online learning are tested.

---

## 1. Study Geography and Single-Day SNAP Clock

### Why New Hampshire, Rhode Island, and Vermont

Most U.S. states stagger SNAP benefit deposits across 10 to 28 days of the month based on case numbers or last names. Testing whether outages cluster around issuance in a staggered state would require guessing how many households receive benefits on each day.

New Hampshire (issuance on the **5th**), Rhode Island (**1st**), and Vermont (**1st**) each issue regular monthly SNAP benefits on a **single statewide date** (USDA Monthly Issuance Schedule). All three states sit in Eastern Time (`America/New_York`), share New England weather regimes, and maintained **87%–100% EAGLE-I utility coverage** from 2019 through 2025. Studying these 29 counties lets every calculation use exact calendar windows without estimating caseload timing.

### Exact 28-Day SNAP-Relative Calendar

Instead of calendar months or Monday–Sunday weeks, every cycle $m$ is anchored to the state's issuance date:

1. **Cycle start:** 6:00 a.m. local Eastern time (`anchor = 6`) on the 5th of month $m$ in New Hampshire and the 1st of month $m$ in Rhode Island and Vermont. New Hampshire's DHHS program guide (Form 800a, p. 5) documents 6:00 a.m. benefit availability; applying the same morning cutoff across all three states keeps the clock consistent.
2. **Exact 168-hour weeks:** Each localized cycle start is converted to UTC before slicing into four consecutive windows of exactly 168 elapsed hours (672 fifteen-minute slots each):
   - Week 1: hours $[0, 168)$
   - Week 2: hours $[168, 336)$
   - Week 3: hours $[336, 504)$
   - Week 4: hours $[504, 672)$
   Converting to UTC before adding elapsed hours keeps every week exactly 168 hours long even across spring-forward and fall-back Daylight Saving Time transitions.
3. **Remainder days discarded:** Days between hour 672 (day 28) and the next month's issuance date are excluded so all four weeks have identical length. By construction, Week 1 represents **exactly 25%** of the observed 28-day cycle.
4. **Anchor sensitivity check:** To verify that the 6:00 a.m. choice does not drive conclusions, the full pipeline also builds a parallel midnight-anchored panel (`anchor = 0`, 12:00 a.m. Eastern).

### Outage Burden Unit and Missingness Rules

For county $i$, cycle $m$, and week $w \in \{1, 2, 3, 4\}$, reported outage burden is discrete **customer-hours**:

```text
W_{i,m,w} = sum_{t in window(i,m,w)} 0.25 * C_{i,t}
```

where $C_{i,t} \ge 0$ is the recorded electric customer count without power in 15-minute snapshot $t$. For example, 1,000 customers out across 20 quarter-hour snapshots (5 hours) equals 5,000 customer-hours.

Two strict data-integrity rules apply:
- **No zero imputation:** As the EAGLE-I data paper (Brelsford et al., 2024) notes, an absent timestamp can mean either zero outages or a utility scraping failure. Missing timestamps are never filled with zero. A week with zero numeric readings remains `NaN`, and explicit blank rows (`customers_out` empty) are counted separately in `blank_rows`.
- **Matched four-week requirement:** Timing comparisons include only county-cycles (`matched4 = True`) that have at least one numeric reading in all four weeks. The shorter 72-hour check (`matched72 = True`) requires at least one numeric reading in the first 72 hours of all four weeks.
- **Timestamp alignment:** Across the 7-year archive (2019–2025), four timestamps in November 2020 and March 2023 fired exactly one minute late (`:16`, `:31`, `:46`) with zero collisions against adjacent 15-minute slots. `prepare.py` asserts jitter $\le 1$ minute, snaps to the 15-minute slot, and asserts zero duplicate `(fips, time)` keys.

---

## 2. Exploratory Timing Metrics (Phase 2)

### First-Week Concentration ($R_i$)

For county $i$ across its matched cycles $\mathcal{M}_i$:

```text
R_i = 100 * ( sum_{m in M_i} W_{i,m,1} ) / ( sum_{m in M_i} sum_{w=1..4} W_{i,m,w} )
```

Because Week 1 is one-fourth of the 28-day cycle, **25%** is the equal-time reference. Values above 25% indicate higher recorded burden during the first week; they do not imply that SNAP issuance caused outages.

### Severity vs. Consistency

A single severe storm can push $R_i$ far above 25% even if Week 1 is quiet in almost every other month. To separate **severity** from **consistency**, we report three complementary diagnostics for every county:

1. **Leave-one-month-out (LOO) minimum share:** Drop each cycle $m$ one at a time, recompute $R_i$ on the remaining cycles, and record the minimum value (`lowest_pct`) and which cycle caused it (`omitted_cycle`). A county stays robustly above the equal-time benchmark only if `lowest_pct > 25%`.
2. **First-week win count (`w1_largest`):** Count how many matched cycles had Week 1 strictly larger than each of Weeks 2, 3, and 4. A massive storm counts as only one win on this frequency measure.
3. **Window and clock checks:** Repeat the timing analysis on (a) only the first **72 hours** of each week (matching weekdays across weeks 1–4) and (b) the **midnight anchor** (`anchor = 0`).

### Retrospective Food-Insecurity Screen

Following the baseline design, higher-food-insecurity counties are defined transparently as those whose published 2023 County Health Rankings food-insecurity rate (`v139_rawvalue * 100`) is **strictly above their own state's rate** (`NH > 10.7%`, `RI > 12.3%`, `VT > 12.2%`). This selects **15 of 29 counties** without multiplying unrelated percentage estimates by electric customer counts. Because the 2023 rates were published retrospectively in March 2026 and are modeled estimates, every core optimization test is also repeated across **all 29 counties without the food-insecurity screen**.

---

## 3. Operations Research Problem and Exact Gurobi MILPs (Phase 3)

### Decision Setup

Suppose a regional food-assistance network has capacity to conduct detailed power-outage preparedness reviews in $k$ counties (focal capacity $k = 3$; sensitivity tested for $k \in \{1, 2, 3, 4, 5\}$) before an upcoming evaluation year. Each decision rule chooses a fixed subset $S \subseteq \mathcal{I}$ of size $|S| = k$ using **only strictly prior training cycles**.

Performance on the held-out evaluation cycles $\mathcal{M}_{\text{test}}$ is measured by **first-week coverage**:

```text
Coverage(S) = 100 * ( sum_{m in M_test} sum_{i in S} W_{i,m,1} )
                    / ( sum_{m in M_test} sum_{i in I} W_{i,m,1} )
```

Every rule is evaluated on the exact same test months and the exact same denominator.

### Baseline Rules (Exact Reproduction of the Study Design)

1. **All four weeks (Traditional ranking):** Select the $k$ counties with the largest total training burden across all four weeks, $\sum_{m \in \mathcal{M}_{\text{train}}} \sum_{w=1}^4 W_{i,m,w}$.
2. **First week only (SNAP-specific ranking):** Select the $k$ counties with the largest total training first-week burden, $\sum_{m \in \mathcal{M}_{\text{train}}} W_{i,m,1}$.
3. **Omit largest month ($\Gamma = 1$ Robust Optimization):** Choose the subset $S$ ($|S| = k$) whose combined first-week burden remains largest even after deleting that subset's single largest monthly total:

```text
max_{S : |S| = k}  [ sum_{m} sum_{i in S} W_{i,m,1}  -  max_{m} ( sum_{i in S} W_{i,m,1} ) ]
```

Intuitively, a subset that only looks good because one massive storm hit all three counties in one month loses that entire storm month under the inner $\max_m$.

### Exact Gurobi MILP Generalization

With 15 counties and $k = 3$, there are only $\binom{15}{3} = 455$ subsets, so brute-force enumeration works. For larger $k$, more counties, or multi-storm deletion ($\Gamma \ge 2$), brute force explodes combinatorially. We formulate the generalized **$\Gamma$-robust problem**—deleting up to $\Gamma \in \{0, 1, 2, 3\}$ worst months simultaneously—as an exact **Mixed-Integer Linear Program (MILP)** solved to **0.0% optimality gap** in **Gurobi** (`gurobipy`, with an identical exact SciPy HiGHS fallback):

Let $x_i \in \{0, 1\}$ indicate whether county $i$ is selected, and let $y_m(x) = \sum_i W_{i,m,1} x_i$ be the subset's total first-week burden in training month $m$. The adversary deletes up to $\Gamma$ months:

```text
max_{d in [0,1]^M : sum_m d_m <= Gamma}  sum_m d_m * y_m(x)
```

Taking the LP dual of this inner maximization introduces continuous variables $\theta \ge 0$ and $u_m \ge 0$ ($m = 1, \dots, M$), yielding a single exact linear MILP:

```text
maximize_{x, theta, u}   sum_m sum_i W_{i,m,1} x_i  -  Gamma * theta  -  sum_m u_m

subject to:
    sum_i x_i = k
    theta + u_m >= sum_i W_{i,m,1} x_i    for every training month m = 1..M
    x_i in {0, 1}                          for every county i
    theta >= 0,  u_m >= 0
```

At optimality, $\Gamma \theta + \sum_m u_m$ equals the exact sum of the $\Gamma$ largest monthly totals of subset $S$. Setting $\Gamma = 0$ reproduces `First week only`; setting $\Gamma = 1$ reproduces `Omit largest month` identically. Automated unit tests in `tests/test_optimization.py` prove that Gurobi, HiGHS, and exhaustive brute-force enumeration match to $10^{-9}$ across every $k \in \{1..5\}$ and $\Gamma \in \{0..3\}$.

### Additional OR Comparators Solved in Gurobi

To understand *why* simple vs. robust methods win or lose across different storm regimes, `src/snap_outage/optimization.py` also evaluates:
- **CVaR-50% Lower Tail MILP:** Exact Rockafellar–Uryasev linear formulation maximizing the average monthly burden across the *worst 50%* of training months ($\max_{x, \eta, v \ge 0} \eta - \frac{1}{0.5 M}\sum_m v_m$ s.t. $v_m \ge \eta - \sum_i W_{i,m,1} x_i$). Tests whether prioritizing consistent quiet-month exposure helps or hurts total coverage.
- **Minimax Relative Regret MILP:** Minimizes the worst monthly fractional shortfall $R \ge 1 - \frac{\sum_i W_{i,m,1} x_i}{y_m^*}$ relative to each training month's ex-post top-$k$ ceiling $y_m^*$.
- **Hybrid 50/50 Shrinkage, Log-Dampened W1, and Median Monthly W1:** Simple variance-reducing scores testing smooth storm dampening ($\sum_m \log(1 + W_{i,m,1})$) and convex combinations of week-1 and all-4-week history.
- **Ex-Post Fixed Oracle:** The hindsight top-$k$ counties on the test period, providing the theoretical ceiling for any fixed list.

### Size Normalization (ORNL `MCC.csv`)

A large county like Providence, RI (242,599 modeled electric customers) naturally generates far more raw customer-hours than Carroll, NH (26,009) or Essex, VT (2,162). To isolate outage intensity from county population size without inventing denominators, we repeat the full five-year rolling benchmark using **customer-hours per 1,000 modeled customers** from ORNL's official `MCC.csv` file (`W_{i,m,w} / (MCC_i / 1000)`).

---

## 4. Chronological Splits and Anti-Leakage Guards

### Baseline Two-Year Split (FY2025)
- **Training:** November 2023 – August 2024 (10 common training cycles). October 2023 is excluded because Essex County, VT lacks readings in weeks 2 and 3.
- **Separation buffer:** September 2024 is omitted from training because New Hampshire's September cycle starts September 5 and runs 28 days into October 3, which would overlap Rhode Island and Vermont's October 1 evaluation start.
- **Testing:** October 2024 – September 2025 (12 evaluation cycles).

`split_history()` asserts programmatically that the final UTC timestamp of the last training week is $\le$ the earliest UTC timestamp of the first test cycle, raising a `ValueError` on any overlap.

### Expanding Five-Year Rolling Split (FY2021–FY2025)
Using the six-year panel (October 2019 – September 2025), we run five consecutive annual out-of-sample tests (`FY2021`, `FY2022`, `FY2023`, `FY2024`, `FY2025`). For each test year $Y$ (cycles `(Y-1)-10` through `Y-09`), every model trains only on strictly prior completed 4-week cycles up through `(Y-1)-08`, keeping the exact September separation buffer every single year.

---

## 5. Monthly Machine Learning and Online Learning (Phase 4)

### Baseline 12-Month ML Experiment
Reproduces the PDF's Step 9 comparison on FY2025: each month $t$, predict next month's $\log(1 + W_{i,t,1})$ using three prior first-week features (`previous`, `last_three`, `largest` from cycles $t-3, t-2, t-1$), train a shallow `DecisionTreeRegressor(max_depth=2, min_samples_leaf=10, random_state=0)` on February–August 2024 (105 county-month rows across 7 target months), and compare its monthly top-3 list against simply ranking by `last_three`.

### Expanded 60-Month Causal ML Benchmark (Oct 2020 – Sep 2025)
To overcome the 7-month training bottleneck, we run an expanding-window monthly test across 60 unseen months using strictly causal features:
- Week-1 features use cycles up to $t-1$ (finished by day 12 of month $t-1$, strictly before month $t$ starts).
- All-4-week features stop at cycle $t-2$ so NH's 28-day window never leaks into month $t$.
- Features include recent 3-month sums/peaks, expanding historical means/medians/log-means, same-calendar-month historical averages, and $\sin/\cos$ month encoding.
- Models compared: `DecisionTreeRegressor`, `Ridge`, `RandomForestRegressor`, and `GradientBoostingRegressor` (all fitted on $\log(1+y)$ and evaluated on raw customer-hours).

### Online Learning via Hedge (Multiplicative Weights)
Following Step 10 of the project plan, reinforcement learning is deliberately excluded because historical food-bank intervention logs and reward functions do not exist. Instead, we implement **Hedge** over six transparent causal base policies (`Expanding All-4-Weeks`, `Expanding W1 Only`, `Expanding Gamma-1 Robust`, `Expanding CVaR-50%`, `Last 3 First Weeks`, `Expanding Log-W1`):
1. Start with uniform weights $p_a^{(1)} = 1/6$.
2. Before month $t$, pick a shortlist using current weights (either following the highest-weight expert or taking the top-$k$ weighted county vote).
3. After month $t$ completes, compute each expert's purely observed fractional coverage $r_a^{(t)} \in [0, 1]$ and update:
   ```text
   p_a^{(t+1)}  proportional to  p_a^{(t)} * exp(eta * r_a^{(t)})   (eta = 2.0)
   ```
Zero synthetic rewards or cost assumptions enter the update.

---

## 6. Solver Provenance

Every MILP in `src/snap_outage/optimization.py` calls **Gurobi (`gurobipy 14.0.0`)** with `MIPGap = 0.0` whenever `gurobipy` is active, and falls back to SciPy's exact HiGHS solver (`mip_rel_gap = 0.0`) otherwise. Because every MILP in this study has 30–102 variables, `gurobipy` solves all instances to exact global optimality locally even off-campus; connecting to Virginia Tech's floating license server (`TOKENSERVER=gurobi.software.vt.edu` via `GRB_LICENSE_FILE` while on VT Wi-Fi or VT VPN) removes the 2,000-variable size limit for larger multi-state expansions.
