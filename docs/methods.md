# Methods

This document explains how raw 15-minute outage records become SNAP-relative weekly tables, how each decision rule is formulated and solved in Gurobi, how chronological evaluation prevents temporal leakage, and how monthly machine learning and online learning are tested.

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
   Converting to UTC before adding elapsed hours keeps every week exactly 168 hours long across spring-forward and fall-back Daylight Saving Time transitions.
3. **Remainder days discarded:** Days between hour 672 (day 28) and the next month's issuance date are excluded so all four weeks have identical duration. By construction, Week 1 represents **exactly 25%** of the observed 28-day cycle.
4. **Anchor sensitivity check:** To test whether the 6:00 a.m. start affects conclusions, the pipeline also builds a parallel midnight-anchored panel (`anchor = 0`, 12:00 a.m. Eastern).

### Outage Burden Unit and Missingness Rules

For county $i$, cycle $m$, and week $w \in \{1, 2, 3, 4\}$, reported outage burden is discrete **customer-hours**:

```text
W_{i,m,w} = sum_{t in window(i,m,w)} 0.25 * C_{i,t}
```

where $C_{i,t} \ge 0$ is the recorded electric customer count without power in 15-minute snapshot $t$. For example, 1,000 customers out across 20 quarter-hour snapshots (5 hours) equals 5,000 customer-hours.

Strict data-integrity rules apply throughout:
- **No zero imputation:** As the EAGLE-I data paper (Brelsford et al., 2024) notes, an absent timestamp can mean either zero outages or a utility scraping failure. Missing timestamps are never filled with zero. A week with zero numeric readings remains `NaN`, and explicit blank rows (`customers_out` empty) are counted separately in `blank_rows`.
- **Matched four-week requirement:** Timing comparisons include only county-cycles (`matched4 = True`) with at least one numeric reading in all four weeks. The 72-hour check (`matched72 = True`) requires at least one numeric reading in the first 72 hours of all four weeks.
- **Timestamp alignment:** Across the 7-year archive (2019–2025), four timestamps in November 2020 and March 2023 fired one minute late (`:16`, `:31`, `:46`) with zero collisions against adjacent 15-minute slots. `prepare.py` asserts jitter $\le 1$ minute, snaps to the 15-minute slot, and asserts zero duplicate `(fips, time)` keys.

---

## 2. Exploratory Timing Metrics

### First-Week Concentration ($R_i$)

For county $i$ across its matched cycles $\mathcal{M}_i$:

```text
R_i = 100 * ( sum_{m in M_i} W_{i,m,1} ) / ( sum_{m in M_i} sum_{w=1..4} W_{i,m,w} )
```

Because Week 1 is one-fourth of the 28-day cycle, **25%** is the equal-time reference. Values above 25% indicate higher recorded burden during the first week; they do not imply that SNAP issuance caused outages.

### Severity vs. Consistency

A single severe storm can push $R_i$ well above 25% even when Week 1 is quiet in almost every other month. Three diagnostics separate **severity** from **consistency**:

1. **Leave-one-month-out (LOO) minimum share:** Drop each cycle $m$ one at a time, recompute $R_i$ on the remaining cycles, and record the minimum value (`lowest_pct`) and the cycle that produced it (`omitted_cycle`). A county stays robustly above the equal-time benchmark only if `lowest_pct > 25%`.
2. **First-week win count (`w1_largest`):** Count how many matched cycles had Week 1 strictly larger than each of Weeks 2, 3, and 4. A single extreme storm counts as only one win on this frequency measure.
3. **Window and clock checks:** Repeat the timing analysis on (a) the first **72 hours** of each week (matching weekdays across weeks 1–4) and (b) the **midnight anchor** (`anchor = 0`).

### Food-Insecurity Screen

Higher-food-insecurity counties are defined transparently as those whose published 2023 County Health Rankings food-insecurity rate (`v139_rawvalue * 100`) is **strictly above their own state's rate** (`NH > 10.7%`, `RI > 12.3%`, `VT > 12.2%`). This selects **15 of 29 counties** without multiplying unrelated percentage estimates by electric customer counts. Because the 2023 rates were released retrospectively in March 2026 and are modeled estimates, every core optimization test is also repeated across **all 29 counties without the screen**.

---

## 3. Operations Research Problem and Exact Gurobi MILPs

### Decision Setup

Suppose a regional food-assistance organization has capacity to conduct detailed power-outage preparedness reviews in $k$ counties (focal capacity $k = 3$; sensitivity tested for $k \in \{1, 2, 3, 4, 5\}$) before an upcoming evaluation year. Each decision rule chooses a fixed subset $S \subseteq \mathcal{I}$ of size $|S| = k$ using **only strictly prior training cycles**.

Performance on held-out evaluation cycles $\mathcal{M}_{\text{test}}$ is measured by **first-week coverage**:

```text
Coverage(S) = 100 * ( sum_{m in M_test} sum_{i in S} W_{i,m,1} )
                    / ( sum_{m in M_test} sum_{i in I} W_{i,m,1} )
```

Every rule is scored on the exact same test months and denominator.

### Primary Ranking Rules

1. **All four weeks:** Select the $k$ counties with the largest total training burden across weeks 1–4, $\sum_{m \in \mathcal{M}_{\text{train}}} \sum_{w=1}^4 W_{i,m,w}$.
2. **First week only:** Select the $k$ counties with the largest total training first-week burden, $\sum_{m \in \mathcal{M}_{\text{train}}} W_{i,m,1}$.
3. **Omit largest month ($\Gamma = 1$ Robust Optimization):** Select the subset $S$ ($|S| = k$) whose combined first-week burden remains largest even after deleting that subset's single largest monthly total:

```text
max_{S : |S| = k}  [ sum_{m} sum_{i in S} W_{i,m,1}  -  max_{m} ( sum_{i in S} W_{i,m,1} ) ]
```

A subset that relies on one storm hitting all three counties simultaneously loses that entire month under the inner $\max_m$.

### Exact Gurobi MILP Formulations

Every robust optimization rule in `src/snap_outage/optimization.py` is formulated as a Mixed-Integer Linear Program (MILP) and solved to **0.0% optimality gap (`MIPGap = 0.0`)** in **Gurobi (`gurobipy`)**.

#### Generalized $\Gamma$-Robust MILP ($\Gamma \in \{0, 1, 2, 3\}$)

Let $x_i \in \{0, 1\}$ indicate whether county $i$ is selected, and let $y_m(x) = \sum_i W_{i,m,1} x_i$ be the subset's combined first-week burden in training month $m$. An adversary deleting up to $\Gamma$ months solves:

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

At optimality, $\Gamma \theta + \sum_m u_m$ equals the exact sum of the $\Gamma$ largest monthly totals of subset $S$. Setting $\Gamma = 0$ recovers `First week only`; setting $\Gamma = 1$ recovers `Omit largest month` identically while scaling to arbitrary $k$, $N$, and $\Gamma$. Automated tests in `tests/test_optimization.py` verify that Gurobi matches exhaustive brute-force enumeration to $10^{-9}$ across all $k \in \{1..5\}$ and $\Gamma \in \{0..3\}$.

#### CVaR-50% Lower-Tail MILP

Using the Rockafellar–Uryasev linear formulation, this MILP maximizes the average monthly first-week burden across the worst $\alpha = 50\%$ of training months:

```text
maximize_{x, eta, v >= 0}   eta  -  (1 / (alpha * M)) * sum_m v_m

subject to:
    sum_i x_i = k
    v_m >= eta - sum_i W_{i,m,1} x_i       for every training month m = 1..M
    x_i in {0, 1}
```

#### Minimax Relative Regret MILP

Let $y_m^* = \max_{|S|=k} \sum_{i \in S} W_{i,m,1}$ denote month $m$'s top-$k$ ceiling. Minimax relative regret chooses one fixed shortlist minimizing the worst monthly proportional shortfall $R$:

```text
minimize_{x, R >= 0}   R

subject to:
    sum_i x_i = k
    R + (1 / y_m^*) * sum_i W_{i,m,1} x_i >= 1    for every month m with y_m^* > 0
    x_i in {0, 1}
```

#### Shrinkage, Smooth Dampening, and Oracle Ceiling

Alongside the MILPs, the study evaluates three transparent comparators:
- **Hybrid 50/50 shrinkage:** Equal blend $0.5 \sum_m W_{i,m,1} + 0.5 \sum_m (W_{i,m,\text{all}} / 4)$.
- **Log-dampened W1 and Median monthly W1:** $\sum_m \log(1 + W_{i,m,1})$ and $\text{median}_m(W_{i,m,1})$.
- **Ex-Post Fixed Oracle:** Hindsight top-$k$ counties on the test period, establishing the ceiling for any fixed list.

### Size Normalization (ORNL `MCC.csv`)

Large counties like Providence, RI (242,599 modeled electric customers) naturally generate more raw customer-hours than Carroll, NH (26,009) or Essex, VT (2,162). To separate outage intensity from county size without inventing denominators, the full five-year rolling benchmark is repeated in **customer-hours per 1,000 modeled customers** using ORNL's `MCC.csv` (`W_{i,m,w} / (MCC_i / 1000)`).

---

## 4. Chronological Splits and Anti-Leakage Guards

### Two-Year Split (FY2025)
- **Training:** November 2023 – August 2024 (10 common training cycles; October 2023 is excluded because Essex County, VT lacks readings in weeks 2 and 3).
- **Separation buffer:** September 2024 is omitted from training because New Hampshire's September cycle starts September 5 and runs 28 days into October 3, which would overlap Rhode Island and Vermont's October 1 test start.
- **Testing:** October 2024 – September 2025 (12 evaluation cycles).

`split_history()` asserts programmatically that the final UTC timestamp of the last training week is $\le$ the earliest UTC timestamp of the first test cycle, raising a `ValueError` on any overlap.

### Expanding Five-Year Rolling Split (FY2021–FY2025)
Across the six-year panel (October 2019 – September 2025), five consecutive annual out-of-sample tests (`FY2021` through `FY2025`) train only on strictly prior completed 4-week cycles up through `(Y-1)-08` and evaluate on `(Y-1)-10` through `Y-09`, maintaining the exact September separation buffer every year.

---

## 5. Monthly Machine Learning and Online Learning

### FY2025 Monthly Comparison
At the start of each month $t$, predict $\log(1 + W_{i,t,1})$ using three prior first-week features (`previous`, `last_three`, `largest` from cycles $t-3, t-2, t-1$). A shallow `DecisionTreeRegressor(max_depth=2, min_samples_leaf=10, random_state=0)` trained on February–August 2024 (105 county-month rows across 7 target months) is compared on the 12 FY2025 months against ranking directly by `last_three`.

### 60-Month Expanding Causal ML Benchmark (Oct 2020 – Sep 2025)
An expanding-window monthly test evaluates four supervised models (`DecisionTreeRegressor`, `Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`) across 60 unseen months using strictly causal features:
- Week-1 features use cycles up to $t-1$ (finished by day 12 of month $t-1$, strictly before month $t$ starts).
- All-4-week features stop at cycle $t-2$ so New Hampshire's 28-day cycle never overlaps month $t$.
- Features include recent 3-month sums/peaks, expanding historical means/medians/log-means, same-calendar-month historical averages, and $\sin/\cos$ month encoding. All models fit on $\log(1+y)$ and are evaluated on raw customer-hours.

### Online Learning via Hedge (Multiplicative Weights)
Reinforcement learning is excluded because historical food-bank intervention records and reward functions do not exist. Instead, **Hedge** combines six transparent causal base policies (`Expanding All-4-Weeks`, `Expanding W1 Only`, `Expanding Gamma-1 Robust`, `Expanding CVaR-50%`, `Last 3 First Weeks`, `Expanding Log-W1`):
1. Initialize uniform weights $p_a^{(1)} = 1/6$.
2. Before month $t$, select a shortlist using current weights (following either the highest-weight expert or the top-$k$ weighted county vote).
3. After month $t$ completes, compute each expert's purely observed fractional coverage $r_a^{(t)} \in [0, 1]$ and update:
   ```text
   p_a^{(t+1)}  proportional to  p_a^{(t)} * exp(eta * r_a^{(t)})   (eta = 2.0)
   ```
Zero synthetic rewards or cost assumptions enter the update.
