# Does SNAP Issuance Timing Improve Power Outage Preparedness in Food-Insecure Communities?

**A Multi-Year Operations Research, Exact Robust Optimization, Online Learning, and Metric-Geometry Clustering Study Across New Hampshire, Rhode Island, and Vermont (2019–2025)**

---

## Abstract

Households receiving Supplemental Nutrition Assistance Program (SNAP) benefits redeem a large share of monthly grocery benefits during the first seven days after issuance—averaging 46.4% in New Hampshire, 44.8% in Rhode Island, and 58.4% in Vermont (USDA FY 2022). Using 1,173,130 verified 15-minute county outage snapshots from Oak Ridge National Laboratory's EAGLE-I v4 archive paired with County Health Rankings (2023 Map the Meal Gap) food-insecurity estimates and ORNL Modeled Customer Counts (`MCC.csv`), this study evaluates whether SNAP-calendar timing improves geographic prioritization for county power-outage preparedness reviews across 29 New England counties that share single-day statewide SNAP issuance dates.

We first reproduce and audit the 24-cycle baseline window (October 2023 – September 2025; 685 matched county-cycles), confirming that (a) only two of 15 higher-food-insecurity counties (Carroll and Belknap, NH) exceed the 25% equal-time benchmark after every single-month omission, and (b) on the FY2025 test year ($k=3$), ranking by all four weeks (61.4%) outperforms $\Gamma=1$ robust optimization (58.4%) and first-week-only ranking (41.8%), while omitting July 2025 reverses the winner to first-week-only (57.7%). Extending the analysis to six full years (October 2019 – September 2025; 2,045 matched cycles) and running an expanding-window five-year rolling backtest (FY2021–FY2025, 60 unseen months) using exact Mixed-Integer Linear Programs (Gurobi / HiGHS, 0% optimality gap) yields four primary conclusions:

1. **Timing concentration is storm-driven, not structurally correlated with food insecurity:** Over six years, New Hampshire reverts from 39.9% to 25.4% first-week share, Rhode Island rises to 39.3% (driven partly by August 2020), four of 15 higher-food-insecurity counties remain strictly above 25% under leave-one-month-out (Providence RI, Carroll NH, Bennington VT, Belknap NH), and rank correlation between food insecurity and first-week share is near zero ($\rho = 0.03, p = 0.87$).
2. **Optimal OR algorithm choice depends critically on objective scale and screening:** Under absolute customer-hours across five unseen test years, `First week only` and `Hybrid 50/50 shrinkage` lead at **45.1%** pooled coverage (vs. **40.3%** for `All four weeks` and **33.9%** for $\Gamma=1$ robust optimization). When normalized per 1,000 modeled electric customers (`MCC.csv`), **`All four weeks`, `Log-dampened W1`, and `Median monthly W1` tie at 48.4% across all five test years** with less than one-third the annual volatility ($\sigma = 4.0\%$ vs. $14.0\%$). Across all 29 unscreened counties, **$\Gamma=1$ robust optimization ranks #1 overall (27.3%)**.
3. **Online learning tracks the best expert while supervised ML lags:** Across 60 unseen months, supervised regression models (Decision Tree 31.1%, Random Forest 29.0%, Gradient Boosting 27.7%, Ridge 27.4%) consistently underperform simple cumulative rules (45.7%), whereas **Hedge multiplicative-weights online learning** achieves **45.0%** coverage—within 0.67 percentage points of the best hindsight expert without assuming synthetic rewards.
4. **County outage-timing archetypes are highly sensitive to clustering geometry:** Exact global $k$-Medoids MILPs across six observed Severity, Consistency, Concentration, and Food-Insecurity indicators yield an Adjusted Rand Index of only **0.07** between standard Euclidean and decorrelated Mahalanobis inner products, exposing substantial metric fragility in naive vulnerability typologies.

---

## 1. Introduction & Motivation

Power outages disrupt household refrigeration, retail point-of-sale infrastructure, and local food distribution networks. Economics research has documented strong within-month grocery purchasing cycles tied directly to SNAP benefit issuance dates (Hastings & Washington, 2010; Goldin, Homonoff, & Meckel, 2022). USDA Food and Nutrition Service redemption audits (FY 2022, Table B.16) confirm that roughly half of monthly SNAP benefits are spent within the first seven days after deposit: 46.4% in New Hampshire, 44.8% in Rhode Island, and 58.4% in Vermont (56.3% nationally).

Existing power-outage vulnerability studies using EAGLE-I (Do et al., 2023; Abdelmalak et al., 2023; Ma et al., 2025) typically aggregate outage histories into annual or multi-year scalar totals and compare them statically against social vulnerability indices. Conversely, disaster food-bank operations research models often depend on unverified assumptions about facility capacities, household food spoilage volumes, or monetary intervention benefits.

This paper bridges SNAP calendar economics and infrastructure Operations Research using **strictly observed public data and zero fabricated operational parameters**:
- **RQ1 (Timing Exposure):** Do food-insecure counties experience disproportionate electric outage burden during the first seven days following regular SNAP issuance, and how sensitive are those patterns to single extreme storms, 72-hour windows, midnight vs. 6 a.m. anchors, and multi-year horizons?
- **RQ2 (Operations Research Prioritization):** Can exact robust optimization MILPs (generalized $\Gamma$-robustness, lower-tail CVaR, minimax relative regret, and bias-variance shrinkage) select priority counties more reliably than traditional all-week or naive first-week rankings across multiple unseen test years and under per-customer size normalization?
- **RQ3 (Dynamic Prediction & Online Learning):** Does monthly dynamic updating via supervised machine learning or zero-assumption online learning (Hedge) outperform fixed annual shortlists?
- **RQ4 (County Archetype Geometry):** How do exact globally optimal $k$-Medoids county archetypes distinguishing *severity* from *consistency* shift across Euclidean, Mahalanobis, Manhattan, and Cosine geometries?

---

## 2. Data, Provenance, and Study Clock Design

### 2.1 Primary Public Sources

Three official public sources drive every calculation (complete URLs and MD5 checksums in [sources.md](sources.md)):

1. **EAGLE-I v4 Electricity Outages (ORNL, 2019–2025):** County-level 15-minute electric customer outage snapshots (`fips_code`, `run_start_time` in UTC, `customers_out` or `sum` in 2023). Every annual CSV from 2019 through 2025 (8.45 GB total) was streamed directly from Figshare v4 and verified against published MD5 hashes. Official ORNL Modeled Customer Counts (`MCC.csv`, all 29 counties) provide the denominator for per-1,000-customer rate normalization. ORNL `coverage_history.csv` verifies that utility coverage in NH (87–99%), RI (98–99%), and VT (97–100%) stabilized starting in 2019, motivating October 2019 as the clean longitudinal start date.
2. **County Health Rankings & Roadmaps (March 2026 Supplement):** Measure 139 (`v139_rawvalue` $\times 100$) provides Feeding America's 2023 modeled county food-insecurity rate and state benchmarks (`NH: 10.7%`, `RI: 12.3%`, `VT: 12.2%`), identifying **15 of 29 counties** strictly above their respective state benchmark.
3. **USDA Regular Monthly SNAP Issuance Schedule:** New Hampshire issues regular monthly benefits on the **5th** (documented at 6:00 a.m. in NH DHHS Form 800a); Rhode Island and Vermont issue on the **1st**. Choosing single-day statewide issuance states avoids guessing how households distribute across staggered multi-day schedules.

### 2.2 SNAP-Relative Clock, Units, and Data Quality Discipline

- **Clock alignment:** Each monthly cycle $m$ starts at `anchor = 6` (6:00 a.m. `America/New_York`, localized first then converted to UTC) on the state's issuance day. Weeks $w \in \{1,2,3,4\}$ span **exact 168 elapsed UTC hours** (672 fifteen-minute slots each), remaining exact across Daylight Saving Time transitions. Days beyond day 28 are discarded so all four weeks have identical duration. A parallel `anchor = 0` (midnight Eastern) dataset tests clock sensitivity.
- **Unit of burden:** Discrete reported customer-hours:
  $$W_{i,m,w} = \sum_{t \in \mathcal{T}_{i,m,w}} 0.25 \, C_{i,t}$$
  where $C_{i,t} \ge 0$ is the observed count of electric customers without power in snapshot $t$.
- **Missingness & jitter discipline:** Missing EAGLE-I timestamps may reflect either zero outages or reporting gaps (Brelsford et al., 2024); unreported windows remain `NaN` and are never imputed as zero. Four documented timestamps in November 2020 and March 2023 fired 1 minute past the quarter-hour (`:16`, `:31`, `:46`) with zero slot collisions and are snapped strictly via $\le 1$-minute floor checks.
- **Strict non-speculation rule:** Neither spoiled food quantities, affected SNAP household counts, nor intervention dollar savings are estimated.

---

## 3. Mathematical Formulations

Let $\mathcal{I}$ denote the set of eligible counties ($|\mathcal{I}| = 15$ screened, or $29$ unscreened), $\mathcal{M}_{\text{train}}$ the set of $M$ strictly prior completed training cycles, and $k \in \{1,\dots,5\}$ the planning capacity (focal $k=3$). Let $W_{i,m,1}$ denote county $i$'s observed first-week burden in cycle $m$, and $W_{i,m,\text{all}} = \sum_{w=1}^4 W_{i,m,w}$.

### 3.1 Generalized $\Gamma$-Robustness MILP (Multi-Storm Deletion)

The baseline study's Algorithm C (`Omit largest month`) maximizes total first-week burden after deleting the subset's single largest monthly total ($\Gamma = 1$). We generalize this to an arbitrary storm-deletion budget $\Gamma \in \{0, 1, \dots, M-1\}$:

$$\max_{x \in \{0,1\}^{|\mathcal{I}|} : \sum_i x_i = k} \left[ \sum_{m \in \mathcal{M}_{\text{train}}} \sum_{i \in \mathcal{I}} W_{i,m,1} x_i \;-\; \max_{\substack{d \in [0,1]^M \\ \sum_m d_m \le \Gamma}} \sum_{m \in \mathcal{M}_{\text{train}}} d_m \left(\sum_{i \in \mathcal{I}} W_{i,m,1} x_i\right) \right]$$

By strong LP duality of the inner maximization over $d$, introducing dual variables $\theta \ge 0$ and $u_m \ge 0$ yields an exact single-level MILP solved to **0.0% MIP gap** in Gurobi or HiGHS:

$$\max_{x, \theta, u} \;\; \sum_{m=1}^M \sum_{i \in \mathcal{I}} W_{i,m,1} x_i - \Gamma \theta - \sum_{m=1}^M u_m$$
$$\text{s.t.} \quad \sum_{i \in \mathcal{I}} x_i = k, \qquad \theta + u_m \ge \sum_{i \in \mathcal{I}} W_{i,m,1} x_i \;\;\forall m, \qquad x_i \in \{0,1\},\; \theta, u_m \ge 0.$$

Special cases: $\Gamma = 0$ recovers `First week only`; $\Gamma = 1$ recovers `Omit largest month` identically while scaling polynomially in $M$ and $|\mathcal{I}|$.

### 3.2 Lower-Tail CVaR-$\alpha$ Coverage MILP

To reward *consistent* protection across non-storm months rather than extreme-storm volume, we apply the exact Rockafellar–Uryasev linear formulation maximizing the mean of the worst $\alpha$-fraction of monthly first-week burdens ($\alpha = 0.50$):

$$\max_{x, \eta, v \ge 0} \;\; \eta - \frac{1}{\alpha M} \sum_{m=1}^M v_m \quad \text{s.t.} \quad \sum_{i \in \mathcal{I}} x_i = k, \quad v_m \ge \eta - \sum_{i \in \mathcal{I}} W_{i,m,1} x_i \;\;\forall m.$$

### 3.3 Minimax Relative Regret MILP

Let $y_m^* = \max_{|S|=k} \sum_{i \in S} W_{i,m,1}$ denote month $m$'s ex-post top-$k$ ceiling. Minimax relative regret chooses a single fixed shortlist minimizing the worst monthly proportional shortfall:

$$\min_{x \in \{0,1\}^{|\mathcal{I}|}, R \ge 0} \;\; R \quad \text{s.t.} \quad \sum_{i \in \mathcal{I}} x_i = k, \quad R + \frac{1}{y_m^*} \sum_{i \in \mathcal{I}} W_{i,m,1} x_i \ge 1 \;\;\forall m \text{ with } y_m^* > 0.$$

### 3.4 Bias–Variance Shrinkage Frontier & Rate Normalization

Because four weeks provide $4\times$ the observation window of one week, `All four weeks` reduces storm-sampling variance at the cost of ignoring calendar phase. We test the convex shrinkage family:
$$S_i(\lambda) = \sum_{m \in \mathcal{M}_{\text{train}}} \left[ \lambda W_{i,m,1} + (1 - \lambda)\frac{W_{i,m,\text{all}}}{4} \right], \qquad \lambda \in [0, 1],$$
plus log-dampened ($\sum_m \log(1+W_{i,m,1})$) and median-monthly rules. Every optimization model is evaluated both on raw customer-hours and on **ORNL MCC rate-normalized hours** $\widetilde{W}_{i,m,w} = W_{i,m,w} / (\text{MCC}_i / 1000)$.

### 3.5 Online Learning (Hedge) & Exact MILP $k$-Medoids Clustering

- **Hedge Online Learning:** Over a pool of $A=6$ transparent causal policies, pre-observation weights $p_a^{(t)}$ select a monthly shortlist, observe realized fractional coverage $r_a^{(t)} \in [0,1]$, and update $p_a^{(t+1)} \propto p_a^{(t)} \exp(\eta r_a^{(t)})$ ($\eta = 2.0$).
- **Exact Global $k$-Medoids MILP:** Given a symmetric $N \times N$ dissimilarity matrix $D$ induced by standardized Euclidean, Mahalanobis ($\Sigma^{-1}$), Manhattan ($L_1$), or Cosine geometry across six purely observed county features, we solve:
  $$\min_{y \in \{0,1\}^N, z \in [0,1]^{N \times N}} \sum_{i=1}^N \sum_{j=1}^N D_{ij} z_{ij} \quad \text{s.t.} \quad \sum_{j=1}^N y_j = K,\;\; \sum_{j=1}^N z_{ij} = 1\;\forall i,\;\; z_{ij} \le y_j\;\forall i,j.$$

---

## 4. Empirical & Computational Results

### 4.1 Phase 2: SNAP-Relative Timing Concentration (2-Year Baseline vs. 6-Year Panel)

All baseline 2-year calculations reproduce cell-for-cell (685 matched county-cycles; 418,373 snapshots):
- **Baseline 2-year state shares:** NH = **39.9%** (20.1% without April 2024), RI = **26.2%** (26.3% without April 2024; 12.8% without July 2025), VT = **23.2%** (11.6% without April 2024). Seven of 15 above-state-FI counties exceed 25%, but only **Carroll, NH (69.0%, LOO min 35.4%, W1 largest in 4/24 cycles)** and **Belknap, NH (51.8%, LOO min 28.2%, W1 largest in 8/24 cycles)** remain above 25% across every single-cycle omission.
- **Longitudinal 6-year state shares (2,045 matched cycles; 1,173,130 snapshots):** NH reverts to **25.4%** (19.1% without April 2024), VT stays at **23.1%** (19.8% without April 2024), and RI rises to **39.3%** (22.2% without August 2020's Tropical Storm Isaias). Four of 15 above-state-FI counties stay strictly above 25% after every single-month omission across 72 cycles: **Providence, RI (55.7%, LOO min 33.4%)**, **Carroll, NH (44.9%, LOO min 29.5%)**, **Bennington, VT (37.6%, LOO min 32.1%)**, and **Belknap, NH (34.5%, LOO min 25.9%)**.
- **Non-parametric association tests:** Across all 29 counties over six years, first-week share has no statistically meaningful rank correlation with food insecurity ($\rho = +0.031, p = 0.875$; Mann–Whitney above vs. below state benchmark $p = 0.266$), and pooled week-1 win frequency is **24.5%**—essentially indistinguishable from the 25% uniform null. However, per-1,000-customer first-week outage burden exhibits a positive rank association with food insecurity ($\rho = +0.306, p = 0.107$), reflecting higher per-customer outage exposure in rural counties (e.g., Carroll NH: 57,763 ch/1k; Essex VT: 45,758 ch/1k; Windham VT: 44,742 ch/1k vs. Chittenden VT: 1,657 ch/1k).
- **Sensitivity checks:** Both the **72-hour window** check (607 matched 2-year cycles; Strafford, Carroll, and Belknap NH stay above 25% LOO) and the **midnight-anchor (`anchor=0`)** check confirm that top county ordering is structurally stable (median absolute shift $< 1$ pp; the exact same 4 counties stay above 25% LOO over 6 years).

### 4.2 Phase 3: Operations Research Benchmarks (FY2025 Baseline & 5-Year Rolling Backtest)

- **Exact baseline FY2025 verification ($k=3$, 10 training cycles Nov 2023 – Aug 2024, 12 test cycles Oct 2024 – Sep 2025, Sep 2024 buffer):**
  - `All four weeks` (Carroll NH, Providence RI, Strafford NH): **61.4%** (49.1% excl. July 2025).
  - `Omit largest month` ($\Gamma=1$ MILP: Carroll NH, Grafton NH, Providence RI): **58.4%** (44.8% excl. July 2025).
  - `First week only` (Carroll NH, Belknap NH, Strafford NH): **41.8%** (**57.7%** excl. July 2025 — reversing the winner because Providence recorded 186,989.5 customer-hours in July 2025 alone).
  - Ex-post fixed Oracle ceiling for FY2025: **69.6%** (Providence RI, Carroll NH, Belknap NH).
- **Five-Year Expanding Rolling Backtest (FY2021–FY2025; 60 unseen months; strict 1-month buffers):**
  - **Absolute customer-hours (15 screened counties):** `First week only` and `Hybrid 50/50 shrinkage` lead at **45.1%** pooled 60-month coverage (**43.2%** worst-case LOO-month), outperforming `Log-dampened W1` (**43.5%**), `Minimax relative regret` (**41.8%**), `All four weeks` (**40.3%**), $\Gamma=2$ (**37.8%**), $\Gamma=1$ (**33.9%**), and `CVaR-50%` (**28.5%**), against an Ex-post Oracle ceiling of **61.3%**. Critically, in FY2025 with 48 training cycles instead of 10, `First week only`, `Omit largest month`, and `Hybrid 50/50` all select the exact Oracle trio (**69.6%**).
  - **Per-1,000-customer rate normalization (`MCC.csv`, 15 screened counties):** Removing volume dominance flips the hierarchy cleanly: **`All four weeks`, `Log-dampened W1`, and `Median monthly W1` tie for #1 at 48.4% pooled coverage**, winning **all 5 of 5 test years** with tiny inter-annual standard deviation ($\sigma = 4.0\%$, worst year **42.1%**), while `First week only` drops to **44.0%** ($\sigma = 14.0\%$, worst year **17.4%**).
  - **Unscreened all-29-county benchmark (5-year rolling):** Removing the retrospective food-insecurity screen elevates **`Omit largest month` ($\Gamma=1$ MILP) to #1 overall (27.3% pooled, 26.0% LOO-min)**, beating `Median monthly W1` (25.4%), $\Gamma=2$ (24.2%), `All four weeks` (22.8%), and `First week only` (21.0%).

### 4.3 Phase 4: Dynamic Monthly ML vs. Online Learning (Hedge)

- **Baseline 12-month ML reproduction:** `Last three first weeks` (**55.7%**, 41.7% excl. July 2025, 5 strict monthly wins) outperforms `DecisionTreeRegressor` (**53.1%**, 38.1% excl. July 2025, 1 win, 6 ties).
- **60-month expanding benchmark (Oct 2020 – Sep 2025):** Every supervised ML model trained on short-term causal lags and calendar seasonality underperforms cumulative historical ranking: `Decision Tree` (**31.1%**), `Random Forest` (**29.0%**), `Gradient Boosting` (**27.7%**), and `Ridge (log1p)` (**27.4%**) lag far behind `Expanding W1 Only` (**45.7%**) and `Expanding All-4-Weeks` (**40.6%**). Because severe New England outage months behave largely like rare exogenous weather shocks, short-horizon supervised regressors overfit recent storms.
- **Online Learning (Hedge):** Without assuming synthetic intervention payoffs, Hedge learns over six transparent OR policies purely from realized monthly coverage and achieves **45.0%** (`Top-Expert` 45.02%, `Consensus` 44.97%; LOO-min 43.15%)—within **0.67 percentage points** of the best fixed hindsight expert while automatically shifting weight as multi-year history stabilizes.

### 4.4 Phase 5: Exact Global $k$-Medoids Clustering Across Non-Euclidean Geometries

Solving exact global $k$-Medoids MILPs ($k=4$, 0% gap) on all 29 counties' 6-year observed profiles reveals extreme sensitivity to inner-product choice:
- **Pairwise Adjusted Rand Index:** Euclidean vs. Mahalanobis = **0.07**; Mahalanobis vs. Manhattan = **0.14**; Mahalanobis vs. Cosine = **0.08**; Euclidean vs. Cosine = **0.42**; Manhattan vs. Cosine = **0.68**.
- **Mahalanobis archetypes ($k=4$):**
  1. *Extreme Coastal Storm Concentration* (exemplar **Providence, RI**; 2 counties: Providence & Kent RI): mean W1 share **48.0%**, Gini **0.90**, food insecurity **11.6%**.
  2. *High-Intensity Rural Outage Burden* (exemplar **Windsor, VT**; 10 counties, 7 above state FI): mean per-1k burden **25,807 ch/1k**, W1 win rate **26.5%**, mean FI **12.1%**.
  3. *Moderate Mixed Exposure* (exemplar **Washington, VT**; 8 counties, 5 above state FI): mean W1 share **27.1%**, per-1k burden **12,495 ch/1k**, mean FI **12.3%**.
  4. *Low-Exposure Urban/Suburban Baseline* (exemplar **Hillsborough, NH**; 9 counties, only 2 above state FI): mean W1 share **19.7%**, per-1k burden **5,927 ch/1k**, Gini **0.77**.

---

## 5. Limitations & Threats to Validity

1. **Commercial & industrial accounts:** EAGLE-I records electric accounts across all sectors; customer-hours cannot be equated to residential SNAP households.
2. **Unobserved reporting gaps:** Missing quarter-hour observations cannot distinguish confirmed zeros from utility scraper outages; restricting comparisons to matched 4-week windows catches completely empty weeks, though partial-week dropout remains possible.
3. **Retrospective modeled food-insecurity screen:** Feeding America's Map the Meal Gap (CHR 2023) is model-derived from Census/BLS indicators and released retrospectively; unscreened 29-county evaluations are reported alongside screened results.
4. **Spatial storm correlation:** Multi-county New England snowstorms and tropical storms correlate outcomes across counties within a single cycle; hence evaluation emphasizes leave-one-month-out and multi-year rolling backtests rather than treating county-cycles as i.i.d. trials.
5. **No causal claim:** Observed first-week outage shares measure *calendar coincidence*, not a causal effect of SNAP issuance on grid reliability.

---

## 6. Conclusion

Does SNAP issuance timing improve power-outage preparedness prioritization? **Only conditionally—and the condition is fundamentally an Operations Research insight.** Over a short 10-month horizon, pure first-week ranking is vulnerable to storm-sampling noise and single-month reversals; over a multi-year 48-month horizon, SNAP-week history and shrinkage rules improve raw customer-hour coverage, while **size-normalized per-customer planning strongly favors lower-variance rules (`All four weeks`, `Log-dampened W1`, `Median monthly W1`)**. Meanwhile, **online learning (Hedge)** reliably tracks the best rule without speculative reward assumptions, supervised short-lag ML consistently overfits storm noise, and **non-Euclidean exact MILP clustering** proves that county risk typologies depend heavily on decorrelating collinear timing metrics via the Mahalanobis inner product.

---

## References

- Abdelmalak, M., et al. (2023). Quantitative resilience-based assessment framework using EAGLE-I power outage data. *IEEE Access*, 11, 7682–7697.
- Ágoston, K. C., & E.-Nagy, M. (2023). Mixed integer linear programming formulation for K-means clustering problem. *Central European Journal of Operations Research*, 31, 619–637.
- Brelsford, C., Tennille, S., Myers, A., Chinthavali, S., Tansakul, V., Denman, M., Coletti, M., Grant, J., Lee, S., Allen, K., Johnson, E., Huihui, J., Hamaker, A., Newby, S., Medlen, K., Maguire, D., & Bhaduri, B. (2024). A dataset of recorded electricity outages by United States county 2014–2022. *Scientific Data*, 11, 271. https://doi.org/10.1038/s41597-024-03095-5
- County Health Rankings & Roadmaps. (2026). *March 2026 Supplemental Analytic Dataset & Codebook (Measure 139: Food Insecurity, Feeding America Map the Meal Gap 2023)*. University of Wisconsin Population Health Institute.
- Do, V., McBrien, H., Flores, N. M., Northrop, A. J., Schlegelmilch, J., Kiang, M. V., & Casey, J. A. (2023). Spatiotemporal distribution of power outages with climate events and social vulnerability in the USA. *Nature Communications*, 14, 2470.
- Goldin, J., Homonoff, T., & Meckel, K. (2022). Issuance and incidence: SNAP benefit cycles and grocery prices. *American Economic Journal: Economic Policy*, 14(1), 152–178. (NBER Working Paper 28221).
- Hastings, J., & Washington, E. (2010). The first of the month effect: Consumer behavior and store responses. *American Economic Journal: Economic Policy*, 2(2), 142–162.
- Ma, J., Li, B., Omitaomu, O. A., & Mostafavi, A. (2025). Establishing nationwide power system vulnerability index across US counties using interpretable machine learning. *Applied Energy*, 397, 126360.
- Rockafellar, R. T., & Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21–42.
- USDA Food and Nutrition Service. (2024). *Benefit Redemption Patterns in the Supplemental Nutrition Assistance Program in Fiscal Year 2022 (Appendices A–E, Table B.16)*.
- USDA Food and Nutrition Service. (2025). *SNAP Monthly Issuance Schedule — All States*.
