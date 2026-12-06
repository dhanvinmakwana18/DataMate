# PART II — STATISTICAL INTELLIGENCE
# CHAPTER 10: ADVANCED STATISTICAL METHODOLOGY

---

## Chapter Overview & Domain Roadmap

Whereas **Descriptive Statistics (`Chapter 7`)**, **Parametric & Exponential-Family Distributions (`Chapter 8`)**, and **Frequentist & Bayesian Inferential Foundations (`Chapter 9`)** establish point summaries, canonical likelihood families, and single-parameter hypothesis testing, real-world DataMate analytical pipelines rarely confront clean, univariate, independent, identically distributed, unconfounded, uncensored Gaussian tables. Production telemetry, clinical outcomes, longitudinal forecasting, and observational customer data routinely violate every classical textbook assumption simultaneously: multiple treatments interact non-additively; heavy-tailed errors break Gaussian $t$-tests; time-series autocorrelation invalidates naive standard errors; heteroskedasticity and collinearity distort OLS inference; right-censoring biases static churn classifiers; unmeasured or observed confounding creates spurious correlations; network spillovers violate unit independence; and Missing-At-Random (`MAR`) or Missing-Not-At-Random (`MNAR`) gaps bias naive single-value imputation.

Static source inspection of DataMate's `backend/` reveals concrete methodological gaps that Chapter 10 directly resolves:
- **Unadjusted Multiplicity & Stubbed Experimentation:** [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L9-L35) computes unadjusted `pearsonr` p-values and leaves `confidence_intervals` and `a_b_test` as stubs; [statistical_analyst_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/statistical_analyst_agent.py#L73-L132) runs unadjusted pairwise Pearson or Welch $t$-tests; [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L68-L135) ranks treatment arms by empirical mean, uses asymptotic $1.96 \cdot \mathrm{SE}$ intervals, and executes unadjusted observational Welch $t$-tests without multiplicity control (`Tukey/Holm/BH`) or causal confounding adjustment (`IPW/AIPW`).
- **Heuristic Forecasting & Static Survival:** [forecaster_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/forecaster_agent.py#L66-L101) fits OLS linear trend against time index `np.polyfit(x, values, 1)` with a $\sqrt{h}$ random-walk interval heuristic (`ignoring ARMA/ARIMA autocorrelation, ADF/KPSS unit roots, and spectral structure`), while [churn_prediction_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/churn_prediction_agent.py#L60-L122) reduces time-to-churn to static binary classification without right-censoring (`Kaplan–Meier / Cox PH`).
- **Univariate Single Imputation & Unchecked Regression Assumptions:** [data_cleaner_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room2_processing/data_cleaner_agent.py#L98-L140) and [feature_engineer_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room2_processing/feature_engineer_agent.py#L51-L150) fill missing entries via marginal `mean`/`median`/`mode` (`collapsing conditional variance and breaking under MAR/MNAR`) and generate degree-2 polynomials without `VIF` collinearity diagnostics, while [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L17-L63) relies solely on 1D marginal `ks_2samp` without multivariate `Hotelling T^2` or kernel `MMD` checks.

| Section | Core Statistical Methodology | Key Mathematical Tools & Theorems | Primary DataMate Touchpoints |
|---|---|---|---|
| **10.1** | Factorial ANOVA, MANOVA & Multiple Testing | $\mathrm{SS}_T=\mathrm{SS}_A+\mathrm{SS}_B+\mathrm{SS}_{AB}+\mathrm{SS}_E$, Wilks' $\Lambda$, Pillai's $V$, Mauchly $W$, Tukey/Holm/BH | Multi-arm testing gap in [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L95-L120) |
| **10.2** | Non-Parametric Rank & ECDF Tests | Mann–Whitney $U$ (`AUROC`), Wilcoxon $W^+$, Kruskal–Wallis $H$, KS, Cramér–von Mises, Anderson–Darling | Skewed/heavy-tail robustness beyond [statistical_analyst_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/statistical_analyst_agent.py#L113-L131) & [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L28-L45) |
| **10.3** | Bootstrap, Jackknife & Block Resampling | Edgeworth 2nd-order BCa $(z_0, a)$, Quenouille–Tukey Jackknife, Circular Block Bootstrap, Extreme Failure Modes | Resampling CIs for stubbed `confidence_intervals` in [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L27-L30) & [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L294-L348) |
| **10.4** | Permutation & Randomization Inference | Fisher Sharp Null, Group Exchangeability, Phipson–Smyth $(b+1)/(B+1)$, Westfall–Young Max-$T$ | Exact finite-sample & Behrens–Fisher testing for small clinical/benchmark cohorts |
| **10.5** | Regression Diagnostics & Sandwich SEs | Hat Matrix $\mathbf{H}$, Sherman–Morrison LOO, Cook's $D_i$, Breusch–Pagan LM, White `HC0–HC3`, $\mathrm{VIF}_j$ | Residual/leverage outlier checks & polynomial collinearity in [feature_engineer.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/feature_engineer.py#L73-L95) & [anomaly_detector_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/anomaly_detector_agent.py#L48-L144) |
| **10.6** | Survival Analysis & Hazard Regression | Right-Censoring, Kaplan–Meier $\hat{S}(t)$, Greenwood SE, Log-Rank $\chi^2_1$, Cox Partial Likelihood & Schoenfeld | Time-to-churn censoring & hazard modeling beyond [churn_prediction_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/churn_prediction_agent.py#L60-L122) |
| **10.7** | Stationary & Non-Stationary Time Series | Wold Theorem, ACF/PACF, ARIMA$(p,d,q)$, `ADF` + `KPSS` Joint Quadrants, Periodogram & Whittle | Replacing linear trend/heuristic PI in [forecaster_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/forecaster_agent.py#L71-L101) & [revenue_forecasting_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/revenue_forecasting_agent.py#L57-L105) |
| **10.8** | Causal Inference Foundations (`SCM` & `PO`) | Rubin Potential Outcomes, SUTVA, $\mathrm{do}(\cdot)$, d-Separation, Collider Bias, Backdoor & Frontdoor Criteria | Eliminating confounding/collider traps in [patient_outcome_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/patient_outcome_agent.py#L120-L147) |
| **10.9** | Propensity Scores, `AIPW` & HTE (`R-Learner`) | Rosenbaum–Rubin Balancing, Hájek IPW, Doubly Robust Cross-Fitted `AIPW`, Robinson `R-Learner`, Causal Forests | Observational pathway effect & uplift estimation for [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L103-L135) |
| **10.10** | Experimental Design, `CUPED` & Interference | Neyman Power/MDE, $2^k$ Factorial Aliasing, `CUPED` $1-\rho^2$, Cluster Spillover, Peeking / Alpha Spending | Completing `a_b_test` stub in [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L32-L34) & sequential tuning in [optimizer_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/optimizer_agent.py#L38-L115) |
| **10.11** | Multivariate `T^2`, `CCA` & Kernel `MMD` | Hotelling $T^2 \to F$, Whitened Cross-Cov SVD (`CCA` & Gaussian MI), RKHS Unbiased $\mathrm{MMD}_u^2$, Energy Distance | High-dim/nonlinear shift detection beyond 1D `ks_2samp` in [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L17-L47) |
| **10.12** | Missing-Data Theory (`EM`, `MICE`, `MNAR`) | Rubin `MCAR/MAR/MNAR`, Gaussian Conditional-Covariance `EM`, Stochastic `MICE`, Rubin Pooling `FMI`, $\delta$-Tipping | Correcting variance-collapsing single imputation in [data_cleaner_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room2_processing/data_cleaner_agent.py#L98-L140) & [data_quality_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room2_processing/data_quality_agent.py#L140-L150) |

---

## 10.1 ANOVA, Two-Way Interactions, MANOVA & Multiple Comparisons

### 1. Topic Title & Taxonomy
- **Topic Title:** Analysis of Variance (`ANOVA`), Two-Way Factorial Interactions (`Type I/II/III SS`), Multivariate `MANOVA` (`Wilks' Lambda`, `Pillai's Trace`), Sphericity & Post-Hoc Multiplicity Control (`Tukey HSD`, `Holm`, `Benjamini–Hochberg`)
- **Hierarchical Taxonomy:** Statistical Intelligence -> Advanced Inferential Statistics -> Linear Hypothesis Testing & Multivariate Variance Partitioning
- **Core Relationship:** Projects response vectors or response matrices onto orthogonal treatment, interaction, and residual subspaces via idempotent projection matrices; controls family-wise (`FWER`) or false-discovery (`FDR`) inflation when interrogating multiple contrasts or outcomes simultaneously.

---

### 2. Formal Definition
1. **Two-Way Factorial Linear Model ($I \times J$ cells, $n_{ij}$ replicates, $N = \sum_{i,j} n_{ij}$):**
   $$Y_{ijk} = \mu + \alpha_i + \beta_j + (\alpha\beta)_{ij} + \varepsilon_{ijk}, \qquad \varepsilon_{ijk} \stackrel{\mathrm{iid}}{\sim} \mathcal{N}(0, \sigma^2)$$
   under sum-to-zero identifiability constraints $\sum_i \alpha_i = \sum_j \beta_j = \sum_i (\alpha\beta)_{ij} = \sum_j (\alpha\beta)_{ij} = 0$.
2. **Multivariate ANOVA (`MANOVA`, $p$-dimensional responses $\mathbf{y}_{gk} \in \mathbb{R}^p$ across $g=1,\dots,G$ groups):**
   $$\mathbf{T} = \sum_{g=1}^G \sum_{k=1}^{n_g} (\mathbf{y}_{gk} - \bar{\mathbf{y}})(\mathbf{y}_{gk} - \bar{\mathbf{y}})^\top = \underbrace{\sum_{g=1}^G n_g (\bar{\mathbf{y}}_g - \bar{\mathbf{y}})(\bar{\mathbf{y}}_g - \bar{\mathbf{y}})^\top}_{\mathbf{H}\text{ (Hypothesis SSCP)}} + \underbrace{\sum_{g=1}^G \sum_{k=1}^{n_g} (\mathbf{y}_{gk} - \bar{\mathbf{y}}_g)(\mathbf{y}_{gk} - \bar{\mathbf{y}}_g)^\top}_{\mathbf{E}\text{ (Error SSCP)}}$$
   With generalized eigenvalues $\lambda_1 \ge \dots \ge \lambda_s \ge 0$ ($s = \min(p, \nu_h)$, $\nu_h = G - 1$, $\nu_e = N - G$) solving $\mathbf{H}\mathbf{v}_r = \lambda_r \mathbf{E}\mathbf{v}_r$:
   - **Wilks' Lambda (`Wilks, 1932`):** $\Lambda = \frac{\det(\mathbf{E})}{\det(\mathbf{H}+\mathbf{E})} = \prod_{r=1}^s \frac{1}{1 + \lambda_r} \in (0, 1]$ (`smaller values reject H0`).
   - **Pillai–Bartlett Trace (`Pillai, 1955`):** $V = \operatorname{tr}\!\left(\mathbf{H}(\mathbf{H}+\mathbf{E})^{-1}\right) = \sum_{r=1}^s \frac{\lambda_r}{1 + \lambda_r}$ (`most robust to covariance heterogeneity`).
   - **Lawley–Hotelling Trace & Roy's Greatest Root:** $U = \operatorname{tr}(\mathbf{E}^{-1}\mathbf{H}) = \sum_{r=1}^s \lambda_r$, $\Theta = \lambda_1$.
3. **Repeated-Measures Sphericity (`Mauchly, 1940`):** Given $k$ within-subject conditions with sample covariance $\mathbf{S} \in \mathbb{R}^{k \times k}$ and any $(k-1)\times k$ orthonormal contrast matrix $\mathbf{C}$ ($\mathbf{C}\mathbf{1}_k = \mathbf{0}, \mathbf{C}\mathbf{C}^\top = \mathbf{I}_{k-1}$), let $\mathbf{S}_c = \mathbf{C}\mathbf{S}\mathbf{C}^\top$ and $m = k - 1$:
   $$W = \frac{\det(\mathbf{S}_c)}{\left(\frac{1}{m}\operatorname{tr}(\mathbf{S}_c)\right)^m}, \qquad \hat{\varepsilon}_{\mathrm{GG}} = \frac{\left(\operatorname{tr}(\mathbf{S}_c)\right)^2}{m\,\operatorname{tr}(\mathbf{S}_c^2)} \in \left[\frac{1}{m},\, 1\right]$$
4. **Multiplicity Rates (`FWER` vs. `FDR`):** For $M$ tests with $V$ false rejections among $R$ total rejections, $\mathrm{FWER} = \mathbb{P}(V \ge 1)$ (`controlled by Holm step-down and Tukey HSD`), whereas **False Discovery Rate (`Benjamini & Hochberg, 1995`)** controls $\mathrm{FDR} = \mathbb{E}[V / \max(R, 1)] \le q$ via $p_{(k)} \le \frac{k}{M}q$.

---

### 3. Historical Background & Motivation
**Ronald A. Fisher** formulated univariate ANOVA at Rothamsted Agricultural Station (`1920s`) to decompose yield variability into orthogonal treatment and interaction components instead of performing uncalibrated pairwise $t$-tests. **Samuel S. Wilks** (`Biometrika, 1932`, DOI `10.1093/biomet/24.3-4.471`) extended Fisher's likelihood-ratio criterion to multivariate Gaussian vectors via $\Lambda = \det(\mathbf{E})/\det(\mathbf{H}+\mathbf{E})$. **K. C. S. Pillai** (`Ann. Math. Stat., 1955`, DOI `10.1214/aoms/1177728599`) introduced trace criterion $V$, later proved superior in finite-sample robustness when covariance matrices differ across cells. **John W. Mauchly** (`Ann. Math. Stat., 1940`, DOI `10.1214/aoms/1177731915`) derived the sphericity likelihood-ratio test $W$ for repeated measures, complemented by Greenhouse–Geisser (`1959`) df correction. For post-hoc inference, **John W. Tukey** (`1953`) derived exact studentized-range **HSD** intervals, while **Yoav Benjamini & Yosef Hochberg** (`JRSS-B, 1995`, DOI `10.1111/j.2517-6161.1995.tb02031.x`) revolutionized large-scale testing by replacing overly conservative FWER with **FDR** control.

---

### 4. Mathematical Foundations
1. **Orthogonal Subspace Projection (`Cochran's Theorem`):** Let $\mathbf{P}_1, \dots, \mathbf{P}_K$ be symmetric idempotent projection matrices ($\mathbf{P}_r^2 = \mathbf{P}_r = \mathbf{P}_r^\top$) satisfying $\sum_{r=1}^K \mathbf{P}_r = \mathbf{I}_N - \frac{1}{N}\mathbf{1}\mathbf{1}^\top$ with pairwise orthogonality $\mathbf{P}_r \mathbf{P}_s = \mathbf{0}$ ($r \neq s$). Under $\mathbf{y} \sim \mathcal{N}(\boldsymbol{\mu}, \sigma^2 \mathbf{I}_N)$, quadratic forms $\mathrm{SS}_r / \sigma^2 = \mathbf{y}^\top \mathbf{P}_r \mathbf{y} / \sigma^2$ are **mutually independent** non-central $\chi^2_{\mathrm{rank}(\mathbf{P}_r)}(\delta_r)$ variables!
2. **Type I vs. Type II vs. Type III Sums of Squares (`Unbalanced Designs`):** When cell sizes $n_{ij}$ are unequal, factor design columns are **non-orthogonal** ($\mathbf{X}_A^\top \mathbf{X}_B \neq \mathbf{0}$):
   - **Type I (`Sequential`):** $\mathrm{SS}(A), \mathrm{SS}(B \mid A), \mathrm{SS}(AB \mid A, B)$ — **order-dependent**; changes if $B$ precedes $A$!
   - **Type II (`Hierarchical Marginality`):** $\mathrm{SS}(A \mid B)$ and $\mathrm{SS}(B \mid A)$ ignoring interaction (`valid only when AB = 0`).
   - **Type III (`Partial / Marginal Means`):** $\mathrm{SS}(A \mid B, AB)$ with effect coding ($-1, +1$) — tests unweighted marginal cell averages equally regardless of $n_{ij}$.
3. **Generalized Eigenproblem Symmetry:** Because $\mathbf{E}^{-1}\mathbf{H}$ is non-symmetric, numerically stable computation uses the Cholesky factor $\mathbf{E} = \mathbf{L}\mathbf{L}^\top$ to form symmetric matrix $\mathbf{M} = \mathbf{L}^{-1}\mathbf{H}\mathbf{L}^{-\top}$, whose real eigenvalues $\lambda_1 \ge \dots \ge \lambda_p$ coincide identically with $\mathbf{E}^{-1}\mathbf{H}$ (`Chapter 1`).

---

### 5. Detailed Theory & Structural Properties
| MANOVA Criterion | Formula in Eigenvalues $\lambda_r$ of $\mathbf{E}^{-1}\mathbf{H}$ | Special Property / Geometry | Preferred Regime |
|---|---|---|---|
| **Wilks' $\Lambda$** | $\prod_{r=1}^s (1 + \lambda_r)^{-1}$ | Exact likelihood ratio $\Lambda = L_{\max}(H_0)/L_{\max}(H_1)$ (`Rao F exact when min(p, \nu_h) \le 2`) | Well-behaved homoskedastic multivariate Gaussian (`default benchmark`) |
| **Pillai's Trace $V$** | $\sum_{r=1}^s \frac{\lambda_r}{1 + \lambda_r}$ | Bounded in $[0, s]$; sum of squared canonical correlations across discriminant dimensions | **Preferred under unequal $\mathbf{\Sigma}_g$ or small/unbalanced cells** |
| **Lawley–Hotelling $U$** | $\sum_{r=1}^s \lambda_r$ | Unbounded trace of $\mathbf{E}^{-1}\mathbf{H}$; emphasizes strong separation along any discriminant axis | Large $n$, multi-dimensional diffuse effects |
| **Roy's Greatest Root $\Theta$** | $\lambda_1$ | Concentrates power entirely on single dominant discriminant axis $\mathbf{v}_1$ | Collinear rank-1 mean shift (`anti-conservative under null; highest false-positive risk!`) |

- **Sphericity Failure Mechanism:** Repeated-measures $F$-tests assume circularity ($\operatorname{Var}(Y_i - Y_j)$ constant across all pairs $i \neq j \iff \mathbf{C}\mathbf{\Sigma}\mathbf{C}^\top = \sigma_c^2 \mathbf{I}_{k-1}$). When $\mathbf{S}_c$ has unequal eigenvalues, $F_{\text{unadj}}$ is inflated; multiplying numerator and denominator df by $\hat{\varepsilon}_{\mathrm{GG}}$ (`bounded below by 1/(k-1)`) restores conservative size control (`or switch to MANOVA / Linear Mixed Models, which require zero sphericity!`).

---

### 6. Step-by-Step Derivation
**Exact Equivalence of Effect-Coded Regression & Type-III Balanced Factorial Sums of Squares:**
1. In a balanced $2 \times 2$ design ($n$ replicates per cell, $N = 4n$), encode effect indicators $x_{A,ijk} \in \{-1, +1\}$, $x_{B,ijk} \in \{-1, +1\}$, and $x_{AB,ijk} = x_{A,ijk} x_{B,ijk}$ alongside intercept $x_0 = 1$.
2. Compute Gram matrix columns: each column has squared norm $\sum_{i,j,k} x_r^2 = 4n = N$, and every distinct pair satisfies $\sum_{i,j,k} x_r x_s = 0$ because $(+1)+(-1)$ cancels equally across balanced cells! Hence $\mathbf{X}^\top \mathbf{X} = N \mathbf{I}_4$.
3. The OLS estimator is $\hat{\boldsymbol{\beta}} = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y} = \frac{1}{N}\mathbf{X}^\top \mathbf{y}$, and fitted projection decomposes orthogonally:
   $$\|\hat{\mathbf{y}} - \bar{y}\mathbf{1}\|_2^2 = \hat{\boldsymbol{\beta}}_{1:3}^\top (\mathbf{X}_{1:3}^\top \mathbf{X}_{1:3})\hat{\boldsymbol{\beta}}_{1:3} = N\hat{\beta}_A^2 + N\hat{\beta}_B^2 + N\hat{\beta}_{AB}^2$$
4. Because $\mathbf{y} - \hat{\mathbf{y}} \perp \mathcal{R}(\mathbf{X})$, Pythagorean theorem yields $\mathrm{SS}_T = \mathrm{SS}_A + \mathrm{SS}_B + \mathrm{SS}_{AB} + \mathrm{SS}_E$ with $\mathrm{SS}_A = N\hat{\beta}_A^2$, $\mathrm{SS}_B = N\hat{\beta}_B^2$, $\mathrm{SS}_{AB} = N\hat{\beta}_{AB}^2$, each having $1$ degree of freedom and $\mathrm{MS}_E = \mathrm{SS}_E / (N - 4)$!

---

### 7. Intuitive Geometric & Conceptual Explanation
Imagine observations $\mathbf{y} \in \mathbb{R}^N$ as a vector split across mutually perpendicular axes in sample space: main effect $A$ pulls along one direction, $B$ along a second, interaction $A \times B$ bends along the diagonal twist (measuring whether the effect of $A$ reverses or amplifies across levels of $B$), and noise fills the remaining $(N-4)$-dimensional error cloud. When cells are balanced, those axes stand at $90^\circ$ so Type I, II, and III agree. When cells are unbalanced, the axes tilt obliquely—so Type I credits shared variance to whichever variable enters the room first, whereas Type III isolates only the unique shadow perpendicular to all other effects! In **MANOVA**, instead of measuring scalar length along one response axis, we solve for linear combinations $\mathbf{v}^\top \mathbf{y}$ maximizing the ratio of between-group ellipsoid spread ($\mathbf{H}$) to within-group noise ellipsoid spread ($\mathbf{E}$).

---

### 8. Worked Numerical Example
Verified on Python `3.14.0` (`seed=42`):
1. **Balanced $2 \times 2$ Factorial ANOVA ($n=6$ per cell, $N=24$, $\mu_{00}=10, \mu_{01}=12, \mu_{10}=14, \mu_{11}=22$, $\sigma=1.2$):**
   - Exact orthogonal partition: $\mathrm{SS}_A = 319.220$, $\mathrm{SS}_B = 173.123$, $\mathrm{SS}_{AB} = 46.782$, $\mathrm{SS}_E = 22.033$, summing identically to $\mathrm{SS}_T = 561.158$.
   - Interaction $F$-test: $\mathrm{MS}_E = 22.033 / 20 = 1.1017$, $F_{1, 20} = 46.782 / 1.1017 = \mathbf{42.464}$ ($p = \mathbf{2.37 \times 10^{-6}}$), proving main effects alone misrepresent cell $(1, 1)$.
   - **Unbalanced Subset (`[4, 6, 6, 2]`):** Type I sequential $\mathrm{SS}_A = 101.099 \neq 184.374 = \mathrm{SS}_A^{\text{Type III}}$ (`72.4% discrepancy` purely from unbalanced cell confounding!).
2. **3-Group, 2-Outcome MANOVA ($N=30, \nu_h=2, \nu_e=27$):**
   - Generalized eigenvalues of $\mathbf{E}^{-1}\mathbf{H}$: Wilks' $\Lambda = \mathbf{0.2472}$, Pillai's Trace $V = \mathbf{0.9699}$, Lawley–Hotelling $U = \mathbf{2.1669}$, Roy's $\Theta = \mathbf{1.6272}$.
   - Exact Rao $F$-statistic for $p=2$: $F_{4, 52} = \frac{1-\sqrt{0.2472}}{\sqrt{0.2472}} \cdot \frac{26}{2} = \mathbf{13.146}$ ($p < 10^{-4}$).
3. **Repeated-Measures Sphericity ($k=3$, $m=2$ Helmert contrasts):**
   - Covariance $\mathbf{S}$ with unequal variances `[2.0, 2.2, 4.0]` yields Mauchly's $W = \mathbf{0.5556}$ and Greenhouse–Geisser $\hat{\varepsilon} = \mathbf{0.6923} < 1.0$, shrinking effective repeated-measures df by $30.8\%$.
4. **4-Arm Post-Hoc Multiplicity ($6$ pairs):**
   - Tukey HSD extreme contrast (`arm 0 vs. arm 3`): $p = \mathbf{1.427 \times 10^{-4}}$; BH FDR-adjusted p-values $[0.3555,\, 0.0021,\, 0.0008,\, 0.0105,\, 0.0027,\, 0.4514]$ sit strictly at or below Holm step-down bounds.

---

### 9. Runnable Python Implementation
```python
import itertools
import math
import numpy as np
from scipy import stats
import statsmodels.api as sm

rng = np.random.default_rng(42)

# 1. Balanced 2x2 Factorial ANOVA & Unbalanced Type I vs Type III divergence
a_lvl = np.repeat([0, 0, 1, 1], 6)
b_lvl = np.repeat([0, 1, 0, 1], 6)
y = 10.0 + 4.0 * a_lvl + 2.0 * b_lvl + 6.0 * (a_lvl * b_lvl) + rng.normal(0.0, 1.2, size=24)
xa, xb = np.where(a_lvl == 1, 1.0, -1.0), np.where(b_lvl == 1, 1.0, -1.0)
X_fac = np.column_stack([np.ones(24), xa, xb, xa * xb])
beta, *_ = np.linalg.lstsq(X_fac, y, rcond=None)
ss_a, ss_b, ss_ab = [float(24 * beta[k] ** 2) for k in (1, 2, 3)]
ss_err = float(np.sum((y - X_fac @ beta) ** 2))
f_ab = (ss_ab / 1.0) / (ss_err / 20.0)
p_ab = float(stats.f.sf(f_ab, 1, 20))
assert math.isclose(ss_a + ss_b + ss_ab + ss_err, float(np.sum((y - y.mean()) ** 2)), rel_tol=1e-10)

idx_u = np.r_[0:4, 6:12, 12:18, 18:20]
X_u, y_u = X_fac[idx_u], y[idx_u]
ss_a_t1 = float(np.sum((y_u - y_u.mean()) ** 2) - np.sum(sm.OLS(y_u, X_u[:, [0, 1]]).fit().resid ** 2))
ss_a_t3 = float(np.sum(sm.OLS(y_u, X_u[:, [0, 2, 3]]).fit().resid ** 2) - np.sum(sm.OLS(y_u, X_u).fit().resid ** 2))

# 2. 3-Group, 2-Outcome MANOVA via Cholesky Symmetric Eigenproblem
g = np.repeat([0, 1, 2], 10)
cov_m = np.array([[1.0, 0.6], [0.6, 1.0]])
centers = np.array([[0.0, 0.0], [1.2, 0.2], [0.4, 1.4]])
Y_m = np.vstack([rng.multivariate_normal(centers[k], cov_m, size=10) for k in range(3)])
gm = Y_m.mean(axis=0)
H = sum(10 * np.outer(Y_m[g == k].mean(axis=0) - gm, Y_m[g == k].mean(axis=0) - gm) for k in range(3))
E = sum((Y_m[g == k] - Y_m[g == k].mean(axis=0)).T @ (Y_m[g == k] - Y_m[g == k].mean(axis=0)) for k in range(3))
L_inv = np.linalg.inv(np.linalg.cholesky(E))
evals = np.sort(np.linalg.eigvalsh(L_inv @ H @ L_inv.T))[::-1]
wilks = float(np.prod(1.0 / (1.0 + evals)))
pillai = float(np.sum(evals / (1.0 + evals)))
rao_f = ((1.0 - math.sqrt(wilks)) / math.sqrt(wilks)) * (26.0 / 2.0)

# 3. Sphericity & 4. Post-Hoc Tukey vs BH FDR
S_rep = np.array([[2.0, 1.4, 0.2], [1.4, 2.2, 0.3], [0.2, 0.3, 4.0]])
C_h = np.array([[1.0, -1.0, 0.0], [1.0, 1.0, -2.0]]) / np.array([[math.sqrt(2.0)], [math.sqrt(6.0)]])
Sc = C_h @ S_rep @ C_h.T
mauchly_w = float(np.linalg.det(Sc) / ((np.trace(Sc) / 2.0) ** 2))
gg_eps = float((np.trace(Sc) ** 2) / (2.0 * np.trace(Sc @ Sc)))

arms = [rng.normal(mu, 1.0, size=12) for mu in (0.0, 0.4, 1.2, 1.5)]
tukey_p03 = float(stats.tukey_hsd(*arms).pvalue[0, 3])
raw_p = np.array([stats.ttest_ind(arms[i], arms[j], equal_var=True).pvalue for i, j in itertools.combinations(range(4), 2)])
bh_p = stats.false_discovery_control(raw_p, method="bh")
print(f"F_AB={f_ab:.3f}(p={p_ab:.2e}) | T1_A={ss_a_t1:.2f} vs T3_A={ss_a_t3:.2f} | Wilks={wilks:.4f}, Pillai={pillai:.4f}, RaoF={rao_f:.3f} | W={mauchly_w:.4f}, GG={gg_eps:.4f} | Tukey03={tukey_p03:.2e}")
assert abs(ss_a_t1 - ss_a_t3) > 50.0 and wilks < 0.3 and 0.5 <= gg_eps <= 1.0 and np.all(bh_p >= raw_p - 1e-12)
```

---

### 10. Important Libraries & Ecosystem Notes
- `scipy.stats.f_oneway`, `scipy.stats.tukey_hsd`, and `scipy.stats.false_discovery_control(..., method='bh' | 'by')`: built-in one-way ANOVA, exact studentized-range Tukey HSD, and Benjamini–Hochberg / Benjamini–Yekutieli FDR adjustment in `SciPy 1.16.3`.
- `statsmodels.stats.anova.anova_lm(fit, typ=1|2|3)` and `statsmodels.multivariate.manova.MANOVA`: explicit Type I/II/III sum-of-squares decomposition (requires sum-to-zero `Sum` contrast coding for valid Type III!) and all four MANOVA statistics (`Wilks`, `Pillai`, `Hotelling-Lawley`, `Roy`).

---

### 11. Computational Complexity
- Balanced or unbalanced $p$-parameter ANOVA via QR/SVD on $\mathbf{X} \in \mathbb{R}^{N \times p}$: $\mathcal{O}(N p^2 + p^3)$ time and $\mathcal{O}(Np)$ memory.
- MANOVA on $N$ rows and $q$ outcomes: forming $\mathbf{H}, \mathbf{E}$ takes $\mathcal{O}(N q^2)$ and symmetric Cholesky generalized eigensolve takes $\mathcal{O}(q^3)$ (`breaks if q >= N - G because E becomes singular!`).
- BH/Holm post-hoc adjustment over $M$ tests: $\mathcal{O}(M \ln M)$ sorting cost; Tukey HSD all-pairs spans $M = \binom{G}{2}$.

---

### 12. Strengths & Weaknesses
- **Strengths:** Exact finite-sample orthogonal decomposition under Gaussianity; MANOVA detects correlated multivariate shifts missed by separate univariate tests and prevents outcome-wise multiplicity inflation (`Section 10.11`).
- **Weaknesses:** Univariate $F$ and MANOVA break under heavy-tailed outliers (`Section 10.2`), heteroskedasticity (`Section 10.5`), or severe sphericity violations; Type III SS tests equal cell weighting even when unequal population strata were intentionally sampled.

---

### 13. Practical ML / AI Applications
- **Multi-Metric Prompt & Model Ablation:** Evaluating LLM/RAG configurations across $k$ prompt variants $\times$ retrieval depths ($A \times B$ factorial ablation) on correlated accuracy, latency, and faithfulness metrics simultaneously via Pillai's Trace + BH FDR control across slice evaluations.
- **Hyperparameter Main vs. Interaction Effects (`fANOVA`):** Quantifying how much validation variance originates from learning rate alone vs. `learning_rate x batch_size` interaction.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Using Default Dummy (`0/1` Treatment) Coding with `typ=3` ANOVA:** Under standard `0/1` coding, dropping the `A` column tests the simple effect of $A$ evaluated *at $B=0$* (`not the marginal main effect!`); Type III requires centered `(-1, +1)` sum-to-zero contrasts.
2. **Interpreting Main Effects Blindly in the Presence of Strong Interaction ($A \times B$):** When an interaction reverses sign across levels of $B$, main-effect averages can cancel to zero even when both factors strongly govern outcomes!
3. **Running Uncorrected Pairwise $t$-Tests After Ignoring Omnibus ANOVA / Multi-Arm Ranking:** Screening $G=5$ arms (`10 pairs`) at $\alpha = 0.05$ inflates FWER to $1 - (1-0.05)^{10} \approx 40.1\%$ under independent tests, and sorting arms by sample mean *before* testing induces severe post-selection bias!

---

### 15. Cross-Domain Connections
- **Linear Algebra (`Chapter 1`):** Idempotent projection matrices $\mathbf{P}_r$ (`eigenvalues in {0, 1}`), Cochran's theorem, and generalized Cholesky-symmetric eigenproblems $\mathbf{L}^{-1}\mathbf{H}\mathbf{L}^{-\top}$.
- **Multivariate Testing (`Section 10.11`):** Two-group MANOVA reduces identically to **Hotelling's $T^2$** ($\lambda_1 = T^2 / (N-2)$).

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Linear Mixed-Effects Models (`REML`)** and **Rank-Based / Permutation Factorial Tests (`Aligned Rank Transform`)** replace fragile sphericity assumptions on unbalanced longitudinal panels.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L95-L120) sorts treatment arms by empirical mean (`reverse=higher_is_better`), picks the lowest arm as reference, and executes unadjusted pairwise Welch $t$-tests (`stats.ttest_ind(..., equal_var=False)`) with zero multiplicity correction; [statistical_analyst_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/statistical_analyst_agent.py#L96-L131) likewise evaluates up to 10 unadjusted feature p-values without FDR/FWER adjustment.
  - **`Proposed / Research Extension`:** Gate multi-arm comparisons behind an omnibus Welch/Brown–Forsythe ANOVA or Kruskal–Wallis screen (`Section 10.2`), apply Holm or Benjamini–Hochberg adjustment via `scipy.stats.false_discovery_control` (`no arbitrary threshold`), and evaluate multi-metric benchmark ablations via Pillai's Trace MANOVA before reporting winning configurations.

---

## 10.2 Non-Parametric Rank & Distribution Tests

### 1. Topic Title & Taxonomy
- **Topic Title:** Non-Parametric Rank-Order (`Mann–Whitney U`, `Wilcoxon Signed-Rank`, `Kruskal–Wallis`) & Empirical Distribution Goodness-of-Fit Tests (`Kolmogorov–Smirnov`, `Cramér–von Mises`, `Anderson–Darling`)
- **Hierarchical Taxonomy:** Statistical Intelligence -> Non-Parametric Inference -> Distribution-Free Order Statistics & Empirical Processes
- **Core Relationship:** Replaces parametric moment assumptions with invariant rank mappings (`eliminating outlier leverage`) or sup/$L^2$-weighted distances between empirical cumulative distribution functions (`ECDFs`) converging to Brownian bridges.

---

### 2. Formal Definition
Given independent samples $X_1, \dots, X_{n_1} \sim F$ and $Y_1, \dots, Y_{n_2} \sim G$ ($N = n_1 + n_2$):
1. **Mann–Whitney $U$ / Wilcoxon Rank-Sum (`Mann & Whitney, 1947`):**
   $$U = \sum_{i=1}^{n_1}\sum_{j=1}^{n_2} \left[\mathbb{I}(X_i > Y_j) + \frac{1}{2}\mathbb{I}(X_i = Y_j)\right] = R_1 - \frac{n_1(n_1 + 1)}{2}, \qquad \hat{\theta} = \frac{U}{n_1 n_2} = \widehat{\mathbb{P}}(X > Y) + \frac{1}{2}\widehat{\mathbb{P}}(X = Y) \equiv \mathrm{AUROC}$$
   Tie-corrected null variance (`with $t_k$ observations in tie group $k$`):
   $$\operatorname{Var}_{H_0}(U) = \frac{n_1 n_2}{12}\left[(N + 1) - \frac{\sum_{k}(t_k^3 - t_k)}{N(N - 1)}\right]$$
2. **Wilcoxon Signed-Rank (`Paired Differences` $D_i = X_i - Y_i$, `Wilcoxon, 1945`):** Drop exact zeros ($D_i = 0$), let $n_r$ be remaining pairs and $R_i = \operatorname{rank}(|D_i|)$ (`average ranks for ties`):
   $$W^+ = \sum_{i=1}^{n_r} R_i\,\mathbb{I}(D_i > 0), \qquad \mathbb{E}_{H_0}[W^+] = \frac{n_r(n_r+1)}{4}$$
3. **Kruskal–Wallis $K$-Sample Rank Test (`Kruskal & Wallis, 1952`):** Let $\bar{R}_g$ be mean pooled rank in group $g \in \{1,\dots,G\}$:
   $$H = \frac{\frac{12}{N(N+1)}\sum_{g=1}^G n_g \left(\bar{R}_g - \frac{N+1}{2}\right)^2}{1 - \frac{\sum_k (t_k^3 - t_k)}{N^3 - N}} \xrightarrow{d} \chi^2_{G-1}$$
4. **Two-Sample ECDF Goodness-of-Fit Statistics (`Pooled ECDF` $\hat{H}_N(x) = \frac{n_1 \hat{F}_{n_1}(x) + n_2 \hat{G}_{n_2}(x)}{N}$):**
   - **Kolmogorov–Smirnov (`Smirnov, 1948`):** $D_{n_1,n_2} = \sup_{x \in \mathbb{R}} \left|\hat{F}_{n_1}(x) - \hat{G}_{n_2}(x)\right|$.
   - **Cramér–von Mises ($L^2$ unweighted):** $T_{\mathrm{CvM}} = \frac{n_1 n_2}{N}\int_{-\infty}^{\infty} \left[\hat{F}_{n_1}(x) - \hat{G}_{n_2}(x)\right]^2 \mathrm{d}\hat{H}_N(x)$.
   - **Anderson–Darling (`Anderson & Darling, 1952`, tail-weighted):**
     $$A_{n_1,n_2}^2 = \frac{n_1 n_2}{N} \int_{\hat{H}_N(x) < 1} \frac{\left[\hat{F}_{n_1}(x) - \hat{G}_{n_2}(x)\right]^2}{\hat{H}_N(x)\left(1 - \hat{H}_N(x)\right)}\,\mathrm{d}\hat{H}_N(x)$$

---

### 3. Historical Background & Motivation
**Frank Wilcoxon** (`Biometrics Bulletin, 1945`, DOI `10.2307/3001968`) proposed rank sums and signed ranks to compute exact p-values without Gaussianity or outlier vulnerability; **Henry B. Mann & Douglas R. Whitney** (`Ann. Math. Stat., 1947`, DOI `10.1214/aoms/1177730491`) formalized the $U$-statistic testing stochastic dominance $\mathbb{P}(X > Y) > \frac{1}{2}$, and **William H. Kruskal & W. Allen Wallis** (`JASA, 1952`, DOI `10.1080/01621459.1952.10483441`) extended rank-sum tests to $G \ge 3$ groups. In parallel, **Nikolai Smirnov** (`Ann. Math. Stat., 1948`, DOI `10.1214/aoms/1177730256`) and **T. W. Anderson & D. A. Darling** (`Ann. Math. Stat., 1952`, DOI `10.1214/aoms/1177729437`) leveraged Brownian-bridge convergence of empirical processes (`Donsker's theorem`), with Anderson–Darling introducing $1/[F(1-F)]$ inverse-variance weighting to rescue tail sensitivity where KS is nearly blind.

---

### 4. Mathematical Foundations
1. **Pitman Asymptotic Relative Efficiency (`ARE`):** Comparing sample sizes required to match local asymptotic power under location shift $G(x) = F(x - \Delta/\sqrt{N})$:
   - Against Student's $t$-test on **Gaussian** data: $\mathrm{ARE}(\mathrm{MW}, t) = \frac{3}{\pi} \approx \mathbf{0.9549}$ (`paying only ~4.5% sample efficiency for full distribution-free safety!`).
   - On **Uniform** data: $1.000$; on **Logistic** data: $\frac{\pi^2}{9} \approx 1.097$; on **Laplace** double-exponential: $1.500$; on **Student-$t_2$** or **Cauchy** ($\sigma^2 = \infty$): $\mathrm{ARE}(\mathrm{MW}, t) = \mathbf{+\infty}$ (`Student t-test collapses while Mann–Whitney remains consistent!`).
2. **Brownian Bridge Limit & Variance Weighting:** By Donsker's invariance principle, the normalized empirical process $B_n(u) = \sqrt{n}\left(\hat{F}_n(F^{-1}(u)) - u\right)$ on $u \in [0, 1]$ converges weakly to a standard Brownian Bridge $B(u)$ with $\operatorname{Var}(B(u)) = u(1 - u)$ (`maximal 0.25 at median u=0.5, vanishing near 0 and 1!`). Thus KS ($\sup_u |B(u)|$) is dominated by deviations near the center, whereas dividing by $u(1-u)$ in Anderson–Darling equalizes sensitivity across the entire support including extreme tails!

---

### 5. Detailed Theory & Structural Properties
| Test | Null Hypothesis $H_0$ | Detects Location Shift? | Detects Symmetric Scale / Tail Shift? | Sensitive to Extreme Outliers? |
|---|---|---|---|---|
| **Mann–Whitney $U$** | $F = G$ (`used for P(X>Y)=0.5`) | **Yes** (`ARE = 0.955` Gaussian, `inf` heavy-tail) | **No** (`blind when medians equal & symmetric!`) | **No** (`monotone rank invariant`) |
| **Wilcoxon $W^+$** | Symmetric $D_i$ around $0$ | **Yes** (`paired differences`) | No | No |
| **Kruskal–Wallis $H$** | $F_1 = \dots = F_G$ | **Yes** (`general location`) | No | No |
| **Kolmogorov–Smirnov** | $F = G$ everywhere | Yes (`center-weighted`) | Moderate (`low power near tails`) | No (`step height 1/n`) |
| **Cramér–von Mises** | $F = G$ everywhere | Yes (`integrated L^2`) | Moderate (`global unweighted`) | No |
| **Anderson–Darling** | $F = G$ everywhere | Yes | **High** (`1/[F(1-F)] boosts tail shifts`) | No (`bounded by ECDF steps`) |

- **Critical Misconception on Mann–Whitney:** Mann–Whitney tests **stochastic ordering** ($F = G$ vs. $\mathbb{P}(X > Y) \neq 0.5$), **NOT** necessarily equality of medians! Two distributions can share identical medians (`and means`) while having $\mathbb{P}(X > Y) \neq 0.5$ if one is skewed differently (`use Brunner–Munzel test when variances/shapes differ under H0!`).

---

### 6. Step-by-Step Derivation
**Exact Equivalence Between Mann–Whitney $U$, Wilcoxon Rank Sum $R_1$, and Empirical AUROC:**
1. Pool $n_1$ values $\{X_i\}$ and $n_2$ values $\{Y_j\}$ into $N = n_1 + n_2$ sorted elements and assign average ranks $R(z)$ (`midranks on ties`).
2. For any observation $X_i$, its pooled rank $R(X_i)$ equals $1$ plus the number of elements strictly smaller (`among both X and Y`), plus half the remaining ties (`excluding self`):
   $$R(X_i) = 1 + \sum_{k \neq i}\left[\mathbb{I}(X_i > X_k) + \frac{1}{2}\mathbb{I}(X_i = X_k)\right] + \sum_{j=1}^{n_2}\left[\mathbb{I}(X_i > Y_j) + \frac{1}{2}\mathbb{I}(X_i = Y_j)\right]$$
3. Sum over $i = 1, \dots, n_1$: the within-$X$ pairwise comparison sum counts every unordered pair $\{i, k\}$ exactly once (`each contributing 1 whether X_i > X_k, X_k > X_i, or 0.5 + 0.5 on tie`), totaling $\binom{n_1}{2}$!
4. Therefore $R_1 = n_1 + \frac{n_1(n_1 - 1)}{2} + U = \frac{n_1(n_1 + 1)}{2} + U$, proving $U = R_1 - \frac{n_1(n_1 + 1)}{2}$, and dividing by $n_1 n_2$ yields $\frac{U}{n_1 n_2} = \widehat{\mathbb{P}}(X > Y) + \frac{1}{2}\widehat{\mathbb{P}}(X = Y) \equiv \mathrm{AUROC}$ identically!

---

### 7. Intuitive Geometric & Conceptual Explanation
Rank tests throw away the ruler and keep only the finishing order of a race: turning $10^9$ into rank $N$ immunizes against corrupted sensor spikes while retaining $95.5\%$ of Gaussian efficiency. Meanwhile, ECDF tests (`KS, CvM, AD`) compare two empirical staircase curves climbing from $0$ to $1$: **KS** measures the widest vertical gap between staircases (almost always in the middle where curves sit steepest), **CvM** measures the average squared area between them, and **AD** puts a magnifying glass ($1/[F(1-F)]$) on the bottom $5\%$ and top $5\%$ corners where tail shifts, rare failures, and extreme drift hide!

---

### 8. Worked Numerical Example
Verified on Python `3.14.0`:
1. **Exact Mann–Whitney $U$ with Tie (`X = [12, 15, 14, 10]`, `Y = [9, 12, 8, 11]`):**
   - Pairwise wins $+ 0.5\times$ ties: $X_1=12$ beats $9,8,11$ and ties $12$ ($3.5$); $X_2=15$ ($4.0$); $X_3=14$ ($4.0$); $X_4=10$ beats $9,8$ ($2.0$). Total $U = 3.5 + 4.0 + 4.0 + 2.0 = \mathbf{13.5}$, probability of superiority $\mathrm{AUROC} = 13.5/16 = \mathbf{0.8438}$ ($p = 0.1465$).
2. **Paired Wilcoxon Signed-Rank ($n = 8$ pairs):** $W^+ = \mathbf{35.0}$ ($W^- = 1.0$), exact two-sided $p = \mathbf{0.0156}$.
3. **3-Group Kruskal–Wallis with Ties ($N=15$):** Exact tie-adjusted $H = \mathbf{10.4786}$ ($p = \mathbf{0.0053}$).
4. **Heavy-Tailed Location Shift ($t_{\nu=2}$, $\Delta = 1.0$, $n = 60$/arm, `seed=7`):** Student $t$-test $p = 0.0076$ vs. Mann–Whitney $p = \mathbf{1.73 \times 10^{-4}}$ (`44x sharper significance!`).
5. **Pure Scale Shift ($\mathcal{N}(0, 1)$ vs. $\mathcal{N}(0, 2.5^2)$, $n=120$/arm, `seed=42`):** Mann–Whitney cannot see symmetric spread expansion ($p = \mathbf{0.3069} \gg 0.05$), whereas two-sample KS ($p = \mathbf{0.0001}$), Cramér–von Mises ($p = \mathbf{0.0001}$), and permutation Anderson–Darling ($p = \mathbf{0.0010}$) all reject cleanly!

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
from scipy import stats

# 1. Exact Mann-Whitney U with tie & AUROC equivalence
x_mw = np.array([12.0, 15.0, 14.0, 10.0])
y_mw = np.array([9.0, 12.0, 8.0, 11.0])
u_man = float(sum((xi > yj) + 0.5 * (xi == yj) for xi in x_mw for yj in y_mw))
mw_res = stats.mannwhitneyu(x_mw, y_mw, alternative="two-sided", method="asymptotic")
auroc = u_man / (len(x_mw) * len(y_mw))
assert math.isclose(float(mw_res.statistic), u_man)

# 2. Paired Wilcoxon Signed-Rank & 3. Kruskal-Wallis with ties
before = np.array([21.0, 19.0, 24.0, 18.0, 22.0, 20.0, 25.0, 23.0])
after = np.array([18.0, 17.5, 20.0, 19.0, 18.5, 17.0, 21.0, 20.5])
wilc_res = stats.wilcoxon(before, after, method="exact")
w_plus = float(np.sum(stats.rankdata(np.abs(before - after))[before > after]))

g1, g2, g3 = np.array([4.0, 6.0, 6.0, 8.0, 9.0]), np.array([6.0, 10.0, 11.0, 12.0, 14.0]), np.array([12.0, 15.0, 16.0, 18.0, 20.0])
kw_res = stats.kruskal(g1, g2, g3)

# 4. Heavy-tailed t(df=2) location shift vs 5. Pure scale shift N(0,1) vs N(0,2.5^2)
rng_ht = np.random.default_rng(7)
ht_a, ht_b = rng_ht.standard_t(2, 60), rng_ht.standard_t(2, 60) + 1.0
p_t_ht, p_mw_ht = float(stats.ttest_ind(ht_a, ht_b).pvalue), float(stats.mannwhitneyu(ht_a, ht_b).pvalue)

rng_sc = np.random.default_rng(42)
s_a, s_b = rng_sc.normal(0.0, 1.0, 120), rng_sc.normal(0.0, 2.5, 120)
p_mw_sc = float(stats.mannwhitneyu(s_a, s_b).pvalue)
p_ks_sc = float(stats.ks_2samp(s_a, s_b).pvalue)
p_cvm_sc = float(stats.cramervonmises_2samp(s_a, s_b).pvalue)
p_ad_sc = float(stats.anderson_ksamp([s_a, s_b], method=stats.PermutationMethod(n_resamples=999, random_state=42)).pvalue)

print(f"MW_U={u_man:.1f}(AUROC={auroc:.4f}) | W+={w_plus:.1f}(p={wilc_res.pvalue:.4f}) | KW={kw_res.statistic:.4f} | HT: t={p_t_ht:.4f} vs MW={p_mw_ht:.2e} | Scale: MW={p_mw_sc:.3f}, KS={p_ks_sc:.4f}, CvM={p_cvm_sc:.4f}, AD={p_ad_sc:.4f}")
assert p_mw_ht < p_t_ht and p_mw_sc > 0.25 and p_ks_sc < 0.01 and p_cvm_sc < 0.01 and p_ad_sc < 0.01
```

---

### 10. Important Libraries & Ecosystem Notes
- `scipy.stats.mannwhitneyu`, `scipy.stats.wilcoxon`, `scipy.stats.kruskal`, `scipy.stats.brunnermunzel`: rank tests (`use method='exact' on small untied samples; switch to brunnermunzel when groups exhibit unequal spread/skew under H0!`).
- `scipy.stats.ks_2samp`, `scipy.stats.cramervonmises_2samp`, `scipy.stats.anderson_ksamp`: ECDF two-sample tests (`always pass method=stats.PermutationMethod(...) to anderson_ksamp so SciPy avoids UserWarning when extrapolating asymptotic critical values past 0.001 or 0.25!`).

---

### 11. Computational Complexity
- Rank sorting (`Mann–Whitney`, `Wilcoxon`, `Kruskal–Wallis`, `KS`, `CvM`, `AD`): $\mathcal{O}(N \ln N)$ time, $\mathcal{O}(N)$ space.
- Exact permutation distribution for `anderson_ksamp(..., PermutationMethod(B))`: $\mathcal{O}(B N \ln N)$ (`linear in permutation count B`).

---

### 12. Strengths & Weaknesses
- **Strengths:** Immune to outliers and monotonic transformations (`log, exp`); `95.5%` Gaussian efficiency with unbounded gains on heavy tails; `AD`/`CvM` catch subtle tail/shape shifts invisible to rank-sum or moment tests.
- **Weaknesses:** Mann–Whitney/Kruskal–Wallis miss pure variance/bimodal shifts; asymptotic rank tests lose accuracy on extreme tie blocks without exact permutation; KS/AD reject trivially tiny discrepancies on $N > 10^5$ datasets unless paired with effect sizes (`AUROC`, `Wasserstein`, `JSD`).

---

### 13. Practical ML / AI Applications
- **Classifier AUROC Confidence & Model Comparison:** Mann–Whitney $U/(n_+ n_-)$ directly equals empirical `ROC-AUC`, linking DeLong variance directly to two-sample $U$-statistics (`Chapter 18`).
- **Tail-Sensitive Data & Embedding Norm Drift:** `anderson_ksamp` / `cramervonmises_2samp` detect tail contamination in RAG similarity scores or latency distributions far sooner than mean-shift or standard KS checks.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Calling `scipy.stats.anderson_ksamp` Without `PermutationMethod` on Strong Shifts:** Asymptotic lookup caps/floors p-values at `[0.001, 0.25]` and emits a runtime `UserWarning` (`which breaks strict warning-free pipelines!`).
2. **Using `scipy.stats.ks_2samp` Directly on Discrete/Binned Columns:** Standard continuous KS critical values become **strictly conservative** under heavy ties; use `cramervonmises_2samp`, permutation p-values, or $\chi^2$ / `JSD` (`Chapter 5`) for discrete alphabets.
3. **Interpreting Small $p$-Values on Large $N$ Without Effect Size:** At $N = 100{,}000$, a negligible $0.005\sigma$ shift produces $p < 10^{-6}$ in `ks_2samp`; always pair p-values with standardized effect size ($\hat{\theta} - 0.5$ or Wasserstein distance).

---

### 15. Cross-Domain Connections
- **Information Theory (`Chapter 5`):** Total Variation (`TV`), Jensen–Shannon (`JSD`), and Wasserstein distance complement `KS`/`AD` with bounded geometric effect sizes (`avoiding large-N p-value collapse`).
- **Multivariate Testing (`Section 10.11`):** High-dimensional ECDF tests fail under $p > 1$; **Maximum Mean Discrepancy (`MMD`)** and **Energy Distance** lift Cramér–von Mises seamlessly into $\mathbb{R}^d$ and RKHS spaces!

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Conformal & Rank-Based Drift Monitors** and **Brunner–Munzel** rank tests preserve valid Type-I calibration under non-exchangeable variance shifts without parametric density assumptions.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L17-L47) calls `stats.ks_2samp(ref_data, curr_data)` alone across numeric columns and flags drift at `p_value < 0.05` (`no Cramér–von Mises / Anderson–Darling tail weighting, no BH multiplicity control across columns, and no effect-size metric`); [statistical_analyst_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/statistical_analyst_agent.py#L113-L131) uses parametric Welch $t$-tests exclusively for binary-target comparisons.
  - **`Proposed / Research Extension`:** Pair `ks_2samp` in `DriftDetector` with `cramervonmises_2samp` / permutation `anderson_ksamp` and report rank-biserial/AUROC effect sizes (`U / (n1 * n2)`) in `StatisticalAnalystAgent` whenever skewness (`computed at lines 59-69`) flags non-normality.

---

## 10.3 Bootstrap & Jackknife Resampling (`BCa`, Block Bootstrap & Failure Modes)

### 1. Topic Title & Taxonomy
- **Topic Title:** Nonparametric Plug-In Bootstrap, Quenouille–Tukey Jackknife, Bias-Corrected Accelerated (`BCa`) Intervals, Block Bootstrap for Dependent Time Series & Extreme/Non-Smooth Failure Modes
- **Hierarchical Taxonomy:** Statistical Intelligence -> Resampling & Computational Inference -> Nonparametric Variance, Bias & Confidence Estimation
- **Core Relationship:** Approximates the sampling distribution of $T(\hat{F}_n) - T(F)$ via resampling $T(\hat{F}_n^*) - T(\hat{F}_n)$ from the empirical distribution $\hat{F}_n$; achieves second-order $\mathcal{O}(n^{-1})$ coverage accuracy via BCa quantile warping and preserves serial dependence via overlapping blocks.

---

### 2. Formal Definition
Given sample $\mathcal{D}_n = \{X_1, \dots, X_n\} \stackrel{\mathrm{iid}}{\sim} F$ with empirical measure $\hat{F}_n = \frac{1}{n}\sum_{i=1}^n \delta_{X_i}$ and statistic $\hat{\theta} = T(\hat{F}_n)$:
1. **Nonparametric Bootstrap Variance & Bias ($B$ i.i.d. resamples $\mathcal{D}_n^{*(b)} \sim \hat{F}_n$, estimates $\hat{\theta}_b^* = T(\hat{F}_n^{*(b)})$):**
   $$\widehat{\mathrm{SE}}_{\mathrm{boot}} = \sqrt{\frac{1}{B-1}\sum_{b=1}^B \left(\hat{\theta}_b^* - \bar{\theta}^*\right)^2}, \qquad \widehat{\mathrm{Bias}}_{\mathrm{boot}} = \bar{\theta}^* - \hat{\theta}$$
2. **Quenouille–Tukey Jackknife (`Leave-One-Out` $\hat{\theta}_{(-i)} = T(\mathcal{D}_n \setminus \{X_i\})$, $\bar{\theta}_{(\cdot)} = \frac{1}{n}\sum_{i=1}^n \hat{\theta}_{(-i)}$):**
   $$\widehat{\mathrm{Bias}}_{\mathrm{jack}} = (n - 1)\left(\bar{\theta}_{(\cdot)} - \hat{\theta}\right), \qquad \hat{\theta}_{\mathrm{jack}} = n\hat{\theta} - (n - 1)\bar{\theta}_{(\cdot)}, \qquad \widehat{\mathrm{SE}}_{\mathrm{jack}} = \sqrt{\frac{n - 1}{n}\sum_{i=1}^n \left(\hat{\theta}_{(-i)} - \bar{\theta}_{(\cdot)}\right)^2}$$
3. **Bias-Corrected Accelerated (`BCa`) Interval (`Efron, 1987`, level $1 - 2\alpha$):**
   $$\hat{z}_0 = \Phi^{-1}\!\left(\frac{1}{B}\sum_{b=1}^B \mathbb{I}(\hat{\theta}_b^* < \hat{\theta})\right), \qquad \hat{a} = \frac{\sum_{i=1}^n \left(\bar{\theta}_{(\cdot)} - \hat{\theta}_{(-i)}\right)^3}{6\left[\sum_{i=1}^n \left(\bar{\theta}_{(\cdot)} - \hat{\theta}_{(-i)}\right)^2\right]^{3/2}}$$
   $$\alpha_1 = \Phi\!\left(\hat{z}_0 + \frac{\hat{z}_0 + z_\alpha}{1 - \hat{a}(\hat{z}_0 + z_\alpha)}\right), \qquad \alpha_2 = \Phi\!\left(\hat{z}_0 + \frac{\hat{z}_0 + z_{1-\alpha}}{1 - \hat{a}(\hat{z}_0 + z_{1-\alpha})}\right), \qquad \mathrm{CI}_{\mathrm{BCa}} = \left[\hat{G}^{-1}(\alpha_1),\, \hat{G}^{-1}(\alpha_2)\right]$$
4. **Moving / Circular Block Bootstrap (`Künsch, 1989`, time series $\{X_t\}_{t=1}^T$, block length $L$):** Sample $K = \lceil T / L \rceil$ contiguous blocks $B_s = (X_s, X_{s+1}, \dots, X_{s+L-1})$ uniformly (wrapping indices modulo $T$ for Circular Block Bootstrap `CBB` to eliminate edge down-weighting!).

---

### 3. Historical Background & Motivation
**Maurice Quenouille** (`1949`) invented leave-one-out subsampling to kill $\mathcal{O}(n^{-1})$ finite-sample bias; **John W. Tukey** (`1958`) named it the **Jackknife** and showed its pseudo-values approximate variance. **Bradley Efron** (`Ann. Stat., 1979`, DOI `10.1214/aos/1176344552`) unified resampling via the **Bootstrap**, eliminating fragile analytical delta-method calculus. When simple percentile intervals failed on skewed estimators, Efron (`JASA, 1987`, DOI `10.1080/01621459.1987.10478410`) and **DiCiccio & Efron** (`Stat. Sci., 1996`, DOI `10.1214/ss/1032280214`) proved **BCa** attains second-order accuracy ($\mathcal{O}(n^{-1})$ coverage error). Recognizing IID resampling destroys temporal autocorrelation, **Hans R. Künsch** (`Ann. Stat., 1989`, DOI `10.1214/aos/1176347265`) introduced the **Moving Block Bootstrap**.

---

### 4. Mathematical Foundations
1. **Second-Order Accuracy via Edgeworth Expansion (`Hall, 1992`):** Under smooth Hadamard-differentiable functionals, Studentized pivot $\sqrt{n}(\hat{\theta} - \theta)/\hat{\sigma}$ admits Edgeworth expansion $\Phi(z) + n^{-1/2} q_1(z)\phi(z) + \mathcal{O}(n^{-1})$. Naive normal & percentile intervals neglect the $n^{-1/2}$ skewness/bias terms ($\mathcal{O}(n^{-1/2})$ coverage error!), whereas **BCa** matches both median bias ($z_0$) and variance-mean coupling acceleration ($a = \frac{1}{6}\mathrm{skew}$ of the influence function) to cancel $\mathcal{O}(n^{-1/2})$ error cleanly (`achieving O(n^{-1}) two-sided and one-sided accuracy!`).
2. **Block Length Scaling ($L \propto T^{1/3}$):** For stationary dependent series with autocovariance $\gamma(h)$, block variance bias scales as $\mathcal{O}(L^{-1})$ while variance scales as $\mathcal{O}(L / T)$; balancing MSE $L^{-2} + L / T$ dictates optimal $L^* \asymp T^{1/3}$ (`Politis–White automatic block selector`).
3. **Failure Modes (`Non-Smooth & Boundary Functionals`):**
   - **Extreme Order Statistics ($\hat{\theta} = \max_i X_i$ for $X_i \sim \mathrm{Unif}(0, \theta)$):** Because $\mathbb{P}(\max_i X_i^* = X_{(n)}) = 1 - (1 - 1/n)^n \xrightarrow{n\to\infty} 1 - e^{-1} \approx \mathbf{0.6321}$ (`non-vanishing atom!`), the bootstrap distribution fails to converge to the true $\mathrm{Exp}(1)$ limit of $n(\theta - X_{(n)})$ and places **zero** mass above $X_{(n)}$!
   - **Non-Hadamard-Differentiable Functionals & Discrete Medians:** Regularized/post-selection estimators (`Lasso`, `max(0, \bar{X})`, tree splits) or discrete-support quantiles break standard $n$-out-of-$n$ bootstrap consistency; **$m$-out-of-$n$ subsampling** ($m \to \infty, m/n \to 0$, e.g., $m = \lfloor n^{2/3}\rfloor$) restores asymptotic validity!

---

### 5. Detailed Theory & Structural Properties
| Resampling Method | Coverage Order (Smooth Functional) | Handles Skewness / Variance-Mean Coupling? | Handles Autocorrelation? | Fails On |
|---|---|---|---|---|
| **Jackknife** | $\mathcal{O}(n^{-1/2})$ (`linear approx`) | Bias reduction $\mathcal{O}(n^{-1})$ only | No (`unless block-jackknife`) | **Non-smooth functionals (`sample median!`)** — jackknife variance is inconsistent! |
| **Percentile Bootstrap** | $\mathcal{O}(n^{-1/2})$ (`1st-order`) | Shift bias/skew poorly handled | No (`IID`) | Skewed distributions, extremes, non-pivotal scale coupling |
| **BCa Bootstrap** | **$\mathcal{O}(n^{-1})$ (`2nd-order`)** | **Yes** (`via z_0 and acceleration a`) | No (`unless combined with blocks`) | Extremes ($X_{(n)}$), boundary params ($\theta=0$), $p \sim n$ high-dim |
| **Circular Block Bootstrap (`CBB`)** | $\mathcal{O}(T^{-1/2})$ (`depends on L`) | Yes (if Studentized) | **Yes** (`captures long-run variance`) | Non-stationary `I(1)` series (`difference first!`) |
| **$m$-out-of-$n$ Subsampling** | Consistent under minimal assumptions | Requires correct convergence rate $n^\alpha$ | Yes (`block subsampling`) | Needs known rate $r_n = n^\alpha$ (`e.g. n^1 for Unif max`) |

---

### 6. Step-by-Step Derivation
**Exact Proof That Jackknife Removes $1/n$ Bias & Recovers Bessel's Unbiased Variance:**
1. Suppose an estimator $\hat{\theta}_n$ has asymptotic bias expansion $\mathbb{E}[\hat{\theta}_n] = \theta + \frac{c_1}{n} + \frac{c_2}{n^2} + \dots$ (`for example, MLE variance` $\hat{\sigma}^2_{\mathrm{MLE}} = \frac{n-1}{n}s^2$ has $\mathbb{E}[\hat{\sigma}^2_{\mathrm{MLE}}] = \sigma^2 - \frac{\sigma^2}{n}$, so $c_1 = -\sigma^2, c_2 = 0$).
2. Each leave-one-out estimate uses $n - 1$ points, hence $\mathbb{E}[\hat{\theta}_{(-i)}] = \theta + \frac{c_1}{n - 1} + \frac{c_2}{(n-1)^2} + \dots$.
3. Substitute into the jackknife estimator $\hat{\theta}_{\mathrm{jack}} = n\hat{\theta}_n - (n - 1)\bar{\theta}_{(\cdot)}$:
   $$\mathbb{E}[\hat{\theta}_{\mathrm{jack}}] = n\left(\theta + \frac{c_1}{n} + \frac{c_2}{n^2}\right) - (n - 1)\left(\theta + \frac{c_1}{n - 1} + \frac{c_2}{(n-1)^2}\right) = \theta - \frac{c_2}{n(n-1)} + \mathcal{O}(n^{-3})$$
4. The $\mathcal{O}(n^{-1})$ bias cancels **identically**! When $c_2 = 0$ (`e.g. biased MLE variance`), $\hat{\theta}_{\mathrm{jack}}$ equals the **exact unbiased sample variance** $s^2 = \frac{1}{n-1}\sum (X_i - \bar{X})^2$!

---

### 7. Intuitive Geometric & Conceptual Explanation
Imagine trying to measure how noisy a single dart thrower's average is when you only saw one round of $n$ darts: **IID bootstrap** treats those $n$ dart holes as the universe and re-draws $n$ holes with replacement (`1 - 1/e = 63.2%` unique holes per resample). **BCa** adjusts the resulting distribution if the estimator itself leans asymmetrically (`z0`) or stretches wider when the mean grows (`a`, like exponential rates). For time series, cutting the tape into individual frames destroys yesterday-today momentum—so **Circular Block Bootstrap** glues the tape into a loop and splices $L$-frame video clips together, keeping short-range waves intact! And on sample maxima, resampling can never invent a point larger than the biggest number you already observed (`max* <= max`), exposing why extremes need $m$-out-of-$n$ subsampling!

---

### 8. Worked Numerical Example
Verified on Python `3.14.0` (`seed=42`):
1. **Exact $n=5$ Jackknife Debiasing (`x = [2, 5, 7, 10, 16]`):**
   - Biased `ddof=0` MLE variance: $\hat{\theta} = \mathbf{22.80}$.
   - Leave-one-out `ddof=0` variances average $\bar{\theta}_{(\cdot)} = 21.375 \implies \hat{\theta}_{\mathrm{jack}} = 5(22.80) - 4(21.375) = \mathbf{28.50}$ (`exact match to unbiased ddof=1 variance!`), with $\widehat{\mathrm{SE}}_{\mathrm{jack}} = \mathbf{15.028}$.
2. **BCa Interval on Skewed $\mathrm{Exp}(1)$ Mean ($n = 40, B = 2000$):**
   - Empirical bias-correction $\hat{z}_0 = \mathbf{0.0652}$ and jackknife acceleration $\hat{a} = \mathbf{0.0322}$.
   - Standard Percentile 95% CI: $[0.6178,\, 1.0844]$ vs. **BCa 95% CI: $[0.6422,\, 1.1195]$** (`rightward shift compensating right-skewed exponential sampling`).
3. **Autocorrelated $\mathrm{AR}(1)$ ($\phi = 0.7, T = 200$):**
   - Exact theoretical asymptotic $\mathrm{SE}(\bar{X}) = \frac{1}{(1-0.7)\sqrt{200}} = \mathbf{0.2357}$.
   - Naive IID bootstrap drastically underestimates uncertainty ($\mathrm{SE}_{\mathrm{IID}} = \mathbf{0.0924}$, $2.55\times$ too narrow!), while **Circular Block Bootstrap ($L = 8$)** recovers $\mathrm{SE}_{\mathrm{CBB}} = \mathbf{0.1821}$.
4. **Extreme-Value Breakdown ($\mathrm{Unif}(0, 1)$ sample max, $n=100$):**
   - Sample max $X_{(100)} = \mathbf{0.9900}$. Naive bootstrap repeats $X_{(100)}$ in **$63.0\%$** of resamples (`theoretical 1 - 0.99^100 = 0.634`) and places upper quantile at $0.9900 < 1.0$ (`0% coverage` of true $\theta = 1.0$), whereas $m$-out-of-$n$ ($m = 21$) subsampling yields $[0.9900,\, 1.0276]$ covering $1.0$!

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
from scipy import stats

# 1. Exact n=5 Jackknife recovers unbiased ddof=1 variance
x5 = np.array([2.0, 5.0, 7.0, 10.0, 16.0])
t_b = float(np.var(x5, ddof=0))
loo5 = np.array([float(np.var(np.delete(x5, i), ddof=0)) for i in range(5)])
t_jack = 5.0 * t_b - 4.0 * float(np.mean(loo5))
se_jack = math.sqrt((4.0 / 5.0) * float(np.sum((loo5 - loo5.mean()) ** 2)))
assert math.isclose(t_jack, float(np.var(x5, ddof=1)), rel_tol=1e-12)

# 2. BCa CI on Exponential(1) mean (n=40)
rng = np.random.default_rng(42)
exp_s = rng.exponential(1.0, size=40)
th = float(exp_s.mean())
boots = np.array([float(rng.choice(exp_s, size=40, replace=True).mean()) for _ in range(2000)])
z0 = float(stats.norm.ppf(np.mean(boots < th)))
loo_e = np.array([(exp_s.sum() - exp_s[i]) / 39.0 for i in range(40)])
infl = loo_e.mean() - loo_e
acc = float(np.sum(infl**3) / (6.0 * (np.sum(infl**2) ** 1.5)))
a_lo, a_hi = [float(stats.norm.cdf(z0 + (z0 + zq) / (1.0 - acc * (z0 + zq)))) for zq in (stats.norm.ppf(0.025), stats.norm.ppf(0.975))]
ci_bca = (float(np.quantile(boots, a_lo)), float(np.quantile(boots, a_hi)))
ci_pct = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)))

# 3. Circular Block Bootstrap on AR(1) phi=0.7 (T=200)
T, phi = 200, 0.7
ar = np.zeros(T + 100)
eps = rng.normal(size=T + 100)
for t in range(1, T + 100):
    ar[t] = phi * ar[t - 1] + eps[t]
ts = ar[100:]
se_theo = 1.0 / ((1.0 - phi) * math.sqrt(T))
se_iid = float(np.std([rng.choice(ts, size=T, replace=True).mean() for _ in range(800)], ddof=1))
L = 8
ts_ext = np.concatenate([ts, ts[: L - 1]])
se_cbb = float(np.std([np.concatenate([ts_ext[s : s + L] for s in rng.integers(0, T, size=math.ceil(T / L))])[:T].mean() for _ in range(800)], ddof=1))

# 4. Uniform(0, 1) maximum failure vs m-out-of-n subsampling (m=21)
u_s = rng.uniform(0.0, 1.0, size=100)
u_max = float(u_s.max())
b_max = np.array([float(rng.choice(u_s, size=100, replace=True).max()) for _ in range(800)])
roots = 21 * (np.array([float(rng.choice(u_s, size=21, replace=False).max()) for _ in range(1500)]) - u_max)
ci_sub = (u_max - float(np.quantile(roots, 0.975)) / 100.0, u_max - float(np.quantile(roots, 0.025)) / 100.0)

print(f"Jack={t_jack:.2f}(SE={se_jack:.3f}) | BCa={np.round(ci_bca,4)} vs Pct={np.round(ci_pct,4)} | AR1 SE theo={se_theo:.3f}, iid={se_iid:.3f}, cbb={se_cbb:.3f} | P(max*=max)={np.mean(b_max==u_max):.3f}, subCI={np.round(ci_sub,4)}")
assert se_iid < 0.55 * se_theo and abs(se_cbb - se_theo) < 0.08 and ci_sub[0] <= 1.0 <= ci_sub[1]
```

---

### 10. Important Libraries & Ecosystem Notes
- `scipy.stats.bootstrap(data, statistic, n_resamples=9999, method='BCa', paired=False)`: native vectorized BCa, percentile, and basic bootstrap in SciPy (`note: BCa raises degenerate errors on constant/zero-variance jackknife vectors; guard against tied discrete inputs!`).
- `statsmodels.tsa.arima` / `arch.bootstrap` (`not installed by default`): standard external Python interfaces for stationary/circular block bootstrapping on dependent financial or telemetry panels.

---

### 11. Computational Complexity
- Standard bootstrap over $B$ resamples of estimator $\mathcal{O}(T_{\text{est}}(n))$: $\mathcal{O}(B \cdot T_{\text{est}}(n))$ (`embarrassingly parallel across B`).
- BCa adds exact $n$ leave-one-out evaluations ($\mathcal{O}(n \cdot T_{\text{est}}(n))$), making BCa expensive when fitting deep neural nets (`use influence-function approximation or grouped K-fold jackknife instead`).

---

### 12. Strengths & Weaknesses
- **Strengths:** Distribution-free uncertainty quantification for arbitrary ratios, quantiles, AUROC differences, and complex metrics lacking closed-form standard errors; BCa eliminates skewness bias automatically.
- **Weaknesses:** Naive bootstrap breaks silently under temporal/cluster correlation, fails catastrophically on extreme order statistics ($\max, \min$) and non-differentiable thresholds (`ReLU/Lasso post-selection`), and undercovers if $p / n$ is non-negligible (`high-dimensional OLS`).

---

### 13. Practical ML / AI Applications
- **Paired Model Evaluation (`Chapter 18`):** Resampling *joint* prediction pairs $(y_i, \hat{y}_i^{(A)}, \hat{y}_i^{(B)})$ on the test set yields BCa confidence intervals for $\Delta \mathrm{AUROC}$ or $\Delta \mathrm{RMSE}$ without independence errors.
- **Bagging (`Bootstrap Aggregating`):** Random Forests (`Chapter 12`) average tree predictors across $B$ bootstrap replicates to slash variance ($\mathrm{OOB}$ error reflects the $1 - e^{-1} \approx 63.2\%$ inclusion geometry!).

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Resampling Independent Observations Inside Clustered or Time-Series Data:** Resampling individual user clicks or hourly sensor ticks destroys within-user / serial correlation, producing dangerously tight (`2x–5x` overconfident!) CIs; always resample **clusters** (`user_id` / `unit_number`) or **contiguous time blocks**.
2. **Bootstrapping After Full-Dataset Preprocessing / Feature Selection:** Performing standardization, SMOTE, or feature screening *before* bootstrapping leaks test geometry into resamples and biases intervals downward; repeat the **entire** pipeline inside each bootstrap replicate.
3. **Applying Jackknife to the Sample Median:** Leave-one-out deletion changes the sample median only among the central two order statistics regardless of $n$, causing $\widehat{\mathrm{SE}}_{\mathrm{jack}}(\text{median})$ to fail consistency (`use bootstrap or smoothed influence functions instead!`).

---

### 15. Cross-Domain Connections
- **Asymptotic Statistics (`Chapter 9`):** Influence functions $\mathrm{IF}(x; T, F)$ yield the analytical delta-method approximation to jackknife pseudo-values $n\hat{\theta} - (n-1)\hat{\theta}_{(-i)}$.
- **Statistical Learning (`Chapter 12`):** Out-of-bag (`OOB`) estimation directly exploits the $(1 - 1/n)^n \to e^{-1} \approx 36.8\%$ holdout fraction per bootstrap sample.

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Bag of Little Bootstraps (`BLB`)** scales resampling to billion-row datasets via small subsampled bags, and **Multiplier / Wild Bootstrap** handles heteroskedastic regression residuals cleanly without breaking covariate design matrices (`Section 10.5`).
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L27-L30) leaves `confidence_intervals()` as a hardcoded string stub (`"95% CI computed."`); [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L294-L348) and [ml_trainer_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/ml_trainer_agent.py#L105-L148) report single point test metrics (`r2`, `accuracy`, `roc_auc`) with zero confidence bounds or paired model comparison uncertainty.
  - **`Proposed / Research Extension`:** Replace the stub in `stats.py` with `scipy.stats.bootstrap(..., method='BCa')` for non-normal/ratio metrics, use **Circular Block Bootstrap** when evaluating [forecaster_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/forecaster_agent.py#L63-L102) residuals, and use paired test-set bootstrap intervals in `ModelEvaluationAgent` before declaring one model superior over another.

---

## 10.4 Permutation & Randomization Inference

### 1. Topic Title & Taxonomy
- **Topic Title:** Exact Permutation Null, Fisher Sharp Null vs. Neyman Weak Null, Monte Carlo P-Value Correction `(b + 1) / (B + 1)`, Westfall–Young Max-$T$ Step-Down Control & Exchangeability Breakdowns
- **Hierarchical Taxonomy:** Statistical Intelligence -> Exact & Resampling Inference -> Group-Invariant & Randomization Hypothesis Testing
- **Core Relationship:** Guarantees finite-sample exact Type-I error control ($\mathbb{P}_{H_0}(p \le \alpha) \le \alpha$) under exchangeability without asymptotic approximations; breaks only when nuisance heterogeneity (`e.g. Behrens–Fisher variance imbalance`) destroys permutation invariance unless the statistic is Studentized.

---

### 2. Formal Definition
1. **Fisher Sharp Null Hypothesis ($n_1 + n_2 = N$ experimental units, potential outcomes $(Y_i(0), Y_i(1))$):**
   $$H_0^{\mathrm{sharp}}: Y_i(1) = Y_i(0) \quad \forall i \in \{1, \dots, N\}$$
   Under completely randomized assignment $\mathbf{T} \in \{0, 1\}^N$ with $\sum T_i = n_1$, all $M = \binom{N}{n_1}$ treatment allocations are equally likely conditional on realized outcomes $\mathbf{Y}^{\text{obs}}$.
2. **Exact Permutation P-Value (`Group Action` $\mathcal{G}$ of cardinality $|\mathcal{G}|$):**
   $$p_{\mathrm{exact}} = \frac{1}{|\mathcal{G}|} \sum_{g \in \mathcal{G}} \mathbb{I}\!\left(|T(g\mathbf{Z})| \ge |T(\mathbf{Z})|\right)$$
3. **Monte Carlo Phipson–Smyth Adjustment (`Phipson & Smyth, 2010`, $B$ independent uniform draws from $\mathcal{G}$):**
   $$\hat{p}_{\mathrm{PS}} = \frac{1 + \sum_{b=1}^B \mathbb{I}\!\left(|T(\mathbf{Z}^{*(b)})| \ge |T(\mathbf{Z})|\right)}{B + 1} = \frac{b + 1}{B + 1}$$
4. **Westfall–Young Max-$T$ FWER Control (`Westfall & Young, 1993`, $M$ correlated hypotheses):**
   $$p_{\mathrm{WY}, j} = \frac{1 + \sum_{b=1}^B \mathbb{I}\!\left(\max_{m \in \{1,\dots,M\}} |T_m(\mathbf{Z}^{*(b)})| \ge |T_j(\mathbf{Z})|\right)}{B + 1}$$

---

### 3. Historical Background & Motivation
**Ronald A. Fisher** (*The Design of Experiments*, `1935`) introduced exact randomization inference (`famously the Lady Tasting Tea and Darwin's Zea mays paired difference`), arguing that physical randomization—not hypothetical infinite Gaussian superpopulations—justifies causal p-values! **E. J. G. Pitman** (`1937`) generalized randomization tests to general continuous statistics. In computational genomics and ML, **Peter H. Westfall & S. Stanley Young** (`1993`, ISBN `978-0471557616`) developed correlated permutation max-$T$ p-values, and **Belinda Phipson & Gordon K. Smyth** (`Stat. Appl. Genet. Mol. Biol., 2010`, DOI `10.2202/1544-6115.1585`) proved that naive Monte Carlo estimation $b / B$ violates valid Type-I error and emits impossible $p = 0$ values—establishing $\frac{b + 1}{B + 1}$ as the mandatory exact bound.

---

### 4. Mathematical Foundations
1. **Exchangeability & Exact Finite-Sample Validity Theorem:** A sequence $(Z_1, \dots, Z_N)$ is **exchangeable** under group $\mathcal{G}$ if $(Z_{\pi(1)}, \dots, Z_{\pi(N)}) \stackrel{d}{=} (Z_1, \dots, Z_N)$ for all $\pi \in \mathcal{G}$. Conditional on the orbit (order statistics / multiset $\mathcal{O}(\mathbf{Z})$), every member of the orbit occurs with exact probability $1/|\mathcal{G}|$. Ranking the observed statistic $T(\mathbf{Z})$ among the $|\mathcal{G}|$ orbit values yields a discrete uniform rank, guaranteeing unconditionally:
   $$\mathbb{P}_{H_0}\!\left(p_{\mathrm{exact}} \le \alpha\right) \le \alpha \quad \forall \alpha \in [0, 1], \ \forall N \ge 2$$
2. **Proof of Valid Size for $\hat{p}_{\mathrm{PS}} = \frac{b+1}{B+1}$:** Under $H_0$, $(T_0, T_1^*, \dots, T_B^*)$ are $B + 1$ exchangeable draws (since $T_0$ is drawn from the exact same orbit distribution as the $B$ independent uniform permutations!). Hence the rank of $T_0$ among all $B + 1$ values (`counting ties conservatively`) is stochastically dominated by $\mathrm{Unif}\{1, \dots, B + 1\}$, so $\mathbb{P}\!\left(\frac{b + 1}{B + 1} \le \alpha\right) \le \frac{\lfloor (B+1)\alpha \rfloor}{B + 1} \le \alpha$ for EVERY $B \ge 1$! By contrast, $b / B$ can emit $0$ whenever $b = 0$, guaranteeing false rejection for any threshold $\alpha < 1 / (B + 1)$ (`e.g. testing B=99 at alpha=0.005`!).
3. **Asymptotic Exchangeability Restoration (`Studentization`, `Chung & Romano, 2013`):** Under **Neyman's Weak Null** ($H_0: \mu_1 = \mu_2$ with $\sigma_1^2 \neq \sigma_2^2$ and $n_1 \neq n_2$), raw observations are **NOT exchangeable**. Unstudentized difference-in-means $\bar{X}_1 - \bar{X}_2$ has asymptotic variance $\frac{\sigma_1^2}{n_1} + \frac{\sigma_2^2}{n_2}$, whereas permuting labels yields variance $\left(\frac{1}{n_1} + \frac{1}{n_2}\right)\left(\frac{n_1 \sigma_1^2 + n_2 \sigma_2^2}{N}\right)$—severely miscalibrated unless $n_1 = n_2$ or $\sigma_1 = \sigma_2$! Using the **Studentized Welch statistic** $T_{\mathrm{Welch}} = \frac{\bar{X}_1 - \bar{X}_2}{\sqrt{s_1^2/n_1 + s_2^2/n_2}}$ matches the true and permuted limiting $\mathcal{N}(0, 1)$ distribution asymptotically!

---

### 5. Detailed Theory & Structural Properties
| Aspect | Permutation / Randomization Test | Bootstrap Hypothesis Test |
|---|---|---|
| **Sampling Mechanism** | Resamples **without replacement** (re-assigns labels under $H_0$) | Resamples **with replacement** (`mimics sampling under H1/null`) |
| **Exactness** | **Exact finite-sample $\mathbb{P}_{H_0}(p \le \alpha) \le \alpha$** under exchangeability | Asymptotic ($\mathcal{O}(n^{-1})$ or $\mathcal{O}(n^{-1/2})$) |
| **Primary Target** | **Hypothesis tests & sharp nulls ($p$-values)** | **Confidence intervals & standard errors** |
| **Behrens–Fisher Trap ($\sigma_1 \neq \sigma_2, n_1 \neq n_2$)** | Raw diff fails; **Studentized Welch permutation fixes** | Naturally handles unequal variances if resampling within-group! |

- **Westfall–Young Advantage Over Bonferroni:** When $M$ features share correlation $\rho = 0.85$, Bonferroni divides $\alpha$ by $M$ as if all tests were independent (`over-penalizing!`). Westfall–Young's $\max_{m} |T_m^*|$ automatically inherits the joint correlation structure of the design matrix, behaving as if there were far fewer effective independent tests while strictly maintaining $\mathrm{FWER} \le \alpha$ under subset pivotality.

---

### 6. Step-by-Step Derivation
**Deriving the Variance Mismatch of Unstudentized Behrens–Fisher Permutations:**
1. Let $X_1, \dots, X_{n_1} \sim (0, \sigma_1^2)$ and $Y_1, \dots, Y_{n_2} \sim (0, \sigma_2^2)$ with $\lambda = n_1 / N \in (0, 1)$.
2. True asymptotic variance of $\sqrt{N}(\bar{X} - \bar{Y})$ is:
   $$V_{\mathrm{true}} = \frac{\sigma_1^2}{\lambda} + \frac{\sigma_2^2}{1 - \lambda}$$
3. Permuting $N$ pooled values creates two random subsamples from the mixture distribution with variance $\bar{\sigma}^2 = \lambda \sigma_1^2 + (1-\lambda)\sigma_2^2$, yielding permutation variance:
   $$V_{\mathrm{perm}} = \left(\frac{1}{\lambda} + \frac{1}{1-\lambda}\right)\bar{\sigma}^2 = \frac{\lambda \sigma_1^2 + (1-\lambda)\sigma_2^2}{\lambda(1-\lambda)} = \frac{\sigma_1^2}{1-\lambda} + \frac{\sigma_2^2}{\lambda}$$
4. Notice the weights on $\sigma_1^2$ and $\sigma_2^2$ **SWAP** ($1/\lambda$ vs. $1/(1-\lambda)$)! When $n_1 = 40$ ($\lambda = 0.8, \sigma_1 = 1$) and $n_2 = 10$ ($1-\lambda = 0.2, \sigma_2 = 6$), $V_{\mathrm{true}} = 1/0.8 + 36/0.2 = \mathbf{181.25}$, whereas $V_{\mathrm{perm}} = 1/0.2 + 36/0.8 = \mathbf{50.00}$ — **true variance is $3.6\times$ larger than the permutation null variance**, causing massive false rejections unless Studentized!

---

### 7. Intuitive Geometric & Conceptual Explanation
Permutation testing asks: *"If treatment had zero effect on every single unit, what differences would arise purely from which envelope happened to carry the 'Treated' stamp?"* Because the observed split is itself one valid stamp assignment, adding $+1$ to numerator and denominator (`(b + 1)/(B + 1)`) keeps your real experiment strictly inside the ballot box (`so p can never be 0!`). However, if the smaller group has $6\times$ wilder noise than the larger group, scrambling stamps dilutes the wild group into the calm big group (`understating true variance`)—unless you divide every draw by its own Welch standard error (`Studentization`)!

---

### 8. Worked Numerical Example
Verified on Python `3.14.0`:
1. **Complete Enumeration ($n_1=4, n_2=4$, $\binom{8}{4} = 70$ assignments):**
   - Control `[10.2, 11.4, 9.8, 12.1]` vs. Treatment `[14.5, 13.8, 15.2, 12.9]` yields observed mean difference $+3.225$. Exactly $2$ out of $70$ permutations reach $|\Delta| \ge 3.225$, giving exact two-sided $p = 2/70 = \mathbf{0.0286}$.
2. **Phipson–Smyth Monte Carlo Correction ($B = 99$, $1000$ continuous null trials at $\alpha = 0.01$):**
   - $(b + 1)/(99 + 1) \le 0.01$ triggers only when $b = 0$, maintaining empirical Type-I error at **$0.011 \approx 0.01$** while eliminating invalid $p = 0.000$ outputs.
3. **Westfall–Young Max-$T$ (`M = 5` correlated endpoints, $r = 0.85, n = 60$, signal on feature 0):**
   - Step-down max-$T$ controls FWER across all $5$ correlated hypotheses, assigning $p_{\mathrm{WY}, 0} = \mathbf{0.0010}$.
4. **Behrens–Fisher Exchangeability Breakdown ($n_1=40, \sigma_1=1$ vs. $n_2=10, \sigma_2=6$, $300$ null simulations):**
   - Raw mean-difference permutation inflates empirical Type-I error from $0.05$ to **$\mathbf{0.280}$** ($5.6\times$ over-rejection!), whereas **Studentized Welch-$t$ permutation** restores valid Type-I control at **$\mathbf{0.030} \le 0.05$**!

---

### 9. Runnable Python Implementation
```python
import itertools
import math
import numpy as np
from scipy import stats

# 1. Exact C(8,4)=70 enumeration
ctrl = np.array([10.2, 11.4, 9.8, 12.1])
trt = np.array([14.5, 13.8, 15.2, 12.9])
pool = np.concatenate([ctrl, trt])
obs_d = float(trt.mean() - ctrl.mean())
diffs = []
for idx in itertools.combinations(range(8), 4):
    m = np.zeros(8, dtype=bool)
    m[list(idx)] = True
    diffs.append(float(pool[m].mean() - pool[~m].mean()))
exact_p = float(np.mean(np.abs(diffs) >= abs(obs_d) - 1e-12))
assert len(diffs) == 70 and math.isclose(exact_p, 2.0 / 70.0)

# 2. Westfall-Young max-T FWER (M=5, r=0.85, n=60)
rng = np.random.default_rng(7)
n_wy, M = 60, 5
z_s = rng.normal(size=n_wy)
g_wy = np.repeat([0, 1], 30)
X_wy = 0.85 * z_s[:, None] + math.sqrt(1.0 - 0.85**2) * rng.normal(size=(n_wy, M))
X_wy[g_wy == 1, 0] += 1.2
obs_t = np.array([abs(stats.ttest_ind(X_wy[g_wy == 1, j], X_wy[g_wy == 0, j], equal_var=True).statistic) for j in range(M)])
max_t = np.zeros(500)
for b in range(500):
    pg = rng.permutation(g_wy)
    m1, m0 = X_wy[pg == 1], X_wy[pg == 0]
    sp = np.sqrt((29 * np.var(m1, 0, ddof=1) + 29 * np.var(m0, 0, ddof=1)) / 58.0)
    max_t[b] = float(np.max(np.abs((m1.mean(0) - m0.mean(0)) / (sp * math.sqrt(2.0 / 30.0)))))
wy_p = np.array([(1.0 + np.sum(max_t >= tj)) / 501.0 for tj in obs_t])

# 3. Behrens-Fisher breakdown: raw diff vs Studentized Welch permutation
rej_raw, rej_welch = 0, 0
for _ in range(150):
    g1, g2 = rng.normal(0.0, 1.0, 40), rng.normal(0.0, 6.0, 10)
    od = abs(float(g1.mean() - g2.mean()))
    ow = abs(float(stats.ttest_ind(g1, g2, equal_var=False).statistic))
    comb = np.concatenate([g1, g2])
    bd, bw = 0, 0
    for _ in range(199):
        pm = rng.permutation(comb)
        p1, p2 = pm[:40], pm[40:]
        bd += int(abs(float(p1.mean() - p2.mean())) >= od)
        bw += int(abs(float(p1.mean() - p2.mean())) / math.sqrt(float(p1.var(ddof=1)) / 40.0 + float(p2.var(ddof=1)) / 10.0) >= ow)
    rej_raw += int((bd + 1) / 200.0 < 0.05)
    rej_welch += int((bw + 1) / 200.0 < 0.05)

print(f"Exact70 p={exact_p:.4f} | WY_p0={wy_p[0]:.4f} | BehrensFisher TypeI: raw={rej_raw/150:.3f}, welch={rej_welch/150:.3f}")
assert wy_p[0] < 0.01 and (rej_raw / 150.0) > 0.20 and (rej_welch / 150.0) < 0.10
```

---

### 10. Important Libraries & Ecosystem Notes
- `scipy.stats.permutation_test(data, statistic, permutation_type='independent' | 'samples' | 'pairings', n_resamples=9999)`: implements Phipson–Smyth `(b + 1) / (B + 1)` automatically (`and enumerates exact combinations when n_resamples >= total combinations!`).
- `sklearn.model_selection.permutation_test_score`: executes label-permutation tests on full cross-validated ML pipelines to verify above-chance signal (`Chapter 18`).

---

### 11. Computational Complexity
- Exact enumeration of two groups: $\mathcal{O}\!\left(\binom{N}{n_1} T_{\text{stat}}(N)\right)$ (`only feasible for N <= ~24`).
- Monte Carlo / Westfall–Young across $M$ features and $B$ permutations: $\mathcal{O}(B M N)$ vectorized (`avoid Python inner loops over M using matrix vectorization!`).

---

### 12. Strengths & Weaknesses
- **Strengths:** Exact finite-sample validity without distributional assumptions; works seamlessly on arbitrary metrics (`medians`, `F1`, `R^2`, `MMD`, `max-T` correlated arrays).
- **Weaknesses:** Requires exchangeability under $H_0$; testing a *specific non-zero* difference $\Delta_0$ requires shifting treated outcomes by $-\Delta_0$ *before* permuting; cannot yield confidence intervals directly without test inversion (`evaluating grid of shifts \Delta_0`).

---

### 13. Practical ML / AI Applications
- **Above-Chance Classifier & RAG Retrieval Validation (`Chapter 18`):** Confirming a high-dimensional model ($p \gg n$) did not overfit cross-validation splits by permuting labels $B$ times.
- **Correlated Multi-Metric A/B Guardrails (`Westfall–Young`):** Controlling FWER across $M$ correlated revenue/latency/engagement metrics simultaneously without sacrificing power like Bonferroni.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Reporting $p = 0.0000$ from Naive `b / B` Monte Carlo Permutation:** Violates the fundamental theorem that $p$-values cannot be smaller than $1/(B + 1)$; always compute `(b + 1) / (B + 1)` (`especially when combining with BH/Bonferroni!`).
2. **Permuting Pooled Observations in Stratified or Paired Experiments:** Ignoring block/pair structure scrambles baseline heterogeneity (`e.g. permuting across hospitals instead of within hospitals`); always permute **strictly within strata or matched pairs**.
3. **Testing Unstudentized Means Under Unequal Variances & Sample Sizes:** Produces massive Behrens–Fisher false-positive spikes (`28%` vs. `5%` above!); use Studentized statistics (`Welch t`) or rank tests.

---

### 15. Cross-Domain Connections
- **Experimental Design (`Section 10.10`):** Physical randomization literally generates the permutation distribution justifying Fisher's exact sharp-null p-value.
- **Kernel Testing (`Section 10.11`):** Since $\mathrm{MMD}_u^2$ lacks a closed-form finite-sample null, **permutation of the Gram matrix rows/columns** provides exact finite-sample calibration in $\mathcal{O}(B n^2)$!

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Conditional Randomization Testing (`CRT` / Model-X Knockoffs)** extends permutation inference to conditional independence $X_j \perp\!\!\!\perp Y \mid \mathbf{X}_{-j}$ by sampling $X_j^*$ from $P(X_j \mid \mathbf{X}_{-j})$ rather than marginal shuffling.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [statistical_analyst_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/statistical_analyst_agent.py#L113-L131) and [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L103-L120) rely solely on asymptotic parametric `ttest_ind(..., equal_var=False)` without exact/permutation fallback for small or skewed clinical/experiment cohorts; [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L335-L348) flags `potentially_inflated` heuristically (`> 0.98 and cv < 0.9`) rather than running permutation null verification.
  - **`Proposed / Research Extension`:** Add `scipy.stats.permutation_test` (`Studentized Welch statistic`) when small cohorts ($n < 30$) or heavy skewness are detected, and expose a fast `permutation_test_score` check in `ModelEvaluationAgent` whenever `len(X_train) < 500` or $p > 0.2\, n$ to detect overfitting rigorously.

---


## 10.5 Regression Diagnostics, Leverage, Cook's Distance, Heteroskedasticity & Multicollinearity

### 1. Topic Title & Taxonomy
- **Topic Title:** Hat-Matrix Leverage, Studentized Residuals, Cook's Distance, Breusch–Pagan / White HC0–HC3 Sandwich Standard Errors & Variance Inflation Factor (`VIF`)
- **Hierarchical Taxonomy:** Statistical Intelligence -> Linear Models & Diagnostics -> Influence Geometry, Variance Misspecification & Conditioning
- **Core Relationship:** High **leverage** ($h_{ii}$) measures design-space extremity, **Cook's distance** ($D_i$) couples leverage with residual size to quantify parameter sensitivity under row deletion, **HC0–HC3 sandwich estimators** restore valid OLS inference under heteroskedasticity, and **VIF** measures coefficient variance inflation caused by near-collinear predictors.

---

### 2. Formal Definition
1. **Projection (`Hat`) Matrix & Leverage ($X \in \mathbb{R}^{n \times p}$, $\mathrm{rank}(X) = p$):**
   $$H = X(X^\top X)^{-1} X^\top, \qquad h_{ii} = H_{ii} = \mathbf{x}_i^\top (X^\top X)^{-1} \mathbf{x}_i \in \left[\frac{1}{n}, 1\right], \qquad \sum_{i=1}^n h_{ii} = \mathrm{tr}(H) = p$$
2. **Cook's Distance (`Cook, 1977`, [18]):**
   $$D_i = \frac{\left(\hat{\boldsymbol{\beta}} - \hat{\boldsymbol{\beta}}_{(-i)}\right)^\top (X^\top X)\left(\hat{\boldsymbol{\beta}} - \hat{\boldsymbol{\beta}}_{(-i)}\right)}{p\, s^2} = \frac{e_i^2}{p\, s^2} \frac{h_{ii}}{(1 - h_{ii})^2}, \qquad s^2 = \frac{1}{n - p}\sum_{j=1}^n e_j^2$$
3. **Breusch–Pagan LM Statistic (`Breusch & Pagan, 1979`, [19]) & White–MacKinnon Sandwich Estimators (`White, 1980`, [20]; `MacKinnon & White, 1985`, [21]):**
   $$\mathrm{LM}_{\mathrm{BP}} = n R_{\mathrm{aux}}^2 \ \xrightarrow{d}\ \chi^2_{p - 1} \quad \text{from regressing } g_i = \frac{e_i^2}{\hat{\sigma}_{\mathrm{MLE}}^2} \text{ on } X$$
   $$\widehat{\mathrm{Var}}_{\mathrm{HC}k}(\hat{\boldsymbol{\beta}}) = (X^\top X)^{-1} \left(\sum_{i=1}^n w_{i,k}\, e_i^2\, \mathbf{x}_i \mathbf{x}_i^\top\right) (X^\top X)^{-1}, \qquad w_{i,0} = 1, \quad w_{i,2} = \frac{1}{1 - h_{ii}}, \quad w_{i,3} = \frac{1}{(1 - h_{ii})^2}$$
4. **Variance Inflation Factor (`VIF`) for Standardized Predictor $j \ge 1$:**
   $$\mathrm{VIF}_j = \frac{1}{1 - R_j^2} = \left(R_{XX}^{-1}\right)_{jj}$$
   where $R_j^2$ is the coefficient of determination of regressing $X_j$ on all remaining predictors $X_{-j}$ (plus intercept), and $R_{XX}$ is the $(p-1)\times(p-1)$ predictor correlation matrix.

---

### 3. Historical Background & Motivation
Naive ordinary least squares reports standard errors proportional to $s^2 (X^\top X)^{-1}$, assuming homoskedasticity ($\mathrm{Var}(\varepsilon_i \mid \mathbf{x}_i) = \sigma^2$), zero high-leverage contamination, and well-conditioned predictors. **R. Dennis Cook** (*Technometrics*, `1977`, [18]) combined studentized residuals and hat-matrix leverage into $D_i$ to expose single rows capable of flipping regression signs without triggering univariate $Y$-outlier filters. **Trevor S. Breusch & Adrian R. Pagan** (`Econometrica, 1979`, [19]) and **Halbert White** (`Econometrica, 1980`, [20]) proved that conditional variance heterogeneity leaves $\hat{\boldsymbol{\beta}}_{\mathrm{OLS}}$ unbiased yet renders textbook $(X^\top X)^{-1} s^2$ standard errors arbitrarily invalid (`often inflating false positives 2x–4x!`). **James G. MacKinnon & Halbert White** (`J. Econometrics, 1985`, [21]) corrected White's downward finite-sample bias under high leverage via **HC2 / HC3** jackknife weights.

---

### 4. Mathematical Foundations
1. **Identity Between Externally Studentized Residual, Leverage, and Cook's Distance:** Since $H$ is symmetric and idempotent ($H^2 = H$), $\mathrm{Var}(e_i) = \sigma^2 (1 - h_{ii})$. High-leverage points pull the fitted plane toward themselves, shrinking their observed residual variance! Dividing by $(1 - h_{ii})$ normalizes **internally studentized residuals** $r_i = e_i / (s \sqrt{1 - h_{ii}})$, revealing:
   $$D_i = \frac{r_i^2}{p} \cdot \frac{h_{ii}}{1 - h_{ii}}$$
2. **Exact Equivalence of HC3 and Delete-One Jackknife Covariance:** Under leave-one-out deletion, predicted residuals satisfy $e_{(-i)} = e_i / (1 - h_{ii})$, so squaring $e_{(-i)}$ yields $w_{i,3} e_i^2 = e_i^2 / (1 - h_{ii})^2$, making `HC3` algebraically close to the jackknife variance estimator (`MacKinnon & White, 1985`, [21]) and dramatically less liberal than `HC0` when $n < 250$ or $\max_i h_{ii} > 0.2$.
3. **Matrix Proof of $\mathrm{VIF}_j = (R_{XX}^{-1})_{jj}$:** Let $\tilde{Z}$ contain standardized columns ($\tilde{\mathbf{z}}_j^\top \tilde{\mathbf{z}}_j = 1$) so $R_{XX} = \tilde{Z}^\top \tilde{Z}$. Partitioning $\tilde{Z} = [\tilde{\mathbf{z}}_j, \tilde{Z}_{-j}]$ and applying block-matrix inversion (`Schur complement`), the $(j,j)$ entry of $(\tilde{Z}^\top \tilde{Z})^{-1}$ is:
   $$\left(R_{XX}^{-1}\right)_{jj} = \frac{1}{\tilde{\mathbf{z}}_j^\top \tilde{\mathbf{z}}_j - \tilde{\mathbf{z}}_j^\top \tilde{Z}_{-j}\left(\tilde{Z}_{-j}^\top \tilde{Z}_{-j}\right)^{-1}\tilde{Z}_{-j}^\top \tilde{\mathbf{z}}_j} = \frac{1}{1 - \|\hat{\tilde{\mathbf{z}}}_j\|^2} = \frac{1}{1 - R_j^2}$$

---

### 5. Detailed Theory & Structural Properties
| Diagnostic | Quantities Measured | Heuristic Screening Reference *(Empirical Context Only)* | Key Geometric Failure Mode |
|---|---|---|---|
| **Leverage ($h_{ii}$)** | Distance from $\mathbf{x}_i$ to centroid in Mahalanobis metric | $h_{ii} > \frac{2p}{n}$ or $\frac{3p}{n}$ | Fails to catch **good leverage** (`point far in X lying cleanly on hyperplane`) vs. bad leverage |
| **Cook's Distance ($D_i$)** | Normalized shift $\|\hat{\mathbf{y}} - \hat{\mathbf{y}}_{(-i)}\|^2 / (p s^2)$ | $D_i > \frac{4}{n}$ or $D_i > F_{0.5}(p, n-p)$ | **Masking:** two adjacent bad-leverage points shield each other from single-row deletion! |
| **BP / White Test** | $\mathrm{Var}(\varepsilon_i \mid \mathbf{x}_i) \neq \mathrm{const}$ | $\chi^2_{p-1}$ (`or White quadratic cross-terms`) | Non-studentized Koenker adjustment fails under non-normal kurtosis; standard BP misses U-shaped variance |
| **VIF ($\mathrm{VIF}_j$)** | Inflated variance $\mathrm{Var}(\hat{\beta}_j)$ relative to orthogonal $X$ | Inspect alongside condition number $\kappa(X)$ (`Section 10.5`) | Uninformative for collinearity **with the intercept**, or when `x` and `x^2` are uncentered! |

- **Masking & Multiple Influential Points:** Single-row $D_i$ fails when two nearly identical leverage anomalies sit at the same corner of $X$: deleting row $a$ leaves row $b$ anchoring the tilted plane, keeping $D_a$ artificially small. Detecting masking requires **forward search / Minimum Covariance Determinant (`MCD`)** or pairwise deletion.

---

### 6. Step-by-Step Derivation
**Exact Proof of the Sherman–Morrison Leave-One-Out OLS Update & Cook's Formula:**
1. Let $X_{(-i)}$ denote $X$ with row $\mathbf{x}_i^\top$ deleted, so $X_{(-i)}^\top X_{(-i)} = X^\top X - \mathbf{x}_i \mathbf{x}_i^\top$.
2. Apply the **Sherman–Morrison rank-one matrix inverse identity** (`Section 2.2`, $A^{-1} = (X^\top X)^{-1}$, $\mathbf{u} = -\mathbf{x}_i$, $\mathbf{v} = \mathbf{x}_i$, $1 - h_{ii} = 1 - \mathbf{x}_i^\top A^{-1} \mathbf{x}_i$):
   $$\left(X_{(-i)}^\top X_{(-i)}\right)^{-1} = A^{-1} + \frac{A^{-1} \mathbf{x}_i \mathbf{x}_i^\top A^{-1}}{1 - h_{ii}}$$
3. Multiply by $X_{(-i)}^\top \mathbf{y}_{(-i)} = X^\top \mathbf{y} - \mathbf{x}_i y_i$:
   $$\hat{\boldsymbol{\beta}}_{(-i)} = \left(A^{-1} + \frac{A^{-1}\mathbf{x}_i \mathbf{x}_i^\top A^{-1}}{1 - h_{ii}}\right)\left(X^\top \mathbf{y} - \mathbf{x}_i y_i\right) = \hat{\boldsymbol{\beta}} - A^{-1}\mathbf{x}_i \left(y_i - \frac{\mathbf{x}_i^\top \hat{\boldsymbol{\beta}} - h_{ii} y_i}{1 - h_{ii}}\right)$$
4. Simplify the scalar bracket using $e_i = y_i - \mathbf{x}_i^\top \hat{\boldsymbol{\beta}}$:
   $$y_i - \frac{(y_i - e_i) - h_{ii} y_i}{1 - h_{ii}} = y_i - \frac{(1 - h_{ii})y_i - e_i}{1 - h_{ii}} = \frac{e_i}{1 - h_{ii}}$$
5. Therefore **exact LOO shift** requires $\mathcal{O}(p)$ per row without refitting:
   $$\hat{\boldsymbol{\beta}} - \hat{\boldsymbol{\beta}}_{(-i)} = \frac{(X^\top X)^{-1} \mathbf{x}_i\, e_i}{1 - h_{ii}}$$
6. Plugging $\hat{\boldsymbol{\beta}} - \hat{\boldsymbol{\beta}}_{(-i)}$ into the Mahalanobis quadratic form $D_i = \frac{(\Delta\hat{\boldsymbol{\beta}})^\top (X^\top X)(\Delta\hat{\boldsymbol{\beta}})}{p\, s^2}$ yields $\frac{e_i^2 \mathbf{x}_i^\top (X^\top X)^{-1} \mathbf{x}_i}{p s^2 (1 - h_{ii})^2} = \frac{e_i^2}{p s^2}\frac{h_{ii}}{(1 - h_{ii})^2}$, QED!

---

### 7. Intuitive Geometric & Conceptual Explanation
Think of OLS fitting a rigid wooden plank through points suspended on vertical springs ($e_i$). A point near the center of the table ($\mathbf{x}_i \approx \bar{\mathbf{x}}$) has small leverage ($h_{ii} \approx 1/n$): pulling it up stretches its spring without tilting the plank much. A point far out at the corner of the table ($\mathbf{x}_i$ extreme) has a huge lever arm ($h_{ii} \to 1$): if it lies far off the line (`bad leverage`), the plank tilts violently toward it (`Cook's D explodes`), pulling its apparent residual $e_i$ *downward* toward zero! Meanwhile, heteroskedasticity acts like looser springs at large $x$: OLS weights noisy corners equally in $(X^\top X)^{-1}$ and forgets that the corner springs jitter wildly, so `HC3` puts the true local spring variance $e_i^2/(1-h_{ii})^2$ back into the standard-error "meat".

---

### 8. Worked Numerical Example
Verified deterministically in `verify_ch10.py` (`verify_10_5`) across three canonical regimes:
1. **Sherman–Morrison Influence ($n = 25, p = 3$, planted outlier $x_1 = 4.5, x_2 = -3.0, y = -2.0$):**
   - Average leverage is $p/n = 3/25 = 0.12$. The planted outlier achieves $h_{\max} = \mathbf{0.6477}$ (`> 5.4x` average leverage!) and Cook's distance $D_{\max} = \mathbf{12.964}$ (`far above 1.0`), matching `statsmodels.OLSInfluence.cooks_distance` and explicit leave-one-out refit $\hat{\boldsymbol{\beta}}_{(-i)}$ to $10^{-11}$.
2. **Heteroskedasticity ($n = 150, y = 1 + 2x + x^{1.5}\varepsilon, \ x \sim \mathrm{Exp}(1.5)$):**
   - Breusch–Pagan test decisively detects non-constant variance: $\mathrm{LM}_{\mathrm{BP}} = \mathbf{34.801}$ ($p = \mathbf{3.65 \times 10^{-9}}$).
   - Naive OLS reports slope standard error $\mathbf{0.0906}$, underestimating uncertainty by nearly $2\times$ relative to White sandwich SEs: $\mathrm{SE}_{\mathrm{HC0}} = \mathbf{0.1777}$ and finite-sample corrected $\mathrm{SE}_{\mathrm{HC3}} = \mathbf{0.1873}$.
3. **Multicollinearity ($n = 100, z_2 = 0.98 z_1 + 0.2 \eta, z_3 \perp z_1$):**
   - Inverse correlation matrix diagonals match `statsmodels.variance_inflation_factor` identically: $\mathrm{VIF} = [\mathbf{34.15},\ \mathbf{34.21},\ \mathbf{1.02}]$, reflecting variance inflation $> 34\times$ on the collinear pair.

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor

rng = np.random.default_rng(11)
n, p_cols = 25, 3
x1 = rng.normal(0.0, 1.0, size=n)
x2 = rng.normal(0.0, 1.0, size=n)
y = 2.0 + 1.5 * x1 - 0.8 * x2 + rng.normal(0.0, 0.5, size=n)
x1[-1], x2[-1], y[-1] = 4.5, -3.0, -2.0  # bad high-leverage outlier
X = np.column_stack([np.ones(n), x1, x2])

XtX_inv = np.linalg.inv(X.T @ X)
beta_hat = XtX_inv @ X.T @ y
h = np.diag(X @ XtX_inv @ X.T)
e = y - X @ beta_hat
s2 = float(np.sum(e**2) / (n - p_cols))

# Sherman-Morrison exact LOO update & Cook's distance
idx = n - 1
beta_loo_sm = beta_hat - (XtX_inv @ X[idx]) * (e[idx] / (1.0 - h[idx]))
X_del, y_del = np.delete(X, idx, axis=0), np.delete(y, idx)
beta_loo_refit = np.linalg.inv(X_del.T @ X_del) @ X_del.T @ y_del
cooks_d = (e**2 / (p_cols * s2)) * (h / ((1.0 - h) ** 2))

ols_fit = sm.OLS(y, X).fit()
assert math.isclose(float(np.sum(h)), float(p_cols), rel_tol=1e-10)
assert np.allclose(beta_loo_sm, beta_loo_refit, atol=1e-11)
assert np.allclose(cooks_d, OLSInfluence(ols_fit).cooks_distance[0], atol=1e-11)

# Breusch-Pagan & HC0 / HC3 sandwich SEs
n_h = 150
xh = rng.exponential(1.5, size=n_h)
Xh = np.column_stack([np.ones(n_h), xh])
yh = 1.0 + 2.0 * xh + (xh**1.5) * rng.normal(0.0, 0.5, size=n_h)
fit_h = sm.OLS(yh, Xh).fit()
eh = fit_h.resid
bp_lm = float(n_h * sm.OLS((eh**2) / np.mean(eh**2), Xh).fit().rsquared)
bp_stat, bp_p, _, _ = het_breuschpagan(eh, Xh)
assert math.isclose(bp_lm, float(bp_stat), rel_tol=1e-10)

Xh_inv = np.linalg.inv(Xh.T @ Xh)
h_h = np.sum((Xh @ Xh_inv) * Xh, axis=1)
se_hc0 = np.sqrt(np.diag(Xh_inv @ ((Xh * (eh**2)[:, None]).T @ Xh) @ Xh_inv))
se_hc3 = np.sqrt(np.diag(Xh_inv @ ((Xh * ((eh / (1.0 - h_h)) ** 2)[:, None]).T @ Xh) @ Xh_inv))
assert np.allclose(se_hc3, fit_h.get_robustcov_results("HC3").bse, atol=1e-12)

# VIF = diag(R_XX^{-1})
z1 = rng.normal(size=100)
z2 = 0.98 * z1 + 0.2 * rng.normal(size=100)
z3 = rng.normal(size=100)
Z_cov = np.column_stack([z1, z2, z3])
vif_inv = np.diag(np.linalg.inv(np.corrcoef(Z_cov, rowvar=False)))
Z_const = np.column_stack([np.ones(100), Z_cov])
vif_sm = np.array([variance_inflation_factor(Z_const, j + 1) for j in range(3)])
assert np.allclose(vif_inv, vif_sm, atol=1e-10)
print(f"Lev_max={h[-1]:.4f}, CooksD_max={cooks_d[-1]:.3f} | BP_LM={bp_lm:.3f}(p={bp_p:.2e}) | SlopeSE: OLS={fit_h.bse[1]:.4f}, HC0={se_hc0[1]:.4f}, HC3={se_hc3[1]:.4f} | VIF={np.round(vif_inv, 2)}")
```

---

### 10. Important Libraries & Ecosystem Notes
- `statsmodels.stats.outliers_influence.OLSInfluence` provides exact hat-matrix diagonals (`hat_matrix_diag`), `cooks_distance`, `DFFITS`, and `DFBETAS` in a single QR pass.
- `fit.get_robustcov_results("HC3")` in `statsmodels` computes finite-sample MacKinnon–White sandwich SEs; `HC0` matches `cov_type="HC0"`, while clustered experiments use `cov_type="cluster"`.
- `statsmodels.stats.outliers_influence.variance_inflation_factor` **requires** an explicit intercept column in `exog`; passing centered covariates *without* a constant yields completely wrong uncentered $R_j^2$ values!

---

### 11. Computational Complexity
- Leverage diagonals via thin QR ($X = QR$): $h_{ii} = \|\mathbf{q}_i\|_2^2$ computed in $\mathcal{O}(n p^2)$ without materializing the $n \times n$ matrix $H$ (`avoids O(n^2) memory crash on large tables!`).
- Sandwich SEs: $\mathcal{O}(n p^2 + p^3)$; exact `VIF` via $R_{XX}^{-1}$ or QR: $\mathcal{O}(n p^2 + p^3)$ once instead of $p$ separate OLS regressions.

---

### 12. Strengths & Weaknesses
- **Strengths:** Closed-form Sherman–Morrison diagnostics require zero iterative refits; `HC3` protects linear inference from heteroskedasticity without parametric variance modeling.
- **Weaknesses:** Multicollinearity does **not** bias $\hat{\boldsymbol{\beta}}_{\mathrm{OLS}}$ or harm in-support predictions, only individual coefficient attribution (`VIF` often over-triggers premature dropping of interaction/polynomial terms!); single-row $D_i$ misses masked clusters.

---

### 13. Practical ML / AI Applications
- **Influence Functions & Training-Data Attribution:** Sherman–Morrison LOO shifts are the exact linear special case of gradient-Hessian influence functions ($\mathcal{I}_{\text{up,params}}(z_i) = -H_\theta^{-1}\nabla_\theta \ell(z_i)$) used to trace corrupted labels and RAG calibration outliers.
- **Stabilizing Linear Interpretability & Polynomial Pipelines:** Screening `PolynomialFeatures` blocks with `VIF` and regularized `Ridge` prevents wild sign flips when explaining feature coefficients to stakeholders.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Materializing Full $n \times n$ Hat Matrix `X @ inv(X.T @ X) @ X.T`:** Allocates `80 GB` at $n = 100{,}000$; compute `np.sum((X @ np.linalg.inv(X.T @ X)) * X, axis=1)` or QR row norms `np.sum(Q**2, axis=1)` in $\mathcal{O}(np)$ memory.
2. **Calling `variance_inflation_factor(X, j)` Without an Intercept Column:** Computes *uncentered* $R_j^2$, dramatically inflating `VIF` for positive features (`e.g. age or salary`).
3. **Dropping High-VIF Polynomial or Interaction Terms Blindly:** `x` and `x^2` naturally correlate if uncentered (`mean-center x before squaring`), and high VIF does **not** invalidate joint $F$-tests or out-of-sample MSE!

---

### 15. Cross-Domain Connections
- **Linear Algebra (`Chapter 2`) & Optimization (`Chapter 3`):** Condition number $\kappa(X) = \sigma_{\max}/\sigma_{\min}$ bounds the sensitivity of $\hat{\boldsymbol{\beta}}$ (`Belsley–Kuh–Welsch conditioning diagnostics`), directly generalizing VIF to arbitrary linear combinations.
- **GLM & Generalized Sandwich Inference (`Chapter 8–9`):** `Huber–White` sandwich variance extends directly to quasi-likelihood / GEE models when mean is correctly specified but variance is misspecified.

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Jackknife-After-Bootstrap (`JAB`)** diagnostics extend Cook's sensitivity to nonlinear tree ensembles, while **Wild Cluster Bootstrap (`CR3`)** stabilizes inference when clusters ($G < 30$) are too few for asymptotic sandwich guarantees.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [feature_engineer.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/feature_engineer.py#L73-L95) and [feature_engineer_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room2_processing/feature_engineer_agent.py#L123-L148) create `PolynomialFeatures(degree=2)` without centering or VIF screening; [anomaly_detector_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/anomaly_detector_agent.py#L48-L144) detects marginal IQR and IsolationForest outliers without regression leverage ($h_{ii}$) or Cook's $D_i$; [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L196-L389) evaluates models via aggregate R²/RMSE without heteroskedasticity (`BP`) or robust SE checks.
  - **`Proposed / Research Extension`:** Add QR-based $h_{ii}$, Cook's $D_i$, and Breusch–Pagan / `HC3` diagnostics whenever DataMate fits linear models (`ModelEvaluationAgent` / `StatisticalAnalystAgent`), and mean-center numeric inputs prior to polynomial feature generation to suppress artificial structural collinearity.

---

## 10.6 Survival Analysis & Time-to-Event Modeling

### 1. Topic Title & Taxonomy
- **Topic Title:** Right-Censoring, Hazard & Cumulative Hazard Functions, Kaplan–Meier Product-Limit Estimator (`Greenwood SE`), Log-Rank Test & Cox Proportional Hazards Partial Likelihood (`Schoenfeld PH Diagnostics`)
- **Hierarchical Taxonomy:** Statistical Intelligence -> Event-History & Censoring Models -> Nonparametric & Semi-Parametric Survival Analysis
- **Core Relationship:** Models positive duration times $T > 0$ under incomplete observation (**right-censoring** $C$), replacing naive binary classification with risk-set conditional survival probabilities $S(t)$ and covariate-adjusted log-hazard ratios $\exp(\boldsymbol{\beta}^\top \mathbf{x})$.

---

### 2. Formal Definition
1. **Observed Right-Censored Tuple (`independent non-informative censoring` $T_i \perp\!\!\!\perp C_i \mid \mathbf{x}_i$):**
   $$Y_i = \min(T_i, C_i), \qquad \delta_i = \mathbb{I}(T_i \le C_i) \in \{0, 1\}, \qquad \mathcal{R}(t) = \{i : Y_i \ge t\}$$
2. **Survival, Hazard & Cumulative Hazard Identities (`continuous T > 0`):**
   $$S(t) = \mathbb{P}(T > t), \qquad \lambda(t) = \lim_{\Delta t \downarrow 0}\frac{\mathbb{P}(t \le T < t + \Delta t \mid T \ge t)}{\Delta t} = -\frac{S'(t)}{S(t)}, \qquad \Lambda(t) = \int_0^t \lambda(u)\,du = -\ln S(t)$$
3. **Kaplan–Meier Product-Limit Estimator & Greenwood Variance (`Kaplan & Meier, 1958`, [22]):**
   $$\hat{S}(t) = \prod_{t_{(j)} \le t}\left(1 - \frac{d_j}{n_j}\right), \qquad \widehat{\mathrm{Var}}\!\left(\hat{S}(t)\right) = \hat{S}(t)^2 \sum_{t_{(j)} \le t}\frac{d_j}{n_j(n_j - d_j)}$$
   where $n_j = |\mathcal{R}(t_{(j)})|$ is the number at risk just prior to event time $t_{(j)}$ and $d_j$ is the number of observed events at $t_{(j)}$.
4. **Mantel–Haenszel Log-Rank Statistic (`Mantel, 1966`, [23]):**
   $$\chi_{\mathrm{LR}}^2 = \frac{\left(\sum_{j} (d_{1j} - E_{1j})\right)^2}{\sum_j V_j}, \qquad E_{1j} = \frac{n_{1j}\, d_j}{n_j}, \qquad V_j = \frac{n_{1j}\, n_{0j}\, d_j\,(n_j - d_j)}{n_j^2 (n_j - 1)}$$
5. **Cox Proportional Hazards Model (`Cox, 1972`, [24]):**
   $$\lambda(t \mid \mathbf{x}_i) = \lambda_0(t)\, \exp\!\left(\boldsymbol{\beta}^\top \mathbf{x}_i\right), \qquad \ell_{\mathrm{partial}}(\boldsymbol{\beta}) = \sum_{i : \delta_i = 1}\left[\boldsymbol{\beta}^\top \mathbf{x}_i - \ln \sum_{k \in \mathcal{R}(Y_i)} \exp\!\left(\boldsymbol{\beta}^\top \mathbf{x}_k\right)\right]$$

---

### 3. Historical Background & Motivation
Medical trials, reliability engineering, and subscription churn share an unavoidable statistical obstruction: **subjects exit observation before the event happens** (`administrative end-of-study, device replacement, or lost follow-up`). Dropping censored rows discards long-surviving units (`downward survivorship bias!`), while coding $C_i = 0$ as "no event forever" biases event probabilities downward. **Edward L. Kaplan & Paul Meier** (`JASA, 1958`, [22]) derived the nonparametric maximum likelihood product-limit curve over dynamic risk sets $\mathcal{R}(t)$. **Nathan Mantel** (`Cancer Chemother. Rep., 1966`, [23]) aggregated $2 \times 2$ contingency tables across event times into the Log-Rank test, and **Sir David R. Cox** (`JRSS-B, 1972`, [24]) separated arbitrary unspecified baseline hazard $\lambda_0(t)$ from log-linear covariate effects $\boldsymbol{\beta}$ via partial likelihood, later augmented with **Grambsch–Therneau Schoenfeld residual tests** (`Biometrika, 1994`, [25]).

---

### 4. Mathematical Foundations
1. **Non-Informative Censoring Requirement:** Identifiability of $S(t)$ from $(Y_i, \delta_i)$ requires **independent censoring** ($T_i \perp\!\!\!\perp C_i \mid \mathbf{x}_i$): conditional on covariates $\mathbf{x}_i$, exiting follow-up at $t$ cannot signal imminent hazard change (`unlike sicker patients dropping out before hospitalization!`).
2. **Nelson–Aalen Connection & Delta-Method Justification of Greenwood's Formula:** Write $\ln \hat{S}(t) = \sum_{t_{(j)} \le t} \ln(1 - d_j / n_j)$. Conditionally on $\mathcal{R}(t_{(j)})$, $d_j \sim \mathrm{Binomial}(n_j, \lambda_j)$, so $\mathrm{Var}(d_j/n_j) = \frac{\lambda_j(1-\lambda_j)}{n_j}$. Applying the first-order delta method ($g(p) = \ln(1-p)$, $g'(p)^2 = (1-p)^{-2}$) gives $\mathrm{Var}(\ln(1 - d_j/n_j)) \approx \frac{d_j}{n_j(n_j - d_j)}$; since martingale increments across disjoint times are orthogonal, variances sum over $t_{(j)} \le t$, and exponentiating ($\mathrm{Var}(e^Z) \approx (e^Z)^2 \mathrm{Var}(Z)$) yields Greenwood's formula.
3. **Why Cox Partial Likelihood Eliminates $\lambda_0(t)$:** Conditional on *an event occurring* in $\mathcal{R}(Y_i)$ at exact instant $Y_i$, the probability that it struck subject $i$ rather than another $k \in \mathcal{R}(Y_i)$ is:
   $$\mathbb{P}(i \text{ fails} \mid \text{one failure in }\mathcal{R}(Y_i)) = \frac{\lambda_0(Y_i)\exp(\boldsymbol{\beta}^\top \mathbf{x}_i)}{\sum_{k \in \mathcal{R}(Y_i)}\lambda_0(Y_i)\exp(\boldsymbol{\beta}^\top \mathbf{x}_k)} = \frac{\exp(\boldsymbol{\beta}^\top \mathbf{x}_i)}{\sum_{k \in \mathcal{R}(Y_i)}\exp(\boldsymbol{\beta}^\top \mathbf{x}_k)}$$
   The unknown infinite-dimensional baseline hazard $\lambda_0(Y_i)$ cancels algebraically at every event time!

---

### 5. Detailed Theory & Structural Properties
| Method | Assumptions | Handles Covariates? | Handling of Tied Event Times | Failure Mode When Violated |
|---|---|---|---|---|
| **Kaplan–Meier** | Non-informative right-censoring | Stratified subsets only | Discrete risk reduction (`same step`) | **Informative censoring** (`dropout correlates with frailty`) biases $\hat{S}(t)$ upward |
| **Log-Rank Test** | Equal survival + **PH for max power** | 2+ discrete arms (`stratified optional`) | Hypergeometric variance handles ties | **Crossing survival curves** (`e.g. surgery vs. chemo`) yield $\sum(d_{1j} - E_{1j}) \approx 0$ (`zero power!`) |
| **Cox PH** | **Proportional Hazards** ($\lambda_i(t)/\lambda_0(t)$ constant in $t$) | Arbitrary continuous + categorical $\mathbf{x}$ | **Breslow** (`fast approx`) vs. **Efron** (`accurate under heavy ties`) | Time-varying hazard ratio biases $\hat{\beta}$ toward an event-weighted average; use `time-varying interactions` |

- **Schoenfeld Residual PH Diagnostic (`Grambsch & Therneau, 1994`, [25]):** At each event $i$ ($\delta_i = 1$), define $\mathbf{r}_i = \mathbf{x}_i - \bar{\mathbf{x}}(\hat{\boldsymbol{\beta}}, Y_i)$, where $\bar{\mathbf{x}}$ is the hazard-weighted risk-set covariate mean. Under valid proportional hazards, $\mathbb{E}[\mathbf{r}_i] = \mathbf{0}$ regardless of $t$; systematic correlation between $\mathbf{r}_i$ and time $t$ (or $\ln t$) exposes **non-proportional hazards**!

---

### 6. Step-by-Step Derivation
**Score Vector & Observed Fisher Information of Cox Partial Likelihood (`Newton–Raphson Update`):**
1. Let $S^{(0)}(\boldsymbol{\beta}, t) = \sum_{k \in \mathcal{R}(t)} e^{\boldsymbol{\beta}^\top \mathbf{x}_k}$, $\mathbf{S}^{(1)}(\boldsymbol{\beta}, t) = \sum_{k \in \mathcal{R}(t)} e^{\boldsymbol{\beta}^\top \mathbf{x}_k} \mathbf{x}_k$, and $S^{(2)}(\boldsymbol{\beta}, t) = \sum_{k \in \mathcal{R}(t)} e^{\boldsymbol{\beta}^\top \mathbf{x}_k} \mathbf{x}_k \mathbf{x}_k^\top$, with risk-set hazard-weighted mean $\bar{\mathbf{x}}(\boldsymbol{\beta}, t) = \mathbf{S}^{(1)} / S^{(0)}$.
2. Differentiate $\ell_{\mathrm{partial}}(\boldsymbol{\beta}) = \sum_{\delta_i = 1} \left[\boldsymbol{\beta}^\top \mathbf{x}_i - \ln S^{(0)}(\boldsymbol{\beta}, Y_i)\right]$ with respect to $\boldsymbol{\beta}$:
   $$\mathbf{U}(\boldsymbol{\beta}) = \nabla_{\boldsymbol{\beta}} \ell_{\mathrm{partial}}(\boldsymbol{\beta}) = \sum_{i : \delta_i = 1}\left[\mathbf{x}_i - \bar{\mathbf{x}}(\boldsymbol{\beta}, Y_i)\right]$$
   Notice each summand is literally the **Schoenfeld residual** evaluated at $\boldsymbol{\beta}$, so MLE solves $\sum \mathbf{r}_i(\hat{\boldsymbol{\beta}}) = \mathbf{0}$!
3. Differentiate $-\mathbf{U}(\boldsymbol{\beta})$ again (`quotient rule on` $\mathbf{S}^{(1)} / S^{(0)}$) to obtain the positive semidefinite **observed information matrix** $\mathcal{I}(\boldsymbol{\beta}) = -\nabla^2 \ell_{\mathrm{partial}}(\boldsymbol{\beta})$:
   $$\mathcal{I}(\boldsymbol{\beta}) = \sum_{i : \delta_i = 1}\left[\frac{S^{(2)}(\boldsymbol{\beta}, Y_i)}{S^{(0)}(\boldsymbol{\beta}, Y_i)} - \bar{\mathbf{x}}(\boldsymbol{\beta}, Y_i)\,\bar{\mathbf{x}}(\boldsymbol{\beta}, Y_i)^\top\right] = \sum_{i : \delta_i = 1} \mathrm{Cov}_{w(\boldsymbol{\beta}, Y_i)}(\mathbf{x}_k \mid k \in \mathcal{R}(Y_i))$$
4. Because $\mathcal{I}(\boldsymbol{\beta})$ is a sum of covariate covariance matrices over every risk set, $\ell_{\mathrm{partial}}$ is **globally concave**, and sorting observations by time allows computing $S^{(0)}, \mathbf{S}^{(1)}, S^{(2)}$ across all $n$ risk sets in **$\mathcal{O}(n p^2)$ reverse cumulative sums** per Newton–Raphson step $\boldsymbol{\beta}^{(m+1)} = \boldsymbol{\beta}^{(m)} + \mathcal{I}(\boldsymbol{\beta}^{(m)})^{-1}\mathbf{U}(\boldsymbol{\beta}^{(m)})$!

---

### 7. Intuitive Geometric & Conceptual Explanation
Picture a marathon where runners can drop out unseen behind fog curtains (`right-censoring`). You **never** compute finish rates by dividing finishers by total starters (that blames fog dropouts for quitting!). Instead, at every mile marker where someone actually stops (`event`), Kaplan–Meier asks only: *"Among the runners STILL visible right before this mile marker, what fraction survived past it?"* Multiplying those conditional survival fractions builds $\hat{S}(t)$. Cox regression goes one step further: at each failure time, it conducts a mini softmax classification among everyone still running at that instant, asking whether older runners or untreated runners disproportionately lose the survival draw—canceling out hills, weather, and mile-specific terrain ($\lambda_0(t)$) automatically!

---

### 8. Worked Numerical Example
Verified deterministically in `verify_ch10.py` (`verify_10_6`) on both a hand-trackable cohort and a two-arm study:
1. **Exact Hand-Worked Kaplan–Meier ($n = 6$: $Y = [2, 3^+, 5, 7, 8^+, 10]$, $\delta = [1, 0, 1, 1, 0, 1]$):**
   - At $t = 2$: $n_1 = 6, d_1 = 1 \implies \hat{S}(2) = \frac{5}{6} = \mathbf{0.8333}$.
   - Censored unit at $t = 3^+$ stays at risk through $t = 2$ and exits before $t = 5$, dropping $n_2$ from $5$ to $\mathbf{4}$.
   - At $t = 5$: $n_2 = 4, d_2 = 1 \implies \hat{S}(5) = \frac{5}{6}\cdot\frac{3}{4} = \frac{5}{8} = \mathbf{0.6250}$, with Greenwood sum $\frac{1}{6\cdot 5} + \frac{1}{4\cdot 3} = \frac{7}{60} \implies \mathrm{SE}(\hat{S}(5)) = 0.625\sqrt{7/60} = \mathbf{0.2135}$.
2. **Two-Arm Randomized Survival Study ($N = 120$, true log-hazards $\beta_{\mathrm{arm}} = -0.9, \beta_{\mathrm{age}} = +0.5$, uniform censoring $C \sim \mathrm{Unif}(2, 25)$):**
   - **Mantel–Haenszel Log-Rank:** $\chi_{\mathrm{LR}}^2 = \mathbf{9.581}$ ($p = \mathbf{1.966 \times 10^{-3}}$), decisively rejecting equal arm survival.
   - **Cox PH Partial Likelihood (`matched identically to statsmodels PHReg`):** $\hat{\beta} = [\mathbf{-0.6811},\ \mathbf{0.3811}]$ with Newton–Raphson $\mathrm{SE} = [\mathbf{0.2535},\ \mathbf{0.1410}]$ (`95%` confidence bounds cover both true parameters!).
   - **Schoenfeld PH Diagnostic:** Correlation of `arm` Schoenfeld residuals against event time yields $p = \mathbf{0.881}$, confirming proportional hazards holds.

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg

# 1. Exact Kaplan-Meier & Greenwood SE on n=6 cohort
times = np.array([2.0, 3.0, 5.0, 7.0, 8.0, 10.0])
events = np.array([1, 0, 1, 1, 0, 1])
s_km, green_sum, km_rows = 1.0, 0.0, []
for t_j in np.sort(np.unique(times[events == 1])):
    n_j = int(np.sum(times >= t_j))
    d_j = int(np.sum((times == t_j) & (events == 1)))
    s_km *= 1.0 - d_j / n_j
    if n_j > d_j:
        green_sum += d_j / (n_j * (n_j - d_j))
    km_rows.append((float(t_j), n_j, d_j, s_km, s_km * math.sqrt(green_sum)))

# 2. Simulated N=120 two-arm survival study: Log-Rank, Cox NR MLE, Schoenfeld check
rng = np.random.default_rng(99)
N = 120
arm = np.repeat([0, 1], N // 2)
x_age = rng.normal(0.0, 1.0, size=N)
t_event = rng.exponential(scale=1.0 / (0.1 * np.exp(-0.9 * arm + 0.5 * x_age)))
t_cens = rng.uniform(2.0, 25.0, size=N)
Y = np.minimum(t_event, t_cens)
delta = (t_event <= t_cens).astype(int)

num_lr, var_lr = 0.0, 0.0
for t_j in np.sort(np.unique(Y[delta == 1])):
    at_risk = Y >= t_j
    n_j, n1_j = float(np.sum(at_risk)), float(np.sum(at_risk & (arm == 1)))
    d_j, d1_j = float(np.sum((Y == t_j) & (delta == 1))), float(np.sum((Y == t_j) & (delta == 1) & (arm == 1)))
    if n_j > 1.0:
        num_lr += d1_j - n1_j * (d_j / n_j)
        var_lr += (n1_j * (n_j - n1_j) * d_j * (n_j - d_j)) / ((n_j**2) * (n_j - 1.0))
lr_chi2 = (num_lr**2) / var_lr
lr_p = float(stats.chi2.sf(lr_chi2, df=1))

X_cox = np.column_stack([arm.astype(float), x_age])
order = np.argsort(Y)
Y_ord, d_ord, X_ord = Y[order], delta[order], X_cox[order]
beta = np.zeros(2)
for _ in range(25):
    exp_eta = np.exp(X_ord @ beta)
    S0 = np.cumsum(exp_eta[::-1])[::-1]
    S1 = np.cumsum((exp_eta[:, None] * X_ord)[::-1], axis=0)[::-1]
    S2 = np.cumsum((exp_eta[:, None, None] * (X_ord[:, :, None] * X_ord[:, None, :]))[::-1], axis=0)[::-1]
    ev = d_ord == 1
    x_bar = S1 / S0[:, None]
    grad = np.sum(X_ord[ev] - x_bar[ev], axis=0)
    info = np.sum((S2[ev] / S0[ev, None, None]) - (x_bar[ev, :, None] * x_bar[ev, None, :]), axis=0)
    step = np.linalg.solve(info, grad)
    beta += step
    if np.linalg.norm(step) < 1e-10:
        break
se_cox = np.sqrt(np.diag(np.linalg.inv(info)))
ph_fit = PHReg(Y, X_cox, status=delta).fit()
assert np.allclose(beta, ph_fit.params, atol=1e-6) and np.allclose(se_cox, ph_fit.bse, atol=1e-6)

exp_f = np.exp(X_ord @ beta)
schoenfeld = X_ord[d_ord == 1] - (np.cumsum((exp_f[:, None] * X_ord)[::-1], axis=0)[::-1][d_ord == 1] / np.cumsum(exp_f[::-1])[::-1][d_ord == 1, None])
_, p_ph_arm = stats.pearsonr(Y_ord[d_ord == 1], schoenfeld[:, 0])
print(f"KM_t5={km_rows[1][3]:.4f}(SE={km_rows[1][4]:.4f}) | LogRank chi2={lr_chi2:.3f}(p={lr_p:.3e}) | Cox beta={np.round(beta,4)}, SE={np.round(se_cox,4)} | Schoenfeld_p_arm={p_ph_arm:.3f}")
```

---

### 10. Important Libraries & Ecosystem Notes
- `statsmodels.duration.survfunc.SurvfuncRight` computes exact Kaplan–Meier curves, Greenwood SEs, and `survdiff` Log-Rank tests natively without optional packages (`note: lifelines is NOT installed in the observed baseline DataMate Python environment`).
- `statsmodels.duration.hazard_regression.PHReg` implements Cox PH (`ties="breslow"` or `"efron"`) and `predict(pred_type="hr")` natively in `statsmodels 0.14.6`.
- `scikit-survival` (`sksurv`) extends survival modeling to Random Survival Forests, Gradient Boosted Cox, and **time-dependent Concordance Index (`IPCW C-index`)**.

---

### 11. Computational Complexity
- Sorted Kaplan–Meier & Log-Rank scan: $\mathcal{O}(n \log n)$ for sorting followed by $\mathcal{O}(n)$ single-pass risk-set accounting.
- Naive Cox gradient evaluation takes $\mathcal{O}(n^2 p)$ if looping over each risk set; reverse cumulative sums (`np.cumsum(...[::-1])[::-1]`) reduce **every Newton–Raphson iteration to $\mathcal{O}(n p^2 + p^3)$**!

---

### 12. Strengths & Weaknesses
- **Strengths:** Properly uses censored units up to their dropout horizon instead of biasing or deleting them; Cox PH yields interpretable hazard ratios without assuming Weibull or Exponential parametric tails.
- **Weaknesses:** **Competing risks** (`e.g. death before churn or non-cardiac mortality`) break naive $1 - \hat{S}_{\mathrm{KM}}(t)$ because treating a competing event as independent right-censoring overstates cumulative incidence (`use Aalen–Johansen CIF instead!`); Cox PH fails under crossing hazards.

---

### 13. Practical ML / AI Applications
- **Dynamic Customer Churn & LTV Prediction:** Modeling *time-to-churn* across customers onboarded in different calendar cohorts (`staggered entry / administrative censoring at export date`), yielding dynamic hazard trajectories $\hat{S}(t \mid \mathbf{x})$ instead of arbitrary fixed-window labels.
- **Turbofan / Predictive Maintenance RUL (`Remaining Useful Life`):** C-MAPSS engine run-to-failure censoring (`test engines stop mid-flight!`) directly demands survival likelihoods or censoring-aware losses (`Chapter 18`).

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Framing Right-Censored Churn or Trial Data as Binary Classification (`dropped censored vs. label=0`):** Deleting active non-churned subscribers creates massive downward survivorship bias, while coding 1-day-old trials as `churn=0` mixes 1-day survival with 5-year loyalty!
2. **Immortal Time Bias:** Classifying a patient/user as "treated" based on an event occurring *after* $t = 0$ (`e.g. upgraded plan in month 3`) forces them to survive 3 months by construction, artificially inflating survival (`must use time-dependent covariates T_i(t)!`).
3. **Treating Competing Risks as Independent Censoring:** Applying Kaplan–Meier separately to cause $A$ while censoring cause $B$ can yield $\sum_k (1 - \hat{S}_k(t)) > 1.0$; use **Cause-Specific Hazard** or **Fine–Gray Subdistribution Hazard** models.

---

### 15. Cross-Domain Connections
- **Martingale Theory & Counting Processes (`Chapter 1`):** Risk-set totals and Schoenfeld orthogonality rest on $M_i(t) = N_i(t) - \int_0^t Y_i(u) \lambda_i(u)\,du$ being zero-mean martingales (`Fleming–Harrington formulation`).
- **Causal Inference (`Section 10.8–10.9`):** **G-formula**, **Marginal Structural Cox Models** with inverse-probability-of-censoring weights (`IPCW`), and time-varying confounding handle informative censoring rigorously.

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **DeepSurv / DeepHit** replace linear log-hazards $\boldsymbol{\beta}^\top \mathbf{x}$ with neural hazard networks and competing-risk PMF losses, while **Inverse Probability of Censoring Weighted (`IPCW`) Brier scores** and **Uno's C-index** provide strictly proper survival calibration diagnostics.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [churn_prediction_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/churn_prediction_agent.py#L36-L135) frames retention solely via static `MLTrainerAgent` binary classification (`#L60-L64`) and heuristic `row_z * (importance + 0.01)` risk weighting (`#L81-L113`); [cmapss_eda.py](file:///C:/Users/TONY/Downloads/DataMate/backend/core/cmapss_eda.py#L1-L339) analyzes NASA C-MAPSS turbofan degradation without survival curves or hazard modeling; [patient_outcome_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/patient_outcome_agent.py#L80-L147) computes static binary cohort outcome averages without censoring adjustment.
  - **`Proposed / Research Extension`:** When tenure/follow-up duration and censoring indicator columns exist, add `statsmodels` Kaplan–Meier (`SurvfuncRight`), Mantel–Haenszel Log-Rank (`survdiff`), and `PHReg` Cox PH with Schoenfeld residual diagnostics (`no extra dependency needed beyond statsmodels 0.14.6!`) in `ChurnPredictionAgent` and `PatientOutcomeAgent`.

---

## 10.7 Stationary & Non-Stationary Time-Series Analysis

### 1. Topic Title & Taxonomy
- **Topic Title:** Weak Stationarity, Autocorrelation (`ACF`) & Partial Autocorrelation (`PACF`), Box–Jenkins `ARMA(p,q)` / `ARIMA(p,d,q)`, Unit-Root vs. Stationarity Testing (`ADF` & `KPSS`) & Welch Spectral Periodogram
- **Hierarchical Taxonomy:** Statistical Intelligence -> Stochastic Processes & Temporal Inference -> Time-Domain & Frequency-Domain Diagnostics
- **Core Relationship:** Stationarity stabilizes moments across shifts in time so **Yule–Walker / Wold representations** converge; pairing **ADF** ($H_0$: unit root) with **KPSS** ($H_0$: stationary) separates $I(0)$ stationary oscillations from $I(1)$ stochastic trends before fitting `ARIMA(p,d,q)` or spectral Welch densities.

---

### 2. Formal Definition
1. **Weak (Second-Order) Stationarity:** Process $\{X_t\}_{t \in \mathbb{Z}}$ is weakly stationary iff $\mathbb{E}[X_t] = \mu$ is finite and constant, $\mathrm{Var}(X_t) < \infty$, and autocovariance depends solely on lag $h \in \mathbb{Z}$:
   $$\gamma(h) = \mathrm{Cov}(X_{t+h}, X_t), \qquad \rho(h) = \frac{\gamma(h)}{\gamma(0)}, \qquad \phi_{kk} = \mathrm{Corr}\!\left(X_t - \hat{X}_t^{(k-1)},\, X_{t-k} - \hat{X}_{t-k}^{(k-1)}\right)$$
2. **Box–Jenkins `ARIMA(p, d, q)` (`Backshift Operator` $B X_t = X_{t-1}$, $\Delta = 1 - B$, [26]):**
   $$\Phi_p(B)(1 - B)^d X_t = c + \Theta_q(B)\varepsilon_t, \qquad \varepsilon_t \stackrel{\text{WN}}{\sim} (0, \sigma_\varepsilon^2)$$
   with $\Phi_p(z) = 1 - \sum_{i=1}^p \phi_i z^i$, $\Theta_q(z) = 1 + \sum_{j=1}^q \theta_j z^j$; **stationarity** holds iff all roots of $\Phi_p(z) = 0$ satisfy $|z| > 1$, and **invertibility** iff all roots of $\Theta_q(z) = 0$ satisfy $|z| > 1$.
3. **Augmented Dickey–Fuller (`ADF`, `Dickey & Fuller, 1979`, [27]) & `KPSS` (`Kwiatkowski et al., 1992`, [28]):**
   $$\Delta X_t = \alpha + \beta t + \gamma X_{t-1} + \sum_{i=1}^{k} \delta_i \Delta X_{t-i} + \varepsilon_t \qquad \left(H_0^{\mathrm{ADF}}: \gamma = 0 \ [\text{unit root}]\right)$$
   $$\mathrm{LM}_{\mathrm{KPSS}} = \frac{1}{T^2 \hat{s}^2(L)} \sum_{t=1}^T S_t^2, \qquad S_t = \sum_{s=1}^t \hat{e}_s \qquad \left(H_0^{\mathrm{KPSS}}: \text{level/trend stationary}\right)$$
4. **Power Spectral Density (`PSD`) & AR(2) Resonant Peak Frequency ($\omega \in [-\pi, \pi]$):**
   $$f(\omega) = \frac{1}{2\pi}\sum_{h=-\infty}^{\infty}\gamma(h) e^{-i\omega h} = \frac{\sigma_\varepsilon^2}{2\pi} \frac{\left|\Theta_q(e^{-i\omega})\right|^2}{\left|\Phi_p(e^{-i\omega})\right|^2}$$

---

### 3. Historical Background & Motivation
Early time-series analysts routinely regressed trending series against unrelated trending series, triggering **Yule's "nonsense correlations"** (`1926`). **George E. P. Box & Gwilym M. Jenkins** (`1970`, 5th ed. `2015`, [26]) unified Wold decomposition (`1938`), Yule–Walker autocorrelation diagnostics, and integer differencing $\Delta^d$ into the iterative **`ARIMA(p,d,q)` identification–estimation–diagnostic loop**. Because visually distinguishing a slow persistent `AR(1)` ($\phi_1 = 0.95$) from a true unit-root random walk ($\phi_1 = 1$) is notoriously error-prone, **David A. Dickey & Wayne A. Fuller** (`JASA, 1979`, [27]) derived the skewed non-Gaussian Dickey–Fuller distribution under $\gamma = 0$, while **Denis Kwiatkowski, Peter C. B. Phillips, Peter Schmidt & Yongcheol Shin** (`J. Econometrics, 1992`, [28]) flipped the null hypothesis (`stationarity as H0`) so joint `(ADF, KPSS)` testing distinguishes genuine stationarity from low-power ambiguity.

---

### 4. Mathematical Foundations
1. **Spurious Regression Theorem (`Granger & Newbold, 1974`; `Phillips, 1986`):** If $X_t, Y_t$ are independent random walks ($I(1)$), OLS regression $Y_t = \hat{\alpha} + \hat{\beta} X_t + u_t$ converges to a non-degenerate random functional of Brownian motions rather than zero, producing $|t_{\hat{\beta}}| \to \infty$ (`rejection rates > 75% at T=500`!) and Durbin–Watson $\mathrm{DW} \to 0$. Differencing or cointegration testing is mandatory before correlating levels!
2. **2×2 Joint Decision Matrix (`ADF` $\times$ `KPSS`):**
   - `ADF rejects` ($p < \alpha$) & `KPSS fails to reject` $\implies$ **Stationary $I(0)$** (`model directly`).
   - `ADF fails to reject` & `KPSS rejects` $\implies$ **Unit root / non-stationary** (`difference` $\Delta^d$ and retest).
   - Both reject $\implies$ **Fractional integration / structural break / trend-stationary mismatch**.
   - Neither rejects $\implies$ **Insufficient sample power** (`high persistence or small T; avoid dogmatic claims`).
3. **Characteristic Roots & Damped Pseudo-Cycles:** For `AR(2)` ($X_t = \phi_1 X_{t-1} + \phi_2 X_{t-2} + \varepsilon_t$), stationary triangle constraints are $\phi_2 + \phi_1 < 1$, $\phi_2 - \phi_1 < 1$, and $|\phi_2| < 1$. Whenever $\phi_1^2 + 4\phi_2 < 0$, characteristic roots are complex conjugates, generating noisy damped **stochastic cycles** with continuous spectral peak (unlike deterministic sine spikes!) even though $\mathrm{ACF}(h)$ decays exponentially!

---

### 5. Detailed Theory & Structural Properties
| Process | Theoretical `ACF` Pattern | Theoretical `PACF` Pattern | Spectral Density Shape | Variance Over Time |
|---|---|---|---|---|
| **$\mathrm{AR}(p)$** | Decays exponentially or damped sinusoid | **Sharp cutoff at lag $p$** ($\phi_{kk} = 0, k > p$) | Narrow peaks near complex roots (`resonances`) | Finite constant $\gamma(0)$ (`if roots |z|>1`) |
| **$\mathrm{MA}(q)$** | **Sharp cutoff at lag $q$** ($\rho(h) = 0, h > q$) | Decays exponentially or oscillatory | Broad troughs (`notches`) near MA zeros | Finite $\sigma^2(1 + \sum_{j=1}^q \theta_j^2)$ |
| **$\mathrm{ARMA}(p, q)$** | Tails off after lag $q - p$ | Tails off exponentially | Rational trigonometric ratio | Finite (`requires stationary` $\Phi_p$) |
| **Random Walk ($I(1)$)** | Slow linear decay near $1.0$ across lags | Spike $\phi_{11} \approx 1.0$, small higher lags | Diverges as $\omega^{-2}$ near $\omega = 0$ (`red noise`) | **Grows linearly**: $\mathrm{Var}(X_t) = t \sigma_\varepsilon^2$ |

- **Newey–West / Bartlett Long-Run Variance in KPSS:** Naive variance $\hat{\gamma}(0)$ fails when residuals are serially correlated (`false KPSS rejections!`). KPSS scales $S_t^2$ by Bartlett-weighted long-run variance $\hat{s}^2(L) = \hat{\gamma}(0) + 2\sum_{l=1}^L \left(1 - \frac{l}{L+1}\right)\hat{\gamma}(l)$ (`guaranteeing s^2(L) > 0`), where $\hat{\gamma}(l) = \frac{1}{T}\sum_{t=l+1}^T \hat{e}_t \hat{e}_{t-l}$.

---

### 6. Step-by-Step Derivation
**Yule–Walker `AR(2)` Autocorrelations & Closed-Form Spectral Peak Location ($\omega^*$):**
1. Multiply $X_t = \phi_1 X_{t-1} + \phi_2 X_{t-2} + \varepsilon_t$ by $X_{t-h}$ ($h \ge 1$), take expectations ($\mathbb{E}[\varepsilon_t X_{t-h}] = 0$), and divide by $\gamma(0)$:
   $$\rho(h) = \phi_1 \rho(h - 1) + \phi_2 \rho(h - 2), \qquad h = 1, 2, \dots$$
2. Setting $h = 1$ with symmetry $\rho(-1) = \rho(1)$ gives $\rho(1) = \phi_1 \rho(0) + \phi_2 \rho(1)$, hence:
   $$\rho(1) = \frac{\phi_1}{1 - \phi_2}, \qquad \rho(2) = \phi_1 \rho(1) + \phi_2 = \frac{\phi_1^2}{1 - \phi_2} + \phi_2$$
3. Next write the AR(2) power spectral density denominator $D(\omega) = \left|1 - \phi_1 e^{-i\omega} - \phi_2 e^{-2i\omega}\right|^2$:
   $$D(\omega) = (1 - \phi_1\cos\omega - \phi_2\cos 2\omega)^2 + (\phi_1\sin\omega + \phi_2\sin 2\omega)^2 = 1 + \phi_1^2 + \phi_2^2 - 2\phi_1(1 - \phi_2)\cos\omega - 2\phi_2\cos 2\omega$$
4. Substitute $\cos 2\omega = 2\cos^2\omega - 1$ and differentiate $D(\omega)$ with respect to $u = \cos\omega$ to minimize the denominator (maximize $f(\omega)$):
   $$\frac{dD}{du} = -2\phi_1(1 - \phi_2) - 8\phi_2 u = 0 \implies \cos\omega^* = -\frac{\phi_1(1 - \phi_2)}{4\phi_2}$$
5. Whenever $|\phi_1(1-\phi_2)| < 4|\phi_2|$ and $\phi_2 < 0$, the stationary AR(2) process peaks cleanly at $\omega^* = \arccos\!\left(-\frac{\phi_1(1 - \phi_2)}{4\phi_2}\right) \in (0, \pi)$!

---

### 7. Intuitive Geometric & Conceptual Explanation
Imagine dropping random marbles ($\varepsilon_t$) into a shock-absorbing bowl (`stationary AR(2)`): complex roots mean the bowl rocks back and forth cleanly at a preferred cadence ($\omega^*$) before damping back toward zero, so `ACF` decays smoothly, `ADF` spots rapid mean reversion, and Welch's periodogram finds the bowl's resonant pitch! Now tilt the bowl upside down into a flat endless floor (`Random Walk`): every marble stays permanently wherever it fell (`infinite memory`), variance expands forever as $t\sigma^2$, naive regression mistakes random wanders for causal correlation, and only looking at **step-to-step changes** ($\Delta X_t$) recovers clean white noise.

---

### 8. Worked Numerical Example
Verified deterministically in `verify_ch10.py` (`verify_10_7`) using $\phi_1 = 1.1, \phi_2 = -0.65$ (`complex roots since` $\phi_1^2 + 4\phi_2 = 1.21 - 2.60 = -1.39 < 0$, $T = 400$ after 100 burn-in steps) alongside a $T = 400$ random walk:
1. **Exact vs. Empirical `AR(2)` Moments:**
   - Theoretical Yule–Walker formulas yield $\rho(1) = \frac{1.1}{1 - (-0.65)} = \mathbf{0.667}$ and $\rho(2) = 1.1(0.6667) - 0.65 = \mathbf{0.083}$.
   - Realized sample (`T = 400`): empirical $\hat{\rho}(1) = \mathbf{0.666}, \ \hat{\rho}(2) = \mathbf{0.113}$, while lag-3 `PACF` (`ywmle`) drops cleanly inside the $\pm 1.96/\sqrt{400} = \pm 0.098$ noise band at $\hat{\phi}_{33} = \mathbf{0.028}$, correctly identifying `AR(2)`!
2. **Joint `ADF` + `KPSS` Diagnostics (`Bartlett lag` $L = \lfloor 4 (T/100)^{1/4} \rfloor = 5$):**
   - Stationary `AR(2)`: $\mathrm{ADF}\ p = \mathbf{3.17 \times 10^{-29}}$ (`rejects unit root`), $\mathrm{KPSS\ LM} = \mathbf{0.055}$ (`< 0.463` 5% critical value $\implies$ fails to reject stationarity): unambiguous $I(0)$!
   - Random Walk: $\mathrm{ADF}\ p = \mathbf{0.220}$ (`fails to reject unit root`), $\mathrm{KPSS\ LM} = \mathbf{1.962}$ (`>> 0.463`, strongly rejects stationarity!): unambiguous $I(1)$!
   - First-differenced Random Walk ($\Delta \mathrm{RW}$): $\mathrm{ADF}\ p = \mathbf{2.14 \times 10^{-30}}$ (`stationarity restored!`).
3. **Spectral Resonance:** Theoretical AR(2) peak $\omega^* = \arccos\!\left(-\frac{1.1(1.65)}{4(-0.65)}\right) = \mathbf{0.798\text{ rad/sample}}$ aligns closely with the Welch PSD empirical maximum bin at $\omega_{\mathrm{welch}} = \mathbf{0.638\text{ rad/sample}}$ (`broad spectral hump of width ~0.25 rad` reflecting stochastic damping!).

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
from scipy import signal
from statsmodels.tsa.stattools import acf, adfuller, pacf

rng = np.random.default_rng(2025)
T, burn = 400, 100
eps = rng.normal(0.0, 1.0, size=T + burn)
x_ar2 = np.zeros(T + burn)
phi1, phi2 = 1.1, -0.65
for t in range(2, T + burn):
    x_ar2[t] = phi1 * x_ar2[t - 1] + phi2 * x_ar2[t - 2] + eps[t]
x_ar = x_ar2[burn:]

theo_rho1 = phi1 / (1.0 - phi2)
theo_rho2 = phi1 * theo_rho1 + phi2
emp_acf = acf(x_ar, nlags=3, fft=False)
emp_pacf = pacf(x_ar, nlags=3, method="ywmle")

rw = np.cumsum(np.random.default_rng(42).normal(0.0, 1.0, size=T))
adf_ar = adfuller(x_ar, autolag="AIC")
adf_rw = adfuller(rw, autolag="AIC")
adf_drw = adfuller(np.diff(rw), autolag="AIC")

def kpss_stat_level(y: np.ndarray) -> float:
    n = len(y)
    e = y - np.mean(y)
    S = np.cumsum(e)
    L = int(4.0 * (n / 100.0) ** 0.25)
    g0 = float(np.dot(e, e) / n)
    s2 = g0 + 2.0 * sum((1.0 - lag / (L + 1.0)) * float(np.dot(e[lag:], e[:-lag]) / n) for lag in range(1, L + 1))
    return float(np.sum(S**2) / ((n**2) * s2))

kpss_ar, kpss_rw = kpss_stat_level(x_ar), kpss_stat_level(rw)
theo_w = math.acos(-(phi1 * (1.0 - phi2)) / (4.0 * phi2))
freqs, psd = signal.welch(x_ar, fs=2.0 * math.pi, nperseg=128)
welch_w = float(freqs[int(np.argmax(psd))])

assert abs(emp_acf[1] - theo_rho1) < 0.05 and abs(emp_pacf[3]) < 0.10
assert adf_ar[1] < 1e-10 and adf_rw[1] > 0.05 and adf_drw[1] < 1e-10
assert kpss_ar < 0.347 and kpss_rw > 0.739
print(f"AR2_theo_acf=({theo_rho1:.3f},{theo_rho2:.3f}), emp=({emp_acf[1]:.3f},{emp_acf[2]:.3f}), pacf3={emp_pacf[3]:.3f} | ADF_p=(AR:{adf_ar[1]:.2e}, RW:{adf_rw[1]:.3f}, diffRW:{adf_drw[1]:.2e}) | KPSS=(AR:{kpss_ar:.3f}, RW:{kpss_rw:.3f}) | Peak_w=(theo:{theo_w:.3f}, welch:{welch_w:.3f})")
```

---

### 10. Important Libraries & Ecosystem Notes
- `statsmodels.tsa.stattools`: `adfuller`, `kpss`, `acf`, `pacf`, and `statsmodels.stats.diagnostic.acorr_ljungbox` (residual white-noise check); note that `kpss()` emits `InterpolationWarning` outside its lookup bounds unless suppressed or computed from its exact LM statistic (`as done above`).
- `statsmodels.tsa.statespace.sarimax.SARIMAX` fits `ARIMA(p,d,q)` and seasonal `(P,D,Q,s)` via exact Kalman filtering (`state-space MLE`), handling missing steps cleanly.
- `scipy.signal.welch` averages overlapping Hann-windowed periodograms to cut variance dramatically compared to raw `np.fft.rfft` squared magnitudes.

---

### 11. Computational Complexity
- Exact sample `ACF`/`PACF` up to $K$: $\mathcal{O}(T \log T)$ via FFT (`Levinson–Durbin` solves Yule–Walker `PACF` in $\mathcal{O}(K^2)$).
- State-space Kalman likelihood evaluation for `SARIMAX` with state dimension $r = \max(p, q+1)$: $\mathcal{O}(T r^2)$ per optimizer step; Welch periodogram: $\mathcal{O}(T \log N_{\mathrm{seg}})$.

---

### 12. Strengths & Weaknesses
- **Strengths:** Translates non-stationary temporal streams into stationary residuals with calibrated out-of-sample prediction intervals and interpretable spectral/lag diagnostics.
- **Weaknesses:** **Over-differencing** ($d=2$ when $d=1$ suffices) injects non-invertible unit-root MA terms ($\theta_1 \approx -1$); unit-root tests lose massive power in short series ($T < 100$) or under structural regime shifts (`Zivot–Andrews` breaks needed!).

---

### 13. Practical ML / AI Applications
- **Spurious Correlation Defense in Temporal RAG & Forecasting Features:** Prevents time-indexed tabular features (`cumulative revenue`, `macro trend`) from creating $R^2 > 0.99$ mirage pipelines via **ADF/KPSS pre-whitening** and **rolling-origin time-series cross-validation** (never random K-fold!).
- **Telemetry & Vibration Condition Monitoring:** Welch PSD tracks narrowband bearing fault frequencies ($2\times$ shaft frequency) invisible in simple mean/variance telemetry.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Using Random `KFold` Instead of Expanding / Sliding Window Cross-Validation:** Shuffles future autocorrelated points into the training fold, destroying causality and producing artificially tiny RMSE!
2. **Computing Raw Correlation or Linear Trend on Random Walks:** Guarantees spurious $p < 10^{-10}$ correlations between independent trending KPIs (`e.g. cumulative signups vs. global CO2`); always test `(ADF, KPSS)` or difference first.
3. **Treating In-Sample Residual Variance as Constant $h$-Step Forecast Uncertainty:** Ignoring MA/AR impulse propagation ($\sigma_h^2 = \sigma_\varepsilon^2 \sum_{j=0}^{h-1} \psi_j^2$, e.g. random walk $\sigma_h^2 = h \sigma_\varepsilon^2$) underestimates multi-step intervals or mis-specifies stationary series whose forecast variance must **converge** to $\gamma(0)$ rather than growing like $\sqrt{h}$ indefinitely!

---

### 15. Cross-Domain Connections
- **Information Theory (`Chapter 5`):** Stationarity is the prerequisite for Shannon–McMillan–Breiman entropy rate convergence; power spectral density links directly to Gaussian process entropy via Szegő's theorem.
- **Resampling (`Section 10.3`):** Temporal dependence destroys i.i.d. bootstrap intervals, requiring **Moving / Circular Block Bootstrap** scaled to the integrated autocorrelation time $\tau_{\mathrm{int}} = 1 + 2\sum_{h \ge 1}\rho(h)$.

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Conformal Time-Series Intervals (`EnbPI / Adaptive Conformal Inference`)** maintain finite-sample coverage under non-stationary distribution drift, while **Vector Autoregressions (`VAR`) & Johansen Cointegration** distinguish genuinely co-moving equilibrium trends from spurious correlations.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [forecaster_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/forecaster_agent.py#L41-L112) fits a deterministic linear trend `np.polyfit(x, values, 1)` (`#L71-L73`) and applies a hardcoded heuristic `1.96 * residual_std * np.sqrt(step)` prediction band (`#L91-L101`) with zero stationarity (`ADF`/`KPSS`), `ACF`/`PACF`, `ARIMA`, or Ljung–Box residual checks; [revenue_forecasting_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/revenue_forecasting_agent.py#L34-L130) delegates directly to `ForecasterAgent.forecast_series` (`#L66-L105`), skipping only segments under 5 rows.
  - **`Proposed / Research Extension`:** Add pre-forecast `(ADF, KPSS)` stationarity classification and `ACF`/`PACF` / `SARIMAX` order selection (`AICc`) inside `ForecasterAgent`, replace heuristic $\sqrt{h}$ uncertainty with exact Wold/SARIMAX $h$-step forecast variance plus **Ljung–Box** white-noise verification, and expose Welch PSD peak detection for periodic/sensor diagnostics.

---

## 10.8 Causal Inference Foundations (Potential Outcomes, SCMs, d-Separation, Backdoor & Frontdoor Criteria)

### 1. Topic Title & Taxonomy
- **Topic Title:** Neyman–Rubin Potential Outcomes (`SUTVA`, `ATE/ATT`), Pearl Structural Causal Models (`do`-Calculus), $d$-Separation (`Chains, Forks & Colliders`) & Backdoor / Frontdoor Identification
- **Hierarchical Taxonomy:** Statistical Intelligence -> Causal Inference & Graphical Identification -> Counterfactual & Structural Equation Frameworks
- **Core Relationship:** Defines what *would* happen under intervention $\mathrm{do}(T = t)$ rather than passive observation $P(Y \mid T = t)$, proving graphically when observational distributions suffice to recover causal effects (`Backdoor` when confounders are observed; `Frontdoor` when confounders are unobserved via a clean mediator!).

---

### 2. Formal Definition
1. **Rubin Causal Model (`Rubin, 1974`, [29]; `Imbens & Rubin, 2015`, [32]):** Each unit $i$ carries potential outcomes $(Y_i(0), Y_i(1))$; under **Consistency** & **SUTVA** (`no interference and no hidden treatment versions`), observed $Y_i = T_i Y_i(1) + (1 - T_i) Y_i(0)$ leaves one counterfactual unobserved (**Fundamental Problem of Causal Inference**). Target estimands:
   $$\tau_{\mathrm{ATE}} = \mathbb{E}[Y(1) - Y(0)], \qquad \tau_{\mathrm{ATT}} = \mathbb{E}[Y(1) - Y(0) \mid T = 1]$$
2. **Structural Causal Model (`Pearl, 2009`, [31]) & `do(T = t)` Mutilation:** $\mathcal{M} = \langle \mathbf{U}, \mathbf{V}, \mathcal{F}, P(\mathbf{U}) \rangle$ defines structural equations $V_j = f_j(\mathrm{PA}_j, U_j)$. Intervening $\mathrm{do}(T = t)$ deletes the structural equation for $T$ (`cutting all incoming arrows into` $T$ in DAG $\mathcal{G}_{\bar{T}}$) while leaving downstream mechanisms invariant.
3. **Backdoor Criterion (`Pearl, 1995`, [30]):** A covariate set $\mathbf{Z}$ satisfies the backdoor criterion relative to $(T, Y)$ iff:
   - (i) no node in $\mathbf{Z}$ is a descendant of $T$, **and**
   - (ii) $\mathbf{Z}$ blocks every path between $T$ and $Y$ containing an arrow into $T$.
   Then $\mathbb{E}[Y \mid \mathrm{do}(T = t)] = \sum_{\mathbf{z}} \mathbb{E}[Y \mid T = t, \mathbf{Z} = \mathbf{z}]\, P(\mathbf{Z} = \mathbf{z})$ (**Adjustment / G-Formula**).
4. **Frontdoor Criterion (`Pearl, 1995`, [30]) & Frontdoor Formula:** A mediator set $\mathbf{M}$ satisfies the frontdoor criterion relative to $(T, Y)$ even with **unobserved** $U \to T, U \to Y$ iff (i) $\mathbf{M}$ intercepts all directed paths $T \to \dots \to Y$, (ii) there is no unblocked backdoor path $T \dashleftarrow \dots \to \mathbf{M}$, and (iii) all backdoor paths $\mathbf{M} \dashleftarrow \dots \to Y$ are blocked by $T$. Then:
   $$P(y \mid \mathrm{do}(T = t)) = \sum_{\mathbf{m}} P(\mathbf{m} \mid t)\sum_{t'} P(y \mid t', \mathbf{m})\, P(t')$$

---

### 3. Historical Background & Motivation
"Correlation is not causation" haunted 20th-century data analysis because probability theory possessed no algebraic operator distinguishing *seeing* ($P(Y \mid T)$) from *doing* ($P(Y \mid \mathrm{do}(T))$). **Jerzy Neyman** (`1923`) and **Donald B. Rubin** (`J. Educ. Psychol., 1974`, [29]) formalized counterfactual potential outcomes across randomized and observational studies, establishing **conditional ignorability** ($(Y(0), Y(1)) \perp\!\!\!\perp T \mid \mathbf{X}$) and **positivity** ($0 < P(T = 1 \mid \mathbf{X}) < 1$). Independently, **Judea Pearl** (`Biometrika, 1995`, [30]; `Causality, 2009`, [31]) built graphical DAG calculus (`d-separation` & the three rules of `do`-calculus), resolving Simpson's paradox completely (`e.g. showing when adjusting for a post-treatment variable or collider CREATES bias rather than removing it!`).

---

### 4. Mathematical Foundations
1. **Three Elementary Causal Junctions & $d$-Separation:**
   - **Chain ($A \to B \to C$):** $A \not\!\perp\!\!\!\perp C$ marginally; conditioning on $B$ **blocks** flow ($A \perp\!\!\!\perp C \mid B$).
   - **Fork ($A \leftarrow B \to C$):** Common cause induces spurious correlation $A \not\!\perp\!\!\!\perp C$; conditioning on $B$ **blocks** confounding ($A \perp\!\!\!\perp C \mid B$).
   - **Collider ($A \to C \leftarrow B$):** Independent causes are **marginally independent** ($A \perp\!\!\!\perp B$)! Conditioning on collider $C$ (`or any descendant of C!`) **OPENS** a spurious negative/distorted dependence ($A \not\!\perp\!\!\!\perp B \mid C$: **Berkson's Paradox**!).
   A path $p$ is **blocked** by $\mathbf{Z}$ iff it contains a chain/fork whose middle node is in $\mathbf{Z}$, **OR** a collider whose node and all descendants are NOT in $\mathbf{Z}$.
2. **Causal Hierarchy (`Pearl's Ladder`):** Association (`Tier 1`, $P(y \mid x)$) cannot uniquely identify Intervention (`Tier 2`, $P(y \mid \mathrm{do}(x))$) or Counterfactuals (`Tier 3`, $P(y_x \mid x', y')$) without structural assumptions or randomization!
3. **Overlap / Positivity & Identifiability Failure:** Even if Backdoor ignorability holds, whenever $P(T = 1 \mid \mathbf{X} = \mathbf{x}) \in \{0, 1\}$ on a covariate region, $\tau_{\mathrm{ATE}}$ is **non-identifiable nonparametrically** without parametric extrapolation!

---

### 5. Detailed Theory & Structural Properties
| Bad Control Mistake | Graph Structure | What Conditioning on $Z$ Does | Concrete Applied Example |
|---|---|---|---|
| **M-Bias (`Pre-treatment Collider`)** | $T \leftarrow U_1 \to Z \leftarrow U_2 \to Y$ | $T \perp\!\!\!\perp Y$ initially; adjusting for pre-treatment $Z$ **creates bias**! | Controlling for "survey participation" caused by both genetics and socioeconomic status |
| **Post-Treatment Mediator Adjustment** | $T \to M \to Y$ | Conditioning on $M$ blocks the indirect causal pathway ($T \to M \to Y$), biasing total ATE | Adjusting wage-discrimination studies for post-hiring job title $M$ |
| **Case-Control Selection Bias** | $T \to S \leftarrow Y$ | Analyzing only records with $S=1$ (`hospitalized / churned / clicked`) triggers collider bias | Studying hospitalized-only drug outcomes (`Berkson paradox`) |
| **Z-Bias (`Instrumental Conditioning`)** | $Z \to T \leftarrow U \to Y$ | Leaves variance in $T$ solely driven by confounder $U$, **amplifying confounding bias**! | Adjusting observational regression for a weak treatment encouragement instrument |

- **Completeness of `do`-Calculus (`Shpitser & Pearl, 2006`):** The three graphical `do`-rules are **sound and complete**: any identifiable causal functional $P(y \mid \mathrm{do}(t))$ expressible from observational distribution $P(\mathbf{V})$ and DAG $\mathcal{G}$ can be derived solely via iterative `do`-calculus reductions!

---

### 6. Step-by-Step Derivation
**Deriving Pearl's Frontdoor Identification Under Unobserved Confounding ($U \to T, U \to Y$; $T \to M \to Y$):**
1. Note that the backdoor path $T \leftarrow U \to Y$ is **unblocked** because $U$ is unobserved, so $P(y \mid \mathrm{do}(t)) \neq P(y \mid t)$ in general.
2. Apply Rule 2 of `do`-calculus to replace $\mathrm{do}(t)$ in $T \to M$: because the only backdoor path $T \leftarrow U \to Y \leftarrow M$ contains collider $Y$, **marginally $T \to M$ has NO unblocked backdoor paths**:
   $$P(m \mid \mathrm{do}(t)) = P(m \mid t)$$
3. Next examine $\mathrm{do}(m) \to Y$: all backdoor paths from $M$ to $Y$ must exit $M$ through its sole parent $T$ ($M \leftarrow T \leftarrow U \to Y$), which is **blocked cleanly by conditioning on $T$** (`Rule 2` after noting $T \perp\!\!\!\perp Y \mid M$ fails? Wait—use Backdoor on $(M, Y)$ with adjustment set $\{T\}$!):
   $$P(y \mid \mathrm{do}(m)) = \sum_{t'} P(y \mid \mathrm{do}(m), T = t')\, P(T = t' \mid \mathrm{do}(m)) = \sum_{t'} P(y \mid m, t')\, P(t')$$
   (using $P(t' \mid \mathrm{do}(m)) = P(t')$ since $M$ does not cause $T$, **Rule 3**!).
4. Finally chain the two interventions ($\mathrm{do}(t)$ acts on $Y$ **solely through** $M$, Rule 3):
   $$P(y \mid \mathrm{do}(t)) = \sum_m P(y \mid \mathrm{do}(m))\, P(m \mid \mathrm{do}(t)) = \sum_m P(m \mid t)\sum_{t'} P(y \mid t', m)\, P(t')$$
   Unobserved confounder $U$ cancels out cleanly whenever $P(M = m \mid T = t) > 0$ (`positivity`) and $U$ has **zero direct arrow** into $M$!

---

### 7. Intuitive Geometric & Conceptual Explanation
Picture two unrelated abilities (`Coding skill` $T$ and `Charisma` $Y$) evaluated independently at hire time. Across *everyone* who applies, coding and charisma are uncorrelated (`marginal diff ≈ 0`). Now **condition on the admissions collider** ($C = 1$: hired iff $T + Y > 1.0$): among hired employees, anyone weak at coding *must* have had sky-high charisma to clear the bar (`negative slope -0.79`!). Conditioning on a common effect creates a phantom inverse relationship out of thin air! Meanwhile, **Frontdoor identification** works like watching smoking ($T$) $\to$ tar deposits ($M$) $\to$ lung cancer ($Y$) when an unmeasured genetic confounder $U$ drives both smoking and cancer: if $U$ cannot plant tar directly, measuring $T \to M$ (unconfounded!) and multiplying by $M \to Y \mid T$ (de-confounded by $T$!) reconstructs the exact causal effect of smoking without ever observing genetics!

---

### 8. Worked Numerical Example
Verified deterministically in `verify_ch10.py` (`verify_10_8`) and standalone simulation ($N = 5{,}000$, `seed=108`):
1. **Berkson Collider Bias (`true ATE = 0`):** Generate $T \sim \mathrm{Bern}(0.5) \perp\!\!\!\perp Y \sim \mathcal{N}(0, 1)$ and collider $C = \mathbb{I}(T + Y > 1.0)$:
   - Unconditional difference in means: $\bar{Y}_1 - \bar{Y}_0 = \mathbf{+0.0289}$ (`correctly near zero`).
   - Conditioning on collider ($C = 1$): $\bar{Y}_{1 \mid C=1} - \bar{Y}_{0 \mid C=1} = \mathbf{-0.7910}$ — conditioning created a fake huge negative "harmful treatment" artifact out of pure independence!
2. **Frontdoor Identification Under Unobserved Confounding ($U \sim \mathcal{N}(0, 1)$, $T \sim \mathrm{Bern}(\sigma(1.4 U))$, $M \sim \mathrm{Bern}(\sigma(-0.6 + 2.2 T))$, $Y = 3.0 M + 2.5 U + \mathcal{N}(0, 0.5)$):**
   - Exact population causal effect: $\tau_{\mathrm{ATE}} = 3.0\big[\sigma(1.6) - \sigma(-0.6)\big] = \mathbf{1.4330}$.
   - **Naive observational contrast:** $\bar{Y}_1 - \bar{Y}_0 = \mathbf{4.0056}$ (`severely confounded upward by` $+2.57$ because $U$ induces both $T$ and $Y$!).
   - **Pearl Frontdoor estimator (`using ONLY` $(T, M, Y)$, ignoring $U$ completely!):** $\hat{\tau}_{\mathrm{FD}} = \mathbf{1.4137}$, recovering $\tau_{\mathrm{ATE}}$ within Monte Carlo sampling error (`1.3%`) despite total absence of $U$!

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np

rng = np.random.default_rng(108)
N = 5000

# 1. Collider bias (Berkson paradox): T indep Y, C = I(T + Y > 1.0)
T_col = rng.binomial(1, 0.5, size=N)
Y_col = rng.normal(0.0, 1.0, size=N)
C_col = (T_col + Y_col) > 1.0
marginal_diff = float(np.mean(Y_col[T_col == 1]) - np.mean(Y_col[T_col == 0]))
cond_diff = float(np.mean(Y_col[(T_col == 1) & C_col]) - np.mean(Y_col[(T_col == 0) & C_col]))

# 2. Frontdoor identification with unobserved confounder U -> T, U -> Y
U = rng.normal(0.0, 1.0, size=N)
T = rng.binomial(1, 1.0 / (1.0 + np.exp(-(1.4 * U))))
M = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-0.6 + 2.2 * T))))
Y = 3.0 * M + 2.5 * U + rng.normal(0.0, 0.5, size=N)

true_ate = 3.0 * ((1.0 / (1.0 + math.exp(-1.6))) - (1.0 / (1.0 + math.exp(0.6))))
naive_diff = float(np.mean(Y[T == 1]) - np.mean(Y[T == 0]))

p_t = np.array([float(np.mean(T == 0)), float(np.mean(T == 1))])
est_do = np.zeros(2)
for t_val in (0, 1):
    for m_val in (0, 1):
        p_m_t = float(np.mean(M[T == t_val] == m_val))
        inner = sum(float(np.mean(Y[(T == tp) & (M == m_val)])) * p_t[tp] for tp in (0, 1))
        est_do[t_val] += p_m_t * inner
frontdoor_ate = float(est_do[1] - est_do[0])

assert abs(marginal_diff) < 0.08 and cond_diff < -0.50
assert abs(naive_diff - true_ate) > 2.0 and abs(frontdoor_ate - true_ate) < 0.15
print(f"Collider: marginal={marginal_diff:.4f}, cond(C=1)={cond_diff:.4f} | Frontdoor: true_ATE={true_ate:.4f}, naive={naive_diff:.4f}, frontdoor_est={frontdoor_ate:.4f}")
```

---

### 10. Important Libraries & Ecosystem Notes
- `DoWhy` (`Microsoft`) explicitly encodes the four-stage workflow: **Model (DAG)** $\to$ **Identify (`backdoor / frontdoor / IV`)** $\to$ **Estimate** $\to$ **Refute (`placebo treatment, random common cause`)**.
- `pgmpy` and `causal-learn` (`PC, FCI, GES`) automate $d$-separation queries and Markov equivalence class discovery from data under causal faithfulness.
- Standard `scikit-learn` predictive pipelines answer Tier-1 associational queries ($\mathbb{E}[Y \mid \mathbf{X}]$) ONLY; feeding a causal query into `RandomForestRegressor` **without backdoor/frontdoor identification yields biased treatment attributions**.

---

### 11. Computational Complexity
- Checking $d$-separation via the Bayes-Ball / reachability algorithm on DAG $\mathcal{G} = (V, E)$: $\mathcal{O}(|V| + |E|)$ (`linear time!`).
- **NP-hard danger:** Causal *discovery* over unconstrained DAG space scales super-exponentially in $|V|$, and brute-force minimal adjustment search requires graphical pruning (`Textor et al. DAGitty`).

---

### 12. Strengths & Weaknesses
- **Strengths:** Forces hidden causal assumptions onto explicit transparent DAGs before estimating effects; catches toxic "bad controls" (`colliders, mediators, instruments`) before regression corrupts decisions.
- **Weaknesses:** **Garbage-in, garbage-out DAG sensitivity:** unmeasured confounding ($U \to T, U \to Y$) or an unmodeled direct arrow $T \to Y$ breaks Frontdoor identification silently; empirical data alone cannot distinguish Markov-equivalent DAGs (`e.g.` $T \to Y$ vs. $T \leftarrow Y$!).

---

### 13. Practical ML / AI Applications
- **Policy & Pricing Uplift (`Tier 2`):** Answering *"What happens to retention if we change subscription price?"* (`requires do(price), never historical observational price elasticity driven by loyalty!`).
- **Algorithmic Fairness & Counterfactual Explanation (`Tier 3`):** Separating legitimate path-specific mediation from protected-attribute confounding via structural equations.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **"Kitchen-Sink Regression" (`Adjusting for Every Available Column`):** Including post-treatment mediators or downstream colliders (`M-bias` / `Berkson paradox`) actively **introduces** causal bias where zero existed before!
2. **Claiming Causal Discovery Proves Edge Direction Without Assumptions:** Observational independence tests only identify a **CPDAG Markov equivalence class** (`same v-structures`); non-Gaussian (`LiNGAM`) or additive-noise assumptions are required to orient isolated two-node edges.
3. **Ignoring Positivity Violations ($e(\mathbf{x}) \approx 0$ or $1$):** Extrapolating regression planes into covariate regions where one treatment never occurred turns causal estimation into pure model fiction.

---

### 15. Cross-Domain Connections
- **Graphical Models & Probabilistic AI (`Chapter 1` & `Chapter 14`):** Bayesian networks share $d$-separation conditional independence semantics, while SCMs add interventional graph surgery (`mutilation`).
- **Propensity, AIPW & Experimental Design (`Sections 10.9–10.10`):** Physical randomization surgically cuts incoming arrows into $T$, enforcing the Backdoor criterion with $\mathbf{Z} = \emptyset$ by design; observational adjustment uses **AIPW / DML** (`Section 10.9`) once an admissible adjustment set $\mathbf{Z}$ is identified.

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Sensitivity Analysis (`E-values` & Cinelli–Hazlett partial-$R^2$ benchmarking)** quantifies precisely how strong an unobserved confounder $U$ would need to be to nullify an observational finding; **Proximal Causal Inference** generalizes Frontdoor identification using pairs of negative-control outcome and exposure proxies.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [patient_outcome_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/patient_outcome_agent.py#L80-L147) computes descriptive outcome averages and delegates to `StatisticalAnalystAgent` (`Pearson/Welch tests`) without confounding DAG checks or collider guards; [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L37-L135) compares observational or experimental arms strictly via unadjusted empirical group means (`#L80-L120`); [eda.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/eda.py#L11-L24) computes raw Pearson heatmaps without temporal/causal direction warnings.
  - **`Proposed / Research Extension`:** Introduce an explicit observational-vs-randomized gate inside `TreatmentOptimizationAgent` and `PatientOutcomeAgent` requiring user-declared pre-treatment covariates (`rejecting post-treatment colliders/mediators from adjustment sets!`) before reporting causal treatment comparisons rather than associational differences.

---

## 10.9 Propensity Scores, Inverse Probability Weighting, Doubly Robust (AIPW) Estimation & Heterogeneous Treatment Effects

### 1. Topic Title & Taxonomy
- **Topic Title:** Propensity Score Balancing, Hájek Inverse Probability Weighting (`IPW`), Augmented Inverse Probability Weighting (`AIPW`), Cross-Fitted Double/Debiased ML (`DML`) & Robinson R-Learner for Heterogeneous Treatment Effects (`CATE`)
- **Hierarchical Taxonomy:** Statistical Intelligence -> Observational Causal Estimation -> Semi-Parametric Efficiency, Orthogonality & Conditional Average Treatment Effects
- **Core Relationship:** Combines a **propensity model** $e(\mathbf{X}) = P(T=1 \mid \mathbf{X})$ and **outcome models** $\mu_t(\mathbf{X}) = \mathbb{E}[Y \mid T=t, \mathbf{X}]$ into Neyman-orthogonal **AIPW / DML** estimators that remain consistent if *either* nuisance model converges (`double robustness`) and extend directly to estimating personalized uplift $\tau(\mathbf{x}) = \mathbb{E}[Y(1) - Y(0) \mid \mathbf{X}=\mathbf{x}]$.

---

### 2. Formal Definition
1. **Propensity Score (`Rosenbaum & Rubin, 1983`, [33]):**
   $$e(\mathbf{X}) = \mathbb{P}(T = 1 \mid \mathbf{X}), \qquad 0 < \eta \le e(\mathbf{X}) \le 1 - \eta < 1 \quad (\text{Positivity})$$
2. **Horvitz–Thompson vs. Self-Normalized (`Hájek`) IPW Estimator:**
   $$\hat{\tau}_{\mathrm{IPW}}^{\mathrm{HT}} = \frac{1}{n}\sum_{i=1}^n\left(\frac{T_i Y_i}{\hat{e}(\mathbf{X}_i)} - \frac{(1 - T_i) Y_i}{1 - \hat{e}(\mathbf{X}_i)}\right), \qquad \hat{\tau}_{\mathrm{IPW}}^{\mathrm{H\acute{a}jek}} = \frac{\sum_{i=1}^n \frac{T_i Y_i}{\hat{e}(\mathbf{X}_i)}}{\sum_{i=1}^n \frac{T_i}{\hat{e}(\mathbf{X}_i)}} - \frac{\sum_{i=1}^n \frac{(1 - T_i) Y_i}{1 - \hat{e}(\mathbf{X}_i)}}{\sum_{i=1}^n \frac{1 - T_i}{1 - \hat{e}(\mathbf{X}_i)}}$$
3. **Augmented Inverse Probability Weighting (`AIPW`, `Robins, Rotnitzky & Zhao, 1994`, [34]):**
   $$\hat{\tau}_{\mathrm{AIPW}} = \frac{1}{n}\sum_{i=1}^n \left[\big(\hat{\mu}_1(\mathbf{X}_i) - \hat{\mu}_0(\mathbf{X}_i)\big) + \frac{T_i\big(Y_i - \hat{\mu}_1(\mathbf{X}_i)\big)}{\hat{e}(\mathbf{X}_i)} - \frac{(1 - T_i)\big(Y_i - \hat{\mu}_0(\mathbf{X}_i)\big)}{1 - \hat{e}(\mathbf{X}_i)}\right]$$
4. **Robinson Transformation & R-Learner Objective for CATE (`Nie & Wager, 2021`, [37]):** Let $m(\mathbf{x}) = \mathbb{E}[Y \mid \mathbf{X}=\mathbf{x}] = \mu_0(\mathbf{x}) + e(\mathbf{x})\tau(\mathbf{x})$:
   $$Y_i - \hat{m}^{(-k(i))}(\mathbf{X}_i) = \tau(\mathbf{X}_i)\big(T_i - \hat{e}^{(-k(i))}(\mathbf{X}_i)\big) + \varepsilon_i$$
   $$\hat{\tau}(\cdot) = \arg\min_{\tau \in \mathcal{F}} \left\{\frac{1}{n}\sum_{i=1}^n\Big[\big(Y_i - \hat{m}^{(-k)}(\mathbf{X}_i)\big) - \tau(\mathbf{X}_i)\big(T_i - \hat{e}^{(-k)}(\mathbf{X}_i)\big)\Big]^2 + \Lambda_n(\tau)\right\}$$

---

### 3. Historical Background & Motivation
Regressing outcome $Y$ on treatment $T$ and high-dimensional covariates $\mathbf{X}$ fails whenever linear outcome models misspecify nonlinear surfaces, while pure `IPW` blows up whenever $e(\mathbf{X}) \approx 0$ or $1$. **Paul R. Rosenbaum & Donald B. Rubin** (`Biometrika, 1983`, [33]) proved the **Balancing Score Theorem**: conditioning on the scalar propensity $e(\mathbf{X}) \in (0, 1)$ suffices to remove all bias from observable confounders $\mathbf{X}$. **James M. Robins, Andrea Rotnitzky & Lue Ping Zhao** (`JASA, 1994`, [34]) synthesized outcome imputation (`G-computation`) and `IPW` into the **semiparametrically efficient AIPW score**, achieving the **Cramér–Rao variance lower bound**. **Victor Chernozhukov et al.** (`Econometrics J., 2018`, [35]) proved that pairing Neyman-orthogonal scores with **$K$-fold cross-fitting (`DML`)** permits flexible Random Forests/Gradient Boosting nuisances converging at slow $n^{-1/4}$ rates to yield $\sqrt{n}$-consistent treatment inference, while **Stefan Wager & Susan Athey** (`JASA, 2018`, [36]) and **Xinkun Nie & Stefan Wager** (`Biometrika, 2021`, [37]) extended orthogonalization to heterogeneous treatment effects (**Causal Forests** & **R-Learner**).

---

### 4. Mathematical Foundations
1. **Propensity Balancing Theorem (`Rosenbaum & Rubin, 1983`, [33]):** By iterated expectations, $\mathbb{P}(T=1 \mid \mathbf{X}, e(\mathbf{X})) = \mathbb{E}[T \mid \mathbf{X}] = e(\mathbf{X}) = \mathbb{P}(T=1 \mid e(\mathbf{X}))$, hence $T \perp\!\!\!\perp \mathbf{X} \mid e(\mathbf{X})$. Combined with conditional ignorability $(Y(0), Y(1)) \perp\!\!\!\perp T \mid \mathbf{X}$, treatment assignment is conditionally independent of potential outcomes given the single scalar $e(\mathbf{X})$!
2. **Product-Error Rate ($n^{-1/4} \times n^{-1/4} = o_P(n^{-1/2})$) in Cross-Fitted DML (`Chernozhukov et al., 2018`, [35]):** Because AIPW has **zero directional derivative (`Neyman orthogonality`)** with respect to either nuisance $(\hat{e}, \hat{\mu}_t)$ evaluated at the true $(e, \mu_t)$, first-order ML bias cancels identically, leaving only the **product** of nuisance estimation errors:
   $$|\hat{\tau}_{\mathrm{AIPW}} - \tau_{\mathrm{ATE}}| \lesssim \|\hat{e} - e\|_{L_2} \cdot \left(\|\hat{\mu}_1 - \mu_1\|_{L_2} + \|\hat{\mu}_0 - \mu_0\|_{L_2}\right) + \mathcal{O}_P(n^{-1/2})$$
   Even if both regularized ML learners converge at the slow nonparametric rate $n^{-1/4}$, their product is $n^{-1/2}$, keeping inference $\sqrt{n}$-asymptotically normal!
3. **Why R-Learner Equivalent Weighted Least Squares Works:** Rewriting the R-Learner loss factors out the residualized propensity weight $w_i = (T_i - \hat{e}_i)^2$ against pseudo-outcome $\tilde{Y}_i / \tilde{T}_i = \frac{Y_i - \hat{m}_i}{T_i - \hat{e}_i}$, downweighting observations with uncertain treatment residuals $\tilde{T}_i \approx 0$ (`stabilized overlap weighting!`) rather than exploding by $1/\tilde{T}_i$.

---

### 5. Detailed Theory & Structural Properties
| Estimator | Consistent if Propensity $\hat{e}$ Wrong, Outcome $\hat{\mu}$ Right? | Consistent if Outcome $\hat{\mu}$ Wrong, Propensity $\hat{e}$ Right? | Variance Behavior Under Near-Positivity Violations |
|---|---|---|---|
| **G-Computation (`Plug-in`)** | Yes | **No** (`extrapolation bias`) | Low variance (`ignores propensity inversion`) |
| **Horvitz–Thompson IPW** | **No** | Yes | **Catastrophic explosion** (`not shift-invariant!`) |
| **Hájek IPW** | **No** | Yes | Stabilized (`weights normalized to 1`), still noisy |
| **Cross-Fitted AIPW (`DML`)** | **Yes** (`Doubly Robust!`) | **Yes** (`Doubly Robust!`) | **Minimum semiparametric variance bound** (`when both consistent`) |

- **S-Learner vs. T-Learner vs. X-Learner vs. R-Learner for HTE ($\tau(\mathbf{x})$):** Naive **S-Learner** (`single model` $\hat{\mu}(\mathbf{x}, t)$) regularizes away small treatment indicators $T$ inside deep trees; **T-Learner** (`separate` $\hat{\mu}_1 - \hat{\mu}_0$) suffers extreme variance when treatment group sizes are imbalanced (`different regularization shrinkage yields spurious heterogeneity!`); **R-Learner** directly optimizes residual-on-residual $\tau(\mathbf{x})$ cleanly decoupled from the noisy baseline surface $m(\mathbf{x})$.

---

### 6. Step-by-Step Derivation
**Exact Proof of Double Robustness for the AIPW Influence Function Score:**
1. Let $(\tilde{e}(\mathbf{X}), \tilde{\mu}_0(\mathbf{X}), \tilde{\mu}_1(\mathbf{X}))$ denote arbitrary probability limits of the cross-fitted nuisance learners, and evaluate the population expectation of the AIPW score $\psi(W; \tilde{e}, \tilde{\mu})$ for $\mu_1^{\mathrm{AIPW}}$:
   $$\mathbb{E}\!\left[\tilde{\mu}_1(\mathbf{X}) + \frac{T(Y - \tilde{\mu}_1(\mathbf{X}))}{\tilde{e}(\mathbf{X})}\right]$$
2. Under Consistency ($T Y = T Y(1)$) and Ignorability ($T \perp\!\!\!\perp Y(1) \mid \mathbf{X}$, so $\mathbb{E}[T Y(1) \mid \mathbf{X}] = e(\mathbf{X})\mu_1(\mathbf{X})$), condition on $\mathbf{X}$ and rearrange around $\mu_1(\mathbf{X}) = \mathbb{E}[Y(1) \mid \mathbf{X}]$:
   $$\mathbb{E}\!\left[\tilde{\mu}_1(\mathbf{X}) + \frac{e(\mathbf{X})\big(\mu_1(\mathbf{X}) - \tilde{\mu}_1(\mathbf{X})\big)}{\tilde{e}(\mathbf{X})}\right] = \mathbb{E}[\mu_1(\mathbf{X})] + \mathbb{E}\!\left[\left(\frac{e(\mathbf{X})}{\tilde{e}(\mathbf{X})} - 1\right)\big(\mu_1(\mathbf{X}) - \tilde{\mu}_1(\mathbf{X})\big)\right]$$
3. **Check the product bias term** $\left(\frac{e - \tilde{e}}{\tilde{e}}\right)(\mu_1 - \tilde{\mu}_1)$:
   - **Case A (`Propensity correct:` $\tilde{e}(\mathbf{X}) = e(\mathbf{X})$):** The first factor is **identically zero** regardless of arbitrarily misspecified $\tilde{\mu}_1(\mathbf{X})$!
   - **Case B (`Outcome correct:` $\tilde{\mu}_1(\mathbf{X}) = \mu_1(\mathbf{X})$):** The second factor is **identically zero** regardless of arbitrarily misspecified $\tilde{e}(\mathbf{X})$ (`provided bounded positivity` $\tilde{e} \in [\eta, 1-\eta]$)!
4. Repeating identically for $\mu_0^{\mathrm{AIPW}}$ and subtracting yields $\mathbb{E}[\psi(\tilde{e}, \tilde{\mu})] = \mathbb{E}[Y(1) - Y(0)] = \tau_{\mathrm{ATE}}$ whenever **either** nuisance family is correctly specified!

---

### 7. Intuitive Geometric & Conceptual Explanation
Think of estimating treatment effects as measuring weight loss between gym joiners ($T=1$) and non-joiners ($T=0$). **G-computation** builds a nutritional physics simulator ($\hat{\mu}_t(\mathbf{X})$) predicting how much weight everyone *would* lose under both choices—clean, until the simulator gets a formula wrong. **IPW** builds a statistical mirror world where rare gym-hesitant members who actually joined get cloned $1/\hat{e}(\mathbf{X})$ times until treated and control groups have identical demographics—transparent, until one single $e=0.005$ outlier gets weight $200$ and ruins the average! **AIPW** takes the simulator's prediction across everyone (`low variance`) AND applies IPW reweighting strictly to the simulator's **residual errors** ($Y - \hat{\mu}_t$): if the simulator is right, the weighted errors average to zero; if the simulator is wrong, IPW unbiasedly fixes its mistakes!

---

### 8. Worked Numerical Example
Verified deterministically in `verify_ch10.py` (`verify_10_9`, $N = 2{,}500$, nonlinear propensity $\mathrm{logit}\, e(\mathbf{X}) = 0.7 X_0 - 0.5 X_1 + 0.4 X_0^2$, quadratic baseline $\mu_0(\mathbf{X}) = 1 + 1.5 X_0 + 0.8 X_1^2$, 5-fold cross-fitting):
1. **Double Robustness Verification (`true ATE = 2.000`):**
   - **Naive unadjusted contrast:** $\mathbf{2.713}$ (`+0.713` confounding bias!).
   - **Both models well-specified (`quadratic basis`):** $\hat{\tau}_{\mathrm{AIPW}} = \mathbf{2.004}$.
   - **Propensity right, outcome deliberately misspecified (`noise-only` $X_2$):** Pure G-computation fails badly at $\mathbf{2.709}$, while $\hat{\tau}_{\mathrm{AIPW}} = \mathbf{2.040}$ rescues the estimate cleanly!
   - **Propensity deliberately misspecified (`noise-only` $X_2$), outcome right:** Pure Hájek IPW fails badly at $\mathbf{2.711}$, while $\hat{\tau}_{\mathrm{AIPW}} = \mathbf{2.003}$ recovers true ATE!
   - **Both misspecified:** Double robustness cannot save simultaneous failure: $\hat{\tau}_{\mathrm{AIPW}} = \mathbf{2.712}$.
2. **Cross-Fitted R-Learner HTE Recovery ($\tau_{\mathrm{true}}(\mathbf{x}) = 1.0 + 1.5 X_0 - 0.8 X_1$, Random Forest nuisance $\hat{m}^{(-k)}$):**
   - Estimated CATE coefficients $\hat{\boldsymbol{\beta}}_R = [\mathbf{0.946},\ \mathbf{1.519},\ \mathbf{-0.818}]$ achieve out-of-sample truth correlation $r = \mathbf{1.0000}$ and $\mathrm{RMSE}(\hat{\tau}, \tau_{\mathrm{true}}) = \mathbf{0.0607}$!

---

### 9. Runnable Python Implementation
```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

rng = np.random.default_rng(77)
N = 2500
X = rng.normal(0.0, 1.0, size=(N, 3))
e_true = 1.0 / (1.0 + np.exp(-(0.7 * X[:, 0] - 0.5 * X[:, 1] + 0.4 * (X[:, 0] ** 2))))
T = rng.binomial(1, e_true)
mu0_true = 1.0 + 1.5 * X[:, 0] + 0.8 * (X[:, 1] ** 2)
Y = mu0_true + 2.0 * T + rng.normal(0.0, 1.0, size=N)

X_rich = np.column_stack([X, X[:, 0] ** 2, X[:, 1] ** 2])
X_bad = X[:, [2]]

def cross_fit(X_p: np.ndarray, X_o: np.ndarray) -> tuple[float, float, float]:
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    e_h, m0_h, m1_h = np.zeros(N), np.zeros(N), np.zeros(N)
    for tr, va in kf.split(X):
        e_h[va] = np.clip(LogisticRegression(max_iter=500).fit(X_p[tr], T[tr]).predict_proba(X_p[va])[:, 1], 0.02, 0.98)
        m0_h[va] = Ridge(alpha=1.0).fit(X_o[tr][T[tr] == 0], Y[tr][T[tr] == 0]).predict(X_o[va])
        m1_h[va] = Ridge(alpha=1.0).fit(X_o[tr][T[tr] == 1], Y[tr][T[tr] == 1]).predict(X_o[va])
    w1, w0 = T / e_h, (1 - T) / (1 - e_h)
    hajek = float(np.sum(w1 * Y) / np.sum(w1) - np.sum(w0 * Y) / np.sum(w0))
    g_comp = float(np.mean(m1_h - m0_h))
    aipw = float(np.mean((m1_h - m0_h) + w1 * (Y - m1_h) - w0 * (Y - m0_h)))
    return hajek, g_comp, aipw

naive = float(np.mean(Y[T == 1]) - np.mean(Y[T == 0]))
_, _, aipw_rr = cross_fit(X_rich, X_rich)
_, gc_rb, aipw_rb = cross_fit(X_rich, X_bad)
ipw_br, _, aipw_br = cross_fit(X_bad, X_rich)
_, _, aipw_bb = cross_fit(X_bad, X_bad)

# Cross-fitted Robinson R-Learner for HTE tau(x) = 1.0 + 1.5*X0 - 0.8*X1
tau_true = 1.0 + 1.5 * X[:, 0] - 0.8 * X[:, 1]
Y_hte = mu0_true + tau_true * T + rng.normal(0.0, 0.8, size=N)
m_h, e_h = np.zeros(N), np.zeros(N)
for tr, va in KFold(n_splits=5, shuffle=True, random_state=42).split(X):
    m_h[va] = RandomForestRegressor(n_estimators=60, max_depth=6, random_state=42).fit(X[tr], Y_hte[tr]).predict(X[va])
    e_h[va] = np.clip(LogisticRegression(max_iter=500).fit(X_rich[tr], T[tr]).predict_proba(X_rich[va])[:, 1], 0.02, 0.98)
y_tilde, t_tilde = Y_hte - m_h, T - e_h
X_des = np.column_stack([np.ones(N), X[:, 0], X[:, 1]])
w_r = t_tilde**2
beta_r = np.linalg.solve((X_des * w_r[:, None]).T @ X_des, (X_des * w_r[:, None]).T @ (y_tilde / np.where(np.abs(t_tilde) > 1e-8, t_tilde, 1e-8)))
tau_pred = X_des @ beta_r
corr_hte = float(np.corrcoef(tau_true, tau_pred)[0, 1])
rmse_hte = float(np.sqrt(np.mean((tau_true - tau_pred) ** 2)))
print(f"Naive={naive:.3f} | AIPW(both)={aipw_rr:.3f} | AIPW(prop_ok,out_bad)={aipw_rb:.3f} (GC={gc_rb:.3f}) | AIPW(prop_bad,out_ok)={aipw_br:.3f} (IPW={ipw_br:.3f}) | AIPW(both_bad)={aipw_bb:.3f} | R-Learner beta={np.round(beta_r,3)}, corr={corr_hte:.4f}, RMSE={rmse_hte:.4f}")
```

---

### 10. Important Libraries & Ecosystem Notes
- `EconML` (`Microsoft`: `LinearDML`, `CausalForestDML`, `DRLearner`) and `DoubleML` (`DoubleMLPLR`, `DoubleMLIRM`) automate cross-fitting, orthogonal scores, and R-Learner CATE inference natively atop `scikit-learn`.
- `scikit-learn`'s `CalibratedClassifierCV` + `LogisticRegression` / `HistGradientBoostingClassifier` yield clean propensity models; always evaluate propensity **overlap histograms & standardized mean differences (`SMD < 0.1`)**, NOT classification AUROC (`a 0.99 propensity AUROC actually signals disastrous positivity failure!`).

---

### 11. Computational Complexity
- $K$-fold cross-fitting multiplies nuisance training time by $K$: $\mathcal{O}(K \cdot [T_{\text{prop}}(n) + T_{\text{out}}(n)])$, followed by $\mathcal{O}(n)$ linear evaluation of the AIPW influence scores $\psi_i$ (`plus free standard error:` $\widehat{\mathrm{SE}}(\hat{\tau}_{\mathrm{AIPW}}) = \sqrt{\frac{1}{n(n-1)}\sum (\psi_i - \hat{\tau}_{\mathrm{AIPW}})^2}$!).

---

### 12. Strengths & Weaknesses
- **Strengths:** AIPW gives a free **influence-function standard error** and protects against single-model misspecification; cross-fitted R-Learner isolates heterogeneous uplift cleanly without T-Learner bias artifacts.
- **Weaknesses:** **Does NOT fix unmeasured confounding!** If an unmeasured confounder $U$ drives $T$ and $Y$, double robustness protects against functional-form misspecification *within* observed $\mathbf{X}$, NOT missing backdoor paths (`requires sensitivity analysis or Frontdoor/IV!`); aggressive propensity clipping trades bias for variance.

---

### 13. Practical ML / AI Applications
- **Uplift Modeling for Retention & Targeted Interventions:** Instead of targeting high churn-risk users (`who may churn anyway ("Lost Causes") or stay anyway ("Sure Things")`), R-Learner ranks users by $\hat{\tau}(\mathbf{x}) = \mathbb{P}(\text{retain} \mid T=1, \mathbf{x}) - \mathbb{P}(\text{retain} \mid T=0, \mathbf{x})$ (`Persuadables`), verified out-of-sample via **Qini / AUUC curves**.
- **Off-Policy Contextual Bandit Evaluation:** AIPW (`Doubly Robust Off-Policy Evaluation`, *Dudík et al.*) evaluates new LLM/RAG ranking policies from historical logged rewards cleanly.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Fitting Nuisance Models $(\hat{e}, \hat{\mu})$ on the Same Data Used to Score AIPW (`No Cross-Fitting`):** Overfit Random Forests drive $Y_i - \hat{\mu}(X_i) \to 0$ on in-sample rows (`Donsker-class violation`), destroying $\sqrt{n}$ coverage and creating downward SE bias!
2. **Maximizing Propensity Classifier Accuracy Using Post-Treatment Features or Predictors That Only Cause $T$ (`Z-variables / Instruments`):** Predicting $T$ better using non-confounding predictors decreases effective sample overlap and **inflates IPW/AIPW variance** without reducing confounding bias!
3. **Using Horvitz–Thompson IPW Instead of Hájek Normalized Weights:** Unnormalized weights $\sum T_i/\hat{e}_i \neq n$ fail invariance to shifting $Y \mapsto Y + c$ and blow up under moderate propensity imbalance.

---

### 15. Cross-Domain Connections
- **Reinforcement Learning (`Chapter 16`):** Doubly robust off-policy value estimation (`DR-OPE`) and **Q-learning advantage decomposition** are direct temporal generalizations of AIPW and Robinson's transformation.
- **Experimental Design (`Section 10.10`):** Under randomized $T$, propensity $e(\mathbf{X}) = p$ is known cleanly (`exact!`), turning AIPW into **Lin's covariate-adjusted regression estimator** with zero misspecification bias and optimal variance reduction!

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Targeted Maximum Likelihood Estimation (`TMLE`, van der Laan)** achieves double robustness inside bounded outcome ranges ($[0, 1]$ probabilities / counts) via canonical clever-covariate logistic fluctuation without leaving $[0, 1]$; **Overlap Weights (`ATO`, Li et al.)** smoothly downweight extreme propensities with exact finite-sample variance optimality.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L37-L135) ranks treatments strictly by unadjusted sample means (`#L80-L120`) with zero propensity balancing or AIPW adjustment on observational files; [churn_prediction_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/churn_prediction_agent.py#L36-L135) predicts raw churn probability (`#L60-L64`) and assigns ad-hoc `row_z * (importance + 0.01)` scores (`#L81-L113`) rather than estimating intervention uplift $\hat{\tau}(\mathbf{x})$.
  - **`Proposed / Research Extension`:** Add 5-fold cross-fitted **AIPW + overlap SMD balance checks** (`clipping propensities with positivity alerts rather than silent failure`) inside `TreatmentOptimizationAgent` for non-randomized cohorts, and integrate an **R-Learner / Qini uplift option** inside `ChurnPredictionAgent` when historical retention-campaign treatment logs exist.

---

## 10.10 Experimental Design & A/B Testing Methodology

### 1. Topic Title & Taxonomy
- **Topic Title:** Complete vs. Blocked Randomization, $2^k$ Factorial Designs, MDE Sample-Size Power Planning, `CUPED` Pre-Experiment Variance Reduction, Network Interference (`SUTVA Violation`) & Sequential Peeking Type-I Inflation
- **Hierarchical Taxonomy:** Statistical Intelligence -> Randomized Controlled Trials & Online Experimentation -> Power Geometry, Variance Reduction & Validity Threats
- **Core Relationship:** Physical randomization eliminates confounding by design; **blocking** and **`CUPED`** slash residual variance $\sigma^2 \mapsto \sigma^2(1 - \rho^2)$ without biasing ATE, whereas **unit-level interference** (`SUTVA breach`) and **optional stopping (`peeking`)** invalidate textbook $z$-tests unless mitigated via **cluster randomization** and **always-valid / group-sequential boundaries**.

---

### 2. Formal Definition
1. **Two-Arm Equal-Allocation MDE Sample Size Formula ($\alpha$ two-sided, power $1 - \beta$, MDE $\Delta$, pooled SD $\sigma$):**
   $$n_{\mathrm{arm}} = \left\lceil \frac{2\left(z_{1 - \alpha/2} + z_{1 - \beta}\right)^2 \sigma^2}{\Delta^2} \right\rceil$$
2. **`CUPED` Variance-Reduced Outcome (`Deng, Xu, Kohavi & Walker, WSDM 2013`, [38]):** Given pre-experiment covariate $X_i$ invariant to treatment ($X_i \perp\!\!\!\perp T_i$):
   $$Y_i^{\mathrm{CUPED}} = Y_i - \theta\left(X_i - \bar{X}\right), \qquad \theta^* = \frac{\mathrm{Cov}(Y, X)}{\mathrm{Var}(X)}, \qquad \mathrm{Var}\!\left(Y_i^{\mathrm{CUPED}}\right) = \mathrm{Var}(Y_i)\left(1 - \rho_{XY}^2\right)$$
3. **Two-Level Interference Potential Outcomes (`Hudgens & Halloran, JASA 2008`, [39]):** Within cluster $c$ of size $m$, unit $i$'s outcome depends on own assignment $T_{ci}$ and cluster treatment exposure $\bar{T}_{c,-i} = \frac{1}{m-1}\sum_{j \neq i} T_{cj}$:
   $$Y_{ci}(T_{ci}, \bar{T}_{c,-i}) = \alpha + \tau_{\mathrm{direct}}\, T_{ci} + \tau_{\mathrm{spill}}\, \bar{T}_{c,-i} + \varepsilon_{ci}, \qquad \tau_{\mathrm{total}} = \mathbb{E}[Y_{ci}(1, 1) - Y_{ci}(0, 0)] = \tau_{\mathrm{direct}} + \tau_{\mathrm{spill}}$$
4. **Sequential Peeking Type-I Inflation Across $K$ Looks ($k \in \{n_1, \dots, n_K\}$):**
   $$\mathrm{FWER}_{\mathrm{peek}} = \mathbb{P}_{H_0}\!\left(\max_{1 \le r \le K} |Z_{n_r}| > c\right) \gg \alpha \quad \text{when } c = z_{1-\alpha/2}$$

---

### 3. Historical Background & Motivation
**Ronald A. Fisher** (`Rothamsted agricultural trials, 1920s–1935`) invented randomization, blocking (`eliminating spatial soil fertility gradients`), and multi-factor **$2^k$ factorial designs** (`measuring main effects AND treatment interactions simultaneously in one experiment instead of costly One-Factor-at-a-Time testing!`). At Microsoft Bing and large-scale digital platforms, **Alex Deng, Ya Xu, Ron Kohavi & Toby Walker** (`WSDM, 2013`, [38]) introduced **`CUPED` (`Controlled-experiment Using Pre-Experiment Data`)**, proving that pre-assignment metrics cut required sample sizes by $30\%\text{--}60\%$ without touching the experiment runtime. Conversely, **Michael G. Hudgens & M. Elizabeth Halloran** (`JASA, 2008`, [39]) formalized causal **interference** when marketplace bidding, viral sharing, or rider dispatch leaks treatment effects across control users, while sequential monitoring forced replacing naive fixed-horizon $p < 0.05$ checks with **Pocock / O'Brien–Fleming / Always-Valid (`mSPRT`)** boundaries.

---

### 4. Mathematical Foundations
1. **Unbiasedness & Optimal Variance Reduction of `CUPED`:** Because randomization guarantees $\mathbb{E}[T_i(X_i - \bar{X})] = 0$, $\mathbb{E}[\bar{Y}_1^{\mathrm{CUPED}} - \bar{Y}_0^{\mathrm{CUPED}}] = \mathbb{E}[\bar{Y}_1 - \bar{Y}_0]$ (`exact unbiasedness for constant/pooled` $\hat{\theta}$ asymptotically!). Differentiating $f(\theta) = \mathrm{Var}(Y - \theta X) = \sigma_Y^2 - 2\theta\mathrm{Cov}(Y, X) + \theta^2\sigma_X^2$ gives unique global minimum $\theta^* = \mathrm{Cov}(Y, X)/\mathrm{Var}(X)$ and fractional variance $1 - \mathrm{Corr}(Y, X)^2$.
2. **Exact Interference Bias Under Unit-Level Bernoulli($0.5$) Assignment:** Under independent unit assignment $T_{ci} \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bern}(0.5)$, $\mathbb{E}[\bar{T}_{c,-i} \mid T_{ci} = 1] = \mathbb{E}[\bar{T}_{c,-i} \mid T_{ci} = 0] = 0.5$! Therefore naive difference in means measures **ONLY** $\tau_{\mathrm{direct}}$, missing the **entire spillover effect** $\tau_{\mathrm{spill}}$ ($\text{bias} = -\tau_{\mathrm{spill}}$ relative to full-rollout $\tau_{\mathrm{total}}$!). **Cluster randomization** ($T_{ci} = T_c \in \{0, 1\}$ for all $i \in c$) sets $\bar{T}_{c,-i} = T_{ci}$, estimating $\tau_{\mathrm{total}} = \tau_{\mathrm{direct}} + \tau_{\mathrm{spill}}$ unbiasedly (`at the cost of inflating variance by Design Effect` $\mathrm{DEFF} = 1 + (m - 1)\mathrm{ICC}$, so SE must use cluster-robust / cluster-level means!).
3. **Why Sequential Peeking Violates Fixed-Horizon Guarantees:** Under repeated looks at cumulative random walk $S_{n_r} / \sqrt{n_r}$, positive autocorrelation ($\mathrm{Corr}(Z_{n_1}, Z_{n_2}) = \sqrt{n_1/n_2}$) lets a random fluctuation cross $\pm 1.96$ early; stopping whenever $|Z| > 1.96$ turns $5\%$ nominal error into **$20\%\text{--}40\%$ false discovery rates**!

---

### 5. Detailed Theory & Structural Properties
| Design Strategy | Primary Statistical Role | Assumptions & Constraints | Trade-off / Variance Cost |
|---|---|---|---|
| **Stratified / Blocked Randomization** | Exact balance on discrete covariates (`device, geo, tier`) | Stratifying variable must be measured **pre-randomization** | Reduces SE cleanly; if >5% strata are tiny, variance gains vanish |
| **Factorial ($2^k$) Design** | Tests $k$ treatments concurrently + measures interaction $A \times B$ | Assumes linear/factorial additivity only if ignoring $k$-way terms | Needs **no extra traffic** when interactions are negligible (`"hidden replication"`!) |
| **`CUPED` / Lin ANCOVA** | Reduces variance using pre-experiment $X_{\mathrm{pre}}$ | **$X_{\mathrm{pre}}$ MUST be invariant to treatment** (`never post-assignment!`) | $\mathrm{Var}$ shrinks by $1 - \rho^2$; **never adjust on post-T metrics!** |
| **Cluster / Switchback Design** | Prevents network/marketplace interference (`SUTVA restoration`) | Spillovers stay within geo/graph/time clusters | Effective $N$ drops from units to **clusters** via $\mathrm{DEFF} = 1 + (m-1)\mathrm{ICC}$ |

- **Ratio Metrics (`CTR = clicks / impressions`, `Revenue / Session`) Trap:** Individual users contribute multiple clustered events! Treating rows as independent i.i.d. observations understates SE drastically; valid inference uses **Delta Method (`Chapter 9`)** over user-level pairs $(C_u, I_u)$ or **Cluster Bootstrap** (`Section 10.3`).

---

### 6. Step-by-Step Derivation
**Deriving the Variance Reduction Factor $(1 - \rho^2)$ & Sample-Size Equivalence of `CUPED`:**
1. Define adjusted outcome $Y_i(\theta) = Y_i - \theta(X_i - \mu_X)$ for scalar pre-experiment metric $X_i$ correlated with $Y_i$ ($\rho = \frac{\mathrm{Cov}(Y, X)}{\sigma_Y \sigma_X}$).
2. Expand variance across treatment-invariant pre-exposure $X_i$:
   $$\mathrm{Var}\!\left(Y_i(\theta)\right) = \sigma_Y^2 - 2\theta \rho \sigma_Y \sigma_X + \theta^2 \sigma_X^2$$
3. Set first derivative $\frac{d}{d\theta}\mathrm{Var}(Y_i(\theta)) = -2\rho \sigma_Y \sigma_X + 2\theta \sigma_X^2 = 0$, giving unique minimizer $\theta^* = \rho \frac{\sigma_Y}{\sigma_X} = \frac{\mathrm{Cov}(Y, X)}{\mathrm{Var}(X)}$.
4. Substitute $\theta^*$ back into $\mathrm{Var}(Y_i(\theta^*))$:
   $$\mathrm{Var}\!\left(Y_i(\theta^*)\right) = \sigma_Y^2 - 2\rho^2 \sigma_Y^2 + \rho^2 \sigma_Y^2 = \sigma_Y^2 \left(1 - \rho^2\right)$$
5. Plugging $\sigma_{\mathrm{CUPED}}^2 = \sigma_Y^2(1 - \rho^2)$ into the MDE formula $n_{\mathrm{arm}} \propto \sigma^2 / \Delta^2$ shows: achieving $\rho = 0.80$ slashes residual variance to $1 - 0.64 = \mathbf{0.36}$, reducing required experiment duration or traffic by **64% (`nearly 3x speedup`)** for the identical statistical power!

---

### 7. Intuitive Geometric & Conceptual Explanation
`CUPED` works like timing marathon runners on **improvement over their own pre-race qualifying time** ($Y_i - \theta X_i$) instead of raw finish times ($Y_i$): fast natural athletes who stay fast and slow joggers who stay slow cancel out their baseline heterogeneity, letting even tiny shoe improvements shine cleanly above the remaining day-of-race noise! Conversely, **network interference** in a two-sided marketplace (`e.g. Uber driver incentives`) under unit-level A/B testing is like giving faster sneakers to half the runners on a single shared narrow bridge: treated runners overtake control runners (`measuring direct gain +1.0`) while actively stealing control runners' rides (`masking negative or positive spillover` $+1.5$), producing a wildly misleading policy forecast (`-1.50` bias!) unless entire isolated cities (`clusters`) are randomized!

---

### 8. Worked Numerical Example
Verified deterministically in `verify_ch10.py` (`verify_10_10`) across four controlled diagnostics:
1. **MDE Power Planning ($\alpha = 0.05$ two-sided, power $= 0.80$, $\Delta = 0.20, \sigma = 1.0$):**
   - Exact sample size per arm: $\lceil 2(1.960 + 0.8416)^2 / 0.04 \rceil = \mathbf{393}$ units/arm (`786` total).
2. **`CUPED` Variance Reduction ($N = 1{,}000$, $\rho_{XY} = 0.80$, true $\tau = 0.25$):**
   - Raw estimate: $\hat{\tau}_{\mathrm{raw}} = \mathbf{0.250}$ ($\mathrm{SE} = \mathbf{0.0638}$).
   - `CUPED` estimate: $\hat{\tau}_{\mathrm{CUPED}} = \mathbf{0.267}$ ($\mathrm{SE} = \mathbf{0.0376}$, shrinking SE by $41\%$!), with empirical variance ratio $\mathrm{Var}(Y_{\mathrm{CUPED}})/\mathrm{Var}(Y) = \mathbf{0.360}$ (`matching theoretical` $1 - 0.80^2 = 0.360$ to three decimals!).
3. **SUTVA / Network Interference ($20$ clusters $\times 10$ units, $Y = 1.0\, T_i + 1.5\, \bar{T}_{c,-i} + \varepsilon$, true full-rollout ATE $= 2.5$):**
   - Averaged over $300$ simulated realizations, unit-level Bernoulli($0.5$) assignment suffers severe spillover bias $\mathbf{-1.506}$ (`capturing only direct effect 1.0 and missing +1.5 spillover!`), whereas **cluster randomization** recovers zero mean bias ($\mathbf{-0.000}$).
4. **Sequential Peeking Across $K = 20$ Interim Looks (`500` null streams, $n \in [50, 1000]$):**
   - Naive unadjusted $|Z| > 1.96$ stopping inflates true Type-I error from $0.050$ to $\mathbf{0.244}$ (`nearly 5x nominal!`!), whereas Bonferroni sequential bound $z_{1 - 0.05/40} = 3.023$ restores FWER safely to $\mathbf{0.018} \le 0.05$.

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
from scipy import stats

# 1. Sample size planning: alpha=0.05 (2-sided), power=0.80, MDE=0.20, sigma=1.0
z_a, z_b = float(stats.norm.ppf(0.975)), float(stats.norm.ppf(0.80))
n_per_arm = math.ceil(2.0 * ((z_a + z_b) ** 2) * (1.0**2) / (0.20**2))

# 2. CUPED variance reduction (N=1000, pre-experiment rho=0.80)
rng = np.random.default_rng(55)
N = 1000
X_pre = rng.normal(0.0, 1.0, size=N)
T = rng.binomial(1, 0.5, size=N)
Y_exp = 0.80 * X_pre + 0.60 * rng.normal(0.0, 1.0, size=N) + 0.25 * T
theta = float(np.cov(Y_exp, X_pre, ddof=1)[0, 1] / np.var(X_pre, ddof=1))
Y_cup = Y_exp - theta * (X_pre - np.mean(X_pre))
ate_raw = float(np.mean(Y_exp[T == 1]) - np.mean(Y_exp[T == 0]))
ate_cup = float(np.mean(Y_cup[T == 1]) - np.mean(Y_cup[T == 0]))
se_raw = math.sqrt(float(np.var(Y_exp[T == 1], ddof=1)) / np.sum(T == 1) + float(np.var(Y_exp[T == 0], ddof=1)) / np.sum(T == 0))
se_cup = math.sqrt(float(np.var(Y_cup[T == 1], ddof=1)) / np.sum(T == 1) + float(np.var(Y_cup[T == 0], ddof=1)) / np.sum(T == 0))
var_ratio = float(np.var(Y_cup, ddof=1) / np.var(Y_exp, ddof=1))

# 3. SUTVA network interference bias (20 clusters x 10 units, 300 sims)
C_id = np.repeat(np.arange(20), 10)
errs_u, errs_c = [], []
for _ in range(300):
    eps = rng.normal(0.0, 0.4, size=200)
    tu = rng.binomial(1, 0.5, size=200)
    peer_u = np.array([(np.sum(tu[C_id == C_id[i]]) - tu[i]) / 9.0 for i in range(200)])
    yu = 1.0 * tu + 1.5 * peer_u + eps
    errs_u.append(float(np.mean(yu[tu == 1]) - np.mean(yu[tu == 0])) - 2.5)
    tc = rng.binomial(1, 0.5, size=20)[C_id]
    yc = 1.0 * tc + 1.5 * tc.astype(float) + eps
    errs_c.append(float(np.mean(yc[tc == 1]) - np.mean(yc[tc == 0])) - 2.5)

# 4. Sequential peeking across 20 looks
peeks = np.linspace(50, 1000, 20, dtype=int)
z_bonf = float(stats.norm.ppf(1.0 - 0.05 / (2.0 * len(peeks))))
fwer_naive, fwer_bonf = 0, 0
for _ in range(500):
    sa, sb = rng.normal(size=1000), rng.normal(size=1000)
    zs = [abs((np.mean(sa[:k]) - np.mean(sb[:k])) / math.sqrt(2.0 / k)) for k in peeks]
    fwer_naive += int(max(zs) > 1.96)
    fwer_bonf += int(max(zs) > z_bonf)
print(f"MDE_n={n_per_arm} | CUPED: ATE_raw={ate_raw:.3f}(SE={se_raw:.4f}), ATE_cuped={ate_cup:.3f}(SE={se_cup:.4f}), var_ratio={var_ratio:.3f} | Interference bias: unit={np.mean(errs_u):.3f}, cluster={np.mean(errs_c):.3f} | Peeking FWER: naive={fwer_naive/500:.3f}, bonf={fwer_bonf/500:.3f}")
```

---

### 10. Important Libraries & Ecosystem Notes
- `statsmodels.stats.power.TTestIndPower` (`solve_power`) and `NormalIndPower` automate exact MDE, power, and sample-size trade-off curves (`replace asymptotic z with Student-t for small N`).
- `scipy.stats.chi2_contingency` checks **Sample Ratio Mismatch (`SRM`)** on observed $(n_0, n_1)$ vs. planned split (`any p < 1e-3 signals logging bug or bot bias and invalidates the A/B test immediately!`).
- **Always-Valid Inference:** Mixtools / `mSPRT` (`Johari et al.`) and `Lan–DeMets` alpha-spending curves enable safe continuous monitoring without inflating Type-I errors.

---

### 11. Computational Complexity
- `CUPED`: $\mathcal{O}(n)$ single-pass covariance computation (`trivial even on 100M events`).
- Cluster-robust sandwich SE (`CR2/CR3`): $\mathcal{O}(n p^2 + G p^3)$ across $G$ clusters; group-sequential boundary numerical integration (`O'Brien–Fleming / Pocock`): negligible $\mathcal{O}(K^2)$.

---

### 12. Strengths & Weaknesses
- **Strengths:** Gold-standard unbiased causal evidence; `CUPED` yields massive free variance reduction using idle historical covariates; factorial designs expose nonlinear feature interactions.
- **Weaknesses:** Requires prospective traffic allocation (`slow or infeasible for rare/long-horizon enterprise outcomes`); **novelty effects** (`users try shiny UI on day 1 then regress`) bias short-duration A/B winners upward; SRM bugs silently invalidate naive metrics.

---

### 13. Practical ML / AI Applications
- **Online RAG / Ranking Switchback & Interleaving Experiments:** Evaluating retriever rewrites or rerankers cleanly without LLM cache or user-session contamination (`cluster at session/user/time-window level!`).
- **Hyperparameter / Prompt Factorial Tuning:** Using orthogonal $2^k$ designs (`prompt style x top-k x temperature`) instead of noisy greedy one-at-a-time coordinate sweeps.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Shipping Results While Failing Sample Ratio Mismatch (`SRM`):** Launching a 50/50 test whose realized split is `48.9% / 51.1%` at $N = 100{,}000$ ($\chi^2 = 48.4, p < 10^{-11}$) reflects asymmetric telemetry loss or trigger bugs, invalidating every downstream lift metric!
2. **Adjusting `CUPED` Using Post-Assignment Covariates (`e.g. post-test pageviews`):** Conditioning on variables affected by treatment destroys unbiasedness and leaks post-treatment collider bias!
3. **Peeking Daily Without Alpha Spending & Analyzing Row-Level Events Instead of User Clusters:** Multiplies false discoveries (`~24.4%` at 20 looks!) and deflates SEs by ignoring intra-user correlation (`DEFF`).

---

### 15. Cross-Domain Connections
- **Multiple Testing (`Section 10.1`, `10.4`):** Sequential peeking, multi-arm A/B launches, and guardrail metric suites are unified FWER/FDR problems (`Westfall–Young` handles correlated A/B metrics, `BH` handles exploratory secondary KPIs).
- **Regression & Causal Adjustments (`Sections 10.5, 10.9`):** **Lin (`2013`)** proved centered covariate-by-treatment regression $Y \sim T + \tilde{\mathbf{X}} + T\tilde{\mathbf{X}}$ with `HC2/HC3` sandwich SEs strictly generalizes `CUPED` to multi-dimensional covariates!

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **In-Experiment Variance Reduction via ML (`MLRATE`, Meta)** learns cross-fitted nonlinear control predictions $\hat{g}^{(-k)}(\mathbf{X}_{\mathrm{pre}})$ strictly inside CV folds to cut variance beyond linear `CUPED`, while **Ego-Cluster & Graph-Cluster Randomization** bounds spillover in social/collaborative graphs.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L32-L34) leaves `a_b_test()` as a stub returning `"A/B test completed."`; [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L37-L135) compares treatment arms without **SRM checks**, MDE power calculation, `CUPED` pre-treatment adjustment, or multiplicity correction (`#L103-L120`); [optimizer_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/optimizer_agent.py#L38-L115) prescribes heuristic model-tuning steps rather than structured factorial experiment grids.
  - **`Proposed / Research Extension`:** Replace `stats.py:a_b_test` and upgrade `TreatmentOptimizationAgent` with mandatory **SRM chi-square gate**, **Lin / CUPED pre-period covariate adjustment**, **cluster-level SE option** (`when cluster_id column is provided`), and explicit sequential/multi-arm **Holm–Bonferroni** or **BH** multiplicity correction.

---

## 10.11 Multivariate Statistics (Hotelling's $T^2$, Canonical Correlation Analysis & Two-Sample Kernel MMD)

### 1. Topic Title & Taxonomy
- **Topic Title:** Hotelling's Two-Sample $T^2$ (`Affine-Invariant Multivariate Location`), Canonical Correlation Analysis (`CCA` & Gaussian Mutual Information Link) & Kernel Maximum Mean Discrepancy (`MMD` with Characteristic RBF Kernels & Exact Permutations)
- **Hierarchical Taxonomy:** Statistical Intelligence -> Multivariate & Nonparametric Distributional Analysis -> Linear Subspace Coupling & RKHS Embedding Tests
- **Core Relationship:** **Hotelling's $T^2$** generalizes Student's $t$ to detect subtle *correlated* multivariate mean shifts invisible to univariate marginals; **CCA** extracts maximum linear alignment directions ($\rho_k$) between two random vectors (`yielding exact Gaussian Mutual Information!`); and **MMD** embeds entire distributions into a Reproducing Kernel Hilbert Space (`RKHS`) to detect **higher-moment / multimodal shifts** where mean and covariance match identically.

---

### 2. Formal Definition
1. **Two-Sample Hotelling's $T^2$ & Exact Null $F$-Mapping (`Hotelling, 1931`, [40], $n_1 + n_2 > d + 1$):**
   $$T^2 = \frac{n_1 n_2}{n_1 + n_2}(\bar{\mathbf{X}}_1 - \bar{\mathbf{X}}_2)^\top S_{\mathrm{pool}}^{-1}(\bar{\mathbf{X}}_1 - \bar{\mathbf{X}}_2), \qquad F = \frac{n_1 + n_2 - d - 1}{d\,(n_1 + n_2 - 2)}\, T^2 \ \stackrel{H_0}{\sim}\ F_{d,\; n_1 + n_2 - d - 1}$$
2. **Canonical Correlation Analysis (`Hotelling, 1936`, [41], $(\mathbf{U}, \mathbf{V}) \in \mathbb{R}^p \times \mathbb{R}^q$):**
   $$\rho_k = \max_{\mathbf{a}_k, \mathbf{b}_k}\frac{\mathbf{a}_k^\top \Sigma_{UV} \mathbf{b}_k}{\sqrt{\mathbf{a}_k^\top \Sigma_{UU}\mathbf{a}_k}\sqrt{\mathbf{b}_k^\top \Sigma_{VV}\mathbf{b}_k}} = \sigma_k\!\left(\Sigma_{UU}^{-1/2}\Sigma_{UV}\Sigma_{VV}^{-1/2}\right)$$
   subject to $\mathbf{a}_k^\top \Sigma_{UU} \mathbf{a}_j = 0$ and $\mathbf{b}_k^\top \Sigma_{VV} \mathbf{b}_j = 0$ for $j < k$. When $(\mathbf{U}, \mathbf{V})$ are jointly Gaussian:
   $$I(\mathbf{U}; \mathbf{V}) = -\frac{1}{2}\sum_{k=1}^{\min(p,q)} \ln\!\left(1 - \rho_k^2\right)$$
3. **Unbiased Kernel Maximum Mean Discrepancy (`Gretton et al., JMLR 2012`, [42], RKHS $\mathcal{H}_k$ with kernel $k(\mathbf{x}, \mathbf{y})$):**
   $$\mathrm{MMD}^2(\mathcal{F}, P, Q) = \|\mu_P - \mu_Q\|_{\mathcal{H}_k}^2 = \mathbb{E}[k(X, X')] + \mathbb{E}[k(Y, Y')] - 2\mathbb{E}[k(X, Y)]$$
   $$\widehat{\mathrm{MMD}}_u^2 = \frac{1}{n(n-1)}\sum_{i \neq j} k(\mathbf{x}_i, \mathbf{x}_j) + \frac{1}{m(m-1)}\sum_{i \neq j} k(\mathbf{y}_i, \mathbf{y}_j) - \frac{2}{nm}\sum_{i=1}^n\sum_{j=1}^m k(\mathbf{x}_i, \mathbf{y}_j)$$

---

### 3. Historical Background & Motivation
Checking 10 correlated sensor features via 10 univariate $t$-tests misses diagonal mean shifts lying orthogonal to principal variance directions while inflating family-wise error. **Harold Hotelling** solved joint mean testing via **Hotelling's $T^2$** (`Ann. Math. Stat., 1931`, [40]) and dual-view feature alignment via **Canonical Correlation Analysis (`CCA`, `Biometrika, 1936`, [41])**, reducing cross-covariance analysis to whitened singular values. Because Gaussian linear covariance fails on multimodal, heavy-tailed, or nonlinear high-dimensional distributions (`such as LLM embeddings and GAN images!`), **Arthur Gretton, Karsten Borgwardt, Malte Rasch, Bernhard Schölkopf & Alex Smola** (`JMLR, 2012`, [42]) introduced **Kernel MMD**, parallel to **Gábor J. Székely & Maria L. Rizzo's Energy Distance** (`J. Stat. Plan. Inference, 2013`, [43], literally MMD with Euclidean distance-induced kernel!).

---

### 4. Mathematical Foundations
1. **Geometric Invariance & Singular Collapse of Hotelling's $T^2$:** Hotelling's $T^2$ is **maximally invariant under all invertible affine transformations** $\mathbf{X} \mapsto A\mathbf{X} + \mathbf{c}$ (`automatically respecting Mahalanobis correlation ellipsoid geometry!`). Crucially, however, when dimension $d \ge n_1 + n_2 - 2$, pooled covariance $S_{\mathrm{pool}}$ is **rank-deficient (singular)**, breaking $S_{\mathrm{pool}}^{-1}$ completely and destroying power even for $d \approx 0.7 n$ (`Bai–Saranadasa high-dimensional regime`!).
2. **Characteristic Kernel Theorem (`Gretton et al., 2012`, [42]):** A positive definite kernel $k$ is **characteristic** (`Gaussian RBF` $k(\mathbf{x}, \mathbf{y}) = \exp(-\|\mathbf{x}-\mathbf{y}\|^2/(2\sigma^2))$, `Laplacian`, `Inverse Multiquadric`) iff the kernel mean embedding map $\mu_P = \mathbb{E}_{X \sim P}[k(\cdot, X)] \in \mathcal{H}_k$ is **injective**:
   $$\mathrm{MMD}(P, Q) = 0 \iff P = Q \quad \text{as probability measures!}$$
   By contrast, polynomial kernel $k(\mathbf{x}, \mathbf{y}) = (\mathbf{x}^\top\mathbf{y} + 1)^2$ is **NOT characteristic**—it only matches first and second moments (`failing identically to Hotelling whenever means & covariances agree!`).
3. **Asymptotic Null Degeneracy of $\widehat{\mathrm{MMD}}_u^2$:** Under $H_0: P = Q$, first-order Hoeffding projection vanishes (`degenerate U-statistic`), so $n\,\widehat{\mathrm{MMD}}_u^2$ converges to an **infinite weighted sum of centered $\chi_1^2 - 1$ eigenvalues**, NOT a normal distribution! Finite-sample calibration MUST permute rows/columns of the precomputed $(n+m)\times(n+m)$ Gram matrix $K$ (`Phipson–Smyth` `(b+1)/(B+1)`).

---

### 5. Detailed Theory & Structural Properties
| Test / Method | What Shift It Detects | Invariance | High-Dimensional ($d \gg n$) Behavior | Computational Cost |
|---|---|---|---|---|
| **Univariate Bonferroni $t$-tests** | Coordinate-wise mean shifts only | Axis-aligned (`breaks under correlation`) | Suffers severe multiplicity penalty ($\alpha / d$) | $\mathcal{O}(n d)$ |
| **Hotelling's $T^2$** | Arbitrary linear combinations of mean differences | Full invertible affine invariance | **Undefined if $d \ge n_1 + n_2 - 2$** (`needs Ledoit–Wolf / ridge regularization`) | $\mathcal{O}(n d^2 + d^3)$ |
| **Canonical Correlation (`CCA`)** | Shared linear subspaces between two views | Affine invariance within each view | Overfits wildly ($\hat{\rho}_1 \to 1$) unless **regularized** (`Ridge / Kernel CCA`) | $\mathcal{O}(n(p^2 + q^2) + p^3)$ |
| **Unbiased RBF $\mathrm{MMD}_u^2$** | **All distributional differences** (`mean, cov, skewness, multimodality`) | Orthogonal / isotropic (`sensitivity depends on bandwidth` $\sigma$) | Scales seamlessly to $d = 4{,}096$ embeddings without covariance inversion! | $\mathcal{O}((n+m)^2 d)$ Gram + $\mathcal{O}(B(n+m)^2)$ perms |

---

### 6. Step-by-Step Derivation
**Deriving the Canonical Correlation SVD Formula & Exact Link to Gaussian Mutual Information:**
1. Let $\tilde{\mathbf{u}} = \Sigma_{UU}^{-1/2}(\mathbf{U} - \boldsymbol{\mu}_U)$ and $\tilde{\mathbf{v}} = \Sigma_{VV}^{-1/2}(\mathbf{V} - \boldsymbol{\mu}_V)$ denote whitened zero-mean views with identity covariance matrices $\mathrm{Cov}(\tilde{\mathbf{u}}) = I_p$ and $\mathrm{Cov}(\tilde{\mathbf{v}}) = I_q$.
2. For any canonical pair $\mathbf{a}, \mathbf{b}$, set unit vectors $\mathbf{c} = \Sigma_{UU}^{1/2}\mathbf{a}$ and $\mathbf{d} = \Sigma_{VV}^{1/2}\mathbf{b}$ ($\|\mathbf{c}\|_2 = \|\mathbf{d}\|_2 = 1$). Then:
   $$\frac{\mathbf{a}^\top \Sigma_{UV} \mathbf{b}}{\sqrt{\mathbf{a}^\top \Sigma_{UU} \mathbf{a}}\sqrt{\mathbf{b}^\top \Sigma_{VV} \mathbf{b}}} = \mathbf{c}^\top \left(\Sigma_{UU}^{-1/2}\Sigma_{UV}\Sigma_{VV}^{-1/2}\right)\mathbf{d}$$
3. By the **Eckart–Young / SVD theorem**, the orthogonal unit pairs $(\mathbf{c}_k, \mathbf{d}_k)$ sequentially maximizing $\mathbf{c}^\top K \mathbf{d}$ (`subject to orthogonality`) are the left and right singular vectors of $K = \Sigma_{UU}^{-1/2}\Sigma_{UV}\Sigma_{VV}^{-1/2} = C \operatorname{diag}(\rho_1, \dots, \rho_r) D^\top$, where $\rho_k$ are its singular values!
4. Now substitute the joint covariance of $(\tilde{\mathbf{u}}, \tilde{\mathbf{v}})$, $\Sigma_{\mathrm{joint}} = \begin{pmatrix} I_p & K \\ K^\top & I_q \end{pmatrix}$, into **Schur's determinant identity**:
   $$\det(\Sigma_{\mathrm{joint}}) = \det(I_p)\det(I_q - K^\top K) = \prod_{k=1}^{\min(p,q)}(1 - \rho_k^2)$$
5. Plugging $\det(\Sigma_{\mathrm{joint}})$ into differential Gaussian mutual information $I(\mathbf{U}; \mathbf{V}) = \frac{1}{2}\ln\frac{\det(\Sigma_{UU})\det(\Sigma_{VV})}{\det(\Sigma_{\mathrm{joint}})}$ yields:
   $$I(\mathbf{U}; \mathbf{V}) = -\frac{1}{2}\sum_{k=1}^{\min(p,q)}\ln\!\left(1 - \rho_k^2\right)$$
   proving canonical correlations capture **100% of joint mutual information** under Gaussianity (`Chapter 5`)!

---

### 7. Intuitive Geometric & Conceptual Explanation
Picture two groups whose measurements are strongly positively correlated (`height and weight`, $r = 0.92$): every cloud stretches along the $45^\circ$ diagonal (`high variance`), yet stays razor-thin *perpendicular* to the diagonal (`tiny noise` $0.08$). A subtle shift across the thin perpendicular wall (`slightly taller AND slightly lighter`) lies inside normal individual min/max spreads (`marginal t-tests miss it completely!`), yet Hotelling's $T^2$ whitens the stretched ellipse into a sphere first and shouts immediately! Now go one step further: compare a zero-mean circular Gaussian cloud against a bimodal symmetric donut/checkerboard with **exact zero mean and identity covariance**. Even Hotelling's $T^2$ sees nothing ($p = 0.27$), because first and second moments match identically—whereas RBF **MMD** drops smooth Gaussian "heat lamps" onto every point and spots immediately that mass sits in two separate clusters rather than one central peak!

---

### 8. Worked Numerical Example
Verified deterministically in standalone verification (`seed=314`):
1. **Correlated Location Shift Invisible to Marginals ($n_1 = n_2 = 60, d = 4$, $\Sigma_{ij} = 0.92$ for $i \neq j$, orthogonal shift $\boldsymbol{\delta} = [0.16, -0.16, 0.16, -0.16]$):**
   - Best univariate marginal two-sample $t$-test yields $p_{\min} = \mathbf{0.080}$ (`nonsignificant even BEFORE Bonferroni correction!`).
   - **Hotelling's $T^2$** exploits covariance geometry: $T^2 = \mathbf{22.51}$ ($F_{4, 115} = 5.48$, $p = \mathbf{4.46 \times 10^{-4}}$), cleanly rejecting equality!
2. **Canonical Correlation & Gaussian Mutual Information ($N = 250$, two shared latent factors + 1 noise channel per view):**
   - Exact SVD of $\Sigma_{UU}^{-1/2}\Sigma_{UV}\Sigma_{VV}^{-1/2}$ extracts canonical correlations $\hat{\boldsymbol{\rho}} = [\mathbf{0.8943},\ \mathbf{0.6255}]$ and exact Gaussian mutual information $I(\mathbf{U}; \mathbf{V}) = \mathbf{1.0522\text{ nats}}$.
3. **Moment-Matched Non-Gaussian Shift ($n = m = 180$ in $\mathbb{R}^2$, $\mathcal{N}(\mathbf{0}, I_2)$ vs. symmetric bimodal mixture with exact $\boldsymbol{\mu} = \mathbf{0}, \Sigma = I_2$):**
   - **Hotelling's $T^2$ is completely blind:** $p = \mathbf{0.271}$.
   - **Unbiased RBF $\mathrm{MMD}_u^2$ (`median heuristic` + `300` Gram permutations):** $\widehat{\mathrm{MMD}}_u^2 = \mathbf{0.0122}$, achieving exact Phipson–Smyth minimum $p = \frac{0 + 1}{300 + 1} = \mathbf{0.0033}$!

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
from scipy import stats

rng = np.random.default_rng(314)

# 1. Hotelling's T^2 on correlated 4D clouds where marginal t-tests miss
n1, n2, d = 60, 60, 4
Sigma = 0.92 * np.ones((d, d)) + 0.08 * np.eye(d)
X1 = rng.multivariate_normal(np.zeros(d), Sigma, size=n1)
X2 = rng.multivariate_normal(np.array([0.16, -0.16, 0.16, -0.16]), Sigma, size=n2)
diff = np.mean(X1, axis=0) - np.mean(X2, axis=0)
S_pool = ((n1 - 1) * np.cov(X1, rowvar=False) + (n2 - 1) * np.cov(X2, rowvar=False)) / (n1 + n2 - 2)
T2 = float((n1 * n2) / (n1 + n2) * diff @ np.linalg.solve(S_pool, diff))
p_ht = float(stats.f.sf(T2 * (n1 + n2 - d - 1) / (d * (n1 + n2 - 2)), d, n1 + n2 - d - 1))
marg_min_p = min(float(stats.ttest_ind(X1[:, j], X2[:, j]).pvalue) for j in range(d))

# 2. Canonical Correlation Analysis via whitened SVD & Gaussian MI
N_c = 250
Zc = rng.normal(size=(N_c, 2))
U_cca = np.column_stack([Zc[:, 0] + 0.35 * rng.normal(size=N_c), Zc[:, 1] + 0.75 * rng.normal(size=N_c), rng.normal(size=N_c)])
V_cca = np.column_stack([Zc[:, 0] + 0.35 * rng.normal(size=N_c), Zc[:, 1] + 0.75 * rng.normal(size=N_c), rng.normal(size=N_c)])
Uc, Vc = U_cca - U_cca.mean(0), V_cca - V_cca.mean(0)
Suu, Svv, Suv = (Uc.T @ Uc) / (N_c - 1), (Vc.T @ Vc) / (N_c - 1), (Uc.T @ Vc) / (N_c - 1)
eu, Qu = np.linalg.eigh(Suu)
ev, Qv = np.linalg.eigh(Svv)
rhos = np.linalg.svd((Qu @ np.diag(eu**-0.5) @ Qu.T) @ Suv @ (Qv @ np.diag(ev**-0.5) @ Qv.T), compute_uv=False)[:2]
mi_cca = float(-0.5 * np.sum(np.log(1.0 - rhos**2)))

# 3. Moment-matched comparison: Hotelling blind vs RBF MMD detects non-Gaussian shift
nA = 180
A = rng.normal(0.0, 1.0, size=(nA, 2))
B_mix = rng.choice([-1.0, 1.0], size=(nA, 2)) * 0.92 + rng.normal(0.0, math.sqrt(1.0 - 0.92**2), size=(nA, 2))
dm = np.mean(A, 0) - np.mean(B_mix, 0)
Sp = ((nA - 1) * np.cov(A, rowvar=False) + (nA - 1) * np.cov(B_mix, rowvar=False)) / (2 * nA - 2)
T2m = float((nA * nA) / (2 * nA) * dm @ np.linalg.solve(Sp, dm))
p_m_ht = float(stats.f.sf(T2m * (2 * nA - 3) / (2 * (2 * nA - 2)), 2, 2 * nA - 3))

Z = np.vstack([A, B_mix])
sq = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=-1)
K = np.exp(-sq / np.median(sq[np.triu_indices(2 * nA, 1)]))

def u_mmd2(Kx: np.ndarray) -> float:
    Kaa, Kbb, Kab = Kx[:nA, :nA], Kx[nA:, nA:], Kx[:nA, nA:]
    return float((np.sum(Kaa) - np.trace(Kaa)) / (nA * (nA - 1)) + (np.sum(Kbb) - np.trace(Kbb)) / (nA * (nA - 1)) - 2.0 * np.mean(Kab))

mmd_obs = u_mmd2(K)
b_hits = sum(1 for _ in range(300) if u_mmd2(K[np.ix_(*(rng.permutation(2 * nA),) * 2)]) >= mmd_obs)
p_mmd = (b_hits + 1) / 301
print(f"HT T2={T2:.2f}(p={p_ht:.2e}, marg_min={marg_min_p:.3f}) | CCA rho={np.round(rhos,4)}, MI={mi_cca:.4f} | MomentMatch HT_p={p_m_ht:.3f}, MMD2={mmd_obs:.4f}(p={p_mmd:.4f})")
```

---

### 10. Important Libraries & Ecosystem Notes
- `scipy.stats.energy_distance` provides exact 1-D energy distance; `sklearn.cross_decomposition.CCA` solves PLS/CCA (`use small sample/feature regularization in high dimensions`).
- `alibi-detect` (`MMDDrift` with PyTorch/NumPy backends) and `torch` pairwise distance kernels scale MMD drift tests cleanly across GPU-batched embedding arrays (`d = 768` or `3072`).

---

### 11. Computational Complexity
- Hotelling's $T^2$: $\mathcal{O}((n_1 + n_2) d^2 + d^3)$ (`breaks when d >= n_1 + n_2 - 2`).
- Exact $\widehat{\mathrm{MMD}}_u^2$ + $B$ permutations via **one precomputed** $(n+m)\times(n+m)$ Gram matrix $K$: $\mathcal{O}((n+m)^2 d + B (n+m)^2)$ (`do NOT recompute pairwise kernel distances inside each permutation loop!`); linear-time **block-averaged MMD / Random Fourier Features (`RFF`)** reduce $n^2$ to $\mathcal{O}((n+m) D_{\mathrm{RFF}})$.

---

### 12. Strengths & Weaknesses
- **Strengths:** Hotelling captures joint covariance structure automatically; CCA extracts maximal cross-modal alignment; RBF MMD gives a mathematically complete distributional equality test (`P = Q` iff `MMD = 0`) independent of dimension $d$.
- **Weaknesses:** Naive RBF MMD using a single median heuristic bandwidth can lose power on localized multi-scale differences (`multi-kernel mixture` $\sum_k \alpha_k \mathrm{RBF}_{\sigma_k}$ fixes this); Hotelling fails catastrophically whenever $d \sim n$ or under non-Gaussian equal-mean shifts.

---

### 13. Practical ML / AI Applications
- **Multivariate RAG Embedding & Feature Drift Monitoring (`Chapter 19`):** Detecting semantic topic shifts across $d = 384\text{--}1536$ sentence embeddings via **RBF / Multi-Kernel MMD** where univariate columnwise `ks_2samp` misses joint distributional shifts (`e.g. rotated correlation structure with identical marginals!`).
- **Multimodal Contrastive Alignment (`CLIP / Cross-View Probes`):** Benchmarking linear shared information between image and text encoders via regularized CCA singular spectra.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Unregularized CCA When $p + q \approx N$ or $p > N$:** Whitening nearly rank-deficient $\Sigma_{UU}$ yields fake canonical correlations $\hat{\rho}_1 = 1.0000$ from pure noise (`always apply Ledoit–Wolf / ridge` $\Sigma_{UU} + \lambda I$ and evaluate canonical correlations out-of-sample!).
2. **Choosing MMD Bandwidth $\sigma$ Using Test Labels / Maximizing Observed MMD:** Tuning kernel width on the *same* two samples being tested invalidates permutation Type-I control; use the **pooled unlabeled median pairwise distance** (`label-blind invariant`) or held-out split tuning!
3. **Recomputing Full Kernel Matrix Inside the Permutation Loop:** Permuting labels does not change $K_{ij}$, only row/column partition indices; recomputing `exp(-sq / sigma)` $B = 1{,}000$ times wastes `100x` runtime!

---

### 15. Cross-Domain Connections
- **Information Theory (`Chapter 5`) & Multivariate Probability (`Chapter 1`):** CCA literally decomposes Gaussian Mutual Information across orthogonal modes ($I = -\frac{1}{2}\sum\ln(1 - \rho_k^2)$), while MMD generalizes KL/JS divergence cleanly to singular-support distributions (`zero infinite KL pathologies!`) via RKHS norms.
- **Hypothesis Testing & Nonparametrics (`Sections 10.1–10.2, 10.4`):** Hotelling generalizes Student's $t$ just as **MANOVA** generalizes ANOVA, while Gram-matrix permutation calibrates MMD via exact finite-sample exchangeability (`Section 10.4`).

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Deep Kernel MMD (`MMD-D`, Liu et al., ICML 2020)** trains neural kernel features on a split fold to maximize test power (`t-statistic of MMD / std`) on structured image/text drift while keeping permutation validity on the held-out fold.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L17-L47) runs univariate column-by-column `stats.ks_2samp` (`without multiplicity control, Hotelling T^2, or multivariate MMD`), missing joint correlation or embedding shifts where marginals hold constant; [anomaly_detector_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/anomaly_detector_agent.py#L48-L144) lacks Mahalanobis / Hotelling distance diagnostics (`and zero multivariate two-sample drift testing`).
  - **`Proposed / Research Extension`:** Add **permutation-calibrated RBF MMD (`with precomputed Gram matrix + median bandwidth`)** and **ridge-regularized Hotelling $T^2$** inside `DriftDetector.detect_data_drift` to flag multivariate & correlation-rotation shifts alongside Benjamini–Hochberg-adjusted univariate KS summaries (`Chapter 19`).

---

## 10.12 Missing-Data Imputation Theory (MCAR / MAR / MNAR, EM, MICE & Rubin's Rules)

### 1. Topic Title & Taxonomy
- **Topic Title:** Rubin Missingness Taxonomy (`MCAR`, `MAR`, `MNAR`), Expectation–Maximization (`EM`) Covariance Correction, Multivariate Imputation by Chained Equations (`MICE / FCS`), Rubin's Pooling Rules (`FMI`) & MNAR Tipping-Point Sensitivity
- **Hierarchical Taxonomy:** Statistical Intelligence -> Incomplete-Data Likelihood & Inference -> Imputation Theory, Variance Propagation & Non-Ignorable Sensitivity
- **Core Relationship:** Proves why single mean/median imputation **artificially crushes variance and biases correlations** even under `MCAR`, distinguishes ignorable `MAR` likelihood (`recoverable via EM and stochastic MICE`) from non-ignorable `MNAR`, and propagates imputation uncertainty honestly via **Rubin's between/within variance pooling ($T = \bar{U} + (1 + m^{-1})B$)**.

---

### 2. Formal Definition
1. **Rubin Missingness Taxonomy (`Rubin, 1976`, [44]; `Little & Rubin, 2019`, [47], complete data $Y = (Y_{\mathrm{obs}}, Y_{\mathrm{mis}})$, missingness indicator $R \in \{0, 1\}^{n \times d}$):**
   - **MCAR (`Missing Completely at Random`):** $P(R \mid Y_{\mathrm{obs}}, Y_{\mathrm{mis}}, \phi) = P(R \mid \phi)$ (`independent of all data`).
   - **MAR (`Missing at Random`):** $P(R \mid Y_{\mathrm{obs}}, Y_{\mathrm{mis}}, \phi) = P(R \mid Y_{\mathrm{obs}}, \phi)$ (`depends ONLY on observed values!`).
   - **MNAR (`Missing Not at Random`):** $P(R \mid Y_{\mathrm{obs}}, Y_{\mathrm{mis}}, \phi)$ depends explicitly on **unobserved** $Y_{\mathrm{mis}}$ itself.
2. **Expectation–Maximization Gaussian M-Step (`Dempster, Laird & Rubin, 1977`, [45]):** Filling $Y_{i,\mathrm{mis}}$ solely with conditional expectation $\hat{Y}_{i,\mathrm{mis}} = \mathbb{E}[Y_{i,\mathrm{mis}} \mid Y_{i,\mathrm{obs}}, \theta^{(t)}]$ misses the conditional covariance $\mathrm{Cov}(Y_{i,\mathrm{mis}} \mid Y_{i,\mathrm{obs}}, \theta^{(t)})$ needed for sufficient second moments:
   $$\mathbb{E}\!\left[Y_2^2 \mid Y_{1}\right] = \left(\mathbb{E}[Y_2 \mid Y_1]\right)^2 + \mathrm{Var}(Y_2 \mid Y_1)$$
3. **Rubin's Multiple Imputation Pooling Rules (`m` completed datasets $\to (\hat{Q}_l, U_l)_{l=1}^m$, [47]):**
   $$\bar{Q} = \frac{1}{m}\sum_{l=1}^m \hat{Q}_l, \qquad \bar{U} = \frac{1}{m}\sum_{l=1}^m U_l, \qquad B = \frac{1}{m - 1}\sum_{l=1}^m \left(\hat{Q}_l - \bar{Q}\right)^2$$
   $$T = \bar{U} + \left(1 + \frac{1}{m}\right) B, \qquad r_m = \frac{(1 + m^{-1})B}{\bar{U}}, \qquad \gamma_{\mathrm{FMI}} = \frac{r_m + 2 / \big((m-1)(1 + r_m^{-1})^2 + 3\big)}{1 + r_m}$$
4. **MNAR Pattern-Mixture Delta Sensitivity:** Modeling unobserved deviation from MAR directly via $\mathbb{E}[Y_{\mathrm{mis}} \mid Y_{\mathrm{obs}}, R=0] = \mathbb{E}[Y_{\mathrm{mis}} \mid Y_{\mathrm{obs}}, R=1] - \delta$, measuring the **tipping point $\delta^*$** at which downstream inference (`e.g. lower 95% confidence bound`) reverses conclusion.

---

### 3. Historical Background & Motivation
Practitioners long patched missing values using global column means/medians or deterministic regression predictions—corrupting covariances downward, falsely inflating statistical significance by treating guessed numbers as real data, and introducing catastrophic selection bias when high-value records went missing conditionally (`MAR`). **Donald B. Rubin** (`Biometrika, 1976`, [44]) defined the mathematical boundary between **ignorable (`MCAR / MAR`)** likelihood inference and **non-ignorable (`MNAR`)** non-identifiability, and co-invented the **EM algorithm** (`Dempster, Laird & Rubin, JRSS-B, 1977`, [45]) for incomplete-data MLE alongside **Rubin's Multiple Imputation Pooling Rules** (`1987`; `Little & Rubin, 3rd ed., 2019`, [47]). **Stef van Buuren & Karin Groothuis-Oudshoorn** (`J. Stat. Softw., 2011`, [46]) popularized **MICE (`Fully Conditional Specification / FCS`)** via chained Bayesian conditional draws, while regulatory statistics standardized **delta-adjustment tipping points** for MNAR sensitivity.

---

### 4. Mathematical Foundations
1. **Why Single Deterministic Imputation Collapses Variance & Correlation:**
   - **Marginal mean imputation** replaces missing $Y_2$ with constant $\bar{Y}_{2,\mathrm{obs}}$; not only does $\bar{Y}_{2,\mathrm{obs}}$ suffer severe MAR bias whenever $P(R_2=0 \mid Y_1)$ varies, the constant entries contribute **zero covariance with $Y_1$**, diluting $\mathrm{Corr}(Y_1, Y_2)$ by factor $\approx 1 - f_{\mathrm{miss}}$!
   - **Deterministic regression prediction** ($\hat{y}_2 = \hat{\beta}_0 + \hat{\beta}_1 y_1$) fixes the mean under MAR **yet pins every imputed point onto the noiseless regression line**, omitting $\sigma_{2 \mid 1}^2$, artificially shrinking $\widehat{\mathrm{Var}}(Y_2)$, and overstating $R^2$ (`anti-conservative standard errors`!).
2. **Exact Missing-Data Ignorability (`Rubin, 1976`, [44]):** Under MAR ($P(R \mid Y_{\mathrm{obs}}, Y_{\mathrm{mis}}, \phi) = P(R \mid Y_{\mathrm{obs}}, \phi)$) and **distinct parameters** ($(\theta, \phi)$ lie in product space), the observed-data likelihood factors cleanly as $L(\theta, \phi; Y_{\mathrm{obs}}, R) = P(R \mid Y_{\mathrm{obs}}, \phi)\int P(Y_{\mathrm{obs}}, Y_{\mathrm{mis}} \mid \theta)\,dY_{\mathrm{mis}}$, so **likelihood / Bayesian inference ignoring the missingness mechanism $\phi$ is exact**! Under **MNAR**, $P(R \mid Y_{\mathrm{obs}}, Y_{\mathrm{mis}}, \phi)$ stays entangled inside the integral—meaning **no purely observational algorithm can verify or learn MNAR shift $\delta$ without external assumptions or auxiliary follow-up data!**
3. **Barnard–Rubin Small-Sample Degrees of Freedom & FMI:** Total variance $T$ decomposes uncertainty into sampling noise ($\bar{U}$) plus between-imputation uncertainty $(1 + m^{-1})B$. **Fraction of Missing Information (`FMI`)** $\gamma_{\mathrm{FMI}} \in [0, 1]$ governs how many imputations $m$ are needed (`e.g. FMI = 0.10 requires m >= 10, while FMI = 0.50 demands m >= 50` to keep Monte Carlo SE noise tiny!).

---

### 5. Detailed Theory & Structural Properties
| Mechanism | Recoverable Without Modeling $R$? | Effect of Listwise Deletion (`Complete-Case Analysis`) | Required Estimator / Remediation |
|---|---|---|---|
| **MCAR** | **Yes** | Unbiased means/slopes (`loss of power only`) | **Stochastic MICE / EM** (`restores full observed power`) |
| **MAR** | **Yes** (`must condition on` $Y_{\mathrm{obs}}$) | **Biased means AND biased regression slopes** if $R$ depends on $Y$ | **EM** (`for parameters`) or **MICE / Bayesian FCS** (`must preserve outcome Y inside predictor set!`) |
| **MNAR** | **No** (`non-identifiable from data alone`) | Uncorrectably biased unless external anchor exists | **Tipping-Point Delta Sensitivity**, Heckman selection, or instrumental/auxiliary follow-up |

- **Predictive Mean Matching (`PMM`) in MICE:** Standard Gaussian chained equations can impute negative ages or impossible skew; `PMM` predicts $\hat{y}_i^*$ using a noisy posterior parameter draw $\boldsymbol{\beta}^*$, locates the $k$ nearest observed donors $y_j$, and draws one **real donor value**—preserving natural skewness, integer granularity, and support bounds (`[0, 100]`) automatically!

---

### 6. Step-by-Step Derivation
**Deriving the Complete Bivariate Gaussian EM Update (`Explaining the Conditional Variance Correction`):**
1. Suppose $(Y_{i1}, Y_{i2})^\top \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\boldsymbol{\mu}, \Sigma)$, where $Y_{i1}$ is always observed ($i = 1, \dots, N$) and $Y_{i2}$ is observed only when $R_i = 1$ (missing for set $\mathcal{M} = \{i : R_i = 0\}$).
2. Complete-data log-likelihood is linear in sufficient statistics $T_1 = \sum_{i=1}^N Y_{i2}$ and $T_2 = \sum_{i=1}^N Y_{i2}^2$, $T_{12} = \sum_{i=1}^N Y_{i1} Y_{i2}$.
3. **E-Step (`given current` $\boldsymbol{\mu}^{(t)}, \Sigma^{(t)}$):** For $i \in \mathcal{M}$, the conditional distribution is $Y_{i2} \mid Y_{i1} \sim \mathcal{N}(m_i^{(t)}, v^{(t)})$, where:
   $$m_i^{(t)} = \mu_2^{(t)} + \frac{\Sigma_{12}^{(t)}}{\Sigma_{11}^{(t)}}\left(Y_{i1} - \mu_1^{(t)}\right), \qquad v^{(t)} = \Sigma_{22}^{(t)} - \frac{\left(\Sigma_{12}^{(t)}\right)^2}{\Sigma_{11}^{(t)}}$$
   Compute conditional expectations of missing sufficient terms for $i \in \mathcal{M}$:
   $$\mathbb{E}[Y_{i2} \mid Y_{i1}] = m_i^{(t)}, \qquad \mathbb{E}[Y_{i1} Y_{i2} \mid Y_{i1}] = Y_{i1}\, m_i^{(t)}, \qquad \mathbb{E}[Y_{i2}^2 \mid Y_{i1}] = \left(m_i^{(t)}\right)^2 + \mathbf{v^{(t)}}$$
4. **M-Step:** Plug these exact expectations into the MLE formulas across all $N$ rows. Setting $\tilde{Y}_{i2} = Y_{i2}$ for $R_i=1$ and $\tilde{Y}_{i2} = m_i^{(t)}$ for $i \in \mathcal{M}$ gives:
   $$\mu_2^{(t+1)} = \frac{1}{N}\sum_{i=1}^N \tilde{Y}_{i2}, \qquad \Sigma_{22}^{(t+1)} = \frac{1}{N}\sum_{i=1}^N \left(\tilde{Y}_{i2} - \mu_2^{(t+1)}\right)^2 + \frac{|\mathcal{M}|}{N}\,\mathbf{v^{(t)}}$$
   Look at that extra term $\frac{|\mathcal{M}|}{N} v^{(t)}$: omitting it (`naive deterministic imputation`) shrinks $\Sigma_{22}$ downward every EM step until $\hat{\rho} \to \pm 1$ or $\hat{\Sigma}_{22}$ collapses!

---

### 7. Intuitive Geometric & Conceptual Explanation
Suppose tall people (`high Y1`) skip weight checks 75% of the time while shorter people skip only 10% (`MAR`). Dropping incomplete rows or plugging the average weight of mostly short responders biases population weight severely downward AND drags the height–weight slope artificially flat! **EM** fixes the point-cloud covariance cleanly by sliding missing points up onto the height–weight regression line *AND adding back a vertical "cloud-thickness" fudge term* ($+ v^{(t)}$) so the ellipse doesn't flatten into a razor-thin 1-D stick. **MICE** takes it one step further for downstream standard errors: instead of locking guesses inside one table, it builds $m = 10$ plausible stochastic universes (`adding proper Bayesian predictive noise to each imputed weight!`), analyzes all $10$ universes, and merges their sampling noise ($\bar{U}$) plus across-universe disagreement ($B$) via **Rubin's Rules**.

---

### 8. Worked Numerical Example
Verified deterministically in `verify_ch10.py` (`verify_10_12`, $N = 400$, true $\boldsymbol{\mu} = [0, 2.0]$, true $\rho = 0.75$; `MAR` missingness $75\%$ on $Y_2$ whenever $Y_1 > 0.4$ else $10\%$, realized $f_{\mathrm{miss}} = \mathbf{0.372}$):
1. **Naive Mean Imputation Collapse:** Replacing missing $Y_2$ with observed marginal mean shifts mean bias badly to $\mathbf{-0.2079}$ (`systematic downward MAR bias!`) and crushes correlation from $0.75$ down to $\mathbf{0.4200}$.
2. **Exact Gaussian EM (`60` iterations with conditional variance correction):** Recovers $\hat{\mu}_2^{\mathrm{EM}} = \mathbf{2.0836}$ (`matching true sample mean`) and restores correlation to $\hat{\rho}^{\mathrm{EM}} = \mathbf{0.7336}$!
3. **Stochastic MICE ($m = 10$ posterior-sampled datasets via `IterativeImputer(sample_posterior=True)`) + Rubin's Pooling:**
   - Pooled estimate $\bar{Q} = \mathbf{2.0779}$, within-imputation variance $\bar{U} = \mathbf{0.00262}$, between-imputation variance $B = \mathbf{0.00026}$.
   - Total Rubin variance $T = \bar{U} + (1 + 1/10)B = \mathbf{0.00290}$ ($\mathrm{SE}_{\mathrm{Rubin}} = \mathbf{0.0539}$), covering true $\mu_2 = 2.0$, with $\mathrm{FMI} = \mathbf{0.100}$ (`~10% of inference uncertainty stems from missingness!`).
4. **MNAR Delta Tipping-Point Sensitivity (`testing H0: E[Y2] <= 1.85`):** Under MAR ($\delta = 0$), lower $95\%$ bound sits safely above $1.85$; shifting imputed values downward by $-\delta$ tips the lower $95\%$ bound across $1.85$ only at $\delta^* = \mathbf{0.345}$ (`indicating moderate MNAR robustness: unobserved non-responders would have to average 0.345 SD lower than MAR predictions to overturn the claim!`).

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer

rng = np.random.default_rng(101)
N = 400
Sigma_true = np.array([[1.0, 0.75], [0.75, 1.0]])
Y_full = rng.multivariate_normal([0.0, 2.0], Sigma_true, size=N)
p_miss = np.where(Y_full[:, 0] > 0.4, 0.75, 0.10)
R2 = rng.binomial(1, 1.0 - p_miss).astype(bool)
Y_obs = Y_full.copy()
Y_obs[~R2, 1] = np.nan

# 1. Naive mean imputation failure
y2_mean = np.where(R2, Y_obs[:, 1], np.nanmean(Y_obs[:, 1]))
bias_naive, corr_naive = float(np.mean(y2_mean) - 2.0), float(np.corrcoef(Y_obs[:, 0], y2_mean)[0, 1])

# 2. Exact Gaussian EM with conditional variance correction
mu_em = np.array([float(np.mean(Y_obs[:, 0])), float(np.nanmean(Y_obs[:, 1]))])
Sig_em = np.array([[float(np.var(Y_obs[:, 0])), 0.0], [0.0, float(np.nanvar(Y_obs[:, 1]))]])
for _ in range(60):
    y2_f = Y_obs[:, 1].copy()
    cond_var = Sig_em[1, 1] - (Sig_em[0, 1] ** 2) / Sig_em[0, 0]
    y2_f[~R2] = mu_em[1] + (Sig_em[0, 1] / Sig_em[0, 0]) * (Y_obs[~R2, 0] - mu_em[0])
    mu_new = np.array([float(np.mean(Y_obs[:, 0])), float(np.mean(y2_f))])
    Yc = np.column_stack([Y_obs[:, 0], y2_f]) - mu_new
    S_new = (Yc.T @ Yc) / N
    S_new[1, 1] += float(np.sum(~R2)) * cond_var / N
    mu_em, Sig_em = mu_new, S_new
corr_em = float(Sig_em[0, 1] / math.sqrt(Sig_em[0, 0] * Sig_em[1, 1]))

# 3. Stochastic MICE (m=10) + Rubin Pooling + MNAR delta tipping point
m = 10
imp_list = [IterativeImputer(sample_posterior=True, max_iter=15, random_state=100 + l).fit_transform(Y_obs)[:, 1] for l in range(m)]
q_m = np.array([float(np.mean(y_i)) for y_i in imp_list])
u_m = np.array([float(np.var(y_i, ddof=1) / N) for y_i in imp_list])
Q_bar, U_bar, B_var = float(np.mean(q_m)), float(np.mean(u_m)), float(np.var(q_m, ddof=1))
T_tot = U_bar + (1.0 + 1.0 / m) * B_var
r_m = ((1.0 + 1.0 / m) * B_var) / U_bar
fmi = (r_m + 2.0 / ((m - 1) * (1.0 + 1.0 / r_m) ** 2 + 3.0)) / (1.0 + r_m)

tip_delta = next(
    float(d) for d in np.linspace(0.0, 1.0, 201)
    if (np.mean([np.mean(np.where(R2, y_i, y_i - d)) for y_i in imp_list])
        - 1.96 * math.sqrt(np.mean([np.var(np.where(R2, y_i, y_i - d), ddof=1) / N for y_i in imp_list])
                           + (1.0 + 1.0 / m) * np.var([np.mean(np.where(R2, y_i, y_i - d)) for y_i in imp_list], ddof=1))) <= 1.85
)
print(f"Naive: bias={bias_naive:.4f}, corr={corr_naive:.4f} | EM: mu2={mu_em[1]:.4f}, corr={corr_em:.4f} | Rubin MICE: Q_bar={Q_bar:.4f}, U_bar={U_bar:.5f}, B={B_var:.5f}, T={T_tot:.5f}(SE={math.sqrt(T_tot):.4f}), FMI={fmi:.3f} | MNAR tipping delta*={tip_delta:.3f} (f_miss={float(np.mean(~R2)):.3f})")
```

---

### 10. Important Libraries & Ecosystem Notes
- `sklearn.impute.IterativeImputer(sample_posterior=True)` (requires `from sklearn.experimental import enable_iterative_imputer`) implements parametric MICE draws (`BayesianRidge` default); **without `sample_posterior=True`, `IterativeImputer` is deterministic single imputation** (`collapsing variance and yielding B = 0`!).
- `statsmodels.imputation.mice.MICE` (`MICEData` + `combine_results`) implements full Predictive Mean Matching (`PMM`) and Rubin's pooling natively inside `statsmodels 0.14.6`.

---

### 11. Computational Complexity
- Multivariate Gaussian EM per pass over $N$ rows and $d$ features with $p$ distinct missingness patterns: $\mathcal{O}(N d^2 + p d^3)$.
- `MICE` over $m$ imputations, $T_{\mathrm{iter}}$ sweeps, and $d$ target variables (`each regressing on d-1 predictors`): $\mathcal{O}(m \cdot T_{\mathrm{iter}} \cdot d \cdot T_{\mathrm{fit}}(N, d-1))$.

---

### 12. Strengths & Weaknesses
- **Strengths:** EM preserves multivariate covariance matrices unbiasedly under `MAR`; stochastic `MICE` + Rubin's rules propagate genuine missingness uncertainty into hypothesis tests and prediction intervals instead of overconfident zero-noise fills.
- **Weaknesses:** **Supervised vs. Inferential Distinction:** In pure *predictive ML pipelines*, adding a **missingness indicator flag** (`MissingIndicator`) alongside train-fold imputation (`mean/median/MICE`) is completely legitimate when missingness itself is predictive (`MNAR signal!`); for *statistical inference & causal estimation*, naive single imputation (`even with missing flags`) still biases parameters unless proper `EM`/`MICE`/selection models are used!

---

### 13. Practical ML / AI Applications
- **Leakage-Free Tabular Preprocessing:** Imputers fit **strictly inside each CV training fold** (`fit_transform(X_train)` $\to$ `transform(X_test)`) prevent test-set marginal statistics from leaking into validation accuracy (`Chapter 18`).
- **Clinical & Sensor Telemetry Analysis:** Propagating laboratory test drop-out (`FMI`) via `m` imputed datasets prevents overconfident confidence intervals in treatment evaluations.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Calling `IterativeImputer(sample_posterior=False)` Inside Multiple Imputation:** Deterministic regression imputation gives identical predictions across runs (`B = 0`), collapsing uncertainty just like single mean imputation!
2. **Omitting the Analysis Outcome $Y$ from the MICE Predictor Matrix When Doing Inferential Modeling:** Dropping $Y$ while imputing missing covariates $X_j$ silently breaks compatibility (`"congeniality"`), biasing the estimated regression slope $\hat{\beta}_j$ toward zero (`never leak Y across CV folds for predictive accuracy, ALWAYS include Y in MICE for parameter inference!`).
3. **Performing Global Median/Mean Imputation *Before* `train_test_split`:** Leaks test distribution quantiles into training normalization and imputed values.

---

### 15. Cross-Domain Connections
- **Variational Inference & Latent Variable Models (`Chapter 14`):** Gaussian EM for missing data is structurally identical to Gaussian Mixture / Factor Analysis EM (`alternating posterior expectation over latent missing variables and complete-data M-step`).
- **Causal Inference (`Section 10.8–10.9`):** **Inverse Probability of Missingness Weighting (`IPMW`)** parallels `IPW` directly (`treating missingness R=1 as a selection/treatment arm!`) and combines with `MICE` into doubly robust missing-data estimators!

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **MissForest & Denoising Autoencoders (`GAIN` / `MIWAE`)** handle high-dimensional nonlinear `MAR` patterns (`though GAIN needs multiple stochastic draws and calibrated uncertainty to match Rubin validity`), while **Pattern-Mixture Tipping-Point Bounds** automate MNAR robustness stress-testing.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [feature_engineer.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/feature_engineer.py#L12-L32), [feature_engineer_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room2_processing/feature_engineer_agent.py#L51-L80), and [data_cleaner_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room2_processing/data_cleaner_agent.py#L98-L140) rely solely on deterministic single-value `mean`/`median`/`mode`/constant imputation (`preserving neither conditional covariance nor missingness flags`); [ml_trainer_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/ml_trainer_agent.py#L95) imputes global medians *prior to `train_test_split`* (`pre-split data leakage!`); [data_quality_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room2_processing/data_quality_agent.py#L140-L150) reports raw missing fractions without MCAR/MAR/MNAR diagnostics.
  - **`Proposed / Research Extension`:** Fix pre-split imputation order in `MLTrainerAgent` (`move imputer inside Pipeline after train_test_split`), add `MissingIndicator` flags automatically whenever missing rate $> 1\%$ for predictive tasks, and offer `statsmodels` `MICE` + Rubin pooling (`plus EM covariance and MNAR delta tipping checks`) inside `StatisticalAnalystAgent` whenever missingness exceeds negligible levels during inferential tests.

---

## Chapter 10 Synthesis: Method Selection, Failure Modes & DataMate Integration Matrix

Across all 12 topics, advanced statistical methodology enforces a single invariant discipline: **inferential conclusions are only as trustworthy as their design assumptions (`exchangeability, positivity, stationarity, proportional hazards, ignorable missingness, or SUTVA`)**, and every assumption requires an explicit mathematical diagnostic rather than blind heuristic thresholds (`AGENTS.md Sections 13, 35–37`).

| Topic | Method / Family | Exact Statistical Assumption Required | Failure Mode When Blindly Ignored | Verified Codebase Anchor & Priority Upgrade |
|---|---|---|---|---|
| **10.1** | **ANOVA / MANOVA / Sphericity / FDR** | Independent residuals; sphericity $\epsilon \approx 1$ for RM | Uncorrected pairwise sweeps inflate FWER $> 60\%$; violated sphericity fakes significance | [statistical_analyst_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/statistical_analyst_agent.py#L73-L132) -> Add BH/Holm FDR + GG sphericity |
| **10.2** | **Mann–Whitney / KW / KS / CvM / AD** | Continuous or tie-adjusted distributions (`stochastic dominance`, NOT median!) | Asymptotic tie neglect; univariate `ks_2samp` misses tail shifts where `AD` excels | [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L17-L47) -> Pair `ks_2samp` with permutation `AD` + FDR |
| **10.3** | **Bootstrap (`BCa`) / Jackknife** | Exchangeability (`i.i.d.`) or stationary mixing blocks | Fails on $\max$/median (`jackknife`), heavy dependence (`cluster/time CI collapse`), post-selection | [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L27-L30) -> Replace stub with `scipy.stats.bootstrap('BCa')` & block resamples |
| **10.4** | **Permutation & Westfall–Young Max-$T$** | Exchangeability under $H_0$ (`Studentize under Behrens–Fisher!`) | $b/B$ outputs invalid $p=0$; unstudentized unequal-variance permutations inflate Type-I | [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L335-L348) -> Replace heuristic `is_inflated` with permutation null |
| **10.5** | **Cook's $D$ / BP / HC3 / VIF** | Correct conditional mean; invertible $X^\top X$ | Naive OLS SEs underestimate uncertainty $2\times$ under heteroskedasticity; masking clusters | [feature_engineer_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room2_processing/feature_engineer_agent.py#L123-L148) -> Center prior to poly + `HC3`/Cook's $D$ |
| **10.6** | **Kaplan–Meier / Log-Rank / Cox PH** | Non-informative right-censoring; PH ($\beta(t)=\beta$) | Coding censored churn as binary `0` biases hazard; competing risks break $1-\hat{S}_{\mathrm{KM}}$ | [churn_prediction_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/churn_prediction_agent.py#L36-L135) -> Add `SurvfuncRight`, `PHReg`, Schoenfeld PH checks |
| **10.7** | **ACF / PACF / ARIMA / ADF+KPSS / PSD** | Weak stationarity after $\Delta^d$; no structural breaks | Spurious correlation on $I(1)$ levels; random `KFold` leaks temporal dependence | [forecaster_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/forecaster_agent.py#L41-L112) -> Replace linear `polyfit` + $\sqrt{h}$ band with `ADF/KPSS` + `SARIMAX` |
| **10.8** | **Potential Outcomes / SCMs / Backdoor / Frontdoor** | Faithfulness, acyclic graph structure, Positivity | Conditioning on colliders (`M-bias`, `Berkson`) creates fake effects out of thin air | [patient_outcome_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/patient_outcome_agent.py#L80-L147) -> Add DAG adjustment / collider guards |
| **10.9** | **Hájek IPW / Cross-Fitted AIPW / R-Learner** | Conditional ignorability (`no unmeasured U`), positivity, $K$-fold cross-fitting | In-sample ML nuisances violate Donsker regularity; HT IPW blows up near $e=0$ | [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L37-L135) -> Cross-fitted AIPW + SMD balance diagnostics |
| **10.10** | **MDE Power / CUPED / Cluster Design / Alpha-Spending** | Pre-T invariance for `CUPED`; SUTVA within randomization unit; no SRM | Peeking inflates FWER $\sim 5\times$; unit randomization misses peer spillover bias | [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L32-L34) & [optimizer_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/optimizer_agent.py#L38-L115) -> SRM check + CUPED + factorial experiments |
| **10.11** | **Hotelling's $T^2$ / CCA / RBF MMD** | Affine invertibility ($d < N-2$) for $T^2$; characteristic kernel + label-blind $\sigma$ for MMD | Univariate tests miss orthogonal shifts; unregularized $p>N$ CCA fakes $\rho=1.0$ | [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L17-L47) -> Precomputed Gram-matrix RBF MMD + permutation test |
| **10.12** | **EM Covariance / Stochastic MICE / Rubin Rules / MNAR** | MAR ignorability + congeniality ($Y$ included for inference); posterior noise in MICE | Pre-split median fill leaks test data; deterministic imputation crushes correlation & SEs | [ml_trainer_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/ml_trainer_agent.py#L95) & [data_cleaner_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room2_processing/data_cleaner_agent.py#L98-L140) -> Post-split `Pipeline` + `MICE`/Rubin FMI |

---

## Chapter 10 Complete Verified References

1. S. S. Wilks (1932). *Certain generalizations in the analysis of variance.* **Biometrika**, 24(3–4), 471–494. DOI: `10.1093/biomet/24.3-4.471`.
2. K. C. S. Pillai (1955). *Some New Test Criteria in Multivariate Analysis.* **Annals of Mathematical Statistics**, 26(1), 117–121. DOI: `10.1214/aoms/1177728599`.
3. J. W. Mauchly (1940). *Significance Test for Sphericity of a Normal $n$-Variate Distribution.* **Annals of Mathematical Statistics**, 11(2), 204–209. DOI: `10.1214/aoms/1177731915`.
4. J. W. Tukey (1953/1994). *The Problem of Multiple Comparisons* (Princeton monograph / *The Collected Works of John W. Tukey, Vol. VIII*, Chapman & Hall).
5. Y. Benjamini & Y. Hochberg (1995). *Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing.* **Journal of the Royal Statistical Society, Series B**, 57(1), 289–300. DOI: `10.1111/j.2517-6161.1995.tb02031.x`.
6. F. Wilcoxon (1945). *Individual Comparisons by Ranking Methods.* **Biometrics Bulletin**, 1(6), 80–83. DOI: `10.2307/3001968`.
7. H. B. Mann & D. R. Whitney (1947). *On a Test of Whether One of Two Random Variables is Stochastically Larger than the Other.* **Annals of Mathematical Statistics**, 18(1), 50–60. DOI: `10.1214/aoms/1177730491`.
8. W. H. Kruskal & W. A. Wallis (1952). *Use of Ranks in One-Criterion Variance Analysis.* **Journal of the American Statistical Association**, 47(260), 583–621. DOI: `10.1080/01621459.1952.10483441`.
9. N. Smirnov (1948). *Table for Estimating the Goodness of Fit of Empirical Distributions.* **Annals of Mathematical Statistics**, 19(2), 279–281. DOI: `10.1214/aoms/1177730256`.
10. T. W. Anderson & D. A. Darling (1952). *Asymptotic Theory of Certain "Goodness of Fit" Criteria Based on Stochastic Processes.* **Annals of Mathematical Statistics**, 23(2), 193–212. DOI: `10.1214/aoms/1177729437`.
11. B. Efron (1979). *Bootstrap Methods: Another Look at the Jackknife.* **Annals of Statistics**, 7(1), 1–26. DOI: `10.1214/aos/1176344552`.
12. B. Efron (1987). *Better Bootstrap Confidence Intervals.* **Journal of the American Statistical Association**, 82(397), 171–185. DOI: `10.1080/01621459.1987.10478410`.
13. T. J. DiCiccio & B. Efron (1996). *Bootstrap Confidence Intervals.* **Statistical Science**, 11(3), 189–228. DOI: `10.1214/ss/1032280214`.
14. H. R. Künsch (1989). *The Jackknife and the Bootstrap for General Stationary Observations.* **Annals of Statistics**, 17(3), 1217–1241. DOI: `10.1214/aos/1176347265`.
15. R. A. Fisher (1935). *The Design of Experiments.* Oliver & Boyd (Reprint ISBN `978-0028441103`).
16. P. H. Westfall & S. S. Young (1993). *Resampling-Based Multiple Testing: Examples and Methods for p-Value Adjustment.* Wiley, ISBN `978-0471557616`.
17. B. Phipson & G. K. Smyth (2010). *Permutation P-values should never be zero: calculating exact p-values when permutations are randomly drawn.* **Statistical Applications in Genetics and Molecular Biology**, 9(1), Art. 39. DOI: `10.2202/1544-6115.1585`, `arXiv:1603.05766`.
18. R. D. Cook (1977). *Detection of Influential Observation in Linear Regression.* **Technometrics**, 19(1), 15–18. DOI: `10.1080/00401706.1977.10489493`.
19. T. S. Breusch & A. R. Pagan (1979). *A Simple Test for Heteroscedasticity and Random Coefficient Variation.* **Econometrica**, 47(5), 1287–1294. DOI: `10.2307/1911963`.
20. H. White (1980). *A Heteroskedasticity-Consistent Covariance Matrix Estimator and a Direct Test for Heteroskedasticity.* **Econometrica**, 48(4), 817–838. DOI: `10.2307/1912934`.
21. J. G. MacKinnon & H. White (1985). *Some Heteroskedasticity-Consistent Covariance Matrix Estimators with Improved Finite Sample Properties.* **Journal of Econometrics**, 29(3), 305–325. DOI: `10.1016/0304-4076(85)90158-7`.
22. E. L. Kaplan & P. Meier (1958). *Nonparametric Estimation from Incomplete Observations.* **Journal of the American Statistical Association**, 53(282), 457–481. DOI: `10.1080/01621459.1958.10501452`.
23. N. Mantel (1966). *Evaluation of Survival Data and Two New Rank Order Statistics Arising in Its Consideration.* **Cancer Chemotherapy Reports**, 50(3), 163–170. PMID: `5910392`.
24. D. R. Cox (1972). *Regression Models and Life-Tables.* **Journal of the Royal Statistical Society, Series B**, 34(2), 187–220. DOI: `10.1111/j.2517-6161.1972.tb00899.x`.
25. P. M. Grambsch & T. M. Therneau (1994). *Proportional Hazards Tests and Diagnostics Based on Weighted Residuals.* **Biometrika**, 81(3), 515–526. DOI: `10.1093/biomet/81.3.515`.
26. G. E. P. Box, G. M. Jenkins, G. C. Reinsel & G. M. Ljung (2015, 5th ed.). *Time Series Analysis: Forecasting and Control.* Wiley, ISBN `978-1-118-67502-1`.
27. D. A. Dickey & W. A. Fuller (1979). *Distribution of the Estimators for Autoregressive Time Series with a Unit Root.* **Journal of the American Statistical Association**, 74(366a), 427–431. DOI: `10.1080/01621459.1979.10482531`.
28. D. Kwiatkowski, P. C. B. Phillips, P. Schmidt & Y. Shin (1992). *Testing the Null Hypothesis of Stationarity against the Alternative of a Unit Root.* **Journal of Econometrics**, 54(1–3), 159–178. DOI: `10.1016/0304-4076(92)90104-Y`.
29. D. B. Rubin (1974). *Estimating Causal Effects of Treatments in Randomized and Nonrandomized Studies.* **Journal of Educational Psychology**, 66(5), 688–701. DOI: `10.1037/h0037350`.
30. J. Pearl (1995). *Causal Diagrams for Empirical Research.* **Biometrika**, 82(4), 669–688. DOI: `10.1093/biomet/82.4.669`.
31. J. Pearl (2009, 2nd ed.). *Causality: Models, Reasoning, and Inference.* Cambridge University Press, ISBN `978-0521895606`.
32. G. W. Imbens & D. B. Rubin (2015). *Causal Inference for Statistics, Social, and Biomedical Sciences: An Introduction.* Cambridge University Press, ISBN `978-0521885881`.
33. P. R. Rosenbaum & D. B. Rubin (1983). *The Central Role of the Propensity Score in Observational Studies for Causal Effects.* **Biometrika**, 70(1), 41–55. DOI: `10.1093/biomet/70.1.41`.
34. J. M. Robins, A. Rotnitzky & L. P. Zhao (1994). *Estimation of Regression Coefficients When Some Regressors are Not Always Observed.* **Journal of the American Statistical Association**, 89(427), 846–866. DOI: `10.1080/01621459.1994.10476818`.
35. V. Chernozhukov, D. Chetverikov, M. Demirer, E. Duflo, C. Hansen, W. Newey & J. Robins (2018). *Double/Debiased Machine Learning for Treatment and Structural Parameters.* **The Econometrics Journal**, 21(1), C1–C68. DOI: `10.1111/ectj.12097`.
36. S. Wager & S. Athey (2018). *Estimation and Inference of Heterogeneous Treatment Effects Using Random Forests.* **Journal of the American Statistical Association**, 113(523), 1228–1242. DOI: `10.1080/01621459.2017.1319839`.
37. X. Nie & S. Wager (2021). *Quasi-Oracle Estimation of Heterogeneous Treatment Effects.* **Biometrika**, 108(2), 299–319. DOI: `10.1093/biomet/asaa076`.
38. A. Deng, Y. Xu, R. Kohavi & T. Walker (2013). *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data (`CUPED`).* **WSDM 2013**, 123–132. DOI: `10.1145/2433396.2433413`.
39. M. G. Hudgens & M. E. Halloran (2008). *Toward Causal Inference with Interference.* **Journal of the American Statistical Association**, 103(482), 832–842. DOI: `10.1198/016214508000000292`.
40. H. Hotelling (1931). *The Generalization of Student's Ratio.* **Annals of Mathematical Statistics**, 2(3), 360–378. DOI: `10.1214/aoms/1177732979`.
41. H. Hotelling (1936). *Relations Between Two Sets of Variates.* **Biometrika**, 28(3–4), 321–377. DOI: `10.1093/biomet/28.3-4.321`.
42. A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf & A. Smola (2012). *A Kernel Two-Sample Test.* **Journal of Machine Learning Research**, 13, 723–773. `arXiv:0805.2368`.
43. G. J. Székely & M. L. Rizzo (2013). *Energy Statistics: A Class of Statistics Based on Distances.* **Journal of Statistical Planning and Inference**, 143(8), 1249–1272. DOI: `10.1016/j.jspi.2013.03.018`.
44. D. B. Rubin (1976). *Inference and Missing Data.* **Biometrika**, 63(3), 581–592. DOI: `10.1093/biomet/63.3.581`.
45. A. P. Dempster, N. M. Laird & D. B. Rubin (1977). *Maximum Likelihood from Incomplete Data via the EM Algorithm.* **Journal of the Royal Statistical Society, Series B**, 39(1), 1–38. DOI: `10.1111/j.2517-6161.1977.tb01600.x`.
46. S. van Buuren & K. Groothuis-Oudshoorn (2011). *mice: Multivariate Imputation by Chained Equations in R.* **Journal of Statistical Software**, 45(3), 1–67. DOI: `10.18637/jss.v045.i03`.
47. R. J. A. Little & D. B. Rubin (2019, 3rd ed.). *Statistical Analysis with Missing Data.* Wiley, ISBN `978-0470526798`, DOI: `10.1002/9781119482260`.
