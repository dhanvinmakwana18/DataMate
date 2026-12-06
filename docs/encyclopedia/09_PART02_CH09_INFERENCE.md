# PART II — STATISTICAL INTELLIGENCE
# CHAPTER 9: FREQUENTIST & BAYESIAN INFERENTIAL STATISTICS

---

## Chapter Overview & Domain Roadmap

Statistical inference turns finite, noisy observations $\mathcal{D} = \{x_1, \dots, x_n\}$ into **principled parameter estimates, calibrated uncertainty intervals, falsifiable hypothesis decisions, and updated probabilistic beliefs** across classical machine learning, A/B experimentation, drift monitoring, and autonomous LLM evaluation (`Chapters 10–36`). Whereas **Probability Theory (`Chapter 3`)** and **Distributions (`Chapter 8`)** reason *forward* from known parameters $\theta$ to data $X \sim P_\theta$, **Inferential Statistics** solves the *inverse problem*: given realized data $\mathbf{x}$, what can we rigorously infer about the unknown data-generating distribution $P_\theta$, how tightly can any estimator concentrate around $\theta$, and how do we control false discoveries when testing many hypotheses or inspecting streaming results?

Direct inspection of the **DataMate / Syntera** repository (`backend/`) reveals concrete inference implementations alongside high-impact statistical gaps. DataMate already deploys two-sample Welch $t$-tests and Pearson correlation screening in [statistical_analyst_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/statistical_analyst_agent.py#L73-L132) and [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L68-L120), Kolmogorov–Smirnov two-sample drift testing in [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L17-L47), and Gaussian Naive Bayes / cross-validation in [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L78-L359). At the same time, [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L27-L34) leaves `confidence_intervals` and `a_b_test` as stubs; [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L28-L63) runs unadjusted multi-column `ks_2samp` tests (`FWER` explosion) and applies an uncalibrated `mean_conf < 0.6` drift threshold; [evolution/selector.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evolution/selector.py#L12-L84) promotes evolved AI candidates on raw point-estimate comparisons (`best_score > parent_score`) without statistical significance or sequential stopping protection; and [intelligence/evaluation.py](file:///C:/Users/TONY/Downloads/DataMate/backend/intelligence/evaluation.py#L78-L116) emits point rates without Wilson intervals or anytime-valid confidence sequences. Mastering both **Frequentist** and **Bayesian** inference equips DataMate to close every one of these gaps rigorously (`AGENTS.md` Sections 12–20).

| Section | Core Inferential Pillar | Key Equations & Theorems | Primary DataMate Touchpoints |
|---|---|---|---|
| **9.1** | Sampling Distributions, Sufficiency & Rao–Blackwell | CLT, Delta Method, Fisher–Neyman Factorization, $\operatorname{Var}(\mathbb{E}[\tilde{\theta}\mid T]) \le \operatorname{Var}(\tilde{\theta})$ | Estimator variance reduction & finite-sample [forecaster_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/forecaster_agent.py#L71-L102) diagnostics |
| **9.2** | Score Function, Fisher Information & `CRLB` | $s(\theta)=\nabla\ell$, $\mathcal{I}(\theta)=\operatorname{Var}(s)$, $\operatorname{Var}(\hat{\theta}) \ge \mathcal{I}^{-1}$, Sandwich $\mathbf{A}^{-1}\mathbf{B}\mathbf{A}^{-1}$ | MLE uncertainty quantification & misspecified regression SEs ([model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L240-L359)) |
| **9.3** | Maximum Likelihood (`MLE`), `MoM` & Profile Likelihood | $\hat{\theta}_{\mathrm{MLE}}$ invariance, regularity failures, deviance CI $2[\ell(\hat{\theta})-\ell(\theta)] \le \chi^2_{1,1-\alpha}$ | Parametric density fitting & non-Wald boundary CIs |
| **9.4** | Neyman–Pearson Lemma, `UMP` & Wilks' `LRT` | Fundamental NP Lemma, Monotone Likelihood Ratio, $-2\ln\Lambda \xrightarrow{d} \chi^2_r$ | Model comparison & Holy Trinity (`LRT` / Wald / Score) |
| **9.5** | $p$-Values, Confidence Intervals, Power & Peeking | $P_0(p \le u)=u$, Wilson vs. Wald CI, MDE $n \propto (z_\alpha+z_\beta)^2/\Delta^2$, peeking inflation | `stats.py` CI/A/B stubs ([stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L27-L34)); [evaluation.py](file:///C:/Users/TONY/Downloads/DataMate/backend/intelligence/evaluation.py#L78-L116) |
| **9.6** | Multiple Hypothesis Testing (`FWER` & `FDR`) | Bonferroni, Holm–Bonferroni, Benjamini–Hochberg, `BY`, Storey $q$-value | Multi-column `ks_2samp` fix in [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L17-L47) & [statistical_analyst_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/statistical_analyst_agent.py#L73-L132) |
| **9.7** | Student's $t$, Welch's $t$, $\chi^2$ & Fisher's Exact | Welch–Satterthwaite $\nu$, Pearson $\chi^2$, Hypergeometric exact test | Group comparisons in [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L68-L120) |
| **9.8** | Bayesian Paradigm, Conjugacy, Jeffreys & `BvM` | $p(\theta\mid\mathcal{D}) \propto p(\mathcal{D}\mid\theta)\pi(\theta)$, $\pi_J \propto \sqrt{\det\mathcal{I}}$, Bernstein–von Mises | Calibration & prior-regularized inference ([reranker.py](file:///C:/Users/TONY/Downloads/DataMate/backend/retrieval/reranker.py#L28-L45)) |
| **9.9** | Credible Intervals, Bayes Factors & `AIC`/`BIC`/`WAIC`/`LOO` | `HPD` vs. `ET`, Savage–Dickey $\mathrm{BF}_{01}$, `AIC`, `BIC`, `WAIC`, `PSIS-LOO-CV` | Principled model & prompt selection ([model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L332-L359)) |
| **9.10** | Hierarchical Bayes, Empirical Bayes & James–Stein | Exchangeability, Type-II MLE pooling, $\hat{\boldsymbol{\theta}}_{\mathrm{JS}+}$ risk dominance ($d \ge 3$) | Multi-task LLM benchmark shrinkage across sparse cohorts |
| **9.11** | Variational Inference (`CAVI`) & `MCMC` (`MH`, `Gibbs`, `HMC`, $\hat{R}$) | `ELBO` mode-seeking collapse, Detailed Balance, Symplectic Leapfrog, Split-$\hat{R}$ & `ESS` | Bayesian hyperparameter/posterior diagnostics ([optimizer_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/optimizer_agent.py#L38-L134)) |
| **9.12** | Sequential Testing, `SPRT`, $e$-Values & Confidence Sequences | Wald `SPRT`, Ville's Inequality $\mathbb{P}(\exists t: M_t \ge 1/\alpha) \le \alpha$, mixture `CS` | Anytime-valid candidate gating in [selector.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evolution/selector.py#L12-L84) |

---

## 9.1 Sampling Distributions, Sufficiency, Completeness & Rao–Blackwell Theorem

### 1. Topic Title & Taxonomy
- **Topic Title:** Sampling Distributions, Finite-Sample & Asymptotic Estimator Properties, Minimal Sufficiency, Completeness & the Rao–Blackwell Theorem
- **Hierarchical Taxonomy:** Statistical Intelligence -> Inferential Statistics -> Point Estimation & Reduction Theory
- **Core Relationship:** Treats any statistic $\hat{\theta}_n = T(X_1, \dots, X_n)$ as a random variable with its own sampling distribution, decomposes accuracy via Bias–Variance MSE, and proves that conditioning any unbiased estimator on a sufficient statistic never increases variance—uniquely producing the Uniformly Minimum Variance Unbiased Estimator (`UMVUE`) when the sufficient statistic is complete.

---

### 2. Formal Definition
Let $X_1, \dots, X_n \stackrel{\text{i.i.d.}}{\sim} P_\theta$ for parameter $\theta \in \Theta \subseteq \mathbb{R}^p$, and let $\hat{\theta}_n = \hat{\theta}(X_1, \dots, X_n)$ estimate a target functional $\tau(\theta) \in \mathbb{R}$ (or vector $\boldsymbol{\tau}(\theta) \in \mathbb{R}^k$):
1. **Sampling Distribution, Bias & Mean Squared Error (`MSE`):**
   $$\operatorname{Bias}_\theta(\hat{\theta}_n) = \mathbb{E}_\theta[\hat{\theta}_n] - \tau(\theta), \qquad \mathrm{MSE}_\theta(\hat{\theta}_n) = \mathbb{E}_\theta\!\left[(\hat{\theta}_n - \tau(\theta))^2\right] = \operatorname{Var}_\theta(\hat{\theta}_n) + \left[\operatorname{Bias}_\theta(\hat{\theta}_n)\right]^2$$
   For vector estimators $\hat{\boldsymbol{\theta}}_n \in \mathbb{R}^k$, total risk under squared Euclidean loss is $\mathbb{E}_\theta\|\hat{\boldsymbol{\theta}}_n - \boldsymbol{\tau}(\theta)\|_2^2 = \operatorname{tr}(\operatorname{Cov}_\theta(\hat{\boldsymbol{\theta}}_n)) + \|\operatorname{Bias}_\theta(\hat{\boldsymbol{\theta}}_n)\|_2^2$.
2. **Consistency (Weak & Strong):** $\hat{\theta}_n$ is **weakly consistent** ($\hat{\theta}_n \xrightarrow{p} \tau(\theta)$) if $\forall \varepsilon > 0,\ \lim_{n\to\infty} \mathbb{P}_\theta(|\hat{\theta}_n - \tau(\theta)| > \varepsilon) = 0$; it is **strongly consistent** if $\hat{\theta}_n \xrightarrow{\text{a.s.}} \tau(\theta)$.
3. **Sufficient Statistic (`Fisher, 1922`):** A statistic $T(\mathbf{X})$ is **sufficient** for $\theta$ if the conditional distribution of $\mathbf{X}$ given $T(\mathbf{X}) = t$ does not depend on $\theta$ (`all parameter information in X passes through T`).
4. **Minimal Sufficiency & Completeness:**
   - $T(\mathbf{X})$ is **minimal sufficient** if for every other sufficient statistic $U(\mathbf{X})$, $T(\mathbf{X})$ is a measurable function of $U(\mathbf{X})$ a.s. (`maximally compressed sufficient data reduction`).
   - A family $\{P_\theta^T : \theta \in \Theta\}$ (or statistic $T$) is **complete** if for every measurable function $g$, $\mathbb{E}_\theta[g(T)] = 0\ \forall \theta \in \Theta \implies \mathbb{P}_\theta(g(T) = 0) = 1\ \forall \theta \in \Theta$ (`no nontrivial unbiased estimators of zero exist as functions of T`).
5. **Univariate & Multivariate Delta Method:** If $\sqrt{n}(\mathbf{T}_n - \boldsymbol{\mu}) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \mathbf{\Sigma})$ and $g: \mathbb{R}^k \to \mathbb{R}^m$ is differentiable at $\boldsymbol{\mu}$ with Jacobian $\mathbf{J}_g(\boldsymbol{\mu}) \in \mathbb{R}^{m \times k}$:
   $$\sqrt{n}\!\left(g(\mathbf{T}_n) - g(\boldsymbol{\mu})\right) \xrightarrow{d} \mathcal{N}\!\left(\mathbf{0},\ \mathbf{J}_g(\boldsymbol{\mu})\,\mathbf{\Sigma}\,\mathbf{J}_g(\boldsymbol{\mu})^\top\right)$$

---

### 3. Historical Background & Motivation
Modern inferential statistics began when **R. A. Fisher** (`1922`, `DOI: 10.1098/rsta.1922.0009`) separated the *population parameter* from the *sample statistic*, formalized **sufficiency**, **consistency**, and **efficiency**, and introduced the sampling-distribution geometry of likelihood. In the 1940s, **C. R. Rao** (`1945`) and **David Blackwell** (`1947`, `DOI: 10.1214/aoms/1177730497`) independently proved that conditioning any crude unbiased estimator on a sufficient statistic strictly purges superfluous sampling noise. Shortly thereafter, **E. L. Lehmann and Henry Scheffé** coupled Rao–Blackwellization with **completeness** (`Lehmann & Casella, 1998`), guaranteeing that any unbiased function of a complete sufficient statistic is the **unique** `UMVUE` across all sample sizes—complemented asymptotically by the **Delta Method** (`Casella & Berger, 2002`).

---

### 4. Mathematical Foundations
1. **Fisher–Neyman Factorization Theorem:** A statistic $T(\mathbf{X})$ is sufficient for $\theta$ under a dominated family of densities/PMFs $\{f(\mathbf{x}; \theta) : \theta \in \Theta\}$ **if and only if** there exist non-negative measurable functions $g(t; \theta)$ and $h(\mathbf{x})$ such that:
   $$f(\mathbf{x}; \theta) = g\!\left(T(\mathbf{x}); \theta\right)\, h(\mathbf{x}) \qquad \forall \mathbf{x},\ \forall \theta \in \Theta$$
2. **Exponential-Family Completeness Condition (`Chapter 8`):** For a full-rank $k$-parameter exponential family $f(\mathbf{x}; \boldsymbol{\eta}) = h(\mathbf{x})\exp(\boldsymbol{\eta}^\top \mathbf{T}(\mathbf{x}) - A(\boldsymbol{\eta}))$, if the natural parameter space $\Omega$ contains a non-empty $k$-dimensional open rectangle, then $\mathbf{T}(\mathbf{X}) = \sum_{i=1}^n \mathbf{t}(X_i)$ is **minimal sufficient AND complete**! (`Curved exponential families—e.g.,` $\mathcal{N}(\theta, \theta^2)$`—lose completeness because parameter constraints tie mean and variance together!`)
3. **Lehmann–Scheffé Minimal Sufficiency Criterion:** If $\frac{f(\mathbf{x}; \theta)}{f(\mathbf{y}; \theta)}$ is independent of $\theta$ **if and only if** $T(\mathbf{x}) = T(\mathbf{y})$, then $T(\mathbf{X})$ is minimal sufficient.
4. **Slutsky's Theorem & Continuous Mapping (`Chapter 3`):** If $A_n \xrightarrow{d} A$ and $B_n \xrightarrow{p} c$ (`constant`), then $A_n + B_n \xrightarrow{d} A + c$, $A_n B_n \xrightarrow{d} c A$, and $A_n / B_n \xrightarrow{d} A/c$ ($c \neq 0$), validating plug-in standard errors $\hat{\sigma}_n$ inside asymptotic confidence pivots.

---

### 5. Detailed Theory & Structural Properties
1. **Rao–Blackwell Theorem (`1945, 1947`):** Let $\tilde{\theta} = \tilde{\theta}(\mathbf{X})$ be *any* estimator of $\tau(\theta)$ with $\mathbb{E}_\theta[\tilde{\theta}^2] < \infty$, and let $T = T(\mathbf{X})$ be a **sufficient statistic** for $\theta$. Define the conditional expectation:
   $$\hat{\theta}_{\mathrm{RB}}(T) := \mathbb{E}\!\left[\tilde{\theta} \mid T\right]$$
   Then:
   - $\hat{\theta}_{\mathrm{RB}}$ is a valid estimator (does **not** depend on $\theta$ because $T$ is sufficient!).
   - $\operatorname{Bias}_\theta(\hat{\theta}_{\mathrm{RB}}) = \operatorname{Bias}_\theta(\tilde{\theta})$ (`preserves unbiasedness identically`).
   - **Strict Variance / MSE Improvement:** $\mathrm{MSE}_\theta(\hat{\theta}_{\mathrm{RB}}) \le \mathrm{MSE}_\theta(\tilde{\theta})$ for all $\theta \in \Theta$, with **strict inequality** unless $\tilde{\theta}$ is already a measurable function of $T$ a.s.!
2. **Lehmann–Scheffé Uniqueness Theorem:** If $T$ is a **complete sufficient** statistic and $\hat{\theta}(T)$ is an unbiased estimator of $\tau(\theta)$ (`either constructed directly or via Rao–Blackwellization of a simple unbiased seed`), then $\hat{\theta}(T)$ is the **unique** `UMVUE` (up to null sets)—no other unbiased estimator can ever achieve strictly smaller variance for any $\theta$.
3. **Consistency vs. Unbiasedness Distinction:** Neither implies the other!
   - An estimator can be **unbiased yet inconsistent**: $\tilde{\theta}_n = X_1$ (`uses only the first observation`) has $\mathbb{E}[X_1] = \mu$, yet $\operatorname{Var}(X_1) = \sigma^2 \not\to 0$.
   - An estimator can be **biased yet consistent (and lower MSE!)**: $S_{\text{MLE}}^2 = \frac{1}{n}\sum (X_i - \bar{X})^2$ has bias $-\sigma^2/n \to 0$, and for $\mathcal{N}(\mu, \sigma^2)$, $\mathrm{MSE}(S_{\text{MLE}}^2) = \frac{2n - 1}{n^2}\sigma^4 < \frac{2}{n-1}\sigma^4 = \mathrm{MSE}(S_{\text{unbiased}}^2)$!

---

### 6. Step-by-Step Derivation
**Proof of the Rao–Blackwell Theorem & Lehmann–Scheffé Uniqueness (`Casella & Berger, 2002`):**
1. **Measurability (No $\theta$-Dependence):** Because $T$ is sufficient, the conditional law of $\mathbf{X} \mid T = t$ is free of $\theta$, so $\hat{\theta}_{\mathrm{RB}}(t) = \mathbb{E}[\tilde{\theta}(\mathbf{X}) \mid T = t]$ does not depend on $\theta$ and is a legitimate statistic.
2. **Bias Preservation (Law of Iterated Expectations):**
   $$\mathbb{E}_\theta\!\left[\hat{\theta}_{\mathrm{RB}}(T)\right] = \mathbb{E}_\theta\!\left[\mathbb{E}[\tilde{\theta} \mid T]\right] = \mathbb{E}_\theta[\tilde{\theta}] \implies \operatorname{Bias}_\theta(\hat{\theta}_{\mathrm{RB}}) = \operatorname{Bias}_\theta(\tilde{\theta})$$
3. **Variance Reduction (Law of Total Variance / Conditional Jensen):** Expand $\operatorname{Var}_\theta(\tilde{\theta})$ via Eve's Law:
   $$\operatorname{Var}_\theta(\tilde{\theta}) = \operatorname{Var}_\theta\!\left(\mathbb{E}[\tilde{\theta} \mid T]\right) + \mathbb{E}_\theta\!\left[\operatorname{Var}(\tilde{\theta} \mid T)\right] = \operatorname{Var}_\theta(\hat{\theta}_{\mathrm{RB}}) + \mathbb{E}_\theta\!\left[(\tilde{\theta} - \hat{\theta}_{\mathrm{RB}})^2\right]$$
   Since $(\tilde{\theta} - \hat{\theta}_{\mathrm{RB}})^2 \ge 0$, it follows immediately that $\operatorname{Var}_\theta(\hat{\theta}_{\mathrm{RB}}) \le \operatorname{Var}_\theta(\tilde{\theta})$ and $\mathrm{MSE}_\theta(\hat{\theta}_{\mathrm{RB}}) \le \mathrm{MSE}_\theta(\tilde{\theta})$, with equality iff $\tilde{\theta} = \hat{\theta}_{\mathrm{RB}}(T)$ a.s.!
4. **Lehmann–Scheffé Uniqueness:** Suppose $T$ is complete and $U(\mathbf{X})$ is *any* unbiased estimator of $\tau(\theta)$. Let $\hat{\theta}_1(T) = \mathbb{E}[U \mid T]$ and suppose $\hat{\theta}_2(T)$ is another unbiased function of $T$. Then $\mathbb{E}_\theta[\hat{\theta}_1(T) - \hat{\theta}_2(T)] = \tau(\theta) - \tau(\theta) = 0$ for all $\theta$. By **completeness**, $\hat{\theta}_1(T) = \hat{\theta}_2(T)$ a.s. (`P_\theta`-a.e.), and by Step 3, $\operatorname{Var}_\theta(\hat{\theta}_1) \le \operatorname{Var}_\theta(U)$, proving $\hat{\theta}_1(T)$ uniquely minimizes variance among *all* unbiased estimators!

---

### 7. Intuitive Geometric & Conceptual Explanation
In the Hilbert space $L^2(P_\theta)$ of finite-variance random variables, variance is squared distance from the constant $\tau(\theta)$. Conditional expectation $\mathbb{E}[\tilde{\theta} \mid T]$ is the **orthogonal $L^2$ projection** of the noisy estimator $\tilde{\theta}$ onto the closed subspace $\mathcal{H}_T$ of functions depending only on the sufficient statistic $T$. By the Pythagorean theorem, projecting onto $\mathcal{H}_T$ strips away the orthogonal residual $(\tilde{\theta} - \mathbb{E}[\tilde{\theta} \mid T])$ (`pure noise uninformative about \theta`) without altering the mean, shrinking variance strictly! Completeness guarantees that $\mathcal{H}_T$ contains no non-zero vectors orthogonal to the constant function on all $P_\theta$, locking the projection onto a single unique `UMVUE`.

---

### 8. Worked Numerical Example
Verified on Python `3.14.0` (`seed=901`):
1. **Delta Method for Bernoulli Log-Odds (`p = 0.30, n = 50`):**
   - Exact sample mean variance: $\operatorname{Var}(\hat{p}) = \frac{0.30 \times 0.70}{50} = \mathbf{0.004200}$ (Monte Carlo over $20,000$ draws: **$0.004178$**).
   - For log-odds $g(p) = \ln\!\frac{p}{1 - p}$, derivative $g'(p) = \frac{1}{p(1-p)} = \frac{1}{0.21} = 4.7619$, so first-order Delta asymptotic variance is:
     $$\operatorname{Var}_{\Delta}\!\left(g(\hat{p})\right) = \frac{[g'(p)]^2 p(1-p)}{n} = \frac{1}{n p (1-p)} = \frac{1}{50 \times 0.21} = \mathbf{0.095238}$$
     Empirical variance across $20,000$ binomial replicates at finite $n = 50$ is **$0.1021$** (`the +0.0069 excess arises from O(1/n^2) curvature of logit near p = 0.30`).
2. **Rao–Blackwellization for Poisson Zero-Probability $\tau(\lambda) = e^{-\lambda}$ ($n = 5, \lambda = 1.2$, true $\tau = e^{-1.2} = 0.30119$):**
   - Complete sufficient statistic is $T = \sum_{i=1}^5 X_i \sim \mathrm{Poisson}(5\lambda)$. Start from crude single-observation unbiased seed $\tilde{\tau} = \mathbf{1}_{\{X_1 = 0\}}$, which has $\operatorname{Var}(\tilde{\tau}) = e^{-1.2}(1 - e^{-1.2}) = \mathbf{0.21047}$.
   - Since $X_1 \mid T = t \sim \mathrm{Binomial}(t, 1/n)$, the Rao–Blackwell `UMVUE` is $\hat{\tau}_{\mathrm{RB}}(T) = \mathbb{P}(X_1 = 0 \mid T) = \left(1 - \frac{1}{n}\right)^T = 0.8^T$.
   - On concrete sample $\mathbf{x} = [1, 0, 2, 1, 0]$ ($T = 4$): crude $\tilde{\tau} = 0.0000$ (`wastes 4 of 5 observations!`), whereas $\hat{\tau}_{\mathrm{RB}} = 0.8^4 = \mathbf{0.4096}$.
   - Exact `UMVUE` variance is $\operatorname{Var}(\hat{\tau}_{\mathrm{RB}}) = \exp\!\left(n\lambda[(1-1/n)^2 - 1]\right) - e^{-2\lambda} = e^{6(0.64 - 1)} - e^{-2.4} = \mathbf{0.02460}$ (Monte Carlo: **$0.0250$**) — an **`8.56x` variance reduction** over $\tilde{\tau}$!

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np

rng = np.random.default_rng(901)

# 1. Sampling distribution & Delta Method for Bernoulli log-odds
p_true, n = 0.30, 50
var_mean_exact = p_true * (1.0 - p_true) / n
var_logit_delta = 1.0 / (n * p_true * (1.0 - p_true))
p_hats = rng.binomial(n, p_true, size=20000) / n
logit_hats = np.log(p_hats / (1.0 - p_hats))
var_mean_mc = float(np.var(p_hats, ddof=1))
var_logit_mc = float(np.var(logit_hats, ddof=1))

# 2. Rao-Blackwell UMVUE for Poisson zero-probability tau = exp(-lambda)
lam, n_pois = 1.2, 5
tau_exact = math.exp(-lam)
sample = np.array([1, 0, 2, 1, 0])
tau_rb_sample = (1.0 - 1.0 / n_pois) ** int(np.sum(sample))

pois_trials = rng.poisson(lam, size=(20000, n_pois))
crude_est = (pois_trials[:, 0] == 0).astype(float)
rb_est = (1.0 - 1.0 / n_pois) ** np.sum(pois_trials, axis=1)
var_crude_exact = tau_exact * (1.0 - tau_exact)
p_n = 1.0 - 1.0 / n_pois
var_rb_exact = math.exp(n_pois * lam * (p_n ** 2 - 1.0)) - math.exp(-2.0 * lam)

print(
    f"Var(p_hat)={var_mean_exact:.6f} (MC={var_mean_mc:.6f}) | "
    f"Delta Var(logit)={var_logit_delta:.4f} (MC={var_logit_mc:.4f}) | "
    f"RB={tau_rb_sample:.4f} | Var: {var_crude_exact:.4f} -> {var_rb_exact:.4f}"
)
assert abs(var_mean_mc - var_mean_exact) < 3e-4
assert abs(var_logit_mc - var_logit_delta) < 1.5e-2
assert math.isclose(tau_rb_sample, 0.4096, abs_tol=1e-12)
assert abs(float(np.var(rb_est, ddof=1)) - var_rb_exact) < 0.002
```

---

### 10. Important Libraries & Ecosystem Notes
- `numpy.var(..., ddof=0)` vs. `ddof=1` vs. `pandas.Series.std()` (`ddof=1` default!): NumPy defaults to `ddof=0` (`MLE` biased variance), whereas Pandas and `scipy.stats.tstd`/`tvar` default to `ddof=1` (`Bessel-corrected` unbiased variance); mixing them silently corrupts $t$-statistics and standard errors (`as seen when residual_std uses ddof=0`).
- `scipy.stats.sem(a, ddof=1)` computes $\hat{s} / \sqrt{n}$ cleanly, handling `nan_policy='omit'` without masking errors.

---

### 11. Computational Complexity
- Sufficient-statistic accumulation for $k$-parameter exponential families (`means, variances, counts, cross-products`): single streaming pass $\mathcal{O}(n k)$ time and $\mathcal{O}(k)$ memory—never needing to retain all $n$ raw samples once $T(\mathbf{X})$ is computed.
- Multivariate Delta Method variance $\mathbf{J}_g(\hat{\boldsymbol{\theta}})\hat{\mathbf{\Sigma}}\mathbf{J}_g(\hat{\boldsymbol{\theta}})^\top$: $\mathcal{O}(m k^2 + m^2 k)$ once $\mathbf{J}_g$ and $\hat{\mathbf{\Sigma}}$ are available.

---

### 12. Strengths & Weaknesses
- **Strengths:** Sufficiency compresses arbitrarily large datasets with zero loss of Fisher/statistical information; Rao–Blackwell + Lehmann–Scheffé yields exact finite-sample variance optimality without asymptotics.
- **Weaknesses:** Exact complete sufficient statistics exist essentially only for regular full-rank exponential families (`Pitman–Koopman–Darmois Theorem`); outside exponential families (`Cauchy, Student-t, Mixture Models`), minimal sufficient statistics equal the entire sorted order statistics $(X_{(1)}, \dots, X_{(n)})$, yielding zero compression; `UMVUE`s can occasionally lie outside admissible parameter bounds or have strictly higher `MSE` than biased shrinkage estimators (`Section 9.10`).

---

### 13. Practical ML / AI Applications
- **Rao–Blackwellized Particle Filters & Gradient Estimators (`REBAR` / `LAX`):** Conditioning noisy Monte Carlo policy-gradient or REINFORCE estimates on analytically tractable discrete/Gaussian subspaces slashes variance without introducing bias (`van der Vaart, 1998`; RL policy variance reduction, `Chapter 27`).
- **Delta Method for Online Ratio Metrics (`CTR`, `RPM`, `RAG Precision@K`):** When user sessions cluster multiple pageviews or queries, cluster-level totals $(N_i, C_i)$ allow exact Delta-method standard errors for the ratio $\hat{R} = \sum C_i / \sum N_i$ where naive Bernoulli $\hat{p}(1-\hat{p})/N$ severely underestimates variance!

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Applying Naive Binomial Standard Error to Clustered / Session-Correlated Rates:** Computing $\sqrt{\hat{p}(1-\hat{p})/N_{\text{events}}}$ across $N_{\text{events}}$ repeated queries from $M \ll N_{\text{events}}$ users ignores intra-user correlation; aggregate to user-level sufficient totals and use the Delta Method (`or cluster bootstrap, Chapter 10`)!
2. **Delta Method Breakdown at Zero Derivative ($g'(\mu) = 0$) or Boundary:** When $g(x) = x^2$ at $\mu = 0$, $g'(0) = 0$ collapses the first-order Delta variance to $0$ while $\sqrt{n}(\bar{X}_n^2)$ actually has non-zero scaled $\chi^2_1$ asymptotics of order $\mathcal{O}_p(1/n)$ (`second-order Delta Method required`).
3. **Confusing `np.std(..., ddof=0)` with `pd.Series.std()` (`ddof=1`):** Directly biases small-sample variance estimates and interval widths downward by $\sqrt{(n-1)/n}$.

---

### 15. Cross-Domain Connections
- **Exponential Families (`Chapter 8`):** Canonical sufficient statistics $\mathbf{T}(\mathbf{x})$ provide minimal sufficiency and completeness automatically whenever the natural parameter space has non-empty interior.
- **Decision Theory & Admissibility (`Section 9.10`):** Restricting to unbiasedness protects against worst-case bias, yet in $d \ge 3$ dimensions or skewed parameters, dropping unbiasedness lets James–Stein and Bayesian shrinkage strictly dominate `UMVUE` in `MSE`.

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Sufficient-Statistic Sketches for Federated/Streaming Telemetry** and **Control-Variate Rao–Blackwellization for LLM-as-a-Judge Estimators** (`reducing Monte Carlo evaluation variance across multi-rubric prompts`).
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [forecaster_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/forecaster_agent.py#L75-L101) computes `residual_std = float(np.std(residuals))` (`ddof=0` instead of `ddof=p` for a 2-parameter OLS trend line) and constructs intervals with normal `1.96`, while [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L74-L87) uses `s.std()` (`ddof=1`) with asymptotic `1.96 * se` regardless of arm size $n$, and [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L27-L34) leaves `confidence_intervals` as a stub.
  - **`Proposed / Research Extension`:** Upgrade DataMate's metric uncertainty layer in [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L27-L39) and [evaluation.py](file:///C:/Users/TONY/Downloads/DataMate/backend/intelligence/evaluation.py#L78-L116) to compute Delta-method variance for ratio/composite metrics (`F1`, clustered pass-rates over multiple queries per document) and degree-of-freedom-corrected residual variance (`ddof=2`) in [forecaster_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/forecaster_agent.py#L75-L78).

---

## 9.2 Score Function, Fisher Information, Cramér–Rao Lower Bound & Asymptotic Normality of MLE

### 1. Topic Title & Taxonomy
- **Topic Title:** Score Function, Fisher Information Matrix, Bartlett Identities, Cramér–Rao Lower Bound (`CRLB`), Asymptotic Normality of `MLE` & Huber–White Sandwich Covariance
- **Hierarchical Taxonomy:** Statistical Intelligence -> Inferential Statistics -> Parametric Efficiency & Asymptotic Theory
- **Core Relationship:** Measures local log-likelihood sensitivity via the score $\mathbf{s}(\boldsymbol{\theta}) = \nabla_{\boldsymbol{\theta}}\ell$, establishes the exact information limit $\operatorname{Cov}(\hat{\boldsymbol{\theta}}) \succeq \mathcal{I}_n(\boldsymbol{\theta})^{-1}$ (`CRLB`), proves `MLE` attains this bound asymptotically under correct specification, and replaces $\mathcal{I}^{-1}$ with the sandwich $\mathbf{A}^{-1}\mathbf{B}\mathbf{A}^{-1}$ under model misspecification.

---

### 2. Formal Definition
Let $\mathbf{X} = (X_1, \dots, X_n) \stackrel{\text{i.i.d.}}{\sim} f(\cdot; \boldsymbol{\theta})$ for $\boldsymbol{\theta} \in \Theta \subseteq \mathbb{R}^p$ (`open set`), with joint log-likelihood $\ell_n(\boldsymbol{\theta}; \mathbf{X}) = \sum_{i=1}^n \ln f(X_i; \boldsymbol{\theta})$:
1. **Score Vector:**
   $$\mathbf{s}_n(\boldsymbol{\theta}) := \nabla_{\boldsymbol{\theta}} \ell_n(\boldsymbol{\theta}; \mathbf{X}) = \sum_{i=1}^n \nabla_{\boldsymbol{\theta}} \ln f(X_i; \boldsymbol{\theta}) \in \mathbb{R}^p$$
2. **Expected Fisher Information Matrix (`per-observation` $\mathcal{I}_1(\boldsymbol{\theta})$ & `total` $\mathcal{I}_n(\boldsymbol{\theta}) = n\,\mathcal{I}_1(\boldsymbol{\theta})$):**
   $$\mathcal{I}_n(\boldsymbol{\theta}) := \mathbb{E}_{\boldsymbol{\theta}}\!\left[\mathbf{s}_n(\boldsymbol{\theta})\,\mathbf{s}_n(\boldsymbol{\theta})^\top\right] = -\mathbb{E}_{\boldsymbol{\theta}}\!\left[\nabla_{\boldsymbol{\theta}}^2 \ell_n(\boldsymbol{\theta}; \mathbf{X})\right] \in \mathbb{S}_+^p$$
3. **Observed Fisher Information Matrix (`Data-Dependent`):**
   $$\mathbf{J}_n(\hat{\boldsymbol{\theta}}) := -\nabla_{\boldsymbol{\theta}}^2 \ell_n(\boldsymbol{\theta}; \mathbf{X})\Big|_{\boldsymbol{\theta} = \hat{\boldsymbol{\theta}}}$$
4. **Multivariate Cramér–Rao Lower Bound (`CRLB`):** For any estimator $\mathbf{T}(\mathbf{X}) \in \mathbb{R}^m$ with expectation $\boldsymbol{\psi}(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}}[\mathbf{T}(\mathbf{X})]$ and Jacobian $\mathbf{D}_{\boldsymbol{\psi}}(\boldsymbol{\theta}) = \frac{\partial \boldsymbol{\psi}}{\partial \boldsymbol{\theta}} \in \mathbb{R}^{m \times p}$ (`reducing to` $\mathbf{I}_p$ `when` $\mathbf{T}$ `is unbiased for` $\boldsymbol{\theta}$):
   $$\operatorname{Cov}_{\boldsymbol{\theta}}(\mathbf{T}) \succeq \mathbf{D}_{\boldsymbol{\psi}}(\boldsymbol{\theta})\,\mathcal{I}_n(\boldsymbol{\theta})^{-1}\,\mathbf{D}_{\boldsymbol{\psi}}(\boldsymbol{\theta})^\top \quad (\text{Loewner PSD order})$$
5. **Huber–White Sandwich Covariance (`Under Misspecification`, `White, 1982`):** If data come from true $G \notin \{P_{\boldsymbol{\theta}}\}$ minimizing KL divergence at pseudo-true $\boldsymbol{\theta}^* = \arg\max_{\boldsymbol{\theta}} \mathbb{E}_G[\ln f(X; \boldsymbol{\theta})]$, define $\mathbf{A}(\boldsymbol{\theta}^*) = -\mathbb{E}_G[\nabla^2 \ln f(X; \boldsymbol{\theta}^*)]$ (`breadth`) and $\mathbf{B}(\boldsymbol{\theta}^*) = \mathbb{E}_G[\nabla \ln f(X; \boldsymbol{\theta}^*)\nabla \ln f(X; \boldsymbol{\theta}^*)^\top]$ (`meat`):
   $$\sqrt{n}\!\left(\hat{\boldsymbol{\theta}}_n - \boldsymbol{\theta}^*\right) \xrightarrow{d} \mathcal{N}\!\left(\mathbf{0},\ \mathbf{A}(\boldsymbol{\theta}^*)^{-1}\mathbf{B}(\boldsymbol{\theta}^*)\mathbf{A}(\boldsymbol{\theta}^*)^{-1}\right)$$

---

### 3. Historical Background & Motivation
**R. A. Fisher** (`1922`, `DOI: 10.1098/rsta.1922.0009`) defined "intrinsic accuracy" (`Fisher information`) to quantify how tightly a statistical model separates nearby parameter values $\theta$ from $\theta + \mathrm{d}\theta$. **C. R. Rao** (`1945`) and **Harald Cramér** (`1946`, `ISBN: 978-0691080048`) independently established the Fréchet–Darmois–Cramér–Rao variance floor for unbiased estimation—giving rise to **efficient estimators** (`CRLB achievers`) and proving via **Le Cam's Asymptotic Theory** (`van der Vaart, 1998`) that `MLE` saturates the `CRLB` in the large-sample limit. Later, **Peter Huber** and **Halbert White** (`1982`, `DOI: 10.2307/1912004`) proved that Bartlett's second identity ($\mathbf{A} = \mathbf{B}$) fails whenever the parametric model is misspecified, establishing the ubiquitous **Huber–White sandwich estimator** for robust standard errors.

---

### 4. Mathematical Foundations
Regularity conditions (`CRLB` & `MLE` asymptotic normality; `Lehmann & Casella, 1998`):
1. **Common Support Independence:** The support $\mathcal{S} = \{x : f(x; \boldsymbol{\theta}) > 0\}$ does **not** depend on $\boldsymbol{\theta}$ (`violated by` $\mathrm{Unif}(0, \theta)$, `Section 9.3`).
2. **Differentiability & Dominated Interchange (`Leibniz Rule`):** $\ln f(x; \boldsymbol{\theta})$ is twice (`or thrice` for Taylor remainder) continuously differentiable on open $\Theta$, and differentiation with respect to $\boldsymbol{\theta}$ commutes with integration $\int f(x; \boldsymbol{\theta})\,\mathrm{d}\mu(x) = 1$ and $\int \mathbf{T}(\mathbf{x}) f(\mathbf{x}; \boldsymbol{\theta})\,\mathrm{d}\mu(\mathbf{x})$.
3. **Non-Singular Information & Identifiability:** $\mathcal{I}_1(\boldsymbol{\theta}) \in \mathbb{S}_{++}^p$ is finite and positive-definite (`no redundant parameters`), and $P_{\boldsymbol{\theta}_1} = P_{\boldsymbol{\theta}_2} \implies \boldsymbol{\theta}_1 = \boldsymbol{\theta}_2$.
4. **First & Second Bartlett Identities:** Differentiating $\int f(\mathbf{x}; \boldsymbol{\theta})\,\mathrm{d}\mu(\mathbf{x}) = 1$ once and twice yields:
   $$\mathbb{E}_{\boldsymbol{\theta}}[\mathbf{s}_n(\boldsymbol{\theta})] = \mathbf{0}, \qquad \operatorname{Cov}_{\boldsymbol{\theta}}(\mathbf{s}_n(\boldsymbol{\theta})) = \mathbb{E}_{\boldsymbol{\theta}}[\mathbf{s}_n\mathbf{s}_n^\top] = -\mathbb{E}_{\boldsymbol{\theta}}[\nabla^2 \ell_n(\boldsymbol{\theta})]$$
   Crucially, `Bartlett's Second Identity` ($\mathbf{A} = \mathbf{B}$) holds **only** when the model is correctly specified (`true P \in \{P_\theta\}`)!

---

### 5. Detailed Theory & Structural Properties
1. **Equality Condition in `CRLB` (`Finite-Sample Efficiency`):** A scalar unbiased estimator $T(\mathbf{X})$ attains the `CRLB` $\mathcal{I}_n(\theta)^{-1}$ **if and only if** the score is an exact affine function of $T(\mathbf{X})$ (`exponential family canonical mean parameter`):
   $$s_n(\theta; \mathbf{X}) = a_n(\theta)\!\left(T(\mathbf{X}) - \tau(\theta)\right)$$
   Consequently, an unbiased estimator achieving `CRLB` for $\tau(\theta)$ **cannot** achieve `CRLB` for a nonlinear reparameterization $h(\tau(\theta))$ in finite samples (`e.g., for` $\mathrm{Exp}(\lambda)$, $\bar{X}$ `achieves CRLB for` $\mu = 1/\lambda$, `whereas` $(n-1)/\sum X_i$ `does NOT achieve CRLB for` $\lambda$!).
2. **Asymptotic Normality & Efficiency of `MLE`:** Under regularity conditions, a consistent root $\hat{\boldsymbol{\theta}}_n$ of $\mathbf{s}_n(\hat{\boldsymbol{\theta}}_n) = \mathbf{0}$ satisfies:
   $$\sqrt{n}\!\left(\hat{\boldsymbol{\theta}}_n - \boldsymbol{\theta}_0\right) \xrightarrow{d} \mathcal{N}\!\left(\mathbf{0},\ \mathcal{I}_1(\boldsymbol{\theta}_0)^{-1}\right)$$
   meaning `MLE` is **asymptotically unbiased** and **asymptotically efficient** (`achieving CRLB at rate` $1/n$ as $n \to \infty$), even when finite-sample `CRLB` is unattained.
3. **Observed vs. Expected Fisher Information (`Efron & Hinkley, 1978`):** Both $\frac{1}{n}\mathbf{J}_n(\hat{\boldsymbol{\theta}})$ and $\mathcal{I}_1(\hat{\boldsymbol{\theta}})$ are consistent estimators of $\mathcal{I}_1(\boldsymbol{\theta}_0)$, yet in curved/conditional models (such as ancillary sample-size fluctuations), $\mathbf{J}_n(\hat{\boldsymbol{\theta}})^{-1}$ better matches **conditional** curvature given ancillary statistics.
4. **Information Geometry Link (`Chapter 5, Section 5.9`):** Fisher information is the exact Riemannian Hessian of $D_{\mathrm{KL}}(P_{\boldsymbol{\theta}_0} \| P_{\boldsymbol{\theta}})$ at $\boldsymbol{\theta} = \boldsymbol{\theta}_0$, giving the **Natural Gradient** $\tilde{\nabla} L = \mathcal{I}(\boldsymbol{\theta})^{-1}\nabla L$.

---

### 6. Step-by-Step Derivation
**Part A — Proof of the Scalar & Vector `CRLB` via Covariance Cauchy–Schwarz:**
1. Differentiate the expectation identity $\psi(\theta) = \int T(\mathbf{x}) f(\mathbf{x}; \theta)\,\mathrm{d}\mu(\mathbf{x})$ under the integral sign (`valid by regularity Condition 2`):
   $$\psi'(\theta) = \int T(\mathbf{x})\,\frac{\partial f(\mathbf{x}; \theta)}{\partial \theta}\,\mathrm{d}\mu(\mathbf{x}) = \int T(\mathbf{x})\,\frac{\partial \ln f(\mathbf{x}; \theta)}{\partial \theta}\,f(\mathbf{x}; \theta)\,\mathrm{d}\mu(\mathbf{x}) = \mathbb{E}_\theta\!\left[T(\mathbf{X})\,s_n(\theta)\right]$$
2. Since $\mathbb{E}_\theta[s_n(\theta)] = \int \frac{\partial f}{\partial \theta}\,\mathrm{d}\mu = \frac{\partial}{\partial \theta} 1 = 0$, we have $\operatorname{Cov}_\theta(T, s_n(\theta)) = \mathbb{E}_\theta[T s_n(\theta)] - \mathbb{E}_\theta[T]\cdot 0 = \psi'(\theta)$.
3. Apply Cauchy–Schwarz to $\operatorname{Cov}_\theta(T, s_n)^2 \le \operatorname{Var}_\theta(T)\operatorname{Var}_\theta(s_n) = \operatorname{Var}_\theta(T)\,\mathcal{I}_n(\theta)$:
   $$\operatorname{Var}_\theta(T) \ge \frac{[\psi'(\theta)]^2}{\mathcal{I}_n(\theta)}$$
   In the vector case, positivity of $\operatorname{Cov}\!\left(\begin{bmatrix}\mathbf{T} \\ \mathbf{s}_n\end{bmatrix}\right) = \begin{bmatrix}\operatorname{Cov}(\mathbf{T}) & \mathbf{D}_{\boldsymbol{\psi}} \\ \mathbf{D}_{\boldsymbol{\psi}}^\top & \mathcal{I}_n\end{bmatrix} \succeq \mathbf{0}$ yields the Schur complement $\operatorname{Cov}(\mathbf{T}) - \mathbf{D}_{\boldsymbol{\psi}}\mathcal{I}_n^{-1}\mathbf{D}_{\boldsymbol{\psi}}^\top \succeq \mathbf{0}$!

**Part B — Proof of Asymptotic Normality of `MLE` & Sandwich Variance (`Taylor + Slutsky`):**
1. Expand the score around $\boldsymbol{\theta}_0$ (`or pseudo-true` $\boldsymbol{\theta}^*$) at $\hat{\boldsymbol{\theta}}_n$, where $\mathbf{s}_n(\hat{\boldsymbol{\theta}}_n) = \mathbf{0}$:
   $$\mathbf{0} = \frac{1}{\sqrt{n}}\mathbf{s}_n(\hat{\boldsymbol{\theta}}_n) = \frac{1}{\sqrt{n}}\mathbf{s}_n(\boldsymbol{\theta}^*) + \left(\frac{1}{n}\nabla^2 \ell_n(\tilde{\boldsymbol{\theta}}_n)\right)\sqrt{n}\!\left(\hat{\boldsymbol{\theta}}_n - \boldsymbol{\theta}^*\right)$$
   for $\tilde{\boldsymbol{\theta}}_n$ on the segment between $\hat{\boldsymbol{\theta}}_n$ and $\boldsymbol{\theta}^*$.
2. Rearranging:
   $$\sqrt{n}\!\left(\hat{\boldsymbol{\theta}}_n - \boldsymbol{\theta}^*\right) = \left(-\frac{1}{n}\nabla^2 \ell_n(\tilde{\boldsymbol{\theta}}_n)\right)^{-1} \left(\frac{1}{\sqrt{n}}\sum_{i=1}^n \nabla \ln f(X_i; \boldsymbol{\theta}^*)\right)$$
3. By `WLLN` (`and uniform continuity`), $-\frac{1}{n}\nabla^2 \ell_n(\tilde{\boldsymbol{\theta}}_n) \xrightarrow{p} \mathbf{A}(\boldsymbol{\theta}^*)$; by `CLT`, $\frac{1}{\sqrt{n}}\sum_{i=1}^n \nabla \ln f(X_i; \boldsymbol{\theta}^*) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \mathbf{B}(\boldsymbol{\theta}^*))$.
4. By Slutsky's Theorem, $\sqrt{n}(\hat{\boldsymbol{\theta}}_n - \boldsymbol{\theta}^*) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \mathbf{A}^{-1}\mathbf{B}\mathbf{A}^{-1})$. When the model is correctly specified ($\boldsymbol{\theta}^* = \boldsymbol{\theta}_0$), Bartlett's identity gives $\mathbf{A} = \mathbf{B} = \mathcal{I}_1(\boldsymbol{\theta}_0)$, collapsing $\mathbf{A}^{-1}\mathbf{B}\mathbf{A}^{-1} = \mathcal{I}_1(\boldsymbol{\theta}_0)^{-1}$!

---

### 7. Intuitive Geometric & Conceptual Explanation
Imagine the log-likelihood curve $\ell_n(\theta)$ as an upside-down parabola whose peak is $\hat{\theta}_{\mathrm{MLE}}$. **Fisher information** $\mathcal{I}_n(\theta)$ is the *expected sharpness (curvature)* of that peak: a razor-sharp peak (`high` $\mathcal{I}_n$) pins down $\theta$ tightly (`small variance`), whereas a flat plateau (`low` $\mathcal{I}_n$) leaves huge uncertainty (`large variance`). Under misspecification, the average curvature of your *wrong* parabola ($\mathbf{A}$) no longer equals the variance of the true data's gradient kicks ($\mathbf{B}$)—so you must sandwich the meat $\mathbf{B}$ between two slices of inverse Hessian bread $\mathbf{A}^{-1}$ to avoid lying about confidence intervals!

---

### 8. Worked Numerical Example
Verified on Python `3.14.0` (`seed=902`):
1. **Exponential Rate `CRLB` vs. `MLE` vs. `UMVUE` ($X_i \stackrel{\text{i.i.d.}}{\sim} \mathrm{Exp}(\lambda_0 = 2.0), n = 40$):**
   - Log-likelihood $\ell_n(\lambda) = n\ln\lambda - \lambda\sum X_i$; score $s_n(\lambda) = \frac{n}{\lambda} - \sum X_i$; Fisher information $\mathcal{I}_n(\lambda) = -\mathbb{E}[-n/\lambda^2] = \frac{n}{\lambda^2} = \frac{40}{4.0} = \mathbf{10.0}$.
   - Thus $\mathrm{CRLB}(\lambda_0) = \frac{1}{\mathcal{I}_n(\lambda_0)} = \frac{\lambda_0^2}{n} = \mathbf{0.1000}$.
   - Because $S = \sum_{i=1}^n X_i \sim \mathrm{Gamma}(n, \lambda_0)$, $\mathbb{E}[1/S] = \frac{\lambda_0}{n-1}$, so:
     - `MLE` $\hat{\lambda}_{\mathrm{MLE}} = \frac{n}{S}$ is **upwardly biased**: exact $\mathbb{E}[\hat{\lambda}_{\mathrm{MLE}}] = \frac{40}{39}(2.0) = \mathbf{2.0513}$ (Monte Carlo over $20,000$ trials: **$2.0499$**).
     - `UMVUE` $\hat{\lambda}_{\mathrm{UMVUE}} = \frac{n-1}{S}$ has exact mean $\mathbf{2.0000}$ (MC: **$1.9987$**) and exact variance $\frac{\lambda_0^2}{n-2} = \frac{4.0}{38} = \mathbf{0.10526}$ (MC: **$0.1051$**), which is strictly above $\mathrm{CRLB} = 0.1000$ (`even the optimal unbiased estimator does not hit CRLB for nonlinear 1/mu in finite samples!`).
2. **Misspecified Huber–White Sandwich Failure ($X_i \sim \mathrm{Gamma}(k=2, \text{rate}=4)$, fit $\mathrm{Exp}(\lambda)$, $n = 200$):**
   - True distribution has $\mu = 2/4 = 0.50$, $\operatorname{Var}(X) = 2/16 = 0.125$. Fitting an Exponential model yields pseudo-true $\lambda^* = 1/\mu = \mathbf{2.0}$, with per-sample Hessian breadth $A = 1/(\lambda^*)^2 = 0.25$ and meat $B = \operatorname{Var}(1/\lambda^* - X) = \operatorname{Var}(X) = 0.125$.
   - **Naive inverse Fisher** predicts asymptotic variance $A^{-1} = (\lambda^*)^2 = \mathbf{4.000}$.
   - **True Huber–White Sandwich** gives $A^{-1} B A^{-1} = 4 \times 0.125 \times 4 = \mathbf{2.000}$ (empirical scaled variance $200\operatorname{Var}(\hat{\lambda}_{200}) = \mathbf{2.051}$ across $15,000$ replicates — naive Fisher overstates variance by `2x`!).

---

### 9. Runnable Python Implementation
```python
import numpy as np

rng = np.random.default_rng(902)

# 1. Exponential CRLB vs finite-sample MLE bias & UMVUE variance
lam_true, n = 2.0, 40
crlb_lam = (lam_true ** 2) / n
exp_samples = rng.exponential(scale=1.0 / lam_true, size=(20000, n))
sums = np.sum(exp_samples, axis=1)
lam_mle = n / sums
lam_umvue = (n - 1) / sums

mean_mle_exact = (n / (n - 1)) * lam_true
var_umvue_exact = (lam_true ** 2) / (n - 2)

# 2. Misspecified Exponential MLE on Gamma(k=2, rate=4) data: Sandwich vs Naive
gam_samples = rng.gamma(shape=2.0, scale=0.25, size=(15000, 200))
lam_pseudo = 1.0 / np.mean(gam_samples, axis=1)
scaled_var_emp = 200.0 * float(np.var(lam_pseudo, ddof=1))
naive_inv_fisher = 2.0 ** 2
sandwich_exact = (2.0 ** 4) * 0.125

print(
    f"MLE mean={np.mean(lam_mle):.4f} (exact {mean_mle_exact:.4f}) | "
    f"UMVUE var={np.var(lam_umvue, ddof=1):.4f} > CRLB={crlb_lam:.4f} | "
    f"Sandwich={sandwich_exact:.3f} vs Emp={scaled_var_emp:.3f} (Naive={naive_inv_fisher:.3f})"
)
assert abs(float(np.mean(lam_mle)) - mean_mle_exact) < 0.01
assert abs(float(np.var(lam_umvue, ddof=1)) - var_umvue_exact) < 0.005
assert abs(scaled_var_emp - sandwich_exact) < 0.15
```

---

### 10. Important Libraries & Ecosystem Notes
- `scipy.optimize.minimize(..., method="BFGS")` returns `hess_inv` (BFGS inverse Hessian approximation—**do not trust it for exact `SE`s!** Compute exact analytical or finite-difference Hessian of $-\ell_n$ at $\hat{\boldsymbol{\theta}}$).
- `statsmodels.regression.linear_model.OLS(...).fit(cov_type="HC3")` (`if statsmodels is installed`) implements the heteroskedasticity-consistent sandwich covariance directly; in pure `NumPy`/`SciPy`, compute $\mathbf{J}^{-1}(\sum_i \mathbf{s}_i \mathbf{s}_i^\top)\mathbf{J}^{-1}$ explicitly using per-sample gradients $\mathbf{s}_i = \nabla\ln f(x_i; \hat{\boldsymbol{\theta}})$.

---

### 11. Computational Complexity
- Exact Fisher / Hessian matrix inversion in $p$ parameters: $\mathcal{O}(n p^2)$ to accumulate outer products / second derivatives plus $\mathcal{O}(p^3)$ Cholesky inversion—tractable for classical tabular GLMs (`p <= 10^3`), prohibitive for neural networks (`p ~ 10^8`, motivating diagonal `Adam`, `K-FAC` Kronecker blocks, or empirical Fisher approximations).

---

### 12. Strengths & Weaknesses
- **Strengths:** Gives universal asymptotic precision benchmarks (`CRLB`), invariant curvature diagnostics, and misspecification-robust confidence intervals via the Huber–White sandwich.
- **Weaknesses:** Breaks completely when support depends on $\theta$, at boundary/singular points where $\mathcal{I}(\theta)$ is rank-deficient (`neural nets, mixture models`), or under high-dimensional scaling $p/n \to \gamma > 0$ (`Sur & Candès, 2019`: classical `MLE` logistic regression variance inflates dramatically above $\mathcal{I}^{-1}$ and bias diverges!).

---

### 13. Practical ML / AI Applications
- **Active Learning & Optimal Experimental Design (`D-Optimality`):** Choosing next unlabeled samples $\mathbf{x}^*$ maximizing $\det(\mathcal{I}(\hat{\boldsymbol{\theta}}) + \mathbf{I}_{\mathbf{x}^*})$ minimizes the determinant volume of the asymptotic `CRLB` confidence ellipsoid!
- **Natural Policy Gradients (`TRPO`/`K-FAC`) & Influence Functions (`Koh & Liang, 2017`):** Computing $-\mathbf{H}_{\hat{\theta}}^{-1}\nabla_\theta \ell(z_{\text{train}}; \hat{\theta})$ directly applies the asymptotic `MLE` Taylor expansion from Step 1 of `### 6.` to audit training-point influence.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Using `BFGS` Quasi-Newton `hess_inv` as the Fisher Inverse:** `BFGS` accumulates secant updates along a trajectory and frequently yields badly conditioned or uncalibrated curvature near flat coordinates—always re-evaluate exact or central-difference $\nabla^2 (-\ell_n(\hat{\boldsymbol{\theta}}))$ at convergence!
2. **Equating Empirical Fisher $\sum \mathbf{s}_i \mathbf{s}_i^\top$ with True Fisher Away from the Optimum:** Outside $\hat{\boldsymbol{\theta}}_{\mathrm{MLE}}$, the outer product of gradients has non-zero bias $\mathbb{E}[\mathbf{s}]\mathbb{E}[\mathbf{s}]^\top \neq \mathbf{0}$ and differs fundamentally from the true Gauss–Newton/Fisher curvature (`Kunstner et al., 2019`).
3. **Ignoring Misspecification When Reporting `GLM` / Logistic Standard Errors:** Overdispersed counts or heteroskedastic residuals invalidate $\mathcal{I}^{-1}$ while sandwich SEs remain asymptotically exact.

---

### 15. Cross-Domain Connections
- **Information Theory (`Chapter 5, Section 5.9`):** Fisher information equals the second-order Taylor metric of KL divergence: $D_{\mathrm{KL}}(P_{\boldsymbol{\theta}_0} \| P_{\boldsymbol{\theta}_0 + \boldsymbol{\delta}}) \approx \frac{1}{2}\boldsymbol{\delta}^\top \mathcal{I}(\boldsymbol{\theta}_0)\boldsymbol{\delta}$.
- **Optimization (`Chapter 4`):** Newton–Raphson on $\ell_n$ uses observed Hessian $\mathbf{J}_n(\boldsymbol{\theta})$; **Fisher Scoring** replaces $\mathbf{J}_n(\boldsymbol{\theta})$ with $\mathcal{I}_n(\boldsymbol{\theta}) \succeq \mathbf{0}$ (`guaranteed ascent direction` even away from the mode!).

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **High-Dimensional `MLE` Debiasing ($p/n$ Asymptotics)** and **Singular Learning Theory (`Watanabe, 2010`)** replacing classical Fisher dimension $p$ with the real log canonical threshold (`RLCT`) when $\mathcal{I}(\boldsymbol{\theta})$ degenerates.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L51-L131) fits `LogisticRegression` and `Ridge` and [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L303-L359) logs cross-validation `cv_score_mean` and `cv_score_std`, without extracting parameter covariance $\mathbf{J}_n^{-1}$ or Huber–White sandwich standard errors for fitted linear/logistic features.
  - **`Proposed / Research Extension`:** Expose Fisher/sandwich uncertainty diagnostics and condition numbers $\kappa(\mathbf{J}_n)$ in [statistical_analyst_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/statistical_analyst_agent.py#L73-L132) so DataMate flags collinear or under-identified predictors (`singular` $\mathcal{I}(\hat{\boldsymbol{\theta}})$) before reporting feature significance.

---

## 9.3 Maximum Likelihood Estimation (`MLE`), Method of Moments (`MoM`) & Profile Likelihood

### 1. Topic Title & Taxonomy
- **Topic Title:** Maximum Likelihood Estimation (`MLE`), Method of Moments (`MoM`), Functional Invariance, Regularity Failures & Profile Likelihood
- **Hierarchical Taxonomy:** Statistical Intelligence -> Inferential Statistics -> Frequentist Estimation Frameworks
- **Core Relationship:** Contrasts moment-matching (`MoM`, fast closed-form root solving) against likelihood maximization (`MLE`, KL-minimizing, functionally invariant, asymptotically efficient), characterizes canonical failure regimes where `MLE` diverges or loses $\sqrt{n}$-normality, and eliminates nuisance parameters via profile likelihood.

---

### 2. Formal Definition
Given i.i.d. observations $\mathbf{x} = (x_1, \dots, x_n)$ from model $\{f(x; \boldsymbol{\theta}) : \boldsymbol{\theta} \in \Theta \subseteq \mathbb{R}^p\}$:
1. **Maximum Likelihood Estimator (`MLE`):**
   $$\hat{\boldsymbol{\theta}}_{\mathrm{MLE}}(\mathbf{x}) \in \arg\max_{\boldsymbol{\theta} \in \Theta} \mathcal{L}(\boldsymbol{\theta}; \mathbf{x}) = \arg\max_{\boldsymbol{\theta} \in \Theta} \sum_{i=1}^n \ln f(x_i; \boldsymbol{\theta})$$
2. **Method of Moments Estimator (`MoM`):** Equate the first $p$ theoretical moments $m_k(\boldsymbol{\theta}) = \mathbb{E}_{\boldsymbol{\theta}}[X^k]$ to empirical sample moments $\hat{m}_k = \frac{1}{n}\sum_{i=1}^n x_i^k$ ($k = 1, \dots, p$) and solve $\mathbf{m}(\hat{\boldsymbol{\theta}}_{\mathrm{MoM}}) = \hat{\mathbf{m}}$. (More generally, **Generalized Method of Moments (`GMM`, `Hansen, 1982`)** minimizes $\bar{\mathbf{g}}(\boldsymbol{\theta})^\top \mathbf{W} \bar{\mathbf{g}}(\boldsymbol{\theta})$ over $r \ge p$ moment conditions $\mathbb{E}[\mathbf{g}(X; \boldsymbol{\theta}_0)] = \mathbf{0}$.)
3. **Functional Invariance (`Zehna, 1966`):** If $\hat{\boldsymbol{\theta}}$ is an `MLE` of $\boldsymbol{\theta}$, then for *any* function $\tau: \Theta \to \Lambda$ (even non-invertible!), the `MLE` of $\lambda = \tau(\boldsymbol{\theta})$—defined as maximizing the **induced likelihood** $\mathcal{L}^*(\lambda) = \sup_{\boldsymbol{\theta}: \tau(\boldsymbol{\theta}) = \lambda} \mathcal{L}(\boldsymbol{\theta})$—is identically $\hat{\lambda}_{\mathrm{MLE}} = \tau(\hat{\boldsymbol{\theta}}_{\mathrm{MLE}})$!
4. **Profile Likelihood & Profile Confidence Interval:** Partition $\boldsymbol{\theta} = (\boldsymbol{\psi}, \boldsymbol{\gamma})$ into interest parameter $\boldsymbol{\psi} \in \mathbb{R}^r$ and nuisance parameter $\boldsymbol{\gamma} \in \mathbb{R}^{p-r}$. The **profile log-likelihood** is:
   $$\ell_p(\boldsymbol{\psi}) := \sup_{\boldsymbol{\gamma}} \ell(\boldsymbol{\psi}, \boldsymbol{\gamma}; \mathbf{x}) = \ell(\boldsymbol{\psi}, \hat{\boldsymbol{\gamma}}_{\boldsymbol{\psi}}; \mathbf{x})$$
   yielding the likelihood-based $100(1-\alpha)\%$ confidence set $\left\{\boldsymbol{\psi} : 2\!\left[\ell(\hat{\boldsymbol{\theta}}_{\mathrm{MLE}}) - \ell_p(\boldsymbol{\psi})\right] \le \chi^2_{r, 1-\alpha}\right\}$.

---

### 3. Historical Background & Motivation
**Karl Pearson** pioneered the **Method of Moments** (`matching sample mean, variance, and skewness to fit skewed mixtures`), offering constructive closed-form estimates long before fast numerical optimizers existed. **R. A. Fisher** (`1922`, `DOI: 10.1098/rsta.1922.0009`) demonstrated that `MoM` frequently discards Fisher information (`inflating variance by 10–50% or more on skewed families like Gamma or Weibull`) and championed **Maximum Likelihood**, proving its efficiency and invariance. Subsequent landmark counterexamples—**Neyman & Scott** (`1948`, `JSTOR: 1905360`) on infinitely many nuisance ("incidental") parameters, Kiefer–Wolfowitz on Gaussian mixture likelihood blow-up (`\sigma_k -> 0`), and boundary-support models—demarcated exactly when `MLE` succeeds vs. when penalized, marginal, or profile methods are mandatory.

---

### 4. Mathematical Foundations
1. **KL Divergence Equivalence (`Chapter 5, Section 5.4`):** Maximizing average log-likelihood $\frac{1}{n}\sum_{i=1}^n \ln f(x_i; \boldsymbol{\theta})$ is equivalent to minimizing the empirical cross-entropy $H(\hat{P}_n, P_{\boldsymbol{\theta}}) = H(\hat{P}_n) + D_{\mathrm{KL}}(\hat{P}_n \| P_{\boldsymbol{\theta}})$, projecting $\hat{P}_n$ onto $\{P_{\boldsymbol{\theta}}\}$ in forward KL (`Information Projection / Mode-Covering`).
2. **Wald Consistency Theorem (`Compactness & Uniform LLN`):** If $\Theta$ is compact, $\boldsymbol{\theta}_0$ uniquely maximizes $\mathbb{E}_{\boldsymbol{\theta}_0}[\ln f(X; \boldsymbol{\theta})]$, and $\sup_{\boldsymbol{\theta}\in\Theta}|\frac{1}{n}\ell_n(\boldsymbol{\theta}) - \mathbb{E}[\ln f(X;\boldsymbol{\theta})]| \xrightarrow{p} 0$, then $\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} \xrightarrow{p} \boldsymbol{\theta}_0$.
3. **Canonical Regularity Failure Modes (`Must Check Before Using MLE!`):**
   - **Parameter on Support Boundary:** $X_i \sim \mathrm{Unif}(0, \theta)$ gives $\hat{\theta}_{\mathrm{MLE}} = X_{(n)}$ with $n(\theta - X_{(n)}) \xrightarrow{d} \mathrm{Exp}(1/\theta)$—super-efficient $\mathcal{O}_p(1/n)$ convergence, non-Gaussian limit, zero Hessian!
   - **Incidental Parameters (`Neyman–Scott Paradox, 1948`):** Observing $X_{ij} \sim \mathcal{N}(\mu_i, \sigma^2)$ for $i = 1,\dots,n$ pairs ($j = 1, 2$): as $n \to \infty$, the number of nuisance means $\mu_i$ grows with $n$, driving $\hat{\sigma}_{\mathrm{MLE}}^2 = \frac{1}{2n}\sum_{i=1}^n (X_{i1} - X_{i2})^2 / 2 \xrightarrow{\text{a.s.}} \frac{\sigma^2}{2}$ (`50% inconsistent downward bias!`).
   - **Unbounded Mixture Likelihood:** Fitting a 2-component Gaussian mixture $\pi\mathcal{N}(x;\mu_1, \sigma_1^2) + (1-\pi)\mathcal{N}(x; \mu_2, \sigma_2^2)$ lets $\mu_1 = x_1$ and $\sigma_1 \to 0^+$, driving $\ell(\boldsymbol{\theta}) \to +\infty$!

---

### 5. Detailed Theory & Structural Properties
1. **Exponential Family Concavity (`Unique Global Maximum`):** In canonical form $\ln f(\mathbf{x}; \boldsymbol{\eta}) = \sum_{i=1}^n \ln h(x_i) + \boldsymbol{\eta}^\top \sum_{i=1}^n \mathbf{T}(x_i) - n A(\boldsymbol{\eta})$, because $\nabla^2 A(\boldsymbol{\eta}) = \operatorname{Cov}_{\boldsymbol{\eta}}(\mathbf{T}) \succeq \mathbf{0}$, $-\ell_n(\boldsymbol{\eta})$ is **globally convex**, guaranteeing that any stationary point $\nabla_{\boldsymbol{\eta}} A(\hat{\boldsymbol{\eta}}) = \frac{1}{n}\sum \mathbf{T}(x_i)$ (`moment matching of sufficient statistics!`) is the unique global `MLE`!
2. **MoM vs. MLE Efficiency Trade-off:** `MoM` relies only on raw moments $X^k$, which are typically *not* sufficient statistics (`except Gaussian mean/var, Bernoulli, Poisson`). For $\mathrm{Gamma}(\alpha, \beta)$, sufficient statistics are $(\sum X_i, \sum \ln X_i)$, so `MoM` discards $\sum \ln X_i$ and loses asymptotic efficiency—yet `MoM` serves as an ideal fast, closed-form initialization $\boldsymbol{\theta}^{(0)}$ for iterative `MLE` solvers!
3. **Profile Likelihood Advantage Over Wald CIs:** Unlike symmetric Wald intervals $\hat{\psi} \pm z_{1-\alpha/2}\mathrm{SE}(\hat{\psi})$, profile likelihood confidence intervals are **invariant under monotone reparameterization** (`transforming` $\psi \mapsto \ln\psi$ `or odds gives the exact transformed interval!`) and naturally stay inside bounded parameter domains like $(0, 1)$ or $(0, \infty)$.

---

### 6. Step-by-Step Derivation
**Part A — Proof of `MLE` Functional Invariance (`Zehna, 1966`):**
1. Let $\tau: \Theta \to \Lambda$ be any surjective map (`not necessarily one-to-one`), and define the induced profile likelihood $\mathcal{L}^*(\lambda) := \sup_{\boldsymbol{\theta} \in \tau^{-1}(\lambda)} \mathcal{L}(\boldsymbol{\theta})$.
2. Because $\{\tau^{-1}(\lambda) : \lambda \in \Lambda\}$ partitions $\Theta$, taking the supremum over all $\lambda \in \Lambda$ recovers the global supremum:
   $$\sup_{\lambda \in \Lambda} \mathcal{L}^*(\lambda) = \sup_{\lambda \in \Lambda} \sup_{\boldsymbol{\theta} \in \tau^{-1}(\lambda)} \mathcal{L}(\boldsymbol{\theta}) = \sup_{\boldsymbol{\theta} \in \Theta} \mathcal{L}(\boldsymbol{\theta}) = \mathcal{L}(\hat{\boldsymbol{\theta}}_{\mathrm{MLE}})$$
3. Let $\hat{\lambda} = \tau(\hat{\boldsymbol{\theta}}_{\mathrm{MLE}})$. By definition of $\tau^{-1}(\hat{\lambda})$, $\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} \in \tau^{-1}(\hat{\lambda})$, so:
   $$\mathcal{L}^*(\hat{\lambda}) = \sup_{\boldsymbol{\theta} \in \tau^{-1}(\hat{\lambda})} \mathcal{L}(\boldsymbol{\theta}) \ge \mathcal{L}(\hat{\boldsymbol{\theta}}_{\mathrm{MLE}}) = \sup_{\lambda \in \Lambda} \mathcal{L}^*(\lambda)$$
   Therefore $\hat{\lambda} = \tau(\hat{\boldsymbol{\theta}}_{\mathrm{MLE}})$ attains the global maximum of $\mathcal{L}^*$!

**Part B — Proof of Neyman–Scott Failure ($n$ Pairs, $X_{i1}, X_{i2} \stackrel{\text{indep}}{\sim} \mathcal{N}(\mu_i, \sigma^2)$):**
1. Write joint log-likelihood: $\ell(\mu_{1:n}, \sigma^2) = -n\ln(2\pi) - n\ln\sigma^2 - \frac{1}{2\sigma^2}\sum_{i=1}^n \left[(x_{i1}-\mu_i)^2 + (x_{i2}-\mu_i)^2\right]$.
2. Maximize over each $\mu_i$ first: $\hat{\mu}_i = \bar{x}_i = \frac{x_{i1} + x_{i2}}{2}$, giving residual sum of squares $(x_{i1}-\bar{x}_i)^2 + (x_{i2}-\bar{x}_i)^2 = \frac{1}{2}(x_{i1} - x_{i2})^2$.
3. Substitute $\hat{\mu}_i$ to obtain profile log-likelihood $\ell_p(\sigma^2) = -n\ln(2\pi) - n\ln\sigma^2 - \frac{1}{4\sigma^2}\sum_{i=1}^n (x_{i1} - x_{i2})^2$.
4. Differentiating wrt $\sigma^2$ and setting to $0$ yields $\hat{\sigma}_{\mathrm{MLE}}^2 = \frac{1}{4n}\sum_{i=1}^n (X_{i1} - X_{i2})^2$. Since $X_{i1} - X_{i2} \sim \mathcal{N}(0, 2\sigma^2)$, $\mathbb{E}[(X_{i1} - X_{i2})^2] = 2\sigma^2$, so by `SLLN`, $\hat{\sigma}_{\mathrm{MLE}}^2 \xrightarrow{\text{a.s.}} \frac{2\sigma^2}{4} = \mathbf{\frac{\sigma^2}{2}} \neq \sigma^2$! (`Integrating out` $\mu_i$ `or using conditional/restricted likelihood REML fixes it cleanly.`)

---

### 7. Intuitive Geometric & Conceptual Explanation
Picture the parameter space as a hilly landscape where altitude is log-likelihood $\ell(\boldsymbol{\theta})$. **`MLE`** climbs to the highest peak (`which becomes exact for exponential families because the landscape is a single smooth dome`), while **`MoM`** finds where empirical shadows (`sample moments`) match theoretical projections. **Profile likelihood** over $\psi$ collapses all nuisance directions $\gamma$ by taking the *ridge silhouette*—recording the highest altitude achievable along each fixed $\psi$ slice—preserving asymmetric curvature that symmetric Wald quadratic approximations miss!

---

### 8. Worked Numerical Example
Verified on Python `3.14.0` (`seed=903`):
1. **Gamma `MoM` vs. `MLE` Efficiency ($\alpha = 3.0, \beta = 2.0$, rate parameterization, $n = 80$):**
   - On one simulated sample (`seed=903`), $\bar{x} = 1.690$ and population variance $s^2 = 1.058$:
     - Closed-form `MoM`: $\hat{\alpha}_{\mathrm{MoM}} = \frac{\bar{x}^2}{s^2} = \mathbf{2.698}$, $\hat{\beta}_{\mathrm{MoM}} = \frac{\bar{x}}{s^2} = \mathbf{1.597}$.
     - Profiled `MLE` (`plugging` $\hat{\beta}(\alpha) = \alpha/\bar{x}$ `into` $\ell(\alpha, \beta)$): $\hat{\alpha}_{\mathrm{MLE}} = \mathbf{2.877}$, $\hat{\beta}_{\mathrm{MLE}} = \mathbf{1.703}$ (`notice invariance:` $\hat{\alpha}_{\mathrm{MLE}}/\hat{\beta}_{\mathrm{MLE}} = 1.690 = \bar{x}$).
   - Across $500$ Monte Carlo replicates of $n = 80$ (`seed=9031`), $\mathrm{MSE}(\hat{\alpha}_{\mathrm{MoM}}) = \mathbf{0.338}$ vs. $\mathrm{MSE}(\hat{\alpha}_{\mathrm{MLE}}) = \mathbf{0.228}$ (`MLE cuts estimation error by ~33% because it uses` $\sum \ln x_i$!).
2. **Boundary Regularity Failure ($\mathrm{Unif}(0, \theta = 5.0), n = 20, 5000$ runs):**
   - Exact `MLE` $\hat{\theta}_{\mathrm{MLE}} = X_{(n)}$ achieves empirical $\mathrm{MSE} = \mathbf{0.1086}$ (`matching theoretical` $\frac{2\theta^2}{(n+1)(n+2)} = \frac{50}{462} = 0.1082$), whereas `MoM` $2\bar{X}$ suffers $\mathrm{MSE} = \mathbf{0.4188}$ (`theoretical` $\frac{\theta^2}{3n} = 0.4167$ — `3.9x` worse at $n=20$, growing linearly as $n$ increases!).
3. **Profile Likelihood CI vs. Wald CI Near Boundary (`Binomial n = 20, k = 2`, $\hat{p} = 0.10$):**
   - Symmetric 95% Wald CI: $0.10 \pm 1.96\sqrt{0.10(0.90)/20} = \mathbf{[-0.0315,\ 0.2315]}$ (`illegally negative lower bound!`).
   - Exact 95% Profile Likelihood CI solving $2[\ell(0.10) - \ell(p)] = \chi^2_{1, 0.95} = 3.8415$: **$\mathbf{[0.0174,\ 0.2779]}$** (`strictly inside (0, 1) and properly right-skewed!`).

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
import scipy.optimize as sp_opt
import scipy.special as sp_spec
import scipy.stats as sp_stats

rng = np.random.default_rng(903)

# 1. Gamma(alpha=3, rate=beta=2): MoM vs Profiled MLE
alpha_g, beta_g, n_g = 3.0, 2.0, 80
x_g = rng.gamma(shape=alpha_g, scale=1.0 / beta_g, size=n_g)
x_bar, s2_pop = float(np.mean(x_g)), float(np.var(x_g, ddof=0))
alpha_mom, beta_mom = (x_bar ** 2) / s2_pop, x_bar / s2_pop

res_g = sp_opt.minimize_scalar(
    lambda a: -(n_g * (a * math.log(a / x_bar) - sp_spec.gammaln(a))
                + (a - 1.0) * float(np.sum(np.log(x_g))) - n_g * a),
    bounds=(0.2, 20.0),
    method="bounded",
)
alpha_mle = float(res_g.x)
beta_mle = alpha_mle / x_bar

# 2. Boundary failure: Unif(0, 5) super-efficient O(1/n^2) MLE MSE vs O(1/n) MoM MSE
u_batch = rng.uniform(0.0, 5.0, size=(5000, 20))
mse_u_mle = float(np.mean((np.max(u_batch, axis=1) - 5.0) ** 2))
mse_u_mom = float(np.mean((2.0 * np.mean(u_batch, axis=1) - 5.0) ** 2))

# 3. Profile Likelihood 95% CI vs Wald CI for Binomial(n=20, k=2)
n_p, k_p = 20, 2
p_hat = k_p / n_p
se_wald = math.sqrt(p_hat * (1.0 - p_hat) / n_p)
wald_ci = (p_hat - 1.959963984540054 * se_wald, p_hat + 1.959963984540054 * se_wald)
ll_max = k_p * math.log(p_hat) + (n_p - k_p) * math.log(1.0 - p_hat)
crit = float(sp_stats.chi2.ppf(0.95, df=1))
prof_fn = lambda p: 2.0 * (ll_max - (k_p * math.log(p) + (n_p - k_p) * math.log(1.0 - p))) - crit
prof_lo = float(sp_opt.brentq(prof_fn, 1e-6, p_hat - 1e-6))
prof_hi = float(sp_opt.brentq(prof_fn, p_hat + 1e-6, 1.0 - 1e-6))

print(
    f"Gamma MoM=({alpha_mom:.3f},{beta_mom:.3f}), MLE=({alpha_mle:.3f},{beta_mle:.3f}) | "
    f"Unif MSE MLE={mse_u_mle:.4f} < MoM={mse_u_mom:.4f} | "
    f"Wald=[{wald_ci[0]:.4f},{wald_ci[1]:.4f}] vs Profile=[{prof_lo:.4f},{prof_hi:.4f}]"
)
assert abs(alpha_mle / beta_mle - x_bar) < 1e-10
assert mse_u_mle < mse_u_mom / 3.5
assert wald_ci[0] < 0.0 < prof_lo < prof_hi < 1.0
```

---

### 10. Important Libraries & Ecosystem Notes
- `scipy.stats.<dist>.fit(data, floc=..., fscale=...)`: executes numerical `MLE` (`or method='MM'` for Method of Moments in modern SciPy!); **critical caveat**: always fix known shift parameters (`floc=0` for Gamma/Weibull/Exponential survival times) because floating `loc` in heavy/skewed 3-parameter families can drive `loc -> min(data)` and cause likelihood singularities (`same unbounded mixture mechanism!`).
- `scipy.optimize.minimize(..., method="L-BFGS-B")` with parameterizations in unconstrained log/logit space prevents boundary crashes during custom `MLE` optimization.

---

### 11. Computational Complexity
- Closed-form `MoM` or canonical exponential-family `MLE`: $\mathcal{O}(n p)$ single-pass arithmetic.
- Iterative `MLE` via `L-BFGS-B` or Newton–Raphson / Fisher Scoring: $\mathcal{O}(T \cdot n p)$ (first-order) or $\mathcal{O}(T \cdot (n p^2 + p^3))$ (second-order) over $T$ iterations; profile CI root-finding adds $\mathcal{O}(\log(1/\epsilon))$ scalar optimizations per endpoint.

---

### 12. Strengths & Weaknesses
- **Strengths:** `MLE` achieves asymptotic efficiency (`CRLB`), obeys exact reparameterization invariance, and extends cleanly to censored/missing data (`EM algorithm`); `MoM` avoids likelihood specification and provides rapid warm-starts.
- **Weaknesses:** Unpenalized `MLE` diverges on separable logistic regression (`weights -> infinity`), collapses variance in unregularized Gaussian mixtures, fails under growing nuisance dimensions (`Neyman–Scott`), and underestimates variance in small samples (`e.g., n/(n-1)` vs `Bessel` / `REML`).

---

### 13. Practical ML / AI Applications
- **Logistic Regression, Softmax Cross-Entropy & Language Modeling:** Every neural classifier minimizing negative log-likelihood (`torch.nn.CrossEntropyLoss`) executes regularized/early-stopped `MLE`; `L2` weight decay acts as Gaussian MAP regularization preventing separable-class divergence.
- **Calibration (`Platt Scaling & Temperature Scaling`, `Guo et al., 2017`):** Fitting scalar temperature $T > 0$ on held-out validation logits via `MLE` (`cross-entropy NLL`) is a 1D convex exponential-family `MLE` problem!

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Calling `scipy.stats.gamma.fit(x)` Without `floc=0`:** Lets the 3-parameter Gamma shift `loc` chase `min(x)`, occasionally crashing or returning wildly unstable shape estimates when data are strictly positive (`x > 0` by physical definition).
2. **Expecting `MLE` to Remain Unbiased in Small Samples:** `MLE` minimizes KL divergence asymptotically, not finite-sample bias (`Gaussian variance MLE divides by n not n-1; Exponential rate MLE has factor n/(n-1)`).
3. **Treating Local `EM` / Non-Convex Mixture Optima as Global `MLE`:** Multi-modal likelihoods require multiple randomized `MoM`-anchored initializations and lower variance bounds (`\sigma_k >= \sigma_{\min}`) to prevent component collapse.

---

### 15. Cross-Domain Connections
- **Optimization (`Chapter 4`):** Convexity of exponential-family negative log-likelihood bridges statistical estimation directly to Newton and quasi-Newton convergence rates.
- **Bayesian Inference (`Section 9.8`):** Multiplying $\mathcal{L}(\boldsymbol{\theta})$ by a proper prior $\pi(\boldsymbol{\theta})$ eliminates unbounded mixture singularities and separable logistic regression blow-ups (`MAP estimation`).

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Restricted Maximum Likelihood (`REML`)** for unbiased variance estimation in mixed models and **Composite / Quasi-Likelihood** for intractable spatial/graph dependencies.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L51-L101) trains `L2`-penalized `LogisticRegression` (`MLE` with Gaussian prior) and `GaussianNB` (plug-in class-conditional Gaussian `MLE` with `var_smoothing`), while [reranker.py](file:///C:/Users/TONY/Downloads/DataMate/backend/retrieval/reranker.py#L36-L45) outputs raw cross-encoder scores without likelihood-calibrated probability mapping.
  - **`Proposed / Research Extension`:** Implement a held-out 1D convex `MLE` temperature/Platt calibrator (`minimizing NLL with profile likelihood CIs on T`) for DataMate's cross-encoder logits in [reranker.py](file:///C:/Users/TONY/Downloads/DataMate/backend/retrieval/reranker.py#L28-L45) (`matching AGENTS.md Section 14`), avoiding uncalibrated threshold heuristics.

---

## 9.4 Neyman–Pearson Lemma, Uniformly Most Powerful (`UMP`) Tests & Likelihood Ratio Tests (`Wilks' Theorem`)

### 1. Topic Title & Taxonomy
- **Topic Title:** Neyman–Pearson Fundamental Lemma, Monotone Likelihood Ratio & `UMP` Tests, and Generalized Likelihood Ratio Tests (`Wilks' Theorem` & `Holy Trinity`)
- **Hierarchical Taxonomy:** Statistical Intelligence -> Inferential Statistics -> Optimal Hypothesis Testing Theory
- **Core Relationship:** Establishes the likelihood ratio $\Lambda(\mathbf{x})$ as the mathematically optimal test statistic maximizing detection power at fixed false-alarm rate $\alpha$ (`Neyman–Pearson`), extends optimality to one-sided exponential families (`Karlin–Rubin`), and gives universal asymptotic $\chi^2$ calibration for composite nested tests (`Wilks' Theorem`).

---

### 2. Formal Definition
Consider testing null hypothesis $H_0: \theta \in \Theta_0$ against alternative $H_1: \theta \in \Theta_1$ ($\Theta_0 \cap \Theta_1 = \emptyset$, $\Theta = \Theta_0 \cup \Theta_1$) via randomized test function $\phi(\mathbf{x}) \in [0, 1]$ (`probability of rejecting H_0 given data` $\mathbf{x}$):
1. **Power Function, Size & Level:**
   $$\beta_\phi(\theta) := \mathbb{E}_\theta[\phi(\mathbf{X})]$$
   A test has **level $\alpha$** if $\sup_{\theta \in \Theta_0}\beta_\phi(\theta) \le \alpha$ and **size $\alpha$** if $\sup_{\theta \in \Theta_0}\beta_\phi(\theta) = \alpha$.
2. **Uniformly Most Powerful (`UMP`) Level-$\alpha$ Test:** $\phi^*$ is `UMP` of level $\alpha$ if $\sup_{\theta \in \Theta_0}\beta_{\phi^*}(\theta) \le \alpha$ and for *every* other level-$\alpha$ test $\phi$:
   $$\beta_{\phi^*}(\theta) \ge \beta_\phi(\theta) \qquad \forall \theta \in \Theta_1$$
3. **Generalized Likelihood Ratio Test (`GLRT` / `LRT`):**
   $$\Lambda(\mathbf{x}) := \frac{\sup_{\theta \in \Theta_0} \mathcal{L}(\theta; \mathbf{x})}{\sup_{\theta \in \Theta} \mathcal{L}(\theta; \mathbf{x})} \in [0, 1], \qquad \text{LRT statistic: } W_{\mathrm{LRT}}(\mathbf{x}) := -2\ln \Lambda(\mathbf{x}) = 2\!\left[\ell(\hat{\theta}_{\mathrm{MLE}}) - \ell(\hat{\theta}_0)\right]$$
   Reject $H_0$ when $\Lambda(\mathbf{x}) \le c$ (equivalently $W_{\mathrm{LRT}} \ge c'$).
4. **Asymptotic "Holy Trinity" (`Nested Constraint` $H_0: \mathbf{R}(\boldsymbol{\theta}) = \mathbf{0} \in \mathbb{R}^r$):**
   - **LRT:** $W_{\mathrm{LRT}} = 2[\ell(\hat{\boldsymbol{\theta}}) - \ell(\hat{\boldsymbol{\theta}}_0)]$ (`requires fitting both full and null models`).
   - **Wald:** $W_{\mathrm{Wald}} = \mathbf{R}(\hat{\boldsymbol{\theta}})^\top \!\left[\mathbf{J}_{\mathbf{R}}(\hat{\boldsymbol{\theta}})\mathcal{I}_n(\hat{\boldsymbol{\theta}})^{-1}\mathbf{J}_{\mathbf{R}}(\hat{\boldsymbol{\theta}})^\top\right]^{-1}\!\mathbf{R}(\hat{\boldsymbol{\theta}})$ (`requires fitting ONLY the full model`).
   - **Rao Score (`Lagrange Multiplier`):** $W_{\mathrm{Score}} = \mathbf{s}_n(\hat{\boldsymbol{\theta}}_0)^\top \mathcal{I}_n(\hat{\boldsymbol{\theta}}_0)^{-1}\mathbf{s}_n(\hat{\boldsymbol{\theta}}_0)$ (`requires fitting ONLY the null model`).

---

### 3. Historical Background & Motivation
While Karl Pearson and R. A. Fisher viewed significance testing through single-distribution goodness-of-fit and $p$-values without explicit alternatives, **Jerzy Neyman and Egon Pearson** (`1933`, `DOI: 10.1098/rsta.1933.0009`) transformed testing into constrained optimization: *fix Type I error $\le \alpha$, then maximize power against $H_1$*. **Samuel Karlin and Herman Rubin** generalized the Fundamental Lemma via Monotone Likelihood Ratio (`MLR`) to one-sided composite families. For general multi-parameter nested models where exact finite-sample critical values are intractable, **Samuel S. Wilks** (`1938`, `DOI: 10.1214/aoms/1177732360`) proved that $-2\ln\Lambda$ converges universally to $\chi^2_r$—later unified with **Wald** and **Rao Score** statistics into the asymptotically equivalent Holy Trinity (`Lehmann & Romano, 2005`, `ISBN: 978-0387988645`).

---

### 4. Mathematical Foundations
1. **Monotone Likelihood Ratio (`MLR`):** A scalar parametric family $\{f(\mathbf{x}; \theta) : \theta \in \Theta \subseteq \mathbb{R}\}$ has `MLR` in statistic $T(\mathbf{x})$ if for any $\theta_2 > \theta_1$, the ratio $\frac{f(\mathbf{x}; \theta_2)}{f(\mathbf{x}; \theta_1)}$ is a non-decreasing function of $T(\mathbf{x})$ (`automatically satisfied by every 1-parameter exponential family` $h(\mathbf{x})e^{\eta(\theta)T(\mathbf{x})-A(\theta)}$ `with increasing` $\eta(\theta)$!).
2. **Wilks' Theorem Regularity Conditions:**
   - The restricted parameter value $\boldsymbol{\theta}_0$ lies in the **interior** of $\Theta$ (`NOT on the boundary!` — e.g., testing $\sigma^2_{\text{random}} = 0$ with $\sigma^2 \ge 0$ breaks $\chi^2_r$!).
   - Standard Cramér regularity conditions (`Section 9.2`) hold on $\Theta$ and $\Theta_0$ (`same support, identifiability, non-singular` $\mathcal{I}(\boldsymbol{\theta}_0)$, `smooth local quadratic log-likelihood`).
   - All parameters are identifiable under $H_0$ (`Davies' Problem`: if a nuisance parameter like a mixture component mean vanishes under $H_0: \pi = 0$, Wilks' $\chi^2$ theorem fails!).
3. **Self-Boundary Failure ($\bar{\chi}^2$ Mixture, `van der Vaart, 1998`):** When testing $H_0: \theta = 0$ vs. $H_1: \theta \ge 0$ (restricted to $\Theta = [0, \infty)$), the true null distribution of $-2\ln\Lambda$ is a **50–50 mixture** $\frac{1}{2}\delta_0 + \frac{1}{2}\chi^2_1$, NOT $\chi^2_1$!

---

### 5. Detailed Theory & Structural Properties
1. **Neyman–Pearson Fundamental Lemma (`1933`):** When testing simple $H_0: f = f_0$ vs. simple $H_1: f = f_1$, any test of the form:
   $$\phi^*(\mathbf{x}) = \begin{cases} 1 & f_1(\mathbf{x}) > k\, f_0(\mathbf{x}) \\ \gamma(\mathbf{x}) \in [0, 1] & f_1(\mathbf{x}) = k\, f_0(\mathbf{x}) \\ 0 & f_1(\mathbf{x}) < k\, f_0(\mathbf{x}) \end{cases}$$
   with $k \ge 0$ chosen so $\mathbb{E}_0[\phi^*(\mathbf{X})] = \alpha$ is **Most Powerful** of level $\alpha$ (`uniquely up to null sets on` $\{f_1 \neq k f_0\}$).
2. **Karlin–Rubin Theorem (`One-Sided UMP`):** If $\{f(\mathbf{x}; \theta)\}$ has `MLR` in $T(\mathbf{x})$, then the threshold test $\phi^*(T) = \mathbf{1}_{\{T > t_0\}} + \gamma\mathbf{1}_{\{T = t_0\}}$ calibrated so $\mathbb{E}_{\theta_0}[\phi^*(T)] = \alpha$ is **`UMP` of level $\alpha$** for $H_0: \theta \le \theta_0$ vs. $H_1: \theta > \theta_0$! Conversely, for **two-sided** alternatives $H_1: \theta \neq \theta_0$, **no `UMP` test exists** in general (`one-sided right test beats two-sided for` $\theta > \theta_0$; `one-sided left beats it for` $\theta < \theta_0$)—motivating `UMP` Unbiased (`UMPU`) tests.
3. **Asymptotic Equivalence & Invariance of the Holy Trinity:** Under $H_0$ and local contiguous alternatives $\boldsymbol{\theta}_n = \boldsymbol{\theta}_0 + \mathbf{h}/\sqrt{n}$, $W_{\mathrm{LRT}}, W_{\mathrm{Wald}}, W_{\mathrm{Score}}$ converge to the same non-central $\chi^2_r(\|\mathbf{h}\|_{\mathcal{I}}^2)$ distribution, yet differ in finite samples: **`LRT` and Score are invariant under smooth nonlinear reparameterizations of $H_0$**, whereas **Wald is NOT** (`testing` $g(\theta)=0$ `vs` $e^{g(\theta)}=1$ `can reverse Wald decisions!`).

---

### 6. Step-by-Step Derivation
**Part A — Proof of the Neyman–Pearson Fundamental Lemma:**
1. Let $\phi^*(\mathbf{x})$ be the likelihood-ratio test defined above with $\mathbb{E}_0[\phi^*] = \alpha$, and let $\phi(\mathbf{x}) \in [0, 1]$ be *any* competing test satisfying $\mathbb{E}_0[\phi] \le \alpha$.
2. Inspect the integrand $\left(\phi^*(\mathbf{x}) - \phi(\mathbf{x})\right)\!\left(f_1(\mathbf{x}) - k\, f_0(\mathbf{x})\right)$ pointwise:
   - Where $f_1(\mathbf{x}) > k f_0(\mathbf{x})$, $\phi^*(\mathbf{x}) = 1 \ge \phi(\mathbf{x})$, so both factors are $\ge 0 \implies \text{product} \ge 0$.
   - Where $f_1(\mathbf{x}) < k f_0(\mathbf{x})$, $\phi^*(\mathbf{x}) = 0 \le \phi(\mathbf{x})$, so both factors are $\le 0 \implies \text{product} \ge 0$.
   - Where $f_1(\mathbf{x}) = k f_0(\mathbf{x})$, the second factor is $0 \implies \text{product} = 0$.
3. Thus the product is $\ge 0$ **everywhere**! Integrating over the sample space (`with dominating measure` $\mu$):
   $$0 \le \int \left(\phi^*(\mathbf{x}) - \phi(\mathbf{x})\right)\!\left(f_1(\mathbf{x}) - k\, f_0(\mathbf{x})\right)\,\mathrm{d}\mu(\mathbf{x}) = \left(\beta_{\phi^*} - \beta_\phi\right) - k\left(\mathbb{E}_0[\phi^*] - \mathbb{E}_0[\phi]\right)$$
4. Because $k \ge 0$ and $\mathbb{E}_0[\phi^*] = \alpha \ge \mathbb{E}_0[\phi]$, the second term $k(\alpha - \mathbb{E}_0[\phi]) \ge 0$, forcing **$\beta_{\phi^*} - \beta_\phi \ge 0$** (`uniquely proving optimality!`).

**Part B — Proof of Wilks' Theorem (`Quadratic Expansion`, `No-Nuisance Case` $H_0: \boldsymbol{\theta} = \boldsymbol{\theta}_0 \in \mathbb{R}^r$):**
1. Second-order Taylor expansion of $\ell_n(\boldsymbol{\theta}_0)$ around the unconstrained `MLE` $\hat{\boldsymbol{\theta}}_n$ (`where` $\nabla \ell_n(\hat{\boldsymbol{\theta}}_n) = \mathbf{0}$):
   $$\ell_n(\boldsymbol{\theta}_0) = \ell_n(\hat{\boldsymbol{\theta}}_n) + \mathbf{0} + \frac{1}{2}(\boldsymbol{\theta}_0 - \hat{\boldsymbol{\theta}}_n)^\top \nabla^2\ell_n(\tilde{\boldsymbol{\theta}}_n)(\boldsymbol{\theta}_0 - \hat{\boldsymbol{\theta}}_n)$$
2. Multiply by $-2$:
   $$-2\ln\Lambda = 2\!\left[\ell_n(\hat{\boldsymbol{\theta}}_n) - \ell_n(\boldsymbol{\theta}_0)\right] = \left[\sqrt{n}(\hat{\boldsymbol{\theta}}_n - \boldsymbol{\theta}_0)\right]^\top \!\left(-\frac{1}{n}\nabla^2\ell_n(\tilde{\boldsymbol{\theta}}_n)\right)\!\left[\sqrt{n}(\hat{\boldsymbol{\theta}}_n - \boldsymbol{\theta}_0)\right]$$
3. Under $H_0$, $\mathbf{Z}_n := \mathcal{I}_1(\boldsymbol{\theta}_0)^{1/2}\sqrt{n}(\hat{\boldsymbol{\theta}}_n - \boldsymbol{\theta}_0) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \mathbf{I}_r)$ (`Section 9.2`) and $-\frac{1}{n}\nabla^2\ell_n(\tilde{\boldsymbol{\theta}}_n) \xrightarrow{p} \mathcal{I}_1(\boldsymbol{\theta}_0)$.
4. By Slutsky's Theorem and Continuous Mapping, $-2\ln\Lambda = \|\mathbf{Z}_n\|_2^2 + o_p(1) \xrightarrow{d} \chi^2_r$! (`With p-r nuisance parameters, orthogonal projection onto the r-dimensional constraint subspace leaves r independent squared normals ->` $\chi^2_r$.)

---

### 7. Intuitive Geometric & Conceptual Explanation
Neyman–Pearson testing is **knapsack optimization**: each outcome $\mathbf{x}$ has "value" $f_1(\mathbf{x})$ (probability under $H_1$) and "weight/cost" $f_0(\mathbf{x})$ (false-alarm probability under $H_0$). To maximize total value within budget $\alpha$, greedily pack outcomes sorted by highest **value-to-cost ratio** $f_1(\mathbf{x})/f_0(\mathbf{x})$! Meanwhile, Wilks' Theorem mirrors the **Pythagorean Theorem** in Fisher-information coordinates: constraining $r$ parameters projects the unconstrained `MLE` vector $\sqrt{n}\hat{\boldsymbol{\theta}}$ onto a $(p-r)$-dimensional subspace, and the squared Fisher-metric projection distance $-2\ln\Lambda$ equals a sum of $r$ standard normal squares ($\chi^2_r$)!

---

### 8. Worked Numerical Example
Verified on Python `3.14.0` (`seed=904`):
1. **Neyman–Pearson Exact Most Powerful Test ($X_1, \dots, X_{10} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, 1)$, $H_0: \mu = 0$ vs. $H_1: \mu = 0.8$, $\alpha = 0.05$):**
   - Log likelihood ratio: $\ln\frac{f_1(\mathbf{x})}{f_0(\mathbf{x})} = 0.8\sum_{i=1}^{10} x_i - \frac{10(0.64)}{2}$, strictly increasing in $\bar{X}$.
   - Critical rejection boundary: $\bar{X} > \frac{z_{0.95}}{\sqrt{10}} = \frac{1.64485}{\sqrt{10}} = \mathbf{0.5201}$.
   - Exact Neyman–Pearson power at $\mu_1 = 0.8$: $1 - \Phi(1.64485 - 0.8\sqrt{10}) = 1 - \Phi(-0.88496) = \mathbf{0.8119}$.
2. **Multinomial Goodness-of-Fit `LRT` ($G$-Test) vs. Pearson $\chi^2$ & Wilks' $\chi^2_2$ ($\mathbf{p}_0 = (0.5, 0.3, 0.2)$, $n = 200$, observed $\mathbf{O} = [88, 60, 52]$, expected $\mathbf{E} = [100, 60, 40]$):**
   - Exact Wilks `LRT` ($G$-statistic): $G = 2\sum O_i \ln(O_i/E_i) = 2[88\ln(0.88) + 60\ln(1.0) + 52\ln(1.30)] = \mathbf{4.7872}$ ($p = 0.0913$ under $\chi^2_2$), close to Pearson $\chi^2 = \sum (O_i - E_i)^2 / E_i = \mathbf{5.0400}$.
   - Across $4,000$ null Multinomial($n=500, \mathbf{p}_0$) samples, empirical `LRT` null mean $= \mathbf{1.964} \approx 2.0$ and 95th percentile $= \mathbf{5.935} \approx \chi^2_{2, 0.95} = 5.9915$.
3. **Wilks' Boundary Failure ($H_0: \mu = 0$ vs. $H_1: \mu \ge 0$ for $\mathcal{N}(\mu, 1)$, $20,000$ null runs):**
   - Restricted `LRT` statistic is $\max(0, \sqrt{n}\bar{X})^2 \sim \frac{1}{2}\delta_0 + \frac{1}{2}\chi^2_1$.
   - Empirical 95th percentile $= \mathbf{2.632} \approx \chi^2_{1, 0.90} = \mathbf{2.7055}$ (`NOT` $\chi^2_{1, 0.95} = 3.8415$!).

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
import scipy.stats as sp_stats

rng = np.random.default_rng(904)

# 1. Neyman-Pearson exact critical threshold & power: N(mu, 1), n=10
z_crit = float(sp_stats.norm.ppf(0.95))
n_np, mu1 = 10, 0.8
xbar_crit = z_crit / math.sqrt(n_np)
power_np = float(1.0 - sp_stats.norm.cdf(z_crit - mu1 * math.sqrt(n_np)))

# 2. Multinomial G-test LRT vs Pearson Chi2 & Wilks' chi^2_2 null verification
obs = np.array([88.0, 60.0, 52.0])
p0 = np.array([0.5, 0.3, 0.2])
exp = np.sum(obs) * p0
g_stat = 2.0 * float(np.sum(obs * np.log(obs / exp)))
chi2_stat = float(np.sum(((obs - exp) ** 2) / exp))
p_g = float(sp_stats.chi2.sf(g_stat, df=2))

mult_null = rng.multinomial(500, p0, size=4000)
g_null = 2.0 * np.sum(mult_null * np.log(np.maximum(mult_null, 1e-12) / (500.0 * p0)), axis=1)

# 3. Boundary LRT: H0: mu=0 vs H1: mu>=0 => 0.5*delta_0 + 0.5*chi2_1
lrt_boundary = np.maximum(0.0, rng.normal(size=20000)) ** 2
q95_boundary = float(np.quantile(lrt_boundary, 0.95))
chi2_90 = float(sp_stats.chi2.ppf(0.90, df=1))

print(
    f"NP xbar*={xbar_crit:.4f}, power={power_np:.4f} | G={g_stat:.4f}, Pearson={chi2_stat:.4f}, p={p_g:.4f} | "
    f"Wilks q95={np.quantile(g_null, 0.95):.3f} | Boundary q95={q95_boundary:.3f} vs {chi2_90:.3f}"
)
assert abs(xbar_crit - 0.520148) < 1e-4 and abs(power_np - 0.8119) < 1e-3
assert abs(float(np.mean(g_null)) - 2.0) < 0.1
assert abs(q95_boundary - chi2_90) < 0.15
```

---

### 10. Important Libraries & Ecosystem Notes
- `scipy.stats.power_divergence(f_obs, f_exp, lambda_="log-likelihood")` computes the exact Wilks $G$-test (`2 * sum O ln(O/E)`) alongside Pearson's $\chi^2$ (`lambda_=1`) and Cressie–Read statistics.
- For nested GLMs (`logistic / Poisson`), `LRT` requires evaluating `logpdf`/`logpmf` sums at both constrained and unconstrained optima—watch out for floating `0 * log(0)` in empty multinomial cells (`mask O_i > 0` before `O_i * log(O_i / E_i)`!).

---

### 11. Computational Complexity
- **`LRT`:** Fits both null and full models ($\mathcal{O}(T_{\text{full}} n p^2 + T_0 n (p-r)^2)$) — most accurate in finite samples.
- **Wald:** Fits *only* the full model once ($\mathcal{O}(T_{\text{full}} n p^2 + p^3)$) — fastest for dropping many predictors sequentially.
- **Score (`LM`):** Fits *only* the smaller null model ($\mathcal{O}(T_0 n (p-r)^2 + p^3)$) — ideal when scanning millions of candidate features against one baseline (`GWAS`, feature screening).

---

### 12. Strengths & Weaknesses
- **Strengths:** Neyman–Pearson guarantees provably maximal detection power for simple hypotheses; `LRT` is reparameterization-invariant and naturally extends to arbitrary composite nested models via Wilks' $\chi^2_r$.
- **Weaknesses:** **Hauck–Donner Effect:** in separable logistic regression (`large true effect` $|\hat{\beta}| \to \infty$), the Wald standard error blows up exponentially faster than $|\hat{\beta}|$, collapsing $W_{\mathrm{Wald}} = \hat{\beta}^2/\mathrm{SE}^2 \to 0$ and falsely returning $p \to 1$ (`while LRT still correctly rejects with p -> 0!`!). Meanwhile, Wilks' Theorem fails completely on unidentifiable mixture models (`GMMs`, neural hidden units).

---

### 13. Practical ML / AI Applications
- **Classifier / Language Model Likelihood Ratio Auditing & Out-of-Distribution (`OOD`) Detection:** Comparing $f_{\text{in}}(\mathbf{x}) / f_{\text{bg}}(\mathbf{x})$ (`Ren et al., 2019` likelihood-ratio OOD score) directly applies Neyman–Pearson optimality (`canceling background pixel/token complexity`).
- **Membership Inference Attacks (`MIA`):** Optimal membership attackers threshold the Neyman–Pearson likelihood ratio $\frac{p(\mathbf{x} \mid \text{member})}{p(\mathbf{x} \mid \text{non-member})}$ (`LiRA`, `Carlini et al., 2022`).

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Using a Wald Test on Logistic Regression Under Near-Separation (`Hauck–Donner Trap`):** Wald gives $p \approx 1.0$ on the *strongest* predictive features! Always use `LRT` (`2 * (ll_full - ll_null)`) when testing logistic or Poisson coefficients.
2. **Applying $\chi^2_1$ Instead of $\frac{1}{2}\delta_0 + \frac{1}{2}\chi^2_1$ on Variance-Component / Boundary Tests:** Testing $\sigma^2_{\text{effect}} = 0$ (where $\sigma^2 \ge 0$) with $\chi^2_{1, 0.95} = 3.8415$ cuts Type I error in half to $2.5\%$ and silently loses power.
3. **Applying Wilks' `LRT` to Determine Number of Mixture Components ($K$ vs. $K+1$):** Because mixing weight $\pi = 0$ renders $(\mu_{K+1}, \sigma_{K+1})$ unidentifiable, $-2\ln\Lambda$ does **not** follow $\chi^2$ (`use parametric bootstrap LRT or BIC/WAIC, Section 9.9`).

---

### 15. Cross-Domain Connections
- **Information Theory (`Chapter 5`):** The sample `LRT` statistic $-2\ln\Lambda$ for multinomial counts equals $2n\, D_{\mathrm{KL}}(\hat{\mathbf{p}} \| \mathbf{p}_0)$, connecting hypothesis testing directly to KL geometry (`Sanov's Theorem`).
- **Hypothesis–CI Duality (`Section 9.5`):** Inverting Wilks' `LRT` produces exact Profile Likelihood confidence regions (`Section 9.3`).

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Split-Likelihood Ratio Tests (`Wasserman, Ramdas & Balakrishnan, 2020`: Universal Inference)** construct valid finite-sample LRTs without *any* regularity conditions (`even on singular mixtures!`) by splitting data to fit $\hat{\theta}_1$ on half 1 and evaluating $\mathcal{L}_0(\hat{\theta}_1)/\mathcal{L}_0(\hat{\theta}_0)$ on half 2.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L283-L360) selects models using CV point averages without nested `LRT` or Score tests to justify whether adding model/feature complexity produces a statistically significant log-likelihood gain, and [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L103-L120) uses multiple pairwise $t$-tests without a single omnibus `LRT`/ANOVA gate first.
  - **`Proposed / Research Extension`:** Add a nested `LRT` deviance check (`-2 * (ll_reduced - ll_full)`) for logistic/regression feature blocks and **Universal Split-LRT** (`Wasserman et al., 2020`) in `DataMate`'s model diagnostics when evaluating non-regular models (`tree-splits, mixture clustering`).

---

## 9.5 $p$-Values, Confidence Intervals, Type I/II Errors, Statistical Power & Peeking Inflation

### 1. Topic Title & Taxonomy
- **Topic Title:** $p$-Values, Frequentist Confidence Interval Inversion, Wilson vs. Wald Intervals, Statistical Power (`MDE` & Sample Size) & Optional-Stopping Peeking Inflation
- **Hierarchical Taxonomy:** Statistical Intelligence -> Inferential Statistics -> Error Control & Experimental Sizing
- **Core Relationship:** Formalizes $p$-values as uniform super-uniform tail probabilities under $H_0$, proves the exact set-inversion duality between $1-\alpha$ confidence sets and level-$\alpha$ hypothesis tests, exposes the finite-sample collapse of Wald binomial CIs (`vs. Wilson Score`), derives `MDE` sample-size planning, and quantifies false-positive explosion under naive peeking.

---

### 2. Formal Definition
1. **Valid $p$-Value:** A random variable $p(\mathbf{X}) \in [0, 1]$ is a valid $p$-value for $H_0: \theta \in \Theta_0$ if for every $\theta \in \Theta_0$ and every $u \in [0, 1]$:
   $$\mathbb{P}_\theta\!\left(p(\mathbf{X}) \le u\right) \le u$$
   (Exact equality $\mathbb{P}_\theta(p(\mathbf{X}) \le u) = u$, i.e. $p(\mathbf{X}) \sim \mathrm{Unif}(0, 1)$, holds for continuous simple nulls; discrete exact tests satisfy $\le u$.)
   Specifically, for a continuous test statistic $T(\mathbf{X})$ where larger values reject $H_0$, $p(\mathbf{x}_{\text{obs}}) = \sup_{\theta \in \Theta_0}\mathbb{P}_\theta(T(\mathbf{X}) \ge T(\mathbf{x}_{\text{obs}}))$.
2. **Frequentist Confidence Set (`Neyman, 1937`):** A data-dependent random set $C(\mathbf{X}) \subseteq \Theta$ has **coverage probability at least $1 - \alpha$** if:
   $$\inf_{\theta \in \Theta} \mathbb{P}_\theta\!\left(\theta \in C(\mathbf{X})\right) \ge 1 - \alpha$$
3. **Wald vs. Wilson Score Binomial `100(1-\alpha)%` Confidence Intervals (`k` successes in `n`, $\hat{p} = k/n$, $z = \Phi^{-1}(1-\alpha/2)$):**
   - **Wald CI:** $\hat{p} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$ (`uses MLE variance evaluated at` $\hat{p}$).
   - **Wilson Score CI (`Wilson, 1927`):** Obtained by inverting the Rao Score test $| \hat{p} - p_0 | / \sqrt{p_0(1-p_0)/n} \le z$:
     $$\frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
4. **Type I Error ($\alpha$), Type II Error ($\beta$), Power ($1 - \beta$) & Minimum Detectable Effect (`MDE`):**
   For two-sample balanced test ($n$ per arm, baseline $p_0$, treatment $p_1 = p_0 + \Delta$, pooled $\bar{p} = \frac{p_0 + p_1}{2}$, two-sided $\alpha$, target power $1-\beta$):
   $$n = \left\lceil \frac{\left(z_{1-\alpha/2}\sqrt{2\bar{p}(1-\bar{p})} + z_{1-\beta}\sqrt{p_0(1-p_0) + p_1(1-p_1)}\right)^2}{\Delta^2} \right\rceil$$

---

### 3. Historical Background & Motivation
**E. B. Wilson** (`1927`, `DOI: 10.1080/01621459.1927.10502953`) derived the score-inverted binomial interval, showing why naive $\hat{p} \pm z\sqrt{\hat{p}(1-\hat{p})/n}$ collapses catastrophically for small $n$ or extreme $p$. **Jerzy Neyman** (`1937`, `DOI: 10.1098/rsta.1937.0005`) founded frequentist interval estimation by proving its exact mathematical duality with hypothesis-test acceptance regions—explicitly warning that $95\%$ is a *long-run coverage property of the procedure*, **not** a posterior probability $\mathbb{P}(\theta \in C(\mathbf{x}_{\text{obs}}) \mid \mathbf{x}_{\text{obs}}) = 0.95$! In 2016, widespread misuse of $p$-values (`treating p > 0.05 as "no effect" or p < 0.05 as P(H_0 | data)`) prompted the **American Statistical Association (`ASA`) Statement** (**Wasserstein & Lazar, 2016**, `DOI: 10.1080/00031305.2016.1154108`).

---

### 4. Mathematical Foundations
1. **Probability Integral Transform (`PIT`, `Chapter 3`):** If $T \sim F_0$ has a continuous strictly increasing CDF under $H_0$, then $U = 1 - F_0(T) \sim \mathrm{Unif}(0, 1)$, guaranteeing $\mathbb{P}_0(p \le \alpha) = \alpha$ at any threshold $\alpha \in (0, 1)$.
2. **Test–Interval Equivalence Conditions:** Suppose for every $\theta_0 \in \Theta$, $A(\theta_0) \subseteq \mathcal{X}^n$ is the acceptance region of a level-$\alpha$ test of $H_0: \theta = \theta_0$ ($\mathbb{P}_{\theta_0}(\mathbf{X} \in A(\theta_0)) \ge 1 - \alpha$). Defining $C(\mathbf{x}) := \{\theta_0 \in \Theta : \mathbf{x} \in A(\theta_0)\}$ yields an exact $1 - \alpha$ confidence set!
3. **Why Peeking Breaks Fixed-Horizon $p$-Values:** A standard $Z$-test guarantees $\mathbb{P}_0(|Z_N| > z_{1-\alpha/2}) = \alpha$ *only* at a pre-specified, data-independent stopping time $N$. Under continuous optional stopping ($\tau = \inf\{t \le N_{\max} : |Z_t| > z_{1-\alpha/2}\}$), the Law of the Iterated Logarithm (`LIL`) implies $\limsup_{t\to\infty} \frac{|\sum_{i=1}^t X_i|}{\sqrt{2t\ln\ln t}} = \sigma$ a.s.—meaning **repeated peeking drives Type I error toward $100\%$ as $N_{\max} \to \infty$**!

---

### 5. Detailed Theory & Structural Properties
1. **Confidence Set–Hypothesis Test Inversion Theorem (`Neyman, 1937`):** Let $\{A(\theta_0)\}$ be acceptance regions of size-$\alpha$ tests (`so` $\mathbb{P}_{\theta_0}(\mathbf{X} \in A(\theta_0)) = 1 - \alpha$ `for all` $\theta_0$). Define $C(\mathbf{X}) = \{\theta_0 : \mathbf{X} \in A(\theta_0)\}$. Then $\mathbb{P}_{\theta}(\theta \in C(\mathbf{X})) = \mathbb{P}_{\theta}(\mathbf{X} \in A(\theta)) = 1 - \alpha$ identically!
2. **Wilson vs. Wald vs. Clopper–Pearson:**
   - **Wald:** Fails notoriously (`Brown, Cai & DasGupta, 2001`): even at $n = 40$ and moderate $p$, true coverage oscillates wildly (`Brown–Cai–DasGupta sawtooth spikes down to < 0.70`), and collapses to $0\%$ width when $k = 0$ or $k = n$!
   - **Wilson Score:** Directly solves the quadratic score inequality $(\hat{p} - p_0)^2 \le z^2 \frac{p_0(1-p_0)}{n}$ (`using null variance` $p_0(1-p_0)$ `rather than plug-in` $\hat{p}(1-\hat{p})$), always lies in $(0, 1)$, never collapses at $k = 0$ (`upper bound` $\frac{z^2}{n + z^2}$), and centers close to $95\%$ average coverage.
   - **Clopper–Pearson Exact Interval:** Inverts exact discrete Binomial tail sums ($\sum_{j=k}^n \binom{n}{j} p^j(1-p)^{n-j} \le \alpha/2$), guaranteeing coverage $\ge 1 - \alpha$ for *every* $p \in (0, 1)$ at the cost of conservatism (`average coverage ~98%` for small $n$).
3. **Power Curve Monotonicity & Quadratic Scaling (`1 / Delta^2`):** Required sample size scales linearly with variance $\sigma^2$ and **inversely with the square of `MDE` $\Delta$**: halving the minimum detectable lift (`e.g., from +2% to +1%`) demands **`4x` more observations**!

---

### 6. Step-by-Step Derivation
**Part A — Exact Derivation of the Wilson Score Interval (`Inverting the Score Test`):**
1. Under $H_0: p = p_0$, the asymptotic normal score statistic satisfies $\left|\frac{\hat{p} - p_0}{\sqrt{p_0(1-p_0)/n}}\right| \le z$ (`where` $z = \Phi^{-1}(1-\alpha/2)$).
2. Square both sides to eliminate the radical (`noting both sides are non-negative`):
   $$(\hat{p} - p_0)^2 \le \frac{z^2}{n} p_0 (1 - p_0) \iff \left(1 + \frac{z^2}{n}\right) p_0^2 - \left(2\hat{p} + \frac{z^2}{n}\right) p_0 + \hat{p}^2 \le 0$$
3. Apply the quadratic formula $p_0 = \frac{-B \pm \sqrt{B^2 - 4AC}}{2A}$ with $A = 1 + \frac{z^2}{n}$, $B = -\left(2\hat{p} + \frac{z^2}{n}\right)$, $C = \hat{p}^2$:
   $$B^2 - 4AC = 4\hat{p}^2 + \frac{4\hat{p} z^2}{n} + \frac{z^4}{n^2} - 4\hat{p}^2 - \frac{4\hat{p}^2 z^2}{n} = \frac{4z^2}{n}\!\left[\hat{p}(1-\hat{p}) + \frac{z^2}{4n}\right]$$
4. Dividing by $2A = 2\left(1 + \frac{z^2}{n}\right)$ gives the exact closed-form Wilson Score interval:
   $$p_{\mathrm{LO},\mathrm{HI}} = \frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
   Notice how the center shrinks $\hat{p}$ smoothly toward $1/2$ (`equivalent to adding` $z^2/2$ `pseudo-successes and` $z^2/2$ `pseudo-failures!`) and guarantees $0 \le p_{\mathrm{LO}} < p_{\mathrm{HI}} \le 1$ even at $k = 0$ or $k = n$!

**Part B — Derivation of the Two-Sample Normal `MDE` Sample Size Formula:**
1. Let $D = \hat{p}_1 - \hat{p}_0$. Under $H_0: p_1 = p_0 = \bar{p}$, $\mathrm{SE}_0 = \sqrt{\frac{2\bar{p}(1-\bar{p})}{n}}$; under $H_1: p_1 - p_0 = \Delta > 0$, $\mathrm{SE}_1 = \sqrt{\frac{p_0(1-p_0) + p_1(1-p_1)}{n}}$.
2. To reject at one-sided level $\alpha/2$ (`two-sided` $\alpha$) when $D > z_{1-\alpha/2}\mathrm{SE}_0$ with power $1-\beta$, we equate the critical boundary to the $\beta$-quantile under $H_1$:
   $$z_{1-\alpha/2}\mathrm{SE}_0 = \Delta - z_{1-\beta}\mathrm{SE}_1 \iff \Delta\sqrt{n} = z_{1-\alpha/2}\sqrt{2\bar{p}(1-\bar{p})} + z_{1-\beta}\sqrt{p_0(1-p_0) + p_1(1-p_1)}$$
3. Squaring both sides and isolating $n$ gives the exact planning formula in `### 2.`.

---

### 7. Intuitive Geometric & Conceptual Explanation
Think of a confidence interval as a **spotlight thrown from the data onto the parameter axis**: invert the test by checking every candidate $\theta_0$ and keeping all values whose predicted distribution wouldn't make our observed sample look shocking (`p > 0.05`). Wald builds that spotlight using a *fixed local tangent ruler* measured at $\hat{\theta}$—which collapses to zero width when $\hat{p} = 0$ (`making you infinitely confident of 0% failure after seeing 0 errors in 5 tries!`)—whereas Wilson adjusts the ruler length dynamically for every candidate $p_0$. Meanwhile, **peeking** at an A/B test every hour is like flipping a coin repeatedly and stopping the moment you happen to see 4 heads in a row (`random walk excursions always cross fixed horizontal boundaries if you wait long enough!`).

---

### 8. Worked Numerical Example
Verified on Python `3.14.0` (`seed=905`):
1. **Wald vs. Wilson Score vs. Clopper–Pearson Binomial Intervals (`n = 20, k = 1`, $\hat{p} = 0.05$):**
   - **95% Wald CI:** $0.05 \pm 1.96\sqrt{0.05(0.95)/20} = \mathbf{[-0.0455,\ 0.1455]}$ (`invalid negative lower bound`).
   - **95% Wilson Score CI:** $\mathbf{[0.0089,\ 0.2361]}$ (`cleanly inside (0, 1)`).
   - **Exact Coverage at True $p = 0.05, n = 20$** (summing exact Binomial PMF over $k \in \{0, \dots, 20\}$ where $0.05 \in \mathrm{CI}(k)$):
     - **Wald coverage:** **$0.639$** (`misses 95% by over 31 percentage points because k = 0 yields degenerate [0, 0]!`).
     - **Wilson coverage:** **$0.925$** (`nearly nominal despite extreme p = 0.05, n = 20`).
     - **Clopper–Pearson exact coverage:** **$0.9841$** (`strictly >= 0.95`).
2. **A/B Sample Size Planning (`p_0 = 0.10`, `MDE` $\Delta = +0.02 \implies p_1 = 0.12$, $\alpha = 0.05$ two-sided, $80\%$ power):**
   - Closed-form sizing yields **$n = 3,841$ per arm** (`7,682` total observations).
   - Across $5,000$ simulated two-sample Binomial trials at $n = 3,841$, empirical power is **$0.800$** (`exact hit!`).
3. **Optional Stopping / Peeking Inflation (`2,000` Null A/A Streams, $p_A = p_B = 0.50$, $n_{\max} = 500$/arm):**
   - Checking the naive $z$-test $|Z_t| > 1.96$ every $25$ samples ($20$ intermediate looks) inflates the overall false-positive rate from nominal **$5.0\%$** to **$29.0\%$** (`almost 6x the claimed` $\alpha = 0.05$!).

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
import scipy.stats as sp_stats

rng = np.random.default_rng(905)

# 1. Exact coverage of 95% Wald vs Wilson Score CIs at n=20, p=0.05
n_cov, p_cov = 20, 0.05
z95 = float(sp_stats.norm.ppf(0.975))
ks = np.arange(n_cov + 1)
pmf_k = sp_stats.binom.pmf(ks, n_cov, p_cov)
ph = ks / n_cov
wald_lo = ph - z95 * np.sqrt(ph * (1.0 - ph) / n_cov)
wald_hi = ph + z95 * np.sqrt(ph * (1.0 - ph) / n_cov)
cov_wald = float(np.sum(pmf_k[(wald_lo <= p_cov) & (p_cov <= wald_hi)]))

denom = 1.0 + (z95 ** 2) / n_cov
c_w = (ph + (z95 ** 2) / (2.0 * n_cov)) / denom
h_w = (z95 / denom) * np.sqrt(ph * (1.0 - ph) / n_cov + (z95 ** 2) / (4.0 * n_cov ** 2))
cov_wilson = float(np.sum(pmf_k[((c_w - h_w) <= p_cov) & (p_cov <= (c_w + h_w))]))

# 2. MDE sample size planning & Monte Carlo power verification
p0, p1 = 0.10, 0.12
p_bar = 0.5 * (p0 + p1)
z_b = float(sp_stats.norm.ppf(0.80))
n_ab = math.ceil(
    (z95 * math.sqrt(2.0 * p_bar * (1.0 - p_bar)) + z_b * math.sqrt(p0 * (1.0 - p0) + p1 * (1.0 - p1))) ** 2
    / ((p1 - p0) ** 2)
)
c_a = rng.binomial(n_ab, p0, size=5000) / n_ab
c_b = rng.binomial(n_ab, p1, size=5000) / n_ab
p_pool = 0.5 * (c_a + c_b)
power_mc = float(np.mean(np.abs((c_b - c_a) / np.sqrt(2.0 * p_pool * (1.0 - p_pool) / n_ab)) > z95))

# 3. Peeking / optional stopping false-positive explosion (20 looks over n=500)
looks = np.arange(25, 501, 25)
xa = np.cumsum(rng.binomial(1, 0.5, size=(2000, 500)), axis=1)[:, looks - 1] / looks[None, :]
xb = np.cumsum(rng.binomial(1, 0.5, size=(2000, 500)), axis=1)[:, looks - 1] / looks[None, :]
pp = 0.5 * (xa + xb)
fpr_peek = float(np.mean(np.any(np.abs((xb - xa) / np.sqrt(2.0 * pp * (1.0 - pp) / looks[None, :])) > z95, axis=1)))

print(
    f"k=1 Wald=[{wald_lo[1]:.4f},{wald_hi[1]:.4f}] (cov={cov_wald:.3f}) vs "
    f"Wilson=[{c_w[1]-h_w[1]:.4f},{c_w[1]+h_w[1]:.4f}] (cov={cov_wilson:.3f}) | "
    f"n={n_ab} (MC power={power_mc:.3f}) | Peeking FPR={fpr_peek:.3f}"
)
assert cov_wald < 0.65 and cov_wilson > 0.92
assert abs(power_mc - 0.80) < 0.02 and fpr_peek > 0.20
```

---

### 10. Important Libraries & Ecosystem Notes
- `scipy.stats.binomtest(k, n, p).proportion_ci(confidence_level=0.95, method='wilson' | 'exact')`: built directly into modern SciPy (`1.16.3`), supporting Wilson (`with or without continuity correction`) and exact Clopper–Pearson CIs with zero external packages!
- For LLM benchmarks with multiple correlated prompts/questions per example (`clustered items`), standard binomial Wilson SEs underestimate variance (`use cluster-robust SEs per Miller, 2024`, `arXiv:2411.00640`).

---

### 11. Computational Complexity
- Wilson Score CI and `MDE` sample-size formula: $\mathcal{O}(1)$ closed-form arithmetic (`per group/metric`).
- Exact Clopper–Pearson CI via `scipy.stats.beta.ppf` (`incomplete Beta inverse`): $\mathcal{O}(1)$ special-function evaluation.

---

### 12. Strengths & Weaknesses
- **Strengths:** Power analysis prevents grossly underpowered A/B launches (`where significant hits suffer Winner's Curse / Type M magnitude exaggeration!`, `Gelman & Carlin, 2014`); Wilson Score fixes Wald failure universally across small $n$ and rare-event rates.
- **Weaknesses:** A $p$-value **cannot** quantify evidence *in favor of* $H_0$ (`failing to reject with p = 0.40 on n = 15 proves nothing except low power!`); fixed-horizon tests fail completely under ad-hoc peeking (`requiring Section 9.12 anytime-valid inference or O'Brien–Fleming alpha-spending`).

---

### 13. Practical ML / AI Applications
- **LLM & RAG Benchmark Error Bars (`Miller, 2024`, `arXiv:2411.00640`):** Reporting `84.2% vs 83.1%` accuracy on a 200-question evaluation set without binomial/paired CIs mistakes sampling noise (`SE ~ 2.6%`) for architectural superiority.
- **Online Model Rollouts & Canary Shadow Tests:** Sizing canary traffic via `MDE` guarantees latency/error-rate regressions exceeding business SLAs are caught cleanly before 100% traffic cutover.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Concluding "Equal Performance" from $p > 0.05$ (`Absence of Evidence != Evidence of Absence`):** An underpowered test comparing a new model to baseline ($n = 30$) almost always gives $p > 0.05$ even for catastrophic regressions (`use equivalence / TOST testing or Bayesian ROPE, Section 9.9`).
2. **Reporting `p_hat +/- 1.96 * sqrt(p_hat*(1-p_hat)/n)` on Small or Skewed Evaluation Sets:** Collapses to zero width at $0\%$ or $100\%$ pass rates (`0/10` or `10/10`), reporting infinite false precision!
3. **Stopping an Experiment Early Once `p < 0.05` Appears ("Peeking"):** Inflates false positives by `5x–10x` and severely biases estimated effect sizes upward!

---

### 15. Cross-Domain Connections
- **Multiple Testing (`Section 9.6`):** Running 20 unadjusted significance tests across slices/metrics mirrors peeking 20 times in time—driving FWER toward $64\%$ without multiplicity control.
- **Sequential Testing (`Section 9.12`):** Replaces fixed-horizon peeking fragility with Ville-inequality `e`-processes and anytime-valid confidence sequences.

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Paired Cluster-Corrected LLM Eval Error Bars (`Miller, 2024`)** and **Design Analysis (`Type S` sign error & `Type M` exaggeration ratio**, `Gelman & Carlin, 2014`) to diagnose noisy low-power discoveries.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L27-L34) leaves `confidence_intervals` and `a_b_test` as unimplemented stubs; [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L85-L86) hardcodes normal Wald `1.96 * se` CIs; [evaluation.py](file:///C:/Users/TONY/Downloads/DataMate/backend/intelligence/evaluation.py#L78-L116) returns raw point `SuccessRateMetric` and `ExactMatchMetric` without error bars; and [selector.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evolution/selector.py#L60-L84) promotes evolved candidates on uncertainty-blind scalar `best_score > parent_score`.
  - **`Proposed / Research Extension`:** Populate [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L27-L39) and [evaluation.py](file:///C:/Users/TONY/Downloads/DataMate/backend/intelligence/evaluation.py#L78-L116) with Wilson Score CIs for binary pass/exact-match metrics, $t$-quantile CIs for small-sample continuous arms, and an `MDE` sample-size pre-flight calculator before running A/B or RAG evaluation sweeps.

---

## 9.6 Multiple Hypothesis Testing: `FWER`, Bonferroni, Holm–Bonferroni, Benjamini–Hochberg `FDR` & Storey's $q$-Value

### 1. Topic Title & Taxonomy
- **Topic Title:** Multiple Hypothesis Testing, Family-Wise Error Rate (`FWER`), Bonferroni, Holm–Bonferroni, Benjamini–Hochberg `FDR`, Benjamini–Yekutieli & Storey's Adaptive $q$-Value
- **Hierarchical Taxonomy:** Statistical Intelligence -> Inferential Statistics -> High-Dimensional Multiplicity Control
- **Core Relationship:** Prevents simultaneous-testing false-positive explosions when evaluating $m \gg 1$ features, drift columns, or experiments—contrasting strict `FWER` control (`Bonferroni`, uniformly dominating `Holm`) against scalable `FDR` control (`Benjamini–Hochberg`, dependency-safe `BY`, and adaptive $\hat{\pi}_0$ `Storey` $q$-values).

---

### 2. Formal Definition
Suppose $m$ null hypotheses $H_{0,1}, \dots, H_{0,m}$ are tested simultaneously, of which $m_0$ are true nulls (`index set` $\mathcal{H}_0$) and $m_1 = m - m_0$ are false (`true signals`), yielding $R$ total rejections and $V$ false rejections (`Type I errors`):
1. **Family-Wise Error Rate (`FWER`) vs. False Discovery Rate (`FDR`, `Benjamini & Hochberg, 1995`):**
   $$\mathrm{FWER} := \mathbb{P}(V \ge 1), \qquad \mathrm{FDR} := \mathbb{E}\!\left[\mathrm{FDP}\right] = \mathbb{E}\!\left[\frac{V}{\max(R, 1)}\right] = \mathbb{E}\!\left[\frac{V}{R} \;\Big|\; R > 0\right]\mathbb{P}(R > 0)$$
2. **Sorted $p$-Values $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$ (`corresponding hypotheses` $H_{(1)}, \dots, H_{(m)}$):**
   - **Bonferroni (`FWER` $\le \alpha$):** Reject $H_i$ iff $p_i \le \frac{\alpha}{m}$.
   - **Holm–Bonferroni Step-Down (`Holm, 1979`, `FWER` $\le \alpha$):** Find smallest index $k^*$ such that $p_{(k^*)} > \frac{\alpha}{m - k^* + 1}$; reject $H_{(1)}, \dots, H_{(k^*-1)}$ (`or all m if none fails`).
   - **Benjamini–Hochberg (`BH`) Step-Up (`FDR` $\le \frac{m_0}{m}q \le q$):** Find **largest** $k^*$ such that:
     $$p_{(k^*)} \le \frac{k^*}{m} q$$
     and reject $H_{(1)}, \dots, H_{(k^*)}$ (`or 0 if no such k exists`).
   - **Benjamini–Yekutieli (`BY`) Under Arbitrary Dependence (`2001`):** Replace $q$ in `BH` with $q / c(m)$ where $c(m) = \sum_{j=1}^m \frac{1}{j} \approx \ln m + \gamma_{\text{Euler}}$.
   - **Storey's Adaptive $\hat{\pi}_0$ & $q$-Value (`Storey, 2002; Storey & Tibshirani, 2003`):** Estimate the null fraction $\pi_0 = m_0/m$ via tuning $\lambda \in (0, 1)$:
     $$\hat{\pi}_0(\lambda) = \min\!\left(1,\ \frac{\#\{p_i > \lambda\}}{m(1 - \lambda)}\right), \qquad \hat{q}_{(i)} = \min_{k \ge i} \min\!\left(1,\ \frac{\hat{\pi}_0 m\, p_{(k)}}{k}\right)$$

---

### 3. Historical Background & Motivation
As genomics, neuroscience, and automated feature screening began running thousands of simultaneous tests in the 1990s, classical **Bonferroni** and **Sture Holm's** (`1979`, `DOI: 10.2307/4615733`) step-down `FWER` rules—designed to guard against even *one* false discovery—crushed statistical power to near zero. **Yoav Benjamini and Yosef Hochberg** (`1995`, `DOI: 10.1111/j.2517-6161.1995.tb02031.x`) revolutionized large-scale inference by shifting the error criterion from "any false alarm" (`FWER`) to the *expected proportion of false alarms among discoveries* (`FDR`), proving their simple linear step-up rule achieves exact control without sacrificing detection power. **Benjamini & Yekutieli** (`2001`, `DOI: 10.1214/aos/1013699998`) extended `FDR` to arbitrary correlation structures (`PRDS` vs. general dependence), while **John Storey** (`2002`, `DOI: 10.1111/1467-9868.00346`) and **Storey & Tibshirani** (`2003`, `DOI: 10.1073/pnas.1530509100`) noticed that `BH` assumes conservatively that $\pi_0 \approx 1$, introducing adaptive $\hat{\pi}_0$ estimation and the **$q$-value** (`Bayesian posterior positive-FDR interpretation`, `Efron, 2010`, `ISBN: 978-0521192491`).

---

### 4. Mathematical Foundations
1. **Unadjusted Multiplicity Explosion:** Under $m$ independent true nulls tested at raw $\alpha = 0.05$, $\mathrm{FWER} = 1 - (1 - \alpha)^m$: at $m = 20$, $\mathrm{FWER} = 64.2\%$; at $m = 50$, $\mathrm{FWER} = 92.3\%$; and $\mathbb{E}[V] = m\alpha = 2.5$ false alarms!
2. **Dependency Regimes for `BH` vs. `BY`:**
   - **Independent or `PRDS` (`Positive Regression Dependence on a Subset`):** Valid for positively correlated multivariate Gaussian/one-sided $t$-tests; `BH` holds strictly with $\mathrm{FDR} \le \frac{m_0}{m} q$.
   - **Arbitrary Correlation (`Negative or Complex Two-Sided Correlations`):** `BH` can violate $q$ slightly unless rescaled by $c(m) = \sum_{j=1}^m 1/j$ (`BY` procedure).
3. **Storey's Uniform Null Tail Assumption:** Because true null $p$-values are $\mathrm{Unif}(0, 1)$ while alternative $p$-values concentrate near $0$, almost all $p_i > \lambda$ (`e.g.,` $\lambda = 0.5$) come from $\mathcal{H}_0$, making $\frac{\#\{p_i > \lambda\}}{1-\lambda}$ a nearly unbiased estimator of $m_0$ (`reliable when` $m \ge 100$ `so variance of` $\hat{\pi}_0$ `is small!`).

---

### 5. Detailed Theory & Structural Properties
1. **Holm–Bonferroni Uniform Dominance:** Holm controls `FWER` $\le \alpha$ under **zero dependence assumptions** (`just like Bonferroni!`), yet rejects every hypothesis Bonferroni rejects *and strictly more* whenever $p_{(1)} \le \alpha/m$ (`because subsequent thresholds` $\frac{\alpha}{m-1}, \frac{\alpha}{m-2}, \dots$ `strictly exceed` $\frac{\alpha}{m}$!). **There is never a valid statistical reason to prefer Bonferroni over Holm–Bonferroni.**
2. **Strong `FWER` vs. Weak `FWER`:** Both Bonferroni and Holm guarantee **strong control**—meaning $\mathrm{FWER} \le \alpha$ holds for *every* configuration of true/false nulls ($0 \le m_0 \le m$), not merely the global null $m_0 = m$.
3. **Adjusted $p$-Values (`Step-Up Monotonicity`):** Every procedure maps raw $p_i$ to adjusted $p_i^{\text{adj}}$ (`reject iff` $p_i^{\text{adj}} \le \alpha$):
   - Holm: $p_{(i)}^{\mathrm{Holm}} = \max_{j \le i} \min\!\left(1,\ (m - j + 1) p_{(j)}\right)$ (`cumulative maximum` ensures step-down consistency).
   - `BH`: $p_{(i)}^{\mathrm{BH}} = \min_{j \ge i} \min\!\left(1,\ \frac{m}{j} p_{(j)}\right)$ (`cumulative minimum from right` ensures step-up consistency!).

---

### 6. Step-by-Step Derivation
**Part A — Proof of Holm–Bonferroni Strong `FWER` Control (`Any Dependence`):**
1. Let $\mathcal{H}_0$ be the set of $m_0 \ge 1$ true nulls (`if` $m_0 = 0$, $V = 0$ `trivially`). Suppose at least one true null is falsely rejected ($V \ge 1$).
2. Let $i^* \in \mathcal{H}_0$ be the **first** true null rejected in the sorted order $p_{(1)} \le \dots \le p_{(m)}$.
3. Because $i^*$ is the *earliest* false rejection, every hypothesis $H_{(1)}, \dots, H_{(i^*-1)}$ rejected before it must belong to the $m - m_0$ false nulls (`alternatives`). Hence $i^* - 1 \le m - m_0 \implies m - i^* + 1 \ge m_0$.
4. For $H_{(i^*)}$ to be rejected by Holm, it must pass its threshold:
   $$p_{(i^*)} \le \frac{\alpha}{m - i^* + 1} \le \frac{\alpha}{m_0}$$
5. Therefore the event $\{V \ge 1\}$ implies $\bigcup_{j \in \mathcal{H}_0} \{p_j \le \alpha / m_0\}$. By Boole's union bound (`no independence required!`):
   $$\mathrm{FWER} = \mathbb{P}(V \ge 1) \le \sum_{j \in \mathcal{H}_0} \mathbb{P}\!\left(p_j \le \frac{\alpha}{m_0}\right) \le m_0 \cdot \frac{\alpha}{m_0} = \alpha$$

**Part B — Proof of Benjamini–Hochberg `FDR` Control (`Independent Case`):**
1. For each true null $i \in \mathcal{H}_0$, define $R_{-i}(p_1, \dots, p_{i-1}, p_{i+1}, \dots, p_m)$ via the leave-one-out procedure: compute the `BH` rejection count $k$ among all $m$ tests when artificially pinning $p_i = 0$ (`call this` $K_i$). Wait: specifically, notice that if $i \in \mathcal{H}_0$ is rejected by `BH` with $R = k$ total rejections, then $p_i \le \frac{k}{m}q$, and replacing $p_i$ with $0$ cannot decrease any larger $p$-value's rank threshold, so $R$ remains $k$ (`i.e., if` $i$ `is rejected`, $R = k \iff k \text{ tests have } p \le \frac{k}{m}q$ `given` $\mathbf{p}_{-i}$)!
2. More rigorously (`Benjamini & Yekutieli, 2001` decomposition):
   $$\mathrm{FDR} = \sum_{i \in \mathcal{H}_0} \mathbb{E}\!\left[\frac{\mathbf{1}_{\{i\text{ rejected}\}}}{R}\right] = \sum_{i \in \mathcal{H}_0} \sum_{k=1}^m \frac{1}{k}\,\mathbb{P}\!\left(p_i \le \frac{k}{m}q,\ R = k\right)$$
3. Let $C_k^{(-i)}$ be the event that *excluding* $p_i$, the remaining $m-1$ $p$-values produce exactly $k - 1$ rejections when tested against thresholds $\frac{2}{m}q, \dots, \frac{m}{m}q$ (`when` $p_i \le \frac{k}{m}q$ `forces` $R = k$ `iff` $C_k^{(-i)}$ `occurs!`).
4. Because $p_i$ is independent of $\mathbf{p}_{-i}$ and $\bigcup_{k=1}^m C_k^{(-i)}$ partitions the space of $\mathbf{p}_{-i}$ (`every realization` $\mathbf{p}_{-i}$ `admits a unique` $k = R(\mathbf{p}_{-i}, p_i=0)$!):
   $$\sum_{k=1}^m \frac{1}{k}\,\mathbb{P}\!\left(p_i \le \frac{k}{m}q,\ C_k^{(-i)}\right) = \sum_{k=1}^m \frac{1}{k}\,\mathbb{P}\!\left(p_i \le \frac{k}{m}q\right)\mathbb{P}\!\left(C_k^{(-i)}\right) \le \sum_{k=1}^m \frac{1}{k}\left(\frac{k}{m}q\right)\mathbb{P}\!\left(C_k^{(-i)}\right) = \frac{q}{m}\sum_{k=1}^m \mathbb{P}\!\left(C_k^{(-i)}\right) = \frac{q}{m}$$
5. Summing over all $i \in \mathcal{H}_0$ (`$m_0$ terms`) gives **$\mathrm{FDR} \le \frac{m_0}{m} q \le q$**!

---

### 7. Intuitive Geometric & Conceptual Explanation
Plot the sorted $p$-values $p_{(k)}$ against normalized rank $k/m$ (`step-up staircase`):
- **Bonferroni** draws a flat horizontal razor blade at $\alpha/m$; **Holm** starts at the same $\alpha/m$ blade and tilts upward slightly (`1/(m-k+1)`) from the *left*, stopping the instant one test misses.
- **Benjamini–Hochberg** draws a diagonal ray $y = q \cdot (k/m)$ from the origin `(0, 0)` to `(m, q)` and searches from the **right** (`largest k first`) to find the *last* point below the ray—tolerating a $5\%$ expected proportion of false discoveries among declared hits so genuine signals aren't drowned!

---

### 8. Worked Numerical Example
Verified on Python `3.14.0` (`seed=906`):
Consider $m = 12$ sorted feature/drift $p$-values at target level $\alpha = q = 0.05$:
$$\mathbf{p} = [0.0004,\ 0.0018,\ 0.0065,\ 0.0110,\ 0.0240,\ 0.0390,\ 0.0480,\ 0.0950,\ 0.2100,\ 0.4400,\ 0.7200,\ 0.8900]$$
1. **Unadjusted ($\le 0.05$):** Rejects **$7$** tests (`p_(1)..p_(7)`).
2. **Bonferroni ($\le 0.05 / 12 = 0.004167$):** Rejects **$2$** tests (`0.0004, 0.0018`).
3. **Holm–Bonferroni:** Step $1$: $0.0004 \le 0.00417$ (`pass`); Step $2$: $0.0018 \le 0.00455$ (`pass`); Step $3$: $0.0065 > \frac{0.05}{10} = 0.0050$ (`stop`) $\implies$ rejects **$2$** tests.
4. **Benjamini–Hochberg (`BH`):** Check thresholds $\frac{i}{12}(0.05)$:
   - $i=4$: $0.0110 \le \frac{4}{12}(0.05) = 0.01667$ (`pass`); $i=5$: $0.0240 > 0.02083$ (`fail`); $i=6..12$ all exceed $\frac{i}{12}(0.05)$ $\implies$ largest passing index is $k^* = 4$, rejecting **$4$** tests (`BH adjusted p-values: [0.0048, 0.0108, 0.0260, 0.0330, 0.0576, ...]`).
5. **Benjamini–Yekutieli (`BY`, $c(12) = \sum_{j=1}^{12} 1/j = 3.1032$):** Divides `BH` thresholds by $3.1032$ $\implies$ rejects **$2$** tests (`conservative under arbitrary dependence`).
6. **Storey's Adaptive $\hat{\pi}_0(\lambda = 0.5)$:** Count $p_i > 0.5$ is $2$ (`0.72, 0.89`), giving $\hat{\pi}_0 = \frac{2}{12(0.5)} = \mathbf{0.3333}$ (`and inflating rejections to 8 — illustrating why Storey's method is unstable on tiny m = 12 and needs m >= 100!`).
7. **Monte Carlo Verification (`2,000` trials, $m = 50$, $m_0 = 40$ true nulls, $10$ true signals with $Z \sim \mathcal{N}(2.8, 1)$):** Empirical Holm `FWER` $= \mathbf{0.0455} \le 0.05$ and empirical `BH` `FDR` $= \mathbf{0.0423} \approx \frac{40}{50}(0.05) = 0.0400$!

---

### 9. Runnable Python Implementation
```python
import numpy as np
import scipy.stats as sp_stats

rng = np.random.default_rng(906)

pvals = np.array([0.0004, 0.0018, 0.0065, 0.0110, 0.0240, 0.0390, 0.0480, 0.0950, 0.2100, 0.4400, 0.7200, 0.8900])
m, q = len(pvals), 0.05
p_sorted = np.sort(pvals)
ranks = np.arange(1, m + 1)

bonf_rej = int(np.sum(pvals <= q / m))
holm_fail = np.where(p_sorted > q / (m - np.arange(m)))[0]
holm_rej = int(holm_fail[0]) if len(holm_fail) else m

bh_adj = sp_stats.false_discovery_control(pvals, method="bh")
by_adj = sp_stats.false_discovery_control(pvals, method="by")
bh_rej = int(np.sum(bh_adj <= q))
by_rej = int(np.sum(by_adj <= q))

pi0_hat = min(1.0, float(np.sum(pvals > 0.5)) / (m * 0.5))
qvals_storey = np.minimum(1.0, np.minimum.accumulate((pi0_hat * m * p_sorted / ranks)[::-1])[::-1])
storey_rej = int(np.sum(qvals_storey <= q))

# Monte Carlo FWER / FDR control check (m=50, m0=40 true nulls, 10 signals)
z_mc = rng.normal(size=(2000, 50))
z_mc[:, 40:] += 2.8
p_mc = 2.0 * sp_stats.norm.sf(np.abs(z_mc))
fwer_holm, fdr_bh = [], []
for row in p_mc:
    idx = np.argsort(row)
    fail = np.where(row[idx] > 0.05 / (50 - np.arange(50)))[0]
    kh = int(fail[0]) if len(fail) else 50
    fwer_holm.append(any(idx[:kh] < 40))
    rej = sp_stats.false_discovery_control(row, method="bh") <= 0.05
    fdr_bh.append(float(np.sum(rej[:40])) / np.sum(rej) if np.any(rej) else 0.0)

print(
    f"Rej: Bonf={bonf_rej}, Holm={holm_rej}, BH={bh_rej}, BY={by_rej}, Storey={storey_rej} | "
    f"MC Holm FWER={np.mean(fwer_holm):.4f}, BH FDR={np.mean(fdr_bh):.4f}"
)
assert bonf_rej == 2 and holm_rej == 2 and bh_rej == 4 and by_rej == 2
assert float(np.mean(fwer_holm)) <= 0.055 and float(np.mean(fdr_bh)) <= 0.045
```

---

### 10. Important Libraries & Ecosystem Notes
- `scipy.stats.false_discovery_control(ps, method='bh' | 'by')` (`added in SciPy 1.11`, present in `1.16.3`): directly computes exact step-up adjusted $p$-values without requiring `statsmodels.stats.multitest.multipletests`.
- Warning: `false_discovery_control` enforces monotonicity across ranks automatically; never multiply raw $p_i$ by $m / \text{rank}_i$ without taking the reverse cumulative minimum!

---

### 11. Computational Complexity
- Sorting $m$ $p$-values plus linear scan (`Holm / BH / BY / Storey`): $\mathcal{O}(m \ln m)$ time and $\mathcal{O}(m)$ space—microseconds even for $m = 10^5$ genomics or feature-drift tests!

---

### 12. Strengths & Weaknesses
- **Strengths:** Holm–Bonferroni strictly dominates Bonferroni under zero extra assumptions (`FWER` safety); `BH` unlocks scalable discovery across hundreds/thousands of features (`FDR` safety).
- **Weaknesses:** Naive `Storey` $\hat{\pi}_0(\lambda)$ exhibits high variance when $m < 50$ (`risking anti-conservatism unless smoothed via Storey–Tibshirani cubic spline or floored`); `BH` can lose control under strong arbitrary negative correlation unless switched to `BY`.

---

### 13. Practical ML / AI Applications
- **Multivariate Feature Drift Monitoring (`Production ML`):** Testing $d = 100$ tabular input columns via `KS` or $\chi^2$ without `BH`/`Holm` triggers false pager alerts on $> 99\%$ of normal batches!
- **Feature Screening, Subgroup Fairness Audits & Hyperparameter Sweep Selection:** Guarding against cherry-picking the best accuracy slice among dozens of demographic or prompt subgroups.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Looping Hypothesis Tests Across Columns Without Multiplicity Adjustment:** Directly produces $1 - (1-\alpha)^m$ false-alarm explosions (`e.g., 10 columns -> 40.1% false alarm rate under pure noise!`).
2. **Applying Storey's $\hat{\pi}_0(\lambda)$ on Small $m$ ($m \le 25$):** When only a handful of nulls exist, counting $p_i > 0.5$ can yield tiny $\hat{\pi}_0$ (`like 0.333` in `### 8.`) and inflate false discoveries (`use BH or Holm when m < 50!`).
3. **Filtering Tests Before Adjusting $m$:** Dropping non-significant columns before passing `pvals` into `false_discovery_control` undercounts $m$ and invalidates both `FWER` and `FDR`.

---

### 15. Cross-Domain Connections
- **Empirical Bayes (`Section 9.10`):** Efron's **local `FDR`** ($\mathrm{fdr}(z) = \pi_0 f_0(z)/f(z)$) gives the exact Bayesian posterior probability that an individual test is null given its test statistic (`Storey, 2003` bridges frequentist $q$-values directly to Bayesian `pFDR`).
- **Sequential & Online `FDR` (`Section 9.12`):** **LORD / SAFFRON** (`Javanmard & Montanari, 2018`) adapt `FDR` control to infinite streams of sequential A/B tests where $m$ is unknown beforehand!

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Knockoff Filters (`Barber & Candès, 2015`)** for exact finite-sample `FDR` control in correlated high-dimensional feature selection, and **Online `e`-BH (`Wang & Ramdas, 2022`)** combining dependent $e$-values into arbitrary-dependence `FDR` control.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L28-L47) loops `stats.ks_2samp` over all numeric columns comparing raw `p_value < p_value_threshold` (`0.05`) without Holm or `BH` correction; [statistical_analyst_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/statistical_analyst_agent.py#L96-L131) runs up to 10 unadjusted `pearsonr`/`ttest_ind` tests against raw `0.05`; [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L19-L25) runs 5 unadjusted `pearsonr` tests; and [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L104-L120) runs unadjusted pairwise Welch $t$-tests across all arms vs. the lowest-ranked arm!
  - **`Proposed / Research Extension`:** Wrap every multi-feature/multi-arm p-value dictionary in DataMate (`DriftDetector`, `StatisticalAnalystAgent`, `TreatmentOptimizationAgent`) with `scipy.stats.false_discovery_control(..., method="bh")` (`for drift/feature screening`) or Holm–Bonferroni (`for clinical/treatment pairwise claims`), reporting both raw `p_value` and `adjusted_p_value` cleanly without changing baseline behavior unless verified in tests.

---

## 9.7 Parametric & Exact Finite-Sample Tests: Student's $t$, Welch's $t$, Pearson's $\chi^2$ & Fisher's Exact Test

### 1. Topic Title & Taxonomy
- **Topic Title:** Parametric & Contingency Tests: Student's $t$-Test, Welch's Unequal-Variance $t$-Test (`Behrens–Fisher`), Pearson's $\chi^2$ Goodness-of-Fit & Independence, and Fisher's Exact Test
- **Hierarchical Taxonomy:** Statistical Intelligence -> Inferential Statistics -> Classical Two-Sample & Contingency Testing
- **Core Relationship:** Contrasts exact finite-sample Gaussian mean tests (`Student` assuming $\sigma_1^2 = \sigma_2^2$ vs. `Welch` remaining calibrated under heteroscedasticity) and categorical contingency tests (`asymptotic Pearson` $\chi^2$ vs. `exact conditional hypergeometric Fisher test` when expected counts are sparse).

---

### 2. Formal Definition
1. **Student's Pooled Two-Sample $t$-Test ($X_1,\dots,X_{n_1} \sim \mathcal{N}(\mu_1, \sigma^2),\ Y_1,\dots,Y_{n_2} \sim \mathcal{N}(\mu_2, \sigma^2)$):**
   $$s_p^2 = \frac{(n_1 - 1)s_1^2 + (n_2 - 1)s_2^2}{n_1 + n_2 - 2}, \qquad T_{\mathrm{Student}} = \frac{\bar{X} - \bar{Y}}{s_p \sqrt{\frac{1}{n_1} + \frac{1}{n_2}}} \stackrel{H_0}{\sim} t_{n_1 + n_2 - 2}$$
2. **Welch's Unequal-Variance $t$-Test (`Welch, 1947`, $\sigma_1^2 \neq \sigma_2^2$ Allowed):**
   $$T_{\mathrm{Welch}} = \frac{\bar{X} - \bar{Y}}{\sqrt{\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}}} \stackrel{H_0}{\approx} t_\nu, \qquad \nu = \frac{\left(\frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}\right)^2}{\frac{(s_1^2/n_1)^2}{n_1 - 1} + \frac{(s_2^2/n_2)^2}{n_2 - 1}}$$
   where $\min(n_1 - 1, n_2 - 1) \le \nu \le n_1 + n_2 - 2$.
3. **Pearson's $\chi^2$ Statistic (`Pearson, 1900`):**
   - **Goodness-of-Fit ($K$ cells, expected $E_k = n p_{0,k}$):** $\chi^2 = \sum_{k=1}^K \frac{(O_k - E_k)^2}{E_k} \xrightarrow{d} \chi^2_{K - 1 - d_{\text{est}}}$.
   - **Contingency Independence ($r \times c$ table, $E_{ij} = \frac{R_i C_j}{N}$):** $\chi^2 = \sum_{i=1}^r \sum_{j=1}^c \frac{(O_{ij} - E_{ij})^2}{E_{ij}} \xrightarrow{d} \chi^2_{(r-1)(c-1)}$.
4. **Fisher's Exact Test ($2 \times 2$ Table with Fixed Marginals $R_1, C_1, N$, `Fisher, 1935`):** Conditional on marginals under $H_0: \text{OR} = 1$, top-left count $A$ follows the **Hypergeometric** PMF:
   $$\mathbb{P}(A = a \mid R_1, C_1, N) = \frac{\binom{C_1}{a}\binom{N - C_1}{R_1 - a}}{\binom{N}{R_1}}$$
   Two-sided exact $p$-value sums $\mathbb{P}(A = a)$ over all tables $a$ having $\mathbb{P}(A = a) \le \mathbb{P}(A = a_{\text{obs}})$.

---

### 3. Historical Background & Motivation
**William Sealy Gosset** (`publishing as "Student"`, `1908`, `DOI: 10.1093/biomet/6.1.1`) revolutionized small-sample industrial quality control at Guinness Brewery by proving that dividing $\bar{X} - \mu$ by random sample standard deviation $s$ yields heavy-tailed $t_{n-1}$ quantiles rather than Gaussian $z$-quantiles. When groups have unequal variances (`Behrens–Fisher problem`), **B. L. Welch** (`1947`, `DOI: 10.1093/biomet/34.1-2.28`) combined **F. E. Satterthwaite's** (`1946`, `DOI: 10.2307/3002019`) moment-matching approximation to derive Welch's $t$-test. For categorical counts, **Karl Pearson** (`1900`, `DOI: 10.1080/14786440009463897`) introduced the $\chi^2$ divergence statistic—though Pearson famously miscounted degrees of freedom in contingency tables until **R. A. Fisher** (`1922`, `1935`, `DOI: 10.1111/j.2397-2335.1935.tb04208.x`) corrected df to $(r-1)(c-1)$ and formulated the exact conditional Hypergeometric test ("Lady Tasting Tea").

---

### 4. Mathematical Foundations
1. **Student's Exact $t$-Derivation (`Cochran's Theorem`, `Chapter 8`):** Under $X_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(\mu, \sigma^2)$, $\bar{X} \perp\!\!\!\perp s^2$, with $\frac{\bar{X}-\mu}{\sigma/\sqrt{n}} \sim \mathcal{N}(0,1)$ independent of $\frac{(n-1)s^2}{\sigma^2} \sim \chi^2_{n-1}$, so their ratio follows exact Student's $t_{n-1}$.
2. **Behrens–Fisher Failure of Pooled $t$:** When $n_1 \neq n_2$ and $\sigma_1^2 \neq \sigma_2^2$, pooled variance $s_p^2 \approx \frac{n_1 \sigma_1^2 + n_2 \sigma_2^2}{n_1 + n_2}$ weights variances **directly** by sample sizes, whereas the true variance of $\bar{X} - \bar{Y}$ weights variances **inversely** ($\frac{\sigma_1^2}{n_1} + \frac{\sigma_2^2}{n_2}$)! If the *smaller* group has the *larger* variance, $s_p^2$ severely underestimates true error and explodes Type I error (`e.g., to > 35%`!).
3. **Cochran's $\chi^2$ Validity Rule:** Asymptotic $\chi^2$ approximation holds reliably when all expected counts $E_{ij} \ge 1$ and at least $80\%$ of cells satisfy $E_{ij} \ge 5$; below that (`sparse rare failures`), use **Fisher's Exact Test** (`or Freeman–Halton / exact permutation`).

---

### 5. Detailed Theory & Structural Properties
1. **Why Welch's $t$ Should Be the Default (`Delacre, Lakens & Leys, 2017`):** When $\sigma_1 = \sigma_2$, Welch's $t$ suffers negligible power loss relative to pooled Student's $t$ (except tiny $n \le 5$), whereas when $\sigma_1 \neq \sigma_2$ and $n_1 \neq n_2$, Student's $t$ becomes catastrophically miscalibrated (`and pre-testing variances with Levene's test inflates conditional Type I error!`).
2. **Pearson $\chi^2$ as Second-Order Expansion of Wilks $G$:** Expanding $2\sum O_k \ln(O_k/E_k)$ in $\delta_k = O_k - E_k$ gives $2\sum (E_k + \delta_k)\!\left(\frac{\delta_k}{E_k} - \frac{\delta_k^2}{2E_k^2} + \dots\right) = \sum \frac{\delta_k^2}{E_k} + \mathcal{O}(n^{-1/2})$ (`since` $\sum \delta_k = 0$!).
3. **Yates' Continuity Correction vs. Fisher's Exact:** Yates' correction subtracts $0.5$ from $|O_{ij} - E_{ij}|$ to mimic Fisher's discrete hypergeometric test, yet over-corrects when marginals are not truly fixed (`unconditional Barnard's test is strictly more powerful than Fisher's conditional test when marginals are random!`).

---

### 6. Step-by-Step Derivation
**Part A — Proof of the Welch–Satterthwaite Effective Degrees of Freedom $\nu$:**
1. Let $V = \frac{s_1^2}{n_1} + \frac{s_2^2}{n_2}$ estimate $\sigma_{\Delta}^2 = \frac{\sigma_1^2}{n_1} + \frac{\sigma_2^2}{n_2}$. Since $(n_i - 1)\frac{s_i^2}{\sigma_i^2} \sim \chi^2_{n_i - 1}$ independently, $\frac{s_i^2}{n_i} = c_i U_i$ where $c_i = \frac{\sigma_i^2}{n_i(n_i - 1)}$ and $U_i \sim \chi^2_{n_i - 1}$.
2. Approximate the positive linear combination $V = c_1 U_1 + c_2 U_2$ by a single scaled chi-square $\kappa\,\chi^2_\nu$ matching the first two moments (`mean and variance`):
   - **Mean matching:** $\mathbb{E}[V] = \frac{\sigma_1^2}{n_1} + \frac{\sigma_2^2}{n_2} = \kappa\,\nu$.
   - **Variance matching** (`using` $\operatorname{Var}(\chi^2_d) = 2d$): $\operatorname{Var}(V) = 2\frac{(\sigma_1^2/n_1)^2}{n_1 - 1} + 2\frac{(\sigma_2^2/n_2)^2}{n_2 - 1} = 2\kappa^2\nu$.
3. Divide $(\mathbb{E}[V])^2 = \kappa^2 \nu^2$ by $\frac{1}{2}\operatorname{Var}(V) = \kappa^2 \nu$ to eliminate $\kappa$:
   $$\nu = \frac{(\mathbb{E}[V])^2}{\frac{1}{2}\operatorname{Var}(V)} = \frac{\left(\frac{\sigma_1^2}{n_1} + \frac{\sigma_2^2}{n_2}\right)^2}{\frac{(\sigma_1^2/n_1)^2}{n_1 - 1} + \frac{(\sigma_2^2/n_2)^2}{n_2 - 1}}$$
4. Substituting sample variances $s_1^2, s_2^2$ yields the exact Welch–Satterthwaite $\nu$!

**Part B — Proof of Fisher's Exact Hypergeometric Distribution Under $H_0$:**
1. Consider two independent Binomial columns $A \sim \mathrm{Bin}(C_1, p_1)$ and $B \sim \mathrm{Bin}(C_2, p_2)$ with total successes $R_1 = A + B$ and $N = C_1 + C_2$.
2. Under $H_0: p_1 = p_2 = p$, the marginal sum $R_1 \sim \mathrm{Bin}(N, p)$.
3. Compute the conditional probability $\mathbb{P}(A = a \mid R_1 = r_1)$ via Bayes' rule:
   $$\mathbb{P}(A = a \mid A + B = r_1) = \frac{\mathbb{P}(A=a)\mathbb{P}(B=r_1-a)}{\mathbb{P}(A+B=r_1)} = \frac{\binom{C_1}{a}p^a(1-p)^{C_1-a}\binom{N-C_1}{r_1-a}p^{r_1-a}(1-p)^{N-C_1-r_1+a}}{\binom{N}{r_1}p^{r_1}(1-p)^{N-r_1}} = \frac{\binom{C_1}{a}\binom{N-C_1}{r_1-a}}{\binom{N}{r_1}}$$
   Notice the unknown nuisance parameter $p$ **cancels out completely**, leaving an exact parameter-free null test!

---

### 7. Intuitive Geometric & Conceptual Explanation
Student's $t$ assumes both groups come from two identical-width noise bells and pools their spreads into one shared ruler—if a small noisy pilot arm ($n_1=10$) is pooled with a huge quiet arm ($n_2=50$), the quiet arm dominates the pooled ruler, tricking Student's $t$ into shouting "$p < 0.05$!" over small-sample noise! Welch builds the ruler directly from each arm's actual error variance $s_1^2/n_1 + s_2^2/n_2$ and shrinks the effective degrees of freedom toward the smaller/noisier arm. For $2 \times 2$ counts, Pearson $\chi^2$ smooths discrete integers onto a continuous parabola; when cell counts fall below $5$, Fisher's Exact counts all discrete card-shuffling assignments (`Hypergeometric`) directly.

---

### 8. Worked Numerical Example
Verified on Python `3.14.0` (`seed=907`):
1. **Student's $t$ vs. Welch's $t$ on Asymmetric Arrays (`g_ctrl` $n_1=10, \bar{x}_1=10.05, s_1^2=0.0917$; `g_trt` $n_2=15, \bar{x}_2=11.5933, s_2^2=8.8764$):**
   - **Welch's $t$:** $t = \frac{10.05 - 11.5933}{\sqrt{0.0917/10 + 8.8764/15}} = \mathbf{-1.9909}$, effective $\nu = \mathbf{14.43}$, two-sided **$p = 0.0658$** (`near-exact match to scipy.stats.ttest_ind(..., equal_var=False)`).
   - **Student's pooled $t$:** $t = \mathbf{-1.6210}$, $\mathrm{df} = 23$, **$p = 0.1187$**.
   - **Null Heteroscedastic Simulation (`3,000` trials, $\mu_1=\mu_2=0$, $n_1=10, \sigma_1=5$ vs. $n_2=50, \sigma_2=1$):**
     - **Student's pooled $t$ (`equal_var=True`):** Empirical Type I error explodes to **$35.4\%$** (`7x` nominal $\alpha = 0.05$!).
     - **Welch's $t$ (`equal_var=False`):** Empirical Type I error stays exact at **$5.0\%$**!
2. **Sparse $2 \times 2$ Hallucination Contingency Table (`[[4, 1], [1, 14]]`, $N = 20$, expected counts `[1.25, 3.75; 3.75, 11.25]` — 3 of 4 cells $< 5$!):**
   - **Uncorrected Pearson $\chi^2$:** $\chi^2 = \mathbf{10.7556}$ (`p = 0.0010` — severely anti-conservative on sparse cells!).
   - **Yates-corrected $\chi^2$:** $\chi^2_{\mathrm{Yates}} = \mathbf{7.2000}$ (`p = 0.0073`).
   - **Fisher's Exact Hypergeometric Test:** Odds ratio $= \mathbf{56.0}$, exact two-sided **$p = 0.0049$** (`almost 5x larger than uncorrected Pearson!` `0.0049 vs 0.0010`).

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
import scipy.stats as sp_stats

rng = np.random.default_rng(907)

# 1. Exact manual Welch t vs scipy.stats.ttest_ind(..., equal_var=False)
g1 = np.array([9.8, 10.2, 10.5, 9.6, 10.1, 10.3, 9.9, 10.4, 9.7, 10.0])
g2 = np.array([12.5, 8.1, 15.0, 11.2, 6.9, 14.3, 10.4, 13.8, 7.5, 16.2, 11.8, 9.4, 13.1, 8.8, 14.9])
n1, n2 = len(g1), len(g2)
v1, v2 = float(np.var(g1, ddof=1)), float(np.var(g2, ddof=1))
t_w = (float(np.mean(g1)) - float(np.mean(g2))) / math.sqrt(v1 / n1 + v2 / n2)
df_w = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
p_w = 2.0 * float(sp_stats.t.sf(abs(t_w), df=df_w))
res_w = sp_stats.ttest_ind(g1, g2, equal_var=False)

# 2. Heteroscedastic null simulation: n1=10 (sd=5) vs n2=50 (sd=1)
x1 = rng.normal(0.0, 5.0, size=(3000, 10))
x2 = rng.normal(0.0, 1.0, size=(3000, 50))
_, p_stud_sim = sp_stats.ttest_ind(x1, x2, axis=1, equal_var=True)
_, p_welch_sim = sp_stats.ttest_ind(x1, x2, axis=1, equal_var=False)
fpr_stud, fpr_welch = float(np.mean(p_stud_sim < 0.05)), float(np.mean(p_welch_sim < 0.05))

# 3. Sparse 2x2 table: Pearson chi2 vs Yates vs Fisher Exact
tab = np.array([[4, 1], [1, 14]])
chi2_u, p_chi2_u, _, _ = sp_stats.chi2_contingency(tab, correction=False)
chi2_y, p_chi2_y, _, _ = sp_stats.chi2_contingency(tab, correction=True)
odds_r, p_fish = sp_stats.fisher_exact(tab, alternative="two-sided")

print(
    f"Welch t={t_w:.4f}, df={df_w:.2f}, p={p_w:.4f} | "
    f"Null FPR: Student={fpr_stud:.3f} vs Welch={fpr_welch:.3f} | "
    f"2x2 p: Pearson={p_chi2_u:.4f}, Yates={p_chi2_y:.4f}, Fisher={p_fish:.4f}"
)
assert math.isclose(t_w, float(res_w.statistic), abs_tol=1e-10) and math.isclose(df_w, float(res_w.df), abs_tol=1e-10)
assert fpr_stud > 0.25 and abs(fpr_welch - 0.05) < 0.015
```

---

### 10. Important Libraries & Ecosystem Notes
- `scipy.stats.ttest_ind(a, b, equal_var=True)` (`SciPy's historical default is equal_var=True`!): **always explicitly pass `equal_var=False`** unless exact variance equality is structurally guaranteed (`and note alternative='less'/'greater' for one-sided tests`).
- `scipy.stats.chi2_contingency(table, correction=True)` applies Yates' correction *only* on $2 \times 2$ tables by default (`pass correction=False` when comparing large tables or switch directly to `scipy.stats.fisher_exact` when any expected count $< 5$).

---

### 11. Computational Complexity
- Two-sample Welch $t$: $\mathcal{O}(n_1 + n_2)$ single-pass mean/variance sums.
- Pearson $\chi^2$ on $r \times c$: $\mathcal{O}(rc)$; Fisher's Exact on $2 \times 2$: $\mathcal{O}(\min(R_1, C_1))$ hypergeometric terms (`for general r x c tables, exact enumeration is exponential—use Monte Carlo permutation or scipy.stats.barnard_exact / boschloo_exact for 2x2`).

---

### 12. Strengths & Weaknesses
- **Strengths:** Welch's $t$ handles unequal variances effortlessly and remains robust to moderate non-normality via CLT; Fisher's exact delivers guaranteed finite-sample Type I error control for small $2 \times 2$ counts.
- **Weaknesses:** Both Student and Welch $t$-tests can lose heavy-tail power (`e.g., Cauchy or skewed latency tails—prefer Mann–Whitney / permutation / trimmed Yuen's t in Chapter 10`); Fisher's exact is slightly conservative when marginals are unfixed (`Boschloo's test dominates Fisher's conditional test for randomized A/B rates`).

---

### 13. Practical ML / AI Applications
- **Prompt & Agent Latency / Quality Comparisons:** Latency distributions often differ sharply in variance between cached vs. tool-calling LLM arms (`making Welch's t or non-parametric Mann–Whitney essential over pooled Student's t`).
- **Safety Failure & Hallucination Contingency Audits:** Rare RAG citation errors (`e.g., 2/50 vs 9/50`) violate Cochran's $E_{ij} \ge 5$ rule, making Fisher's Exact mandatory over Pearson $\chi^2$.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Leaving `equal_var=True` in `scipy.stats.ttest_ind`:** Silently activates Student's pooled $t$-test (`inflating FPR from 5% to 35% when the smaller group has larger variance!`).
2. **Pre-Screening Variance Equality with Levene/F-Test Before Choosing Student vs. Welch:** Conditional two-stage testing distorts overall Type I error (`always default directly to Welch's t`).
3. **Using Pearson's $\chi^2$ on Small-Count Contingency Tables ($E_{ij} < 5$):** Produces overly small $p$-values (`0.0010 vs exact 0.0049`).

---

### 15. Cross-Domain Connections
- **Multiple Testing (`Section 9.6`):** Pairwise Welch tests across $K > 2$ groups require Holm/`BH` correction (`or one-way Welch ANOVA / Games–Howell post-hoc, Chapter 10`).
- **Non-Parametric Alternatives (`Chapter 10`):** When outliers or heavy skew break sample means, **Yuen's trimmed $t$-test**, **Wilcoxon–Mann–Whitney**, and **Exact Permutation Tests** generalize these comparisons.

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Boschloo's Unconditional Exact $2 \times 2$ Test** (`strictly more powerful than Fisher's Exact for A/B binomial proportions`) and **Bootstrap-$t$ / Studentized Permutation Tests** guaranteeing second-order asymptotic refinement under skewness.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** Both [statistical_analyst_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/statistical_analyst_agent.py#L121) and [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L108) correctly specify `stats.ttest_ind(..., equal_var=False)` (`Welch's t-test!`), yet [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L85-L86) still builds normal `1.96 * se` Wald intervals instead of exact $t_{n-1, 0.975} \cdot \mathrm{SE}$ intervals (`under-covering when patient arm count n < 30!`), and neither agent provides $\chi^2$/Fisher's exact tests for categorical targets (`statistical_analyst_agent.py` lines 113–130 only handle 2-class numeric features).
  - **`Proposed / Research Extension`:** Replace `1.96 * se` with `scipy.stats.t.ppf(0.975, df=n-1) * se` in [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L85-L86) (`and log Welch effective df` $\nu$), and add `chi2_contingency` with automatic `fisher_exact` fallback (`when any E_ij < 5`) for categorical feature-vs-target testing in [statistical_analyst_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/statistical_analyst_agent.py#L86-L131).

---

## 9.8 Bayesian Inference Paradigm: Priors, Conjugacy, Jeffreys/Reference Priors, Posterior Predictive & Bernstein–von Mises

### 1. Topic Title & Taxonomy
- **Topic Title:** The Bayesian Inference Paradigm: Bayes' Theorem on Parameters, Exponential-Family Conjugacy, Jeffreys & Reference Priors, Posterior Predictive Distribution & Bernstein–von Mises Theorem
- **Hierarchical Taxonomy:** Statistical Intelligence -> Inferential Statistics -> Bayesian Foundations & Asymptotics
- **Core Relationship:** Updates prior uncertainty $\pi(\theta)$ via likelihood $p(\mathcal{D} \mid \theta)$ into exact posterior $p(\theta \mid \mathcal{D})$, marginalizes parameter uncertainty into posterior predictive distributions $p(\tilde{x} \mid \mathcal{D})$, enforces coordinate invariance via Jeffreys' prior $\pi_J(\theta) \propto \sqrt{\det\mathcal{I}(\theta)}$, and proves frequentist–Bayesian convergence under Bernstein–von Mises.

---

### 2. Formal Definition
Given parameter $\theta \in \Theta$, prior density $\pi(\theta)$, and data likelihood $p(\mathcal{D} \mid \theta) = \prod_{i=1}^n f(x_i \mid \theta)$:
1. **Posterior Distribution & Marginal Likelihood (`Evidence`):**
   $$p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta)\,\pi(\theta)}{p(\mathcal{D})}, \qquad p(\mathcal{D}) = \int_\Theta p(\mathcal{D} \mid \theta)\,\pi(\theta)\,\mathrm{d}\theta$$
2. **Posterior Predictive Distribution (`Integrates Over Parameter Uncertainty`):**
   $$p(\tilde{x} \mid \mathcal{D}) = \int_\Theta f(\tilde{x} \mid \theta)\,p(\theta \mid \mathcal{D})\,\mathrm{d}\theta$$
3. **Exponential-Family Conjugate Prior (`Diaconis & Ylvisaker, 1979`):** For $f(x \mid \boldsymbol{\eta}) = h(x)\exp(\boldsymbol{\eta}^\top \mathbf{T}(x) - A(\boldsymbol{\eta}))$, the conjugate family is $\pi(\boldsymbol{\eta} \mid \boldsymbol{\chi}_0, \nu_0) \propto \exp(\boldsymbol{\eta}^\top \boldsymbol{\chi}_0 - \nu_0 A(\boldsymbol{\eta}))$, updating algebraically via $(\boldsymbol{\chi}_n, \nu_n) = (\boldsymbol{\chi}_0 + \sum_{i=1}^n \mathbf{T}(x_i),\ \nu_0 + n)$!
   - **Canonical Conjugates:** Beta–Binomial ($\mathrm{Beta}(\alpha+k, \beta+n-k)$), Dirichlet–Multinomial ($\mathrm{Dir}(\boldsymbol{\alpha}+\mathbf{c})$), Gamma–Poisson ($\mathrm{Gamma}(\alpha+\sum x_i, \beta+n)$), Normal–Normal ($\tau_n^{-2} = \tau_0^{-2} + n\sigma^{-2},\ \mu_n = \tau_n^2(\tau_0^{-2}\mu_0 + n\sigma^{-2}\bar{x})$).
4. **Jeffreys Invariant Prior (`Jeffreys, 1946`):**
   $$\pi_J(\theta) \propto \sqrt{\det \mathcal{I}_1(\theta)}$$
5. **Bernstein–von Mises (`BvM`) Theorem (`van der Vaart, 1998`):** Under regularity conditions, if prior density $\pi$ is continuous and strictly positive in a neighborhood of $\theta_0$, then in Total Variation (`TV`) distance:
   $$\left\|P(\cdot \mid X_1, \dots, X_n) - \mathcal{N}\!\left(\hat{\theta}_{\mathrm{MLE}},\ \mathcal{I}_n(\theta_0)^{-1}\right)\right\|_{\mathrm{TV}} \xrightarrow{P_{\theta_0}} 0 \qquad (\text{at rate } \mathcal{O}_p(n^{-1/2}))$$

---

### 3. Historical Background & Motivation
From **Thomas Bayes** and **Pierre-Simon Laplace** ("Principle of Insufficient Reason"), Bayesian updating treated unknown parameters as random variables updated coherently by probability axioms (**Bruno de Finetti** and **L. J. Savage**). To address criticism over subjective or coordinate-dependent flat priors (`a uniform prior on p implies a non-uniform prior on p^2 or logit(p)!`), **Harold Jeffreys** (`1946`, `DOI: 10.1098/rspa.1946.0056`) used Fisher information volume elements to construct reparameterization-invariant priors, later extended to high dimensions by **José Bernardo's Reference Priors** maximizing mutual information $I(\theta; \mathcal{D})$. **Lucien Le Cam** and **van der Vaart** (`1998`, `ISBN: 978-0521784504`) sealed the asymptotic reconciliation via **Bernstein–von Mises**, proving frequentist confidence intervals and Bayesian credible intervals coincide asymptotically in regular finite-dimensional models (`Gelman et al., 2013`, `ISBN: 978-1439840955`).

---

### 4. Mathematical Foundations
1. **Coherence & Dutch Book Theorem (`Ramsey, de Finetti`):** Updating beliefs via Bayes' rule is the *unique* updating rule immune to sure-loss betting portfolios ("Dutch Books").
2. **Sufficient-Statistic Compression Under Conjugacy:** Notice conjugate updates depend on $\mathcal{D}$ **strictly** through $(\sum \mathbf{T}(x_i), n)$, enabling exact $O(1)$-memory online Bayesian streaming!
3. **Failure Conditions of Bernstein–von Mises (`When Priors Never Wash Out!`):**
   - **Zero Prior Support:** If $\pi(\theta_0) = 0$ (`Cromwell's Rule violation!`), the posterior can never reach $\theta_0$ regardless of $n \to \infty$.
   - **Infinite-Dimensional / Nonparametric Models (`van der Vaart, 1998`):** In infinite-dimensional spaces (`Gaussian processes, splines, Dirichlet processes`), Freedman-type counterexamples show `BvM` can fail, allowing poorly chosen priors to break frequentist coverage forever!
   - **Singular / Unidentifiable Models (`Watanabe, 2010`):** Deep neural networks and mixtures violate positive-definite $\mathcal{I}(\theta_0)$, yielding non-Gaussian posteriors even as $n \to \infty$.

---

### 5. Detailed Theory & Structural Properties
1. **Posterior Mean as Shrinkage Interpolation:** In every exponential-family conjugate model with prior pseudo-count $\nu_0$ and prior expectation $\mu_0 = \mathbb{E}[\mu(\theta)]$, the posterior expectation is an exact convex combination:
   $$\mathbb{E}[\mu \mid \mathcal{D}] = \frac{\nu_0}{\nu_0 + n}\mu_0 + \frac{n}{\nu_0 + n}\bar{T}_n$$
   (`e.g., Beta` $\frac{\alpha_0 + k}{\alpha_0 + \beta_0 + n}$: `Bayesian inference acts as automatic finite-sample L2/pseudo-count regularization!`).
2. **Jeffreys Prior Multidimensional Caveat:** While $\pi_J(\theta) \propto \sqrt{\mathcal{I}(\theta)}$ yields excellent 1D non-informative priors (`Beta(0.5, 0.5)` for Bernoulli, $\propto 1/\sigma$ for Normal scale), in $p \ge 2$ dimensions the joint Jeffreys prior can violate **marginalization paradoxes** (`e.g., Neyman–Scott` $\sigma$ estimate with $n$ means!), motivating Bernardo–Berger **Reference Priors** (`ordered by parameter-of-interest vs nuisance`) or **Weakly Informative Priors** (`Gelman et al., 2013`).
3. **Posterior Predictive Sharpness vs. Plug-In Overconfidence:** A frequentist plug-in predictor $f(\tilde{x} \mid \hat{\theta}_{\mathrm{MLE}})$ ignores parameter uncertainty $\operatorname{Var}(\theta \mid \mathcal{D})$, producing overly narrow intervals (`e.g., Gaussian predictive variance is` $\sigma^2 + \tau_n^2 > \sigma^2$); posterior predictive integration adds exact epistemic variance via the Law of Total Variance: $\operatorname{Var}(\tilde{X} \mid \mathcal{D}) = \mathbb{E}[\operatorname{Var}(\tilde{X}\mid\theta)\mid\mathcal{D}] + \operatorname{Var}(\mathbb{E}[\tilde{X}\mid\theta]\mid\mathcal{D})$!

---

### 6. Step-by-Step Derivation
**Part A — Proof of Reparameterization Invariance of Jeffreys' Prior ($\theta \leftrightarrow \phi = h(\theta)$, Smooth Bijection):**
1. Under change of variables $\theta = g(\phi)$ with Jacobian matrix $\mathbf{J}(\phi) = \frac{\partial \theta}{\partial \phi}$ (`scalar` $|g'(\phi)|$ `in 1D`), transform the log-likelihood score by the chain rule:
   $$\nabla_\phi \ln f(x \mid g(\phi)) = \mathbf{J}(\phi)^\top \nabla_\theta \ln f(x \mid \theta)$$
2. Compute the transformed Fisher information matrix $\mathcal{I}_\phi(\phi)$:
   $$\mathcal{I}_\phi(\phi) = \mathbb{E}\!\left[\mathbf{J}(\phi)^\top \nabla_\theta \ell \left(\nabla_\theta \ell\right)^\top \mathbf{J}(\phi)\right] = \mathbf{J}(\phi)^\top \mathcal{I}_\theta(g(\phi))\,\mathbf{J}(\phi)$$
3. Take determinants and square roots:
   $$\sqrt{\det \mathcal{I}_\phi(\phi)} = \sqrt{(\det \mathbf{J}(\phi))^2 \det \mathcal{I}_\theta(g(\phi))} = \left|\det \frac{\partial \theta}{\partial \phi}\right|\sqrt{\det \mathcal{I}_\theta(\theta)}$$
4. Compare with the change-of-variables rule for probability densities: $\pi_\phi(\phi) = \pi_\theta(g(\phi))\left|\det \frac{\partial \theta}{\partial \phi}\right|$! Setting $\pi_\theta(\theta) \propto \sqrt{\det\mathcal{I}_\theta(\theta)}$ automatically satisfies $\pi_\phi(\phi) \propto \sqrt{\det\mathcal{I}_\phi(\phi)}$—guaranteeing identical posterior probabilities on any measurable event regardless of parameterization!

**Part B — Derivation of Bernoulli Jeffreys Prior & Exact Beta–Binomial Posterior Predictive:**
1. For $X \sim \mathrm{Bernoulli}(p)$, $\ell(p) = x\ln p + (1-x)\ln(1-p) \implies \mathcal{I}_1(p) = -\mathbb{E}\!\left[-\frac{x}{p^2} - \frac{1-x}{(1-p)^2}\right] = \frac{1}{p(1-p)}$.
2. Thus $\pi_J(p) \propto \mathcal{I}_1(p)^{1/2} = p^{-1/2}(1-p)^{-1/2}$, whose normalized density is **$\mathrm{Beta}(1/2, 1/2)$**!
3. Given $k$ successes in $n$ trials under $\mathrm{Beta}(\alpha_0, \beta_0)$, posterior is $\mathrm{Beta}(\alpha_n, \beta_n)$ with $\alpha_n = \alpha_0 + k$, $\beta_n = \beta_0 + n - k$. For $m$ future trials $\tilde{Y} \mid p \sim \mathrm{Bin}(m, p)$, integrate $p$ out analytically using Beta normalizing constants $\mathrm{B}(\cdot, \cdot)$:
   $$P(\tilde{Y} = y \mid \mathcal{D}) = \int_0^1 \binom{m}{y} p^y (1-p)^{m-y} \frac{p^{\alpha_n-1}(1-p)^{\beta_n-1}}{\mathrm{B}(\alpha_n, \beta_n)}\,\mathrm{d}p = \binom{m}{y}\frac{\mathrm{B}(\alpha_n + y,\ \beta_n + m - y)}{\mathrm{B}(\alpha_n, \beta_n)}$$
   recovering the exact **Beta–Binomial** posterior predictive distribution!

---

### 7. Intuitive Geometric & Conceptual Explanation
Updating Bayes' rule multiplies prior hills by data likelihood waves: with little data, the prior gently guides estimates away from absurd extremes (`0/3` isn't $0\%$ true failure rate!); as data accumulate ($n \to \infty$), the likelihood peak narrows at rate $1/\sqrt{n}$ and acts like a magnifying glass zooming into a tiny patch around $\theta_0$ where any smooth prior looks flat (`constants cancel!`), turning the posterior into a clean frequentist Gaussian bell (`Bernstein–von Mises`). Jeffreys' prior lays down a **rubber ruler** stretched inversely with local discriminability $\sqrt{\mathcal{I}(\theta)}$, so stretching or logging parameters never alters the ruler's tick counts!

---

### 8. Worked Numerical Example
Verified on Python `3.14.0` (`seed=908`):
1. **Beta–Binomial Conjugacy & Predictive Check ($k = 14$ grounded responses out of $n = 20$ queries, $\hat{p}_{\mathrm{MLE}} = 0.7000$):**
   - **Uniform prior $\mathrm{Beta}(1, 1)$:** Posterior $\mathrm{Beta}(15, 7)$, mean $= \mathbf{0.6818}$, var $= 0.0094$, future $m=5$ predictive $\mathbb{P}(\tilde{Y} \ge 4 \mid \mathcal{D}) = \mathbf{0.5024}$.
   - **Jeffreys prior $\mathrm{Beta}(0.5, 0.5)$:** Posterior $\mathrm{Beta}(14.5, 6.5)$, mean $= \mathbf{0.6905}$, var $= 0.0097$, $\mathbb{P}(\tilde{Y} \ge 4 \mid \mathcal{D}) = \mathbf{0.5191}$.
   - **Informative prior $\mathrm{Beta}(4, 2)$ (`prior mean 0.667`):** Posterior $\mathrm{Beta}(18, 8)$, mean $= \mathbf{0.6923}$, var $= 0.0079$, $\mathbb{P}(\tilde{Y} \ge 4 \mid \mathcal{D}) = \mathbf{0.5208}$.
2. **Jeffreys Invariance Verification ($p = 0.25$ vs. log-odds $\phi = \ln\frac{p}{1-p}$):**
   - $\mathcal{I}(p) = \frac{1}{0.25 \times 0.75} = 5.3333$, $|\mathrm{d}p/\mathrm{d}\phi| = p(1-p) = 0.1875$, giving $\sqrt{\mathcal{I}(\phi)} = \sqrt{5.3333} \times 0.1875 = \mathbf{0.433013}$ identically!
3. **Bernstein–von Mises Convergence (`Strong prior` $\mathrm{Beta}(10, 2)$, true $p_0 = 0.60$, Total Variation distance to $\mathcal{N}(\hat{p}_{\mathrm{MLE}}, \mathcal{I}_n(\hat{p})^{-1})$):**
   - $n = 20$: $\mathrm{TV} = \mathbf{0.3762}$
   - $n = 200$: $\mathrm{TV} = \mathbf{0.1581}$
   - $n = 2,000$: $\mathrm{TV} = \mathbf{0.0520}$
   - $n = 20,000$: $\mathrm{TV} = \mathbf{0.0165}$ (`decays cleanly by ~sqrt(10) = 3.16x per 10x sample jump!`).

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
import scipy.stats as sp_stats

# 1. Beta-Binomial conjugacy & posterior predictive across three priors (k=14, n=20)
k_obs, n_obs = 14, 20
priors = {"Uniform": (1.0, 1.0), "Jeffreys": (0.5, 0.5), "Informative": (4.0, 2.0)}
for name, (a0, b0) in priors.items():
    an, bn = a0 + k_obs, b0 + (n_obs - k_obs)
    mean_post = an / (an + bn)
    pred_ge4 = float(sp_stats.betabinom.sf(3, 5, an, bn))
    print(f"{name:11s}: Beta({an:.1f},{bn:.1f}) mean={mean_post:.4f}, P(Y~>=4|D)={pred_ge4:.4f}")

# 2. Jeffreys Jacobian invariance check: p -> logit(p) = phi
p_chk = 0.25
I_p = 1.0 / (p_chk * (1.0 - p_chk))
dp_dphi = p_chk * (1.0 - p_chk)
assert math.isclose(math.sqrt(I_p * (dp_dphi ** 2)), math.sqrt(I_p) * dp_dphi, abs_tol=1e-12)

# 3. Bernstein-von Mises TV convergence at p0=0.60 under strong prior Beta(10, 2)
grid = np.linspace(1e-4, 1.0 - 1e-4, 20000)
dx = grid[1] - grid[0]
tv_vals = []
for n_b in [20, 200, 2000, 20000]:
    k_b = int(round(0.60 * n_b))
    p_mle = k_b / n_b
    se_b = math.sqrt(p_mle * (1.0 - p_mle) / n_b)
    tv = 0.5 * float(np.sum(np.abs(sp_stats.beta.pdf(grid, 10.0 + k_b, 2.0 + n_b - k_b) - sp_stats.norm.pdf(grid, p_mle, se_b))) * dx)
    tv_vals.append(tv)

print("BvM TV(n=20,200,2000,20000):", [round(v, 4) for v in tv_vals])
assert tv_vals[0] > tv_vals[1] > tv_vals[2] > tv_vals[3] and tv_vals[3] < 0.02
```

---

### 10. Important Libraries & Ecosystem Notes
- `scipy.stats.betabinom(n, a, b)` implements the exact Beta–Binomial posterior predictive PMF, CDF, and survival function (`sf`) directly without requiring MCMC or numerical integration.
- In log-posterior computations (`e.g., MCMC / optimization`), always evaluate `dist.logpdf(theta)` rather than `np.log(dist.pdf(theta))` to prevent underflow to `-inf` on tail evaluations.

---

### 11. Computational Complexity
- Conjugate updating (`Beta, Dirichlet, Gamma, Normal–Inverse-Wishart`): $\mathcal{O}(1)$ per data batch (`closed-form sufficient statistic addition`).
- Non-conjugate Bayesian updating requires Laplace quadratic approximation ($\mathcal{O}(p^3)$), Variational Inference, or MCMC (`Section 9.11`).

---

### 12. Strengths & Weaknesses
- **Strengths:** Exact coherent uncertainty quantification at *any* small $n$ (`no asymptotics needed`), automatic shrinkage preventing extreme `0/1` probabilities, and natural predictive uncertainty propagation.
- **Weaknesses:** Requires explicit prior modeling (`improper flat priors can yield improper posteriors whose integral diverges!`); marginal evidence $p(\mathcal{D})$ becomes an intractable high-dimensional integral outside conjugate models (`motivating Section 9.11`).

---

### 13. Practical ML / AI Applications
- **Thompson Sampling for Contextual Bandits & LLM Prompt Routing (`Chapter 26–28`):** Sampling $\tilde{p}_a \sim \mathrm{Beta}(\alpha_a, \beta_a)$ from conjugate posteriors achieves provably near-optimal exploration–exploitation balance.
- **Bayesian Laplace-Smoothed Classifiers & Calibration:** Adding pseudo-counts (`GaussianNB`, Dirichlet smoothing) prevents catastrophic $-\infty$ log-loss on unseen test tokens or categories.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Treating a Flat Prior on $\theta$ as "Uninformative" on Nonlinear $g(\theta)$:** Setting $\pi(\sigma^2) \propto 1$ vs. $\pi(\ln\sigma) \propto 1$ (`Jeffreys`) produces vastly different small-sample variance posteriors (`Gelman, 2006`).
2. **Assigning Hard Zero Prior Mass (`\pi(\theta) = 0`) Over Valid Hypotheses (`Cromwell's Rule`):** Zero prior probability guarantees zero posterior probability forever, even under overwhelming contradictory evidence.
3. **Ignoring Epistemic Variance in Predictions:** Plugging posterior mean $\hat{p}_{\mathrm{post}}$ into Binomial($m, \hat{p}_{\mathrm{post}}$) yields narrower intervals than the true Beta–Binomial posterior predictive!

---

### 15. Cross-Domain Connections
- **Information Theory (`Chapter 5, Section 5.10`):** Maximizing Bayes' rule is equivalent to minimizing KL divergence plus expected NLL (`Zellner's optimal information processing theorem`).
- **Model Selection & Shrinkage (`Sections 9.9–9.10`):** Marginal likelihood $p(\mathcal{D})$ drives Bayes Factors and Empirical Bayes hyperparameter learning.

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **PAC-Bayes Generalization Bounds** (`bounding out-of-sample risk via` $\mathrm{KL}(Q \| P)$) and **Generalized / Safe Bayesian Inference (`Grünwald, 2012`)** powering down the likelihood $\mathcal{L}(\theta)^\eta$ ($\eta < 1$) to protect against misspecification where standard `BvM` fails.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L98-L101) includes `GaussianNB` (`with var_smoothing`), while [reranker.py](file:///C:/Users/TONY/Downloads/DataMate/backend/retrieval/reranker.py#L28-L45) outputs deterministic point cross-encoder logits and [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L49-L63) relies on an uncalibrated `mean_conf < 0.6` concept-drift rule (`flagged by AGENTS.md Section 13–14`).
  - **`Proposed / Research Extension`:** Track a streaming **Beta–Binomial posterior** (`starting from Jeffreys Beta(0.5, 0.5)`) over binary grounding/pass flags in DataMate's [evaluation.py](file:///C:/Users/TONY/Downloads/DataMate/backend/intelligence/evaluation.py#L78-L87) and [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L49-L63), outputting calibrated Beta–Binomial posterior predictive intervals for the next evaluation batch rather than an uncalibrated `0.6` mean-confidence cutoff.

---

## 9.9 Bayesian Credible Intervals, Bayes Factors & Information Criteria (`AIC`, `BIC`, `WAIC`, `LOO-CV`)

### 1. Topic Title & Taxonomy
- **Topic Title:** Bayesian Credible Intervals (`ET` vs. `HPD`), Marginal Likelihood & Bayes Factors (`Savage–Dickey` & `Lindley's Paradox`), and Predictive Information Criteria (`AIC`, `BIC`, `WAIC`, `PSIS-LOO-CV`)
- **Hierarchical Taxonomy:** Statistical Intelligence -> Inferential Statistics -> Bayesian Decision & Model Comparison
- **Core Relationship:** Contrasts Bayesian posterior probability intervals (`HPD` shortest-width vs. quantile `ET`) against frequentist coverage, quantifies hypothesis evidence ratios via marginal likelihood Bayes Factors (`and their Savage–Dickey shortcut`), and unifies out-of-sample predictive model selection from asymptotic `AIC`/`BIC` to fully Bayesian `WAIC` and `LOO-CV`.

---

### 2. Formal Definition
1. **Equal-Tailed (`ET`) vs. Highest Posterior Density (`HPD`) $1-\alpha$ Credible Intervals:**
   - **Equal-Tailed:** $[q_{\alpha/2}, q_{1-\alpha/2}]$ where $\mathbb{P}(\theta < q_{\alpha/2} \mid \mathcal{D}) = \mathbb{P}(\theta > q_{1-\alpha/2} \mid \mathcal{D}) = \alpha/2$.
   - **Highest Posterior Density (`HPD`):** $C_{\mathrm{HPD}} = \{\theta \in \Theta : p(\theta \mid \mathcal{D}) \ge c_\alpha\}$ where $c_\alpha$ is chosen so $\mathbb{P}(\theta \in C_{\mathrm{HPD}} \mid \mathcal{D}) = 1 - \alpha$ (`shortest total Lebesgue length for unimodal densities!`).
2. **Bayes Factor (`Kass & Raftery, 1995`):** Comparing models $M_1$ and $M_0$ via prior-marginalized evidence $p(\mathcal{D} \mid M_m) = \int p(\mathcal{D} \mid \boldsymbol{\theta}_m, M_m)\pi(\boldsymbol{\theta}_m \mid M_m)\,\mathrm{d}\boldsymbol{\theta}_m$:
   $$\mathrm{BF}_{10} := \frac{p(\mathcal{D} \mid M_1)}{p(\mathcal{D} \mid M_0)}, \qquad \frac{\mathbb{P}(M_1 \mid \mathcal{D})}{\mathbb{P}(M_0 \mid \mathcal{D})} = \mathrm{BF}_{10} \cdot \frac{\mathbb{P}(M_1)}{\mathbb{P}(M_0)}$$
   **Savage–Dickey Density Ratio:** For nested $M_0: \boldsymbol{\psi} = \boldsymbol{\psi}_0$ inside $M_1$ with separable prior $\pi(\boldsymbol{\psi}_0, \boldsymbol{\gamma} \mid M_1) = \pi(\boldsymbol{\psi}_0 \mid M_1)\pi(\boldsymbol{\gamma} \mid M_0)$:
   $$\mathrm{BF}_{01} = \frac{p(\boldsymbol{\psi} = \boldsymbol{\psi}_0 \mid \mathcal{D}, M_1)}{\pi(\boldsymbol{\psi} = \boldsymbol{\psi}_0 \mid M_1)}$$
3. **Model Comparison Criteria (`lower deviance = better`):** With $k$ free parameters and $n$ observations, let $\hat{\ell} = \sum_{i=1}^n \ln p(y_i \mid \hat{\boldsymbol{\theta}}_{\mathrm{MLE}})$ and posterior draws $\boldsymbol{\theta}^{(s)} \sim p(\boldsymbol{\theta} \mid \mathcal{D})$ ($s = 1, \dots, S$):
   - **`AIC` (`Akaike, 1974`):** $\mathrm{AIC} = -2\hat{\ell} + 2k$ (`with finite-sample correction` $\mathrm{AIC}_c = \mathrm{AIC} + \frac{2k(k+1)}{n - k - 1}$).
   - **`BIC` (`Schwarz, 1978`):** $\mathrm{BIC} = -2\hat{\ell} + k\ln n$ (`Laplace approx:` $-2\ln p(\mathcal{D}) \approx \mathrm{BIC}$).
   - **`WAIC` (`Watanabe, 2010`):** Using $\mathrm{lppd} = \sum_{i=1}^n \ln\!\left(\frac{1}{S}\sum_{s=1}^S p(y_i \mid \boldsymbol{\theta}^{(s)})\right)$ and effective parameters $p_{\mathrm{WAIC}} = \sum_{i=1}^n \operatorname{Var}_{s}\!\left(\ln p(y_i \mid \boldsymbol{\theta}^{(s)})\right)$:
     $$\mathrm{WAIC} = -2\left(\mathrm{lppd} - p_{\mathrm{WAIC}}\right)$$
   - **Bayesian Leave-One-Out Cross-Validation (`LOO-CV`, `Vehtari, Gelman & Gabry, 2017`):**
     $$\mathrm{elpd}_{\mathrm{LOO}} = \sum_{i=1}^n \ln p(y_i \mid \mathcal{D}_{-i}) = \sum_{i=1}^n \ln\!\left(\frac{1}{\frac{1}{S}\sum_{s=1}^S \frac{1}{p(y_i \mid \boldsymbol{\theta}^{(s)})}}\right) \quad (\text{stabilized via Pareto-Smoothed Importance Sampling `PSIS`})$$

---

### 3. Historical Background & Motivation
**Harold Jeffreys** (`1935`, `1946`) formulated **Bayes Factors** as a continuous, symmetric evidence scale capable of supporting *either* $H_0$ or $H_1$ (`whereas frequentist p-values can never confirm H_0`), popularized for modern science by **Robert Kass and Adrian Raftery** (`1995`, `DOI: 10.1080/01621459.1995.10476572`). **Hirotugu Akaike** (`1974`, `DOI: 10.1109/TAC.1974.1100705`) bridged KL divergence and likelihood optimization with `AIC`, targeting out-of-sample predictive accuracy; **Gideon Schwarz** (`1978`, `DOI: 10.1214/aos/1176344136`) derived `BIC` from Laplace's asymptotic marginal likelihood expansion, targeting true-model recovery. Finally, **Sumio Watanabe** (`2010`) discovered **Singular Learning Theory**, proving `AIC`/`BIC` break on hierarchical/neural models and establishing **`WAIC`** as asymptotically equivalent to exact Bayesian **`LOO-CV`** (**Vehtari, Gelman & Gabry, 2017**, `DOI: 10.1007/s11222-016-9696-4`, `arXiv:1507.04544`).

---

### 4. Mathematical Foundations
1. **Occam's Razor Built Into Marginal Likelihood:** Integrating $p(\mathcal{D} \mid M) = \int p(\mathcal{D} \mid \boldsymbol{\theta})\pi(\boldsymbol{\theta})\,\mathrm{d}\boldsymbol{\theta}$ penalizes overly flexible models automatically: a broad prior spreads probability thinly over parameter combinations that fail to predict $\mathcal{D}$, lowering average likelihood relative to a simpler well-fitting model!
2. **Jeffreys–Lindley Paradox (`Sensitivity of Bayes Factors to Vague Priors`):** Under point-null testing $H_0: \mu = 0$ vs. $H_1: \mu \sim \mathcal{N}(0, \tau^2)$, letting prior variance $\tau^2 \to \infty$ sends $\pi(\mu=0 \mid H_1) \to 0$ and drives $\mathrm{BF}_{10} \to 0$ (`overwhelming support for H_0`) **even when $n \to \infty$ and frequentist $p < 0.001$**! Never evaluate Bayes Factors under improper or artificially diffuse priors; use calibrated prior scales (`e.g., Zellner–Siow Cauchy`).
3. **Asymptotic Consistency vs. Predictive Efficiency (`AIC` vs. `BIC`):**
   - `BIC` is **model-selection consistent**: as $n \to \infty$, if the true finite-dimensional model sits inside the candidate list, $\mathbb{P}(\text{BIC picks } M_{\text{true}}) \to 1$.
   - `AIC`, `WAIC`, and `LOO-CV` are **loss-efficient** (`minimax KL predictive accuracy`): when the true data generator is infinite-dimensional or outside the candidate set (`all models wrong`), `AIC`/`LOO` asymptotically match the oracle best predictive candidate whereas `BIC` underfits slightly!

---

### 5. Detailed Theory & Structural Properties
1. **Geometric Optimality of `HPD` vs. Reparameterization Trade-Off:** For any unimodal posterior, `HPD` uniquely minimizes interval width subject to $\int_{C} p(\theta\mid\mathcal{D})\,\mathrm{d}\theta = 1 - \alpha$, guaranteeing boundary equality $p(\theta_L \mid \mathcal{D}) = p(\theta_U \mid \mathcal{D})$ (`for continuous interior endpoints`). However, unlike Equal-Tailed intervals, **`HPD` is NOT invariant under nonlinear monotone transformations** ($C_{\mathrm{HPD}}(\phi) \neq h(C_{\mathrm{HPD}}(\theta))$), whereas `ET` quantile bounds transform identically!
2. **Posterior `LOO-CV` Harmonic Mean Identity:** Conditioning on $y_i$ being conditionally independent given $\boldsymbol{\theta}$, Bayes' rule yields $p(\boldsymbol{\theta} \mid \mathcal{D}_{-i}) \propto \frac{p(\boldsymbol{\theta} \mid \mathcal{D})}{p(y_i \mid \boldsymbol{\theta})}$, turning full-posterior MCMC samples directly into leave-one-out predictive densities via importance weights $w_i^{(s)} \propto 1 / p(y_i \mid \boldsymbol{\theta}^{(s)})$ (`requiring PSIS Pareto tail smoothing because raw 1/p weights can have infinite variance!`).
3. **Exact Relationship Between `WAIC` and `LOO-CV`:** Both subtract an observation-wise effective parameter count $p_{\text{eff}}$ from the training log pointwise predictive density (`lppd`): `WAIC` uses posterior log-likelihood variance $\sum_i \operatorname{Var}(\ln p(y_i\mid\boldsymbol{\theta}))$, avoiding `AIC`'s invalid assumption that every prior-regularized parameter consumes $1.0$ full unconstrained degree of freedom!

---

### 6. Step-by-Step Derivation
**Part A — Proof of the Savage–Dickey Density Ratio ($\mathrm{BF}_{01}$):**
1. Suppose $M_1$ has parameters $(\boldsymbol{\psi}, \boldsymbol{\gamma})$ and $M_0$ fixes $\boldsymbol{\psi} = \boldsymbol{\psi}_0$ with conditional prior $\pi(\boldsymbol{\gamma} \mid M_0) = \pi(\boldsymbol{\gamma} \mid \boldsymbol{\psi} = \boldsymbol{\psi}_0, M_1)$ and matching likelihood $p(\mathcal{D} \mid \boldsymbol{\psi}_0, \boldsymbol{\gamma}, M_1) = p(\mathcal{D} \mid \boldsymbol{\gamma}, M_0)$.
2. Compute the marginal likelihood under $M_0$:
   $$p(\mathcal{D} \mid M_0) = \int p(\mathcal{D} \mid \boldsymbol{\gamma}, M_0)\,\pi(\boldsymbol{\gamma} \mid M_0)\,\mathrm{d}\boldsymbol{\gamma} = \int p(\mathcal{D} \mid \boldsymbol{\psi}_0, \boldsymbol{\gamma}, M_1)\,\pi(\boldsymbol{\gamma} \mid \boldsymbol{\psi}_0, M_1)\,\mathrm{d}\boldsymbol{\gamma} = p(\mathcal{D} \mid \boldsymbol{\psi}_0, M_1)$$
3. Now apply Bayes' rule to the marginal posterior density of $\boldsymbol{\psi}$ under $M_1$ evaluated at $\boldsymbol{\psi} = \boldsymbol{\psi}_0$:
   $$p(\boldsymbol{\psi}_0 \mid \mathcal{D}, M_1) = \frac{p(\mathcal{D} \mid \boldsymbol{\psi}_0, M_1)\,\pi(\boldsymbol{\psi}_0 \mid M_1)}{p(\mathcal{D} \mid M_1)}$$
4. Rearranging immediately yields:
   $$\mathrm{BF}_{01} = \frac{p(\mathcal{D} \mid M_0)}{p(\mathcal{D} \mid M_1)} = \frac{p(\mathcal{D} \mid \boldsymbol{\psi}_0, M_1)}{p(\mathcal{D} \mid M_1)} = \frac{p(\boldsymbol{\psi} = \boldsymbol{\psi}_0 \mid \mathcal{D}, M_1)}{\pi(\boldsymbol{\psi} = \boldsymbol{\psi}_0 \mid M_1)}$$

**Part B — Derivation of `BIC` ($-2\ln p(\mathcal{D}) \approx -2\hat{\ell} + k\ln n$) via Laplace Expansion (`Schwarz, 1978`):**
1. Write $p(\mathcal{D}) = \int_{\mathbb{R}^k} \exp\!\left[\ell_n(\boldsymbol{\theta}) + \ln\pi(\boldsymbol{\theta})\right]\mathrm{d}\boldsymbol{\theta}$. Expand $\ell_n(\boldsymbol{\theta})$ to second order around $\hat{\boldsymbol{\theta}}_{\mathrm{MLE}}$ (`where` $\nabla\ell_n(\hat{\boldsymbol{\theta}}) = \mathbf{0}$ `and` $\mathbf{J}_n = -\nabla^2\ell_n(\hat{\boldsymbol{\theta}}) = n\hat{\mathcal{I}}_1$):
   $$\ell_n(\boldsymbol{\theta}) + \ln\pi(\boldsymbol{\theta}) \approx \ell_n(\hat{\boldsymbol{\theta}}) + \ln\pi(\hat{\boldsymbol{\theta}}) - \frac{1}{2}(\boldsymbol{\theta} - \hat{\boldsymbol{\theta}})^\top (n\hat{\mathcal{I}}_1)(\boldsymbol{\theta} - \hat{\boldsymbol{\theta}})$$
2. Integrate the multivariate Gaussian kernel over $\mathbb{R}^k$:
   $$p(\mathcal{D}) \approx \exp(\ell_n(\hat{\boldsymbol{\theta}}))\,\pi(\hat{\boldsymbol{\theta}})\,(2\pi)^{k/2}\det(n\hat{\mathcal{I}}_1)^{-1/2} = \exp(\hat{\ell})\,\pi(\hat{\boldsymbol{\theta}})\,(2\pi)^{k/2} n^{-k/2}\det(\hat{\mathcal{I}}_1)^{-1/2}$$
3. Multiply by $-2$ and keep only terms growing with $n$ (`dropping` $\mathcal{O}(1)$ `prior/determinant terms`):
   $$-2\ln p(\mathcal{D}) = -2\hat{\ell} + k\ln n + \mathcal{O}(1) \implies \mathrm{BIC} = -2\hat{\ell} + k\ln n$$

---

### 7. Intuitive Geometric & Conceptual Explanation
Equal-Tailed intervals chop off $2.5\%$ from each side like symmetric bookends—which works symmetrically on a bell curve, yet wastes length on skewed densities by keeping a long flat right tail while slicing off high-density mass on the left! **`HPD`** acts like a rising flood line lowering across a mountain density until exactly $95\%$ of the mountain's volume rises above water (`every included point has strictly higher probability density than every excluded point!`). Meanwhile, **Savage–Dickey** asks simply: *"After seeing the data, did our belief density at the exact null $\psi_0$ rise or fall relative to our prior?"*—if the posterior spiked higher at $\psi_0$, evidence favors $H_0$; if data pushed probability away from $\psi_0$, $\mathrm{BF}_{10}$ climbs!

---

### 8. Worked Numerical Example
Verified on Python `3.14.0` (`seed=909`):
1. **Equal-Tailed vs. `HPD` 95% Credible Interval for Skewed $\mathrm{Beta}(2, 10)$:**
   - **95% Equal-Tailed (`ET`):** $[0.0228,\ 0.4128]$ (width $= \mathbf{0.3899}$).
   - **95% `HPD`:** $[0.0063,\ 0.3675]$ (width $= \mathbf{0.3612}$ — $7.4\%$ narrower while holding the exact same $95\%$ posterior mass, with matching boundary densities $f(0.0063) \approx f(0.3675)$!).
2. **Exact Bayes Factor & Savage–Dickey Ratio ($n = 25, \bar{y} = 0.42, \sigma^2 = 1$, $H_0: \mu = 0$ vs. $H_1: \mu \sim \mathcal{N}(0, \tau^2 = 1)$):**
   - Posterior under $H_1$: $\mu \mid \mathcal{D} \sim \mathcal{N}(\mu_{\text{post}} = 0.4038,\ \sigma_{\text{post}} = 0.1961)$.
   - Prior density at $\mu = 0$: $\phi(0; 0, 1) = 0.39894$; posterior density at $\mu = 0$: $\phi(0; 0.4038, 0.1961) = 0.24412$.
   - Savage–Dickey $\mathrm{BF}_{10} = \frac{0.39894}{0.24412} = \mathbf{1.6342}$ (`identical to exact direct marginal-likelihood ratio` $\frac{\mathcal{N}(\bar{y}; 0, 1 + 1/25)}{\mathcal{N}(\bar{y}; 0, 1/25)} = \mathbf{1.6342}$ — `weak anecdotal evidence for H_1, whereas frequentist z = 2.10 gives p = 0.0357!`).
3. **Model Selection Comparison on True Quadratic Data ($n = 30$, $y = 1 + 0.5x + 0.4x^2 + \varepsilon$, $\sigma = 0.35$, prior $\mathcal{N}(\mathbf{0}, 4\mathbf{I})$):**
   - **Degree 1 (`underfit`, $k=2$):** $\mathrm{AIC} = 36.40$, $\mathrm{BIC} = 39.20$, $\mathrm{WAIC} = 37.90$, $-2\,\mathrm{elpd}_{\mathrm{LOO}} = 37.93$.
   - **Degree 2 (`true`, $k=3$):** $\mathrm{AIC} = \mathbf{18.76}$, $\mathrm{BIC} = \mathbf{22.97}$, $\mathrm{WAIC} = \mathbf{18.27}$, $-2\,\mathrm{elpd}_{\mathrm{LOO}} = \mathbf{18.38}$ (`unanimous minimum across all four criteria!`).
   - **Degree 4 (`overfit`, $k=5$):** $\mathrm{AIC} = 22.14$, $\mathrm{BIC} = 29.14$, $\mathrm{WAIC} = 21.59$, $-2\,\mathrm{elpd}_{\mathrm{LOO}} = 22.10$.

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
import scipy.optimize as sp_opt
import scipy.special as sp_spec
import scipy.stats as sp_stats

rng = np.random.default_rng(909)

# 1. Skewed Beta(2, 10): Equal-Tailed vs shortest-width HPD 95% Credible Interval
a_h, b_h = 2.0, 10.0
et_lo, et_hi = float(sp_stats.beta.ppf(0.025, a_h, b_h)), float(sp_stats.beta.ppf(0.975, a_h, b_h))
res_hpd = sp_opt.minimize_scalar(
    lambda al: float(sp_stats.beta.ppf(0.95 + al, a_h, b_h) - sp_stats.beta.ppf(al, a_h, b_h)),
    bounds=(1e-6, 0.05 - 1e-6),
    method="bounded",
)
hpd_lo, hpd_hi = float(sp_stats.beta.ppf(res_hpd.x, a_h, b_h)), float(sp_stats.beta.ppf(0.95 + res_hpd.x, a_h, b_h))

# 2. Exact Bayes Factor vs Savage-Dickey Density Ratio (n=25, ybar=0.42, tau^2=1)
n_bf, ybar, sig2, tau2 = 25, 0.42, 1.0, 1.0
var_p = 1.0 / (1.0 / tau2 + n_bf / sig2)
mu_p = var_p * (n_bf * ybar / sig2)
bf10_sd = float(sp_stats.norm.pdf(0.0, 0.0, math.sqrt(tau2)) / sp_stats.norm.pdf(0.0, mu_p, math.sqrt(var_p)))
bf10_dir = float(sp_stats.norm.pdf(ybar, 0.0, math.sqrt(tau2 + sig2 / n_bf)) / sp_stats.norm.pdf(ybar, 0.0, math.sqrt(sig2 / n_bf)))

# 3. AIC, BIC, WAIC & LOO-CV across polynomial degrees 1, 2, 4 on n=30 quadratic data
n_reg, sig_reg = 30, 0.35
x_reg = np.linspace(-1.5, 1.5, n_reg)
y_reg = 1.0 + 0.5 * x_reg + 0.4 * (x_reg ** 2) + rng.normal(0.0, sig_reg, size=n_reg)
scores = {}
for deg in [1, 2, 4]:
    Phi = np.column_stack([x_reg ** d for d in range(deg + 1)])
    kp = deg + 1
    beta_ols = np.linalg.lstsq(Phi, y_reg, rcond=None)[0]
    rss = float(np.sum((y_reg - Phi @ beta_ols) ** 2))
    ll_ols = -0.5 * n_reg * math.log(2.0 * math.pi * sig_reg ** 2) - rss / (2.0 * sig_reg ** 2)
    Cov_p = np.linalg.inv(0.25 * np.eye(kp) + (Phi.T @ Phi) / (sig_reg ** 2))
    mu_post = Cov_p @ (Phi.T @ y_reg) / (sig_reg ** 2)
    draws = rng.multivariate_normal(mu_post, Cov_p, size=4000)
    log_liks = -0.5 * math.log(2.0 * math.pi * sig_reg ** 2) - 0.5 * ((y_reg[None, :] - draws @ Phi.T) ** 2) / (sig_reg ** 2)
    lppd = float(np.sum(sp_spec.logsumexp(log_liks, axis=0) - math.log(len(draws))))
    p_waic = float(np.sum(np.var(log_liks, axis=0, ddof=1)))
    elpd_loo = float(np.sum(-(sp_spec.logsumexp(-log_liks, axis=0) - math.log(len(draws)))))
    scores[deg] = (-2.0 * ll_ols + 2.0 * kp, -2.0 * ll_ols + kp * math.log(n_reg), -2.0 * (lppd - p_waic), -2.0 * elpd_loo)

print(
    f"HPD=[{hpd_lo:.4f},{hpd_hi:.4f}] < ET=[{et_lo:.4f},{et_hi:.4f}] | BF10={bf10_sd:.4f} | "
    f"Deg2 BIC={scores[2][1]:.2f}, WAIC={scores[2][2]:.2f}, LOO={scores[2][3]:.2f}"
)
assert (hpd_hi - hpd_lo) < (et_hi - et_lo) and math.isclose(bf10_sd, bf10_dir, rel_tol=1e-10)
assert scores[2][1] < scores[1][1] and scores[2][1] < scores[4][1] and scores[2][2] < scores[4][2]
```

---

### 10. Important Libraries & Ecosystem Notes
- `arviz.waic`, `arviz.loo`, `arviz.hdi` (`Python ecosystem standard` alongside PyMC/Stan): compute `PSIS-LOO-CV` with Pareto $\hat{k}$ diagnostic alerts (`flagging influential points where` $\hat{k} > 0.7$ `indicates importance sampling instability!`) and multi-modal `HPD` intervals.
- Notice in `BIC` vs. `AIC`: Python packages vary on sign (`-2 * ll + k * ln(n)` vs. `ll - 0.5 * k * ln(n)`), so always verify whether "higher" or "lower" is better in any library wrapper!

---

### 11. Computational Complexity
- `AIC` / `BIC`: $\mathcal{O}(1)$ once `MLE` log-likelihood $\hat{\ell}$ is computed.
- `WAIC` / `LOO-CV`: $\mathcal{O}(S \cdot n)$ log-likelihood evaluations across $S$ posterior draws (`plus` $\mathcal{O}(n S \ln S)$ `if Pareto tail smoothing is applied per data point`)—cheaper by orders of magnitude than refitting MCMC $n$ separate times!

---

### 12. Strengths & Weaknesses
- **Strengths:** Bayes Factors quantify continuous two-way evidence (`supporting H_0 cleanly` when data match null predictions); `WAIC` and `PSIS-LOO-CV` estimate predictive generalization accurately in hierarchical/regularized Bayesian models where raw parameter counting $k$ fails.
- **Weaknesses:** Bayes Factors depend strongly on prior tails (`Lindley's Paradox`); raw `WAIC` can become unstable on highly influential observations (`when` $p_{\mathrm{WAIC}, i} > 0.4$, `PSIS-LOO-CV` is strictly preferable, `Vehtari et al., 2017`); naive harmonic-mean evidence estimator ($1 / \mathbb{E}_{\text{post}}[1/\mathcal{L}]$) has infinite variance and must NEVER be used (`use bridge sampling or nested sampling instead`).

---

### 13. Practical ML / AI Applications
- **Bayesian Model Averaging (`BMA`) & Ensembling (`Chapter 12 / 16`):** Weighting competing models $M_m$ by posterior weights $w_m \propto p(\mathcal{D}\mid M_m)\mathbb{P}(M_m)$ or stacking `LOO-CV` predictive weights (`Yao et al., 2018`) cuts predictive KL risk strictly below single-model selection.
- **A/B Null Equivalence (`ROPE` + Bayes Factor):** Distinguishing "no meaningful lift ($\mathrm{BF}_{01} > 10$)" from "underpowered inconclusive test ($\mathrm{BF}_{10} \approx 1$)" prevents endless wasted A/B reruns.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Using the Posterior Harmonic Mean to Estimate Marginal Likelihood:** Computing $1 / \left(\frac{1}{S}\sum_{s=1}^S p(\mathcal{D}\mid\boldsymbol{\theta}^{(s)})^{-1}\right)$ is notoriously unstable and overestimates evidence by orders of magnitude (`"worst Monte Carlo estimator ever invented"`, `Kass & Raftery, 1995`).
2. **Comparing Models Across Different $y$-Transformations with Raw `AIC`/`WAIC`:** Fitting $y$ vs. $\ln y$ changes the differential Jacobian (`must add` $-\sum \ln y_i$ `to log-likelihood on log-transformed models before comparing AIC/WAIC!`).
3. **Computing Bayes Factors Under Improper Flat Priors:** An improper prior $\pi(\theta) \propto c$ leaves an arbitrary multiplicative constant $c$ canceling inside posterior $p(\theta\mid\mathcal{D})$, yet surviving inside $\mathrm{BF}_{10} \propto 1/c$ (`making BF meaningless!`).

---

### 15. Cross-Domain Connections
- **Information Theory (`Chapter 5`):** `AIC` estimates $-2n\,\mathbb{E}_{\text{true}}[\ln p(Y \mid \hat{\boldsymbol{\theta}})]$, directly targeting out-of-sample cross-entropy / KL divergence.
- **MCMC & Variational Inference (`Section 9.11`):** Posterior draws $\boldsymbol{\theta}^{(s)}$ feed directly into `WAIC`/`PSIS-LOO-CV` diagnostics.

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Pareto-Smoothed `LOO-CV` Stacking (`Yao et al., 2018`)** for ensembling heterogeneous predictive densities and **Targeted `ROPE` + Bayes-Factor Hybrid Designs** unifying pre-registered clinical equivalence margins with Bayesian stopping.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L332-L360) chooses `best_model` via an ad-hoc `0.7 * cv_score_mean + 0.3 * roc_auc` weighted point score for classification (and raw `cv_score_mean` for regression) with no `BIC`/`WAIC`/Bayes-Factor model parsimony check or `HPD`/quantile credible interval on CV performance differences.
  - **`Proposed / Research Extension`:** Add Bayesian `LOO-CV` / `BIC` log-loss comparison and Savage–Dickey `ROPE` Bayes Factors in DataMate's [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L332-L360) and [selector.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evolution/selector.py#L60-L84) so candidate prompts/models only replace a simpler baseline when predictive `elpd` improves beyond its posterior standard error (`AGENTS.md` Section 7 & 35).

---

## 9.10 Hierarchical Bayesian Models, Empirical Bayes & James–Stein Shrinkage

### 1. Topic Title & Taxonomy
- **Topic Title:** Hierarchical Exchangeability (`de Finetti`), Partial Pooling, Empirical Bayes (`Type-II MLE` & `Robbins`) & James–Stein Shrinkage (`Stein's Paradox`)
- **Hierarchical Taxonomy:** Statistical Intelligence -> Inferential Statistics -> Multi-Level Shrinkage & Decision Theory
- **Core Relationship:** Combines information across $K$ related groups via shared hyperpriors (`partial pooling`), estimates those hyperparameters from the marginal data distribution (`Empirical Bayes`), and proves via the James–Stein theorem that shrinking simultaneous Gaussian means toward a common target strictly dominates `MLE` in total squared-error risk whenever $K \ge 3$.

---

### 2. Formal Definition
1. **Exchangeability & de Finetti's Theorem:** A sequence $Y_1, Y_2, \dots$ is **infinitely exchangeable** if every finite permutation leaves its joint law invariant; by de Finetti's representation theorem, there exists a prior $\pi(\theta)$ such that $p(y_1, \dots, y_n) = \int \prod_{i=1}^n f(y_i \mid \theta)\,\pi(\theta)\,\mathrm{d}\theta$ (`hierarchical Bayes models exchangeability across groups` $\theta_1, \dots, \theta_K \stackrel{\text{i.i.d.}}{\sim} G_\psi$).
2. **Two-Level Hierarchical Model & Empirical Bayes (`Type-II MLE`, `Robbins, 1956`):**
   $$\psi \text{ (hyperparameters)} \longrightarrow \theta_j \mid \psi \stackrel{\text{i.i.d.}}{\sim} \pi(\theta \mid \psi) \longrightarrow Y_j \mid \theta_j \stackrel{\text{indep}}{\sim} f(y_j \mid \theta_j), \qquad j = 1, \dots, K$$
   - **Full Bayes:** Assign hyperprior $p(\psi)$ and integrate $\psi$ out via MCMC (`Section 9.11`).
   - **Empirical Bayes (`ML-II`):** Estimate $\hat{\psi}_{\mathrm{EB}} = \arg\max_{\psi} \prod_{j=1}^K \int f(y_j \mid \theta_j)\pi(\theta_j \mid \psi)\,\mathrm{d}\theta_j$, then compute plug-in posteriors $p(\theta_j \mid y_j, \hat{\psi}_{\mathrm{EB}})$.
3. **James–Stein & Positive-Part Shrinkage Estimator (`James & Stein, 1961`):** Given single vector observation $\mathbf{X} \sim \mathcal{N}(\boldsymbol{\theta}, \sigma^2 \mathbf{I}_d)$ (`known` $\sigma^2$, $d \ge 3$), the positive-part James–Stein estimator shrinking toward target $\boldsymbol{\mu}_0$ (`e.g.,` $\mathbf{0}$ `or grand mean` $\bar{X}\mathbf{1}$) is:
   $$\hat{\boldsymbol{\theta}}_{\mathrm{JS}+} = \boldsymbol{\mu}_0 + \left(1 - \frac{(d - 2)\sigma^2}{\|\mathbf{X} - \boldsymbol{\mu}_0\|_2^2}\right)_+ \left(\mathbf{X} - \boldsymbol{\mu}_0\right), \qquad (\cdot)_+ := \max(0, \cdot)$$

---

### 3. Historical Background & Motivation
**Herbert Robbins** (`1956`) introduced **Empirical Bayes** (`showing how thousands of parallel Poisson or Binomial trials automatically reveal the empirical prior distribution without subjective specification!`). Simultaneously, **Charles Stein** stunned mathematical statistics by proving the ordinary sample mean $\mathbf{X}$ is **inadmissible** under squared-error loss in $d \ge 3$ dimensions, and **W. James and Charles Stein** (`1961`) wrote down the explicit shrinkage factor $1 - \frac{d-2}{\|X\|^2}$ that strictly beats `MLE` for **every** $\boldsymbol{\theta} \in \mathbb{R}^d$—even if the $d$ coordinates measure totally unrelated quantities (`batting averages + wheat yields + LLM pass rates`, **Stein's Paradox**)! **Bradley Efron and Carl Morris** (`1973`, `Efron, 2010`, `ISBN: 978-0521192491`) revealed that James–Stein is simply **Empirical Bayes** under the Gaussian hierarchical prior $\theta_j \sim \mathcal{N}(0, \tau^2)$, turning an apparent paradox into the workhorse of modern multi-level shrinkage (`Gelman et al., 2013`).

---

### 4. Mathematical Foundations
1. **Compound Risk vs. Componentwise Risk:** James–Stein dominates `MLE` in **summed/total squared risk** $\sum_{j=1}^d \mathbb{E}[(\hat{\theta}_j - \theta_j)^2]$ (`for d >= 3`!). An individual extreme coordinate $\theta_j$ far from $\mu_0$ can experience slightly higher single-coordinate `MSE` (`bounded`), while total `MSE` across all $d$ groups drops strictly!
2. **Dimension Threshold $d \ge 3$ (`Why 1D and 2D Means Remain Admissible`):** The Stein risk reduction relies on $\mathbb{E}[\|\mathbf{X}\|^{-2}]$ being finite (`d >= 3` gives finite expectation via spherical Jacobian $r^{d-1}$ cancelling $r^{-2}$!), echoing Polya's recurrence theorem for Brownian motion (`recurrent in d <= 2, transient in d >= 3`)!
3. **Baranchik Positive-Part Dominance:** Cutting negative shrinkage factors at $0$ via $(\cdot)_+$ strictly improves risk even over the classical James–Stein estimator $\hat{\boldsymbol{\theta}}_{\mathrm{JS}}$ (`removing sign-flip overshoot near the origin`), while rendering $\hat{\boldsymbol{\theta}}_{\mathrm{JS}+}$ itself non-smooth (`strictly dominated only by smooth hierarchical Bayes priors like Strawderman priors`).

---

### 5. Detailed Theory & Structural Properties
1. **Partial Pooling Spectrum (`No Pooling` vs. `Complete Pooling` vs. `Hierarchical`):**
   - **No Pooling (`independent group MLEs` $\hat{\theta}_j = k_j / n_j$):** Zero bias, yet catastrophic variance on small-$n_j$ cohorts (`1/1 = 100%`, `0/2 = 0%`).
   - **Complete Pooling ($\hat{\theta}_j \equiv \bar{\theta}_{\text{global}}$):** Minimum variance, yet destroys genuine subgroup heterogeneity (`huge bias`).
   - **Hierarchical / Empirical Bayes ($\hat{\theta}_j^{\mathrm{EB}} = \lambda_j \hat{\theta}_j + (1 - \lambda_j)\mu_0$, $\lambda_j = \frac{n_j}{n_j + \hat{M}}$):** Shrinks small-$n_j$ noisy groups strongly toward the grand mean (`low variance`), while leaving large-$n_j$ well-sampled groups virtually untouched (`low bias`)!
2. **Efron–Morris Empirical Bayes Equivalence:** Under $\theta_j \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \tau^2)$ and $X_j \mid \theta_j \sim \mathcal{N}(\theta_j, \sigma^2)$, the exact Bayes posterior mean is $\mathbb{E}[\theta_j \mid X_j] = \left(1 - \frac{\sigma^2}{\sigma^2 + \tau^2}\right)X_j$. Because marginal $X_j \sim \mathcal{N}(0, \sigma^2 + \tau^2)$, $\|\mathbf{X}\|_2^2 / (\sigma^2 + \tau^2) \sim \chi^2_d$, whose exact unbiased inverse moment is $\mathbb{E}\!\left[\frac{d-2}{\|\mathbf{X}\|_2^2}\right] = \frac{1}{\sigma^2 + \tau^2}$—so James–Stein plugs an unbiased estimate of $\frac{\sigma^2}{\sigma^2+\tau^2}$ directly into the Bayes rule!

---

### 6. Step-by-Step Derivation
**Proof of James–Stein Strict Risk Dominance (`Stein's Unbiased Risk Estimate / Integration by Parts`, `James & Stein, 1961`; `Efron, 2010`):**
1. Set $\sigma^2 = 1$ without loss of generality and write any estimator $\hat{\boldsymbol{\theta}}(\mathbf{X}) = \mathbf{X} + \mathbf{g}(\mathbf{X})$ where $\mathbf{g}: \mathbb{R}^d \to \mathbb{R}^d$ is weakly differentiable (`here` $\mathbf{g}(\mathbf{X}) = -\frac{d - 2}{\|\mathbf{X}\|^2}\mathbf{X}$).
2. Expand the squared error risk:
   $$\mathbb{E}\|\mathbf{X} + \mathbf{g}(\mathbf{X}) - \boldsymbol{\theta}\|_2^2 = \mathbb{E}\|\mathbf{X} - \boldsymbol{\theta}\|_2^2 + 2\sum_{j=1}^d \mathbb{E}\!\left[(X_j - \theta_j)g_j(\mathbf{X})\right] + \mathbb{E}\|\mathbf{g}(\mathbf{X})\|_2^2$$
3. Apply **Stein's Lemma** (`integration by parts against Gaussian density` $\frac{\partial}{\partial x_j}\phi(x_j - \theta_j) = -(x_j - \theta_j)\phi(x_j - \theta_j)$):
   $$\mathbb{E}\!\left[(X_j - \theta_j)g_j(\mathbf{X})\right] = \mathbb{E}\!\left[\frac{\partial g_j(\mathbf{X})}{\partial x_j}\right]$$
   yielding **Stein's Unbiased Risk Estimate (`SURE`)**: $\mathrm{Risk}(\hat{\boldsymbol{\theta}}) = d + \mathbb{E}\!\left[2\nabla \cdot \mathbf{g}(\mathbf{X}) + \|\mathbf{g}(\mathbf{X})\|_2^2\right]$.
4. Differentiate $g_j(\mathbf{x}) = -\frac{(d - 2)x_j}{\|\mathbf{x}\|_2^2}$:
   $$\frac{\partial g_j}{\partial x_j} = -(d - 2)\frac{\|\mathbf{x}\|_2^2 - 2x_j^2}{\|\mathbf{x}\|_2^4} \implies \nabla \cdot \mathbf{g}(\mathbf{x}) = \sum_{j=1}^d \frac{\partial g_j}{\partial x_j} = -(d - 2)\frac{d\|\mathbf{x}\|_2^2 - 2\|\mathbf{x}\|_2^2}{\|\mathbf{x}\|_2^4} = -\frac{(d - 2)^2}{\|\mathbf{x}\|_2^2}$$
5. Also $\|\mathbf{g}(\mathbf{x})\|_2^2 = \frac{(d - 2)^2}{\|\mathbf{x}\|_2^2}$. Substitute into `SURE`:
   $$\mathrm{Risk}(\hat{\boldsymbol{\theta}}_{\mathrm{JS}}) = d + \mathbb{E}\!\left[-\frac{2(d - 2)^2}{\|\mathbf{X}\|_2^2} + \frac{(d - 2)^2}{\|\mathbf{X}\|_2^2}\right] = d - \mathbb{E}\!\left[\frac{(d - 2)^2}{\|\mathbf{X}\|_2^2}\right] < d = \mathrm{Risk}(\mathbf{X}) \qquad \forall \boldsymbol{\theta} \in \mathbb{R}^d \text{ when } d \ge 3!$$

---

### 7. Intuitive Geometric & Conceptual Explanation
Suppose $8$ evaluation sub-benchmarks vary widely in sample count ($6$ questions vs. $200$ questions). Taking raw unpooled accuracies treats `6/6 = 100%` as truth—ignoring that random binomial fluctuation pushed a noisy small group to an extreme! **Hierarchical / Empirical Bayes** anchors an elastic rubber band from each group's noisy estimate toward the global population average: groups with massive sample sizes ($n = 200$) pull hard and stay right at their empirical rate, while tiny noisy groups ($n = 6$) get pulled gracefully back toward the collective center of gravity, slashing total forecasting error across all groups simultaneously!

---

### 8. Worked Numerical Example
Verified on Python `3.14.0` (`seed=910`):
1. **Empirical Bayes Beta–Binomial Partial Pooling Across $K = 8$ Evaluation Cohorts:**
   - Observed $(n_j, k_j)$ pairs: `(6, 6), (8, 2), (12, 10), (20, 9), (45, 36), (90, 48), (150, 118), (200, 110)`.
   - Raw `MLE` rates $\hat{p}_j = k_j/n_j$: `[1.0000, 0.2500, 0.8333, 0.4500, 0.8000, 0.5333, 0.7867, 0.5500]`.
   - Maximizing marginal Beta–Binomial log-likelihood yields Type-II `MLE` prior **$\mathrm{Beta}(\hat{\alpha} = 5.733,\ \hat{\beta} = 3.148)$** (`prior concentration` $\hat{M} = 8.881$, `prior mean` $= 0.6455$).
   - Empirical Bayes posterior means $\hat{p}_j^{\mathrm{EB}} = \frac{k_j + 5.733}{n_j + 8.881}$:
     `[0.7884, 0.4581, 0.7535, 0.5101, 0.7745, 0.5434, 0.7788, 0.5541]`!
     Notice Group 0 (`6/6 = 1.0000`) shrinks strongly by `-0.2116` down to `0.7884`, whereas Group 7 (`110/200 = 0.5500`) shifts by only `+0.0041` to `0.5541`!
2. **James–Stein Dominance in $\mathbb{R}^6$ (`5,000` Simulated Vectors, $\boldsymbol{\theta} = [0.5, -0.3, 0.8, -0.4, 0.2, 0.1]$):**
   - `MLE` empirical total squared error risk: $\mathrm{MSE}(\mathbf{X}) = \mathbf{6.016}$ (`matching exact theory d = 6.0`).
   - Positive-part James–Stein empirical risk: $\mathrm{MSE}(\hat{\boldsymbol{\theta}}_{\mathrm{JS}+}) = \mathbf{2.182}$ (`cutting total MSE by 63.7%!`).

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
import scipy.optimize as sp_opt
import scipy.special as sp_spec

rng = np.random.default_rng(910)

# 1. Empirical Bayes Beta-Binomial Type-II MLE across 8 heterogeneous cohorts
n_grp = np.array([6, 8, 12, 20, 45, 90, 150, 200])
k_grp = np.array([6, 2, 10, 9, 36, 48, 118, 110])
mle_grp = k_grp / n_grp

def neg_marg_bb(params: np.ndarray) -> float:
    a, b = math.exp(params[0]), math.exp(params[1])
    ll = np.sum(
        sp_spec.gammaln(n_grp + 1) - sp_spec.gammaln(k_grp + 1) - sp_spec.gammaln(n_grp - k_grp + 1)
        + sp_spec.betaln(k_grp + a, n_grp - k_grp + b) - sp_spec.betaln(a, b)
    )
    return -float(ll)

res = sp_opt.minimize(neg_marg_bb, np.array([1.5, 1.0]), method="BFGS")
a_eb, b_eb = math.exp(float(res.x[0])), math.exp(float(res.x[1]))
eb_means = (k_grp + a_eb) / (n_grp + a_eb + b_eb)

# 2. Positive-part James-Stein total MSE dominance over MLE in d=6 dimensions
theta = np.array([0.5, -0.3, 0.8, -0.4, 0.2, 0.1])
X = rng.normal(loc=theta, scale=1.0, size=(5000, len(theta)))
shrink = np.maximum(0.0, 1.0 - (len(theta) - 2.0) / np.sum(X ** 2, axis=1, keepdims=True))
mse_mle = float(np.mean(np.sum((X - theta) ** 2, axis=1)))
mse_js = float(np.mean(np.sum((shrink * X - theta) ** 2, axis=1)))

print(f"EB Beta({a_eb:.3f},{b_eb:.3f}): grp0 {mle_grp[0]:.3f}->{eb_means[0]:.4f}, grp7 {mle_grp[-1]:.3f}->{eb_means[-1]:.4f}")
print(f"Total Risk (d=6): MLE={mse_mle:.3f} vs JS+={mse_js:.3f}")
assert 3.0 < (a_eb + b_eb) < 40.0 and mse_js < mse_mle * 0.65
```

---

### 10. Important Libraries & Ecosystem Notes
- `sklearn.covariance.LedoitWolf`: applies the exact high-dimensional linear shrinkage counterpart of Stein's estimator to sample covariance matrices $\mathbf{S}$, shrinking toward $\frac{\operatorname{tr}(\mathbf{S})}{p}\mathbf{I}_p$ (`critical when` $p/n$ `is non-negligible`).
- Type-II `MLE` optimization of Beta–Binomial hyperparameters can hit $\hat{\alpha}, \hat{\beta} \to \infty$ whenever observed between-group variance does not exceed pure binomial sampling noise (`complete pooling optimum`); parameterizing $(\ln\mu_{\text{odds}}, \ln M)$ with reasonable upper bounds on total pseudo-count $M$ prevents numerical overflow.

---

### 11. Computational Complexity
- Beta–Binomial Type-II `MLE` across $K$ cohorts: $\mathcal{O}(T \cdot K)$ evaluations (`independent of total sample sum` $\sum n_j$ once $(n_j, k_j)$ sufficient pairs are aggregated!).
- James–Stein shrinkage across $d$ parameters: $\mathcal{O}(d)$ vector norm and scaling.

---

### 12. Strengths & Weaknesses
- **Strengths:** Eliminates extreme-noise rankings on small sample slices (`click-through rates, rare prompt categories, small customer segments`) while converging smoothly to raw `MLE` as $n_j \to \infty$.
- **Weaknesses:** Naive Empirical Bayes (`ML-II`) treats $(\hat{\alpha}, \hat{\beta})$ as exact known constants, **underestimating** posterior uncertainty intervals when $K$ is small (`requiring Kass–Steffey variance correction or full hierarchical Bayes MCMC when K < 15`); James–Stein can slightly worsen MSE on a single extreme outlier coordinate while improving total risk.

---

### 13. Practical ML / AI Applications
- **Multi-Task LLM Evaluation & Domain-Slice Calibration:** Pooling pass rates across 20 benchmark categories stabilizes rankings on low-sample subtasks (`e.g., 5-question reasoning slices`) without ignoring domain specialization.
- **High-Cardinality Categorical Target Encoding (`CTR` / `CVR` Smoothing):** Replacing raw category target averages with empirical-Bayes shrunk smoothed means prevents catastrophic tree/linear overfitting on rare IDs (`Micci-Barreca, 2001`).

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Using Unpooled Small-$n$ Pass Rates for Leaderboard Ranking:** Ranking prompt variants or clinics on raw $k_j / n_j$ invariably puts tiny-sample lucky winners (`6/6 = 100%`) at `#1` (`rank by empirical-Bayes posterior lower credible bound or posterior mean!`).
2. **Shrinking Heterogeneous Groups Toward Zero Instead of the Empirical Grand Mean $\bar{X}$:** Shrinking positive accuracies toward `0` wastes shrinkage power unless centered (`shrink toward` $\bar{X}$ `with factor` $1 - \frac{d-3}{\sum (X_j - \bar{X})^2}$ `when` $d \ge 4$!).
3. **Forgetting Empirical Bayes Uncertainty Underestimation for Small $K$:** With only $K = 3$ or $4$ groups, Type-II `MLE` prior variance $\hat{\tau}^2$ often collapses to `0`, falsely shrinking all groups to identical values (`use full hierarchical Bayes with weakly informative hyperprior on` $\tau$).

---

### 15. Cross-Domain Connections
- **Regularized Regression (`Ridge / L2`, `Chapter 11`):** Ridge regression $\hat{\boldsymbol{\beta}} = (\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}$ is the exact Gaussian conjugate Bayesian MAP estimator shrinking noisy regression weights toward $\mathbf{0}$ (`with` $\lambda = \sigma^2/\tau^2$ `estimable via Empirical Bayes / Marginal Likelihood`).
- **Multiple Testing (`Section 9.6`):** Efron's Empirical Bayes two-group mixture directly yields local false discovery rates `fdr(z)` across thousands of parallel hypotheses (`Efron, 2010`).

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Nonparametric `NPMLE` Empirical Bayes (`Kiefer–Wolfowitz / Efron g-modeling`)** relaxing parametric Beta/Gaussian hyperpriors via convex spline mixtures, and **Empirical-Bayes Shrinkage for Hierarchical RAG Retrieval Calibration**.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L74-L98) ranks treatment arms directly by unpooled `outcome_mean` regardless of uneven arm `patient_count`, while [evaluation.py](file:///C:/Users/TONY/Downloads/DataMate/backend/intelligence/evaluation.py#L78-L116) computes unpooled `SuccessRateMetric` / `ExactMatchMetric` per dataset without cross-dataset hierarchical pooling.
  - **`Proposed / Research Extension`:** Add Empirical-Bayes Beta–Binomial / Normal–Normal partial pooling across treatment arms or benchmark sub-suites in [evaluation.py](file:///C:/Users/TONY/Downloads/DataMate/backend/intelligence/evaluation.py#L78-L116) (`and cross-encoder cohort calibration under AGENTS.md Section 14`) so low-count evaluation slices do not hijack top-ranked system selection.

---

## 9.11 Variational Inference (`CAVI`) & `MCMC` Foundations (`Metropolis–Hastings`, `Gibbs`, `HMC` & Split-$\hat{R}$)

### 1. Topic Title & Taxonomy
- **Topic Title:** Approximate Bayesian Computation: Variational Inference (`ELBO` / Mean-Field `CAVI`) & Markov Chain Monte Carlo (`Metropolis–Hastings`, `Gibbs`, `HMC`/`NUTS`, Split-$\hat{R}$ & `ESS`)
- **Hierarchical Taxonomy:** Statistical Intelligence -> Inferential Statistics -> Computational Bayesian Inference
- **Core Relationship:** Contrasts optimization-based posterior approximation (**Variational Inference** minimizing reverse KL `D_KL(q || p)` via `CAVI`, fast yet variance-underestimating) against asymptotically exact **Markov Chain Monte Carlo** (`MH`, `Gibbs`, symplectic gradient-driven `HMC`), validated via multi-chain Split-$\hat{R}$ and Effective Sample Size (`ESS`).

---

### 2. Formal Definition
Given intractable posterior $p(\mathbf{z} \mid \mathbf{x}) = \frac{p(\mathbf{x}, \mathbf{z})}{p(\mathbf{x})}$ over latent variables $\mathbf{z} \in \mathbb{R}^d$:
1. **Mean-Field Variational Inference (`VI`, `Jordan et al., 1999`; `Blei et al., 2017`):** Restrict $q \in \mathcal{Q}_{\mathrm{MF}} = \left\{q(\mathbf{z}) = \prod_{j=1}^d q_j(z_j)\right\}$ maximizing the Evidence Lower Bound (`ELBO`, `Chapter 5`):
   $$\mathrm{ELBO}(q) = \mathbb{E}_q\!\left[\ln p(\mathbf{x}, \mathbf{z})\right] - \mathbb{E}_q\!\left[\ln q(\mathbf{z})\right] = \ln p(\mathbf{x}) - D_{\mathrm{KL}}\!\left(q(\mathbf{z}) \,\|\, p(\mathbf{z} \mid \mathbf{x})\right)$$
   Optimal coordinate ascent (`CAVI`) update for coordinate $j$ holds $q_{-j}$ fixed:
   $$\ln q_j^*(z_j) = \mathbb{E}_{q_{-j}}\!\left[\ln p(\mathbf{x}, \mathbf{z})\right] + \text{const}$$
2. **Metropolis–Hastings (`MH`) Kernel (`Metropolis et al., 1953`; `Hastings, 1970`):** Given proposal $g(\mathbf{z}' \mid \mathbf{z})$, draw $\mathbf{z}' \sim g(\cdot \mid \mathbf{z})$ and accept with probability:
   $$\alpha(\mathbf{z}, \mathbf{z}') = \min\!\left(1,\ \frac{p(\mathbf{x}, \mathbf{z}')\,g(\mathbf{z} \mid \mathbf{z}')}{p(\mathbf{x}, \mathbf{z})\,g(\mathbf{z}' \mid \mathbf{z})}\right)$$
   - **Gibbs Sampling (`Geman & Geman, 1984`):** Cycles through exact full conditionals $g_j(z'_j \mid \mathbf{z}) = p(z'_j \mid \mathbf{z}_{-j}, \mathbf{x})$, yielding acceptance $\alpha \equiv 1$ everywhere!
3. **Hamiltonian Monte Carlo (`HMC`, `Duane et al., 1987`; `Neal, 2011`):** Augment $\mathbf{q} = \mathbf{z}$ with momentum $\mathbf{p} \sim \mathcal{N}(\mathbf{0}, \mathbf{M})$ and Hamiltonian $H(\mathbf{q}, \mathbf{p}) = -\ln p(\mathbf{x}, \mathbf{q}) + \frac{1}{2}\mathbf{p}^\top \mathbf{M}^{-1}\mathbf{p}$; integrate $L$ symplectic **Leapfrog** steps of size $\varepsilon$ (`preserving phase-space volume and time-reversibility`), accepting $(\mathbf{q}^*, -\mathbf{p}^*)$ with $\min(1, \exp(H(\mathbf{q}, \mathbf{p}) - H(\mathbf{q}^*, \mathbf{p}^*)))$.
4. **MCMC Convergence Diagnostics (`Gelman & Rubin, 1992`; `Vehtari et al., 2021`):** Across $M$ chains split into $2M$ half-chains of length $N$ with between-chain variance $B$ and within-chain variance $W$:
   $$\widehat{R} = \sqrt{\frac{\frac{N-1}{N}W + \frac{1}{N}B}{W}} \quad (\text{require } \widehat{R} < 1.01), \qquad \mathrm{ESS} = \frac{2MN}{1 + 2\sum_{k=1}^{\infty} \hat{\rho}_k}$$

---

### 3. Historical Background & Motivation
While conjugate models yield closed-form posteriors, realistic hierarchical and deep latent models require approximating $d$-dimensional integrals. **Metropolis, Rosenbluth, Rosenbluth, Teller & Teller** (`1953`, `DOI: 10.1063/1.1699114`) and **W. K. Hastings** (`1970`, `DOI: 10.1093/biomet/57.1.97`) invented Markov chain sampling via detailed balance without needing normalizing constants $p(\mathbf{x})$; **Stuart and Donald Geman** (`1984`, `DOI: 10.1109/TPAMI.1984.4767596`) popularized **Gibbs sampling**. In high dimensions $d \gg 10$, isotropic random-walk `MH` suffers diffusive slowdown ($\mathcal{O}(d^2)$ scaling), solved by **Duane et al.'s** (`1987`, `DOI: 10.1016/0370-2693(87)91197-X`) **Hybrid / Hamiltonian Monte Carlo**, **Radford Neal's** (`2011`, `arXiv:1206.1901`) statistical synthesis, and **Hoffman & Gelman's** (`2014`, `arXiv:1111.4246`) **No-U-Turn Sampler (`NUTS`)**. Parallel to `MCMC`, **Jordan et al.** (`1999`, `DOI: 10.1023/A:1007665907178`) and **Blei, Kucukelbir & McAuliffe** (`2017`, `DOI: 10.1080/01621459.2017.1285773`, `arXiv:1601.00670`) scaled optimization-based **Variational Inference** to massive datasets—while **Gelman & Rubin** (`1992`, `DOI: 10.1214/ss/1177011136`) and **Vehtari et al.** (`2021`, `DOI: 10.1214/20-BA1221`, `arXiv:1903.08008`) hardened Split-$\hat{R}$ and rank-normalized `ESS` convergence gates.

---

### 4. Mathematical Foundations
1. **Detailed Balance (Reversibility) Sufficient Condition:** A Markov transition kernel $K(\mathbf{z} \to \mathbf{z}')$ admits $\pi(\mathbf{z})$ as a stationary distribution if $\pi(\mathbf{z}) K(\mathbf{z} \to \mathbf{z}') = \pi(\mathbf{z}') K(\mathbf{z}' \to \mathbf{z})$ (`integrating over z gives` $\int \pi(\mathbf{z})K(\mathbf{z}\to\mathbf{z}')\mathrm{d}\mathbf{z} = \pi(\mathbf{z}')$). Together with irreducibility and aperiodicity (`ergodicity`), MCMC sample averages satisfy $\frac{1}{N}\sum_{t=1}^N h(\mathbf{z}^{(t)}) \xrightarrow{\text{a.s.}} \mathbb{E}_\pi[h(\mathbf{Z})]$ (`Markov Chain CLT`: variance inflates by integrated autocorrelation $\tau = 1 + 2\sum_{k=1}^\infty \rho_k$).
2. **Symplectic Conservation in `HMC` (`Liouville's Theorem`):** Each Leapfrog step is a composition of exact shear maps (`p <- p - (eps/2) grad U(q)`, `q <- q + eps M^-1 p`, `p <- p - (eps/2) grad U(q)`), each having Jacobian determinant identically $+1$, guaranteeing **exact volume preservation** (`no Jacobian term inside MH acceptance!`) and near-constant energy $H(\mathbf{q}, \mathbf{p})$ over long trajectories (`avoiding random-walk backtracking!`).
3. **Why Mean-Field `VI` Underestimates Correlated Posterior Variance:** Minimizing **reverse KL** $D_{\mathrm{KL}}(q \| p)$ is zero-forcing (`mode-seeking`, `Chapter 5 Section 5.4`): wherever $p(\mathbf{z}\mid\mathbf{x})$ is small along anti-correlated ridges, $q(\mathbf{z}) = \prod q_j(z_j)$ shrinks its marginal width to match the *conditional slice width* $\operatorname{Var}(z_j \mid z_{-j})$ rather than the true marginal width $\operatorname{Var}(z_j)$!

---

### 5. Detailed Theory & Structural Properties
1. **High-Dimensional Concentration & Typical Set Geometry (`Betancourt, 2017`):** In high dimensions ($d = 1,000$), almost all probability mass lives neither at the mode (`zero volume!`) nor in the deep tails (`zero density!`), but in a thin spherical shell (`the Typical Set`) where density $\times$ volume peaks. Random-walk `MH` proposes radially outward into near-zero density (`requiring tiny step size` $\propto d^{-1/2}$ $\implies \mathcal{O}(d^2)$ mixing!), whereas **`HMC`** uses $\nabla \ln p$ to surf smoothly *tangentially* along the typical set ($\mathcal{O}(d^{1/4})$ scaling!).
2. **Optimal `MH` & `HMC` Acceptance Rates (`Roberts, Gelman & Gilks, 1997`; `Beskos et al., 2013`):** Isotropic random-walk `MH` maximizes diffusion speed at $23.4\%$ acceptance in high $d$; `HMC` achieves optimal efficiency around **$65\%$–$80\%$** acceptance!
3. **Why Single-Chain Trace Plots Fool Practitioners:** A chain trapped inside one mode can look completely flat and stationary (`high apparent ESS`), whereas initializing $M \ge 4$ overdispersed chains and checking **Split-$\hat{R} < 1.01$** immediately flags unmixed modes or non-stationarity (`Vehtari et al., 2021`).

---

### 6. Step-by-Step Derivation
**Part A — Proof of `CAVI` Mean-Field Variance Collapse on Correlated Gaussian $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{\Sigma})$:**
1. Let $\mathbf{\Lambda} = \mathbf{\Sigma}^{-1}$ be the precision matrix (`so` $\ln p(\mathbf{z}) = -\frac{1}{2}\mathbf{z}^\top \mathbf{\Lambda}\mathbf{z} + \text{const}$).
2. Under factorized $q(\mathbf{z}) = q_1(z_1)q_2(z_2)$, expand the `CAVI` update $\ln q_1^*(z_1) = \mathbb{E}_{q_2}[\ln p(z_1, z_2)] + \text{const}$:
   $$\ln q_1^*(z_1) = -\frac{1}{2}\Lambda_{11} z_1^2 - \Lambda_{12} z_1 \mathbb{E}_{q_2}[z_2] + \text{const}$$
3. Recognize the quadratic Gaussian kernel $-\frac{1}{2\sigma_{q,1}^2}(z_1 - \mu_{q,1})^2$: reading off the $z_1^2$ coefficient immediately yields the **exact marginal variance of `VI`**:
   $$\sigma_{q,1}^2 = \frac{1}{\Lambda_{11}}$$
4. For bivariate Gaussian with correlation $\rho$ (`unit marginal variances` $\Sigma_{11}=\Sigma_{22}=1$), inverting $\mathbf{\Sigma} = \begin{bmatrix}1 & \rho \\ \rho & 1\end{bmatrix}$ gives $\mathbf{\Lambda} = \frac{1}{1-\rho^2}\begin{bmatrix}1 & -\rho \\ -\rho & 1\end{bmatrix}$, so $\Lambda_{11} = \frac{1}{1-\rho^2}$. Therefore:
   $$\sigma_{q,1}^2 = 1 - \rho^2 \ll 1 = \Sigma_{11} \qquad (\text{as } |\rho| \to 1,\ \text{VI marginal variance collapses toward } 0!)$$

**Part B — Proof of Metropolis–Hastings Detailed Balance (`and Gibbs Special Case`):**
1. For any $\mathbf{z} \neq \mathbf{z}'$, the transition kernel density is $K(\mathbf{z} \to \mathbf{z}') = g(\mathbf{z}' \mid \mathbf{z})\,\alpha(\mathbf{z}, \mathbf{z}')$.
2. Multiply by target $\pi(\mathbf{z}) = p(\mathbf{z} \mid \mathbf{x}) = \frac{p(\mathbf{x}, \mathbf{z})}{p(\mathbf{x})}$:
   $$\pi(\mathbf{z}) K(\mathbf{z} \to \mathbf{z}') = \frac{p(\mathbf{x}, \mathbf{z})}{p(\mathbf{x})}\, g(\mathbf{z}' \mid \mathbf{z}) \min\!\left(1,\ \frac{p(\mathbf{x}, \mathbf{z}')\,g(\mathbf{z} \mid \mathbf{z}')}{p(\mathbf{x}, \mathbf{z})\,g(\mathbf{z}' \mid \mathbf{z})}\right) = \frac{1}{p(\mathbf{x})}\min\!\left(p(\mathbf{x}, \mathbf{z})g(\mathbf{z}' \mid \mathbf{z}),\ p(\mathbf{x}, \mathbf{z}')g(\mathbf{z} \mid \mathbf{z}')\right)$$
3. The right-hand side is **perfectly symmetric** in $(\mathbf{z}, \mathbf{z}')$! Therefore $\pi(\mathbf{z})K(\mathbf{z} \to \mathbf{z}') = \pi(\mathbf{z}')K(\mathbf{z}' \to \mathbf{z})$ identically (`and unknown` $p(\mathbf{x})$ `cancels out!`).
4. For **Gibbs**, choosing $g(z'_j \mid \mathbf{z}) = \pi(z'_j \mid \mathbf{z}_{-j})$ makes $\frac{\pi(\mathbf{z}')g(\mathbf{z}\mid\mathbf{z}')}{\pi(\mathbf{z})g(\mathbf{z}'\mid\mathbf{z})} = \frac{\pi(z'_j\mid\mathbf{z}_{-j})\pi(\mathbf{z}_{-j})\,\pi(z_j\mid\mathbf{z}_{-j})}{\pi(z_j\mid\mathbf{z}_{-j})\pi(\mathbf{z}_{-j})\,\pi(z'_j\mid\mathbf{z}_{-j})} = 1 \implies \alpha \equiv 1$!

---

### 7. Intuitive Geometric & Conceptual Explanation
Picture a narrow diagonal canyon ($\rho = 0.90$) descending into $\mathbb{R}^2$:
- **Mean-Field `VI`** tries to squeeze an axis-aligned rectangle into the diagonal canyon without touching the walls—so the rectangle gets squashed down to the canyon's narrow orthogonal width ($1-\rho^2$), pretending we know the diagonal position much better than we do!
- **Random-Walk `MH`** stumbles blindly in small isotropic hops, bouncing against canyon walls and advancing painfully slowly; **Gibbs** zigzags strictly North–South then East–West (`slowing down when` $\rho \to 1$); **`HMC`** drops a frictionless marble with random momentum down the canyon walls so it glides effortlessly from end to end in one trajectory!

---

### 8. Worked Numerical Example
Verified on Python `3.14.0` (`seed=911`):
1. **Mean-Field `VI` Variance Collapse ($\rho = 0.85$, true $\Sigma_{11} = \Sigma_{22} = 1.0$):**
   - Exact `CAVI` coordinate variance converges analytically to $\sigma_{q,i}^2 = 1/\Lambda_{ii} = 1 - 0.85^2 = \mathbf{0.2775}$ (`underestimating true marginal variance by 3.60x and shrinking 95% interval widths by 47.3%!`).
2. **4-Chain $\times$ 1,000-Draw Sampler Race on Correlated 2D Gaussian ($\rho = 0.90$, $200$ burn-in steps, overdispersed starts $(\pm 2, \pm 2)$):**
   - **Random-Walk `MH` (`step = 0.4`):** Split-$\widehat{R} = \mathbf{1.1097}$ (`FAILED > 1.01!`), total `ESS` $= \mathbf{97}$ (`out of 4,000 draws`).
   - **Gibbs Sampler:** Split-$\widehat{R} = \mathbf{1.0083}$ (`< 1.01`), `ESS` $= \mathbf{408}$.
   - **Leapfrog `HMC` (`L = 8`, $\varepsilon = 0.22$):** Split-$\widehat{R} = \mathbf{1.0009}$ (`near-perfect chain mixing!`), **`ESS` $= \mathbf{1,931}$** (`nearly 20x more effective independent samples than RWMH and 4.7x more than Gibbs!`).

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np

rng = np.random.default_rng(911)

# 1. Exact Mean-Field CAVI marginal variance on rho=0.85 Gaussian
Prec_vi = np.linalg.inv(np.array([[1.0, 0.85], [0.85, 1.0]]))
var_vi_exact = 1.0 / Prec_vi[0, 0]

# 2. 4-chain race on rho=0.90 Gaussian: RWMH vs Gibbs vs Leapfrog HMC
rho = 0.90
Prec = np.linalg.inv(np.array([[1.0, rho], [rho, 1.0]]))
M, N, burn = 4, 1000, 200
inits = np.array([[-2.0, -2.0], [2.0, 2.0], [-2.0, 2.0], [2.0, -2.0]])

def diagnostics(chains: np.ndarray) -> tuple[float, float]:
    half = chains.shape[1] // 2
    split = np.vstack([chains[:, :half], chains[:, half:2 * half]])
    m_s, n_s = split.shape
    B = n_s * float(np.var(np.mean(split, axis=1), ddof=1))
    W = float(np.mean(np.var(split, axis=1, ddof=1)))
    rhat = math.sqrt((((n_s - 1.0) / n_s) * W + B / n_s) / W)
    ess = 0.0
    for c in range(m_s):
        y = split[c] - np.mean(split[c])
        v = float(np.dot(y, y)) / n_s
        acf = np.correlate(y, y, mode="full")[n_s - 1:] / (v * n_s)
        tau = 1.0
        for lag in range(1, min(60, n_s // 2), 2):
            pair = float(acf[lag] + acf[lag + 1])
            if pair <= 0.0:
                break
            tau += 2.0 * pair
        ess += n_s / max(1.0, tau)
    return rhat, ess

c_rw, c_gb, c_hmc = np.zeros((M, N)), np.zeros((M, N)), np.zeros((M, N))
for m in range(M):
    q = inits[m].copy()
    lp = -0.5 * float(q @ Prec @ q)
    for t in range(burn + N):
        prop = q + rng.normal(0.0, 0.4, size=2)
        lp_p = -0.5 * float(prop @ Prec @ prop)
        if math.log(float(rng.uniform())) < (lp_p - lp):
            q, lp = prop, lp_p
        if t >= burn:
            c_rw[m, t - burn] = q[0]

    q = inits[m].copy()
    sd_c = math.sqrt(1.0 - rho ** 2)
    for t in range(burn + N):
        q[0] = rng.normal(rho * q[1], sd_c)
        q[1] = rng.normal(rho * q[0], sd_c)
        if t >= burn:
            c_gb[m, t - burn] = q[0]

    q = inits[m].copy()
    for t in range(burn + N):
        p = rng.normal(size=2)
        qn, pn = q.copy(), p.copy()
        H0 = 0.5 * float(q @ Prec @ q) + 0.5 * float(p @ p)
        pn -= 0.5 * 0.22 * (Prec @ qn)
        for s in range(8):
            qn += 0.22 * pn
            if s < 7:
                pn -= 0.22 * (Prec @ qn)
        pn -= 0.5 * 0.22 * (Prec @ qn)
        H1 = 0.5 * float(qn @ Prec @ qn) + 0.5 * float(pn @ pn)
        if math.log(float(rng.uniform())) < (H0 - H1):
            q = qn
        if t >= burn:
            c_hmc[m, t - burn] = q[0]

rh_rw, es_rw = diagnostics(c_rw)
rh_gb, es_gb = diagnostics(c_gb)
rh_hm, es_hm = diagnostics(c_hmc)
print(f"CAVI var={var_vi_exact:.4f} | RWMH({rh_rw:.4f},{es_rw:.0f}) < Gibbs({rh_gb:.4f},{es_gb:.0f}) < HMC({rh_hm:.4f},{es_hm:.0f})")
assert math.isclose(var_vi_exact, 1.0 - 0.85 ** 2) and es_hm > es_gb > es_rw and rh_hm < 1.02
```

---

### 10. Important Libraries & Ecosystem Notes
- Modern Python probabilistic stacks (`PyMC`, `NumPyro`, `Stan` via `cmdstanpy`, `BlackJAX`) rely on `NUTS` (`Hoffman & Gelman, 2014`) for exact gradient-guided sampling and `ArviZ` for rank-normalized Split-$\widehat{R}$, bulk/tail `ESS`, and `PSIS-LOO-CV`—always run $\ge 4$ chains and reject samples if $\widehat{R} \ge 1.01$, `ESS < 400`, or **divergent transitions** (`symplectic energy blow-up in funnel geometries!`) appear!
- For Black-Box `VI` (`ADVI` / `PyTorch` `ELBO`), use the **reparameterization trick** (`z = mu + sigma * eps`, `rsample()`) rather than high-variance score-function `REINFORCE` gradients.

---

### 11. Computational Complexity
- **`VI` (`CAVI` / `ADVI`):** Scales linearly with mini-batch size ($\mathcal{O}(B \cdot d)$ per SGD step)—ideal for millions of rows, trading posterior variance calibration for speed.
- **`MCMC` (`RWMH` vs. `HMC`):** `RWMH` mixes in $\mathcal{O}(d^2)$ steps (`zero gradients`); `HMC`/`NUTS` mixes in $\mathcal{O}(d^{1/4})$ gradient steps (`$L$ gradients per draw`)—breaking down only when gradients vanish, discrete parameters exist (`require marginalization`), or strong multi-modality traps momentum.

---

### 12. Strengths & Weaknesses
- **Strengths:** `HMC` guarantees asymptotically exact posterior expectations, multi-modal detection via Split-$\widehat{R}$, and self-diagnostics (`divergent transitions pinpoint geometric curvature traps like Neal's funnel!`); `VI` scales seamlessly to massive deep latent architectures (`VAEs`, topic models).
- **Weaknesses:** Mean-field `VI` chronically underestimates posterior variance and ignores parameter correlations (`bad for uncertainty quantification unless using normalizing flows or full-rank covariance`); `MCMC` cannot mix efficiently across high-barrier discrete modes without tempering (`parallel tempering` / `SMC`).

---

### 13. Practical ML / AI Applications
- **Bayesian Hyperparameter Optimization (`Gaussian Processes` / `TPE`) & Uncertainty-Aware Neural Nets (`SWAG`, `Laplace`):** Propagating parameter covariance into predictive uncertainty prevents confident extrapolation out of distribution.
- **Bayesian Calibration of Reward Models & LLM Judges:** Estimating posterior uncertainty over human-preference Bradley–Terry weights (`Chapter 29`) catches poorly constrained prompt comparisons before RLHF updates.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Reporting Monte Carlo Standard Error (`MCSE`) or `VI` Intervals as True Posterior Spread:** `CAVI` on correlated variables collapses widths by $> 40\%$; single-chain `RWMH` without Split-$\widehat{R}$ hides slow non-convergence.
2. **Neglecting Centered vs. Non-Centered Reparameterization in Hierarchical `HMC` (`Neal's Funnel`):** Sampling $\theta_j \sim \mathcal{N}(\mu, \tau^2)$ directly creates sharp curvature spikes as $\tau \to 0$ (`divergences!`); reparameterize via $\theta_j = \mu + \tau z_j,\ z_j \sim \mathcal{N}(0, 1)$ (`Chapter 21/24` residual decoupling!).
3. **Discarding Detailed Balance by Adapting Step Size During Sampling:** Continuous step-size tuning after warm-up breaks Markov stationarity—freeze $\varepsilon$ and mass matrix $\mathbf{M}$ strictly at the end of warm-up!

---

### 15. Cross-Domain Connections
- **Information Theory (`Chapter 5, Section 5.4 & 5.10`):** `VI` minimizes reverse KL (`mode-seeking`); **Expectation Propagation (`EP`)** minimizes local forward KL (`mode-covering`), recovering true marginal variances at the cost of non-guaranteed convergence.
- **Differential Equations & Symplectic Physics (`Chapter 6`):** Leapfrog integration is a second-order symplectic Verlet ODE integrator conserving a nearby modified Hamiltonian $\tilde{H}_\varepsilon$.

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Stein Variational Gradient Descent (`SVGD`)** bridging particle `VI` and `MCMC`, **Pathfinder Quasi-Newton Variational Initialization** (`Zhang et al., 2022`), and **Subsampling / Stochastic-Gradient `HMC` (`SGHMC`)** with friction control.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [optimizer_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/optimizer_agent.py#L46-L134) issues rule-based hyperparameter heuristics (`e.g., threshold 0.50 -> 0.60 - 0.65`, static `search_space` dicts) and [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L283-L291) runs `RandomizedSearchCV` (`n_iter=2` or `3`), with zero Bayesian posterior surrogate modeling (`VI`/`HMC`) over hyperparameter response surfaces or model uncertainty.
  - **`Proposed / Research Extension`:** Couple `OptimizerAgent`'s `default_trial_budget = 15` ([optimizer_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/optimizer_agent.py#L33)) with a Bayesian surrogate posterior (`Thompson sampling` or Laplace/VI posterior over validation loss) and strictly require Split-$\widehat{R} < 1.01$ & `ESS >= 400` whenever DataMate runs Bayesian posterior estimation modules in downstream research notebooks.

---

## 9.12 Sequential Hypothesis Testing, `SPRT`, $e$-Values & Anytime-Valid Confidence Sequences

### 1. Topic Title & Taxonomy
- **Topic Title:** Sequential Probability Ratio Test (`SPRT`), Martingale Betting & $e$-Values, Ville's Inequality, and Anytime-Valid Confidence Sequences (`CS`)
- **Hierarchical Taxonomy:** Statistical Intelligence -> Inferential Statistics -> Safe Anytime-Valid Inference (`SAVI`)
- **Core Relationship:** Replaces fragile fixed-sample $p$-values (which shatter under peeking, `Section 9.5`) with non-negative supermartingales (`e`-processes) and **Ville's Inequality** $\mathbb{P}(\exists t: E_t \ge 1/\alpha) \le \alpha$, enabling continuous optional stopping, adaptive sampling, and sequential `A/B` & LLM evaluation with zero Type I error inflation!

---

### 2. Formal Definition
Let $(\mathcal{F}_t)_{t \ge 0}$ be the natural data filtration $\mathcal{F}_t = \sigma(X_1, \dots, X_t)$ (`with arbitrary data-dependent stopping time` $\tau$):
1. **Wald's Sequential Probability Ratio Test (`SPRT`, `Wald, 1945`):** Testing simple $H_0: X_i \sim f_0$ vs. $H_1: X_i \sim f_1$ with error bounds $(\alpha, \beta)$ (`thresholds` $A = \frac{1-\beta}{\alpha},\ B = \frac{\beta}{1-\alpha}$), maintain log-likelihood ratio $S_t = \sum_{i=1}^t \ln\frac{f_1(X_i)}{f_0(X_i)}$:
   - Stop & reject $H_0$ if $S_t \ge \ln A$; stop & accept $H_0$ if $S_t \le \ln B$; otherwise collect $X_{t+1}$.
2. **$e$-Value & $e$-Process (`Vovk & Wang, 2021`; `Ramdas et al., 2023`; `Grünwald et al., 2024`):**
   - A non-negative random variable $E \ge 0$ is an **$e$-value** for null $\mathcal{P}_0$ if $\sup_{P \in \mathcal{P}_0}\mathbb{E}_P[E] \le 1$ (`expected wealth under null never grows!`).
   - An adapted non-negative process $(E_t)_{t \ge 0}$ with $E_0 = 1$ is an **$e$-process** if $\mathbb{E}_P[E_\tau] \le 1$ for *every* stopping time $\tau$ (`including any non-negative supermartingale` $\mathbb{E}_P[E_t \mid \mathcal{F}_{t-1}] \le E_{t-1}$).
   - **Anytime-Valid Rejection Rule:** Reject $H_0$ whenever $E_\tau \ge \frac{1}{\alpha}$!
3. **Anytime-Valid Confidence Sequence (`CS`, `Howard et al., 2021`):** A sequence of intervals $(C_t)_{t \ge 1}$ satisfying uniform time-simultaneous coverage:
   $$\mathbb{P}_\theta\!\left(\forall t \ge 1:\ \theta \in C_t\right) \ge 1 - \alpha \iff \mathbb{P}_\theta\!\left(\exists t \ge 1:\ \theta \notin C_t\right) \le \alpha$$
   For $[0, 1]$-bounded (`hence` $\sigma^2 = 1/4$ `sub-Gaussian`) i.i.d. observations $X_i$ with empirical mean $\hat{\mu}_t = \frac{1}{t}\sum_{i=1}^t X_i$, mixing Gaussian exponential martingales over $\lambda \sim \mathcal{N}(0, 1/\rho_0)$ ($\rho_0 > 0$) gives the exact closed-form normal-mixture `CS`:
   $$C_t = \left[\hat{\mu}_t \pm \frac{1}{t}\sqrt{2\!\left(\frac{t}{4} + \rho_0\right)\ln\!\left(\frac{1}{\alpha}\sqrt{\frac{t/4 + \rho_0}{\rho_0}}\right)}\right]$$

---

### 3. Historical Background & Motivation
During World War II, **Abraham Wald** (`1945`, `DOI: 10.1214/aoms/1177731118`) proved that sequential sampling via `SPRT` cuts average sample sizes roughly in half relative to fixed-horizon Neyman–Pearson tests at identical $(\alpha, \beta)$ (`initially classified as a military secret!`). Later, **Herbert Robbins** and **Tze Leung Lai** introduced **confidence sequences** via mixture martingales, building on **Jean Ville's** maximal inequality. Over the past decade, **Aaditya Ramdas, Glenn Shafer, Vladimir Vovk, Steven Howard, and Peter Grünwald** unified these ideas into **Safe, Anytime-Valid Inference (`SAVI`)** (**Howard et al., 2021**, `DOI: 10.1214/20-AOS1991`, `arXiv:1810.08240`; **Vovk & Wang, 2021**, `DOI: 10.1214/20-AOS2020`, `arXiv:1912.06116`; **Ramdas et al., 2023**, `DOI: 10.1214/23-STS894`, `arXiv:2210.01948`; **Grünwald et al., 2024**, `DOI: 10.1093/jrsssb/qkae011`, `arXiv:1906.07801`), powering modern streaming A/B platforms and sequential LLM evaluation!

---

### 4. Mathematical Foundations
1. **Ville's Maximal Inequality (`Howard et al., 2021`):** If $(M_t)_{t \ge 0}$ is a non-negative supermartingale with respect to filtration $(\mathcal{F}_t)$ and $M_0 = 1$, then for *every* threshold $c > 1$:
   $$\mathbb{P}\!\left(\sup_{t \ge 0} M_t \ge c\right) \le \frac{\mathbb{E}[M_0]}{c} = \frac{1}{c}$$
   Setting $c = 1/\alpha$ gives **time-uniform Type I error $\le \alpha$ across ALL stopping times $\tau$ simultaneously** (`no peeking correction needed!`).
2. **Wald's Fundamental `SPRT` Inequalities (Neglecting Boundary Overshoot):** For likelihood ratio $L_t = \prod_{i=1}^t \frac{f_1(X_i)}{f_0(X_i)}$, under $H_0$, $L_t$ is an exact non-negative **martingale** with $\mathbb{E}_0[L_t] = 1$! By optional stopping:
   $$\alpha = \mathbb{P}_0(L_\tau \ge A) \le \frac{1}{A}, \qquad 1 - \alpha \approx A_{\text{eff}} \dots \implies \frac{\alpha}{1-\beta} \le \frac{1}{A} \implies A \le \frac{1-\beta}{\alpha},\ B \ge \frac{\beta}{1-\alpha}$$
   (`Using` $A = (1-\beta)/\alpha$ `and` $B = \beta/(1-\alpha)$ `keeps actual errors` $\alpha' + \beta' \le \alpha + \beta$ `with tiny overshoot adjustments in discrete steps!`).
3. **$e$-Value vs. $p$-Value Combination & Calibration:**
   - **Averaging $e$-values is ALWAYS valid (`even under arbitrary dependence!`):** If $E^{(1)}, \dots, E^{(m)}$ are $e$-values, $\bar{E} = \frac{1}{m}\sum_{k=1}^m E^{(k)}$ has $\mathbb{E}[\bar{E}] \le 1$ (`impossible for p-values—2*mean(p) is invalid!`!).
   - **Multiplying independent/sequential $e$-values is ALWAYS valid:** $E_t = \prod_{i=1}^t E_i$ forms a supermartingale whenever $\mathbb{E}[E_i \mid \mathcal{F}_{i-1}] \le 1$.
   - **Calibrating $e \leftrightarrow p$:** $p = \min(1, 1/E)$ is always a valid $p$-value (Markov's inequality); conversely, mapping $p \mapsto \kappa p^{\kappa - 1}$ ($\kappa \in (0, 1)$, e.g. $0.5 p^{-1/2}$) calibrates a $p$-value to an $e$-value (`losing logarithmic strength relative to direct likelihood ratios`).

---

### 5. Detailed Theory & Structural Properties
1. **Optimal Expected Stopping Time of `SPRT` (`Wald–Wolfowitz Theorem, 1948`):** Among *all* sequential or fixed-sample tests of simple $H_0$ vs. $H_1$ achieving error probabilities $\le (\alpha, \beta)$, **`SPRT` uniquely minimizes BOTH $\mathbb{E}_0[\tau]$ and $\mathbb{E}_1[\tau]$**! By Wald's identity, $\mathbb{E}_1[\tau] \approx \frac{(1-\beta)\ln A + \beta\ln B}{D_{\mathrm{KL}}(f_1 \| f_0)}$—scaling inversely with KL divergence (`Chapter 5`)!
2. **Mixture Supermartingale Growth (`Asymptotic Sharpness` $\sqrt{t\ln\ln t}$):** While fixed-$t$ Hoeffding intervals shrink as $\mathcal{O}(\sqrt{\ln(1/\alpha)/t})$, the normal-mixture confidence sequence widens by only an $\mathcal{O}(\sqrt{\ln t})$ factor (`or` $\mathcal{O}(\sqrt{\ln\ln t})$ `via stitched geometric epochs`, `Howard et al., 2021`)—paying an astonishingly tiny penalty for *infinite* anytime validity across $t = 1, 2, 3, \dots, \infty$!
3. **Why $e$-Values Match Betting Against the Null (`Shafer, 2021`):** Interpret $E_t$ as a fair gambler's bankroll starting at $\$1$ wagering under null probabilities $P_0$: since every honest bet under $P_0$ has $\mathbb{E}_0[\text{return}] \le 1$, reaching $\$20$ (`$E_\tau \ge 1/0.05$`) happens with probability at most $5\%$ regardless of *when* the gambler quits—whether after 5 trials or 50,000 trials!

---

### 6. Step-by-Step Derivation
**Part A — Proof of Ville's Inequality & Anytime-Valid Rejection (`E_tau >= 1/alpha`):**
1. Let $(M_t)_{t \ge 0}$ be a non-negative supermartingale ($\mathbb{E}[M_t \mid \mathcal{F}_{t-1}] \le M_{t-1}$, $M_0 = 1$) and fix any stopping time $\tau_c := \inf\{t \ge 0 : M_t \ge c\}$ (`for` $c > 1$), capped at deterministic horizon $T$: $\tau_c \wedge T := \min(\tau_c, T)$.
2. Because $\tau_c \wedge T$ is a bounded stopping time, Doob's Optional Stopping Theorem gives $\mathbb{E}[M_{\tau_c \wedge T}] \le \mathbb{E}[M_0] = 1$.
3. Since $M_{\tau_c \wedge T} \ge 0$ everywhere and $M_{\tau_c \wedge T} \ge c$ on the event $\{\tau_c \le T\}$:
   $$1 \ge \mathbb{E}[M_{\tau_c \wedge T}] \ge \mathbb{E}\!\left[M_{\tau_c \wedge T}\,\mathbf{1}_{\{\tau_c \le T\}}\right] \ge c\,\mathbb{P}(\tau_c \le T) \implies \mathbb{P}\!\left(\max_{0 \le t \le T} M_t \ge c\right) \le \frac{1}{c}$$
4. Letting $T \to \infty$ (`monotone continuity of probability`), $\mathbb{P}(\exists t \ge 0 : M_t \ge c) \le \frac{1}{c}$. Setting $c = 1/\alpha$ guarantees $\mathbb{P}(\exists t : E_t \ge 1/\alpha) \le \alpha$!

**Part B — Exact Derivation of the Normal-Mixture Supermartingale `CS` for $[0,1]$-Bounded Observations:**
1. Let $X_i \in [0, 1]$ have conditional mean $\mu$. By Hoeffding's lemma (`Chapter 3 / 8`), $X_i - \mu$ is $\sigma = 1/2$ sub-Gaussian (`since` $\mathrm{range} = 1$), so $\mathbb{E}[\exp(\lambda(X_i - \mu)) \mid \mathcal{F}_{i-1}] \le \exp(\lambda^2/8)$ for all $\lambda \in \mathbb{R}$.
2. Hence for every fixed $\lambda \in \mathbb{R}$, $Z_t(\lambda) := \exp\!\left(\lambda S_t - \frac{\lambda^2}{2} v_t\right)$ where $S_t = \sum_{i=1}^t (X_i - \mu)$ and $v_t = \frac{t}{4}$ is a non-negative supermartingale with $Z_0(\lambda) = 1$.
3. Integrate over Gaussian mixing prior $\lambda \sim \mathcal{N}(0, 1/\rho_0)$ (`Tonelli's theorem preserves the supermartingale property and` $M_0 = 1$!):
   $$M_t(\mu) = \int_{-\infty}^{\infty} \exp\!\left(\lambda S_t - \frac{\lambda^2}{2}v_t\right) \sqrt{\frac{\rho_0}{2\pi}} \exp\!\left(-\frac{\rho_0 \lambda^2}{2}\right)\mathrm{d}\lambda = \sqrt{\frac{\rho_0}{v_t + \rho_0}}\exp\!\left(\frac{S_t^2}{2(v_t + \rho_0)}\right)$$
4. Applying Ville's Inequality ($M_t(\mu) < 1/\alpha\ \forall t$ with probability $\ge 1-\alpha$) and solving $\sqrt{\frac{\rho_0}{v_t + \rho_0}}\exp\!\left(\frac{S_t^2}{2(v_t + \rho_0)}\right) < \frac{1}{\alpha}$ for $|S_t|/t = |\hat{\mu}_t - \mu|$ produces the exact closed-form anytime-valid `CS`!

---

### 7. Intuitive Geometric & Conceptual Explanation
Fixed-sample testing draws two parallel horizontal lines (`+-1.96`), which an honest random walk inevitably crosses if watched long enough (`peeking fails!`). A **Confidence Sequence** draws a gentle **trumpet / curved boundary** widening by $\sqrt{\ln t}$ relative to $\sqrt{t}$, wrapping around the Law of the Iterated Logarithm envelope so that even an adversary monitoring every single incoming sample and stopping at the absolute worst peak gets fooled at most $\alpha = 5\%$ of the time across *all eternity*! Meanwhile, **`SPRT`** acts like a twin-gate thermostat: stop early and celebrate if evidence crosses $+\ln A$, stop early and abort if it sinks below $\ln B$, saving half the GPU/human evaluation budget!

---

### 8. Worked Numerical Example
Verified on Python `3.14.0` (`seed=912`):
1. **Wald's `SPRT` ($H_0: p = 0.50$ vs. $H_1: p = 0.65$, target $\alpha = 0.05, \beta = 0.10$, `1,000` streams):**
   - Exact Wald boundaries: $\ln A = \ln(0.90/0.05) = \mathbf{2.890}$, $\ln B = \ln(0.10/0.95) = \mathbf{-2.251}$.
   - Matching fixed-horizon one-sided test requires **$n_{\text{fixed}} = 92$** observations.
   - Sequential `SPRT` under $H_0$: empirical Type I error $= \mathbf{0.044} \le 0.05$ with average stopping time $\mathbb{E}_0[N] = \mathbf{44.7}$ (`51% savings!`).
   - Sequential `SPRT` under $H_1$: empirical power $= \mathbf{0.906} \ge 0.90$ with average stopping time $\mathbb{E}_1[N] = \mathbf{54.9}$ (`40% fewer samples than fixed n = 92!`).
2. **Anytime-Valid Normal-Mixture `CS` vs. Naive Continuous Peeking (`2,000` Null Bernoulli($0.50$) Streams, $T = 600$, $\rho_0 = 0.5, \alpha = 0.05$):**
   - **Naive continuous $z$-interval peeking** (`checking every step t = 10..600`): miscoverage explodes to **$49.8\%$** (`nearly 10x nominal 5%!`).
   - **Anytime-valid mixture `CS`** (`checked at EVERY step t = 1..600!`): cumulative miscoverage stays strictly safe at **$2.9\%$ ($\le 5.0\%$)**!

---

### 9. Runnable Python Implementation
```python
import math
import numpy as np
import scipy.stats as sp_stats

rng = np.random.default_rng(912)

# 1. Wald SPRT: H0 p=0.50 vs H1 p=0.65 (alpha=0.05, beta=0.10)
p0, p1, alpha, beta = 0.50, 0.65, 0.05, 0.10
logA, logB = math.log((1.0 - beta) / alpha), math.log(beta / (1.0 - alpha))
w1, w0 = math.log(p1 / p0), math.log((1.0 - p1) / (1.0 - p0))

def sim_sprt(p_gen: float, trials: int = 1000, max_t: int = 1000) -> tuple[float, float]:
    rej, ns = 0, []
    for _ in range(trials):
        llr = 0.0
        for t, x in enumerate(rng.binomial(1, p_gen, size=max_t), start=1):
            llr += w1 if x == 1 else w0
            if llr >= logA:
                rej += 1; ns.append(t); break
            if llr <= logB:
                ns.append(t); break
        else:
            ns.append(max_t)
    return rej / trials, float(np.mean(ns))

fpr_s, en0 = sim_sprt(p0)
pwr_s, en1 = sim_sprt(p1)
n_fix = math.ceil((float(sp_stats.norm.ppf(1.0 - alpha)) * math.sqrt(p0 * (1 - p0))
                   + float(sp_stats.norm.ppf(1.0 - beta)) * math.sqrt(p1 * (1 - p1))) ** 2 / ((p1 - p0) ** 2))

# 2. Normal-Mixture Anytime-Valid CS vs Naive Peeking across t=1..600 (2000 null runs)
rho0, T = 0.5, 600
streams = rng.binomial(1, 0.5, size=(2000, T))
tg = np.arange(1, T + 1)[None, :]
sc = np.cumsum(streams - 0.5, axis=1)
vg = tg / 4.0
rad_cs = np.sqrt(2.0 * (vg + rho0) * np.log((1.0 / 0.05) * np.sqrt((vg + rho0) / rho0))) / tg
miscov_cs = float(np.mean(np.any(np.abs(sc / tg) >= rad_cs, axis=1)))

mu_t = np.cumsum(streams, axis=1)[:, 9:] / np.arange(10, T + 1)[None, :]
se_t = np.sqrt(np.maximum(mu_t * (1.0 - mu_t), 1e-6) / np.arange(10, T + 1)[None, :])
miscov_peek = float(np.mean(np.any(np.abs(mu_t - 0.5) >= 1.959963984540054 * se_t, axis=1)))

print(f"SPRT: H0 FPR={fpr_s:.3f} (E[N]={en0:.1f}), H1 Power={pwr_s:.3f} (E[N]={en1:.1f} < fixed {n_fix}) | CS={miscov_cs:.3f} vs peek={miscov_peek:.3f}")
assert fpr_s <= 0.055 and pwr_s >= 0.88 and en1 < n_fix
assert miscov_cs <= 0.05 and miscov_peek > 0.30
```

---

### 10. Important Libraries & Ecosystem Notes
- No standard `scipy.stats` function currently implements `SPRT` or normal-mixture confidence sequences (`specialized Python libraries like confseq implement Howard et al. 2021 empirical-Bernstein / stitched CS boundaries`), yet the exact closed-form normal-mixture `CS` above requires only `numpy`/`math` in 3 lines of code!
- Note `rho0` acts as a tuning parameter optimizing tightness around target sample horizon $t^*$ (`choosing` $\rho_0 \approx \frac{t^*}{4 \ln(1/\alpha)}$ `minimizes CS radius right at` $t^*$, `Howard et al., 2021`).

---

### 11. Computational Complexity
- Updating `SPRT` log-likelihood ratio or normal-mixture $e$-process and `CS` radius per streaming sample: $\mathcal{O}(1)$ time and $\mathcal{O}(1)$ state memory (`just running sum S_t and count t!`).

---

### 12. Strengths & Weaknesses
- **Strengths:** Completely immune to optional stopping, data-dependent sample sizing, and continuous dashboard peeking (`exact` $\le \alpha$ `error guarantee`); `SPRT` saves $35\%$–$55\%$ sample cost in online A/B tests and costly LLM-as-a-Judge evaluation runs; $e$-values combine effortlessly across dependent batches by averaging!
- **Weaknesses:** Anytime-valid `CS`s are slightly wider at a pre-committed fixed $N$ (`paying a` $\sim\sqrt{\ln N}$ `safety premium`) when peeking is genuinely impossible (`e.g., offline fixed benchmark`); Wald's `SPRT` can run indefinitely if true $\mu$ lies strictly between $H_0$ and $H_1$ (`unless truncated or switched to mixture/composite e-values`).

---

### 13. Practical ML / AI Applications
- **Sequential LLM & Agent Canary Evaluation (`Cost-Aware Evals`):** Stopping an expensive LLM-judge evaluation early once an $e$-process proves a candidate prompt degrades or strictly beats baseline saves thousands of API tokens without biasing pass rates (`Ramdas et al., 2023`; `Grünwald et al., 2024`).
- **Continuous Guardrail & Hallucination Monitoring:** Monitoring streaming RAG citation faithfulness with anytime-valid `CS` bounds eliminates pager fatigue from continuous dashboard checking.

---

### 14. Common Implementation Mistakes & Pitfalls
1. **Mixing Fixed-$N$ `p`-Values with Early Stopping:** Rejecting whenever `p_t < 0.05` in a streaming loop destroys $\alpha$ (`49.8%` false positives in our simulation!); use $e$-processes ($E_t \ge 1/\alpha$) or `CS` exclusion whenever stopping time depends on the data!
2. **Choosing $\rho_0$ Arbitrarily Too Small or Large Without Target-Horizon Scaling:** An extreme $\rho_0 = 10^{-8}$ inflates early-$t$ widths unnecessarily; match $\rho_0$ to the variance scale of your expected experiment size (`e.g.,` $t^* / 4$ `or stitched boundaries`).
3. **Forgetting Empirical-Bernstein Variance Adaptation (`When True Variance << 1/4`):** If true success rate is near $p = 0.01$ (`variance ~ 0.01 << 0.25`), the constant $\sigma^2 = 1/4$ Hoeffding mixture `CS` is $5\times$ wider than necessary—switch to predictable **empirical-Bernstein $e$-processes** (`Howard et al., 2021`)!

---

### 15. Cross-Domain Connections
- **Multiple Testing (`Section 9.6`):** Averaging $m$ $e$-values or running **Online `e`-BH** (`Wang & Ramdas, 2022`) generalizes `FDR` control seamlessly across dependent sequential tests!
- **Bayesian Hypothesis Testing (`Section 9.9`):** **Every Bayes Factor $\mathrm{BF}_{10}$ under a simple null $H_0$ IS mathematically an $e$-value** (`since` $\mathbb{E}_{H_0}[\int f_1(x|\theta)\pi(\theta)d\theta / f_0(x)] = \int \pi(\theta)\int f_1(x|\theta)dx d\theta = 1$!)—unifying Bayesian marginal likelihood ratios with frequentist anytime-valid guarantees (`Grünwald et al., 2024`)!

---

### 16. Advanced Research Directions & DataMate Integration
- **Research Directions:** **Growth-Rate Optimal (`GRO`) Safe `e`-Variables (`Grünwald et al., 2024`)** maximizing expected log-wealth $\mathbb{E}_1[\ln E]$ (exact Kelly betting optimality!) and **Empirical-Bernstein Predictable Confidence Sequences (`Howard et al., 2021`)** adapting width automatically to small variances.
- **HOW THIS COULD BE USED IN DATAMATE:**
  - **`Confirmed in codebase`:** [selector.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evolution/selector.py#L12-L84) evaluates `EvolutionCandidate` runs against `parent_result` via deterministic point-score sorting (`best_score <= parent_score`) across sequential evolution cycles without hypothesis testing, confidence bounds, or optional-stopping protection; [evaluation.py](file:///C:/Users/TONY/Downloads/DataMate/backend/intelligence/evaluation.py#L78-L116) logs single-point `SuccessRateMetric` / `ExactMatchMetric` values; and [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L32-L34) leaves `a_b_test` unimplemented.
  - **`Proposed / Research Extension`:** Implement `a_b_test` in [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L32-L34) and gate candidate promotion in [selector.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evolution/selector.py#L60-L84) using a **paired binomial / bounded-$[0,1]$ mixture $e$-process** (`promoting an evolved candidate only when cumulative e-value` $E_t \ge 1/\alpha$ `or anytime-valid CS lower bound on` $\Delta_{\text{success}} > 0$!), enabling DataMate's self-evolution loop to stop early on clear winners/losers without overfitting noisy evaluation slices (`AGENTS.md` Sections 19, 22, 35).

---

## Chapter 9 Synthesis: Frequentist & Bayesian Inferential Decision Matrix

| Analytical Need / Failure Mode | Canonical Method (`9.1–9.12`) | Governing Equation / Bound | Critical Failure Trap | Confirmed vs. Proposed DataMate Integration |
|---|---|---|---|---|
| **Minimum-Variance Unbiased Estimation** | **Rao–Blackwell & Delta Method** (`9.1`) | $\hat{\theta}_{\mathrm{RB}} = \mathbb{E}[\tilde{\theta}\mid T]$; $\operatorname{Var}(g(\mathbf{T}_n)) \approx \mathbf{J}_g \mathbf{\Sigma}_n \mathbf{J}_g^\top$ | Applying naive Bernoulli SE to clustered queries or mixing `ddof=0/1` | [forecaster_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/forecaster_agent.py#L75-L101) (`ddof=0 -> ddof=2`); propose cluster Delta SE in [evaluation.py](file:///C:/Users/TONY/Downloads/DataMate/backend/intelligence/evaluation.py#L78-L116) |
| **Efficiency Limits & Misspecified SEs** | **Fisher Info, `CRLB` & Sandwich** (`9.2`) | $\operatorname{Cov}(\mathbf{T}) \succeq \mathcal{I}_n^{-1}$; $\mathbf{A}^{-1}\mathbf{B}\mathbf{A}^{-1}$ | Using `BFGS` `hess_inv` or ignoring misspecification ($\mathbf{A} \neq \mathbf{B}$) | [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L51-L131) (`Logistic`/`Ridge`); propose collinearity/sandwich diagnostics in [statistical_analyst_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/statistical_analyst_agent.py#L73-L132) |
| **Likelihood Estimation & Boundary CIs** | **`MLE`, `MoM` & Profile Likelihood** (`9.3`) | $\widehat{g(\theta)}_{\mathrm{MLE}} = g(\hat{\theta}_{\mathrm{MLE}})$; $2[\ell(\hat{\theta}) - \ell_p(\psi)] \le \chi^2_{r, 1-\alpha}$ | Support boundary (`Unif`), Neyman–Scott, or unbounded GMM (`sigma -> 0`) | [reranker.py](file:///C:/Users/TONY/Downloads/DataMate/backend/retrieval/reranker.py#L28-L45); propose 1D `MLE` temperature/Platt calibration with profile CIs (`AGENTS.md` Section 14) |
| **Optimal Power & Nested Testing** | **Neyman–Pearson, `UMP` & Wilks `LRT`** (`9.4`) | Reject if $f_1/f_0 > k$; $-2\ln\Lambda \xrightarrow{d} \chi^2_r$ | Boundary $\frac{1}{2}\delta_0 + \frac{1}{2}\chi^2_1$, Hauck–Donner Wald failure | Propose nested `LRT` & Split-`LRT` (`Wasserman et al., 2020`) feature-block gating in [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L283-L360) |
| **Calibrated Intervals & Experiment Sizing** | **Wilson Score, `MDE` & Power** (`9.5`) | Wilson score root; $n \propto (z_{\alpha/2}+z_\beta)^2 / \Delta^2$ | Wald `[0,0]` boundary collapse; peeking FPR explosion (`29%+`) | [stats.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/stats.py#L27-L34) (`stubs`); [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L85-L86) (`Wald -> t/Wilson`) |
| **Multi-Column & Multi-Arm Testing** | **Holm–Bonferroni, `BH-FDR` & `BY`** (`9.6`) | Holm $\alpha/(m-i+1)$; `BH` $p_{(i)} \le \frac{i}{m}q$ | Unadjusted `ks_2samp` / `pearsonr` loops (`FWER -> 1`); small-$m$ Storey noise | **Critical Fix:** [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L28-L47) & [statistical_analyst_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/statistical_analyst_agent.py#L96-L131) (`add BH/Holm`) |
| **Two-Sample & Sparse Categorical Tests** | **Welch's $t$ & Fisher's Exact** (`9.7`) | Welch $\nu$; $\mathbb{P}(A=a \mid R_1, C_1, N)$ | Pooled Student $t$ FPR (`35%` heteroscedastic); Pearson $\chi^2$ when $E_{ij} < 5$ | **Confirmed:** [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L108) (`equal_var=False`); propose `chi2`/`fisher_exact` |
| **Prior Updating & Predictive Beliefs** | **Conjugates, Jeffreys & `BvM`** (`9.8`) | $\pi_J \propto \sqrt{\det\mathcal{I}}$; $\mathrm{TV}(P_n, \mathcal{N}) \to 0$ | Improper priors or ignoring epistemic uncertainty in predictions | [drift_monitor.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evaluation/drift_monitor.py#L49-L63) (`arbitrary < 0.6` -> Beta–Binomial predictive posterior) |
| **Intervals, Evidence & Model Selection** | **`HPD`, Bayes Factor, `BIC`/`WAIC`/`LOO`** (`9.9`) | Savage–Dickey $\mathrm{BF}_{01}$; $\mathrm{WAIC} = -2(\mathrm{lppd} - p_{\mathrm{WAIC}})$ | Harmonic-mean evidence instability; Lindley's paradox on huge $\tau^2$ | Propose `WAIC`/`PSIS-LOO` & Savage–Dickey `ROPE` gates in [model_evaluator.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/model_evaluator.py#L332-L360) |
| **Multi-Group Partial Pooling** | **Empirical Bayes & James–Stein** (`9.10`) | $\hat{p}_j^{\mathrm{EB}} = \frac{k_j + \hat{\alpha}}{n_j + \hat{\alpha} + \hat{\beta}}$; $\left(1 - \frac{d-2}{\|X\|^2}\right)_+ X$ | Ranking cohorts by raw noisy small-$n$ pass rates (`6/6=100%`) | Propose Empirical-Bayes arm/slice shrinkage across [treatment_optimization_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/domain_pavilion/treatment_optimization_agent.py#L95-L98) & [evaluation.py](file:///C:/Users/TONY/Downloads/DataMate/backend/intelligence/evaluation.py#L78-L116) |
| **Posterior Computation & Diagnostics** | **`CAVI`, `MH`, `Gibbs`, `HMC`, Split-$\widehat{R}$** (`9.11`) | `ELBO` ascent; Leapfrog `HMC`; $\widehat{R} < 1.01$, `ESS` $\ge 400$ | Mean-field variance collapse ($1-\rho^2$); `RWMH` slow mixing | [optimizer_agent.py](file:///C:/Users/TONY/Downloads/DataMate/backend/agents/room3_analysis/optimizer_agent.py#L38-L134) (`heuristic tuning` -> Bayesian surrogate posterior) |
| **Anytime-Valid Sequential Evaluation** | **`SPRT`, $e$-Values & Mixture `CS`** (`9.12`) | Ville $\mathbb{P}(\exists t: M_t \ge 1/\alpha) \le \alpha$; mixture `CS` | Optional-stopping peeking (`49.8%` FPR) or scalar evolution promotion | **Critical Upgrade:** [selector.py](file:///C:/Users/TONY/Downloads/DataMate/backend/evolution/selector.py#L60-L84) (`scalar best_score > parent_score` -> `e`-process / `CS` gate) |

---

## Chapter 9 Complete Verified References

1. G. Casella & R. L. Berger, *Statistical Inference* (2nd ed.), Duxbury / Brooks-Cole, 2002, ISBN `978-0534243128`.
2. E. L. Lehmann & G. Casella, *Theory of Point Estimation* (2nd ed.), Springer, 1998, ISBN `978-0387985022`.
3. A. W. van der Vaart, *Asymptotic Statistics*, Cambridge University Press, 1998, ISBN `978-0521784504`.
4. E. L. Lehmann & J. P. Romano, *Testing Statistical Hypotheses* (3rd ed.), Springer, 2005, ISBN `978-0387988645`.
5. H. Cramér, *Mathematical Methods of Statistics*, Princeton University Press, 1946, ISBN `978-0691080048`.
6. A. Gelman, J. B. Carlin, H. S. Stern, D. B. Dunson, A. Vehtari & D. B. Rubin, *Bayesian Data Analysis* (3rd ed.), Chapman and Hall/CRC, 2013, ISBN `978-1439840955`.
7. B. Efron, *Large-Scale Inference: Empirical Bayes Methods for Estimation, Testing, and Prediction*, Cambridge University Press, 2010, ISBN `978-0521192491`, DOI [`10.1017/CBO9780511761362`](https://doi.org/10.1017/CBO9780511761362).
8. R. A. Fisher, "On the Mathematical Foundations of Theoretical Statistics," *Philosophical Transactions of the Royal Society of London. Series A*, Vol. 222, pp. 309–368, 1922, DOI [`10.1098/rsta.1922.0009`](https://doi.org/10.1098/rsta.1922.0009).
9. C. R. Rao, "Information and the accuracy attainable in the estimation of statistical parameters," *Bulletin of the Calcutta Mathematical Society*, Vol. 37, pp. 81–91, 1945.
10. D. Blackwell, "Conditional Expectation and Unbiased Sequential Estimation," *Annals of Mathematical Statistics*, Vol. 18(1), pp. 105–110, 1947, DOI [`10.1214/aoms/1177730497`](https://doi.org/10.1214/aoms/1177730497).
11. B. Efron & D. V. Hinkley, "Assessing the Accuracy of the Maximum Likelihood Estimator: Observed Versus Expected Fisher Information," *Biometrika*, Vol. 65(3), pp. 457–487, 1978, DOI [`10.1093/biomet/65.3.457`](https://doi.org/10.1093/biomet/65.3.457).
12. H. White, "Maximum Likelihood Estimation of Misspecified Models," *Econometrica*, Vol. 50(1), pp. 1–25, 1982, DOI [`10.2307/1912004`](https://doi.org/10.2307/1912004).
13. J. Neyman & E. L. Scott, "Consistent Estimates Based on Partially Consistent Observations," *Econometrica*, Vol. 16(1), pp. 1–32, 1948, [`JSTOR: 1905360`](https://www.jstor.org/stable/1905360).
14. J. Neyman & E. S. Pearson, "On the Problem of the Most Efficient Tests of Statistical Hypotheses," *Philosophical Transactions of the Royal Society of London. Series A*, Vol. 231, pp. 289–337, 1933, DOI [`10.1098/rsta.1933.0009`](https://doi.org/10.1098/rsta.1933.0009).
15. S. S. Wilks, "The Large-Sample Distribution of the Likelihood Ratio for Testing Composite Hypotheses," *Annals of Mathematical Statistics*, Vol. 9(1), pp. 60–62, 1938, DOI [`10.1214/aoms/1177732360`](https://doi.org/10.1214/aoms/1177732360).
16. L. Wasserman, A. Ramdas & S. Balakrishnan, "Universal inference," *Proceedings of the National Academy of Sciences*, Vol. 117(29), pp. 16880–16890, 2020, DOI [`10.1073/pnas.1922664117`](https://doi.org/10.1073/pnas.1922664117), [`arXiv:1912.11436`](https://arxiv.org/abs/1912.11436).
17. J. Neyman, "Outline of a Theory of Statistical Estimation Based on the Classical Theory of Probability," *Philosophical Transactions of the Royal Society of London. Series A*, Vol. 236(767), pp. 333–380, 1937, DOI [`10.1098/rsta.1937.0005`](https://doi.org/10.1098/rsta.1937.0005).
18. E. B. Wilson, "Probable Inference, the Law of Succession, and Statistical Inference," *Journal of the American Statistical Association*, Vol. 22(158), pp. 209–212, 1927, DOI [`10.1080/01621459.1927.10502953`](https://doi.org/10.1080/01621459.1927.10502953).
19. R. L. Wasserstein & N. A. Lazar, "The ASA Statement on p-Values: Context, Process, and Purpose," *The American Statistician*, Vol. 70(2), pp. 129–133, 2016, DOI [`10.1080/00031305.2016.1154108`](https://doi.org/10.1080/00031305.2016.1154108).
20. E. Miller, "Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations," 2024, [`arXiv:2411.00640`](https://arxiv.org/abs/2411.00640).
21. S. Holm, "A Simple Sequentially Rejective Multiple Test Procedure," *Scandinavian Journal of Statistics*, Vol. 6(2), pp. 65–70, 1979, DOI [`10.2307/4615733`](https://doi.org/10.2307/4615733).
22. Y. Benjamini & Y. Hochberg, "Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing," *Journal of the Royal Statistical Society: Series B*, Vol. 57(1), pp. 289–300, 1995, DOI [`10.1111/j.2517-6161.1995.tb02031.x`](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).
23. Y. Benjamini & D. Yekutieli, "The control of the false discovery rate in multiple testing under dependency," *Annals of Statistics*, Vol. 29(4), pp. 1165–1188, 2001, DOI [`10.1214/aos/1013699998`](https://doi.org/10.1214/aos/1013699998).
24. J. D. Storey, "A Direct Approach to False Discovery Rates," *Journal of the Royal Statistical Society: Series B*, Vol. 64(3), pp. 479–498, 2002, DOI [`10.1111/1467-9868.00346`](https://doi.org/10.1111/1467-9868.00346).
25. J. D. Storey & R. Tibshirani, "Statistical significance for genomewide studies," *Proceedings of the National Academy of Sciences*, Vol. 100(16), pp. 9440–9445, 2003, DOI [`10.1073/pnas.1530509100`](https://doi.org/10.1073/pnas.1530509100).
26. Student [W. S. Gosset], "The Probable Error of a Mean," *Biometrika*, Vol. 6(1), pp. 1–25, 1908, DOI [`10.1093/biomet/6.1.1`](https://doi.org/10.1093/biomet/6.1.1).
27. F. E. Satterthwaite, "An Approximate Distribution of Estimates of Variance Components," *Biometrics Bulletin*, Vol. 2(6), pp. 110–114, 1946, DOI [`10.2307/3002019`](https://doi.org/10.2307/3002019).
28. B. L. Welch, "The generalization of 'Student's' problem when several different population variances are involved," *Biometrika*, Vol. 34(1–2), pp. 28–35, 1947, DOI [`10.1093/biomet/34.1-2.28`](https://doi.org/10.1093/biomet/34.1-2.28).
29. K. Pearson, "On the criterion that a given system of deviations from the probable in the case of a correlated system of variables is such that it can be reasonably supposed to have arisen from random sampling," *Philosophical Magazine*, Vol. 50(302), pp. 157–175, 1900, DOI [`10.1080/14786440009463897`](https://doi.org/10.1080/14786440009463897).
30. R. A. Fisher, "The logic of inductive inference," *Journal of the Royal Statistical Society*, Vol. 98(1), pp. 39–82, 1935, DOI [`10.1111/j.2397-2335.1935.tb04208.x`](https://doi.org/10.1111/j.2397-2335.1935.tb04208.x).
31. H. Jeffreys, "An invariant form for the prior probability in estimation problems," *Proceedings of the Royal Society of London. Series A*, Vol. 186(1007), pp. 453–461, 1946, DOI [`10.1098/rspa.1946.0056`](https://doi.org/10.1098/rspa.1946.0056).
32. R. E. Kass & A. E. Raftery, "Bayes Factors," *Journal of the American Statistical Association*, Vol. 90(430), pp. 773–795, 1995, DOI [`10.1080/01621459.1995.10476572`](https://doi.org/10.1080/01621459.1995.10476572).
33. H. Akaike, "A new look at the statistical model identification," *IEEE Transactions on Automatic Control*, Vol. 19(6), pp. 716–723, 1974, DOI [`10.1109/TAC.1974.1100705`](https://doi.org/10.1109/TAC.1974.1100705).
34. G. Schwarz, "Estimating the dimension of a model," *Annals of Statistics*, Vol. 6(2), pp. 461–464, 1978, DOI [`10.1214/aos/1176344136`](https://doi.org/10.1214/aos/1176344136).
35. S. Watanabe, "Asymptotic Equivalence of Bayes Cross Validation and Widely Applicable Information Criterion in Singular Learning Theory," *Journal of Machine Learning Research*, Vol. 11, pp. 3571–3594, 2010.
36. A. Vehtari, A. Gelman & J. Gabry, "Practical Bayesian model evaluation using leave-one-out cross-validation and WAIC," *Statistics and Computing*, Vol. 27(5), pp. 1413–1432, 2017, DOI [`10.1007/s11222-016-9696-4`](https://doi.org/10.1007/s11222-016-9696-4), [`arXiv:1507.04544`](https://arxiv.org/abs/1507.04544).
37. H. Robbins, "An Empirical Bayes Approach to Statistics," *Proceedings of the Third Berkeley Symposium on Mathematical Statistics and Probability*, Vol. 1, pp. 157–163, 1956.
38. W. James & C. Stein, "Estimation with Quadratic Loss," *Proceedings of the Fourth Berkeley Symposium on Mathematical Statistics and Probability*, Vol. 1, pp. 361–379, 1961.
39. M. I. Jordan, Z. Ghahramani, T. S. Jaakkola & L. K. Saul, "An Introduction to Variational Methods for Graphical Models," *Machine Learning*, Vol. 37(2), pp. 183–233, 1999, DOI [`10.1023/A:1007665907178`](https://doi.org/10.1023/A:1007665907178).
40. D. M. Blei, A. Kucukelbir & J. D. McAuliffe, "Variational Inference: A Review for Statisticians," *Journal of the American Statistical Association*, Vol. 112(518), pp. 859–877, 2017, DOI [`10.1080/01621459.2017.1285773`](https://doi.org/10.1080/01621459.2017.1285773), [`arXiv:1601.00670`](https://arxiv.org/abs/1601.00670).
41. N. Metropolis, A. W. Rosenbluth, M. N. Rosenbluth, A. H. Teller & E. Teller, "Equation of State Calculations by Fast Computing Machines," *Journal of Chemical Physics*, Vol. 21(6), pp. 1087–1092, 1953, DOI [`10.1063/1.1699114`](https://doi.org/10.1063/1.1699114).
42. W. K. Hastings, "Monte Carlo sampling methods using Markov chains and their applications," *Biometrika*, Vol. 57(1), pp. 97–109, 1970, DOI [`10.1093/biomet/57.1.97`](https://doi.org/10.1093/biomet/57.1.97).
43. S. Geman & D. Geman, "Stochastic Relaxation, Gibbs Distributions, and the Bayesian Restoration of Images," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, Vol. PAMI-6(6), pp. 721–741, 1984, DOI [`10.1109/TPAMI.1984.4767596`](https://doi.org/10.1109/TPAMI.1984.4767596).
44. S. Duane, A. D. Kennedy, B. J. Pendleton & D. Roweth, "Hybrid Monte Carlo," *Physics Letters B*, Vol. 195(2), pp. 216–222, 1987, DOI [`10.1016/0370-2693(87)91197-X`](https://doi.org/10.1016/0370-2693(87)91197-X).
45. R. M. Neal, "MCMC Using Hamiltonian Dynamics," in *Handbook of Markov Chain Monte Carlo*, Chapman and Hall/CRC, pp. 113–162, 2011, [`arXiv:1206.1901`](https://arxiv.org/abs/1206.1901).
46. M. D. Hoffman & A. Gelman, "The No-U-Turn Sampler: Adaptively Setting Path Lengths in Hamiltonian Monte Carlo," *Journal of Machine Learning Research*, Vol. 15(15), pp. 1593–1623, 2014, [`arXiv:1111.4246`](https://arxiv.org/abs/1111.4246).
47. A. Gelman & D. B. Rubin, "Inference from Iterative Simulation Using Multiple Sequences," *Statistical Science*, Vol. 7(4), pp. 457–472, 1992, DOI [`10.1214/ss/1177011136`](https://doi.org/10.1214/ss/1177011136).
48. A. Vehtari, A. Gelman, D. Simpson, B. Carpenter & P.-C. Bürkner, "Rank-Normalization, Folding, and Localization: An Improved $\widehat{R}$ for Assessing Convergence of MCMC (with Discussion)," *Bayesian Analysis*, Vol. 16(2), pp. 667–718, 2021, DOI [`10.1214/20-BA1221`](https://doi.org/10.1214/20-BA1221), [`arXiv:1903.08008`](https://arxiv.org/abs/1903.08008).
49. A. Wald, "Sequential Tests of Statistical Hypotheses," *Annals of Mathematical Statistics*, Vol. 16(2), pp. 117–186, 1945, DOI [`10.1214/aoms/1177731118`](https://doi.org/10.1214/aoms/1177731118).
50. S. R. Howard, A. Ramdas, J. McAuliffe & J. Sekhon, "Time-uniform, nonparametric, nonasymptotic confidence sequences," *Annals of Statistics*, Vol. 49(2), pp. 1055–1080, 2021, DOI [`10.1214/20-AOS1991`](https://doi.org/10.1214/20-AOS1991), [`arXiv:1810.08240`](https://arxiv.org/abs/1810.08240).
51. V. Vovk & R. Wang, "E-values: Calibration, combination and applications," *Annals of Statistics*, Vol. 49(3), pp. 1736–1754, 2021, DOI [`10.1214/20-AOS2020`](https://doi.org/10.1214/20-AOS2020), [`arXiv:1912.06116`](https://arxiv.org/abs/1912.06116).
52. A. Ramdas, P. Grünwald, V. Vovk & G. Shafer, "Game-Theoretic Statistics and Safe Anytime-Valid Inference," *Statistical Science*, Vol. 38(4), pp. 576–601, 2023, DOI [`10.1214/23-STS894`](https://doi.org/10.1214/23-STS894), [`arXiv:2210.01948`](https://arxiv.org/abs/2210.01948).
53. P. Grünwald, R. de Heide & W. M. Koolen, "Safe Testing," *Journal of the Royal Statistical Society: Series B*, Vol. 86(5), pp. 1091–1128, 2024, DOI [`10.1093/jrsssb/qkae011`](https://doi.org/10.1093/jrsssb/qkae011), [`arXiv:1906.07801`](https://arxiv.org/abs/1906.07801).
54. C. Guo, G. Pleiss, Y. Sun & K. Q. Weinberger, "On Calibration of Modern Neural Networks," *Proceedings of the 34th International Conference on Machine Learning (ICML)*, 2017, [`arXiv:1706.04599`](https://arxiv.org/abs/1706.04599).
55. P. W. Zehna, "Invariance of Maximum Likelihood Estimators," *Annals of Mathematical Statistics*, Vol. 37(3), p. 744, 1966, DOI [`10.1214/aoms/1177699475`](https://doi.org/10.1214/aoms/1177699475).
56. L. P. Hansen, "Large Sample Properties of Generalized Method of Moments Estimators," *Econometrica*, Vol. 50(4), pp. 1029–1054, 1982, DOI [`10.2307/1912775`](https://doi.org/10.2307/1912775).
57. P. W. Koh & P. Liang, "Understanding Black-box Predictions via Influence Functions," *Proceedings of the 34th International Conference on Machine Learning (ICML)*, 2017, [`arXiv:1703.04730`](https://arxiv.org/abs/1703.04730).
58. F. Kunstner, L. Balles & P. Hennig, "Limitations of the Empirical Fisher Approximation for Natural Gradient Descent," *Advances in Neural Information Processing Systems (NeurIPS)*, 2019, [`arXiv:1905.12558`](https://arxiv.org/abs/1905.12558).
59. J. Ren, P. J. Liu, E. Fertig, J. Snoek, R. Poplin, M. A. DePristo, J. V. Dillon & B. Lakshminarayanan, "Likelihood Ratios for Out-of-Distribution Detection," *Advances in Neural Information Processing Systems (NeurIPS)*, 2019, [`arXiv:1906.02845`](https://arxiv.org/abs/1906.02845).
60. N. Carlini, S. Chien, M. Nasr, S. Song, A. Terzis & F. Tramèr, "Membership Inference Attacks From First Principles," *IEEE Symposium on Security and Privacy (SP)*, 2022, [`arXiv:2112.03570`](https://arxiv.org/abs/2112.03570).
61. L. D. Brown, T. T. Cai & A. DasGupta, "Interval Estimation for a Binomial Proportion," *Statistical Science*, Vol. 16(2), pp. 101–133, 2001, DOI [`10.1214/ss/1009213286`](https://doi.org/10.1214/ss/1009213286).
62. A. Gelman & J. B. Carlin, "Beyond Power Calculations: Assessing Type S (Sign) and Type M (Magnitude) Errors," *Perspectives on Psychological Science*, Vol. 9(6), pp. 641–651, 2014, DOI [`10.1177/1745691614551642`](https://doi.org/10.1177/1745691614551642).
63. R. F. Barber & E. J. Candès, "Controlling the false discovery rate via knockoffs," *Annals of Statistics*, Vol. 43(5), pp. 2055–2085, 2015, DOI [`10.1214/15-AOS1337`](https://doi.org/10.1214/15-AOS1337), [`arXiv:1404.5609`](https://arxiv.org/abs/1404.5609).
64. A. Javanmard & A. Montanari, "Online Rules for Control of False Discovery Rate and False Discovery Exceedance," *Annals of Statistics*, Vol. 46(2), pp. 526–554, 2018, DOI [`10.1214/17-AOS1562`](https://doi.org/10.1214/17-AOS1562), [`arXiv:1603.09000`](https://arxiv.org/abs/1603.09000).
65. R. Wang & A. Ramdas, "False discovery rate control with e-values," *Journal of the Royal Statistical Society: Series B*, Vol. 84(3), pp. 822–852, 2022, DOI [`10.1111/rssb.12489`](https://doi.org/10.1111/rssb.12489), [`arXiv:2009.02824`](https://arxiv.org/abs/2009.02824).
66. M. Delacre, D. Lakens & C. Leys, "Why Psychologists Should by Default Use Welch's t-test Instead of Student's t-test," *International Review of Social Psychology*, 2017, DOI [`10.5334/irsp.82`](https://doi.org/10.5334/irsp.82).
67. P. Diaconis & D. Ylvisaker, "Conjugate Priors for Exponential Families," *Annals of Statistics*, 1979, DOI [`10.1214/aos/1176344611`](https://doi.org/10.1214/aos/1176344611).
68. A. Gelman, "Prior distributions for variance parameters in hierarchical models," *Bayesian Analysis*, Vol. 1(3), pp. 515–534, 2006, DOI [`10.1214/06-BA117A`](https://doi.org/10.1214/06-BA117A).
69. P. Grünwald, "The Safe Bayesian: Learning the Learning Rate via the Mixability Gap," *Algorithmic Learning Theory (ALT)*, LNCS Vol. 7568, pp. 169–183, 2012, DOI [`10.1007/978-3-642-34106-9_16`](https://doi.org/10.1007/978-3-642-34106-9_16).
70. Y. Yao, A. Vehtari, D. Simpson & A. Gelman, "Using Stacking to Average Bayesian Predictive Distributions," *Bayesian Analysis*, 2018, DOI [`10.1214/17-BA1091`](https://doi.org/10.1214/17-BA1091), [`arXiv:1704.02030`](https://arxiv.org/abs/1704.02030).
71. B. Efron & C. Morris, "Stein's Estimation Rule and Its Competitors—An Empirical Bayes Approach," *Journal of the American Statistical Association*, Vol. 68(341), pp. 117–130, 1973, DOI [`10.1080/01621459.1973.10481350`](https://doi.org/10.1080/01621459.1973.10481350).
72. D. Micci-Barreca, "A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems," *ACM SIGKDD Explorations Newsletter*, Vol. 3(1), pp. 27–32, 2001, DOI [`10.1145/507533.507538`](https://doi.org/10.1145/507533.507538).
73. M. Betancourt, "A Conceptual Introduction to Hamiltonian Monte Carlo," 2017, [`arXiv:1701.02434`](https://arxiv.org/abs/1701.02434).
74. G. O. Roberts, A. Gelman & W. R. Gilks, "Weak convergence and optimal scaling of random walk Metropolis algorithms," *Annals of Applied Probability*, 1997, DOI [`10.1214/aoap/1034625254`](https://doi.org/10.1214/aoap/1034625254).
75. A. Beskos, N. S. Pillai, G. O. Roberts, J. M. Sanz-Serna & A. M. Stuart, "Optimal tuning of the hybrid Monte Carlo algorithm," *Bernoulli*, Vol. 19(5A), pp. 1501–1534, 2013, DOI [`10.3150/12-BEJ414`](https://doi.org/10.3150/12-BEJ414), [`arXiv:1001.4460`](https://arxiv.org/abs/1001.4460).
76. L. Zhang, B. Carpenter, A. Gelman & A. Vehtari, "Pathfinder: Parallel Quasi-Newton Variational Inference," *Journal of Machine Learning Research*, Vol. 23(306), pp. 1–49, 2022, [`arXiv:2108.03782`](https://arxiv.org/abs/2108.03782).
77. G. Shafer, "Testing by betting: A strategy for statistical and scientific communication," *Journal of the Royal Statistical Society: Series A*, Vol. 184(2), pp. 407–431, 2021, DOI [`10.1111/rssa.12647`](https://doi.org/10.1111/rssa.12647).
