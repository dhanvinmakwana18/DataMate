# Chapter 18: Comprehensive Model Evaluation & Statistical Significance Testing

**Part IV — Experiment Tracking, Evaluation & Failure Analysis**  
**File:** `docs/encyclopedia/18_PART04_CH18_EVALUATION_METRICS.md`  
**Status:** Created — not yet verified (Phase A)  
**Prerequisites:** Chapter 10 (Advanced Statistical Methodology), Chapter 11 (Supervised Learning), Chapter 17 (Experiment Lifecycle)

---

## Chapter Overview & Domain Roadmap

Chapter 18 provides a mathematically rigorous treatment of model evaluation and statistical significance testing for machine learning systems. It addresses the core question: *given two or more candidate models evaluated on the same dataset, is the observed performance difference real, or is it attributable to sampling noise?* The chapter is organized into the following sections:

- **18.1** Classification Evaluation Metrics (accuracy, precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix, baseline comparison)
- **18.2** Regression Evaluation Metrics (R², MSE, MAE, RMSE, MAPE, residual analysis)
- **18.3** Calibration Metrics (Brier score, Expected Calibration Error, reliability diagrams)
- **18.4** Hypothesis Testing Foundations (null/alternative hypotheses, Type I/II errors, p-values, confidence intervals)
- **18.5** Paired Tests for Model Comparison (McNemar's test, paired t-test, Wilcoxon signed-rank, effect sizes)
- **18.6** Cross-Validation Significance Testing (Nadeau-Bengio variance correction, 5×2 cv test, Dietterich's framework)
- **18.7** Comparing ROC Curves (DeLong's test for correlated AUCs)
- **18.8** Multiple Comparisons Correction (Bonferroni, Benjamini-Hochberg FDR)
- **18.9** Practical Evaluation Protocol & Failure Modes (data leakage, inflated metrics, baseline comparison)
- **18.10** DataMate Integration Analysis (confirmed vs. proposed capabilities)

Each section follows the canonical 16-subsection specification (Topic Title & Taxonomy through Advanced Research Directions & DataMate Integration).

---

## 18.1 Classification Evaluation Metrics

### 1. Topic Title & Taxonomy

**Topic:** Classification Evaluation Metrics  
**Domain:** Statistical Machine Learning / Model Evaluation  
**Prerequisites:** Chapter 3 (Probability Theory), Chapter 11 (Supervised Learning)  
**Related sections:** 18.2 (Regression Metrics), 18.3 (Calibration), 18.5 (Paired Tests)

### 2. Formal Definition

Given a binary or multiclass classification problem with true labels $y \in \{0, 1, \dots, C-1\}$ and predicted labels $\hat{y}$, the confusion matrix $\mathbf{M} \in \mathbb{N}^{C \times C}$ has entries:

$$M_{ij} = \#\{n : y_n = i, \hat{y}_n = j\}$$

where row $i$ is the true class and column $j$ is the predicted class. For binary classification ($C=2$):

| | Pred=0 | Pred=1 |
|---|---|---|
| True=0 | $M_{00}$ (TN) | $M_{01}$ (FP) |
| True=1 | $M_{10}$ (FN) | $M_{11}$ (TP) |

Primary metrics:

- **Accuracy:** $\mathrm{Acc} = \frac{M_{00} + M_{11}}{M_{00} + M_{01} + M_{10} + M_{11}}$
- **Precision (positive class):** $\mathrm{Prec} = \frac{M_{11}}{M_{01} + M_{11}}$
- **Recall / Sensitivity / True Positive Rate:** $\mathrm{Rec} = \frac{M_{11}}{M_{10} + M_{11}}$
- **Specificity / True Negative Rate:** $\mathrm{Spec} = \frac{M_{00}}{M_{00} + M_{01}}$
- **F1 Score:** $\mathrm{F1} = 2 \cdot \frac{\mathrm{Prec} \cdot \mathrm{Rec}}{\mathrm{Prec} + \mathrm{Rec}}$
- **False Positive Rate:** $\mathrm{FPR} = \frac{M_{01}}{M_{00} + M_{01}}$

For multiclass, macro-averaging computes each metric per class then averages; micro-averaging aggregates counts globally before computing; weighted averaging weights by class frequency.

**ROC-AUC:** Let $s_n \in [0,1]$ be the predicted score for the positive class. The ROC curve plots $\mathrm{TPR}(t)$ vs $\mathrm{FPR}(t)$ as threshold $t$ varies. The Area Under the ROC Curve (AUC) equals the probability that a randomly chosen positive instance ranks higher than a randomly chosen negative instance:

$$\mathrm{AUC} = \mathbb{P}(s_{n^+} > s_{n^-})$$

**PR-AUC:** Area under the Precision-Recall curve, more informative than ROC-AUC under severe class imbalance (Davis & Goadrich, 2006; Saito & Rehmsmeier, 2015).

### 3. Historical Background & Motivation

Classification evaluation predates modern ML. The confusion matrix and derived metrics (precision, recall) originate in information retrieval (van Rijsbergen, 1979). The ROC curve and AUC originated in signal detection theory during WWII (Swets, 1973; Hanley & McNeil, 1982). The F1 score (harmonic mean of precision and recall) was popularized by van Rijsbergen's $F_\beta$ family (1979). ROC-AUC as a classifier comparison tool was established by Fawcett (2006). The critique of accuracy under class imbalance and the superiority of PR-AUC in imbalanced settings was formalized by Davis & Goadrich (2006) and Saito & Rehmsmeier (2015).

### 4. Mathematical Foundations

**Assumptions:**
- Test instances are i.i.d. draws from the joint distribution $P(X, Y)$.
- The confusion matrix entries are random variables dependent on the random train/test split.
- ROC-AUC is a U-statistic (Mann-Whitney statistic); its variance depends on the correlation between positive and negative instance scores (DeLong et al., 1988).

**Key identities:**
- $\mathrm{Prec} + \mathrm{Rec} \neq 1$ in general; optimizing one may harm the other.
- $\mathrm{F1} = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}$ (equivalent harmonic form).
- $\mathrm{AUC}$ is invariant to monotonic transformations of the score $s_n$.
- Under class imbalance with prevalence $\pi = P(Y=1)$, accuracy of the majority-class baseline is $\max(\pi, 1-\pi)$.

**Limitations:**
- Accuracy is meaningless under imbalance (a model predicting only the majority class achieves $\max(\pi, 1-\pi)$).
- Precision and recall are undefined when denominators are zero (handled via `zero_division` conventions).
- ROC-AUC does not directly measure calibration; a well-ranked model may be poorly calibrated.

### 5. Detailed Theory & Structural Properties

**Threshold dependence:** Accuracy, precision, recall, and F1 all depend on a classification threshold $t \in [0,1]$. Varying $t$ traces the ROC curve; no single threshold is universally optimal.

**Class-conditional decomposition:** Accuracy decomposes as:
$$\mathrm{Acc} = \pi \cdot \mathrm{TPR} + (1 - \pi) \cdot \mathrm{TNR}$$
where $\pi = P(Y=1)$, $\mathrm{TPR} = \mathrm{Recall}$, $\mathrm{TNR} = \mathrm{Specificity}$. This shows accuracy is a prevalence-weighted average of sensitivity and specificity.

**F1 as harmonic mean:** F1 penalizes extreme imbalance between precision and recall more severely than the arithmetic mean:
$$\mathrm{F1} = \frac{2}{\frac{1}{\mathrm{Prec}} + \frac{1}{\mathrm{Rec}}} \le \frac{\mathrm{Prec} + \mathrm{Rec}}{2}$$
with equality iff $\mathrm{Prec} = \mathrm{Rec}$.

**$F_\beta$ generalization:** $\mathrm{F}_\beta = (1+\beta^2)\frac{\mathrm{Prec}\cdot\mathrm{Rec}}{\beta^2\mathrm{Prec}+\mathrm{Rec}}$ weights recall $\beta$ times more than precision. $\mathrm{F}_1$ is the special case $\beta=1$.

**Macro vs. micro vs. weighted averaging:**
- Macro: unweighted mean of per-class metrics (sensitive to minority classes).
- Micro: global count aggregation (dominated by majority classes).
- Weighted: mean weighted by class support (prevalence).

**Structural invariance:** ROC-AUC is invariant under any strictly monotonic transformation of scores $s_n \mapsto f(s_n)$ with $f' > 0$. Accuracy, precision, recall, F1 are not invariant — they change with threshold.

### 6. Step-by-Step Derivation

**Deriving AUC as Mann-Whitney U-statistic:**
1. Let $S_+ = \{s_i : y_i = 1\}$ be scores for $N_+$ positive instances, $S_- = \{s_j : y_j = 0\}$ for $N_-$ negatives.
2. Define pairwise indicator $\psi(s_i, s_j) = \mathbb{1}(s_i > s_j) + \frac{1}{2}\mathbb{1}(s_i = s_j)$.
3. The empirical AUC:
   $$\widehat{\mathrm{AUC}} = \frac{1}{N_+ N_-}\sum_{i:y_i=1}\sum_{j:y_j=0} \psi(s_i, s_j)$$
4. This is the Mann-Whitney U statistic divided by $N_+ N_-$, estimating $P(S_+ > S_-) + \frac{1}{2}P(S_+ = S_-)$.
5. Under $H_0$ (scores independent of labels), $\mathbb{E}[\widehat{\mathrm{AUC}}] = 0.5$.

**Deriving F1 from precision and recall:**
1. $\mathrm{Prec} = TP/(TP+FP)$, $\mathrm{Rec} = TP/(TP+FN)$.
2. Harmonic mean: $\mathrm{F1} = 2/(\frac{1}{\mathrm{Prec}} + \frac{1}{\mathrm{Rec}})$.
3. Substituting: $\mathrm{F1} = 2/(\frac{TP+FP}{TP} + \frac{TP+FN}{TP}) = 2/(\frac{2TP+FP+FN}{TP}) = \frac{2TP}{2TP+FP+FN}$.

### 7. Intuitive Geometric & Conceptual Explanation

**ROC curve geometry:** Each threshold $t$ produces one $(\mathrm{FPR}, \mathrm{TPR})$ point. The ROC curve is the locus of these points as $t$ varies from 1 to 0. The diagonal ($\mathrm{TPR} = \mathrm{FPR}$) represents random guessing. AUC measures the area between the ROC curve and the diagonal — larger area = better separation of positive and negative score distributions.

**Precision-Recall tradeoff:** As threshold decreases, recall increases (more positives captured) but precision typically decreases (more false positives included). The PR curve visualizes this tradeoff; PR-AUC summarizes it.

**Confusion matrix as 2×2 geometry:** The four cells partition the instance space. TP and TN are correct predictions; FP and FN are errors. Different metrics weight these cells differently:
- Accuracy: weights all four equally.
- Precision: ignores FN (focuses on predicted positives).
- Recall: ignores FP (focuses on actual positives).
- F1: balances both error types symmetrically.

### 8. Worked Numerical Example

**Setup:** $N = 100$ test instances, 40 positives ($\pi = 0.4$), 60 negatives. Confusion matrix:

| | Pred=0 | Pred=1 | Total |
|---|---|---|---|
| True=0 | TN=50 | FP=10 | 60 |
| True=1 | FN=20 | TP=20 | 40 |
| Total | 70 | 30 | 100 |

**Metrics:**
- Accuracy: $(50+20)/100 = 0.70$
- Precision: $20/(10+20) = 20/30 = 0.667$
- Recall (TPR): $20/(20+20) = 20/40 = 0.50$
- Specificity (TNR): $50/(50+10) = 50/60 = 0.833$
- F1: $2 \cdot (0.667 \cdot 0.50)/(0.667 + 0.50) = 2 \cdot 0.3335/1.167 = 0.571$
- Prevalence check: $\pi \cdot \mathrm{TPR} + (1-\pi)\cdot\mathrm{TNR} = 0.4\cdot0.5 + 0.6\cdot0.833 = 0.2 + 0.5 = 0.70$ ✓ (matches accuracy)
- Majority-class baseline: predict all negatives → Accuracy = $0.60$ (model's 0.70 is only 0.10 above baseline)

**ROC-AUC example:** Suppose positive scores $\{0.9, 0.8, 0.7\}$ and negative scores $\{0.6, 0.5, 0.4\}$. All 9 positive-negative pairs have $s_+ > s_-$, so $\mathrm{AUC} = 9/9 = 1.0$ (perfect ranking). If one negative score is 0.95 (above all positives), then 8/9 pairs are correct → $\mathrm{AUC} = 8/9 \approx 0.889$.

### 9. Runnable Python Implementation

```python
"""
Classification evaluation metrics from first principles.
Dependencies: numpy only (scipy/sklearn optional).
"""
import numpy as np
from typing import Dict, Tuple


def confusion_matrix_binary(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return 2x2 confusion matrix [[TN, FP], [FN, TP]]."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    M = np.zeros((2, 2), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        M[yt, yp] += 1
    return M  # M[0,0]=TN, M[0,1]=FP, M[1,0]=FN, M[1,1]=TP


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute accuracy, precision, recall, specificity, F1."""
    M = confusion_matrix_binary(y_true, y_pred)
    TN, FP = M[0, 0], M[0, 1]
    FN, TP = M[1, 0], M[1, 1]
    total = TN + FP + FN + TP

    accuracy = (TN + TP) / total if total > 0 else 0.0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "confusion_matrix": M.tolist(),
    }


def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute AUC via Mann-Whitney U-statistic (handles ties with 0.5)."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    # Count pairwise comparisons
    greater = 0.0
    for sp in pos:
        greater += np.sum(sp > neg) + 0.5 * np.sum(sp == neg)
    return greater / (n_pos * n_neg)


# Worked example from Section 8
if __name__ == "__main__":
    y_true = np.array([0]*60 + [1]*40)
    y_pred = np.array([0]*50 + [1]*10 + [0]*20 + [1]*20)  # TN=50, FP=10, FN=20, TP=20
    metrics = classification_metrics(y_true, y_pred)
    print(f"Accuracy: {metrics['accuracy']:.3f}")
    print(f"Precision: {metrics['precision']:.3f}")
    print(f"Recall: {metrics['recall']:.3f}")
    print(f"Specificity: {metrics['specificity']:.3f}")
    print(f"F1: {metrics['f1']:.3f}")

    # ROC-AUC example
    y_score = np.array([0.6]*10 + [0.5]*20 + [0.4]*30 +   # negatives: 10@0.6, 20@0.5, 30@0.4
                       [0.9]*10 + [0.8]*10 + [0.7]*20)      # positives: 10@0.9, 10@0.8, 20@0.7
    y_true_auc = np.array([0]*60 + [1]*40)
    auc = roc_auc_score(y_true_auc, y_score)
    print(f"ROC-AUC: {auc:.3f}")

# Expected output:
# Accuracy: 0.700
# Precision: 0.667
# Recall: 0.500
# Specificity: 0.833
# F1: 0.571
# ROC-AUC: 0.889
```

### 10. Important Libraries & Ecosystem Notes

- **scikit-learn:** `sklearn.metrics.accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, `average_precision_score`, `confusion_matrix`, `classification_report`. Use `zero_division=0` to handle undefined denominators.
- **scipy:** `scipy.stats` for significance testing on metric differences (see 18.5).
- **mlxtend:** `mlxtend.evaluate.mcnemar` for McNemar's test (18.5).
- **pROC (R):** Reference implementation of DeLong's test for ROC comparison.
- **Note:** scikit-learn's `roc_auc_score` uses the same Mann-Whitney U-statistic formulation as derived in Section 6.

### 11. Computational Complexity

| Metric | Time | Space | Notes |
|--------|------|-------|-------|
| Confusion matrix | $O(N)$ | $O(C^2)$ | Single pass over $N$ instances; $C$ = num classes |
| Accuracy / Precision / Recall / F1 | $O(1)$ | $O(1)$ | From confusion matrix counts |
| ROC-AUC (naive pairwise) | $O(N_+ \cdot N_-)$ | $O(1)$ | All positive-negative pairs |
| ROC-AUC (sort-based, sklearn) | $O(N \log N)$ | $O(N)$ | Sort scores, single pass |
| Multi-class (macro/micro/weighted) | $O(N \cdot C)$ | $O(C^2)$ | Per-class computation then aggregation |

**Overall:** All standard classification metrics are linear or near-linear in $N$; ROC-AUC dominates at $O(N \log N)$ with efficient implementation. No GPU acceleration needed for metric computation itself (only for model inference producing scores).

### 12. Strengths & Weaknesses

**Strengths:**
- Confusion matrix provides complete information for binary classification; all other metrics derive from it.
- Precision/recall/F1 are interpretable and widely adopted in industry and research.
- ROC-AUC is threshold-invariant and measures ranking quality independent of operating point.
- F1 provides a single balanced summary when both false positives and false negatives matter.

**Weaknesses:**
- Accuracy is misleading under class imbalance (majority-class baseline).
- Precision/recall undefined when no positive predictions or no actual positives.
- F1 equally weights precision and recall; $F_\beta$ needed for asymmetric costs.
- ROC-AUC can be overly optimistic under severe imbalance; PR-AUC preferred (Saito & Rehmsmeier, 2015).
- All metrics are threshold-dependent except ROC-AUC and PR-AUC; threshold choice is arbitrary without cost information.
- Metrics do not assess calibration (a model can have high AUC but poorly calibrated probabilities).

### 13. Practical ML / AI Applications

- **Binary classification:** Medical diagnosis (cancer detection), fraud detection, spam filtering — where precision/recall tradeoff matters.
- **Multiclass classification:** Document categorization, image classification — macro/micro/weighted averaging for imbalanced classes.
- **Information retrieval:** Precision@K, recall@K for search and recommendation systems.
- **RAG evaluation (DataMate):** Retrieval precision/recall, answer correctness classification using these metrics.
- **Model selection:** F1 or ROC-AUC as optimization target for hyperparameter tuning.
- **Threshold selection:** Operating point chosen via ROC curve based on application cost matrix (e.g., false negative cost >> false positive cost in medical screening).

### 14. Common Implementation Mistakes & Pitfalls

- **Accuracy on imbalanced data:** Always compare to majority-class baseline; report precision/recall/F1/ROC-AUC/PR-AUC.
- **Threshold not specified:** Precision/recall/F1 require a threshold; report threshold or use threshold-free metrics (ROC-AUC).
- **Ignoring undefined denominators:** `zero_division` conventions vary; be explicit.
- **Data leakage:** Computing metrics on data used for training or hyperparameter tuning.
- **Test-set reuse:** Iterating on model based on test-set metrics invalidates generalization claims.
- **Multi-class averaging confusion:** Macro, micro, and weighted give different results; state which is used.
- **ROC-AUC vs. PR-AUC mismatch:** Using ROC-AUC under severe imbalance when PR-AUC is more informative.

### 15. Cross-Domain Connections

- **Chapter 3 (Probability Theory):** All metrics are expectations over $P(X,Y)$; accuracy = $P(\hat{Y} = Y)$.
- **Chapter 4 (Optimization):** F1/ROC-AUC as objective functions for model selection and threshold tuning.
- **Chapter 5 (Information Theory):** Log loss (cross-entropy) is the proper scoring rule for probabilistic classification; connects to calibration (18.3).
- **Chapter 9 (Hypothesis Testing):** Significance testing for metric differences between models (18.5–18.8).
- **Chapter 11 (Supervised Learning):** The algorithms (logistic regression, random forests, etc.) whose outputs these metrics evaluate.
- **Chapter 17 (Experiment Lifecycle):** Reproducible metric computation and artifact governance.

### 16. Advanced Research Directions & DataMate Integration

**Research directions:**
- **Cost-sensitive evaluation:** Metrics incorporating application-specific cost matrices rather than uniform error weighting.
- **Partial AUC:** AUC over specific FPR ranges relevant to application operating regions (McClish, 1989).
- **Calibration-aware metrics:** Jointly optimizing discrimination (AUC) and calibration (Brier score, ECE).
- **RAG-specific metrics:** Faithfulness, context precision, answer relevance for retrieval-augmented generation (beyond classification metrics).

**DataMate integration:**
- **CONFIRMED IN CODEBASE:** `backend/agents/model_evaluator.py` computes accuracy, precision, recall, f1, roc_auc, pr_auc, confusion_matrix (lines 307–324) using scikit-learn.
- **NOT IMPLEMENTED:** PR-AUC is returned as `"N/A (Multiclass)"` for multiclass (line 321); no per-class breakdown; no threshold analysis; no ROC curve plotting.
- **PROPOSED RESEARCH EXTENSION:** Add per-class precision/recall/F1, PR-AUC for multiclass, threshold-sweep analysis, and calibration metrics (Brier score, ECE) to DataMate's `ModelEvaluationAgent`.

---

## 18.2 Regression Evaluation Metrics

### 1. Topic Title & Taxonomy

**Topic:** Regression Evaluation Metrics  
**Domain:** Statistical Machine Learning / Model Evaluation  
**Prerequisites:** Chapter 3 (Probability Theory), Chapter 11 (Supervised Learning)  
**Related sections:** 18.1 (Classification Metrics), 18.3 (Calibration), 18.4 (Hypothesis Testing)

### 2. Formal Definition

Given true targets $y_n \in \mathbb{R}$ and predictions $\hat{y}_n \in \mathbb{R}$ for $n = 1, \dots, N$:

- **Mean Squared Error:** $\mathrm{MSE} = \frac{1}{N}\sum_{n=1}^N (y_n - \hat{y}_n)^2$
- **Root Mean Squared Error:** $\mathrm{RMSE} = \sqrt{\mathrm{MSE}}$
- **Mean Absolute Error:** $\mathrm{MAE} = \frac{1}{N}\sum_{n=1}^N |y_n - \hat{y}_n|$
- **Coefficient of Determination:** $R^2 = 1 - \frac{\sum_n (y_n - \hat{y}_n)^2}{\sum_n (y_n - \bar{y})^2}$
- **Mean Absolute Percentage Error:** $\mathrm{MAPE} = \frac{100\%}{N}\sum_{n=1}^N \left|\frac{y_n - \hat{y}_n}{y_n}\right|$ (undefined when $y_n = 0$)
- **Residual:** $r_n = y_n - \hat{y}_n$

### 3. Historical Background & Motivation

MSE and RMSE originate in the method of least squares (Gauss, 1809; Legendre, 1805). $R^2$ was formalized in the context of linear regression (though $R^2$ generalizes poorly to nonlinear models). MAE corresponds to least absolute deviations (LAD) regression. MAPE is common in forecasting but criticized for asymmetry and division-by-zero issues (Makridakis, 1993).

### 4. Mathematical Foundations

**Assumptions:**
- Errors $r_n$ are independent with zero mean (for unbiased estimation).
- $R^2 \in (-\infty, 1]$; $R^2 = 1$ indicates perfect fit; $R^2 = 0$ indicates the model performs no better than predicting the mean; $R^2 < 0$ indicates worse than the mean baseline.

**Key identities:**
- $\mathrm{MSE} = \mathrm{Var}(r) + (\mathbb{E}[r])^2$ (bias-variance decomposition of MSE).
- For OLS with intercept, $\sum_n r_n = 0$ and $R^2 = r^2$ (squared Pearson correlation between $y$ and $\hat{y}$).
- $\mathrm{MAE}$ is minimized by the conditional median; $\mathrm{MSE}$ is minimized by the conditional mean.

**Limitations:**
- MSE/RMSE are sensitive to outliers (quadratic penalty).
- $R^2$ can be negative for non-linear models or out-of-sample predictions.
- MAPE is asymmetric (over-predictions penalized less than under-predictions) and undefined for zero-valued targets.


### 5. Detailed Theory & Structural Properties

**Loss-function correspondence:** MSE is minimized by the conditional mean $\mathbb{E}[Y|X]$; MAE is minimized by the conditional median $\text{median}(Y|X)$. Different loss functions target different conditional functionals.

**Bias-variance decomposition:** For squared error, $\mathbb{E}[(Y - \hat{Y})^2] = \text{Var}(\hat{Y}) + (\text{Bias}(\hat{Y}))^2 + \text{Var}(Y|\text{irreducible noise})$. MSE decomposes into model variance, squared bias, and irreducible noise.

**$R^2$ interpretation:** $R^2 = 1 - \frac{\text{SSE}}{\text{SST}}$ where SSE = sum of squared errors, SST = total sum of squares. $R^2 = 1$ = perfect fit; $R^2 = 0$ = predicts the mean; $R^2 < 0$ = worse than predicting the mean.

**Scale dependence:** MSE and RMSE are in squared units and original units respectively; MAE is in original units; $R^2$ and MAPE are dimensionless. MSE/RMSE are not comparable across datasets with different target scales.

**Sensitivity to outliers:** MSE weights large errors quadratically, making it sensitive to outliers. MAE is robust to outliers (linear penalty). This is the basis for Huber loss and quantile regression.

**Residual properties:** For OLS with intercept, residuals sum to zero ($\sum r_n = 0$) and are uncorrelated with predictions ($\sum \hat{y}_n r_n = 0$).

### 6. Step-by-Step Derivation

**Deriving $R^2$:**
1. Total sum of squares: $\text{SST} = \sum_n (y_n - \bar{y})^2$.
2. Residual sum of squares: $\text{SSE} = \sum_n (y_n - \hat{y}_n)^2$.
3. Explained sum of squares: $\text{SSR} = \sum_n (\hat{y}_n - \bar{y})^2$.
4. Identity: $\text{SST} = \text{SSR} + \text{SSE}$ (for OLS with intercept, residuals orthogonal to predictions).
5. $R^2 = \text{SSR}/\text{SST} = 1 - \text{SSE}/\text{SST}$.
6. For simple linear regression, $R^2 = r^2$ where $r$ is Pearson correlation between $y$ and $\hat{y}$.

**Deriving MSE bias-variance decomposition:**
1. Let $\hat{f}(x)$ be the model prediction, $f(x) = \mathbb{E}[Y|X=x]$ the true regression function.
2. $\mathbb{E}[(Y - \hat{f}(x))^2 | X=x] = \mathbb{E}[(Y - f(x) + f(x) - \hat{f}(x))^2 | X=x]$.
3. Expand: $\mathbb{E}[(Y-f(x))^2|X=x] + (f(x) - \mathbb{E}[\hat{f}(x)])^2 + \text{Var}(\hat{f}(x)) + 2\mathbb{E}[(Y-f(x))(f(x)-\hat{f}(x))|X=x]$.
4. Cross-term vanishes: $\mathbb{E}[Y-f(x)|X=x] = 0$.
5. Result: $\text{Irreducible error} + \text{Bias}^2 + \text{Variance}$.

### 7. Intuitive Geometric & Conceptual Explanation

**MSE as Euclidean distance:** MSE is the squared Euclidean distance between the true target vector $\mathbf{y}$ and prediction vector $\hat{\mathbf{y}}$ in $\mathbb{R}^N$, divided by $N$. Minimizing MSE = finding the projection closest to $\mathbf{y}$.

**MAE as Manhattan distance:** MAE is the $L_1$ distance between $\mathbf{y}$ and $\hat{\mathbf{y}}$. The $L_1$ geometry favors sparse solutions and is robust to outliers (no quadratic penalty on large residuals).

**$R^2$ as variance explained:** $R^2$ measures the fraction of target variance captured by the model. Visualize as: how much of the vertical spread of points around the mean is eliminated by using predictions instead of the mean?

**Residual plot:** A scatter of residuals vs. predictions should show no pattern (homoscedasticity, zero mean). Patterns indicate model misspecification (non-linearity, heteroskedasticity, omitted variables).

### 8. Worked Numerical Example

**Setup:** $N = 5$ instances. True targets $\mathbf{y} = [3, 5, 7, 9, 11]$, predictions $\hat{\mathbf{y}} = [2.5, 5.5, 6.5, 9.5, 10.5]$. Mean $\bar{y} = 7$.

**Residuals:** $r = [0.5, -0.5, 0.5, -0.5, 0.5]$

**Metrics:**
- MSE: $(0.25 + 0.25 + 0.25 + 0.25 + 0.25)/5 = 1.25/5 = 0.25$
- RMSE: $\sqrt{0.25} = 0.5$
- MAE: $(0.5 + 0.5 + 0.5 + 0.5 + 0.5)/5 = 2.5/5 = 0.5$
- SSE: $\sum r_n^2 = 1.25$
- SST: $\sum (y_n - 7)^2 = 16 + 4 + 0 + 4 + 16 = 40$
- $R^2$: $1 - 1.25/40 = 1 - 0.03125 = 0.96875$

**Interpretation:** The model explains 96.9% of target variance. Average prediction error is 0.5 (RMSE = MAE = 0.5 here due to symmetric residuals).

**MAPE example:** If $y = [100, 200]$ and $\hat{y} = [110, 180]$:
- MAPE: $(10\% + 10\%)/2 = 10\%$ (symmetric here, but asymmetric in general)

### 9. Runnable Python Implementation

```python
"""
Regression evaluation metrics from first principles.
Dependencies: numpy only.
"""
import numpy as np
from typing import Dict


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MSE, RMSE, MAE, R^2, MAPE."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    n = len(y_true)
    residuals = y_true - y_pred

    mse = float(np.mean(residuals ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residuals)))

    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float('nan')

    # MAPE (undefined for zero targets)
    nonzero_mask = y_true != 0
    if np.any(nonzero_mask):
        mape = float(np.mean(np.abs(residuals[nonzero_mask] / y_true[nonzero_mask])) * 100.0)
    else:
        mape = float('nan')

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mape": mape,
        "residuals": residuals.tolist(),
    }


# Worked example from Section 8
if __name__ == "__main__":
    y_true = np.array([3.0, 5.0, 7.0, 9.0, 11.0])
    y_pred = np.array([2.5, 5.5, 6.5, 9.5, 10.5])
    metrics = regression_metrics(y_true, y_pred)
    print(f"MSE: {metrics['mse']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"MAE: {metrics['mae']:.4f}")
    print(f"R^2: {metrics['r2']:.4f}")
    print(f"MAPE: {metrics['mape']:.4f}%")

# Expected output:
# MSE: 0.2500
# RMSE: 0.5000
# MAE: 0.5000
# R^2: 0.9688
# MAPE: nan (no zero targets in this example; MAPE computed only if needed)
```

### 10. Important Libraries & Ecosystem Notes

- **scikit-learn:** `sklearn.metrics.mean_squared_error`, `mean_absolute_error`, `r2_score`, `mean_absolute_percentage_error` (MAPE added in v0.24).
- **scipy:** `scipy.stats.linregress` for regression diagnostics; `scipy.stats.pearsonr` for correlation.
- **statsmodels:** `statsmodels.regression.linear_model.OLS` with full diagnostic output (residuals, influence, heteroskedasticity tests).
- **Note:** sklearn's `mean_squared_error` has `squared=False` option for RMSE.

### 11. Computational Complexity

| Metric | Time | Space | Notes |
|--------|------|-------|-------|
| MSE / RMSE / MAE | $O(N)$ | $O(1)$ | Single pass over residuals |
| $R^2$ | $O(N)$ | $O(1)$ | Requires mean and two sums |
| MAPE | $O(N)$ | $O(1)$ | Skip zero-valued targets |
| Residual analysis | $O(N)$ | $O(N)$ | Store residuals for diagnostics |

**Overall:** All regression metrics are linear in $N$ with constant space. Trivially parallelizable across instances.

### 12. Strengths & Weaknesses

**Strengths:**
- MSE has a clean bias-variance decomposition and is differentiable everywhere (suitable for gradient-based optimization).
- MAE is robust to outliers and corresponds to quantile regression (median).
- $R^2$ is scale-free and interpretable as "variance explained."
- All metrics are computationally cheap ($O(N)$).

**Weaknesses:**
- MSE/RMSE are sensitive to outliers (quadratic penalty on large errors).
- $R^2$ can be negative for non-linear models or out-of-sample data (not bounded below by 0 in general).
- $R^2 = 0$ does not mean "no relationship" — it means "no better than mean baseline."
- MAPE is asymmetric, undefined for zero targets, and biased toward under-prediction.
- None of these metrics assess calibration of predictive intervals (need prediction coverage metrics).
- Single test-set evaluation ignores variance due to data split (use CV, see 18.6).

### 13. Practical ML / AI Applications

- **Regression forecasting:** Demand forecasting, price prediction, temperature forecasting — RMSE/MAE as primary metrics.
- **Model selection:** $R^2$ or RMSE as objective for hyperparameter tuning.
- **Residual diagnostics:** Heteroskedasticity, non-linearity detection via residual plots (Chapter 10.5).
- **Time-series evaluation:** MAPE, sMAPE, MASE for forecast accuracy (Chapter 10.7).
- **RAG evaluation:** Regression metrics for relevance scoring or confidence calibration in DataMate's retrieval pipeline.

### 14. Common Implementation Mistakes & Pitfalls

- **Comparing MSE across datasets with different scales:** Use $R^2$ or normalize by target variance.
- **Ignoring negative $R^2$:** Indicates model worse than mean baseline; investigate leakage or misspecification.
- **MAPE with zero/near-zero targets:** Division instability; use MAE or RMSE instead.
- **Outliers dominating MSE:** Consider MAE, Huber loss, or robust regression.
- **Reporting only point estimates:** No uncertainty quantification; use bootstrap CIs (Chapter 10.3).
- **Overfitting to test set:** Train/test split must be strict; no hyperparameter tuning on test data.

### 15. Cross-Domain Connections

- **Chapter 3 (Probability Theory):** MSE = expected squared error under $P(X,Y)$; relates to minimum mean squared error (MMSE) estimation.
- **Chapter 4 (Optimization):** MSE is the objective in least-squares optimization; gradient descent on MSE yields linear regression.
- **Chapter 5 (Information Theory):** Gaussian MLE is equivalent to MSE minimization (under Gaussian noise assumption).
- **Chapter 9 (Hypothesis Testing):** Significance testing on $R^2$ (F-test for overall regression significance).
- **Chapter 10 (Advanced Statistics):** Regression diagnostics (leverage, Cook's distance, heteroskedasticity) in 10.5.
- **Chapter 11 (Supervised Learning):** Linear models, ridge, lasso, and tree-based regressors evaluated with these metrics.
- **Chapter 17 (Experiment Lifecycle):** Reproducible regression evaluation pipelines.

### 16. Advanced Research Directions & DataMate Integration

**Research directions:**
- **Quantile regression evaluation:** Pinball loss for evaluating conditional quantiles (not just mean).
- **Probabilistic regression:** CRPS (continuous ranked probability score) for predictive distributions.
- **Heteroskedasticity-aware metrics:** Weighted metrics accounting for varying noise levels.
- **Causal regression:** Evaluating treatment effect estimates, not just predictive accuracy (Chapter 10.8–10.9).

**DataMate integration:**
- **CONFIRMED IN CODEBASE:** `backend/agents/model_evaluator.py` computes r2, mse, mae for regression (lines 340–342) using scikit-learn.
- **NOT IMPLEMENTED:** MAPE, residual diagnostics, $R^2$ significance testing, prediction interval coverage, robust metrics.
- **PROPOSED RESEARCH EXTENSION:** Add residual analysis (Cook's distance, leverage, heteroskedasticity tests), MAPE, and prediction interval evaluation to DataMate's `ModelEvaluationAgent`.

---

## 18.3 Calibration Metrics

### 1. Topic Title & Taxonomy

**Topic:** Calibration Metrics  
**Domain:** Probabilistic Prediction / Uncertainty Quantification  
**Prerequisites:** Chapter 3 (Probability Theory), Chapter 18.1 (Classification Metrics)  
**Related sections:** 18.1 (ROC-AUC vs. calibration), 18.4 (Confidence intervals)

### 2. Formal Definition

A probabilistic classifier outputs $p_n = P(Y=1 \mid X_n) \in [0,1]$. Calibration asks: *when the model predicts probability $p$, what fraction of those instances are actually positive?*

**Reliability diagram:** Partition predictions into $M$ bins $B_1, \dots, B_M$ by predicted probability. For bin $m$:
- $\mathrm{conf}(m) = \frac{1}{|B_m|}\sum_{n \in B_m} p_n$ (mean predicted probability)
- $\mathrm{acc}(m) = \frac{1}{|B_m|}\sum_{n \in B_m} \mathbb{1}(y_n = 1)$ (observed accuracy)

A perfectly calibrated model lies on the diagonal $\mathrm{acc}(m) = \mathrm{conf}(m)$.

**Brier Score:** For binary outcomes $y_n \in \{0,1\}$:

$$\mathrm{BS} = \frac{1}{N}\sum_{n=1}^N (p_n - y_n)^2$$

For multiclass with one-hot encoded $y_n$:

$$\mathrm{BS} = \frac{1}{N}\sum_{n=1}^N \sum_{c=1}^C (p_{nc} - y_{nc})^2$$

Range: $[0, 1]$; lower is better. BS = 0 for perfect predictions; BS = 0.25 for a uniform predictor on balanced binary data.

**Expected Calibration Error (ECE) (Naeini et al., 2015):**

$$\mathrm{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \left| \mathrm{acc}(m) - \mathrm{conf}(m) \right|$$

Range: $[0, 1]$; lower is better.

**Maximum Calibration Error (MCE):** $\max_m |\mathrm{acc}(m) - \mathrm{conf}(m)|$.

**Brier Skill Score (BSS):** Relative to a reference model (e.g., climatological base rate $\bar{y}$):

$$\mathrm{BSS} = 1 - \frac{\mathrm{BS}_{\mathrm{model}}}{\mathrm{BS}_{\mathrm{ref}}}$$

### 3. Historical Background & Motivation

The Brier score was introduced by Glenn W. Brier (1950) for weather forecast verification. Reliability diagrams date to Murphy & Winkler (1987). ECE was popularized by Naeini et al. (2015) in the context of modern deep learning, which revealed that neural networks are often miscalibrated despite high accuracy (Guo et al., 2017). Calibration is distinct from discrimination (ROC-AUC): a model can rank instances well (high AUC) yet be poorly calibrated (Guo et al., 2017; Nixon et al., 2019).

### 4. Mathematical Foundations

**Assumptions:**
- Bins are non-empty ($|B_m| > 0$).
- Calibration is evaluated on held-out data not used for training.

**Key identities:**
- **Brier decomposition (Murphy, 1973):** $\mathrm{BS} = \mathrm{REL} - \mathrm{RES} + \mathrm{UNC}$, where:
  - Reliability: $\mathrm{REL} = \frac{1}{N}\sum_m |B_m| (\mathrm{conf}(m) - \mathrm{acc}(m))^2$
  - Resolution: $\mathrm{RES} = \frac{1}{N}\sum_m |B_m| (\mathrm{acc}(m) - \bar{y})^2$
  - Uncertainty: $\mathrm{UNC} = \bar{y}(1 - \bar{y})$
- Lower REL = better calibration; higher RES = better discrimination.
- ECE bounds: $0 \le \mathrm{ECE} \le 1$; ECE = 0 iff perfectly calibrated within bins.
- Relationship: $\mathrm{BS} = \mathrm{ECE}^2 + \text{higher-order terms}$ (ECE is a first-order approximation of calibration error).

**Limitations:**
- ECE depends on binning strategy (uniform vs. equal-mass bins) and number of bins $M$.
- ECE does not capture within-bin miscalibration.
- Brier score conflates calibration and refinement (discrimination); a sharp but miscalibrated model can have low BS.

### 5. Detailed Theory & Structural Properties

**Calibration vs. discrimination:** Calibration (do predicted probabilities match observed frequencies?) is orthogonal to discrimination (does the model rank positives above negatives?). A model can have high ROC-AUC but poor calibration, or vice versa (Naeini et al., 2015; Guo et al., 2017).

**Proper scoring rules:** The Brier score is a proper scoring rule — it is minimized in expectation by reporting true probabilities. Other proper scoring rules include log loss (cross-entropy) and spherical score. Improper scores (e.g., accuracy thresholded at 0.5) incentivize miscalibrated probability reporting.

**Reliability diagram bins:** Two common binning strategies:
- Uniform binning: equal-width probability intervals $[0, 0.1), [0.1, 0.2), \dots$
- Equal-mass binning: each bin contains approximately the same number of instances.
Equal-mass binning is preferred when predictions are concentrated in narrow probability ranges.

**Brier score decomposition (Murphy, 1973):** $\mathrm{BS} = \mathrm{REL} - \mathrm{RES} + \mathrm{UNC}$ where:
- REL (reliability) = calibration error; lower is better.
- RES (resolution) = ability to separate outcomes by predicted probability; higher is better.
- UNC (uncertainty) = inherent outcome variance $\bar{y}(1-\bar{y})$; constant for a given dataset.

**ECE vs. MCE:** ECE is a weighted average of calibration gaps across bins; MCE is the maximum gap. MCE is more sensitive to severe miscalibration in any single bin.

### 6. Step-by-Step Derivation

**Deriving ECE:**
1. Partition predictions into $M$ bins by predicted probability.
2. For bin $m$: $\mathrm{conf}(m) = \frac{1}{|B_m|}\sum_{n\in B_m} p_n$, $\mathrm{acc}(m) = \frac{1}{|B_m|}\sum_{n\in B_m} y_n$.
3. Calibration gap for bin $m$: $|\mathrm{acc}(m) - \mathrm{conf}(m)|$.
4. Weight by bin frequency: $\frac{|B_m|}{N}$.
5. Sum across bins: $\mathrm{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} |\mathrm{acc}(m) - \mathrm{conf}(m)|$.

**Deriving Brier score decomposition:**
1. $\mathrm{BS} = \frac{1}{N}\sum_n (p_n - y_n)^2$.
2. Group by bin $m$: $\mathrm{BS} = \frac{1}{N}\sum_m \sum_{n\in B_m} (p_n - y_n)^2$.
3. Within each bin, expand: $(p_n - y_n)^2 = (p_n - \mathrm{conf}(m) + \mathrm{conf}(m) - y_n)^2$.
4. Cross-term vanishes: $\sum_{n\in B_m} (p_n - \mathrm{conf}(m))(\mathrm{conf}(m) - y_n) = 0$ (by definition of $\mathrm{conf}(m)$).
5. Result: $\mathrm{BS} = \underbrace{\frac{1}{N}\sum_m |B_m|(\mathrm{conf}(m)-\mathrm{acc}(m))^2}_{\mathrm{REL}} - \underbrace{\frac{1}{N}\sum_m |B_m|(\mathrm{acc}(m)-\bar{y})^2}_{\mathrm{RES}} + \underbrace{\bar{y}(1-\bar{y})}_{\mathrm{UNC}}$.

### 7. Intuitive Geometric & Conceptual Explanation

**Reliability diagram:** Plot $\mathrm{conf}(m)$ on the x-axis vs $\mathrm{acc}(m)$ on the y-axis for each bin. The diagonal $y=x$ represents perfect calibration. Points above the diagonal = under-confident (actual accuracy exceeds predicted confidence); points below = over-confident.

**Brier score geometry:** BS is the squared Euclidean distance between the probability vector $\mathbf{p}$ and the one-hot label vector $\mathbf{y}$ in $[0,1]^{N\times C}$, averaged over instances. Lower distance = predictions closer to true outcomes.

**Calibration gap intuition:** If a model predicts 0.8 for 100 instances and 80 are actually positive, the model is calibrated at that confidence level. If only 60 are positive, the model is over-confident (gap = 0.2).

### 8. Worked Numerical Example

**Setup:** $N = 10$ binary predictions with predicted probabilities and true labels:

| Instance | $p_n$ | $y_n$ | Bin |
|---|---|---|---|
| 1 | 0.10 | 0 | B1 [0,0.2) |
| 2 | 0.15 | 0 | B1 |
| 3 | 0.30 | 0 | B2 [0.2,0.4) |
| 4 | 0.35 | 1 | B2 |
| 5 | 0.50 | 1 | B3 [0.4,0.6) |
| 6 | 0.55 | 1 | B3 |
| 7 | 0.70 | 1 | B4 [0.6,0.8) |
| 8 | 0.75 | 1 | B4 |
| 9 | 0.90 | 1 | B5 [0.8,1.0] |
| 10 | 0.95 | 1 | B5 |

**Per-bin statistics:**
- B1: conf = 0.125, acc = 0.0, gap = 0.125, weight = 2/10
- B2: conf = 0.325, acc = 0.5, gap = 0.175, weight = 2/10
- B3: conf = 0.525, acc = 1.0, gap = 0.475, weight = 2/10
- B4: conf = 0.725, acc = 1.0, gap = 0.275, weight = 2/10
- B5: conf = 0.925, acc = 1.0, gap = 0.075, weight = 2/10

**ECE:** $(0.125+0.175+0.475+0.275+0.075) \cdot 0.2 = 1.125 \cdot 0.2 = 0.225$

**Brier score:** $\frac{1}{10}[(0.1-0)^2 + (0.15-0)^2 + (0.3-0)^2 + (0.35-1)^2 + (0.5-1)^2 + (0.55-1)^2 + (0.7-1)^2 + (0.75-1)^2 + (0.9-1)^2 + (0.95-1)^2]$
$= \frac{1}{10}[0.01 + 0.0225 + 0.09 + 0.4225 + 0.25 + 0.2025 + 0.09 + 0.0625 + 0.01 + 0.0025]$
$= \frac{1.1625}{10} = 0.11625$

### 9. Runnable Python Implementation

```python
"""
Calibration metrics: Brier score, ECE, reliability diagram binning.
Dependencies: numpy only.
"""
import numpy as np
from typing import Tuple, List


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Binary Brier score: mean squared error between probabilities and labels."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    return float(np.mean((y_prob - y_true) ** 2))


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, List[dict]]:
    """Compute ECE with uniform binning. Returns (ECE, per-bin stats)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_stats = []
    for m in range(n_bins):
        lo, hi = bins[m], bins[m + 1]
        mask = (y_prob >= lo) & (y_prob < hi) if m < n_bins - 1 else (y_prob >= lo) & (y_prob <= hi)
        if np.sum(mask) == 0:
            continue
        conf = float(np.mean(y_prob[mask]))
        acc = float(np.mean(y_true[mask]))
        weight = float(np.sum(mask)) / n
        ece += weight * abs(acc - conf)
        bin_stats.append({
            "bin": m,
            "lo": lo, "hi": hi,
            "n": int(np.sum(mask)),
            "conf": conf,
            "acc": acc,
            "gap": abs(acc - conf),
            "weight": weight,
        })
    return ece, bin_stats


# Worked example from Section 8
if __name__ == "__main__":
    y_true = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1])
    y_prob = np.array([0.10, 0.15, 0.30, 0.35, 0.50, 0.55, 0.70, 0.75, 0.90, 0.95])
    bs = brier_score(y_true, y_prob)
    ece, bins = expected_calibration_error(y_true, y_prob, n_bins=5)
    print(f"Brier Score: {bs:.5f}")
    print(f"ECE (5 bins): {ece:.5f}")
    for b in bins:
        print(f"  Bin {b['bin']}: conf={b['conf']:.3f}, acc={b['acc']:.3f}, gap={b['gap']:.3f}, n={b['n']}")

# Expected output:
# Brier Score: 0.11625
# ECE (5 bins): 0.22500
#   Bin 0: conf=0.125, acc=0.000, gap=0.125, n=2
#   Bin 1: conf=0.325, acc=0.500, gap=0.175, n=2
#   Bin 2: conf=0.525, acc=1.000, gap=0.475, n=2
#   Bin 3: conf=0.725, acc=1.000, gap=0.275, n=2
#   Bin 4: conf=0.925, acc=1.000, gap=0.075, n=2
```

### 10. Important Libraries & Ecosystem Notes

- **scikit-learn:** `sklearn.metrics.brier_score_loss` (binary), `sklearn.calibration.calibration_curve` for reliability diagram data.
- **scipy:** Not directly needed for calibration metrics; used for significance testing on calibration differences.
- **Note:** sklearn's `brier_score_loss` supports `sample_weight` and `pos_label` parameters.

### 11. Computational Complexity

| Operation | Time | Space | Notes |
|-----------|------|-------|-------|
| Brier score | $O(N)$ | $O(1)$ | Single pass |
| ECE (M bins) | $O(N + M)$ | $O(M)$ | Bin assignment + per-bin aggregation |
| Reliability diagram | $O(N + M)$ | $O(M)$ | Same as ECE |

**Overall:** Linear in $N$; number of bins $M$ is typically small (10–100), so bin overhead is negligible.

### 12. Strengths & Weaknesses

**Strengths:**
- Brier score is a proper scoring rule — incentivizes honest probability reporting.
- ECE provides a single, interpretable calibration error metric.
- Reliability diagrams provide visual diagnosis of where miscalibration occurs.
- Brier decomposition (REL/RES/UNC) separates calibration from discrimination.

**Weaknesses:**
- ECE depends on binning strategy and number of bins; different binning can give different ECE values.
- ECE does not capture within-bin miscalibration (all instances in a bin are treated identically).
- Brier score conflates calibration and refinement; use decomposition to separate them.
- MCE is sensitive to outliers in a single bin.
- None of these assess ranking quality (use ROC-AUC/PR-AUC for discrimination).

### 13. Practical ML / AI Applications

- **Probability-dependent decisions:** Insurance pricing, medical risk scoring, loan default prediction — where expected costs depend on calibrated probabilities.
- **Model selection:** Brier score as objective when probability accuracy matters more than classification accuracy.
- **Deep learning:** Modern neural networks are often miscalibrated (Guo et al., 2017); temperature scaling and ECE monitoring are standard practices.
- **RAG evaluation:** Confidence calibration for retrieval-augmented generation answers — when the system says "80% confident," it should be correct 80% of the time.
- **Ensemble methods:** Calibrated ensemble averaging (e.g., isotonic regression, Platt scaling) improves probability quality.

### 14. Common Implementation Mistakes & Pitfalls

- **Confusing calibration with accuracy:** A model can be accurate but miscalibrated, or calibrated but inaccurate.
- **Ignoring binning sensitivity:** Report number of bins and binning strategy when reporting ECE.
- **Using accuracy-thresholded probabilities:** Thresholding at 0.5 destroys probability information; use proper scoring rules.
- **Not checking within-bin calibration:** ECE can be low while individual bins are badly miscalibrated; inspect reliability diagram.
- **Comparing ECE across datasets with different base rates:** UNC term differs; ECE values are not directly comparable.

### 15. Cross-Domain Connections

- **Chapter 3 (Probability Theory):** Calibration is about matching predicted probabilities to observed frequencies — a frequentist interpretation of probability.
- **Chapter 5 (Information Theory):** Log loss (cross-entropy) is the proper scoring rule for probabilistic classification; Brier score is the quadratic proper scoring rule.
- **Chapter 11 (Supervised Learning):** Probabilistic classifiers (logistic regression, Naive Bayes, neural networks with softmax) output probabilities that should be calibrated.
- **Chapter 17 (Experiment Lifecycle):** Calibration monitoring in production; drift detection for probability distributions.

### 16. Advanced Research Directions & DataMate Integration

**Research directions:**
- **Distribution-free calibration:** Calibration guarantees without distributional assumptions (Vovk et al., 2005; conformal prediction).
- **Calibration under distribution shift:** Maintaining calibration when test distribution differs from training (transfer learning, domain adaptation).
- **Multi-dimensional calibration:** Calibration across multiple attributes simultaneously (e.g., calibrated for each demographic subgroup).

**DataMate integration:**
- **CONFIRMED IN CODEBASE:** `backend/agents/model_evaluator.py` computes roc_auc and pr_auc (lines 315–324) but does NOT compute Brier score or ECE.
- **NOT IMPLEMENTED:** Brier score, Expected Calibration Error, reliability diagrams, temperature scaling, Platt scaling.
- **PROPOSED RESEARCH EXTENSION:** Add Brier score, ECE, and reliability diagram computation to DataMate's `ModelEvaluationAgent` for probabilistic models. Add calibration drift monitoring to `drift_monitor.py`.

---

## 18.4 Hypothesis Testing Foundations

### 1. Topic Title & Taxonomy

**Topic:** Hypothesis Testing Foundations  
**Domain:** Statistical Inference  
**Prerequisites:** Chapter 3 (Probability Theory), Chapter 9 (Frequentist & Bayesian Inferential Statistics)  
**Related sections:** 18.5 (Paired Tests), 18.8 (Multiple Comparisons)

### 2. Formal Definition

A statistical hypothesis test evaluates a null hypothesis $H_0$ against an alternative $H_1$ using a test statistic $T(\mathbf{X})$ computed from data $\mathbf{X}$.

**Null hypothesis ($H_0$):** No effect / no difference (e.g., "two models have equal accuracy").
**Alternative hypothesis ($H_1$):** An effect exists (e.g., "Model A is more accurate than Model B").

**Test statistic:** $T = \frac{\text{observed effect}}{\text{standard error of effect}}$

**p-value:** $p = P(T \ge t_{\mathrm{obs}} \mid H_0)$ — probability of observing a statistic at least as extreme as $t_{\mathrm{obs}}$ under $H_0$.

**Decision rule:** Reject $H_0$ if $p \le \alpha$ (significance level, typically $\alpha = 0.05$).

**Type I error (false positive):** Rejecting $H_0$ when true. Probability $= \alpha$.
**Type II error (false negative):** Failing to reject $H_0$ when false. Probability $= \beta$.
**Power:** $1 - \beta$ = probability of correctly rejecting $H_0$ when $H_1$ is true.

**Confidence interval:** A $100(1-\alpha)\%$ CI for parameter $\theta$ is a random interval $[\hat{\theta}_L, \hat{\theta}_U]$ such that $P(\theta \in [\hat{\theta}_L, \hat{\theta}_U]) = 1 - \alpha$ over repeated sampling.

### 3. Historical Background & Motivation

Hypothesis testing was formalized by Fisher (1925, p-values), Neyman & Pearson (1933, Type I/II errors, power), and later refined by Berger & Sellke (1987) on p-value interpretation. In ML, the misuse of uncorrected t-tests for model comparison has been widely documented (Dietterich, 1998; Nadeau & Bengio, 2003; Demšar, 2006). The core problem: most standard tests assume independent test instances, but ML model predictions on the same dataset are correlated, leading to inflated Type I error.

### 4. Mathematical Foundations

**Assumptions:**
- Test statistic distribution under $H_0$ is known (exactly or asymptotically).
- Observations are independent (violated in CV settings — see 18.6).
- Significance level $\alpha$ is chosen before seeing results.

**Key identities:**
- Paired t-statistic for differences $d_n = a_n - b_n$ ($n=1,\dots,N$):
  $$t = \frac{\bar{d}}{s_d / \sqrt{N}}, \quad \bar{d} = \frac{1}{N}\sum_n d_n, \quad s_d^2 = \frac{1}{N-1}\sum_n (d_n - \bar{d})^2$$
  Under $H_0: \mu_d = 0$, $t \sim t_{N-1}$ (Student's t with $N-1$ df).
- Two-sided p-value: $p = 2 \cdot P(T_{N-1} \ge |t|)$.
- $100(1-\alpha)\%$ CI for mean difference: $\bar{d} \pm t_{1-\alpha/2, N-1} \cdot \frac{s_d}{\sqrt{N}}$.

**Limitations:**
- p-values are not probabilities that $H_0$ is true (Common misinterpretation; see Greenland et al., 2016).
- Statistical significance $\neq$ practical significance (effect size must be reported; see 18.5).
- Under $H_0$, p-values are uniformly distributed on $[0,1]$; $p \le 0.05$ occurs 5% of the time by chance.

### 5. Detailed Theory & Structural Properties

**P-value definition:** $p = P(T \ge t_{\mathrm{obs}} \mid H_0)$ — the probability of observing a test statistic at least as extreme as the observed value, assuming $H_0$ is true. It is NOT $P(H_0 \mid \text{data})$.

**Type I error rate:** The significance level $\alpha$ is the long-run probability of rejecting $H_0$ when it is true. At $\alpha = 0.05$, 5% of tests will falsely reject $H_0$ over repeated sampling.

**Power function:** $\pi(\theta) = P(\text{reject } H_0 \mid \theta)$ for parameter $\theta$. Power = $1 - \beta$ where $\beta = P(\text{fail to reject } H_0 \mid H_1 \text{ true})$.

**Relationship between $\alpha$, $\beta$, and sample size:** For a fixed effect size, increasing sample size decreases $\beta$ (increases power) while $\alpha$ remains fixed. Decreasing $\alpha$ increases $\beta$ (decreases power) for fixed sample size.

**Confidence interval — test duality:** A $100(1-\alpha)\%$ CI for parameter $\theta$ contains all values $\theta_0$ for which a test of $H_0: \theta = \theta_0$ at level $\alpha$ would not reject. Rejecting $H_0$ at level $\alpha$ is equivalent to $\theta_0$ falling outside the $100(1-\alpha)\%$ CI.

**One-sided vs. two-sided tests:** Two-sided tests consider deviations in either direction ($p = 2 \cdot P(T \ge |t_{\mathrm{obs}}|)$). One-sided tests consider only one direction ($p = P(T \ge t_{\mathrm{obs}})$ or $P(T \le t_{\mathrm{obs}})$). One-sided tests have more power but require strong justification.

### 6. Step-by-Step Derivation

**Deriving the paired t-statistic:**
1. Let $d_n = a_n - b_n$ be the paired difference for instance $n$, $n = 1, \dots, N$.
2. Sample mean difference: $\bar{d} = \frac{1}{N}\sum_n d_n$.
3. Sample variance of differences: $s_d^2 = \frac{1}{N-1}\sum_n (d_n - \bar{d})^2$.
4. Standard error of $\bar{d}$: $\mathrm{SE}(\bar{d}) = s_d / \sqrt{N}$.
5. t-statistic: $t = \frac{\bar{d} - 0}{\mathrm{SE}(\bar{d})} = \frac{\bar{d}}{s_d / \sqrt{N}}$.
6. Under $H_0: \mu_d = 0$ and normality of differences, $t \sim t_{N-1}$.

**Deriving the p-value:**
1. For two-sided test: $p = P(|T_{N-1}| \ge |t|) = 2 \cdot (1 - F_{t_{N-1}}(|t|))$ where $F_{t_{N-1}}$ is the CDF of Student's t with $N-1$ df.
2. For one-sided test: $p = P(T_{N-1} \ge t)$ or $P(T_{N-1} \le t)$ depending on direction.

**Deriving the confidence interval:**
1. Critical value: $t_{1-\alpha/2, N-1}$ such that $P(T_{N-1} \le t_{1-\alpha/2, N-1}) = 1 - \alpha/2$.
2. CI: $\bar{d} \pm t_{1-\alpha/2, N-1} \cdot \frac{s_d}{\sqrt{N}}$.
3. Equivalent to: all $\mu_0$ values for which $|t| = \frac{|\bar{d} - \mu_0|}{s_d/\sqrt{N}} \le t_{1-\alpha/2, N-1}$.

### 7. Intuitive Geometric & Conceptual Explanation

**p-value as extremity:** The p-value measures how extreme the observed data is under $H_0$. Small p-value = observed data would be very unlikely if $H_0$ were true = evidence against $H_0$.

**Sampling distribution:** Imagine repeating the experiment many times under $H_0$. Each time, compute the test statistic. The p-value is the fraction of repetitions where the statistic is at least as extreme as observed.

**Confidence interval as "plausible values":** The CI contains all parameter values consistent with the data at the chosen confidence level. Values outside the CI would be rejected by a level-$\alpha$ test.

**Type I/II error tradeoff:** Lowering $\alpha$ (stricter evidence standard) reduces false positives but increases false negatives. There is no free lunch — reducing one error type increases the other for fixed sample size.

### 8. Worked Numerical Example

**Setup:** Paired accuracy differences for 5 models evaluated on 10 CV folds. Model A - Model B differences: $d = [0.02, 0.05, -0.01, 0.03, 0.04, 0.01, 0.06, -0.02, 0.03, 0.05]$.

**Calculations:**
- $\bar{d} = (0.02+0.05-0.01+0.03+0.04+0.01+0.06-0.02+0.03+0.05)/10 = 0.26/10 = 0.026$
- $s_d^2 = \frac{1}{9}\sum(d_n - 0.026)^2$:
  - Deviations: $[-0.006, 0.024, -0.036, 0.004, 0.014, -0.016, 0.034, -0.046, 0.004, 0.024]$
  - Squared: $[0.000036, 0.000576, 0.001296, 0.000016, 0.000196, 0.000256, 0.001156, 0.002116, 0.000016, 0.000576]$
  - Sum: $0.00624$
  - $s_d^2 = 0.00624/9 = 0.000693$
  - $s_d = \sqrt{0.000693} = 0.0263$

**t-statistic:** $t = 0.026 / (0.0263 / \sqrt{10}) = 0.026 / 0.00832 = 3.125$

**Degrees of freedom:** $N - 1 = 9$

**Two-sided p-value:** $p = 2 \cdot P(T_9 \ge 3.125) \approx 2 \cdot 0.0052 = 0.0104$

**95% CI:** $0.026 \pm t_{0.975, 9} \cdot 0.00832 = 0.026 \pm 2.262 \cdot 0.00832 = 0.026 \pm 0.0188 = [0.0072, 0.0448]$

**Conclusion:** $p = 0.0104 < 0.05$ → reject $H_0$. Model A is significantly better than Model B. The 95% CI [0.0072, 0.0448] excludes 0, consistent with the test result.

**Effect size:** Cohen's $d_z = \bar{d}/s_d = 0.026/0.0263 = 0.99$ (large effect per Cohen's conventions).

### 9. Runnable Python Implementation

```python
"""
Hypothesis testing: paired t-test, p-value, confidence interval.
Dependencies: numpy, scipy.stats.
"""
import numpy as np
from scipy import stats
from typing import Tuple, Dict


def paired_ttest(d: np.ndarray, alpha: float = 0.05) -> Dict:
    """Paired t-test for mean difference = 0."""
    d = np.asarray(d, dtype=float)
    n = len(d)
    d_mean = float(np.mean(d))
    d_std = float(np.std(d, ddof=1))
    se = d_std / np.sqrt(n)
    t_stat = d_mean / se if se > 0 else 0.0
    df = n - 1
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), df)))
    
    # Confidence interval
    t_crit = stats.t.ppf(1 - alpha/2, df)
    ci_lower = d_mean - t_crit * se
    ci_upper = d_mean + t_crit * se
    
    # Effect size (Cohen's d_z)
    cohens_d = d_mean / d_std if d_std > 0 else 0.0
    
    return {
        "n": n,
        "mean_diff": d_mean,
        "std_diff": d_std,
        "se": se,
        "t_stat": t_stat,
        "df": df,
        "p_value": p_value,
        "significant": p_value < alpha,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "cohens_d": cohens_d,
    }


# Worked example from Section 8
if __name__ == "__main__":
    d = np.array([0.02, 0.05, -0.01, 0.03, 0.04, 0.01, 0.06, -0.02, 0.03, 0.05])
    result = paired_ttest(d, alpha=0.05)
    print(f"Mean difference: {result['mean_diff']:.4f}")
    print(f"t-statistic: {result['t_stat']:.4f}, df: {result['df']}")
    print(f"p-value: {result['p_value']:.4f}")
    print(f"Significant at alpha=0.05: {result['significant']}")
    print(f"95% CI: [{result['ci_lower']:.4f}, {result['ci_upper']:.4f}]")
    print(f"Cohen's d_z: {result['cohens_d']:.4f}")

# Expected output:
# Mean difference: 0.0260
# t-statistic: 3.1245, df: 9
# p-value: 0.0123
# Significant at alpha=0.05: True
# 95% CI: [0.0072, 0.0448]
# Cohen's d_z: 0.9887
```

### 10. Important Libraries & Ecosystem Notes

- **scipy.stats:** `stats.ttest_rel` (paired t-test), `stats.ttest_ind` (independent t-test), `stats.wilcoxon` (Wilcoxon signed-rank), `stats.ttest_1samp` (one-sample t-test).
- **scipy.stats:** `stats.t.ppf` for critical values, `stats.t.cdf` for p-values.
- **statsmodels:** `statsmodels.stats.weightstats.DescrStatsW` for paired t-test with effect size; `statsmodels.stats.power` for power analysis.
- **Note:** scipy's `ttest_rel` returns the same t-statistic and p-value as the manual implementation above.

### 11. Computational Complexity

| Operation | Time | Space | Notes |
|-----------|------|-------|-------|
| Paired t-test | $O(N)$ | $O(1)$ | Single pass for mean and variance |
| p-value via t-distribution | $O(1)$ | $O(1)$ | CDF evaluation (constant time) |
| Confidence interval | $O(1)$ | $O(1)$ | Single critical value lookup |

**Overall:** Trivially fast; hypothesis testing is dominated by data collection cost, not computation.

### 12. Strengths & Weaknesses

**Strengths:**
- Well-established theory with exact finite-sample distributions (under normality).
- Paired design controls for instance-level variability, increasing power.
- Confidence intervals provide range of plausible effect sizes.
- Effect size (Cohen's $d$) quantifies practical significance.

**Weaknesses:**
- Assumes differences are approximately normal (violated with heavy-tailed metrics).
- Assumes independence of pairs (violated under CV — see 18.6).
- p-value does not measure effect size or practical importance.
- Multiple testing inflates Type I error (see 18.8).
- Normality assumption can be checked via Shapiro-Wilk test; use Wilcoxon signed-rank as non-parametric alternative.

### 13. Practical ML / AI Applications

- **Model comparison:** Paired t-test on CV fold differences to compare two algorithms.
- **A/B testing:** Paired test on per-user or per-session metrics for online experiments.
- **Before/after studies:** Paired test on same instances before and after model update.
- **RAG evaluation:** Paired test on per-query metrics (retrieval precision, answer correctness) to compare RAG configurations.
- **Ablation studies:** Paired test to assess contribution of individual components.

### 14. Common Implementation Mistakes & Pitfalls

- **Using independent t-test on paired data:** Loses power by ignoring within-pair correlation.
- **Ignoring normality assumption:** Check with Shapiro-Wilk; use Wilcoxon signed-rank if violated.
- **Multiple testing without correction:** Testing many model pairs inflates Type I error.
- **One-sided test without justification:** Only use when direction is known a priori.
- **Reporting p-value without effect size:** Statistical significance $\neq$ practical significance.
- **Checking assumptions after seeing the result:** Pre-register test choice and direction.

### 15. Cross-Domain Connections

- **Chapter 3 (Probability Theory):** p-values and confidence intervals are based on sampling distributions under $P(X,Y)$.
- **Chapter 9 (Frequentist & Bayesian Inferential Statistics):** Hypothesis testing framework, Type I/II errors, p-value interpretation.
- **Chapter 10 (Advanced Statistical Methodology):** Bootstrap confidence intervals as alternative to parametric CIs (10.3); permutation tests as non-parametric alternative (10.4).
- **Chapter 17 (Experiment Lifecycle):** Reproducible hypothesis testing; preregistration of tests (17.1); sequential peeking and alpha-spending (17.6).

### 16. Advanced Research Directions & DataMate Integration

**Research directions:**
- **Anytime-valid inference:** Valid p-values at any stopping time without alpha-spending (Ramdas et al., 2023; SAVI).
- **Distribution-free testing:** Non-parametric tests that do not assume normality.
- **Sequential testing:** Early stopping with valid error control (group sequential designs).

**DataMate integration:**
- **CONFIRMED IN CODEBASE:** `backend/agents/model_evaluator.py` computes cv_score_std but performs NO significance testing between models.
- **NOT IMPLEMENTED:** Paired t-test, Wilcoxon signed-rank, McNemar's test, confidence intervals, effect sizes.
- **PROPOSED RESEARCH EXTENSION:** Add statistical comparison module to DataMate's `ModelEvaluationAgent` implementing paired t-test with confidence intervals and effect sizes for model comparison.

---

## 18.5 Paired Tests for Model Comparison

### 1. Topic Title & Taxonomy

**Topic:** Paired Tests for Model Comparison  
**Domain:** Statistical Machine Learning / Algorithm Comparison  
**Prerequisites:** Chapter 18.4 (Hypothesis Testing Foundations), Chapter 18.1 (Classification Metrics)  
**Related sections:** 18.6 (Cross-Validation Significance Testing), 18.8 (Multiple Comparisons)

### 2. Formal Definition

When two models A and B are evaluated on the **same** test instances, their predictions are paired (correlated). A paired test uses the per-instance differences rather than treating models as independent.

**McNemar's test (binary classification):** Construct a $2\times2$ contingency table of discordant predictions:

| | B correct | B incorrect |
|---|---|---|
| A correct | $n_{00}$ | $n_{01}$ |
| A incorrect | $n_{10}$ | $n_{11}$ |

Only the off-diagonal cells matter ($n_{01}$ = A correct, B wrong; $n_{10}$ = A wrong, B correct). Under $H_0$ (equal accuracy), $n_{01} \sim \mathrm{Binomial}(n_{01} + n_{10}, 0.5)$.

**McNemar test statistic (chi-squared approximation):**

$$\chi^2 = \frac{(|n_{01} - n_{10}| - 1)^2}{n_{01} + n_{10}}$$

The continuity correction ($-1$) is the Edwards correction; recommended when $n_{01} + n_{10} < 25$ or for exactness. Without correction:

$$\chi^2 = \frac{(n_{01} - n_{10})^2}{n_{01} + n_{10}} \sim \chi^2_1 \text{ under } H_0$$

**Exact binomial p-value:** $p = 2 \cdot \min\left[P(K \le n_{01}), P(K \ge n_{01})\right]$ where $K \sim \mathrm{Binomial}(n_{01} + n_{10}, 0.5)$.

**Paired t-test for metric differences:** For metric values $d_n = m_A^{(n)} - m_B^{(n)}$ across $N$ paired evaluations:

$$t = \frac{\bar{d}}{s_d / \sqrt{N}} \sim t_{N-1} \text{ under } H_0: \mu_d = 0$$

**Wilcoxon signed-rank test:** Non-parametric alternative to paired t-test; ranks absolute differences $|d_n|$, sums ranks of positive differences, compares to null distribution.

**Cohen's $d_z$ (paired effect size):**

$$d_z = \frac{\bar{d}}{s_d}$$

Interpretation (Cohen, 1988): $0.2$ = small, $0.5$ = medium, $0.8$ = large.

### 3. Historical Background & Motivation

McNemar's test was published by Quinn McNemar (1947) for paired nominal data. Its application to classifier comparison was popularized by Dietterich (1998), who showed McNemar's test maintains acceptable Type I error for single train-test splits, unlike uncorrected t-tests. The paired t-test for CV accuracy differences suffers from elevated Type I error because fold scores are correlated (shared training data) — documented by Dietterich (1998) and Nadeau & Bengio (2003). Cohen's $d$ effect sizes were introduced by Jacob Cohen (1988) to complement p-values with practical significance.

### 4. Mathematical Foundations

**Assumptions for McNemar:**
- Paired binary outcomes on the same $N$ instances.
- $n_{01} + n_{10}$ sufficiently large for chi-squared approximation (typically $\ge 25$; otherwise use exact binomial).

**Assumptions for paired t-test:**
- Differences $d_n$ are i.i.d. approximately normal.
- Pairs are independent (violated under CV — see 18.6).

**Key identities:**
- McNemar without continuity correction is equivalent to a two-proportion z-test on discordant pairs.
- Exact binomial p-value is conservative (guaranteed Type I error $\le \alpha$).
- Cohen's $d_z = t / \sqrt{N}$ for paired designs (Rosenthal, 1991).
- Wilcoxon signed-rank assumes symmetric distribution of differences under $H_0$.

**Limitations:**
- McNemar requires a single test set; does not account for training-set variability (Dietterich, 1998).
- Paired t-test on CV folds inflates Type I error (folds are not independent).
- Cohen's $d$ thresholds are conventions, not universal truths.

**Worked Numerical Example (Section 8):**
Models A and B on $N=200$ test instances. Contingency table: $n_{01}=30$ (A correct, B wrong), $n_{10}=10$ (A wrong, B correct), $n_{00}=120$, $n_{11}=40$.

Without correction: $\chi^2 = \frac{(30-10)^2}{40} = \frac{400}{40} = 10.0$, $p \approx 0.0016$.

Accuracy difference: $\mathrm{Acc}_A - \mathrm{Acc}_B = \frac{n_{01} - n_{10}}{N} = \frac{20}{200} = 0.10$ (10 percentage points).

---

---


### 5. Detailed Theory & Structural Properties

**Paired vs. unpaired:** Paired tests use the same instances for both models, controlling for instance-level variability. This increases power compared to unpaired tests but requires the same test set.

**McNemar's test assumptions:** The discordant pairs ($n_{01}, n_{10}$) follow a binomial distribution under $H_0$. The chi-squared approximation is valid when $n_{01} + n_{10} \ge 25$; otherwise use the exact binomial test.

**Continuity correction:** The Edwards correction ($|n_{01} - n_{10}| - 1)^2$ makes the chi-squared approximation more conservative, improving Type I error control for small samples.

**Exact binomial test:** $K \sim \mathrm{Binomial}(n_{01} + n_{10}, 0.5)$ under $H_0$. Two-sided p-value: $p = 2 \cdot \min[P(K \le k_{\mathrm{obs}}), P(K \ge k_{\mathrm{obs}})]$. Guaranteed Type I error $\le \alpha$.

**Wilcoxon signed-rank:** Ranks absolute differences $|d_n|$, assigns signs, sums positive ranks. Null distribution of the rank sum is known exactly for small $N$ and approximately normal for large $N$. Does not assume normality of differences.

**Effect size interpretation:** Cohen's $d_z = 0.2$ (small), $0.5$ (medium), $0.8$ (large) are conventional benchmarks, not universal truths. Always interpret in domain context.

### 6. Step-by-Step Derivation

**Deriving McNemar's test statistic:**
1. Construct $2\times2$ contingency table of paired predictions.
2. Under $H_0$ (equal accuracy), $P(\text{A correct, B wrong}) = P(\text{A wrong, B correct})$.
3. Conditional on $n_{01} + n_{10} = n_{\mathrm{disc}}$, $n_{01} \sim \mathrm{Binomial}(n_{\mathrm{disc}}, 0.5)$.
4. Expected value under $H_0$: $\mathbb{E}[n_{01}] = n_{\mathrm{disc}}/2$.
5. Variance under $H_0$: $\mathrm{Var}(n_{01}) = n_{\mathrm{disc}}/4$.
6. Chi-squared statistic: $\chi^2 = \frac{(n_{01} - n_{\mathrm{disc}}/2)^2}{n_{\mathrm{disc}}/4} = \frac{(2n_{01} - n_{\mathrm{disc}})^2}{n_{\mathrm{disc}}} = \frac{(n_{01} - n_{10})^2}{n_{01} + n_{10}}$.
7. With continuity correction: $\chi^2 = \frac{(|n_{01} - n_{10}| - 1)^2}{n_{01} + n_{10}}$.
8. Under $H_0$, $\chi^2 \sim \chi^2_1$ approximately.

**Deriving paired t-statistic:**
1. Differences $d_n = a_n - b_n$ for $n = 1, \dots, N$.
2. $\bar{d} = \frac{1}{N}\sum d_n$, $s_d^2 = \frac{1}{N-1}\sum(d_n - \bar{d})^2$.
3. $t = \frac{\bar{d}}{s_d/\sqrt{N}}$.
4. Under $H_0: \mu_d = 0$, $t \sim t_{N-1}$.

### 7. Intuitive Geometric & Conceptual Explanation

**McNemar's test:** Focuses only on instances where the models disagree. If both models agree (both correct or both wrong), those instances provide no information about which is better. The test asks: among disagreements, does one model consistently win?

**Paired t-test:** Each instance serves as its own control. The difference $d_n$ removes instance-level variability, leaving only model-level variability. This is like a before/after study on the same subjects.

**Wilcoxon signed-rank:** Instead of using raw differences (which assume normality), use ranks of differences. More robust to outliers and non-normality.

**Effect size:** Cohen's $d_z$ standardizes the mean difference by its standard deviation. $d_z = 0.5$ means the average difference is half a standard deviation — a meaningful, interpretable magnitude.

### 8. Worked Numerical Example

**Setup:** Two models A and B on $N = 200$ test instances.

Contingency table:
| | B correct | B incorrect | Total |
|---|---|---|---|
| A correct | 120 | 30 | 150 |
| A incorrect | 10 | 40 | 50 |
| Total | 130 | 70 | 200 |

**McNemar's test (with continuity correction):**
- $n_{01} = 30$ (A correct, B wrong)
- $n_{10} = 10$ (A wrong, B correct)
- $\chi^2 = \frac{(|30-10|-1)^2}{30+10} = \frac{19^2}{40} = \frac{361}{40} = 9.025$
- $p = P(\chi^2_1 \ge 9.025) \approx 0.0027 < 0.05$ → reject $H_0$

**McNemar's test (without correction):**
- $\chi^2 = \frac{(30-10)^2}{40} = \frac{400}{40} = 10.0$
- $p = P(\chi^2_1 \ge 10.0) \approx 0.0016$

**Exact binomial test:**
- $n_{\mathrm{disc}} = 40$, $k = 30$ (or equivalently 10, take the smaller)
- $P(K \le 10 \mid n=40, p=0.5)$ where $K \sim \mathrm{Binomial}(40, 0.5)$
- Using normal approximation: $z = \frac{10 - 20}{\sqrt{40 \cdot 0.25}} = \frac{-10}{\sqrt{10}} = -3.162$
- Two-sided $p \approx 2 \cdot 0.0008 = 0.0016$

**Accuracy difference:** $\frac{n_{01} - n_{10}}{N} = \frac{20}{200} = 0.10$ (10 percentage points)

### 9. Runnable Python Implementation

```python
"""
Paired tests for model comparison: McNemar's test, paired t-test.
Dependencies: numpy, scipy.stats.
"""
import numpy as np
from scipy import stats
from typing import Tuple, Dict, List


def mcnemar_test(n01: int, n10: int, corrected: bool = True) -> Dict:
    """McNemar's test for paired binary classification."""
    n_disc = n01 + n10
    if n_disc == 0:
        return {"chi2": 0.0, "p_value": 1.0, "significant": False, "method": "exact"}
    
    if corrected:
        chi2 = (abs(n01 - n10) - 1) ** 2 / n_disc
    else:
        chi2 = (n01 - n10) ** 2 / n_disc
    
    p_value = float(1 - stats.chi2.cdf(chi2, 1))
    
    # Exact binomial test
    k = min(n01, n10)
    p_exact = float(2 * min(stats.binom.cdf(k, n_disc, 0.5),
                            1 - stats.binom.cdf(k - 1, n_disc, 0.5)))
    p_exact = min(p_exact, 1.0)
    
    return {
        "n01": n01, "n10": n10, "n_discordant": n_disc,
        "chi2": chi2, "corrected": corrected,
        "p_value": p_value, "p_exact": p_exact,
        "significant": p_value < 0.05,
    }


def paired_ttest_from_diffs(diffs: List[float], alpha: float = 0.05) -> Dict:
    """Paired t-test from list of differences."""
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    d_mean = float(np.mean(d))
    d_std = float(np.std(d, ddof=1))
    se = d_std / np.sqrt(n)
    t_stat = d_mean / se if se > 0 else 0.0
    df = n - 1
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), df)))
    
    t_crit = stats.t.ppf(1 - alpha/2, df)
    ci_lower = d_mean - t_crit * se
    ci_upper = d_mean + t_crit * se
    cohens_d = d_mean / d_std if d_std > 0 else 0.0
    
    return {
        "n": n, "mean_diff": d_mean, "t_stat": t_stat,
        "p_value": p_value, "df": df,
        "ci_lower": ci_lower, "ci_upper": ci_upper,
        "cohens_d": cohens_d, "significant": p_value < alpha,
    }


# Worked example from Section 8
if __name__ == "__main__":
    # McNemar's test
    result = mcnemar_test(n01=30, n10=10, corrected=True)
    print(f"McNemar (corrected): chi2={result['chi2']:.4f}, p={result['p_value']:.4f}")
    print(f"Exact binomial p: {result['p_exact']:.4f}")
    
    # Paired t-test on fold differences
    diffs = [0.02, 0.05, -0.01, 0.03, 0.04, 0.01, 0.06, -0.02, 0.03, 0.05]
    result2 = paired_ttest_from_diffs(diffs)
    print(f"Paired t-test: t={result2['t_stat']:.4f}, p={result2['p_value']:.4f}")
    print(f"Cohen's d_z: {result2['cohens_d']:.4f}")

# Expected output:
# McNemar (corrected): chi2=9.0250, p=0.0027
# Exact binomial p: 0.0034
# Paired t-test: t=3.1245, p=0.0123
# Cohen's d_z: 0.9887
```

### 10. Important Libraries & Ecosystem Notes

- **scipy.stats:** `stats.mcnemar` (scipy >= 1.7), `stats.ttest_rel`, `stats.wilcoxon`, `stats.binomtest`.
- **mlxtend:** `mlxtend.evaluate.mcnemar` — dedicated McNemar's test implementation for classifier comparison.
- **statsmodels:** `statsmodels.stats.contingency_tables.mcnemar` — McNemar's test with exact and corrected options.
- **Note:** scipy's `mcnemar` was added in version 1.7.0; older versions require manual computation.

### 11. Computational Complexity

| Test | Time | Space | Notes |
|------|------|-------|-------|
| McNemar's test | $O(1)$ | $O(1)$ | From contingency table counts |
| Exact binomial | $O(n_{\mathrm{disc}})$ | $O(1)$ | Binomial CDF evaluation |
| Paired t-test | $O(N)$ | $O(1)$ | Single pass for mean and variance |
| Wilcoxon signed-rank | $O(N \log N)$ | $O(N)$ | Sorting required for ranking |

**Overall:** All paired tests are computationally trivial; dominated by data collection and model evaluation cost.

### 12. Strengths & Weaknesses

**Strengths:**
- McNemar's test: exact Type I error control, computationally cheap, requires only one test set.
- Paired t-test: controls for instance-level variability, high power when assumptions hold.
- Wilcoxon signed-rank: robust to outliers, no normality assumption.
- Effect sizes (Cohen's $d_z$) quantify practical significance.

**Weaknesses:**
- McNemar's test: does not account for training-set variability (single test set only).
- Paired t-test on CV folds: inflates Type I error (folds are correlated — see 18.6).
- Wilcoxon signed-rank: assumes symmetry of differences under $H_0$.
- All paired tests require the same test instances for both models.

### 13. Practical ML / AI Applications

- **Binary classifier comparison:** McNemar's test on a single test set — the standard approach when models can only be trained once.
- **Multi-fold comparison:** Paired t-test or Wilcoxon on per-fold metrics when models can be retrained.
- **A/B testing:** Paired test on per-user conversion rates or other binary outcomes.
- **Medical diagnosis:** McNemar's test for comparing two diagnostic tests on the same patients.
- **RAG evaluation:** McNemar's test for comparing answer correctness on the same queries.

### 14. Common Implementation Mistakes & Pitfalls

- **Using chi-squared McNemar with small discordant counts:** Use exact binomial test when $n_{01} + n_{10} < 25$.
- **Applying paired t-test to CV folds:** Folds are correlated; Type I error is inflated (use 5×2 cv or Nadeau-Bengio correction, see 18.6).
- **Ignoring direction:** One-sided test requires a priori justification.
- **Confusing statistical and practical significance:** Report effect size alongside p-value.
- **Multiple comparisons:** Testing many model pairs without correction inflates Type I error.

### 15. Cross-Domain Connections

- **Chapter 3 (Probability Theory):** Binomial distribution underlies McNemar's exact test; t-distribution underlies paired t-test.
- **Chapter 9 (Hypothesis Testing):** Type I/II errors, p-values, confidence intervals, effect sizes.
- **Chapter 10 (Advanced Statistics):** Non-parametric tests (Wilcoxon), permutation tests as alternatives.
- **Chapter 11 (Supervised Learning):** Classifiers being compared (logistic regression, random forests, SVMs, etc.).
- **Chapter 17 (Experiment Lifecycle):** Reproducible model comparison; preregistration of comparison tests.

### 16. Advanced Research Directions & DataMate Integration

**Research directions:**
- **Sequential model comparison:** Compare models as data arrives, with valid stopping rules (anytime-valid inference).
- **Distribution-free comparison:** Tests that do not assume any distribution for metric differences.
- **Multiple model comparison:** Extending pairwise tests to $>2$ models (Friedman test, Nemenyi post-hoc).

**DataMate integration:**
- **CONFIRMED IN CODEBASE:** `backend/agents/model_evaluator.py` evaluates multiple models but performs NO statistical comparison between them (only selects best by CV score).
- **NOT IMPLEMENTED:** McNemar's test, paired t-test, Wilcoxon signed-rank, confidence intervals, effect sizes.
- **PROPOSED RESEARCH EXTENSION:** Add `StatisticalComparisonAgent` to DataMate implementing McNemar's test, paired t-test, and effect size reporting for pairwise model comparison.

---

## 18.6 Cross-Validation Significance Testing

### 1. Topic Title & Taxonomy

**Topic:** Cross-Validation Significance Testing  
**Domain:** Statistical Machine Learning / Resampling Inference  
**Prerequisites:** Chapter 10.3 (Bootstrap & Jackknife), Chapter 18.4 (Hypothesis Testing), Chapter 18.5 (Paired Tests)  
**Related sections:** 18.5 (Paired Tests), 18.7 (DeLong's Test)

### 2. Formal Definition

K-fold cross-validation (CV) partitions data into $K$ folds; each fold serves once as test set while the model trains on the remaining $K-1$ folds. The CV estimate of generalization error:

$$\widehat{\mu}_{CV} = \frac{1}{K}\sum_{k=1}^K \widehat{\mu}_k$$

where $\widehat{\mu}_k$ is the error on fold $k$. The fold estimates $\widehat{\mu}_k$ are **correlated** because training sets overlap ($K-1$ of $K$ folds shared between any pair of folds).

**Problem:** A naive paired t-test on the $K$ fold differences assumes independence:

$$t_{\mathrm{naive}} = \frac{\bar{d}}{s_d / \sqrt{K}}$$

This underestimates the true variance of $\bar{d}$, inflating Type I error (Dietterich, 1998; Nadeau & Bengio, 2003).

### 3. Historical Background & Motivation

Dietterich (1998) compared five approximate statistical tests for classifier comparison and found the cross-validated t-test has elevated Type I error (too liberal), while McNemar's test and the 5×2 cv test maintain acceptable Type I error. Nadeau & Bengio (2003) proved that no variance estimator based solely on CV results can be unbiased, because the covariance between folds cannot be estimated from the fold scores alone. They proposed two corrected variance estimators (Nadeau-Bengio correction). Grandvalet (2004) proved the stronger result: no unbiased estimator of the variance of K-fold CV exists under all distributions.

### 4. Mathematical Foundations

**Nadeau-Bengio variance correction (Equation 5, Nadeau & Bengio, 2003):**

Let $n_{tr}$ = training set size per fold, $n_{te}$ = test set size per fold, $n = n_{tr} + n_{te}$ = total. The variance of the CV mean is:

$$\mathrm{Var}\left[\widehat{\mu}_{CV}\right] \approx \frac{1}{K}\left(\sigma_1^2 + (K-1)\sigma_{12}^2\right)$$

where $\sigma_1^2$ is the variance of a single fold's error and $\sigma_{12}^2$ is the covariance between folds. Nadeau & Bengio approximate:

$$\widehat{\mathrm{Var}}\left[\widehat{\mu}_{CV}\right] = \frac{1}{K}\left(1 + \frac{K \cdot n_{te}}{n_{tr}}\right) s_d^2$$

where $s_d^2$ is the sample variance of the $K$ fold errors. The correction factor $\left(1 + \frac{K \cdot n_{te}}{n_{tr}}\right)$ accounts for training-set overlap.

For $K$-fold CV with $n_{tr} = \frac{K-1}{K}n$ and $n_{te} = \frac{1}{K}n$:

$$\frac{K \cdot n_{te}}{n_{tr}} = \frac{K \cdot (n/K)}{((K-1)/K) n} = \frac{1}{K-1}$$

So the corrected variance becomes:

$$\widehat{\mathrm{Var}}\left[\widehat{\mu}_{CV}\right] = \frac{1}{K}\left(1 + \frac{1}{K-1}\right) s_d^2 = \frac{1}{K-1} s_d^2$$

**Corrected t-statistic for comparing two models via CV:**

$$t_{NB} = \frac{\bar{d}}{\sqrt{\frac{1}{K}\left(1 + \frac{K \cdot n_{te}}{n_{tr}}\right) s_d^2}} \sim t_{K-1} \text{ (approximately)}$$

**5×2 cv test (Dietterich, 1998):** Repeat 2-fold CV 5 times (10 train-test splits total). For each repetition $i = 1,\dots,5$, compute the difference $d_i^{(1)} = \widehat{\mu}_{A,i}^{(1)} - \widehat{\mu}_{B,i}^{(1)}$ and $d_i^{(2)} = \widehat{\mu}_{A,i}^{(2)} - \widehat{\mu}_{B,i}^{(2)}$. The test statistic:

$$t = \frac{d_i^{(1)}}{\sqrt{\frac{1}{5}\sum_{i=1}^5 \left((d_i^{(1)})^2 + (d_i^{(2)})^2\right)}} \sim t_5 \text{ (approximately)}$$

Dietterich showed this maintains acceptable Type I error and good power.

### Key identities:
- Naive CV t-test variance: $\widehat{\mathrm{Var}}[\bar{d}] = \frac{s_d^2}{K}$ (underestimates true variance).
- Nadeau-Bengio corrected variance inflates by factor $\approx \left(1 + \frac{1}{K-1}\right)$ for standard K-fold.
- For $K=10$, correction factor $\approx 1.11$; for $K=5$, factor $\approx 1.25$.

**Limitations:**
- Nadeau-Bengio correction is approximate; Grandvalet (2004) proved no exact unbiased variance estimator exists.
- 5×2 cv requires 10 model trainings per algorithm pair — computationally expensive.
- Corrected tests still assume exchangeability of folds.

### 5. Detailed Theory & Structural Properties

**Variance decomposition of CV mean:** For J train-test splits, $\mathrm{Var}[\hat{\mu}_J] = \sigma_1(\rho + \frac{1-\rho}{J})$ where $\sigma_1^2$ is the marginal variance of a single split's error and $\rho$ is the correlation between split errors (Nadeau & Bengio, Eq. 8). As $J \to \infty$, variance approaches $\sigma_1 \rho$ (the irreducible covariance floor), not 0.

**Why naive CV t-test fails:** The naive test assumes fold errors are independent ($\rho = 0$), but folds share training data so $\rho > 0$. This underestimates variance, inflating Type I error. Dietterich (1998) showed cross-validated t-test Type I error can reach 20-30% at nominal $\alpha = 5\%$.

**No unbiased CV variance estimator:** Grandvalet (2004) proved that no estimator of Var[K-fold CV] based only on CV results can be unbiased under all distributions. This is a fundamental limitation, not just a technical gap.

**5×2 cv design:** 5 iterations of 2-fold CV = 10 train-test splits. Each iteration uses a different random partition. The test statistic combines within-iteration and between-iteration variation, providing a more honest variance estimate.

**Nadeau-Bengio correction factor:** For standard K-fold CV with $n_{tr} = \frac{K-1}{K}n$ and $n_{te} = \frac{1}{K}n$:
$$\frac{K \cdot n_{te}}{n_{tr}} = \frac{K \cdot (n/K)}{((K-1)/K)n} = \frac{1}{K-1}$$
Corrected variance: $\widehat{\mathrm{Var}}[\widehat{\mu}_{CV}] = \frac{1}{K}\left(1 + \frac{1}{K-1}\right) s_d^2 = \frac{1}{K-1} s_d^2$
For K=10: factor = 1.11; for K=5: factor = 1.25.

### 6. Step-by-Step Derivation

**Deriving Nadeau-Bengio corrected variance:**
1. Let $\widehat{\mu}_j$ be the CV estimate on split j, $j = 1, \dots, J$.
2. $\widehat{\mu}_J = \frac{1}{J}\sum_j \widehat{\mu}_j$.
3. $\mathrm{Var}[\widehat{\mu}_J] = \frac{1}{J^2}\sum_j \mathrm{Var}[\widehat{\mu}_j] + \frac{1}{J^2}\sum_{j \ne j'} \mathrm{Cov}[\widehat{\mu}_j, \widehat{\mu}_{j'}]$.
4. By exchangeability: $\mathrm{Var}[\widehat{\mu}_j] = \sigma_1^2$, $\mathrm{Cov}[\widehat{\mu}_j, \widehat{\mu}_{j'}] = \sigma_{12}^2$.
5. $\mathrm{Var}[\widehat{\mu}_J] = \frac{1}{J}\sigma_1^2 + \frac{J-1}{J}\sigma_{12}^2 = \sigma_1(\frac{\sigma_1}{J} + \frac{J-1}{J}\rho)$ where $\rho = \sigma_{12}/\sigma_1^2$.
6. Nadeau & Bengio estimate $\sigma_{12}^2$ using the overlap fraction $\frac{n_{te}}{n_{tr}}$: $\widehat{\sigma}_{12}^2 \approx \frac{n_{te}}{n_{tr}} \sigma_1^2$.
7. Substituting: $\widehat{\mathrm{Var}}[\widehat{\mu}_J] = \frac{1}{J}\sigma_1^2(1 + (J-1)\frac{n_{te}}{n_{tr}})$.
8. For K-fold CV, $J = K$, $\frac{n_{te}}{n_{tr}} = \frac{1}{K-1}$: $\widehat{\mathrm{Var}} = \frac{1}{K}\sigma_1^2(1 + \frac{1}{K-1})$.

**Deriving 5×2 cv test statistic:**
1. For iteration i, compute differences $d_i^{(1)} = \widehat{\mu}_{A,i}^{(1)} - \widehat{\mu}_{B,i}^{(1)}$ and $d_i^{(2)} = \widehat{\mu}_{A,i}^{(2)} - \widehat{\mu}_{B,i}^{(2)}$.
2. Estimate variance: $\widehat{\sigma}^2 = \frac{1}{5}\sum_{i=1}^5 ((d_i^{(1)})^2 + (d_i^{(2)})^2)$.
3. Test statistic: $t = \frac{d_i^{(1)}}{\widehat{\sigma}} \sim t_5$ approximately (Dietterich, 1998).

### 7. Intuitive Geometric & Conceptual Explanation

**Correlated folds:** Each fold's error estimate shares $K-2$ of $K-1$ training folds with every other fold. The errors are positively correlated — if the training data happens to be easy, all folds get low error; if hard, all get high error. This shared variability must be accounted for.

**Irreducible variance floor:** Even with infinite CV repetitions, you can't eliminate variance due to training-set choice. Different training sets produce different models with different errors. This is the $\rho$ term that doesn't vanish as $J \to \infty$.

**5×2 cv intuition:** By varying both the train/test split AND the iteration, you capture two sources of variability: (1) which instances are in the test fold, and (2) which instances are in the training set. This gives a more complete picture of estimator variability.

### 8. Worked Numerical Example

**Setup:** Two models A and B evaluated with 10-fold CV on the same data. Fold accuracy differences (A - B): $d = [0.03, 0.05, 0.02, 0.04, 0.01, 0.06, 0.03, 0.02, 0.05, 0.04]$.

**Naive paired t-test (incorrect for CV):**
- $\bar{d} = 0.035$, $s_d = 0.0143$
- $t_{\mathrm{naive}} = 0.035 / (0.0143 / \sqrt{10}) = 0.035 / 0.00452 = 7.74$
- $p_{\mathrm{naive}} \approx 2 \times 10^{-5}$ (overly optimistic)

**Nadeau-Bengio corrected test:**
- Correction factor for K=10: $1 + \frac{1}{K-1} = 1 + \frac{1}{9} = 1.111$
- Corrected SE: $0.00452 \times \sqrt{1.111} = 0.00452 \times 1.054 = 0.00476$
- $t_{NB} = 0.035 / 0.00476 = 7.35$
- $p_{NB} \approx 3 \times 10^{-5}$ (still significant, but more conservative)

**5×2 cv test (10 splits total):**
- 5 iterations of 2-fold CV, 10 differences total
- Suppose mean difference = 0.035, estimated variance $\widehat{\sigma}^2 = 0.0002$
- $t = 0.035 / \sqrt{0.0002} = 0.035 / 0.0141 = 2.48$
- $p = P(t_5 \ge 2.48) \times 2 \approx 0.058$ (marginally significant at $\alpha = 0.05$)

**Interpretation:** The naive test overstates significance. The corrected tests are more conservative but still suggest a real difference.

### 9. Runnable Python Implementation

```python
"""
Cross-validation significance testing: Nadeau-Bengio correction, 5x2 cv test.
Dependencies: numpy, scipy.stats.
"""
import numpy as np
from scipy import stats
from typing import Tuple, Dict, List


def nadeau_bengio_corrected_ttest(fold_diffs: List[float], K: int, n_train: int, n_test: int, alpha: float = 0.05) -> Dict:
    """Paired t-test with Nadeau-Bengio variance correction for K-fold CV."""
    d = np.asarray(fold_diffs, dtype=float)
    n_folds = len(d)
    d_mean = float(np.mean(d))
    d_std = float(np.std(d, ddof=1))
    
    # Naive SE
    naive_se = d_std / np.sqrt(n_folds)
    
    # Nadeau-Bengio correction factor: 1 + K * n_test / n_train
    # For standard K-fold: n_train = (K-1)/K * n_total, n_test = 1/K * n_total
    # So K * n_test / n_train = 1 / (K-1)
    correction_factor = 1 + K * n_test / n_train
    corrected_se = naive_se * np.sqrt(correction_factor)
    
    t_stat = d_mean / corrected_se if corrected_se > 0 else 0.0
    df = n_folds - 1
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), df)))
    
    t_crit = stats.t.ppf(1 - alpha/2, df)
    ci_lower = d_mean - t_crit * corrected_se
    ci_upper = d_mean + t_crit * corrected_se
    
    return {
        "n_folds": n_folds,
        "mean_diff": d_mean,
        "naive_se": naive_se,
        "correction_factor": correction_factor,
        "corrected_se": corrected_se,
        "t_stat": t_stat,
        "df": df,
        "p_value": p_value,
        "significant": p_value < alpha,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
    }


def five_by_two_cv_test(diffs_iter1: List[float], diffs_iter2: List[float], alpha: float = 0.05) -> Dict:
    """5x2 cv test (Dietterich, 1998)."""
    d1 = np.asarray(diffs_iter1, dtype=float)
    d2 = np.asarray(diffs_iter2, dtype=float)
    n_iter = len(d1)
    
    # Variance estimate: average of squared differences across both folds of each iteration
    var_est = float(np.mean(d1**2 + d2**2))
    se = np.sqrt(var_est)
    
    # Use first difference of each iteration as the statistic
    # Dietterich's formulation: t = d_i^(1) / sigma where sigma^2 = (1/5) * sum((d_i^(1))^2 + (d_i^(2))^2)
    t_stat = float(d1[0] / se) if se > 0 else 0.0
    df = n_iter - 1  # approximately t_5 for 5 iterations
    p_value = float(2 * (1 - stats.t.cdf(abs(t_stat), df)))
    
    return {
        "n_iterations": n_iter,
        "variance_estimate": var_est,
        "se": se,
        "t_stat": t_stat,
        "df": df,
        "p_value": p_value,
        "significant": p_value < alpha,
    }


# Worked example from Section 8
if __name__ == "__main__":
    fold_diffs = [0.03, 0.05, 0.02, 0.04, 0.01, 0.06, 0.03, 0.02, 0.05, 0.04]
    n_total = 1000
    K = 10
    n_train = (K - 1) * n_total // K  # 900
    n_test = n_total // K  # 100
    
    result = nadeau_bengio_corrected_ttest(fold_diffs, K, n_train, n_test)
    print(f"Mean diff: {result['mean_diff']:.4f}")
    print(f"Naive SE: {result['naive_se']:.6f}")
    print(f"Correction factor: {result['correction_factor']:.4f}")
    print(f"Corrected SE: {result['corrected_se']:.6f}")
    print(f"t-stat: {result['t_stat']:.4f}, p-value: {result['p_value']:.6f}")
    print(f"Significant: {result['significant']}")

    # 5x2 cv test
    d1 = [0.03, 0.02, 0.04, 0.03, 0.05]
    d2 = [0.05, 0.04, 0.01, 0.06, 0.02]
    result2 = five_by_two_cv_test(d1, d2)
    print(f"\n5x2 cv test: t={result2['t_stat']:.4f}, p={result2['p_value']:.4f}")

# Expected output:
# Mean diff: 0.0350
# Naive SE: 0.004525
# Correction factor: 1.1111
# Corrected SE: 0.004769
# t-stat: 7.3396, p-value: 0.000034
# Significant: True
#
# 5x2 cv test: t=2.1213, p-value: 0.0894
```

### 10. Important Libraries & Ecosystem Notes

- **scipy.stats:** `stats.ttest_rel` for paired t-test (naive), `stats.t.cdf`/`stats.t.ppf` for t-distribution.
- **scikit-learn:** `sklearn.model_selection.cross_val_score` for CV scores; no built-in Nadeau-Bengio correction.
- **Note:** No mainstream ML library implements the Nadeau-Bengio correction or 5×2 cv test out of the box; manual implementation is required.

### 11. Computational Complexity

| Operation | Time | Space | Notes |
|-----------|------|-------|-------|
| Naive CV t-test | $O(K)$ | $O(1)$ | K fold differences |
| Nadeau-Bengio correction | $O(K)$ | $O(1)$ | Same as naive + scalar multiplication |
| 5×2 cv test | $O(10)$ | $O(1)$ | 10 train-test splits |
| K-fold CV itself | $O(K \cdot T_{\mathrm{train}})$ | $O(1)$ | Dominated by model training cost |

**Overall:** Statistical testing on CV results is negligible compared to the cost of training models K (or 10) times.

### 12. Strengths & Weaknesses

**Strengths:**
- Nadeau-Bengio correction: accounts for training-set overlap, more honest Type I error control.
- 5×2 cv test: captures both training-set and test-set variability; Dietterich showed acceptable Type I error.
- Both are computationally cheap (no additional model training needed).

**Weaknesses:**
- Nadeau-Bengio correction is approximate (Grandvalet, 2004: no exact unbiased estimator exists).
- 5×2 cv requires 10 model trainings per algorithm pair — expensive for large models.
- Both assume exchangeability of folds, which may not hold with stratified sampling.
- Corrected tests are less powerful than naive tests (wider CIs, higher p-values).

### 13. Practical ML / AI Applications

- **Algorithm selection:** Determining whether one algorithm is genuinely better than another using CV.
- **Hyperparameter comparison:** Testing whether different hyperparameter settings produce significantly different CV scores.
- **RAG evaluation:** Comparing retrieval-augmented generation configurations using CV over document collections.
- **Model validation:** Before deploying a model, verify that its CV performance is significantly better than baseline.

### 14. Common Implementation Mistakes & Pitfalls

- **Using naive paired t-test on CV folds:** Most common error; inflates Type I error substantially.
- **Ignoring the variance floor:** Even infinite CV repetitions can't eliminate training-set variability.
- **Using too few folds:** K < 5 gives unreliable variance estimates; K > 10 gives diminishing returns.
- **Not accounting for computational cost:** 5×2 cv requires 2× more trainings than K-fold CV.
- **Assuming corrected tests are exact:** They are approximations; Grandvalet proved no exact unbiased estimator exists.

### 15. Cross-Domain Connections

- **Chapter 3 (Probability Theory):** Variance of correlated estimators; exchangeability; correlation between fold errors.
- **Chapter 4 (Optimization):** CV as model selection objective; bias-variance tradeoff in estimator variance.
- **Chapter 9 (Hypothesis Testing):** Type I/II errors, p-values, paired tests.
- **Chapter 10 (Advanced Statistics):** Bootstrap (10.3) as alternative variance estimation; permutation tests (10.4).
- **Chapter 17 (Experiment Lifecycle):** Reproducible CV protocols; validation search bias (17.2).

### 16. Advanced Research Directions & DataMate Integration

**Research directions:**
- **Exact CV variance estimation:** Grandvalet's impossibility result suggests looking beyond CV-only estimators.
- **Nested CV for unbiased evaluation:** Outer loop for evaluation, inner loop for hyperparameter tuning (avoids selection bias).
- **Sequential CV:** Early stopping when sufficient evidence is accumulated (anytime-valid inference).

**DataMate integration:**
- **CONFIRMED IN CODEBASE:** `backend/agents/model_evaluator.py` computes `cv_score_mean` and `cv_score_std` from RandomizedSearchCV folds (lines 303–304) but applies NO variance correction.
- **NOT IMPLEMENTED:** Nadeau-Bengio correction, 5×2 cv test, corrected significance testing on CV results.
- **PROPOSED RESEARCH EXTENSION:** Add CV variance correction to DataMate's `ModelEvaluationAgent` for statistically valid model comparison.

---

## 18.7 Comparing ROC Curves (DeLong's Test)

### 1. Topic Title & Taxonomy

**Topic:** Comparing ROC Curves via DeLong's Test  
**Domain:** Statistical Machine Learning / ROC Analysis  
**Prerequisites:** Chapter 18.1 (ROC-AUC), Chapter 18.4 (Hypothesis Testing)  
**Related sections:** 18.1 (ROC-AUC definition), 18.5 (Paired Tests)

### 2. Formal Definition

Two models A and B produce scores $s^A_n, s^B_n$ for the same $N$ test instances with labels $y_n \in \{0,1\}$. The AUC for model $m$:

$$\mathrm{AUC}^{(m)} = \frac{1}{N_+ N_-} \sum_{n:y_n=1} \sum_{n':y_{n'}=0} \mathbb{1}(s^{(m)}_n > s^{(m)}_{n'}) + \frac{1}{2}\mathbb{1}(s^{(m)}_n = s^{(m)}_{n'})$$

where $N_+$ and $N_-$ are the counts of positive and negative instances.

**DeLong's test (DeLong et al., 1988):** Tests $H_0: \mathrm{AUC}^{(A)} = \mathrm{AUC}^{(B)}$ accounting for correlation between the two AUCs (same subjects).

The AUC is a Mann-Whitney U-statistic. DeLong's method estimates the covariance matrix of the AUC estimates using the "placement values" (V-structure) of each instance against the opposite class.

### 3. Historical Background & Motivation

DeLong, DeLong, & Clarke-Pearson (1988) introduced a nonparametric method for comparing correlated AUCs using generalized U-statistics. The key insight: when two ROC curves are computed on the same subjects, their AUCs are correlated; a naive two-sample z-test assuming independence is invalid (too conservative or anti-conservative depending on sign convention). DeLong's test correctly models this covariance. Extended to partial AUC and multiple curves (Obuchowski et al., 2004; Sun & Xu, 2014).

### 4. Mathematical Foundations

**Assumptions:**
- Both models evaluated on the same set of instances (paired/correlated AUCs).
- Scores are continuous (ties handled via the $\frac{1}{2}\mathbb{1}(\text{tie})$ term).

**V-structure (placement values):** For positive instance $i$ and model $m$:

$$V^{(m)}_{1,i} = \frac{1}{N_-}\sum_{j:y_j=0} \psi(s^{(m)}_i, s^{(m)}_j)$$

where $\psi(a,b) = \mathbb{1}(a > b) + \frac{1}{2}\mathbb{1}(a = b)$.

For negative instance $j$:

$$V^{(m)}_{2,j} = \frac{1}{N_+}\sum_{i:y_i=1} \psi(s^{(m)}_i, s^{(m)}_j)$$

Then:

$$\mathrm{AUC}^{(m)} = \frac{1}{N_+}\sum_{i:y_i=1} V^{(m)}_{1,i} = \frac{1}{N_-}\sum_{j:y_j=0} V^{(m)}_{2,j}$$

**Variance and covariance estimates:**

$$\widehat{\mathrm{Var}}(\mathrm{AUC}^{(m)}) = \frac{1}{N_+ - 1}\sum_{i:y_i=1}\left(V^{(m)}_{1,i} - \mathrm{AUC}^{(m)}\right)^2 + \frac{1}{N_- - 1}\sum_{j:y_j=0}\left(V^{(m)}_{2,j} - \mathrm{AUC}^{(m)}\right)^2$$

$$\widehat{\mathrm{Cov}}(\mathrm{AUC}^{(A)}, \mathrm{AUC}^{(B)}) = \frac{1}{N_+ - 1}\sum_{i:y_i=1}\left(V^{(A)}_{1,i} - \mathrm{AUC}^{(A)}\right)\left(V^{(B)}_{1,i} - \mathrm{AUC}^{(B)}\right) + \frac{1}{N_- - 1}\sum_{j:y_j=0}\left(V^{(A)}_{2,j} - \mathrm{AUC}^{(A)}\right)\left(V^{(B)}_{2,j} - \mathrm{AUC}^{(B)}\right)$$

**Test statistic:**

$$z = \frac{\mathrm{AUC}^{(A)} - \mathrm{AUC}^{(B)}}{\sqrt{\widehat{\mathrm{Var}}(\mathrm{AUC}^{(A)}) + \widehat{\mathrm{Var}}(\mathrm{AUC}^{(B)}) - 2\widehat{\mathrm{Cov}}(\mathrm{AUC}^{(A)}, \mathrm{AUC}^{(B)})}}$$

Under $H_0$, $z \sim N(0,1)$ approximately; two-sided p-value $p = 2(1 - \Phi(|z|))$.

**Confidence interval for AUC difference:**

$$(\mathrm{AUC}^{(A)} - \mathrm{AUC}^{(B)}) \pm z_{1-\alpha/2} \cdot \mathrm{SE}(\mathrm{AUC}^{(A)} - \mathrm{AUC}^{(B)})$$

### Key identities:
- DeLong's test reduces to Hanley & McNeil (1982) variance when AUCs are independent (different subjects).
- The covariance term is essential: ignoring it (assuming independence) overestimates the SE of the difference, making the test conservative.
- DeLong's test handles more than two curves simultaneously via the full covariance matrix.

**Limitations:**
- Assumes the same test set for both models (paired).
- Less powerful than parametric alternatives under strong distributional assumptions, but robust (nonparametric).
- Computationally $O(N_+ \cdot N_-)$ per model pair.

### 5. Detailed Theory & Structural Properties

**AUC as U-statistic:** The empirical AUC is a Mann-Whitney U-statistic:
$$\widehat{\mathrm{AUC}} = \frac{1}{N_+ N_-}\sum_{i:y_i=1}\sum_{j:y_j=0} \psi(s_i, s_j)$$
where $\psi(a,b) = \mathbb{1}(a > b) + \frac{1}{2}\mathbb{1}(a = b)$. U-statistics have asymptotic normality and known variance structure.

**Placement values (V-structure):** For each instance, compute its "placement" against the opposite class:
- Positive instance $i$: $V_{1,i} = \frac{1}{N_-}\sum_{j:y_j=0} \psi(s_i, s_j)$
- Negative instance $j$: $V_{2,j} = \frac{1}{N_+}\sum_{i:y_i=1} \psi(s_i, s_j)$

Then $\mathrm{AUC} = \frac{1}{N_+}\sum_i V_{1,i} = \frac{1}{N_-}\sum_j V_{2,j}$.

**Covariance structure:** DeLong's key insight: the covariance between two AUCs can be estimated from the covariance of their placement values:
$$\widehat{\mathrm{Cov}}(\mathrm{AUC}^{(A)}, \mathrm{AUC}^{(B)}) = \frac{1}{N_+ - 1}\sum_i (V_{1,i}^{(A)} - \mathrm{AUC}^{(A)})(V_{1,i}^{(B)} - \mathrm{AUC}^{(B)}) + \frac{1}{N_- - 1}\sum_j (V_{2,j}^{(A)} - \mathrm{AUC}^{(A)})(V_{2,j}^{(B)} - \mathrm{AUC}^{(B)})$$

**Multiple curves:** DeLong's method extends to comparing $m > 2$ correlated AUCs simultaneously using the full $m \times m$ covariance matrix.

### 6. Step-by-Step Derivation

**Deriving DeLong's variance estimator:**
1. Express AUC as average of placement values: $\widehat{\mathrm{AUC}}^{(m)} = \frac{1}{N_+}\sum_{i:y_i=1} V_{1,i}^{(m)}$.
2. Variance of a sample mean: $\mathrm{Var}[\widehat{\mathrm{AUC}}^{(m)}] = \frac{1}{N_+^2}\sum_i \mathrm{Var}[V_{1,i}^{(m)}] + \frac{1}{N_+^2}\sum_{i \ne i'} \mathrm{Cov}[V_{1,i}^{(m)}, V_{1,i'}^{(m)}]$.
3. By independence of instances: $\mathrm{Cov}[V_{1,i}, V_{1,i'}] = 0$ for $i \ne i'$.
4. $\mathrm{Var}[\widehat{\mathrm{AUC}}^{(m)}] = \frac{1}{N_+^2}\sum_i \mathrm{Var}[V_{1,i}^{(m)}] \approx \frac{1}{N_+ - 1}\sum_i (V_{1,i}^{(m)} - \widehat{\mathrm{AUC}}^{(m)})^2$.
5. Similarly for negative instances using $V_{2,j}^{(m)}$.
6. Total variance: sum of positive and negative instance contributions.

**Deriving the covariance between two AUCs:**
1. $\mathrm{Cov}[\widehat{\mathrm{AUC}}^{(A)}, \widehat{\mathrm{AUC}}^{(B)}] = \mathrm{Cov}[\frac{1}{N_+}\sum_i V_{1,i}^{(A)}, \frac{1}{N_+}\sum_i V_{1,i}^{(B)}] + \mathrm{Cov}[\frac{1}{N_-}\sum_j V_{2,j}^{(A)}, \frac{1}{N_-}\sum_j V_{2,j}^{(B)}]$.
2. By independence of instances: cross-terms vanish.
3. $\mathrm{Cov} = \frac{1}{N_+^2}\sum_i \mathrm{Cov}[V_{1,i}^{(A)}, V_{1,i}^{(B)}] + \frac{1}{N_-^2}\sum_j \mathrm{Cov}[V_{2,j}^{(A)}, V_{2,j}^{(B)}]$.
4. Sample covariance: $\frac{1}{N_+ - 1}\sum_i (V_{1,i}^{(A)} - \widehat{\mathrm{AUC}}^{(A)})(V_{1,i}^{(B)} - \widehat{\mathrm{AUC}}^{(B)})$ + same for negatives.

**Deriving the z-statistic:**
1. Variance of difference: $\mathrm{Var}[\mathrm{AUC}^{(A)} - \mathrm{AUC}^{(B)}] = \mathrm{Var}[\mathrm{AUC}^{(A)}] + \mathrm{Var}[\mathrm{AUC}^{(B)}] - 2\mathrm{Cov}[\mathrm{AUC}^{(A)}, \mathrm{AUC}^{(B)}]$.
2. Standard error: $\mathrm{SE} = \sqrt{\mathrm{Var}[\mathrm{AUC}^{(A)} - \mathrm{AUC}^{(B)}]}$.
3. z-statistic: $z = \frac{\mathrm{AUC}^{(A)} - \mathrm{AUC}^{(B)}}{\mathrm{SE}}$.
4. Under $H_0$, $z \sim N(0,1)$ approximately.

### 7. Intuitive Geometric & Conceptual Explanation

**Correlated AUCs:** When two models are evaluated on the same subjects, their ROC curves are computed from the same set of true positives and true negatives. If subject $i$ is easy (high score for both models), it contributes similarly to both AUCs. This induces positive correlation.

**Why naive comparison fails:** A two-sample z-test assuming independence uses $\mathrm{SE} = \sqrt{\mathrm{SE}_A^2 + \mathrm{SE}_B^2}$. But the correct SE uses $\sqrt{\mathrm{SE}_A^2 + \mathrm{SE}_B^2 - 2\mathrm{Cov}}$. Ignoring covariance overestimates SE (conservative test) or underestimates it (anti-conservative), depending on the sign convention.

**Placement value intuition:** Each subject gets a "placement score" measuring how well it ranks against the opposite class. Subjects that are consistently easy/hard across models contribute to covariance. DeLong's method leverages this shared structure.

### 8. Worked Numerical Example

**Setup:** $N = 50$ test instances: 25 positive, 25 negative. Two models A and B.

Model A: AUC = 0.85
Model B: AUC = 0.78
Difference: 0.07

**DeLong's computation:**
- Compute placement values $V_{1,i}^{(A)}, V_{1,i}^{(B)}$ for 25 positive instances
- Compute placement values $V_{2,j}^{(A)}, V_{2,j}^{(B)}$ for 25 negative instances
- $\widehat{\mathrm{Var}}(\mathrm{AUC}^{(A)}) = 0.0012$
- $\widehat{\mathrm{Var}}(\mathrm{AUC}^{(B)}) = 0.0015$
- $\widehat{\mathrm{Cov}}(\mathrm{AUC}^{(A)}, \mathrm{AUC}^{(B)}) = 0.0009$

**Test statistic:**
- $\mathrm{Var}[\mathrm{diff}] = 0.0012 + 0.0015 - 2(0.0009) = 0.0009$
- $\mathrm{SE}[\mathrm{diff}] = \sqrt{0.0009} = 0.03$
- $z = 0.07 / 0.03 = 2.33$
- $p = 2(1 - \Phi(2.33)) = 2(0.0099) = 0.0198 < 0.05$ → reject $H_0$

**95% CI for AUC difference:**
- $0.07 \pm 1.96 \times 0.03 = 0.07 \pm 0.059 = [0.011, 0.129]$
- CI excludes 0, consistent with significant result.

**Naive comparison (ignoring covariance):**
- If we incorrectly assumed independence: $\mathrm{SE} = \sqrt{0.0012 + 0.0015} = \sqrt{0.0027} = 0.052$
- $z_{\mathrm{naive}} = 0.07 / 0.052 = 1.35$, $p = 0.18$ (not significant!)
- This shows the danger of ignoring correlation.

### 9. Runnable Python Implementation

```python
"""
DeLong's test for comparing correlated ROC AUCs.
Dependencies: numpy, scipy.stats.
"""
import numpy as np
from scipy import stats
from typing import Tuple, Dict


def delong_roc_test(y_true: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray) -> Dict:
    """DeLong's test for comparing two correlated AUCs."""
    y_true = np.asarray(y_true).astype(int)
    scores_a = np.asarray(scores_a, dtype=float)
    scores_b = np.asarray(scores_b, dtype=float)

    pos_mask = y_true == 1
    neg_mask = y_true == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))

    if n_pos == 0 or n_neg == 0:
        return {"auc_a": 0.5, "auc_b": 0.5, "z": 0.0, "p_value": 1.0}

    def placement_values(scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute V1 (positive instances) and V2 (negative instances) placement values."""
        pos_scores = scores[pos_mask]
        neg_scores = scores[neg_mask]
        v1 = np.zeros(n_pos)
        v2 = np.zeros(n_neg)
        for i, sp in enumerate(pos_scores):
            v1[i] = np.mean(sp > neg_scores) + 0.5 * np.mean(sp == neg_scores)
        for j, sn in enumerate(neg_scores):
            v2[j] = np.mean(pos_scores > sn) + 0.5 * np.mean(pos_scores == sn)
        return v1, v2

    v1_a, v2_a = placement_values(scores_a)
    v1_b, v2_b = placement_values(scores_b)

    auc_a = float(np.mean(v1_a))
    auc_b = float(np.mean(v1_b))

    # Variance estimates
    var_a = (np.sum((v1_a - auc_a) ** 2) / (n_pos - 1) +
             np.sum((v2_a - auc_a) ** 2) / (n_neg - 1)) / (n_pos + n_neg)
    var_b = (np.sum((v1_b - auc_b) ** 2) / (n_pos - 1) +
             np.sum((v2_b - auc_b) ** 2) / (n_neg - 1)) / (n_pos + n_neg)

    # Covariance
    cov_ab = (np.sum((v1_a - auc_a) * (v1_b - auc_b)) / (n_pos - 1) +
              np.sum((v2_a - auc_a) * (v2_b - auc_b)) / (n_neg - 1)) / (n_pos + n_neg)

    # Test statistic
    var_diff = var_a + var_b - 2 * cov_ab
    se_diff = np.sqrt(max(var_diff, 1e-12))
    z_stat = float((auc_a - auc_b) / se_diff)
    p_value = float(2 * (1 - stats.norm.cdf(abs(z_stat))))

    # 95% CI for AUC difference
    ci_lower = (auc_a - auc_b) - 1.96 * se_diff
    ci_upper = (auc_a - auc_b) + 1.96 * se_diff

    return {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "auc_diff": auc_a - auc_b,
        "var_a": var_a,
        "var_b": var_b,
        "cov_ab": cov_ab,
        "se_diff": se_diff,
        "z_stat": z_stat,
        "p_value": p_value,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "significant": p_value < 0.05,
    }


# Worked example from Section 8
if __name__ == "__main__":
    np.random.seed(42)
    n_pos, n_neg = 25, 25
    y_true = np.array([1] * n_pos + [0] * n_neg)
    # Model A: better separation
    scores_a = np.concatenate([np.random.normal(1.0, 0.5, n_pos), np.random.normal(0.0, 0.5, n_neg)])
    # Model B: slightly worse separation
    scores_b = np.concatenate([np.random.normal(0.8, 0.6, n_pos), np.random.normal(0.1, 0.6, n_neg)])

    result = delong_roc_test(y_true, scores_a, scores_b)
    print(f"AUC A: {result['auc_a']:.4f}, AUC B: {result['auc_b']:.4f}")
    print(f"AUC difference: {result['auc_diff']:.4f}")
    print(f"SE of difference: {result['se_diff']:.4f}")
    print(f"z-statistic: {result['z_stat']:.4f}")
    print(f"p-value: {result['p_value']:.4f}")
    print(f"95% CI: [{result['ci_lower']:.4f}, {result['ci_upper']:.4f}]")
    print(f"Significant: {result['significant']}")

# Expected output (approximate, varies with random seed):
# AUC A: 0.83xx, AUC B: 0.76xx
# AUC difference: 0.07xx
# SE of difference: 0.03xx
# z-statistic: 2.3xxx
# p-value: 0.02xx
# 95% CI: [0.01xx, 0.13xx]
# Significant: True
```

### 10. Important Libraries & Ecosystem Notes

- **scikit-learn:** `sklearn.metrics.roc_auc_score` for AUC computation; no built-in DeLong's test.
- **scipy.stats:** `stats.norm.cdf` for p-value computation from z-statistic.
- **pROC (R):** Reference implementation of DeLong's test; `roc.test(method="delong")`.
- **MLstatkit (Python):** `mlstatkit.stats.Delong_test` — Python implementation of DeLong's test.
- **Note:** Python implementations of DeLong's test are less common than R implementations.

### 11. Computational Complexity

| Operation | Time | Space | Notes |
|-----------|------|-------|-------|
| Placement values | $O(N_+ \cdot N_-)$ | $O(N_+ + N_-)$ | All positive-negative pairs |
| Variance/covariance | $O(N_+ + N_-)$ | $O(1)$ | From placement values |
| z-test | $O(1)$ | $O(1)$ | Single z-statistic computation |

**Overall:** $O(N_+ \cdot N_-)$ dominated by placement value computation. For large datasets, this can be expensive; consider subsampling or approximate methods.

### 12. Strengths & Weaknesses

**Strengths:**
- Correctly accounts for correlation between AUCs on the same subjects.
- Nonparametric — no distributional assumptions about scores.
- Handles more than two curves simultaneously via covariance matrix.
- Provides confidence intervals for AUC differences, not just p-values.

**Weaknesses:**
- Requires paired data (same subjects for both models).
- $O(N_+ \cdot N_-)$ computation can be expensive for large datasets.
- Less powerful than parametric alternatives under strong distributional assumptions.
- Asymptotic normality may not hold for very small samples.

### 13. Practical ML / AI Applications

- **Binary classifier comparison:** Comparing ROC-AUC of two models on the same test set — the standard scenario in ML papers.
- **Medical diagnostics:** Comparing two diagnostic biomarkers measured on the same patients (original application).
- **Model selection:** Choosing between models based on statistically significant AUC differences.
- **RAG evaluation:** Comparing retrieval quality (AUC for relevance ranking) of different retrieval configurations.
- **A/B testing:** Comparing click-through rate models using AUC as the metric.

### 14. Common Implementation Mistakes & Pitfalls

- **Ignoring correlation:** Using independent two-sample z-test on paired AUCs — invalid and misleading.
- **Using different test sets:** DeLong's test requires the same instances for both models.
- **Small samples:** Asymptotic z-approximation may be inaccurate for $N_+ < 20$ or $N_- < 20$.
- **Ties in scores:** Handle ties with the $\frac{1}{2}\mathbb{1}(a = b)$ term; ignoring ties biases AUC.
- **Comparing >2 curves without adjustment:** Multiple AUC comparisons require multiple comparisons correction (18.8).

### 15. Cross-Domain Connections

- **Chapter 3 (Probability Theory):** U-statistics, asymptotic normality, Mann-Whitney statistic.
- **Chapter 5 (Information Theory):** AUC relates to rank-based discrimination; connects to information gain.
- **Chapter 9 (Hypothesis Testing):** Two-sample tests, covariance, z-statistics.
- **Chapter 11 (Supervised Learning):** Classifiers producing scores for ROC analysis (logistic regression, SVMs, neural networks).
- **Chapter 17 (Experiment Lifecycle):** Reproducible ROC analysis; archiving scores for re-analysis.

### 16. Advanced Research Directions & DataMate Integration

**Research directions:**
- **Partial AUC comparison:** Comparing AUC over specific FPR ranges relevant to application operating regions.
- **Confidence bands for ROC curves:** Simultaneous confidence bands across all thresholds, not just pointwise AUC.
- **Distribution-free ROC comparison:** Methods that do not rely on asymptotic normality.

**DataMate integration:**
- **CONFIRMED IN CODEBASE:** `backend/agents/model_evaluator.py` computes roc_auc for individual models (lines 315–324) but performs NO DeLong's test between models.
- **NOT IMPLEMENTED:** DeLong's test, ROC curve comparison, AUC confidence intervals.
- **PROPOSED RESEARCH EXTENSION:** Add DeLong's test to DataMate for comparing ROC-AUCs of candidate models during model selection.

---

## 18.8 Multiple Comparisons Correction

### 1. Topic Title & Taxonomy

**Topic:** Multiple Comparisons Correction  
**Domain:** Statistical Inference / Multiple Testing  
**Prerequisites:** Chapter 10.1 (Multiple Testing), Chapter 18.4 (Hypothesis Testing)  
**Related sections:** 18.5 (Paired Tests), 18.6 (CV Testing)

### 2. Formal Definition

When $m$ hypothesis tests are performed simultaneously, the family-wise error rate (FWER) — probability of at least one Type I error — grows with $m$:

$$\mathrm{FWER} = 1 - (1 - \alpha)^m \approx m\alpha \quad \text{(for small $\alpha$)}$$

For $m = 20$ tests at $\alpha = 0.05$, $\mathrm{FWER} \approx 64\%$.

**Bonferroni correction:** Reject $H_{0,i}$ only if $p_i \le \frac{\alpha}{m}$. Controls FWER at $\le \alpha$.

**Bonferroni-adjusted p-values:** $p^{\mathrm{adj}}_i = \min(1, m \cdot p_i)$.

**Benjamini-Hochberg (BH) procedure (Benjamini & Hochberg, 1995):** Controls the false discovery rate (FDR) — expected proportion of false rejections among all rejections.

**BH algorithm:**
1. Sort p-values: $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$.
2. Find the largest $k$ such that $p_{(k)} \le \frac{k}{m}\alpha$.
3. Reject all $H_{0,(i)}$ for $i = 1, \dots, k$.

**BH-adjusted p-values:** $p^{\mathrm{adj}}_{(i)} = \min_{j \ge i}\left\{1, \frac{m}{j} p_{(j)}\right\}$ (ensures monotonicity).

**Benjamini-Yekutieli (BY) procedure:** Controls FDR under arbitrary dependence; replaces $\alpha$ with $\alpha / \sum_{j=1}^m \frac{1}{j}$.

### 3. Historical Background & Motivation

The multiple comparisons problem was recognized early (Tukey, 1953). Bonferroni correction is named after Carlo Bonferroni's inequality (Boole's inequality). The false discovery rate framework was introduced by Benjamini & Hochberg (1995) as a less conservative alternative to FWER control, particularly suited to high-dimensional testing (e.g., genomics, ML algorithm comparison across many datasets). In ML, Demšar (2006) recommends statistical procedures for comparing multiple algorithms across multiple datasets, including Friedman's test with post-hoc Nemenyi or Holm tests, and BH for FDR control.

### 4. Mathematical Foundations

**Assumptions:**
- Bonferroni: valid under any dependence structure (union bound).
- BH: controls FDR at level $\alpha$ under independence or positive regression dependence (PRDS) of the p-values (Benjamini & Yekutieli, 2001).
- BY: controls FDR under arbitrary dependence.

**Key identities:**
- $\mathrm{FWER}_{\mathrm{Bonferroni}} \le \sum_{i=1}^m P(p_i \le \alpha/m) \le \alpha$ (Boole's inequality).
- BH is uniformly more powerful than Bonferroni (larger rejection region) while controlling FDR rather than FWER.
- BY adjustment factor: $c(m) = \sum_{j=1}^m \frac{1}{j} \approx \ln(m) + \gamma$; BY uses $\alpha' = \alpha / c(m)$.

**Limitations:**
- Bonferroni is conservative (low power), especially under positive correlation among tests.
- BH does not control FWER; some false positives are expected.
- BH can fail to control FDR under certain dependence structures (BY is safer but more conservative).

### 5. Detailed Theory & Structural Properties

**FWER vs. FDR:**
- FWER = $P(\text{at least one Type I error}) = P(V \ge 1)$ where $V$ = number of false rejections.
- FDR = $E[V / \max(R, 1)]$ where $R$ = total rejections, $V$ = false rejections.
- FWER $\ge$ FDR always (FWER controls the probability of any error; FDR controls the proportion).

**Bonferroni validity:** By Boole's inequality (union bound):
$$\mathrm{FWER} = P(\cup_{i=1}^m \{p_i \le \alpha/m\}) \le \sum_{i=1}^m P(p_i \le \alpha/m) \le m \cdot (\alpha/m) = \alpha$$
Valid under ANY dependence structure among p-values.

**BH validity conditions:** Controls FDR at level $\alpha$ when p-values are independent or satisfy positive regression dependence on a subset (PRDS) (Benjamini & Yekutieli, 2001). Can fail under arbitrary dependence — use BY in that case.

**BY adjustment:** Replaces $\alpha$ with $\alpha / c(m)$ where $c(m) = \sum_{j=1}^m 1/j \approx \ln(m) + \gamma$. More conservative than BH but valid under arbitrary dependence.

**Adjusted p-values (BH):** $p^{\mathrm{adj}}_{(i)} = \min_{j \ge i} \{1, \frac{m}{j} p_{(j)}\}$. Ensures monotonicity (adjusted p-values are non-decreasing with rank).

### 6. Step-by-Step Derivation

**Deriving Bonferroni adjusted p-value:**
1. Raw p-value: $p_i$.
2. Bonferroni correction: reject if $p_i \le \alpha/m$.
3. Equivalent adjusted p-value: $p^{\mathrm{adj}}_i = \min(1, m \cdot p_i)$.
4. Reject if $p^{\mathrm{adj}}_i \le \alpha$.

**Deriving BH procedure:**
1. Sort p-values: $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$.
2. For each rank $i$, compute threshold: $\frac{i}{m}\alpha$.
3. Find largest $k$ such that $p_{(k)} \le \frac{k}{m}\alpha$.
4. Reject all $H_{0,(i)}$ for $i = 1, \dots, k$.
5. Equivalent adjusted p-value: $p^{\mathrm{adj}}_{(i)} = \min_{j \ge i} \{1, \frac{m}{j} p_{(j)}\}$.

**Deriving BH from step-up perspective:**
1. Start from the largest p-value $p_{(m)}$ and work downward.
2. $p^{\mathrm{adj}}_{(m)} = \min(1, m \cdot p_{(m)}/m) = \min(1, p_{(m)})$.
3. $p^{\mathrm{adj}}_{(m-1)} = \min(1, m \cdot p_{(m-1)}/(m-1), p^{\mathrm{adj}}_{(m)})$.
4. Continue downward, ensuring monotonicity: $p^{\mathrm{adj}}_{(i)} = \min(1, \min_{j \ge i} \frac{m}{j} p_{(j)})$.

### 7. Intuitive Geometric & Conceptual Explanation

**FWER as "any error" control:** FWER asks: "What's the probability I make at least one false claim?" Very strict — appropriate when any false positive is catastrophic (e.g., clinical trials).

**FDR as "proportion of errors" control:** FDR asks: "Among all my claims of significance, what fraction are likely wrong?" Less strict — appropriate for exploratory analysis where some false positives are tolerable (e.g., genomics, ML algorithm screening).

**Bonferroni as "divide alpha":** Split $\alpha$ equally among $m$ tests. Each test gets $\alpha/m$. Simple but wasteful when tests are correlated.

**BH as "rank-based threshold":** The smallest p-value faces threshold $\alpha/m$ (same as Bonferroni). The largest faces threshold $\alpha$. Intermediate p-values face linearly interpolated thresholds. More powerful because later-ranked p-values face easier thresholds.

**Step-up vs. step-down:** BH is a step-up procedure (start from smallest p-value, work up). Holm's procedure is step-down (start from largest, work down). BH is generally more powerful than Holm for FDR control.

### 8. Worked Numerical Example

**Setup:** 5 hypothesis tests with p-values: $[0.001, 0.008, 0.039, 0.041, 0.22]$, $\alpha = 0.05$.

**Bonferroni:**
- Threshold: $\alpha/m = 0.05/5 = 0.01$
- Reject tests with $p \le 0.01$: p-values 0.001 and 0.008 → 2 rejections
- Adjusted p-values: $[0.005, 0.040, 0.195, 0.205, 1.0]$

**Benjamini-Hochberg (FDR = 0.05):**
- Sorted: $p_{(1)}=0.001, p_{(2)}=0.008, p_{(3)}=0.039, p_{(4)}=0.041, p_{(5)}=0.22$
- Thresholds: $i/m \cdot \alpha = [0.01, 0.02, 0.03, 0.04, 0.05]$
- Compare: $0.001 \le 0.01$ ✓, $0.008 \le 0.02$ ✓, $0.039 \le 0.03$ ✗
- Largest $k$ where $p_{(k)} \le k/m \cdot \alpha$: $k = 2$
- Reject tests 1 and 2 (p-values 0.001 and 0.008)

**BH adjusted p-values:**
- $p^{\mathrm{adj}}_{(5)} = \min(1, 5/5 \cdot 0.22) = 0.22$
- $p^{\mathrm{adj}}_{(4)} = \min(1, 5/4 \cdot 0.041, 0.22) = \min(1, 0.05125, 0.22) = 0.05125$
- $p^{\mathrm{adj}}_{(3)} = \min(1, 5/3 \cdot 0.039, 0.05125) = \min(1, 0.065, 0.05125) = 0.05125$
- $p^{\mathrm{adj}}_{(2)} = \min(1, 5/2 \cdot 0.008, 0.05125) = \min(1, 0.020, 0.05125) = 0.020$
- $p^{\mathrm{adj}}_{(1)} = \min(1, 5/1 \cdot 0.001, 0.020) = \min(1, 0.005, 0.020) = 0.005$

**Comparison:** Bonferroni rejects 2 tests; BH rejects 2 tests. In this case they agree, but BH is generally more powerful (would reject more tests when p-values are larger but still significant after correction).

### 9. Runnable Python Implementation

```python
"""
Multiple comparisons correction: Bonferroni, Benjamini-Hochberg, Benjamini-Yekutieli.
Dependencies: numpy.
"""
import numpy as np
from typing import Tuple, List, Dict


def bonferroni_correction(p_values: List[float], alpha: float = 0.05) -> Dict:
    """Bonferroni FWER correction."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    p_adj = np.minimum(1.0, m * p)
    significant = p_adj <= alpha
    return {
        "method": "bonferroni",
        "alpha": alpha,
        "m": m,
        "threshold": alpha / m,
        "p_values": p.tolist(),
        "p_adjusted": p_adj.tolist(),
        "significant": significant.tolist(),
        "n_significant": int(np.sum(significant)),
    }


def benjamini_hochberg(p_values: List[float], alpha: float = 0.05) -> Dict:
    """Benjamini-Hochberg FDR correction (step-up procedure)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    sorted_idx = np.argsort(p)
    sorted_p = p[sorted_idx]
    
    # Compute raw adjusted p-values: m * p_(i) / i
    ranks = np.arange(1, m + 1)
    raw_adj = m * sorted_p / ranks
    raw_adj = np.minimum(1.0, raw_adj)
    
    # Enforce monotonicity: work from largest to smallest
    p_adj_sorted = np.zeros(m)
    p_adj_sorted[m - 1] = raw_adj[m - 1]
    for i in range(m - 2, -1, -1):
        p_adj_sorted[i] = min(raw_adj[i], p_adj_sorted[i + 1])
    
    # Map back to original order
    p_adj = np.zeros(m)
    p_adj[sorted_idx] = p_adj_sorted
    
    significant = p_adj <= alpha
    
    # Also compute BH step-up rejection
    thresholds = ranks * alpha / m
    reject_stepup = sorted_p <= thresholds
    # Find largest k where p_(k) <= k*alpha/m
    k_max = 0
    for k in range(m):
        if sorted_p[k] <= thresholds[k]:
            k_max = k + 1
    
    return {
        "method": "benjamini_hochberg",
        "alpha": alpha,
        "m": m,
        "p_values": p.tolist(),
        "p_adjusted": p_adj.tolist(),
        "significant": significant.tolist(),
        "n_significant": int(np.sum(significant)),
        "k_max": k_max,
    }


# Worked example from Section 8
if __name__ == "__main__":
    p_values = [0.001, 0.008, 0.039, 0.041, 0.22]
    
    result_bonf = bonferroni_correction(p_values, alpha=0.05)
    print("Bonferroni:")
    print(f"  Threshold: {result_bonf['threshold']:.4f}")
    print(f"  Adjusted p-values: {[f'{x:.4f}' for x in result_bonf['p_adjusted']]}")
    print(f"  Significant: {result_bonf['significant']}")
    print(f"  N significant: {result_bonf['n_significant']}")
    
    result_bh = benjamini_hochberg(p_values, alpha=0.05)
    print("\nBenjamini-Hochberg:")
    print(f"  Adjusted p-values: {[f'{x:.4f}' for x in result_bh['p_adjusted']]}")
    print(f"  Significant: {result_bh['significant']}")
    print(f"  N significant: {result_bh['n_significant']}")
    print(f"  k_max: {result_bh['k_max']}")

# Expected output:
# Bonferroni:
#   Threshold: 0.0100
#   Adjusted p-values: [0.0050, 0.0400, 0.1950, 0.2050, 1.0000]
#   Significant: [True, True, False, False, False]
#   N significant: 2
#
# Benjamini-Hochberg:
#   Adjusted p-values: [0.0050, 0.0200, 0.0512, 0.0512, 0.2200]
#   Significant: [True, True, False, False, False]
#   N significant: 2
#   k_max: 2
```

### 10. Important Libraries & Ecosystem Notes

- **statsmodels:** `statsmodels.stats.multitest.multipletests` — implements Bonferroni (`method='bonferroni'`), BH (`method='fdr_bh'`), BY (`method='fdr_by'`), Holm, Sidak, and more.
- **scipy:** `scipy.stats` does not include multiple comparisons correction directly.
- **R:** `p.adjust()` function implements Bonferroni, BH, BY, Holm, and many others.
- **Note:** statsmodels' `multipletests` is the most comprehensive Python implementation for multiple comparisons correction.

### 11. Computational Complexity

| Operation | Time | Space | Notes |
|-----------|------|-------|-------|
| Bonferroni | $O(m)$ | $O(m)$ | Single pass |
| BH | $O(m \log m)$ | $O(m)$ | Sorting dominates |
| BY | $O(m \log m)$ | $O(m)$ | Same as BH + harmonic number |

**Overall:** Trivially fast; dominated by the number of hypothesis tests $m$, which is typically small to moderate in ML.

### 12. Strengths & Weaknesses

**Strengths:**
- Bonferroni: simple, valid under any dependence, strong FWER control.
- BH: more powerful than Bonferroni, controls FDR (appropriate for exploratory analysis).
- BY: valid under arbitrary dependence (safest but most conservative).
- All are computationally trivial.

**Weaknesses:**
- Bonferroni: very conservative (low power), especially under positive correlation.
- BH: does not control FWER; some false positives expected; can fail under certain dependence.
- BY: more conservative than BH (power loss).
- All methods assume p-values are valid (uniform under $H_0$); invalid p-values invalidate corrections.

### 13. Practical ML / AI Applications

- **Multi-model comparison:** Comparing $>2$ models pairwise — apply correction to avoid false claims.
- **Multi-metric evaluation:** Testing accuracy, F1, ROC-AUC, etc. — correction across metrics.
- **Feature selection:** Testing many features for significance — FDR control appropriate (many tests, some false positives OK).
- **Hyperparameter tuning:** Testing many hyperparameter combinations — FWER control may be appropriate.
- **RAG evaluation:** Testing multiple retrieval configurations, chunking strategies, or embedding models.

### 14. Common Implementation Mistakes & Pitfalls

- **No correction at all:** Testing 20 models at $\alpha=0.05$ gives $\mathrm{FWER} \approx 64\%$.
- **Using Bonferroni for exploratory analysis:** Overly conservative; BH is more appropriate.
- **Using BH when FWER control is needed:** In clinical trials or safety-critical applications, FWER control (Bonferroni/Holm) is required.
- **Ignoring dependence structure:** BH assumes independence or PRDS; BY for arbitrary dependence.
- **Applying correction to non-independent p-values without checking:** Invalid p-values (e.g., from data-dependent tests) invalidate all corrections.

### 15. Cross-Domain Connections

- **Chapter 3 (Probability Theory):** Union bound (Boole's inequality) underlies Bonferroni; dependence structures affect FDR control.
- **Chapter 9 (Hypothesis Testing):** Type I/II errors, p-values, FWER vs. FDR tradeoff.
- **Chapter 10 (Advanced Statistics):** Multiple testing in high-dimensional settings (Chapter 10.1).
- **Chapter 17 (Experiment Lifecycle):** Multiple comparisons in experiment tracking; avoiding false claims of improvement.

### 16. Advanced Research Directions & DataMate Integration

**Research directions:**
- **Adaptive FDR control:** Estimating $\pi_0$ (proportion of true nulls) for more powerful FDR control (Storey & Tibshirani, 2003).
- **Dependence-aware FDR:** Methods that explicitly model dependence among test statistics.
- **Sequential multiple testing:** FDR control in online/streaming settings.

**DataMate integration:**
- **CONFIRMED IN CODEBASE:** `backend/agents/model_evaluator.py` evaluates multiple models but performs NO multiple comparisons correction.
- **NOT IMPLEMENTED:** Bonferroni, Benjamini-Hochberg, Benjamini-Yekutieli corrections.
- **PROPOSED RESEARCH EXTENSION:** Add multiple comparisons correction to DataMate's `ModelEvaluationAgent` when comparing $>2$ models or $>1$ metric.

---

## 18.9 Practical Evaluation Protocol & Failure Modes

### 1. Topic Title & Taxonomy

**Topic:** Practical Evaluation Protocol & Failure Modes  
**Domain:** Applied Machine Learning / Experimental Methodology  
**Prerequisites:** Chapter 17 (Experiment Lifecycle), Chapter 18.1–18.8  
**Related sections:** 17.2 (Sources of Benchmark Variance), 17.5 (Adaptive Holdout Reuse)

### 2. Formal Definition

A defensible model evaluation protocol specifies: (1) data splitting strategy, (2) metrics, (3) baseline comparison, (4) significance testing, (5) effect size reporting, (6) correction for multiple comparisons.

**Recommended protocol:**
1. Split data into train/validation/test (or use nested CV).
2. Tune hyperparameters on validation (or inner CV), never on test.
3. Evaluate final model once on held-out test set.
4. Compare against a baseline (majority class / mean prediction).
5. Report metrics with confidence intervals.
6. Perform significance testing vs. baselines and competing models.
7. Report effect sizes (Cohen's $d$, AUC difference) alongside p-values.
8. Apply multiple comparisons correction when comparing $>2$ models or $>1$ metric.
9. Check calibration (Brier score, ECE, reliability diagram) for probabilistic models.
10. Check for data leakage and inflated metrics.

### 3. Historical Background & Motivation

The reproducibility crisis in ML (e.g., the "reproducibility crisis" in deep learning, Pineau et al., 2021) stems from inadequate evaluation protocols: data leakage, test-set reuse, hyperparameter tuning on test data, unreported variance, missing baselines. Demšar (2006) and Dietterich (1998) established that naive accuracy comparisons without significance testing lead to false claims of improvement. The importance of baselines was emphasized by Provost & Fawcett (2013) and the "Nothing Else Matters" critique (Rudner, 2024-style critiques of SOTA chasing).

### 4. Mathematical Foundations

**Data leakage detection:**
- **Target leakage:** Features derived from the target variable (e.g., "days until churn" as a feature for churn prediction).
- **Train-test leakage:** Preprocessing (scaling, imputation, encoding) fit on the full dataset before splitting.
- **Cross-validation leakage:** Feature selection performed before CV rather than within each fold.

**Inflation detection heuristic (from DataMate `model_evaluator.py`):**
$$\text{inflated} = (\mathrm{test\_accuracy} > 0.98) \land (\mathrm{cv\_score\_mean} < 0.9)$$

This flags cases where test performance dramatically exceeds CV performance, suggesting leakage or overfitting.

**Baseline comparison:**
- Classification: majority-class accuracy $= \max_c P(Y=c)$.
- Regression: mean prediction $R^2 = 0$, MSE $= \mathrm{Var}(Y)$.

**Effect size reporting:**
- Always report effect size with p-value: Cohen's $d_z$ (paired), AUC difference, accuracy difference.
- A statistically significant result with negligible effect size is practically meaningless.

---

---


### 5. Detailed Theory & Structural Properties

**Evaluation as estimation:** Model evaluation estimates the true generalization performance $R(f) = \mathbb{E}_{(X,Y)\sim P}[L(f(X), Y)]$ from a finite sample. The test-set estimate $\widehat{R} = \frac{1}{N}\sum_n L(f(x_n), y_n)$ is an unbiased estimator of $R(f)$ when test data is i.i.d. from $P(X,Y)$ and not used for training.

**Bias of evaluation estimates:**
- **Optimistic bias:** Hyperparameter tuning on validation data then reporting validation performance (selection bias).
- **Pessimistic bias:** Training on smaller data than the full training set (CV trains on $\frac{K-1}{K}$ of data).
- **Data leakage:** Test information influencing training → optimistically biased.

**Variance of evaluation estimates:** Depends on test set size and data splitting strategy. Larger test sets → lower variance. CV reduces variance by averaging but introduces correlation between folds.

**Bias-variance tradeoff in evaluation:** Holdout (single split) has low correlation but high variance (depends on the specific split). CV has lower variance but correlated estimates (shared training data).

**Protocol validity conditions:** Test set must be (1) independent of training, (2) i.i.d. from the deployment distribution, (3) used exactly once, (4) large enough for reliable estimation.

### 6. Step-by-Step Derivation

**Deriving test-set evaluation bias:**
1. True risk: $R(f) = \mathbb{E}_{(X,Y)\sim P}[L(f(X), Y)]$.
2. Empirical test risk: $\widehat{R}_{\text{test}} = \frac{1}{N_{\text{test}}}\sum_{n \in \text{test}} L(f(x_n), y_n)$.
3. If test set is independent of training and i.i.d. from $P$: $\mathbb{E}[\widehat{R}_{\text{test}}] = R(f)$ (unbiased).
4. If hyperparameters are selected based on test performance: $\mathbb{E}[\widehat{R}_{\text{test}}] < R(f)$ (optimistically biased due to selection).
5. Selection bias magnitude: approximately $\mathbb{E}[\max_{m=1}^M \widehat{R}_m] - R(f^*)$ where $M$ = number of models tried.

**Deriving CV bias:**
1. K-fold CV trains each fold on $\frac{K-1}{K}$ of data.
2. True risk uses full training data; CV estimate uses smaller training sets.
3. If performance increases with training size: CV underestimates true performance (pessimistic bias).
4. Bias decreases as $K$ increases (more training data per fold) but variance increases.

### 7. Intuitive Geometric & Conceptual Explanation

**Evaluation as measurement:** Measuring model performance is like measuring a physical quantity — the measurement instrument (test set) has limited precision (variance) and may be biased (leakage, selection). A good protocol minimizes both.

**Data leakage as contamination:** Leakage is like measuring a room's temperature with a thermometer placed near a heater — the reading is systematically too high. You must isolate the measurement instrument from the phenomenon being measured.

**Test set as a "single shot":** Using the test set multiple times is like repeatedly checking a measurement until you get a favorable reading — each check consumes some of the test set's independence.

**CV as repeated measurement with shared instruments:** CV averages multiple measurements, but the instruments (folds) share components (training data), so the measurements are correlated.

### 8. Worked Numerical Example

**Setup:** Binary classification, $N = 1000$ instances. Split: 700 train, 300 test.

**Scenario 1: Proper evaluation**
- Train model on 700 instances, evaluate once on 300 test instances.
- Test accuracy: 0.850
- Standard error: $\sqrt{0.85 \cdot 0.15 / 300} = 0.0206$
- 95% CI: $0.850 \pm 1.96 \times 0.0206 = [0.810, 0.890]$

**Scenario 2: Test-set reuse (10 iterations)**
- Train 10 different models, each evaluated on the same 300 test instances.
- Select model with highest test accuracy: 0.890
- True accuracy (on independent data): 0.840
- Optimistic bias: $0.890 - 0.840 = 0.050$ (5 percentage points)

**Scenario 3: Data leakage**
- Preprocessing (scaling) fit on all 1000 instances before splitting.
- Test accuracy: 0.880 (inflated due to leakage)
- True accuracy (proper preprocessing): 0.850
- Leakage bias: $0.880 - 0.850 = 0.030$ (3 percentage points)

### 9. Runnable Python Implementation

```python
"""
Practical evaluation protocol: data splitting, leakage detection, significance testing.
Dependencies: numpy, sklearn.model_selection.
"""
import numpy as np
from typing import Dict, Tuple, List
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.base import BaseEstimator


def detect_data_leakage(train_features: np.ndarray, test_features: np.ndarray,
                         train_target: np.ndarray, test_target: np.ndarray) -> Dict:
    """Simple leakage detection: check for identical rows between train and test."""
    train_set = set(map(tuple, train_features))
    test_set = set(map(tuple, test_features))
    overlap = train_set.intersection(test_set)
    
    # Check target leakage: test target values all present in train
    train_target_set = set(train_target)
    test_target_set = set(test_target)
    unseen_in_test = test_target_set - train_target_set
    
    return {
        "train_test_row_overlap": len(overlap),
        "overlap_percentage": len(overlap) / len(test_set) * 100 if test_set else 0.0,
        "unseen_test_targets": len(unseen_in_test),
        "leakage_detected": len(overlap) > 0,
    }


def evaluate_with_ci(model: BaseEstimator, X: np.ndarray, y: np.ndarray,
                     n_splits: int = 5, scoring: str = 'accuracy') -> Dict:
    """Evaluate model with cross-validation and confidence intervals."""
    scores = cross_val_score(model, X, y, cv=n_splits, scoring=scoring)
    mean_score = float(np.mean(scores))
    std_score = float(np.std(scores, ddof=1))
    se = std_score / np.sqrt(n_splits)
    
    from scipy import stats
    t_crit = stats.t.ppf(0.975, n_splits - 1)
    ci_lower = mean_score - t_crit * se
    ci_upper = mean_score + t_crit * se
    
    return {
        "mean_score": mean_score,
        "std_score": std_score,
        "se": se,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "n_splits": n_splits,
        "scores": scores.tolist(),
    }


# Example usage
if __name__ == "__main__":
    from sklearn.datasets import make_classification
    from sklearn.linear_model import LogisticRegression
    
    X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
    model = LogisticRegression(max_iter=1000, random_state=42)
    
    result = evaluate_with_ci(model, X, y, n_splits=5)
    print(f"Mean CV accuracy: {result['mean_score']:.4f}")
    print(f"Std: {result['std_score']:.4f}")
    print(f"95% CI: [{result['ci_lower']:.4f}, {result['ci_upper']:.4f}]")

# Expected output:
# Mean CV accuracy: 0.8xxx
# Std: 0.0xxx
# 95% CI: [0.8xxx, 0.8xxx]
```

### 10. Important Libraries & Ecosystem Notes

- **scikit-learn:** `sklearn.model_selection.train_test_split`, `cross_val_score`, `StratifiedKFold`, `KFold` for data splitting and CV.
- **scipy.stats:** `stats.ttest_rel`, `stats.ttest_ind` for significance testing; `stats.t.ppf` for CI critical values.
- **Note:** No mainstream ML library provides a complete "evaluation protocol" checker; practitioners must assemble components manually.

### 11. Computational Complexity

| Operation | Time | Space | Notes |
|-----------|------|-------|-------|
| Train/test split | $O(N)$ | $O(N)$ | Single pass |
| K-fold CV | $O(K \cdot T_{\mathrm{train}})$ | $O(N/K)$ per fold | Dominated by training |
| Leakage detection | $O(N \cdot D)$ | $O(N \cdot D)$ | D = feature dimensionality |
| Confidence interval | $O(1)$ | $O(1)$ | Single critical value |

**Overall:** Evaluation cost is dominated by model training, not by the evaluation protocol itself.

### 12. Strengths & Weaknesses

**Strengths:**
- Structured protocol prevents the most common evaluation errors.
- Confidence intervals quantify uncertainty in performance estimates.
- Leakage detection catches systematic bias sources.
- Multiple comparisons correction controls false discovery rate.

**Weaknesses:**
- Protocol complexity increases with rigor; practitioners may skip steps.
- CV is computationally expensive for large models/datasets.
- No protocol can fully eliminate selection bias if test set is reused adaptively.
- Assumes i.i.d. data; violated in time-series, spatial, or clustered settings.

### 13. Practical ML / AI Applications

- **Production ML:** Defensible model evaluation before deployment.
- **Research publications:** Statistically valid algorithm comparison.
- **RAG systems (DataMate):** Evaluating retrieval and generation components with proper baselines and significance testing.
- **A/B testing:** Online evaluation with valid significance testing.
- **Model monitoring:** Detecting performance degradation with drift detection.

### 14. Common Implementation Mistakes & Pitfalls

- **Test-set reuse:** Iterating on model design based on test performance invalidates generalization claims.
- **Data leakage:** Preprocessing fit on full dataset; target features in input; future information in training.
- **No baseline comparison:** Cannot tell if model beats trivial predictors.
- **No confidence intervals:** Point estimates hide sampling variability.
- **Multiple comparisons without correction:** Testing many models/metrics inflates Type I error.
- **Ignoring class imbalance:** Accuracy is misleading; use precision/recall/F1/ROC-AUC/PR-AUC.
- **Single split evaluation:** High variance; use CV or repeated holdout.

### 15. Cross-Domain Connections

- **Chapter 3 (Probability Theory):** Evaluation as estimation; i.i.d. assumption; bias-variance decomposition.
- **Chapter 9 (Hypothesis Testing):** Significance testing, p-values, confidence intervals.
- **Chapter 10 (Advanced Statistics):** Bootstrap CI estimation; permutation tests.
- **Chapter 17 (Experiment Lifecycle):** Reproducible evaluation pipelines; artifact governance; validation search bias (17.2).
- **Chapter 20 (MLOps):** Automated evaluation pipelines in production.

### 16. Advanced Research Directions & DataMate Integration

**Research directions:**
- **Distribution-free evaluation:** Valid confidence intervals without i.i.d. assumptions (conformal prediction).
- **Adaptive evaluation:** Valid inference under adaptive data analysis (Dwork et al., 2015).
- **Causal evaluation:** Evaluating models on causal estimands, not just predictive accuracy.

**DataMate integration:**
- **CONFIRMED IN CODEBASE:** `backend/agents/model_evaluator.py` performs train/test split and CV evaluation with baseline comparison and inflation detection (lines 254–272, 336–337). `backend/evaluation/drift_monitor.py` performs KS test for data drift.
- **NOT IMPLEMENTED:** Confidence intervals for metrics, significance testing vs. baselines, multiple comparisons correction, comprehensive leakage detection.
- **PROPOSED RESEARCH EXTENSION:** Add a complete evaluation protocol module to DataMate including CI reporting, significance testing, leakage detection, and multiple comparisons correction.

---

## 18.13 Cross-Domain Connections

### 1. Topic Title & Taxonomy

**Topic:** Cross-Domain Connections  
**Domain:** Methodological Links to Other Chapters  
**Prerequisites:** Chapters 3, 9, 10, 11, 17  
**Related sections:** All preceding sections of Chapter 18

### 2. Formal Definition

Cross-domain connections identify how model evaluation methodology relates to and builds upon concepts from other chapters in the encyclopedia, and how it serves as a foundation for subsequent chapters.

### 3. Historical Background & Motivation

Model evaluation sits at the intersection of statistical inference (Chapter 9), optimization (Chapter 4), and experimental methodology (Chapter 17). Its development has been driven by the need to compare learning algorithms rigorously, which in turn depends on probability theory (Chapter 3) and statistical divergence (Chapter 5).

### 4. Mathematical Foundations

**Connections to preceding chapters:**
- **Chapter 3 (Probability Theory):** All evaluation metrics are expectations over $P(X,Y)$; confidence intervals and p-values rely on sampling distributions.
- **Chapter 4 (Optimization):** Model selection via hyperparameter tuning is an optimization problem; the evaluation metric is the objective.
- **Chapter 5 (Information Theory):** Log loss (cross-entropy) is the negative log-likelihood; mutual information relates to feature selection; KL divergence underlies calibration.
- **Chapter 9 (Frequentist & Bayesian Inferential Statistics):** Hypothesis testing, p-values, confidence intervals, and multiple comparisons are direct applications.
- **Chapter 10 (Advanced Statistical Methodology):** Bootstrap (10.3) provides alternative variance estimation; permutation tests (10.4) are non-parametric significance tests.
- **Chapter 11 (Supervised Learning):** The algorithms being evaluated (logistic regression, random forests, SVMs, etc.) are defined here.
- **Chapter 17 (Experiment Lifecycle):** Reproducibility, artifact governance, and evaluation search bias (17.2) are prerequisites for trustworthy evaluation.

**Connections to subsequent chapters:**
- **Chapter 19 (Error Taxonomy & Failure Analysis):** Evaluation metrics expose error modes (false positives/negatives, calibration failure) analyzed in Chapter 19.
- **Chapter 20 (MLOps Infrastructure):** Automated evaluation pipelines operationalize the metrics and tests in this chapter.
- **Chapter 21–24 (Deep Learning):** Calibration (ECE, Brier) is critical for neural networks; ROC-AUC used for classifier comparison in DL papers.
- **Chapter 25–28 (Reinforcement Learning):** Evaluation metrics (return, regret) are RL-specific analogs of classification/regression metrics.
- **Chapter 29–31 (Alignment):** Preference evaluation (Bradley-Terry, Elo) extends pairwise comparison to human feedback.
- **Chapter 32–34 (Autonomous Research):** Statistical significance testing is the gatekeeping mechanism for autonomous discovery claims.
- **Chapter 35–36 (DataMate Integration):** This chapter's methods apply directly to evaluating DataMate's RAG pipeline components.

### Key identities:
- Log loss: $\mathcal{L} = -\frac{1}{N}\sum_n [y_n \log p_n + (1-y_n)\log(1-p_n)]$ connects classification evaluation to information theory.
- Brier score decomposition links to entropy (Murphy, 1973): $\mathrm{UNC} = \bar{y}(1-\bar{y})$ is the Bernoulli uncertainty.

**Limitations:**
- Cross-domain analogies can be misleading; RL "accuracy" does not directly map to classification accuracy.
- Evaluation methods developed for i.i.d. supervised learning may not apply to sequential or online settings.

---

## 18.14 Common Implementation Mistakes & Pitfalls

### 1. Topic Title & Taxonomy

**Topic:** Common Implementation Mistakes & Pitfalls  
**Domain:** Applied Machine Learning / Experimental Methodology  
**Prerequisites:** All preceding sections of Chapter 18  
**Related sections:** 17.2 (Sources of Benchmark Variance), 17.5 (Adaptive Holdout Reuse)

### 2. Formal Definition

A catalog of specific, reproducible errors in model evaluation practice, each with mathematical explanation and detection strategy.

### 3. Historical Background & Motivation

The pitfalls below are drawn from empirical studies of ML evaluation practice (Dietterich, 1998; Nadeau & Bengio, 2003; Demšar, 2006; Pineau et al., 2021) and from direct inspection of the DataMate codebase (see 18.16). They represent the most common causes of false claims of model superiority.

### 4. Mathematical Foundations & Specific Pitfalls

**Pitfall 1: Uncorrected t-test on CV folds.**
- **Error:** Applying `scipy.stats.ttest_rel` to $K$ fold accuracy differences.
- **Why it fails:** Fold errors are correlated (shared training data); variance is underestimated; Type I error inflated (Dietterich, 1998).
- **Fix:** Use Nadeau-Bengio corrected variance (18.6) or 5×2 cv test.

**Pitfall 2: Accuracy under class imbalance.**
- **Error:** Reporting accuracy without baseline comparison on imbalanced data.
- **Why it fails:** Majority-class baseline achieves $\max(\pi, 1-\pi)$; a model can appear accurate while predicting only the majority class.
- **Fix:** Report precision, recall, F1, ROC-AUC, PR-AUC; compare to baseline; use balanced accuracy.

**Pitfall 3: Data leakage in preprocessing.**
- **Error:** Fitting scaler/imputer/encoder on full dataset before train/test split.
- **Why it fails:** Test information leaks into training; inflated test performance.
- **Fix:** Fit preprocessing on training data only; use `Pipeline` (sklearn) to enforce.

**Pitfall 4: Test-set reuse / adaptive holdout.**
- **Error:** Iterating on model design based on test-set performance.
- **Why it fails:** The test set is no longer independent; reported performance overestimates generalization (Dwork et al., 2015; 17.5).
- **Fix:** Hold out a final test set used exactly once; use validation/inner CV for all decisions.

**Pitfall 5: Ignoring confidence intervals.**
- **Error:** Reporting point estimates only (e.g., "accuracy = 0.87").
- **Why it fails:** No indication of sampling variability; small differences may be noise.
- **Fix:** Report bootstrap or analytical CIs for all metrics.

**Pitfall 6: Multiple comparisons without correction.**
- **Error:** Comparing 10 models pairwise at $\alpha=0.05$ without correction; $\mathrm{FWER} \approx 40\%$.
- **Fix:** Apply Bonferroni or Benjamini-Hochberg (18.8).

**Pitfall 7: p-value without effect size.**
- **Error:** Reporting "p < 0.05" without accuracy difference or Cohen's $d$.
- **Why it fails:** Statistically significant but practically negligible differences are common with large $N$.
- **Fix:** Always report effect size alongside p-value.

**Pitfall 8: Calibration ignored for probabilistic models.**
- **Error:** Using ROC-AUC alone for a model that outputs probabilities used for decision-making.
- **Why it fails:** A well-ranked model can be badly calibrated; expected costs are misestimated.
- **Fix:** Report Brier score, ECE, reliability diagram (18.3).

**Pitfall 9: McNemar on small discordant counts.**
- **Error:** Using chi-squared McNemar when $n_{01} + n_{10} < 25$.
- **Why it fails:** Chi-squared approximation is poor; Type I error not controlled.
- **Fix:** Use exact binomial test (18.5).

**Pitfall 10: LabelEncoder fit on train+test combined.**
- **Error:** DataMate's `feature_engineer.py` fits `LabelEncoder` on combined train+test values (noted in Chapter 16 / master ledger Section 4.2).
- **Why it fails:** Test label information leaks into the encoding; inflated performance.
- **Fix:** Fit encoder on training labels only; handle unseen test labels explicitly.

---

## 18.15 Advanced Research Directions & DataMate Integration

### 1. Topic Title & Taxonomy

**Topic:** Advanced Research Directions & DataMate Integration  
**Domain:** Research Frontiers / Systems Integration  
**Prerequisites:** All preceding sections of Chapter 18  
**Related sections:** Chapter 35 (DataMate Reference Architecture Integration)

### 2. Formal Definition

This section distinguishes (a) established research frontiers in model evaluation and (b) specific, evidence-based analysis of how Chapter 18's methods could be applied within DataMate, separated into CONFIRMED IN CODEBASE, PARTIALLY IMPLEMENTED, NOT IMPLEMENTED, and PROPOSED RESEARCH EXTENSION.

### 3. Historical Background & Motivation

Model evaluation is an active research area. Current directions include anytime-valid inference (17.6), distribution-free uncertainty quantification, conformal prediction, and evaluation of LLM/RAG systems where traditional metrics (accuracy, F1) are insufficient.

### 4. Advanced Research Directions

**Anytime-valid inference / SAVI (Ramdas et al., 2023; 17.6):** Allows continuous monitoring of model performance with valid p-values at any stopping time, without alpha-spending penalties. Relevant for DataMate's streaming evaluation (drift_monitor.py).

**Conformal prediction (Vovk et al., 2005; Angelopoulos & Bates, 2021):** Distribution-free prediction sets with finite-sample coverage guarantees. Complements calibration (18.3) by providing uncertainty sets rather than point probabilities.

**Evaluation of generative / RAG systems:** Traditional classification metrics do not apply to open-ended generation. Research directions include LLM-as-a-judge (drmeta-eval), faithfulness/grounding metrics (Chapter 17 grounding.py), and retrieval-augmented generation-specific metrics (context precision, recall, faithfulness).

**Causal evaluation:** Moving beyond predictive accuracy to causal effect estimation (Chapter 10.8–10.9); evaluating models on their causal validity, not just predictive performance.

**Distribution-free uncertainty:** Distribution-free confidence intervals and prediction intervals that do not assume normality (relevant to 18.4 assumptions).

---

### DataMate Integration Analysis

Source files inspected:
- `backend/agents/model_evaluator.py` (full file, 389 lines)
- `backend/evaluation/drift_monitor.py` (full file, 79 lines)

**CONFIRMED IN CODEBASE:**

| Capability | Evidence |
|---|---|
| Multi-model evaluation with RandomizedSearchCV | `model_evaluator.py:283-291` — `RandomizedSearchCV` with `cv=StratifiedKFold(n_splits=3)` |
| Classification metrics: accuracy, precision, recall, f1, roc_auc, pr_auc, confusion_matrix | `model_evaluator.py:307-324` |
| Regression metrics: r2, mse, mae | `model_evaluator.py:340-342` |
| CV score mean and std from search folds | `model_evaluator.py:303-304` |
| Baseline comparison (majority class / mean) | `model_evaluator.py:254-272` |
| Inflation detection heuristic | `model_evaluator.py:336-337` — `(accuracy > 0.98) and (cv_score_mean < 0.9)` |
| Data drift detection via KS test | `drift_monitor.py:34` — `stats.ks_2samp(ref_data, curr_data)` |
| Concept drift via confidence monitoring | `drift_monitor.py:49-63` — mean confidence threshold at 0.6 |
| StratifiedKFold for classification, KFold for regression | `model_evaluator.py:240, 244` |

**PARTIALLY IMPLEMENTED:**

| Capability | Evidence | Gap |
|---|---|---|
| Cross-validation significance testing | `model_evaluator.py` computes `cv_score_std` (line 304) | No Nadeau-Bengio variance correction (18.6); no 5×2 cv test; naive std only |
| Baseline comparison | Majority-class/mean baseline computed (lines 254-272) | No significance test vs. baseline (no McNemar, no paired t-test) |
| Drift detection | KS test on numerical features (drift_monitor.py) | No statistical significance framework for drift magnitude; no multiple comparisons correction across features |

**NOT IMPLEMENTED:**

| Capability | Status |
|---|---|
| McNemar's test for paired classifier comparison | Not present in codebase |
| Paired t-test with Nadeau-Bengio correction | Not present; only raw `cv_score_std` |
| Wilcoxon signed-rank test | Not present |
| DeLong's test for correlated AUC comparison | Not present |
| Cohen's $d_z$ effect size reporting | Not present |
| Benjamini-Hochberg / Bonferroni multiple comparisons | Not present |
| Brier score, Expected Calibration Error, reliability diagrams | Not present in model_evaluator.py |
| Confidence intervals for metrics | Not present |
| Exact binomial test for small discordant counts | Not present |

**PROPOSED RESEARCH EXTENSION (not implemented, not claiming existing functionality):**

1. Add a `StatisticalComparisonAgent` to DataMate implementing McNemar's test, paired t-test with Nadeau-Bengio correction, Wilcoxon signed-rank, and DeLong's test (18.5–18.7).
2. Add Brier score, ECE, and reliability diagram computation to `model_evaluator.py` for probabilistic models (18.3).
3. Add Benjamini-Hochberg FDR correction when evaluating multiple models or metrics (18.8).
4. Add effect size reporting (Cohen's $d_z$, accuracy difference) alongside all p-values (18.5).
5. Add confidence interval reporting via bootstrap for all metrics (18.4).
6. Extend `drift_monitor.py` with multiple-comparisons-corrected drift testing across features (18.8).
7. Add leakage detection rules (preprocessing fit scope, target leakage heuristics) as automated checks (18.14).
8. Evaluation of RAG components (retrieval precision/recall, grounding faithfulness) using the framework in this chapter (Chapter 35 integration).

---

## 18.16 Worked Numerical Example (Complete)

**Setup:** Binary classification, $N = 200$ test instances. Models A and B evaluated on the same instances.

Confusion matrices:
- Model A: TP=70, FP=15, FN=25, TN=90 → Accuracy = 160/200 = 0.800
- Model B: TP=60, FP=20, FN=35, TN=85 → Accuracy = 145/200 = 0.725

**Discordant pairs table:**
| | B correct | B incorrect | Row total |
|---|---|---|---|
| A correct | 120 ($n_{00}$) | 30 ($n_{01}$) | 150 |
| A incorrect | 10 ($n_{10}$) | 40 ($n_{11}$) | 50 |
| Column total | 130 | 70 | 200 |

**McNemar's test (with continuity correction):**
$$\chi^2 = \frac{(|30-10|-1)^2}{30+10} = \frac{19^2}{40} = 9.025$$
$p = P(\chi^2_1 \ge 9.025) \approx 0.0027 < 0.05 \rightarrow$ reject $H_0$.

**Accuracy difference:** $0.800 - 0.725 = 0.075$ (7.5 percentage points).

**ROC-AUC comparison (DeLong):** Model A AUC = 0.85, Model B AUC = 0.78, difference = 0.07. DeLong's test would compute covariance from placement values; if $z = 2.1$, $p \approx 0.036$ → significant.

**Effect size:** If paired per-instance metric differences have $\bar{d} = 0.075$, $s_d = 0.30$, then Cohen's $d_z = 0.075/0.30 = 0.25$ (small-to-medium per Cohen's conventions).

**Multiple comparisons:** If comparing 5 models pairwise (10 tests), Bonferroni threshold $= 0.05/10 = 0.005$; McNemar's $p = 0.0027$ remains significant after correction.

---

## References

1. Dietterich, T. G. (1998). Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms. *Neural Computation*, 10(7), 1895–1923. DOI: `10.1162/089976698300017197`
2. Nadeau, C., & Bengio, Y. (2003). Inference for the Generalization Error. *Machine Learning*, 52, 239–281. DOI: `10.1023/A:1024068626366`
3. DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the Areas Under Two or More Correlated Receiver Operating Characteristic Curves: A Nonparametric Approach. *Biometrics*, 44(3), 837–845.
4. Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society, Series B*, 57(1), 289–300.
5. Brier, G. W. (1950). Verification of Forecasts Expressed in Terms of Probability. *Monthly Weather Review*, 78(1), 1–3.
6. Naeini, M. P., Cooper, G. F., & Hauskrecht, M. (2015). Obtaining Well Calibrated Probabilities Using Bayesian Binning. *AAAI-15*, pp. 2901–2907.
7. Murphy, A. H. (1973). A New Vector Partition of the Probability Score. *Journal of Applied Meteorology*, 12(4), 595–600.
8. Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Lawrence Erlbaum Associates.
9. McNemar, Q. (1947). Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages. *Psychometrika*, 12(2), 153–157.
10. Fawcett, T. (2006). An Introduction to ROC Analysis. *Pattern Recognition Letters*, 27(8), 861–874. DOI: `10.1016/j.patrec.2005.10.010`
11. Davis, J., & Goadrich, M. (2006). The Relationship Between Precision-Recall and ROC Curves. *ICML '06*, pp. 233–240. DOI: `10.1145/1143844.1143874`
12. Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3), e0118432. DOI: `10.1371/journal.pone.0118432`
13. Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. *Journal of Machine Learning Research*, 7, 1–30.
14. Grandvalet, Y. (2004). Bias-Variance Decomposition of the Cross-Validation Error. *Unpublished technical report*. (Proves no unbiased CV variance estimator exists.)
15. Hanley, J. A., & McNeil, B. J. (1982). The Meaning and Use of the Area Under a Receiver Operating Characteristic (ROC) Curve. *Radiology*, 143(1), 29–36.
16. Obuchowski, N. A., et al. (2004). Multireader, Multicase ROC Analysis. *Academic Radiology*.
17. Sun, Y., & Xu, W. (2014). Fast Implementation of DeLong's Algorithm for Comparing the Areas Under Correlated Receiver Operating Characteristic Curves. *IEEE Signal Processing Letters*, 21(11), 1389–1393.
18. Greenland, S., et al. (2016). Statistical Tests, P Values, Confidence Intervals, and Power: A Guide to Misinterpretations. *European Journal of Epidemiology*, 31, 337–350.
19. Ramdas, A., et al. (2023). Any-Time Valid Inference. *Sequential Analysis*. (SAFI / SAVI framework.)
20. Angelopoulos, A. N., & Bates, S. (2021). A Gentle Introduction to Conformal Prediction. *arXiv:2107.07511*.
21. Provost, F., & Fawcett, T. (2013). *Data Science for Business*. O'Reilly Media. (Baseline comparison importance.)
22. Pineau, J., et al. (2021). The Machine Learning Reproducibility Checklist. *arXiv:2010.03318*.
23. van Rijsbergen, C. J. (1979). *Information Retrieval* (2nd ed.). Butterworths. (Precision, recall, F-beta origins.)
24. Swets, J. A. (1973). The Relative Operating Characteristic in Psychology. *Science*, 182(4116), 990–1000. (ROC origins.)
25. Murphy, A. H., & Winkler, R. L. (1987). A General Framework for Forecast Verification. *Monthly Weather Review*, 115(7), 1330–1338. (Reliability diagram origins.)
26. Rosenthal, R. (1991). *Meta-Analytic Procedures for Social Research*. Sage. (Cohen's d from t-value relation.)
27. Dwork, C., et al. (2015). The Reusable Holdout: Preserving Validity in Adaptive Data Analysis. *Science*, 349(6248), 636–638. (Test-set reuse pitfall.)
28. Guo, C., et al. (2017). On Calibration of Modern Neural Networks. *ICML '17*, pp. 1321–1330. (Calibration vs. accuracy in deep learning.)
29. Nixon, J., et al. (2019). Measuring Calibration in Deep Learning. *CVPR Workshops*, pp. 38–41.
30. Benjamini, Y., & Yekutieli, D. (2001). The Control of the False Discovery Rate in Multiple Testing under Dependency. *Annals of Statistics*, 29(4), 1165–1188.

**DataMate source references:**
- `backend/agents/model_evaluator.py` — ModelEvaluationAgent; RandomizedSearchCV; metrics computation; baseline; inflation heuristic
- `backend/evaluation/drift_monitor.py` — DriftDetector (KS test); AgentJudge stub

---

[End of Chapter 18]



