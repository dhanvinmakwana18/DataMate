# Part 2 Experiment Findings

**Status:** Isolated smoke experiments only. No production promotion, pipeline integration, or universal model-superiority claim is made.

## DeepAR — M4 Weekly

**Dataset:** `Salesforce/lotsa_data`, config `m4_weekly`, Apache-2.0.  
**Observed result:** The compact LSTM trained and generated Monte Carlo forecasts, but the three-epoch smoke run was not useful for deployment.

- Test MSE: **15,223,391.66**
- Pinball loss at τ=0.5: **1,771.28**
- Empirical 90% interval coverage: **0.0**
- Average 90% interval width: **2.7186**

**Finding:** DeepAR is **not validated** for DataMate. The experiment demonstrates execution, not forecast quality or advantage over the existing forecasting baselines.

## Autoencoder anomaly detection — Mammography

**Dataset:** `MLLab-TS/mammography`, 11,183 rows, six features, 260 anomalies. License was not declared in retrieved metadata.

| Method | ROC-AUC | PR-AUC |
|---|---:|---:|
| Autoencoder | 0.7439 | 0.1253 |
| IsolationForest | **0.8488** | **0.1508** |

The autoencoder also produced F1 **0.1488** and false-negative rate **0.8846**. Reconstruction scores increased under out-of-bounds scaling probes, but this does not establish reliability or calibrated anomaly probability.

**Finding:** The autoencoder **did not beat IsolationForest** and is rejected as a replacement baseline. Its scores remain **UNCALIBRATED_SCORE**, consistent with the reliability concerns in Bouman & Heskes and the benchmark-driven caution of ADBench.

## Deep tabular models — Pima Indians Diabetes

**Dataset:** `khoaguin/pima-indians-diabetes-database`, 768 rows, eight features. License was not declared in retrieved metadata.

| Model | ROC-AUC | Accuracy | Log loss |
|---|---:|---:|---:|
| ResNet | 0.8012 | 0.7143 | 0.5033 |
| FT-Transformer | **0.8502** | **0.7403** | **0.4636** |

**Finding:** FT-Transformer performed better than ResNet on this single small dataset and split. This is insufficient evidence for general deep-tabular superiority or a production routing change. Tree and linear baselines remain the default.

## Verification and limitations

- Part 2 and related tests: **111 passed**, 0 failed, 0 skipped, in **15.73s**.
- Full backend suite: **315 passed, 2 failed, 2 skipped**, in **225.83s**.
- Non-backend suite: **180 passed, 0 failed, 4 skipped**, in **114.22s**; its shell wrapper returned exit code 1.
- Sandbox test files were excluded: **Unverified**.
- CUDA was verified by matrix multiplication, but these experiments ran on CPU: **GPU model training is Unverified**.

These are small, resource-limited experiments on one dataset per task. They are not comprehensive benchmarks, do not justify production integration, and must not be presented as evidence that deep models outperform the established DataMate baselines.
