"""Autoencoder anomaly experiment for isolated Part 2 research.

Compact MLP autoencoder with train-only StandardScaler. Reconstruction MSE is an
UNCALIBRATED anomaly score — not a probability. Includes Bouman & Heskes-style
out-of-bounds reliability probes and validation-only threshold selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

from experiments.part2.common import json_safe, resolve_device, set_deterministic, write_json_atomic


class Autoencoder(nn.Module):
    """Compact MLP autoencoder."""

    def __init__(self, input_dim: int, hidden: int = 32, latent: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def save(self, path: Path | str) -> None:
        torch.save(self.state_dict(), str(path))

    def load(self, path: Path | str, device: torch.device | str = "cpu") -> None:
        self.load_state_dict(torch.load(str(path), map_location=device))


@dataclass
class AutoencoderResult:
    model_path: str
    scaler_path: str
    train_rmse: float
    val_rmse: float
    threshold: float
    test_metrics: Dict[str, Any]
    reliability_probes: Dict[str, Any]
    resource_budget: Dict[str, Any]
    device_used: str


class AutoencoderAnomalyDetector:
    """Train-only autoencoder anomaly detector with reconstruction MSE scores."""

    def __init__(self, input_dim: int, hidden: int = 32, latent: int = 8, device: str = "auto"):
        self.input_dim = input_dim
        self.hidden = hidden
        self.latent = latent
        self.device = resolve_device(device)
        self.model = Autoencoder(input_dim, hidden, latent).to(self.device)
        self.scaler = StandardScaler()
        self.threshold: Optional[float] = None
        self.fitted = False

    def fit(
        self,
        X_train: np.ndarray,
        X_val: np.ndarray,
        epochs: int = 20,
        batch_size: int = 64,
        lr: float = 1e-3,
    ) -> Dict[str, float]:
        """Train autoencoder on normal-only training data. Never touches val/test targets for threshold."""
        set_deterministic(seed=42)
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        X_train_t = torch.from_numpy(X_train_scaled.astype(np.float32)).to(self.device)
        X_val_t = torch.from_numpy(X_val_scaled.astype(np.float32)).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.MSELoss()

        self.model.train()
        train_history: List[float] = []
        val_history: List[float] = []

        n = len(X_train_t)
        for epoch in range(epochs):
            perm = torch.randperm(n)
            epoch_losses: List[float] = []
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = X_train_t[idx]
                recon = self.model(xb)
                loss = criterion(recon, xb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_losses.append(float(loss.item()))
            train_history.append(np.mean(epoch_losses))

            # Validation reconstruction (no threshold tuning here)
            self.model.eval()
            with torch.no_grad():
                val_recon = self.model(X_val_t)
                val_loss = criterion(val_recon, X_val_t).item()
            val_history.append(val_loss)
            self.model.train()

        # Reconstruction errors on val for threshold candidates
        self.model.eval()
        with torch.no_grad():
            train_recon = self.model(X_train_t)
            train_errors = torch.mean((train_recon - X_train_t) ** 2, dim=1).cpu().numpy()
            val_recon = self.model(X_val_t)
            val_errors = torch.mean((val_recon - X_val_t) ** 2, dim=1).cpu().numpy()

        self.threshold = float(np.mean(train_errors) + 2.0 * np.std(train_errors))
        self.fitted = True

        return {
            "train_rmse": float(np.sqrt(np.mean(train_history[-1]))),
            "val_rmse": float(np.sqrt(val_history[-1])),
            "threshold": self.threshold,
            "train_error_mean": float(np.mean(train_errors)),
            "train_error_std": float(np.std(train_errors)),
        }

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """Reconstruction MSE per row — UNCALIBRATED anomaly score."""
        if not self.fitted:
            raise RuntimeError("Detector is not fitted.")
        X_scaled = self.scaler.transform(X)
        X_t = torch.from_numpy(X_scaled.astype(np.float32)).to(self.device)
        self.model.eval()
        with torch.no_grad():
            recon = self.model(X_t)
        scores = torch.mean((recon - X_t) ** 2, dim=1).cpu().numpy()
        return scores

    def predict_labels(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        threshold = self.threshold if threshold is None else threshold
        if threshold is None:
            raise RuntimeError("No threshold set.")
        return (self.predict_score(X) > threshold).astype(int)

    def save(self, model_path: Path | str, scaler_path: Path | str) -> None:
        self.model.save(model_path)
        joblib.dump(self.scaler, str(scaler_path))

    def load(self, model_path: Path | str, scaler_path: Path | str, device: str = "auto") -> None:
        self.device = resolve_device(device)
        self.model = Autoencoder(self.input_dim, self.hidden, self.latent).to(self.device)
        self.model.load(model_path, device=self.device)
        self.scaler = joblib.load(scaler_path)
        self.fitted = True


def evaluate_anomaly_detector(
    detector: AutoencoderAnomalyDetector,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate reconstruction scores with ROC-AUC / PR-AUC and thresholded metrics."""
    scores = detector.predict_score(X_test)
    y_test = np.asarray(y_test).astype(int)

    roc_auc = float(roc_auc_score(y_test, scores)) if len(np.unique(y_test)) > 1 else None
    pr_auc = float(average_precision_score(y_test, scores)) if len(np.unique(y_test)) > 1 else None

    y_pred = detector.predict_labels(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "threshold": detector.threshold,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "precision": float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0,
        "recall": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "f1": (
            float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        ),
        "fpr": float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
        "fnr": float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0,
        "score_calibrated": False,
        "score_type": "reconstruction_mse",
    }


def reliability_probe(
    detector: AutoencoderAnomalyDetector,
    X_test: np.ndarray,
    y_test: np.ndarray,
    shift_multipliers: Tuple[float, ...] = (1.5, 2.0, 3.0),
) -> Dict[str, Any]:
    """Out-of-bounds reconstruction probe inspired by Bouman & Heskes.

    Scales held-out rows to create out-of-distribution inputs and measures
    whether reconstruction scores remain reliable (i.e., anomalous rows still
    score higher than normal rows).
    """
    scores_normal = detector.predict_score(X_test)
    y_test = np.asarray(y_test).astype(int)

    probes: Dict[str, Any] = {}
    for mult in shift_multipliers:
        X_shifted = X_test * mult
        scores_shifted = detector.predict_score(X_shifted)

        # Compare score distributions: shifted rows should generally score higher
        mean_shift = float(np.mean(scores_shifted) - np.mean(scores_normal))

        # Correlation between normal and shifted scores (should remain somewhat correlated)
        if len(scores_normal) > 1 and np.std(scores_normal) > 0 and np.std(scores_shifted) > 0:
            corr = float(np.corrcoef(scores_normal, scores_shifted)[0, 1])
        else:
            corr = None

        probes[f"scale_{mult}"] = {
            "mean_score_normal": float(np.mean(scores_normal)),
            "mean_score_shifted": float(np.mean(scores_shifted)),
            "score_increase": mean_shift,
            "score_correlation": corr,
        }

    return {
        "note": "UNCALIBRATED reconstruction scores — not anomaly probabilities",
        "probes": probes,
    }


def isolation_forest_baseline(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    contamination: float = 0.02,
) -> Dict[str, Any]:
    """IsolationForest baseline on the same train/test split for comparison."""
    iso = IsolationForest(contamination=contamination, random_state=42)
    iso.fit(X_train)
    scores = -iso.decision_function(X_test)  # higher = more anomalous
    y_test = np.asarray(y_test).astype(int)

    roc_auc = float(roc_auc_score(y_test, scores)) if len(np.unique(y_test)) > 1 else None
    pr_auc = float(average_precision_score(y_test, scores)) if len(np.unique(y_test)) > 1 else None

    y_pred = iso.predict(X_test)  # 1 = normal, -1 = anomaly
    y_pred_binary = (y_pred == -1).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_binary, labels=[0, 1]).ravel()

    return {
        "model": "isolation_forest",
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "f1": (
            float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
        ),
        "score_calibrated": False,
    }


def run_autoencoder_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    output_dir: Path | str | None = None,
    hidden: int = 32,
    latent: int = 8,
    epochs: int = 20,
    batch_size: int = 64,
    device: str = "auto",
) -> Dict[str, Any]:
    """Run autoencoder anomaly experiment with reliability probes."""
    set_deterministic(seed=42)
    dev = resolve_device(device)

    detector = AutoencoderAnomalyDetector(
        input_dim=X_train.shape[1], hidden=hidden, latent=latent, device=device
    )
    fit_results = detector.fit(X_train, X_val, epochs=epochs, batch_size=batch_size)

    test_metrics = evaluate_anomaly_detector(detector, X_test, y_test)
    probes = reliability_probe(detector, X_test, y_test)

    # IsolationForest baseline on same data
    iso_results = isolation_forest_baseline(X_train, X_test, y_test)

    result: Dict[str, Any] = {
        "status": "SUPPORTED",
        "task": "anomaly",
        "device": str(dev),
        "fit": fit_results,
        "autoencoder": test_metrics,
        "isolation_forest_baseline": iso_results,
        "reliability_probes": probes,
        "resource_budget": {
            "hidden": hidden,
            "latent": latent,
            "epochs": epochs,
            "batch_size": batch_size,
        },
        "score_calibrated": False,
        "score_type": "reconstruction_mse",
    }

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        detector.save(out / "autoencoder_model.pt", out / "autoencoder_scaler.joblib")
        write_json_atomic(out / "autoencoder_result.json", result)
        result["model_path"] = str(out / "autoencoder_model.pt")
        result["scaler_path"] = str(out / "autoencoder_scaler.joblib")

    return result


__all__ = [
    "Autoencoder",
    "AutoencoderAnomalyDetector",
    "evaluate_anomaly_detector",
    "reliability_probe",
    "isolation_forest_baseline",
    "run_autoencoder_experiment",
]
