"""Compact ResNet-like MLP and FT-Transformer tabular candidates for Part 2 experiments.

Both are small enough for 6GB VRAM / 16GB RAM smoke experiments. Validation-only
model selection — test set is never used for tuning or threshold decisions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer, StandardScaler

from experiments.part2.common import json_safe, resolve_device, set_deterministic, write_json_atomic


class ResNetBlock(nn.Module):
    """Residual block for tabular data (LayerNorm instead of BatchNorm for small batches)."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.Dropout(dropout),
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + self.net(x))


class ResNetTabular(nn.Module):
    """ResNet-like MLP for tabular data."""

    def __init__(self, input_dim: int, hidden: int = 64, n_blocks: int = 3, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden)
        self.blocks = nn.ModuleList([ResNetBlock(hidden, dropout) for _ in range(n_blocks)])
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)
        return self.head(h).squeeze(-1)


class FeatureTokenizer(nn.Module):
    """Tokenizes numerical features for FT-Transformer."""

    def __init__(self, input_dim: int, token_dim: int = 32):
        super().__init__()
        self.token_dim = token_dim
        self.token_weights = nn.Parameter(torch.randn(input_dim, token_dim) * 0.1)
        self.token_biases = nn.Parameter(torch.zeros(input_dim, token_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, input_dim) -> (batch, input_dim, token_dim)
        tokens = x.unsqueeze(-1) * self.token_weights + self.token_biases
        return tokens


class FTTransformerTabular(nn.Module):
    """Compact FT-Transformer for tabular data (numerical features only)."""

    def __init__(self, input_dim: int, token_dim: int = 32, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.tokenizer = FeatureTokenizer(input_dim, token_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, token_dim) * 0.1)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=token_dim, nhead=n_heads, dim_feedforward=token_dim * 2,
            dropout=dropout, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Linear(token_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tokenizer(x)  # (batch, input_dim, token_dim)
        batch_size = tokens.shape[0]
        cls = self.cls_token.expand(batch_size, -1, -1)  # (batch, 1, token_dim)
        tokens = torch.cat([cls, tokens], dim=1)  # (batch, input_dim+1, token_dim)
        encoded = self.transformer(tokens)
        cls_out = encoded[:, 0, :]  # (batch, token_dim)
        return self.head(cls_out).squeeze(-1)


class TabularDeepClassifier(BaseEstimator, ClassifierMixin):
    """Wrapper that fits ResNet or FT-Transformer with validation-only early stopping."""

    def __init__(
        self,
        model_type: str = "resnet",
        hidden: int = 64,
        n_blocks: int = 3,
        token_dim: int = 32,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        epochs: int = 30,
        batch_size: int = 64,
        lr: float = 1e-3,
        patience: int = 5,
        device: str = "auto",
        seed: int = 42,
    ):
        self.model_type = model_type
        self.hidden = hidden
        self.n_blocks = n_blocks
        self.token_dim = token_dim
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.device = device
        self.seed = seed
        self.model_: Optional[nn.Module] = None
        self.scaler_: Optional[Any] = None
        self.input_dim_: Optional[int] = None
        self.classes_: Optional[np.ndarray] = None
        self.best_val_loss_: Optional[float] = None

    def _build_model(self, input_dim: int) -> nn.Module:
        if self.model_type == "resnet":
            return ResNetTabular(input_dim, hidden=self.hidden, n_blocks=self.n_blocks, dropout=self.dropout)
        elif self.model_type == "ft_transformer":
            return FTTransformerTabular(input_dim, token_dim=self.token_dim, n_heads=self.n_heads, n_layers=self.n_layers, dropout=self.dropout)
        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabularDeepClassifier":
        set_deterministic(seed=self.seed)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("Only binary classification is supported.")
        self.input_dim_ = X.shape[1]

        # Train-only preprocessing
        self.scaler_ = QuantileTransformer(output_distribution="normal", random_state=self.seed)
        X_scaled = self.scaler_.fit_transform(X)

        # Train/validation split — validation used for early stopping ONLY
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_scaled, y, test_size=0.2, random_state=self.seed, stratify=y
        )

        device = resolve_device(self.device)
        model = self._build_model(self.input_dim_).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        criterion = nn.BCEWithLogitsLoss()

        X_tr_t = torch.from_numpy(X_tr.astype(np.float32)).to(device)
        y_tr_t = torch.from_numpy(y_tr.astype(np.float32)).to(device)
        X_val_t = torch.from_numpy(X_val.astype(np.float32)).to(device)
        y_val_t = torch.from_numpy(y_val.astype(np.float32)).to(device)

        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        model.train()
        n = len(X_tr_t)
        for epoch in range(self.epochs):
            perm = torch.randperm(n)
            epoch_losses: List[float] = []
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb = X_tr_t[idx]
                yb = y_tr_t[idx]
                logits = model(xb)
                loss = criterion(logits, yb)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_losses.append(float(loss.item()))

            # Validation — early stopping only
            model.eval()
            with torch.no_grad():
                val_logits = model(X_val_t)
                val_loss = criterion(val_logits, y_val_t).item()
            model.train()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        # Restore best state
        if best_state is not None:
            model.load_state_dict(best_state)
        self.best_val_loss_ = best_val_loss
        self.model_ = model
        self.model_.eval()
        self.fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None or self.scaler_ is None:
            raise RuntimeError("Model is not fitted.")
        device = next(self.model_.parameters()).device
        X_scaled = self.scaler_.transform(X)
        X_t = torch.from_numpy(X_scaled.astype(np.float32)).to(device)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(X_t)
        probs = torch.sigmoid(logits).cpu().numpy()
        return np.stack([1 - probs, probs], axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)

    def save(self, path: Path | str, scaler_path: Path | str | None = None) -> None:
        if self.model_ is None:
            raise RuntimeError("Model is not fitted.")
        torch.save({
            "model_state": self.model_.state_dict(),
            "config": {
                "model_type": self.model_type,
                "hidden": self.hidden,
                "n_blocks": self.n_blocks,
                "token_dim": self.token_dim,
                "n_heads": self.n_heads,
                "n_layers": self.n_layers,
                "dropout": self.dropout,
            },
            "input_dim": self.input_dim_,
        }, str(path))
        if scaler_path is not None and self.scaler_ is not None:
            joblib.dump(self.scaler_, str(scaler_path))

    def load(self, path: Path | str, scaler_path: Path | str | None = None, device: str = "auto") -> None:
        device = resolve_device(device)
        checkpoint = torch.load(str(path), map_location=device)
        self.model_type = checkpoint["config"]["model_type"]
        self.hidden = checkpoint["config"]["hidden"]
        self.n_blocks = checkpoint["config"]["n_blocks"]
        self.token_dim = checkpoint["config"]["token_dim"]
        self.n_heads = checkpoint["config"]["n_heads"]
        self.n_layers = checkpoint["config"]["n_layers"]
        self.dropout = checkpoint["config"]["dropout"]
        self.input_dim_ = checkpoint["input_dim"]
        self.model_ = self._build_model(self.input_dim_).to(device)
        self.model_.load_state_dict(checkpoint["model_state"])
        self.model_.eval()
        if scaler_path is not None:
            self.scaler_ = joblib.load(scaler_path)
        self.fitted = True


def evaluate_tabular_model(
    model: TabularDeepClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """Evaluate tabular model with ROC-AUC, accuracy, log_loss."""
    y_test = np.asarray(y_test).astype(int)
    probs = model.predict_proba(X_test)[:, 1]
    preds = model.predict(X_test)

    return {
        "roc_auc": float(roc_auc_score(y_test, probs)) if len(np.unique(y_test)) > 1 else None,
        "log_loss": float(log_loss(y_test, probs)),
        "accuracy": float(accuracy_score(y_test, preds)),
        "n_test": int(len(y_test)),
        "best_val_loss": model.best_val_loss_,
    }


def run_tabular_deep_experiment(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_type: str = "resnet",
    output_dir: Path | str | None = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Run tabular deep experiment with validation-only model selection."""
    set_deterministic(seed=42)
    device = resolve_device(kwargs.get("device", "auto"))

    model = TabularDeepClassifier(model_type=model_type, device=device, **{
        k: v for k, v in kwargs.items()
        if k in ("hidden", "n_blocks", "token_dim", "n_heads", "n_layers", "dropout", "epochs", "batch_size", "lr", "patience", "seed")
    })
    model.fit(X_train, y_train)

    test_metrics = evaluate_tabular_model(model, X_test, y_test)

    # Validation metrics for comparison (not used for final selection beyond early stopping)
    val_probs = model.predict_proba(X_val)[:, 1]
    val_metrics = {
        "roc_auc": float(roc_auc_score(y_val, val_probs)) if len(np.unique(y_val)) > 1 else None,
        "log_loss": float(log_loss(y_val, val_probs)),
        "accuracy": float(accuracy_score(y_val, (val_probs > 0.5).astype(int))),
    }

    result: Dict[str, Any] = {
        "status": "SUPPORTED",
        "task": "tabular_deep",
        "model_type": model_type,
        "device": str(device),
        "test": test_metrics,
        "validation": val_metrics,
        "best_val_loss": model.best_val_loss_,
        "resource_budget": {
            "hidden": model.hidden,
            "epochs": model.epochs,
            "batch_size": model.batch_size,
        },
    }

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        model.save(out / f"{model_type}_model.pt", out / f"{model_type}_scaler.joblib")
        write_json_atomic(out / f"{model_type}_result.json", result)
        result["model_path"] = str(out / f"{model_type}_model.pt")
        result["scaler_path"] = str(out / f"{model_type}_scaler.joblib")

    return result


__all__ = [
    "ResNetTabular",
    "FTTransformerTabular",
    "TabularDeepClassifier",
    "evaluate_tabular_model",
    "run_tabular_deep_experiment",
]
