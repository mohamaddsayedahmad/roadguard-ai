"""Metrics for count forecasts: error, Poisson deviance, and occurrence (count >= 1)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss


def mean_poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    y = np.asarray(y, float)
    mu = np.clip(np.asarray(mu, float), 1e-9, None)
    term = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return float(np.mean(2 * (term - (y - mu))))


def count_metrics(y: np.ndarray, mu: np.ndarray, p_any: np.ndarray) -> dict[str, float]:
    """``mu``: expected count. ``p_any``: predicted P(count >= 1)."""
    y = np.asarray(y, float)
    mu = np.asarray(mu, float)
    occurred = (y >= 1).astype(int)
    return {
        "mae": float(np.mean(np.abs(y - mu))),
        "rmse": float(np.sqrt(np.mean((y - mu) ** 2))),
        "poisson_deviance": mean_poisson_deviance(y, mu),
        "pr_auc": float(average_precision_score(occurred, p_any)),
        "brier": float(brier_score_loss(occurred, np.clip(p_any, 0, 1))),
        "occurrence_rate": float(occurred.mean()),
        "mean_count": float(y.mean()),
        "mean_pred": float(mu.mean()),
    }
