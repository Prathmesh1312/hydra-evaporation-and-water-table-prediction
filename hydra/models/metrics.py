"""
Publication-Grade Hydrological Evaluation Metrics & Distribution-Free Conformal Prediction.

Implements:
- R^2 (Coefficient of Determination)
- RMSE, MAE
- NSE (Nash-Sutcliffe Efficiency)
- KGE (Kling-Gupta Efficiency: Gupta et al., 2009)
- Willmott's Index of Agreement (d)
- PBIAS (Percent Bias %)
- Split Conformal Prediction (80% & 95% intervals + empirical coverage)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def nash_sutcliffe_efficiency(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    den = np.sum((y_true - np.mean(y_true)) ** 2)
    if den < 1e-12:
        return 0.0
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / den)


def kling_gupta_efficiency(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Kling-Gupta Efficiency (KGE):
      KGE = 1 - sqrt((r - 1)^2 + (alpha - 1)^2 + (beta - 1)^2)
    where r = Pearson correlation, alpha = std(pred)/std(true), beta = mean(pred)/mean(true).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    std_t = np.std(y_true)
    std_p = np.std(y_pred)
    mean_t = np.mean(y_true)
    mean_p = np.mean(y_pred)
    if std_t < 1e-12 or std_p < 1e-12 or abs(mean_t) < 1e-12:
        return 0.0
    r = float(np.corrcoef(y_true, y_pred)[0, 1])
    alpha = std_p / std_t
    beta = mean_p / mean_t
    return float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))


def willmott_index(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Willmott's Index of Agreement d in [0, 1]."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mean_t = np.mean(y_true)
    num = np.sum((y_true - y_pred) ** 2)
    den = np.sum((np.abs(y_pred - mean_t) + np.abs(y_true - mean_t)) ** 2)
    if den < 1e-12:
        return 0.0
    return float(1.0 - num / den)


def percent_bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """PBIAS (%): positive = underestimation, negative = overestimation."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    den = np.sum(y_true)
    if abs(den) < 1e-12:
        return 0.0
    return float(100.0 * np.sum(y_true - y_pred) / den)


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "NSE": round(nash_sutcliffe_efficiency(y_true, y_pred), 4),
        "KGE": round(kling_gupta_efficiency(y_true, y_pred), 4),
        "Willmott_d": round(willmott_index(y_true, y_pred), 4),
        "PBIAS_pct": round(percent_bias(y_true, y_pred), 3),
    }


def split_conformal_intervals(
    y_cal_true: np.ndarray,
    y_cal_pred: np.ndarray,
    y_test_pred: np.ndarray,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Distribution-Free Split Conformal Prediction (Romano et al., 2019).
    Returns (lower_bound, upper_bound, half_width_q) at (1 - alpha) nominal coverage.
    """
    cal_residuals = np.abs(np.asarray(y_cal_true, dtype=float) - np.asarray(y_cal_pred, dtype=float))
    n_cal = len(cal_residuals)
    q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q = float(np.quantile(cal_residuals, q_level))
    lower = np.asarray(y_test_pred, dtype=float) - q
    upper = np.asarray(y_test_pred, dtype=float) + q
    return lower, upper, q


def empirical_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    inside = (y_true >= lower) & (y_true <= upper)
    return round(float(100.0 * np.mean(inside)), 2)
