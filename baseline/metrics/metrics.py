"""
metrics.py — Metrics for regression with imbalanced data.

Faithful implementations to the uba (R) package by Ribeiro (2011), used in
Branco et al. (2018) and Ribeiro & Moniz (2020).

Available metrics:
    sera        : Squared Error-Relevance Area (Ribeiro; Moniz, 2020)
    f1_phi      : F¹_φ based on continuous utility (Torgo; Ribeiro, 2009)
    mae         : Standard Mean Absolute Error (sklearn)
    mse         : Standard Mean Squared Error (sklearn)

Note about f1_phi:
    The original implementation in uba uses CONTINUOUS utility (linear decay),
    not binary. The error tolerance (bloss) is calculated geometrically from
    the control points of the φ curve — not via Cherkassky & Ma nor
    0.1*range. This implementation reproduces that behavior.
"""

import numpy as np
from sklearn.metrics import mean_absolute_error as mae
from sklearn.metrics import mean_squared_error as mse

from .f1_phi_uba import f1_phi as exact_f1_phi


# ---------------------------------------------------------------------------
# SERA — Squared Error-Relevance Area
# Adapted from: Ribeiro, R.P., Moniz, N. (2020). Machine Learning, 109, 1803–1835.
# Faithful implementation to the IRon (R) package — trapezoidal integration.
# ---------------------------------------------------------------------------

def sera(y_true: np.ndarray,
         y_pred: np.ndarray,
         phi: np.ndarray,
         step: float = 0.001) -> float:
    """
    Squared Error-Relevance Area (SERA).

    Approximates the area under the SER x relevance threshold curve using
    trapezoidal integration, according to the original R implementation of the
    IRon package (Ribeiro; Moniz, 2020).

    The lower the value, the better the model performs on rare cases.

    Parameters
    ----------
    y_true : array-like
        True values of the test set.
    y_pred : array-like
        Predicted values by the model.
    phi : array-like
        Relevance of each value in y_true (values in [0, 1]).
    step : float, default=0.001
        Step between relevance thresholds (same as IRon's default).

    Returns
    -------
    float
        SERA value (area under the SER x threshold curve).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    phi    = np.asarray(phi, dtype=float)

    thresholds = np.arange(0.0, 1.0 + step, step)

    errors = np.array([
        np.sum((y_true[phi >= t] - y_pred[phi >= t]) ** 2)
        if np.any(phi >= t) else 0.0
        for t in thresholds
    ])

    area = step * np.sum((errors[:-1] + errors[1:]) / 2.0)

    return float(area)


def f1_phi(y_true: np.ndarray,
           y_pred: np.ndarray,
           phi_true: np.ndarray,
           phi_pred: np.ndarray,
           y_full: np.ndarray,
           phi_func,
           relevance_threshold: float = 0.8,
           xtrm_type: str = "both",
           beta: float = 1.0) -> float:
    """
    F¹_φ — F1 for regression with continuous utility, faithful to uba/R.
    """
    y_true   = np.asarray(y_true, dtype=float)
    y_pred   = np.asarray(y_pred, dtype=float)
    phi_true = np.asarray(phi_true, dtype=float)
    phi_pred = np.asarray(phi_pred, dtype=float)
    y_full   = np.asarray(y_full, dtype=float)

    if not np.any(phi_true >= relevance_threshold):
        return np.nan

    # Gets the adjusted boxplot points saved in the phi_func function
    # Adds 0.0 which is the derivative (initial slope) required by pchip/Hermite
    cpts = [(x, p, 0.0) for x, p in phi_func.control_pts]

    score = exact_f1_phi(
        y_true=y_true,
        y_pred=y_pred,
        phi_true=phi_true,
        phi_pred=phi_pred,
        control_pts=cpts,   
        y_full=y_full,
        event_thr=relevance_threshold,
        beta=beta,
        use_util=True
    )
    return float(score)

# ---------------------------------------------------------------------------
# Convenience: re-exports mae and mse from sklearn
# ---------------------------------------------------------------------------

__all__ = ["sera", "f1_phi", "mae", "mse"]