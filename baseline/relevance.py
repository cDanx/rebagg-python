"""
relevance.py — Relevance function φ: Tukey's boxplot + CubicHermiteSpline.

Faithfully reproduces the automatic method from the uba (R) package by Ribeiro (2011),
used in Branco et al. (2018) and Ribeiro & Moniz (2020).

Key points of the implementation faithful to the paper:

  1. CURVE FROZEN ON TRAIN: the function φ is fitted EXCLUSIVELY over the
     target distribution in the training data, and then only applied to
     test and predictions. Recalculating φ separately for y_test or y_pred is an
     error: predictions of an ensemble have lower variance, generating a narrow
     boxplot that classifies normal values as extremes and misaligns F¹_φ.

  2. STANDARD TUKEY BOXPLOT (coef=1.5): faithful to phi.extremes() from the uba package,
     which uses boxplot.stats(y, coef=1.5) from base R — without Medcouple adjustment.
     The extreme control points (adjL, adjH) only receive φ=1 if there are
     outliers in that tail; otherwise, min/max receive φ=0.

  3. ADJACENT VALUES: the extreme control points are the ACTUAL values
     closest to the theoretical limit (fence) without exceeding it, not the fence itself.
     Faithful to the R definition: adjL = max{y | y <= Q1 - coef*IQR},
                                   adjH = min{y | y >= Q3 + coef*IQR}.

  4. ZERO DERIVATIVES: uses CubicHermiteSpline with dydx=0 at the control points,
     forming flat ceilings/floors (local maxima and minima), as required by the
     original method. The PchipInterpolator does not allow fixing this.

Uso
---
    from relevance import fit_phi_relevance
    phi_func = fit_phi_relevance(y_train, xtrm_type="both")  # fit on train
    phi_train = phi_func(y_train)
    phi_test  = phi_func(y_test)   # same curve
    phi_pred  = phi_func(y_pred)   # same curve
"""

import numpy as np
from scipy.interpolate import CubicHermiteSpline


def fit_phi_relevance(y_train, xtrm_type: str = "both", coef: float = 1.5):
    """
    Fits the relevance function φ over the training data and returns a 
    "frozen" function that can be applied to any set.

    Faithful to phi.extremes() from the uba package (R): uses standard Tukey boxplot
    (boxplot.stats with coef=1.5), without Medcouple adjustment.

    Parameters
    ----------
    y_train : array-like
        Target values in the TRAIN set (defines the curve).
    xtrm_type : {"both", "high", "low"}, default="both"
        Which extremes are relevant.
    coef : float, default=1.5
        IQR multiplier (Tukey's default, faithful to uba).

    Returns
    -------
    callable
        phi_func(y) function -> ndarray of relevances in [0, 1].
    """
    y = np.asarray(y_train, dtype=float)

    q1, q3 = np.percentile(y, [25, 75])
    iqr    = q3 - q1
    med    = np.median(y)

    # theoretical limits (fences) of the standard Tukey boxplot
    # faithful to boxplot.stats(y, coef=1.5) from base R
    fenceL = q1 - coef * iqr
    fenceH = q3 + coef * iqr

    # adjacent values: most extreme real point within each fence
    # adjL = max{y | y <= Q1 - coef*IQR}  (lower whisker in R)
    # adjH = min{y | y >= Q3 + coef*IQR}  (upper whisker in R)
    valid_low  = y[y >= fenceL]
    valid_high = y[y <= fenceH]
    adjL = np.min(valid_low)  if len(valid_low)  > 0 else fenceL
    adjH = np.max(valid_high) if len(valid_high) > 0 else fenceH

    # do outliers exist in each tail?
    # faithful to phi.extremes: adjH only receives phi=1 if any(out > stats[5])
    has_low  = np.any(y < adjL)
    has_high = np.any(y > adjH)

    # control points — faithful to phi.extremes() from uba (R/phi.R:117-162):
    #   if there is an outlier in the tail → (adj, 1, 0)
    #   if there is no outlier             → (min/max, 0, 0)
    ctrl_x, ctrl_y = [], []

    if xtrm_type in ("both", "low"):
        if has_low:
            ctrl_x.append(adjL); ctrl_y.append(1.0)
        else:
            ctrl_x.append(float(np.min(y))); ctrl_y.append(0.0)

    ctrl_x.append(float(med)); ctrl_y.append(0.0)

    if xtrm_type in ("both", "high"):
        if has_high:
            ctrl_x.append(adjH); ctrl_y.append(1.0)
        else:
            ctrl_x.append(float(np.max(y))); ctrl_y.append(0.0)

    # sorts and removes duplicated x
    order = np.argsort(ctrl_x)
    cx = np.array(ctrl_x)[order]
    cy = np.array(ctrl_y, dtype=float)[order]
    unique_mask = np.concatenate(([True], np.diff(cx) > 0))
    cx, cy = cx[unique_mask], cy[unique_mask]

    if len(cx) < 2:
        # degenerate distribution — null relevance
        def empty_phi(y_eval):
            return np.zeros_like(np.asarray(y_eval, dtype=float))
        empty_phi.control_pts = []
        return empty_phi

    # cubic Hermite spline with ZERO derivatives at control points
    # (forms flat ceilings/floors, as required by the original method)
    spline = CubicHermiteSpline(cx, cy, dydx=np.zeros_like(cy), extrapolate=True)

    def phi_func(y_eval):
        return np.clip(spline(np.asarray(y_eval, dtype=float)), 0.0, 1.0)

    # attaches control points to the frozen function
    # (necessary for f1_phi_uba.py to reconstruct the bumps)
    phi_func.control_pts = list(zip(cx.tolist(), cy.tolist()))

    return phi_func