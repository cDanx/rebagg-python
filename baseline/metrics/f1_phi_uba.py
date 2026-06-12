"""
f1_phi_uba.py
=============

Faithful translation, in pure Python, of the F^1_phi calculation (F-measure for
regression) implemented in the R package `uba` (Rita P. Ribeiro, 2011),
used in the REBAGG experimental pipeline (Branco et al., 2018).

Reproduces exactly `util(ypred, y, ..., util.parms = util.control(umetric="Fm", beta=1))`
with `use_util = TRUE`, `p = 0.5` and configurable `event_thr`.

Source file -> Python function mapping:
  R/loss.R        loss.setup()        -> tloss_cherkassky_ma()      (only for standard regression)
  R/util.R        util.setup()        -> UtilParms (defaults)
  src/phi.c       phiSpl_init()       -> (spline control points)
  src/pchip.c     pchip_set(),
                  pchip_slope_monoFC() -> hermite_slopes()          (derives H->b)
  src/bump.c      bumps_set()         -> bumps_set()                (geometric bloss)
  src/util.c      benefcost_lin()     -> benefcost_lin()
  src/util.c      util_value()        -> util_value()
  src/util.c      util_core()         -> util_core()
  src/phi.c       jphi_value()        -> jphi_value()
  src/utilMetrics.c precision()       -> precision()
  src/utilMetrics.c recall()          -> recall()
  src/utilMetrics.c fm()              -> fm()  (== f1_phi)
  src/utilMetrics.c harmonic_mean()   -> harmonic_mean()

No external dependencies (only the stdlib).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

# src/util.h:59  ->  #define DELTA 0.00001
DELTA = 0.00001

# "Infinite" value to reproduce the -INFINITY / INFINITY from C (bump.c)
INF = math.inf


# ======================================================================
# R/util.R :: util.setup()  -> metric default parameters
#   util.setup(umetric=NULL, utype=NULL, use.util=TRUE, p=.5, Bmax=1,
#              event.thr=1, score.thr=0.5, ..., beta=1, ...)
# For Fm: umetric_type == "rank" (rankMetrics includes "Fm").
# ======================================================================
@dataclass
class UtilParms:
    use_util: bool = True       # util.R: use.util = TRUE
    p: float = 0.5              # util.R: p = .5            (used in jphi)
    event_thr: float = 0.8      # task: event_thr = 0.8     (default uba: 1)
    beta: float = 1.0           # util.R: beta = 1          (F1)
    # Fm is a "rank" metric; in util_value there is NO normalization (only "norm" normalizes).
    umetric_type: str = "rank"


# ======================================================================
# R/loss.R :: loss.setup()  -> estimativa de tloss (Cherkassky & Ma, 2002)
# IMPORTANT: for the "extremes" phi curve (REBAGG) the bloss is calculated
# GEOMETRICALLY in bumps_set(); the tloss is only used as bloss in the case of
# standard regression (when there are no bumps, bump.c:143 -> B->bloss[0]=loss_args[2]).
# Kept here for package fidelity.
# ======================================================================
def tloss_cherkassky_ma(y_full: Sequence[float], tau: float = 3.0) -> float:
    n = len(y_full)
    mean_y = sum(y_full) / n
    tL = [abs(mean_y - v) for v in y_full]
    # sample standard deviation (R uses denominator n-1)
    mean_tL = sum(tL) / n
    var = sum((v - mean_tL) ** 2 for v in tL) / (n - 1)
    sd_tL = math.sqrt(var)
    return tau * sd_tL * math.sqrt(math.log(n) / n)


# ======================================================================
# Hermite spline structure (src/pchip.h :: hermiteSpl)
#   H(s) = a + b s + c s^2 + d s^3,   s = x - x_k
#   For bumps_set() only H->x, H->a (phi values) and H->b (derivatives) matter.
# ======================================================================
@dataclass
class HermiteSpl:
    npts: int
    x: List[float]   # control point positions (y values)
    a: List[float]   # phi value at each control point
    b: List[float]   # derivative (slope) at each control point


# ----------------------------------------------------------------------
# src/pchip.c :: pchip_slope_monoFC()
# Fritsch & Carlson (1980) algorithm to make the cubic monotonic.
# m is modified in-place; delta are the divided differences.
# ----------------------------------------------------------------------
def hermite_slopes(x: Sequence[float], y: Sequence[float],
                   m: Sequence[float]) -> List[float]:
    n = len(x)
    m = list(m)
    delta = [0.0] * n
    for i in range(n - 1):
        h = x[i + 1] - x[i]
        delta[i] = (y[i + 1] - y[i]) / h

    for k in range(n - 1):
        Sk = delta[k]
        k1 = k + 1
        if abs(Sk) == 0:
            m[k] = m[k1] = 0.0
        else:
            alpha = m[k] / Sk
            beta = m[k1] / Sk
            if abs(m[k]) != 0 and alpha < 0:
                m[k] = -m[k]
                alpha = m[k] / Sk
            if abs(m[k1]) != 0 and beta < 0:
                m[k1] = -m[k1]
                beta = m[k1] / Sk
            a2b3 = 2 * alpha + beta - 3
            ab23 = alpha + 2 * beta - 3
            if a2b3 > 0 and ab23 > 0 and alpha * (a2b3 + ab23) < a2b3 * a2b3:
                tauS = 3 * Sk / math.sqrt(alpha * alpha + beta * beta)
                m[k] = tauS * alpha
                m[k1] = tauS * beta
    return m


def build_spline(control_pts: Sequence[Tuple[float, float, float]]) -> HermiteSpl:
    """src/pchip.c :: pchip_set() (only what's necessary for bumps_set).
    control_pts: list of (x, phi, initial_m)."""
    xs = [p[0] for p in control_pts]
    ys = [p[1] for p in control_pts]
    ms = [p[2] for p in control_pts]
    b = hermite_slopes(xs, ys, ms)
    return HermiteSpl(npts=len(xs), x=xs, a=ys, b=b)


def extremes_control_pts(adjL: float, median: float,
                         adjH: float) -> List[Tuple[float, float, float]]:
    """Standard control points of the "extremes"/type="both" method (R/phi.R::phi.extremes):
       (adjL, 1, 0), (median, 0, 0), (adjH, 1, 0)."""
    return [(adjL, 1.0, 0.0), (median, 0.0, 0.0), (adjH, 1.0, 0.0)]


# ======================================================================
# src/bump.c :: bumps_set()
# Calculates, from the critical points of the phi spline, the "bumps" (relevance
# regions) and the bloss of each one GEOMETRICALLY (not via Cherkassky&Ma).
# Returns n, bleft[], bmax[], bloss[] (with bleft[0] = -INF, etc., as in C).
# ======================================================================
@dataclass
class Bumps:
    n: int
    bleft: List[float]
    bmax: List[float]
    bloss: List[float]


def bumps_set(H: HermiteSpl, tloss: Optional[float] = None) -> Bumps:
    nB = H.npts
    # vectors with slack (in C has size nB); we use lists and direct indices
    bleft = [0.0] * (nB + 2)
    bmax = [0.0] * (nB + 2)
    bloss = [0.0] * (nB + 2)

    bleft[0] = -INF
    bmax[0] = -INF
    bloss[0] = INF

    # critical indices: points where the derivative is zero (local extremes of phi)
    critical_idx = [i for i in range(H.npts) if abs(H.b[i]) == 0]
    j = len(critical_idx)

    n = 0  # B->n
    in_bump = True
    sum_b = H.x[critical_idx[0]]
    nb = 1

    i = 0
    while i < j - 1:
        d1 = H.a[critical_idx[i + 1]] - H.a[critical_idx[i]]

        if d1 == 0:
            # critical point at the same level -> accumulates mean of the extreme
            sum_b += H.x[critical_idx[i + 1]]
            nb += 1
        else:
            if d1 < 0 and in_bump:
                # phi goes down -> closes the maximum (peak) of the current bump
                bmax[n] = sum_b / nb
                if math.isfinite(bmax[n]) and math.isfinite(bleft[n]):
                    bloss[n] = abs(bmax[n] - bleft[n])
                in_bump = False
            elif d1 > 0 and (not in_bump or n == 0):
                # phi goes up -> opens a new bump (valley = bleft)
                n += 1
                bleft[n] = sum_b / nb
                if math.isfinite(bmax[n - 1]) and math.isfinite(bleft[n]):
                    delta = abs(bmax[n - 1] - bleft[n])
                    if delta < bloss[n - 1]:
                        bloss[n - 1] = 2 * delta
                    else:
                        bloss[n - 1] = 2 * bloss[n - 1]
                in_bump = True
            sum_b = H.x[critical_idx[i + 1]]
            nb = 1
        i += 1

    if n > 0:
        if in_bump:
            bmax[n] = sum_b / nb
            if math.isfinite(bmax[n]) and math.isfinite(bleft[n]):
                bloss[n] = 2 * abs(bmax[n] - bleft[n])
        else:
            n += 1
            bleft[n] = sum_b / nb
            bmax[n] = INF
            if math.isfinite(bmax[n - 1]) and math.isfinite(bleft[n]):
                delta = abs(bmax[n - 1] - bleft[n])
                if delta < bloss[n - 1]:
                    bloss[n - 1] = 2 * delta
                else:
                    bloss[n - 1] = 2 * bloss[n - 1]

        # constant extrapolation outside the range of control points
        if not math.isfinite(bmax[0]):
            bloss[0] = bloss[1]
        if not math.isfinite(bmax[n]):
            bloss[n] = bloss[n - 1]
    else:
        # standard regression (no bumps): bloss = tloss (Cherkassky & Ma)
        # bump.c:143  ->  B->bloss[0] = loss_args[2];
        if tloss is None:
            raise ValueError("No bumps in the phi curve: provide tloss (Cherkassky & Ma).")
        bloss[0] = tloss

    n += 1  # B->n++  (in C, n starts counting the number of bumps)
    return Bumps(n=n, bleft=bleft, bmax=bmax, bloss=bloss)


# ----------------------------------------------------------------------
# R findInterval(xt, x): number of elements in xt <= x  (left.open=FALSE)
# Used in benefcost_lin to locate the bump of y.
# ----------------------------------------------------------------------
def _find_interval(xt: Sequence[float], n: int, x: float) -> int:
    return sum(1 for k in range(n) if xt[k] <= x)


# ======================================================================
# src/util.c :: benefcost_lin()
# Benefit/cost linearization: returns lb (benefit tolerance),
# lc (cost tolerance) and ycphi (= ypred_phi).
# ======================================================================
def benefcost_lin(y: float, ypred: float, ypred_phi: float,
                  B: Bumps) -> Tuple[float, float, float]:
    i = 1
    if B.n > 1:
        i = _find_interval(B.bleft, B.n, y)
    if i > 0:
        i -= 1

    # ----- Benefits loss tolerance (lb) -----
    lossA = INF
    if ypred <= y:
        if i > 0 and math.isfinite(B.bleft[i]):
            lossA = abs(y - B.bleft[i])
    else:
        if (i + 1) < B.n and math.isfinite(B.bleft[i + 1]):
            lossA = abs(y - B.bleft[i + 1])

    lb = lossA if lossA < B.bloss[i] else B.bloss[i]

    # ----- Cost loss tolerance (lc) -----
    lossA = INF
    if ypred <= y:
        if i > 0 and math.isfinite(B.bmax[i - 1]):
            lossA = abs(y - B.bmax[i - 1])
    else:
        if (i + 1) < B.n and math.isfinite(B.bmax[i + 1]):
            lossA = abs(y - B.bmax[i + 1])

    lc = lossA if lossA < B.bloss[i] else B.bloss[i]

    # yc is calculated in C but ycphi is assigned directly to ypred_phi
    ycphi = ypred_phi
    return lb, lc, ycphi


# ----------------------------------------------------------------------
# src/phi.c :: jphi_value()
#   jphi = p * y_phi + (1 - p) * ypred_phi
# ----------------------------------------------------------------------
def jphi_value(y_phi: float, ypred_phi: float, p: float) -> float:
    return p * y_phi + (1 - p) * ypred_phi


# ======================================================================
# src/util.c :: util_value()
# Utility value of a pair (y, ypred):
#   uv = y_phi * benef - jphi * cost
# (For "rank"/Fm there is no normalization; only "norm" does uv=(uv+1)/2.)
# ======================================================================
def util_value(y: float, ypred: float, y_phi: float, ypred_phi: float,
               B: Bumps, up: UtilParms) -> float:
    lb, lc, ycphi = benefcost_lin(y, ypred, ypred_phi, B)

    l = abs(y - ypred)

    if lb == 0 or l > lb:
        benef = 0.0
    else:
        benef = 1 - l / lb

    jphi = jphi_value(y_phi, ycphi, up.p)

    if lc == 0 or l > lc:
        cost = 1.0
    else:
        cost = l / lc

    uv = y_phi * benef - jphi * cost

    if up.umetric_type == "norm":
        uv = (uv + 1) / 2
    return uv


# ======================================================================
# src/util.c :: util_core()
# Vector of utilities u[i] for all pairs.
# ======================================================================
def util_core(y_true: Sequence[float], y_pred: Sequence[float],
              phi_true: Sequence[float], phi_pred: Sequence[float],
              B: Bumps, up: UtilParms) -> List[float]:
    return [
        util_value(y_true[i], y_pred[i], phi_true[i], phi_pred[i], B, up)
        for i in range(len(y_true))
    ]


# ----------------------------------------------------------------------
# Simple sum (C uses Kahan; here math.fsum guarantees equivalent precision)
# ----------------------------------------------------------------------
def _sum(values: Sequence[float]) -> float:
    return math.fsum(values)


# ======================================================================
# src/utilMetrics.c :: precision()
# Positive = RELEVANT PREDICTION (phi_pred[i] >= event_thr).
# With use_util: num = |1+u[i]|*wt ; den = |1+phi_pred[i]|*wt.
# ======================================================================
def precision(u: Sequence[float], phi_pred: Sequence[float],
              wt: Sequence[float], up: UtilParms) -> float:
    num, den = [], []
    for i in range(len(u)):
        if phi_pred[i] >= up.event_thr:
            u_temp = abs(1 + u[i]) if up.use_util else 1.0
            num.append(u_temp * wt[i])
            u_temp = abs(1 + phi_pred[i]) if up.use_util else 1.0
            den.append(u_temp * wt[i])

    if len(num) == 0:
        return DELTA
    s_den = _sum(den)
    assert s_den > 0.0
    return _sum(num) / s_den


# ======================================================================
# src/utilMetrics.c :: recall()
# Positive = RELEVANT TRUE VALUE (phi_true[i] >= event_thr).
# With use_util: den = |1+phi_true[i]|*wt ; num = |1+u[i]|*wt.
# ======================================================================
def recall(u: Sequence[float], phi_true: Sequence[float],
           wt: Sequence[float], up: UtilParms) -> float:
    num, den = [], []
    for i in range(len(u)):
        if phi_true[i] >= up.event_thr:
            u_temp = abs(1 + phi_true[i]) if up.use_util else 1.0
            den.append(u_temp * wt[i])
            u_temp = abs(1 + u[i]) if up.use_util else 1.0
            num.append(u_temp * wt[i])

    if len(num) == 0:
        return DELTA
    s_den = _sum(den)
    assert s_den > 0.0
    return _sum(num) / s_den


# ======================================================================
# src/utilMetrics.c :: harmonic_mean()
#   m = ((beta^2+1) * x * y) / (beta^2 * x + y)   (0 se x ou y == 0)
# ======================================================================
def harmonic_mean(x: float, y: float, beta: float) -> float:
    if abs(x) == 0 or abs(y) == 0:
        return 0.0
    return ((beta ** 2 + 1) * x * y) / (beta ** 2 * x + y)


# ======================================================================
# src/utilMetrics.c :: fm()  ==  F^1_phi
# ======================================================================
def fm(u: Sequence[float], phi_true: Sequence[float], phi_pred: Sequence[float],
       wt: Sequence[float], up: UtilParms) -> float:
    prec = precision(u, phi_pred, wt, up)
    rec = recall(u, phi_true, wt, up)
    return harmonic_mean(prec, rec, up.beta)


# ======================================================================
# High-level function: F^1_phi (umetric="Fm", beta=1, use_util=TRUE)
# ======================================================================
def f1_phi(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    phi_true: Sequence[float],
    phi_pred: Sequence[float],
    control_pts: Sequence[Tuple[float, float, float]],
    y_full: Optional[Sequence[float]] = None,
    event_thr: float = 0.8,
    p: float = 0.5,
    beta: float = 1.0,
    use_util: bool = True,
    return_parts: bool = False,
):
    """Calculates the F^1_phi from the uba package.

    Parameters
    ----------
    y_true, y_pred : true and predicted values.
    phi_true, phi_pred : phi relevance of each y_true / y_pred (in [0,1]).
    control_pts : control points of the phi curve as (x, phi, initial_m).
                  Use extremes_control_pts(adjL, median, adjH) for the standard case.
    y_full : full sample of y (only for tloss in standard regression).
    event_thr : relevance threshold to consider a case "positive" (0.8).
    """
    up = UtilParms(use_util=use_util, p=p, event_thr=event_thr, beta=beta,
                   umetric_type="rank")

    # 1) phi spline -> derivatives (Fritsch-Carlson)          [pchip.c]
    H = build_spline(control_pts)

    # 2) bumps + geometric bloss                              [bump.c]
    tloss = tloss_cherkassky_ma(y_full) if y_full is not None else None
    B = bumps_set(H, tloss=tloss)

    # 3) utility u[i] of each pair (benef, cost, jphi)        [util.c]
    u = util_core(y_true, y_pred, phi_true, phi_pred, B, up)

    # 4) uniform weights wt = 1 (as in r2util_eval)           [util.c:103]
    wt = [1.0] * len(y_true)

    # 5) precision and recall with weights |1 + uv|           [utilMetrics.c]
    prec = precision(u, phi_pred, wt, up)
    rec = recall(u, phi_true, wt, up)

    # 6) F^1_phi = harmonic mean                              [utilMetrics.c]
    score = harmonic_mean(prec, rec, beta)

    if return_parts:
        return {"f1_phi": score, "precision": prec, "recall": rec,
                "u": u, "bumps": B}
    return score


# ----------------------------------------------------------------------
# Minimal usage example
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # Typical "extremes/both" phi curve: relevance peaks at adjL and adjH
    adjL, median, adjH = 2.0, 10.0, 25.0
    cpts = extremes_control_pts(adjL, median, adjH)

    y_true = [24.0, 3.0, 10.0, 26.0, 9.0]
    y_pred = [22.0, 5.0, 11.0, 18.0, 12.0]

    # In production, phi_* comes from evaluating the spline (phi() in R). Here,
    # for the example, we evaluate the reconstructed spline itself:
    from_spline = build_spline(cpts)

    def phi_eval(val: float) -> float:
        # simple linear/clamp evaluation just for the example
        xs, ys = from_spline.x, from_spline.a
        if val <= xs[0]:
            return ys[0]
        if val >= xs[-1]:
            return ys[-1]
        for k in range(len(xs) - 1):
            if xs[k] <= val <= xs[k + 1]:
                t = (val - xs[k]) / (xs[k + 1] - xs[k])
                return ys[k] + t * (ys[k + 1] - ys[k])
        return 0.0

    phi_true = [phi_eval(v) for v in y_true]
    phi_pred = [phi_eval(v) for v in y_pred]

    out = f1_phi(y_true, y_pred, phi_true, phi_pred, cpts,
                 y_full=y_true, event_thr=0.8, return_parts=True)
    print("bumps n =", out["bumps"].n)
    print("bloss   =", out["bumps"].bloss[:out["bumps"].n])
    print("u       =", [round(v, 4) for v in out["u"]])
    print("precision =", round(out["precision"], 4))
    print("recall    =", round(out["recall"], 4))
    print("F1_phi    =", round(out["f1_phi"], 4))
