"""Explicit held-out score calibration for the independent visual pipelines.

The functional band uses train-only reference mean/scale and successful
calibration episodes for a finite-sample order statistic. This is a declared
reconstruction convention, not a claim to match an unreleased calibration fit.
"""
from __future__ import annotations
import math
import numpy as np


def _scores(value):
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] == 0 or not np.isfinite(a).all() or ((a < 0) | (a > 1)).any():
        raise ValueError('Need finite [episode, aligned time] probability scores')
    return a


def fit_functional_band(reference_success, calibration_success, *, alpha: float, scale_floor: float):
    """Fixed-grid, successful-only band; reference episodes must be train-only.

    Too few calibration successes give an unbounded band (JSON null), not an
    invented finite quantile. The caller certifies disjoint source identities.
    """
    ref, cal = _scores(reference_success), _scores(calibration_success)
    if len(ref) < 2 or ref.shape[1] != cal.shape[1]:
        raise ValueError('Need >=2 reference successes and the same fixed time grid')
    if not 0 < alpha < 1 or not math.isfinite(scale_floor) or scale_floor <= 0:
        raise ValueError('Invalid declared calibration settings')
    mean = ref.mean(0)
    scale = np.maximum(ref.std(0, ddof=1), scale_floor)
    residuals = ((cal - mean) / scale).max(1) if len(cal) else np.empty(0)
    order = math.ceil((len(cal) + 1) * (1 - alpha))
    q = float(np.sort(residuals)[order - 1]) if order <= len(cal) else None
    return {'schema':'dml-functional-band-v1','alpha':alpha,'scale_floor':scale_floor,
            'reference_count':len(ref),'calibration_count':len(cal),'order_statistic':order,
            'mean':mean.tolist(),'scale':scale.tolist(),'quantile':q,
            'threshold':(mean + q * scale).tolist() if q is not None else None,
            'status':'finite' if q is not None else 'unbounded_insufficient_calibration',
            'nonconformity':residuals.tolist(),
            'coverage_assumptions':'disjoint reference/calibration/test sources, exchangeable successful trajectories, frozen model and fixed time grid; not established by software tests'}


def band_alarms(scores, band):
    scores = _scores(scores)
    if scores.shape[1] != len(band['mean']):
        raise ValueError('Monitoring time grid differs from the fitted band')
    if band['threshold'] is None:
        return np.zeros(len(scores), dtype=bool)
    return (scores > np.asarray(band['threshold'])).any(1)


def sigmoid(logits):
    x = np.asarray(logits, dtype=np.float64)
    return np.exp(-np.logaddexp(0., -x))


def fit_positive_affine(logits, failure, *, regularization: float = .001):
    """Held-out temperature/bias fit with positive slope, preserving ordering.

    Scalar logistic calibration only. It cannot retrain the evaluator or select
    favorable candidates. Single-class calibration data returns explicit unfitted
    identity parameters instead of claiming a probability-calibrated result.
    """
    from scipy.optimize import minimize
    x, y = np.asarray(logits, dtype=np.float64), np.asarray(failure, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or len(x) == 0 or not np.isfinite(x).all() or not np.isin(y, [0.,1.]).all():
        raise ValueError('Need nonempty finite logits and verified binary failure labels')
    if not math.isfinite(regularization) or regularization <= 0:
        raise ValueError('Positive finite regularization required')
    if len(np.unique(y)) < 2:
        return {'slope':1.,'bias':0.,'fitted':False,'reason':'single_class_calibration','count':len(x)}

    def objective(theta):
        slope, bias = theta
        z = slope*x + bias
        loss = np.mean(np.logaddexp(0.,z) - y*z) + regularization*((slope-1)**2 + bias**2)
        d = sigmoid(z)-y
        grad = np.array([(d*x).mean()+2*regularization*(slope-1),d.mean()+2*regularization*bias])
        return loss, grad

    result = minimize(objective, np.array([1.,0.]), method='L-BFGS-B', jac=True,
                      bounds=[(.05,20.),(-10.,10.)], options={'maxiter':500,'ftol':1e-12,'gtol':1e-8})
    if not result.success:
        raise RuntimeError(f'Calibration optimizer failed: {result.message}')
    return {'slope':float(result.x[0]),'bias':float(result.x[1]),'fitted':True,
            'regularization':regularization,'bounds':[[.05,20.],[-10.,10.]],
            'count':len(x),'objective':float(result.fun)}


def calibrated_probabilities(logits, calibration):
    return sigmoid(calibration['slope']*np.asarray(logits) + calibration['bias'])
