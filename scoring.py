"""Shared scoring path for the v5 research calculator.

The analysis pipeline calibrates Platt scaling on an unbounded model score:

* ``predict_proba`` families -> ``logit(p)``;
* SVM-RBF                   -> ``decision_function``.

The calibrated probability is therefore
``Platt(logit(p))`` for probability-emitting models, **not**
``Platt(p)``.  v5 centralises that rule here so the deployment script and the
Streamlit app cannot diverge, and so the seven-family parity audit can import
exactly the code the app runs.

Research prototype only; not a medical device.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Matches ``analysis_v5/00_common_v5.py::logit`` so deployment and analysis
# probabilities agree to machine precision.
EPS = 1e-6


def logit(p, eps: float = EPS) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def raw_score(model, Z) -> np.ndarray:
    """Unbounded score expected by the Platt calibrator."""
    if hasattr(model, "predict_proba"):
        p = np.asarray(model.predict_proba(Z), dtype=float)
        p = p[:, 1] if p.ndim == 2 else p.ravel()
        return logit(p)
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(Z), dtype=float).ravel()
    raise TypeError(
        f"{type(model)} has neither predict_proba nor decision_function")


def transform(imputer, scaler, features, values: pd.DataFrame) -> np.ndarray:
    """Median-impute and (for LR/SVM-MLP) standardise the 18 features.

    The dtype is preserved rather than forced to float64: the analysis
    pipeline feeds float32 frames to the fitted estimators for several
    families, and casting here would change the BLAS path and leave a ~1e-7
    gap in the parity audit.
    """
    A = pd.DataFrame(imputer.transform(values[features]), columns=features)
    if scaler is not None:
        A = pd.DataFrame(scaler.transform(A), columns=features)
    return A.to_numpy()


def predict(imputer, scaler, model, calibrator, features, values):
    """Return ``(calibrated_probability, model_input_matrix)``.

    The estimator is called with a named frame, exactly as the analysis
    pipeline does.  Passing a bare array makes scikit-learn use a different
    float path for some estimators (logistic regression returns float32 for
    a frame input), which would leave a ~1e-7 gap between the deployed and
    analysis probabilities.
    """
    Z = transform(imputer, scaler, features, values)
    frame = pd.DataFrame(Z, columns=features)
    score = raw_score(model, frame)
    p = calibrator.predict_proba(score.reshape(-1, 1))[:, 1]
    return np.asarray(p, dtype=float), Z


def predict_one(imputer, scaler, model, calibrator, features, values) -> float:
    p, _ = predict(imputer, scaler, model, calibrator, features, values)
    return float(p[0])
