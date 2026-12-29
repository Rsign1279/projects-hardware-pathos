"""
inference.py — Model loading, validation, and prediction utilities.

The model artifact produced by pathos.ipynb is:
    wesad_model.pkl   — VotingClassifier (RF + HGB + SVM[with internal scaler])
    feature_names.pkl — list[str] of length 132

There is NO separate scaler file. The SVM inside the VotingClassifier wraps its
own StandardScaler via sklearn Pipeline. All normalization is model-internal.
"""

import os
from typing import Optional

import joblib
import numpy as np

from utils.feature_extraction import N_FEATURES, FEATURE_NAMES

MODEL_PATH    = "wesad_model.pkl"
FN_PATH       = "feature_names.pkl"

# Binary label mapping (matches notebook: y = (y_raw == STRESS_LBL).astype(int))
LABEL_NAMES   = {0: "Baseline", 1: "Stress"}
LABEL_COLORS  = {0: "#4CAF50", 1: "#F44336"}   # green / red


def load_model(path: str = MODEL_PATH) -> tuple:
    """Load the serialized VotingClassifier.

    Returns
    -------
    model : sklearn estimator or None
    error : str or None — human-readable error message if loading failed
    """
    if not os.path.exists(path):
        return None, (
            f"Model file not found: '{path}'. "
            "Run all cells in pathos.ipynb to train and save the model first."
        )
    try:
        model = joblib.load(path)
        return model, None
    except Exception as exc:
        return None, f"Failed to load model from '{path}': {exc}"


def load_feature_names(path: str = FN_PATH) -> tuple:
    """Load the canonical feature name list saved by the notebook.

    Returns
    -------
    names : list[str] or None
    error : str or None
    """
    if not os.path.exists(path):
        return FEATURE_NAMES, None   # fall back to module-level constant
    try:
        names = joblib.load(path)
        return names, None
    except Exception as exc:
        return FEATURE_NAMES, f"Could not load feature_names.pkl: {exc}"


def validate_feature_vector(fv: np.ndarray) -> tuple:
    """Check that a feature vector is compatible with the trained model.

    Returns
    -------
    valid  : bool
    issues : list[str] — empty if valid
    """
    issues = []

    if not isinstance(fv, np.ndarray):
        issues.append(f"Expected np.ndarray, got {type(fv).__name__}")
        return False, issues

    if fv.ndim == 1:
        fv = fv.reshape(1, -1)

    if fv.shape[1] != N_FEATURES:
        issues.append(
            f"Feature count mismatch: got {fv.shape[1]}, expected {N_FEATURES}. "
            "Ensure feature_extraction.featurize() is used unchanged."
        )

    n_nan = int(np.sum(np.isnan(fv)))
    n_inf = int(np.sum(np.isinf(fv)))
    if n_nan:
        issues.append(f"Feature vector contains {n_nan} NaN values.")
    if n_inf:
        issues.append(f"Feature vector contains {n_inf} Inf values.")

    return len(issues) == 0, issues


def predict(model, fv: np.ndarray) -> tuple:
    """Run inference on a single 132-element feature vector.

    Parameters
    ----------
    model : fitted VotingClassifier
    fv    : np.ndarray, shape (132,) or (1, 132), float32

    Returns
    -------
    label       : int   — 0 = Baseline, 1 = Stress
    confidence  : float — probability of the predicted class (0–1)
    proba       : np.ndarray shape (2,) — [P(baseline), P(stress)]
    error       : str or None
    """
    if model is None:
        return None, None, None, "No model loaded."

    fv = np.nan_to_num(
        np.asarray(fv, dtype=np.float32).reshape(1, -1),
        nan=0.0, posinf=0.0, neginf=0.0,
    )

    valid, issues = validate_feature_vector(fv)
    if not valid:
        return None, None, None, "; ".join(issues)

    try:
        proba      = model.predict_proba(fv)[0]        # shape (2,)
        label      = int(np.argmax(proba))
        confidence = float(proba[label])
        return label, confidence, proba, None
    except Exception as exc:
        return None, None, None, f"Inference error: {exc}"


def model_summary(model) -> dict:
    """Return a brief human-readable summary of the loaded model."""
    if model is None:
        return {"status": "not loaded"}
    try:
        estimator_names = [name for name, _ in model.estimators]
    except AttributeError:
        estimator_names = ["unknown"]
    return {
        "status":      "loaded",
        "type":        type(model).__name__,
        "estimators":  estimator_names,
        "n_features":  N_FEATURES,
        "classes":     list(LABEL_NAMES.values()),
    }
