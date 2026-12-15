
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression

EPS = 1e-12


def apply_temperature(proba: np.ndarray, t: float) -> np.ndarray:
    logits = np.log(np.clip(proba, EPS, 1.0)) / t
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def nll(proba: np.ndarray, y_idx: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(proba[np.arange(len(y_idx)), y_idx], EPS, 1.0))))


def fit_temperature(proba: np.ndarray, y_idx: np.ndarray) -> float:
    res = minimize_scalar(lambda log_t: nll(apply_temperature(proba, float(np.exp(log_t))), y_idx),
                          bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(res.x))


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (confidence > lo) & (confidence <= hi)
        if sel.any():
            ece += sel.mean() * abs(confidence[sel].mean() - correct[sel].mean())
    return float(ece)


@dataclass
class ConfidenceCalibrator:
    temperature: float
    isotonic: IsotonicRegression

    @classmethod
    def fit(cls, proba: np.ndarray, y_idx: np.ndarray) -> "ConfidenceCalibrator":
        t = fit_temperature(proba, y_idx)
        scaled = apply_temperature(proba, t)
        top = scaled.max(axis=1)
        correct = (scaled.argmax(axis=1) == y_idx).astype(float)
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip", increasing=True)
        iso.fit(top, correct)
        return cls(temperature=t, isotonic=iso)

    def transform(self, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scaled = apply_temperature(proba, self.temperature)
        return scaled, np.clip(self.isotonic.predict(scaled.max(axis=1)), 0.0, 1.0)
