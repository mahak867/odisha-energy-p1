"""Forecast error measures. WAPE is the headline metric for Problem 1."""
from __future__ import annotations

import numpy as np


def wape(y: np.ndarray, p: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(p)
    den = np.abs(y[m]).sum()
    return float(np.abs(y[m] - p[m]).sum() / den * 100) if den > 0 else float("nan")


def mae(y: np.ndarray, p: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(p)
    return float(np.abs(y[m] - p[m]).mean()) if m.any() else float("nan")


def pinball(y: np.ndarray, p: np.ndarray, q: float) -> float:
    m = np.isfinite(y) & np.isfinite(p)
    d = y[m] - p[m]
    return float(np.mean(np.maximum(q * d, (q - 1) * d))) if m.any() else float("nan")


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(lo) & np.isfinite(hi)
    return float(((y[m] >= lo[m]) & (y[m] <= hi[m])).mean() * 100) if m.any() else float("nan")


def improvement(model_err: float, base_err: float) -> float:
    return float((base_err - model_err) / base_err * 100) if base_err else float("nan")
