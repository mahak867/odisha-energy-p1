"""One global LightGBM model per quantile (P10, P50, P90) for all feeders.

The training data is binned once and shared by the three quantile models. The P10-P90
range is then widened or narrowed on a held-back calibration period, so that it holds
the actual value about 80% of the time.
"""
from __future__ import annotations

import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

_SKLEARN_TO_CORE = {"n_estimators": "num_iterations", "subsample": "bagging_fraction",
                    "subsample_freq": "bagging_freq", "colsample_bytree": "feature_fraction",
                    "min_child_samples": "min_data_in_leaf", "n_jobs": "num_threads"}


class QuantileForecaster:
    def __init__(self, quantiles, params: dict, categorical: list[str], seed: int = 42):
        self.quantiles = sorted(float(q) for q in quantiles)
        self.params = {_SKLEARN_TO_CORE.get(k, k): v for k, v in params.items()}
        self.categorical = categorical
        self.seed = seed
        self.boosters: dict[float, lgb.Booster] = {}
        self.width_factor = 1.0
        self.fit_seconds = 0.0
        self.predict_seconds = 0.0

    def fit(self, X: pd.DataFrame, y_scaled: np.ndarray, weight: np.ndarray) -> "QuantileForecaster":
        t0 = time.perf_counter()
        rounds = int(self.params.pop("num_iterations", 400))
        ds = lgb.Dataset(X, label=y_scaled, weight=weight, categorical_feature=self.categorical,
                         free_raw_data=False, params={"max_bin": self.params.get("max_bin", 255), "verbose": -1})
        ds.construct()
        for q in self.quantiles:
            p = {**self.params, "objective": "quantile", "alpha": q, "seed": self.seed, "verbose": -1}
            self.boosters[q] = lgb.train(p, ds, num_boost_round=rounds)
        self.params["num_iterations"] = rounds
        self.fit_seconds = time.perf_counter() - t0
        return self

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        raw = np.stack([self.boosters[q].predict(X) for q in self.quantiles], axis=1)
        return np.sort(raw, axis=1)                      # keep P10 <= P50 <= P90

    def predict(self, X: pd.DataFrame, scale: np.ndarray) -> dict[float, np.ndarray]:
        t0 = time.perf_counter()
        raw = self._raw(X)
        mid = len(self.quantiles) // 2
        if self.width_factor != 1.0:
            c = raw[:, [mid]]
            raw = c + (raw - c) * self.width_factor
        out = raw * scale[:, None]
        self.predict_seconds += time.perf_counter() - t0
        return {q: out[:, i].astype(np.float32) for i, q in enumerate(self.quantiles)}

    def calibrate(self, X: pd.DataFrame, scale: np.ndarray, y: np.ndarray, target: float | None = None) -> float:
        """Choose one factor for the range width so that coverage on (X, y) hits the target."""
        lo_q, hi_q = self.quantiles[0], self.quantiles[-1]
        target = target if target is not None else hi_q - lo_q
        raw = self._raw(X) * scale[:, None]
        mid = len(self.quantiles) // 2
        c, lo, hi = raw[:, mid], raw[:, 0], raw[:, -1]
        ok = np.isfinite(y) & np.isfinite(c)
        best = 1.0
        for k in np.arange(0.6, 3.01, 0.02):
            cov = np.mean((y[ok] >= c[ok] + (lo[ok] - c[ok]) * k) & (y[ok] <= c[ok] + (hi[ok] - c[ok]) * k))
            best = float(k)
            if cov >= target:
                break
        self.width_factor = best
        return best

    def median_booster(self) -> lgb.Booster:
        return self.boosters[min(self.quantiles, key=lambda q: abs(q - 0.5))]

    def importance(self) -> pd.Series:
        b = self.median_booster()
        s = pd.Series(b.feature_importance(importance_type="gain"), index=b.feature_name()).sort_values(ascending=False)
        return s / s.sum() * 100

    def reasons(self, X: pd.DataFrame, top: int = 3) -> list[list[tuple[str, float]]]:
        """Top SHAP contributions for the P50 forecast of each row (in scaled units)."""
        contrib = self.median_booster().predict(X, pred_contrib=True)[:, :-1]
        names = np.array(X.columns)
        order = np.argsort(-np.abs(contrib), axis=1)[:, :top]
        return [[(names[j], float(contrib[i, j])) for j in row] for i, row in enumerate(order)]

    def save(self, path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path) -> "QuantileForecaster":
        with open(path, "rb") as fh:
            return pickle.load(fh)
