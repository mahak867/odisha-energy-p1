"""Day-ahead features.

Every feature for a block on day D uses only readings up to the end of day D-1, so the
model can produce the next day's schedule after midnight (day-ahead mode). Loads are
divided by each feeder's recent average level ("scale"), so one global model can learn
from feeders of very different sizes; predictions are multiplied back by the scale.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import resolve
from .data import Panel

LAG_DAYS = (1, 2, 3, 7, 14)
FEATURES_NUMERIC = [
    "lag_1d", "lag_2d", "lag_3d", "lag_7d", "lag_14d",
    "lag_1d_prev_blk", "lag_1d_next_blk", "mean_same_blk_7d", "std_same_blk_7d",
    "prev_day_mean", "prev_day_max", "prev_day_min", "prev_day_coverage", "prev_day_outage_share",
    "trend_7d_vs_28d", "log_scale",
    "block_of_day", "hour", "dow", "month", "day_of_year", "is_weekend", "is_4th_saturday",
    "is_holiday", "days_to_holiday", "days_since_holiday",
]


@dataclass
class DailyStats:
    mean: np.ndarray        # (n_f, n_days) daily mean load
    vmax: np.ndarray
    vmin: np.ndarray
    coverage: np.ndarray    # share of blocks with a reading
    outage: np.ndarray      # share of blocks flagged zero-load
    scale: np.ndarray       # (n_f, n_days) level known at the start of day d (mean of d-28..d-1)
    mean7: np.ndarray       # mean of d-7..d-1


def _rolling_prev(daily: np.ndarray, window: int) -> np.ndarray:
    """Mean of days d-window..d-1 for every day d (NaN-aware)."""
    vals = np.nan_to_num(daily, nan=0.0).astype(np.float64)
    cnt = np.isfinite(daily).astype(np.float64)
    cs = np.concatenate([np.zeros((daily.shape[0], 1)), np.cumsum(vals, axis=1)], axis=1)
    cc = np.concatenate([np.zeros((daily.shape[0], 1)), np.cumsum(cnt, axis=1)], axis=1)
    d = np.arange(daily.shape[1])
    lo = np.clip(d - window, 0, None)
    s = cs[:, d] - cs[:, lo]
    c = cc[:, d] - cc[:, lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / c
    return out.astype(np.float32)


def daily_stats(panel: Panel) -> DailyStats:
    n_f, per = panel.y.shape[0], panel.per_day
    yd = panel.y[:, : panel.n_days * per].reshape(n_f, panel.n_days, per)
    od = panel.outage[:, : panel.n_days * per].reshape(n_f, panel.n_days, per)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(yd, axis=2)
        vmax = np.nanmax(yd, axis=2)
        vmin = np.nanmin(yd, axis=2)
    coverage = np.isfinite(yd).mean(axis=2).astype(np.float32)
    outage = od.mean(axis=2).astype(np.float32)
    scale = _rolling_prev(mean, 28)
    # fall back to the longest history available when the last 28 days are empty
    expanding = _rolling_prev(mean, 10_000)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, expanding)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, np.nan).astype(np.float32)
    return DailyStats(mean.astype(np.float32), vmax.astype(np.float32), vmin.astype(np.float32),
                      coverage, outage, scale, _rolling_prev(mean, 7))


def holiday_table(cfg: dict, panel: Panel) -> pd.DataFrame:
    days = pd.date_range(panel.start, periods=panel.n_days, freq="D")
    path = cfg["time"].get("holidays_file")
    hol = set()
    if path:
        try:
            hol = set(pd.to_datetime(pd.read_csv(resolve(path))["date"]).dt.normalize())
        except FileNotFoundError:
            pass
    is_hol = np.array([d in hol for d in days], dtype=np.float32)
    idx = np.flatnonzero(is_hol)
    pos = np.arange(len(days))
    to_h = np.full(len(days), 30.0, np.float32)
    since_h = np.full(len(days), 30.0, np.float32)
    for i in idx:
        ahead = (i - pos).astype(np.float32)
        to_h = np.where((ahead >= 0) & (ahead < to_h), ahead, to_h)
        behind = (pos - i).astype(np.float32)
        since_h = np.where((behind >= 0) & (behind < since_h), behind, since_h)
    dow = days.dayofweek.to_numpy()
    fourth_sat = ((dow == 5) & ((days.day.to_numpy() - 1) // 7 == 3)).astype(np.float32)
    return pd.DataFrame({
        "dow": dow.astype(np.float32), "month": days.month.to_numpy().astype(np.float32),
        "day_of_year": days.dayofyear.to_numpy().astype(np.float32),
        "is_weekend": (dow >= 5).astype(np.float32), "is_4th_saturday": fourth_sat,
        "is_holiday": is_hol, "days_to_holiday": np.minimum(to_h, 7), "days_since_holiday": np.minimum(since_h, 7),
    })


class FeatureBuilder:
    def __init__(self, panel: Panel, cfg: dict):
        self.p = panel
        self.cfg = cfg
        self.ds = daily_stats(panel)
        self.cal = holiday_table(cfg, panel)
        self.cat_cols: list[str] = ["feeder"]
        self.cat_codes: dict[str, np.ndarray] = {"feeder": np.arange(len(panel.feeders), dtype=np.int32)}
        m = panel.master
        if m is not None:
            mc = cfg.get("master") or {}
            for col in [*mc.get("levels", []), *mc.get("categorical", [])]:
                if col in m.columns:
                    self.cat_cols.append(col)
                    self.cat_codes[col] = pd.Categorical(m[col].astype(str)).codes.astype(np.int32)
        self.aux_names = sorted(panel.aux_daily)

    @property
    def feature_names(self) -> list[str]:
        return [*FEATURES_NUMERIC, *[f"{a}_prev_day" for a in self.aux_names], *self.cat_cols]

    def _gather(self, f: np.ndarray, t: np.ndarray) -> np.ndarray:
        ok = t >= 0
        out = np.full(len(f), np.nan, np.float32)
        out[ok] = self.p.y[f[ok], t[ok]]
        return out

    def build(self, f: np.ndarray, t: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
        """Features for (feeder index, block index) pairs, plus the scale used per row."""
        per = self.p.per_day
        d = t // per
        blk = t % per
        dprev = d - 1
        valid_prev = dprev >= 0
        dp = np.where(valid_prev, dprev, 0)
        scale = self.ds.scale[f, d]
        inv = np.where(np.isfinite(scale) & (scale > 0), 1.0 / scale, np.nan).astype(np.float32)

        cols: dict[str, np.ndarray] = {}
        for k in LAG_DAYS:
            cols[f"lag_{k}d"] = self._gather(f, t - k * per) * inv
        cols["lag_1d_prev_blk"] = self._gather(f, t - per - 1) * inv
        cols["lag_1d_next_blk"] = np.where(blk < per - 1, self._gather(f, t - per + 1), np.nan) * inv
        same = np.stack([self._gather(f, t - k * per) for k in range(1, 8)], axis=1)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cols["mean_same_blk_7d"] = np.nanmean(same, axis=1) * inv
            cols["std_same_blk_7d"] = np.nanstd(same, axis=1) * inv
        nanp = np.float32(np.nan)
        cols["prev_day_mean"] = np.where(valid_prev, self.ds.mean[f, dp], nanp) * inv
        cols["prev_day_max"] = np.where(valid_prev, self.ds.vmax[f, dp], nanp) * inv
        cols["prev_day_min"] = np.where(valid_prev, self.ds.vmin[f, dp], nanp) * inv
        cols["prev_day_coverage"] = np.where(valid_prev, self.ds.coverage[f, dp], nanp)
        cols["prev_day_outage_share"] = np.where(valid_prev, self.ds.outage[f, dp], nanp)
        cols["trend_7d_vs_28d"] = self.ds.mean7[f, d] * inv
        cols["log_scale"] = np.log1p(np.abs(scale)).astype(np.float32)
        cols["block_of_day"] = blk.astype(np.float32)
        cols["hour"] = (blk * self.p.interval_minutes // 60).astype(np.float32)
        for c in ("dow", "month", "day_of_year", "is_weekend", "is_4th_saturday",
                  "is_holiday", "days_to_holiday", "days_since_holiday"):
            cols[c] = self.cal[c].to_numpy()[d]
        for a in self.aux_names:
            cols[f"{a}_prev_day"] = np.where(valid_prev, self.p.aux_daily[a][f, dp], nanp)
        for c in self.cat_cols:
            cols[c] = self.cat_codes[c][f]
        X = pd.DataFrame(cols)[self.feature_names]
        return X, scale.astype(np.float32)
