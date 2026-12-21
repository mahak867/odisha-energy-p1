"""Made-up feeder data with the same shape as the challenge files.

Used for tests, for trying the pipeline without the challenge data, and for the public
demo video, so no real reading is ever shown on screen. Nothing here is derived from the
challenge data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROFILES = {
    # 24 hourly multipliers for three kinds of feeder
    "domestic": [0.55, 0.5, 0.47, 0.46, 0.48, 0.58, 0.75, 0.85, 0.82, 0.78, 0.76, 0.78,
                 0.8, 0.8, 0.78, 0.78, 0.85, 1.0, 1.3, 1.45, 1.4, 1.25, 0.95, 0.7],
    "industrial": [0.7, 0.7, 0.7, 0.7, 0.7, 0.72, 0.85, 1.05, 1.15, 1.2, 1.2, 1.15,
                   1.05, 1.15, 1.2, 1.18, 1.1, 1.0, 0.9, 0.85, 0.8, 0.78, 0.75, 0.72],
    "agriculture": [1.1, 1.1, 1.05, 1.0, 0.95, 0.9, 0.85, 0.9, 1.0, 1.05, 1.1, 1.1,
                    1.1, 1.05, 1.0, 0.9, 0.8, 0.7, 0.6, 0.6, 0.65, 0.8, 0.95, 1.05],
}


def make_frames(n_feeders: int = 60, start: str = "2025-10-01", end: str = "2026-09-30",
                interval: int = 15, seed: int = 7, holidays: list[str] | None = None):
    rng = np.random.default_rng(seed)
    times = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(days=1), freq=f"{interval}min", inclusive="left")
    n_t = len(times)
    hour = times.hour.to_numpy() + times.minute.to_numpy() / 60
    doy = times.dayofyear.to_numpy()
    dow = times.dayofweek.to_numpy()
    days = times.normalize()
    hol = set(pd.to_datetime(holidays or []))
    is_hol = np.array([d in hol for d in days])

    kinds = rng.choice(list(PROFILES), size=n_feeders, p=[0.6, 0.2, 0.2])
    level = rng.lognormal(mean=5.0, sigma=0.6, size=n_feeders)           # kWh per block scale
    # summer peak around late May, monsoon dip, winter low
    season = 1 + 0.25 * np.cos(2 * np.pi * (doy - 145) / 365)
    rows_id, rows_val = [], []
    y = np.empty((n_feeders, n_t), np.float32)
    for i, k in enumerate(kinds):
        prof = np.interp(hour, np.arange(24), PROFILES[k], period=24)
        week = np.where(dow == 6, 0.85 if k == "industrial" else 1.03, 1.0)
        holf = np.where(is_hol, 0.8 if k == "industrial" else 1.08, 1.0)
        trend = 1 + rng.normal(0, 0.03) * np.arange(n_t) / n_t
        ar = np.zeros(n_t)
        eps = rng.normal(0, 0.04, n_t)
        for t in range(1, n_t):
            ar[t] = 0.97 * ar[t - 1] + eps[t]
        v = level[i] * prof * season * week * holf * trend * (1 + ar) * (1 + rng.normal(0, 0.03, n_t))
        v = np.maximum(v, 0)
        # load shedding / outages: a few zero runs
        for _ in range(rng.integers(5, 25)):
            s = rng.integers(0, n_t - 16)
            v[s: s + rng.integers(2, 16)] = 0
        # missing readings
        for _ in range(rng.integers(0, 6)):
            s = rng.integers(0, n_t - 200)
            v[s: s + rng.integers(4, 200)] = np.nan
        y[i] = v

    fids = np.array([f"FDR{i:04d}" for i in range(n_feeders)])
    keep = np.isfinite(y)
    fi, ti = np.nonzero(keep)
    load = pd.DataFrame({"feeder_id": fids[fi], "timestamp": times[ti], "kwh": y[fi, ti].round(3)})
    sub = [f"SS{i // 5:03d}" for i in range(n_feeders)]
    div = [f"DIV{i // 15:02d}" for i in range(n_feeders)]
    circ = [f"CIR{i // 30:02d}" for i in range(n_feeders)]
    master = pd.DataFrame({"feeder_id": fids, "substation": sub, "division": div, "circle": circ, "feeder_type": kinds})
    return load, master


def write_synthetic(out_dir: str | Path, **kw) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    load, master = make_frames(**kw)
    half = len(load) // 2
    load.iloc[:half].to_csv(out / "feeder_load_survey_part1.csv", index=False)
    load.iloc[half:].to_csv(out / "feeder_load_survey_part2.csv", index=False)
    master.to_csv(out / "feeder_master.csv", index=False)
    return out
