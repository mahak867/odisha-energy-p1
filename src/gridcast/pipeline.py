"""Train on the training window, forecast the validation window day-ahead, score against
the published baseline (same 15-minute block one week earlier) and write aggregate results."""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M
from .config import resolve
from .data import Panel
from .features import FeatureBuilder
from .model import QuantileForecaster


def _block_range(panel: Panel, start: str, end_inclusive: str) -> tuple[int, int]:
    b0 = max(panel.block_of(pd.Timestamp(start).normalize()), 0)
    b1 = min(panel.block_of(pd.Timestamp(end_inclusive).normalize() + pd.Timedelta(days=1)), panel.n_blocks)
    return b0, b1


def training_rows(panel: Panel, fb: FeatureBuilder, b0: int, b1: int, max_rows, rng) -> tuple[np.ndarray, np.ndarray]:
    sub = panel.y[:, b0:b1]
    ok = np.isfinite(sub) & ~panel.outage[:, b0:b1]
    days = (np.arange(b0, b1) // panel.per_day)
    ok &= np.isfinite(fb.ds.scale[:, days])
    ok[:, : max(0, 7 * panel.per_day - b0)] = False          # need a week of history
    f, t = np.nonzero(ok)
    t = t + b0
    if max_rows and len(f) > max_rows:
        pick = rng.choice(len(f), size=int(max_rows), replace=False)
        f, t = f[pick], t[pick]
    return f.astype(np.int32), t.astype(np.int64)


def fit_model(panel, fb, cfg, b0, b1, rng) -> QuantileForecaster:
    """Fit on blocks [b0, b1 - calibration days), then calibrate the range on the held-back days."""
    mc = cfg["model"]
    cal_days = int(mc.get("calibration_days", 14) or 0)
    b_fit = b1 - cal_days * panel.per_day if cal_days else b1
    f, t = training_rows(panel, fb, b0, b_fit, mc.get("train_sample_rows"), rng)
    X, scale = fb.build(f, t)
    y = panel.y[f, t] / scale
    model = QuantileForecaster(mc["quantiles"], mc["lightgbm"], fb.cat_cols, mc.get("seed", 42))
    model.fit(X, y.astype(np.float32), weight=scale)
    model.n_train_rows = len(f)
    if cal_days:
        fc, tc = training_rows(panel, fb, b_fit, b1, 1_000_000, rng)
        if len(fc):
            Xc, sc = fb.build(fc, tc)
            model.calibrate(Xc, sc, panel.y[fc, tc], target=mc.get("interval_target"))
    return model


def forecast_window(panel, fb, model, b0, b1) -> dict[str, np.ndarray]:
    n_f = len(panel.feeders)
    f = np.repeat(np.arange(n_f, dtype=np.int32), b1 - b0)
    t = np.tile(np.arange(b0, b1, dtype=np.int64), n_f)
    X, scale = fb.build(f, t)
    good = np.isfinite(scale)
    preds = {q: np.full(len(f), np.nan, np.float32) for q in model.quantiles}
    if good.any():
        out = model.predict(X[good], scale[good])
        for q, v in out.items():
            preds[q][good] = v
    shape = (n_f, b1 - b0)
    return {f"p{int(round(q * 100))}": v.reshape(shape) for q, v in preds.items()}


def run(panel: Panel, cfg: dict, results_dir: str | Path | None = None, private_dir: str | Path | None = None,
        verbose: bool = True) -> dict:
    t_start = time.perf_counter()
    rng = np.random.default_rng(cfg["model"].get("seed", 42))
    fb = FeatureBuilder(panel, cfg)
    sp = cfg["split"]
    tr0, tr1 = _block_range(panel, sp["train_start"], sp["train_end"])
    va0, va1 = _block_range(panel, sp["val_start"], sp["val_end"])
    every = int(sp.get("retrain_every_days") or 0)

    forecasts = {k: np.full((len(panel.feeders), va1 - va0), np.nan, np.float32) for k in ("p10", "p50", "p90")}
    fit_secs = pred_secs = 0.0
    starts = list(range(va0, va1, every * panel.per_day)) if every else [va0]
    model = None
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else va1
        if verbose:
            print(f"  training on blocks before {panel.times()[s]:%Y-%m-%d} ...")
        model = fit_model(panel, fb, cfg, tr0, s, rng)
        fc = forecast_window(panel, fb, model, s, e)
        for k in forecasts:
            if k in fc:
                forecasts[k][:, s - va0: e - va0] = fc[k]
        fit_secs += model.fit_seconds
        pred_secs += getattr(model, "predict_seconds", 0.0)

    truth = panel.y[:, va0:va1]
    base = np.full_like(truth, np.nan)
    lag = 7 * panel.per_day
    src0 = va0 - lag
    if src0 >= 0:
        base = panel.y[:, src0: va1 - lag].copy()
    outage = panel.outage[:, va0:va1]
    times = panel.times()[va0:va1]

    summary = score(panel, truth, base, forecasts, outage, times, cfg)
    summary["runtime"] = {
        "train_seconds": round(fit_secs, 1), "predict_seconds": round(pred_secs, 1),
        "total_seconds": round(time.perf_counter() - t_start, 1),
        "train_rows": int(getattr(model, "n_train_rows", 0)),
        "retrain_every_days": every, "range_width_factor": round(model.width_factor, 2), "machine": f"{platform.system()} {platform.machine()}",
    }
    summary["feature_importance_top15"] = {k: round(float(v), 2) for k, v in model.importance().head(15).items()}
    summary["data"] = {
        "feeders": int(len(panel.feeders)),
        "blocks_per_feeder": int(panel.n_blocks),
        "share_filled": round(float(np.isfinite(panel.y).mean() * 100), 2),
        "share_zero_load_flagged": round(float(panel.outage.mean() * 100), 3),
        "window": [str(panel.times()[0]), str(panel.times()[-1])],
        "train": [sp["train_start"], sp["train_end"]], "validation": [sp["val_start"], sp["val_end"]],
    }

    if results_dir:
        from .report import write_results
        write_results(summary, truth, base, forecasts, times, panel, fb, model, resolve(results_dir))
    if private_dir:
        p = resolve(private_dir)
        p.mkdir(parents=True, exist_ok=True)
        model.save(p / "model.pkl")
        np.savez_compressed(p / "val_forecasts.npz", feeders=panel.feeders.astype(str),
                            start=str(times[0]), **forecasts)
    return summary


def _metric_block(y, p, b) -> dict:
    mw, bw = M.wape(y, p), M.wape(y, b)
    return {"model_wape": round(mw, 3), "baseline_wape": round(bw, 3),
            "wape_improvement_pct": round(M.improvement(mw, bw), 2),
            "model_mae": round(M.mae(y, p), 4), "baseline_mae": round(M.mae(y, b), 4)}


def rollup(values: np.ndarray, groups: np.ndarray, mask: np.ndarray) -> np.ndarray:
    n_g = int(groups.max()) + 1 if len(groups) else 0
    out = np.zeros((n_g, values.shape[1]), np.float64)
    v = np.where(mask, values, 0.0)
    np.add.at(out, groups, v)
    return out


def score(panel, truth, base, fc, outage, times, cfg) -> dict:
    p50 = fc["p50"]
    common = np.isfinite(truth) & np.isfinite(base) & np.isfinite(p50)
    y = np.where(common, truth, np.nan)
    res: dict = {"rows_scored": int(common.sum()),
                 "rows_without_baseline_or_forecast": int((np.isfinite(truth) & ~common).sum())}
    res["overall"] = _metric_block(y, p50, base)
    h0, h1 = cfg["time"]["peak_hours"]
    hours = times.hour.to_numpy()
    peak = (hours >= h0) & (hours < h1)
    res["peak_hours"] = {"window": f"{h0:02d}:00-{h1:02d}:00", **_metric_block(y[:, peak], p50[:, peak], base[:, peak])}
    live = ~outage
    res["excluding_zero_load_blocks"] = _metric_block(np.where(live, y, np.nan), p50, base)
    res["interval_p10_p90"] = {
        "coverage_pct": round(M.coverage(y, fc["p10"], fc["p90"]), 2), "target_pct": 80.0,
        "pinball_p10": round(M.pinball(y, fc["p10"], 0.1), 4),
        "pinball_p50": round(M.pinball(y, p50, 0.5), 4),
        "pinball_p90": round(M.pinball(y, fc["p90"], 0.9), 4),
    }
    months = times.to_period("M").astype(str).to_numpy()
    res["by_month"] = {m: _metric_block(y[:, months == m], p50[:, months == m], base[:, months == m])
                       for m in sorted(set(months))}
    res["by_hour"] = {int(h): {"model_wape": round(M.wape(y[:, hours == h], p50[:, hours == h]), 3),
                               "baseline_wape": round(M.wape(y[:, hours == h], base[:, hours == h]), 3)}
                      for h in range(24)}
    dow = times.dayofweek.to_numpy()
    res["by_weekday"] = {int(d): {"model_wape": round(M.wape(y[:, dow == d], p50[:, dow == d]), 3),
                                  "baseline_wape": round(M.wape(y[:, dow == d], base[:, dow == d]), 3)}
                         for d in range(7)}
    # each feeder's own WAPE, summarised as a distribution (no per-feeder values are written)
    fw_m = np.array([M.wape(y[i], p50[i]) for i in range(y.shape[0])])
    fw_b = np.array([M.wape(y[i], base[i]) for i in range(y.shape[0])])
    ok = np.isfinite(fw_m) & np.isfinite(fw_b)
    res["per_feeder"] = {
        "feeders_scored": int(ok.sum()),
        "share_where_model_beats_baseline_pct": round(float((fw_m[ok] < fw_b[ok]).mean() * 100), 1) if ok.any() else None,
        "model_wape_median": round(float(np.median(fw_m[ok])), 2) if ok.any() else None,
        "baseline_wape_median": round(float(np.median(fw_b[ok])), 2) if ok.any() else None,
        "model_wape_p90": round(float(np.percentile(fw_m[ok], 90)), 2) if ok.any() else None,
    }
    # roll-ups: forecasts summed from feeders upward, so every level adds up by construction
    levels = {}
    m = panel.master
    for col in (cfg.get("master") or {}).get("levels", []):
        if m is None or col not in m.columns or m[col].isna().all():
            continue
        codes = pd.Categorical(m[col].astype(str)).codes
        yt = rollup(np.nan_to_num(y), codes, common)
        pt = rollup(np.nan_to_num(p50), codes, common)
        bt = rollup(np.nan_to_num(base), codes, common)
        levels[col] = {"groups": int(codes.max() + 1), **_metric_block(yt, pt, bt)}
    tot = common.any(axis=0)
    levels["system_total"] = _metric_block(
        np.where(tot, np.nansum(y, axis=0), np.nan), np.where(tot, np.nansum(np.where(common, p50, 0), axis=0), np.nan),
        np.where(tot, np.nansum(np.where(common, base, 0), axis=0), np.nan))
    res["hierarchy"] = levels
    res["_per_feeder_wape"] = (fw_m, fw_b)   # used for the histogram only, dropped before saving
    return res


def save_json(summary: dict, path: Path) -> None:
    clean = {k: v for k, v in summary.items() if not k.startswith("_")}
    path.write_text(json.dumps(clean, indent=2))
