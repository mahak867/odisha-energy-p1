"""GridCast control-room view.

    streamlit run app/dashboard.py -- --synthetic    # made-up data (use this for any recording)
    streamlit run app/dashboard.py                   # your local challenge data, after scripts/reproduce.py

Never screen-record or share the second mode: it shows real feeder readings.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridcast.config import load_config, resolve  # noqa: E402
from gridcast.data import load_panel  # noqa: E402
from gridcast.features import FeatureBuilder  # noqa: E402
from gridcast.model import QuantileForecaster  # noqa: E402

PLAIN = {
    "mean_same_blk_7d": "this block's average over the last 7 days",
    "std_same_blk_7d": "how much this block varied last week",
    "lag_1d": "the same block yesterday", "lag_2d": "the same block 2 days ago", "lag_3d": "the same block 3 days ago",
    "lag_7d": "the same block last week", "lag_14d": "the same block 2 weeks ago",
    "lag_1d_prev_blk": "the block before, yesterday", "lag_1d_next_blk": "the block after, yesterday",
    "prev_day_mean": "yesterday's average load", "prev_day_max": "yesterday's peak", "prev_day_min": "yesterday's lowest load",
    "prev_day_coverage": "how complete yesterday's readings were", "prev_day_outage_share": "yesterday's zero-load blocks",
    "trend_7d_vs_28d": "last week compared with the last month", "log_scale": "the feeder's usual size",
    "block_of_day": "time of day", "hour": "hour of day", "dow": "day of week", "month": "month",
    "day_of_year": "season", "is_weekend": "weekend", "is_4th_saturday": "fourth Saturday holiday",
    "is_holiday": "public holiday", "days_to_holiday": "an upcoming holiday", "days_since_holiday": "a recent holiday",
    "feeder": "this feeder's own pattern", "substation": "its substation", "division": "its division",
    "circle": "its circle", "feeder_type": "feeder type",
}


def _args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--config", default=None)
    return ap.parse_known_args()[0]


ARGS = _args()


@st.cache_resource(show_spinner="Loading feeders and model ...")
def load_all(synthetic: bool, config: str | None):
    over = {}
    priv = "outputs/private"
    res = "results"
    if synthetic:
        syn = ROOT / "cache" / "synthetic"
        over = {"data": {"load_files": str(syn / "feeder_load_survey_*.csv"), "master_file": str(syn / "feeder_master.csv")},
                "columns": {"feeder_id": "feeder_id", "timestamp": "timestamp", "load": "kwh", "date": None, "block": None, "aux": {}},
                "master": {"feeder_id": "feeder_id", "levels": ["substation", "division", "circle"], "categorical": ["feeder_type"]}}
        priv, res = "outputs/private/synthetic", "results/synthetic"
    cfg = load_config(config, over)
    panel = load_panel(cfg, verbose=False)
    fb = FeatureBuilder(panel, cfg)
    model = QuantileForecaster.load(resolve(priv) / "model.pkl")
    summary_path = resolve(res) / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
    return cfg, panel, fb, model, summary, resolve(res)


def forecast_day(panel, fb, model, day: pd.Timestamp, rows: np.ndarray):
    per = panel.per_day
    b0 = panel.block_of(day)
    f = np.repeat(rows.astype(np.int32), per)
    t = np.tile(np.arange(b0, b0 + per, dtype=np.int64), len(rows))
    X, scale = fb.build(f, t)
    good = np.isfinite(scale)
    out = {q: np.full(len(f), np.nan, np.float32) for q in model.quantiles}
    if good.any():
        for q, v in model.predict(X[good], scale[good]).items():
            out[q][good] = v
    return X, scale, {q: v.reshape(len(rows), per) for q, v in out.items()}, panel.y[rows, b0:b0 + per]


def main():
    st.set_page_config(page_title="GridCast · Odisha feeder forecasts", layout="wide")
    cfg, panel, fb, model, summary, res_dir = load_all(ARGS.synthetic, ARGS.config)
    st.markdown("### GridCast · day-ahead feeder load forecasts")
    if ARGS.synthetic:
        st.info("Demo mode: every feeder and reading on this screen is made up. The model and code are the real ones.")
    else:
        st.warning("Live challenge data on screen. Do not record, share or upload this view.")

    tab1, tab2 = st.tabs(["Tomorrow's schedule", "Validation results"])
    with tab1:
        m = panel.master if panel.master is not None else pd.DataFrame({"feeder_id": panel.feeders})
        levels = [c for c in (cfg.get("master") or {}).get("levels", []) if c in m.columns]
        c1, c2, c3 = st.columns([1, 1, 1])
        level = c1.selectbox("Roll up by", ["feeder", *levels], index=min(1, len(levels)))
        names = sorted(m["feeder_id"].astype(str)) if level == "feeder" else sorted(m[level].dropna().astype(str).unique())
        name = c2.selectbox("Choose", names)
        va0 = pd.Timestamp(cfg["split"]["val_start"])
        va1 = pd.Timestamp(cfg["split"]["val_end"])
        day = pd.Timestamp(c3.date_input("Forecast day", va0 + pd.Timedelta(days=7), min_value=va0, max_value=va1))
        col = "feeder_id" if level == "feeder" else level
        rows = np.flatnonzero(m[col].astype(str).to_numpy() == name)

        X, scale, fc, actual = forecast_day(panel, fb, model, day, rows)
        times = pd.date_range(day, periods=panel.per_day, freq=f"{panel.interval_minutes}min")
        lo, mid, hi = (np.nansum(fc[q], axis=0) for q in model.quantiles)
        df = pd.DataFrame({"Block start": times, "P10": lo, "P50 forecast": mid, "P90": hi})
        show_actual = ARGS.synthetic and np.isfinite(actual).any()
        if show_actual:
            df["Actual (made-up)"] = np.nansum(actual, axis=0)
        k1, k2, k3 = st.columns(3)
        k1.metric("Forecast energy for the day", f"{mid.sum():,.0f}")
        k2.metric("Peak block (P50)", f"{mid.max():,.0f} at {times[int(np.nanargmax(mid))]:%H:%M}")
        k3.metric("Feeders in this view", f"{len(rows):,}")
        st.line_chart(df.set_index("Block start"), height=320)
        st.caption("P10 to P90 is the likely range: on held-back days the actual load fell inside it about 80% of the time. "
                   "Group forecasts are feeder forecasts added up, so every level matches.")

        if level == "feeder":
            peak_i = int(np.nanargmax(mid))
            r = model.reasons(X.iloc[[peak_i]], top=3)[0]
            st.markdown(f"**Why the {times[peak_i]:%H:%M} peak looks like this**")
            for feat, v in r:
                st.write(f"- {PLAIN.get(feat, feat)} {'pushes it up' if v > 0 else 'pulls it down'}")
        st.download_button("Download schedule (CSV)", df.to_csv(index=False).encode(),
                           file_name=f"gridcast_{name}_{day:%Y%m%d}.csv", mime="text/csv")
        st.caption("A control-room officer reviews and approves every schedule; GridCast only advises.")

    with tab2:
        if not summary:
            st.write("Run `python scripts/reproduce.py` first.")
        else:
            o, pk = summary["overall"], summary["peak_hours"]
            a, b, c, d = st.columns(4)
            a.metric("WAPE, all blocks", f"{o['model_wape']:.2f}%", f"{-o['wape_improvement_pct']:.1f}% vs baseline", delta_color="inverse")
            b.metric("WAPE, peak hours", f"{pk['model_wape']:.2f}%", f"{-pk['wape_improvement_pct']:.1f}% vs baseline", delta_color="inverse")
            c.metric("Range coverage", f"{summary['interval_p10_p90']['coverage_pct']:.1f}%", "target 80%", delta_color="off")
            d.metric("Feeders beating baseline", f"{summary['per_feeder']['share_where_model_beats_baseline_pct']}%")
            imgs = sorted(res_dir.glob("0*.png"))
            for i in range(0, len(imgs), 2):
                cols = st.columns(2)
                for j, p in enumerate(imgs[i:i + 2]):
                    cols[j].image(str(p))


main()
