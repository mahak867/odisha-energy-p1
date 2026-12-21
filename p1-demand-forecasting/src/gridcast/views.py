"""Still renders of the GridCast screens, drawn with matplotlib from the real model's output.

They need no browser, so the deck's prototype slide and the demo video can be made on any
machine. They always use the made-up feeders, so no challenge data ever appears in them.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from .config import load_config, resolve  # noqa: E402
from .data import load_panel  # noqa: E402
from .features import FeatureBuilder  # noqa: E402
from .model import QuantileForecaster  # noqa: E402

INK, ACCENT, MUTED, BG, LINE = "#1d2433", "#5350D1", "#5b6275", "#f6f7fb", "#e3e5ee"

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

SYNTHETIC_OVERRIDES = {
    "columns": {"feeder_id": "feeder_id", "timestamp": "timestamp", "load": "kwh", "date": None, "block": None, "aux": {}},
    "master": {"feeder_id": "feeder_id", "levels": ["substation", "division", "circle"], "categorical": ["feeder_type"]},
}


class Views:
    """Loads the made-up feeders and the model trained on them by `reproduce.py --synthetic`."""

    def __init__(self, root: Path):
        syn = root / "cache" / "synthetic"
        over = {"data": {"load_files": str(syn / "feeder_load_survey_*.csv"), "master_file": str(syn / "feeder_master.csv")},
                **SYNTHETIC_OVERRIDES}
        self.cfg = load_config(None, over)
        self.panel = load_panel(self.cfg, verbose=False)
        self.fb = FeatureBuilder(self.panel, self.cfg)
        self.model = QuantileForecaster.load(resolve("outputs/private/synthetic") / "model.pkl")
        self.res_dir = resolve("results/synthetic")
        self.summary = json.loads((self.res_dir / "summary.json").read_text())
        self.master = self.panel.master

    def forecast(self, day: pd.Timestamp, rows: np.ndarray):
        p = self.panel
        per, b0 = p.per_day, p.block_of(day)
        f = np.repeat(rows.astype(np.int32), per)
        t = np.tile(np.arange(b0, b0 + per, dtype=np.int64), len(rows))
        X, scale = self.fb.build(f, t)
        good = np.isfinite(scale)
        out = {q: np.full(len(f), np.nan, np.float32) for q in self.model.quantiles}
        for q, v in self.model.predict(X[good], scale[good]).items():
            out[q][good] = v
        return X, {q: v.reshape(len(rows), per) for q, v in out.items()}, p.y[rows, b0:b0 + per]

    def rows_for(self, level: str, name: str) -> np.ndarray:
        col = "feeder_id" if level == "feeder" else level
        return np.flatnonzero(self.master[col].astype(str).to_numpy() == name)


# ---------------------------------------------------------------- drawing helpers

def _canvas():
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, fc="white", ec=LINE, r=0.008, lw=1.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                transform=ax.transAxes, mutation_aspect=1.78))


def _chrome(ax, tab: int, demo: bool = True):
    ax.add_patch(plt.Rectangle((0, 0.925), 1, 0.075, fc=INK, transform=ax.transAxes))
    ax.text(0.025, 0.962, "GridCast", color="white", fontsize=26, weight="bold", va="center")
    ax.text(0.118, 0.960, "day-ahead feeder load forecasts · Odisha", color="#aab0c4", fontsize=15, va="center")
    for i, label in enumerate(["Tomorrow's schedule", "Validation results"]):
        x = 0.70 + i * 0.15
        ax.text(x, 0.960, label, color="white" if i == tab else "#8a90a6", fontsize=15, va="center", weight="bold" if i == tab else None)
        if i == tab:
            ax.add_patch(plt.Rectangle((x, 0.928), 0.012 * len(label) * 0.62, 0.005, fc=ACCENT, transform=ax.transAxes))
    if demo:
        _box(ax, 0.025, 0.865, 0.95, 0.045, fc="#ecebfb", ec="#d3d1f5")
        ax.text(0.038, 0.8875, "Demo mode: every feeder and reading on this screen is made up. The model and the code are the real ones.",
                color=INK, fontsize=14, va="center")


def _kpi(ax, x, y, w, h, label, value, sub=None):
    _box(ax, x, y, w, h)
    ax.text(x + 0.015, y + h - 0.032, label, color=MUTED, fontsize=13, va="center")
    ax.text(x + 0.015, y + h * 0.40, value, color=INK, fontsize=26, weight="bold", va="center")
    if sub:
        ax.text(x + 0.015, y + 0.022, sub, color=ACCENT, fontsize=12, va="center")


def _pill(ax, x, y, label, value, w=0.21):
    _box(ax, x, y, w, 0.055)
    ax.text(x + 0.012, y + 0.0275, label, color=MUTED, fontsize=12, va="center")
    ax.text(x + 0.012 + 0.0065 * len(label) + 0.01, y + 0.0275, value, color=INK, fontsize=14, weight="bold", va="center")
    ax.text(x + w - 0.015, y + 0.0275, "▾", color=MUTED, fontsize=13, va="center")


def _label(level: str, name: str) -> str:
    return {"circle": "Circle", "division": "Division", "substation": "Substation", "feeder": "Feeder"}[level] + " " + name


# ---------------------------------------------------------------- screens

def schedule(v: Views, level: str, name: str, day: pd.Timestamp, out: Path) -> dict:
    rows = v.rows_for(level, name)
    X, fc, actual = v.forecast(day, rows)
    qs = v.model.quantiles
    lo, mid, hi = (np.nansum(fc[q], axis=0) for q in qs)
    act = np.nansum(actual, axis=0)
    per = v.panel.per_day
    hours = np.arange(per) * v.panel.interval_minutes / 60
    peak_i = int(np.nanargmax(mid))
    peak_t = pd.Timestamp(day) + pd.Timedelta(minutes=peak_i * v.panel.interval_minutes)

    fig, ax = _canvas()
    _chrome(ax, 0)
    _pill(ax, 0.025, 0.785, "Roll up by", level.capitalize())
    _pill(ax, 0.245, 0.785, "Choose", name)
    _pill(ax, 0.465, 0.785, "Forecast day", f"{day:%a %d %b %Y}", w=0.25)
    _box(ax, 0.83, 0.785, 0.145, 0.055, fc=ACCENT, ec=ACCENT)
    ax.text(0.9025, 0.8125, "Download schedule", color="white", fontsize=13, ha="center", va="center", weight="bold")

    kw = 0.225
    _kpi(ax, 0.025, 0.645, kw, 0.115, "Forecast energy for the day", f"{mid.sum():,.0f} kWh")
    _kpi(ax, 0.025 + kw + 0.012, 0.645, kw, 0.115, "Peak block (P50)", f"{mid.max():,.0f} kWh at {peak_t:%H:%M}")
    _kpi(ax, 0.025 + 2 * (kw + 0.012), 0.645, kw, 0.115, "Feeders in this view", f"{len(rows):,}")

    _box(ax, 0.025, 0.09, 0.699, 0.535)
    ax.text(0.04, 0.598, f"{_label(level, name)} · 96 blocks of 15 minutes", color=INK, fontsize=15, weight="bold", va="center")
    cax = fig.add_axes([0.06, 0.155, 0.645, 0.405])
    cax.fill_between(hours, lo, hi, color=ACCENT, alpha=0.18, lw=0, label="Likely range (P10 to P90)")
    cax.plot(hours, mid, color=ACCENT, lw=2.6, label="GridCast forecast (P50)")
    cax.plot(hours, act, color=INK, lw=1.4, ls=(0, (4, 3)), label="What happened (made-up)")
    cax.axvline(hours[peak_i], color=MUTED, lw=1, ls=":")
    cax.set_xlim(0, 24)
    cax.set_xticks(range(0, 25, 3))
    cax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 3)], fontsize=12, color=MUTED)
    cax.tick_params(axis="y", labelsize=12, colors=MUTED)
    cax.set_ylabel("kWh per block", fontsize=13, color=MUTED)
    cax.grid(axis="y", color=LINE)
    for s in ("top", "right"):
        cax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        cax.spines[s].set_color(LINE)
    cax.legend(loc="upper left", fontsize=12, frameon=False, ncol=3)
    ax.text(0.04, 0.112, "On held-back days the real load fell inside the shaded range about 80% of the time. "
            "Group forecasts are feeder forecasts added up.", color=MUTED, fontsize=12, va="center")

    _box(ax, 0.736, 0.09, 0.239, 0.535)
    info = {"rows": len(rows), "peak": f"{peak_t:%H:%M}", "energy": float(mid.sum())}
    if level == "feeder":
        reasons = v.model.reasons(X.iloc[[peak_i]], top=3)[0]
        ftype = str(v.master.loc[rows[0], "feeder_type"]) if "feeder_type" in v.master else ""
        ax.text(0.75, 0.598, f"Why the {peak_t:%H:%M} peak", color=INK, fontsize=15, weight="bold", va="center")
        ax.text(0.75, 0.565, "looks like this", color=INK, fontsize=15, weight="bold", va="center")
        y = 0.505
        for feat, val in reasons:
            up = val > 0
            ax.text(0.752, y, "▲" if up else "▼", color=ACCENT if up else "#c0392b", fontsize=15, va="center")
            words = PLAIN.get(feat, feat)
            ax.text(0.772, y + 0.012, words if len(words) < 30 else words[:words.rfind(" ", 0, 30)], color=INK, fontsize=13, va="center")
            if len(words) >= 30:
                ax.text(0.772, y - 0.016, words[words.rfind(" ", 0, 30) + 1:], color=INK, fontsize=13, va="center")
            ax.text(0.772, y - (0.044 if len(words) >= 30 else 0.018), "pushes it up" if up else "pulls it down", color=MUTED, fontsize=12, va="center")
            y -= 0.125 if len(words) >= 30 else 0.095
        ax.text(0.75, 0.165, f"Feeder type: {ftype}", color=MUTED, fontsize=12, va="center")
        ax.text(0.75, 0.13, "Reasons come from SHAP values of", color=MUTED, fontsize=12, va="center")
        ax.text(0.75, 0.105, "the forecast itself.", color=MUTED, fontsize=12, va="center")
        info["reasons"] = [(f, float(x)) for f, x in reasons]
    else:
        at_peak = np.nan_to_num(fc[qs[1]][:, peak_i])
        top = np.argsort(-at_peak)[:6]
        ax.text(0.75, 0.598, f"Biggest feeders at {peak_t:%H:%M}", color=INK, fontsize=15, weight="bold", va="center")
        bx = fig.add_axes([0.80, 0.24, 0.16, 0.31])
        names = [str(v.master.loc[rows[i], "feeder_id"]) for i in top][::-1]
        bx.barh(names, at_peak[top][::-1], color=ACCENT, alpha=0.85)
        bx.tick_params(labelsize=12, colors=MUTED)
        for s in ("top", "right"):
            bx.spines[s].set_visible(False)
        bx.set_xlabel("kWh in the peak block", fontsize=11, color=MUTED)
        ax.text(0.75, 0.155, "Pick any feeder to see its own", color=MUTED, fontsize=12, va="center")
        ax.text(0.75, 0.13, "forecast and the reasons behind it.", color=MUTED, fontsize=12, va="center")
        info["top"] = names[::-1]
    ax.text(0.025, 0.045, "A control-room officer reviews and approves every schedule. GridCast only advises.",
            color=MUTED, fontsize=13, va="center")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=100, facecolor=BG)
    plt.close(fig)
    return info


def validation(v: Views, out: Path) -> None:
    s = v.summary
    o, pk = s["overall"], s["peak_hours"]
    fig, ax = _canvas()
    _chrome(ax, 1)
    kw = 0.228
    tiles = [
        ("WAPE, all blocks", f"{o['model_wape']:.2f}%", f"{o['wape_improvement_pct']:.1f}% lower than baseline"),
        ("WAPE, peak hours", f"{pk['model_wape']:.2f}%", f"{pk['wape_improvement_pct']:.1f}% lower than baseline"),
        ("P10 to P90 range coverage", f"{s['interval_p10_p90']['coverage_pct']:.1f}%", "target 80%"),
        ("Feeders beating the baseline", f"{s['per_feeder']['share_where_model_beats_baseline_pct']:.0f}%",
         f"of {s['per_feeder']['feeders_scored']} feeders"),
    ]
    for i, (a, b, c) in enumerate(tiles):
        _kpi(ax, 0.025 + i * (kw + 0.012), 0.715, kw, 0.125, a, b, c)
    val = s["data"]["validation"]
    val = " to ".join(val) if isinstance(val, (list, tuple)) else str(val)
    ax.text(0.025, 0.675, f"Held-back days {val}  ·  baseline is the same block one week earlier  ·  "
            "made-up feeders", color=MUTED, fontsize=13, va="center")
    for i, name in enumerate(["01_wape_model_vs_baseline.png", "02_wape_by_hour.png"]):
        x = 0.025 + i * 0.481
        _box(ax, x, 0.07, 0.469, 0.575)
        img = plt.imread(v.res_dir / name)
        h, w = img.shape[:2]
        aw = 0.455
        ah = aw * (h / w) * 1.78
        if ah > 0.555:
            ah = 0.555
            aw = ah / (h / w) / 1.78
        iax = fig.add_axes([x + (0.469 - aw) / 2, 0.07 + (0.575 - ah) / 2, aw, ah])
        iax.imshow(img)
        iax.axis("off")
    fig.savefig(out, dpi=100, facecolor=BG)
    plt.close(fig)


def render_all(root: Path, out_dir: Path, verbose: bool = True) -> dict:
    v = Views(root)
    m = v.master
    day = pd.Timestamp(v.cfg["split"]["val_start"]) + pd.Timedelta(days=8)
    circle = sorted(m["circle"].astype(str).unique())[0]
    first = m[m["circle"].astype(str) == circle]
    division = sorted(first["division"].astype(str).unique())[0]
    info = {"day": f"{day:%Y-%m-%d}"}
    info["circle"] = {"name": circle, **schedule(v, "circle", circle, day, out_dir / "1_schedule_circle.png")}
    info["division"] = {"name": division, **schedule(v, "division", division, day, out_dir / "2_schedule_division.png")}
    feeder = info["circle"]["top"][0]
    info["feeder"] = {"name": feeder, **schedule(v, "feeder", feeder, day, out_dir / "3_schedule_feeder.png")}
    validation(v, out_dir / "4_validation.png")
    if verbose:
        print(f"  wrote 4 screens to {out_dir}")
    return info
