"""Write aggregate results: summary.json, results.md and charts.

Only aggregates leave this module: error measures, distributions and the all-feeder total.
No single feeder's readings or forecasts are written to results/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, ACCENT, BASE = "#1d2433", "#6b7385", "#5350D1", "#c9ccd6"
NOTE = "Aggregated results only; no raw records shown."


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color="#eceef3", linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path: Path):
    fig.text(0.01, 0.01, NOTE, fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_results(summary, truth, base, fc, times, panel, fb, model, out: Path) -> None:
    from .pipeline import save_json

    out.mkdir(parents=True, exist_ok=True)
    save_json(summary, out / "summary.json")

    # 1. headline: model vs baseline
    labels, mv, bv = ["All blocks", "Peak hours"], [summary["overall"]["model_wape"], summary["peak_hours"]["model_wape"]], \
        [summary["overall"]["baseline_wape"], summary["peak_hours"]["baseline_wape"]]
    for lvl, d in summary["hierarchy"].items():
        labels.append(lvl.replace("_", " ").title()); mv.append(d["model_wape"]); bv.append(d["baseline_wape"])
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(labels))
    ax.bar(x - 0.2, bv, 0.4, color=BASE, label="Baseline: same block last week")
    ax.bar(x + 0.2, mv, 0.4, color=ACCENT, label="GridCast P50")
    for i, (b, m) in enumerate(zip(bv, mv)):
        ax.text(i + 0.2, m, f"{m:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.text(i - 0.2, b, f"{b:.1f}", ha="center", va="bottom", fontsize=8, color=MUTED)
    ax.set_xticks(x, labels); ax.set_ylabel("WAPE (%)", color=MUTED)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Validation WAPE, lower is better")
    _save(fig, out / "01_wape_model_vs_baseline.png")

    # 2. by hour of day
    bh = summary["by_hour"]
    hrs = sorted(bh)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(hrs, [bh[h]["baseline_wape"] for h in hrs], color=BASE, lw=2.2, label="Baseline")
    ax.plot(hrs, [bh[h]["model_wape"] for h in hrs], color=ACCENT, lw=2.2, label="GridCast P50")
    h0, h1 = [int(v) for v in summary["peak_hours"]["window"].replace(":00", "").split("-")]
    ax.axvspan(h0, h1 - 1, color=ACCENT, alpha=0.06, label="Peak window")
    ax.set_xlabel("Hour of day", color=MUTED); ax.set_ylabel("WAPE (%)", color=MUTED)
    ax.legend(frameon=False, fontsize=8)
    _style(ax, "Error by hour of day")
    _save(fig, out / "02_wape_by_hour.png")

    # 3. by month
    bm = summary["by_month"]
    ms = list(bm)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    x = np.arange(len(ms))
    ax.bar(x - 0.2, [bm[m]["baseline_wape"] for m in ms], 0.4, color=BASE, label="Baseline")
    ax.bar(x + 0.2, [bm[m]["model_wape"] for m in ms], 0.4, color=ACCENT, label="GridCast P50")
    ax.set_xticks(x, ms); ax.set_ylabel("WAPE (%)", color=MUTED); ax.legend(frameon=False, fontsize=8)
    _style(ax, "Error by month (validation)")
    _save(fig, out / "03_wape_by_month.png")

    # 4. distribution of per-feeder WAPE
    fw_m, fw_b = summary["_per_feeder_wape"]
    ok = np.isfinite(fw_m) & np.isfinite(fw_b)
    if ok.any():
        hi = float(np.percentile(np.r_[fw_m[ok], fw_b[ok]], 98))
        bins = np.linspace(0, max(hi, 1), 40)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.hist(np.clip(fw_b[ok], 0, hi), bins=bins, color=BASE, alpha=0.9, label="Baseline")
        ax.hist(np.clip(fw_m[ok], 0, hi), bins=bins, color=ACCENT, alpha=0.75, label="GridCast P50")
        ax.set_xlabel("Feeder WAPE (%)", color=MUTED); ax.set_ylabel("Feeders", color=MUTED)
        ax.legend(frameon=False, fontsize=8)
        _style(ax, f"Per-feeder error across {int(ok.sum()):,} feeders")
        _save(fig, out / "04_per_feeder_wape_distribution.png")

    # 5. feature importance
    imp = model.importance().head(12)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(imp.index, imp.values, color=ACCENT)
    ax.set_xlabel("Share of total gain (%)", color=MUTED)
    _style(ax, "What drives the forecast (P50 model)")
    _save(fig, out / "05_feature_importance.png")

    # 6. all-feeder total for the first full week of validation
    common = np.isfinite(truth) & np.isfinite(fc["p50"]) & np.isfinite(base)
    per = panel.per_day
    span = slice(0, min(7 * per, truth.shape[1]))
    tot_y = np.where(common, truth, 0).sum(axis=0)[span]
    tot_p = np.where(common, fc["p50"], 0).sum(axis=0)[span]
    tot_b = np.where(common, base, 0).sum(axis=0)[span]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    tt = times[span]
    ax.plot(tt, tot_b / 1000, color=BASE, lw=1.4, label="Baseline")
    ax.plot(tt, tot_y / 1000, color=INK, lw=1.4, label="Actual (all feeders summed)")
    ax.plot(tt, tot_p / 1000, color=ACCENT, lw=1.6, label="GridCast P50 (summed)")
    ax.set_ylabel("Total per block (thousands)", color=MUTED)
    ax.legend(frameon=False, fontsize=8, ncol=3)
    _style(ax, "All-feeder total, first validation week")
    fig.autofmt_xdate()
    _save(fig, out / "06_system_total_week.png")

    (out / "results.md").write_text(results_markdown(summary))


def results_markdown(s: dict) -> str:
    o, pk = s["overall"], s["peak_hours"]
    rows = [
        ("All blocks", o), (f"Peak hours ({pk['window']})", pk),
        ("Excluding zero-load blocks", s["excluding_zero_load_blocks"]),
        *[(k.replace("_", " ").title(), v) for k, v in s["hierarchy"].items()],
    ]
    lines = ["| Scope | GridCast WAPE % | Baseline WAPE % | Improvement % |", "|---|---:|---:|---:|"]
    for name, d in rows:
        lines.append(f"| {name} | {d['model_wape']:.2f} | {d['baseline_wape']:.2f} | {d['wape_improvement_pct']:.1f} |")
    iv = s["interval_p10_p90"]
    pf = s["per_feeder"]
    rt = s["runtime"]
    lines += [
        "",
        f"- P10-P90 range contains the actual value in {iv['coverage_pct']:.1f}% of blocks (target 80%).",
        f"- GridCast beats the baseline on {pf['share_where_model_beats_baseline_pct']}% of {pf['feeders_scored']} feeders "
        f"(median feeder WAPE {pf['model_wape_median']} vs {pf['baseline_wape_median']}).",
        f"- Rows scored: {s['rows_scored']:,}. Training rows: {rt['train_rows']:,}. "
        f"Training {rt['train_seconds']} s, forecasting {rt['predict_seconds']} s, whole run {rt['total_seconds']} s on {rt['machine']}.",
    ]
    return "\n".join(lines) + "\n"
