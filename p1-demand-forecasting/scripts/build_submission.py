"""Build the Stage 2 deck and technical note PDFs from results/summary.json.

    python scripts/reproduce.py            # first: writes results/ from your local data
    python scripts/build_submission.py     # then: writes submission/*.pdf

Uses only the aggregate results and charts in results/, never the raw data.
Prototype screens come from docs/screenshots/ (drawn by app/render_views.py from made-up feeders)
and team members to docs/team.yaml before building.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, ACCENT, MUTED, BASE, PAPER = "#1d2433", "#5350D1", "#5b6275", "#c9ccd6", "#ffffff"
W, H = 13.333, 7.5

# Business case from the Stage 1 concept (assumptions, in lakh rupees).
FEEDERS = 1435
LICENCE = 4000                      # Rs per feeder per year
DEVIATION_MWH = 150                 # per feeder per year
DEVIATION_CUT = 0.05                # conservative share of deviation energy avoided
DSM_RATE = 4.0                      # Rs per kWh
COSTS = [3, 14, 20, 26]             # MVP, Y1, Y2, Y3
REVENUE = [0, 12, 32, 57.4]
ROI, IRR, PAYBACK_MONTHS = 61, 154, 20


def fmt(x, d=1):
    return f"{x:.{d}f}"


def load(results: Path) -> dict:
    p = results / "summary.json"
    if not p.exists():
        sys.exit(f"{p} not found. Run python scripts/reproduce.py first.")
    return json.loads(p.read_text())


# ---------------------------------------------------------------- deck
def fit_texts(fig, margin=0.97):
    """Keep every line of text inside the slide: wrap a line that runs past the right edge
    (or past the next column), and shrink it if a single word is still too long.
    Real names and numbers are longer than the made-up ones, so this runs on every slide."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fw = fig.bbox.width
    for t in list(fig.texts):
        if not t.get_text().strip():
            continue
        for _ in range(6):
            bb = t.get_window_extent(renderer=r)
            x0 = t.get_position()[0] * fw
            ha = t.get_horizontalalignment()
            room = (margin * fw - x0) if ha == "left" else (x0 - (1 - margin) * fw) if ha == "right" else fw * margin
            if bb.x1 <= margin * fw + 1 and bb.x0 >= (1 - margin) * fw - 1:
                break
            text = t.get_text().replace("\n", " ")
            longest = max(len(w) for w in text.split()) if text.split() else len(text)
            chars = max(8, int(len(text) * room / max(bb.width, 1) * 0.95))
            if longest > chars or len(text.split()) <= 3 or ("\n" in t.get_text() and bb.width > room):
                t.set_fontsize(t.get_fontsize() * 0.9)          # a long word or URL: shrink instead
            else:
                t.set_text("\n".join(textwrap.wrap(text, chars)))
                t.set_verticalalignment("top")
            fig.canvas.draw()
    return fig


class Deck:
    def __init__(self, path: Path, team: str):
        self.pdf = PdfPages(path)
        self.n = 0
        self.team = team

    def slide(self, title: str, kicker: str | None = None):
        self.n += 1
        fig = plt.figure(figsize=(W, H), facecolor=PAPER)
        fig.add_artist(plt.Rectangle((0, 0.985), 1, 0.015, transform=fig.transFigure, color=ACCENT))
        if kicker:
            fig.text(0.05, 0.9, kicker.upper(), color=ACCENT, fontsize=11, weight="bold")
        fig.text(0.05, 0.82, title, color=INK, fontsize=26, weight="bold")
        fig.text(0.05, 0.03, f"GridCast · Team {self.team} · P1 Energy Demand Forecasting", color=MUTED, fontsize=9)
        fig.text(0.95, 0.03, str(self.n), color=MUTED, fontsize=9, ha="right")
        return fig

    def bullets(self, fig, items, x=0.05, y=0.7, width=70, size=15, gap=0.075):
        for it in items:
            lines = textwrap.wrap(it, width)
            fig.text(x, y, "•", color=ACCENT, fontsize=size, weight="bold")
            for j, ln in enumerate(lines):
                fig.text(x + 0.022, y - j * size * 0.0028, ln, color=INK, fontsize=size)
            y -= gap + (len(lines) - 1) * size * 0.0028
        return y

    def image(self, fig, path: Path, box):
        ax = fig.add_axes(box)
        ax.axis("off")
        if path.exists():
            ax.imshow(mpimg.imread(path))
        else:
            ax.text(0.5, 0.5, f"missing: {path.name}", ha="center", va="center", color=MUTED)

    def stat(self, fig, x, y, big, small, color=ACCENT):
        fig.text(x, y, big, color=color, fontsize=34, weight="bold")
        fig.text(x, y - 0.06, small, color=MUTED, fontsize=12)

    def table(self, fig, box, rows, header, col_w=None):
        ax = fig.add_axes(box)
        ax.axis("off")
        t = ax.table(cellText=rows, colLabels=header, loc="upper left", cellLoc="center", colWidths=col_w)
        t.auto_set_font_size(False)
        t.set_fontsize(12)
        t.scale(1, 1.7)
        # Shrink the table's text until every cell's text fits inside its cell.
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        for size in (11, 10, 9, 8):
            if all(c.get_text().get_window_extent(r).width <= c.get_window_extent(r).width * 0.96
                   for c in t.get_celld().values()):
                break
            t.set_fontsize(size)
            fig.canvas.draw()
        for (r, _c), cell in t.get_celld().items():
            cell.set_edgecolor("#e3e5ec")
            if r == 0:
                cell.set_facecolor(INK)
                cell.set_text_props(color="white", weight="bold")
        return t

    def save(self, fig):
        fit_texts(fig)
        self.pdf.savefig(fig)
        plt.close(fig)

    def close(self):
        self.pdf.close()


def build_deck(s: dict, res: Path, out: Path, team: str, members: list[str], criteria: list, video_url: str = "") -> int:
    o, pk = s["overall"], s["peak_hours"]
    cov = s["interval_p10_p90"]["coverage_pct"]
    pf = s["per_feeder"]
    hier = s.get("hierarchy", {})
    rt = s["runtime"]
    saving_mwh = FEEDERS * DEVIATION_MWH * DEVIATION_CUT
    saving_cr = saving_mwh * 1000 * DSM_RATE / 1e7
    d = Deck(out, team)

    # 1 title
    fig = plt.figure(figsize=(W, H), facecolor=INK)
    d.n += 1
    fig.text(0.06, 0.62, "GridCast", color="white", fontsize=60, weight="bold")
    fig.text(0.06, 0.52, "Day-ahead load forecasts for every Odisha feeder, every 15 minutes", color="#d7d9e3", fontsize=22)
    fig.text(0.06, 0.36, f"Team {team}", color=ACCENT if ACCENT != INK else "white", fontsize=20, weight="bold")
    fig.text(0.06, 0.30, "Odisha Energy Innovation Hackathon 2027 · Stage 2 · Problem 1: Energy Demand Forecasting",
             color="#d7d9e3", fontsize=14)
    fig.text(0.06, 0.12, f"{fmt(o['wape_improvement_pct'])}% lower forecast error than the current baseline on held-out data",
             color="white", fontsize=15)
    if video_url:
        fig.text(0.06, 0.06, "▶  Watch the demo video (2 min 34 s)", color="#a9a7f0", fontsize=14, weight="bold", url=video_url)
    d.save(fig)

    # 2 judging criteria map
    if criteria:
        fig = d.slide("Where to find each judging criterion", "Contents")
        rows = [[c[0], f"Slide {c[1]}"] for c in criteria]
        d.table(fig, [0.05, 0.2, 0.6, 0.5], rows, ["Criterion", "Where"], col_w=[0.75, 0.25])
        fig.text(0.7, 0.62, "One deck, one problem:", color=INK, fontsize=14, weight="bold")
        fig.text(0.7, 0.57, "P1 Energy Demand Forecasting", color=ACCENT, fontsize=14)
        fig.text(0.7, 0.47, "Results are on held-out data", color=MUTED, fontsize=12)
        fig.text(0.7, 0.43, "(Aug to Sep 2026), aggregated only.", color=MUTED, fontsize=12)
        d.save(fig)

    # problem
    fig = d.slide("Schedulers plan tomorrow from last week's numbers", "The problem")
    d.bullets(fig, [
        f"Odisha's DISCOMs schedule power for about {FEEDERS:,} 11 kV feeders a day ahead, in 15-minute blocks.",
        "The usual method copies the same block from last week. It misses festivals, weather swings, "
        "load growth and outages, so schedules drift most at the evening peak.",
        "Every MWh of error is paid for: deviation (DSM) charges, costly short-term power, or load shedding.",
        "Who it affects: SLDC and DISCOM control rooms, power procurement teams, and consumers who face cuts.",
    ], width=95)
    d.save(fig)

    # 3 solution
    fig = d.slide("One model forecasts every feeder, with a likely range", "Our solution")
    d.bullets(fig, [
        "Tomorrow's load for every feeder and every 15-minute block: a likely value (P50) and a range (P10 to P90).",
        "Feeder forecasts add up to substation, division, circle and state, so every level of the schedule agrees.",
        "Plain-language reasons for each peak, e.g. 'last week's average for this block' or 'Nuakhai in 2 days'.",
        "A CSV schedule in the format control rooms already use, produced overnight on the DISCOM's own server.",
        "Officers review and approve: GridCast advises, people decide.",
    ], width=95)
    d.save(fig)

    # 4 data and approach
    data = s["data"]
    fig = d.slide("Day-ahead features, one global quantile model", "Data and approach")
    d.bullets(fig, [
        f"Feeder load survey, {data['window'][0][:10]} to {data['window'][1][:10]}, joined to the feeder master "
        f"hierarchy. {fmt(data['share_filled'])}% of blocks filled; {fmt(data['share_zero_load_flagged'], 2)}% zero-load "
        "blocks treated as outages, meter spikes removed.",
        "Features known the day before only: the same block 1, 2, 3, 7 and 14 days back, last week's block average and spread, "
        "yesterday's profile, 7-day vs 28-day trend, calendar, Odisha holidays and festivals.",
        "LightGBM, one model for all feeders; each feeder scaled by its own 28-day average. Three quantile models "
        "give P10, P50 and P90; the range is calibrated on held-back days to hold 80% of actual readings.",
        f"Train {data['train'][0]} to {data['train'][1]}; test {data['validation'][0]} to {data['validation'][1]}, "
        "forecasting one day ahead with no look-ahead. Baseline: the same block one week earlier.",
    ], width=100, size=14, gap=0.085)
    d.save(fig)

    # 5 results headline
    fig = d.slide(f"{fmt(o['wape_improvement_pct'])}% lower error than the baseline", "Held-out results")
    d.stat(fig, 0.05, 0.66, f"{fmt(o['model_wape'], 2)}%", f"GridCast WAPE (baseline {fmt(o['baseline_wape'], 2)}%)")
    d.stat(fig, 0.05, 0.505, f"{fmt(pk['model_wape'], 2)}%", f"peak-hour WAPE {pk['window']} (baseline {fmt(pk['baseline_wape'], 2)}%)")
    d.stat(fig, 0.05, 0.35, f"{fmt(cov)}%", "actual load inside the P10 to P90 range (target 80%)")
    d.stat(fig, 0.05, 0.195, f"{fmt(pf['share_where_model_beats_baseline_pct'])}%",
           f"of {pf['feeders_scored']:,} feeders where GridCast beats the baseline")
    d.image(fig, res / "01_wape_model_vs_baseline.png", [0.42, 0.08, 0.55, 0.7])
    d.save(fig)

    # 6 results in depth
    fig = d.slide("Better at every hour and every level of the grid", "Results in depth")
    d.image(fig, res / "02_wape_by_hour.png", [0.03, 0.36, 0.47, 0.42])
    d.image(fig, res / "04_per_feeder_wape_distribution.png", [0.51, 0.36, 0.47, 0.42])
    rows = [["All feeders", fmt(o["model_wape"], 2), fmt(o["baseline_wape"], 2), fmt(o["wape_improvement_pct"])]]
    for lvl, v in hier.items():
        rows.append([f"{lvl.replace('_', ' ').title()} ({v.get('groups', '')})".replace(" ()", ""),
                     fmt(v["model_wape"], 2), fmt(v["baseline_wape"], 2), fmt(v["wape_improvement_pct"])])
    d.table(fig, [0.12, 0.07, 0.76, 0.27], rows[:6], ["Level", "GridCast WAPE %", "Baseline WAPE %", "Lower by %"])
    d.save(fig)

    # 7 prototype
    fig = d.slide("Prototype: the control-room view", "Prototype")
    shot_dir = ROOT / "docs" / "screenshots"
    preferred = [shot_dir / n for n in ("1_schedule_circle.png", "3_schedule_feeder.png")]
    shots = [p for p in preferred if p.exists()] or sorted(shot_dir.glob("*.png"))[:2]
    if shots:
        for i, p in enumerate(shots):
            d.image(fig, p, [0.03 + i * 0.49, 0.1, 0.46, 0.66])
    else:
        d.image(fig, res / "06_system_total_week.png", [0.05, 0.1, 0.55, 0.66])
        d.bullets(fig, ["Add dashboard screenshots (synthetic mode) to docs/screenshots/ and rebuild."], x=0.63, y=0.6, width=35)
    fig.text(0.05, 0.075, "Screens show made-up feeders; results charts show aggregates only.", color=MUTED, fontsize=10)
    d.save(fig)

    # 8 impact
    fig = d.slide(f"About ₹{fmt(saving_cr)} crore a year in avoided deviation charges", "Impact")
    d.stat(fig, 0.05, 0.62, f"₹{fmt(saving_cr)} Cr", "deviation charges avoided per year")
    d.stat(fig, 0.05, 0.44, f"{saving_mwh:,.0f} MWh", "less deviation energy per year")
    d.stat(fig, 0.05, 0.26, "~40 h", "of planner time saved each week")
    d.bullets(fig, [
        f"Assumptions: {FEEDERS:,} feeders × {DEVIATION_MWH} MWh deviation per feeder-year × {int(DEVIATION_CUT * 100)}% "
        f"avoided × ₹{DSM_RATE:.0f}/kWh.",
        f"The {int(DEVIATION_CUT * 100)}% cut is deliberately cautious: forecast error fell by "
        f"{fmt(o['wape_improvement_pct'])}% on held-out data.",
        "Fewer emergency cuts at the evening peak, and better-timed power purchase.",
    ], x=0.45, y=0.62, width=60, size=14, gap=0.1)
    d.save(fig)

    # 9 business case
    fig = d.slide(f"Payback in about {PAYBACK_MONTHS} months", "Business case")
    d.bullets(fig, [
        f"Who pays: the four Odisha DISCOMs, as a licence of ₹{LICENCE:,} per feeder per year "
        f"(₹{FEEDERS * LICENCE / 1e5:.1f} L a year at full roll-out), under a fraction of the saving.",
        f"Costed MVP ₹{COSTS[0]} L: one circle, overnight batch on a DISCOM server, CSV and dashboard.",
    ], width=110, size=14, gap=0.08, y=0.72)
    cum, rows = 0.0, []
    for i, label in enumerate(["MVP", "Year 1", "Year 2", "Year 3"]):
        cum += REVENUE[i] - COSTS[i]
        rows.append([label, f"{COSTS[i]}", f"{REVENUE[i]}", f"{REVENUE[i] - COSTS[i]:+.1f}", f"{cum:+.1f}"])
    d.table(fig, [0.05, 0.2, 0.6, 0.36], rows, ["Period", "Cost ₹L", "Revenue ₹L", "Net ₹L", "Cumulative ₹L"])
    d.stat(fig, 0.72, 0.6, f"{ROI}%", "3-year ROI")
    d.stat(fig, 0.72, 0.43, f"{IRR}%", "IRR")
    d.stat(fig, 0.72, 0.26, f"~{PAYBACK_MONTHS} months", "payback")
    d.save(fig)

    # 10 adoption
    fig = d.slide("Pilot one circle, then the state", "Utility adoption")
    d.bullets(fig, [
        "Months 0 to 3: pilot in one circle alongside the current method; compare errors and DSM charges weekly.",
        "Months 4 to 9: about 800 feeders across two DISCOMs; integrate the CSV with the scheduling desk.",
        f"Month 10 onwards: all {FEEDERS:,} feeders; monthly retraining and drift alerts.",
        f"Light to run: training took {rt['train_seconds'] / 60:.0f} minutes and forecasting {rt['predict_seconds']:.0f} s "
        "on one ordinary computer; no GPU, no cloud.",
        "Fits the existing day-ahead workflow: officers keep approval; GridCast removes the manual copying.",
    ], width=100)
    d.save(fig)

    # 11 data protection
    fig = d.slide("The data never leaves the utility", "Data protection and responsible AI")
    d.bullets(fig, [
        "Runs on the DISCOM's own servers; no cloud, no third-party AI service sees meter data.",
        "Reports and dashboards for management show aggregates only; per-feeder data stays behind role-based access.",
        "Every forecast carries its likely range and its top three reasons, so officers can see why.",
        "A person approves every schedule. Drift monitoring flags feeders whose error rises, and the model is retrained monthly.",
        "During this hackathon the challenge data stayed on the team's own machine and out of the code repository.",
    ], width=100)
    d.save(fig)

    # 12 roadmap and team
    fig = d.slide("What comes next", "Roadmap and team")
    d.bullets(fig, [
        "Weather forecasts (temperature, rain) as features for summer and monsoon swings.",
        "Rooftop solar netting for feeders with growing solar.",
        "Intraday updates every few hours for the real-time desk.",
    ], width=60, y=0.68)
    fig.text(0.6, 0.68, f"Team {team}", color=ACCENT, fontsize=18, weight="bold")
    y = 0.61
    for m in members:                     # wrap each member line inside the right column
        lines = textwrap.wrap(m, 34)
        for j, ln in enumerate(lines):
            fig.text(0.6, y - j * 0.05, ln, color=INK, fontsize=15)
        y -= 0.05 * len(lines) + 0.03
    if video_url:
        fig.text(0.6, y - 0.03, "Demo video", color=ACCENT, fontsize=13, weight="bold")
        fig.text(0.6, y - 0.09, "▶  Watch on Google Drive (2 min 34 s)" if "drive.google" in video_url
                 else "▶  Watch the demo (2 min 34 s)", color=INK, fontsize=13, url=video_url)
    d.save(fig)
    d.close()
    return d.n


# ---------------------------------------------------------------- technical note
def build_note(s: dict, res: Path, out: Path, team: str, repo_url: str, video_url: str = "") -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    fdir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("DV", str(fdir / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont("DVB", str(fdir / "DejaVuSans-Bold.ttf")))
    body = ParagraphStyle("b", fontName="DV", fontSize=8.6, leading=11.4, spaceAfter=4)
    h1 = ParagraphStyle("h1", fontName="DVB", fontSize=15, leading=18, textColor=colors.HexColor(INK), spaceAfter=2)
    h2 = ParagraphStyle("h2", fontName="DVB", fontSize=10.5, leading=13, textColor=colors.HexColor(ACCENT),
                        spaceBefore=6, spaceAfter=3)
    small = ParagraphStyle("s", parent=body, fontSize=7.6, leading=9.6, textColor=colors.HexColor(MUTED))

    o, pk, ex = s["overall"], s["peak_hours"], s["excluding_zero_load_blocks"]
    iv, pf, rt, data = s["interval_p10_p90"], s["per_feeder"], s["runtime"], s["data"]

    def tbl(rows, widths, align="RIGHT"):
        t = Table(rows, colWidths=widths)
        t.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, -1), "DV", 8), ("FONT", (0, 0), (-1, 0), "DVB", 8),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("ALIGN", (1, 0), (-1, -1), align), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#d9dbe3")),
            ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        return t

    def img(name, width):
        p = res / name
        if not p.exists():
            return Spacer(1, 1)
        ar = mpimg.imread(p).shape
        return Image(str(p), width=width, height=width * ar[0] / ar[1])

    P = lambda t: Paragraph(t, body)  # noqa: E731
    st = []
    st += [Paragraph("GridCast: day-ahead feeder load forecasting for Odisha", h1),
           Paragraph(f"Technical note · Team {team} · Problem 1, Energy Demand Forecasting · Stage 2", small),
           Spacer(1, 6)]

    st += [Paragraph("1. Problem and objective", h2),
           P("Odisha's DISCOMs schedule power a day ahead for each 11 kV feeder in 96 blocks of 15 minutes. "
             "We forecast every feeder's energy for every block of the next day, give a likely range (P10 to P90), and "
             "add feeder forecasts up the network hierarchy. The main metric is WAPE (sum of absolute errors divided by "
             "the sum of actual load); we also report MAE, peak-hour WAPE (18:00 to 22:00), pinball loss and range coverage. "
             "The baseline is the method many schedulers use today: the same block one week earlier.")]

    st += [Paragraph("2. Data and cleaning", h2),
           P(f"We used the feeder load survey ({data['window'][0][:10]} to {data['window'][1][:10]}, {data['feeders']:,} feeders, "
             f"{data['blocks_per_feeder']:,} blocks each) and the feeder master for the substation, division and circle of each feeder. "
             f"Readings are placed on a regular feeder × block grid; {fmt(data['share_filled'])}% of cells hold a reading. "
             f"A reading of exactly zero on a feeder that normally carries load is treated as an outage or load-shedding block "
             f"({fmt(data['share_zero_load_flagged'], 2)}% of blocks): it is left out of training, still scored, and also reported "
             "separately. Readings above five times a feeder's 99.9th percentile are treated as meter errors and removed. "
             "Voltage, current, THD and temperature can be added as lagged daily means through the config."),
           P("The challenge data was processed only on the team's own computer. No data was given to any external AI tool, "
             "and the repository holds code only.")]

    feat_rows = [["Group", "Features (all known by the end of the previous day)"],
                 ["Lags", "same block 1, 2, 3, 7, 14 days back; neighbouring blocks yesterday"],
                 ["Recent level", "7-day mean and spread of the block; yesterday's mean, max, min, coverage, outage share"],
                 ["Trend and size", "7-day vs 28-day mean; log of the feeder's 28-day mean"],
                 ["Calendar", "block, hour, weekday, month, day of year, weekend, fourth Saturday"],
                 ["Holidays", "Odisha public holidays and festivals; days to and since the nearest one"],
                 ["Network", "feeder, substation, division, circle as categories"]]
    st += [Paragraph("3. Method", h2),
           P("<b>One global model.</b> A single LightGBM model learns from all feeders at once, so small or noisy feeders borrow "
             "strength from similar ones and new feeders need only seven days of history. Each feeder's load is divided by its "
             "own mean over the previous 28 days, and training rows are weighted by that scale so the loss matches the original "
             "kWh scale. Predictions are multiplied back."),
           tbl(feat_rows, [3 * cm, 14.8 * cm], align="LEFT"), Spacer(1, 4),
           P("<b>Quantiles and range.</b> Three gradient-boosted models are trained with the quantile loss at 0.1, 0.5 and 0.9. "
             "Fourteen days before the test window are held back to calibrate the width of the P10 to P90 range so it contains "
             f"80% of actual readings (width factor {rt.get('range_width_factor', 1.0)})."),
           P(f"<b>Training.</b> {rt['train_rows']:,} rows are sampled from the training window, 300 trees, learning rate 0.08, "
             "127 leaves, minimum 200 rows per leaf, row and column subsampling 0.8, seed 42."),
           P("<b>Hierarchy and reasons.</b> Feeder forecasts are summed up to substation, division, circle and state, so every level "
             "is consistent. SHAP contributions from the median model give the top three reasons behind each forecast, shown in "
             "plain words in the dashboard.")]

    rows = [["Scope", "GridCast WAPE %", "Baseline WAPE %", "Lower by %"],
            ["All blocks", fmt(o["model_wape"], 2), fmt(o["baseline_wape"], 2), fmt(o["wape_improvement_pct"])],
            [f"Peak hours {pk['window']}", fmt(pk["model_wape"], 2), fmt(pk["baseline_wape"], 2), fmt(pk["wape_improvement_pct"])],
            ["Excluding zero-load blocks", fmt(ex["model_wape"], 2), fmt(ex["baseline_wape"], 2), fmt(ex["wape_improvement_pct"])]]
    for lvl, v in s.get("hierarchy", {}).items():
        rows.append([lvl.replace("_", " ").title(), fmt(v["model_wape"], 2), fmt(v["baseline_wape"], 2),
                     fmt(v["wape_improvement_pct"])])
    for m, v in s.get("by_month", {}).items():
        rows.append([f"Month {m}", fmt(v["model_wape"], 2), fmt(v["baseline_wape"], 2), fmt(v["wape_improvement_pct"])])
    names = ["01_wape_model_vs_baseline.png", "02_wape_by_hour.png", "03_wape_by_month.png",
             "04_per_feeder_wape_distribution.png", "05_feature_importance.png", "06_system_total_week.png"]
    cells = [img(n, 8.7 * cm) for n in names]
    grid = Table([cells[i:i + 2] for i in range(0, 6, 2)], colWidths=[8.9 * cm, 8.9 * cm])
    grid.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    st += [Paragraph("4. Evaluation", h2),
           P(f"We train on {data['train'][0]} to {data['train'][1]} and forecast every day of {data['validation'][0]} to "
             f"{data['validation'][1]} one day ahead, using only information available the evening before. "
             f"{s['rows_scored']:,} feeder-blocks are scored. MAE: {fmt(o['model_mae'], 2)} vs {fmt(o['baseline_mae'], 2)} kWh per block."),
           tbl(rows, [6 * cm, 3.5 * cm, 3.5 * cm, 3 * cm]), Spacer(1, 4),
           P(f"The P10 to P90 range contained the actual value in {fmt(iv['coverage_pct'])}% of blocks (target 80%); pinball loss "
             f"P10 {iv['pinball_p10']}, P50 {iv['pinball_p50']}, P90 {iv['pinball_p90']}. GridCast beat the baseline on "
             f"{fmt(pf['share_where_model_beats_baseline_pct'])}% of {pf['feeders_scored']:,} feeders (median feeder WAPE "
             f"{pf['model_wape_median']} vs {pf['baseline_wape_median']}). Training took {fmt(rt['train_seconds'] / 60)} minutes and "
             f"forecasting {fmt(rt['predict_seconds'])} s on {rt['machine']}."),
           Spacer(1, 4), grid]

    st += [Paragraph("5. Limitations and next steps", h2),
           P("No weather feed was available, so heat waves and heavy rain are caught only through recent lags; adding forecast "
             "temperature is the first next step. Festival dates move each year and the calendar must be updated. New feeders need "
             "seven days of readings. Long outages distort the following week's lags; outage flags reduce but do not remove this. "
             "In deployment we would retrain monthly and alert on feeders whose error rises.")]
    st += [Paragraph("6. Reproducibility", h2),
           P(f"Code: {repo_url} (private), folder p1-demand-forecasting. Put the P1 download in data/ and run "
             "<font face='DV'>run_all.bat</font> (Windows) or <font face='DV'>python run_all.py</font>: it installs the "
             "requirements, detects the column names and date range, runs <font face='DV'>scripts/reproduce.py</font> and "
             "rebuilds this note and the deck. Every number and chart here comes from results/. Seed 42. "
             "<font face='DV'>python scripts/reproduce.py --synthetic</font> runs the same pipeline on made-up data."
             + (f" Demo video: <link href='{video_url}' color='#5350D1'><u>watch it on Google Drive (2 min 34 s)</u></link>."
                if video_url else ""))]

    def footer(c, doc):
        c.setFont("DV", 7)
        c.setFillColor(colors.HexColor(MUTED))
        c.drawString(1.6 * cm, 1 * cm, f"GridCast · Team {team} · Odisha Energy Innovation Hackathon 2027")
        c.drawRightString(A4[0] - 1.6 * cm, 1 * cm, str(doc.page))

    SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.4 * cm,
                      bottomMargin=1.6 * cm, title="GridCast technical note").build(st, onFirstPage=footer, onLaterPages=footer)


def _pages(path: Path) -> int:
    return path.read_bytes().count(b"/Type /Page") - path.read_bytes().count(b"/Type /Pages")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default="submission")
    a = ap.parse_args()
    res = (ROOT / a.results_dir).resolve()
    out = (ROOT / a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    team_cfg = yaml.safe_load((ROOT / "docs" / "team.yaml").read_text())
    s = load(res)
    team = team_cfg.get("team", "git push")
    deck, note = out / "GitPush_P1_Stage2_Deck.pdf", out / "GitPush_P1_Technical_Note.pdf"
    video = (team_cfg.get("video_url") or "").strip()
    n = build_deck(s, res, deck, team, team_cfg.get("members", []), team_cfg.get("criteria", []), video)
    build_note(s, res, note, team, team_cfg.get("repo_url", ""), video)
    print(f"Deck: {deck} ({n} slides, {deck.stat().st_size / 1e6:.1f} MB)")
    print(f"Note: {note} ({_pages(note)} pages, {note.stat().st_size / 1e6:.1f} MB)")
    if _pages(note) > 4:
        print("WARNING: the note is over 4 pages; shorten it before uploading.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
