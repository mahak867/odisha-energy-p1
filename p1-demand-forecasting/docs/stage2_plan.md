# Stage 2 plan: P1 Energy Demand Forecasting (team git push)

Due **22 Dec 2026, 11:59 PM IST**. After that, entries are marked Late and can't be shortlisted.
`{…}` marks a number that comes from `results/summary.json` after you run `python scripts/reproduce.py` on the real data.

## 1. Deck outline (13 slides, PDF, own design, under 15 MB)

The built deck adds slide 2, a map from each judging criterion to its slides, so the slides below are numbered one higher in the PDF.

| # | Slide | What goes on it |
|---|---|---|
| 1 | Title | GridCast · Day-ahead feeder load forecasts for Odisha · Team git push · P1 |
| 2 | The problem and who it affects | DISCOM schedulers forecast 1,435 feeders by hand or from last week's numbers. Errors mean deviation penalties under DSM, costly short-term power purchase, and load shedding at the peak. Users: SLDC and DISCOM control rooms, power procurement teams. |
| 3 | Our solution | One global model forecasts every feeder for every 15-minute block of tomorrow, with a likely range. Forecasts add up to substation, division and circle. Plain-language reasons for every peak. |
| 4 | Data and approach | Feeder load survey Oct 2025 to Sep 2026, feeder master hierarchy. Cleaning (outage zeros, meter spikes). Day-ahead features only (lags 1 to 14 days, weekly block average, yesterday's profile, trend, calendar, Odisha festivals). LightGBM quantile models P10/P50/P90, load scaled per feeder. Train Oct 2025 to Jul 2026, test Aug to Sep 2026, no leakage. |
| 5 | Results vs baseline | Chart 01. WAPE {model}% vs {baseline}% for "same block last week", {improvement}% lower. Peak-hour WAPE {peak_model}% vs {peak_base}%. Range coverage {coverage}%. |
| 6 | Results in depth | Charts 02 (by hour) and 04 (per-feeder spread): beats baseline on {share}% of feeders. Hierarchy table: substation, division, circle, state. |
| 7 | Prototype | Dashboard screenshots taken in synthetic mode only: schedule with range, roll-up picker, peak reasons, CSV export. |
| 8 | Impact | Deviation energy cut, using the assumptions from Stage 1 updated with the measured error cut: 1,435 feeders × 150 MWh deviation per feeder-year × {measured cut}% × ₹4/kWh. Planner time saved, about 40 h/week. All assumptions listed in small print. |
| 9 | Business case | Who pays: DISCOMs (TPCODL, TPSODL, TPWODL, TPNODL) per-feeder licence ₹4,000/yr. MVP cost ₹3 L. 3-year cash flow: costs ₹14 L / ₹20 L / ₹26 L, revenue ₹0 / ₹12 L / ₹32 L / ₹57.4 L. ROI 61%, IRR 154%, payback about 20 months. Recompute if the measured cut changes the saving. |
| 10 | Utility adoption | Pilot one circle for 3 months, then about 800 feeders, then all. Fits the existing day-ahead scheduling workflow: CSV in the format schedulers already use, runs on a DISCOM server overnight. Officers review and approve, GridCast advises. |
| 11 | Data protection and responsible AI | Runs on the utility's own servers, no data leaves. Only aggregates in reports. Role-based access. Explainable reasons for every forecast. Human approval. Drift monitoring and monthly retraining. |
| 12 | Roadmap and team | Weather feed, DER/solar netting, intraday updates. Team git push members and roles. |

Scoring weights from the Stage 1 Applicant Guide: impact, scalability and commercial 30; technical performance 20; problem understanding 15; innovation 15; economic viability and adoption 15; security and responsible AI 5. Check the Stage 2 Submission Guide on the portal for the six Stage 2 criteria.

**Team name:** the portal says *git push*, but the Stage 1 decks say *GridSense*. Use *git push* everywhere, and keep GridCast as the product name.

## 2. Technical note (4 pages, PDF)

1. **Problem and objective** (½ page): day-ahead, 15-minute, every feeder, with a range; WAPE as the main metric.
2. **Data and cleaning** (½ page): files used, row counts, coverage, how outage zeros and spikes are handled, missing data share.
3. **Method** (1 page): features table, why one global model, per-feeder scaling with weights, quantile models, range calibration, bottom-up roll-up, SHAP reasons.
4. **Evaluation** (1¼ pages): split dates, baseline, the results.md table, charts 01, 02, 04, hierarchy table, by-month table, runtime.
5. **Limitations and next steps** (½ page): no weather feed, festival dates shift each year, new feeders need 7 days of history, drift monitoring.
6. **Reproducibility** (¼ page): repo link, `python scripts/reproduce.py`, seed 42, package versions.

## 3. Demo video (under 3 minutes, no raw data on screen)

Record the dashboard in synthetic mode only (`streamlit run app/dashboard.py -- --synthetic`). The demo banner says the feeders are made up.

| Time | Shot | Voice-over |
|---|---|---|
| 0:00–0:20 | Title slide | The problem: day-ahead scheduling for 1,435 feeders. |
| 0:20–0:50 | Terminal: `python scripts/reproduce.py --synthetic` finishing | One command trains and scores the model. On the real data it beat the baseline by {improvement}%. |
| 0:50–1:50 | Dashboard, Tomorrow's schedule tab | Pick a circle, then a division, then one feeder. Show the range, the peak and its reasons, download the CSV. |
| 1:50–2:30 | Validation results tab | Real-data charts (aggregates only): WAPE vs baseline, by hour, per-feeder spread. |
| 2:30–3:00 | Adoption slide | Pilot plan, runs on the DISCOM's own servers, officer approves. |

To put the real-data charts in the Validation tab without showing raw data, copy your real `results/` charts over `results/synthetic/` before recording. They hold only aggregates.

Upload as YouTube unlisted, Drive or Loom, set to "anyone with the link can view".

## 4. Portal uploads

| Card | Slot | What to upload |
|---|---|---|
| Stage 2 final submission | Deck: your main problem | `GitPush_P1_Stage2_Deck.pdf` (13 slides, under 15 MB) |
| Stage 2 final submission | Demo video | The video link (viewable by anyone with it) |
| Stage 2 final submission | Technical note | `GitPush_P1_Technical_Note.pdf` (4 pages at most) |
| Stage 2: GitHub repository link | Repository | https://github.com/mahak867/odisha-energy-p1 (P1 is in `p1-demand-forecasting/`). Code only. Don't push after 23 Dec, and keep it unchanged until 9 Jan. |

Leave every "Deck: Problem N" slot empty, including Problem 1, since the P1 deck goes in "Deck: your main problem". P3 and P6 get no deck and won't be judged.

## 5. Your steps on the laptop (about 1 hour)

1. Clone the repo, `cd p1-demand-forecasting`, then `pip install -r requirements.txt`.
2. Download the P1 files into `data/p1/` and set the column names in `config/config.yaml`.
3. Run `python scripts/reproduce.py`.
4. Run `streamlit run app/dashboard.py -- --synthetic` and save two screenshots (schedule tab, results tab) as PNGs in `docs/screenshots/`. Add teammates to `docs/team.yaml`.
5. Run `python scripts/build_submission.py`. It writes `submission/GitPush_P1_Stage2_Deck.pdf` (13 slides) and `submission/GitPush_P1_Technical_Note.pdf` with your real numbers. Check both before uploading.
6. Record the video (section 3) and upload everything (section 4).

If you want me to check the numbers, send only `results/summary.json`, `results/results.md` and the `results/*.png` charts. Never send the data or anything in `outputs/private/`.
