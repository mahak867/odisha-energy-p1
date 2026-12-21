# GridCast: day-ahead feeder load forecasts for Odisha

Team **git push** · Odisha Energy Innovation Hackathon 2027 · Problem 1, Energy Demand Forecasting

Demo video (2:34, made-up feeders): https://drive.google.com/file/d/1HJYAHN4BmIKERUuDVKnCsmGDhdYHV3g-/view

GridCast forecasts tomorrow's load for every 11 kV feeder in 15-minute blocks. It gives a
likely value (P50) and a likely range (P10 to P90), and sums feeder forecasts up to
substation, division and circle level, so every level of the schedule agrees.

- One global LightGBM model for all feeders, trained as three quantile models.
- Day-ahead features only: the same block 1, 2, 3, 7 and 14 days back, last week's average for the block, yesterday's profile, the feeder's recent trend, calendar, Odisha public holidays and festivals.
- Each feeder's load is scaled by its own 28-day average, so one model serves feeders of very different sizes.
- The P10 to P90 range is calibrated on held-back days to contain about 80% of actual readings.
- Every forecast can show its top three reasons in plain words (SHAP values).

## Data stays out of this repository

The challenge data never enters this repository or any AI tool we don't run ourselves.
`.gitignore` blocks `data/`, CSV, Parquet, Excel and ZIP files, and `outputs/private/`.
The code reads the data from your own disk and writes only aggregate results to `results/`.

## Quick start: one command

Put the Problem 1 download from the portal in a folder called `data` inside this folder. Parquet,
CSV, Excel or a zip all work, in any subfolders (a partitioned download such as
`data/.../train/month=2025-01/part-0.parquet` is read as it is). If the files landed in the repo's
top-level `data` folder instead, `run_all` finds them there. Then:

- **Windows:** double-click `run_all.bat`
- **macOS or Linux:** `python3 run_all.py` (Python 3.10 or newer, after `pip install -r requirements.txt`)

`run_all` sets up a private Python environment (`.venv`), unzips the download, works out the column
names and the date range, writes them to `config/config.local.yaml`, trains and scores the model,
and builds the deck and technical note in `submission/`. Everything stays on your computer. If a
column can't be worked out for sure, it stops and names the line of `config/config.local.yaml` to
fill in; run it again after that.

The last 61 days of the data are held back for scoring; the model trains on everything before.

## Step by step

Python 3.10 or newer. All commands below run from this folder (`cd p1-demand-forecasting`).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Put the P1 files in `data/`.
2. Either run `python run_all.py` once to write `config/config.local.yaml`, or copy `config/config.yaml` there and set the column names under `columns:` and `master:` and the dates under `split:` by hand.
3. Reproduce every number in the technical note:

```bash
python scripts/reproduce.py --config config/config.local.yaml
python scripts/build_submission.py
```

With 3 million sampled training rows this takes roughly 15 to 30 minutes on an 8-core laptop
with 16 GB RAM or more.

Outputs:

| Path | What it holds | Shareable |
|---|---|---|
| `results/summary.json` | all metrics | yes, aggregates only |
| `results/results.md` | the same metrics as a table | yes |
| `results/0*.png` | six charts | yes, no raw records |
| `outputs/private/` | trained model and per-feeder forecasts | no, stays on your machine |

Try the whole pipeline on made-up data first (about 10 minutes, no challenge data needed):

```bash
python scripts/reproduce.py --synthetic
```

Prototype screens for the deck are drawn from the made-up run with `python app/render_views.py`
(they are already in `docs/screenshots/`). The live dashboard is `streamlit run app/dashboard.py -- --synthetic`.

Useful options: `--sample-rows 1000000` for a quicker run, `--retrain-every-days 7` for weekly walk-forward retraining.

## Dashboard

```bash
streamlit run app/dashboard.py -- --synthetic   # made-up feeders: safe to record for the demo video
streamlit run app/dashboard.py                   # your data: never record or share this view
```

It shows tomorrow's schedule for any feeder, substation, division or circle, the likely range,
the reasons behind the peak, a CSV download, and the validation results.

## Tests

Run these before every commit (GitHub Actions is not enabled for this repository):

```bash
pytest -q
```

## Metrics

- **WAPE** (main): total absolute error divided by total actual load, in %.
- **Peak-hour WAPE**: the same for 18:00 to 22:00.
- **MAE** and **pinball loss** for each quantile.
- **Range coverage**: share of actual readings inside P10 to P90 (target 80%).
- **Improvement**: how much lower the model's WAPE is than the baseline's, in %.
- Zero readings on a feeder that normally carries load are treated as outages: they are kept out of training and reported separately.

## Layout

```
config/            settings and Odisha holiday calendar
src/gridcast/      data loading, features, model, scoring, charts, made-up data
scripts/           reproduce.py
app/               Streamlit dashboard
tests/             pytest checks on made-up data
docs/              deck outline and technical note
```
