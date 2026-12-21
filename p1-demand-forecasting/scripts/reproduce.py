"""Reproduce every number in the technical note.

    python scripts/reproduce.py                  # challenge data, paths and columns from config/config.yaml
    python scripts/reproduce.py --synthetic      # made-up data, to try the pipeline without the challenge data

Writes aggregate results to results/ (summary.json, results.md, charts). Per-feeder
forecasts and the trained model go to outputs/private/, which git ignores.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridcast.config import load_config, resolve  # noqa: E402
from gridcast.data import load_panel  # noqa: E402
from gridcast.pipeline import run  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--synthetic", action="store_true", help="use made-up data instead of the challenge data")
    ap.add_argument("--feeders", type=int, default=120, help="number of made-up feeders (--synthetic only)")
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--sample-rows", type=int, default=None, help="override model.train_sample_rows")
    ap.add_argument("--retrain-every-days", type=int, default=None, help="walk-forward retraining interval")
    args = ap.parse_args()

    overrides: dict = {}
    results_dir = args.results_dir
    private_dir = None
    if args.synthetic:
        from gridcast.synthetic import write_synthetic
        import pandas as pd

        cfg0 = load_config(args.config)
        hol = pd.read_csv(resolve(cfg0["time"]["holidays_file"]))["date"].tolist()
        syn = ROOT / "cache" / "synthetic"
        if not (syn / "feeder_master.csv").exists():
            print("Writing made-up data to cache/synthetic ...")
            write_synthetic(syn, n_feeders=args.feeders, holidays=hol)
        overrides = {
            "data": {"load_files": str(syn / "feeder_load_survey_*.csv"), "master_file": str(syn / "feeder_master.csv")},
            "columns": {"feeder_id": "feeder_id", "timestamp": "timestamp", "load": "kwh",
                        "date": None, "block": None, "aux": {}},
            "master": {"feeder_id": "feeder_id", "levels": ["substation", "division", "circle"],
                       "categorical": ["feeder_type"]},
            "model": {"train_sample_rows": 1_500_000},
        }
        results_dir = results_dir or "results/synthetic"
        private_dir = "outputs/private/synthetic"
    if args.sample_rows is not None:
        overrides.setdefault("model", {})["train_sample_rows"] = args.sample_rows
    if args.retrain_every_days is not None:
        overrides.setdefault("split", {})["retrain_every_days"] = args.retrain_every_days

    cfg = load_config(args.config, overrides)
    results_dir = results_dir or cfg["output"]["results_dir"]
    private_dir = private_dir or cfg["output"]["private_dir"]

    t0 = time.perf_counter()
    print("Loading load survey ...")
    panel = load_panel(cfg)
    print("Training and scoring ...")
    s = run(panel, cfg, results_dir=results_dir, private_dir=private_dir)
    o, pk = s["overall"], s["peak_hours"]
    print("\nValidation results (aggregate):")
    print(f"  WAPE   GridCast {o['model_wape']:.2f}%  vs baseline {o['baseline_wape']:.2f}%  "
          f"({o['wape_improvement_pct']:.1f}% lower)")
    print(f"  Peak   GridCast {pk['model_wape']:.2f}%  vs baseline {pk['baseline_wape']:.2f}%")
    print(f"  P10-P90 coverage {s['interval_p10_p90']['coverage_pct']:.1f}% (target 80%)")
    print(f"  Done in {time.perf_counter() - t0:.0f} s. Results in {resolve(results_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
