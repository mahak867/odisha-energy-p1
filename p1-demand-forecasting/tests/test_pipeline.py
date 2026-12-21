"""Fast end-to-end checks on a tiny made-up dataset (no challenge data)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridcast.config import load_config  # noqa: E402
from gridcast.data import load_panel  # noqa: E402
from gridcast.metrics import coverage, improvement, pinball, wape  # noqa: E402
from gridcast.pipeline import run  # noqa: E402
from gridcast.synthetic import write_synthetic  # noqa: E402


def test_metrics():
    y = np.array([10.0, 20.0, 30.0])
    assert wape(y, y) == 0
    assert wape(y, y * 1.1) == pytest.approx(10.0)
    assert coverage(y, y - 1, y + 1) == pytest.approx(100.0)
    assert pinball(y, y, 0.5) == 0
    assert improvement(8.0, 10.0) == pytest.approx(20.0)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("syn")
    write_synthetic(d, n_feeders=8, start="2026-05-01", end="2026-09-30")
    over = {
        "data": {"load_files": str(d / "feeder_load_survey_*.csv"), "master_file": str(d / "feeder_master.csv")},
        "columns": {"feeder_id": "feeder_id", "timestamp": "timestamp", "load": "kwh", "date": None, "block": None, "aux": {}},
        "master": {"feeder_id": "feeder_id", "levels": ["substation", "division", "circle"], "categorical": ["feeder_type"]},
        "split": {"train_start": "2026-05-01", "train_end": "2026-08-31", "val_start": "2026-09-01", "val_end": "2026-09-30"},
        "model": {"train_sample_rows": 60_000, "calibration_days": 7, "lightgbm": {"n_estimators": 40, "num_leaves": 31}},
    }
    return load_config(None, over), d


def test_panel_shape(tiny):
    cfg, _ = tiny
    p = load_panel(cfg, verbose=False)
    assert len(p.feeders) == 8
    assert p.per_day == 96
    assert p.y.shape == (8, p.n_blocks)


def test_run_writes_only_aggregates(tiny, tmp_path):
    cfg, _ = tiny
    p = load_panel(cfg, verbose=False)
    res, priv = tmp_path / "results", tmp_path / "private"
    s = run(p, cfg, results_dir=res, private_dir=priv, verbose=False)
    assert s["overall"]["model_wape"] < s["overall"]["baseline_wape"]
    assert 50 <= s["interval_p10_p90"]["coverage_pct"] <= 100
    saved = json.loads((res / "summary.json").read_text())
    text = json.dumps(saved)
    for fid in p.feeders:  # no feeder ids leak into shareable results
        assert str(fid) not in text
    assert not list(res.glob("*.csv")) and not list(res.glob("*.npz"))
    assert (priv / "model.pkl").exists()
