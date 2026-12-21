"""Load and validate the YAML configuration."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict[str, Any]:
    path = Path(path) if path else ROOT / "config" / "config.yaml"
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if overrides:
        cfg = deep_update(cfg, overrides)
    _validate(cfg)
    return cfg


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def _validate(cfg: dict) -> None:
    cols = cfg["columns"]
    if not cols.get("timestamp") and not (cols.get("date") and cols.get("block")):
        raise ValueError("config: set columns.timestamp, or both columns.date and columns.block")
    for key in ("feeder_id", "load"):
        if not cols.get(key):
            raise ValueError(f"config: columns.{key} is required")
    if 1440 % int(cfg["time"]["interval_minutes"]):
        raise ValueError("config: time.interval_minutes must divide a day")


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p
