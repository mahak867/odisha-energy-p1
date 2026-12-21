"""Read the feeder load survey into a dense feeder x time panel.

The year of 15-minute data (~1,435 feeders x 35,040 blocks) fits in a float32 matrix of
about 200 MB, which makes lags, rolling means and roll-ups simple array operations.
Everything here runs locally; no data leaves the machine.
"""
from __future__ import annotations

import glob
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import resolve


@dataclass
class Panel:
    feeders: np.ndarray                 # feeder ids, in row order
    start: pd.Timestamp                 # timestamp of column 0
    interval_minutes: int
    y: np.ndarray                       # (n_feeders, n_blocks) float32, NaN = missing
    outage: np.ndarray                  # (n_feeders, n_blocks) bool, zero reading on a live feeder
    aux_daily: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (n_feeders, n_days)
    master: pd.DataFrame | None = None  # one row per feeder, same order as `feeders`

    @property
    def per_day(self) -> int:
        return 1440 // self.interval_minutes

    @property
    def n_blocks(self) -> int:
        return self.y.shape[1]

    @property
    def n_days(self) -> int:
        return self.n_blocks // self.per_day

    def times(self) -> pd.DatetimeIndex:
        return pd.date_range(self.start, periods=self.n_blocks, freq=f"{self.interval_minutes}min")

    def block_of(self, ts) -> int:
        return int((pd.Timestamp(ts) - self.start) / pd.Timedelta(minutes=self.interval_minutes))


def _files(pattern) -> list[str]:
    if isinstance(pattern, (list, tuple)):
        return sorted({f for p in pattern for f in _files(p)})
    path = resolve(pattern)
    found = sorted(glob.glob(str(path)))
    if not found and not any(ch in pattern for ch in "*?["):
        found = sorted(glob.glob(str(path) + "*"))
    return [f for f in found if Path(f).is_file()]


def partition_values(path) -> dict[str, str]:
    """Hive-style folder names (e.g. .../month=2025-01/part-0.parquet) hold column values."""
    out = {}
    for part in Path(path).parts[:-1]:
        if "=" in part:
            k, _, v = part.partition("=")
            if k and v:
                out[k] = v
    return out


def _read_chunks(path: str, usecols: list[str], chunk_rows: int):
    """Yield chunks with just `usecols`, from Parquet or CSV; columns that live only in
    the folder names of a partitioned dataset are filled from the path."""
    path = str(path)
    parts = partition_values(path)
    low = path.lower()
    if low.endswith((".parquet", ".pq")):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        have = set(pf.schema_arrow.names)
        cols = [c for c in usecols if c in have]
        missing = [c for c in usecols if c not in have and c not in parts]
        if missing:
            raise KeyError(f"{Path(path).name} has no column(s) {missing}")
        for batch in pf.iter_batches(batch_size=chunk_rows, columns=cols):
            df = batch.to_pandas()
            for c in usecols:
                if c not in df.columns:
                    df[c] = parts[c]
            yield df[usecols]
    else:
        head = pd.read_csv(path, nrows=0).columns
        cols = [c for c in usecols if c in head]
        for df in pd.read_csv(path, usecols=cols, chunksize=chunk_rows, low_memory=False):
            for c in usecols:
                if c not in df.columns:
                    df[c] = parts.get(c)
            yield df[usecols]


def naive_local(t: pd.Series, tz: str = "Asia/Kolkata") -> pd.Series:
    """Timezone-aware times become plain local (IST) times, so they compare with the config dates."""
    if getattr(t.dt, "tz", None) is not None:
        return t.dt.tz_convert(tz).dt.tz_localize(None)
    return t


def to_times(s: pd.Series) -> pd.Series:
    t = pd.to_datetime(s, errors="coerce", cache=True)
    if t.dtype == object:          # mixed offsets: parse as UTC, then to IST
        t = pd.to_datetime(s, errors="coerce", cache=True, utc=True)
    return naive_local(t)


def _timestamps(chunk: pd.DataFrame, cols: dict, interval: int) -> pd.Series:
    if cols.get("timestamp"):
        t = to_times(chunk[cols["timestamp"]])
        if cols.get("timestamp_is_end"):      # stamped at the end of the interval: move to its start
            t = t - pd.Timedelta(minutes=interval)
        return t
    day = to_times(chunk[cols["date"]]).dt.normalize()
    blk = pd.to_numeric(chunk[cols["block"]], errors="coerce") - int(cols.get("block_base", 1))
    return day + pd.to_timedelta(blk * interval, unit="min")


def grid_window(cfg: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    sp = cfg["split"]
    start = pd.Timestamp(sp["train_start"]).normalize()
    last = max(pd.Timestamp(sp["val_end"]), pd.Timestamp(sp.get("test_end") or sp["val_end"]))
    end = last.normalize() + pd.Timedelta(days=1)          # exclusive
    return start, end


def load_panel(cfg: dict, verbose: bool = True) -> Panel:
    cols = cfg["columns"]
    interval = int(cfg["time"]["interval_minutes"])
    start, end = grid_window(cfg)
    n_blocks = int((end - start) / pd.Timedelta(minutes=interval))
    per_day = 1440 // interval

    aux_cols = {k: v for k, v in (cols.get("aux") or {}).items() if v}
    usecols = [cols["feeder_id"], cols["load"], *aux_cols.values()]
    usecols += [cols["timestamp"]] if cols.get("timestamp") else [cols["date"], cols["block"]]

    files = _files(cfg["data"]["load_files"])
    if not files:
        raise FileNotFoundError(f"No load files match {cfg['data']['load_files']!r}")

    fid_index: dict = {}
    parts_f, parts_t, parts_v = [], [], []
    parts_aux: dict[str, list] = {k: [] for k in aux_cols}
    n_rows = n_kept = 0
    for path in files:
        for chunk in _read_chunks(path, usecols, int(cfg["data"].get("chunk_rows", 2_000_000))):
            n_rows += len(chunk)
            ts = _timestamps(chunk, cols, interval)
            slot = ((ts - start) / pd.Timedelta(minutes=interval)).to_numpy()
            ok = np.isfinite(slot)
            slot = np.where(ok, slot, -1).astype(np.int64)
            ok &= (slot >= 0) & (slot < n_blocks)
            ids = chunk[cols["feeder_id"]].astype(str).to_numpy()
            codes = np.fromiter((fid_index.setdefault(i, len(fid_index)) for i in ids), dtype=np.int32, count=len(ids))
            val = pd.to_numeric(chunk[cols["load"]], errors="coerce").to_numpy(np.float32)
            parts_f.append(codes[ok]); parts_t.append(slot[ok].astype(np.int32)); parts_v.append(val[ok])
            for name, col in aux_cols.items():
                parts_aux[name].append(pd.to_numeric(chunk[col], errors="coerce").to_numpy(np.float32)[ok])
            n_kept += int(ok.sum())
        if verbose:
            print(f"  read {Path(path).name}: {n_rows:,} rows so far, {n_kept:,} inside the window")

    if n_kept < 0.5 * max(n_rows, 1):
        print(f"  warning: only {n_kept:,} of {n_rows:,} rows fall inside {start:%Y-%m-%d} to {end:%Y-%m-%d}; "
              "check split dates in the config")
    if n_kept == 0:
        raise ValueError("No readings fall inside the configured date window (config: split)")
    feeders = np.array(list(fid_index.keys()))
    f = np.concatenate(parts_f); t = np.concatenate(parts_t); v = np.concatenate(parts_v)
    y = np.full((len(feeders), n_blocks), np.nan, dtype=np.float32)
    y[f, t] = v

    aux_daily = {}
    n_days = n_blocks // per_day
    for name in aux_cols:
        a = np.concatenate(parts_aux[name])
        good = np.isfinite(a)
        s = np.zeros((len(feeders), n_days), np.float64); c = np.zeros_like(s)
        np.add.at(s, (f[good], t[good] // per_day), a[good])
        np.add.at(c, (f[good], t[good] // per_day), 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            aux_daily[name] = (s / c).astype(np.float32)

    y, outage = clean(y, cfg)
    master = load_master(cfg, feeders)
    if verbose:
        cover = np.isfinite(y).mean()
        print(f"  panel: {len(feeders):,} feeders x {n_blocks:,} blocks, {cover:.1%} filled, "
              f"{outage.mean():.2%} zero-load blocks flagged")
    return Panel(feeders, start, interval, y, outage, aux_daily, master)


def clean(y: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    cl = cfg.get("cleaning", {})
    y = y.copy()
    with np.errstate(invalid="ignore"):
        hi = np.nanpercentile(np.abs(y), 99.9, axis=1)
        factor = float(cl.get("spike_factor", 5.0))
        spikes = np.abs(y) > (factor * hi)[:, None]
    y[spikes] = np.nan
    if cl.get("zero_as_outage", True):
        med = np.nanmedian(y, axis=1)
        outage = (y == 0) & (med > 0)[:, None]
    else:
        outage = np.zeros_like(y, dtype=bool)
    return y, outage


def load_master(cfg: dict, feeders: np.ndarray) -> pd.DataFrame:
    m = cfg.get("master") or {}
    pattern = cfg["data"].get("master_file")
    base = pd.DataFrame({"feeder_id": feeders})
    if not pattern:
        return base
    files = _files(pattern)
    if not files:
        print(f"  warning: no master file matches {pattern!r}; continuing without hierarchy")
        return base
    path = files[0]
    df = pd.read_parquet(path) if path.lower().endswith((".parquet", ".pq")) else pd.read_csv(path, low_memory=False)
    for k, v in partition_values(path).items():
        if k not in df.columns:
            df[k] = v
    key = m.get("feeder_id", "feeder_id")
    keep = [c for c in [*m.get("levels", []), *m.get("categorical", [])] if c in df.columns]
    df = df[[key, *keep]].copy()
    df[key] = df[key].astype(str)
    df = df.drop_duplicates(key).rename(columns={key: "feeder_id"})
    return base.merge(df, on="feeder_id", how="left")
