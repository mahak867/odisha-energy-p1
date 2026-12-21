"""One command from the challenge download to the final deck and technical note.

    Windows:        run_all.bat          (double-click, or type it in a terminal here)
    macOS / Linux:  python3 run_all.py

What it does, all on this computer and nothing sent anywhere:
  1. unzips anything in data/ and finds the feeder load files and the feeder master,
  2. works out the column names and the date range, and writes config/config.local.yaml,
  3. runs scripts/reproduce.py (train, score the held-back months, write aggregate results),
  4. runs scripts/build_submission.py, which writes the PDFs to submission/.

If a column can't be worked out for sure, it stops and tells you which line of
config/config.local.yaml to fill in; run it again after that and it keeps your edit.
"""
from __future__ import annotations

import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "data"
LOCAL_CFG = ROOT / "config" / "config.local.yaml"
TABULAR = (".csv", ".parquet", ".pq", ".xlsx", ".xls")
SKIP_DIRS = {"_converted", ".venv", "venv", "__pycache__", ".git", "samples", "sample"}
SAMPLE_ROWS = 20000


def say(msg=""):
    print(msg, flush=True)


def stop(msg):
    say()
    say("STOPPED: " + msg)
    sys.exit(1)


# ---------------------------------------------------------------- files

def unzip_all():
    for z in sorted(DATA.rglob("*.zip")):
        dest = DATA / "_unzipped" / z.stem
        if dest.exists():
            continue
        say(f"  unzipping {z.name}")
        with zipfile.ZipFile(z) as zf:
            for m in zf.infolist():
                target = (dest / m.filename).resolve()
                if not str(target).startswith(str(dest.resolve())):
                    continue          # skip unsafe paths
                zf.extract(m, dest)


def tabular_files(folder=None):
    """Every CSV, Parquet or Excel file under data/, in any subfolder (a partitioned
    Parquet download keeps its folders, e.g. data/p1/train/part-0.parquet)."""
    out = []
    for p in sorted((folder or DATA).rglob("*")):
        if (p.is_file() and p.suffix.lower() in TABULAR and not SKIP_DIRS & set(p.parts)
                and not p.name.startswith(("~$", "."))):
            out.append(p)
    return out


def choose_data_folder():
    """Use p1-demand-forecasting/data; if that is empty but the repo's top-level data/
    has the files (the download was run one folder up), use that one instead."""
    global DATA
    if tabular_files(DATA) or any(DATA.rglob("*.zip")):
        return
    alt = ROOT.parent / "data"
    if alt.is_dir() and (tabular_files(alt) or any(alt.rglob("*.zip"))):
        say(f"  {DATA} is empty, so using {alt}")
        DATA = alt


def read_sample(path: Path, nrows=SAMPLE_ROWS):
    import pandas as pd
    from gridcast.data import partition_values
    s = path.suffix.lower()
    if s in (".parquet", ".pq"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        df = next(pf.iter_batches(batch_size=nrows), None)
        df = df.to_pandas() if df is not None else pf.schema_arrow.empty_table().to_pandas()
    elif s in (".xlsx", ".xls"):
        df = pd.read_excel(path, nrows=nrows)
    else:
        df = pd.read_csv(path, nrows=nrows, low_memory=False)
    for k, v in partition_values(path).items():     # hive folders like month=2025-01
        if k not in df.columns:
            df[k] = v
    return df


def to_parquet(path: Path) -> Path:
    """Excel can't be read in chunks, so convert it once to Parquet (kept in data/, never committed)."""
    import pandas as pd
    out = DATA / "_converted" / (path.stem + ".parquet")
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        say(f"  converting {path.name} to Parquet (one time)")
        pd.read_excel(path).to_parquet(out, index=False)
    return out


# ---------------------------------------------------------------- column detection

def norm(c: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_")


PATTERNS = {
    "feeder_id": [r"^feeder(_id|_code|_no|_number)?$", r"^(fdr|feeder)_?(id|code|no)$", r"feeder.*(id|code|no)$", r"^feeder",
                  r"^meter_?(code|id|no|number|serial)$", r"^meter"],
    "timestamp": [r"^(timestamp|datetime|date_time|time_stamp|reading_time|reading_datetime)$",
                  r"(start|end|reading|meter|interval|block)_?(time|timestamp|datetime)$", r"timestamp|datetime",
                  r"(^|_)(ts|dt|time)$", r"_at$"],
    "date": [r"^(date|reading_date|day|survey_date|load_date)$", r"date$"],
    "block": [r"^(block|block_no|block_number|time_block|blk|slot|slot_no|interval_no|block_id)$", r"block|slot"],
    "load": [r"^(target|y|label)$", r"^(kwh|energy_kwh|load_kwh|consumption_kwh|kwh_import|import_kwh)$", r"kwh",
             r"^(load|energy|consumption|demand)(_mw|_kw|_kwh|_mwh)?$", r"^(load|demand)",
             r"load|energy|consumption|demand", r"active_power|^(mw|kw)$|(^|_)(mw|kw|mwh)$", r"power"],
    "voltage": [r"volt|^v(_avg|_mean)?$"],
    "current": [r"current|amp|^i(_avg|_mean)?$"],
    "thd": [r"thd|harmonic"],
    "temperature": [r"temp"],
}
LEVELS = [("substation", r"sub_?station|^ss(_name|_id|_code)?$"), ("subdivision", r"sub_?div"),
          ("division", r"^(division|div)(_name|_code|_id)?$"), ("circle", r"circle"), ("zone", r"^zone")]
CATEGORICAL = [r"discom|utility|company", r"feeder_?type|feeder_?category|^category$|^type$", r"kv|voltage_?level"]


def pick(cols, role, df=None, check=None):
    """Best column for a role: earliest pattern wins; two columns at the same level is ambiguous."""
    for pat in PATTERNS[role]:
        hits = [c for c in cols if re.search(pat, norm(c))]
        if check is not None and df is not None:
            hits = [c for c in hits if check(df[c])]
        if len(hits) > 1 and role == "load":
            real = [c for c in hits if not re.search(r"kva|kvar|reactive|apparent|forecast|pred|lag|_prev|rolling|mean|avg|max|min|std"
                                                    r"|export|(^|_)(e|exp)$", norm(c))]
            if len(real) == 1:
                return real[0], None
        if len(hits) == 1:
            return hits[0], None
        if len(hits) > 1:
            return None, hits
    return None, None


def numeric_ok(s):
    import pandas as pd
    return pd.to_numeric(s, errors="coerce").notna().mean() > 0.5


def time_ok(s):
    import pandas as pd
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.notna().mean() > 0.9
    if pd.api.types.is_numeric_dtype(s):
        return False
    return pd.to_datetime(s, errors="coerce", utc=True).notna().mean() > 0.9


def detect_load(df):
    cols = [c for c in df.columns]
    found, notes = {}, []
    fid, amb = pick(cols, "feeder_id")
    if amb:
        notes.append(f"feeder_id could be any of {amb}")
    found["feeder_id"] = fid
    ts, amb_ts = pick(cols, "timestamp", df, time_ok)
    if not ts and not amb_ts:
        # No telling name: a single column stored as a date-time (with a time of day) is the timestamp.
        import pandas as pd
        dt = [c for c in cols if pd.api.types.is_datetime64_any_dtype(df[c])
              and (df[c].dropna().dt.hour.nunique() > 1 or df[c].dropna().dt.minute.nunique() > 1)]
        if len(dt) == 1:
            ts = dt[0]
    if ts:
        found["timestamp"] = ts
    else:
        d, amb_d = pick(cols, "date", df, time_ok)
        b, amb_b = pick([c for c in cols if c != fid], "block", df, numeric_ok)
        if d and b:
            found["date"], found["block"] = d, b
        elif amb_ts or amb_d or amb_b:
            notes.append(f"time column unclear among {amb_ts or amb_d or amb_b}")
    rest = [c for c in cols if c not in found.values()]
    ld, amb = pick(rest, "load", df, numeric_ok)
    if amb:
        notes.append(f"load could be any of {amb}")
    found["load"] = ld
    for k in ("voltage", "current", "thd", "temperature"):
        c, _ = pick([c for c in rest if c != ld], k, df, numeric_ok)
        found[k] = c
    return found, notes


def looks_15_min(df, found):
    import pandas as pd
    if found.get("timestamp"):
        from gridcast.data import to_times
        t = to_times(df[found["timestamp"]])
        g = pd.DataFrame({"f": df[found["feeder_id"]], "t": t}).dropna().sort_values(["f", "t"])
        d = g.groupby("f")["t"].diff().dropna()
        if d.empty:
            return None
        return int(round(d.median().total_seconds() / 60))
    b = pd.to_numeric(df[found["block"]], errors="coerce")
    return int(round(1440 / (b.max() - b.min() + 1))) if b.notna().any() else None


def detect_master(df, key=None):
    cols = list(df.columns)
    fid = key if key in cols else pick(cols, "feeder_id")[0]
    if not fid:
        return None
    levels = []
    for name, pat in LEVELS:
        hits = [c for c in cols if re.search(pat, norm(c)) and c != fid and c not in levels]
        if hits:
            levels.append(sorted(hits, key=lambda c: ("name" not in norm(c), len(c)))[0])
    if not levels:
        return None
    cats = []
    for pat in CATEGORICAL:
        hits = [c for c in cols if re.search(pat, norm(c)) and c not in (fid, *levels, *cats)]
        if hits and df[hits[0]].nunique() <= 50:
            cats.append(hits[0])
    return {"feeder_id": fid, "levels": levels, "categorical": cats}


def date_range(paths, found):
    """Scan only the time column of every load file for the first and last day."""
    import pandas as pd
    from gridcast.data import _read_chunks, to_times
    col = found.get("timestamp") or found["date"]
    lo = hi = None
    for p in paths:
        for chunk in _read_chunks(str(p), [col], 2_000_000):
            t = to_times(chunk[col].drop_duplicates()).dropna()
            if t.empty:
                continue
            lo = t.min() if lo is None else min(lo, t.min())
            hi = t.max() if hi is None else max(hi, t.max())
    return lo, hi


# ---------------------------------------------------------------- main

def write_local_config(found, master, master_path, load_paths, interval, lo, hi, block_base, ts_end=False, val_lo=None):
    import pandas as pd
    import yaml
    sys.path.insert(0, str(ROOT / "src"))
    from gridcast.config import deep_update

    def rel(p):
        try:
            return p.relative_to(ROOT).as_posix()
        except ValueError:
            return p.as_posix()

    last = pd.Timestamp(hi).normalize()
    val_start = (last - pd.Timedelta(days=60)).normalize()
    if val_lo is not None and pd.Timestamp(val_lo).ceil("D") > pd.Timestamp(lo):
        # ceil: a val/ file that starts with the 23:45 block of the day before still means the next day
        val_start = pd.Timestamp(val_lo).ceil("D")
    over = {
        "data": {"load_files": [rel(p) for p in load_paths], "master_file": rel(master_path) if master_path else None},
        "columns": {
            "feeder_id": found["feeder_id"], "timestamp": found.get("timestamp"), "date": found.get("date"),
            "block": found.get("block"), "block_base": block_base, "load": found["load"],
            "timestamp_is_end": bool(ts_end),
            "aux": {k: found.get(k) for k in ("voltage", "current", "thd", "temperature")},
        },
        "time": {"interval_minutes": interval},
        "split": {"train_start": f"{pd.Timestamp(lo):%Y-%m-%d}", "train_end": f"{val_start - pd.Timedelta(days=1):%Y-%m-%d}",
                  "val_start": f"{val_start:%Y-%m-%d}", "val_end": f"{last:%Y-%m-%d}"},
    }
    if master:
        over["master"] = master
    base = yaml.safe_load((ROOT / "config" / "config.yaml").read_text(encoding="utf-8"))
    cfg = deep_update(base, over)
    head = ("# Written by run_all.py from your data's column names (no data is stored here).\n"
            "# Edit any line and run run_all again; delete this file to detect from scratch.\n")
    LOCAL_CFG.write_text(head + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def detect():
    import pandas as pd
    files = tabular_files()
    if not files:
        other = [p.name for p in DATA.rglob("*") if p.is_file()][:10]
        seen = f" It holds only: {', '.join(other)}." if other else " The folder is empty."
        stop(f"No data found in {DATA}.{seen} Put the Problem 1 download there (Parquet, CSV or zip, "
             "subfolders are fine) and run again.")
    loads, masters = [], []
    found_load, notes_all = None, []
    for p in files:
        try:
            df = read_sample(p)
        except Exception as e:  # noqa: BLE001
            say(f"  skipping {p.name}: can't read it ({type(e).__name__})")
            continue
        found, notes = detect_load(df)
        if found["feeder_id"] and found["load"] and (found.get("timestamp") or found.get("block")):
            mins = looks_15_min(df, found)
            if mins and 5 <= mins <= 60:
                loads.append((p, found, mins, df))
                continue
        if notes:
            notes_all.append((p.name, notes))
        masters.append((p, df))
    if not loads:
        for name, notes in notes_all:
            say(f"  {name}: {'; '.join(notes)}")
        stop("Couldn't find the 15-minute feeder load files. Open config/config.yaml, fill in the "
             "column names from the Data Guide, copy it to config/config.local.yaml and run again.")
    # Keep the load files that share the most common column set (the batches of one survey,
    # e.g. every part file of train/; a test split without the load column drops out above).
    from collections import Counter
    key = lambda f: tuple(sorted((k, v) for k, v in f.items() if v))
    top = Counter(key(f) for _, f, _, _ in loads).most_common(1)[0][0]
    loads = [l for l in loads if key(l[1]) == top]
    first = loads[0][1]
    load_files = [p for p, f, _, _ in loads if f == first]
    found_load, interval, sample = first, loads[0][2], loads[0][3]
    block_base = 1
    if found_load.get("block"):
        block_base = int(pd.to_numeric(sample[found_load["block"]], errors="coerce").min() == 0) ^ 1
    # A timestamp named for the END of the interval (INTERVAL_END_TIME: 23:45-24:00 is stamped 00:00
    # next day) is moved back one interval, so every reading sits in its own day.
    ts_end = bool(found_load.get("timestamp") and re.search(r"(^|_)end", norm(found_load["timestamp"])))
    load_files = [to_parquet(p) if p.suffix.lower() in (".xlsx", ".xls") else p for p in load_files]
    # The feeder master is a reference file with one row per id of the load files
    # (joined on the load file's own id column, e.g. METER_CODE, not another id it also holds).
    master_path, master = None, None
    for p, df in masters:
        m = detect_master(df, found_load["feeder_id"])
        if m and m["feeder_id"] == found_load["feeder_id"] and len(df) == df[m["feeder_id"]].nunique():
            master_path, master = p, m
            break
    if master is None:
        for p, df in masters:
            m = detect_master(df)
            if m and len(df) == df[m["feeder_id"]].nunique():
                master_path, master = p, m
                break
    if master_path is not None and master_path.suffix.lower() in (".xlsx", ".xls"):
        master_path = to_parquet(master_path)

    shown = [p.relative_to(DATA).as_posix() for p in load_files]
    say(f"  load files:   {len(shown)} ({', '.join(shown[:4])}{' ...' if len(shown) > 4 else ''})")
    for k in ("feeder_id", "timestamp", "date", "block", "load", "voltage", "current", "thd", "temperature"):
        if found_load.get(k):
            say(f"    {k:<12} -> {found_load[k]}")
    say(f"    interval     -> {interval} minutes")
    if master:
        say(f"  feeder master: {master_path.name}  (levels {master['levels']}, categories {master['categorical']})")
    else:
        say("  feeder master: not found, so forecasts roll up to the whole system only")
    say("  scanning the date range (reads only the time column) ...")
    lo, hi = date_range(load_files, found_load)
    if lo is None:
        stop("Couldn't read any dates from the time column.")
    if ts_end:
        step = pd.Timedelta(minutes=interval)
        lo, hi = lo - step, hi - step
        say("    times mark the end of each interval, so they are moved back one interval")
    # If the download has its own validation split (a val/ folder), score on exactly that period.
    val_files = [p for p in load_files if {"val", "valid", "validation"} & {x.lower() for x in p.parts}]
    val_lo = None
    if val_files and len(val_files) < len(load_files):
        val_lo, _ = date_range(val_files, found_load)
        if val_lo is not None and ts_end:
            val_lo = val_lo - pd.Timedelta(minutes=interval)
    held = f"the val/ period from {pd.Timestamp(val_lo).ceil('D'):%d %b %Y}" if val_lo is not None else "the last 61 days"
    say(f"    data runs {lo:%d %b %Y} to {hi:%d %b %Y}; {held} is held back for scoring")
    write_local_config(found_load, master, master_path, load_files, interval, lo, hi, block_base, ts_end, val_lo)
    say(f"  wrote {LOCAL_CFG.relative_to(ROOT)}")


def run(script, *args):
    cmd = [sys.executable, str(ROOT / "scripts" / script), *args]
    say("  > " + " ".join(Path(c).name if i < 2 else c for i, c in enumerate(cmd)))
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode:
        stop(f"{script} failed (see above).")


def main():
    say("GridCast P1: from the challenge data to the submission PDFs")
    say("Everything runs on this computer. Nothing is uploaded.\n")
    DATA.mkdir(exist_ok=True)
    say("[1/4] Finding your data")
    choose_data_folder()
    unzip_all()
    if LOCAL_CFG.exists():
        say(f"  using your {LOCAL_CFG.relative_to(ROOT)} (delete it to detect again)")
    else:
        detect()
    say("\n[2/4] Training and scoring (about 15 to 30 minutes on a laptop)")
    run("reproduce.py", "--config", str(LOCAL_CFG))
    say("\n[3/4] Prototype screens: using docs/screenshots (drawn from made-up feeders)")
    shots = sorted((ROOT / "docs" / "screenshots").glob("*.png"))
    if not shots:
        say("  none found; drawing them now from made-up feeders")
        run("reproduce.py", "--synthetic", "--feeders", "60")
        subprocess.run([sys.executable, str(ROOT / "app" / "render_views.py")], cwd=ROOT, check=True)
    say("\n[4/4] Building the deck and the technical note")
    run("build_submission.py")
    say("\nDone. Upload these on the portal:")
    say(f"  Deck:           {ROOT / 'submission' / 'GitPush_P1_Stage2_Deck.pdf'}")
    say(f"  Technical note: {ROOT / 'submission' / 'GitPush_P1_Technical_Note.pdf'}")
    say("Your results are in results/summary.json and results/*.png (aggregates only).")


if __name__ == "__main__":
    main()
