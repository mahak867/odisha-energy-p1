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
DATA = ROOT / "data"
LOCAL_CFG = ROOT / "config" / "config.local.yaml"
TABULAR = (".csv", ".parquet", ".pq", ".xlsx", ".xls")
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


def tabular_files():
    out = []
    for p in sorted(DATA.rglob("*")):
        if p.is_file() and p.suffix.lower() in TABULAR and "_converted" not in p.parts and not p.name.startswith("~$"):
            out.append(p)
    return out


def read_sample(path: Path, nrows=SAMPLE_ROWS):
    import pandas as pd
    s = path.suffix.lower()
    if s in (".parquet", ".pq"):
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        return next(pf.iter_batches(batch_size=nrows)).to_pandas()
    if s in (".xlsx", ".xls"):
        return pd.read_excel(path, nrows=nrows)
    return pd.read_csv(path, nrows=nrows, low_memory=False)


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
    "feeder_id": [r"^feeder(_id|_code|_no|_number)?$", r"^(fdr|feeder)_?(id|code|no)$", r"feeder.*(id|code|no)$", r"^feeder"],
    "timestamp": [r"^(timestamp|datetime|date_time|time_stamp|reading_time|reading_datetime)$",
                  r"(start|end|reading|meter|interval|block)_?(time|timestamp|datetime)$", r"timestamp|datetime"],
    "date": [r"^(date|reading_date|day|survey_date|load_date)$", r"date$"],
    "block": [r"^(block|block_no|block_number|time_block|blk|slot|slot_no|interval_no|block_id)$", r"block|slot"],
    "load": [r"^(kwh|energy_kwh|load_kwh|consumption_kwh|kwh_import|import_kwh)$", r"kwh",
             r"^(load|energy|consumption|demand)(_mw|_kw)?$", r"load|energy|consumption|demand", r"(^|_)(mw|kw|mwh)$"],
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
        if len(hits) == 1:
            return hits[0], None
        if len(hits) > 1:
            return None, hits
    return None, None


def numeric_ok(s):
    import pandas as pd
    return pd.to_numeric(s, errors="coerce").notna().mean() > 0.9


def time_ok(s):
    import pandas as pd
    if pd.api.types.is_numeric_dtype(s):
        return False
    return pd.to_datetime(s, errors="coerce").notna().mean() > 0.9


def detect_load(df):
    cols = [c for c in df.columns]
    found, notes = {}, []
    fid, amb = pick(cols, "feeder_id")
    if amb:
        notes.append(f"feeder_id could be any of {amb}")
    found["feeder_id"] = fid
    ts, amb_ts = pick(cols, "timestamp", df, time_ok)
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
        t = pd.to_datetime(df[found["timestamp"]], errors="coerce")
        g = pd.DataFrame({"f": df[found["feeder_id"]], "t": t}).dropna().sort_values(["f", "t"])
        d = g.groupby("f")["t"].diff().dropna()
        if d.empty:
            return None
        return int(round(d.median().total_seconds() / 60))
    b = pd.to_numeric(df[found["block"]], errors="coerce")
    return int(round(1440 / (b.max() - b.min() + 1))) if b.notna().any() else None


def detect_master(df):
    cols = list(df.columns)
    fid, _ = pick(cols, "feeder_id")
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
    col = found.get("timestamp") or found["date"]
    lo = hi = None
    for p in paths:
        if p.suffix.lower() in (".parquet", ".pq"):
            import pyarrow.parquet as pq
            chunks = (b.to_pandas()[col] for b in pq.ParquetFile(p).iter_batches(batch_size=2_000_000, columns=[col]))
        else:
            chunks = (c[col] for c in pd.read_csv(p, usecols=[col], chunksize=2_000_000))
        for s in chunks:
            t = pd.to_datetime(s.drop_duplicates(), errors="coerce").dropna()
            if t.empty:
                continue
            lo = t.min() if lo is None else min(lo, t.min())
            hi = t.max() if hi is None else max(hi, t.max())
    return lo, hi


# ---------------------------------------------------------------- main

def write_local_config(found, master, master_path, load_paths, interval, lo, hi, block_base):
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
    over = {
        "data": {"load_files": [rel(p) for p in load_paths], "master_file": rel(master_path) if master_path else None},
        "columns": {
            "feeder_id": found["feeder_id"], "timestamp": found.get("timestamp"), "date": found.get("date"),
            "block": found.get("block"), "block_base": block_base, "load": found["load"],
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
        stop(f"No data found. Put the Problem 1 download (zip or CSV files) in {DATA}")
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
        m = detect_master(df)
        if m and len(df) == df[m["feeder_id"]].nunique():
            masters.append((p, m))
    if not loads:
        for name, notes in notes_all:
            say(f"  {name}: {'; '.join(notes)}")
        stop("Couldn't find the 15-minute feeder load files. Open config/config.yaml, fill in the "
             "column names from the Data Guide, copy it to config/config.local.yaml and run again.")
    # Keep the load files that share the first one's columns (the batches of one survey).
    first = loads[0][1]
    load_files = [p for p, f, _, _ in loads if f == first]
    found_load, interval, sample = first, loads[0][2], loads[0][3]
    block_base = 1
    if found_load.get("block"):
        block_base = int(pd.to_numeric(sample[found_load["block"]], errors="coerce").min() == 0) ^ 1
    load_files = [to_parquet(p) if p.suffix.lower() in (".xlsx", ".xls") else p for p in load_files]
    master_path, master = (masters[0] if masters else (None, None))
    if master_path is not None and master_path.suffix.lower() in (".xlsx", ".xls"):
        master_path = to_parquet(master_path)

    say("  load files:   " + ", ".join(p.name for p in load_files))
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
    say(f"    data runs {lo:%d %b %Y} to {hi:%d %b %Y}; the last 61 days are held back for scoring")
    write_local_config(found_load, master, master_path, load_files, interval, lo, hi, block_base)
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
