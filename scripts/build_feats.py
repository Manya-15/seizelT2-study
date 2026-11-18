"""Build the shared feature tables (PILOT_SPEC.md): data/feat/A_sub-XXX.parquet, B_sub-XXX.parquet.

usage:
  python scripts/build_feats.py --subs sub-004,sub-090 [--jobs 3] [--force]
  python scripts/build_feats.py --all [--jobs 3] [--force] [--partial] [--dry]

--all      every patient folder under data/raw that has at least one eeg EDF. While a download is
           running, a patient whose files do not yet all match data/index/runs.csv is skipped
           (pass --partial to build it anyway; absent files then give NaN features).
--jobs N   worker processes, one patient per process (default 3).
--force    rebuild patients whose two parquet files already exist.
--dry      only list the patients that would be built.

Test-split patients (sub-097..125) are refused: the split is locked.
One line per run is appended to data/feat/_log.csv.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import glob
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import feats  # noqa: E402
from folds import TRAIN_SUBS  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "feat"
RUNS_CSV = ROOT / "data" / "index" / "runs.csv"
LOG = OUT / "_log.csv"
LOG_COLS = ["time", "sub", "run", "hours", "sec", "sec_per_h", "signals", "lengths", "n_sec", "n_beats", "peak_mb", "error"]
MODS = ("eeg", "ecg", "emg", "mov")


def expected_sizes(subs):
    """{sub: {run: {signal: bytes}}} from runs.csv, for the requested patients only."""
    out = {s: {} for s in subs}
    if not RUNS_CSV.exists():
        return None
    with open(RUNS_CSV, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["sub"] in out:
                out[r["sub"]][int(r["run"])] = {m: int(r[m]) for m in MODS}
    return out


def missing_files(sub, exp):
    """Files runs.csv says should exist but are absent or have the wrong size."""
    bad = []
    for run, sizes in exp.items():
        for m, size in sizes.items():
            p = RAW / sub / f"{sub}_run-{run:02d}_{m}.edf"
            if size > 0 and (not p.exists() or p.stat().st_size != size):
                bad.append(p.name)
    return bad


def work(job):
    sub, exp = job
    t0 = time.perf_counter()
    logs = feats.build_patient(str(RAW), str(OUT), sub, exp)
    return sub, logs, time.perf_counter() - t0


def append_log(rows):
    OUT.mkdir(parents=True, exist_ok=True)
    new = not LOG.exists()
    with open(LOG, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, LOG_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            r = dict(r)
            r["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
            r["sec_per_h"] = round(r["sec"] / r["hours"], 2) if r.get("hours") else ""
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subs", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--dry", action="store_true", help="list what would be built, then stop")
    a = ap.parse_args()

    if a.all:
        subs = sorted({Path(f).parent.name for f in glob.glob(str(RAW / "sub-*" / "*_eeg.edf"))})
        locked = [s for s in subs if s not in TRAIN_SUBS]
        if locked:
            print(f"ignoring {len(locked)} folders outside the training split")
        subs = [s for s in subs if s in TRAIN_SUBS]
    else:
        subs = [s.strip() for s in a.subs.split(",") if s.strip()]
        locked = [s for s in subs if s not in TRAIN_SUBS]
        if locked:
            sys.exit(f"refused: not in the training split (test split is locked): {locked}")
        absent = [s for s in subs if not (RAW / s).is_dir()]
        if absent:
            sys.exit(f"no folder under data/raw for: {absent}")
    if not subs:
        sys.exit("nothing to do: give --subs or --all")

    exp = expected_sizes(subs)
    if exp is None:
        print("warning: data/index/runs.csv not found, cannot check that downloads are complete")
    jobs = []
    for s in subs:
        if not a.force and all((OUT / f"{t}_{s}.parquet").exists() for t in "AB"):
            print(f"{s}: already built, skipping")
            continue
        e = None if exp is None else exp.get(s, {})
        if e:
            miss = missing_files(s, e)
            if miss and a.all and not a.partial:
                print(f"{s}: download incomplete ({len(miss)} files missing or partial), skipping")
                continue
            if miss:
                print(f"{s}: WARNING {len(miss)} expected files missing or partial, e.g. {miss[:3]}")
        jobs.append((s, e or None))
    if not jobs:
        print("nothing to build")
        return
    if a.dry:
        print(f"would build {len(jobs)} patients:", ",".join(j[0] for j in jobs))
        return

    t0 = time.perf_counter()
    tot_h = tot_s = 0.0
    n_err = 0
    n_jobs = max(1, min(a.jobs, len(jobs)))

    def done(sub, logs, wall):
        nonlocal tot_h, tot_s, n_err
        append_log(logs)
        h = sum(r["hours"] for r in logs)
        s = sum(r["sec"] for r in logs)
        errs = [r for r in logs if r["error"]]
        tot_h, tot_s, n_err = tot_h + h, tot_s + s, n_err + len(errs)
        pk = max((r["peak_mb"] for r in logs), default=0)
        print(f"{sub}: {len(logs)} runs, {h:.1f} h, {s:.0f} s compute ({s / max(h, 1e-9):.1f} s/h), "
              f"peak {pk} MB, {len(errs)} runs with a logged problem", flush=True)

    if n_jobs == 1:
        for j in jobs:
            try:
                done(*work(j))
            except Exception as ex:  # noqa: BLE001
                n_err += 1
                print(f"{j[0]}: FAILED {type(ex).__name__}: {ex}", flush=True)
    else:
        with ProcessPoolExecutor(n_jobs, max_tasks_per_child=1) as ex_:
            futs = {ex_.submit(work, j): j[0] for j in jobs}
            for f in as_completed(futs):
                try:
                    done(*f.result())
                except Exception as ex:  # noqa: BLE001
                    n_err += 1
                    print(f"{futs[f]}: FAILED {type(ex).__name__}: {ex}", flush=True)
    wall = time.perf_counter() - t0
    print(f"done: {len(jobs)} patients, {tot_h:.1f} recorded h, compute {tot_s:.0f} s "
          f"({tot_s / max(tot_h, 1e-9):.2f} s per recorded hour per process), wall {wall:.0f} s, "
          f"{n_err} problems logged (see {LOG})")


if __name__ == "__main__":
    main()
