"""SeizeIT2 stage 4 engine (STAGE4_SPEC.md), self-contained for Kaggle / Colab: no repository, no git.

Everything a stage-4 notebook needs besides `feats.py` (feature pipeline) and `folds.py` (patient folds), which sit
next to this file:
* OpenNeuro access: bucket listing, events index (events_all.csv, runs.csv), streaming download + feature build;
* the pilot detector pieces (verbatim from scripts/run_p1.py), stage-3 evaluation (verbatim from src/s3lib.py) and
  stage-4 helpers (src/s4lib.py) in one namespace;
* run_hybrid(): notebook 1, H1 and H2 (scripts/s4_hybrid.py); run_history_adapt(): notebook 2, Ideas A and B
  (scripts/s4_history_adapt.py).
"""
import csv
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from folds import FOLD, SEED, TRAIN_SUBS  # noqa: E402

warnings.filterwarnings("ignore")
rp1 = L = L3 = sys.modules[__name__]      # the original code addressed these names through three modules
ENGINE = "stage4-engine 2026-12-04"
BUCKET = "https://s3.amazonaws.com/openneuro.org"
DATASET = "ds005873"
FEAT = Path("feat")                       # set by configure()
INDEX = Path("index")                     # set by configure(): manifest.csv, events_all.csv, runs.csv, events/


def configure(index_dir, feat_dir):
    global FEAT, INDEX
    INDEX, FEAT = Path(index_dir), Path(feat_dir)
    INDEX.mkdir(parents=True, exist_ok=True)
    FEAT.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================ pilot detector pieces (run_p1.py)
EEG = [f"e{c}_{k}" for c in (0, 1) for k in ("d", "th", "a", "b", "g", "ll", "rms")]
COLS = EEG + ["slow0", "slow1", "hr", "emg", "acc_e", "acc_c", "gyr_e", "gyr_c"]
NC = len(COLS)
TOL_PRE, TOL_POST = 30, 60
MERGE_GAP, MAX_LEN = 90, 300


def load(sub):
    df = pd.read_parquet(FEAT / f"A_{sub}.parquet")
    df = df.sort_values(["run", "t"], kind="stable").reset_index(drop=True)
    if sub == "sub-036":                      # reviewer finding: accelerometer clipped at the EDF rail
        df[["acc_e", "acc_c"]] = np.nan
    df.loc[df["emg"] <= -1.99, "emg"] = np.nan   # dead EMG lead sits on the log floor
    df.loc[df["hr_ok"] != 1, "hr"] = np.nan
    df.loc[df["bad_eeg"] == 1, EEG] = np.nan
    for c in (0, 1):
        df[f"slow{c}"] = (df[f"e{c}_d"] + df[f"e{c}_th"]) / 2 - (df[f"e{c}_a"] + df[f"e{c}_b"]) / 2
    return df


def context(df):
    """Per-second detector features, all causal: value, mean of last 10 s, value minus the mean
    of the 300 s that ended 10 s ago. Nothing crosses a run boundary."""
    g = df.groupby("run", sort=False)[COLS]
    r10 = g.rolling(10, min_periods=3).mean().reset_index(level=0, drop=True).sort_index()
    base = g.rolling(300, min_periods=60).mean().reset_index(level=0, drop=True).sort_index()
    base = base.groupby(df["run"], sort=False).shift(10)
    raw = df[COLS].to_numpy(np.float32)
    return np.hstack([raw, r10.to_numpy(np.float32), raw - base.to_numpy(np.float32)])


def seizures_of(ev, sub):
    e = ev[(ev["sub"] == sub) & ev["eventType"].str.startswith("sz")].reset_index(drop=True)
    e["sz_id"] = np.arange(len(e))
    e["offset"] = e["onset"] + e["duration"]
    return e


def extract_events(p, runs, thr):
    """runs: list of (run, lo, hi) row slices. Returns list of (run, lo, start, det, end) in seconds."""
    out = []
    for run, lo, hi in runs:
        b = (p[lo:hi] > thr).astype(np.int32)
        if b.sum() < 8:
            continue
        cs = np.concatenate([[0], np.cumsum(b)])
        n = hi - lo
        idx = np.arange(n)
        rs = cs[idx + 1] - cs[np.maximum(idx - 9, 0)]
        pos = np.flatnonzero(rs >= 8)
        if pos.size == 0:
            continue
        brk = np.flatnonzero(np.diff(pos) > 1)
        first = np.concatenate([[pos[0]], pos[brk + 1]])
        last = np.concatenate([pos[brk], [pos[-1]]])
        ev = [[max(f - 9, 0), f, l] for f, l in zip(first, last)]
        merged = [ev[0]]
        for s, d, e in ev[1:]:
            if s - merged[-1][2] < MERGE_GAP:
                merged[-1][2] = e
            else:
                merged.append([s, d, e])
        for s, d, e in merged:
            while e - s + 1 > MAX_LEN:
                out.append((run, lo, s, d, s + MAX_LEN - 1))
                s = d = s + MAX_LEN
            out.append((run, lo, s, d, e))
    return out


# ============================================================================ stage-3 evaluation (s3lib.py)
FP_PERM = 100.0
FA_LEVELS = (6.0, 12.0, 24.0, 50.0)
PRIMARY_FA = 24.0
BLOCKS = {
    "eeg": [i for i, c in enumerate(COLS) if c.startswith(("e0", "e1", "slow"))],
    "ecg": [COLS.index("hr")],
    "mov": [COLS.index(c) for c in ("emg", "acc_e", "acc_c", "gyr_e", "gyr_c")],
}
GROUP_COLS = ("lobe", "motor", "aware", "vig")


def ctx_cols(block_idx):
    """Columns of context() output for the given base-signal indices (value, 10-s mean, deviation)."""
    return [j for i in block_idx for j in (i, NC + i, 2 * NC + i)]


def lobe(loc):
    p = str(loc).split("_")[0] if isinstance(loc, str) else "un"
    return {"front": "frontal", "temp": "temporal"}.get(p, "other/unknown")


def motor(t):
    if "f2b" in t:
        return "other motor"
    if "hyperkinetic" in t:
        return "hyperkinetic"
    if "_nm" in t:
        return "non-motor"
    if "_m_" in t or t.endswith("_m"):
        return "other motor"
    return "unknown"


def awareness(t):
    if t.startswith("sz_foc_ia"):
        return "FIA"
    if t.startswith("sz_foc_a"):
        return "FA"
    return "other"


def seizures(ev, sub):
    """seizures_of plus the pre-registered groups and a key."""
    z = seizures_of(ev, sub)
    z["sub"] = sub
    z["key"] = sub + "_" + z["sz_id"].astype(str)
    z["lobe"] = z["localization"].map(lobe)
    z["motor"] = z["eventType"].map(motor)
    z["aware"] = z["eventType"].map(awareness)
    z["vig"] = z["vigilance"].fillna("un").replace({"n/a": "un"})
    return z


def run_bounds(run):
    b = np.flatnonzero(np.diff(run)) + 1
    los = np.concatenate([[0], b])
    his = np.concatenate([b, [len(run)]])
    return [(int(run[lo]), int(lo), int(hi)) for lo, hi in zip(los, his)]


def cutoff(false_scores, hours, fa):
    k = int(np.floor(fa * hours / 24.0))
    if len(false_scores) <= k:
        return -np.inf
    return float(-np.partition(-false_scores, k)[k])


def sens(tabs, subs, hours_of, fa, groups=None):
    """Event sensitivity at fa false per 24 h over the given patients (with multiplicity)."""
    fs = np.concatenate([tabs[s]["false"] for s in subs])
    h = sum(hours_of[s] for s in subs)
    tau = cutoff(fs, h, fa)
    det = {s: tabs[s]["best"] > tau for s in set(subs)}
    res = {"all": _frac([det[s] for s in subs])}
    for g, m in (groups or {}).items():
        res[g] = _frac([det[s][m[s]] for s in subs])
    return res


def _frac(arrs):
    n = sum(len(a) for a in arrs)
    return float(sum(int(a.sum()) for a in arrs) / n) if n else float("nan")


def boot_sens(tab_by_det, subs, hours_of, fa, groups, n_boot, rng, pairs=()):
    """Patient bootstrap of sensitivities (per detector, per group) and of differences for detector pairs."""
    subs = list(subs)
    draws = {d: {g: [] for g in ["all", *groups]} for d in tab_by_det}
    diffs = {f"{a}-{b}": {g: [] for g in ["all", *groups]} for a, b in pairs}
    for _ in range(n_boot):
        pick = list(rng.choice(subs, len(subs)))
        r = {d: sens(t, pick, hours_of, fa, groups) for d, t in tab_by_det.items()}
        for d in r:
            for g, v in r[d].items():
                draws[d][g].append(v)
        for a, b in pairs:
            for g in diffs[f"{a}-{b}"]:
                diffs[f"{a}-{b}"][g].append(r[a][g] - r[b][g])
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] if np.isfinite(v).sum() > 10 else None
    return ({d: {g: ci(np.array(v)) for g, v in x.items()} for d, x in draws.items()},
            {p: {g: ci(np.array(v)) for g, v in x.items()} for p, x in diffs.items()})


def group_masks(P, subs):
    out = {}
    for col in GROUP_COLS:
        vals = sorted(set().union(*[set(P[s]["sz"][col]) for s in subs]))
        for v in vals:
            out[f"{col}:{v}"] = {s: (P[s]["sz"][col] == v).to_numpy() for s in subs}
    return out


def group_counts(P, subs, masks):
    return {g: int(sum(m[s].sum() for s in subs)) for g, m in masks.items()}


# ============================================================================ OpenNeuro access
PILOT = ("sub-087,sub-035,sub-047,sub-060,sub-039,sub-056,sub-055,sub-059,sub-042,sub-077,sub-002,sub-079,"
         "sub-051,sub-004,sub-067,sub-064,sub-036,sub-090,sub-091,sub-013,sub-037,sub-041,sub-053,sub-014,sub-016").split(",")
MODS = ("eeg", "ecg", "emg", "mov")
LOG_COLS = ["time", "sub", "run", "hours", "sec", "sec_per_h", "signals", "lengths", "n_sec", "n_beats", "peak_mb", "error"]
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}


def patient_set(spec):
    """'unseen71' | 'all96' | 'pilot25' | 'unseen71:N' (first N, for dry runs) | comma-separated list."""
    spec = spec.strip()
    if spec.startswith("unseen71"):
        subs = [s for s in TRAIN_SUBS if s not in PILOT]
        if ":" in spec:
            subs = subs[:int(spec.split(":")[1])]
    elif spec == "all96":
        subs = list(TRAIN_SUBS)
    elif spec == "pilot25":
        subs = sorted(PILOT)
    else:
        subs = [s.strip() for s in spec.split(",") if s.strip()]
    bad = [s for s in subs if s not in FOLD]
    if bad:
        raise SystemExit(f"refused: not in the training split (the test split is locked): {bad}")
    return sorted(subs)


def _get(url, timeout=120, tries=5):
    last = None
    for a in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (a + 1))
    raise RuntimeError(f"failed {url}: {last}")


def list_bucket(subs):
    """manifest.csv (key, size) of the dataset files of the given patients, from the public S3 bucket listing."""
    rows = []
    for s in subs:
        token = None
        while True:
            q = {"list-type": "2", "prefix": f"{DATASET}/{s}/", "max-keys": "1000"}
            if token:
                q["continuation-token"] = token
            root = ET.fromstring(_get(BUCKET + "?" + urllib.parse.urlencode(q)))
            for c in root.findall("s3:Contents", NS):
                rows.append((c.find("s3:Key", NS).text, int(c.find("s3:Size", NS).text)))
            if root.find("s3:IsTruncated", NS).text != "true":
                break
            token = root.find("s3:NextContinuationToken", NS).text
    with open(INDEX / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "size"])
        w.writerows(rows)
    return rows


def local_path(key, out_dir):
    """Short local layout: OUT/sub-001/sub-001_run-01_eeg.edf (the BIDS session/task part is dropped)."""
    parts = key.split("/")
    name = parts[-1].replace("_ses-01_task-szMonitoring", "")
    if len(parts) > 2 and parts[1].startswith("sub-"):
        return Path(out_dir) / parts[1] / name
    return Path(out_dir) / name


def fetch(key, size, out_dir):
    """Download one object (skips a complete file; .part file first, size checked, 5 tries)."""
    dest = local_path(key, out_dir)
    if dest.exists() and dest.stat().st_size == size:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    url = BUCKET + "/" + urllib.parse.quote(key)
    last = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, part.open("wb") as fh:
                shutil.copyfileobj(r, fh, 1 << 20)
            if part.stat().st_size != size:
                raise IOError(f"size mismatch {part.stat().st_size} != {size}")
            part.replace(dest)
            return size
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"failed {key}: {last}")


def build_index(subs, workers=16):
    """List the patients' files, download their events.tsv files, write manifest.csv, events_all.csv, runs.csv."""
    rows = list_bucket(subs)
    ev_dir = INDEX / "events"
    evs = [(k, n) for k, n in rows if k.endswith("_events.tsv")]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda kn: fetch(kn[0], kn[1], ev_dir), evs))
    man = {}
    for k, n in rows:
        m = re.search(r"(sub-\d+)_ses-01_task-szMonitoring_run-(\d+)_(eeg|ecg|emg|mov)\.edf$", k)
        if m:
            man[(m.group(1), int(m.group(2)), m.group(3))] = n
    out_rows, runs = [], []
    for f in sorted(ev_dir.glob("sub-*/*_events.tsv")):
        sub = f.parent.name
        run = int(re.search(r"run-(\d+)", f.name).group(1))
        ev = list(csv.DictReader(open(f, encoding="utf-8"), delimiter="\t"))
        rd = float(ev[0]["recordingDuration"]) if ev else float("nan")
        dt = ev[0]["dateTime"] if ev else ""
        runs.append(dict(sub=sub, run=run, rec_dur=rd, dateTime=dt, n_rows=len(ev), **{m: man.get((sub, run, m), 0) for m in MODS}))
        for e in ev:
            out_rows.append(dict(sub=sub, run=run, **e))
    cols = ["sub", "run", "onset", "duration", "eventType", "lateralization", "localization", "vigilance",
            "confidence", "channels", "dateTime", "recordingDuration"]
    with open(INDEX / "events_all.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    with open(INDEX / "runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(runs[0]))
        w.writeheader()
        w.writerows(runs)
    sz = sum(1 for r in out_rows if r["eventType"].startswith("sz"))
    gb = sum(n for k, n in rows if k.endswith(".edf")) / 1e9
    log(f"index: {len(subs)} patients, {len(runs)} runs, {sum(r['rec_dur'] for r in runs) / 3600:.0f} h, {sz} seizures, "
        f"{gb:.1f} GB of EDF to download")
    return dict(patients=len(subs), runs=len(runs), seizures=sz, edf_gb=gb)


def events_table():
    return pd.read_csv(INDEX / "events_all.csv")


def built(feat_dir, s):
    return all((Path(feat_dir) / f"{t}_{s}.parquet").exists() for t in "AB")


def expected_sizes(sub):
    exp = {}
    with open(INDEX / "runs.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["sub"] == sub:
                exp[int(r["run"])] = {m: int(r[m]) for m in MODS}
    return exp


def _build_one(args):
    """Worker (separate process): build one patient's tables with the unchanged feats.py."""
    raw_dir, feat_dir, sub, exp, lib = args
    sys.path.insert(0, lib)
    import feats  # noqa: WPS433
    t0 = time.perf_counter()
    logs = feats.build_patient(str(raw_dir), str(feat_dir), sub, exp)
    return sub, logs, time.perf_counter() - t0


def _append_log(feat_dir, rows):
    p = Path(feat_dir) / "_log.csv"
    new = not p.exists()
    with open(p, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, LOG_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            r = dict(r)
            r["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
            r["sec_per_h"] = round(r["sec"] / r["hours"], 2) if r.get("hours") else ""
            w.writerow(r)


def fetch_and_build(subs, raw_dir, chunk_gb=10.0, workers=16, jobs=4, reuse=None):
    """Download each patient's EDF files from OpenNeuro and build its tables, chunk by chunk; raw files are deleted
    after each chunk. Patients whose two tables exist are skipped (re-running resumes)."""
    raw_dir, feat_dir = Path(raw_dir), Path(FEAT)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(v, "1")                          # inherited by the build processes
    if reuse:
        for s in subs:
            if not built(feat_dir, s) and all((Path(reuse) / f"{t}_{s}.parquet").exists() for t in "AB"):
                for t in "AB":
                    shutil.copy2(Path(reuse) / f"{t}_{s}.parquet", feat_dir / f"{t}_{s}.parquet")
    todo = [s for s in subs if not built(feat_dir, s)]
    log(f"{len(subs)} patients requested, {len(subs) - len(todo)} already built, {len(todo)} to fetch and build")
    if not todo:
        return
    man = pd.read_csv(INDEX / "manifest.csv")
    man["sub"] = man["key"].str.split("/").str[1]
    man = man[man["key"].str.endswith(".edf") & man["sub"].isin(todo)]
    size = man.groupby("sub")["size"].sum().to_dict()
    chunks, cur, cur_b = [], [], 0
    for s in todo:
        if cur and cur_b + size.get(s, 0) > chunk_gb * 1e9:
            chunks.append(cur)
            cur, cur_b = [], 0
        cur.append(s)
        cur_b += size.get(s, 0)
    if cur:
        chunks.append(cur)
    log(f"{sum(size.values()) / 1e9:.1f} GB in {len(chunks)} chunks")
    ctx = multiprocessing.get_context("spawn")
    for ci, ch in enumerate(chunks, 1):
        t0 = time.time()
        for s in ch:                                           # events files come from the index download
            src = INDEX / "events" / s
            if src.is_dir():
                shutil.copytree(src, raw_dir / s, dirs_exist_ok=True)
        jobs_dl = list(man.loc[man["sub"].isin(ch), ["key", "size"]].itertuples(index=False, name=None))
        failed = []
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(fetch, k, int(n), raw_dir): k for k, n in jobs_dl}
            for f in as_completed(futs):
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001
                    failed.append(f"{futs[f]}: {e}")
        gb = sum(size.get(s, 0) for s in ch) / 1e9
        dt = max(time.time() - t0, 1e-9)
        log(f"chunk {ci}/{len(chunks)}: {len(ch)} patients, {gb:.1f} GB downloaded in {dt:.0f} s ({gb * 1e3 / dt:.0f} MB/s), {len(failed)} failed")
        for x in failed[:10]:
            log("  FAILED", x)
        t1 = time.time()
        with ProcessPoolExecutor(max(1, min(jobs, len(ch))), mp_context=ctx) as ex:
            futs = [ex.submit(_build_one, (str(raw_dir), str(feat_dir), s, expected_sizes(s), str(HERE))) for s in ch]
            for f in as_completed(futs):
                try:
                    sub, logs, sec = f.result()
                    _append_log(feat_dir, logs)
                    errs = sum(1 for r in logs if r["error"])
                    log(f"  built {sub}: {len(logs)} runs, {sum(r['hours'] for r in logs):.1f} h, {sec:.0f} s, {errs} runs with a logged problem")
                except Exception as e:  # noqa: BLE001
                    log("  BUILD FAILED", e)
        log(f"chunk {ci} built in {time.time() - t1:.0f} s")
        for s in ch:
            shutil.rmtree(raw_dir / s, ignore_errors=True)


def integrity(subs):
    """Which patients are usable; build-log errors; recorded hours and seizures from the index."""
    feat_dir = Path(FEAT)
    ok = [s for s in subs if built(feat_dir, s)]
    lg = pd.read_csv(feat_dir / "_log.csv") if (feat_dir / "_log.csv").exists() else pd.DataFrame(columns=LOG_COLS)
    lg = lg[lg["sub"].isin(ok)]
    errs = lg[lg["error"].fillna("").astype(str).str.len() > 0]
    ev = events_table()
    runs = pd.read_csv(INDEX / "runs.csv")
    return dict(requested=len(subs), usable=len(ok), missing=[s for s in subs if s not in ok],
                log_lines=int(len(lg)), runs_in_index=int(runs["sub"].isin(ok).sum()),
                runs_with_error=int(len(errs)), error_examples=errs[["sub", "run", "error"]].head(10).to_dict("records"),
                hours_index=float(runs.loc[runs["sub"].isin(ok), "rec_dur"].sum() / 3600),
                seizures_index=int((ev["sub"].isin(ok) & ev["eventType"].str.startswith("sz")).sum())), ok


# ============================================================================ stage-4 helpers (s4lib.py)
def zero_gap_offsets(runs):
    """run -> start second of that run on the zero-gap clock (runs back to back in run-number order)."""
    off, acc = {}, 0
    for r, lo, hi in runs:
        off[r] = acc
        acc += hi - lo
    return off


def prep(sub, ev):
    """Load one patient (pilot masks), its seizures with groups, run bounds, near-zone mask and weights."""
    df = load(sub)
    sz = seizures(ev, sub)
    runs = run_bounds(df["run"].to_numpy())
    szm = df["sz"].to_numpy().astype(bool)
    impd = df["impd"].to_numpy().astype(bool)
    near = np.zeros(len(df), bool)
    w = np.ones(len(df), np.float32)
    for r, lo, hi in runs:
        for _, z in sz[sz["run"] == r].iterrows():
            near[lo + max(int(z["onset"]) - TOL_PRE, 0):min(lo + int(np.ceil(z["offset"])) + TOL_POST, hi)] = True
            w[lo + int(z["onset"]):min(lo + int(np.ceil(z["offset"])), hi)] = min(1.0, 60.0 / max(z["duration"], 1.0))
    return dict(df=df, sz=sz, runs=runs, szm=szm, impd=impd, near=near, w=w, hours=len(df) / 3600.0)


def own_history(df):
    """Stage-3 own-history inputs: 5 targets and each target's mean over the 300 s ending 10 s earlier (per run)."""
    run = df["run"].to_numpy()
    T = np.column_stack([df["hr"], df[["e0_d", "e1_d"]].mean(axis=1), df[["e0_ll", "e1_ll"]].mean(axis=1),
                         df[["e0_g", "e1_g"]].mean(axis=1), df["emg"]]).astype(np.float32)
    B = np.empty_like(T)
    for k in range(T.shape[1]):
        s = pd.Series(T[:, k])
        r = s.groupby(run, sort=False).rolling(300, min_periods=60).mean().reset_index(level=0, drop=True).sort_index()
        B[:, k] = r.groupby(run, sort=False).shift(10).to_numpy(np.float32)
    return T, B


def roll10_mean(z, run):
    out = np.empty_like(z)
    for k in range(z.shape[1]):
        s = pd.Series(z[:, k])
        out[:, k] = s.groupby(run, sort=False).rolling(10, min_periods=1).mean().reset_index(level=0, drop=True).sort_index().to_numpy()
    return out


def patient_z(df, impd, warmup=3600):
    """Each of the 22 detector signals z-scored against the patient's earlier seconds (causal, zero-gap order,
    impedance seconds excluded, seizure seconds included). NaN until `warmup` valid seconds have passed."""
    z = df.copy()
    for c in COLS:
        v = df[c].to_numpy(np.float64)
        ok = np.isfinite(v) & ~impd
        x = np.where(ok, v, 0.0)
        cs, cs2, cn = np.cumsum(x), np.cumsum(x * x), np.cumsum(ok)
        sp, s2p, np_ = cs - x, cs2 - x * x, cn - ok
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = sp / np_
            sd = np.sqrt(np.maximum(s2p / np_ - mu * mu, 1e-12))
            zz = (v - mu) / sd
        zz[(np_ < warmup) | ~np.isfinite(v)] = np.nan
        z[c] = zz.astype(np.float32)
    return z


def _sz_by_run(sz):
    return {int(r): (g["onset"].to_numpy() - TOL_PRE, g["offset"].to_numpy() + TOL_POST, g["sz_id"].to_numpy())
            for r, g in sz.groupby("run")}


def cands(p, runs, sz, thr, with_info=False):
    """Candidates of one patient: score (peak), true, hits (sz_id lists); with_info adds run, start, end, mean, dur."""
    evs = extract_events(p, runs, thr)
    zr = _sz_by_run(sz)
    n = len(evs)
    sc = np.empty(n)
    tr = np.zeros(n, bool)
    hits = []
    info = dict(run=np.empty(n, int), start=np.empty(n, int), end=np.empty(n, int), mean=np.empty(n), dur=np.empty(n))
    for i, (run, lo, s, d, e) in enumerate(evs):
        seg = p[lo + s:lo + e + 1]
        sc[i] = float(seg.max())
        h = []
        if run in zr:
            a, b, ids = zr[run]
            m = (a <= e) & (b >= s)
            h = ids[m].tolist()
        tr[i] = len(h) > 0
        hits.append(h)
        if with_info:
            info["run"][i], info["start"][i], info["end"][i] = run, s, e
            info["mean"][i], info["dur"][i] = float(seg.mean()), e - s + 1
    out = dict(score=sc, true=tr, hits=hits)
    if with_info:
        out.update(info)
    return out


def n_false(P, key, subs, thr):
    return sum(int((~cands(P[s][key], P[s]["runs"], P[s]["sz"], thr)["true"]).sum()) for s in subs)


def thr_rp1(P, key, subs, hours, target):
    lo, hi = 1e-4, 0.99
    for _ in range(14):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if n_false(P, key, subs, mid) / hours * 24 > target else (lo, mid)
    return float(hi)


def thr_quantile(P, key, subs, hours, target, n_iter=18):
    pool = np.concatenate([P[s][key][::17] for s in subs])
    pool = pool[np.isfinite(pool)]
    lo_q, hi_q = 0.5, 1.0
    for _ in range(n_iter):
        mid = (lo_q + hi_q) / 2
        lo_q, hi_q = (mid, hi_q) if n_false(P, key, subs, float(np.quantile(pool, mid))) / hours * 24 > target else (lo_q, mid)
    return float(np.quantile(pool, hi_q))


def tables(cand_by_sub, score_by_sub, n_sz):
    """Event tables from candidate lists and (possibly re-ranked) candidate scores."""
    out = {}
    for s, c in cand_by_sub.items():
        sc = score_by_sub[s]
        best = np.full(n_sz[s], -np.inf)
        for v, t, h in zip(sc, c["true"], c["hits"]):
            for i in h:
                best[i] = max(best[i], v)
        out[s] = dict(false=np.sort(sc[~c["true"]])[::-1], best=best, n_cand=len(sc), n_true=int(c["true"].sum()))
    return out


def det_model(seed=SEED):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, n_jobs=min(4, os.cpu_count() or 4),
                              verbose=-1, random_state=seed)


def env_info():
    info = {"python": sys.version.split()[0], "engine": ENGINE}
    for m in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "pyarrow"):
        try:
            info[m] = __import__(m).__version__
        except Exception:  # noqa: BLE001
            info[m] = None
    for f in ("stage4_engine.py", "feats.py", "folds.py"):
        info[f"sha256_{f}"] = hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:16]
    info["cpus"] = os.cpu_count()
    return info


def sens_tables(tabs, subs, hours_of, masks, pairs, n_boot, levels=None, primary=()):
    """Sensitivity at each operating point plus bootstrap intervals (n_boot draws at primary points, a quarter elsewhere)."""
    res = {"sensitivity": {}, "ci": {}, "diff_ci": {}}
    for fa in (levels or FA_LEVELS):
        key = str(int(fa))
        res["sensitivity"][key] = {d: sens(tabs[d], subs, hours_of, fa, masks) for d in tabs}
        nb = n_boot if fa in primary else max(n_boot // 4, 50)
        res["ci"][key], res["diff_ci"][key] = boot_sens(tabs, subs, hours_of, fa, masks, nb, np.random.default_rng(SEED + int(fa)), pairs)
    return res


def per_second_auc(P, subs, keys, frac=0.05):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(SEED + 7)
    ys, ps = [], {k: [] for k in keys}
    for s in subs:
        pos = P[s]["szm"] & ~P[s]["impd"]
        neg = ~P[s]["near"] & ~P[s]["impd"] & (rng.random(len(pos)) < frac)
        m = pos | neg
        ys.append(pos[m])
        for k in keys:
            ps[k].append(P[s][k][m])
    y = np.concatenate(ys)
    return {k: float(roc_auc_score(y, np.nan_to_num(np.concatenate(ps[k]), nan=0.0))) for k in keys}


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def _folds_for(subs):
    fold = {s: FOLD[s] for s in subs}
    folds = sorted(set(fold.values()))
    if len(folds) < 2:
        fold = {s: i % 3 for i, s in enumerate(subs)}
        folds = sorted(set(fold.values()))
    return fold, folds


# ============================================================================ notebook 1: H1, H2 (s4_hybrid.py)
DETS_H = {"eeg": ctx_cols(BLOCKS["eeg"]), "ecg": ctx_cols(BLOCKS["ecg"]), "all": list(range(3 * NC))}
PAIRS_H = [("ecg", "eeg"), ("hybrid2", "all"), ("hybrid3", "all"), ("SH", "all"), ("all", "eeg"), ("ecg", "all")]


def _reg():
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                             n_jobs=4, verbose=-1, random_state=SEED)


def pct_score(ref, x):
    """Empirical percentile of x against the sorted reference sample, in [0, 1). Values above the reference
    maximum keep their order through a tie-break below the resolution of the percentile grid."""
    n = len(ref)
    pct = np.searchsorted(ref, x, side="right") / (n + 1.0)
    top = x > ref[-1]
    if top.any():
        span = max(float(np.nanmax(x[top]) - ref[-1]), 1e-12)
        pct[top] += (x[top] - ref[-1]) / span * (0.5 / (n + 1.0))
    return pct.astype(np.float64)


def run_hybrid(subs_spec, out_dir, smoke=False):
    """H1: `ecg` - `eeg` at 6 false / 24 h >= +0.05, lower bound > 0.
    H2: `hybrid2` = max(percentile `all`, percentile `SH`) - `all` at 24 false / 24 h >= +0.05, lower bound > 0."""
    t_start = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_boot = 200 if smoke else 2000
    ev = events_table()
    info, subs = integrity(patient_set(subs_spec))
    log("integrity", json.dumps(info, default=str))
    fold, folds = _folds_for(subs)
    log(f"{len(subs)} patients; folds", {k: sum(v == k for v in fold.values()) for k in folds})

    # ---- pass 1: detector training sample (pilot rule) + 2% regression sample (no labels)
    rng, rrng = np.random.default_rng(SEED), np.random.default_rng(SEED + 3)
    S = dict(X=[], y=[], w=[], f=[])
    R = dict(T=[], B=[], f=[])
    for s in subs:
        d = prep(s, ev)
        X = context(d["df"])
        pos = d["szm"] & ~d["impd"]
        neg = ~d["near"] & ~d["impd"] & (rng.random(len(pos)) < 0.04)
        take = pos | neg
        S["X"].append(X[take]); S["y"].append(pos[take]); S["w"].append(d["w"][take]); S["f"].append(np.full(take.sum(), fold[s]))
        T, B = own_history(d["df"])
        rs = ~d["impd"] & (rrng.random(len(pos)) < 0.02)
        R["T"].append(T[rs]); R["B"].append(B[rs]); R["f"].append(np.full(rs.sum(), fold[s]))
        del d, X, T, B
    Xs = np.vstack(S["X"]); ys = np.concatenate(S["y"]).astype(int); ws = np.concatenate(S["w"]); fs = np.concatenate(S["f"])
    RT, RB, rf = np.vstack(R["T"]), np.vstack(R["B"]), np.concatenate(R["f"])
    del S, R
    log("training sample", Xs.shape, "positives", int(ys.sum()), "| regression sample", RT.shape)

    # ---- fold models
    M = {d: {} for d in DETS_H}
    for d, cols in DETS_H.items():
        for k in folds:
            M[d][k] = det_model().fit(Xs[fs != k][:, cols], ys[fs != k], sample_weight=ws[fs != k])
        log("detector", d, "fitted")
    H, scale = {}, {}
    for k in folds:
        for t in range(RT.shape[1]):
            m = (rf != k) & np.isfinite(RT[:, t])
            H[(k, t)] = _reg().fit(RB[m, t][:, None], RT[m, t])
            res = RT[m, t] - H[(k, t)].predict(RB[m, t][:, None])
            scale[(k, t)] = 1.4826 * float(np.median(np.abs(res))) or 1.0
    del Xs, RT, RB
    log("own-history regressors fitted")

    # ---- pass 2: per-patient out-of-fold scores
    P = {}
    for s in subs:
        d = prep(s, ev)
        X = context(d["df"])
        k = fold[s]
        rec = dict(runs=d["runs"], szm=d["szm"], impd=d["impd"], near=d["near"], sz=d["sz"], hours=d["hours"])
        for det, cols in DETS_H.items():
            p = M[det][k].predict_proba(X[:, cols])[:, 1].astype(np.float32)
            p[d["impd"]] = 0.0
            rec[det] = p
        T, B = own_history(d["df"])
        z = np.full(T.shape, np.nan, np.float32)
        for t in range(T.shape[1]):
            z[:, t] = (T[:, t] - H[(k, t)].predict(B[:, [t]])) / scale[(k, t)]
        r10 = roll10_mean(np.clip(z, 0, None), d["df"]["run"].to_numpy())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sh = np.nanmean(r10, axis=1)
        sh = np.nan_to_num(sh, nan=0.0).astype(np.float32)
        sh[d["impd"]] = 0.0
        rec["SH"] = sh
        P[s] = rec
        del d, X, T, B, z, r10
    log("pass 2 done")

    # ---- percentile fusion (label-free score scales from the other folds' out-of-fold scores)
    for k in folds:
        other = [s for s in subs if fold[s] != k]
        ref = {d: np.sort(np.concatenate([P[s][d][::50] for s in other])) for d in ("all", "SH", "ecg")}
        for s in subs:
            if fold[s] == k:
                pct = {d: pct_score(ref[d], P[s][d]) for d in ref}
                P[s]["hybrid2"] = np.maximum(pct["all"], pct["SH"])
                P[s]["hybrid3"] = np.maximum(P[s]["hybrid2"], pct["ecg"])
                for h in ("hybrid2", "hybrid3"):
                    P[s][h][P[s]["impd"]] = 0.0
    dets = ["eeg", "ecg", "all", "SH", "hybrid2", "hybrid3"]
    auc = per_second_auc(P, subs, dets)
    log("per-second AUROC", {d: round(v, 3) for d, v in auc.items()})

    # ---- event level
    hours = sum(P[s]["hours"] for s in subs)
    hours_of = {s: P[s]["hours"] for s in subs}
    nsz = {s: len(P[s]["sz"]) for s in subs}
    cand, thr, tabs = {}, {}, {}
    for d in dets:
        thr[d] = (thr_rp1 if d in DETS_H else thr_quantile)(P, d, subs, hours, FP_PERM)
        cand[d] = {s: cands(P[s][d], P[s]["runs"], P[s]["sz"], thr[d]) for s in subs}
        tabs[d] = tables(cand[d], {s: cand[d][s]["score"] for s in subs}, nsz)
        log("candidates", d, f"thr {thr[d]:.5f}", sum(len(c["score"]) for c in cand[d].values()))
    masks = group_masks(P, subs)
    ev_res = sens_tables(tabs, subs, hours_of, masks, PAIRS_H, n_boot, primary=(6.0, 24.0))
    for fa, v in ev_res["sensitivity"].items():
        log("FA", fa, {d: round(v[d]["all"], 3) for d in dets})

    # ---- robustness for H1: top-5 removed and leave-one-patient-out
    top5 = sorted(subs, key=lambda s: -nsz[s])[:5]
    rest = [s for s in subs if s not in top5]
    rob = {"top5": top5, "top5_removed": {fa: ({d: sens(tabs[d], rest, hours_of, float(fa))["all"] for d in dets} if rest else None)
                                          for fa in ("6", "24")}, "lopo_ecg_minus_eeg_6": {}}
    if len(subs) > 1:
        for s in subs:
            q = [x for x in subs if x != s]
            rob["lopo_ecg_minus_eeg_6"][s] = sens(tabs["ecg"], q, hours_of, 6.0)["all"] - sens(tabs["eeg"], q, hours_of, 6.0)["all"]
    lo = list(rob["lopo_ecg_minus_eeg_6"].values()) or [float("nan")]
    rob["lopo_range"] = [float(min(lo)), float(max(lo))]

    # ---- verdicts
    s6, s24 = ev_res["sensitivity"]["6"], ev_res["sensitivity"]["24"]
    h1g = s6["ecg"]["all"] - s6["eeg"]["all"]
    h1c = ev_res["diff_ci"]["6"]["ecg-eeg"]["all"]
    h2g = s24["hybrid2"]["all"] - s24["all"]["all"]
    h2c = ev_res["diff_ci"]["24"]["hybrid2-all"]["all"]
    res = dict(stage="4", notebook="1 (H1, H2)", env=env_info(), integrity=info, patients=subs, n_patients=len(subs),
               hours=hours, n_seizures=int(sum(nsz.values())), group_counts=group_counts(P, subs, masks),
               per_second_auroc=auc, permissive_threshold=thr, event=ev_res, robustness=rob,
               H1=dict(gain=h1g, ci95=h1c, pass_=bool(h1g >= 0.05 and h1c and h1c[0] > 0)),
               H2=dict(gain=h2g, ci95=h2c, pass_=bool(h2g >= 0.05 and h2c and h2c[0] > 0)),
               runtime_min=(time.time() - t_start) / 60, smoke=smoke)
    log("H1", res["H1"], "| H2", res["H2"])

    rows = []
    for s in subs:
        z = P[s]["sz"]
        for i in range(len(z)):
            rows.append(dict(sub=s, sz_id=int(z["sz_id"].iloc[i]), eventType=z["eventType"].iloc[i], duration=float(z["duration"].iloc[i]),
                             **{c: z[c].iloc[i] for c in GROUP_COLS}, **{f"best_{d}": float(tabs[d][s]["best"][i]) for d in dets}))
    tag = "_smoke" if smoke else ""
    pd.DataFrame(rows).to_csv(out / f"s4_hybrid_seizures{tag}.csv", index=False)
    (out / f"s4_hybrid{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    f3 = lambda x: "n/a" if x is None or x != x else f"{x:.3f}"
    ci = lambda c: "-" if not c else f"{c[0]:.3f} to {c[1]:.3f}"
    md = [f"# Stage 4, notebook 1: H1 and H2{' (SMOKE TEST, not a result)' if smoke else ''}", "",
          f"{len(subs)} patients ({subs_spec}), {hours:.0f} h, {res['n_seizures']} seizures. {ENGINE}. Bars fixed in STAGE4_SPEC.md.", "",
          md_table(["Test", "Bar", "Result", "95% interval", "Verdict"], [
              ["H1 heart rate vs EEG at 6 false / 24 h", ">= +0.05, lower bound > 0",
               f"{f3(s6['ecg']['all'])} - {f3(s6['eeg']['all'])} = {h1g:+.3f}", ci(h1c), "**pass**" if res["H1"]["pass_"] else "fail"],
              ["H2 hybrid2 vs all at 24 false / 24 h", ">= +0.05, lower bound > 0",
               f"{f3(s24['hybrid2']['all'])} - {f3(s24['all']['all'])} = {h2g:+.3f}", ci(h2c), "**pass**" if res["H2"]["pass_"] else "fail"]]),
          "", "Event sensitivity, all seizures:", "",
          md_table(["Detector"] + [f"{fa} / 24 h" for fa in ev_res["sensitivity"]],
                   [[d] + [f3(ev_res["sensitivity"][fa][d]["all"]) for fa in ev_res["sensitivity"]] for d in dets]),
          "", "At 24 false / 24 h by group:", "",
          md_table(["Group (seizures)"] + dets,
                   [[f"{g} ({res['group_counts'][g]})"] + [f3(s24[d][g]) for d in dets] for g in res["group_counts"] if not g.endswith((":un", ":other"))]),
          "", f"H1 robustness: top-5 removed, at 6 / 24 h: ecg {f3((rob['top5_removed']['6'] or {}).get('ecg'))} vs eeg {f3((rob['top5_removed']['6'] or {}).get('eeg'))}; "
              f"leave-one-patient-out, ecg - eeg at 6 / 24 h ranges {rob['lopo_range'][0]:+.3f} to {rob['lopo_range'][1]:+.3f}.",
          "", "Per-second AUROC: " + ", ".join(f"{k} {v:.3f}" for k, v in auc.items()) + f". Runtime {res['runtime_min']:.0f} min."]
    (out / f"s4_hybrid{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return res


# ============================================================================ notebook 2: Ideas A, B (s4_history_adapt.py)
CAP_S = 48 * 3600.0
A0, B0 = 0.6, 5.0
HIST = ["h_log_gap_prev", "h_prev_peak", "h_log_gap_strong", "h_n_1h", "h_n_6h", "h_rate", "h_log_hours"]
DIARY = ["d_log_gap_sz", "d_rate"]
BASE = ["b_logit_peak", "b_mean", "b_logdur"]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def cand_frame(s, c, runs, sz):
    """One row per candidate with zero-gap times; diary features from annotated seizures."""
    off = zero_gap_offsets(runs)
    f = pd.DataFrame(dict(sub=s, run=c["run"], t0=[off[r] + x for r, x in zip(c["run"], c["start"])],
                          t1=[off[r] + x for r, x in zip(c["run"], c["end"])], peak=c["score"], mean=c["mean"],
                          dur=c["dur"], true=c["true"], ci=np.arange(len(c["score"]))))
    f["b_logit_peak"], f["b_mean"], f["b_logdur"] = _logit(f["peak"].to_numpy()), f["mean"], np.log(f["dur"].clip(lower=1))
    # diary (annotated seizures): only seizures that ended more than the 60-s true-candidate tolerance before t0
    z_end = np.sort(np.array([off[int(r)] + o for r, o in zip(sz["run"], sz["offset"]) if int(r) in off]))
    t0 = f["t0"].to_numpy(float)
    j = np.searchsorted(z_end, t0 - TOL_POST, side="left")
    last = np.where(j > 0, z_end[np.maximum(j - 1, 0)], np.nan) if len(z_end) else np.full(len(t0), np.nan)
    f["d_log_gap_sz"] = np.log1p(np.minimum(np.nan_to_num(t0 - last, nan=CAP_S), CAP_S) / 60.0)
    f["d_rate"] = np.log((A0 + j) / (B0 + t0 / 3600.0))
    return f.sort_values("t0", kind="stable").reset_index(drop=True)


def add_history(f, strong_thr):
    """Deployable history features from the same patient's earlier candidates (strictly before t0)."""
    f = f.copy()
    out = {k: np.full(len(f), np.nan) for k in HIST}
    for s, g in f.groupby("sub", sort=False):
        idx = g.index.to_numpy()
        t0, t1, pk = g["t0"].to_numpy(float), g["t1"].to_numpy(float), g["peak"].to_numpy(float)
        strong = pk >= strong_thr
        for n, i in enumerate(idx):
            prev = t1[:n] < t0[n]                                     # earlier candidates that had ended
            if prev.any():
                last = np.flatnonzero(prev)[-1]
                out["h_log_gap_prev"][i] = np.log1p(min(t0[n] - t1[last], CAP_S) / 60.0)
                out["h_prev_peak"][i] = pk[last]
            else:
                out["h_log_gap_prev"][i] = np.log1p(CAP_S / 60.0)
            ps = prev & strong[:n] if n else prev
            out["h_log_gap_strong"][i] = np.log1p(min(t0[n] - t1[np.flatnonzero(ps)[-1]], CAP_S) / 60.0) if ps.any() else np.log1p(CAP_S / 60.0)
            out["h_n_1h"][i] = int(((t1[:n] < t0[n]) & (t1[:n] >= t0[n] - 3600)).sum())
            out["h_n_6h"][i] = int(((t1[:n] < t0[n]) & (t1[:n] >= t0[n] - 6 * 3600)).sum())
            out["h_rate"][i] = np.log((A0 + int(ps.sum())) / (B0 + t0[n] / 3600.0))
            out["h_log_hours"][i] = np.log1p(t0[n] / 3600.0)
    for k, v in out.items():
        f[k] = v
    return f


def lr_scores(F, cols, fold_of, folds):
    from sklearn.linear_model import LogisticRegression
    s = np.full(len(F), np.nan)
    for k in folds:
        tr, te = fold_of != k, fold_of == k
        y = F.loc[tr, "true"].to_numpy().astype(int)
        if y.sum() < 5 or (1 - y).sum() < 5 or te.sum() == 0:
            continue
        Xtr, Xte = F.loc[tr, cols].to_numpy(float), F.loc[te, cols].to_numpy(float)
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        Xtr, Xte = np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xte), med, Xte)
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED).fit((Xtr - mu) / sd, y)
        s[te] = m.decision_function((Xte - mu) / sd)
    return s


def run_history_adapt(subs_spec, out_dir, smoke=False):
    """A: `rerank_hist` - stronger of raw / `rerank_base` at 24 false / 24 h >= +0.05, lower bound > 0.
    B: `adapt` - `all` at 24 false / 24 h >= +0.05, lower bound > 0."""
    t_start = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_boot = 200 if smoke else 2000
    ev = events_table()
    info, subs = integrity(patient_set(subs_spec))
    log("integrity", json.dumps(info, default=str))
    fold, folds = _folds_for(subs)

    # ---- pass 1: training sample with raw and patient-normalised context features
    rng = np.random.default_rng(SEED)
    S = dict(X=[], y=[], w=[], f=[])
    for s in subs:
        d = prep(s, ev)
        X = context(d["df"])
        Xz = context(patient_z(d["df"], d["impd"]))
        pos = d["szm"] & ~d["impd"]
        neg = ~d["near"] & ~d["impd"] & (rng.random(len(pos)) < 0.04)
        take = pos | neg
        S["X"].append(np.hstack([X[take], Xz[take]])); S["y"].append(pos[take]); S["w"].append(d["w"][take]); S["f"].append(np.full(take.sum(), fold[s]))
        del d, X, Xz
    Xs = np.vstack(S["X"]); ys = np.concatenate(S["y"]).astype(int); ws = np.concatenate(S["w"]); fs = np.concatenate(S["f"])
    del S
    log("training sample", Xs.shape, "positives", int(ys.sum()))
    nc = 3 * NC
    cols = {"all": list(range(nc)), "adapt": list(range(2 * nc))}
    M = {d: {k: det_model().fit(Xs[fs != k][:, c], ys[fs != k], sample_weight=ws[fs != k]) for k in folds} for d, c in cols.items()}
    del Xs
    log("detectors fitted")

    # ---- pass 2: per-patient out-of-fold scores
    P = {}
    for s in subs:
        d = prep(s, ev)
        X = context(d["df"])
        Xz = context(patient_z(d["df"], d["impd"]))
        k = fold[s]
        rec = dict(runs=d["runs"], szm=d["szm"], impd=d["impd"], near=d["near"], sz=d["sz"], hours=d["hours"])
        for det in cols:
            Z = X if det == "all" else np.hstack([X, Xz])
            p = M[det][k].predict_proba(Z)[:, 1].astype(np.float32)
            p[d["impd"]] = 0.0
            rec[det] = p
        P[s] = rec
        del d, X, Xz
    log("pass 2 done")
    auc = per_second_auc(P, subs, list(cols))
    hours = sum(P[s]["hours"] for s in subs)
    hours_of = {s: P[s]["hours"] for s in subs}
    nsz = {s: len(P[s]["sz"]) for s in subs}
    masks = group_masks(P, subs)

    # ---- Idea B
    candB, tabsB, thr = {}, {}, {}
    for det in cols:
        thr[det] = thr_rp1(P, det, subs, hours, FP_PERM)
        candB[det] = {s: cands(P[s][det], P[s]["runs"], P[s]["sz"], thr[det], with_info=(det == "all")) for s in subs}
        tabsB[det] = tables(candB[det], {s: candB[det][s]["score"] for s in subs}, nsz)
        log("candidates", det, f"thr {thr[det]:.5f}", sum(len(c["score"]) for c in candB[det].values()))
    evB = sens_tables(tabsB, subs, hours_of, masks, [("adapt", "all")], n_boot, primary=(24.0,))
    spread = {}
    for det in cols:
        tau = cutoff(np.concatenate([tabsB[det][s]["false"] for s in subs]), hours, 24.0)
        fa = np.array([(tabsB[det][s]["false"] > tau).sum() / hours_of[s] * 24 for s in subs])
        spread[det] = dict(median=float(np.median(fa)), p90=float(np.percentile(fa, 90)), max=float(fa.max()),
                           cv=float(fa.std() / fa.mean()) if fa.mean() > 0 else None, n_above_3x=int((fa > 3 * 24.0).sum()))
    sB = evB["sensitivity"]["24"]
    bg, bc = sB["adapt"]["all"] - sB["all"]["all"], evB["diff_ci"]["24"]["adapt-all"]["all"]
    resB = dict(gain=bg, ci95=bc, pass_=bool(bg >= 0.05 and bc and bc[0] > 0), false_alarm_spread_at_24=spread)
    log("B", resB)

    # ---- Idea A: rerank the `all` candidates
    F = pd.concat([cand_frame(s, candB["all"][s], P[s]["runs"], P[s]["sz"]) for s in subs], ignore_index=True)
    fold_of = F["sub"].map(fold).to_numpy()
    sc = {"raw": F["peak"].to_numpy(float), "rerank_base": lr_scores(F, BASE, fold_of, folds),
          "rerank_diary": lr_scores(F, BASE + DIARY, fold_of, folds), "rerank_hist": np.full(len(F), np.nan)}
    for k in folds:
        if not (fold_of != k).any() or not (fold_of == k).any():
            continue                                            # no training (or no held-out) candidates for this fold
        strong = float(np.quantile(F.loc[fold_of != k, "peak"], 0.90))
        Fk = add_history(F, strong)
        s_k = lr_scores(Fk, BASE + HIST, fold_of, [k])          # train on folds != k, score fold k
        sc["rerank_hist"][fold_of == k] = s_k[fold_of == k]
    tabsA = {}
    for name, v in sc.items():
        by_sub = {}
        for s in subs:
            m = (F["sub"] == s).to_numpy()
            arr = np.full(len(candB["all"][s]["score"]), -np.inf)
            arr[F.loc[m, "ci"].to_numpy()] = np.nan_to_num(v[m], nan=-np.inf)
            by_sub[s] = arr
        tabsA[name] = tables(candB["all"], by_sub, nsz)
    evA = sens_tables(tabsA, subs, hours_of, masks, [("rerank_hist", "raw"), ("rerank_hist", "rerank_base"), ("rerank_diary", "raw"),
                                                     ("rerank_base", "raw")], n_boot, primary=(24.0,))
    sA = evA["sensitivity"]["24"]
    ref = "raw" if sA["raw"]["all"] >= sA["rerank_base"]["all"] else "rerank_base"
    ag, ac = sA["rerank_hist"]["all"] - sA[ref]["all"], evA["diff_ci"]["24"][f"rerank_hist-{ref}"]["all"]
    resA = dict(reference=ref, gain=ag, ci95=ac, pass_=bool(ag >= 0.05 and ac and ac[0] > 0))
    log("A", resA)

    res = dict(stage="4", notebook="2 (A, B)", env=env_info(), integrity=info, patients=subs, n_patients=len(subs), hours=hours,
               n_seizures=int(sum(nsz.values())), group_counts=group_counts(P, subs, masks), per_second_auroc=auc,
               permissive_threshold=thr, n_candidates_all=int(len(F)), B=resB, event_B=evB, A=resA, event_A=evA,
               runtime_min=(time.time() - t_start) / 60, smoke=smoke)
    tag = "_smoke" if smoke else ""
    F.assign(**{f"score_{k}": v for k, v in sc.items()}).to_csv(out / f"s4_history_cands{tag}.csv", index=False)
    (out / f"s4_history_adapt{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    f3 = lambda x: "n/a" if x is None or x != x else f"{x:.3f}"
    ci = lambda c: "-" if not c else f"{c[0]:.3f} to {c[1]:.3f}"
    md = [f"# Stage 4, notebook 2: Ideas A and B{' (SMOKE TEST, not a result)' if smoke else ''}", "",
          f"{len(subs)} patients ({subs_spec}), {hours:.0f} h, {res['n_seizures']} seizures. {ENGINE}. Bars fixed in STAGE4_SPEC.md.", "",
          md_table(["Test", "Bar", "Result", "95% interval", "Verdict"], [
              ["A history reranker vs the stronger of raw / rerank_base, 24 false / 24 h", ">= +0.05, lower bound > 0",
               f"{f3(sA['rerank_hist']['all'])} - {f3(sA[ref]['all'])} ({ref}) = {ag:+.3f}", ci(ac), "**pass**" if resA["pass_"] else "fail"],
              ["B adapt vs all, 24 false / 24 h", ">= +0.05, lower bound > 0",
               f"{f3(sB['adapt']['all'])} - {f3(sB['all']['all'])} = {bg:+.3f}", ci(bc), "**pass**" if resB["pass_"] else "fail"]]),
          "", "Idea A, event sensitivity (same candidate list, different ranking):", "",
          md_table(["Ranking"] + [f"{fa} / 24 h" for fa in evA["sensitivity"]],
                   [[k] + [f3(evA["sensitivity"][fa][k]["all"]) for fa in evA["sensitivity"]] for k in sc]),
          "", "Idea B, event sensitivity:", "",
          md_table(["Detector"] + [f"{fa} / 24 h" for fa in evB["sensitivity"]],
                   [[k] + [f3(evB["sensitivity"][fa][k]["all"]) for fa in evB["sensitivity"]] for k in cols]),
          "", "Idea B, false alarms per 24 h per patient at the pooled 24 / 24 h cutoff: "
          + "; ".join(f"{k}: median {v['median']:.1f}, 90th pct {v['p90']:.1f}, max {v['max']:.1f}, patients above 72: {v['n_above_3x']}" for k, v in spread.items()),
          "", "Per-second AUROC: " + ", ".join(f"{k} {v:.3f}" for k, v in auc.items()) + f". Runtime {res['runtime_min']:.0f} min."]
    (out / f"s4_history_adapt{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return res
