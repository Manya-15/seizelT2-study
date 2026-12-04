"""Stage 4 shared helpers (STAGE4_SPEC.md).

* patient sets (unseen71 = training split minus the 25 pilot patients; the test split is refused);
* streaming download from the OpenNeuro bucket + feature build with the unchanged src/feats.py,
  chunk by chunk, deleting raw files once a chunk is built (Kaggle / Colab disks are small);
* memory-light two-pass per-second detectors (pass 1: training sample; pass 2: per-patient prediction);
* fast candidate labelling and event tables (same rules as src/s3lib.py, vectorised).
"""
import csv
import importlib.util
import multiprocessing
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from folds import FOLD, SEED, TRAIN_SUBS  # noqa: E402
import s3lib as L3  # noqa: E402

rp1 = L3.rp1
PILOT = ("sub-087,sub-035,sub-047,sub-060,sub-039,sub-056,sub-055,sub-059,sub-042,sub-077,sub-002,sub-079,"
         "sub-051,sub-004,sub-067,sub-064,sub-036,sub-090,sub-091,sub-013,sub-037,sub-041,sub-053,sub-014,sub-016").split(",")
MODS = ("eeg", "ecg", "emg", "mov")
RX = re.compile(r"(\.edf|_events\.tsv)$")
LOG_COLS = ["time", "sub", "run", "hours", "sec", "sec_per_h", "signals", "lengths", "n_sec", "n_beats", "peak_mb", "error"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- patient sets
def patient_set(spec):
    """'unseen71' | 'all96' | 'pilot25' | 'unseen71:N' (first N, for smoke tests) | comma-separated list."""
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


def built(feat_dir, s):
    return all((Path(feat_dir) / f"{t}_{s}.parquet").exists() for t in "AB")


# ----------------------------------------------------------------------------- download + build
def _dl_module():
    sp = importlib.util.spec_from_file_location("download", ROOT / "scripts" / "download.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def manifest_files(subs):
    want = set(subs)
    out = {s: [] for s in subs}
    with open(ROOT / "manifest" / "manifest.csv", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            k = r["key"]
            p = k.split("/")
            if RX.search(k) and len(p) > 2 and p[1] in want:
                out[p[1]].append((k, int(r["size"])))
    return out


def expected_sizes(sub):
    exp = {}
    with open(ROOT / "data" / "index" / "runs.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["sub"] == sub:
                exp[int(r["run"])] = {m: int(r[m]) for m in MODS}
    return exp


def _build_one(args):
    raw_dir, feat_dir, sub = args
    sys.path.insert(0, str(ROOT / "src"))
    import feats  # noqa: WPS433
    t0 = time.perf_counter()
    logs = feats.build_patient(str(raw_dir), str(feat_dir), sub, expected_sizes(sub))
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


def fetch_and_build(subs, raw_dir, feat_dir, chunk_gb=10.0, workers=16, jobs=4, reuse=None, keep_raw=False):
    """Download each patient's EDF + events files and build its feature tables, chunk by chunk."""
    raw_dir, feat_dir = Path(raw_dir), Path(feat_dir)
    feat_dir.mkdir(parents=True, exist_ok=True)
    if reuse:
        for s in subs:
            if not built(feat_dir, s) and all((Path(reuse) / f"{t}_{s}.parquet").exists() for t in "AB"):
                for t in "AB":
                    shutil.copy2(Path(reuse) / f"{t}_{s}.parquet", feat_dir / f"{t}_{s}.parquet")
    todo = [s for s in subs if not built(feat_dir, s)]
    log(f"{len(subs)} patients requested, {len(subs) - len(todo)} already built, {len(todo)} to fetch and build")
    if not todo:
        return
    dl = _dl_module()
    files = manifest_files(todo)
    size = {s: sum(n for _, n in files[s]) for s in todo}
    chunks, cur, cur_b = [], [], 0
    for s in todo:
        if cur and cur_b + size[s] > chunk_gb * 1e9:
            chunks.append(cur)
            cur, cur_b = [], 0
        cur.append(s)
        cur_b += size[s]
    if cur:
        chunks.append(cur)
    log(f"{sum(size.values()) / 1e9:.1f} GB in {len(chunks)} chunks")
    for ci, ch in enumerate(chunks, 1):
        t0 = time.time()
        jobs_dl = [(k, n) for s in ch for k, n in files[s]]
        failed = []
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(dl.fetch, k, n, raw_dir): k for k, n in jobs_dl}
            for f in as_completed(futs):
                try:
                    f.result()
                except Exception as e:  # noqa: BLE001
                    failed.append(f"{futs[f]}: {e}")
        gb = sum(size[s] for s in ch) / 1e9
        log(f"chunk {ci}/{len(chunks)}: {len(ch)} patients, {gb:.1f} GB downloaded in {time.time() - t0:.0f} s "
            f"({gb * 1e3 / max(time.time() - t0, 1e-9):.0f} MB/s), {len(failed)} failed")
        if failed:
            for x in failed[:10]:
                log("  FAILED", x)
        t1 = time.time()
        with ProcessPoolExecutor(max(1, min(jobs, len(ch))), mp_context=multiprocessing.get_context("spawn")) as ex:
            futs = [ex.submit(_build_one, (raw_dir, feat_dir, s)) for s in ch]
            for f in as_completed(futs):
                try:
                    sub, logs, sec = f.result()
                    _append_log(feat_dir, logs)
                    errs = sum(1 for r in logs if r["error"])
                    log(f"  built {sub}: {len(logs)} runs, {sum(r['hours'] for r in logs):.1f} h, {sec:.0f} s, {errs} runs with a logged problem")
                except Exception as e:  # noqa: BLE001
                    log("  BUILD FAILED", e)
        log(f"chunk {ci} built in {time.time() - t1:.0f} s")
        if not keep_raw:
            for s in ch:
                shutil.rmtree(raw_dir / s, ignore_errors=True)


def integrity(subs, feat_dir):
    """Which patients are usable; build-log errors; recorded hours and seizures vs the index."""
    feat_dir = Path(feat_dir)
    ok = [s for s in subs if built(feat_dir, s)]
    lg = pd.read_csv(feat_dir / "_log.csv") if (feat_dir / "_log.csv").exists() else pd.DataFrame(columns=LOG_COLS)
    lg = lg[lg["sub"].isin(ok)]
    errs = lg[lg["error"].fillna("").astype(str).str.len() > 0]
    ev = pd.read_csv(ROOT / "data" / "index" / "events_all.csv")
    runs = pd.read_csv(ROOT / "data" / "index" / "runs.csv")
    return dict(requested=len(subs), usable=len(ok), missing=[s for s in subs if s not in ok],
                log_lines=int(len(lg)), runs_in_index=int(runs["sub"].isin(ok).sum()),
                runs_with_error=int(len(errs)), error_examples=errs[["sub", "run", "error"]].head(10).to_dict("records"),
                hours_index=float(runs.loc[runs["sub"].isin(ok), "rec_dur"].sum() / 3600),
                seizures_index=int((ev["sub"].isin(ok) & ev["eventType"].str.startswith("sz")).sum())), ok


# ----------------------------------------------------------------------------- per-patient preparation
def zero_gap_offsets(runs):
    """run -> start second of that run on the zero-gap clock (runs back to back in run-number order)."""
    off, acc = {}, 0
    for r, lo, hi in runs:
        off[r] = acc
        acc += hi - lo
    return off


def prep(sub, ev):
    """Load one patient (pilot masks), its seizures with groups, run bounds, near-zone mask and weights."""
    df = rp1.load(sub)
    sz = L3.seizures(ev, sub)
    runs = L3.run_bounds(df["run"].to_numpy())
    szm = df["sz"].to_numpy().astype(bool)
    impd = df["impd"].to_numpy().astype(bool)
    near = np.zeros(len(df), bool)
    w = np.ones(len(df), np.float32)
    for r, lo, hi in runs:
        for _, z in sz[sz["run"] == r].iterrows():
            near[lo + max(int(z["onset"]) - rp1.TOL_PRE, 0):min(lo + int(np.ceil(z["offset"])) + rp1.TOL_POST, hi)] = True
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
    for c in rp1.COLS:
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


# ----------------------------------------------------------------------------- candidates (vectorised labelling)
def _sz_by_run(sz):
    return {int(r): (g["onset"].to_numpy() - rp1.TOL_PRE, g["offset"].to_numpy() + rp1.TOL_POST, g["sz_id"].to_numpy())
            for r, g in sz.groupby("run")}


def cands(p, runs, sz, thr, with_info=False):
    """Candidates of one patient. Returns dict of arrays: score (peak), true, hits (list of sz_id lists),
    and with_info: run, start, end (seconds in run), mean score, duration."""
    evs = rp1.extract_events(p, runs, thr)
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
    import subprocess
    info = {"python": sys.version.split()[0]}
    for m in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "pyarrow"):
        try:
            info[m] = __import__(m).__version__
        except Exception:  # noqa: BLE001
            info[m] = None
    try:
        info["commit"] = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        info["commit"] = None
    info["cpus"] = os.cpu_count()
    return info


def sens_tables(tabs, subs, hours_of, masks, pairs, n_boot, levels=None, primary=()):
    """Sensitivity at each operating point plus bootstrap intervals (n_boot draws at primary points, a quarter elsewhere)."""
    res = {"sensitivity": {}, "ci": {}, "diff_ci": {}}
    for fa in (levels or L3.FA_LEVELS):
        key = str(int(fa))
        res["sensitivity"][key] = {d: L3.sens(tabs[d], subs, hours_of, fa, masks) for d in tabs}
        nb = n_boot if fa in primary else max(n_boot // 4, 50)
        res["ci"][key], res["diff_ci"][key] = L3.boot_sens(tabs, subs, hours_of, fa, masks, nb, np.random.default_rng(SEED + int(fa)), pairs)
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
