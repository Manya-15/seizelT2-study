"""Stage 6 (preliminary GO/NO-GO experiments): shared core used by every stage-6 notebook.

Both researchers' notebooks embed this file unchanged, so preprocessing, folds, detector training, candidate
extraction and event evaluation are identical across sessions. Built on stage4_engine.py (OpenNeuro access, the
frozen feature pipeline feats.py, the 66 causal context features, the "8 of 10 s" candidate rule, SzCORE-style
tolerances 30 s before / 60 s after, merge < 90 s, split at 300 s).

Rules enforced here:
  * only the 96 training patients (sub-001..096); asking for sub-097..125 raises (the test split stays locked);
  * held-out-patient evaluation with the fixed folds of folds.py (seed 20261118);
  * every threshold applied to a held-out patient is computed from other folds' patients or from that patient's own
    unlabeled calibration window, never from the held-out patient's labels (except the labelled oracle B5, which is
    reported only as an upper bound).
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import stage4_engine as E  # noqa: E402
from folds import FOLD, SEED, TRAIN_SUBS  # noqa: E402

CORE = "stage6-core 2026-12-05"
LOCKED = {f"sub-{i:03d}" for i in range(97, 126)}
DETS = {"eeg": E.ctx_cols(E.BLOCKS["eeg"]), "ecg": E.ctx_cols(E.BLOCKS["ecg"]), "all": list(range(3 * E.NC))}
NF = 3 * E.NC                                # 66 context features
FA_K = (0.29, 1.0, 2.0, 6.0, 24.0)           # alarm budgets per 24 h (0.29 = 2 per week)
TIMES: dict = {}


# ============================================================================ bookkeeping
def log(*a):
    E.log(*a)


class timer:
    """with timer("name"): ...  -> TIMES[name] += seconds."""

    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        TIMES[self.name] = TIMES.get(self.name, 0.0) + time.perf_counter() - self.t0
        return False


def peak_rss_gb():
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1e6 if sys.platform != "darwin" else r / 1e9   # Linux: kB
    except Exception:  # noqa: BLE001
        return float("nan")


def guard(subs):
    bad = sorted(set(subs) & LOCKED)
    if bad:
        raise SystemExit(f"refused: locked test patients requested: {bad}")
    bad = [s for s in subs if s not in FOLD]
    if bad:
        raise SystemExit(f"refused: not in the training split: {bad}")
    return list(subs)


def env6(files=("stage6_core.py", "stage4_engine.py", "feats.py", "folds.py"), extra=()):
    info = E.env_info()
    info["core"] = CORE
    for f in (*files, *extra):
        p = HERE / f
        if p.exists():
            info[f"sha256_{f}"] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    info.update(gpu_info())
    return info


def gpu_info():
    """What accelerator this session really has (the notebook never assumes two GPUs)."""
    out = {"cuda": False, "n_gpu": 0, "gpus": []}
    try:
        import torch
        out["torch"] = torch.__version__
        out["cuda"] = bool(torch.cuda.is_available())
        if out["cuda"]:
            out["n_gpu"] = torch.cuda.device_count()
            out["gpus"] = [torch.cuda.get_device_name(i) for i in range(out["n_gpu"])]
    except Exception:  # noqa: BLE001
        out["torch"] = None
    return out


def jdump(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=_json_default), encoding="utf-8")


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (set, tuple)):
        return list(x)
    return str(x)


def ci95(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if v.size < 20:
        return None
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def f3(x):
    return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{x:.3f}"


def fci(c):
    return "-" if not c else f"{c[0]:+.3f} to {c[1]:+.3f}"


def md_table(header, rows):
    return E.md_table(header, rows)


# ============================================================================ folds
def fold_map(subs, variant=0):
    """variant 0 = the fixed folds of folds.py. variant j > 0 = another random patient partition (seed SEED + 100 + j),
    used only by Idea 2 to measure split sensitivity."""
    if variant == 0:
        fm, _ = E._folds_for(subs)
        return fm
    rng = np.random.default_rng(SEED + 100 + variant)
    perm = rng.permutation(len(subs))
    return {subs[j]: int(i % 5) for i, j in enumerate(perm)}


# ============================================================================ data: sample, context cache, scoring
def aux_of(df):
    """Per-second label-free side information kept for the analyses (float16 / int8, small)."""
    act = np.fmax(df["acc_e"].to_numpy(np.float32), df["acc_c"].to_numpy(np.float32)) > np.log10(0.01)
    q = (df["has_ecg"].to_numpy(np.int8) * 1 + df["has_mov"].to_numpy(np.int8) * 2
         + df["bad_eeg"].to_numpy(np.int8) * 4 + df["has_emg"].to_numpy(np.int8) * 8).astype(np.int8)
    return dict(hr=df["hr"].to_numpy(np.float16),
                delta=df[["e0_d", "e1_d"]].mean(axis=1).to_numpy(np.float16),
                act=act.astype(np.int8), q=q)


def build_sample(subs, ev, cache_dir=None, neg_frac=0.04, keep_aux=True):
    """Pass 1 (as in every earlier stage): detector training sample = all seizure seconds + 4 % of seconds outside the
    near-seizure zone, impedance seconds dropped, seizure seconds weighted min(1, 60 s / duration).
    Also returns per-patient records (runs, seizures, masks, hours, aux) and, if cache_dir is given, writes each
    patient's full context matrix (float32 .npy) so later scoring passes do not recompute it."""
    subs = guard(subs)
    rng = np.random.default_rng(SEED)
    S = dict(X=[], y=[], w=[], pid=[])
    REC = {}
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(subs):
        d = E.prep(s, ev)
        X = E.context(d["df"])
        pos = d["szm"] & ~d["impd"]
        neg = ~d["near"] & ~d["impd"] & (rng.random(len(pos)) < neg_frac)
        take = pos | neg
        S["X"].append(X[take]); S["y"].append(pos[take]); S["w"].append(d["w"][take])
        S["pid"].append(np.full(int(take.sum()), i, np.int16))
        rec = dict(runs=d["runs"], szm=d["szm"], impd=d["impd"], near=d["near"], sz=d["sz"], hours=d["hours"],
                   n=len(d["df"]))
        if keep_aux:
            rec["aux"] = aux_of(d["df"])
        REC[s] = rec
        if cache_dir:
            np.save(Path(cache_dir) / f"X_{s}.npy", X)
        del d, X
        if (i + 1) % 16 == 0:
            gc.collect()
            log(f"sample: {i + 1}/{len(subs)} patients")
    out = dict(X=np.vstack(S["X"]), y=np.concatenate(S["y"]).astype(np.int8), w=np.concatenate(S["w"]),
               pid=np.concatenate(S["pid"]), subs=list(subs))
    log("training sample", out["X"].shape, "positives", int(out["y"].sum()))
    return out, REC


def ctx_of(s, ev, cache_dir=None):
    if cache_dir and (Path(cache_dir) / f"X_{s}.npy").exists():
        return np.load(Path(cache_dir) / f"X_{s}.npy", mmap_mode="r")
    return E.context(E.load(s))


def fold_rows(S, fmap, pid=None):
    """Fold of every sample row (pid defaults to S['pid'])."""
    pid = S["pid"] if pid is None else pid
    lut = np.array([fmap[s] for s in S["subs"]])
    return lut[pid]


def fit_fold_models(S, fmap, dets=("all", "eeg", "ecg"), seed=SEED, model_fn=None):
    """One LightGBM per detector and fold, trained on the other folds' sample rows (stage-4 det_model)."""
    return fit_rows(S["X"], S["y"], S["w"], fold_rows(S, fmap), dets, model_fn or (lambda: E.det_model(seed)))


def fit_rows(X, y, w, fold_row, dets, model_fn, cols_of=None):
    """dets: detector names; cols_of(det) gives the feature columns (default DETS[det], else all 66)."""
    cols_of = cols_of or (lambda d: DETS.get(d, DETS["all"]))
    M = {d: {} for d in dets}
    for d in dets:
        cols = cols_of(d)
        for k in sorted(set(fold_row.tolist())):
            m = fold_row != k
            with timer(f"fit_{d}"):
                M[d][k] = model_fn().fit(X[m][:, cols], y[m], sample_weight=w[m])
        log("fitted", d)
    return M


def score_patients(subs, REC, M, fmap, ev, cache_dir=None, tag="", transform=None, dets=None, cols_of=None):
    """Pass 2: out-of-fold per-second probabilities written into REC[s][tag + det]. transform(X) may blank columns
    (Idea 5 dropout scenarios). Impedance seconds score 0 (cannot alarm)."""
    dets = dets or list(M)
    cols_of = cols_of or (lambda d: DETS.get(d, DETS["all"]))
    for s in subs:
        X = np.array(ctx_of(s, ev, cache_dir), dtype=np.float32)
        if transform is not None:
            X = transform(X)
        k = fmap[s]
        for d in dets:
            cols = cols_of(d)
            with timer(f"predict_{d}"):
                p = M[d][k].predict_proba(X[:, cols])[:, 1].astype(np.float32)
            p[REC[s]["impd"]] = 0.0
            REC[s][tag + d] = p
        del X
    return REC


def fingerprint(REC, subs, key):
    """Short hash of a score vector over patients: both researchers print it for `all`, so a mismatch between
    sessions (code, library or hardware) is visible."""
    h = hashlib.sha256()
    for s in sorted(subs):
        v = np.asarray(REC[s][key], np.float64)
        h.update(f"{s}:{np.round(v.sum(), 3)}:{np.round(np.percentile(v, 99.9), 6)}".encode())
    return h.hexdigest()[:16]


# ============================================================================ candidates
def extract_rule(p, runs, thr, k_of=8, n_win=10):
    """Generalised stage-4 event rule: a second is positive if >= k_of of the last n_win seconds exceed thr; events
    merge across gaps < 90 s and are split at 300 s. (8, 10) reproduces stage4_engine.extract_events exactly."""
    out = []
    for run, lo, hi in runs:
        b = (p[lo:hi] > thr).astype(np.int32)
        if b.sum() < k_of:
            continue
        cs = np.concatenate([[0], np.cumsum(b)])
        n = hi - lo
        idx = np.arange(n)
        rs = cs[idx + 1] - cs[np.maximum(idx - (n_win - 1), 0)]
        pos = np.flatnonzero(rs >= k_of)
        if pos.size == 0:
            continue
        brk = np.flatnonzero(np.diff(pos) > 1)
        first = np.concatenate([[pos[0]], pos[brk + 1]])
        last = np.concatenate([pos[brk], [pos[-1]]])
        ev = [[max(f - (n_win - 1), 0), f, l] for f, l in zip(first, last)]
        merged = [ev[0]]
        for s, d, e in ev[1:]:
            if s - merged[-1][2] < E.MERGE_GAP:
                merged[-1][2] = e
            else:
                merged.append([s, d, e])
        for s, d, e in merged:
            while e - s + 1 > E.MAX_LEN:
                out.append((run, lo, s, d, s + E.MAX_LEN - 1))
                s = d = s + E.MAX_LEN
            out.append((run, lo, s, d, e))
    return out


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def cand_table(p, rec, thr, rule=(8, 10)):
    """Candidates of one patient with absolute times on the zero-gap wear clock (row index = seconds of wear):
    peak (probability), z = logit(peak), true, hits (sz_id list), t (start), tdet (first second the rule fired),
    and the patient's seizure onsets on the same clock."""
    runs, sz = rec["runs"], rec["sz"]
    evs = extract_rule(p, runs, thr, *rule)
    zr = E._sz_by_run(sz)
    n = len(evs)
    peak = np.empty(n)
    tr = np.zeros(n, bool)
    t = np.empty(n, np.int64)
    td = np.empty(n, np.int64)
    hits = []
    for i, (run, lo, s, d, e) in enumerate(evs):
        peak[i] = float(p[lo + s:lo + e + 1].max())
        t[i], td[i] = lo + s, lo + d
        h = []
        if run in zr:
            a, b, ids = zr[run]
            m = (a <= e) & (b >= s)
            h = ids[m].tolist()
        tr[i] = len(h) > 0
        hits.append(h)
    lo_of = {r: lo for r, lo, hi in runs}
    on = np.array([lo_of.get(int(r), 0) + float(o) for r, o in zip(sz["run"], sz["onset"])], float) if len(sz) else np.zeros(0)
    return dict(peak=peak, z=logit(peak) if n else np.zeros(0), true=tr, hits=hits, t=t, tdet=td,
                onset=on, n_sz=len(sz), n_sec=rec["n"], hours=rec["hours"])


def false_rate_level(C_by_sub, subs, fa):
    """Pooled cutoff (probability scale) giving `fa` false candidates per 24 h over the given patients."""
    fs = np.concatenate([C_by_sub[s]["peak"][~C_by_sub[s]["true"]] for s in subs]) if subs else np.zeros(0)
    h = sum(C_by_sub[s]["hours"] for s in subs)
    return E.cutoff(fs, h, fa)


def permissive_level(REC, key, subs, rate=E.FP_PERM, rule=(8, 10), n_iter=14):
    """Base level u: probability threshold at which the given (training) patients produce `rate` false candidates
    per 24 h (geometric bisection, as stage-4 thr_rp1, generalised to any rule)."""
    hours = sum(REC[s]["hours"] for s in subs)
    lo, hi = 1e-4, 0.99

    def nfalse(th):
        return sum(int((~cand_table(REC[s][key], REC[s], th, rule)["true"]).sum()) for s in subs)
    for _ in range(n_iter):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if nfalse(mid) / hours * 24 > rate else (lo, mid)
    return float(hi)


def fold_candidates(REC, key, subs, fmap, rate=E.FP_PERM, rule=(8, 10)):
    """Per held-out fold k: base level u_k from the other folds' patients (their labels only); candidates of every
    patient at u_k. Returns C (held-out patients, each at its own fold's u_k), CT (CT[k][s] = training patient s of
    fold k's training set, at u_k: what fold-k thresholds are learned from) and U (u_k on the probability scale)."""
    C, CT, U = {}, {}, {}
    for k in sorted(set(fmap[s] for s in subs)):
        train = [s for s in subs if fmap[s] != k]
        with timer(f"u_{key}"):
            U[k] = permissive_level(REC, key, train, rate, rule)
        CT[k] = {}
        for s in subs:
            c = cand_table(REC[s][key], REC[s], U[k], rule)
            c["u_p"] = U[k]
            if fmap[s] == k:
                C[s] = c
            else:
                CT[k][s] = c
    return C, CT, U


def insample_candidates(REC, key, subs, rate=E.FP_PERM, rule=(8, 10)):
    """As in stages 3-5: one permissive level from all evaluated patients (used only where an earlier stage's
    in-sample pooled evaluation is being reproduced, e.g. Idea 2's conclusions)."""
    u = permissive_level(REC, key, subs, rate, rule)
    return {s: cand_table(REC[s][key], REC[s], u, rule) for s in subs}, u


def event_tables(C, subs):
    """stage-4 'tables' format (sorted false peaks, best true peak per seizure) from cand_table output."""
    out = {}
    for s in subs:
        c = C[s]
        best = np.full(c["n_sz"], -np.inf)
        for v, t, h in zip(c["peak"], c["true"], c["hits"]):
            for i in h:
                best[i] = max(best[i], v)
        out[s] = dict(false=np.sort(c["peak"][~c["true"]])[::-1], best=best)
    return out


def pooled_sens(C, subs, fa):
    """In-sample pooled event sensitivity at `fa` false per 24 h (the evaluation of stages 3-5)."""
    tabs = event_tables(C, subs)
    return E.sens(tabs, subs, {s: C[s]["hours"] for s in subs}, fa)["all"]


def boot_diff(fun, subs, n_boot, seed):
    """Patient bootstrap of a statistic fun(list_of_subs) -> float (or dict of floats)."""
    rng = np.random.default_rng(seed)
    subs = list(subs)
    draws = []
    for _ in range(n_boot):
        draws.append(fun(list(rng.choice(subs, len(subs)))))
    if draws and isinstance(draws[0], dict):
        return {k: ci95([d[k] for d in draws]) for k in draws[0]}
    return ci95(draws)


def heldout_cutoffs(CT, fa):
    """B0 for each held-out fold k: pooled cutoff (probability scale) from fold k's training patients' false
    candidates at u_k (labels of training patients only)."""
    return {k: false_rate_level(CT[k], list(CT[k]), fa) for k in CT}
