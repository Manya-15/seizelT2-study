"""SeizeIT2 stage 5, Ideas D and E (STAGE5DE_SPEC.md), self-contained for Kaggle / Colab: no repository, no git.

Sits next to stage4_engine.py (OpenNeuro access, feature loading, candidates, thresholds, event tables), feats.py
and folds.py. Adds:
* the 106-feature per-second matrix: Table A context (66) + Table B from the previous complete minute (40 named in
  the spec; see FEATURE NOTE below);
* Step 1 discovery (within-patient AUROC a_pj, direction, strength, consistency, spread), F_c, F_shared, F_pers;
* Stage 2A (Idea D): D_c[F_c], D_c[R_1..20], D_c[F_c'], all106; D1 and D2;
* Stage 2B (Idea E): S_shared, causal per-patient scaling, Seizure-1 template, P, S_hybrid, S_hybrid_x; E1 and E2;
* the pre-handover checks: leakage tests for D and E and the two planted-feature tests.

FEATURE NOTE. The spec names, for Table B EEG, 11 measures (5 relative band powers, total power, peak frequency,
peak power, spectral entropy, line length, aperiodic exponent) "combined and per channel", and counts them as 30.
11 x 3 is 33, so the named list gives 43 Table B columns and 109 features. The code uses every named measure
(the list is the definition; the count was an arithmetic slip, corrected in the spec before any code ran). The
reference detector keeps its spec name `all106`.
"""
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage4_engine as E4  # noqa: E402
from stage4_engine import (COLS, FOLD, SEED, cands, context, cutoff, det_model, events_table, integrity,  # noqa: E402
                           log, md_table, patient_set, prep, thr_rp1)

warnings.filterwarnings("ignore")
ENGINE5 = "stage5de-engine 2026-12-05"
JOBS = int(os.environ.get("S5_JOBS", min(4, os.cpu_count() or 4)))
SENT = -1.0e6                               # score of seconds that must never form a candidate (Idea E window)

B_EEG = ["rp_d", "rp_th", "rp_a", "rp_b", "rp_g", "tot_lp", "pk_f", "pk_pw", "sp_ent", "ll", "ap_exp"]
B_COLS = [f"{k}{sfx}" for sfx in ("", "_0", "_1") for k in B_EEG] + \
         ["hr_mean", "hr_sd", "rmssd", "hr_slope", "emg", "acc_e", "acc_c", "gyr_e", "gyr_c", "act_frac"]
NAMES = [f"A:{c}" for c in COLS] + [f"A:{c}~m10" for c in COLS] + [f"A:{c}~dev" for c in COLS] + [f"B:{c}" for c in B_COLS]

CATS = ("motor", "non-motor", "asleep", "awake", "FIA", "FA", "frontal", "temporal")
PAIRS = (("motor", "non-motor"), ("asleep", "awake"), ("FIA", "FA"), ("frontal", "temporal"))
OTHER = {**{a: b for a, b in PAIRS}, **{b: a for a, b in PAIRS}}
FA_LEVELS = (6.0, 12.0, 24.0, 50.0)
PRIMARY = 24.0
ALPHA = 0.5

LEAKAGE_RULES = [
    "1. Held-out patients never enter discovery, set selection (F_c, F_shared, F_pers), LightGBM training, z_train, "
    "control-template draws or random-set draws (each fold uses its 4 training folds only).",
    "2. Per-patient normalisation (Idea E) uses only that patient's unlabelled data up to offset_1 + 60 s.",
    "3. Every model, set, scaling and weight is fitted on training patients only; nothing is tuned on held-out patients.",
    "4. Table B values come from the previous complete minute; Table A context windows are causal and never cross a run.",
    "5. Idea E: only [onset_1, offset_1] of Seizure #1 is read for the template; scoring and evaluation use t > offset_1 + 60 s.",
    "6. The test split sub-097..125 is refused by patient_set() and never downloaded.",
]


# ============================================================================ bookkeeping
TIMES = {"fit": [], "predict": [], "load": []}


def peak_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0          # Linux: kB
    except ImportError:
        try:
            import psutil
            return psutil.Process().memory_info().peak_wset / 1e6                    # Windows
        except Exception:  # noqa: BLE001
            pass
        try:                                                                         # Windows without psutil
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] +                            [(n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                                         "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                                         "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
            c = PMC()
            c.cb = ctypes.sizeof(PMC)
            k32, ps = ctypes.windll.kernel32, ctypes.windll.psapi
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            ps.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            ps.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
            return c.PeakWorkingSetSize / 1e6
        except Exception:  # noqa: BLE001
            return float("nan")


def prng(sub, salt):
    return np.random.default_rng([SEED, salt, int(sub[4:])])


def family(name):
    c = name.split(":")[1].split("~")[0]
    if c.startswith("PLANT"):
        return "planted"
    if c in ("hr", "hr_mean", "hr_sd", "rmssd", "hr_slope"):
        return "ECG"
    if c == "emg":
        return "EMG"
    if c.startswith(("acc", "gyr", "act")):
        return "motion"
    return "EEG"


def env_info5():
    info = E4.env_info()
    info["engine5"] = ENGINE5
    info["sha256_stage5de_engine.py"] = hashlib.sha256((HERE / "stage5de_engine.py").read_bytes()).hexdigest()[:16]
    info["lgbm_jobs"] = JOBS
    return info


# ============================================================================ features and labels
def table_b(sub, df):
    """Table B row of the previous complete minute for every second (NaN in a run's first minute)."""
    B = pd.read_parquet(E4.FEAT / f"B_{sub}.parquet", columns=["run", "m", *B_COLS])
    if sub == "sub-036":                                    # same masks as Table A (load())
        B[["acc_e", "acc_c"]] = np.nan
    B.loc[B["emg"] <= -1.99, "emg"] = np.nan
    kb = B["run"].to_numpy(np.int64) * 10_000_000 + B["m"].to_numpy(np.int64)
    order = np.argsort(kb, kind="stable")
    kb, vals = kb[order], B[B_COLS].to_numpy(np.float32)[order]
    m = df["t"].to_numpy(np.int64) // 60 - 1
    key = df["run"].to_numpy(np.int64) * 10_000_000 + m
    pos = np.clip(np.searchsorted(kb, key), 0, len(kb) - 1)
    ok = (m >= 0) & (kb[pos] == key)
    out = np.full((len(df), len(B_COLS)), np.nan, np.float32)
    out[ok] = vals[pos[ok]]
    return out


def cat_masks(sz):
    m = sz["motor"]
    return {"motor": m.isin(["hyperkinetic", "other motor"]), "non-motor": m.eq("non-motor"),
            "asleep": sz["vig"].eq("asleep"), "awake": sz["vig"].eq("awake"),
            "FIA": sz["aware"].eq("FIA"), "FA": sz["aware"].eq("FA"),
            "frontal": sz["lobe"].eq("frontal"), "temporal": sz["lobe"].eq("temporal")}


def plant_fn(kind):
    """Synthetic test features. 'shared': +3 SD during every seizure in every patient. 'personal': +3 SD in patients
    with an even number, -3 SD in the others (half rise, half drop)."""
    def f(sub, d):
        x = prng(sub, 99).standard_normal(len(d["szm"])).astype(np.float32)
        sign = 1.0 if kind == "shared" or int(sub[4:]) % 2 == 0 else -1.0
        x[d["szm"]] += 3.0 * sign
        return x
    return f


def load_patient(sub, ev, plant=None, relabel=False):
    """prep() (stage-4 masks, seizures, near zone, weights) + X (n x 109 [+1 planted]) + per-second seizure id.
    relabel=True takes the ictal mask from the events table (used only by the leakage tests, whose shuffled
    events no longer match Table A's own `sz` column)."""
    t0 = time.time()
    d = prep(sub, ev)
    df = d.pop("df")
    X = np.hstack([context(df), table_b(sub, df)])
    sz = d["sz"]
    sid = np.full(len(X), -1, np.int32)
    for r, lo, hi in d["runs"]:
        for z in sz[sz["run"] == r].itertuples():
            sid[lo + int(z.onset):min(lo + int(np.ceil(z.offset)), hi)] = int(z.sz_id)
    if relabel:
        d["szm"] = sid >= 0
    else:
        sid[~d["szm"]] = -1
    d["sid"] = sid
    if plant is not None:
        X = np.hstack([X, plant(sub, d)[:, None]])
    d["X"] = X
    d["sub"] = sub
    TIMES["load"].append((time.time() - t0, len(X)))
    return d


def groups_of(d):
    """Ictal masks (impedance seconds out) for g = any and the 8 category values."""
    valid = d["szm"] & ~d["impd"]
    G = {"any": valid.copy()}
    cm = cat_masks(d["sz"])
    ids_all = d["sz"]["sz_id"].to_numpy()
    for c in CATS:
        G[c] = np.isin(d["sid"], ids_all[cm[c].to_numpy()]) & valid
    return G


def first_seizure(d):
    """Seizure #1 by (run, onset), its row span, and the last row of the excluded window (offset_1 + 60 s)."""
    sz = d["sz"].sort_values(["run", "onset"], kind="stable")
    z = sz.iloc[0]
    lo, hi = next((lo, hi) for r, lo, hi in d["runs"] if r == int(z["run"]))
    a, b = lo + int(z["onset"]), min(lo + int(np.ceil(z["offset"])), hi)
    w_end = lo + int(np.floor(z["offset"] + 60.0))
    return int(z["sz_id"]), a, b, w_end


# ============================================================================ Step 1: discovery
def auroc(p, q):
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([p, q]))
    n1, n0 = len(p), len(q)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def patient_effects(d, G):
    """a_pj for every group with >= 20 ictal seconds: ictal seconds vs up to 20,000 sampled background seconds
    outside [onset - 30, offset + 60] (impedance out). A feature counts with >= 20 ictal and >= 600 background
    seconds where it is present."""
    bg = np.flatnonzero(~d["near"] & ~d["impd"])
    if len(bg) > 20000:
        bg = np.sort(prng(d["sub"], 1).choice(bg, 20000, replace=False))
    Xb = d["X"][bg]
    fb = np.isfinite(Xb)
    eff, nict = {}, {g: int(m.sum()) for g, m in G.items()}
    for g, m in G.items():
        if nict[g] < 20:
            continue
        Xp = d["X"][m]
        fp = np.isfinite(Xp)
        a = np.full(Xp.shape[1], np.nan)
        for j in range(Xp.shape[1]):
            p, q = Xp[fp[:, j], j], Xb[fb[:, j], j]
            if len(p) >= 20 and len(q) >= 600:
                a[j] = auroc(p, q)
        eff[g] = a
    return eff, nict


def stats_of(EFF, subs, g, nf):
    rows = [EFF[s][g] for s in subs if g in EFF[s]]
    if not rows:
        return None
    M = np.vstack(rows)
    n = np.isfinite(M).sum(0)
    with np.errstate(all="ignore"):
        d = np.sign(np.nanmedian(M - 0.5, axis=0))
        eff = d * (M - 0.5)
        m = np.nanmedian(eff, axis=0)
        k = np.where(n > 0, np.nansum(eff >= 0.05, axis=0) / np.maximum(n, 1), np.nan)
        s = np.nanpercentile(M, 75, axis=0) - np.nanpercentile(M, 25, axis=0)
    return dict(d=np.nan_to_num(d), m=m, k=k, s=s, n=n, n_pat=len(rows))


def pick_set(st, top=12, minimum=6):
    ok = st["n"] >= 8
    k, m = np.nan_to_num(st["k"], nan=-np.inf), np.nan_to_num(st["m"], nan=-np.inf)
    order = np.lexsort((-m, -k))                            # by k, ties by m
    elig = ok & (m >= 0.05) & (k >= 0.60)
    chosen = [int(j) for j in order if elig[j]][:top]
    rule = "bars"
    if len(chosen) < minimum:
        chosen, rule = [int(j) for j in order if ok[j]][:minimum], "fallback top 6 by k"
    if not chosen:                                          # < 8 counted patients for every feature: dry runs only
        chosen, rule = [int(j) for j in order if st["n"][j] > 0][:minimum], "dry-run fallback (< 8 counted patients)"
    return chosen, rule


def pick_pers(st, shared):
    s = np.nan_to_num(st["s"], nan=-np.inf)
    ok = (st["n"] >= 8) & ~np.isin(np.arange(len(s)), shared)
    order = np.argsort(-s, kind="stable")
    for bar, cap, rule in ((0.15, 24, "s >= 0.15"), (0.10, 24, "fallback s >= 0.10")):
        chosen = [int(j) for j in order if ok[j] and s[j] >= bar][:cap]
        if len(chosen) >= 6:
            return chosen, rule
    chosen = [int(j) for j in order if ok[j]][:12]
    if not chosen:                                          # dry runs only
        return [int(j) for j in order if st["n"][j] > 0 and j not in shared][:12], "dry-run fallback (< 8 counted patients)"
    return chosen, "fallback top 12 by s"


def discover(EFF, NICT, train, nf):
    """Per fold: F_c for the 8 category values (None if < 8 counting training patients), F_shared and F_pers."""
    D = {}
    for c in CATS:
        n_pat = sum(1 for s in train if NICT[s].get(c, 0) >= 20)
        st = stats_of(EFF, train, c, nf) if n_pat >= 8 else None
        if st is None:
            D[c] = dict(skipped=True, n_pat=n_pat)
            continue
        F, rule = pick_set(st)
        D[c] = dict(skipped=False, n_pat=n_pat, F=F, rule=rule, d=st["d"], m=st["m"], k=st["k"], s=st["s"], n=st["n"])
    st = stats_of(EFF, train, "any", nf)
    Fs, rs = pick_set(st)
    Fp, rp = pick_pers(st, Fs)
    E = dict(F_shared=Fs, rule_shared=rs, F_pers=Fp, rule_pers=rp, d=st["d"], m=st["m"], k=st["k"], s=st["s"], n=st["n"],
             n_pat=st["n_pat"])
    return D, E


def identifiability(S, train_mask, nf, max_rows=300_000):
    """Patient-identity diagnostic (stage-2 T6 style: interictal data, patient as the label): for each feature, the
    one-vs-rest AUROC of each training patient's background seconds against the other training patients', folded
    to >= 0.5, averaged over patients."""
    from scipy.stats import rankdata
    idx = np.flatnonzero(train_mask & ~S["pos"])
    if len(idx) > max_rows:
        idx = np.sort(np.random.default_rng(SEED + 5).choice(idx, max_rows, replace=False))
    who = S["sub"][idx]
    out = np.full(nf, np.nan)
    for j in range(nf):
        v = S["X"][idx, j]
        ok = np.isfinite(v)
        if ok.sum() < 1000:
            continue
        r = rankdata(v[ok])
        w = who[ok]
        N = len(r)
        aucs = []
        for p in np.unique(w):
            sel = w == p
            n1 = int(sel.sum())
            if n1 < 100 or N - n1 < 100:
                continue
            a = (r[sel].sum() - n1 * (n1 + 1) / 2.0) / (n1 * (N - n1))
            aucs.append(max(a, 1 - a))
        out[j] = float(np.mean(aucs)) if aucs else np.nan
    return out


# ============================================================================ pass 1: effects + training sample
def phase1(subs, ev, plant=None, relabel=()):
    EFF, NICT, META = {}, {}, {}
    S = dict(X=[], pos=[], w=[], C=[], f=[], sub=[])
    for s in subs:
        d = load_patient(s, ev, plant, relabel=s in relabel)
        G = groups_of(d)
        EFF[s], NICT[s] = patient_effects(d, G)
        pos = G["any"]
        neg = ~d["near"] & ~d["impd"] & (prng(s, 2).random(len(pos)) < 0.04)
        take = pos | neg
        S["X"].append(d["X"][take]); S["pos"].append(pos[take]); S["w"].append(d["w"][take])
        S["C"].append(np.column_stack([G[c][take] for c in CATS])); S["f"].append(np.full(int(take.sum()), FOLD[s], np.int8))
        S["sub"].append(np.full(int(take.sum()), int(s[4:]), np.int16))
        META[s] = dict(runs=d["runs"], sz=d["sz"], hours=d["hours"], n_sec=len(d["X"]))
        del d, G
    S = {k: (np.vstack(v) if k == "X" else np.concatenate(v)) for k, v in S.items()}
    return EFF, NICT, S, META


def fit(S, rows, y, cols, n_est):
    idx = np.flatnonzero(rows)
    m = det_model()
    m.set_params(n_estimators=n_est, n_jobs=JOBS)
    t0 = time.time()
    m.fit(S["X"][np.ix_(idx, cols)], y.astype(int), sample_weight=S["w"][idx])
    TIMES["fit"].append((time.time() - t0, len(idx), len(cols), n_est))
    return (m, list(cols))


def predict(mc, X, impd):
    m, cols = mc
    t0 = time.time()
    p = m.booster_.predict(np.ascontiguousarray(X[:, cols])).astype(np.float32)
    p[impd] = 0.0
    TIMES["predict"].append((time.time() - t0, len(X), m.n_estimators))
    return p


def rand_set(i, size, nf):
    return sorted(int(j) for j in np.random.default_rng(SEED + i).choice(nf, size, replace=False))


def det_names(n_random):
    return ["Fc"] + [f"R{i}" for i in range(1, n_random + 1)] + ["Fother"]


def fit_2a(S, k, Dk, n_random, n_est, nf, cats=CATS):
    tr = S["f"] != k
    M = {}
    for c in cats:
        if Dk[c]["skipped"]:
            continue
        ci = CATS.index(c)
        rows = tr & (~S["pos"] | S["C"][:, ci])
        y = S["C"][rows, ci]
        F = Dk[c]["F"]
        sets = {"Fc": F, **{f"R{i}": rand_set(i, len(F), nf) for i in range(1, n_random + 1)}}
        if not Dk[OTHER[c]]["skipped"]:
            sets["Fother"] = Dk[OTHER[c]]["F"]
        M[c] = {n: fit(S, rows, y, cols, n_est) for n, cols in sets.items()}
    return M


# ============================================================================ event evaluation
def tables_target(scores, meta, subs, thr, target_of):
    """Candidates at the permissive threshold. A candidate overlapping a target seizure is true for it; one that
    overlaps only non-target seizures is dropped (neither true nor false); one overlapping none is false."""
    tabs = {}
    for s in subs:
        c = cands(scores[s], meta[s]["runs"], meta[s]["sz"], thr)
        tgt = target_of[s]
        pos = {int(i): n for n, i in enumerate(tgt)}
        best = np.full(len(tgt), -np.inf)
        false = []
        for v, h in zip(c["score"], c["hits"]):
            if not h:
                false.append(v)
                continue
            for i in h:
                if int(i) in pos:
                    best[pos[int(i)]] = max(best[pos[int(i)]], v)
        tabs[s] = dict(false=np.sort(np.array(false, float))[::-1], best=best)
    return tabs


def thr_prob(scores, meta, subs, hours):
    P = {s: dict(x=scores[s], runs=meta[s]["runs"], sz=meta[s]["sz"]) for s in subs}
    return thr_rp1(P, "x", subs, hours, E4.FP_PERM)


def thr_real(scores, meta, subs, hours, n_iter=18):
    """Permissive threshold for real-valued scores: bisection over quantiles of the valid seconds (sentinel out)."""
    pool = np.concatenate([scores[s][::17] for s in subs])
    pool = pool[np.isfinite(pool) & (pool > SENT / 2)]
    P = {s: dict(x=scores[s], runs=meta[s]["runs"], sz=meta[s]["sz"]) for s in subs}
    lo_q, hi_q = 0.5, 1.0
    for _ in range(n_iter):
        mid = (lo_q + hi_q) / 2
        if E4.n_false(P, "x", subs, float(np.quantile(pool, mid))) / hours * 24 > E4.FP_PERM:
            lo_q = mid
        else:
            hi_q = mid
    return float(np.quantile(pool, hi_q))


def pooled(tabs, subs, hours_of, fa):
    fs = np.concatenate([tabs[s]["false"] for s in subs]) if subs else np.array([])
    h = sum(hours_of[s] for s in subs)
    tau = cutoff(fs, h, fa)
    n = sum(len(tabs[s]["best"]) for s in subs)
    k = sum(int((tabs[s]["best"] > tau).sum()) for s in subs)
    return (k / n if n else float("nan")), tau


def patient_weighted(tabs, subs, hours_of, fa, sel=None):
    """One cutoff from the pooled false scores; mean over patients of each patient's share of (selected) seizures
    caught. sel: optional per-patient boolean mask over that patient's target seizures (subgroups)."""
    fs = np.concatenate([tabs[s]["false"] for s in subs]) if subs else np.array([])
    tau = cutoff(fs, sum(hours_of[s] for s in subs), fa)
    sh = []
    for s in subs:
        b = tabs[s]["best"] if sel is None else tabs[s]["best"][sel[s]]
        if len(b):
            sh.append(float((b > tau).mean()))
    return float(np.mean(sh)) if sh else float("nan")


def ci95(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) > 10 else None


# ============================================================================ Stage 2A (Idea D)
def score_2a(d, M_c, cols_order):
    """n x len(cols_order) matrix of one patient's scores for one category (NaN column if a model is missing)."""
    out = np.full((len(d["X"]), len(cols_order)), np.nan, np.float32)
    for j, n in enumerate(cols_order):
        if n in M_c:
            out[:, j] = predict(M_c[n], d["X"], d["impd"])
    return out


def d1_values(EFF, NICT, subs, Dsets, feat=None):
    """D1 per held-out patient: share of F_c features (or one feature) whose within-patient effect has the training
    direction, averaged over the patient's categories (>= 20 ictal s); returns {sub: value}."""
    out = {}
    for s in subs:
        Dk = Dsets[FOLD[s]]
        vals = []
        for c in CATS:
            if Dk[c]["skipped"] or NICT[s].get(c, 0) < 20 or c not in EFF[s]:
                continue
            F = [feat] if feat is not None else Dk[c]["F"]
            a = EFF[s][c][F]
            ok = np.isfinite(a)
            if ok.any():
                vals.append(float(np.mean(np.sign(a[ok] - 0.5) == Dk[c]["d"][F][ok])))
        if vals:
            out[s] = float(np.mean(vals))
    return out


def run_2a(subs, ev, EFF, NICT, S, META, Dsets, folds, n_random, n_est, n_boot, nf, plant=None, work=None, pairs=PAIRS):
    """Fit, score (cohort patients only: >= 20 ictal s of c), threshold and tabulate every category; returns the
    per-category tables plus all106 scores of every patient (kept for Idea E)."""
    t0 = time.time()
    names = det_names(n_random)
    all106 = {}
    res_cat, tabs_cat, cohort_of = {}, {}, {}
    M106 = {k: fit(S, S["f"] != k, S["pos"][S["f"] != k], list(range(nf)), n_est) for k in folds}
    log(f"2A: all106 fitted ({time.time() - t0:.0f} s)")
    for pair in pairs:
        M = {k: fit_2a(S, k, Dsets[k], n_random, n_est, nf, cats=pair) for k in folds}
        log(f"2A {pair}: {sum(len(v) for m in M.values() for v in m.values())} models fitted ({time.time() - t0:.0f} s, peak {peak_mb():.0f} MB)")
        scores = {c: {} for c in pair}
        for s in subs:
            k = FOLD[s]
            need = [c for c in pair if c in M[k]]
            if not need and s in all106:
                continue
            d = load_patient(s, ev, plant)
            if s not in all106:
                all106[s] = predict(M106[k], d["X"], d["impd"])
            for c in need:
                if NICT[s].get(c, 0) >= 20:                 # cohort rule (spec): held-out patients with >= 20 ictal s of c
                    scores[c][s] = score_2a(d, M[k][c], names)
            del d
        log(f"2A {pair}: scored ({time.time() - t0:.0f} s, peak {peak_mb():.0f} MB)")
        for c in pair:
            coh = sorted(scores[c])
            cohort_of[c] = coh
            if not coh:
                continue
            cm = {s: cat_masks(META[s]["sz"])[c].to_numpy() for s in coh}
            target = {s: META[s]["sz"]["sz_id"].to_numpy()[cm[s]] for s in coh}
            hours = sum(META[s]["hours"] for s in coh)
            tabs = {}
            for j, n in enumerate(names + ["all106"]):
                if n == "all106":
                    sc, have = {s: all106[s] for s in coh}, coh
                else:
                    have = [s for s in coh if np.isfinite(scores[c][s][0, j])]
                    sc = {s: scores[c][s][:, j] for s in have}
                if not have:
                    continue
                h = sum(META[s]["hours"] for s in have)
                thr = thr_prob(sc, META, have, h)
                tabs[n] = (tables_target(sc, META, have, thr, target), have, thr)
            tabs_cat[c] = tabs
            res_cat[c] = dict(n_patients=len(coh), n_seizures=int(sum(len(target[s]) for s in coh)), hours=hours)
            if work is not None:                            # Stage-2A scores are fixed: write them before any D metric
                np.savez_compressed(Path(work) / f"s5_2A_thresholds_{c}.npz", **{n: v[2] for n, v in tabs.items()})
        del scores
        log(f"2A {pair}: tabulated ({time.time() - t0:.0f} s)")
    return dict(tabs=tabs_cat, cohort=cohort_of, info=res_cat, all106=all106, names=names, runtime_s=time.time() - t0)


def d_metrics(R2A, EFF, NICT, META, subs, Dsets, folds, n_random, n_boot, nf, plant_idx=None):
    names, tabs_cat, cohort = R2A["names"], R2A["tabs"], R2A["cohort"]
    hours_of = {s: META[s]["hours"] for s in subs}
    rnames = [n for n in names if n.startswith("R")]
    cats_eval = [c for c in CATS if c in tabs_cat and "Fc" in tabs_cat[c]]

    def gains(fa, pick=None, extras=True):
        per = {}
        for c in cats_eval:
            T = tabs_cat[c]
            sub_c = [s for s in (pick if pick is not None else cohort[c]) if s in set(T["Fc"][1])]
            if not sub_c:
                continue
            fc = pooled(T["Fc"][0], sub_c, hours_of, fa)[0]
            rs = [pooled(T[r][0], [s for s in sub_c if s in T[r][0]], hours_of, fa)[0] for r in rnames if r in T]
            per[c] = dict(Fc=fc, R_median=float(np.nanmedian(rs)) if rs else float("nan"), gain=fc - float(np.nanmedian(rs)) if rs else float("nan"))
            for extra in (("Fother", "all106") if extras else ()):
                if extra in T:
                    ss = [s for s in sub_c if s in T[extra][0]]
                    per[c][extra] = pooled(T[extra][0], ss, hours_of, fa)[0] if ss else float("nan")
        g = [v["gain"] for v in per.values() if np.isfinite(v["gain"])]
        return per, (float(np.mean(g)) if g else float("nan"))

    union = sorted(set().union(*[set(cohort[c]) for c in cats_eval])) if cats_eval else []
    out = {}
    for fa in FA_LEVELS:
        per, mean_gain = gains(fa)
        nb = n_boot if fa == PRIMARY else max(n_boot // 4, 50)
        rng = np.random.default_rng(SEED + int(fa))
        draws, draws_c = [], {c: [] for c in per}
        for _ in range(nb):
            pick = list(rng.choice(union, len(union)))
            p, m = gains(fa, pick, extras=False)
            draws.append(m)
            for c in per:
                draws_c[c].append(p.get(c, {}).get("gain", np.nan))
        out[str(int(fa))] = dict(per_category=per, D2=mean_gain, D2_ci95=ci95(draws),
                                 per_category_ci95={c: ci95(v) for c, v in draws_c.items()})
    # D1
    d1p = d1_values(EFF, NICT, subs, Dsets)
    vals = np.array([d1p[s] for s in sorted(d1p)])
    keys = sorted(d1p)
    rng = np.random.default_rng(SEED + 1)
    d1_draws = [float(np.mean(vals[rng.integers(0, len(vals), len(vals))])) for _ in range(n_boot)] if len(vals) else []
    D1 = float(np.mean(vals)) if len(vals) else float("nan")
    d1_cat = {}
    for c in CATS:
        v = []
        for s in subs:
            Dk = Dsets[FOLD[s]]
            if Dk[c]["skipped"] or NICT[s].get(c, 0) < 20 or c not in EFF[s]:
                continue
            a = EFF[s][c][Dk[c]["F"]]
            ok = np.isfinite(a)
            if ok.any():
                v.append(float(np.mean(np.sign(a[ok] - 0.5) == Dk[c]["d"][Dk[c]["F"]][ok])))
        d1_cat[c] = dict(n_patients=len(v), share=float(np.mean(v)) if v else float("nan"))
    # top-5-seizure patients removed (sensitivity check)
    nsz = {s: len(META[s]["sz"]) for s in subs}
    top5 = sorted(subs, key=lambda s: -nsz[s])[:5]
    keep = [s for s in union if s not in top5]
    per5, m5 = gains(PRIMARY, keep)
    v5 = [d1p[s] for s in keys if s not in top5]
    res = dict(D1=D1, D1_ci95=ci95(d1_draws), D1_n_patients=len(vals), D1_per_category=d1_cat,
               D1_pass=bool(D1 >= 0.70 and ci95(d1_draws) and ci95(d1_draws)[0] > 0.60),
               D2=out[str(int(PRIMARY))]["D2"], D2_ci95=out[str(int(PRIMARY))]["D2_ci95"],
               D2_pass=bool(np.isfinite(out[str(int(PRIMARY))]["D2"]) and out[str(int(PRIMARY))]["D2"] >= 0.05
                            and out[str(int(PRIMARY))]["D2_ci95"] and out[str(int(PRIMARY))]["D2_ci95"][0] > 0),
               categories_evaluated=cats_eval, categories_left_out=[c for c in CATS if c not in cats_eval],
               by_level=out, top5_removed=dict(patients=top5, D2_at_24=m5, per_category=per5,
                                               D1=float(np.mean(v5)) if v5 else float("nan")))
    if plant_idx is not None:
        pv = d1_values(EFF, NICT, subs, Dsets, feat=plant_idx)
        res["planted_transfer_share"] = float(np.mean(list(pv.values()))) if pv else float("nan")
    return res


# ============================================================================ Stage 2B (Idea E)
def scaling(d, cols, w_end):
    """Causal per-patient centre (median) and scale (1.4826 MAD) over seconds up to offset_1 + 60 s (impedance out);
    fewer than 1,800 valid seconds there: the patient's first 1,800 valid seconds."""
    valid = ~d["impd"]
    idx = np.flatnonzero(valid[:w_end + 1])
    if len(idx) < 1800:
        idx = np.flatnonzero(valid)[:1800]
    V = d["X"][np.ix_(idx, cols)].astype(np.float64)
    with np.errstate(all="ignore"):
        c = np.nanmedian(V, axis=0)
        sc = 1.4826 * np.nanmedian(np.abs(V - c), axis=0)
    sc = np.maximum(np.nan_to_num(sc, nan=1.0), 1e-6)
    return c, sc


def scaled(d, cols, c, sc):
    Z = (d["X"][:, cols].astype(np.float64) - c) / sc
    Z = np.clip(Z, -10, 10)
    Z[~np.isfinite(Z)] = 0.0                                # missing value or unscalable feature: neutral (centre)
    return Z


def template(d, Z, a, b):
    rows = np.arange(a, b)
    rows = rows[d["szm"][rows] & ~d["impd"][rows]]
    if len(rows) < 5:
        return None
    return np.median(Z[rows], axis=0)


def cosine(Z, mu):
    if mu is None:
        return np.zeros(len(Z), np.float32)
    nm = np.linalg.norm(mu)
    nz = np.linalg.norm(Z, axis=1)
    den = nz * nm
    with np.errstate(all="ignore"):
        p = np.where(den > 0, (Z @ mu) / den, 0.0)
    return p.astype(np.float32)


def fit_2b(S, folds, Esets, n_est):
    Mo, Mi = {}, {}
    for k in folds:
        F = Esets[k]["F_shared"]
        Mo[k] = fit(S, S["f"] != k, S["pos"][S["f"] != k], F, n_est)
        Mi[k] = {}
        for j in folds:
            if j != k:
                rows = (S["f"] != k) & (S["f"] != j)
                Mi[k][j] = fit(S, rows, S["pos"][rows], F, n_est)
    return Mo, Mi


def personal(d, cols):
    sid1, a, b, w_end = first_seizure(d)
    c, sc = scaling(d, cols, w_end)
    Z = scaled(d, cols, c, sc)
    mu = template(d, Z, a, b)
    post = np.arange(len(Z)) > w_end
    return dict(sid1=sid1, w_end=w_end, centre=c, scale=sc, Z=Z, mu=mu, post=post)


def train_role(subs_multi, ev, folds, Esets, Mi, plant=None):
    """Each multi-seizure patient, for every outer fold where it is a training patient: own template (kept for the
    other-patient control), own P and inner-fold S_shared over its post-Seizure-1 seconds (for z_train)."""
    acc = {k: np.zeros(6) for k in folds}                  # n, sumS, sumS2, n, sumP, sumP2
    TPL = {k: {} for k in folds}
    for q in subs_multi:
        d = load_patient(q, ev, plant)
        for k in folds:
            if k == FOLD[q]:
                continue
            pr = personal(d, Esets[k]["F_pers"])
            if pr["mu"] is not None:
                TPL[k][q] = pr["mu"]
            P = cosine(pr["Z"], pr["mu"])
            Sx = predict(Mi[k][FOLD[q]], d["X"], d["impd"]).astype(np.float64)
            m = pr["post"] & ~d["impd"]
            acc[k] += [m.sum(), Sx[m].sum(), (Sx[m] ** 2).sum(), m.sum(), P[m].astype(np.float64).sum(), (P[m].astype(np.float64) ** 2).sum()]
        del d
    Z = {}
    for k in folds:
        n, s1, s2, n2, p1, p2 = acc[k]
        Z[k] = dict(mS=s1 / max(n, 1), sdS=float(np.sqrt(max(s2 / max(n, 1) - (s1 / max(n, 1)) ** 2, 1e-12))),
                    mP=p1 / max(n2, 1), sdP=float(np.sqrt(max(p2 / max(n2, 1) - (p1 / max(n2, 1)) ** 2, 1e-12))), n=int(n))
    return Z, TPL


def control_of(p, TPL_k):
    pool = sorted(TPL_k)
    if not pool:
        return None
    return pool[int(np.random.default_rng(SEED + int(p[4:])).integers(len(pool)))]


def heldout_role(p, ev, Esets, Mo, Zs, TPL, all106, plant=None, keep_debug=False):
    """Scores of one held-out multi-seizure patient on its post-Seizure-1 window (other seconds: SENT)."""
    d = load_patient(p, ev, plant)
    k = FOLD[p]
    pr = personal(d, Esets[k]["F_pers"])
    P = cosine(pr["Z"], pr["mu"])
    q = control_of(p, TPL[k])
    Px = cosine(pr["Z"], TPL[k][q] if q is not None else None)
    S = predict(Mo[k], d["X"], d["impd"])
    z = Zs[k]
    keep = pr["post"] & ~d["impd"]
    zS = (S - z["mS"]) / z["sdS"]
    out = {"S_shared": S, "P": P, "S_hybrid": zS + ALPHA * (P - z["mP"]) / z["sdP"],
           "S_hybrid_x": zS + ALPHA * (Px - z["mP"]) / z["sdP"], "all106": all106}
    out = {n: np.where(keep, v, SENT).astype(np.float32) for n, v in out.items()}
    info = dict(sid1=pr["sid1"], w_end=pr["w_end"], hours_post=float(pr["post"].sum() / 3600.0),
                template_ok=pr["mu"] is not None, control=q)
    if keep_debug:
        info.update(centre=pr["centre"], scale=pr["scale"], mu=pr["mu"])
    del d
    return out, info


def run_2b(subs, ev, S, META, Esets, folds, all106, n_est, plant=None):
    t0 = time.time()
    Mo, Mi = fit_2b(S, folds, Esets, n_est)
    log(f"2B: {len(folds) + sum(len(v) for v in Mi.values())} models fitted ({time.time() - t0:.0f} s)")
    multi = [s for s in subs if len(META[s]["sz"]) >= 2]
    Zs, TPL = train_role(multi, ev, folds, Esets, Mi, plant)
    log(f"2B: z_train and training templates done ({time.time() - t0:.0f} s, peak {peak_mb():.0f} MB)")
    SC, INFO = {}, {}
    for p in multi:
        SC[p], INFO[p] = heldout_role(p, ev, Esets, Mo, Zs, TPL, all106[p], plant)
    log(f"2B: held-out scores done ({time.time() - t0:.0f} s, peak {peak_mb():.0f} MB)")
    return dict(scores=SC, info=INFO, z=Zs, multi=multi, runtime_s=time.time() - t0,
                n_templates={k: len(v) for k, v in TPL.items()})


def e_metrics(R2B, META, n_boot):
    SC, INFO, coh = R2B["scores"], R2B["info"], R2B["multi"]
    meta = {s: dict(runs=META[s]["runs"], sz=META[s]["sz"]) for s in coh}
    later = {s: META[s]["sz"]["sz_id"].to_numpy()[META[s]["sz"]["sz_id"].to_numpy() != INFO[s]["sid1"]] for s in coh}
    hours_of = {s: INFO[s]["hours_post"] for s in coh}
    hours = sum(hours_of.values())
    dets = ["S_shared", "P", "S_hybrid", "S_hybrid_x", "all106"]
    tabs, thr = {}, {}
    for n in dets:
        sc = {s: SC[s][n] for s in coh}
        thr[n] = thr_real(sc, meta, coh, hours)
        tabs[n] = tables_target(sc, meta, coh, thr[n], later)
    run1 = {s: int(META[s]["sz"].set_index("sz_id").loc[INFO[s]["sid1"], "run"]) for s in coh}
    same = {s: META[s]["sz"].set_index("sz_id").loc[later[s], "run"].to_numpy() == run1[s] for s in coh}
    et = {s: META[s]["sz"]["eventType"].nunique() == 1 for s in coh}
    nsz = {s: len(META[s]["sz"]) for s in coh}
    top5 = sorted(coh, key=lambda s: -nsz[s])[:5]

    def pw(n, fa, subs=coh, sel=None):
        return patient_weighted(tabs[n], subs, hours_of, fa, sel)

    out = {}
    for fa in FA_LEVELS:
        key = str(int(fa))
        row = {}
        for n in dets:
            fs = np.concatenate([tabs[n][s]["false"] for s in coh])
            tau = cutoff(fs, hours, fa)
            row[n] = dict(patient_weighted=pw(n, fa), pooled=pooled(tabs[n], coh, hours_of, fa)[0],
                          false_per_24h=float((fs > tau).sum() / hours * 24) if hours else float("nan"))
        nb = n_boot if fa == PRIMARY else max(n_boot // 4, 50)
        rng = np.random.default_rng(SEED + 100 + int(fa))
        dr = {"S_hybrid-S_shared": [], "S_hybrid-S_hybrid_x": [], "S_hybrid-all106": []}
        for _ in range(nb):
            pick = list(rng.choice(coh, len(coh)))
            v = {n: pw(n, fa, pick) for n in ("S_shared", "S_hybrid", "S_hybrid_x", "all106")}
            dr["S_hybrid-S_shared"].append(v["S_hybrid"] - v["S_shared"])
            dr["S_hybrid-S_hybrid_x"].append(v["S_hybrid"] - v["S_hybrid_x"])
            dr["S_hybrid-all106"].append(v["S_hybrid"] - v["all106"])
        out[key] = dict(detectors=row, diffs={k: dict(point=row[k.split("-")[0]]["patient_weighted"] - row[k.split("-", 1)[1]]["patient_weighted"],
                                                      ci95=ci95(v)) for k, v in dr.items()})
    p = out[str(int(PRIMARY))]
    e1 = p["diffs"]["S_hybrid-S_shared"]
    e1g = p["diffs"]["S_hybrid-all106"]["point"]
    e2 = p["diffs"]["S_hybrid-S_hybrid_x"]
    sub = {}
    for name, sel_fn, pats in (("later seizure in the same recording as Seizure #1", lambda s: same[s], coh),
                               ("later seizure in a subsequent recording", lambda s: ~same[s], coh)):
        sel = {s: sel_fn(s) for s in pats}
        pp = [s for s in pats if sel[s].any()]
        sub[name] = dict(n_patients=len(pp), **{n: pw(n, PRIMARY, pp, sel) for n in dets})
    for name, flag in (("concordant (one seizure type)", True), ("discordant (more than one type)", False)):
        pp = [s for s in coh if et[s] == flag]
        sub[name] = dict(n_patients=len(pp), **({n: pw(n, PRIMARY, pp) for n in dets} if pp else {}))
    keep = [s for s in coh if s not in top5]
    sub["top-5-seizure patients removed"] = dict(n_patients=len(keep), patients_removed=top5, **{n: pw(n, PRIMARY, keep) for n in dets})
    return dict(n_patients=len(coh), n_later_seizures=int(sum(len(v) for v in later.values())), hours_post=hours,
                permissive_threshold=thr, templates_ok=int(sum(INFO[s]["template_ok"] for s in coh)),
                E1=dict(gain=e1["point"], ci95=e1["ci95"], minus_all106=e1g,
                        pass_=bool(np.isfinite(e1["point"]) and e1["point"] >= 0.05 and e1["ci95"] and e1["ci95"][0] > 0 and e1g >= 0)),
                E2=dict(diff=e2["point"], ci95=e2["ci95"],
                        pass_=bool(np.isfinite(e2["point"]) and e2["point"] > 0 and e2["ci95"] and e2["ci95"][0] > 0)),
                by_level=out, subgroups_at_24=sub, z_train=R2B["z"])


# ============================================================================ the run
def run_de(subs_spec, out_dir, smoke=False, n_random=None, n_est=300, n_boot=None, plant=None, tag=None, stages="DE",
           pairs=None):
    """The pre-registered run (STAGE5DE_SPEC.md). Stage 2A (Idea D) is fully scored and its thresholds written
    before Stage 2B (Idea E) reads any Seizure-1 label. Writes s5_ideaD_* and s5_ideaE_* to out_dir.

    Split rule (spec, 'Notebook and compute'): stages='D' with pairs=[i] runs Stage 2A for one category pair and
    saves a part file (s5_D_part_<pair>.pkl); combine_d() joins the four parts into the Idea D result. stages='E'
    runs Stage 2B alone (all106 is fitted there for the reference). Tests, seeds and results are the same either way."""
    t_start = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_random = n_random if n_random is not None else (3 if smoke else 20)
    n_boot = n_boot if n_boot is not None else (200 if smoke else 2000)
    tag = tag if tag is not None else ("_smoke" if smoke else "")
    plant_f = plant_fn(plant) if plant else None
    for k in TIMES:
        TIMES[k].clear()
    ev = events_table()
    info, subs = integrity(patient_set(subs_spec))
    log("integrity", json.dumps(info, default=str))
    folds = sorted({FOLD[s] for s in subs})
    timing = {}

    t = time.time()
    EFF, NICT, S, META = phase1(subs, ev, plant_f)
    nf = S["X"].shape[1]
    names = NAMES + (["A:PLANT_" + plant] if plant else [])
    timing["phase1_s"] = time.time() - t
    log(f"phase 1: {len(subs)} patients, training sample {S['X'].shape}, positives {int(S['pos'].sum())} "
        f"({timing['phase1_s']:.0f} s, peak {peak_mb():.0f} MB)")

    t = time.time()
    Dsets, Esets, ident = {}, {}, {}
    for k in folds:
        train = [s for s in subs if FOLD[s] != k]
        Dsets[k], Esets[k] = discover(EFF, NICT, train, nf)
        ident[k] = identifiability(S, S["f"] != k, nf)
    timing["discovery_s"] = time.time() - t
    log(f"discovery done ({timing['discovery_s']:.0f} s)")

    resD = resE = R2A = None
    run_pairs = PAIRS if pairs is None else tuple(PAIRS[i] for i in pairs)
    if "D" in stages:
        t = time.time()
        R2A = run_2a(subs, ev, EFF, NICT, S, META, Dsets, folds, n_random, n_est, n_boot, nf, plant_f, work=out, pairs=run_pairs)
        timing["stage2A_s"] = time.time() - t
        save_part(out, tag, run_pairs, R2A, EFF, NICT, META, subs, Dsets, ident, names, folds, info, smoke, subs_spec,
                  n_random, n_boot, timing)
        if run_pairs == PAIRS:
            resD = d_metrics(R2A, EFF, NICT, META, subs, Dsets, folds, n_random, n_boot, nf,
                             plant_idx=(nf - 1 if plant == "shared" else None))
            write_d(out, tag, resD, Dsets, ident, names, folds, subs, R2A, info, smoke, subs_spec, n_random, timing)
    if "E" in stages:
        t = time.time()
        multi = [s for s in subs if len(META[s]["sz"]) >= 2]
        a106 = R2A["all106"] if R2A is not None and set(multi) <= set(R2A["all106"]) else \
            all106_scores(multi, ev, S, folds, n_est, nf, plant_f)
        R2B = run_2b(subs, ev, S, META, Esets, folds, a106, n_est, plant_f)
        timing["stage2B_s"] = time.time() - t
        resE = e_metrics(R2B, META, n_boot)
        write_e(out, tag, resE, Esets, ident, names, folds, subs, info, smoke, subs_spec, timing)
    timing["total_s"] = time.time() - t_start
    timing["peak_mb"] = peak_mb()
    timing["fits"] = len(TIMES["fit"])
    timing["fit_s_total"] = float(sum(x[0] for x in TIMES["fit"]))
    timing["predict_s_total"] = float(sum(x[0] for x in TIMES["predict"]))
    timing["predict_rows_total"] = int(sum(x[1] for x in TIMES["predict"]))
    timing["load_s_total"] = float(sum(x[0] for x in TIMES["load"]))
    timing["n_seconds"] = int(sum(META[s]["n_sec"] for s in subs))
    timing["train_rows"] = int(len(S["pos"]))
    (out / f"s5_timing{tag}.json").write_text(json.dumps(timing, indent=1, default=float))
    log("timing", json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in timing.items()}))
    return dict(D=resD, E=resE, timing=timing, Dsets=Dsets, Esets=Esets, names=names)


def all106_scores(subs_e, ev, S, folds, n_est, nf, plant=None):
    """The reference all106 (all seizures, all features), out of fold, for the Idea E patients (E-only notebook)."""
    M106 = {k: fit(S, S["f"] != k, S["pos"][S["f"] != k], list(range(nf)), n_est) for k in folds}
    out = {}
    for s in subs_e:
        d = load_patient(s, ev, plant)
        out[s] = predict(M106[FOLD[s]], d["X"], d["impd"])
        del d
    log(f"all106 scored for {len(out)} patients")
    return out


def save_part(out, tag, pairs, R2A, EFF, NICT, META, subs, Dsets, ident, names, folds, info, smoke, spec, n_random,
              n_boot, timing):
    import pickle
    lab = "_".join(a.replace("-", "") for a, _ in pairs) if pairs != PAIRS else "all"
    meta = {s: dict(runs=m["runs"], sz=m["sz"], hours=m["hours"], n_sec=m["n_sec"]) for s, m in META.items()}
    R = {k: v for k, v in R2A.items() if k != "all106"}
    doc = dict(engine=ENGINE5, env=env_info5(), pairs=[list(p) for p in pairs], R2A=R, EFF=EFF, NICT=NICT, META=meta,
               subs=subs, Dsets=Dsets, ident=ident, names=names, folds=folds, info=info, smoke=smoke, spec=spec,
               n_random=n_random, n_boot=n_boot, timing=dict(timing))
    path = Path(out) / f"s5_D_part_{lab}{tag}.pkl"
    with open(path, "wb") as fh:
        pickle.dump(doc, fh, protocol=4)
    log(f"saved {path.name} ({path.stat().st_size / 1e6:.0f} MB)")
    return path


def _same_sets(a, b):
    for k in a:
        for c in CATS:
            x, y = a[k][c], b[k][c]
            if x["skipped"] != y["skipped"] or (not x["skipped"] and (x["F"] != y["F"] or not np.array_equal(x["d"], y["d"]))):
                return False
    return True


def combine_d(part_paths, out_dir, tag=None):
    """Join the Stage-2A parts (one per category pair) into the Idea D result. Refuses parts that disagree on
    patients, engine, feature list or discovered sets (they must come from identical runs)."""
    import pickle
    parts = [pickle.load(open(p, "rb")) for p in part_paths]
    P0 = parts[0]
    for q in parts[1:]:
        if q["subs"] != P0["subs"] or q["names"] != P0["names"] or q["engine"] != P0["engine"] \
                or q["n_random"] != P0["n_random"] or not _same_sets(q["Dsets"], P0["Dsets"]):
            raise SystemExit("parts disagree (patients, engine, features, random sets or discovered sets)")
    got = [tuple(p) for q in parts for p in q["pairs"]]
    if sorted(got) != sorted(PAIRS):
        raise SystemExit(f"need each category pair exactly once, got {got}")
    R2A = dict(tabs={}, cohort={}, info={}, names=P0["R2A"]["names"], runtime_s=sum(q["R2A"]["runtime_s"] for q in parts))
    for q in parts:
        for key in ("tabs", "cohort", "info"):
            R2A[key].update(q["R2A"][key])
    tag = tag if tag is not None else ("_smoke" if P0["smoke"] else "")
    timing = {"stage2A_s": R2A["runtime_s"], **{f"part_{i}_total_s": sum(v for k, v in q["timing"].items() if k.endswith("_s"))
                                                for i, q in enumerate(parts)}}
    res = d_metrics(R2A, P0["EFF"], P0["NICT"], P0["META"], P0["subs"], P0["Dsets"], P0["folds"], P0["n_random"],
                    P0["n_boot"], len(P0["names"]))
    res["combined_from"] = [Path(p).name for p in part_paths]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_d(out, tag, res, P0["Dsets"], P0["ident"], P0["names"], P0["folds"], P0["subs"], R2A, P0["info"], P0["smoke"],
            P0["spec"], P0["n_random"], timing)
    return res


def _fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{x:.3f}"


def _ci(c):
    return "-" if not c else f"{c[0]:.3f} to {c[1]:.3f}"


def write_d(out, tag, res, Dsets, ident, names, folds, subs, R2A, info, smoke, spec, n_random, timing):
    sel = {}
    for c in CATS:
        cnt = {}
        for k in folds:
            if not Dsets[k][c]["skipped"]:
                for j in Dsets[k][c]["F"]:
                    cnt[j] = cnt.get(j, 0) + 1
        idm = np.nanmean(np.vstack([ident[k] for k in folds]), axis=0)
        fam = {}
        for j, n in cnt.items():
            fam[family(names[j])] = fam.get(family(names[j]), 0) + n
        sel[c] = dict(skipped_folds=[k for k in folds if Dsets[k][c]["skipped"]],
                      features={names[j]: dict(folds=n, identifiability=float(idm[j])) for j, n in sorted(cnt.items(), key=lambda x: -x[1])},
                      families=fam, per_fold={str(k): [names[j] for j in Dsets[k][c]["F"]] for k in folds if not Dsets[k][c]["skipped"]},
                      rules={str(k): Dsets[k][c]["rule"] for k in folds if not Dsets[k][c]["skipped"]},
                      counting_training_patients={str(k): Dsets[k][c]["n_pat"] for k in folds})
    jac = {}
    for a, b in PAIRS:
        v = [len(set(Dsets[k][a]["F"]) & set(Dsets[k][b]["F"])) / len(set(Dsets[k][a]["F"]) | set(Dsets[k][b]["F"]))
             for k in folds if not Dsets[k][a]["skipped"] and not Dsets[k][b]["skipped"]]
        jac[f"{a}|{b}"] = float(np.mean(v)) if v else float("nan")
    doc = dict(stage="5", idea="D", spec="STAGE5DE_SPEC.md", smoke=smoke, patient_set=spec, n_patients=len(subs),
               integrity=info, env=env_info5(), n_features=len(names), n_random=n_random, leakage_rules=LEAKAGE_RULES,
               cohorts={c: R2A["info"].get(c) for c in CATS}, sets=sel, jaccard_pairs=jac, **res, timing=timing)
    (out / f"s5_ideaD_metrics{tag}.json").write_text(json.dumps(doc, indent=1, default=float))
    L24 = res["by_level"][str(int(PRIMARY))]["per_category"]
    md = [f"# Stage 5, Idea D: category feature sets transfer blindly{' (SMOKE TEST, not a result)' if smoke else ''}", "",
          f"{len(subs)} patients ({spec}), {len(names)} features, {n_random} random sets per category. {ENGINE5}. "
          "Bars fixed in STAGE5DE_SPEC.md.", "",
          md_table(["Test", "Bar", "Result", "95% interval", "Verdict"], [
              ["D1 transfer (share of F_c features with the training direction, mean over held-out patients)",
               ">= 0.70, lower bound > 0.60", _fmt(res["D1"]), _ci(res["D1_ci95"]), "**pass**" if res["D1_pass"] else "fail"],
              ["D2 responsibility (D_c[F_c] - median D_c[R_i], c-seizures, 24 false / 24 h, mean over categories)",
               ">= +0.05, lower bound > 0", _fmt(res["D2"]), _ci(res["D2_ci95"]), "**pass**" if res["D2_pass"] else "fail"]]),
          "", "Per category at 24 false / 24 h (pooled event sensitivity on c-seizures; other categories neither true nor false):", "",
          md_table(["Category", "Patients", "Seizures", "D1", "D_c[F_c]", "median R_i", "gain", "gain 95%", "D_c[F_c']", "all106"],
                   [[c, (R2A["info"].get(c) or {}).get("n_patients", 0), (R2A["info"].get(c) or {}).get("n_seizures", 0),
                     _fmt(res["D1_per_category"][c]["share"]), _fmt(L24.get(c, {}).get("Fc")), _fmt(L24.get(c, {}).get("R_median")),
                     _fmt(L24.get(c, {}).get("gain")), _ci(res["by_level"][str(int(PRIMARY))]["per_category_ci95"].get(c)),
                     _fmt(L24.get(c, {}).get("Fother")), _fmt(L24.get(c, {}).get("all106"))] for c in CATS]),
          "", "D2 at every operating point: " + "; ".join(f"{fa} / 24 h: {_fmt(v['D2'])} ({_ci(v['D2_ci95'])})" for fa, v in res["by_level"].items()),
          "", f"Categories left out (skipped in every fold): {', '.join(res['categories_left_out']) or 'none'}.",
          f"Pair overlap (Jaccard of F_c, mean over folds): " + ", ".join(f"{k} {_fmt(v)}" for k, v in jac.items()) + ".",
          f"Top-5-seizure patients removed ({', '.join(res['top5_removed']['patients'])}): D2 {_fmt(res['top5_removed']['D2_at_24'])}, "
          f"D1 {_fmt(res['top5_removed']['D1'])}.", "", "Responsible sets (feature: folds selected / 5, patient-identifiability AUROC):", ""]
    for c in CATS:
        f = sel[c]["features"]
        md.append(f"- **{c}** (families {sel[c]['families']}; skipped in folds {sel[c]['skipped_folds'] or 'none'}): "
                  + ", ".join(f"{n} {v['folds']} / {_fmt(v['identifiability'])}" for n, v in list(f.items())[:20]))
    md += ["", "Leakage rules (checked in code):", ""] + [f"- {r}" for r in LEAKAGE_RULES]
    md += ["", f"Runtime up to Stage 2A: {sum(v for k, v in timing.items() if k.endswith('_s')) / 60:.0f} min."]
    (out / f"s5_ideaD_summary{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def write_e(out, tag, res, Esets, ident, names, folds, subs, info, smoke, spec, timing):
    idm = np.nanmean(np.vstack([ident[k] for k in folds]), axis=0)
    part = {}
    for key in ("F_shared", "F_pers"):
        cnt = {}
        for k in folds:
            for j in Esets[k][key]:
                cnt[j] = cnt.get(j, 0) + 1
        fam = {}
        for j, n in cnt.items():
            fam[family(names[j])] = fam.get(family(names[j]), 0) + n
        ids = [idm[j] for k in folds for j in Esets[k][key]]
        part[key] = dict(features={names[j]: dict(folds=n, identifiability=float(idm[j])) for j, n in sorted(cnt.items(), key=lambda x: -x[1])},
                         families=fam, mean_identifiability=float(np.nanmean(ids)) if ids else float("nan"),
                         per_fold={str(k): [names[j] for j in Esets[k][key]] for k in folds},
                         rules={str(k): Esets[k]["rule_shared" if key == "F_shared" else "rule_pers"] for k in folds})
    doc = dict(stage="5", idea="E", spec="STAGE5DE_SPEC.md", smoke=smoke, patient_set=spec, n_patients_all=len(subs),
               integrity=info, env=env_info5(), n_features=len(names), alpha=ALPHA, leakage_rules=LEAKAGE_RULES,
               partition=part, **res, timing=timing)
    (out / f"s5_ideaE_metrics{tag}.json").write_text(json.dumps(doc, indent=1, default=float))
    L = res["by_level"]
    md = [f"# Stage 5, Idea E: one-shot personalisation{' (SMOKE TEST, not a result)' if smoke else ''}", "",
          f"{res['n_patients']} held-out patients with >= 2 seizures ({spec}), {res['n_later_seizures']} later seizures, "
          f"{res['hours_post']:.0f} h after offset_1 + 60 s. alpha = {ALPHA}. {ENGINE5}. Bars fixed in STAGE5DE_SPEC.md.", "",
          md_table(["Test", "Bar", "Result", "95% interval", "Verdict"], [
              ["E1 S_hybrid - S_shared (patient-weighted, 24 false / 24 h); and S_hybrid - all106",
               ">= +0.05, lower bound > 0; and >= 0", f"{_fmt(res['E1']['gain'])}; {_fmt(res['E1']['minus_all106'])}",
               _ci(res["E1"]["ci95"]), "**pass**" if res["E1"]["pass_"] else "fail"],
              ["E2 S_hybrid - S_hybrid_x (other patient's template)", "> 0, lower bound > 0", _fmt(res["E2"]["diff"]),
               _ci(res["E2"]["ci95"]), "**pass**" if res["E2"]["pass_"] else "fail"]]),
          "", "Patient-weighted sensitivity (pooled in brackets) on post-Seizure-1 recordings:", "",
          md_table(["Score"] + [f"{fa} / 24 h" for fa in L],
                   [[n] + [f"{_fmt(L[fa]['detectors'][n]['patient_weighted'])} ({_fmt(L[fa]['detectors'][n]['pooled'])})" for fa in L]
                    for n in ("S_shared", "P", "S_hybrid", "S_hybrid_x", "all106")]),
          "", "Subgroups at 24 false / 24 h (patient-weighted):", "",
          md_table(["Subgroup", "Patients", "S_shared", "P", "S_hybrid", "S_hybrid_x", "all106"],
                   [[k, v["n_patients"]] + [_fmt(v.get(n)) for n in ("S_shared", "P", "S_hybrid", "S_hybrid_x", "all106")]
                    for k, v in res["subgroups_at_24"].items()]),
          "", f"Templates built (>= 5 valid ictal s in Seizure #1): {res['templates_ok']} of {res['n_patients']}.", "",
          "Partition (feature: folds / 5, patient-identifiability AUROC):", ""]
    for key in ("F_shared", "F_pers"):
        p = part[key]
        md.append(f"- **{key}** (mean identifiability {_fmt(p['mean_identifiability'])}; families {p['families']}): "
                  + ", ".join(f"{n} {v['folds']} / {_fmt(v['identifiability'])}" for n, v in list(p["features"].items())[:30]))
    md += ["", "Leakage rules (checked in code):", ""] + [f"- {r}" for r in LEAKAGE_RULES]
    (out / f"s5_ideaE_summary{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")


# ============================================================================ pre-handover checks (local)
def shuffle_events(ev, subs_h, mode, META=None, seed=SEED + 7):
    """Leakage-test labels for the given held-out patients. mode 'all': every seizure moved to a random run and onset.
    mode 'after': Seizure #1 kept, later seizures moved to random onsets after offset_1 + 60 s."""
    ev = ev.copy()
    rng = np.random.default_rng(seed)
    runs = pd.read_csv(E4.INDEX / "runs.csv")
    for s in subs_h:
        rr = runs[runs["sub"] == s].sort_values("run")
        idx = ev.index[(ev["sub"] == s) & ev["eventType"].str.startswith("sz")]
        if mode == "all":
            for i in idx:
                r = rr.iloc[rng.integers(len(rr))]
                dur = float(ev.at[i, "duration"])
                ev.at[i, "run"] = int(r["run"])
                ev.at[i, "onset"] = float(rng.uniform(0, max(float(r["rec_dur"]) - dur - 1, 1)))
        else:
            z = ev.loc[idx].sort_values(["run", "onset"], kind="stable")
            r1, end1 = int(z.iloc[0]["run"]), float(z.iloc[0]["onset"] + z.iloc[0]["duration"]) + 61
            for i in z.index[1:]:
                dur = float(ev.at[i, "duration"])
                cand = rr[rr["run"] >= r1]
                r = cand.iloc[rng.integers(len(cand))]
                lo = end1 if int(r["run"]) == r1 else 0.0
                hi = max(float(r["rec_dur"]) - dur - 1, lo + 1)
                ev.at[i, "run"] = int(r["run"])
                ev.at[i, "onset"] = float(rng.uniform(lo, hi))
    return ev


def leak_test_D(subs, k, n_est=40, n_random=2):
    ev = events_table()
    ho = [s for s in subs if FOLD[s] == k]
    train = [s for s in subs if FOLD[s] != k]
    outs = []
    for e, rel in ((ev, ()), (shuffle_events(ev, ho, "all"), tuple(ho))):
        EFF, NICT, S, META = phase1(subs, e, relabel=rel)
        nf = S["X"].shape[1]
        Dk, _ = discover(EFF, NICT, train, nf)
        M = fit_2a(S, k, Dk, n_random, n_est, nf)
        M106 = fit(S, S["f"] != k, S["pos"][S["f"] != k], list(range(nf)), n_est)
        sc = {}
        for s in ho:                                       # every held-out patient, every category (no cohort rule)
            d = load_patient(s, e, relabel=s in rel)
            sc[s] = {c: score_2a(d, M[c], det_names(n_random)) for c in M}
            sc[s]["all106"] = predict(M106, d["X"], d["impd"])
        outs.append(({c: (None if Dk[c]["skipped"] else list(Dk[c]["F"])) for c in CATS}, sc,
                     {s: META[s]["sz"][["run", "onset"]].to_numpy() for s in ho}))
    (F0, s0, z0), (F1, s1, z1) = outs
    same_F = F0 == F1
    same_s = all(np.array_equal(s0[s][c], s1[s][c], equal_nan=True) for s in ho for c in s0[s])
    labels_changed = all(not np.array_equal(z0[s], z1[s]) for s in ho if len(z0[s]))
    return dict(fold=k, heldout=ho, F_c_identical=same_F, scores_identical=same_s, labels_changed=labels_changed,
                pass_=bool(same_F and same_s and labels_changed))


def leak_test_E(subs, k, n_est=40):
    ev = events_table()
    ho_all = [s for s in subs if FOLD[s] == k]
    outs = []
    for e in (ev, None):
        if e is None:
            ho_multi = [s for s in ho_all if (ev["sub"].eq(s) & ev["eventType"].str.startswith("sz")).sum() >= 2]
            e = shuffle_events(ev, ho_multi, "after")
        EFF, NICT, S, META = phase1(subs, e, relabel=tuple(ho_all) if e is not ev else ())
        nf = S["X"].shape[1]
        folds = sorted({FOLD[s] for s in subs})
        Esets = {}
        for kk in folds:
            _, Esets[kk] = discover(EFF, NICT, [s for s in subs if FOLD[s] != kk], nf)
        Mo, Mi = fit_2b(S, folds, Esets, n_est)
        M106 = fit(S, S["f"] != k, S["pos"][S["f"] != k], list(range(nf)), n_est)
        multi = [s for s in subs if len(META[s]["sz"]) >= 2]
        Zs, TPL = train_role([s for s in multi if FOLD[s] != k], e, folds, Esets, Mi)
        res = {}
        for p in [s for s in multi if FOLD[s] == k]:
            d = load_patient(p, e)
            a106 = predict(M106, d["X"], d["impd"])
            del d
            sc, inf = heldout_role(p, e, Esets, Mo, Zs, TPL, a106, keep_debug=True)
            res[p] = (sc["S_hybrid"], sc["S_hybrid_x"], inf["centre"], inf["scale"], inf["mu"])
        outs.append((list(Esets[k]["F_shared"]), list(Esets[k]["F_pers"]), res))
    (Fs0, Fp0, r0), (Fs1, Fp1, r1) = outs
    eq = lambda a, b: (a is None and b is None) or (a is not None and b is not None and np.array_equal(a, b, equal_nan=True))
    same = {p: [eq(x, y) for x, y in zip(r0[p], r1[p])] for p in r0}
    ok = Fs0 == Fs1 and Fp0 == Fp1 and set(r0) == set(r1) and all(all(v) for v in same.values())
    return dict(fold=k, heldout_multi=sorted(r0), F_shared_identical=Fs0 == Fs1, F_pers_identical=Fp0 == Fp1,
                per_patient_identical={p: dict(zip(["S_hybrid", "S_hybrid_x", "centre", "scale", "mu"], v)) for p, v in same.items()},
                pass_=bool(ok))
