"""Stage 3 shared helpers (STAGE3_SPEC.md): pilot data loading, seizure groups, event-level evaluation.

Event-level evaluation, as pre-registered:
  * per-second scores -> candidate events with the pilot rule (run_p1.extract_events);
  * per detector a permissive list whose threshold gives 100 false candidates per 24 h (pooled);
  * a candidate is true if it overlaps [onset - 30 s, offset + 60 s] of a seizure (it may hit several);
  * at F false alarms per 24 h the cutoff is the (k+1)-th highest false-candidate score,
    k = floor(F * hours / 24); a seizure is detected if a true candidate hitting it scores above it;
  * patient bootstrap recomputes the cutoff on the drawn patients.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("run_p1", ROOT / "scripts" / "run_p1.py")
rp1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp1)

FP_PERM = 100.0
FA_LEVELS = (6.0, 12.0, 24.0, 50.0)
PRIMARY_FA = 24.0
NC = len(rp1.COLS)
BLOCKS = {
    "eeg": [i for i, c in enumerate(rp1.COLS) if c.startswith(("e0", "e1", "slow"))],
    "ecg": [rp1.COLS.index("hr")],
    "mov": [rp1.COLS.index(c) for c in ("emg", "acc_e", "acc_c", "gyr_e", "gyr_c")],
}


def ctx_cols(block_idx):
    """Columns of run_p1.context() output for the given base-signal indices (value, 10-s mean, deviation)."""
    return [j for i in block_idx for j in (i, NC + i, 2 * NC + i)]


# ----------------------------------------------------------------------------- seizure groups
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
    """run_p1.seizures_of plus the pre-registered groups and a key."""
    z = rp1.seizures_of(ev, sub)
    z["sub"] = sub
    z["key"] = sub + "_" + z["sz_id"].astype(str)
    z["lobe"] = z["localization"].map(lobe)
    z["motor"] = z["eventType"].map(motor)
    z["aware"] = z["eventType"].map(awareness)
    z["vig"] = z["vigilance"].fillna("un").replace({"n/a": "un"})
    return z


GROUP_COLS = ("lobe", "motor", "aware", "vig")


def run_bounds(run):
    b = np.flatnonzero(np.diff(run)) + 1
    los = np.concatenate([[0], b])
    his = np.concatenate([b, [len(run)]])
    return [(int(run[lo]), int(lo), int(hi)) for lo, hi in zip(los, his)]


# ----------------------------------------------------------------------------- candidates
def cand_list(p, runs, sz, thr):
    """Candidates of one patient: arrays score (peak), is_true, list of hit sz_id lists."""
    evs = rp1.extract_events(p, runs, thr)
    sc, tr, hits = [], [], []
    for run, lo, s, d, e in evs:
        z = sz[sz["run"] == run]
        h = z[(z["onset"] - rp1.TOL_PRE <= e) & (z["offset"] + rp1.TOL_POST >= s)]["sz_id"].tolist()
        sc.append(float(p[lo + s:lo + e + 1].max()))
        tr.append(len(h) > 0)
        hits.append(h)
    return np.array(sc, float), np.array(tr, bool), hits


def n_false(P, key, subs, thr):
    return sum(int((~cand_list(P[s][key], P[s]["runs"], P[s]["sz"], thr)[1]).sum()) for s in subs)


def thr_rp1(P, key, subs, hours, target):
    """run_p1's bisection (geometric, 14 steps) for probability scores."""
    lo, hi = 1e-4, 0.99
    for _ in range(14):
        mid = np.sqrt(lo * hi)
        fp = n_false(P, key, subs, mid) / hours * 24
        lo, hi = (mid, hi) if fp > target else (lo, mid)
    return float(hi)


def thr_quantile(P, key, subs, hours, target, n_iter=18):
    """Bisection on quantiles of the pooled score, for unbounded label-free scores."""
    pool = np.concatenate([P[s][key][::17] for s in subs])
    pool = pool[np.isfinite(pool)]
    lo_q, hi_q = 0.5, 1.0
    for _ in range(n_iter):
        mid = (lo_q + hi_q) / 2
        fp = n_false(P, key, subs, float(np.quantile(pool, mid))) / hours * 24
        lo_q, hi_q = (mid, hi_q) if fp > target else (lo_q, mid)
    return float(np.quantile(pool, hi_q))


def event_tables(P, key, subs, thr):
    """Per patient: sorted false scores; per seizure: best true-candidate score (-inf if never hit)."""
    out = {}
    for s in subs:
        sc, tr, hits = cand_list(P[s][key], P[s]["runs"], P[s]["sz"], thr)
        best = np.full(len(P[s]["sz"]), -np.inf)
        for v, t, h in zip(sc, tr, hits):
            for i in h:
                best[i] = max(best[i], v)
        out[s] = dict(false=np.sort(sc[~tr])[::-1], best=best, n_cand=len(sc), n_true=int(tr.sum()))
    return out


def cutoff(false_scores, hours, fa):
    k = int(np.floor(fa * hours / 24.0))
    if len(false_scores) <= k:
        return -np.inf
    return float(-np.partition(-false_scores, k)[k])


def sens(tabs, subs, hours_of, fa, groups=None):
    """Event sensitivity at fa false per 24 h over the given patients (with multiplicity).
    groups: {name: per-patient boolean mask over seizures}. Returns {group: sensitivity}."""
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
    """{group label: {sub: bool mask over that patient's seizures}} for every pre-registered group value."""
    out = {}
    for col in GROUP_COLS:
        vals = sorted(set().union(*[set(P[s]["sz"][col]) for s in subs]))
        for v in vals:
            out[f"{col}:{v}"] = {s: (P[s]["sz"][col] == v).to_numpy() for s in subs}
    return out


def group_counts(P, subs, masks):
    return {g: int(sum(m[s].sum() for s in subs)) for g, m in masks.items()}
