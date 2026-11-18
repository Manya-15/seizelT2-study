"""P1 kill test: do postictal windows separate true seizures from false alarms?

Pipeline (every model is fitted on training-fold patients and scored on held-out patients):
  1. Candidate detector: LightGBM on per-second Table A features (causal context only).
  2. Candidates: "8 of the last 10 seconds positive", events merged if < 90 s apart, max 300 s.
     A candidate is TRUE if it overlaps [onset - 30 s, offset + 60 s] of an annotated seizure.
     The candidate threshold is set once so the pooled list has 50 false candidates per 24 h.
  3. Postictal classifier P: true vs false from the change (window minus pre-event baseline)
     in each signal, for three windows:
       naive : [start, start + 300 s)            as the proposal words it (contains the seizure)
       post  : [end + 30 s, end + 330 s)         annotated seizure seconds removed  <- pre-fixed primary
       late  : [end + 120 s, end + 420 s)        annotated seizure seconds removed
  4. Value test: rank candidates with D (detector evidence only) and with D+P; compare false
     alarms per 24 h at matched event sensitivity.

usage: python scripts/run_p1.py [--smoke]
"""
import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from folds import FOLD, SEED  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

FEAT = Path("data/feat")
OUT = Path("results")
SMOKE = "--smoke" in sys.argv
N_BOOT = 200 if SMOKE else 2000
FP_TARGET = 50.0          # false candidates per 24 h in the permissive candidate list
TOL_PRE, TOL_POST = 30, 60
MERGE_GAP, MAX_LEN = 90, 300

EEG = [f"e{c}_{k}" for c in (0, 1) for k in ("d", "th", "a", "b", "g", "ll", "rms")]
COLS = EEG + ["slow0", "slow1", "hr", "emg", "acc_e", "acc_c", "gyr_e", "gyr_c"]
NC = len(COLS)
GROUPS = {
    "eeg": [i for i, c in enumerate(COLS) if c.startswith(("e0", "e1", "slow"))],
    "ecg": [COLS.index("hr")],
    "emg_motion": [COLS.index(c) for c in ("emg", "acc_e", "acc_c", "gyr_e", "gyr_c")],
}
WINDOWS = {  # name: (anchor, from, to, mask annotated seizure seconds)
    "naive": ("start", 0, 300, False),
    "post": ("end", 30, 330, True),
    "late": ("end", 120, 420, True),
}
PRE = (-600, -120)
MIN_POST, MIN_PRE = 150, 120


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- data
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


def sz_group(t):
    if "f2b" in t:
        return "focal to bilateral tonic-clonic"
    if t.startswith("sz_foc_ia"):
        return "focal impaired awareness"
    if t.startswith("sz_foc_a"):
        return "focal aware"
    return "other / unclear awareness"


# ----------------------------------------------------------------------------- candidates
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


def label_events(evs, sz):
    rows = []
    for run, lo, s, d, e in evs:
        z = sz[sz["run"] == run]
        hit = z[(z["onset"] - TOL_PRE <= e) & (z["offset"] + TOL_POST >= s)]
        rows.append((run, lo, s, d, e, len(hit) > 0, int(hit["sz_id"].iloc[0]) if len(hit) else -1))
    return rows


def win_mean(M, szm, a, b, lo_n, hi_n, mask):
    a, b = max(a, lo_n), min(b, hi_n)
    if b - a < 1:
        return np.full(M.shape[1], np.nan, np.float32), 0, np.full(M.shape[1], np.nan, np.float32)
    seg = M[a:b]
    if mask:
        seg = seg[~szm[a:b]]
    n = len(seg)
    if n < 2:
        return np.full(M.shape[1], np.nan, np.float32), n, np.full(M.shape[1], np.nan, np.float32)
    h = n // 2
    return np.nanmean(seg, axis=0), n, np.nanmean(seg[h:], axis=0) - np.nanmean(seg[:h], axis=0)


# ----------------------------------------------------------------------------- models
def fit_predict(X, y, folds, params=None, seed=SEED):
    """Out-of-fold P(true) by patient fold."""
    oof = np.full(len(y), np.nan)
    # class_weight="balanced": the share of true candidates differs a lot between folds (a few patients hold
    # most seizures). Without it each fold's model sits on a different score scale, and pooling held-out
    # scores across folds biases AUROC downward (the shuffled-label control gave 0.41 instead of 0.50).
    prm = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8,
               subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, n_jobs=4, verbose=-1, random_state=seed,
               class_weight="balanced")
    prm.update(params or {})
    for k in np.unique(folds):
        te = folds == k
        tr = ~te
        if y[tr].sum() < 5 or (~y[tr].astype(bool)).sum() < 5 or te.sum() == 0:
            continue
        m = lgb.LGBMClassifier(**prm).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
    return oof


def auc(y, s):
    ok = ~np.isnan(s)
    y, s = y[ok], s[ok]
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    return float(roc_auc_score(y, s))


def strat_auc(y, s, folds):
    """AUROC computed inside each fold, averaged with weights n_true x n_false. Immune to score-scale
    differences between the fold models."""
    num = den = 0.0
    for k in np.unique(folds):
        m = (folds == k) & ~np.isnan(s)
        w = y[m].sum() * (1 - y[m]).sum()
        if w > 0:
            num += w * roc_auc_score(y[m], s[m])
            den += w
    return float(num / den) if den else np.nan


def auc_report(c, score, rng, top5):
    """Pooled AUROC, patient-bootstrap interval, within-fold and within-patient means, top-5 patients removed."""
    y = c["tp"].to_numpy().astype(int)
    subs = c["sub"].to_numpy()
    ok = ~np.isnan(score)
    res = {"n_true": int(y[ok].sum()), "n_false": int((1 - y[ok]).sum()), "pooled": auc(y, score),
           "within_fold": strat_auc(y, score, c["fold"].to_numpy())}
    per = {}
    for s in np.unique(subs):
        m = (subs == s) & ok
        if y[m].sum() >= 3 and (1 - y[m]).sum() >= 3:
            per[s] = auc(y[m], score[m])
    res["within_patient_mean"] = float(np.mean(list(per.values()))) if per else None
    res["within_patient_n"] = len(per)
    res["within_patient"] = per
    keep = ~np.isin(subs, top5)
    res["top5_removed"] = auc(y[keep], score[keep])
    ids = np.unique(subs)
    idx = {s: np.flatnonzero((subs == s) & ok) for s in ids}
    bs = []
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[s] for s in rng.choice(ids, len(ids))])
        a = auc(y[pick], score[pick])
        if a == a:
            bs.append(a)
    res["ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return res


def fp_at_sens(tp, key, score, n_sz, hours, grid):
    """Lowest false alarms per 24 h at which event sensitivity >= each grid value (NaN if unreachable)."""
    o = np.argsort(-score, kind="stable")
    tp, key = tp[o], key[o]
    first = tp & ~pd.Series(key).duplicated().to_numpy()
    sens = np.cumsum(first) / n_sz
    fp = np.cumsum(~tp) / hours * 24
    out = []
    for g in grid:
        i = np.searchsorted(sens, g - 1e-12)
        out.append(fp[i] if i < len(sens) else np.nan)
    return np.array(out)


# ----------------------------------------------------------------------------- main
def main():
    rng = np.random.default_rng(SEED)
    OUT.mkdir(exist_ok=True)
    ev = pd.read_csv("data/index/events_all.csv")
    subs = sorted(p.name[2:-8] for p in FEAT.glob("A_sub-*.parquet"))
    subs = [s for s in subs if s in FOLD]
    if SMOKE:
        subs = subs[:3]
        fold = {s: i for i, s in enumerate(subs)}
    else:
        fold = {s: FOLD[s] for s in subs}
    log(f"{len(subs)} patients; per fold:", {k: sum(v == k for v in fold.values()) for k in sorted(set(fold.values()))})

    # ---- pass 1: per-second detector features, training sample
    P = {}
    Xtr, ytr, wtr, ftr = [], [], [], []
    for s in subs:
        df = load(s)
        X = context(df)
        sz = seizures_of(ev, s)
        run = df["run"].to_numpy()
        t = df["t"].to_numpy()
        bounds = np.flatnonzero(np.diff(run)) + 1
        los = np.concatenate([[0], bounds])
        his = np.concatenate([bounds, [len(run)]])
        runs = [(int(run[lo]), int(lo), int(hi)) for lo, hi in zip(los, his)]
        szm = df["sz"].to_numpy().astype(bool)
        impd = df["impd"].to_numpy().astype(bool)
        near = np.zeros(len(df), bool)       # ambiguous zone around each seizure, never used as a negative
        w = np.ones(len(df), np.float32)
        for r, lo, hi in runs:
            for _, z in sz[sz["run"] == r].iterrows():
                a = lo + max(int(z["onset"]) - TOL_PRE, 0)
                b = min(lo + int(np.ceil(z["offset"])) + TOL_POST, hi)
                near[a:b] = True
                a2, b2 = lo + int(z["onset"]), min(lo + int(np.ceil(z["offset"])), hi)
                w[a2:b2] = min(1.0, 60.0 / max(z["duration"], 1.0))   # a long seizure counts at most 60 s
        pos = szm & ~impd
        neg = ~near & ~impd & (rng.random(len(df)) < (0.5 if SMOKE else 0.04))
        take = pos | neg
        Xtr.append(X[take]); ytr.append(pos[take]); wtr.append(w[take]); ftr.append(np.full(take.sum(), fold[s]))
        P[s] = dict(X=X, runs=runs, szm=szm, impd=impd, sz=sz, hours=len(df) / 3600.0, n=len(df))
        log(s, f"{len(df) / 3600:.1f} h, {len(sz)} seizures, {int(pos.sum())} ictal s, fold {fold[s]}")
        del df
    Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr).astype(int); wtr = np.concatenate(wtr); ftr = np.concatenate(ftr)
    log("detector training sample", Xtr.shape, "positives", int(ytr.sum()))

    # ---- detector, out-of-fold per-second scores
    for k in sorted(set(fold.values())):
        tr = ftr != k
        m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.7, n_jobs=4, verbose=-1,
                               random_state=SEED).fit(Xtr[tr], ytr[tr], sample_weight=wtr[tr])
        for s in subs:
            if fold[s] == k:
                p = m.predict_proba(P[s]["X"])[:, 1].astype(np.float32)
                p[P[s]["impd"]] = 0.0            # impedance checks are masked, as the proposal says
                P[s]["p"] = p
        log("detector fold", k, "done")
    del Xtr
    ysec = np.concatenate([P[s]["szm"][~P[s]["impd"]] for s in subs])
    psec = np.concatenate([P[s]["p"][~P[s]["impd"]] for s in subs])
    det_auc = float(roc_auc_score(ysec, psec))
    hours = sum(P[s]["hours"] for s in subs)
    n_sz = sum(len(P[s]["sz"]) for s in subs)
    log(f"detector per-second AUROC {det_auc:.3f}; {hours:.0f} h, {n_sz} seizures")

    # ---- candidate threshold: 50 false candidates per 24 h, pooled
    def cands(thr):
        rows = []
        for s in subs:
            for r in label_events(extract_events(P[s]["p"], P[s]["runs"], thr), P[s]["sz"]):
                rows.append((s,) + r)
        return rows
    lo_t, hi_t = 1e-4, 0.99
    for _ in range(14):
        mid = np.sqrt(lo_t * hi_t)
        fp = sum(1 for r in cands(mid) if not r[6]) / hours * 24
        lo_t, hi_t = (mid, hi_t) if fp > FP_TARGET else (lo_t, mid)
    thr = float(hi_t)
    rows = cands(thr)
    log(f"candidate threshold {thr:.4f}: {len(rows)} candidates")

    # ---- candidate features
    recs, feats = [], {w: [] for w in WINDOWS}
    Dx = []
    for s, run, lo, st, det, en, tp, sid in rows:
        d = P[s]
        hi = next(h for r, l, h in d["runs"] if l == lo)
        n_run = hi - lo
        M = d["X"][lo:hi, :NC]
        dev = d["X"][lo:hi, 2 * NC:]
        szm = d["szm"][lo:hi]
        p = d["p"][lo:hi]
        pre, n_pre, _ = win_mean(M, szm, st + PRE[0], st + PRE[1], 0, n_run, True)
        rec = dict(sub=s, run=run, start=st, det=det, end=en, tp=bool(tp), sz_id=sid, n_pre=n_pre,
                   dur=en - st + 1, smax=float(p[st:en + 1].max()), smean=float(p[st:en + 1].mean()))
        for wname, (anc, a, b, mask) in WINDOWS.items():
            base = st if anc == "start" else en
            mu, n, slope = win_mean(M, szm, base + a, base + b, 0, n_run, mask)
            rec[f"n_{wname}"] = n
            feats[wname].append(np.concatenate([mu - pre, slope]))
        Dx.append(np.concatenate([[rec["smax"], rec["smean"], rec["dur"]], np.nanmean(dev[st:en + 1], axis=0)]))
        recs.append(rec)
    c = pd.DataFrame(recs)
    c["fold"] = c["sub"].map(fold)
    c["key"] = np.where(c["tp"], c["sub"] + "_" + c["sz_id"].astype(str), "")
    szinfo = pd.concat([P[s]["sz"].assign(sub=s) for s in subs])
    szinfo["key"] = szinfo["sub"] + "_" + szinfo["sz_id"].astype(str)
    c = c.merge(szinfo[["key", "eventType", "vigilance", "duration"]], on="key", how="left")
    Dx = np.array(Dx, np.float32)
    F = {w: np.array(v, np.float32) for w, v in feats.items()}
    y = c["tp"].to_numpy().astype(int)
    folds = c["fold"].to_numpy()
    recall0 = c.loc[c["tp"], "key"].nunique() / n_sz
    log(f"candidates: {int(y.sum())} true, {int((1 - y).sum())} false; seizures reached {recall0:.3f}")

    cnt = szinfo.groupby("sub").size().sort_values(ascending=False)
    top5 = list(cnt.index[:5])
    res = dict(n_patients=len(subs), hours=hours, n_seizures=n_sz, detector_second_auroc=det_auc,
               candidate_threshold=thr, n_candidates=len(c), n_true=int(y.sum()), n_false=int((1 - y).sum()),
               candidate_recall=recall0, top5_patients=top5, folds=fold,
               seizures_per_patient={k: int(v) for k, v in cnt.items()})

    # ---- kill test: postictal features alone
    scores = {}
    res["kill_test"] = {}
    for wname in WINDOWS:
        valid = (c[f"n_{wname}"] >= MIN_POST).to_numpy() & (c["n_pre"] >= MIN_PRE).to_numpy()
        s_ = np.full(len(c), np.nan)
        s_[valid] = fit_predict(F[wname][valid], y[valid], folds[valid])
        scores[wname] = s_
        r = auc_report(c, s_, rng, top5)
        r["n_dropped_short_window"] = int((~valid).sum())
        res["kill_test"][wname] = r
        log(f"P[{wname}] AUROC {r['pooled']:.3f} CI {r['ci95']} within-patient {r['within_patient_mean']} "
            f"(n={r['within_patient_n']}) top5-removed {r['top5_removed']}")

    # ---- which signals carry it (primary window)
    valid = (c["n_post"] >= MIN_POST).to_numpy() & (c["n_pre"] >= MIN_PRE).to_numpy()
    res["by_signal"] = {}
    for gname, gi in GROUPS.items():
        cols = gi + [NC + i for i in gi]
        s_ = np.full(len(c), np.nan)
        s_[valid] = fit_predict(F["post"][valid][:, cols], y[valid], folds[valid])
        res["by_signal"][gname] = {k: v for k, v in auc_report(c, s_, rng, top5).items() if k != "within_patient"}
        log(f"P[post, {gname}] AUROC {res['by_signal'][gname]['pooled']:.3f}")

    # ---- single-feature view: what changes after a real seizure
    uni = []
    for i, name in enumerate(COLS):
        x = F["post"][valid, i]
        ok = ~np.isnan(x)
        yy = y[valid][ok]
        if yy.sum() > 5:
            uni.append(dict(feature=name, auroc=float(roc_auc_score(yy, x[ok])),
                            median_true=float(np.median(x[ok][yy == 1])), median_false=float(np.median(x[ok][yy == 0]))))
    res["single_feature_post_minus_pre"] = sorted(uni, key=lambda d: -abs(d["auroc"] - 0.5))

    # ---- sanity null: labels shuffled within patient
    null = []
    for i in range(3 if SMOKE else 10):
        yp = y.copy()
        for s in subs:
            m = (c["sub"] == s).to_numpy()
            yp[m] = rng.permutation(yp[m])
        sn = fit_predict(F["post"][valid], yp[valid], folds[valid], seed=SEED + i)
        null.append((auc(yp[valid], sn), strat_auc(yp[valid], sn, folds[valid])))
    res["label_shuffle_null_auroc"] = dict(pooled=[float(a) for a, _ in null], within_fold=[float(b) for _, b in null])
    log("label-shuffle null AUROC mean: pooled", float(np.nanmean([a for a, _ in null])),
        "within-fold", float(np.nanmean([b for _, b in null])))

    # ---- by seizure type and vigilance (primary window): each group of true candidates vs all false ones
    res["by_type"] = {}
    sp = scores["post"]
    grp = c["eventType"].map(lambda t: sz_group(t) if isinstance(t, str) else None)
    motor = c["eventType"].map(lambda t: None if not isinstance(t, str) else ("non-motor" if "_nm" in t else ("motor" if "_m_" in t else "motor status unclear")))
    for label, col in (("awareness", grp), ("motor", motor), ("vigilance", c["vigilance"])):
        for g in sorted(x for x in col.dropna().unique()):
            m = ((col == g) | ~c["tp"]).to_numpy() & ~np.isnan(sp)
            res["by_type"][f"{label}: {g}"] = dict(n_true=int((col == g)[m].sum()), auroc=auc(y[m], sp[m]),
                                                   within_fold=strat_auc(y[m], sp[m], folds[m]))

    # ---- value test: false alarms per 24 h at matched sensitivity, D vs D+P
    sD = fit_predict(Dx, y, folds)
    DP = {w: fit_predict(np.hstack([Dx, F[w], c[[f"n_{w}"]].to_numpy(np.float32)]), y, folds) for w in WINDOWS}
    res["candidate_auroc"] = {"raw_score": auc(y, c["smax"].to_numpy()), "D": auc(y, sD),
                              **{f"D+P[{w}]": auc(y, DP[w]) for w in WINDOWS}}
    res["candidate_auroc_within_fold"] = {"raw_score": strat_auc(y, c["smax"].to_numpy(), folds), "D": strat_auc(y, sD, folds),
                                          **{f"D+P[{w}]": strat_auc(y, DP[w], folds) for w in WINDOWS}}
    grid = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    tp = c["tp"].to_numpy(); key = c["key"].to_numpy(); csub = c["sub"].to_numpy()
    cur = {"raw_score": fp_at_sens(tp, key, c["smax"].to_numpy(), n_sz, hours, grid),
           "D": fp_at_sens(tp, key, sD, n_sz, hours, grid)}
    for w in WINDOWS:
        cur[f"D+P[{w}]"] = fp_at_sens(tp, key, DP[w], n_sz, hours, grid)
    idx = {s: np.flatnonzero(csub == s) for s in subs}
    nsz_s = {s: len(P[s]["sz"]) for s in subs}
    boot = {w: [] for w in WINDOWS}
    for _ in range(N_BOOT):
        pick = rng.choice(subs, len(subs))
        ii = np.concatenate([idx[s] for s in pick])
        kk = np.concatenate([np.char.add(f"{j}_", key[idx[s]].astype(str)) for j, s in enumerate(pick)])
        h = sum(P[s]["hours"] for s in pick); nz = sum(nsz_s[s] for s in pick)
        fd = fp_at_sens(tp[ii], kk, sD[ii], nz, h, grid)
        for w in WINDOWS:
            boot[w].append(1 - fp_at_sens(tp[ii], kk, DP[w][ii], nz, h, grid) / fd)
    res["fp_per_24h_at_sensitivity"] = {"sensitivity": grid.tolist(), **{k: [None if v != v else float(v) for v in a] for k, a in cur.items()}}
    res["fp_reduction_vs_D"] = {}
    for w in WINDOWS:
        b = np.array(boot[w])
        red = 1 - cur[f"D+P[{w}]"] / cur["D"]
        res["fp_reduction_vs_D"][w] = [dict(sensitivity=float(g), reduction=None if r != r else float(r),
                                            ci95=[float(np.nanpercentile(b[:, i], 2.5)), float(np.nanpercentile(b[:, i], 97.5))] if np.isfinite(b[:, i]).sum() > N_BOOT / 2 else None)
                                       for i, (g, r) in enumerate(zip(grid, red))]
        log(f"FP reduction D+P[{w}] vs D:", [(float(g), None if r != r else round(float(r), 3)) for g, r in zip(grid, red)])

    c.assign(score_post=scores["post"], score_naive=scores["naive"], score_late=scores["late"], score_D=sD,
             score_DP_post=DP["post"]).to_csv(OUT / ("p1_cands_smoke.csv" if SMOKE else "p1_cands.csv"), index=False)
    (OUT / ("p1_smoke.json" if SMOKE else "p1.json")).write_text(json.dumps(res, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
