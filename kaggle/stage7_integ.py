"""Stage 7: cross-idea integration experiments (exploratory, training split only). Reassesses time-to-alarm (Idea 7) and
the top-push idea (Idea 6) as components of the alarm-budget framework (Idea 1), with ablations.

Parts (each isolated; an error is recorded and the others continue):
  V   Idea 1 v1 vs v2: v2 fixes the two defects found in stage 6 (shape grid widened to [-1, 0.6]; base level 200
      candidates / 24 h). v2 is the threshold method used by every later part.
  T1  Idea 7 re-measured: time-to-alarm (TTA) at the alarm threshold actually applied (stage 6 measured it at the
      permissive base level, which underestimates it), per modality, paired on seizures both detectors alarm on.
  T3  Idea 9 x TTA: do post-processing rules that gain sensitivity at a matched budget pay for it in alarm delay?
  A   Detector components, each against the stage-6 detector `all` (same rows, same folds, same thresholds methods):
        onset  time-to-alarm as a training signal: the first 20 s of every seizure weighted x3;
        hn1    hard negatives (GBDT form of top-push): top 0.5 % of each training patient's non-seizure seconds, mined
               with inner cross-fitting, added with weight 1;
        hn3    the same with weight 3 (top-push emphasis);
        full   onset + hn3.
      Evaluated under the pooled held-out cutoff (B0) and under Idea 1 v2 per-patient thresholds.
Every rule is fixed in RULES7 before any data is read. All results are exploratory: the 96 training patients already
informed the v2 fixes. Confirmation needs the locked split and its own pre-registration.
"""
from __future__ import annotations

import math
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import stage4_engine as E
import stage6_core as C
import stage6_r1 as R1
from folds import SEED

ENGINE7 = "stage7-integration 2026-12-06"
XI_GRID_V1 = R1.XI_GRID.copy()
XI_GRID_V2 = np.round(np.arange(-1.0, 0.6001, 0.02), 3)
U_V1, U_V2 = 100.0, 200.0
T_C = 24.0
KS_B0 = (2.0, 6.0, 24.0)
KS_EVT = (1.0, 2.0, 6.0)
ONSET_S, ONSET_X = 20, 3.0
HN_FRAC, HN_STRIDE = 0.005, 2
ARMS = {"onset": dict(onset=True, gamma=None), "hn1": dict(onset=False, gamma=1.0),
        "hn3": dict(onset=False, gamma=3.0), "full": dict(onset=True, gamma=3.0)}

RULES7 = {
    "V (Idea 1 v2)": [
        "Adopt v2 if its raw compliance at k = 24 is >= v1 + 0.10 and its compliance at k = 1, 2 and 6 is not lower "
        "than v1's by more than 0.05 (detector all, T_c 24 h, delta 0.1). Otherwise later parts still use v2 (it removes "
        "a known defect) and the report says v2 did not help.",
    ],
    "T1 (Idea 7, corrected TTA)": [
        "Time-to-alarm = time of the alarm that the detection count uses (a true candidate event whose peak exceeds the "
        "applied threshold) minus onset: the first second at or after the event's rule time with score above the applied "
        "threshold; earliest such alarm per seizure, negative if before onset. Pairs eeg-ecg, all-eeg, all-ecg at B0 k = 6 and 24, on seizures both detectors alarm on.",
        "PASS (modality latency is a result): some pair differs by >= 5 s in paired median with a 95 % interval "
        "excluding 0 at both k. Otherwise latency is descriptive only.",
    ],
    "T3 (TTA in matched post-processing)": [
        "Post-processors PP0 8/10, PP1 5/10, PP2 15/30, PP3 cumulative mean, at matched budgets (B0, k = 6 and 24).",
        "PASS (TTA adds information that sensitivity hides): at k = 6 or 24, the post-processor with the highest sensitivity "
        "is not PP0 and alarms >= 5 s later than PP0 in paired median, interval excluding 0.",
    ],
    "A-onset (Idea 7 as training signal)": [
        "PASS: at B0 k = 6, paired median TTA (onset - all) <= -3 s with interval upper bound < 0, AND pooled sensitivity "
        "difference lower bound > -0.03 at k = 6 and at k = 24.",
    ],
    "A-hn (Idea 6, GBDT hard-negative form), for each of hn1, hn3": [
        "PASS: (Se_pw under Idea 1 v2 at k = 2 differs by >= +0.03 with lower bound > 0, OR pooled B0 sensitivity at k = 2 "
        "differs by >= +0.03 with lower bound > 0) AND pooled B0 sensitivity at k = 24 has lower bound > -0.03 AND Idea 1 v2 "
        "compliance at k = 2 is not lower by more than 0.05.",
    ],
    "A-full": [
        "Justified only if A-onset and some A-hn pass. Interference (the components work against each other): full alarms "
        ">= 2 s later than onset (paired median TTA, B0 k = 6, interval excluding 0), or full's Se_pw under Idea 1 v2 at "
        "k = 2 is lower than hn3's by > 0.02 with interval excluding 0.",
    ],
    "Recommendation mapping": [
        "Time-to-alarm: T1 or T3 pass -> integrate as a co-endpoint of Idea 1 (and a results section); A-onset pass -> "
        "also retain onset weighting as a supporting detector component; none pass -> retain only as a descriptive metric.",
        "Top-push: some A-hn pass -> retain only as a supporting component (GBDT hard-negative form); none -> discard.",
        "Refined before any run (6 Dec 2026, three-session design): a component is retained only if it ALSO passes the "
        "robustness rule R of session S3; see RULES7S['Final mapping (consolidator)'] in stage7_sessions.py.",
    ],
}


# ============================================================================ sample with row indices
def build_sample_idx(subs, ev, cache_dir, neg_frac=0.04):
    """stage6_core.build_sample with identical random draws, plus each sample row's second index (needed for onset
    weighting). Writes the same context cache."""
    subs = C.guard(subs)
    rng = np.random.default_rng(SEED)
    S = dict(X=[], y=[], w=[], pid=[], idx=[])
    REC = {}
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(subs):
        d = E.prep(s, ev)
        X = E.context(d["df"])
        pos = d["szm"] & ~d["impd"]
        neg = ~d["near"] & ~d["impd"] & (rng.random(len(pos)) < neg_frac)
        take = pos | neg
        S["X"].append(X[take]); S["y"].append(pos[take]); S["w"].append(d["w"][take])
        S["pid"].append(np.full(int(take.sum()), i, np.int16)); S["idx"].append(np.flatnonzero(take).astype(np.int32))
        REC[s] = dict(runs=d["runs"], szm=d["szm"], impd=d["impd"], near=d["near"], sz=d["sz"], hours=d["hours"], n=len(d["df"]))
        np.save(Path(cache_dir) / f"X_{s}.npy", X)
        del d, X
        if (i + 1) % 16 == 0:
            C.log(f"sample: {i + 1}/{len(subs)} patients")
    out = dict(X=np.vstack(S["X"]), y=np.concatenate(S["y"]).astype(np.int8), w=np.concatenate(S["w"]),
               pid=np.concatenate(S["pid"]), idx=np.concatenate(S["idx"]), subs=list(subs))
    return out, REC


# ============================================================================ time-to-alarm
def alarm_latency(c, p, thr):
    """Seconds from onset to the alarm, per seizure (NaN if missed), for the SAME alarm that the detection and false-alarm
    counts use: a candidate event (formed by the rule at the base level) alarms at threshold thr when its peak exceeds
    thr, and it does so at the first second that is both at or after the rule fired (tdet) and has p > thr. Stage 6 used
    tdet alone, which is the alarm time at the base level and underestimates the delay at stricter thresholds."""
    lat = np.full(c["n_sz"], np.nan)
    for i in np.flatnonzero((c["peak"] > thr) & c["true"]):
        t0 = int(c["t"][i])
        # float64 comparison: the scores are float32 and a threshold can equal a candidate's own peak (B2 thresholds
        # are peaks), so a float32 comparison could count the event as an alarm with no second above the threshold
        above = np.flatnonzero(p[t0:t0 + 400].astype(np.float64) > thr)   # events are at most 300 s long
        t_al = max(int(c["tdet"][i]), t0 + int(above[0])) if above.size else int(c["tdet"][i])
        for j in c["hits"][i]:
            d = t_al - c["onset"][j]
            if not d >= lat[j]:   # keeps the earliest alarm per seizure (also replaces NaN)
                lat[j] = d
    return lat


def patient_eval(c, p, thr_p, t0=0.0):
    """One patient at one probability threshold: seizure detection (candidate peak > thr, the convention of every stage),
    time-to-alarm (same alarm), false alarms and days, all restricted to the evaluation period t >= t0."""
    alarm = c["peak"] > thr_p
    det = np.zeros(c["n_sz"], bool)
    for i in np.flatnonzero(alarm & c["true"]):
        for j in c["hits"][i]:
            det[j] = True
    in_ev = c["onset"] >= t0 if c["n_sz"] else np.zeros(0, bool)
    lat = alarm_latency(c, p, thr_p)
    return dict(det=det[in_ev], lat=lat[in_ev], sz=np.flatnonzero(in_ev), n_false=int((alarm & ~c["true"] & (c["t"] >= t0)).sum()),
                days=(c["n_sec"] - t0) / 86400.0)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


# ============================================================================ thresholds
def evt_thresholds(REC, subs, fmap, key, ks, rate, xi_grid, T_c=T_C, B=250, delta=0.1, rule=(8, 10)):
    """Idea 1 per-patient upper-bound thresholds (logit scale) for every evaluable held-out patient."""
    old = R1.XI_GRID
    R1.XI_GRID = xi_grid
    try:
        Cs, CT, _ = R1.fcands(REC, key, subs, fmap, rate=rate, rule=rule)
        rng = np.random.default_rng(SEED + 11)
        th, fits = {}, {}
        ev_subs = evaluable(REC, subs, T_c)
        for k_f in sorted(CT):
            T = [R1.p_struct(CT[k_f][s], REC[s], REC[s][key]) for s in CT[k_f]]
            fit = R1.train_fit(T)
            fits[int(k_f)] = dict(xi=fit["xi"], at_grid_edge=bool(fit["xi"] in (xi_grid[0], xi_grid[-1])), n_used=fit["n_used"])
            for s in [x for x in ev_subs if fmap[x] == k_f]:
                cal = R1.calibrate(R1.p_struct(Cs[s], REC[s], REC[s][key]), fit, T_c, ks, {}, B=B, rng=rng)
                th[s] = {float(k): cal[f"ub{delta}"][float(k)] for k in ks}
    finally:
        R1.XI_GRID = old
    return th, Cs, CT, fits


OUTCOMES = {}   # (score key, scheme, base rate, rule, T_c, delta, after_tc, xi grid, k) -> {patient: patient_eval output}


def evaluable(REC, subs, T_c=T_C):
    """Idea 1 needs T_c hours of calibration plus at least 24 h of evaluation."""
    return [s for s in subs if REC[s]["n"] >= (T_c + 24) * 3600]


def eval_scheme(REC, subs, fmap, key, scheme, ks, rate, rule=(8, 10), xi_grid=XI_GRID_V2, B=250, T_c=T_C, delta=0.1,
                after_tc=False):
    """P[k][s] = patient_eval(...) for one threshold method on score REC[s][key]:
      'b0'  pooled held-out cutoff (false candidates of the fold's training patients), whole record; with after_tc, only
            the Idea-1-evaluable patients and only t >= T_c (same patients and period as 'evt');
      'evt' Idea 1: per-patient (1 - delta) upper-bound threshold from the first T_c hours, evaluated after T_c;
      'b2'  per-patient empirical quantile of the first T_c hours (label-free, no tail model), evaluated after T_c;
      'b3'  105 % of the patient's day-1 maximum, evaluated after T_c.
    Every result is also kept in OUTCOMES for the per-patient export."""
    ks = tuple(float(k) for k in ks)
    info = {}
    thr = {k: {} for k in ks}
    if scheme == "evt":
        th, Cs, _, info = evt_thresholds(REC, subs, fmap, key, ks, rate, xi_grid, T_c=T_c, B=B, delta=delta, rule=rule)
        for k in ks:
            thr[k] = {s: float(sig(th[s][k])) for s in th}
        t0 = T_c * 3600
    else:
        Cs, CT, _ = R1.fcands(REC, key, subs, fmap, rate=rate, rule=rule)
        ev_subs = evaluable(REC, subs, T_c)
        if scheme == "b0":
            use = ev_subs if after_tc else list(subs)
            for k in ks:
                cut = C.heldout_cutoffs(CT, k)
                thr[k] = {s: float(cut[fmap[s]]) for s in use}
            t0 = T_c * 3600 if after_tc else 0.0
        elif scheme in ("b2", "b3"):
            for s in ev_subs:
                p = R1.p_struct(Cs[s])
                for k in ks:
                    thr[k][s] = float(sig(R1.b2_empirical(p, T_c, k) if scheme == "b2" else R1.b3_max105(p, T_c)))
            t0 = T_c * 3600
        else:
            raise ValueError(scheme)
    P = {k: {s: patient_eval(Cs[s], REC[s][key], thr[k][s], t0) for s in thr[k]} for k in ks}
    grid = "v1" if float(xi_grid[0]) > -0.5 else "v2"
    for k in ks:
        OUTCOMES[(key, scheme, float(rate), tuple(rule), float(T_c), float(delta), bool(after_tc), grid, k)] = P[k]
    return P, info


# ============================================================================ metrics
def metrics(Pk, ss, k):
    det = [Pk[s]["det"] for s in ss]
    lat = np.concatenate([Pk[s]["lat"] for s in ss]) if ss else np.zeros(0)
    n = sum(len(d) for d in det)
    rates = np.array([Pk[s]["n_false"] / Pk[s]["days"] for s in ss if Pk[s]["days"] > 0])
    pw = [d.mean() for d in det if len(d)]
    fin = np.isfinite(lat)
    return dict(se_pooled=float(sum(int(d.sum()) for d in det) / n) if n else float("nan"),
                se_pw=float(np.mean(pw)) if pw else float("nan"),
                comp=float(np.mean(rates <= k)) if rates.size else float("nan"),
                rate_median=float(np.median(rates)) if rates.size else float("nan"),
                alarmed=float(fin.mean()) if lat.size else float("nan"),
                tta_median=float(np.median(lat[fin])) if fin.any() else float("nan"),
                tta_q75=float(np.percentile(lat[fin], 75)) if fin.any() else float("nan"),
                within10=float(np.mean(fin & (lat <= 10))) if lat.size else float("nan"),
                within30=float(np.mean(fin & (lat <= 30))) if lat.size else float("nan"),
                within30_of_alarmed=float(np.mean(lat[fin] <= 30)) if fin.any() else float("nan"),
                n_seizures=int(n), n_patients=len(ss))


def paired_lat(PA, PB, ss):
    """Time-to-alarm of the same seizures under two methods (matched on seizure index: two methods can evaluate
    different periods, e.g. different calibration windows)."""
    la, lb = [], []
    for s in ss:
        a, b = PA[s], PB[s]
        common, ia, ib = np.intersect1d(a["sz"], b["sz"], return_indices=True)
        la.append(a["lat"][ia])
        lb.append(b["lat"][ib])
    return (np.concatenate(la), np.concatenate(lb)) if la else (np.zeros(0), np.zeros(0))


def diff_fun(PA, PB, k):
    def f(ss):
        a, b = metrics(PA, ss, k), metrics(PB, ss, k)
        la, lb = paired_lat(PA, PB, ss)
        both = np.isfinite(la) & np.isfinite(lb)
        return dict(se_pooled=a["se_pooled"] - b["se_pooled"], se_pw=a["se_pw"] - b["se_pw"], comp=a["comp"] - b["comp"],
                    tta_paired_median=float(np.median(la[both] - lb[both])) if both.any() else float("nan"),
                    within30=a["within30"] - b["within30"],
                    within30_of_alarmed=a["within30_of_alarmed"] - b["within30_of_alarmed"])
    return f


def compare(PA, PB, k, n_boot, seed):
    ss = sorted(set(PA) & set(PB))
    f = diff_fun(PA, PB, k)
    point = f(ss)
    la, lb = paired_lat(PA, PB, ss)
    point["n_coalarmed"] = int((np.isfinite(la) & np.isfinite(lb)).sum())
    return dict(diff=point, ci=C.boot_diff(f, ss, n_boot, seed) if n_boot else {})


def lb(r, m):
    return ((r.get("ci") or {}).get(m) or [float("nan"), float("nan")])[0]


def ub(r, m):
    return ((r.get("ci") or {}).get(m) or [float("nan"), float("nan")])[1]


def excl0(r, m):
    lo, hi = lb(r, m), ub(r, m)
    return bool(np.isfinite(lo) and (lo > 0 or hi < 0))


def per_second_auc(REC, subs, keys, frac=0.05, seed=SEED):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    y, P = [], {k: [] for k in keys}
    for s in subs:
        m = (~REC[s]["impd"] & (rng.random(REC[s]["n"]) < frac)) | (REC[s]["szm"] & ~REC[s]["impd"])
        y.append(REC[s]["szm"][m])
        for k in keys:
            P[k].append(REC[s][k][m])
    y = np.concatenate(y)
    return {k: float(roc_auc_score(y, np.concatenate(P[k]))) for k in keys}


# ============================================================================ detector components
def seconds_since_onset(rec):
    out = np.full(rec["n"], np.inf, np.float32)
    bounds = {r: (lo, hi) for r, lo, hi in rec["runs"]}
    for _, z in rec["sz"].iterrows():
        lo, hi = bounds[int(z["run"])]
        a, b = lo + int(z["onset"]), min(lo + int(math.ceil(z["offset"])), hi)
        if b > a:
            out[a:b] = np.minimum(out[a:b], np.arange(b - a, dtype=np.float32))
    return out


def onset_weights(S, REC, secs=None, mult=None):
    """Sample weights with the seizure rows of the first `secs` seconds after onset multiplied by `mult`."""
    secs = ONSET_S if secs is None else secs
    mult = ONSET_X if mult is None else mult
    w = S["w"].astype(np.float32).copy()
    for i, s in enumerate(S["subs"]):
        rows = np.flatnonzero(S["pid"] == i)
        if rows.size == 0:
            continue
        tso = seconds_since_onset(REC[s])[S["idx"][rows]]
        early = (S["y"][rows] == 1) & (tso < secs)
        w[rows[early]] *= mult
    return w


def mine_hard_negatives(S, REC, fmap, ev, cache_dir, model_fn, fracs=None, cols=None, seed=SEED):
    """Per outer fold k: the fold's training patients are split in two halves (seeded); a model fitted on one half's
    sample rows scores every HN_STRIDE-th second of the other half's records; each patient's top `frac` (of its seconds)
    eligible non-seizure seconds (outside the near-seizure zone, no impedance) are its hard negatives. No held-out
    patient is touched. One mining pass serves every fraction (the top sets are nested).
    Returns {frac: {k: X_hard}} with all 66 columns (the arm picks its own columns)."""
    cols = C.DETS["all"] if cols is None else list(cols)
    fracs = (HN_FRAC,) if fracs is None else fracs
    out = {float(f): {} for f in fracs}
    sub_of_row = np.array(S["subs"])[S["pid"]]
    for k in sorted(set(fmap[s] for s in S["subs"])):
        train = [s for s in S["subs"] if fmap[s] != k]
        perm = np.random.default_rng(seed + 200 + k).permutation(len(train))
        half = {train[j]: i % 2 for i, j in enumerate(perm)}
        Xs = {f: [] for f in out}
        for h in (0, 1):
            fit_subs = [s for s in train if half[s] != h]
            m = np.isin(sub_of_row, fit_subs)
            with C.timer("hn_inner_fit"):
                mdl = model_fn().fit(S["X"][m][:, cols], S["y"][m], sample_weight=S["w"][m])
            for s in [x for x in train if half[x] == h]:
                r = REC[s]
                X = C.ctx_of(s, ev, cache_dir)
                rows = np.arange(0, r["n"], HN_STRIDE)
                rows = rows[~r["near"][rows] & ~r["impd"][rows]]
                if rows.size == 0:
                    continue
                Xr = np.asarray(X[rows], np.float32)
                with C.timer("hn_inner_score"):
                    p = mdl.predict_proba(Xr[:, cols])[:, 1]
                order = np.argsort(-p, kind="stable")
                for f in out:
                    n_take = max(1, min(rows.size, int(f * r["n"])))
                    Xs[f].append(Xr[np.sort(order[:n_take])])
                del Xr
        for f in out:
            out[f][k] = np.vstack(Xs[f]) if Xs[f] else np.zeros((0, C.NF), np.float32)
        C.log(f"hard negatives fold {k}: " + ", ".join(f"{f}: {len(out[f][k])} rows" for f in out))
    return out


def fit_arm(S, fmap, w, hard, gamma, model_fn, cols=None):
    """Fold models of one arm: the shared training sample with weights w, plus (if gamma) the fold's hard negatives
    with weight gamma."""
    cols = C.DETS["all"] if cols is None else list(cols)
    fr = C.fold_rows(S, fmap)
    M = {}
    for k in sorted(set(fr.tolist())):
        m = fr != k
        X, y, ww = S["X"][m][:, cols], S["y"][m], w[m]
        if hard is not None and gamma:
            X = np.vstack([X, hard[k][:, cols]])
            y = np.concatenate([y, np.zeros(len(hard[k]), np.int8)])
            ww = np.concatenate([ww, np.full(len(hard[k]), gamma, np.float32)])
        M[k] = model_fn().fit(X, y, sample_weight=ww)
    return M


def eval_arms(REC, subs, fmap, keys, ref, n_boot, B, label=None, seeds=(331, 341)):
    """Every arm (score key) under B0 (KS_B0) and Idea 1 v2 (KS_EVT), plus paired comparisons with the reference arm."""
    label = label or ref
    PB = {a: eval_scheme(REC, subs, fmap, a, "b0", KS_B0, U_V2)[0] for a in keys}
    PE = {a: eval_scheme(REC, subs, fmap, a, "evt", KS_EVT, U_V2, B=B)[0] for a in keys}
    out = {"per_second_auc": per_second_auc(REC, subs, keys),
           "b0": {a: {str(k): metrics(PB[a][k], subs, k) for k in KS_B0} for a in keys},
           "evt": {a: {str(k): metrics(PE[a][k], sorted(PE[a][k]), k) for k in KS_EVT} for a in keys},
           f"b0_vs_{label}": {a: {str(k): compare(PB[a][k], PB[ref][k], k, n_boot, SEED + seeds[0]) for k in KS_B0}
                              for a in keys if a != ref},
           f"evt_vs_{label}": {a: {str(k): compare(PE[a][k], PE[ref][k], k, n_boot, SEED + seeds[1]) for k in KS_EVT}
                               for a in keys if a != ref}}
    return out, PB, PE


# ============================================================================ parts
def part_v(REC, subs, fmap, n_boot, B):
    res = {"rules": RULES7["V (Idea 1 v2)"]}
    ks = (0.29, 1.0, 2.0, 6.0, 24.0)
    Pv1, f1 = eval_scheme(REC, subs, fmap, "all", "evt", ks, U_V1, xi_grid=XI_GRID_V1, B=B)
    Pv2, f2 = eval_scheme(REC, subs, fmap, "all", "evt", ks, U_V2, xi_grid=XI_GRID_V2, B=B)
    Pb0, _ = eval_scheme(REC, subs, fmap, "all", "b0", ks, U_V2)
    res["fits_v1"], res["fits_v2"] = f1, f2
    res["v1"] = {str(k): metrics(Pv1[k], sorted(Pv1[k]), k) for k in Pv1}
    res["v2"] = {str(k): metrics(Pv2[k], sorted(Pv2[k]), k) for k in Pv2}
    ev_subs = sorted(Pv2[24.0])
    res["b0_same_patients_whole_record"] = {str(k): metrics(Pb0[k], ev_subs, k) for k in Pb0}
    res["v2_minus_v1"] = {str(k): compare(Pv2[k], Pv1[k], k, n_boot, SEED + 301) for k in ks}
    c = lambda v, k: res[v][str(k)]["comp"]
    adopt = c("v2", 24.0) >= c("v1", 24.0) + 0.10 and all(c("v2", k) >= c("v1", k) - 0.05 for k in (1.0, 2.0, 6.0))
    res["decision"] = dict(decision="ADOPT v2" if adopt else "v2 did not help (still used: it removes the grid-edge defect)",
                           criteria=dict(comp24_v1=c("v1", 24.0), comp24_v2=c("v2", 24.0),
                                         xi_v2={k: v["xi"] for k, v in f2.items()}))
    return res


def part_t1(REC, subs, fmap, n_boot):
    res = {"rules": RULES7["T1 (Idea 7, corrected TTA)"]}
    P = {d: eval_scheme(REC, subs, fmap, d, "b0", (6.0, 24.0), U_V1)[0] for d in ("eeg", "ecg", "all")}
    res["by_detector"] = {d: {str(k): metrics(P[d][k], subs, k) for k in (6.0, 24.0)} for d in P}
    res["pairs"] = {}
    ok = False
    for a, b in (("ecg", "eeg"), ("all", "eeg"), ("all", "ecg")):
        res["pairs"][f"{a}-{b}"] = {str(k): compare(P[a][k], P[b][k], k, n_boot, SEED + 311) for k in (6.0, 24.0)}
        both = all(abs(res["pairs"][f"{a}-{b}"][str(k)]["diff"]["tta_paired_median"]) >= 5
                   and excl0(res["pairs"][f"{a}-{b}"][str(k)], "tta_paired_median") for k in (6.0, 24.0))
        ok |= both
    # size of the stage-6 measurement bias: latency at the base level vs at the applied cutoff, same seizures
    Cs, CT, _ = R1.fcands(REC, "all", subs, fmap, rate=U_V1)
    bias = {}
    for k in (6.0, 24.0):
        old = R1.latencies(Cs, CT, subs, fmap, k)
        new = np.concatenate([P["all"][k][s]["lat"] for s in subs])
        o = np.concatenate([old[s] for s in subs])
        m = np.isfinite(o) & np.isfinite(new)
        bias[str(k)] = dict(stage6_median=float(np.median(o[m])) if m.any() else None,
                            corrected_median=float(np.median(new[m])) if m.any() else None,
                            median_shift=float(np.median(new[m] - o[m])) if m.any() else None, n=int(m.sum()))
    res["stage6_bias"] = bias
    res["decision"] = dict(decision="PASS" if ok else "FAIL", criteria=dict(any_pair_5s_both_k=ok))
    return res


def part_t3(REC, subs, fmap, n_boot):
    res = {"rules": RULES7["T3 (TTA in matched post-processing)"]}
    for s in subs:
        r10, r30, r90 = (R1.roll_mean_runs(REC[s]["all"], REC[s]["runs"], w) for w in (10, 30, 90))
        REC[s]["pp_cum"] = ((r10 + r30 + r90) / 3).astype(np.float32)
    PP = {"PP0 8/10": ("all", (8, 10)), "PP1 5/10": ("all", (5, 10)), "PP2 15/30": ("all", (15, 30)), "PP3 cumulative": ("pp_cum", (1, 1))}
    P = {n: eval_scheme(REC, subs, fmap, key, "b0", (6.0, 24.0), U_V1, rule=rule)[0] for n, (key, rule) in PP.items()}
    for s in subs:
        REC[s].pop("pp_cum", None)
    res["by_pp"] = {n: {str(k): metrics(P[n][k], subs, k) for k in (6.0, 24.0)} for n in P}
    res["vs_pp0"] = {n: {str(k): compare(P[n][k], P["PP0 8/10"][k], k, n_boot, SEED + 321) for k in (6.0, 24.0)}
                     for n in P if n != "PP0 8/10"}
    ok, det = False, {}
    for k in ("6.0", "24.0"):
        best = max(P, key=lambda n: res["by_pp"][n][k]["se_pooled"])
        det[k] = best
        if best != "PP0 8/10":
            r = res["vs_pp0"][best][k]
            ok |= r["diff"]["tta_paired_median"] >= 5 and excl0(r, "tta_paired_median")
    res["decision"] = dict(decision="PASS" if ok else "FAIL", criteria=dict(best_by_sensitivity=det, later_by_5s=ok))
    return res


def part_a(S, REC, subs, fmap, ev, cache_dir, n_boot, B):
    res = {"rules": {k: v for k, v in RULES7.items() if k.startswith("A-")}}
    model_fn = lambda: E.det_model(SEED)
    w_on = onset_weights(S, REC)
    res["onset_rows_upweighted"] = int((w_on != S["w"]).sum())
    with C.timer("hn_mining"):
        hard = mine_hard_negatives(S, REC, fmap, ev, cache_dir, model_fn)[float(HN_FRAC)]
    res["hard_negative_rows_per_fold"] = {int(k): int(len(v)) for k, v in hard.items()}
    Ms = {}
    for name, cfg in ARMS.items():
        t0 = time.perf_counter()
        with C.timer(f"fit_{name}"):
            Ms[name] = fit_arm(S, fmap, w_on if cfg["onset"] else S["w"], hard if cfg["gamma"] else None, cfg["gamma"], model_fn)
        res.setdefault("fit_min", {})[name] = (time.perf_counter() - t0) / 60
    t0 = time.perf_counter()
    C.score_patients(subs, REC, Ms, fmap, ev, cache_dir, dets=list(Ms), cols_of=lambda d: C.DETS["all"])
    res["score_min_all_arms"] = (time.perf_counter() - t0) / 60
    del Ms
    keys = ["all", *ARMS]
    ev_res, PB, PE = eval_arms(REC, subs, fmap, keys, "all", n_boot, B)
    res.update(ev_res)
    full_vs = {}
    for a in ("onset", "hn3"):
        full_vs[a] = {"b0": {str(k): compare(PB["full"][k], PB[a][k], k, n_boot, SEED + 351) for k in KS_B0},
                      "evt": {str(k): compare(PE["full"][k], PE[a][k], k, n_boot, SEED + 361) for k in KS_EVT}}
    res["full_vs_components"] = full_vs
    # decisions
    b, e = res["b0_vs_all"], res["evt_vs_all"]
    on6 = b["onset"]["6.0"]
    onset_pass = (on6["diff"]["tta_paired_median"] <= -3 and ub(on6, "tta_paired_median") < 0
                  and lb(on6, "se_pooled") > -0.03 and lb(b["onset"]["24.0"], "se_pooled") > -0.03)
    hn_pass = {}
    for a in ("hn1", "hn3"):
        gain = ((e[a]["2.0"]["diff"]["se_pw"] >= 0.03 and lb(e[a]["2.0"], "se_pw") > 0)
                or (b[a]["2.0"]["diff"]["se_pooled"] >= 0.03 and lb(b[a]["2.0"], "se_pooled") > 0))
        hn_pass[a] = bool(gain and lb(b[a]["24.0"], "se_pooled") > -0.03 and e[a]["2.0"]["diff"]["comp"] >= -0.05)
    justified = onset_pass and any(hn_pass.values())
    interf = {}
    if justified:
        r_t, r_s = full_vs["onset"]["b0"]["6.0"], full_vs["hn3"]["evt"]["2.0"]
        interf["tta"] = bool(r_t["diff"]["tta_paired_median"] >= 2 and excl0(r_t, "tta_paired_median"))
        interf["sens"] = bool(r_s["diff"]["se_pw"] < -0.02 and excl0(r_s, "se_pw"))
    res["decision"] = {"A-onset": "PASS" if onset_pass else "FAIL",
                       **{f"A-{a}": "PASS" if v else "FAIL" for a, v in hn_pass.items()},
                       "A-full": ("justified" + (", interference: " + str(interf) if any(interf.values()) else ", no interference"))
                       if justified else "not justified (reported as ablation only)"}
    res["inference_note"] = "every arm is the same 300-tree LightGBM: inference cost is unchanged; overhead is in training"
    return res


def recommend(R):
    out = {}
    t1 = (R["results"].get("T1") or {}).get("decision", {}).get("decision") == "PASS"
    t3 = (R["results"].get("T3") or {}).get("decision", {}).get("decision") == "PASS"
    a = (R["results"].get("A") or {}).get("decision", {})
    on = a.get("A-onset") == "PASS"
    if t1 or t3:
        out["time_to_alarm"] = "Integrate into Idea 1 as a co-endpoint (and a results section)"
    else:
        out["time_to_alarm"] = "Retain only as a descriptive supporting metric"
    if on:
        out["time_to_alarm"] += "; retain onset weighting as a supporting detector component"
    hn = [k for k in ("A-hn1", "A-hn3") if a.get(k) == "PASS"]
    out["top_push"] = ("Retain only as a supporting component (GBDT hard-negative form, " + ", ".join(hn) + ")") if hn else \
        ("Discard" if a else "Undecided (part A did not complete)")
    return out


# ============================================================================ driver
def run_s7(subs_spec, out_dir, ev, cache_dir, parts=("V", "T1", "T3", "A"), smoke=False):
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_boot = 200 if smoke else 2000
    B = 60 if smoke else 250
    info, subs = E.integrity(E.patient_set(subs_spec))
    subs = C.guard(subs)
    fmap = C.fold_map(subs)
    R = dict(engine=ENGINE7, env=C.env6(extra=("stage6_r1.py", "stage7_integ.py")), integrity=info, n_patients=len(subs),
             smoke=smoke, rules=RULES7, results={}, errors={})
    with C.timer("sample_and_cache"):
        S, REC = build_sample_idx(subs, ev, cache_dir)
    with C.timer("fit_base"):
        M = C.fit_fold_models(S, fmap)
    with C.timer("score_base"):
        C.score_patients(subs, REC, M, fmap, ev, cache_dir)
    del M
    R["fingerprint_all"] = C.fingerprint(REC, subs, "all")
    for part, fn in (("V", lambda: part_v(REC, subs, fmap, n_boot, B)),
                     ("T1", lambda: part_t1(REC, subs, fmap, n_boot)),
                     ("T3", lambda: part_t3(REC, subs, fmap, n_boot)),
                     ("A", lambda: part_a(S, REC, subs, fmap, ev, cache_dir, n_boot, B))):
        if part not in parts:
            continue
        try:
            with C.timer(f"part_{part}"):
                R["results"][part] = fn()
        except Exception:  # noqa: BLE001
            R["errors"][part] = traceback.format_exc()
            C.log(f"part {part} failed:", R["errors"][part].strip().splitlines()[-1])
    R["recommendation"] = recommend(R)
    R["timing_min"] = {k: round(v / 60, 2) for k, v in C.TIMES.items()}
    R["runtime_min"] = (time.time() - t0) / 60
    R["peak_rss_gb"] = C.peak_rss_gb()
    tag = "_smoke" if smoke else ""
    C.jdump(R, out / f"s7_integration_results{tag}.json")
    write_report(R, out / f"s7_integration_decisions{tag}.md")
    return R, REC


def _m(x, f="{:.3f}"):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f.format(x)


def _d(r, m, f="{:+.3f}"):
    lo, hi = lb(r, m), ub(r, m)
    ci = f"({_m(lo, f)} to {_m(hi, f)})" if np.isfinite(lo) else ""
    return f"{_m(r['diff'][m], f)} {ci}".strip()


def write_report(R, path):
    tag = " (SMOKE RUN, not a result)" if R["smoke"] else ""
    L = [f"# Stage 7: cross-idea integration (time-to-alarm, top-push){tag}", "",
         f"{R['n_patients']} training patients, {ENGINE7}, runtime {R['runtime_min']:.0f} min, peak RAM {R['peak_rss_gb']:.1f} GB. "
         "Exploratory: the same patients informed the v2 fixes.", "",
         "## Recommendations (mapped from pre-registered rules)", "",
         f"- Time-to-alarm: **{R['recommendation']['time_to_alarm']}**", f"- Top-push: **{R['recommendation']['top_push']}**", ""]
    res = R["results"]
    if "V" in res:
        v = res["V"]
        L += ["## V. Idea 1 v1 vs v2", "", f"Decision: **{v['decision']['decision']}**. Shape per fold v1 {[x['xi'] for x in v['fits_v1'].values()]}, "
              f"v2 {[x['xi'] for x in v['fits_v2'].values()]}.", "",
              C.md_table(["k", "v1 comp / Se_pw", "v2 comp / Se_pw", "B0 comp / Se_pw (same patients, whole record)", "v2 - v1 comp"],
                         [[k, f"{_m(v['v1'][k]['comp'], '{:.2f}')} / {_m(v['v1'][k]['se_pw'], '{:.2f}')}",
                           f"{_m(v['v2'][k]['comp'], '{:.2f}')} / {_m(v['v2'][k]['se_pw'], '{:.2f}')}",
                           f"{_m(v['b0_same_patients_whole_record'][k]['comp'], '{:.2f}')} / {_m(v['b0_same_patients_whole_record'][k]['se_pw'], '{:.2f}')}",
                           _d(v["v2_minus_v1"][k], "comp", "{:+.2f}")] for k in v["v1"]]), ""]
    if "T1" in res:
        t = res["T1"]
        L += ["## T1. Idea 7 with corrected time-to-alarm", "", f"Decision: **{t['decision']['decision']}**", "",
              C.md_table(["Detector", "k", "Se", "alarmed", "median TTA (s)", "TTA q75", "within 30 s of alarmed"],
                         [[d, k, _m(x["se_pooled"]), _m(x["alarmed"]), _m(x["tta_median"], "{:.0f}"), _m(x["tta_q75"], "{:.0f}"),
                           _m(x["within30_of_alarmed"])] for d, v in t["by_detector"].items() for k, x in v.items()]), "",
              C.md_table(["Pair", "k", "paired median TTA diff (s)", "within 30 s of alarmed, diff", "co-alarmed seizures"],
                         [[p, k, _d(x, "tta_paired_median", "{:+.1f}"), _d(x, "within30_of_alarmed"), x["diff"]["n_coalarmed"]]
                          for p, v in t["pairs"].items() for k, x in v.items()]), "",
              "Stage-6 bias (latency at base level vs at the applied cutoff, same seizures): " +
              "; ".join(f"k={k}: {_m(b['stage6_median'], '{:.0f}')} s -> {_m(b['corrected_median'], '{:.0f}')} s (shift {_m(b['median_shift'], '{:+.0f}')} s, n={b['n']})"
                        for k, b in t["stage6_bias"].items()), ""]
    if "T3" in res:
        t = res["T3"]
        L += ["## T3. Time-to-alarm of post-processors at matched budgets", "", f"Decision: **{t['decision']['decision']}** {t['decision']['criteria']}", "",
              C.md_table(["Post-processor", "k", "Se", "median TTA (s)", "within 10 s", "within 30 s"],
                         [[n, k, _m(x["se_pooled"]), _m(x["tta_median"], "{:.0f}"), _m(x["within10"]), _m(x["within30"])]
                          for n, v in t["by_pp"].items() for k, x in v.items()]), "",
              C.md_table(["vs PP0", "k", "Se diff", "paired median TTA diff (s)"],
                         [[n, k, _d(x, "se_pooled"), _d(x, "tta_paired_median", "{:+.1f}")] for n, v in t["vs_pp0"].items() for k, x in v.items()]), ""]
    if "A" in res:
        a = res["A"]
        L += ["## A. Detector components (each vs the stage-6 detector `all`)", "", f"Decisions: **{a['decision']}**", "",
              f"Hard-negative rows per fold: {a['hard_negative_rows_per_fold']}; onset rows up-weighted: {a['onset_rows_upweighted']}. "
              f"Fit time (min): { {k: round(v, 1) for k, v in a['fit_min'].items()} }. {a['inference_note']}.", "",
              C.md_table(["Arm", "AUROC"] + [f"B0 k={k}: Se / med TTA" for k in KS_B0] + [f"Idea 1 v2 k={k}: comp / Se_pw / med TTA" for k in KS_EVT],
                         [[x, _m(a["per_second_auc"][x])] + [f"{_m(a['b0'][x][str(k)]['se_pooled'])} / {_m(a['b0'][x][str(k)]['tta_median'], '{:.0f}')}" for k in KS_B0]
                          + [f"{_m(a['evt'][x][str(k)]['comp'], '{:.2f}')} / {_m(a['evt'][x][str(k)]['se_pw'])} / {_m(a['evt'][x][str(k)]['tta_median'], '{:.0f}')}" for k in KS_EVT]
                          for x in ["all", *ARMS]]), "",
              C.md_table(["Arm - all", "measure"] + [f"B0 k={k}" for k in KS_B0],
                         [[x, m] + [_d(a["b0_vs_all"][x][str(k)], m, f) for k in KS_B0]
                          for x in ARMS for m, f in (("se_pooled", "{:+.3f}"), ("tta_paired_median", "{:+.1f}"))]), "",
              C.md_table(["Arm - all", "measure"] + [f"Idea 1 v2 k={k}" for k in KS_EVT],
                         [[x, m] + [_d(a["evt_vs_all"][x][str(k)], m, f) for k in KS_EVT]
                          for x in ARMS for m, f in (("se_pw", "{:+.3f}"), ("comp", "{:+.2f}"), ("tta_paired_median", "{:+.1f}"))]), ""]
    if R["errors"]:
        L += ["## Errors", ""] + [f"- {k}: `{v.strip().splitlines()[-1]}`" for k, v in R["errors"].items()]
    L += ["", "Timing (min): " + ", ".join(f"{k} {v}" for k, v in R["timing_min"].items())]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
