"""Stage 3, Idea 1, test M (STAGE3_SPEC.md): does ECG / EMG / motion close the blind spot of
behind-the-ear EEG (frontal and non-motor seizures)?

Per-second LightGBM detectors with the pilot detector's exact settings, training sample and weights,
on modality blocks (eeg, ecg, mov, all, all_noecg, all_nomov) plus a nested logistic stack of the
three single-block experts. Event sensitivity at 6 / 12 / 24 / 50 false alarms per 24 h, by seizure
group, with patient-bootstrap intervals.

usage: python scripts/s3_detect.py [--feat data/feat] [--out results] [--smoke]
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from folds import FOLD, SEED  # noqa: E402
import s3lib as L  # noqa: E402

rp1 = L.rp1
warnings.filterwarnings("ignore")
DETS = {
    "eeg": L.ctx_cols(L.BLOCKS["eeg"]),
    "ecg": L.ctx_cols(L.BLOCKS["ecg"]),
    "mov": L.ctx_cols(L.BLOCKS["mov"]),
    "all": list(range(3 * L.NC)),
    "all_noecg": L.ctx_cols(L.BLOCKS["eeg"] + L.BLOCKS["mov"]),
    "all_nomov": L.ctx_cols(L.BLOCKS["eeg"] + L.BLOCKS["ecg"]),
}
EXPERTS = ("eeg", "ecg", "mov")
PAIRS = [("all", "eeg"), ("stack", "eeg"), ("stack", "all"), ("all_noecg", "eeg"), ("all_nomov", "eeg"), ("all", "all_noecg"), ("all", "all_nomov")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def det_model(seed=SEED):
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, n_jobs=4, verbose=-1,
                              random_state=seed)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default=str(ROOT / "data" / "feat"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    rp1.FEAT = Path(a.feat)
    n_boot = 200 if a.smoke else 2000
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)          # same draw order as run_p1 for the training sample
    ev = pd.read_csv(ROOT / "data" / "index" / "events_all.csv")
    subs = [s for s in sorted(p.name[2:-8] for p in Path(a.feat).glob("A_sub-*.parquet")) if s in FOLD]
    fold = {s: (i % 3 if a.smoke else FOLD[s]) for i, s in enumerate(subs)}
    log(f"{len(subs)} patients")

    # ---- load: identical to run_p1 pass 1
    P = {}
    Xtr, ytr, wtr, ftr, Ftr = [], [], [], [], []
    for s in subs:
        df = rp1.load(s)
        X = rp1.context(df)
        sz = L.seizures(ev, s)
        runs = L.run_bounds(df["run"].to_numpy())
        szm = df["sz"].to_numpy().astype(bool)
        impd = df["impd"].to_numpy().astype(bool)
        near = np.zeros(len(df), bool)
        w = np.ones(len(df), np.float32)
        for r, lo, hi in runs:
            for _, z in sz[sz["run"] == r].iterrows():
                near[lo + max(int(z["onset"]) - rp1.TOL_PRE, 0):min(lo + int(np.ceil(z["offset"])) + rp1.TOL_POST, hi)] = True
                w[lo + int(z["onset"]):min(lo + int(np.ceil(z["offset"])), hi)] = min(1.0, 60.0 / max(z["duration"], 1.0))
        pos = szm & ~impd
        neg = ~near & ~impd & (rng.random(len(df)) < (0.5 if a.smoke else 0.04))
        take = pos | neg
        flags = np.column_stack([df["hr"].notna(), df[["acc_e", "acc_c"]].notna().any(axis=1), df["bad_eeg"] == 0]).astype(np.float32)
        Xtr.append(X[take]); ytr.append(pos[take]); wtr.append(w[take]); ftr.append(np.full(take.sum(), fold[s])); Ftr.append(flags[take])
        P[s] = dict(X=X, runs=runs, szm=szm, impd=impd, sz=sz, hours=len(df) / 3600.0, flags=flags)
        del df
    Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr).astype(int); wtr = np.concatenate(wtr); ftr = np.concatenate(ftr); Ftr = np.vstack(Ftr)
    hours = sum(P[s]["hours"] for s in subs)
    hours_of = {s: P[s]["hours"] for s in subs}
    log("training sample", Xtr.shape, "positives", int(ytr.sum()), f"{hours:.0f} h")

    # ---- outer detectors (out-of-fold per-second scores) + gain importance by block
    imp = {}
    for d, cols in DETS.items():
        for s in subs:
            P[s][d] = np.zeros(len(P[s]["szm"]), np.float32)
        gains = np.zeros(len(cols))
        for k in sorted(set(fold.values())):
            tr = ftr != k
            m = det_model().fit(Xtr[tr][:, cols], ytr[tr], sample_weight=wtr[tr])
            gains += m.booster_.feature_importance("gain")
            for s in subs:
                if fold[s] == k:
                    p = m.predict_proba(P[s]["X"][:, cols])[:, 1].astype(np.float32)
                    p[P[s]["impd"]] = 0.0
                    P[s][d] = p
        if d == "all":
            base = np.array([i % L.NC for i in cols])
            imp = {b: float(gains[np.isin(base, ix)].sum() / gains.sum()) for b, ix in L.BLOCKS.items()}
        log("detector", d, "done")

    # ---- stack: nested inner out-of-fold expert scores -> logistic gate per outer fold
    for s in subs:
        P[s]["stack"] = np.zeros(len(P[s]["szm"]), np.float32)
    gate_coef = []
    for k in sorted(set(fold.values())):
        trk = ftr != k
        inner = np.full((trk.sum(), len(EXPERTS)), np.nan)
        fi = ftr[trk]
        for j in sorted(set(fi)):
            itr, ite = fi != j, fi == j
            for e_i, e in enumerate(EXPERTS):
                c = DETS[e]
                m = det_model().fit(Xtr[trk][itr][:, c], ytr[trk][itr], sample_weight=wtr[trk][itr])
                inner[ite, e_i] = m.predict_proba(Xtr[trk][ite][:, c])[:, 1]
        G = np.hstack([logit(inner), Ftr[trk]])
        gate = LogisticRegression(C=1.0, max_iter=2000).fit(G, ytr[trk], sample_weight=wtr[trk])
        gate_coef.append(dict(zip(["l_eeg", "l_ecg", "l_mov", "hr_avail", "mov_avail", "eeg_good"], gate.coef_[0].round(4).tolist())))
        for s in subs:
            if fold[s] == k:
                Gs = np.hstack([logit(np.column_stack([P[s][e] for e in EXPERTS]).astype(np.float64)), P[s]["flags"]])
                p = gate.predict_proba(Gs)[:, 1].astype(np.float32)
                p[P[s]["impd"]] = 0.0
                P[s]["stack"] = p
        log("stack fold", k, "done", gate_coef[-1])
    for s in subs:
        del P[s]["X"]
    dets = list(DETS) + ["stack"]

    # ---- per-second AUROC (all ictal seconds vs a fixed sample outside the near zones)
    srng = np.random.default_rng(SEED + 7)
    sec = {}
    ys = []
    ps = {d: [] for d in dets}
    for s in subs:
        near = np.zeros(len(P[s]["szm"]), bool)
        for r, lo, hi in P[s]["runs"]:
            for _, z in P[s]["sz"][P[s]["sz"]["run"] == r].iterrows():
                near[lo + max(int(z["onset"]) - rp1.TOL_PRE, 0):min(lo + int(np.ceil(z["offset"])) + rp1.TOL_POST, hi)] = True
        pos = P[s]["szm"] & ~P[s]["impd"]
        neg = ~near & ~P[s]["impd"] & (srng.random(len(near)) < 0.05)
        m = pos | neg
        ys.append(pos[m])
        for d in dets:
            ps[d].append(P[s][d][m])
    yy = np.concatenate(ys)
    for d in dets:
        sec[d] = float(roc_auc_score(yy, np.concatenate(ps[d])))
    log("per-second AUROC", {d: round(v, 3) for d, v in sec.items()})

    # ---- exactness check: 'all' at 50 false per 24 h must reproduce the pilot's 2,518 candidates
    thr50 = L.thr_rp1(P, "all", subs, hours, 50.0)
    t50 = L.event_tables(P, "all", subs, thr50)
    check = dict(threshold=thr50, n_candidates=sum(t["n_cand"] for t in t50.values()), n_true=sum(t["n_true"] for t in t50.values()))
    log("exactness check (pilot: 2518 / 193):", check)

    # ---- permissive candidate lists and event tables
    tabs, thr = {}, {}
    for d in dets:
        thr[d] = L.thr_rp1(P, d, subs, hours, L.FP_PERM)
        tabs[d] = L.event_tables(P, d, subs, thr[d])
        log("candidates", d, f"thr {thr[d]:.4f}", sum(t["n_cand"] for t in tabs[d].values()))
    masks = L.group_masks(P, subs)
    counts = L.group_counts(P, subs, masks)
    res = dict(n_patients=len(subs), hours=hours, n_seizures=int(sum(len(P[s]["sz"]) for s in subs)), group_counts=counts,
               exactness_check=check, per_second_auroc=sec, gain_importance_all=imp, gate_coefficients=gate_coef,
               permissive_threshold=thr, sensitivity={}, ci={}, diff_ci={})
    for fa in L.FA_LEVELS:
        key = str(int(fa))
        res["sensitivity"][key] = {d: L.sens(tabs[d], subs, hours_of, fa, masks) for d in dets}
        b_rng = np.random.default_rng(SEED + int(fa))
        res["ci"][key], res["diff_ci"][key] = L.boot_sens(tabs, subs, hours_of, fa, masks, n_boot if fa == L.PRIMARY_FA else n_boot // 4, b_rng, PAIRS)
        log("FA", key, {d: round(res["sensitivity"][key][d]["all"], 3) for d in dets})

    # ---- top-5 seizure patients removed, per-patient sensitivity (primary operating point)
    nsz = {s: len(P[s]["sz"]) for s in subs}
    top5 = sorted(subs, key=lambda s: -nsz[s])[:5]
    rest = [s for s in subs if s not in top5]
    res["top5"] = top5
    res["top5_removed"] = {d: L.sens(tabs[d], rest, hours_of, L.PRIMARY_FA, masks) for d in dets} if rest else None
    tau = {d: L.cutoff(np.concatenate([tabs[d][s]["false"] for s in subs]), hours, L.PRIMARY_FA) for d in dets}
    res["per_patient"] = {s: dict(n_seizures=nsz[s], **{d: float((tabs[d][s]["best"] > tau[d]).mean()) if nsz[s] else None for d in dets}) for s in subs}

    # ---- pre-registered verdicts
    g = res["sensitivity"]["24"]
    dci = res["diff_ci"]["24"]["all-eeg"]
    m1 = g["all"]["all"] - g["eeg"]["all"]
    m2 = g["all"]["lobe:frontal"] - g["eeg"]["lobe:frontal"]
    res["M1"] = dict(gain=m1, ci95=dci["all"], pass_=bool(m1 >= 0.10 and dci["all"] and dci["all"][0] > 0))
    res["M2"] = dict(gain=m2, ci95=dci["lobe:frontal"], pass_=bool(m2 >= 0.15 and dci["lobe:frontal"] and dci["lobe:frontal"][0] > 0))
    res["pass"] = bool(res["M1"]["pass_"] and res["M2"]["pass_"])
    log("M1", res["M1"], "| M2", res["M2"], "| pass" if res["pass"] else "| fail")

    rows = []
    for s in subs:
        z = P[s]["sz"]
        for i in range(len(z)):
            rows.append(dict(sub=s, sz_id=int(z["sz_id"].iloc[i]), run=int(z["run"].iloc[i]), eventType=z["eventType"].iloc[i],
                             duration=float(z["duration"].iloc[i]), **{c: z[c].iloc[i] for c in L.GROUP_COLS},
                             **{f"best_{d}": float(tabs[d][s]["best"][i]) for d in dets},
                             **{f"det24_{d}": bool(tabs[d][s]["best"][i] > tau[d]) for d in dets}))
    tag = "_smoke" if a.smoke else ""
    pd.DataFrame(rows).to_csv(out / f"s3_detect_seizures{tag}.csv", index=False)
    (out / f"s3_detect{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
