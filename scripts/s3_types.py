"""Stage 3, Idea 2, test T (STAGE3_SPEC.md): an automatic seizure-type diary from wearable signals.

Every annotated seizure of the pilot patients; timing from the annotation (oracle segmentation).
Tasks: aware (FIA 1 vs FA 0), motor (motor or focal-to-bilateral 1 vs non-motor 0), sleep
(asleep 1 vs awake 0). 33 features from base / ictal / post windows of 8 signals plus log duration,
and missing flags for heart rate and motion. L2 logistic regression, leave-one-patient-out.

usage: python scripts/s3_types.py [--feat data/feat] [--out results] [--cands results/r0/p1_cands.csv] [--smoke]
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
SIG = ["slow", "delta", "ll", "gamma", "hr", "emg", "acc", "gyr"]
FEATS = ([f"base_{s}" for s in SIG] + [f"ictal_{s}" for s in SIG] + [f"ictmax_{s}" for s in SIG]
         + [f"post_{s}" for s in SIG] + ["logdur", "miss_hr", "miss_mov"])
BASE_ONLY = [f"base_{s}" for s in SIG]
ABLATIONS = {
    "ictal_only": [f"ictal_{s}" for s in SIG] + [f"ictmax_{s}" for s in SIG] + ["logdur"],
    "post_only": [f"post_{s}" for s in SIG],
    "no_motion": [f for f in FEATS if not f.endswith(("_acc", "_gyr")) and f != "miss_mov"],
    "no_hr": [f for f in FEATS if not f.endswith("_hr") and f != "miss_hr"],
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sig_matrix(df):
    return np.column_stack([
        df[["slow0", "slow1"]].mean(axis=1), df[["e0_d", "e1_d"]].mean(axis=1), df[["e0_ll", "e1_ll"]].mean(axis=1),
        df[["e0_g", "e1_g"]].mean(axis=1), df["hr"], df["emg"], df[["acc_e", "acc_c"]].max(axis=1), df[["gyr_e", "gyr_c"]].max(axis=1),
    ]).astype(np.float64)


def nanmean(a):
    return np.nanmean(a, axis=0) if len(a) and np.isfinite(a).any() else np.full(a.shape[1], np.nan)


def seizure_feats(S, szm, on, off, n):
    """Features of one seizure inside its run (S, szm already cut to the run; on/off in seconds)."""
    on_i, off_i = int(on), int(np.ceil(off))
    dur = max(off - on, 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = nanmean(S[max(on_i - 300, 0):max(on_i - 30, 0)])
        ic = S[on_i:min(on_i + int(min(dur, 60)) or on_i + 1, n)]
        ictal = nanmean(ic)
        ictmax = np.nanmax(ic, axis=0) if len(ic) and np.isfinite(ic).any() else np.full(S.shape[1], np.nan)
        a, b = min(off_i + 30, n), min(off_i + 330, n)
        seg = S[a:b][~szm[a:b]]
        post = nanmean(seg)
    f = np.concatenate([base, ictal - base, ictmax - base, post - base, [np.log(dur)]])
    miss_hr = float(np.isnan(base[4]) or np.isnan(ictal[4]))
    miss_mov = float(np.isnan(base[6]) or np.isnan(ictal[6]))
    return np.concatenate([f, [miss_hr, miss_mov]])


def task_labels(z):
    et = z["eventType"]
    aware = np.where(et.str.startswith("sz_foc_ia"), 1, np.where(et.str.startswith("sz_foc_a"), 0, -1))
    mot = z["eventType"].map(L.motor)
    motor = np.where(mot.isin(["hyperkinetic", "other motor"]), 1, np.where(mot == "non-motor", 0, -1))
    vig = z["vigilance"].fillna("un")
    sleep = np.where(vig == "asleep", 1, np.where(vig == "awake", 0, -1))
    return {"aware": aware, "motor": motor, "sleep": sleep}


def fit_predict(Xtr, ytr, Xte, kind="lr"):
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Xtr = np.where(np.isnan(Xtr), med, Xtr)
    Xte = np.where(np.isnan(Xte), med, Xte)
    if kind == "gbm":
        m = lgb.LGBMClassifier(n_estimators=100, num_leaves=7, min_child_samples=10, learning_rate=0.05, verbose=-1,
                               n_jobs=2, random_state=SEED, class_weight="balanced").fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    m = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000, random_state=SEED).fit((Xtr - mu) / sd, ytr)
    return m.predict_proba((Xte - mu) / sd)[:, 1]


def lopo(X, y, sub, kind="lr"):
    s = np.full(len(y), np.nan)
    for p in np.unique(sub):
        te, tr = sub == p, sub != p
        if len(np.unique(y[tr])) < 2:
            continue
        s[te] = fit_predict(X[tr], y[tr], X[te], kind)
    return s


def auc(y, s, w=None):
    """AUROC over rows with a finite score (NaN if one class is missing)."""
    m = np.isfinite(s)
    if not (0 < y[m].sum() < m.sum()):
        return float("nan")
    return float(roc_auc_score(y[m], s[m], sample_weight=None if w is None else w[m]))


def pw_auc(y, s, sub):
    n = pd.Series(sub).map(pd.Series(sub).value_counts()).to_numpy()
    return auc(y, s, 1.0 / n)


def boot_auc(y, s, sub, n_boot, rng, s2=None):
    ids = np.unique(sub)
    idx = {p: np.flatnonzero(sub == p) for p in ids}
    a, d = [], []
    for _ in range(n_boot):
        pick = np.concatenate([idx[p] for p in rng.choice(ids, len(ids))])
        if 0 < y[pick].sum() < len(pick):
            a.append(auc(y[pick], s[pick]))
            if s2 is not None:
                d.append(a[-1] - auc(y[pick], s2[pick]))
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] if np.isfinite(v).sum() > 10 else None
    return ci(np.array(a)), ci(np.array(d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default=str(ROOT / "data" / "feat"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--cands", default=str(ROOT / "results" / "r0" / "p1_cands.csv"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    rp1.FEAT = Path(a.feat)
    n_boot, n_perm = (200, 3) if a.smoke else (2000, 20)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ev = pd.read_csv(ROOT / "data" / "index" / "events_all.csv")
    subs = [s for s in sorted(p.name[2:-8] for p in Path(a.feat).glob("A_sub-*.parquet")) if s in FOLD]
    cands = pd.read_csv(a.cands) if Path(a.cands).exists() else None

    rows, crow = [], []
    for s in subs:
        df = rp1.load(s)
        S = sig_matrix(df)
        run = df["run"].to_numpy()
        szm_all = df["sz"].to_numpy().astype(bool)
        runs = {r: (lo, hi) for r, lo, hi in L.run_bounds(run)}
        z = L.seizures(ev, s)
        lab = task_labels(z)
        for i in range(len(z)):
            lo, hi = runs[int(z["run"].iloc[i])]
            f = seizure_feats(S[lo:hi], szm_all[lo:hi], float(z["onset"].iloc[i]), float(z["offset"].iloc[i]), hi - lo)
            rows.append(dict(sub=s, sz_id=int(z["sz_id"].iloc[i]), eventType=z["eventType"].iloc[i],
                             **{t: int(lab[t][i]) for t in lab}, **dict(zip(FEATS, f))))
        if cands is not None:            # detected seizures: first true R0 candidate per seizure, its own start / end
            c = cands[(cands["sub"] == s) & cands["tp"]].sort_values(["sz_id", "start"]).drop_duplicates("sz_id")
            for _, r in c.iterrows():
                lo, hi = runs[int(r["run"])]
                f = seizure_feats(S[lo:hi], szm_all[lo:hi], float(r["start"]), float(r["end"]) + 1, hi - lo)
                crow.append(dict(sub=s, sz_id=int(r["sz_id"]), **dict(zip(FEATS, f))))
        del df
    T = pd.DataFrame(rows)
    C = pd.DataFrame(crow)
    log(f"{len(T)} seizures from {T['sub'].nunique()} patients; {len(C)} detected")

    res = dict(n_seizures=len(T), tasks={})
    for task in ("aware", "motor", "sleep"):
        D = T[T[task] >= 0].reset_index(drop=True)
        y = D[task].to_numpy()
        sub = D["sub"].to_numpy()
        X = D[FEATS].to_numpy(np.float64)
        s = lopo(X, y, sub)
        ok = ~np.isnan(s)
        y, s, sub, Xo = y[ok], s[ok], sub[ok], X[ok]
        r = dict(n=int(len(y)), n_pos=int(y.sum()), n_patients=int(len(np.unique(sub))),
                 patients_pos=int(len(np.unique(sub[y == 1]))), patients_neg=int(len(np.unique(sub[y == 0]))),
                 patients_both=int(sum(1 for p in np.unique(sub) if 0 < y[sub == p].sum() < (sub == p).sum())))
        r["auroc"] = auc(y, s)
        r["patient_weighted_auroc"] = pw_auc(y, s, sub)
        base = lopo(D.loc[ok, BASE_ONLY].to_numpy(np.float64), y, sub)
        r["base_only_auroc"] = auc(y, base)
        r["ci95"], r["minus_base_ci95"] = boot_auc(y, s, sub, n_boot, np.random.default_rng(SEED), base)
        perm_rng = np.random.default_rng(SEED + 1)
        r["permutation_null"] = [auc(yp, lopo(Xo, yp, sub)) for yp in (perm_rng.permutation(y) for _ in range(n_perm))]
        r["n_perm_at_least_real"] = int(np.sum(np.nan_to_num(np.array(r["permutation_null"]), nan=0.0) >= r["auroc"]))
        r["gbm_auroc"] = auc(y, lopo(Xo, y, sub, "gbm"))
        r["ablations"] = {k: auc(y, lopo(D.loc[ok, cols].to_numpy(np.float64), y, sub)) for k, cols in ABLATIONS.items()}
        wp = {}
        for p in np.unique(sub):
            m = sub == p
            if y[m].sum() >= 2 and (1 - y[m]).sum() >= 2:
                wp[p] = float(roc_auc_score(y[m], s[m]))
        r["within_patient"] = wp
        r["single_feature_auroc"] = {f: float(roc_auc_score(y[np.isfinite(Xo[:, i])], Xo[np.isfinite(Xo[:, i]), i]))
                                     for i, f in enumerate(FEATS) if np.isfinite(Xo[:, i]).sum() > 20 and not f.startswith("miss")}
        if len(C):                       # detected seizures, models trained on other patients' annotated seizures
            Dc = C.merge(D[["sub", "sz_id", task]], on=["sub", "sz_id"])
            if len(Dc) and 0 < Dc[task].sum() < len(Dc):
                sc = np.full(len(Dc), np.nan)
                for p in Dc["sub"].unique():
                    te = (Dc["sub"] == p).to_numpy()
                    tr = (D["sub"] != p).to_numpy()
                    if len(np.unique(D.loc[tr, task])) == 2:
                        sc[te] = fit_predict(D.loc[tr, FEATS].to_numpy(np.float64), D.loc[tr, task].to_numpy(), Dc.loc[te, FEATS].to_numpy(np.float64))
                okc = ~np.isnan(sc)
                r["detected"] = dict(n=int(okc.sum()), n_pos=int(Dc.loc[okc, task].sum()),
                                     auroc=auc(Dc.loc[okc, task].to_numpy(), sc[okc]))
        bar = (0.80, 0.65) if task == "sleep" else (0.75, 0.60)
        ok_ = r["auroc"] >= bar[0] and r["ci95"] is not None and r["ci95"][0] > bar[1] and r["n_perm_at_least_real"] == 0
        if task != "sleep":
            ok_ = ok_ and r["patient_weighted_auroc"] >= 0.70 and r["auroc"] - r["base_only_auroc"] >= 0.05
        r["pass_"] = bool(ok_)
        res["tasks"][task] = r
        log(task, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("n", "n_pos", "n_patients", "auroc", "patient_weighted_auroc", "base_only_auroc", "ci95", "n_perm_at_least_real", "gbm_auroc", "pass_")})
    res["pass_"] = res["tasks"]["aware"]["pass_"]
    tag = "_smoke" if a.smoke else ""
    T.to_csv(out / f"s3_types_seizures{tag}.csv", index=False)
    (out / f"s3_types{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
