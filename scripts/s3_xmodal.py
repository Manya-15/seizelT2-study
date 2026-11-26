"""Stage 3, Idea 3, test X (STAGE3_SPEC.md): label-free seizure detection from cross-modal consistency.

For 5 per-second targets (heart rate, EEG delta, line length, gamma, EMG) a LightGBM regressor
predicts the target from motion (both devices: value, 10-s and 60-s causal means) plus the target's
own 300-s baseline that ended 10 s earlier (model X). The control H sees only that own baseline.
Regressors are trained on 2% of all non-impedance seconds of the training folds, seizure seconds
included, so no seizure label is used. Score = mean over targets of the positive standardised
residual, averaged over the last 10 s.

Also: the supervised pilot detector 'all' with and without the residual features ('all+X').

usage: python scripts/s3_xmodal.py [--feat data/feat] [--out results] [--smoke]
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
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from folds import FOLD, SEED  # noqa: E402
import s3lib as L  # noqa: E402

rp1 = L.rp1
warnings.filterwarnings("ignore")
TARGETS = ["hr", "eeg_d", "eeg_ll", "eeg_g", "emg"]
MOTION = ["acc_e", "acc_c", "gyr_e", "gyr_c"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def per_run_roll(v, run, w, shift=0):
    """Causal rolling mean inside each run (min_periods 1, or 60 for the 300-s baseline), optional shift."""
    s = pd.Series(v)
    g = s.groupby(run, sort=False)
    r = g.rolling(w, min_periods=60 if w >= 300 else 1).mean().reset_index(level=0, drop=True).sort_index()
    if shift:
        r = r.groupby(run, sort=False).shift(shift)
    return r.to_numpy(np.float32)


def signals(df):
    run = df["run"].to_numpy()
    T = pd.DataFrame({
        "hr": df["hr"],
        "eeg_d": df[["e0_d", "e1_d"]].mean(axis=1),
        "eeg_ll": df[["e0_ll", "e1_ll"]].mean(axis=1),
        "eeg_g": df[["e0_g", "e1_g"]].mean(axis=1),
        "emg": df["emg"],
    }).to_numpy(np.float32)
    M = []
    for c in MOTION:
        v = df[c].to_numpy(np.float32)
        M += [v, per_run_roll(v, run, 10), per_run_roll(v, run, 60)]
    M = np.column_stack(M).astype(np.float32)
    B = np.column_stack([per_run_roll(T[:, k], run, 300, shift=10) for k in range(T.shape[1])]).astype(np.float32)
    return T, M, B


def reg():
    return lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                             n_jobs=4, verbose=-1, random_state=SEED)


def roll10(z, run):
    return np.column_stack([per_run_roll(z[:, k], run, 10) for k in range(z.shape[1])])


def auc_boot(parts, keys, n_boot, rng):
    """Pooled per-second AUROC per score key and patient-bootstrap intervals; parts: {sub: (y, {key: score})}."""
    subs = list(parts)
    y = np.concatenate([parts[s][0] for s in subs])
    res = {k: float(roc_auc_score(y, np.concatenate([parts[s][1][k] for s in subs]))) for k in keys}
    bs = {k: [] for k in keys}
    diff = []
    for _ in range(n_boot):
        pick = rng.choice(subs, len(subs))
        yb = np.concatenate([parts[s][0] for s in pick])
        if yb.sum() == 0 or yb.all():
            continue
        v = {k: roc_auc_score(yb, np.concatenate([parts[s][1][k] for s in pick])) for k in keys}
        for k in keys:
            bs[k].append(v[k])
        diff.append(v["X"] - v["H"])
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return res, {k: ci(bs[k]) for k in keys}, ci(diff)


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
    rng = np.random.default_rng(SEED)          # pilot detector sample (same draw order as run_p1)
    rrng = np.random.default_rng(SEED + 3)     # 2% regression sample
    ev = pd.read_csv(ROOT / "data" / "index" / "events_all.csv")
    subs = [s for s in sorted(p.name[2:-8] for p in Path(a.feat).glob("A_sub-*.parquet")) if s in FOLD]
    fold = {s: (i % 3 if a.smoke else FOLD[s]) for i, s in enumerate(subs)}
    folds = sorted(set(fold.values()))

    P = {}
    Dtr = dict(X=[], y=[], w=[], f=[], s=[], i=[])
    for s in subs:
        df = rp1.load(s)
        run = df["run"].to_numpy()
        X = rp1.context(df)
        T, M, B = signals(df)
        sz = L.seizures(ev, s)
        runs = L.run_bounds(run)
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
        Dtr["y"].append(pos[take]); Dtr["w"].append(w[take]); Dtr["f"].append(np.full(take.sum(), fold[s]))
        Dtr["s"].append(np.full(take.sum(), s)); Dtr["i"].append(np.flatnonzero(take))
        rsel = ~impd & (rrng.random(len(df)) < (0.2 if a.smoke else 0.02))
        P[s] = dict(X=X, T=T, M=M, B=B, run=run, runs=runs, szm=szm, impd=impd, near=near, sz=sz, hours=len(df) / 3600.0, rsel=rsel)
        del df
    hours = sum(P[s]["hours"] for s in subs)
    hours_of = {s: P[s]["hours"] for s in subs}
    log(f"{len(subs)} patients, {hours:.0f} h")

    # ---- regressors per fold and target, X (motion + own baseline) and H (own baseline only)
    scale = {}
    for s in subs:
        P[s]["zX"] = np.full(P[s]["T"].shape, np.nan, np.float32)
        P[s]["zH"] = np.full(P[s]["T"].shape, np.nan, np.float32)
    for k in folds:
        tr = [s for s in subs if fold[s] != k]
        te = [s for s in subs if fold[s] == k]
        for t_i, t in enumerate(TARGETS):
            Ytr = np.concatenate([P[s]["T"][P[s]["rsel"], t_i] for s in tr])
            Mtr = np.vstack([P[s]["M"][P[s]["rsel"]] for s in tr])
            Btr = np.concatenate([P[s]["B"][P[s]["rsel"], t_i] for s in tr])[:, None]
            ok = np.isfinite(Ytr)
            for name, Ztr in (("X", np.hstack([Mtr, Btr])), ("H", Btr)):
                m = reg().fit(Ztr[ok], Ytr[ok])
                res_tr = Ytr[ok] - m.predict(Ztr[ok])
                sc = 1.4826 * float(np.median(np.abs(res_tr))) or 1.0
                scale[f"{k}_{t}_{name}"] = sc
                for s in te:
                    Zte = np.hstack([P[s]["M"], P[s]["B"][:, [t_i]]]) if name == "X" else P[s]["B"][:, [t_i]]
                    P[s][f"z{name}"][:, t_i] = (P[s]["T"][:, t_i] - m.predict(Zte)) / sc
        log("regressors fold", k, "done")
    for s in subs:
        del P[s]["M"], P[s]["B"]

    # ---- label-free scores
    for s in subs:
        run = P[s]["run"]
        for name in ("X", "H"):
            zp = np.clip(P[s][f"z{name}"], 0, None)
            r10 = roll10(zp, run)
            sc = np.nanmean(r10, axis=1)
            mx = np.nanmax(np.where(np.isnan(r10), -np.inf, r10), axis=1)
            sc = np.nan_to_num(sc, nan=0.0).astype(np.float32)
            mx = np.where(np.isfinite(mx), mx, 0.0).astype(np.float32)
            sc[P[s]["impd"]] = 0.0
            mx[P[s]["impd"]] = 0.0
            P[s][f"S{name}"], P[s][f"Smax{name}"] = sc, mx
            P[s][f"r10{name}"] = r10

    # ---- per-second AUROC (all ictal seconds vs fixed 5% sample outside near zones)
    srng = np.random.default_rng(SEED + 7)
    parts, parts_t = {}, {}
    sz_sec = {}
    for s in subs:
        pos = P[s]["szm"] & ~P[s]["impd"]
        neg = ~P[s]["near"] & ~P[s]["impd"] & (srng.random(len(pos)) < 0.05)
        m = pos | neg
        parts[s] = (pos[m].astype(int), {"X": P[s]["SX"][m], "H": P[s]["SH"][m], "maxX": P[s]["SmaxX"][m], "maxH": P[s]["SmaxH"][m]})
        parts_t[s] = (pos[m].astype(int), {f"{n}_{t}": np.nan_to_num(P[s][f"r10{n}"][m, i], nan=0.0) for i, t in enumerate(TARGETS) for n in ("X", "H")})
        # seizure id of every ictal second (for group AUROC)
        sid = np.full(len(pos), -1)
        for _, z in P[s]["sz"].iterrows():
            lo = next(l for r_, l, h in P[s]["runs"] if r_ == z["run"])
            sid[lo + int(z["onset"]):lo + int(np.ceil(z["offset"]))] = z["sz_id"]
        sz_sec[s] = sid[m]
    auc, ci, dci = auc_boot(parts, ["X", "H", "maxX", "maxH"], n_boot, np.random.default_rng(SEED + 11))
    yall = np.concatenate([parts_t[s][0] for s in subs])
    per_target = {k: float(roc_auc_score(yall, np.concatenate([parts_t[s][1][k] for s in subs]))) for k in parts_t[subs[0]][1]}
    within = {}
    for key in ("X", "H"):
        v = [roc_auc_score(parts[s][0], parts[s][1][key]) for s in subs if 0 < parts[s][0].sum() < len(parts[s][0])]
        within[key] = dict(mean=float(np.mean(v)), n_patients=len(v))
    by_group = {}
    for col in L.GROUP_COLS:
        for val in sorted(set().union(*[set(P[s]["sz"][col]) for s in subs])):
            ys, sx, sh = [], [], []
            for s in subs:
                ids = set(P[s]["sz"].loc[P[s]["sz"][col] == val, "sz_id"])
                y, sc = parts[s]
                keep = (y == 0) | np.isin(sz_sec[s], list(ids))
                ys.append(y[keep]); sx.append(sc["X"][keep]); sh.append(sc["H"][keep])
            yg = np.concatenate(ys)
            if yg.sum() >= 30:
                by_group[f"{col}:{val}"] = dict(ictal_seconds=int(yg.sum()), X=float(roc_auc_score(yg, np.concatenate(sx))),
                                                 H=float(roc_auc_score(yg, np.concatenate(sh))))
    log("per-second AUROC", auc, ci, "X-H", dci)

    # ---- supervised 'all' with and without residual features
    yD = np.concatenate(Dtr["y"]).astype(int); wD = np.concatenate(Dtr["w"]); fD = np.concatenate(Dtr["f"])
    XD = np.vstack([P[s]["X"][i] for s, i in zip(subs, Dtr["i"])])
    ZD = np.vstack([np.hstack([P[s]["zX"][i], P[s]["r10X"][i]]) for s, i in zip(subs, Dtr["i"])])
    for name, use_z in (("all", False), ("all+X", True)):
        for k in folds:
            tr = fD != k
            Xk = np.hstack([XD, ZD]) if use_z else XD
            m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50, subsample=0.8,
                                   subsample_freq=1, colsample_bytree=0.7, n_jobs=4, verbose=-1, random_state=SEED).fit(Xk[tr], yD[tr], sample_weight=wD[tr])
            for s in subs:
                if fold[s] == k:
                    Xs = np.hstack([P[s]["X"], P[s]["zX"], P[s]["r10X"]]) if use_z else P[s]["X"]
                    p = m.predict_proba(Xs)[:, 1].astype(np.float32)
                    p[P[s]["impd"]] = 0.0
                    P[s][name] = p
        log("detector", name, "done")
    for s in subs:
        del P[s]["X"]

    # ---- event level
    masks = L.group_masks(P, subs)
    tabs, thr = {}, {}
    for d, fn in (("SX", L.thr_quantile), ("SH", L.thr_quantile), ("all", L.thr_rp1), ("all+X", L.thr_rp1)):
        thr[d] = fn(P, d, subs, hours, L.FP_PERM)
        tabs[d] = L.event_tables(P, d, subs, thr[d])
        log("candidates", d, f"thr {thr[d]:.4f}", sum(t["n_cand"] for t in tabs[d].values()))
    ev_res = {"sensitivity": {}, "ci": {}, "diff_ci": {}}
    for fa in L.FA_LEVELS:
        key = str(int(fa))
        ev_res["sensitivity"][key] = {d: L.sens(tabs[d], subs, hours_of, fa, masks) for d in tabs}
        ev_res["ci"][key], ev_res["diff_ci"][key] = L.boot_sens(tabs, subs, hours_of, fa, masks,
                                                                n_boot if fa == L.PRIMARY_FA else n_boot // 4,
                                                                np.random.default_rng(SEED + int(fa)), [("SX", "SH"), ("all+X", "all")])
        log("FA", key, {d: round(ev_res["sensitivity"][key][d]["all"], 3) for d in tabs})

    x1 = dict(auroc=auc["X"], ci95=ci["X"], pass_=bool(auc["X"] >= 0.75 and ci["X"][0] > 0.65))
    x2 = dict(diff=auc["X"] - auc["H"], ci95=dci, pass_=bool(auc["X"] - auc["H"] >= 0.05 and dci[0] > 0))
    res = dict(n_patients=len(subs), hours=hours, per_second_auroc=auc, per_second_ci95=ci, X_minus_H_ci95=dci,
               within_patient=within, per_target_auroc=per_target, by_group_auroc=by_group, residual_scale=scale,
               permissive_threshold=thr, event=ev_res, group_counts=L.group_counts(P, subs, masks),
               X1=x1, X2=x2, pass_=bool(x1["pass_"] and x2["pass_"]))
    log("X1", x1, "| X2", x2, "| pass" if res["pass_"] else "| fail")
    tag = "_smoke" if a.smoke else ""
    (out / f"s3_xmodal{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
