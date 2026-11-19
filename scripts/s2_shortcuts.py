"""Stage 2, tests T6 (P3/P5 premise) and T7 (P4 premise on wearable data). See STAGE2_SPEC.md.

T6  Does a standard pre-ictal protocol inflate results on SeizeIT2? Pre-ictal = [onset-35, onset-5) min
    before lead seizures; interictal = >= 4 h from any onset. 5- and 30-minute trailing medians of the
    pilot's 19 minute features; LightGBM with the pilot's P2 settings. Random minute-level split vs
    patient split, label-shift and fake-seizure controls, a shortcut-only model, an identity probe and
    an alarm view against the rate-matched chance level.
T7  Does detection leakage carry over? Per-second LightGBM, random second-level split vs patient split.

usage: python scripts/s2_shortcuts.py [--feat data/feat] [--out results] [--smoke]
"""
import argparse
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from folds import FOLD, SEED  # noqa: E402


def _imp(name):
    sp = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


rp1, rp2 = _imp("run_p1"), _imp("run_p2phys")
warnings.filterwarnings("ignore")
SOP, SPH, SHIFT = 30, 5, 120
FAR_H = 0.15                         # false alarms per hour for the alarm view
REFRACT = 30                         # minutes


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def wf_auc(y, s, folds):
    num = den = 0.0
    for k in np.unique(folds):
        m = (folds == k) & ~np.isnan(s)
        w = y[m].sum() * (1 - y[m]).sum()
        if w > 0:
            num += w * roc_auc_score(y[m], s[m])
            den += w
    return float(num / den) if den else float("nan")


def cv_scores(X, y, folds, fit=None):
    fit = fit or rp2.fit_gbm
    s = np.full(len(y), np.nan)
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        if y[tr].sum() >= 5 and (1 - y[tr]).sum() >= 5:
            s[te] = fit(X[tr], y[tr], X[te])
    return s


def random_folds(n):
    f = np.zeros(n, int)
    for k, (_, te) in enumerate(KFold(5, shuffle=True, random_state=SEED).split(np.arange(n))):
        f[te] = k
    return f


def timeline(df):
    """Per row: minutes since the previous onset and until the next onset on the zero-gap clock, minute in run."""
    df = df.copy()
    df["min_in_run"] = df["m"]
    tsl, ttn = np.full(len(df), np.nan), np.full(len(df), np.nan)
    for _, g in df.groupby("sub", sort=False):
        idx = g.index.to_numpy()
        clock = np.arange(len(g), dtype=float)
        on = clock[g["n_on"].to_numpy() > 0]
        j = np.searchsorted(on, clock, side="left")          # first onset at or after this minute
        nxt = np.where(j < len(on), on[np.minimum(j, len(on) - 1)] - clock, np.nan)
        jp = np.searchsorted(on, clock, side="left") - 1      # last onset strictly before
        prv = np.where(jp >= 0, clock - on[np.maximum(jp, 0)], np.nan)
        tsl[idx], ttn[idx] = prv, nxt
    df["tsl0"], df["ttn0"] = tsl, ttn
    return df


def labels(df, offset=0):
    """Pre-ictal rows (1) before lead onsets, window shifted `offset` minutes earlier; interictal rows (0)."""
    y = np.full(len(df), -1)
    inter = ((df["tsl0"].isna() | (df["tsl0"] >= 240)) & (df["ttn0"].isna() | (df["ttn0"] >= 240))
             & (df["sz_frac"] == 0)).to_numpy()
    y[inter] = 0
    lead = (df["n_on"] > 0) & (df["tsl0"].isna() | (df["tsl0"] > 240)) & (df["m"] >= SOP + SPH + offset)
    n_lead = 0
    for i in np.flatnonzero(lead.to_numpy()):
        lo, hi = i - (SOP + SPH + offset), i - (SPH + offset)
        same = (df["run"].iloc[lo:hi] == df["run"].iloc[i]).all() and (df["sub"].iloc[lo:hi] == df["sub"].iloc[i]).all()
        if same:
            y[lo:hi] = 1
            n_lead += 1
    return y, n_lead


def fake_labels(df, n_by_sub, rng):
    y = np.full(len(df), -1)
    inter = ((df["tsl0"].isna() | (df["tsl0"] >= 240)) & (df["ttn0"].isna() | (df["ttn0"] >= 240))
             & (df["sz_frac"] == 0)).to_numpy()
    y[inter] = 0
    made = 0
    for sub, n in n_by_sub.items():
        rows = np.flatnonzero((df["sub"] == sub).to_numpy() & inter & (df["m"] >= SOP + SPH).to_numpy())
        rng.shuffle(rows)
        got = 0
        for i in rows:
            if got >= n:
                break
            lo, hi = i - (SOP + SPH), i - SPH
            if (y[lo:i] == 0).all() and (df["run"].iloc[lo:i] == df["run"].iloc[i]).all():
                y[lo:hi] = 1
                y[hi:i] = -1
                got += 1
        made += got
    return y, made


def alarm_view(df, s, y, n_patients_min=1):
    """Threshold patient-split scores so interictal false alarms (30-min refractory) = FAR_H per hour."""
    sub, run = df["sub"].to_numpy(), df["run"].to_numpy()
    inter = y == 0
    hours = inter.sum() / 60

    def n_false(thr):
        n, last = 0, {}
        for i in np.flatnonzero(inter & (s > thr)):
            k = (sub[i], run[i])
            if k not in last or i - last[k] > REFRACT:
                n += 1
                last[k] = i
        return n
    lo, hi = np.nanmin(s), np.nanmax(s)
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if n_false(mid) / hours > FAR_H else (lo, mid)
    thr = hi
    p_chance = 1 - np.exp(-FAR_H * SOP / 60)
    hits = {}
    for i in np.flatnonzero((df["n_on"] > 0).to_numpy()):
        lo_, hi_ = i - (SOP + SPH), i - SPH
        if lo_ >= 0 and (y[lo_:hi_] == 1).all():
            hits.setdefault(sub[i], []).append(bool(np.nanmax(s[lo_:hi_]) > thr))
    allh = [h for v in hits.values() for h in v]
    above = sum(1 for v in hits.values() if len(v) >= n_patients_min and
                binomtest(sum(v), len(v), p_chance, alternative="greater").pvalue < 0.05)
    return dict(threshold=float(thr), false_alarms_per_hour=float(n_false(thr) / hours), sensitivity=float(np.mean(allh)),
                chance_sensitivity=float(p_chance), n_seizures=len(allh), patients=len(hits), patients_above_chance=int(above),
                pooled_p=float(binomtest(sum(allh), len(allh), p_chance, alternative="greater").pvalue))


def t6(feat_dir, rng, smoke):
    rp2.FEAT = Path(feat_dir)
    subs = [s for s in sorted(p.name[2:-8] for p in Path(feat_dir).glob("B_sub-*.parquet")) if s in FOLD]
    df = pd.concat([rp2.load(s) for s in subs], ignore_index=True)
    df = timeline(df)
    Ph = rp2.phys(df, gap=0)
    cols = [3 * i for i in range(len(rp2.BASE))] + [3 * i + 1 for i in range(len(rp2.BASE))]
    X = Ph[:, cols]
    pfold = df["sub"].map(FOLD).to_numpy()
    res = {}

    y, n_lead = labels(df)
    m = y >= 0
    rf = random_folds(m.sum())
    res["primary"] = dict(n_lead_seizures=n_lead, n_preictal_minutes=int((y == 1).sum()), n_interictal_minutes=int((y == 0).sum()),
                          random_split_auroc=wf_auc(y[m], cv_scores(X[m], y[m], rf), rf),
                          patient_split_auroc=wf_auc(y[m], cv_scores(X[m], y[m], pfold[m]), pfold[m]))
    log("T6 primary", res["primary"])

    ys, n_s = labels(df, offset=SHIFT)
    ms = ys >= 0
    rfs = random_folds(ms.sum())
    res["label_shift_120min"] = dict(n_lead_seizures=n_s, random_split_auroc=wf_auc(ys[ms], cv_scores(X[ms], ys[ms], rfs), rfs),
                                     patient_split_auroc=wf_auc(ys[ms], cv_scores(X[ms], ys[ms], pfold[ms]), pfold[ms]))
    log("T6 label shift", res["label_shift_120min"])

    n_by_sub = {}
    for i in np.flatnonzero((df["n_on"] > 0).to_numpy()):
        lo = i - (SOP + SPH)
        if lo >= 0 and (y[lo:i - SPH] == 1).all():
            n_by_sub[df["sub"].iloc[i]] = n_by_sub.get(df["sub"].iloc[i], 0) + 1
    fake = []
    for r in range(2 if smoke else 5):
        yf, made = fake_labels(df, n_by_sub, np.random.default_rng(SEED + 100 + r))
        mf = yf >= 0
        rff = random_folds(mf.sum())
        fake.append(dict(n_fake=made, random_split_auroc=wf_auc(yf[mf], cv_scores(X[mf], yf[mf], rff), rff),
                         patient_split_auroc=wf_auc(yf[mf], cv_scores(X[mf], yf[mf], pfold[mf]), pfold[mf])))
    res["fake_seizures"] = dict(replicates=fake, random_split_auroc_mean=float(np.mean([f["random_split_auroc"] for f in fake])))
    log("T6 fake", res["fake_seizures"]["random_split_auroc_mean"])

    run_ord = df.groupby("sub")["run"].rank(method="dense").to_numpy()
    act = [rp2.BASE.index("act_frac")]
    S = np.column_stack([df["m"].to_numpy(float), run_ord, pd.Categorical(df["sub"]).codes.astype(float),
                         Ph[:, [3 * act[0], 3 * act[0] + 1]]])
    res["shortcut_only"] = dict(random_split_auroc=wf_auc(y[m], cv_scores(S[m], y[m], rf), rf),
                                patient_split_auroc=wf_auc(y[m], cv_scores(S[m], y[m], pfold[m]), pfold[m]))
    log("T6 shortcut-only", res["shortcut_only"])

    inter = y == 0
    Xi, yi = Ph[inter][:, [3 * i for i in range(len(rp2.BASE))]], pd.Categorical(df["sub"][inter]).codes
    pred = np.full(len(yi), -1)
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(Xi):
        mdl = lgb.LGBMClassifier(n_estimators=60 if smoke else 150, learning_rate=0.1, num_leaves=15, min_child_samples=50,
                                 n_jobs=2, verbose=-1, random_state=SEED).fit(Xi[tr], yi[tr])
        pred[te] = mdl.predict(Xi[te])
    res["identity_probe"] = dict(n_patients=int(len(np.unique(yi))), balanced_accuracy=float(balanced_accuracy_score(yi, pred)),
                                 chance=1.0 / len(np.unique(yi)))
    log("T6 identity", res["identity_probe"])

    # alarm view: patient-split model trained on labelled rows, scoring every at-risk minute
    s_all = np.full(len(df), np.nan)
    for k in np.unique(pfold):
        tr = (pfold != k) & m
        te = pfold == k
        if y[tr].sum() >= 5:
            s_all[te] = rp2.fit_gbm(X[tr], y[tr], X[te])
    res["alarm_view_patient_split"] = alarm_view(df, s_all, y)
    log("T6 alarm", res["alarm_view_patient_split"])

    p, s5 = res["primary"], res
    res["p5_premise"] = dict(
        a_random_ge_0p75=bool(p["random_split_auroc"] >= 0.75),
        b_patient_drop_ge_0p10=bool(p["random_split_auroc"] - p["patient_split_auroc"] >= 0.10),
        c_shift_or_fake_ge_0p70=bool(max(s5["label_shift_120min"]["random_split_auroc"], s5["fake_seizures"]["random_split_auroc_mean"]) >= 0.70))
    res["p5_premise"]["pass"] = all(res["p5_premise"].values())
    res["p3_premise"] = dict(shortcut_random_ge_0p65=bool(res["shortcut_only"]["random_split_auroc"] >= 0.65),
                             identity_bal_acc_ge_0p20=bool(res["identity_probe"]["balanced_accuracy"] >= 0.20))
    res["p3_premise"]["pass"] = all(res["p3_premise"].values())
    return res


def t7(feat_dir, rng, smoke):
    rp1.FEAT = Path(feat_dir)
    subs = [s for s in sorted(p.name[2:-8] for p in Path(feat_dir).glob("A_sub-*.parquet")) if s in FOLD]
    Xs, ys, fs = [], [], []
    for sub in subs:
        df = rp1.load(sub)
        sz = df["sz"].to_numpy().astype(bool)
        imp = df["impd"].to_numpy().astype(bool)
        near = pd.Series(sz.astype(float)).rolling(121, center=True, min_periods=1).max().to_numpy() > 0
        pos = sz & ~imp
        neg = ~near & ~imp & (rng.random(len(df)) < (0.2 if smoke else 0.02))
        take = pos | neg
        Xs.append(df.loc[take, rp1.COLS].to_numpy(np.float32))
        ys.append(pos[take].astype(int))
        fs.append(np.full(take.sum(), FOLD[sub]))
        del df
    X, y, pf = np.vstack(Xs), np.concatenate(ys), np.concatenate(fs)

    def fit(Xtr, ytr, Xte):
        return lgb.LGBMClassifier(n_estimators=150 if not smoke else 40, learning_rate=0.05, num_leaves=31, min_child_samples=50,
                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, n_jobs=2, verbose=-1,
                                  random_state=SEED).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    rf = random_folds(len(y))
    r = dict(n_rows=int(len(y)), n_ictal_seconds=int(y.sum()),
             random_split_auroc=wf_auc(y, cv_scores(X, y, rf, fit), rf),
             patient_split_auroc=wf_auc(y, cv_scores(X, y, pf, fit), pf))
    r["gap"] = r["random_split_auroc"] - r["patient_split_auroc"]
    r["pass"] = bool(r["gap"] >= 0.10)
    log("T7", r)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default=str(ROOT / "data" / "feat"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    res = dict(t6=t6(a.feat, rng, a.smoke), t7=t7(a.feat, rng, a.smoke))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / ("s2_shortcuts_smoke.json" if a.smoke else "s2_shortcuts.json")).write_text(json.dumps(res, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
