"""Stage 2, P1 tests T1-T3 (STAGE2_SPEC.md).

T1  clean-baseline postictal test: true vs false candidates from after-minus-before changes in 8 fixed
    features, L2 logistic regression, held-out patients.
T2  do those features cut false alarms per 24 h at matched sensitivity, against a fair reference?
T3  do heart rate / motion see the seizures the EEG detector misses?

Candidates come from the R0 rerun of scripts/run_p1.py (its p1_cands.csv); features are read from
data/feat/A_sub-XXX.parquet with the pilot's own loader (scripts/run_p1.py: load()).

usage: python scripts/s2_p1.py --cands results/r0/p1_cands.csv [--feat data/feat] [--out results] [--smoke]
"""
import argparse
import importlib.util
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from folds import SEED  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_p1", ROOT / "scripts" / "run_p1.py")
rp1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp1)
warnings.filterwarnings("ignore")

PRE = (-600, -120)            # before-window, seconds relative to candidate start (pilot)
POST = (30, 330)              # after-window, seconds relative to candidate end (pilot primary)
MIN_PRE, MIN_POST = 120, 150
CLEAN_S = 1800                # no seizure (or, deployable rule, no earlier candidate) ended in the 30 min before
FEATS = ["d_slow", "d_delta", "d_ll", "d_hr", "d_emg", "d_acc", "d_gyr", "tr_slow"]
FLAGS = ["miss_hr", "miss_mov", "miss_emg"]
GRID = np.array([0.2, 0.3, 0.4])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def signals(df):
    """Per-second derived signals used by T1-T3 (bad EEG, unreliable heart rate already NaN via rp1.load)."""
    s = pd.DataFrame(index=df.index)
    s["slow"] = df[["slow0", "slow1"]].mean(axis=1)
    s["delta"] = df[["e0_d", "e1_d"]].mean(axis=1)
    s["ll"] = df[["e0_ll", "e1_ll"]].mean(axis=1)
    s["hr"] = df["hr"]
    s["emg"] = df["emg"]
    s["acc"] = df[["acc_e", "acc_c"]].max(axis=1)
    s["gyr"] = df[["gyr_e", "gyr_c"]].max(axis=1)
    return s.to_numpy(np.float64)


def wmean(M, szm, a, b, n):
    a, b = max(a, 0), min(b, n)
    if b - a < 1:
        return np.full(M.shape[1], np.nan), 0, None
    seg = M[a:b][~szm[a:b]]
    if len(seg) < 2:
        return np.full(M.shape[1], np.nan), len(seg), None
    return np.nanmean(seg, axis=0), len(seg), seg


def cand_features(c, feat_dir):
    rows = []
    for sub, g in c.groupby("sub", sort=False):
        df = rp1.load(sub) if feat_dir is None else load_from(feat_dir, sub)
        S = signals(df)
        run = df["run"].to_numpy()
        szm_all = df["sz"].to_numpy().astype(bool)
        starts = {r: int(np.flatnonzero(run == r)[0]) for r in np.unique(run)}
        lens = {r: int((run == r).sum()) for r in np.unique(run)}
        for i, r in g.iterrows():
            lo, n = starts[r["run"]], lens[r["run"]]
            M, szm = S[lo:lo + n], szm_all[lo:lo + n]
            pre, n_pre, _ = wmean(M, szm, int(r["start"]) + PRE[0], int(r["start"]) + PRE[1], n)
            post, n_post, seg = wmean(M, szm, int(r["end"]) + POST[0], int(r["end"]) + POST[1], n)
            d = post - pre
            tr = np.nan
            if seg is not None and len(seg) >= 4:
                h = len(seg) // 2
                tr = np.nanmean(seg[h:, 0]) - np.nanmean(seg[:h, 0])
            rows.append(dict(idx=i, n_pre2=n_pre, n_post2=n_post, d_slow=d[0], d_delta=d[1], d_ll=d[2], d_hr=d[3],
                             d_emg=d[4], d_acc=d[5], d_gyr=d[6], tr_slow=tr))
        del df
    f = pd.DataFrame(rows).set_index("idx").sort_index()
    f["miss_hr"] = f["d_hr"].isna().astype(float)
    f["miss_mov"] = (f["d_acc"].isna() & f["d_gyr"].isna()).astype(float)
    f["miss_emg"] = f["d_emg"].isna().astype(float)
    return f


def load_from(feat_dir, sub):
    old = rp1.FEAT
    rp1.FEAT = Path(feat_dir)
    try:
        return rp1.load(sub)
    finally:
        rp1.FEAT = old


def clean_flags(c, sz):
    """Annotated clean rule and the deployable (earlier-candidate) rule, per candidate."""
    ann, dep = [], []
    for i, r in c.iterrows():
        z = sz[(sz["sub"] == r["sub"]) & (sz["run"] == r["run"])]
        hit = (z["onset"] - rp1.TOL_PRE <= r["end"]) & (z["offset"] + rp1.TOL_POST >= r["start"])
        prev = z[~hit & (z["offset"] < r["start"])]
        ann.append(not ((r["start"] - prev["offset"]) <= CLEAN_S).any())
        o = c[(c["sub"] == r["sub"]) & (c["run"] == r["run"]) & (c["end"] < r["start"])]
        dep.append(not ((r["start"] - o["end"]) <= CLEAN_S).any())
    return np.array(ann), np.array(dep)


def fit_lr(X, y, folds, C=0.1, seed=SEED):
    oof = np.full(len(y), np.nan)
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        if y[tr].sum() < 5 or (1 - y[tr]).sum() < 5 or te.sum() == 0:
            continue
        med = np.nanmedian(X[tr], axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        Xtr = np.where(np.isnan(X[tr]), med, X[tr])
        Xte = np.where(np.isnan(X[te]), med, X[te])
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed)
        m.fit((Xtr - mu) / sd, y[tr])
        oof[te] = m.predict_proba((Xte - mu) / sd)[:, 1]
    return oof


def wf_auc(y, s, folds):
    num = den = 0.0
    for k in np.unique(folds):
        m = (folds == k) & ~np.isnan(s)
        w = y[m].sum() * (1 - y[m]).sum()
        if w > 0:
            num += w * roc_auc_score(y[m], s[m])
            den += w
    return float(num / den) if den else float("nan")


def report(y, s, folds, subs, rng, n_boot, top5):
    ok = ~np.isnan(s)
    res = dict(n_true=int(y[ok].sum()), n_false=int((1 - y[ok]).sum()), within_fold=wf_auc(y, s, folds))
    per = [roc_auc_score(y[(subs == p) & ok], s[(subs == p) & ok]) for p in np.unique(subs)
           if y[(subs == p) & ok].sum() >= 3 and (1 - y[(subs == p) & ok]).sum() >= 3]
    res["within_patient_mean"] = float(np.mean(per)) if per else None
    res["within_patient_n"] = len(per)
    keep = ~np.isin(subs, top5)
    res["top5_removed_within_fold"] = wf_auc(y[keep], s[keep], folds[keep])
    ids = np.unique(subs)
    idx = {p: np.flatnonzero(subs == p) for p in ids}
    bs = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[p] for p in rng.choice(ids, len(ids))])
        a = wf_auc(y[pick], s[pick], folds[pick])
        if a == a:
            bs.append(a)
    res["ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else None
    return res


def shuffle_null(X, y, folds, subs, rng, n):
    out = []
    for i in range(n):
        yp = y.copy()
        for p in np.unique(subs):
            m = subs == p
            yp[m] = rng.permutation(yp[m])
        out.append(wf_auc(yp, fit_lr(X, yp, folds, seed=SEED + i), folds))
    return out


def t3(feat_dir, subs, sz, reached, rng, n_boot):
    """Ictal change in heart rate and motion vs random control windows, per seizure."""
    recs = []
    for sub in subs:
        df = load_from(feat_dir, sub)
        S = signals(df)
        run = df["run"].to_numpy()
        for r_ in np.unique(run):
            sel = np.flatnonzero(run == r_)
            M = S[sel]
            n = len(sel)
            z = sz[(sz["sub"] == sub) & (sz["run"] == r_)]
            busy = np.zeros(n, bool)
            for q in z.itertuples():
                busy[max(int(q.onset) - CLEAN_S, 0):min(int(np.ceil(q.offset)) + CLEAN_S, n)] = True
            free = np.flatnonzero(~busy)
            for q in z.itertuples():
                on, du = int(q.onset), max(1, min(int(round(q.duration)), 60))
                for kind, t0 in [("seizure", on)] + [("control", int(t)) for t in
                                                     (rng.choice(free, 10) if len(free) else [])]:
                    if t0 - 300 < 0 or t0 + du > n:
                        continue
                    a = M[t0 - 300:t0 - 30]
                    b = M[t0:t0 + du]
                    va, vb = np.isfinite(a[:, 3]).sum(), np.isfinite(b[:, 3]).sum()
                    recs.append(dict(sub=sub, key=f"{sub}_{q.sz_id}", kind=kind, eventType=q.eventType,
                                     d_hr=np.nanmean(b[:, 3]) - np.nanmean(a[:, 3]) if va >= 10 and vb >= 10 else np.nan,
                                     d_acc=np.nanmean(b[:, 5]) - np.nanmean(a[:, 5]),
                                     reached=f"{sub}_{q.sz_id}" in reached))
        del df
    t = pd.DataFrame(recs)
    out = {}
    for grp, m in (("all", np.ones(len(t), bool)), ("missed", ~t["reached"].to_numpy()), ("reached", t["reached"].to_numpy())):
        for sig in ("d_hr", "d_acc"):
            u = t[m & t[sig].notna().to_numpy()]
            y = (u["kind"] == "seizure").to_numpy().astype(int)
            if y.sum() < 3 or (1 - y).sum() < 3:
                out[f"{grp}_{sig}"] = None
                continue
            s = u[sig].to_numpy()
            ids = u["sub"].unique()
            bs = []
            for _ in range(n_boot):
                pick = np.concatenate([np.flatnonzero(u["sub"].to_numpy() == p) for p in rng.choice(ids, len(ids))])
                if y[pick].sum() and (1 - y[pick]).sum():
                    bs.append(roc_auc_score(y[pick], s[pick]))
            out[f"{grp}_{sig}"] = dict(n_seizures=int(y.sum()), n_controls=int((1 - y).sum()),
                                       auroc=float(roc_auc_score(y, s)),
                                       ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                       median_change_seizure=float(np.median(s[y == 1])),
                                       median_change_control=float(np.median(s[y == 0])))
    return out, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", required=True)
    ap.add_argument("--feat", default=str(ROOT / "data" / "feat"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    n_boot, n_null = (100, 3) if a.smoke else (2000, 20)
    rng = np.random.default_rng(SEED)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    c = pd.read_csv(a.cands)
    ev = pd.read_csv(ROOT / "data" / "index" / "events_all.csv")
    sz = ev[ev["eventType"].str.startswith("sz")].copy()
    sz["sz_id"] = sz.groupby("sub").cumcount()
    sz["offset"] = sz["onset"] + sz["duration"]
    subs_all = list(c["sub"].unique())
    log(f"{len(c)} candidates ({int(c['tp'].sum())} true) from {len(subs_all)} patients")

    f = cand_features(c, a.feat)
    c = c.join(f)
    ann, dep = clean_flags(c, sz)
    c["clean"], c["clean_dep"] = ann, dep
    valid = ((c["n_pre2"] >= MIN_PRE) & (c["n_post2"] >= MIN_POST)).to_numpy()
    y = c["tp"].to_numpy().astype(int)
    folds = c["fold"].to_numpy()
    subs = c["sub"].to_numpy()
    X = c[FEATS + FLAGS].to_numpy(np.float64)
    cnt = sz[sz["sub"].isin(subs_all)].groupby("sub").size().sort_values(ascending=False)
    top5 = list(cnt.index[:5])
    res = dict(n_candidates=len(c), n_true=int(y.sum()), valid_windows=int(valid.sum()),
               clean_valid_true=int((valid & ann & (y == 1)).sum()), clean_valid_false=int((valid & ann & (y == 0)).sum()))

    # ---- T1: primary, clean + valid
    m = valid & ann
    s1 = np.full(len(c), np.nan)
    s1[m] = fit_lr(X[m], y[m], folds[m])
    res["t1_primary"] = report(y[m], s1[m], folds[m], subs[m], rng, n_boot, top5)
    res["t1_primary"]["shuffle_null"] = shuffle_null(X[m], y[m], folds[m], subs[m], rng, n_null)
    r = res["t1_primary"]
    r["n_shuffles_at_least_real"] = int(np.sum(np.array(r["shuffle_null"]) >= r["within_fold"]))
    r["pass"] = bool(r["within_fold"] >= 0.70 and r["ci95"] is not None and r["ci95"][0] > 0.60 and r["n_shuffles_at_least_real"] == 0)
    log("T1 primary", round(r["within_fold"], 3), r["ci95"], "pass" if r["pass"] else "fail")

    # secondary views (reported, not decisive)
    sec = {}
    s_all = np.full(len(c), np.nan)
    s_all[valid] = fit_lr(X[valid], y[valid], folds[valid])
    sec["all_valid_candidates_not_cleaned"] = report(y[valid], s_all[valid], folds[valid], subs[valid], rng, n_boot // 4, top5)
    md = valid & dep
    s_dep = np.full(len(c), np.nan)
    s_dep[md] = fit_lr(X[md], y[md], folds[md])
    sec["deployable_clean_rule"] = report(y[md], s_dep[md], folds[md], subs[md], rng, n_boot // 4, top5)
    et = c["eventType"].fillna("").astype(str)
    groups = {"focal impaired awareness": et.str.startswith("sz_foc_ia"),
              "focal aware": et.str.startswith("sz_foc_a"),
              "awake": c["vigilance"].eq("awake"), "asleep": c["vigilance"].eq("asleep")}
    for g, gm in groups.items():
        mm = m & ((y == 0) | gm.to_numpy())
        if y[mm].sum() >= 5:
            sec[g] = report(y[mm], s1[mm], folds[mm], subs[mm], rng, n_boot // 4, top5)
    fias = sec.get("focal impaired awareness")
    if fias:
        fias["passes_primary_bar"] = bool(fias["within_fold"] >= 0.70 and fias["ci95"] is not None and fias["ci95"][0] > 0.60)
    res["t1_secondary"] = sec
    res["t1_single_feature_auroc"] = {k: float(roc_auc_score(y[m][~np.isnan(X[m][:, i])], X[m][~np.isnan(X[m][:, i]), i]))
                                      for i, k in enumerate(FEATS) if (~np.isnan(X[m][:, i])).sum() > 10}

    # ---- T2: false alarms per 24 h at matched sensitivity (valid candidates, clean or not)
    meta = json.loads(Path(a.cands).with_name(Path(a.cands).name.replace("p1_cands", "p1").replace(".csv", ".json")).read_text())
    hours, n_sz = meta["hours"], meta["n_seizures"]
    D = np.column_stack([c["smax"], c["smean"], np.log(c["dur"].clip(lower=1))]).astype(np.float64)
    v = valid
    tp, key = c["tp"].to_numpy(), c["key"].fillna("").to_numpy()
    sD = np.full(len(c), np.nan)
    sDP = np.full(len(c), np.nan)
    sD[v] = fit_lr(D[v], y[v], folds[v])
    sDP[v] = fit_lr(np.hstack([D, X])[v], y[v], folds[v])
    raw = c["smax"].to_numpy(np.float64)
    cur = {"raw_score": rp1.fp_at_sens(tp[v], key[v], raw[v], n_sz, hours, GRID),
           "D_logistic": rp1.fp_at_sens(tp[v], key[v], sD[v], n_sz, hours, GRID),
           "D_plus_postictal": rp1.fp_at_sens(tp[v], key[v], sDP[v], n_sz, hours, GRID)}
    i30 = int(np.flatnonzero(GRID == 0.3)[0])
    ref = "raw_score" if not (cur["D_logistic"][i30] < cur["raw_score"][i30]) else "D_logistic"
    refs = raw if ref == "raw_score" else sD
    nsz_s = sz[sz["sub"].isin(subs_all)].groupby("sub").size().to_dict()
    rr = pd.read_csv(ROOT / "data" / "index" / "runs.csv")
    hrs_s = (rr[rr["sub"].isin(subs_all)].groupby("sub")["rec_dur"].sum() / 3600).to_dict()
    vi = np.flatnonzero(v)
    idx = {p: vi[subs[vi] == p] for p in subs_all}
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(subs_all, len(subs_all))
        ii = np.concatenate([idx[p] for p in pick])
        kk = np.concatenate([np.char.add(f"{j}_", key[idx[p]].astype(str)) for j, p in enumerate(pick)])
        h = sum(hrs_s[p] for p in pick)
        nz = sum(nsz_s.get(p, 0) for p in pick)
        fr = rp1.fp_at_sens(tp[ii], kk, refs[ii], nz, h, GRID)
        fd = rp1.fp_at_sens(tp[ii], kk, sDP[ii], nz, h, GRID)
        boot.append(1 - fd / fr)
    boot = np.array(boot)
    red = 1 - cur["D_plus_postictal"] / cur[ref]
    res["t2"] = dict(reference=ref, sensitivity=GRID.tolist(),
                     fp_per_24h={k: [None if x != x else float(x) for x in vals] for k, vals in cur.items()},
                     reduction=[None if x != x else float(x) for x in red],
                     reduction_ci95=[[float(np.nanpercentile(boot[:, i], 2.5)), float(np.nanpercentile(boot[:, i], 97.5))]
                                     if np.isfinite(boot[:, i]).sum() > n_boot / 2 else None for i in range(len(GRID))],
                     candidate_within_fold_auroc={"raw_score": wf_auc(y[v], raw[v], folds[v]), "D_logistic": wf_auc(y[v], sD[v], folds[v]),
                                                  "D_plus_postictal": wf_auc(y[v], sDP[v], folds[v])})
    ci = res["t2"]["reduction_ci95"][i30]
    res["t2"]["pass"] = bool(red[i30] == red[i30] and red[i30] >= 0.30 and ci is not None and ci[0] > 0)
    log("T2 reduction at 30%", res["t2"]["reduction"][i30], ci, "pass" if res["t2"]["pass"] else "fail")

    # ---- T3: heart rate and motion around seizures the detector reached or missed
    reached = set(c.loc[c["tp"], "key"].dropna())
    t3res, t3tab = t3(a.feat, subs_all, sz.rename(columns={}), reached, rng, n_boot // 4)
    mh = t3res.get("missed_d_hr")
    t3res["pass"] = bool(mh and mh["auroc"] >= 0.70 and mh["ci95"][0] > 0.60 and mh["n_seizures"] >= 50)
    res["t3"] = t3res
    log("T3 missed-seizure heart-rate AUROC", mh and round(mh["auroc"], 3), "pass" if t3res["pass"] else "fail")

    tag = "_smoke" if a.smoke else ""
    c.drop(columns=[x for x in c.columns if x.startswith("score_")], errors="ignore").assign(
        s2_t1=s1, s2_t2_D=sD, s2_t2_DP=sDP).to_csv(out / f"s2_p1_cands{tag}.csv", index=False)
    t3tab.to_csv(out / f"s2_p1_t3{tag}.csv", index=False)
    (out / f"s2_p1{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
