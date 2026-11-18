"""P2 physiology test: does wearable physiology add forecast skill beyond patient rate + recent seizures?

One-minute bins, 25-patient pilot subset, 5 patient folds (src/folds.py). For the bin starting at
minute m the models see only data from minutes <= m - GAP - 1 of the same run.

  M0   running patient rate (a + N_before) / (b + T_before), a = 0.6, b = 5 h (events-only pilot fit)
  M2   M0 covariate + bounded kernel of time since the most recent seizure + recorded hours  (reference)
  M3   M2 + physiology (trailing 5/30/120-minute medians of minute features)
  M4   physiology only
Each of M2-M4 is fitted twice: penalised logistic regression ("lin") and LightGBM ("gbm").

Controls decide whether an M3 gain is real pre-seizure information:
  shift   physiology circularly shifted within each run (keeps patient and run identity, breaks timing)
  lead    gain counted only on bins with no seizure in the previous 4 h
  early   physiology window moved 1, 2, 4 h earlier (a real pre-seizure signal should fade)
  gap5    5-minute gap instead of 1

usage: python scripts/run_p2phys.py [--smoke]
"""
import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from folds import FOLD, SEED  # noqa: E402

warnings.filterwarnings("ignore")
FEAT, OUT = Path("data/feat"), Path("results")
SMOKE = "--smoke" in sys.argv
N_BOOT = 200 if SMOKE else 2000
N_SHIFT = 3 if SMOKE else 20
A0, B0 = 0.6, 5.0
TK_MIN = np.array([10.0, 60.0, 240.0, 720.0, 2880.0])
BASE = ["rp_d", "rp_th", "rp_a", "rp_b", "rp_g", "tot_lp", "sp_ent", "ll", "ap_exp", "pk_f",
        "hr_mean", "hr_sd", "rmssd", "emg", "acc_e", "acc_c", "gyr_e", "gyr_c", "act_frac"]
WINS = (5, 30, 120)
LN2 = np.log(2.0)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(sub):
    df = pd.read_parquet(FEAT / f"B_{sub}.parquet").sort_values(["run", "m"], kind="stable").reset_index(drop=True)
    if sub == "sub-036":
        df[["acc_e", "acc_c", "act_frac"]] = np.nan
    df.loc[df["emg"] <= -1.99, "emg"] = np.nan
    bad = (df["sz_frac"] > 0) | (df["impd_frac"] > 0)      # seizure and impedance-check minutes never feed a window
    df.loc[bad, BASE] = np.nan
    df["sub"] = sub
    # event-history covariates on the zero-gap clock (runs back to back, in run-number order)
    y = (df["n_on"] > 0).to_numpy()
    n = len(df)
    clock = np.arange(n, dtype=float)                       # minutes
    n_before = np.concatenate([[0], np.cumsum(df["n_on"].to_numpy())[:-1]])
    last = np.where(y, clock, np.nan)
    last = pd.Series(last).ffill().shift(1).to_numpy()      # most recent onset strictly before this bin
    tsl = clock - last                                      # minutes since last onset (NaN if none)
    df["y"] = y.astype(int)
    df["lograte"] = np.log((A0 + n_before) / (B0 + clock / 60.0))
    df["loghours"] = np.log1p(clock / 60.0)
    df["nolast"] = np.isnan(tsl).astype(float)
    for k, tk in enumerate(TK_MIN):
        df[f"k{k}"] = np.where(np.isnan(tsl), 0.0, np.exp(-np.nan_to_num(tsl) / tk))
    df["tsl"] = tsl
    df["at_risk"] = ~((df["sz_frac"] > 0) & (df["n_on"] == 0))   # minutes wholly inside an ongoing seizure are not at risk
    df["m0"] = 1 - np.exp(-np.exp(df["lograte"]) / 60.0)
    return df


def phys(df, gap=1, early=0, shift_rng=None):
    """Trailing medians per run. Returned row m only uses minutes <= m - gap - early - 1... m - gap - early."""
    src = df[BASE]
    if shift_rng is not None:                                # circular shift inside each run
        parts = []
        for _, g in df.groupby(["sub", "run"], sort=False):
            n = len(g)
            k = int(shift_rng.integers(max(n // 4, 1), max(3 * n // 4, 2))) if n > 3 else 0
            parts.append(pd.DataFrame(np.roll(g[BASE].to_numpy(), k, axis=0), index=g.index, columns=BASE))
        src = pd.concat(parts).sort_index()
    grp = [df["sub"], df["run"]]
    out = {}
    med = {}
    for w in WINS:
        r = src.groupby(grp, sort=False).rolling(w, min_periods=max(2, w // 3)).median()
        r = r.reset_index(level=[0, 1], drop=True).sort_index()
        med[w] = r.groupby(grp, sort=False).shift(gap + early)
    for c in BASE:
        out[f"{c}_5"] = med[5][c]
        out[f"{c}_30"] = med[30][c]
        out[f"{c}_tr"] = med[5][c] - med[120][c]
    return pd.DataFrame(out).to_numpy(np.float32)


EVCOLS = ["lograte", "loghours", "nolast"] + [f"k{k}" for k in range(len(TK_MIN))]


def fit_lin(Xtr, ytr, Xte):
    mu = np.nanmean(Xtr, axis=0)
    sd = np.nanstd(Xtr, axis=0)
    sd[~(sd > 0)] = 1.0
    mu[np.isnan(mu)] = 0.0

    def prep(X):
        Z = (X - mu) / sd
        miss = np.isnan(Z)
        Z[miss] = 0.0
        return np.hstack([Z, miss[:, ::3].astype(np.float32)]) if X.shape[1] > len(EVCOLS) else Z
    m = LogisticRegression(C=0.05, max_iter=2000).fit(prep(Xtr.copy()), ytr)
    return m.predict_proba(prep(Xte.copy()))[:, 1]


def fit_gbm(Xtr, ytr, Xte):
    m = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=100,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5.0,
                           n_jobs=4, verbose=-1, random_state=SEED).fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def cv(E, Ph, y, fold, which=("M2", "M3", "M4")):
    """Held-out P(onset) per bin for each model and model class."""
    sets = {"M2": E, "M3": np.hstack([E, Ph]), "M4": Ph}
    out = {f"{m}_{c}": np.full(len(y), np.nan) for m in which for c in ("lin", "gbm")}
    for k in np.unique(fold):
        te, tr = fold == k, fold != k
        for m in which:
            X = sets[m]
            out[f"{m}_lin"][te] = fit_lin(X[tr], y[tr], X[te])
            out[f"{m}_gbm"][te] = fit_gbm(X[tr], y[tr], X[te])
    return out


def ll(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return y * np.log(p) + (1 - y) * np.log(1 - p)


def gain(pa, pb, y, pid, npat, bidx, mask=None, drop=None):
    """Held-out log-likelihood gain of a over b, bits per seizure, patient-bootstrap 95% interval."""
    m = np.ones(len(y), bool) if mask is None else mask
    d = np.bincount(pid[m], (ll(pa, y) - ll(pb, y))[m], npat)
    ne = np.bincount(pid[m], y[m], npat).astype(float)
    if drop is not None:
        d[drop] = 0.0
        ne[drop] = 0.0
    tot = ne.sum()
    if tot == 0:
        return None
    bs = d[bidx].sum(1) / np.maximum(ne[bidx].sum(1), 1) / LN2
    return dict(gain=float(d.sum() / tot / LN2), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                n_seizure_bins=int(tot), patients_better=int((d > 0).sum()), patients_with_events=int((ne > 0).sum()))


def capture(p, y, pid, frac=0.10):
    """Share of seizures inside the top 10% riskiest minutes: pooled, and within each patient."""
    o = np.argsort(-p, kind="stable")
    pooled = y[o][: int(len(y) * frac)].sum() / y.sum()
    hit = 0
    for s in np.unique(pid):
        m = pid == s
        oo = np.argsort(-p[m], kind="stable")
        hit += y[m][oo][: max(int(m.sum() * frac), 1)].sum()
    return float(pooled), float(hit / y.sum())


def main():
    rng = np.random.default_rng(SEED)
    subs = sorted(p.name[2:-8] for p in FEAT.glob("B_sub-*.parquet"))
    subs = [s for s in subs if s in FOLD]
    if SMOKE:
        subs = subs[:4]
    df = pd.concat([load(s) for s in subs], ignore_index=True)
    fold_map = {s: (i % 2 if SMOKE else FOLD[s]) for i, s in enumerate(subs)}
    keep = df["at_risk"].to_numpy()
    y = df["y"].to_numpy()[keep]
    pid = pd.Categorical(df["sub"], categories=subs).codes[keep]
    fold = df["sub"].map(fold_map).to_numpy()[keep]
    E = df[EVCOLS].to_numpy(np.float32)[keep]
    tsl = df["tsl"].to_numpy()[keep]
    m0 = df["m0"].to_numpy()[keep]
    npat = len(subs)
    bidx = rng.integers(0, npat, size=(N_BOOT, npat))
    nev = np.bincount(pid, y, npat)
    top5 = np.argsort(-nev)[:5]
    log(f"{npat} patients, {len(y)} at-risk minutes ({len(y) / 60:.0f} h), {int(y.sum())} seizure minutes; "
        f"top-5 patients hold {nev[top5].sum() / nev.sum():.0%}")

    res = dict(n_patients=npat, hours=len(y) / 60, n_seizure_bins=int(y.sum()),
               seizures_per_patient={subs[i]: int(nev[i]) for i in np.argsort(-nev)},
               top5=[subs[i] for i in top5], folds=fold_map)

    Ph = phys(df)[keep]
    res["physiology_missing_fraction"] = float(np.isnan(Ph).mean())
    P = cv(E, Ph, y, fold)
    lead = np.isnan(tsl) | (tsl > 240)
    res["lead_bins"] = dict(n_bins=int(lead.sum()), n_seizures=int(y[lead].sum()))
    main_res = {}
    for c in ("lin", "gbm"):
        r = {
            "M2_vs_M0": gain(P[f"M2_{c}"], m0, y, pid, npat, bidx),
            "M3_vs_M2": gain(P[f"M3_{c}"], P[f"M2_{c}"], y, pid, npat, bidx),
            "M3_vs_M2_top5_removed": gain(P[f"M3_{c}"], P[f"M2_{c}"], y, pid, npat, bidx, drop=top5),
            "M3_vs_M2_lead_only": gain(P[f"M3_{c}"], P[f"M2_{c}"], y, pid, npat, bidx, mask=lead),
            "M4_vs_M0": gain(P[f"M4_{c}"], m0, y, pid, npat, bidx),
            "M4_vs_M2": gain(P[f"M4_{c}"], P[f"M2_{c}"], y, pid, npat, bidx),
            "capture_top10pct": {m: dict(zip(("pooled", "within_patient"), capture(P[f"{m}_{c}"], y, pid))) for m in ("M2", "M3", "M4")},
        }
        main_res[c] = r
        log(c, "M2 vs M0", r["M2_vs_M0"]["gain"], r["M2_vs_M0"]["ci95"], "| M3 vs M2", r["M3_vs_M2"]["gain"], r["M3_vs_M2"]["ci95"],
            "| lead only", r["M3_vs_M2_lead_only"]["gain"], r["M3_vs_M2_lead_only"]["ci95"])
    main_res["M0_capture_top10pct"] = dict(zip(("pooled", "within_patient"), capture(m0, y, pid)))
    res["main"] = main_res

    # control: circular shift within run (timing destroyed, identity kept)
    sh = {"lin": [], "gbm": [], "lin_lead": [], "gbm_lead": []}
    for i in range(N_SHIFT):
        Ps = cv(E, phys(df, shift_rng=np.random.default_rng(SEED + 1 + i))[keep], y, fold, which=("M3",))
        for c in ("lin", "gbm"):
            sh[c].append(gain(Ps[f"M3_{c}"], P[f"M2_{c}"], y, pid, npat, bidx)["gain"])
            sh[f"{c}_lead"].append(gain(Ps[f"M3_{c}"], P[f"M2_{c}"], y, pid, npat, bidx, mask=lead)["gain"])
        log("shift", i, {k: round(v[-1], 4) for k, v in sh.items()})
    res["shift_null"] = {}
    for c in ("lin", "gbm"):
        real = main_res[c]["M3_vs_M2"]["gain"]
        real_l = main_res[c]["M3_vs_M2_lead_only"]["gain"]
        res["shift_null"][c] = dict(real=real, shifted_mean=float(np.mean(sh[c])), shifted_min=float(np.min(sh[c])),
                                    shifted_max=float(np.max(sh[c])), n_shifted_at_least_real=int(np.sum(np.array(sh[c]) >= real)),
                                    n_shifts=N_SHIFT, timing_specific_gain=float(real - np.mean(sh[c])),
                                    lead_real=real_l, lead_shifted_mean=float(np.mean(sh[f"{c}_lead"])),
                                    lead_shifted_max=float(np.max(sh[f"{c}_lead"])),
                                    lead_n_shifted_at_least_real=int(np.sum(np.array(sh[f"{c}_lead"]) >= real_l)))

    # control: 5-minute gap
    P5 = cv(E, phys(df, gap=5)[keep], y, fold, which=("M3",))
    res["gap5"] = {c: gain(P5[f"M3_{c}"], P[f"M2_{c}"], y, pid, npat, bidx) for c in ("lin", "gbm")}
    log("gap5", {c: res["gap5"][c]["gain"] for c in res["gap5"]})

    # control: window moved earlier, scored on bins where even the 4-h-earlier window exists
    Pe = {e: phys(df, early=e)[keep] for e in (0, 60, 120, 240)}
    common = ~np.isnan(Pe[240]).all(axis=1)
    res["early"] = dict(n_bins=int(common.sum()), n_seizures=int(y[common].sum()), by_shift_minutes={})
    for e, X in Pe.items():
        Pq = cv(E, X, y, fold, which=("M3",)) if e else {k: v for k, v in P.items() if k.startswith("M3")}
        res["early"]["by_shift_minutes"][str(e)] = {c: gain(Pq[f"M3_{c}"], P[f"M2_{c}"], y, pid, npat, bidx, mask=common) for c in ("lin", "gbm")}
        log("early", e, {c: (res["early"]["by_shift_minutes"][str(e)][c] or {}).get("gain") for c in ("lin", "gbm")})

    (OUT / ("p2phys_smoke.json" if SMOKE else "p2phys.json")).write_text(json.dumps(res, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
