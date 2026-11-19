"""Stage 2, P2 test T4 (STAGE2_SPEC.md): two new physiology feature sets against the pilot's M2.

(a) norm  : each of the pilot's 19 minute features z-scored against the patient's own earlier minutes
            (expanding mean / SD, causal, runs in run-number order), then the pilot's trailing windows.
(b) short : last 5-minute slope of heart rate; last minute minus the 60-minute trailing median for
            heart rate, line length, relative delta power, activity fraction and EMG.

Everything else (M2, models, gap, gains, circular-shift control) is scripts/run_p2phys.py, imported.

usage: python scripts/s2_p2.py [--feat data/feat] [--out results] [--smoke]
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from folds import FOLD, SEED  # noqa: E402

_spec = importlib.util.spec_from_file_location("run_p2phys", ROOT / "scripts" / "run_p2phys.py")
rp2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp2)

SHORT_DIFF = ["hr_mean", "ll", "rp_d", "act_frac", "emg"]
SLOPE_K = np.array([-2.0, -1.0, 0.0, 1.0, 2.0]) / 10.0      # least-squares slope over 5 equally spaced minutes


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def shifted_base(df, rng):
    """BASE columns circularly shifted inside each run (same rule as run_p2phys.phys)."""
    parts = []
    for _, g in df.groupby(["sub", "run"], sort=False):
        n = len(g)
        k = int(rng.integers(max(n // 4, 1), max(3 * n // 4, 2))) if n > 3 else 0
        parts.append(pd.DataFrame(np.roll(g[rp2.BASE].to_numpy(), k, axis=0), index=g.index, columns=rp2.BASE))
    return pd.concat(parts).sort_index()


def normed(df, src):
    """z-score of each BASE column against the same patient's earlier minutes (causal)."""
    g = src.groupby(df["sub"], sort=False)
    mu = g.transform(lambda s: s.expanding(min_periods=30).mean().shift(1))
    sd = g.transform(lambda s: s.expanding(min_periods=30).std().shift(1))
    return (src - mu) / sd.where(sd > 0)


def feats_norm(df, shift_rng=None, gap=1):
    src = df[rp2.BASE] if shift_rng is None else shifted_base(df, shift_rng)
    z = normed(df, src)
    d2 = df.copy()
    d2[rp2.BASE] = z.to_numpy()
    return rp2.phys(d2, gap=gap)


def feats_short(df, shift_rng=None, gap=1):
    src = df[rp2.BASE] if shift_rng is None else shifted_base(df, shift_rng)
    grp = [df["sub"], df["run"]]
    out = {}
    hr = src["hr_mean"]
    out["hr_slope5"] = hr.groupby(grp, sort=False).transform(
        lambda s: s.rolling(5, min_periods=5).apply(lambda w: float(np.dot(w, SLOPE_K)), raw=True))
    for c in SHORT_DIFF:
        med = src[c].groupby(grp, sort=False).transform(lambda s: s.rolling(60, min_periods=20).median())
        out[f"{c}_d60"] = src[c] - med
    f = pd.DataFrame(out)
    f = f.groupby(grp, sort=False).shift(gap)          # row m sees minutes <= m - gap only
    return f.to_numpy(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", default=str(ROOT / "data" / "feat"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    rp2.FEAT = Path(a.feat)
    n_shift = 3 if a.smoke else 20
    n_boot = 200 if a.smoke else 2000
    rng = np.random.default_rng(SEED)

    subs = sorted(p.name[2:-8] for p in Path(a.feat).glob("B_sub-*.parquet"))
    subs = [s for s in subs if s in FOLD]
    df = pd.concat([rp2.load(s) for s in subs], ignore_index=True)
    keep = df["at_risk"].to_numpy()
    y = df["y"].to_numpy()[keep]
    pid = pd.Categorical(df["sub"], categories=subs).codes[keep]
    fold = df["sub"].map(FOLD).to_numpy()[keep]
    E = df[rp2.EVCOLS].to_numpy(np.float32)[keep]
    tsl = df["tsl"].to_numpy()[keep]
    npat = len(subs)
    bidx = rng.integers(0, npat, size=(n_boot, npat))
    lead = np.isnan(tsl) | (tsl > 240)
    log(f"{npat} patients, {len(y)} at-risk minutes, {int(y.sum())} seizure minutes, {int(y[lead].sum())} lead")

    P = rp2.cv(E, rp2.phys(df)[keep], y, fold, which=("M2",))
    res = dict(n_patients=npat, n_seizure_bins=int(y.sum()), n_lead=int(y[lead].sum()), sets={})
    for name, fn in (("norm", feats_norm), ("short", feats_short)):
        Fx = fn(df)[keep]
        Pr = rp2.cv(E, Fx, y, fold, which=("M3",))
        r = {"missing_fraction": float(np.isnan(Fx).mean())}
        for c in ("lin", "gbm"):
            r[c] = dict(all=rp2.gain(Pr[f"M3_{c}"], P[f"M2_{c}"], y, pid, npat, bidx),
                        lead=rp2.gain(Pr[f"M3_{c}"], P[f"M2_{c}"], y, pid, npat, bidx, mask=lead), shifts_all=[], shifts_lead=[])
        for i in range(n_shift):
            Fs = fn(df, shift_rng=np.random.default_rng(SEED + 1 + i))[keep]
            Ps = rp2.cv(E, Fs, y, fold, which=("M3",))
            for c in ("lin", "gbm"):
                r[c]["shifts_all"].append(rp2.gain(Ps[f"M3_{c}"], P[f"M2_{c}"], y, pid, npat, bidx)["gain"])
                r[c]["shifts_lead"].append(rp2.gain(Ps[f"M3_{c}"], P[f"M2_{c}"], y, pid, npat, bidx, mask=lead)["gain"])
            log(name, "shift", i)
        ok = True
        for c in ("lin", "gbm"):
            for part in ("all", "lead"):
                real = r[c][part]["gain"]
                sh = np.array(r[c][f"shifts_{part}"])
                r[c][f"{part}_timing_gain"] = float(real - sh.mean())
                r[c][f"{part}_n_shifts_at_least_real"] = int((sh >= real).sum())
                ok &= bool((sh >= real).sum() <= max(1, n_shift // 20) and real - sh.mean() > 0)
        r["pass"] = bool(ok)
        res["sets"][name] = r
        log(name, {c: (round(r[c]["all"]["gain"], 3), round(r[c]["all_timing_gain"], 3), r[c]["all_n_shifts_at_least_real"]) for c in ("lin", "gbm")},
            "pass" if ok else "fail")
    res["pass_any"] = any(v["pass"] for v in res["sets"].values())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / ("s2_p2_smoke.json" if a.smoke else "s2_p2.json")).write_text(json.dumps(res, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
