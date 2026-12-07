"""Stage 11 feature families (STAGE11_SPEC.md section 3): every feature causal (it uses only seconds up to t), label-free,
computed per run (nothing crosses a run boundary), from the stage-4 tables A (per second) and B (per minute).

F0 is computed by stage4_engine.context itself, so it equals B0's 66 inputs exactly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import stage4_engine as E

ENGINE_F11 = "stage11-feats 2026-12-07"
BASE = list(E.COLS)                                    # 22 base signals (EEG x 16 incl. slowing, hr, emg, motion x 4)
EEG7 = ["d", "th", "a", "b", "g", "ll", "rms"]
B_EEG = ["rp_d", "rp_th", "rp_a", "rp_b", "rp_g", "tot_lp", "pk_f", "pk_pw", "sp_ent", "ll", "ap_exp"]
B_USE = (B_EEG + [f"{k}_{c}" for c in (0, 1) for k in B_EEG]
         + ["hr_mean", "hr_sd", "rmssd", "hr_slope", "ecg_ok", "emg", "acc_e", "acc_c", "gyr_e", "gyr_c", "act_frac",
            "has_ecg", "has_emg", "has_mov", "bad_frac"])
B_NEVER = ("sz_frac", "n_on", "impd_frac", "n_s")      # label / bookkeeping columns: never features
assert not set(B_NEVER) & set(B_USE)


def _names():
    n, fam = [], []

    def add(f, names):
        n.extend(names)
        fam.extend([f] * len(names))
    add("F0", [f"{c}" for c in BASE] + [f"{c}@m10" for c in BASE] + [f"{c}@dev300" for c in BASE])
    add("F1", [f"{c}@m30" for c in BASE] + [f"{c}@m60" for c in BASE])
    add("F2", [f"{c}@sd10" for c in BASE] + [f"{c}@sd60" for c in BASE])
    add("F3", [f"{c}@m10-m60" for c in BASE] + [f"{c}@d10" for c in BASE])
    add("F4", [f"{c}@max10" for c in BASE])
    add("F5", [f"{c}@dev1800" for c in BASE] + [f"{c}@z300" for c in BASE])
    add("F6", [f"{c}@runnorm" for c in BASE])
    add("F7", [f"e{c}_th-a@m10" for c in (0, 1)] + [f"e{c}_d-b@m10" for c in (0, 1)] + [f"asym_{k}@m10" for k in EEG7])
    add("F8", [f"B:{c}@prevmin" for c in B_USE])
    return n, fam


NAMES, FAMILY = _names()
NFEAT = len(NAMES)
FAMILIES = sorted(set(FAMILY))


def family_cols(*fams):
    return [i for i, f in enumerate(FAMILY) if f in fams]


# ============================================================================ causal rolling primitives (per run)
def _segments(run):
    b = np.flatnonzero(np.diff(run)) + 1
    return list(zip(np.concatenate([[0], b]), np.concatenate([b, [len(run)]])))


def _roll(Z, segs, w, minp, what="mean"):
    """Rolling mean / sd (ddof 1) over the w seconds ending at t (NaN ignored; NaN if fewer than minp values)."""
    out = np.full(Z.shape, np.nan, np.float32)
    for lo, hi in segs:
        z = Z[lo:hi].astype(np.float64)
        ok = np.isfinite(z)
        zz = np.where(ok, z, 0.0)
        c = np.vstack([np.zeros((1, z.shape[1])), np.cumsum(ok, 0)])
        s = np.vstack([np.zeros((1, z.shape[1])), np.cumsum(zz, 0)])
        n = hi - lo
        i1 = np.arange(1, n + 1)
        i0 = np.maximum(i1 - w, 0)
        cnt = c[i1] - c[i0]
        sm = s[i1] - s[i0]
        with np.errstate(invalid="ignore", divide="ignore"):
            if what == "mean":
                r = sm / cnt
            else:
                q = np.vstack([np.zeros((1, z.shape[1])), np.cumsum(zz * zz, 0)])
                sq = q[i1] - q[i0]
                r = np.sqrt(np.maximum(sq - sm * sm / cnt, 0.0) / (cnt - 1))
        r[cnt < max(minp, 2 if what == "sd" else 1)] = np.nan
        out[lo:hi] = r
    return out


def _expanding_mean(Z, segs):
    out = np.full(Z.shape, np.nan, np.float32)
    for lo, hi in segs:
        z = Z[lo:hi].astype(np.float64)
        ok = np.isfinite(z)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[lo:hi] = np.cumsum(np.where(ok, z, 0.0), 0) / np.cumsum(ok, 0)
    return out


def _shift(Z, segs, lag):
    out = np.full(Z.shape, np.nan, np.float32)
    for lo, hi in segs:
        if hi - lo > lag:
            out[lo + lag:hi] = Z[lo:hi - lag]
    return out


def _rmax(Z, segs, w):
    out = np.full(Z.shape, np.nan, np.float32)
    for lo, hi in segs:
        z = np.vstack([np.full((w - 1, Z.shape[1]), np.nan, np.float32), Z[lo:hi]])
        v = np.lib.stride_tricks.sliding_window_view(z, w, axis=0)          # (n, cols, w)
        out[lo:hi] = np.fmax.reduce(v, axis=-1)
    return out


# ============================================================================ per patient
def features(sub, df=None):
    """(n_seconds, NFEAT) float32 in the row order of stage4_engine.load(sub)."""
    df = E.load(sub) if df is None else df
    run = df["run"].to_numpy()
    segs = _segments(run)
    Z = df[BASE].to_numpy(np.float32)
    F0 = E.context(df)
    m10 = F0[:, len(BASE):2 * len(BASE)]
    m30, m60 = _roll(Z, segs, 30, 10), _roll(Z, segs, 60, 20)
    sd10, sd60 = _roll(Z, segs, 10, 3, "sd"), _roll(Z, segs, 60, 20, "sd")
    m300 = _shift(_roll(Z, segs, 300, 60), segs, 10)
    sd300 = _shift(_roll(Z, segs, 300, 60, "sd"), segs, 10)
    m1800 = _shift(_roll(Z, segs, 1800, 300), segs, 10)
    with np.errstate(invalid="ignore", divide="ignore"):
        z300 = (m10 - m300) / np.where(sd300 > 1e-6, sd300, np.nan)
    run_mean = _shift(_expanding_mean(Z, segs), segs, 10)
    ix = {c: i for i, c in enumerate(BASE)}
    eeg7 = []
    for c in (0, 1):
        eeg7.append(m10[:, ix[f"e{c}_th"]] - m10[:, ix[f"e{c}_a"]])
    for c in (0, 1):
        eeg7.append(m10[:, ix[f"e{c}_d"]] - m10[:, ix[f"e{c}_b"]])
    for k in EEG7:
        eeg7.append(np.abs(m10[:, ix[f"e0_{k}"]] - m10[:, ix[f"e1_{k}"]]))
    X = np.hstack([F0, m30, m60, sd10, sd60, m10 - m60, m10 - _shift(m10, segs, 10), _rmax(Z, segs, 10),
                   m10 - m1800, z300, m10 - run_mean, np.column_stack(eeg7), prev_minute(sub, df)]).astype(np.float32)
    if X.shape[1] != NFEAT:
        raise RuntimeError(f"{sub}: {X.shape[1]} features, expected {NFEAT}")
    return X


def prev_minute(sub, df):
    """Table-B features of the previous complete minute of the same run (NaN in a run's first minute)."""
    out = np.full((len(df), len(B_USE)), np.nan, np.float32)
    path = E.FEAT / f"B_{sub}.parquet"
    if not path.exists():
        return out
    B = pd.read_parquet(path, columns=["run", "m"] + B_USE)
    run = df["run"].to_numpy()
    m = df["t"].to_numpy().astype(np.int64) // 60 - 1
    for r, g in B.groupby("run", sort=False):
        rows = np.flatnonzero(run == r)
        if not len(rows):
            continue
        tab = np.full((int(g["m"].max()) + 1, len(B_USE)), np.nan, np.float32)
        tab[g["m"].to_numpy(np.int64)] = g[B_USE].to_numpy(np.float32)
        mm = m[rows]
        ok = (mm >= 0) & (mm < len(tab))
        out[rows[ok]] = tab[mm[ok]]
    return out
