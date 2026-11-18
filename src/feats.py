"""Shared feature pipeline for the SeizeIT2 pilot (Table A: 1 row/second, Table B: 1 row/minute).

Schemas follow PILOT_SPEC.md. Everything here is per run: no window, filter state or history
crosses a run boundary.

Conventions (read before using the tables)
-------------------------------------------
* Table A row t summarises the 2-s window [t, t+2) s of the run. The last row of a run
  (t = n_sec-1) only has 1 s of signal: it is computed on [t, t+1) with length-normalised
  definitions, so it is comparable but noisier.
* Table B row m covers exactly [60m, 60m+60) s. It is built from the Table A windows that lie
  entirely inside the minute (t = 60m .. 60m+58), so a minute never borrows from the next one.
  The last minute of a run may be partial; `n_s` is the number of seconds it holds.
* All filters are causal (no zero-phase filtering). EEG / EMG / motion features of row t use
  samples before (t+2) s only. ECG is the one stated exception: a beat is accepted using up to
  0.4 s of signal after it, so `hr` of row t can depend on ECG up to (t+2.4) s, and the ECG
  columns of Table B row m on ECG up to 0.4 s past the end of the minute.
* A missing / unreadable signal gives NaN features and a 0 flag, never zeros.
* log10 values are floored (see *_FLOOR constants) so a dead signal gives a finite floor value.
* The label `sz` of row t says second [t, t+1) overlaps a seizure. The FEATURE window of row
  onset-1 already contains the first ictal second; use rows t <= onset-2 for "strictly before".

Definitions that the spec leaves open
-------------------------------------
* Band powers (uV^2): 2-s Hann window, mean removed, on the >= 1 Hz causal high-pass signal;
  PSD bins [lo, hi) summed. Line length = sum |x[i+1]-x[i]| over the window and RMS, both on
  the causal 1-45 Hz signal (4th-order Butterworth high-pass then low-pass).
* bad_eeg: either channel has, inside the window, >= 32 identical consecutive samples (flat
  line) or >= 4 identical consecutive samples at |raw| >= 1000 uV (saturation plateau). It is
  NOT a general artefact flag: large movement / muscle artefacts are not flagged.
* hr: 60 / mean of the valid RR intervals that END in [t, t+2). hr_ok = 1 only if at least one
  valid and no invalid interval ends in the window. See rr_valid() for "valid".
* emg: 20-100 Hz from the 2-s spectrum with the 48.5-51.5 Hz mains bins left out.
* Table B EEG: mean spectrum of the minute's good (not bad_eeg, per channel) windows, at least
  MIN_WIN of them, else NaN. Unsuffixed columns are the mean of the two channels' values;
  `_0` / `_1` are per channel. `pk_f` is the frequency (2-30 Hz) where the spectrum stands
  highest above the fitted 1/f line (a raw-spectrum maximum would always sit at 2 Hz); for the
  unsuffixed column the two channels' residual spectra are averaged first. `pk_pw` (extra
  column) is that height in log10 units: when it is small there is no real peak and pk_f is
  noise. `sp_ent` is Shannon entropy of the 1-45 Hz spectrum divided by log(number of bins).
  `ap_exp` = minus the least-squares slope of log10 power on log10 frequency over 2-40 Hz
  (0.5-Hz bins, unweighted, so high frequencies dominate the fit).
* Table B ECG, from valid RR intervals ending in the minute: hr_mean = 60 / mean RR;
  hr_sd = SD of beat-level 60/RR; hr_slope = least-squares slope of 60/RR on time (beats/min
  per minute, needs >= 20 beats); rmssd (ms) from pairs of consecutive valid intervals (>= 10
  pairs); ecg_ok = fraction of the minute covered by valid RR intervals (0 when no ECG).
* Table B emg / acc_* / gyr_* = mean of the per-second log10 values; act_frac = fraction of
  seconds whose accelerometer-magnitude std (larger of the two devices) exceeds ACT_THR;
  bad_frac = fraction of windows with bad_eeg; sz_frac / impd_frac = fraction of the minute's
  seconds labelled; n_on = seizure onsets in the minute; `n_s` (extra column) = seconds held.
* sz_id: seizures are numbered 0,1,2,... per patient in `data/index/events_all.csv` order, i.e.
  events files sorted by FILE NAME (lexicographic: run-100 sorts before run-11), then row order
  inside the file, counting only `sz_*` rows. Where two seizures overlap, a second gets the
  lower sz_id.
* EEG channel index c is the order in the EDF (0 = BTEleft/BTEright, 1 = CROSStop or the
  second lateral channel). Labels are written to the build log.
"""
from __future__ import annotations

import csv
import glob
import os
import re
import time
import warnings

import numpy as np
import pandas as pd
from scipy import fft as sfft
from scipy import signal

FS = 256                      # EEG / ECG / EMG sampling rate (Hz)
MOV_FS = 25
WIN_S = 2                     # Table A window length (s)
BANDS = (("d", 1.0, 4.0), ("th", 4.0, 8.0), ("a", 8.0, 13.0), ("b", 13.0, 30.0), ("g", 30.0, 45.0))
EEG_LO, EEG_HI = 1.0, 45.0
EMG_LO, EMG_HI = 20.0, 100.0
EMG_NOTCH = (48.5, 51.5)      # mains bins dropped from the EMG band (inclusive)
AP_LO, AP_HI = 2.0, 40.0      # aperiodic fit range (Hz)
PK_LO, PK_HI = 2.0, 30.0      # peak-frequency search range (Hz)

FLAT_N = 32                   # >= 32 identical consecutive samples (125 ms) = flat line
SAT_N = 4                     # >= 4 identical consecutive samples ...
SAT_UV = 1000.0               # ... at |raw| >= 1000 uV = saturation plateau
P_FLOOR = 1e-4                # uV^2, floor for band / total power before log10
AMP_FLOOR = 1e-2              # uV, floor for RMS / line length before log10
ACC_FLOOR = 1e-4              # g, floor for accelerometer-magnitude std
GYR_FLOOR = 1e-4              # device units, floor for mean |gyro|
ACT_THR = 0.01                # g; a second is "active" if acc-magnitude std (either device) exceeds it
MIN_WIN = 10                  # min good 2-s windows for a minute's EEG spectrum
MIN_BEATS = 10                # min valid RR intervals for hr_mean / hr_sd (and pairs for rmssd)
MIN_BEATS_SLOPE = 20

HR_MIN, HR_MAX = 30.0, 220.0  # plausible heart-rate range (beats/min)
RR_TOL = 0.30                 # max relative deviation of an RR from the trailing median of 9
ECG_THR_FRAC = 0.30           # peak threshold = this x trailing median of per-second envelope maxima
ECG_REF_S = 10                # seconds of history for that median
ECG_REF_MIN = 3               # no beats are accepted in the first 3 s of a run
ECG_ENV_FLOOR = 1.0           # (uV/sample)^2
ECG_REFRACT_S = 0.25
ECG_NOISE_MAX = 0.10          # max (25th percentile / maximum) of the envelope within a second

SOS_HP = signal.butter(4, EEG_LO, "highpass", fs=FS, output="sos")
SOS_LP = signal.butter(4, EEG_HI, "lowpass", fs=FS, output="sos")
SOS_ECG = signal.butter(2, [5.0, 20.0], "bandpass", fs=FS, output="sos")

A_EEG = [f"e{c}_{k}" for c in (0, 1) for k in ("d", "th", "a", "b", "g", "ll", "rms")]
A_COLS = (["sub", "run", "t"] + A_EEG + ["hr", "hr_ok", "emg", "acc_e", "acc_c", "gyr_e", "gyr_c",
          "has_ecg", "has_emg", "has_mov", "bad_eeg", "sz", "impd", "sz_id"])
B_EEG = ["rp_d", "rp_th", "rp_a", "rp_b", "rp_g", "tot_lp", "pk_f", "pk_pw", "sp_ent", "ll", "ap_exp"]
B_COLS = (["sub", "run", "m"] + B_EEG + [f"{k}_{c}" for c in (0, 1) for k in B_EEG]
          + ["hr_mean", "hr_sd", "rmssd", "hr_slope", "ecg_ok",
             "emg", "acc_e", "acc_c", "gyr_e", "gyr_c", "act_frac",
             "n_on", "sz_frac", "impd_frac", "has_ecg", "has_emg", "has_mov", "bad_frac", "n_s"])
_INT8 = {"hr_ok", "has_ecg", "has_emg", "has_mov", "bad_eeg", "sz", "impd"}


# --------------------------------------------------------------------------------------
# EDF reading (plain 16-bit EDF; one read of the file, channels converted one at a time)
# --------------------------------------------------------------------------------------
class Edf:
    """Minimal EDF reader. `get(label)` returns float32 physical values for one channel."""

    def __init__(self, path: str):
        self.path = path
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            h = fh.read(256)
            if len(h) < 256:
                raise IOError("EDF header too short")
            self.hdr_bytes = int(h[184:192])
            n_rec = int(h[236:244])
            self.rec_dur = float(h[244:252])
            ns = int(h[252:256])
            sh = fh.read(256 * ns)
        if len(sh) < 256 * ns or ns <= 0 or self.rec_dur <= 0:
            raise IOError("EDF signal header incomplete")
        pos = 0

        def take(width):
            nonlocal pos
            out = [sh[pos + i * width: pos + (i + 1) * width].decode("latin-1").strip() for i in range(ns)]
            pos += width * ns
            return out

        self.labels = take(16)
        take(80)
        self.dim = take(8)
        pmin = np.array(take(8), dtype=np.float64)
        pmax = np.array(take(8), dtype=np.float64)
        dmin = np.array(take(8), dtype=np.float64)
        dmax = np.array(take(8), dtype=np.float64)
        take(80)
        self.nsamp = np.array([int(v) for v in take(8)], dtype=np.int64)
        if np.any(dmax == dmin):
            raise IOError("EDF digital range is zero")
        self.gain = (pmax - pmin) / (dmax - dmin)
        self.offs = pmin - dmin * self.gain
        self.rec_len = int(self.nsamp.sum())
        avail = (size - self.hdr_bytes) // (2 * self.rec_len)
        self.truncated = n_rec < 0 or avail < n_rec
        self.n_rec = int(avail if self.truncated else n_rec)
        if self.n_rec <= 0:
            raise IOError("EDF holds no data records")
        self.col0 = np.concatenate(([0], np.cumsum(self.nsamp)[:-1]))
        self._raw = None

    def fs(self, label: str) -> float:
        return float(self.nsamp[self.labels.index(label)] / self.rec_dur)

    def seconds(self, label: str) -> int:
        i = self.labels.index(label)
        return int(self.n_rec * self.nsamp[i] // round(self.fs(label)))

    def load(self):
        if self._raw is None:
            raw = np.fromfile(self.path, dtype="<i2", count=self.n_rec * self.rec_len, offset=self.hdr_bytes)
            if raw.size != self.n_rec * self.rec_len:
                raise IOError("EDF data shorter than its header says")
            self._raw = raw.reshape(self.n_rec, self.rec_len)
        return self

    def get(self, label: str) -> np.ndarray:
        self.load()
        i = self.labels.index(label)
        a, n = int(self.col0[i]), int(self.nsamp[i])
        x = self._raw[:, a:a + n].astype(np.float32).reshape(-1)
        x *= np.float32(self.gain[i])
        x += np.float32(self.offs[i])
        return x

    def close(self):
        self._raw = None


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------
def _causal(sos, x):
    zi = signal.sosfilt_zi(sos) * float(x[0])
    y, _ = signal.sosfilt(sos, x.astype(np.float64), zi=zi)
    return y.astype(np.float32)


def _win_bounds(n_sec, fs):
    s = np.arange(n_sec, dtype=np.int64) * fs
    e = np.minimum(s + WIN_S * fs, n_sec * fs)
    return s, e


def _b_weights(n_sec):
    """1 for Table A rows whose window lies fully inside its minute (and inside the run)."""
    t = np.arange(n_sec)
    w = (t % 60 != 59) & (t != n_sec - 1)
    if n_sec % 60 == 1:          # a final minute holding a single second: use its 1-s row
        w[n_sec - 1] = True
    return w


def _min_sum(v, minute, n_min):
    return np.bincount(minute, weights=v, minlength=n_min)[:n_min]


def _min_mean(v, w, minute, n_min):
    ok = w & np.isfinite(v)
    cnt = _min_sum(ok.astype(np.float64), minute, n_min)
    tot = _min_sum(np.where(ok, v, 0.0).astype(np.float64), minute, n_min)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, tot / cnt, np.nan).astype(np.float32)


def _psd_chunks(x, n_sec, fs, kmax, chunk=1800):
    """Yield (t0, P) with P[i, k] = one-sided PSD (unit^2/Hz) of the Hann-windowed, mean-removed
    frame [t0+i, t0+i+2) s at frequency k*0.5 Hz, k < kmax. The run's last second is yielded as
    a 1-s frame zero-padded to the same frequency grid."""
    nw = WIN_S * fs
    win = signal.get_window("hann", nw, fftbins=True).astype(np.float32)
    scale = np.float32(2.0 / (fs * float(np.sum(win.astype(np.float64) ** 2))))
    for t0 in range(0, n_sec - 1, chunk):
        t1 = min(t0 + chunk, n_sec - 1)
        seg = x[t0 * fs:(t1 + 1) * fs]
        fr = np.lib.stride_tricks.sliding_window_view(seg, nw)[::fs]
        fr = fr - fr.mean(axis=1, keepdims=True)
        fr *= win
        z = sfft.rfft(fr, axis=1)[:, :kmax]
        p = (z.real ** 2 + z.imag ** 2) * scale
        yield t0, p.astype(np.float32, copy=False)
    if n_sec >= 1:
        w1 = signal.get_window("hann", fs, fftbins=True).astype(np.float32)
        s1 = np.float32(2.0 / (fs * float(np.sum(w1.astype(np.float64) ** 2))))
        seg = x[(n_sec - 1) * fs:n_sec * fs]
        fr = (seg - seg.mean()) * w1
        z = sfft.rfft(fr, n=nw)[:kmax]
        yield n_sec - 1, ((z.real ** 2 + z.imag ** 2) * s1).astype(np.float32)[None, :]


# --------------------------------------------------------------------------------------
# EEG
# --------------------------------------------------------------------------------------
def bad_seconds(x, n_sec, fs=FS, chunk_s=1800):
    """Per-second flag: the second contains a flat line (>= FLAT_N identical samples) or a
    saturation plateau (>= SAT_N identical samples at |raw| >= SAT_UV)."""
    marks = np.zeros(n_sec + 1, dtype=np.int32)
    n = n_sec * fs
    step = chunk_s * fs
    for a in range(0, n, step):
        a0 = max(0, a - 2 * FLAT_N)
        seg = x[a0:min(n, a + step)]
        if seg.size < 2:
            continue
        nz = np.flatnonzero(seg[1:] != seg[:-1])
        starts = np.concatenate(([0], nz + 1))
        ends = np.concatenate((nz, [seg.size - 1]))
        length = ends - starts + 1
        sel = (length >= FLAT_N) | ((length >= SAT_N) & (np.abs(seg[starts]) >= SAT_UV))
        if sel.any():
            np.add.at(marks, (starts[sel] + a0) // fs, 1)
            np.add.at(marks, (ends[sel] + a0) // fs + 1, -1)
    return np.cumsum(marks)[:n_sec] > 0


def eeg_channel(x, n_sec, fs=FS):
    """Features of one EEG channel. Returns (A dict of per-second arrays, B dict of per-minute arrays,
    bad-window flag per second, residual log-spectrum per minute for the 2-30 Hz peak search)."""
    x = x[:n_sec * fs]
    n_min = (n_sec + 59) // 60
    minute = np.arange(n_sec) // 60
    bsec = bad_seconds(x, n_sec, fs)
    bad = bsec.copy()
    bad[:-1] |= bsec[1:]                       # window [t, t+2) touches seconds t and t+1
    xh = _causal(SOS_HP, x)                    # >= 1 Hz, used for the spectra
    wB = _b_weights(n_sec)
    good = wB & ~bad

    df = 1.0 / WIN_S
    kmax = int(EEG_HI / df) + 1
    f = np.arange(kmax) * df
    bmat = np.stack([((f >= lo) & (f < hi)) for _, lo, hi in BANDS]).astype(np.float32)
    bp = np.empty((n_sec, len(BANDS)), dtype=np.float32)
    msum = np.zeros((n_min, kmax), dtype=np.float64)
    for t0, p in _psd_chunks(xh, n_sec, fs, kmax):
        n = p.shape[0]
        bp[t0:t0 + n] = (p @ bmat.T) * df
        g = good[t0:t0 + n]
        if g.any():
            pw = p * g[:, None]
            starts = np.arange(0, n, 60)
            red = np.add.reduceat(pw, starts, axis=0)
            m0 = t0 // 60
            msum[m0:m0 + red.shape[0]] += red
    xb = _causal(SOS_LP, xh)                   # 1-45 Hz, used for line length and RMS
    del xh
    s, e = _win_bounds(n_sec, fs)
    c = np.concatenate(([0.0], np.cumsum(xb.astype(np.float64) ** 2)))
    rms = np.sqrt((c[e] - c[s]) / (e - s))
    d = np.abs(np.diff(xb)).astype(np.float64)
    c = np.concatenate(([0.0], np.cumsum(d)))
    del d, xb
    ll = (c[e - 1] - c[s]) * (WIN_S * fs - 1) / np.maximum(e - s - 1, 1)
    del c

    A = {k: np.log10(np.maximum(bp[:, i], P_FLOOR)).astype(np.float32) for i, (k, _, _) in enumerate(BANDS)}
    A["ll"] = np.log10(np.maximum(ll, AMP_FLOOR)).astype(np.float32)
    A["rms"] = np.log10(np.maximum(rms, AMP_FLOOR)).astype(np.float32)

    # ---- per-minute spectrum features -------------------------------------------------
    ng = _min_sum(good.astype(np.float64), minute, n_min)
    okm = ng >= MIN_WIN
    with np.errstate(invalid="ignore", divide="ignore"):
        pm = msum / ng[:, None]
    pm[~okm] = np.nan
    inband = (f >= EEG_LO) & (f < EEG_HI)
    tot = np.nansum(pm[:, inband], axis=1) * df
    tot[~okm] = np.nan
    B = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for k, lo, hi in BANDS:
            B["rp_" + k] = pm[:, (f >= lo) & (f < hi)].sum(axis=1) * df / tot
        B["tot_lp"] = np.log10(np.maximum(tot, P_FLOOR))
        q = pm[:, inband] / pm[:, inband].sum(axis=1, keepdims=True)
        B["sp_ent"] = -np.sum(np.where(q > 0, q * np.log(q), 0.0), axis=1) / np.log(inband.sum())
        B["sp_ent"][~okm] = np.nan
        fit = (f >= AP_LO) & (f <= AP_HI)
        lx = np.log10(f[fit])
        ly = np.log10(np.maximum(pm[:, fit], 1e-12))
        xc = lx - lx.mean()
        slope = (ly * xc).sum(axis=1) / (xc ** 2).sum()
        icpt = ly.mean(axis=1) - slope * lx.mean()
        B["ap_exp"] = -slope
        pk = (f >= PK_LO) & (f <= PK_HI)
        resid = np.log10(np.maximum(pm[:, pk], 1e-12)) - (icpt[:, None] + slope[:, None] * np.log10(f[pk])[None, :])
        j = np.argmax(np.where(np.isfinite(resid), resid, -np.inf), axis=1)
        B["pk_f"] = np.where(okm, f[pk][j], np.nan)
        B["pk_pw"] = np.where(okm, resid[np.arange(n_min), j], np.nan)
        llm = _min_sum(np.where(good, ll, 0.0), minute, n_min) / ng
        B["ll"] = np.where(okm, np.log10(np.maximum(llm, AMP_FLOOR)), np.nan)
    B = {k: v.astype(np.float32) for k, v in B.items()}
    resid[~okm] = np.nan
    return A, B, bad, resid.astype(np.float32)


# --------------------------------------------------------------------------------------
# ECG
# --------------------------------------------------------------------------------------
def detect_beats(x, n_sec, fs=FS):
    """R-peak times (s, sub-sample) from one ECG lead. Causal 5-20 Hz band-pass, squared
    derivative, 120-ms trailing moving average, peaks above 0.3 x the trailing 10-s median of
    per-second envelope maxima, 250-ms refractory period, then refinement to the band-passed
    extremum (polarity from the trailing 31 beats) with parabolic interpolation.
    Also returns a per-second noise index: 25th percentile / maximum of the envelope in that
    second (near 0 for clean ECG, where the envelope is flat between beats; high in muscle noise)."""
    x = x[:n_sec * fs]
    if n_sec <= ECG_REF_MIN:
        return np.empty(0), np.ones(n_sec)
    xb = _causal(SOS_ECG, x)
    d = np.empty_like(xb)
    d[0] = 0.0
    np.subtract(xb[1:], xb[:-1], out=d[1:])
    d *= d
    k = int(round(0.12 * fs))
    c = np.cumsum(d, dtype=np.float64)
    env = np.empty(d.size, dtype=np.float32)
    env[:k] = c[:k] / k
    env[k:] = (c[k:] - c[:-k]) / k
    del c, d
    e2 = env.reshape(n_sec, fs)
    smax = e2.max(axis=1)
    noise = np.partition(e2, fs // 4, axis=1)[:, fs // 4] / np.maximum(smax, 1e-9)
    del e2
    ref = pd.Series(smax).rolling(ECG_REF_S, min_periods=ECG_REF_MIN).median().shift(1).to_numpy()
    thr = np.where(np.isfinite(ref), np.maximum(ECG_THR_FRAC * ref, ECG_ENV_FLOOR), np.inf)
    pk, _ = signal.find_peaks(env, height=np.repeat(thr, fs), distance=int(ECG_REFRACT_S * fs))
    del env
    lo, hi = int(0.15 * fs), int(0.02 * fs)
    pk = pk[(pk >= lo + 1) & (pk < xb.size - hi - 1)]
    if pk.size < 2:
        return np.empty(0), noise
    seg = xb[pk[:, None] + np.arange(-lo, hi + 1)[None, :]]
    pol = pd.Series(seg.max(axis=1) + seg.min(axis=1)).rolling(31, min_periods=1).median().to_numpy()
    sgn = np.where(pol >= 0, 1.0, -1.0).astype(np.float32)
    r = pk - lo + np.argmax(seg * sgn[:, None], axis=1)
    del seg
    y0, y1, y2 = (xb[r - 1] * sgn).astype(np.float64), (xb[r] * sgn).astype(np.float64), (xb[r + 1] * sgn).astype(np.float64)
    den = y0 - 2 * y1 + y2
    with np.errstate(invalid="ignore", divide="ignore"):
        off = np.where(den < 0, 0.5 * (y0 - y2) / den, 0.0)
    tb = (r + np.clip(off, -0.5, 0.5)) / fs
    keep = np.concatenate(([True], np.diff(tb) > 0))
    return tb[keep], noise


def rr_valid(tb, noise=None):
    """RR intervals and their validity. rr[i] is the interval ENDING at beat i+1. Valid = inside
    30-220 beats/min AND within RR_TOL of the median of the previous 9 in-range intervals
    (catches missed and extra beats) AND both beats lie in seconds whose noise index is at most
    ECG_NOISE_MAX AND at least 3 of the last 5 intervals (this one included) pass those tests
    (rejects a lone lucky interval inside noise). Uses past beats only."""
    rr = np.diff(tb)
    inr = (rr >= 60.0 / HR_MAX) & (rr <= 60.0 / HR_MIN)
    med = pd.Series(np.where(inr, rr, np.nan)).rolling(9, min_periods=3).median().shift(1).to_numpy()
    with np.errstate(invalid="ignore"):
        ok = inr & (np.abs(rr / med - 1.0) <= RR_TOL)
    if noise is not None and rr.size:              # both ends of the interval lie in a clean second
        sec = np.minimum(tb.astype(np.int64), noise.size - 1)
        clean = noise[sec] <= ECG_NOISE_MAX
        ok &= clean[:-1] & clean[1:]
    steady = pd.Series(ok.astype(np.float64)).rolling(5, min_periods=1).sum().to_numpy() >= 3
    return rr, ok & steady


def ecg_features(x, n_sec, fs=FS):
    """Returns (hr[n_sec] float32 with NaN, hr_ok[n_sec] int8, B dict per minute, n_beats)."""
    n_min = (n_sec + 59) // 60
    hr = np.full(n_sec, np.nan, dtype=np.float32)
    ok_s = np.zeros(n_sec, dtype=np.int8)
    B = {k: np.full(n_min, np.nan, dtype=np.float32) for k in ("hr_mean", "hr_sd", "rmssd", "hr_slope")}
    B["ecg_ok"] = np.zeros(n_min, dtype=np.float32)
    tb, noise = detect_beats(x, n_sec, fs)
    if tb.size < 3:
        return hr, ok_s, B, int(tb.size)
    rr, ok = rr_valid(tb, noise)
    end = tb[1:]
    es = np.minimum(end.astype(np.int64), n_sec - 1)

    # ---- Table A: valid RR intervals ending in [t, t+2) ----
    nv = np.bincount(es[ok], minlength=n_sec).astype(np.float64)
    sv = np.bincount(es[ok], weights=rr[ok], minlength=n_sec)
    ni = np.bincount(es[~ok], minlength=n_sec).astype(np.float64)
    for a in (nv, sv, ni):
        a[:-1] += a[1:].copy()
    good = (nv >= 1) & (ni == 0)
    hr[good] = (60.0 * nv[good] / sv[good]).astype(np.float32)
    ok_s[good] = 1

    # ---- Table B: valid RR intervals ending inside the minute ----
    em = es // 60
    v = ok
    n = np.bincount(em[v], minlength=n_min).astype(np.float64)
    srr = np.bincount(em[v], weights=rr[v], minlength=n_min)
    hi = 60.0 / rr[v]
    xm = end[v] / 60.0 - em[v]                 # minutes since the start of the minute
    sy = np.bincount(em[v], weights=hi, minlength=n_min)
    syy = np.bincount(em[v], weights=hi * hi, minlength=n_min)
    sx = np.bincount(em[v], weights=xm, minlength=n_min)
    sxx = np.bincount(em[v], weights=xm * xm, minlength=n_min)
    sxy = np.bincount(em[v], weights=xm * hi, minlength=n_min)
    with np.errstate(invalid="ignore", divide="ignore"):
        enough = n >= MIN_BEATS
        B["hr_mean"] = np.where(enough, 60.0 * n / srr, np.nan).astype(np.float32)
        B["hr_sd"] = np.where(enough, np.sqrt(np.maximum(syy / n - (sy / n) ** 2, 0.0)), np.nan).astype(np.float32)
        varx = sxx / n - (sx / n) ** 2
        slope = (sxy / n - (sx / n) * (sy / n)) / varx
        B["hr_slope"] = np.where((n >= MIN_BEATS_SLOPE) & (varx >= 0.1 ** 2), slope, np.nan).astype(np.float32)
        pair = ok[1:] & ok[:-1]                # two consecutive clean intervals
        dd = (rr[1:] - rr[:-1])[pair] * 1000.0
        pm = em[1:][pair]
        npair = np.bincount(pm, minlength=n_min).astype(np.float64)
        sdd = np.bincount(pm, weights=dd * dd, minlength=n_min)
        B["rmssd"] = np.where(npair >= MIN_BEATS, np.sqrt(sdd / npair), np.nan).astype(np.float32)
    # fraction of the minute covered by valid RR intervals
    cov = np.zeros(n_sec + 4, dtype=np.float64)
    a, b = tb[:-1][v], end[v]
    s0 = np.floor(a).astype(np.int64)
    for k in range(4):                         # an interval is <= 2 s, so it touches <= 3 seconds
        lo_ = np.maximum(a, s0 + k)
        hi_ = np.minimum(b, s0 + k + 1)
        np.add.at(cov, np.minimum(s0 + k, n_sec + 3), np.maximum(hi_ - lo_, 0.0))
    cov = np.minimum(cov[:n_sec], 1.0)
    minute = np.arange(n_sec) // 60
    B["ecg_ok"] = (_min_sum(cov, minute, n_min) / _min_sum(np.ones(n_sec), minute, n_min)).astype(np.float32)
    return hr, ok_s, B, int(tb.size)


# --------------------------------------------------------------------------------------
# EMG and motion
# --------------------------------------------------------------------------------------
def emg_feature(x, n_sec, fs=FS):
    """log10 RMS (uV) in 20-100 Hz from the 2-s Hann spectrum, mains bins 48.5-51.5 Hz dropped."""
    x = x[:n_sec * fs]
    df = 1.0 / WIN_S
    kmax = int(EMG_HI / df) + 1
    f = np.arange(kmax) * df
    m = ((f >= EMG_LO) & (f < EMG_HI) & ~((f >= EMG_NOTCH[0]) & (f <= EMG_NOTCH[1]))).astype(np.float32)
    out = np.empty(n_sec, dtype=np.float32)
    for t0, p in _psd_chunks(x, n_sec, fs, kmax):
        out[t0:t0 + p.shape[0]] = np.sqrt((p @ m) * df)
    return np.log10(np.maximum(out, AMP_FLOOR)).astype(np.float32)


def _mag(edf, labels, n):
    acc = np.zeros(n, dtype=np.float32)
    for lab in labels:
        v = edf.get(lab)[:n]
        acc += v * v
    return np.sqrt(acc, out=acc)


def mov_features(edf, n_sec):
    """Per-second motion features from whichever device / sensor channels the file holds.
    Returns (dict of 4 arrays of length n_sec, list of sensor groups found)."""
    out = {k: np.full(n_sec, np.nan, dtype=np.float32) for k in ("acc_e", "acc_c", "gyr_e", "gyr_c")}
    found = []
    for dev, sfx in (("EEG SD", "e"), ("ECGEMG SD", "c")):
        for kind, axes in (("ACC", "XYZ"), ("GYR", "ABC")):
            labs = [f"{dev} {kind} {a}" for a in axes]
            if not all(lab in edf.labels for lab in labs):
                continue
            fs = int(round(edf.fs(labs[0])))
            ns = min(n_sec, min(edf.seconds(lab) for lab in labs))
            if ns < 1 or fs < 2:
                continue
            mag = _mag(edf, labs, ns * fs).astype(np.float64)
            if float(mag.max() - mag.min()) == 0.0:      # dead sensor: constant for the whole run
                continue
            s, e = _win_bounds(ns, fs)
            c1 = np.concatenate(([0.0], np.cumsum(mag)))
            if kind == "ACC":
                c2 = np.concatenate(([0.0], np.cumsum(mag * mag)))
                mu = (c1[e] - c1[s]) / (e - s)
                sd = np.sqrt(np.maximum((c2[e] - c2[s]) / (e - s) - mu * mu, 0.0))
                out["acc_" + sfx][:ns] = np.log10(np.maximum(sd, ACC_FLOOR))
            else:
                out["gyr_" + sfx][:ns] = np.log10(np.maximum((c1[e] - c1[s]) / (e - s), GYR_FLOOR))
            found.append(f"{kind.lower()}_{sfx}")
    return out, found


# --------------------------------------------------------------------------------------
# events / labels
# --------------------------------------------------------------------------------------
def run_no(path: str) -> int:
    return int(re.search(r"run-(\d+)", os.path.basename(path)).group(1))


def load_events(sub_dir: str) -> pd.DataFrame:
    """All events of one patient, in events_all.csv order (file name, then row), with sz_id."""
    rows = []
    for f in sorted(glob.glob(os.path.join(sub_dir, "*_events.tsv")), key=os.path.basename):
        run = run_no(f)
        with open(f, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                try:
                    on, du = float(r["onset"]), float(r["duration"])
                except (KeyError, TypeError, ValueError):
                    continue
                try:
                    rd = float(r.get("recordingDuration", "nan"))
                except (TypeError, ValueError):
                    rd = float("nan")
                rows.append((run, on, du, str(r.get("eventType", "")), rd))
    ev = pd.DataFrame(rows, columns=["run", "onset", "duration", "eventType", "rec_dur"])
    is_sz = ev["eventType"].str.startswith("sz").to_numpy() if len(ev) else np.zeros(0, bool)
    ev["sz_id"] = -1
    ev.loc[is_sz, "sz_id"] = np.arange(int(is_sz.sum()))
    return ev


def run_labels(ev_run: pd.DataFrame, n_sec: int):
    """Per-second sz / impd / sz_id and the list of onset seconds. Second t is labelled if
    [t, t+1) overlaps the event. Negative-duration rows cover [onset+duration, onset]."""
    sz = np.zeros(n_sec, dtype=np.int8)
    impd = np.zeros(n_sec, dtype=np.int8)
    sz_id = np.full(n_sec, -1, dtype=np.int32)
    onsets, clipped = [], 0
    for r in ev_run.iloc[::-1].itertuples():      # reversed: the earlier seizure wins an overlap
        a, b = (r.onset + r.duration, r.onset) if r.duration < 0 else (r.onset, r.onset + r.duration)
        i0 = int(np.floor(a))
        i1 = max(int(np.ceil(b)), i0 + 1)
        if i1 > n_sec or i0 < 0:
            clipped += 1
        i0, i1 = max(i0, 0), min(i1, n_sec)
        if r.eventType.startswith("sz"):
            if i0 < n_sec:
                onsets.append(i0)
            if i1 > i0:
                sz[i0:i1] = 1
                sz_id[i0:i1] = r.sz_id
        elif r.eventType == "impd" and i1 > i0:
            impd[i0:i1] = 1
    return sz, impd, sz_id, onsets, clipped


# --------------------------------------------------------------------------------------
# one run -> Table A, Table B
# --------------------------------------------------------------------------------------
def peak_mb() -> float:
    """Peak resident memory of this process so far (MB)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (k, ctypes.c_size_t) for k in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                               "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return float("nan")
        return pmc.PeakWorkingSetSize / 2 ** 20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _open(sub_dir, sub, run, mod, errors, expect=None):
    """Open one EDF header. Returns Edf or None; appends a message to `errors` on any problem."""
    path = os.path.join(sub_dir, f"{sub}_run-{run:02d}_{mod}.edf")
    if not os.path.exists(path):
        if expect is not None and expect.get(mod, 0) > 0:
            errors.append(f"{mod}: file expected (runs.csv) but missing")
        return None
    try:
        edf = Edf(path)
        if expect is not None and expect.get(mod, 0) not in (0, os.path.getsize(path)):
            errors.append(f"{mod}: file size differs from runs.csv")
        if edf.truncated:
            errors.append(f"{mod}: truncated, {edf.n_rec} records usable")
        return edf
    except Exception as ex:  # noqa: BLE001 - any unreadable header is logged, not fatal
        errors.append(f"{mod}: unreadable ({type(ex).__name__}: {ex})")
        return None


def run_features(sub_dir: str, sub: str, run: int, ev_run: pd.DataFrame, expect: dict | None = None):
    """Build Table A and Table B for one run. Never raises for a bad signal file: the problem is
    logged and that signal's features are NaN. Returns (A, B, log) where A/B may be None if the
    run length cannot be established at all."""
    t_start = time.perf_counter()
    errors, present = [], []
    rec_dur = float(ev_run["rec_dur"].iloc[0]) if len(ev_run) else float("nan")
    if not len(ev_run):
        errors.append("events: none for this run (labels all 0)")

    edfs, secs, chans = {}, {}, {}
    for mod, want_fs in (("eeg", FS), ("ecg", FS), ("emg", FS), ("mov", None)):
        edf = _open(sub_dir, sub, run, mod, errors, expect)
        if edf is None:
            continue
        labs = [lab for lab in edf.labels if "annotation" not in lab.lower()]
        if mod == "ecg":
            labs = [lab for lab in labs if "ECG" in lab.upper()][:1] or labs[:1]
        elif mod == "emg":
            labs = [lab for lab in labs if "EMG" in lab.upper()][:1] or labs[:1]
        elif mod == "eeg":
            labs = labs[:2]
        if not labs:
            errors.append(f"{mod}: no signal channels")
            continue
        if want_fs is not None and any(abs(edf.fs(lab) - want_fs) > 1e-6 for lab in labs):
            errors.append(f"{mod}: unexpected sampling rate {edf.fs(labs[0])}")
            continue
        edfs[mod], chans[mod] = edf, labs
        secs[mod] = min(edf.seconds(lab) for lab in labs)

    # run length: shortest signal, ignoring any signal more than 60 s shorter than the reference
    # (EEG if present, else the longest); such a signal is NaN-padded instead of truncating the run
    if secs:
        ref = secs.get("eeg", max(secs.values()))
        n_sec = min(v for v in secs.values() if v >= ref - 60)
    elif np.isfinite(rec_dur) and rec_dur >= 1:
        n_sec = int(rec_dur)
    else:
        n_sec = 0
    mism = ";".join([f"ev={rec_dur:.0f}"] + [f"{k}={v}" for k, v in secs.items()])
    if len(set(secs.values()) | ({int(rec_dur)} if np.isfinite(rec_dur) else set())) > 1:
        errors.append("length mismatch")
    log = dict(sub=sub, run=run, hours=round(n_sec / 3600, 4), n_sec=n_sec, lengths=mism)
    if n_sec < 1:
        errors.append("run has no usable length; skipped")
        log.update(sec=round(time.perf_counter() - t_start, 2), signals="", error=" | ".join(errors),
                   peak_mb=round(peak_mb()), n_beats=0)
        return None, None, log
    n_min = (n_sec + 59) // 60
    minute = np.arange(n_sec) // 60
    wB = _b_weights(n_sec)

    A = {c: np.full(n_sec, np.nan, dtype=np.float32) for c in A_COLS if c not in ("sub", "run", "t")}
    B = {c: np.full(n_min, np.nan, dtype=np.float32) for c in B_COLS if c not in ("sub", "run", "m")}
    for c in ("hr_ok", "has_ecg", "has_emg", "has_mov"):
        A[c] = np.zeros(n_sec, dtype=np.int8)
    A["bad_eeg"] = np.ones(n_sec, dtype=np.int8)
    B["ecg_ok"] = np.zeros(n_min, dtype=np.float32)

    def pad(v, fill=np.nan, dtype=np.float32):
        out = np.full(n_sec, fill, dtype=dtype)
        out[:v.size] = v[:n_sec]
        return out

    def padm(v):
        out = np.full(n_min, np.nan, dtype=np.float32)
        out[:v.size] = v[:n_min]
        return out

    # ---- EEG ----
    if "eeg" in edfs:
        try:
            edf, ns = edfs["eeg"], min(secs["eeg"], n_sec)
            bad_any = np.zeros(ns, dtype=bool)
            resid, perch = [], []
            for c, lab in enumerate(chans["eeg"]):
                x = edf.get(lab)
                a, b, bad, rs = eeg_channel(x, ns)
                del x
                for k, v in a.items():
                    A[f"e{c}_{k}"] = pad(v)
                for k, v in b.items():
                    B[f"{k}_{c}"] = padm(v)
                bad_any |= bad
                resid.append(rs)
                perch.append(b)
            A["bad_eeg"] = pad(bad_any.astype(np.int8), fill=1, dtype=np.int8)
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN minutes are expected
                for k in B_EEG:
                    if k in ("pk_f", "pk_pw"):
                        continue
                    B[k] = padm(np.nanmean(np.stack([p[k] for p in perch]), axis=0))
                rm = np.nanmean(np.stack(resid), axis=0)        # mean residual log-spectrum
                okm = np.isfinite(rm).any(axis=1)
                j = np.argmax(np.where(np.isfinite(rm), rm, -np.inf), axis=1)
                fpk = np.arange(int(PK_LO * WIN_S), int(PK_HI * WIN_S) + 1) / WIN_S
                B["pk_f"] = padm(np.where(okm, fpk[j], np.nan).astype(np.float32))
                B["pk_pw"] = padm(np.where(okm, rm[np.arange(rm.shape[0]), j], np.nan).astype(np.float32))
            present.append("eeg[" + ",".join(chans["eeg"]) + "]")
        except Exception as ex:  # noqa: BLE001
            errors.append(f"eeg: failed ({type(ex).__name__}: {ex})")
            for c in A_EEG:
                A[c] = np.full(n_sec, np.nan, dtype=np.float32)
            A["bad_eeg"] = np.ones(n_sec, dtype=np.int8)
        edfs["eeg"].close()

    # ---- ECG ----
    n_beats = 0
    if "ecg" in edfs:
        try:
            ns = min(secs["ecg"], n_sec)
            x = edfs["ecg"].get(chans["ecg"][0])
            hr, ok, b, n_beats = ecg_features(x, ns)
            del x
            A["hr"], A["hr_ok"] = pad(hr), pad(ok, fill=0, dtype=np.int8)
            A["has_ecg"] = pad(np.ones(ns, np.int8), fill=0, dtype=np.int8)
            for k, v in b.items():
                B[k] = padm(v)
            B["ecg_ok"] = np.nan_to_num(B["ecg_ok"], nan=0.0)
            present.append("ecg")
        except Exception as ex:  # noqa: BLE001
            errors.append(f"ecg: failed ({type(ex).__name__}: {ex})")
        edfs["ecg"].close()

    # ---- EMG ----
    if "emg" in edfs:
        try:
            ns = min(secs["emg"], n_sec)
            x = edfs["emg"].get(chans["emg"][0])
            A["emg"] = pad(emg_feature(x, ns))
            del x
            A["has_emg"] = pad(np.ones(ns, np.int8), fill=0, dtype=np.int8)
            present.append("emg")
        except Exception as ex:  # noqa: BLE001
            errors.append(f"emg: failed ({type(ex).__name__}: {ex})")
        edfs["emg"].close()

    # ---- motion ----
    if "mov" in edfs:
        try:
            ns = min(secs["mov"], n_sec)
            mv, found = mov_features(edfs["mov"], ns)
            if found:
                for k, v in mv.items():
                    A[k] = pad(v)
                A["has_mov"] = pad(np.ones(ns, np.int8), fill=0, dtype=np.int8)
                present.append("mov[" + ",".join(found) + "]")
            else:
                errors.append("mov: no usable accelerometer / gyroscope channels")
        except Exception as ex:  # noqa: BLE001
            errors.append(f"mov: failed ({type(ex).__name__}: {ex})")
        edfs["mov"].close()

    # ---- labels ----
    sz, impd, sz_id, onsets, clipped = run_labels(ev_run, n_sec)
    if clipped:
        errors.append(f"events: {clipped} extend past the signal and were clipped")
    A["sz"], A["impd"], A["sz_id"] = sz, impd, sz_id

    # ---- Table B: minute means of per-second values, flags, labels ----
    for k in ("emg", "acc_e", "acc_c", "gyr_e", "gyr_c"):
        B[k] = _min_mean(A[k], wB, minute, n_min)
    with np.errstate(invalid="ignore"):
        mot = np.fmax(A["acc_e"], A["acc_c"])
        B["act_frac"] = _min_mean(np.where(np.isfinite(mot), (mot > np.log10(ACT_THR)).astype(np.float32), np.nan),
                                  wB, minute, n_min)
    B["bad_frac"] = _min_mean(A["bad_eeg"].astype(np.float32), wB, minute, n_min)
    n_s = _min_sum(np.ones(n_sec), minute, n_min)
    B["n_s"] = n_s.astype(np.int16)
    B["sz_frac"] = (_min_sum(sz.astype(np.float64), minute, n_min) / n_s).astype(np.float32)
    B["impd_frac"] = (_min_sum(impd.astype(np.float64), minute, n_min) / n_s).astype(np.float32)
    B["n_on"] = np.bincount(np.array(onsets, dtype=np.int64) // 60, minlength=n_min)[:n_min].astype(np.int16)
    for k in ("has_ecg", "has_emg", "has_mov"):
        B[k] = (_min_sum(A[k].astype(np.float64), minute, n_min) > 0).astype(np.int8)

    dfA = pd.DataFrame({"sub": sub, "run": np.int16(run), "t": np.arange(n_sec, dtype=np.int32), **A})[A_COLS]
    dfB = pd.DataFrame({"sub": sub, "run": np.int16(run), "m": np.arange(n_min, dtype=np.int32), **B})[B_COLS]
    for c in dfA.columns:
        if c in _INT8:
            dfA[c] = dfA[c].astype(np.int8)
    log.update(sec=round(time.perf_counter() - t_start, 2), signals="+".join(present),
               error=" | ".join(errors), peak_mb=round(peak_mb()), n_beats=n_beats)
    return dfA, dfB, log


def patient_runs(sub_dir: str) -> list[int]:
    """Run numbers that have an events file or any signal file, in numeric order."""
    runs = set()
    for f in glob.glob(os.path.join(sub_dir, "*_events.tsv")) + glob.glob(os.path.join(sub_dir, "*.edf")):
        try:
            runs.add(run_no(f))
        except AttributeError:
            pass
    return sorted(runs)


def build_patient(raw_dir: str, out_dir: str, sub: str, expect: dict | None = None) -> list[dict]:
    """Build both tables for one patient (rows ordered by numeric run, then time) and write them
    atomically. `expect` maps run -> {signal: expected file size} (from data/index/runs.csv)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    sub_dir = os.path.join(raw_dir, sub)
    ev = load_events(sub_dir)
    os.makedirs(out_dir, exist_ok=True)
    finals = [os.path.join(out_dir, f"{t}_{sub}.parquet") for t in "AB"]
    tmps = [f + f".tmp{os.getpid()}" for f in finals]
    for f in finals:                              # leftovers of an interrupted build of this patient
        for stale in glob.glob(glob.escape(f) + ".tmp*"):
            try:
                os.remove(stale)
            except OSError:
                pass
    writers, logs = [None, None], []
    try:
        for run in patient_runs(sub_dir):
            try:
                a, b, log = run_features(sub_dir, sub, run, ev[ev["run"] == run],
                                         None if expect is None else expect.get(run, {}))
            except Exception as ex:  # noqa: BLE001 - last line of defence: one run never kills a patient
                a = b = None
                log = dict(sub=sub, run=run, hours=0, n_sec=0, lengths="", sec=0, signals="",
                           error=f"run failed ({type(ex).__name__}: {ex})", peak_mb=round(peak_mb()), n_beats=0)
            logs.append(log)
            for i, df in enumerate((a, b)):
                if df is None:
                    continue
                tab = pa.Table.from_pandas(df, preserve_index=False)
                if writers[i] is None:
                    writers[i] = pq.ParquetWriter(tmps[i], tab.schema, compression="zstd")
                writers[i].write_table(tab.cast(writers[i].schema))
            del a, b
    finally:
        for w in writers:
            if w is not None:
                w.close()
    if all(w is not None for w in writers):
        for tmp, fin in zip(tmps, finals):
            os.replace(tmp, fin)
    else:
        for tmp in tmps:
            if os.path.exists(tmp):
                os.remove(tmp)
        logs.append(dict(sub=sub, run=-1, hours=0, n_sec=0, lengths="", sec=0, signals="",
                         error="no run produced rows; nothing written", peak_mb=round(peak_mb()), n_beats=0))
    return logs
