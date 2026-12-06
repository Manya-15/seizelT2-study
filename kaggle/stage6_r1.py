"""Stage 6, Researcher 1: preliminary GO/NO-GO experiments on a FIXED detector (CPU only).

Ideas (numbering of the research doc "SeizeIT2 Research Direction"):
  Idea 1  label-free per-patient alarm-budget calibration (EVT return level), experiments E5 (planted gate), E1 burden
          audit, E2 compliance, E3 efficiency, E4 stationarity + online update, E6 other detectors, ablations;
  Idea 9  budget-matched post-processing: extremal index of false alarms, matched vs unmatched comparison;
  Idea 3  suitability: does day-1 information rank patients by realised sensitivity under the calibrated budget?
  Idea 7  detection latency by modality at matched budgets;
  Idea 2  conclusion fragility: reversal probability of earlier pre-registered comparisons under cohort selection,
          seeds and fold splits.
Every decision rule is fixed in RULES below before any data is read. Only training patients sub-001..096.
"""
from __future__ import annotations

import math
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

import stage4_engine as E
import stage6_core as C
from folds import SEED

ENGINE_R1 = "stage6-R1 2026-12-05"
XI_GRID = np.round(np.arange(-0.4, 0.6001, 0.02), 3)
DELTAS = (0.1, 0.2)
ETA = 0.1                 # online update step, in units of the patient's fitted GPD scale per excess alarm
WIN_H = 6.0               # online update window (hours)

RULES = {
    "Idea 1": [
        "Gate (E5, planted, Poisson arrivals): true-rate compliance of EVT >= 0.85 at every k in {0.29, 1, 6, 24} (delta 0.1), "
        "and B2 at least 0.10 below EVT at k <= 1. If the gate fails, Idea 1 is NO-GO.",
        "C1: EVT raw compliance (realised rate <= k) >= 0.80 at k = 6 and k = 24 (detector all, delta 0.1, T_c = 24 h).",
        "C2: EVT count compliance (count <= Poisson 90 % quantile at k) >= 0.80 at k = 1 and k = 2.",
        "C3: EVT raw compliance - B0 >= +0.15 at k = 6 or k = 24, patient-bootstrap lower bound > 0.",
        "C4: EVT patient-weighted sensitivity - B3 (105 %-of-max) lower bound > -0.02 at k = 6 and k = 24.",
        "GO: gate and C1-C4. CONDITIONAL GO: gate, C3 and (C1 or C2). Otherwise NO-GO.",
    ],
    "Idea 9": [
        "G9: median per-patient extremal index of false alarms (k = 24, B0 cutoff) <= 0.80 (false alarms cluster).",
        "R: a refractory post-processor (PP4 or PP5) gains >= +0.03 pooled sensitivity over PP0 at matched k (6 or 24), lower bound > 0.",
        "M: the post-processor ranked first by sensitivity at the fixed 0.5 threshold differs from the one ranked first at "
        "matched k = 24, and the fixed-threshold false-alarm rates span >= 2-fold.",
        "GO: G9 and R. CONDITIONAL GO (as a section of Idea 1, not a paper): M. Otherwise NO-GO.",
    ],
    "Idea 3": [
        "Outcome: realised sensitivity under EVT (all, k = 24, delta 0.1) for patients with >= 2 evaluation seizures.",
        "Model: ridge on 5 pre-specified label-free day-1 predictors (log rate, log GPD scale, median heart rate, median "
        "delta power, active share), leave-one-patient-out.",
        "GO (as a secondary aim of Idea 1): c-index >= 0.65 and bootstrap lower bound > 0.50. CONDITIONAL GO: c >= 0.58 and "
        "permutation p < 0.10. Otherwise NO-GO.",
    ],
    "Idea 7": [
        "GO (as an optional section): for some detector pair (ecg-eeg, all-eeg, all-ecg) the paired median latency differs by "
        ">= 5 s with a bootstrap interval excluding 0 at both k = 6 and k = 24, or the share detected within 30 s of onset "
        "differs by >= 0.05 with interval excluding 0. Otherwise NO-GO as a standalone contribution (descriptive only).",
    ],
    "Idea 2": [
        "a: for at least one pre-registered comparison, the probability that a random 25-patient cohort reverses the sign "
        "found on all 96 is >= 0.20.",
        "b: for that comparison the between-cohort SD is >= 2x the larger of the between-seed and between-split SDs.",
        "GO: a and b. CONDITIONAL GO: a only. NO-GO: every reversal probability < 0.05. Otherwise CONDITIONAL GO.",
    ],
}


# ============================================================================ GPD / return levels
def surv(theta, u, sig, xi):
    """P(peak > theta | peak > u) for a GPD(sig, xi) excess; vectorised; 0 beyond a finite endpoint."""
    x = np.maximum(np.asarray(theta, float) - u, 0.0)
    sig = np.asarray(sig, float)
    xi = np.asarray(xi, float)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        small = np.abs(xi) < 1e-6
        a = 1.0 + xi * x / sig
        s_gen = np.where(a > 0, np.power(np.maximum(a, 1e-300), -1.0 / np.where(small, 1.0, xi)), 0.0)
        s_exp = np.exp(-x / sig)
    return np.where(small, s_exp, s_gen)


def ret_level(nu, sig, xi, k, u):
    """k-per-day return level: the theta with nu * surv(theta) = k (theta = u when nu <= k)."""
    nu, sig, xi = np.asarray(nu, float), np.asarray(sig, float), np.asarray(xi, float)
    r = np.maximum(nu / k, 1.0)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        small = np.abs(xi) < 1e-6
        th = np.where(small, sig * np.log(r), sig / np.where(small, 1.0, xi) * (np.power(r, xi) - 1.0))
    return u + th


def gpd_nll(sig, y, xi):
    n = len(y)
    if abs(xi) < 1e-6:
        return n * math.log(sig) + float(y.sum()) / sig
    a = 1.0 + xi * y / sig
    if np.any(a <= 0):
        return np.inf
    return n * math.log(sig) + (1.0 + 1.0 / xi) * float(np.log(a).sum())


def sig_fit(y, xi, mu=None, tau=None):
    """MLE (or MAP with a log-normal prior N(mu, tau) on log sigma) of the GPD scale with the shape fixed."""
    y = np.asarray(y, float)
    if y.size == 0:
        return (float(np.exp(mu)) if mu is not None else 1.0), 0.0
    lo = math.log(max(1e-4, (-xi * float(y.max())) * (1 + 1e-6))) if xi < 0 else math.log(1e-4)
    hi = max(math.log(20.0 * (float(y.mean()) + 1e-3)), lo + 2.0)

    def f(ls):
        v = gpd_nll(math.exp(ls), y, xi)
        if mu is not None:
            v += (ls - mu) ** 2 / (2 * tau ** 2)
        return v
    r = optimize.minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    s = float(math.exp(r.x))
    return s, -gpd_nll(s, y, xi)


def gpd_sample(rng, n, sig, xi):
    u = rng.random(n)
    if abs(xi) < 1e-6:
        return -sig * np.log1p(-u)
    return sig / xi * (np.power(1.0 - u, -xi) - 1.0)


# ============================================================================ candidate cache
_FC: dict = {}


def fcands(REC, key, subs, fmap, rate=E.FP_PERM, rule=(8, 10)):
    """stage6_core.fold_candidates, memoised per (score key, base rate, rule): the fixed folds never change inside R1."""
    ck = (key, float(rate), tuple(rule))
    if ck not in _FC:
        _FC[ck] = C.fold_candidates(REC, key, subs, fmap, rate=rate, rule=rule)
    return _FC[ck]


# ============================================================================ Idea 1: patient structures
def p_struct(c, rec=None, det_scores=None):
    """Idea-1 view of one patient's candidates (from stage6_core.cand_table)."""
    p = dict(z=c["z"], true=c["true"], hits=c["hits"], t=c["t"], tdet=c["tdet"], onset=c["onset"], n_sz=c["n_sz"],
             n_sec=c["n_sec"], u=float(C.logit(c["u_p"])))
    if rec is not None and "aux" in rec:
        act = rec["aux"]["act"].astype(bool)
        p["act_c"] = act[np.clip(c["t"], 0, len(act) - 1)] if len(c["t"]) else np.zeros(0, bool)
        p["act"] = act
    if det_scores is not None:                                   # first-hour normalisation for B1s
        x = C.logit(det_scores[:3600])
        ok = np.isfinite(x) & ~rec["impd"][:3600]
        x = x[ok] if ok.sum() > 600 else x
        q1, q2, q3 = np.percentile(x, [25, 50, 75])
        p["norm"] = (float(q2), float(max(q3 - q1, 1e-3)))
    return p


def train_fit(T, n_boot=200, seed=SEED, min_exc=10):
    """Labels allowed (training patients): shared shape xi (profile likelihood over XI_GRID, summed over patients),
    its patient-bootstrap distribution, a log-normal prior for sigma and a gamma prior for the candidate rate."""
    Y = [np.maximum(t["z"][~t["true"]] - t["u"], 0.0) for t in T]
    use = [i for i, y in enumerate(Y) if len(y) >= min_exc]
    if len(use) < 5:
        raise RuntimeError(f"too few training patients with >= {min_exc} false candidates: {len(use)}")
    L = np.zeros((len(use), len(XI_GRID)))
    S = np.zeros_like(L)
    for a, i in enumerate(use):
        for b, xi in enumerate(XI_GRID):
            S[a, b], L[a, b] = sig_fit(Y[i], float(xi))
    b0 = int(np.argmax(L.sum(0)))
    rng = np.random.default_rng(seed)
    xi_boot = np.array([XI_GRID[int(np.argmax(L[rng.integers(0, len(use), len(use))].sum(0)))] for _ in range(n_boot)])
    logsig = np.log(S[:, b0])
    days = np.array([t["n_sec"] / 86400 for t in T])
    rates = np.array([(~t["true"]).sum() for t in T]) / days
    m, v = float(rates.mean()), float(rates.var(ddof=1))
    vnu = max(v - m / float(days.mean()), m * m / 100.0)
    return dict(xi=float(XI_GRID[b0]), xi_boot=xi_boot, mu=float(logsig.mean()), tau=float(max(logsig.std(ddof=1), 0.1)),
                alpha=m * m / vnu, beta=m / vnu, rate_mean=m, n_used=len(use))


def calibrate(p, fit, T_c, ks, variant=None, B=250, rng=None):
    """Label-free threshold for one patient from its first T_c hours of wear (all candidates, seizures included).
    variant keys: rate ('nb' | 'poisson'), xi ('shared' | 'patient'), trim (int), state (bool).
    Returns point and (1 - delta) upper-bound thresholds per k (logit scale) and the fitted parameters."""
    variant = variant or {}
    rng = rng or np.random.default_rng(SEED)
    cal = p["t"] < T_c * 3600
    days_c = T_c / 24.0
    u = p["u"]
    trim = int(variant.get("trim", 0))
    ks = np.asarray(ks, float)
    if variant.get("state") and "act_c" in p:
        res = _calibrate_state(p, fit, T_c, ks, variant, B, rng)
        if res is not None:
            return res
    y = np.sort(np.maximum(p["z"][cal] - u, 0.0))[::-1][trim:]
    n_c = len(y)
    xi = fit["xi"]
    if variant.get("xi") == "patient" and n_c >= 10:
        ll = [sig_fit(y, float(x))[1] for x in XI_GRID]
        xi = float(XI_GRID[int(np.argmax(ll))])
    sig = sig_fit(y, xi, fit["mu"], fit["tau"])[0] if n_c >= 3 else float(np.exp(fit["mu"]))
    if variant.get("rate", "nb") == "nb":
        a, b = fit["alpha"] + n_c, fit["beta"] + days_c
    else:
        a, b = n_c + 0.5, days_c
    nu = a / b
    nu_d = rng.gamma(a, 1.0 / b, B)
    xi_d = rng.choice(fit["xi_boot"], B) if variant.get("xi", "shared") == "shared" else np.full(B, xi)
    sig_d = np.empty(B)
    for j in range(B):
        if n_c >= 3:
            ys = gpd_sample(rng, n_c, sig, xi)
            sig_d[j] = sig_fit(np.maximum(ys, 0.0), float(xi_d[j]), fit["mu"], fit["tau"])[0]
        else:
            sig_d[j] = float(np.exp(rng.normal(fit["mu"], fit["tau"])))
    TH = ret_level(nu_d[:, None], sig_d[:, None], xi_d[:, None], ks[None, :], u)      # B x K
    out = dict(n_c=n_c, nu=nu, sig=sig, xi=xi, u=u, point={float(k): float(ret_level(nu, sig, xi, k, u)) for k in ks})
    for dlt in DELTAS:
        out[f"ub{dlt}"] = {float(k): float(np.quantile(TH[:, i], 1 - dlt)) for i, k in enumerate(ks)}
    out["rate_at"] = lambda th, nu=nu, sig=sig, xi=xi, u=u: float(nu * surv(th, u, sig, xi))
    return out


def _calibrate_state(p, fit, T_c, ks, variant, B, rng):
    """State-conditioned rates (resting / active from the accelerometer): lambda(theta) = sum_s pi_s nu_s S_s(theta)."""
    cal = p["t"] < T_c * 3600
    act = p["act"][:int(T_c * 3600)].astype(bool)
    secs = np.array([(~act).sum(), act.sum()], float)
    if secs.min() < 3600:
        return None
    u = p["u"]
    pars = []
    for s in (0, 1):
        m = cal & (p["act_c"] == s)
        y = np.maximum(p["z"][m] - u, 0.0)
        if len(y) < 5:
            return None
        sig = sig_fit(y, fit["xi"], fit["mu"], fit["tau"])[0]
        a, b = fit["alpha"] + len(y), fit["beta"] + secs[s] / 86400
        pars.append((len(y), sig, a, b))
    pi = secs / secs.sum()
    xi_d = rng.choice(fit["xi_boot"], B)
    nu_d = np.stack([rng.gamma(a, 1.0 / b, B) for _, _, a, b in pars], 1)
    sig_d = np.empty((B, 2))
    for s, (n, sig, _, _) in enumerate(pars):
        for j in range(B):
            sig_d[j, s] = sig_fit(np.maximum(gpd_sample(rng, n, sig, fit["xi"]), 0.0), float(xi_d[j]), fit["mu"], fit["tau"])[0]

    def solve(nu, sg, xi, k):                          # vectorised bisection on theta
        lo = np.full(nu.shape[0], u)
        hi = u + 200.0 * sg.max(1)
        for _ in range(60):
            mid = (lo + hi) / 2
            lam = (pi[None, :] * nu * surv(mid[:, None], u, sg, xi[:, None])).sum(1)
            lo, hi = np.where(lam > k, mid, lo), np.where(lam > k, hi, mid)
        return hi
    nu_p = np.array([[a / b for _, _, a, b in pars]])
    sg_p = np.array([[sig for _, sig, _, _ in pars]])
    out = dict(n_c=int(sum(n for n, *_ in pars)), nu=float((pi * nu_p[0]).sum()), sig=float(sg_p.mean()), xi=fit["xi"], u=u,
               point={float(k): float(solve(nu_p, sg_p, np.array([fit["xi"]]), k)[0]) for k in ks}, state=True)
    for dlt in DELTAS:
        out[f"ub{dlt}"] = {float(k): float(np.quantile(solve(nu_d, sig_d, xi_d, k), 1 - dlt)) for k in ks}
    out["rate_at"] = lambda th: float((pi * nu_p[0] * surv(th, u, sg_p[0], fit["xi"])).sum())
    return out


# ============================================================================ Idea 1: baselines
def b2_empirical(p, T_c, k):
    cal = np.sort(p["z"][p["t"] < T_c * 3600])[::-1]
    j = int(math.ceil(k * T_c / 24.0))
    return float(cal[j]) if len(cal) > j else p["u"]


def b3_max105(p, T_c):
    cal = p["z"][p["t"] < 24 * 3600]
    if len(cal) == 0:
        return p["u"]
    m = float(cal.max())
    return m + 0.05 * abs(m)


def b1_norm_cutoffs(T, k):
    """Pooled cutoff on first-hour-normalised scores of training patients (label use: training patients only)."""
    zs = np.concatenate([(t["z"][~t["true"]] - t["norm"][0]) / t["norm"][1] for t in T])
    hours = sum(t["n_sec"] for t in T) / 3600
    return E.cutoff(zs, hours, k)


def b4_ltt(T, k, alpha, fwer=0.1):
    """Learn-then-Test (Hoeffding p-values, fixed sequence from strict to permissive) on training patients:
    the most permissive pooled threshold whose share of over-budget patients is certified <= alpha."""
    fz = np.concatenate([t["z"][~t["true"]] for t in T])
    grid = np.unique(np.quantile(fz, np.linspace(0.5, 0.99999, 300)))[::-1]
    days = np.array([t["n_sec"] / 86400 for t in T])
    falsez = [np.sort(t["z"][~t["true"]]) for t in T]
    n = len(T)
    best = float(grid[0]) + 1e-6
    for lam in grid:
        rates = np.array([len(f) - np.searchsorted(f, lam, side="right") for f in falsez]) / days
        r = float((rates > k).mean())
        p = math.exp(-2 * n * (alpha - r) ** 2) if r < alpha else 1.0
        if p > fwer:
            break
        best = float(lam)
    return best


def b5_oracle(p, T_c, k):
    ev = p["t"] >= T_c * 3600
    f = np.sort(p["z"][ev & ~p["true"]])[::-1]
    days = max((p["n_sec"] - T_c * 3600) / 86400, 1e-9)
    j = int(math.floor(k * days))
    return float(f[j]) if len(f) > j else p["u"] - 1e-9


# ============================================================================ Idea 1: evaluation
def online_thresholds(p, theta0, T_c, k, sig):
    """Adaptive update after calibration: theta_{w+1} = theta_w + ETA*sig*(A_w - k*WIN_H/24), A_w = alarms (all, label-free)
    in window w of WIN_H hours. Returns the threshold in force at each candidate."""
    t0 = T_c * 3600
    thr = np.full(len(p["z"]), theta0, float)
    ev = np.flatnonzero(p["t"] >= t0)
    if ev.size == 0:
        return thr
    w = ((p["t"][ev] - t0) // int(WIN_H * 3600)).astype(int)
    th = theta0
    for wi in range(int(w.max()) + 1):
        idx = ev[w == wi]
        thr[idx] = th
        a = int((p["z"][idx] > th).sum())
        th = max(p["u"], th + ETA * sig * (a - k * WIN_H / 24.0))
    return thr


def evaluate(p, thr, T_c):
    """Per-patient outcome after the calibration window. thr: scalar or per-candidate thresholds (logit scale)."""
    t0 = T_c * 3600
    thr = np.broadcast_to(np.asarray(thr, float), p["z"].shape)
    alarm = p["z"] > thr
    ev = p["t"] >= t0
    fa = alarm & ~p["true"] & ev
    days = (p["n_sec"] - t0) / 86400
    det = np.zeros(p["n_sz"], bool)
    for i in np.flatnonzero(alarm & p["true"]):
        for j in p["hits"][i]:
            det[j] = True
    sz_ev = p["onset"] >= t0
    full = int(math.floor(days))
    perday = np.bincount(((p["t"][fa] - t0) // 86400).astype(int), minlength=full)[:full] if full > 0 else np.zeros(0, int)
    return dict(n_false=int(fa.sum()), days=days, rate=fa.sum() / days if days > 0 else np.nan,
                n_sz=int(sz_ev.sum()), n_det=int((det & sz_ev).sum()), perday=perday.tolist())


def summarise(rows, k, n_boot=0, rng=None, ref=None):
    """rows: per-patient evaluate() dicts for one method. Metrics and (optionally) bootstrap CIs of differences vs ref rows."""
    r = np.array([x["rate"] for x in rows])
    n = np.array([x["n_false"] for x in rows])
    d = np.array([x["days"] for x in rows])
    q90 = stats.poisson.ppf(0.9, k * d)
    comp_raw = (r <= k).astype(float)
    comp_cnt = (n <= q90).astype(float)
    nsz = np.array([x["n_sz"] for x in rows])
    ndet = np.array([x["n_det"] for x in rows])
    se_p = np.where(nsz > 0, ndet / np.maximum(nsz, 1), np.nan)
    out = dict(comp_raw=float(comp_raw.mean()), comp_count=float(comp_cnt.mean()), excess=float(np.maximum(r - k, 0).mean()),
               rate_median=float(np.median(r)), rate_p90=float(np.percentile(r, 90)), se_pw=float(np.nanmean(se_p)),
               se_pooled=float(ndet.sum() / max(nsz.sum(), 1)), n_patients=len(rows), n_sz=int(nsz.sum()))
    if ref is not None and n_boot:
        rr = np.array([x["rate"] for x in ref])
        nn = np.array([x["n_false"] for x in ref])
        rc_raw = (rr <= k).astype(float)
        rc_cnt = (nn <= q90).astype(float)
        rnd = np.array([x["n_det"] for x in ref])
        rse = np.where(nsz > 0, rnd / np.maximum(nsz, 1), np.nan)
        idx = rng.integers(0, len(rows), (n_boot, len(rows)))
        out["diff"] = dict(comp_raw=float(comp_raw.mean() - rc_raw.mean()), comp_count=float(comp_cnt.mean() - rc_cnt.mean()),
                           se_pw=float(np.nanmean(se_p) - np.nanmean(rse)))
        out["diff_ci"] = dict(comp_raw=C.ci95((comp_raw[idx] - rc_raw[idx]).mean(1)),
                              comp_count=C.ci95((comp_cnt[idx] - rc_cnt[idx]).mean(1)),
                              se_pw=C.ci95(np.nanmean(se_p[idx], 1) - np.nanmean(rse[idx], 1)))
    return out


def pit_ks(rows, pred_rates, seed=SEED):
    """Rate calibration: randomised predictive p-values of the realised counts under Poisson(pred_rate * days)."""
    rng = np.random.default_rng(seed)
    u = []
    for x, lam in zip(rows, pred_rates):
        mu = max(lam * x["days"], 1e-9)
        n = x["n_false"]
        u.append(stats.poisson.sf(n, mu) + rng.random() * stats.poisson.pmf(n, mu))
    u = np.array(u)
    return dict(ks_stat=float(stats.kstest(u, "uniform").statistic), ks_p=float(stats.kstest(u, "uniform").pvalue),
                mean_pit=float(u.mean()), n=len(u))


# ============================================================================ Idea 1: planted simulator (E5)
def simulate(n_pat, xi, bursty, seed, u=0.0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_pat):
        days = rng.uniform(3.0, 6.0)
        n_sec = int(days * 86400)
        nu = rng.gamma(3.0, 100.0 / 3.0)
        sig = float(np.exp(rng.normal(0.0, 0.3)))
        if bursty:
            nb = int(math.ceil(n_sec / 21600))
            cnt = rng.poisson(nu * 0.25 * rng.gamma(2.0, 0.5, nb))
            t = np.concatenate([rng.integers(b * 21600, min((b + 1) * 21600, n_sec), c) for b, c in enumerate(cnt)]) if cnt.sum() else np.zeros(0, int)
        else:
            t = rng.integers(0, n_sec, rng.poisson(nu * days))
        zf = u + gpd_sample(rng, len(t), sig, xi)
        n_sz = rng.poisson(1.9 * days)
        on = np.sort(rng.uniform(0, n_sec, n_sz))
        hit = rng.random(n_sz) > 0.3
        zs = u + rng.exponential(4 * sig, int(hit.sum()))
        z = np.concatenate([zf, zs])
        tt = np.concatenate([t, on[hit].astype(int)])
        tr = np.concatenate([np.zeros(len(t), bool), np.ones(int(hit.sum()), bool)])
        hits = [[] for _ in range(len(t))] + [[j] for j in np.flatnonzero(hit)]
        o = np.argsort(tt, kind="stable")
        out.append(dict(z=z[o], true=tr[o], hits=[hits[j] for j in o], t=tt[o], tdet=tt[o], onset=on, n_sz=n_sz,
                        n_sec=n_sec, u=u, true_nu=nu, true_sig=sig, true_xi=xi))
    return out


def run_planted(ks=(0.29, 1.0, 6.0, 24.0), n_pat=96, T_c=24.0, B=200, seed=SEED):
    """E5: the method must reach nominal TRUE-rate compliance on simulated patients, and B2 must fail at low k."""
    res = {}
    for name, xi, bursty in (("poisson_xi+0.1", 0.1, False), ("poisson_xi-0.1", -0.1, False), ("bursty_xi+0.1", 0.1, True)):
        train = simulate(n_pat, xi, bursty, seed + 1)
        test = simulate(n_pat, xi, bursty, seed + 2)
        fit = train_fit(train, n_boot=200, seed=seed)
        rng = np.random.default_rng(seed + 3)
        rows = {"EVT": {k: [] for k in ks}, "B2": {k: [] for k in ks}}
        for p in test:
            cal = calibrate(p, fit, T_c, ks, B=B, rng=rng)
            for k in ks:
                for m, th in (("EVT", cal["ub0.1"][float(k)]), ("B2", b2_empirical(p, T_c, k))):
                    true_rate = p["true_nu"] * float(surv(th, p["u"], p["true_sig"], p["true_xi"]))
                    rows[m][k].append(true_rate <= k)
        res[name] = dict(fit_xi=fit["xi"], **{m: {str(k): float(np.mean(v)) for k, v in rows[m].items()} for m in rows})
        C.log("planted", name, res[name])
    pois = [res[n] for n in res if n.startswith("poisson")]
    ok_evt = all(r["EVT"][str(k)] >= 0.85 for r in pois for k in ks)
    ok_b2 = all(r["EVT"][str(k)] - r["B2"][str(k)] >= 0.10 for r in pois for k in ks if k <= 1)
    res["gate_pass"] = bool(ok_evt and ok_b2)
    res["gate_detail"] = dict(evt_nominal=ok_evt, b2_fails_low_k=ok_b2)
    return res


# ============================================================================ Idea 1: real data
def idea1_detector(REC, subs, fmap, det, T_c=24.0, ks=C.FA_K, rate=E.FP_PERM, variants=None, B=250, n_boot=2000,
                   with_baselines=True, online=False):
    """Fold-wise: candidates at u_k, training fit on fold-k training patients, calibration of every held-out patient.
    Returns per-method per-k per-patient rows, plus fit summaries."""
    with C.timer(f"idea1_cands_{det}"):
        Cs, CT, U = fcands(REC, det, subs, fmap, rate=rate)
    variants = variants or {"EVT": {}}
    rng = np.random.default_rng(SEED + 11)
    rows = {}
    fits, pred = {}, {}
    evaluable = [s for s in subs if REC[s]["n"] >= (T_c + 24) * 3600]
    excluded = [s for s in subs if s not in evaluable]
    for k_f in sorted(CT):
        T = [p_struct(CT[k_f][s], REC[s], REC[s][det]) for s in CT[k_f]]
        with C.timer(f"idea1_fit_{det}"):
            fit = train_fit(T)
        fits[k_f] = {x: v for x, v in fit.items() if x != "xi_boot"}
        b0 = {k: float(C.logit(max(C.false_rate_level(CT[k_f], list(CT[k_f]), k), 1e-7))) for k in ks}
        b1 = {k: b1_norm_cutoffs(T, k) for k in ks} if with_baselines else {}
        b4 = {(k, d): b4_ltt(T, k, d) for k in ks for d in DELTAS} if with_baselines else {}
        for s in [x for x in evaluable if fmap[x] == k_f]:
            p = p_struct(Cs[s], REC[s], REC[s][det])
            for vname, var in variants.items():
                with C.timer(f"idea1_cal_{det}"):
                    cal = calibrate(p, fit, T_c, ks, var, B=B, rng=rng)
                for dlt in DELTAS:
                    for k in ks:
                        th = cal[f"ub{dlt}"][float(k)]
                        key = f"{vname}@{dlt}"
                        rows.setdefault(key, {}).setdefault(k, []).append(evaluate(p, th, T_c))
                        pred.setdefault(key, {}).setdefault(k, []).append(cal["rate_at"](th))
                        if online and vname == "EVT":
                            thr = online_thresholds(p, th, T_c, k, cal["sig"])
                            rows.setdefault(f"EVT+online@{dlt}", {}).setdefault(k, []).append(evaluate(p, thr, T_c))
                if vname == "EVT":
                    p["_sig"], p["_nu"] = cal["sig"], cal["nu"]
            if not with_baselines:
                continue
            for k in ks:
                rows.setdefault("B0", {}).setdefault(k, []).append(evaluate(p, b0[k], T_c))
                m_, s_ = p["norm"]
                rows.setdefault("B1s", {}).setdefault(k, []).append(evaluate(p, m_ + s_ * b1[k], T_c))
                rows.setdefault("B2", {}).setdefault(k, []).append(evaluate(p, b2_empirical(p, T_c, k), T_c))
                rows.setdefault("B3", {}).setdefault(k, []).append(evaluate(p, b3_max105(p, T_c), T_c))
                for dlt in DELTAS:
                    rows.setdefault(f"B4@{dlt}", {}).setdefault(k, []).append(evaluate(p, b4[(k, dlt)], T_c))
                rows.setdefault("B5", {}).setdefault(k, []).append(evaluate(p, b5_oracle(p, T_c, k), T_c))
    order = [s for k_f in sorted(CT) for s in evaluable if fmap[s] == k_f]
    return dict(rows=rows, pred=pred, fits=fits, U={int(k): float(v) for k, v in U.items()}, order=order,
                excluded=excluded, C=Cs, CT=CT)


def burden_audit(REC, subs, fmap, det, ks=C.FA_K, C_ho=None, CT=None):
    """E1: per-patient false-alarm rates over the whole record under B0 (pooled cutoff from training folds), and under
    the in-sample pooled cutoff of stages 3-5."""
    if C_ho is None:
        C_ho, CT, _ = fcands(REC, det, subs, fmap)
    out = {}
    for k in ks:
        cut = C.heldout_cutoffs(CT, k)
        r = np.array([((C_ho[s]["peak"] > cut[fmap[s]]) & ~C_ho[s]["true"]).sum() / (C_ho[s]["n_sec"] / 86400) for s in subs])
        ins = C.false_rate_level(C_ho, subs, k)
        r2 = np.array([((C_ho[s]["peak"] > ins) & ~C_ho[s]["true"]).sum() / (C_ho[s]["n_sec"] / 86400) for s in subs])
        srt = np.sort(r)
        lor = np.cumsum(srt) / max(srt.sum(), 1e-12)
        gini = float(1 - 2 * lor.mean() + 1 / len(srt)) if len(srt) else float("nan")
        out[str(k)] = dict(heldout=dict(over_budget=float((r > k).mean()), median=float(np.median(r)), p90=float(np.percentile(r, 90)),
                                        max=float(r.max()), gini=gini, over_2x=float((r > 2 * k).mean())),
                           insample=dict(over_budget=float((r2 > k).mean()), median=float(np.median(r2)), p90=float(np.percentile(r2, 90)),
                                         max=float(r2.max())), rates_heldout=r.round(3).tolist())
    return out


def per_day_compliance(rows_k, k):
    days = max((len(x["perday"]) for x in rows_k), default=0)
    out = []
    for d in range(days):
        v = [x["perday"][d] <= k for x in rows_k if len(x["perday"]) > d]
        out.append(dict(day=d + 1, n=len(v), comp=float(np.mean(v)) if v else float("nan")))
    return out


def run_idea1(REC, subs, fmap, n_boot=2000, B=250, smoke=False, gate=None):
    res = {"rules": RULES["Idea 1"], "gate": gate}
    rng = np.random.default_rng(SEED + 21)
    main = idea1_detector(REC, subs, fmap, "all", variants={"EVT": {}}, B=B, online=True)
    res["E1_burden"] = {"all": burden_audit(REC, subs, fmap, "all", C_ho=main["C"], CT=main["CT"])}
    res["excluded_short"] = main["excluded"]
    res["fits"] = main["fits"]
    tab = {}
    for m in main["rows"]:
        for k in C.FA_K:
            ref = main["rows"]["B0"][k] if m != "B0" else None
            tab.setdefault(m, {})[str(k)] = summarise(main["rows"][m][k], k, n_boot if ref is not None else 0, rng, ref)
    res["E2_E3"] = tab
    res["vs_B3"] = {str(k): summarise(main["rows"]["EVT@0.1"][k], k, n_boot, rng, main["rows"]["B3"][k]) for k in C.FA_K}
    res["vs_B2"] = {str(k): summarise(main["rows"]["EVT@0.1"][k], k, n_boot, rng, main["rows"]["B2"][k]) for k in C.FA_K}
    res["rate_calibration"] = {str(k): pit_ks(main["rows"]["EVT@0.1"][k], main["pred"]["EVT@0.1"][k]) for k in C.FA_K}
    res["E4_per_day"] = {m: {str(k): per_day_compliance(main["rows"][m][k], k) for k in (6.0, 24.0)}
                         for m in ("EVT@0.1", "EVT+online@0.1", "B0")}
    res["per_patient"] = {"order": main["order"],
                          "EVT@0.1": {str(k): [dict(rate=x["rate"], n_sz=x["n_sz"], n_det=x["n_det"]) for x in main["rows"]["EVT@0.1"][k]]
                                      for k in (6.0, 24.0)}}
    # ---- E6: other detectors
    res["E6"] = {}
    for det in ("eeg", "ecg"):
        try:
            r = idea1_detector(REC, subs, fmap, det, variants={"EVT": {}}, B=B)
            res["E6"][det] = {m: {str(k): summarise(r["rows"][m][k], k) for k in C.FA_K} for m in ("EVT@0.1", "B0", "B2", "B3")}
            res["E1_burden"][det] = burden_audit(REC, subs, fmap, det, C_ho=r["C"], CT=r["CT"])
        except Exception as e:  # noqa: BLE001
            res["E6"][det] = {"error": repr(e)}
    # ---- ablations (detector all)
    abl = {"xi_per_patient": {"xi": "patient"}, "poisson_rate": {"rate": "poisson"}, "trim1": {"trim": 1}, "trim2": {"trim": 2},
           "state": {"state": True}}
    r = idea1_detector(REC, subs, fmap, "all", variants=abl, B=B, with_baselines=False)
    res["ablations"] = {v: {str(k): summarise(r["rows"][f"{v}@0.1"][k], k) for k in C.FA_K} for v in abl}
    res["ablations_T_c"], res["ablations_u"] = {}, {}
    for tc in ((6.0, 12.0) if smoke else (6.0, 12.0, 48.0)):
        r = idea1_detector(REC, subs, fmap, "all", T_c=tc, B=B, with_baselines=True)
        res["ablations_T_c"][str(tc)] = {m: {str(k): summarise(r["rows"][m][k], k) for k in C.FA_K} for m in ("EVT@0.1", "B2")}
    for rate in (50.0, 200.0):
        r = idea1_detector(REC, subs, fmap, "all", rate=rate, B=B, with_baselines=False)
        res["ablations_u"][str(rate)] = {str(k): summarise(r["rows"]["EVT@0.1"][k], k) for k in C.FA_K}
    res["decision"] = decide_idea1(res)
    res["_main"] = main                        # kept in memory for Ideas 3 and 7 (not written to JSON)
    return res


def decide_idea1(res):
    g = res.get("gate") or {}
    gate = bool(g.get("gate_pass"))
    t = res["E2_E3"]
    ev = lambda k, f: t["EVT@0.1"][str(k)][f]
    c1 = ev(6.0, "comp_raw") >= 0.80 and ev(24.0, "comp_raw") >= 0.80
    c2 = ev(1.0, "comp_count") >= 0.80 and ev(2.0, "comp_count") >= 0.80
    c3 = any((t["EVT@0.1"][str(k)].get("diff", {}).get("comp_raw", -1) >= 0.15)
             and (t["EVT@0.1"][str(k)].get("diff_ci", {}).get("comp_raw") or [-1])[0] > 0 for k in (6.0, 24.0))
    c4 = all((res["vs_B3"][str(k)].get("diff_ci", {}).get("se_pw") or [-1])[0] > -0.02 for k in (6.0, 24.0))
    crit = dict(gate=gate, C1=c1, C2=c2, C3=c3, C4=c4)
    if gate and c1 and c2 and c3 and c4:
        d = "GO"
    elif gate and c3 and (c1 or c2):
        d = "CONDITIONAL GO"
    else:
        d = "NO-GO"
    return dict(decision=d, criteria=crit)


# ============================================================================ Idea 9
def ferro_segers(times):
    """Intervals estimator of the extremal index from exceedance times (seconds)."""
    t = np.sort(np.asarray(times, float))
    if len(t) < 5:
        return float("nan")
    T = np.diff(t)
    n = len(t)
    if T.max() <= 2:
        th = 2 * T.sum() ** 2 / ((n - 1) * (T ** 2).sum())
    else:
        th = 2 * (T - 1).sum() ** 2 / ((n - 1) * ((T - 1) * (T - 2)).sum())
    return float(min(1.0, th))


def roll_mean_runs(p, runs, w):
    out = np.empty_like(p)
    for r, lo, hi in runs:
        s = pd.Series(p[lo:hi])
        out[lo:hi] = s.rolling(w, min_periods=1).mean().to_numpy(np.float32)
    return out


def refractory_keep(c, thr, R):
    """Alarms = candidates with peak > thr; after each kept alarm, candidates starting within R seconds are suppressed."""
    o = np.argsort(c["t"], kind="stable")
    keep = np.zeros(len(c["t"]), bool)
    last = -np.inf
    for i in o:
        if c["peak"][i] > thr and c["t"][i] - last >= R:
            keep[i] = True
            last = c["t"][i]
    return keep


def matched_level(CT, k, R):
    """Pooled threshold (probability scale) giving k false alarms per 24 h on fold training patients, refractory R."""
    subs = list(CT)
    hours = sum(CT[s]["hours"] for s in subs)
    if R <= 0:
        return C.false_rate_level(CT, subs, k)
    lo, hi = min(CT[s]["u_p"] for s in subs), 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        nf = sum(int((refractory_keep(CT[s], mid, R) & ~CT[s]["true"]).sum()) for s in subs)
        lo, hi = (mid, hi) if nf / hours * 24 > k else (lo, mid)
    return hi


def pp_eval(Cs, CT, subs, fmap, k, R):
    """Held-out sensitivity and realised false-alarm rate at the matched threshold."""
    det_by, nsz, nfa, hrs = {}, {}, {}, {}
    for kf in CT:
        th = matched_level(CT[kf], k, R)
        for s in [x for x in subs if fmap[x] == kf]:
            c = Cs[s]
            keep = refractory_keep(c, th, R) if R > 0 else c["peak"] > th
            det = np.zeros(c["n_sz"], bool)
            for i in np.flatnonzero(keep & c["true"]):
                for j in c["hits"][i]:
                    det[j] = True
            det_by[s], nsz[s], nfa[s], hrs[s] = det, c["n_sz"], int((keep & ~c["true"]).sum()), c["hours"]
    return det_by, nfa, hrs


def run_idea9(REC, subs, fmap, main_C=None, main_CT=None, n_boot=2000):
    res = {"rules": RULES["Idea 9"]}
    if main_C is None:
        main_C, main_CT, _ = fcands(REC, "all", subs, fmap)
    # ---- extremal index of false alarms above the B0 cutoff
    ext = {}
    for k in (6.0, 24.0):
        cut = C.heldout_cutoffs(main_CT, k)
        th = {s: ferro_segers(main_C[s]["t"][(main_C[s]["peak"] > cut[fmap[s]]) & ~main_C[s]["true"]]) for s in subs}
        v = np.array([x for x in th.values() if np.isfinite(x)])
        ext[str(k)] = dict(median=float(np.median(v)) if v.size else float("nan"), q25=float(np.percentile(v, 25)) if v.size else float("nan"),
                           q75=float(np.percentile(v, 75)) if v.size else float("nan"), n_patients=int(v.size), per_patient=th)
    res["extremal_index"] = ext
    # ---- post-processors
    for s in subs:
        REC[s]["pp_fp30"] = REC[s]["all"]                               # rule (15, 30) on the raw score
        r10, r30, r90 = (roll_mean_runs(REC[s]["all"], REC[s]["runs"], w) for w in (10, 30, 90))
        REC[s]["pp_cum"] = ((r10 + r30 + r90) / 3).astype(np.float32)
        del r10, r30, r90
    PP = {"PP0 8/10": ("all", (8, 10), 0), "PP1 5/10": ("all", (5, 10), 0), "PP2 15/30": ("pp_fp30", (15, 30), 0),
          "PP3 cumulative": ("pp_cum", (1, 1), 0), "PP4 8/10 + 5 min": ("all", (8, 10), 300), "PP5 8/10 + 30 min": ("all", (8, 10), 1800)}
    cand_cache = {}
    matched = {}
    for name, (key, rule, R) in PP.items():
        ck = (key, rule)
        if ck not in cand_cache:
            if key == "all" and rule == (8, 10):
                cand_cache[ck] = (main_C, main_CT)
            else:
                Cs, CT, _ = fcands(REC, key, subs, fmap, rule=rule)
                cand_cache[ck] = (Cs, CT)
        Cs, CT = cand_cache[ck]
        matched[name] = {}
        for k in (6.0, 24.0):
            det_by, nfa, hrs = pp_eval(Cs, CT, subs, fmap, k, R)
            matched[name][str(k)] = dict(det=det_by, fa_rate=sum(nfa.values()) / sum(hrs.values()) * 24)
    pooled = lambda det_by, ss: sum(int(det_by[s].sum()) for s in ss) / max(sum(len(det_by[s]) for s in ss), 1)
    res["matched"] = {}
    for name in PP:
        res["matched"][name] = {}
        for k in ("6.0", "24.0"):
            a, b = matched[name][k]["det"], matched["PP0 8/10"][k]["det"]
            diff = pooled(a, subs) - pooled(b, subs)
            ci = C.boot_diff(lambda ss: pooled(a, ss) - pooled(b, ss), subs, n_boot, SEED + 31) if name != "PP0 8/10" else None
            res["matched"][name][k] = dict(se=pooled(a, subs), fa_per_24h=matched[name][k]["fa_rate"], diff_vs_pp0=diff, ci=ci)
    # ---- unmatched: fixed probability threshold 0.5 (Batista-style), in-sample
    unm = {}
    for name, (key, rule, R) in PP.items():
        det_tot, n_tot, nf, hrs = 0, 0, 0, 0.0
        for s in subs:
            c = C.cand_table(REC[s][key], REC[s], 0.5, rule)
            keep = refractory_keep(c, 0.5, R) if R > 0 else np.ones(len(c["t"]), bool)
            det = np.zeros(c["n_sz"], bool)
            for i in np.flatnonzero(keep & c["true"]):
                for j in c["hits"][i]:
                    det[j] = True
            det_tot += int(det.sum()); n_tot += c["n_sz"]; nf += int((keep & ~c["true"]).sum()); hrs += c["hours"]
        unm[name] = dict(se=det_tot / max(n_tot, 1), fa_per_24h=nf / hrs * 24)
    res["unmatched_0.5"] = unm
    for s in subs:
        REC[s].pop("pp_cum", None); REC[s].pop("pp_fp30", None)
    rank_u = sorted(PP, key=lambda n: -unm[n]["se"])
    rank_m = sorted(PP, key=lambda n: -res["matched"][n]["24.0"]["se"])
    tau = stats.kendalltau([rank_u.index(n) for n in PP], [rank_m.index(n) for n in PP]).statistic
    fas = [unm[n]["fa_per_24h"] for n in PP]
    res["ranking"] = dict(unmatched=rank_u, matched_24=rank_m, kendall_tau=float(tau),
                          fa_span=float(max(fas) / max(min(fas), 1e-9)))
    g9 = ext["24.0"]["median"] <= 0.80
    rgain = any((res["matched"][n][k]["diff_vs_pp0"] >= 0.03) and (res["matched"][n][k]["ci"] or [-1])[0] > 0
                for n in ("PP4 8/10 + 5 min", "PP5 8/10 + 30 min") for k in ("6.0", "24.0"))
    m = rank_u[0] != rank_m[0] and res["ranking"]["fa_span"] >= 2.0
    d = "GO" if (g9 and rgain) else ("CONDITIONAL GO" if m else "NO-GO")
    res["decision"] = dict(decision=d, criteria=dict(G9=bool(g9), R=bool(rgain), M=bool(m)))
    return res


# ============================================================================ Idea 3
def cindex(pred, y):
    num = den = 0.0
    n = len(y)
    for i in range(n):
        for j in range(i + 1, n):
            if y[i] == y[j]:
                continue
            den += 1
            a = (pred[i] - pred[j]) * (y[i] - y[j])
            num += 1.0 if a > 0 else (0.5 if a == 0 else 0.0)
    return num / den if den else float("nan")


def loo_ridge(X, y, alpha=1.0):
    from sklearn.linear_model import Ridge
    n = len(y)
    pred = np.empty(n)
    for i in range(n):
        m = np.arange(n) != i
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-9
        pred[i] = Ridge(alpha=alpha).fit((X[m] - mu) / sd, y[m]).predict(((X[i] - mu) / sd)[None])[0]
    return pred


def run_idea3(REC, main, n_boot=500, n_perm=500, T_c=24.0, k=24.0):
    res = {"rules": RULES["Idea 3"]}
    rows = main["rows"]["EVT@0.1"][k]
    X, y, who = [], [], []
    for s, r in zip(main["order"], rows):
        if r["n_sz"] < 2:
            continue
        p = p_struct(main["C"][s], REC[s], REC[s]["all"])
        cal = p["t"] < T_c * 3600
        n_c = int(cal.sum())
        yv = np.maximum(p["z"][cal] - p["u"], 0.0)
        a = REC[s]["aux"]
        lim = int(T_c * 3600)
        hr = a["hr"][:lim].astype(np.float32)
        de = a["delta"][:lim].astype(np.float32)
        X.append([math.log(n_c + 1), math.log(float(yv.mean()) + 1e-3) if n_c else 0.0,
                  float(np.nanmedian(hr)) if np.isfinite(hr).any() else 70.0,
                  float(np.nanmedian(de)) if np.isfinite(de).any() else 0.0, float(a["act"][:lim].mean())])
        y.append(r["n_det"] / r["n_sz"])
        who.append(s)
    X, y = np.array(X), np.array(y)
    res["n_patients"] = len(y)
    if len(y) < 15:
        res["decision"] = dict(decision="NO-GO", criteria={"reason": f"only {len(y)} patients with >= 2 evaluation seizures"})
        return res
    pred = loo_ridge(X, y)
    c = cindex(pred, y)
    rng = np.random.default_rng(SEED + 41)
    boots = []                                   # bootstrap of the (LOO prediction, outcome) pairs: no refit, no leakage
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        boots.append(cindex(pred[idx], y[idx]))
    perms = [cindex(loo_ridge(X, yp), yp) for yp in (rng.permutation(y) for _ in range(n_perm))]
    p_perm = float((np.sum(np.array(perms) >= c) + 1) / (len(perms) + 1))
    singles = {nm: cindex(loo_ridge(X[:, [j]], y), y) for j, nm in enumerate(["log_rate", "log_excess_mean", "hr_median", "delta_median", "active_share"])}
    res.update(dict(c_index=c, ci=C.ci95(boots), p_perm=p_perm, single_predictor_c=singles, outcome_mean=float(y.mean()),
                    patients=who))
    ci = res["ci"] or [0, 0]
    d = "GO" if (c >= 0.65 and ci[0] > 0.5) else ("CONDITIONAL GO" if (c >= 0.58 and p_perm < 0.10) else "NO-GO")
    res["decision"] = dict(decision=d, criteria=dict(c=c, ci_lower=ci[0], p_perm=p_perm))
    return res


# ============================================================================ Idea 7
def latencies(Cs, CT, subs, fmap, k):
    cut = C.heldout_cutoffs(CT, k)
    out = {}
    for s in subs:
        c = Cs[s]
        lat = np.full(c["n_sz"], np.nan)
        for i in np.flatnonzero(c["true"] & (c["peak"] > cut[fmap[s]])):
            for j in c["hits"][i]:
                v = c["tdet"][i] - c["onset"][j]
                lat[j] = v if not np.isfinite(lat[j]) else min(lat[j], v)
        out[s] = lat
    return out


def run_idea7(REC, subs, fmap, cands_by_det, n_boot=2000):
    res = {"rules": RULES["Idea 7"]}
    groups = {}
    for s in subs:
        groups[s] = REC[s]["sz"][["motor", "aware", "lobe", "vig"]].reset_index(drop=True)
    L = {}
    for k in (6.0, 24.0):
        L[k] = {d: latencies(*cands_by_det[d], subs, fmap, k) for d in cands_by_det}
    res["frontier"], res["paired"], res["by_group"] = {}, {}, {}
    for k in (6.0, 24.0):
        fr = {}
        for d in L[k]:
            allv = np.concatenate([L[k][d][s] for s in subs])
            fr[d] = {str(x): float(np.mean(np.isfinite(allv) & (allv <= x))) for x in (0, 10, 20, 30, 60, 120)}
            fr[d]["detected"] = float(np.mean(np.isfinite(allv)))
            fr[d]["median_latency"] = float(np.nanmedian(allv)) if np.isfinite(allv).any() else float("nan")
        res["frontier"][str(k)] = fr
        pr = {}
        for a, b in (("ecg", "eeg"), ("all", "eeg"), ("all", "ecg")):
            def med_diff(ss, a=a, b=b):
                x = np.concatenate([L[k][a][s] - L[k][b][s] for s in ss])
                x = x[np.isfinite(x)]
                return float(np.median(x)) if x.size else float("nan")

            def within30(ss, a=a, b=b):
                va = np.concatenate([L[k][a][s] for s in ss]); vb = np.concatenate([L[k][b][s] for s in ss])
                return float(np.mean(np.isfinite(va) & (va <= 30)) - np.mean(np.isfinite(vb) & (vb <= 30)))
            both = sum(int(np.sum(np.isfinite(L[k][a][s]) & np.isfinite(L[k][b][s]))) for s in subs)
            pr[f"{a}-{b}"] = dict(median_paired_diff_s=med_diff(subs), ci=C.boot_diff(med_diff, subs, n_boot, SEED + 51),
                                  within30_diff=within30(subs), within30_ci=C.boot_diff(within30, subs, n_boot, SEED + 52),
                                  n_codetected=both)
        res["paired"][str(k)] = pr
        bg = {}
        for col in ("motor", "aware", "lobe", "vig"):
            for v in sorted(set().union(*[set(groups[s][col]) for s in subs])):
                for d in L[k]:
                    x = np.concatenate([L[k][d][s][(groups[s][col] == v).to_numpy()] for s in subs])
                    bg.setdefault(f"{col}:{v}", {})[d] = dict(n=int(len(x)), detected=float(np.mean(np.isfinite(x))) if len(x) else float("nan"),
                                                               median=float(np.nanmedian(x)) if np.isfinite(x).any() else float("nan"))
        res["by_group"][str(k)] = bg
    ok = False
    for pair in ("ecg-eeg", "all-eeg", "all-ecg"):
        a6, a24 = res["paired"]["6.0"][pair], res["paired"]["24.0"][pair]
        lat_ok = all(abs(x["median_paired_diff_s"]) >= 5 and x["ci"] and (x["ci"][0] > 0 or x["ci"][1] < 0) for x in (a6, a24))
        w_ok = any(abs(x["within30_diff"]) >= 0.05 and x["within30_ci"] and (x["within30_ci"][0] > 0 or x["within30_ci"][1] < 0) for x in (a6, a24))
        ok = ok or lat_ok or w_ok
    res["decision"] = dict(decision="GO" if ok else "NO-GO", criteria=dict(any_pair_passes=ok))
    return res


# ============================================================================ Idea 2
COMPARISONS = (("ecg", "eeg", 6.0, "H1 (stage 4): heart rate vs EEG at 6/24 h"),
               ("all", "eeg", 24.0, "M1 (stage 3): multimodal gain at 24/24 h"),
               ("all", "ecg", 24.0, "all vs heart rate at 24/24 h"),
               ("all", "eeg", 6.0, "multimodal gain at 6/24 h"))


def _deltas(tabs, ss, hours_of):
    out = []
    for a, b, k, _ in COMPARISONS:
        out.append(E.sens(tabs[a], ss, hours_of, k)["all"] - E.sens(tabs[b], ss, hours_of, k)["all"])
    return np.array(out)


def insample_tabs(REC, subs, keys, tag=""):
    tabs = {}
    for d in keys:
        Cs, _ = C.insample_candidates(REC, tag + d, subs)
        tabs[d] = C.event_tables(Cs, subs)
    return tabs


def run_idea2(REC, S, subs, ev, cache_dir, n_draw=1000, n_seed=2, n_split=2, smoke=False):
    res = {"rules": RULES["Idea 2"]}
    hours_of = {s: REC[s]["hours"] for s in subs}
    base = insample_tabs(REC, subs, ("eeg", "ecg", "all"))
    d96 = _deltas(base, subs, hours_of)
    res["full96"] = {c[3]: float(v) for c, v in zip(COMPARISONS, d96)}
    rng = np.random.default_rng(SEED + 61)
    nsz = {s: len(REC[s]["sz"]) for s in subs}
    dens = {s: nsz[s] / REC[s]["hours"] for s in subs}
    rules = {}
    res["cohort_sizes"] = {}
    for size in (25, 48):
        eff = size if len(subs) > size else max(2, len(subs) * size // 96)     # smaller only in dry runs
        res["cohort_sizes"][f"random{size}"] = eff
        D = np.array([_deltas(base, list(rng.choice(subs, eff, replace=False)), hours_of) for _ in range(n_draw)])
        rules[f"random{size}"] = D
    fixed = {"pilot25": [s for s in E.PILOT if s in subs], "top25_density": sorted(subs, key=lambda s: -dens[s])[:25],
             "top25_count": sorted(subs, key=lambda s: -nsz[s])[:25], "bottom25_density": sorted(subs, key=lambda s: dens[s])[:25],
             "min3_seizures": [s for s in subs if nsz[s] >= 3]}
    res["cohorts"] = {}
    for name, D in rules.items():
        res["cohorts"][name] = {c[3]: dict(reversal_p=float(np.mean(np.sign(D[:, i]) != np.sign(d96[i]))), sd=float(D[:, i].std()),
                                           q05=float(np.percentile(D[:, i], 5)), q95=float(np.percentile(D[:, i], 95)))
                                for i, c in enumerate(COMPARISONS)}
    for name, ss in fixed.items():
        if len(ss) < 5:
            continue
        dd = _deltas(base, ss, hours_of)
        res["cohorts"][name] = {c[3]: dict(delta=float(v), reversed=bool(np.sign(v) != np.sign(d96[i])), n=len(ss))
                                for i, (c, v) in enumerate(zip(COMPARISONS, dd))}
    # ---- seeds and fold splits (refits; scores from the context cache)
    fm0 = C.fold_map(subs, 0)
    seed_d, split_d = [d96], [d96]
    for j in range(1, n_seed + 1):
        M = C.fit_fold_models(S, fm0, seed=SEED + j)
        C.score_patients(subs, REC, M, fm0, ev, cache_dir, tag=f"s{j}_")
        seed_d.append(_deltas(insample_tabs(REC, subs, ("eeg", "ecg", "all"), f"s{j}_"), subs, hours_of))
        for s in subs:
            for d in ("eeg", "ecg", "all"):
                REC[s].pop(f"s{j}_{d}", None)
    for j in range(1, n_split + 1):
        fm = C.fold_map(subs, j)
        M = C.fit_fold_models(S, fm)
        C.score_patients(subs, REC, M, fm, ev, cache_dir, tag=f"f{j}_")
        split_d.append(_deltas(insample_tabs(REC, subs, ("eeg", "ecg", "all"), f"f{j}_"), subs, hours_of))
        for s in subs:
            for d in ("eeg", "ecg", "all"):
                REC[s].pop(f"f{j}_{d}", None)
    seed_d, split_d = np.array(seed_d), np.array(split_d)
    res["seeds"] = {c[3]: dict(values=seed_d[:, i].tolist(), sd=float(seed_d[:, i].std(ddof=1)) if len(seed_d) > 1 else 0.0)
                    for i, c in enumerate(COMPARISONS)}
    res["splits"] = {c[3]: dict(values=split_d[:, i].tolist(), sd=float(split_d[:, i].std(ddof=1)) if len(split_d) > 1 else 0.0)
                     for i, c in enumerate(COMPARISONS)}
    a_any, ab_any, all_small = False, False, True
    for c in COMPARISONS:
        rp = res["cohorts"]["random25"][c[3]]["reversal_p"]
        sd_c = res["cohorts"]["random25"][c[3]]["sd"]
        sd_o = max(res["seeds"][c[3]]["sd"], res["splits"][c[3]]["sd"], 1e-9)
        a = rp >= 0.20
        a_any |= a
        ab_any |= a and sd_c >= 2 * sd_o
        all_small &= rp < 0.05
    d = "GO" if ab_any else ("NO-GO" if all_small else "CONDITIONAL GO")
    res["decision"] = dict(decision=d, criteria=dict(a=a_any, a_and_b=ab_any, all_reversal_below_0_05=all_small))
    return res


# ============================================================================ driver
def run_r1(subs_spec, out_dir, ev, cache_dir, ideas=("1", "9", "3", "7", "2"), smoke=False):
    """Run Researcher 1's experiments; each idea is isolated (an error is recorded, the others continue)."""
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_boot = 200 if smoke else 2000
    B = 60 if smoke else 250
    info, subs = E.integrity(E.patient_set(subs_spec))
    subs = C.guard(subs)
    fmap = C.fold_map(subs)
    R = dict(engine=ENGINE_R1, env=C.env6(extra=("stage6_r1.py",)), integrity=info, n_patients=len(subs), smoke=smoke,
             rules=RULES, results={}, errors={})
    gate = None
    if "1" in ideas:
        with C.timer("idea1_planted"):
            try:
                gate = run_planted(n_pat=40 if smoke else 96, B=60 if smoke else 200)
            except Exception:  # noqa: BLE001
                R["errors"]["Idea 1 planted"] = traceback.format_exc()
        R["results"]["Idea 1 planted (E5)"] = gate
    with C.timer("sample_and_cache"):
        S, REC = C.build_sample(subs, ev, cache_dir)
    with C.timer("fit_base"):
        M = C.fit_fold_models(S, fmap)
    with C.timer("score_base"):
        C.score_patients(subs, REC, M, fmap, ev, cache_dir)
    R["fingerprint_all"] = C.fingerprint(REC, subs, "all")
    C.log("fingerprint(all) =", R["fingerprint_all"], "(compare with Researcher 2's notebook)")
    del M
    main = None
    if "1" in ideas:
        try:
            with C.timer("idea1"):
                if gate is not None and not gate.get("gate_pass"):
                    C.log("Idea 1 planted gate FAILED: real-data experiments still run for the record, decision forced NO-GO")
                r1 = run_idea1(REC, subs, fmap, n_boot=n_boot, B=B, smoke=smoke, gate=gate)
            main = r1.pop("_main")
            R["results"]["Idea 1"] = r1
        except Exception:  # noqa: BLE001
            R["errors"]["Idea 1"] = traceback.format_exc()
    if "9" in ideas:
        try:
            with C.timer("idea9"):
                R["results"]["Idea 9"] = run_idea9(REC, subs, fmap, main["C"] if main else None, main["CT"] if main else None, n_boot=n_boot)
        except Exception:  # noqa: BLE001
            R["errors"]["Idea 9"] = traceback.format_exc()
    if "3" in ideas:
        try:
            with C.timer("idea3"):
                if main is None:
                    raise RuntimeError("Idea 3 needs Idea 1's calibrated thresholds; Idea 1 did not run")
                R["results"]["Idea 3"] = run_idea3(REC, main, n_boot=100 if smoke else 500, n_perm=100 if smoke else 500)
        except Exception:  # noqa: BLE001
            R["errors"]["Idea 3"] = traceback.format_exc()
    if "7" in ideas:
        try:
            with C.timer("idea7"):
                cb = {}
                for d in ("eeg", "ecg", "all"):
                    if d == "all" and main is not None:
                        cb[d] = (main["C"], main["CT"])
                    else:
                        Cs, CT, _ = fcands(REC, d, subs, fmap)
                        cb[d] = (Cs, CT)
                R["results"]["Idea 7"] = run_idea7(REC, subs, fmap, cb, n_boot=n_boot)
        except Exception:  # noqa: BLE001
            R["errors"]["Idea 7"] = traceback.format_exc()
    if "2" in ideas:
        try:
            with C.timer("idea2"):
                R["results"]["Idea 2"] = run_idea2(REC, S, subs, ev, cache_dir, n_draw=200 if smoke else 1000,
                                                   n_seed=1 if smoke else 2, n_split=1 if smoke else 2, smoke=smoke)
        except Exception:  # noqa: BLE001
            R["errors"]["Idea 2"] = traceback.format_exc()
    R["timing_min"] = {k: round(v / 60, 2) for k, v in C.TIMES.items()}
    R["runtime_min"] = (time.time() - t0) / 60
    R["peak_rss_gb"] = C.peak_rss_gb()
    tag = "_smoke" if smoke else ""
    C.jdump(_strip(R), out / f"s6_R1_results{tag}.json")
    write_report_r1(R, out / f"s6_R1_decisions{tag}.md")
    return R, REC


def _strip(x):
    """Remove callables and large per-patient arrays before writing JSON."""
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if not callable(v) and k not in ("det", "C", "CT")}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def write_report_r1(R, path):
    tag = " (SMOKE RUN, not a result)" if R["smoke"] else ""
    L = [f"# Stage 6, Researcher 1: GO/NO-GO report{tag}", "",
         f"{R['n_patients']} training patients, held-out-patient folds, seed {SEED}. {ENGINE_R1}. "
         f"Runtime {R['runtime_min']:.0f} min, peak RAM {R['peak_rss_gb']:.1f} GB. Fingerprint(all) `{R.get('fingerprint_all')}`.", ""]
    res = R["results"]
    rows = []
    for idea in ("Idea 1", "Idea 9", "Idea 3", "Idea 7", "Idea 2"):
        if idea in R["errors"]:
            rows.append([idea, "**not completed** (error, see JSON)", "-"])
        elif idea in res and res[idea] and "decision" in res[idea]:
            dd = res[idea]["decision"]
            rows.append([idea, f"**{dd['decision']}**", ", ".join(f"{k}={v}" for k, v in dd.get("criteria", {}).items())])
    L += [C.md_table(["Idea", "Decision (pre-registered rule)", "Criteria"], rows), ""]
    g = res.get("Idea 1 planted (E5)")
    if g:
        L += ["## Idea 1: planted gate (E5)", "", C.md_table(["Scenario", "EVT true-rate compliance by k", "B2"],
              [[n, ", ".join(f"{k}: {v:.2f}" for k, v in g[n]["EVT"].items()), ", ".join(f"{k}: {v:.2f}" for k, v in g[n]["B2"].items())]
               for n in g if isinstance(g[n], dict) and "EVT" in g[n]]), "", f"Gate pass: **{g.get('gate_pass')}** {g.get('gate_detail')}", ""]
    r1 = res.get("Idea 1")
    if r1:
        L += ["## Idea 1: compliance and sensitivity (detector all, T_c = 24 h)", "",
              f"Patients with < 48 h of wear (not evaluable): {len(r1['excluded_short'])}.", ""]
        hdr = ["Method"] + [f"k={k}: comp raw / count / Se_pw" for k in C.FA_K]
        L.append(C.md_table(hdr, [[m] + [f"{r1['E2_E3'][m][str(k)]['comp_raw']:.2f} / {r1['E2_E3'][m][str(k)]['comp_count']:.2f} / "
                                         f"{r1['E2_E3'][m][str(k)]['se_pw']:.2f}" for k in C.FA_K] for m in r1["E2_E3"]]))
        L += ["", "EVT@0.1 minus B0 (raw compliance; patient-bootstrap 95 % interval): " +
              "; ".join(f"k={k}: {r1['E2_E3']['EVT@0.1'][str(k)]['diff']['comp_raw']:+.2f} ({C.fci(r1['E2_E3']['EVT@0.1'][str(k)]['diff_ci']['comp_raw'])})"
                        for k in C.FA_K), "",
              "EVT@0.1 minus B3 (patient-weighted sensitivity): " +
              "; ".join(f"k={k}: {r1['vs_B3'][str(k)]['diff']['se_pw']:+.3f} ({C.fci(r1['vs_B3'][str(k)]['diff_ci']['se_pw'])})" for k in C.FA_K), "",
              "Rate calibration (KS p of predictive p-values): " + ", ".join(f"k={k}: {v['ks_p']:.3f}" for k, v in r1["rate_calibration"].items()), "",
              "E1 burden under B0 (held-out pooled cutoff), detector all: " +
              "; ".join(f"k={k}: over budget {v['heldout']['over_budget']:.2f}, median {v['heldout']['median']:.1f}, p90 {v['heldout']['p90']:.1f}, max {v['heldout']['max']:.1f}"
                        for k, v in r1["E1_burden"]["all"].items()), ""]
    for idea in ("Idea 9", "Idea 3", "Idea 7", "Idea 2"):
        if idea in res and res[idea]:
            L += [f"## {idea}", "", "Rules: " + " ".join(RULES[idea]), "", "```", _short(res[idea]), "```", ""]
    if R["errors"]:
        L += ["## Errors", ""] + [f"- {k}: `{v.strip().splitlines()[-1]}`" for k, v in R["errors"].items()]
    L += ["", "Timing (min): " + ", ".join(f"{k} {v}" for k, v in R["timing_min"].items())]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def _short(d, depth=0):
    import json
    keep = {k: v for k, v in d.items() if k not in ("rules", "per_patient", "patients", "by_group")} if isinstance(d, dict) else d
    s = json.dumps(_strip(keep), indent=1, default=C._json_default)
    return s if len(s) < 6000 else s[:6000] + "\n... (truncated; full values in the JSON)"
