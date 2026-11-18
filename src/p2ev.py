"""Proposal 2, annotation-only part: patient rate (M0), drift (M1), post-seizure kernel (M2).

Needs only data/index/events_all.csv and data/index/runs.csv, training split only (sub-001..096).
All models are causal: the prediction for a 1-minute bin uses only earlier bins of the same patient.

Units: time in hours, rates per hour. A bin is [60m, 60m+60) s of a run (the last bin of a run may be
shorter; its true length is used as exposure).

Model family (log link, everything multiplicative):
    lambda = base * exp(F(tau) @ c) * exp(G @ w)
    base   = r                          (S0, one population rate)
           = (a + N_before)/(b + T_before)   (M0.., gamma-Poisson posterior mean, updates causally)
    F(tau) = [1 - exp(-tau/S_j)], S_j in DRIFT_S hours   (smooth, f(0)=0, saturating)
    G      = [sum_i exp(-(t - t_i)/T_k)], T_k in TK hours, over that patient's earlier onsets
             variant "a": only onsets earlier in the SAME run (hard rule 4)
             variant "b": zero-gap sensitivity, runs treated as back to back in run-number order
P(onset in bin) = 1 - exp(-lambda * dt).  Two onsets in one bin count as one event.

NOTE: the proposal writes the kernel as an ADDITIVE term outside the exponential. With weights free
in sign that can make the intensity negative when the kernel dips, so this pilot keeps the kernel
inside the exponent (a multiplicative hazard ratio).
"""
import csv
import math
import os

import numpy as np
from scipy.optimize import minimize

from folds import FOLD, TRAIN_SUBS, SEED

TK = np.array([10.0 / 60.0, 1.0, 4.0, 12.0, 48.0])      # kernel time constants, hours
DRIFT_S = np.array([6.0, 24.0, 72.0, 240.0])             # drift time constants, hours
RIDGE = 0.1          # light ridge on drift and kernel weights: 0.5*RIDGE*sum(beta^2), in nats
ETA_CAP = 3.0        # numerical guard: expected onsets per bin capped at e^3 (P(onset) ~ 1)
LN2 = math.log(2.0)
N_BOOT = 2000

MODELS = {
    "S0":   dict(base="const", drift=False, kern=None),
    "M0":   dict(base="pat",   drift=False, kern=None),
    "M1":   dict(base="pat",   drift=True,  kern=None),
    "M2a":  dict(base="pat",   drift=True,  kern="a"),
    "M2b":  dict(base="pat",   drift=True,  kern="b"),
    "M2ka": dict(base="pat",   drift=False, kern="a"),
    "M2kb": dict(base="pat",   drift=False, kern="b"),
    # POST-HOC (added after seeing the pre-specified result; exploratory only): kernel of the time
    # since the most recent seizure only, so hazard ratios of several recent seizures do not multiply.
    "L2ka": dict(base="pat",   drift=False, kern="La"),
    "L2kb": dict(base="pat",   drift=False, kern="Lb"),
}
ORDER = ["S0", "M0", "M1", "M2a", "M2b", "M2ka", "M2kb"]          # pre-specified
POSTHOC = ["L2ka", "L2kb"]


# ----------------------------------------------------------------------------- data
def load_index(root):
    """Read runs and seizure onsets for the TRAINING split only.

    Rows of test-split patients are skipped while parsing and never stored (hard rule 1).
    Returns runs: list of (sub, run, dur_s) sorted; sz: list of (sub, run, onset_s, dur_s, type).
    """
    keep = set(TRAIN_SUBS)
    runs, sz = [], []
    with open(os.path.join(root, "data", "index", "runs.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r["sub"] in keep:
                runs.append((r["sub"], int(r["run"]), float(r["rec_dur"])))
    with open(os.path.join(root, "data", "index", "events_all.csv"), newline="") as f:
        for r in csv.DictReader(f):
            if r["sub"] in keep and r["eventType"].startswith("sz"):
                sz.append((r["sub"], int(r["run"]), float(r["onset"]), float(r["duration"]), r["eventType"]))
    runs.sort()
    sz.sort()
    return runs, sz


def build_grid(runs, sz_real):
    """1-minute bin grid over the real exposure. One entry per bin, patients and runs in order.

    at_risk is False for bins lying wholly inside an ongoing REAL seizure (unless the bin itself
    holds an onset). The grid (and at_risk) is reused unchanged for simulations.
    """
    subs = sorted({r[0] for r in runs})
    pidx = {s: i for i, s in enumerate(subs)}
    szmap = {}
    for s, r, on, du, _ in sz_real:
        szmap.setdefault((s, r), []).append((on, du))
    pid, run, m, t0, blen, tabs, first = [], [], [], [], [], [], []
    run_key = {}            # (pid, run) -> (first bin index, n bins, cumulative offset s)
    cum = {}
    nbin = 0
    for s, r, dur in runs:
        p = pidx[s]
        off = cum.get(p, 0.0)
        nb = int(math.ceil(dur / 60.0))
        st = 60.0 * np.arange(nb)
        ln = np.minimum(60.0, dur - st)
        pid.append(np.full(nb, p)); run.append(np.full(nb, r)); m.append(np.arange(nb))
        t0.append(st); blen.append(ln); tabs.append(off + st)
        f = np.zeros(nb, bool); f[0] = True; first.append(f)
        run_key[(p, r)] = (nbin, nb, off)
        nbin += nb
        cum[p] = off + dur
    g = dict(subs=subs, pidx=pidx, run_key=run_key,
             pid=np.concatenate(pid), run=np.concatenate(run), m=np.concatenate(m),
             t0=np.concatenate(t0), blen=np.concatenate(blen), tabs=np.concatenate(tabs),
             first=np.concatenate(first))
    g["mid_abs"] = g["tabs"] + 0.5 * g["blen"]            # zero-gap patient clock at bin centre, s
    g["tau_h"] = g["tabs"] / 3600.0                       # recorded hours before this bin
    g["dt_h"] = g["blen"] / 3600.0
    g["fold"] = np.array([FOLD[s] for s in subs])[g["pid"]]
    g["pfold"] = np.array([FOLD[s] for s in subs])
    g["rec_h"] = np.array([cum[i] / 3600.0 for i in range(len(subs))])
    # at-risk mask from the real seizures
    at = np.ones(nbin, bool)
    n_inside = 0
    for (s, r), lst in szmap.items():
        i0, nb, _ = run_key[(pidx[s], r)]
        onbins = {int(on // 60) for on, _ in lst}
        for on, du in lst:
            lo = int(math.ceil(on / 60.0)); hi = int(math.floor((on + du) / 60.0))  # bins lo..hi-1 wholly inside
            for b in range(lo, min(hi, nb)):
                if b not in onbins and at[i0 + b]:
                    at[i0 + b] = False; n_inside += 1
    g["at_risk"] = at
    g["n_dropped"] = n_inside
    # patient slices (bins of a patient are contiguous)
    P = len(subs)
    starts = np.searchsorted(g["pid"], np.arange(P)); ends = np.searchsorted(g["pid"], np.arange(P), side="right")
    g["pslice"] = [(int(a), int(b)) for a, b in zip(starts, ends)]
    g["F"] = 1.0 - np.exp(-g["tau_h"][:, None] / DRIFT_S[None, :])
    return g


def onsets_to_arrays(grid, sz):
    """sz: iterable of (sub, run, onset_s, ...). Returns global bin index and zero-gap onset time (s)."""
    bi, ta = [], []
    for row in sz:
        s, r, on = row[0], row[1], row[2]
        i0, nb, off = grid["run_key"][(grid["pidx"][s], r)]
        b = min(int(on // 60), nb - 1)
        bi.append(i0 + b); ta.append(off + on)
    return np.array(bi, int), np.array(ta, float)


def build_data(grid, on_bin, on_tabs, last=False):
    """Causal covariates for every at-risk bin given onsets (global bin index, zero-gap time in s).

    last=True also builds La/Lb: the same exponentials but of the time since the MOST RECENT earlier
    onset only (no summation over onsets). Used by the post-hoc L2k* models.
    """
    n = len(grid["pid"])
    n_on = np.bincount(on_bin, minlength=n).astype(float)
    y = (n_on > 0).astype(float)
    Nb = np.zeros(n)
    Ga = np.zeros((n, len(TK))); Gb = np.zeros((n, len(TK)))
    if last:
        La = np.zeros((n, len(TK))); Lb = np.zeros((n, len(TK)))
    order = np.argsort(on_bin, kind="stable")
    ob = on_bin[order]; ot = on_tabs[order]
    op = grid["pid"][ob]; orun = grid["run"][ob]
    for p, (a, b) in enumerate(grid["pslice"]):
        c = np.cumsum(n_on[a:b]); Nb[a:b] = c - n_on[a:b]          # onsets in earlier bins only
        sel = op == p
        if not sel.any():
            continue
        tb = ob[sel]; tt = ot[sel]; tr = orun[sel]
        idx = np.arange(a, b)
        lo = int(tb.min()) + 1                                       # nothing before the first onset bin
        idx = idx[idx >= lo]
        if idx.size == 0:
            continue
        earlier = tb[None, :] < idx[:, None]
        lag_h = (grid["mid_abs"][idx][:, None] - tt[None, :]) / 3600.0
        same = grid["run"][idx][:, None] == tr[None, :]
        for k, T in enumerate(TK):
            e = np.where(earlier, np.exp(-np.maximum(lag_h, 0.0) / T), 0.0)
            Gb[idx, k] = e.sum(1)
            Ga[idx, k] = (e * same).sum(1)
        if last:
            lb = np.where(earlier, lag_h, np.inf).min(1)
            la = np.where(earlier & same, lag_h, np.inf).min(1)
            Lb[idx] = np.exp(-lb[:, None] / TK[None, :])
            La[idx] = np.exp(-la[:, None] / TK[None, :])
    at = grid["at_risk"]
    D = dict(pid=grid["pid"][at], fold=grid["fold"][at], y=y[at], n_on=n_on[at], N=Nb[at],
             T=grid["tau_h"][at], dt=grid["dt_h"][at], F=grid["F"][at], Ga=Ga[at], Gb=Gb[at],
             P=len(grid["subs"]))
    if last:
        D["La"] = La[at]; D["Lb"] = Lb[at]
    D["lost_events"] = float(y[~at].sum())
    return D


# ----------------------------------------------------------------------------- model
def _design(spec, D, idx):
    cols = []
    if spec["drift"]:
        cols.append(D["F"][idx])
    if spec["kern"]:
        cols.append(D[{"a": "Ga", "b": "Gb", "La": "La", "Lb": "Lb"}[spec["kern"]]][idx])
    return np.hstack(cols) if cols else np.zeros((int(np.sum(idx)) if idx.dtype == bool else len(idx), 0))


def n_par(spec):
    return (1 if spec["base"] == "const" else 2) + (len(DRIFT_S) if spec["drift"] else 0) + (len(TK) if spec["kern"] else 0)


def unpack(spec, theta):
    """theta -> dict(a, b or rate, c (drift), w (kernel))."""
    out = {}
    i = 0
    if spec["base"] == "const":
        out["rate"] = float(np.exp(theta[0])); i = 1
    else:
        out["a"] = float(np.exp(theta[0])); out["b"] = float(np.exp(theta[1])); i = 2
    if spec["drift"]:
        out["c"] = [float(v) for v in theta[i:i + len(DRIFT_S)]]; i += len(DRIFT_S)
    if spec["kern"]:
        out["w"] = [float(v) for v in theta[i:i + len(TK)]]
    return out


def _eta(spec, theta, X, N, T):
    if spec["base"] == "const":
        eta0 = np.full(len(N), theta[0]); nb = 1
    else:
        a, b = math.exp(theta[0]), math.exp(theta[1])
        eta0 = np.log(a + N) - np.log(b + T); nb = 2
    eta = eta0 + (X @ theta[nb:] if X.shape[1] else 0.0)
    return eta, nb


def bin_loglik(spec, theta, D, idx):
    """Per-bin log-likelihood (nats) and rate (per hour) for bins idx."""
    X = _design(spec, D, idx)
    eta, _ = _eta(spec, theta, X, D["N"][idx], D["T"][idx])
    dt = D["dt"][idx]
    eta = np.minimum(eta, ETA_CAP - np.log(dt))          # same cap as in the fit (mu <= e^ETA_CAP)
    lam = np.exp(eta)
    mu = lam * dt
    y = D["y"][idx]
    ll = np.where(y > 0, np.log(-np.expm1(-mu)), -mu)
    return ll, lam


def fit(spec, D, idx, theta0=None, fixed_beta=None):
    """Maximum (lightly penalised) likelihood. Returns theta, info."""
    X = _design(spec, D, idx)
    N = D["N"][idx]; T = D["T"][idx]; dt = D["dt"][idx]; y = D["y"][idx]
    ev = np.flatnonzero(y > 0)
    nev = max(float(y.sum()), 1.0)
    pat = spec["base"] == "pat"
    nb = 2 if pat else 1
    XT = np.ascontiguousarray(X.T)
    ldt = np.log(dt)
    if theta0 is None:
        rate = nev / dt.sum()
        theta0 = np.zeros(n_par(spec))
        if spec["base"] == "const":
            theta0[0] = math.log(rate)
        else:
            theta0[0] = 0.0; theta0[1] = math.log(1.0 / rate)

    def obj(th):
        # log-lik = sum_all(-mu) + sum_events[log(1-exp(-mu)) + mu];  gm = d ll / d eta
        if pat:
            a, b = math.exp(th[0]), math.exp(th[1])
            aN = a + N; bT = b + T
            eta = np.log(aN / bT)
        else:
            eta = np.full(len(N), th[0])
        beta = th[nb:]
        if beta.size:
            eta += beta @ XT
        eta += ldt
        np.minimum(eta, ETA_CAP, out=eta)
        mu = np.exp(eta)
        me = mu[ev]
        ll = -mu.sum() + (np.log(-np.expm1(-me)) + me).sum()
        gm = -mu
        gm[ev] += me / np.expm1(me) + me
        g = np.empty_like(th)
        if pat:
            g[0] = a * (gm / aN).sum()
            g[1] = -b * (gm / bT).sum()
        else:
            g[0] = gm.sum()
        if beta.size:
            g[nb:] = XT @ gm - RIDGE * beta
        pen = 0.5 * RIDGE * float(beta @ beta)
        return -(ll - pen) / nev, -g / nev

    if fixed_beta is not None:                      # drift/kernel weights held at given values, fit a, b only
        fb = np.asarray(fixed_beta, float)

        def obj2(t2):
            f, g = obj(np.concatenate([t2, fb]))
            return f, g[:nb]
        res = minimize(obj2, theta0[:nb], jac=True, method="L-BFGS-B",
                       options=dict(maxiter=3000, maxfun=6000, ftol=1e-12, gtol=1e-7, maxcor=20))
        x = np.concatenate([res.x, fb])
    else:
        res = minimize(obj, theta0, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=3000, maxfun=6000, ftol=1e-12, gtol=1e-7, maxcor=20))
        x = res.x
    f, g = obj(x)
    return x, dict(nll=float(f * nev), gmax=float(np.abs(g).max() * nev), nit=int(res.nit), ok=bool(res.success))


def init_from(spec, th_m0):
    th = np.zeros(n_par(spec))
    th[:2] = th_m0[:2]
    return th


def cv_fit(D, models=ORDER, n_folds=5):
    """5 patient-fold cross-validation. Returns held-out per-bin ll and rate per model, fold parameters."""
    n = len(D["y"])
    ll = {m: np.zeros(n) for m in models}
    lam = {m: np.zeros(n) for m in models}
    par = {m: [] for m in models}
    info = {m: [] for m in models}
    for k in range(n_folds):
        tr = D["fold"] != k; te = D["fold"] == k
        th_m0 = None
        for m in models:
            spec = MODELS[m]
            t0 = None
            if spec["base"] == "pat" and m != "M0" and th_m0 is not None:
                t0 = init_from(spec, th_m0)
            th, inf = fit(spec, D, tr, t0)
            if m == "M0":
                th_m0 = th
            l, r = bin_loglik(spec, th, D, te)
            ll[m][te] = l; lam[m][te] = r
            par[m].append(th); info[m].append(inf)
    return ll, lam, par, info


def cv_fixed(D, spec, beta, n_folds=5):
    """Held-out per-bin ll of `spec` with drift/kernel weights fixed at `beta` (a, b fitted per training fold)."""
    ll = np.zeros(len(D["y"]))
    for k in range(n_folds):
        tr = D["fold"] != k; te = D["fold"] == k
        th, _ = fit(spec, D, tr, None, fixed_beta=beta)
        ll[te] = bin_loglik(spec, th, D, te)[0]
    return ll


def subset_data(D, mask):
    out = {k: (v[mask] if isinstance(v, np.ndarray) and v.shape[:1] == mask.shape else v) for k, v in D.items()}
    return out


def full_fit(D, models=ORDER, mask=None):
    idx = np.ones(len(D["y"]), bool) if mask is None else mask
    out, th_m0 = {}, None
    for m in models:
        spec = MODELS[m]
        t0 = init_from(spec, th_m0) if (spec["base"] == "pat" and m != "M0" and th_m0 is not None) else None
        th, inf = fit(spec, D, idx, t0)
        if m == "M0":
            th_m0 = th
        out[m] = (th, inf)
    return out


# ----------------------------------------------------------------------------- evaluation
def per_patient(D, ll):
    P = D["P"]
    return {m: np.bincount(D["pid"], weights=v, minlength=P) for m, v in ll.items()}


def boot_idx(P, n_boot=N_BOOT, seed=SEED):
    return np.random.default_rng(seed).integers(0, P, size=(n_boot, P))


def _ci(v):
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def gain_stats(d, nev, pfold, bidx):
    """d: per-patient held-out log-lik difference (nats), nev: per-patient event bins.

    pooled      = sum(d)/sum(nev)                              bits per seizure
    equal       = mean over patients with >=1 seizure of d_p/nev_p
    drop5       = pooled, the five highest-count patients removed from scoring
    """
    P = len(d)
    out = {}
    pooled = d.sum() / nev.sum() / LN2
    bs = d[bidx].sum(1) / np.maximum(nev[bidx].sum(1), 1e-9) / LN2
    out["pooled"] = float(pooled); out["pooled_ci"] = _ci(bs)
    out["total_bits"] = float(d.sum() / LN2)
    has = nev > 0
    r = np.where(has, d / np.maximum(nev, 1.0), np.nan) / LN2
    rb = r[bidx]
    out["equal"] = float(np.nanmean(r)); out["equal_ci"] = _ci(np.nanmean(rb, 1))
    out["frac_pat_pos"] = float(np.mean(r[has] > 0))
    top = np.argsort(-nev, kind="stable")[:5]
    keep = np.ones(P, bool); keep[top] = False
    dk, nk = d[keep], nev[keep]
    bi2 = np.random.default_rng(SEED + 1).integers(0, keep.sum(), size=(bidx.shape[0], int(keep.sum())))
    out["drop5"] = float(dk.sum() / nk.sum() / LN2)
    out["drop5_ci"] = _ci(dk[bi2].sum(1) / np.maximum(nk[bi2].sum(1), 1e-9) / LN2)
    out["by_fold"] = [float(d[pfold == k].sum() / max(nev[pfold == k].sum(), 1e-9) / LN2) for k in range(5)]
    return out


def summarise(D, ll, pfold, bidx, pairs=None):
    llp = per_patient(D, ll)
    nev = np.bincount(D["pid"], weights=D["y"], minlength=D["P"])
    if pairs is None:
        pairs = ([("M0", "S0")] if "S0" in ll else []) + [(m, "M0") for m in ll if m not in ("S0", "M0")] + \
                [(m, r) for m, r in (("M2a", "M1"), ("M2b", "M1")) if m in ll]
    out = {}
    for m, ref in pairs:
        out[f"{m}_vs_{ref}"] = gain_stats(llp[m] - llp[ref], nev, pfold, bidx)
    return out, llp, nev


def capture_top(lam, dt, y, frac=0.10, group=None):
    """Fraction of event bins inside the top `frac` of exposure ranked by rate (ties split evenly).

    group=None: pooled ranking over all bins. group=array: ranking within each group (patient),
    events summed over groups.
    """
    def one(l, d, yy):
        o = np.argsort(-l, kind="stable")
        l, d, yy = l[o], d[o], yy[o]
        budget = frac * d.sum()
        # tie blocks
        brk = np.flatnonzero(np.diff(l) != 0) + 1
        st = np.concatenate([[0], brk]); en = np.concatenate([brk, [len(l)]])
        cd = np.concatenate([[0.0], np.cumsum(d)]); cy = np.concatenate([[0.0], np.cumsum(yy)])
        bd = cd[en] - cd[st]; by = cy[en] - cy[st]
        cum_before = cd[st]
        take = np.clip((budget - cum_before) / np.maximum(bd, 1e-300), 0.0, 1.0)
        return float((take * by).sum())
    if group is None:
        return one(lam, dt, y) / max(y.sum(), 1e-9)
    tot = 0.0
    for gval in np.unique(group):
        s = group == gval
        if y[s].sum() > 0:
            tot += one(lam[s], dt[s], y[s])
    return tot / max(y.sum(), 1e-9)


def capture_boot(lam, dt, y, pid, P, bidx, frac=0.10):
    """Patient bootstrap of pooled top-`frac` capture with the risk threshold held fixed."""
    o = np.argsort(-lam, kind="stable")
    cd = np.cumsum(dt[o])
    k = int(np.searchsorted(cd, frac * dt.sum()))
    thr = lam[o][min(k, len(o) - 1)]
    inside = lam > thr
    tie = lam == thr
    rem = frac * dt.sum() - dt[inside].sum()
    wt = inside.astype(float) + tie * (max(rem, 0.0) / max(dt[tie].sum(), 1e-300))
    cap = np.bincount(pid, weights=wt * y, minlength=P); tot = np.bincount(pid, weights=y, minlength=P)
    return _ci(cap[bidx].sum(1) / np.maximum(tot[bidx].sum(1), 1e-9))


def kernel_hr(w, lag_h):
    return np.exp(np.exp(-np.asarray(lag_h)[:, None] / TK[None, :]) @ np.asarray(w))


def drift_hr(c, tau_h):
    return np.exp((1.0 - np.exp(-np.asarray(tau_h)[:, None] / DRIFT_S[None, :])) @ np.asarray(c))


# ----------------------------------------------------------------------------- simulation
def simulate(grid, rng, base="polya", a=1.0, b=10.0, rates=None, c=None, w=None, reset=True, cap=0.5,
             max_events=20000, debug=None):
    """Simulate onsets on the real exposure grid (bins not at risk in the real data stay not at risk).

    base="polya": literal model form, base rate (a+N_before)/(b+T_before).
    base="latent": each patient has a fixed latent rate rates[p].
    c: drift weights (or None), w: kernel weights (or None).
    reset=True: kernel history restarts at each run start (variant a); False: zero-gap (variant b).
    Returns on_bin, on_tabs, n_capped (n_capped = -1 if the process ran away past max_events).
    The cap (P(onset in a bin) <= cap) is a guard against the runaway behaviour of exp-link
    self-excitation; the number of capped bins is reported.
    """
    c = np.zeros(len(DRIFT_S)) if c is None else np.asarray(c, float)
    fd_all = grid["F"] @ c
    n = len(grid["pid"])
    u = rng.random(n); u2 = rng.random(n)
    on_bin, on_t = [], []
    ncap = 0
    if w is None and base == "latent":                    # no history dependence: vectorised
        lam = rates[grid["pid"]] * np.exp(fd_all)
        p = -np.expm1(-lam * grid["dt_h"])
        hit = (u < p) & grid["at_risk"]
        idx = np.flatnonzero(hit)
        return idx, grid["tabs"][idx] + u2[idx] * grid["blen"][idx], 0
    wl = [0.0] * len(TK) if w is None else [float(v) for v in w]
    Ts = [float(t) * 3600.0 for t in TK]
    nk = len(Ts)
    for p_i, (s0, s1) in enumerate(grid["pslice"]):
        mid = grid["mid_abs"][s0:s1].tolist(); first = grid["first"][s0:s1].tolist()
        at = grid["at_risk"][s0:s1].tolist(); tau = grid["tau_h"][s0:s1].tolist()
        dt = grid["dt_h"][s0:s1].tolist(); fd = fd_all[s0:s1].tolist()
        tabs = grid["tabs"][s0:s1].tolist(); bl = grid["blen"][s0:s1].tolist()
        uu = u[s0:s1].tolist(); uu2 = u2[s0:s1].tolist()
        g = [0.0] * nk
        N = 0
        pend = None
        prev = 0.0
        lr = math.log(rates[p_i]) if base == "latent" else 0.0
        active = False
        for j in range(s1 - s0):
            mj = mid[j]
            if reset and first[j]:
                if active:
                    g = [0.0] * nk; active = False
                pend = None
            elif active or pend is not None:
                d = mj - prev
                if active:
                    for k in range(nk):
                        g[k] *= math.exp(-d / Ts[k])
                if pend is not None:
                    for k in range(nk):
                        g[k] += math.exp(-(mj - pend) / Ts[k])
                    active = True
                pend = None
            prev = mj
            if not at[j]:
                continue
            eta = lr if base == "latent" else math.log((a + N) / (b + tau[j]))
            eta += fd[j]
            if active:
                for k in range(nk):
                    eta += wl[k] * g[k]
            pr = 1.0 - math.exp(-math.exp(min(eta, 12.0)) * dt[j])
            if pr > cap:
                pr = cap; ncap += 1
            if uu[j] < pr:
                t_on = tabs[j] + uu2[j] * bl[j]
                on_bin.append(s0 + j); on_t.append(t_on)
                pend = t_on; N += 1
                if debug is not None:
                    debug.append(eta)
                if len(on_bin) > max_events:              # runaway (explosive) process: stop
                    return np.array(on_bin, int), np.array(on_t, float), -1
    return np.array(on_bin, int), np.array(on_t, float), ncap


def draw_rates(grid, rng, a, b, require_event=False, max_try=100000):
    """Gamma(shape=a, rate=b) patient rates. require_event: redraw until the patient would have >=1
    onset on their real exposure (mimics a dataset that only enrols patients who had a seizure)."""
    P = len(grid["subs"])
    r = rng.gamma(a, 1.0 / b, size=P)
    if not require_event:
        return r
    expo = np.array([grid["dt_h"][s0:s1][grid["at_risk"][s0:s1]].sum() for s0, s1 in grid["pslice"]])
    for p in range(P):
        for _ in range(max_try):
            if rng.random() < -math.expm1(-r[p] * expo[p]):     # P(at least one event), approx Poisson
                break
            r[p] = rng.gamma(a, 1.0 / b)
    return r


def simulate_latent_cond(grid, rng, rates, max_try=200):
    """Latent-rate homogeneous onsets, redrawn per patient until >=1 onset (rates from draw_rates(require_event=True))."""
    ob, ot = [], []
    for p, (s0, s1) in enumerate(grid["pslice"]):
        at = grid["at_risk"][s0:s1]; dt = grid["dt_h"][s0:s1]
        pr = -np.expm1(-rates[p] * dt)
        for _ in range(max_try):
            hit = (rng.random(s1 - s0) < pr) & at
            if hit.any():
                break
        idx = np.flatnonzero(hit) + s0
        ob.append(idx); ot.append(grid["tabs"][idx] + rng.random(idx.size) * grid["blen"][idx])
    return np.concatenate(ob), np.concatenate(ot)


def eval_dataset(grid, on_bin, on_tabs, bidx, models=ORDER, want_full=True):
    """CV + summary for one (real or simulated) set of onsets. Compact dict, JSON-safe."""
    D = build_data(grid, on_bin, on_tabs, last=any(m in POSTHOC for m in models))
    ll, lam, par, info = cv_fit(D, models)
    summ, llp, nev = summarise(D, ll, grid["pfold"], bidx)
    out = dict(n_events=float(D["y"].sum()), n_onsets=int(len(on_bin)), gains=summ,
               conv_fail=int(sum(1 for m in models for i in info[m] if not i["ok"])),
               gmax=float(max(i["gmax"] for m in models for i in info[m])))
    if want_full:
        ff = full_fit(D, models)
        out["full"] = {m: unpack(MODELS[m], ff[m][0]) for m in models}
    return out, D, ll, lam, par, info


# ----------------------------------------------------------------------------- simulation replicates
HR_LAGS = np.array([1 / 60, 10 / 60, 0.5, 1.0, 4.0, 12.0, 48.0])     # hours, for compact kernel summaries
DR_TAUS = np.array([12.0, 24.0, 48.0, 96.0, 192.0])                  # hours, for compact drift summaries

# Truths for the recovery check (chosen to be non-explosive; see results/p2ev.md)
REC_TRUTH = {
    # exactly the fitted model form (Polya base), refractory-only kernel so the process is stable
    "recP":  dict(base="polya",  a=0.6, b=10.0, c=[0.0, 0.5, 0.0, 0.0], w=[-2.0, 0.0, 0.0, 0.0, 0.0], reset=False,
                  models=["M0", "M1", "M2b"], true="M2b"),
    # latent gamma patient rate (what a real cohort looks like) + drift + dip-then-rise kernel, zero-gap
    "recL":  dict(base="latent", a=0.6, b=10.0, c=[0.0, 0.5, 0.0, 0.0], w=[-2.0, 0.5, 0.0, 0.0, 0.0], reset=False,
                  models=["M0", "M1", "M2a", "M2b"], true="M2b"),
    # same, history restarts at each run start
    "recLa": dict(base="latent", a=0.6, b=10.0, c=[0.0, 0.5, 0.0, 0.0], w=[-2.0, 0.5, 0.0, 0.0, 0.0], reset=True,
                  models=["M0", "M1", "M2a"], true="M2a"),
    # latent rate + drift + short pure excitation (the shape the real data fit prefers), zero-gap
    "recS":  dict(base="latent", a=0.6, b=10.0, c=[0.0, 0.5, 0.0, 0.0], w=[0.7, 0.0, 0.0, 0.0, 0.0], reset=False,
                  models=["M0", "M1", "M2b", "M2kb"], true="M2b"),
}
NULL_MODELS = {"nullA": ["M0", "M1", "M2a", "M2b", "M2ka", "M2kb"],
               "nullB": ["M0", "M1", "M2a", "M2b"],
               "nullC": ["M0", "M1", "M2a", "M2b"],
               # the SAME simulated datasets as nullA/B/C (same seeds), scored with the post-hoc models
               "nullAL": ["M0", "L2ka", "L2kb"], "nullBL": ["M0", "L2ka", "L2kb"], "nullCL": ["M0", "L2ka", "L2kb"]}
KIND_CODE = {"nullA": 1, "nullB": 2, "nullC": 3, "recP": 4, "recL": 5, "recLa": 6, "recS": 7, "plugA": 8, "plugB": 9,
             "nullAL": 1, "nullBL": 2, "nullCL": 3}

_GRID = {}


def get_grid(root):
    if root not in _GRID:
        runs, sz = load_index(root)
        _GRID[root] = build_grid(runs, sz)
    return _GRID[root]


def _fold_curves(par, m):
    spec = MODELS[m]
    out = {}
    us = [unpack(spec, th) for th in par[m]]
    if spec["kern"]:
        out["hr"] = np.mean([kernel_hr(u["w"], HR_LAGS) for u in us], 0).tolist()
    if spec["drift"]:
        out["dr"] = np.mean([drift_hr(u["c"], DR_TAUS) for u in us], 0).tolist()
    return out


def sim_rep(root, kind, i, a0=None, b0=None, emp_rates=None):
    """One simulated dataset on the real exposure grid, analysed exactly like the real data."""
    grid = get_grid(root)
    rng = np.random.default_rng([SEED, KIND_CODE[kind], i])
    P = len(grid["subs"])
    bidx = boot_idx(P)
    res = dict(kind=kind, rep=i)
    ncap = 0
    if kind in NULL_MODELS:
        models = NULL_MODELS[kind]
        if kind in ("nullA", "nullAL"):      # gamma rates matched to the real M0 fit, no drift, no clustering
            rates = draw_rates(grid, rng, a0, b0)
            ob, ot, _ = simulate(grid, rng, base="latent", rates=rates)
        elif kind in ("nullB", "nullBL"):    # same, but every patient must have >=1 seizure (as in the real cohort)
            rates = draw_rates(grid, rng, a0, b0, require_event=True)
            ob, ot = simulate_latent_cond(grid, rng, rates)
        else:                    # each patient's rate = their real seizures / real recorded hours
            ob, ot, _ = simulate(grid, rng, base="latent", rates=np.asarray(emp_rates, float))
        tr = None
    else:
        tr = REC_TRUTH[kind]
        models = tr["models"]
        rates = draw_rates(grid, rng, tr["a"], tr["b"]) if tr["base"] == "latent" else None
        ob, ot, ncap = simulate(grid, rng, base=tr["base"], a=tr["a"], b=tr["b"], rates=rates,
                                c=tr["c"], w=tr["w"], reset=tr["reset"])
    res["n_onsets"] = int(len(ob)); res["n_capped"] = int(ncap)
    cnt = np.bincount(grid["pid"][ob], minlength=P)
    res["max_patient_count"] = int(cnt.max()); res["n_zero_patients"] = int((cnt == 0).sum())
    if ncap < 0:
        res["runaway"] = True
        return res
    out, D, ll, lam, par, info = eval_dataset(grid, ob, ot, bidx, models=models, want_full=False)
    res.update(n_events=out["n_events"], gains=out["gains"], conv_fail=out["conv_fail"], gmax=out["gmax"])
    res["curves"] = {m: _fold_curves(par, m) for m in models if m != "M0"}
    if tr is not None:
        spec = MODELS[tr["true"]]
        th0 = init_from(spec, par["M0"][0])
        th, inf = fit(spec, D, np.ones(len(D["y"]), bool), th0)
        res["full_true_form"] = unpack(spec, th)
        beta_true = np.concatenate([tr["c"], tr["w"]])
        llf = cv_fixed(D, spec, beta_true)
        nev = np.bincount(D["pid"], weights=D["y"], minlength=P)
        d = np.bincount(D["pid"], weights=llf - ll["M0"], minlength=P)
        res["ref_gain"] = gain_stats(d, nev, grid["pfold"], bidx)       # weights known, only a,b estimated
    return res


def plug_sim(root, kind, i, par):
    """Simulate from the REAL-data full fit (literal model form) only to see whether it is a stable process."""
    grid = get_grid(root)
    rng = np.random.default_rng([SEED, KIND_CODE[kind], i])
    ob, ot, ncap = simulate(grid, rng, base="polya", a=par["a"], b=par["b"], c=par["c"], w=par["w"],
                            reset=(kind == "plugA"))
    cnt = np.bincount(grid["pid"][ob], minlength=len(grid["subs"]))
    return dict(kind=kind, rep=i, n_onsets=int(len(ob)), n_capped=int(ncap), max_patient_count=int(cnt.max()))
