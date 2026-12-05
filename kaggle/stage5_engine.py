"""SeizeIT2 stage 5 engine (STAGE5_SPEC.md + Amendment 1): the gated expert network (Idea C).

Self-contained for Kaggle / Colab next to `stage4_engine.py`, `feats.py` and `folds.py` (no repository, no git):
* run_stage5(spec, out, run=("C1", "C2")): C1 premise test and C2 gated expert network; run=("REF",) evaluates only
  the four single-signal reference experts (local check 1: must reproduce the stage-3 pilot numbers exactly);
* gate model (PyTorch, float64, full-batch L-BFGS) and its numpy twin for scoring.

All data access, the pilot detector pieces and the stage-3/4 evaluation come from stage4_engine (imported as E4).
"""
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage4_engine as E4  # noqa: E402
from stage4_engine import (BLOCKS, COLS, FA_LEVELS, FOLD, FP_PERM, GROUP_COLS, NC, SEED, cands, context,  # noqa: E402
                           ctx_cols, cutoff, det_model, events_table, group_counts, group_masks, integrity, log,
                           md_table, patient_set, prep, sens, sens_tables, tables, thr_quantile, thr_rp1)

warnings.filterwarnings("ignore")
ENGINE5 = "stage5-engine 2026-12-04"
WIN_S = 86400                    # fingerprint window: first 86,400 non-impedance seconds (zero-gap clock)
N_FP = 2 * 2 * NC + 3            # 91 fingerprint numbers
K_SRC, R_DRAWS, SZ_PER_SRC = 10, 3, 3
N_WIN_ROWS = 2000
GATE_MAX_ROWS = 400_000
STATE_NAMES = ["mot10", "mot_dev", "hr_dev", "ll_dev", "bad10", "hrok10", "emg_ok", "rest"]
EXPERTS = {"eeg": ctx_cols(BLOCKS["eeg"]), "hr": ctx_cols(BLOCKS["ecg"]), "mov": ctx_cols(BLOCKS["mov"]),
           "all": list(range(3 * NC))}
REF_KEYS = ["eeg", "hr", "mov", "all"]
EXPERT_KEYS = REF_KEYS + ["clu"]
VARIANTS = {   # name: (experts used, learn a/W, tau fixed, beta fixed, push)
    "G_full": (EXPERT_KEYS, True, None, None, False),
    "G_mod": (REF_KEYS, True, None, None, False),
    "uniform": (EXPERT_KEYS, False, None, None, False),
    "tau0": (EXPERT_KEYS, True, 0.0, None, False),
    "tau1": (EXPERT_KEYS, True, 1.0, None, False),
    "tau4": (EXPERT_KEYS, True, 4.0, None, False),
    "beta0": (EXPERT_KEYS, True, None, 0.0, False),
    "push": (EXPERT_KEYS, True, None, None, True),
}
C2_KEYS = EXPERT_KEYS + list(VARIANTS) + ["stack"]
C2_PAIRS = [("G_full", "all"), ("G_mod", "all"), ("G_full", "G_mod"), ("clu", "all"), ("uniform", "all"),
            ("tau0", "all"), ("tau1", "all"), ("tau4", "all"), ("beta0", "all"), ("push", "all"), ("stack", "all"),
            ("eeg", "all"), ("hr", "all"), ("mov", "all")]
C1_CONDS = ["nearest", "random1", "random2", "random3", "farthest"]


def configure(index_dir, feat_dir):
    E4.configure(index_dir, feat_dir)


def num(s):
    return int(s[4:])


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


def env_info5():
    import importlib.util
    info = {"python": sys.version.split()[0], "engine": E4.ENGINE, "engine5": ENGINE5}
    for m in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "pyarrow", "torch"):
        try:
            info[m] = __import__(m).__version__
        except Exception:  # noqa: BLE001
            info[m] = None
    for name in ("stage4_engine", "stage5_engine", "feats", "folds"):      # wherever each module was loaded from
        try:
            origin = importlib.util.find_spec(name).origin
            info[f"sha256_{name}.py"] = hashlib.sha256(Path(origin).read_bytes()).hexdigest()[:16]
        except Exception:  # noqa: BLE001
            info[f"sha256_{name}.py"] = None
    info["cpus"] = os.cpu_count()
    return info


# ============================================================================ per-patient pieces
def _roll(x, run, n, minp, shift=0):
    s = pd.Series(x).groupby(run, sort=False).rolling(n, min_periods=minp).mean().reset_index(level=0, drop=True).sort_index()
    if shift:
        s = s.groupby(run, sort=False).shift(shift)
    return s.to_numpy(np.float64)


def motion_level(df):
    return np.fmax(df["acc_e"].to_numpy(np.float64), df["acc_c"].to_numpy(np.float64))


def fingerprint(df, impd):
    """91 label-free numbers from the first WIN_S non-impedance seconds; also returns the window's median motion
    level, the window end row and the window mask (non-impedance rows before the end)."""
    ok = ~impd
    cum = np.cumsum(ok)
    end = int(np.searchsorted(cum, WIN_S) + 1) if cum[-1] >= WIN_S else len(df)
    w = np.zeros(len(df), bool)
    w[:end] = True
    w &= ok
    m = motion_level(df)
    mw = m[w]
    if np.isfinite(mw).any():
        med = float(np.nanmedian(mw))
        rest, act = w & (m <= med), w & (m > med)
    else:
        med, rest, act = float("nan"), w, w
    vals = []
    for st in (rest, act):
        for c in COLS:
            v = df[c].to_numpy(np.float64)[st]
            v = v[np.isfinite(v)]
            if len(v):
                q25, q50, q75 = np.percentile(v, [25, 50, 75])
                vals += [q50, q75 - q25]
            else:
                vals += [np.nan, np.nan]
    nw = max(int(w.sum()), 1)
    vals += [np.isfinite(df["hr"].to_numpy(np.float64)[w]).sum() / nw,
             np.isfinite(df["emg"].to_numpy(np.float64)[w]).sum() / nw, np.isfinite(mw).sum() / nw]
    return np.array(vals, np.float64), med, end, w


def state_features(df, X, mot_med):
    """The 8 state features of Amendment 1 (all causal, per run), unstandardised."""
    run = df["run"].to_numpy()
    m = motion_level(df)
    m10 = _roll(m, run, 10, 3)
    base = _roll(m, run, 300, 60, shift=10)
    hr_dev = X[:, 2 * NC + COLS.index("hr")].astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ll_dev = np.nanmean(X[:, [2 * NC + COLS.index("e0_ll"), 2 * NC + COLS.index("e1_ll")]].astype(np.float64), axis=1)
    bad10 = _roll(df["bad_eeg"].to_numpy(np.float64), run, 10, 1)
    hrok10 = _roll(df["hr_ok"].to_numpy(np.float64), run, 10, 1)
    emg_ok = np.isfinite(df["emg"].to_numpy(np.float64)).astype(np.float64)
    rest = np.where(np.isfinite(m10) & np.isfinite(mot_med), (m10 <= mot_med).astype(np.float64), np.nan)
    return np.column_stack([m10, m10 - base, hr_dev, ll_dev, bad10, hrok10, emg_ok, rest]).astype(np.float32)


def zstats(F):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mu, sd = np.nanmean(F, 0), np.nanstd(F, 0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 0), sd, 1.0)
    return mu, sd


def zapply(F, mu, sd):
    z = (np.asarray(F, np.float64) - mu) / sd
    return np.where(np.isfinite(z), z, 0.0)


def fp_dist(a, b):
    return np.linalg.norm(np.asarray(a) - np.asarray(b), axis=-1) / np.sqrt(N_FP)


# ============================================================================ pass 1: samples, fingerprints
def pass1(subs, ev):
    """Detector sample (stage-3/4 rule, same random draws), state features at sample rows, 2,000 fingerprint-window
    rows, fingerprint. The shared rng is used exactly as in stage 4 so the reference experts reproduce stage 3."""
    rng = np.random.default_rng(SEED)
    D = {}
    for s in subs:
        d = prep(s, ev)
        df = d["df"]
        X = context(df)
        pos = d["szm"] & ~d["impd"]
        neg = ~d["near"] & ~d["impd"] & (rng.random(len(pos)) < 0.04)
        take = pos | neg
        fp, med, wend, wmask = fingerprint(df, d["impd"])
        St = state_features(df, X, med)
        szid = df["sz_id"].to_numpy()
        iw = np.flatnonzero(wmask)
        pick = np.sort(np.random.default_rng(SEED + 23 + num(s)).choice(iw, min(N_WIN_ROWS, len(iw)), replace=False)) if len(iw) else iw
        sz_ids = d["sz"]["sz_id"].to_numpy()
        chosen = (np.sort(np.random.default_rng(SEED + num(s)).choice(sz_ids, SZ_PER_SRC, replace=False))
                  if len(sz_ids) >= SZ_PER_SRC else np.array([], int))
        D[s] = dict(X=X[take], y=pos[take], w=d["w"][take], st=St[take], szid=np.where(pos[take], szid[take], -1),
                    Xw=X[pick], stw=St[pick], fp=fp, med=med, wend=wend, n_sz=len(sz_ids), chosen=chosen,
                    hours=d["hours"])
        del d, df, X, St
    return D


def record(d, wend):
    return dict(runs=d["runs"], szm=d["szm"], impd=d["impd"], near=d["near"], sz=d["sz"], hours=d["hours"], wend=wend)


# ============================================================================ evaluation helpers
def event_eval(P, subs, keys, rp1_keys=(), with_cands=False):
    hours = sum(P[s]["hours"] for s in subs)
    nsz = {s: len(P[s]["sz"]) for s in subs}
    thr, tabs, cand = {}, {}, {}
    for k in keys:
        thr[k] = (thr_rp1 if k in rp1_keys else thr_quantile)(P, k, subs, hours, FP_PERM)
        c = {s: cands(P[s][k], P[s]["runs"], P[s]["sz"], thr[k]) for s in subs}
        tabs[k] = tables(c, {s: c[s]["score"] for s in subs}, nsz)
        if with_cands:
            cand[k] = c
    return thr, tabs, cand


def after_window(P, keys):
    """Same records restricted to the hours after each patient's fingerprint window (scores before it set to 0,
    seizures with onset inside it removed and re-indexed)."""
    Q = {}
    for s, r in P.items():
        n, wend = len(r["impd"]), r["wend"]
        if wend >= n:
            continue
        q = dict(r)
        for k in keys:
            a = r[k].copy()
            a[:wend] = 0.0
            q[k] = a
        lo = {run: l for run, l, _ in r["runs"]}
        sz = r["sz"]
        rows = np.array([lo[int(run)] + int(on) for run, on in zip(sz["run"], sz["onset"])]) if len(sz) else np.array([], int)
        keep = rows >= wend if len(sz) else np.zeros(0, bool)
        z = sz[keep].reset_index(drop=True).copy()
        z["sz_id"] = np.arange(len(z))
        q["sz"], q["hours"] = z, (n - wend) / 3600.0
        Q[s] = q
    return Q


def within_auc(r, key):
    from sklearn.metrics import roc_auc_score
    pos = r["szm"] & ~r["impd"]
    neg = ~r["near"] & ~r["impd"]
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    m = pos | neg
    return float(roc_auc_score(pos[m], r[key][m]))


def fa_spread(tabs, subs, hours_of, fa=24.0):
    fs = np.concatenate([tabs[s]["false"] for s in subs])
    c = cutoff(fs, sum(hours_of[s] for s in subs), fa)
    v = np.array([(tabs[s]["false"] > c).sum() / hours_of[s] * 24.0 for s in subs])
    return dict(median=float(np.median(v)), p90=float(np.percentile(v, 90)), max=float(v.max()),
                n_above_3x=int((v > 3 * fa).sum()))


f3 = lambda x: "n/a" if x is None or x != x else f"{x:.3f}"            # noqa: E731
fci = lambda c: "-" if not c else f"{c[0]:.3f} to {c[1]:.3f}"          # noqa: E731


# ============================================================================ C1: premise
def c1_sources(subs, D):
    elig = [s for s in subs if D[s]["n_sz"] >= SZ_PER_SRC]
    plan = {}
    for t in subs:
        E = [s for s in elig if s != t]
        if not E:
            continue
        mu, sd = zstats(np.array([D[s]["fp"] for s in E]))
        zt = zapply(D[t]["fp"], mu, sd)
        dist = fp_dist(zapply(np.array([D[s]["fp"] for s in E]), mu, sd), zt)
        order = sorted(range(len(E)), key=lambda i: (dist[i], E[i]))
        k = K_SRC if len(E) >= 2 * K_SRC else max(1, len(E) // 2)       # k < 10 only in dry runs with few patients
        p = {"nearest": sorted(E[i] for i in order[:k]), "farthest": sorted(E[i] for i in order[::-1][:k])}
        for r in range(1, R_DRAWS + 1):
            p[f"random{r}"] = sorted(np.random.default_rng(SEED + 1000 * r + num(t)).choice(E, k, replace=False).tolist())
        dmap = dict(zip(E, dist))
        plan[t] = dict(src=p, k=k, n_eligible=len(E), mean_dist={c: float(np.mean([dmap[s] for s in v])) for c, v in p.items()},
                       dist={c: [round(float(dmap[s]), 4) for s in v] for c, v in p.items()})
    return plan


def c1_fit(srcs, D):
    rows = [(D[s]["y"] == 0) | np.isin(D[s]["szid"], D[s]["chosen"]) for s in srcs]
    X = np.vstack([D[s]["X"][m] for s, m in zip(srcs, rows)])
    y = np.concatenate([D[s]["y"][m] for s, m in zip(srcs, rows)]).astype(int)
    w = np.concatenate([D[s]["w"][m] for s, m in zip(srcs, rows)])
    return det_model().fit(X, y, sample_weight=w)


def boot_c1(tabs, subs, hours_of, fa, n_boot, seed):
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("nearest", "random", "farthest", "nearest-random", "nearest-farthest")}
    for _ in range(n_boot):
        pick = list(rng.choice(subs, len(subs)))
        r = {k: sens(tabs[k], pick, hours_of, fa)["all"] for k in C1_CONDS}
        rnd = float(np.mean([r[f"random{i}"] for i in range(1, R_DRAWS + 1)]))
        for k, v in (("nearest", r["nearest"]), ("random", rnd), ("farthest", r["farthest"]),
                     ("nearest-random", r["nearest"] - rnd), ("nearest-farthest", r["nearest"] - r["farthest"])):
            out[k].append(v)
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in out.items()}


def c1_point(tabs, subs, hours_of, fa, masks=None):
    r = {k: sens(tabs[k], subs, hours_of, fa, masks) for k in C1_CONDS}
    rnd = {g: float(np.mean([r[f"random{i}"][g] for i in range(1, R_DRAWS + 1)])) for g in r["nearest"]}
    return {"nearest": r["nearest"], "random": rnd, "farthest": r["farthest"],
            **{f"random{i}": r[f"random{i}"] for i in range(1, R_DRAWS + 1)}}


def run_c1(subs, ev, D, out, n_boot, tag, info):
    t0 = time.time()
    plan = c1_sources(subs, D)
    targets = [t for t in subs if t in plan]
    cache = {}
    for t in targets:
        for c in C1_CONDS:
            key = tuple(plan[t]["src"][c])
            if key not in cache:
                cache[key] = c1_fit(list(key), D)
    log(f"C1: {len(cache)} distinct source sets fitted for {len(targets)} targets x {len(C1_CONDS)} conditions")
    P = {}
    for t in targets:
        d = prep(t, ev)
        X = context(d["df"])
        rec = record(d, D[t]["wend"])
        for c in C1_CONDS:
            srcs = plan[t]["src"][c]
            assert t not in srcs, f"leakage: {t} in its own C1 sources"
            p = cache[tuple(srcs)].predict_proba(X)[:, 1].astype(np.float32)
            p[d["impd"]] = 0.0
            rec[c] = p
        P[t] = rec
        del d, X
    log("C1: targets scored")
    hours_of = {s: P[s]["hours"] for s in targets}
    thr, tabs, _ = event_eval(P, targets, C1_CONDS, rp1_keys=C1_CONDS)
    masks = group_masks(P, targets)
    sens_pt = {str(int(fa)): c1_point(tabs, targets, hours_of, fa, masks) for fa in FA_LEVELS}
    ci = {str(int(fa)): boot_c1(tabs, targets, hours_of, fa, n_boot if fa in (6.0, 24.0) else max(n_boot // 4, 50), SEED + int(fa))
          for fa in FA_LEVELS}
    s24 = sens_pt["24"]
    gain = s24["nearest"]["all"] - s24["random"]["all"]
    gain_far = s24["nearest"]["all"] - s24["farthest"]["all"]
    c = ci["24"]["nearest-random"]
    res_c1 = dict(gain=gain, ci95=c, nearest_minus_farthest=gain_far, ci95_far=ci["24"]["nearest-farthest"],
                  pass_=bool(gain >= 0.05 and c[0] > 0 and gain_far > 0))
    # within-target AUROC, Spearman, after-window
    from scipy.stats import spearmanr
    auc = {t: {c: within_auc(P[t], c) for c in C1_CONDS} for t in targets}
    for t in targets:
        auc[t]["random"] = float(np.nanmean([auc[t][f"random{i}"] for i in range(1, R_DRAWS + 1)]))
    auc_mean = {c: float(np.nanmean([auc[t][c] for t in targets])) for c in ("nearest", "random", "farthest")}
    dn = [plan[t]["mean_dist"]["nearest"] for t in targets]
    an = [auc[t]["nearest"] for t in targets]
    sp_near = spearmanr(dn, an, nan_policy="omit")
    dall = [plan[t]["mean_dist"][c] for t in targets for c in C1_CONDS]
    aall = [auc[t][c] for t in targets for c in C1_CONDS]
    sp_all = spearmanr(dall, aall, nan_policy="omit")
    Q = after_window(P, C1_CONDS)
    qs = sorted(Q)
    hq = {s: Q[s]["hours"] for s in qs}
    _, tq, _ = event_eval(Q, qs, C1_CONDS, rp1_keys=C1_CONDS)
    aw = c1_point(tq, qs, hq, 24.0)
    aw_ci = boot_c1(tq, qs, hq, 24.0, max(n_boot // 4, 50), SEED + 124)
    res = dict(stage="5", test="C1 premise", env=env_info5(), integrity=info, n_targets=len(targets),
               n_eligible_sources=len([s for s in subs if D[s]["n_sz"] >= SZ_PER_SRC]), k=K_SRC,
               n_seizures=int(sum(len(P[s]["sz"]) for s in targets)), hours=float(sum(hours_of.values())),
               distinct_source_sets=len(cache), permissive_threshold=thr, sensitivity=sens_pt, ci=ci, C1=res_c1,
               group_counts=group_counts(P, targets, masks), within_patient_auroc=auc_mean,
               spearman_nearest=dict(rho=float(sp_near.correlation), p=float(sp_near.pvalue)),
               spearman_all_conditions=dict(rho=float(sp_all.correlation), p=float(sp_all.pvalue)),
               after_window=dict(n_patients=len(qs), n_seizures=int(sum(len(Q[s]["sz"]) for s in qs)),
                                 sensitivity_24={k: v["all"] for k, v in aw.items()},
                                 gain=aw["nearest"]["all"] - aw["random"]["all"], ci95=aw_ci["nearest-random"]),
               runtime_min=(time.time() - t0) / 60, smoke=n_boot < 2000)
    log("C1", res_c1)
    rows = []
    for t in targets:
        rows.append(dict(target=t, n_sz=len(P[t]["sz"]), n_eligible=plan[t]["n_eligible"], k=plan[t]["k"],
                         **{f"src_{c}": " ".join(plan[t]["src"][c]) for c in C1_CONDS},
                         **{f"meandist_{c}": plan[t]["mean_dist"][c] for c in C1_CONDS},
                         **{f"auc_{c}": auc[t][c] for c in C1_CONDS}))
    pd.DataFrame(rows).to_csv(out / f"s5_premise_targets{tag}.csv", index=False)
    (out / f"s5_premise{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    cond = ["nearest", "random", "farthest"]
    md = [f"# Stage 5, C1 premise: do similar patients transfer better?{' (SMOKE TEST, not a result)' if tag else ''}", "",
          f"{len(targets)} targets, {res['n_seizures']} seizures, {res['hours']:.0f} h; each detector trained on k = {plan[targets[0]]['k'] if targets else '-'} "
          f"source patients x {SZ_PER_SRC} seizures. {ENGINE5}. Bars fixed in STAGE5_SPEC.md.", "",
          md_table(["Test", "Bar", "Result", "95% interval", "Verdict"], [
              ["C1 nearest vs random at 24 false / 24 h", ">= +0.05, lower bound > 0; nearest > farthest",
               f"{f3(s24['nearest']['all'])} - {f3(s24['random']['all'])} = {gain:+.3f} (nearest - farthest {gain_far:+.3f})",
               fci(c), "**pass**" if res_c1["pass_"] else "fail"]]), "",
          "Event sensitivity, all seizures (random = mean of 3 draws):", "",
          md_table(["Condition"] + [f"{fa} / 24 h" for fa in sens_pt], [[c] + [f3(sens_pt[fa][c]["all"]) for fa in sens_pt] for c in cond]),
          "", "At 24 / 24 h by group:", "",
          md_table(["Group (seizures)"] + cond, [[f"{g} ({res['group_counts'][g]})"] + [f3(s24[c][g]) for c in cond]
                                                  for g in res["group_counts"] if not g.endswith((":un", ":other"))]),
          "", f"Within-patient per-second AUROC (mean over targets): " + ", ".join(f"{c} {f3(v)}" for c, v in auc_mean.items()) + ".",
          f"Spearman, mean distance to nearest sources vs nearest AUROC: rho {res['spearman_nearest']['rho']:+.3f} (p {res['spearman_nearest']['p']:.3f}); "
          f"all conditions pooled: rho {res['spearman_all_conditions']['rho']:+.3f}.",
          f"Hours after the fingerprint window only ({len(qs)} patients, {res['after_window']['n_seizures']} seizures): nearest - random "
          f"{res['after_window']['gain']:+.3f} ({fci(res['after_window']['ci95'])}).", f"Runtime {res['runtime_min']:.0f} min."]
    (out / f"s5_premise{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    del P, Q
    return res


# ============================================================================ C2: experts
def fit_clusters(train, D):
    from sklearn.cluster import KMeans
    F = np.array([D[s]["fp"] for s in train])
    mu, sd = zstats(F)
    Z = zapply(F, mu, sd)
    nsz = np.array([D[s]["n_sz"] for s in train])
    M, lab, cen = 1, np.zeros(len(train), int), Z.mean(0, keepdims=True)
    for m in (4, 3, 2):
        if len(train) < 2 * m:
            continue
        km = KMeans(n_clusters=m, init="k-means++", n_init=20, random_state=SEED).fit(Z)
        M, lab, cen = m, km.labels_, km.cluster_centers_
        if min(int(nsz[lab == j].sum()) for j in range(m)) >= 30:
            break
    dist_own = fp_dist(Z, cen[lab])
    sigma = float(np.median(dist_own)) or 1e-6
    members = [[s for s, l in zip(train, lab) if l == j] for j in range(M)]
    return dict(mu=mu, sd=sd, centres=cen, sigma=sigma, M=M, members=members,
                seizures=[int(nsz[lab == j].sum()) for j in range(M)])


def cluster_weights(cl, fp):
    d = fp_dist(cl["centres"], zapply(fp, cl["mu"], cl["sd"]))
    a = -d ** 2 / (2 * cl["sigma"] ** 2)
    a = np.exp(a - a.max())
    return a / a.sum()


def fit_experts(train, D, ref_only=False):
    X = np.vstack([D[s]["X"] for s in train])
    y = np.concatenate([D[s]["y"] for s in train]).astype(int)
    w = np.concatenate([D[s]["w"] for s in train])
    models = {e: det_model().fit(X[:, cols], y, sample_weight=w) for e, cols in EXPERTS.items()}
    ex = dict(models=models, train=set(train), clusters=None, cmodels=[])
    if not ref_only:
        cl = fit_clusters(train, D)
        for mem in cl["members"]:
            rows = np.concatenate([np.full(len(D[s]["y"]), True) if s in mem else np.full(len(D[s]["y"]), False) for s in train])
            ex["cmodels"].append(det_model().fit(X[rows], y[rows], sample_weight=w[rows]) if y[rows].sum() > 0 else None)
        ex["clusters"] = cl
    del X
    return ex


def expert_scores(ex, s, X, fp, ref_only=False, raw=False):
    """Expert logits (n x 5: eeg, hr, mov, all, clu) for patient s; refuses a patient the experts trained on.
    raw=True also returns the four reference experts' probabilities exactly as predict_proba gives them (float32)."""
    assert s not in ex["train"], f"leakage: expert trained on {s} asked to score it"
    praw = {e: ex["models"][e].predict_proba(X[:, cols])[:, 1].astype(np.float32) for e, cols in EXPERTS.items()}
    Z = [logit(praw[e]) for e in EXPERTS]
    if not ref_only:
        cl = ex["clusters"]
        pi = cluster_weights(cl, fp)
        ok = [j for j, m in enumerate(ex["cmodels"]) if m is not None]
        if ok:
            pi = pi[ok] / pi[ok].sum()
            Z.append(sum(p * logit(ex["cmodels"][j].predict_proba(X)[:, 1]) for p, j in zip(pi, ok)))
        else:                                   # only in tiny dry runs: no cluster had a seizure
            Z.append(Z[3].copy())
    Z = np.column_stack(Z)
    return (Z, praw) if raw else Z


# ============================================================================ C2: gate (torch fit, numpy score)
def pool_np(Z, logg, tau):
    g = np.exp(logg)
    if abs(tau) < 1e-3:
        m1 = (g * Z).sum(1)
        return m1 + tau / 2 * ((g * Z * Z).sum(1) - m1 ** 2)
    a = logg + tau * Z
    mx = a.max(1, keepdims=True)
    return (mx[:, 0] + np.log(np.exp(a - mx).sum(1))) / tau


def gate_logg_np(par, S, K):
    lg = par["a"][None, :] + S @ par["W"].T if par["learn_aw"] else np.zeros((len(S), K))
    lg = lg - lg.max(1, keepdims=True)
    return lg - np.log(np.exp(lg).sum(1, keepdims=True))


def gate_score_np(par, Z, S, Zw, Sw):
    """Final logit z_final for one patient's rows (Z, S) using its window rows (Zw, Sw) for b(f)."""
    K = Z.shape[1]
    z = pool_np(Z, gate_logg_np(par, S, K), par["tau"])
    zw = pool_np(Zw, gate_logg_np(par, Sw, K), par["tau"]) if len(Zw) else np.zeros(1)
    b = float(np.median(zw))
    return z - par["beta"] * b + par["c"]


def fit_gate(Z, S, y, w, pid, Zw, Sw, pidw, learn_aw=True, tau_fixed=None, beta_fixed=None, push=False, gid=None,
             max_iter=200):
    import torch
    torch.manual_seed(SEED)
    dt = torch.float64
    Zt, St = torch.tensor(Z, dtype=dt), torch.tensor(S, dtype=dt)
    yt, wt = torch.tensor(y, dtype=dt), torch.tensor(w, dtype=dt)
    Zwt, Swt = torch.tensor(Zw, dtype=dt), torch.tensor(Sw, dtype=dt)
    pid_t = torch.tensor(pid, dtype=torch.long)
    pats = np.unique(pid)
    wmask = [torch.tensor(np.flatnonzero(pidw == p), dtype=torch.long) for p in pats]
    pmap = torch.full((int(pid.max()) + 1,), -1, dtype=torch.long)
    pmap[torch.tensor(pats, dtype=torch.long)] = torch.arange(len(pats))
    K, d = Z.shape[1], S.shape[1]
    a = torch.zeros(K, dtype=dt, requires_grad=learn_aw)
    W = torch.zeros(K, d, dtype=dt, requires_grad=learn_aw)
    u = torch.zeros(1, dtype=dt, requires_grad=tau_fixed is None)
    v = torch.zeros(1, dtype=dt, requires_grad=beta_fixed is None)
    c = torch.zeros(1, dtype=dt, requires_grad=True)
    params = [p for p in (a, W, u, v, c) if p.requires_grad]
    if push:
        pos = torch.tensor(y > 0)
        gid_t = torch.tensor(gid[y > 0], dtype=torch.long)
        n_g = int(gid[y > 0].max()) + 1 if (y > 0).any() else 0

    def tau_of():
        return torch.tensor(float(tau_fixed), dtype=dt) if tau_fixed is not None else 4 * torch.tanh(u[0])

    def pool(Zx, Sx):
        lg = a + Sx @ W.T if learn_aw else torch.zeros(len(Zx), K, dtype=dt)
        logg = torch.log_softmax(lg, dim=1)
        g = logg.exp()
        tau = tau_of()
        if tau_fixed is not None and abs(tau_fixed) < 1e-3 or tau_fixed is None and abs(float(tau)) < 1e-3:
            m1 = (g * Zx).sum(1)
            z = m1 + tau / 2 * ((g * Zx * Zx).sum(1) - m1 ** 2)
        else:
            z = torch.logsumexp(logg + tau * Zx, dim=1) / tau
        return z, g

    def forward():
        z, g = pool(Zt, St)
        zw, _ = pool(Zwt, Swt)
        b = torch.stack([zw[m].median() if len(m) else torch.zeros((), dtype=dt) for m in wmask])
        beta = torch.tensor(float(beta_fixed), dtype=dt) if beta_fixed is not None else torch.sigmoid(v[0])
        zf = z - beta * b[pmap[pid_t]] + c[0]
        return zf, g

    q_hold = [None]          # push loss: q is fixed within an L-BFGS iteration (its line search) and recomputed between

    def closure():
        opt.zero_grad()
        zf, g = forward()
        bce = (wt * torch.nn.functional.binary_cross_entropy_with_logits(zf, yt, reduction="none")).sum() / wt.sum()
        loss = bce + 0.01 * K * (g.mean(0) ** 2).sum() + 1e-3 * (W ** 2).sum()
        if push and n_g:
            mx = torch.full((n_g,), -1e9, dtype=dt).scatter_reduce(0, gid_t, zf[pos], reduce="amax", include_self=True)
            seen = torch.zeros(n_g, dtype=torch.bool)
            seen[gid_t] = True
            loss = loss + torch.nn.functional.softplus((q_hold[0] - mx[seen]) / 0.5).mean()
        loss.backward()
        return loss

    if push and n_g:
        # One L-BFGS iteration per step() (the optimiser keeps its history across calls); q is updated before each,
        # with no gradient through it (STAGE5_SPEC.md, push loss; Amendment 2).
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=1, max_eval=25, tolerance_grad=1e-7,
                                tolerance_change=1e-10, history_size=20, line_search_fn="strong_wolfe")
        for _ in range(max_iter):
            with torch.no_grad():
                q_hold[0] = torch.quantile(forward()[0][~pos], 0.999)
            before = torch.cat([p.detach().reshape(-1) for p in params])
            opt.step(closure)
            after = torch.cat([p.detach().reshape(-1) for p in params])
            if not torch.isfinite(after).all() or (after - before).abs().max() <= 1e-10:
                break
    else:
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, max_eval=int(max_iter * 1.25), tolerance_grad=1e-7,
                                tolerance_change=1e-10, history_size=20, line_search_fn="strong_wolfe")
        opt.step(closure)
    with torch.no_grad():
        zf, _ = forward()
        bce = float((wt * torch.nn.functional.binary_cross_entropy_with_logits(zf, yt, reduction="none")).sum() / wt.sum())
    st = opt.state[opt._params[0]]
    return dict(a=a.detach().numpy().copy(), W=W.detach().numpy().copy(), tau=float(tau_of()),
                beta=float(beta_fixed) if beta_fixed is not None else float(torch.sigmoid(v[0])), c=float(c[0]),
                learn_aw=learn_aw, bce=bce, n_iter=int(st.get("n_iter", 0)), finite=bool(np.isfinite(bce)))


def subsample_rows(y, w, rng):
    n = len(y)
    if n <= GATE_MAX_ROWS:
        return np.arange(n), w.copy()
    pos, neg = np.flatnonzero(y > 0), np.flatnonzero(y == 0)
    keep_neg = np.sort(rng.choice(neg, max(GATE_MAX_ROWS - len(pos), 1), replace=False))
    idx = np.sort(np.concatenate([pos, keep_neg]))
    w2 = w.copy()
    w2[neg] *= len(neg) / len(keep_neg)
    return idx, w2[idx]


def run_c2(subs, ev, D, out, n_boot, tag, info, ref_only=False):
    t0 = time.time()
    fold, folds = E4._folds_for(subs)
    log(f"C2{' (reference experts only)' if ref_only else ''}: {len(subs)} patients; folds", {k: sum(v == k for v in fold.values()) for k in folds})
    OUT = {}
    params = {}
    for k in folds:
        T = [s for s in subs if fold[s] != k]
        if not ref_only:
            inner = sorted({fold[s] for s in T})
            groups = [[s for s in T if fold[s] == i] for i in inner] if len(inner) >= 2 else [[s] for s in T]
            R = dict(Z=[], S=[], y=[], w=[], pid=[], gid=[], Zw=[], Sw=[], pidw=[])
            gid0 = 0
            for Va in groups:
                Tr = [s for s in T if s not in Va]
                exi = fit_experts(Tr, D)
                for s in Va:
                    R["Z"].append(expert_scores(exi, s, D[s]["X"], D[s]["fp"]))
                    R["Zw"].append(expert_scores(exi, s, D[s]["Xw"], D[s]["fp"]))
                    R["S"].append(D[s]["st"]); R["Sw"].append(D[s]["stw"])
                    R["y"].append(D[s]["y"]); R["w"].append(D[s]["w"])
                    R["pid"].append(np.full(len(D[s]["y"]), num(s))); R["pidw"].append(np.full(len(D[s]["stw"]), num(s)))
                    sid = D[s]["szid"]
                    R["gid"].append(np.where(sid >= 0, gid0 + sid, -1))
                    gid0 += max(D[s]["n_sz"], 1)
                del exi
            R = {q: np.concatenate(v) if q in ("y", "w", "pid", "gid", "pidw") else np.vstack(v) for q, v in R.items()}
            smu, ssd = zstats(R["S"])
            S, Sw = zapply(R["S"], smu, ssd), zapply(R["Sw"], smu, ssd)
            idx, wsub = subsample_rows(R["y"], R["w"], np.random.default_rng(SEED))
            y = R["y"][idx].astype(np.float64)
            gid = np.where(R["gid"][idx] >= 0, R["gid"][idx], 0)
            G = {}
            for name, (ek, learn, tf, bf, pu) in VARIANTS.items():
                cols = [EXPERT_KEYS.index(e) for e in ek]
                g = fit_gate(R["Z"][idx][:, cols], S[idx], y, wsub, R["pid"][idx], R["Zw"][:, cols], Sw, R["pidw"],
                             learn_aw=learn, tau_fixed=tf, beta_fixed=bf, push=pu, gid=gid)
                if not g["finite"]:
                    g = fit_gate(R["Z"][idx][:, cols], S[idx], y, wsub, R["pid"][idx], R["Zw"][:, cols], Sw, R["pidw"],
                                 learn_aw=False, tau_fixed=tf, beta_fixed=bf, push=False, gid=gid)
                    g["fallback_uniform"] = True
                g["cols"] = cols
                G[name] = g
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import StandardScaler
            F = np.hstack([R["Z"][idx], S[idx]])
            sc = StandardScaler().fit(F)
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(F), y.astype(int), sample_weight=wsub)
            params[str(k)] = {n: dict(tau=g["tau"], beta=g["beta"], c=g["c"], a=g["a"].tolist(), W=g["W"].tolist(),
                                      bce=g["bce"], n_iter=g["n_iter"], fallback_uniform=g.get("fallback_uniform", False),
                                      experts=[EXPERT_KEYS[j] for j in g["cols"]]) for n, g in G.items()}
            log(f"C2 fold {k}: gates fitted on {len(idx)} rows;", {n: (round(g['tau'], 2), round(g['beta'], 2)) for n, g in G.items()})
        exk = fit_experts(T, D, ref_only=ref_only)
        if not ref_only:
            cl = exk["clusters"]
            params[str(k)]["clusters"] = dict(M=cl["M"], sizes=[len(m) for m in cl["members"]], seizures=cl["seizures"], sigma=cl["sigma"])
            OUT[k] = dict(ex=exk, G=G, smu=smu, ssd=ssd, sc=sc, lr=lr)
        else:
            OUT[k] = dict(ex=exk)
        log(f"C2 fold {k}: outer experts fitted")

    # ---- pass 2: score every second of each held-out patient
    P = {}
    gw = dict(all_sum=np.zeros(len(EXPERT_KEYS)), all_n=0, grp={})
    for s in subs:
        k = fold[s]
        o = OUT[k]
        d = prep(s, ev)
        X = context(d["df"])
        rec = record(d, D[s]["wend"])
        Z, praw = expert_scores(o["ex"], s, X, D[s]["fp"], ref_only=ref_only, raw=True)
        for e in REF_KEYS:                      # exactly as the stage-3/4 detectors were scored
            p = praw[e]
            p[d["impd"]] = 0.0
            rec[e] = p
        if not ref_only:
            p = sigmoid(Z[:, EXPERT_KEYS.index("clu")]).astype(np.float32)
            p[d["impd"]] = 0.0
            rec["clu"] = p
        if not ref_only:
            S = zapply(state_features(d["df"], X, D[s]["med"]), o["smu"], o["ssd"])
            wrow = np.zeros(len(X), bool)
            wrow[:D[s]["wend"]] = True
            wrow &= ~d["impd"]
            for name, g in o["G"].items():
                Zc = Z[:, g["cols"]]
                p = sigmoid(gate_score_np(dict(g, learn_aw=g["learn_aw"]), Zc, S, Zc[wrow], S[wrow])).astype(np.float32)
                p[d["impd"]] = 0.0
                rec[name] = p
            p = o["lr"].predict_proba(o["sc"].transform(np.hstack([Z, S])))[:, 1].astype(np.float32)
            p[d["impd"]] = 0.0
            rec["stack"] = p
            gf = o["G"]["G_full"]
            g = np.exp(gate_logg_np(gf, S, len(EXPERT_KEYS)))
            ok = ~d["impd"]
            gw["all_sum"] += g[ok].sum(0)
            gw["all_n"] += int(ok.sum())
            szid = d["df"]["sz_id"].to_numpy()
            for _, z in d["sz"].iterrows():
                m = (szid == z["sz_id"]) & ok
                for col in GROUP_COLS:
                    key = f"{col}:{z[col]}"
                    e = gw["grp"].setdefault(key, [np.zeros(len(EXPERT_KEYS)), 0])
                    e[0] += g[m].sum(0)
                    e[1] += int(m.sum())
        P[s] = rec
        del d, X, Z
    log("C2: pass 2 done")
    return P, params, gw, t0


def report_c2(subs, P, params, gw, out, n_boot, tag, info, t0, ref_only=False):
    keys = REF_KEYS if ref_only else C2_KEYS
    hours_of = {s: P[s]["hours"] for s in subs}
    thr, tabs, _ = event_eval(P, subs, keys, rp1_keys=REF_KEYS)
    masks = group_masks(P, subs)
    pairs = [("all", "eeg")] if ref_only else C2_PAIRS
    ev_res = sens_tables(tabs, subs, hours_of, masks, pairs, n_boot, primary=(6.0, 24.0))
    for fa, v in ev_res["sensitivity"].items():
        log("C2 FA", fa, {kk: round(v[kk]["all"], 3) for kk in keys})
    res = dict(stage="5", test="REF reference experts" if ref_only else "C2 gated expert network", env=env_info5(),
               integrity=info, patients=subs, n_patients=len(subs), hours=float(sum(hours_of.values())),
               n_seizures=int(sum(len(P[s]["sz"]) for s in subs)), group_counts=group_counts(P, subs, masks),
               permissive_threshold=thr, event=ev_res, smoke=n_boot < 2000)
    if ref_only:
        res["runtime_min"] = (time.time() - t0) / 60
        (out / f"s5_reference{tag}.json").write_text(json.dumps(res, indent=1, default=float))
        return res
    from sklearn.metrics import roc_auc_score  # noqa: F401
    res["per_second_auroc"] = E4.per_second_auc(P, subs, keys)
    s6, s24 = ev_res["sensitivity"]["6"], ev_res["sensitivity"]["24"]
    g24 = s24["G_full"]["all"] - s24["all"]["all"]
    g6 = s6["G_full"]["all"] - s6["all"]["all"]
    c = ev_res["diff_ci"]["24"]["G_full-all"]["all"]
    res["C2"] = dict(gain24=g24, ci95=c, gain6=g6, ci95_6=ev_res["diff_ci"]["6"]["G_full-all"]["all"],
                     pass_=bool(g24 >= 0.05 and c and c[0] > 0 and g6 >= 0))
    res["fa_spread_24"] = {kk: fa_spread(tabs[kk], subs, hours_of) for kk in ("all", "G_full")}
    res["gate_weights_G_full"] = dict(experts=EXPERT_KEYS, overall=(gw["all_sum"] / max(gw["all_n"], 1)).tolist(),
                                      seizure_seconds_by_group={g: (v[0] / max(v[1], 1)).tolist() for g, v in gw["grp"].items()})
    Q = after_window(P, keys)
    qs = sorted(Q)
    _, tq, _ = event_eval(Q, qs, keys, rp1_keys=REF_KEYS)
    hq = {s: Q[s]["hours"] for s in qs}
    aw_pt = {str(int(fa)): {kk: sens(tq[kk], qs, hq, fa)["all"] for kk in keys} for fa in (6.0, 24.0)}
    aw = sens_tables({kk: tq[kk] for kk in ("all", "G_full", "G_mod")}, qs, hq, {}, [("G_full", "all"), ("G_mod", "all")],
                     n_boot, levels=(6.0, 24.0), primary=(24.0,))
    res["after_window"] = dict(n_patients=len(qs), n_seizures=int(sum(len(Q[s]["sz"]) for s in qs)), sensitivity=aw_pt,
                               diff_ci={fa: {p: v[p]["all"] for p in v} for fa, v in aw["diff_ci"].items()})
    res["runtime_min"] = (time.time() - t0) / 60
    log("C2", res["C2"])
    rows = []
    for s in subs:
        z = P[s]["sz"]
        for i in range(len(z)):
            rows.append(dict(sub=s, sz_id=int(z["sz_id"].iloc[i]), eventType=z["eventType"].iloc[i], duration=float(z["duration"].iloc[i]),
                             **{cc: z[cc].iloc[i] for cc in GROUP_COLS}, **{f"best_{kk}": float(tabs[kk][s]["best"][i]) for kk in keys}))
    pd.DataFrame(rows).to_csv(out / f"s5_experts_seizures{tag}.csv", index=False)
    (out / f"s5_gate_params{tag}.json").write_text(json.dumps(params, indent=1, default=float))
    (out / f"s5_experts{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    dc = ev_res["diff_ci"]
    md = [f"# Stage 5, C2: the gated expert network{' (SMOKE TEST, not a result)' if tag else ''}", "",
          f"{len(subs)} patients, {res['hours']:.0f} h, {res['n_seizures']} seizures. {ENGINE5}. Bars fixed in STAGE5_SPEC.md (Amendment 1).", "",
          md_table(["Test", "Bar", "Result", "95% interval", "Verdict"], [
              ["C2 G_full vs all at 24 false / 24 h", ">= +0.05, lower bound > 0; at 6 / 24 h >= 0",
               f"{f3(s24['G_full']['all'])} - {f3(s24['all']['all'])} = {g24:+.3f} (at 6 / 24 h {g6:+.3f})", fci(c),
               "**pass**" if res["C2"]["pass_"] else "fail"]]), "",
          "Event sensitivity, all seizures:", "",
          md_table(["Score"] + [f"{fa} / 24 h" for fa in ev_res["sensitivity"]] + ["minus all at 24 (95% interval)"],
                   [[kk] + [f3(ev_res["sensitivity"][fa][kk]["all"]) for fa in ev_res["sensitivity"]]
                    + ([f"{s24[kk]['all'] - s24['all']['all']:+.3f} ({fci(dc['24'].get(f'{kk}-all', {}).get('all'))})"] if kk != "all" else ["-"])
                    for kk in keys]),
          "", "At 24 / 24 h by group:", "",
          md_table(["Group (seizures)", "all", "G_full", "G_mod", "clu"],
                   [[f"{g} ({res['group_counts'][g]})"] + [f3(s24[kk][g]) for kk in ("all", "G_full", "G_mod", "clu")]
                    for g in res["group_counts"] if not g.endswith((":un", ":other"))]),
          "", "Learned merge per outer fold (G_full): " + "; ".join(f"fold {k}: tau {v['G_full']['tau']:+.2f}, beta {v['G_full']['beta']:.2f}"
                                                                    for k, v in params.items()) + ".",
          "Mean G_full gate weights (" + ", ".join(EXPERT_KEYS) + "): overall " + ", ".join(f"{x:.2f}" for x in res["gate_weights_G_full"]["overall"]) + ".",
          f"False alarms per patient at the pooled 24 / 24 h cutoff: all median {res['fa_spread_24']['all']['median']:.1f}, max {res['fa_spread_24']['all']['max']:.1f}, "
          f"above 72: {res['fa_spread_24']['all']['n_above_3x']}; G_full median {res['fa_spread_24']['G_full']['median']:.1f}, max {res['fa_spread_24']['G_full']['max']:.1f}, "
          f"above 72: {res['fa_spread_24']['G_full']['n_above_3x']}.",
          f"Hours after the fingerprint window only ({len(qs)} patients): G_full - all at 24 / 24 h "
          f"{res['after_window']['sensitivity']['24']['G_full'] - res['after_window']['sensitivity']['24']['all']:+.3f} "
          f"({fci(res['after_window']['diff_ci']['24'].get('G_full-all'))}).",
          "Per-second AUROC: " + ", ".join(f"{kk} {v:.3f}" for kk, v in res["per_second_auroc"].items()) + f". Runtime {res['runtime_min']:.0f} min."]
    (out / f"s5_experts{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return res


# ============================================================================ entry point
def run_stage5(subs_spec, out_dir, run=("C1", "C2"), smoke=False):
    t_start = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_boot = 200 if smoke else 2000
    tag = "_smoke" if smoke else ""
    try:
        import torch
        torch.set_num_threads(min(4, os.cpu_count() or 4))
    except ImportError:
        if "C2" in run:
            raise
    ev = events_table()
    info, subs = integrity(patient_set(subs_spec))
    log("integrity", json.dumps(info, default=str))
    D = pass1(subs, ev)
    log(f"pass 1 done: {sum(len(D[s]['y']) for s in subs)} sample rows, {sum(int(D[s]['y'].sum()) for s in subs)} positive")
    res = {}
    if "REF" in run:
        P, params, gw, t0 = run_c2(subs, ev, D, out, n_boot, tag, info, ref_only=True)
        res["REF"] = report_c2(subs, P, params, gw, out, n_boot, tag, info, t0, ref_only=True)
        del P
    if "C1" in run:
        res["C1"] = run_c1(subs, ev, D, out, n_boot, tag, info)
    if "C2" in run:
        P, params, gw, t0 = run_c2(subs, ev, D, out, n_boot, tag, info)
        res["C2"] = report_c2(subs, P, params, gw, out, n_boot, tag, info, t0)
        del P
    log(f"stage 5 done in {(time.time() - t_start) / 60:.0f} min")
    return res
