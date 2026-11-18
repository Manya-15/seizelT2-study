"""Proposal 2, annotation-only pilot: run everything end to end.

    python scripts/run_p2ev.py                 # real data + simulations + report (cached steps are reused)
    python scripts/run_p2ev.py --stage real    # only the real-data cross-validation
    python scripts/run_p2ev.py --stage sims    # only the controlled simulations (slow)
    python scripts/run_p2ev.py --stage report  # rebuild results/p2ev.{json,md} and the two plots from the cache
    python scripts/run_p2ev.py --fresh         # ignore the cache

Intermediate results are cached under scratch/p2ev/cache so an interrupted run can resume.
Outputs: results/p2ev.json, results/p2ev.md, results/p2ev_kernel.png, results/p2ev_drift.png
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
sys.path.insert(0, SRC)
os.environ["PYTHONPATH"] = SRC + os.pathsep + os.environ.get("PYTHONPATH", "")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import p2ev as P  # noqa: E402

CACHE = os.path.join(ROOT, "scratch", "p2ev", "cache")
SIMD = os.path.join(CACHE, "sim")
RES = os.path.join(ROOT, "results")
N_REP = {"nullA": 30, "nullB": 20, "nullC": 20, "recP": 8, "recL": 10, "recLa": 10, "recS": 10,
         "nullAL": 20, "nullBL": 20, "nullCL": 20}
N_PLUG = 20
LAGS = np.exp(np.linspace(np.log(10 / 60), np.log(72.0), 80))     # 10 min .. 72 h
TAUS = np.linspace(0.0, 240.0, 121)


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(type(o))
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=conv)
    os.replace(tmp, path)


def jload(path):
    with open(path) as f:
        return json.load(f)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ============================================================================= real data
def lag_table(D, ll_m0, lam_m0, key):
    """Model-free look: observed onsets vs M0-expected onsets by time since the previous seizure."""
    L = D[key][:, -1]                                   # exp(-lag/48h) of the most recent earlier onset
    lag = np.where(L > 0, -P.TK[-1] * np.log(np.maximum(L, 1e-300)), np.inf)
    edges = [0, 10 / 60, 0.5, 1, 2, 4, 12, 24, 72, 1e9]
    names = ["0-10 min", "10-30 min", "30-60 min", "1-2 h", "2-4 h", "4-12 h", "12-24 h", "24-72 h", ">72 h"]
    exp_m0 = -np.expm1(-lam_m0 * D["dt"])
    rows = []

    def row(nm, s, lo=None, hi=None):
        cnt = np.bincount(D["pid"][s], weights=D["y"][s], minlength=D["P"])
        ex = np.bincount(D["pid"][s], weights=exp_m0[s], minlength=D["P"])
        top2 = np.argsort(-cnt)[:2]
        rest = np.ones(D["P"], bool); rest[top2] = False
        return dict(lag=nm, lo_h=lo, hi_h=hi, hours=float(D["dt"][s].sum()), obs=float(cnt.sum()), exp_m0=float(ex.sum()),
                    n_pat=int((cnt > 0).sum()), top2_share=float(cnt[top2].sum() / max(cnt.sum(), 1e-9)),
                    obs_wo_top2=float(cnt[rest].sum()), exp_m0_wo_top2=float(ex[rest].sum()))
    for i, nm in enumerate(names):
        rows.append(row(nm, (lag >= edges[i]) & (lag < edges[i + 1]), edges[i], edges[i + 1]))
    rows.append(row("no earlier seizure", ~np.isfinite(lag)))
    return rows


def short_gaps(sz):
    """Onsets that follow the previous onset of the same run closely (possible split annotations / tight clusters)."""
    by = {}
    for s, r, on, du, _ in sz:
        by.setdefault((s, r), []).append((on, du))
    gaps, overlap = [], 0
    for lst in by.values():
        lst.sort()
        for (o1, d1), (o2, _) in zip(lst[:-1], lst[1:]):
            gaps.append(o2 - o1); overlap += int(o2 < o1 + d1)
    gaps = np.array(gaps)
    return dict(n_same_run_pairs=int(len(gaps)), within_2min=int((gaps < 120).sum()), within_10min=int((gaps < 600).sum()),
                within_60min=int((gaps < 3600).sum()), overlapping_annotations=int(overlap),
                median_gap_min=float(np.median(gaps) / 60))


def stage_real(fresh=False):
    out_path = os.path.join(CACHE, "real.json")
    if os.path.exists(out_path) and not fresh:
        log("real: cached")
        return jload(out_path)
    runs, sz = P.load_index(ROOT)
    grid = P.build_grid(runs, sz)
    ob, ot = P.onsets_to_arrays(grid, sz)
    D = P.build_data(grid, ob, ot, last=True)
    Pn = D["P"]
    bidx = P.boot_idx(Pn)
    models = P.ORDER + P.POSTHOC
    R = {}
    nev = np.bincount(D["pid"], weights=D["y"], minlength=Pn)
    at_h = np.bincount(D["pid"], weights=D["dt"], minlength=Pn)
    durs = np.array([r[2] for r in runs])
    R["facts"] = dict(
        n_patients=Pn, n_runs=len(runs), recorded_h=float(durs.sum() / 3600), n_bins_total=int(len(grid["pid"])),
        n_bins_at_risk=int(len(D["y"])), n_bins_dropped_inside_seizure=int(grid["n_dropped"]),
        at_risk_h=float(D["dt"].sum()), n_onsets=int(len(ob)), n_event_bins=int(D["y"].sum()),
        n_bins_two_onsets=int((D["n_on"] > 1).sum()), events_lost_in_dropped_bins=float(D["lost_events"]),
        run_len_median_min=float(np.median(durs) / 60), run_len_p90_h=float(np.percentile(durs, 90) / 3600),
        run_len_max_h=float(durs.max() / 3600), frac_runs_le_65min=float(np.mean(durs <= 65 * 60)),
        frac_hours_in_runs_le_65min=float(durs[durs <= 65 * 60].sum() / durs.sum()),
        patients_recorded_ge_h={str(h): int((grid["rec_h"] >= h).sum()) for h in (24, 48, 96, 144, 192, 240)},
        rec_h_median=float(np.median(grid["rec_h"])), rec_h_max=float(grid["rec_h"].max()),
        seizures_per_patient=dict(median=float(np.median(nev)), max=float(nev.max()),
                                  top5=[(grid["subs"][i], int(nev[i]), round(float(grid["rec_h"][i]), 1))
                                        for i in np.argsort(-nev, kind="stable")[:5]],
                                  top5_share=float(np.sort(nev)[-5:].sum() / nev.sum())),
        onsets_with_earlier_onset_same_run=int((D["La"][:, -1][D["y"] > 0] > 0).sum()),
        onsets_with_earlier_onset_same_patient=int((D["Lb"][:, -1][D["y"] > 0] > 0).sum()),
    )
    R["facts"]["short_gaps"] = short_gaps(sz)
    log("real: facts", R["facts"]["n_event_bins"], "event bins")
    t = time.time()
    ll, lam, par, info = P.cv_fit(D, models)
    log("real: cv done", round(time.time() - t), "s")
    summ, llp, _ = P.summarise(D, ll, grid["pfold"], bidx)
    R["gains"] = summ
    R["heldout_ll_bits_total"] = {m: float(ll[m].sum() / P.LN2) for m in models}
    R["conv"] = {m: dict(ok=[i["ok"] for i in info[m]], gmax=[i["gmax"] for i in info[m]], nit=[i["nit"] for i in info[m]])
                 for m in models}
    R["fold_par"] = {m: [P.unpack(P.MODELS[m], th) for th in par[m]] for m in models}
    ff = P.full_fit(D, models)
    R["full_par"] = {m: P.unpack(P.MODELS[m], ff[m][0]) for m in models}
    R["full_nll_nats"] = {m: ff[m][1]["nll"] for m in models}
    R["full_conv"] = {m: ff[m][1] for m in models}
    log("real: full fits done")
    # per-patient table and diagnostics
    R["patients"] = [dict(sub=grid["subs"][i], fold=int(grid["pfold"][i]), n=int(nev[i]), rec_h=float(grid["rec_h"][i]),
                          **{f"d_{m}": float((llp[m][i] - llp["M0"][i]) / P.LN2) for m in models if m not in ("S0", "M0")})
                     for i in range(Pn)]
    mu = {m: lam[m] * D["dt"] for m in models}
    R["diag"] = {m: dict(max_p_bin=float(-np.expm1(-mu[m].max())), n_bins_p_gt_0p5=int((mu[m] > np.log(2)).sum()),
                         pred_over_obs=float((-np.expm1(-mu[m])).sum() / D["y"].sum())) for m in models}
    # forecasting skill: share of seizures inside the top 10 % highest-risk minutes
    R["capture"] = {}
    for m in models:
        R["capture"][m] = dict(
            pooled=P.capture_top(lam[m], D["dt"], D["y"]),
            pooled_ci=P.capture_boot(lam[m], D["dt"], D["y"], D["pid"], Pn, bidx),
            within_patient=P.capture_top(lam[m], D["dt"], D["y"], group=D["pid"]),
            top1pct=P.capture_top(lam[m], D["dt"], D["y"], frac=0.01),
        )
    # sensitivity: five highest-count patients removed from BOTH fitting and scoring
    top5 = np.argsort(-nev, kind="stable")[:5]
    keep_p = np.ones(Pn, bool); keep_p[top5] = False
    D5 = P.subset_data(D, keep_p[D["pid"]])
    m5 = ["M0", "M1", "M2a", "M2b", "M2ka", "M2kb"] + P.POSTHOC
    ll5, _, par5, _ = P.cv_fit(D5, m5)
    llp5 = P.per_patient(D5, ll5)
    bi5 = np.random.default_rng(P.SEED + 2).integers(0, int(keep_p.sum()), size=(P.N_BOOT, int(keep_p.sum())))
    R["refit_without_top5"] = {}
    for m in m5[1:]:
        d = (llp5[m] - llp5["M0"])[keep_p]; n5 = nev[keep_p]
        bs = d[bi5].sum(1) / n5[bi5].sum(1) / P.LN2
        r = d / n5 / P.LN2
        R["refit_without_top5"][f"{m}_vs_M0"] = dict(
            pooled=float(d.sum() / n5.sum() / P.LN2), pooled_ci=P._ci(bs),
            equal=float(r.mean()), equal_ci=P._ci(r[bi5].mean(1)))
    R["refit_without_top5_fold_par"] = {m: [P.unpack(P.MODELS[m], th) for th in par5[m]] for m in m5}
    log("real: top-5-removed refit done")
    # model-free lag tables (held-out M0 expectation as the reference)
    R["lag_table_same_run"] = lag_table(D, ll["M0"], lam["M0"], "La")
    R["lag_table_zero_gap"] = lag_table(D, ll["M0"], lam["M0"], "Lb")
    # tau table: observed vs M0-expected by recorded hours
    edges = [0, 12, 24, 48, 72, 96, 144, 192, 1e9]
    exp_m0 = -np.expm1(-lam["M0"] * D["dt"])
    R["tau_table"] = []
    for i in range(len(edges) - 1):
        s = (D["T"] >= edges[i]) & (D["T"] < edges[i + 1])
        R["tau_table"].append(dict(tau=f"{edges[i]}-{edges[i + 1] if edges[i + 1] < 1e8 else 'inf'} h",
                                   hours=float(D["dt"][s].sum()), n_pat=int(len(np.unique(D["pid"][s]))),
                                   obs=float(D["y"][s].sum()), exp_m0=float(exp_m0[s].sum())))
    R["emp_rates"] = (nev / at_h).tolist()
    jdump(R, out_path)
    return R


# ============================================================================= simulations
def _run_one(kind, i, kw):
    path = os.path.join(SIMD, f"{kind}_{i:03d}.json")
    if kind.startswith("plug"):
        r = P.plug_sim(ROOT, kind, i, kw["par"])
    else:
        r = P.sim_rep(ROOT, kind, i, **kw)
    jdump(r, path)
    return kind, i


def stage_sims(real, workers=2, fresh=False, only=None):
    from joblib import Parallel, delayed
    os.makedirs(SIMD, exist_ok=True)
    a0, b0 = real["full_par"]["M0"]["a"], real["full_par"]["M0"]["b"]
    tasks = []
    for kind in ("plugA", "plugB"):
        par = real["full_par"]["M2a" if kind == "plugA" else "M2b"]
        for i in range(N_PLUG):
            tasks.append((kind, i, dict(par=par)))
    order = ["nullA", "recL", "recS", "recP", "recLa", "nullB", "nullC", "nullAL", "nullCL", "nullBL"]
    for i in range(max(N_REP.values())):
        for kind in order:
            if i < N_REP[kind]:
                kw = dict(a0=a0, b0=b0) if kind[:5] in ("nullA", "nullB") else (
                    dict(emp_rates=real["emp_rates"]) if kind[:5] == "nullC" else {})
                tasks.append((kind, i, kw))
    if only:
        tasks = [t for t in tasks if t[0] in only]
    todo = [t for t in tasks if fresh or not os.path.exists(os.path.join(SIMD, f"{t[0]}_{t[1]:03d}.json"))]
    log(f"sims: {len(todo)} of {len(tasks)} replicates to run, {workers} workers")
    if todo:
        for k, i in Parallel(n_jobs=workers, verbose=0, return_as="generator_unordered")(
                delayed(_run_one)(*t) for t in todo):
            log("sims: done", k, i)


# ============================================================================= report
def load_sims():
    import glob
    sims = {}
    for p in sorted(glob.glob(os.path.join(SIMD, "*.json"))):
        r = jload(p)
        sims.setdefault(r["kind"], []).append(r)
    return sims


def _ms(v):
    v = np.asarray(v, float)
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0, min=float(v.min()), max=float(v.max()))


def null_summary(reps):
    reps = [r for r in reps if "gains" in r]
    out = dict(n=len(reps), onsets=_ms([r["n_onsets"] for r in reps]),
               zero_seizure_patients=_ms([r["n_zero_patients"] for r in reps]),
               conv_fail=int(sum(r["conv_fail"] for r in reps)), models={})
    for key in reps[0]["gains"]:
        if not key.endswith("_vs_M0"):
            continue
        o = {}
        for stat in ("pooled", "equal", "drop5"):
            v = np.array([r["gains"][key][stat] for r in reps])
            lo = np.array([r["gains"][key][stat + "_ci"][0] for r in reps])
            hi = np.array([r["gains"][key][stat + "_ci"][1] for r in reps])
            o[stat] = dict(**_ms(v), n_ci_above_zero=int((lo > 0).sum()), n_ci_below_zero=int((hi < 0).sum()),
                           fp_rate_above=float((lo > 0).mean()), rate_excludes_zero=float(((lo > 0) | (hi < 0)).mean()))
        out["models"][key] = o
    return out


def rec_summary(kind, reps):
    tr = P.REC_TRUTH[kind]
    ok = [r for r in reps if "gains" in r]
    out = dict(truth={k: tr[k] for k in ("base", "a", "b", "c", "w", "reset", "true")}, n=len(reps), n_analysed=len(ok),
               n_runaway=int(sum(1 for r in reps if r.get("runaway"))), n_with_capped_bins=int(sum(1 for r in ok if r["n_capped"] > 0)),
               onsets=_ms([r["n_onsets"] for r in ok]), max_patient_count=_ms([r["max_patient_count"] for r in ok]),
               conv_fail=int(sum(r["conv_fail"] for r in ok)))
    fit = [r["full_true_form"] for r in ok]
    par = {"a": (tr["a"], [f["a"] for f in fit]), "b": (tr["b"], [f["b"] for f in fit])}
    for j, S in enumerate(P.DRIFT_S):
        par[f"c[{S:g} h]"] = (tr["c"][j], [f["c"][j] for f in fit])
    for j, T in enumerate(P.TK):
        par[f"w[{T * 60:g} min]" if T < 1 else f"w[{T:g} h]"] = (tr["w"][j], [f["w"][j] for f in fit])
    out["params"] = {k: dict(truth=t, **_ms(v)) for k, (t, v) in par.items()}
    hr = np.array([P.kernel_hr(f["w"], P.HR_LAGS) for f in fit]); dr = np.array([P.drift_hr(f["c"], P.DR_TAUS) for f in fit])
    out["kernel_hr"] = dict(lag_h=P.HR_LAGS.tolist(), truth=P.kernel_hr(tr["w"], P.HR_LAGS).tolist(),
                            mean=np.exp(np.log(hr).mean(0)).tolist(), min=hr.min(0).tolist(), max=hr.max(0).tolist())
    out["drift_hr"] = dict(tau_h=P.DR_TAUS.tolist(), truth=P.drift_hr(tr["c"], P.DR_TAUS).tolist(),
                           mean=np.exp(np.log(dr).mean(0)).tolist(), min=dr.min(0).tolist(), max=dr.max(0).tolist())
    out["gains"] = {}
    for key in ok[0]["gains"]:
        v = [r["gains"][key]["pooled"] for r in ok]
        lo = [r["gains"][key]["pooled_ci"][0] for r in ok]
        out["gains"][key] = dict(**_ms(v), n_ci_above_zero=int(sum(x > 0 for x in lo)))
    ref = np.array([r["ref_gain"]["pooled"] for r in ok])
    got = np.array([r["gains"][f"{tr['true']}_vs_M0"]["pooled"] for r in ok])
    out["ref_gain_known_weights"] = _ms(ref)
    out["fitted_minus_ref"] = _ms(got - ref)
    return out


def plug_summary(reps):
    n_on = np.array([r["n_onsets"] for r in reps]); cap = np.array([r["n_capped"] for r in reps])
    return dict(n=len(reps), n_with_capped_bins=int((cap != 0).sum()), n_stopped_at_max_events=int((cap < 0).sum()),
                onsets_median=float(np.median(n_on)), onsets_min=int(n_on.min()), onsets_max=int(n_on.max()),
                max_single_patient_onsets=int(max(r["max_patient_count"] for r in reps)))


INK, INK2, GRID_C, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"        # categorical slots 1-3 of the default palette, fixed order


def _style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID_C)
    ax.tick_params(colors=INK2, labelsize=9, length=3)
    ax.grid(True, which="major", color=GRID_C, lw=0.6)
    ax.set_axisbelow(True)


def _lag_points(rows):
    x, yv, n = [], [], []
    for r in rows:
        if r.get("lo_h") is None or r["hi_h"] > 1e8 or r["lo_h"] < 10 / 60 or r["exp_m0"] < 3:
            continue
        x.append(float(np.sqrt(r["lo_h"] * r["hi_h"]))); yv.append(max(r["obs"], 0.5) / r["exp_m0"]); n.append(r["obs"])
    return np.array(x), np.array(yv), n


def plot_kernel(real, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), sharey=True, facecolor=SURF)
    panels = [("M2a", "M2ka", "lag_table_same_run", "M2a: history restarts at each run start\n(sum over earlier seizures of the same run)"),
              ("M2b", "M2kb", "lag_table_zero_gap", "M2b: zero-gap sensitivity\n(runs treated as back to back)"),
              ("L2kb", "L2ka", "lag_table_zero_gap", "Post-hoc: time since the LAST seizure only\n(L2kb zero-gap; exploratory)")]
    xt = [10 / 60, 0.5, 1, 4, 12, 24, 72]; xl = ["10 min", "30 min", "1 h", "4 h", "12 h", "24 h", "72 h"]
    max_run = real["facts"]["run_len_max_h"]
    for ax, (m, alt, lt, title) in zip(axes, panels):
        _style(ax)
        for k, fp in enumerate(real["fold_par"][m]):
            ax.plot(LAGS, P.kernel_hr(fp["w"], LAGS), color=C1, lw=1.0, alpha=0.45,
                    label="each of the 5 training folds" if k == 0 else None)
        ax.plot(LAGS, P.kernel_hr(real["full_par"][m]["w"], LAGS), color=C1, lw=2.4, label=f"{m}, all 96 patients")
        alt_lab = f"{alt} (no drift term), all 96 patients" if m != "L2kb" else "L2ka (same run only), all 96 patients"
        ax.plot(LAGS, P.kernel_hr(real["full_par"][alt]["w"], LAGS), color=C2, lw=2.0, ls=(0, (5, 2)), label=alt_lab)
        x, yv, _ = _lag_points(real[lt])
        ax.plot(x, yv, ls="none", marker="o", ms=7, mfc=C3, mec=SURF, mew=1.5,
                label="observed / expected under M0 (model-free)")
        ax.axhline(1.0, color=INK2, lw=0.9)
        if m == "M2a":
            ax.axvspan(max_run, 72, color="#d9d8d3", alpha=0.6, lw=0)
            ax.text(max_run * 1.07, 0.09, "longer than any run:\nno data, extrapolation", fontsize=8, color=INK2, va="bottom")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(10 / 60, 72); ax.set_ylim(0.08, 9)
        ax.set_xticks(xt); ax.set_xticklabels(xl); ax.minorticks_off()
        ax.set_yticks([0.1, 0.25, 0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.1", "0.25", "0.5", "1", "2", "4", "8"])
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.set_xlabel("time since the seizure", fontsize=10, color=INK2)
        ax.legend(fontsize=8, frameon=False, loc="upper right", labelcolor=INK2)
    axes[0].set_ylabel("hazard ratio after one earlier seizure\n(1 = no effect)", fontsize=10, color=INK2)
    fig.suptitle("Learned post-seizure kernel on SeizeIT2 training patients: seizure risk is raised for about 1-2 h after a seizure; "
                 "no refractory dip in the all-patient fit",
                 fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005, "In M2a/M2b the ratios of several recent seizures multiply (this is what makes those models blow up on "
             "patients with dense clusters). Thin lines: fits that leave one patient fold out. Dots are relative to M0's baseline, curves to each model's own.", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(path, dpi=150, facecolor=SURF)
    plt.close(fig)


def plot_drift(real, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9.5, 7.2), sharex=True, facecolor=SURF,
                                  gridspec_kw=dict(height_ratios=[3, 1.1]))
    _style(ax); _style(ax2)
    for m, col in (("M1", C1), ("M2b", C2)):
        for k, fp in enumerate(real["fold_par"][m]):
            ax.plot(TAUS, P.drift_hr(fp["c"], TAUS), color=col, lw=1.0, alpha=0.45)
        ax.plot(TAUS, P.drift_hr(real["full_par"][m]["c"], TAUS), color=col, lw=2.4,
                label=f"{m} drift term, all 96 patients (thin: each training fold)")
    xs, ys = [], []
    for r in real["tau_table"]:
        lo, hi = r["tau"].replace(" h", "").split("-")
        lo = float(lo); hi = 240.0 if hi == "inf" else float(hi)
        xs.append(0.5 * (lo + hi)); ys.append(r["obs"] / r["exp_m0"])
    ax.plot(xs, ys, ls="none", marker="o", ms=7, mfc=C3, mec=SURF, mew=1.5, label="observed / expected under M0, by time block (model-free)")
    ax.axhline(1.0, color=INK2, lw=0.9)
    ax.set_yscale("log"); ax.set_ylim(0.1, 10)
    ax.set_yticks([0.1, 0.25, 0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.1", "0.25", "0.5", "1", "2", "4", "8"]); ax.minorticks_off()
    ax.set_ylabel("hazard multiplier relative to the\npatient-rate baseline (1 = no drift)", fontsize=10, color=INK2)
    ax.legend(fontsize=8.5, frameon=False, loc="upper left", labelcolor=INK2)
    ax.set_title("Drift against cumulative recorded hours: none visible in the first 3 days, after that the folds disagree\n"
                 "(few patients are recorded that long, so the curve there is set by one or two people)",
                 fontsize=11, color=INK, loc="left")
    rec = np.array([p["rec_h"] for p in real["patients"]])
    ax2.step(TAUS, [(rec >= t).sum() for t in TAUS], where="post", color=INK2, lw=2)
    ax2.set_ylabel("patients still\nbeing recorded", fontsize=10, color=INK2)
    ax2.set_xlabel("cumulative recorded hours since the patient's first run (gaps between runs unknown)", fontsize=10, color=INK2)
    ax2.set_xlim(0, 240); ax2.set_ylim(0, 100); ax2.set_xticks(np.arange(0, 241, 24))
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURF)
    plt.close(fig)


def _g(v, nd=3):
    return f"{v:+.{nd}f}"


def _gc(d, stat="pooled", nd=3):
    return f"{d[stat]:+.{nd}f} [{d[stat + '_ci'][0]:+.{nd}f}, {d[stat + '_ci'][1]:+.{nd}f}]"


def _table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


LABEL = {"M0_vs_S0": "M0 patient rate, vs S0 constant rate", "M1_vs_M0": "M1 = M0 x drift",
         "M2a_vs_M0": "M2a = M1 x kernel, history restarts each run", "M2b_vs_M0": "M2b = M1 x kernel, zero-gap",
         "M2ka_vs_M0": "M2ka = M0 x kernel (no drift), restarts each run", "M2kb_vs_M0": "M2kb = M0 x kernel (no drift), zero-gap",
         "L2ka_vs_M0": "POST-HOC L2ka = M0 x last-seizure kernel, same run", "L2kb_vs_M0": "POST-HOC L2kb = M0 x last-seizure kernel, zero-gap",
         "M2a_vs_M1": "M2a vs M1 (kernel on top of drift)", "M2b_vs_M1": "M2b vs M1 (kernel on top of drift)"}
NULL_LABEL = {"nullA": "A: gamma rates (matched to the real M0 fit)", "nullB": "B: gamma rates, every patient forced to have >= 1 seizure",
              "nullC": "C: each patient's rate = their real seizures / real hours"}


def make_md(real, S):
    F = real["facts"]; G = real["gains"]; C = real["capture"]; W5 = real["refit_without_top5"]
    L = []
    A = L.append
    main_keys = ["M0_vs_S0", "M1_vs_M0", "M2a_vs_M0", "M2b_vs_M0", "M2ka_vs_M0", "M2kb_vs_M0"]
    post_keys = ["L2ka_vs_M0", "L2kb_vs_M0"]
    pat = {p["sub"]: p for p in real["patients"]}
    worst = sorted(real["patients"], key=lambda p: p["d_M2b"])[:3]
    worst1 = sorted(real["patients"], key=lambda p: p["d_M1"])[0]
    nA, nB, nC = (S["null"].get(k) for k in ("nullA", "nullB", "nullC"))
    sg = F["short_gaps"]
    lt = {r["lag"]: r for r in real["lag_table_zero_gap"]}
    lts = {r["lag"]: r for r in real["lag_table_same_run"]}
    insample = lambda m: (real["full_nll_nats"]["M0"] - real["full_nll_nats"][m]) / F["n_event_bins"] / P.LN2

    A("# Proposal 2, annotation-only pilot: patient rate, drift and post-seizure clustering\n")
    A("Everything here uses seizure annotations and run durations only (no signals), on the 96 training patients "
      "(sub-001..096). The test split was never read. All numbers are produced by `scripts/run_p2ev.py` "
      "(model code in `src/p2ev.py`) and stored in `results/p2ev.json`. Gains are held-out log-likelihood per seizure in bits "
      "(positive = better forecast than the reference model); intervals are 95% patient-bootstrap intervals (2,000 draws, patients resampled, model fits held fixed).\n")

    A("## Bottom line\n")
    K = fields(real, S)
    A(NARRATIVE_TOP.format(**K))

    A("## Data and set-up\n")
    A(f"- {F['n_patients']} patients, {F['n_runs']} runs, {F['recorded_h']:.0f} recorded hours, {F['n_onsets']} seizure onsets. "
      f"Every training patient has at least one seizure (median {F['seizures_per_patient']['median']:.0f}, maximum {F['seizures_per_patient']['max']:.0f}); "
      f"the five highest-count patients hold {100 * F['seizures_per_patient']['top5_share']:.0f}% of all seizures: "
      + ", ".join(f"{s} ({n} in {h:.0f} h)" for s, n, h in F["seizures_per_patient"]["top5"]) + ".")
    A(f"- Grid: {F['n_bins_total']:,} one-minute bins; {F['n_bins_dropped_inside_seizure']} bins lying wholly inside an ongoing seizure were dropped, "
      f"leaving {F['n_bins_at_risk']:,} at-risk bins ({F['at_risk_h']:.0f} h). The last bin of a run is usually shorter than a minute; its true length is used as exposure. "
      f"{F['n_bins_two_onsets']} bin holds two onsets and is counted as one event, so the likelihood sees {F['n_event_bins']} events.")
    A(f"- Runs are short: the median run is {F['run_len_median_min']:.0f} min, {100 * F['frac_runs_le_65min']:.0f}% of runs are 65 min or shorter "
      f"(they hold {100 * F['frac_hours_in_runs_le_65min']:.0f}% of the hours), the longest is {F['run_len_max_h']:.1f} h. "
      f"So the run-restart variant (M2a) cannot see anything slower than a day and loses history often: "
      f"{F['onsets_with_earlier_onset_same_run']} of {F['n_event_bins']} event bins have an earlier seizure in the same run, "
      f"{F['onsets_with_earlier_onset_same_patient']} have one earlier in the same patient.")
    A(f"- Close pairs: of {sg['n_same_run_pairs']} consecutive same-run onset pairs, {sg['within_2min']} are less than 2 min apart, {sg['within_10min']} less than 10 min, "
      f"{sg['within_60min']} less than 1 h; {sg['overlapping_annotations']} pairs overlap (the next onset is annotated before the previous seizure ends). "
      f"Some of the very short gaps may be one clinical event annotated as several rows; that cannot be told apart from true clusters with annotations alone.")
    A(f"- Recording length: median {F['rec_h_median']:.0f} h per patient, maximum {F['rec_h_max']:.0f} h. Patients still being recorded after 48 h: {F['patients_recorded_ge_h']['48']}; "
      f"after 96 h: {F['patients_recorded_ge_h']['96']}; after 144 h: {F['patients_recorded_ge_h']['144']}; after 192 h: {F['patients_recorded_ge_h']['192']}.")
    A("- Patient clock tau = cumulative recorded time since the patient's first run, runs in run-number order. Real gaps between runs are unknown (all timestamps are 2000-01-01).")
    A("- Models (all causal; rate per hour, P(onset in bin) = 1 - exp(-rate x bin length)):")
    A("  - S0: one constant population rate.")
    A("  - M0: rate = (a + N_before) / (b + T_before), N_before = the patient's onsets in all earlier bins (earlier runs included, as the task defines it), T_before = recorded hours so far. "
      f"Fitted on all 96 patients: a = {real['full_par']['M0']['a']:.2f}, b = {real['full_par']['M0']['b']:.1f} h (a new patient starts at {real['full_par']['M0']['a'] / real['full_par']['M0']['b']:.3f} seizures/h).")
    A("  - M1: M0 x exp(f(tau)), f(tau) = sum_j c_j (1 - exp(-tau/S_j)), S_j = 6, 24, 72, 240 h (4 parameters, smooth, f(0) = 0, saturating).")
    A("  - M2a / M2b: M1 x exp(sum_k w_k g_k), g_k = sum over earlier onsets of exp(-(t - t_i)/T_k), T_k = 10 min, 1 h, 4 h, 12 h, 48 h, weights free in sign. "
      "M2a restarts the history at each run start (hard rule 4); M2b is the named zero-gap sensitivity run.")
    A("  - M2ka / M2kb: the same kernels on M0 without the drift term.")
    A(f"  - Drift and kernel weights carry a light ridge penalty (0.5 x {P.RIDGE} x sum of squares, in nats). The penalty is not part of the reported held-out likelihood.")
    A("- **Departure from the proposal, as instructed:** the proposal writes the kernel as an ADDITIVE term outside the exponential. With weights free in sign that intensity "
      "can go negative when the kernel dips, so this pilot keeps the kernel inside the exponent (a hazard ratio). That choice has its own serious problem, reported below: "
      "the hazard ratios of several recent seizures multiply.")
    A("- Fit: maximum likelihood on 4 patient folds, scored on the 5th (folds from `src/folds.py`), the five held-out folds pooled.\n")

    A("## Result 1: held-out gain on the real data (pre-specified models)\n")
    rows = []
    for k in main_keys:
        g = G[k]
        rows.append([LABEL[k], _gc(g), _gc(g, "equal"), _gc(g, "drop5"),
                     _gc(W5[k]) if k in W5 else "n/a", f"{100 * g['frac_pat_pos']:.0f}%",
                     ", ".join(_g(v, 2) for v in g["by_fold"])])
    A(_table(["model (gain over M0 unless stated)", "pooled", "each patient weighted equally", "top-5 patients removed from scoring",
              "top-5 removed from fitting and scoring", "patients with a gain", "per fold 0-4"], rows))
    A("")
    A("Bits per seizure, 95% patient-bootstrap interval. \"Equal\" = mean over patients of that patient's gain per seizure. "
      f"In-sample (fitted and scored on all 96 patients) the kernel looks useful: M2b improves on M0 by {_g(insample('M2b'))} bits per seizure and M2a by {_g(insample('M2a'))}; "
      f"M1 improves on M0 by only {_g(insample('M1'))}. The held-out numbers above are the ones that count.\n")
    A("Where the held-out loss comes from (M2b minus M0, total bits per patient; the whole cohort sums to "
      f"{G['M2b_vs_M0']['total_bits']:+.0f} bits):\n")
    A(_table(["patient", "fold", "seizures", "recorded h", "M1", "M2a", "M2b", "M2kb", "post-hoc L2kb"],
             [[p["sub"], p["fold"], p["n"], f"{p['rec_h']:.0f}", f"{p['d_M1']:+.1f}", f"{p['d_M2a']:+.1f}", f"{p['d_M2b']:+.1f}",
               f"{p['d_M2kb']:+.1f}", f"{p['d_L2kb']:+.1f}"] for p in sorted(real["patients"], key=lambda p: p["d_M2b"])[:4]
              + sorted(real["patients"], key=lambda p: -p["d_M2b"])[:3]]))
    A("")
    D = real["diag"]
    A(f"The mechanism: under M2a/M2b the model predicts a seizure probability above 0.5 for a single minute in {D['M2a']['n_bins_p_gt_0p5']} / {D['M2b']['n_bins_p_gt_0p5']} held-out bins "
      f"(maximum {D['M2b']['max_p_bin']:.2f}); M0 never exceeds {D['M0']['max_p_bin']:.3f}. Those bins belong to patients with several seizures within minutes, where the per-seizure "
      "hazard ratios multiply.\n")

    A("## Result 2: plain-language forecasting skill\n")
    A("Share of all seizures that fall in the 10% of minutes each model rates as highest risk (held-out predictions).\n")
    rows = [["S0 constant rate", "10% by construction", "10%", "1% by construction"]]
    for m in ["M0", "M1", "M2a", "M2b", "M2ka", "M2kb", "L2ka", "L2kb"]:
        c = C[m]
        rows.append([m + (" (post-hoc)" if m.startswith("L") else ""), f"{100 * c['pooled']:.0f}% [{100 * c['pooled_ci'][0]:.0f}, {100 * c['pooled_ci'][1]:.0f}]",
                     f"{100 * c['within_patient']:.0f}%", f"{100 * c['top1pct']:.0f}%"])
    A(_table(["model", "top 10% of all minutes, patients pooled", "top 10% of each patient's own minutes", "top 1% of all minutes, pooled"], rows))
    A("")
    A("The pooled column is mostly \"which patient is this\": the minutes of high-rate patients fill the top 10%. The within-patient column removes that and asks only about timing. "
      "The interval is a patient bootstrap with the risk threshold held fixed. "
      f"(S0 is constant within a training fold; ranked across folds it scores {100 * C['S0']['pooled']:.0f}%, an artefact of the fold rates differing, so the by-construction value is shown.)\n")

    A("## Result 3: what the data look like without any kernel model\n")
    A("Observed seizures against the number M0 expected (held-out M0), by time since the patient's previous seizure. Zero-gap clock (runs back to back):\n")
    def lagrows(tab):
        return [[r["lag"], f"{r['hours']:.0f}", f"{r['obs']:.0f}", f"{r['exp_m0']:.1f}", f"{r['obs'] / max(r['exp_m0'], 1e-9):.2f}", r["n_pat"],
                 f"{100 * r['top2_share']:.0f}%", (f"{r['obs_wo_top2'] / r['exp_m0_wo_top2']:.2f}" if r["exp_m0_wo_top2"] > 3 else "n/a")]
                for r in tab if r["hours"] > 0]
    hd = ["time since previous seizure", "hours at risk", "observed", "expected under M0", "observed / expected", "patients with an event",
          "share from the top 2 patients", "observed / expected without those 2"]
    A(_table(hd, lagrows(real["lag_table_zero_gap"])))
    A("\nSame, counting only earlier seizures of the same run:\n")
    A(_table(hd, lagrows(real["lag_table_same_run"])))
    A("\nReading: there are clearly more seizures than M0 expects in the first one to two hours after a seizure and clearly fewer once several hours have passed without one. "
      "Two thirds of the events in the first 10 minutes come from two patients; without them the excess in the first half hour is still there but smaller "
      "(that last column removes the two largest contributors of each row, which by itself pulls the ratio down, so read it as a lower bound). "
      "The deficit at long lags is spread over many patients. In the same-run table, M0 expects too many seizures in runs that have had none yet (ratio "
      f"{lts['no earlier seizure']['obs'] / lts['no earlier seizure']['exp_m0']:.2f}): the running patient rate carried in from earlier runs is too sticky. "
      "Both patterns say that a patient's rate changes over hours to days, which a single cumulative average cannot follow.\n")
    A("Observed against M0-expected by cumulative recorded time (this is what the drift term has to explain):\n")
    A(_table(["recorded hours so far", "hours at risk", "patients contributing", "observed", "expected under M0", "observed / expected"],
             [[r["tau"], f"{r['hours']:.0f}", r["n_pat"], f"{r['obs']:.0f}", f"{r['exp_m0']:.1f}", f"{r['obs'] / r['exp_m0']:.2f}"] for r in real["tau_table"]]))
    A("")

    A("## Result 4 (post-hoc, exploratory): a kernel that cannot multiply\n")
    A(NARRATIVE_POSTHOC.format(**K))
    rows = []
    for kind, lab in (("nullAL", NULL_LABEL["nullA"]), ("nullBL", NULL_LABEL["nullB"]), ("nullCL", NULL_LABEL["nullC"])):
        if kind in S["null"]:
            for key in ("L2ka_vs_M0", "L2kb_vs_M0"):
                o = S["null"][kind]["models"][key]
                rows.append([lab, key.split("_")[0], S["null"][kind]["n"], f"{o['pooled']['mean']:+.4f} ({o['pooled']['min']:+.3f} to {o['pooled']['max']:+.3f})",
                             f"{o['pooled']['n_ci_above_zero']}/{S['null'][kind]['n']}", f"{o['equal']['n_ci_above_zero']}/{S['null'][kind]['n']}",
                             f"{o['drop5']['n_ci_above_zero']}/{S['null'][kind]['n']}"])
    A(_table(["null world (no drift, no clustering)", "model", "replicates", "pooled gain over M0: mean (range)", "pooled interval above 0",
              "equal-weight interval above 0", "top-5-removed interval above 0"], rows))
    A("")

    A("## Controlled check 1: recovery of known parameters\n")
    A(NARRATIVE_REC_INTRO.format(**K))
    REC_LAB = {"recP": "R0: exact model form (updating patient rate) x drift x refractory-only kernel, zero-gap; fitted with M2b",
               "recL": "R1: fixed gamma patient rates x drift x dip-then-rise kernel, zero-gap; fitted with M2b",
               "recLa": "R2: as R1 but history restarts at each run start; fitted with M2a",
               "recS": "R3: fixed gamma patient rates x drift x short excitation only (the shape the real fit prefers), zero-gap; fitted with M2b"}
    for kind in ("recP", "recL", "recLa", "recS"):
        if kind not in S["recovery"]:
            continue
        r = S["recovery"][kind]
        A(f"**{REC_LAB[kind]}** ({r['n_analysed']} of {r['n']} replicates analysed; {r['n_runaway']} ran away, {r['n_with_capped_bins']} hit the probability cap; "
          f"{r['onsets']['mean']:.0f} onsets per replicate on average, range {r['onsets']['min']:.0f}-{r['onsets']['max']:.0f}).\n")
        kh = r["kernel_hr"]; dh = r["drift_hr"]
        lagn = ["1 min", "10 min", "30 min", "1 h", "4 h", "12 h", "48 h"]
        A(_table(["kernel hazard ratio at"] + lagn,
                 [["truth"] + [f"{v:.2f}" for v in kh["truth"]],
                  ["fitted, geometric mean"] + [f"{v:.2f}" for v in kh["mean"]],
                  ["fitted, min-max over replicates"] + [f"{a:.2f}-{b:.2f}" for a, b in zip(kh["min"], kh["max"])]]))
        A("")
        A(_table(["drift multiplier at recorded hours"] + [f"{t:.0f} h" for t in dh["tau_h"]],
                 [["truth"] + [f"{v:.2f}" for v in dh["truth"]],
                  ["fitted, geometric mean"] + [f"{v:.2f}" for v in dh["mean"]],
                  ["fitted, min-max over replicates"] + [f"{a:.2f}-{b:.2f}" for a, b in zip(dh["min"], dh["max"])]]))
        A("")
        A(_table(["parameter"] + list(r["params"].keys()),
                 [["truth"] + [f"{v['truth']:.2f}" for v in r["params"].values()],
                  ["fitted mean"] + [f"{v['mean']:.2f}" for v in r["params"].values()],
                  ["fitted sd"] + [f"{v['sd']:.2f}" for v in r["params"].values()]]))
        A("")
        tk = f"{r['truth']['true']}_vs_M0"
        gl = "; ".join(f"{k.replace('_vs_', ' over ')}: mean {v['mean']:+.3f} (sd {v['sd']:.3f}), interval above zero in {v['n_ci_above_zero']}/{r['n_analysed']}"
                       for k, v in r["gains"].items())
        A(f"Held-out gain, bits per seizure. {gl}. Reference with the true drift and kernel weights plugged in (only a, b fitted): "
          f"mean {r['ref_gain_known_weights']['mean']:+.3f} (sd {r['ref_gain_known_weights']['sd']:.3f}); fitted {r['truth']['true']} minus that reference: "
          f"mean {r['fitted_minus_ref']['mean']:+.3f} (sd {r['fitted_minus_ref']['sd']:.3f}).\n")
    A(NARRATIVE_REC_OUT.format(**K))

    A("## Controlled check 2: null worlds (patients differ, no drift, no clustering)\n")
    A(NARRATIVE_NULL_INTRO.format(**K))
    rows = []
    for kind in ("nullA", "nullB", "nullC"):
        if kind not in S["null"]:
            continue
        n = S["null"][kind]["n"]
        for key, o in S["null"][kind]["models"].items():
            rows.append([NULL_LABEL[kind], key.split("_")[0], n, f"{o['pooled']['mean']:+.4f} ({o['pooled']['min']:+.3f} to {o['pooled']['max']:+.3f})",
                         f"{o['pooled']['n_ci_above_zero']}/{n}", f"{o['pooled']['n_ci_below_zero']}/{n}",
                         f"{o['equal']['n_ci_above_zero']}/{n}", f"{o['drop5']['n_ci_above_zero']}/{n}"])
    A(_table(["null world", "model vs M0", "replicates", "pooled gain: mean (range), bits/seizure", "pooled interval above 0 (false positive)",
              "pooled interval below 0", "equal-weight interval above 0", "top-5-removed interval above 0"], rows))
    A("")
    A(NARRATIVE_NULL_OUT.format(**K))

    A("## Interpretation plots\n")
    A("- `results/p2ev_kernel.png`: learned kernel as a hazard ratio against time since a single seizure (10 min to 72 h), M2a and M2b, each with the five fold fits, "
      "plus the post-hoc last-seizure kernel. Green dots are the model-free observed/expected ratios from Result 3.")
    A("- `results/p2ev_drift.png`: drift multiplier against recorded hours for M1 and M2b with fold spread, and how many patients are still recorded at each point.\n")
    A(NARRATIVE_PLOTS.format(**K))

    A("## What this implies for Proposal 2\n")
    A(NARRATIVE_IMPL.format(**K))
    A("## Limits of this pilot\n")
    A(NARRATIVE_LIMITS.format(**K))
    return "\n".join(L) + "\n"


def _fp(S, stat, kinds, side="above"):
    k = n = 0
    for kind in kinds:
        if kind in S["null"]:
            for key, o in S["null"][kind]["models"].items():
                k += o[stat]["n_ci_" + side + "_zero"]; n += S["null"][kind]["n"]
    return f"{k} of {n}"


def _null_ext(S, kinds, which):
    v = [o["pooled"][which] for kind in kinds if kind in S["null"] for o in S["null"][kind]["models"].values()]
    return (max(v) if which == "max" else min(v)) if v else float("nan")


def fields(real, S):
    """Every number quoted in the narrative text, computed from the results."""
    F = real["facts"]; G = real["gains"]; C = real["capture"]; W5 = real["refit_without_top5"]
    worst = sorted(real["patients"], key=lambda p: p["d_M2b"])[:3]
    worst1 = sorted(real["patients"], key=lambda p: p["d_M1"])[0]
    lt = {r["lag"]: r for r in real["lag_table_zero_gap"]}
    rat = lambda k: lt[k]["obs"] / lt[k]["exp_m0"]
    pre = ("nullA", "nullB", "nullC"); post = ("nullAL", "nullBL", "nullCL")
    nA, nB, nC = (S["null"].get(k) for k in pre)
    hrs = lambda w, lags: ", ".join(f"{v:.2f}" for v in P.kernel_hr(w, lags))
    K = dict(
        m0=_gc(G["M0_vs_S0"]), m1=_gc(G["M1_vs_M0"]), m2a=_gc(G["M2a_vs_M0"]), m2b=_gc(G["M2b_vs_M0"]),
        m2kb=_gc(G["M2kb_vs_M0"]), m2kb_eq=_gc(G["M2kb_vs_M0"], "equal"), m2kb_d5=_gc(G["M2kb_vs_M0"], "drop5"),
        m2b_d5=_gc(G["M2b_vs_M0"], "drop5"), m2b_refit=_gc(W5["M2b_vs_M0"]), m2kb_refit=_gc(W5["M2kb_vs_M0"]),
        l2kb=_gc(G["L2kb_vs_M0"]), l2ka=_gc(G["L2ka_vs_M0"]), l2kb_eq=_gc(G["L2kb_vs_M0"], "equal"), l2ka_eq=_gc(G["L2ka_vs_M0"], "equal"),
        l2kb_d5=_gc(G["L2kb_vs_M0"], "drop5"), l2ka_d5=_gc(G["L2ka_vs_M0"], "drop5"),
        l2kb_refit=_gc(W5["L2kb_vs_M0"]), l2ka_refit=_gc(W5["L2ka_vs_M0"]),
        folds_b=", ".join(_g(v, 2) for v in G["L2kb_vs_M0"]["by_fold"]), folds_a=", ".join(_g(v, 2) for v in G["L2ka_vs_M0"]["by_fold"]),
        maxp=f"{real['diag']['L2kb']['max_p_bin']:.2f}",
        w1=worst[0]["sub"], w1n=worst[0]["n"], w1d=f"{worst[0]['d_M2b']:+.0f}", w2=worst[1]["sub"], w2n=worst[1]["n"],
        w2d=f"{worst[1]['d_M2b']:+.0f}", m2b_tot=f"{G['M2b_vs_M0']['total_bits']:+.0f}",
        d1=worst1["sub"], d1d=f"{-worst1['d_M1']:.0f}", m1_tot=f"{-G['M1_vs_M0']['total_bits']:.0f}",
        r0=f"{rat('0-10 min'):.1f}", r1=f"{rat('10-30 min'):.1f}", r2=f"{rat('30-60 min'):.1f}", r3=f"{rat('1-2 h'):.1f}",
        r24=f"{rat('24-72 h'):.2f}", o24=f"{lt['24-72 h']['obs']:.0f}", e24=f"{lt['24-72 h']['exp_m0']:.0f}",
        tau_dev=f"{100 * max(abs(r['obs'] / r['exp_m0'] - 1) for r in real['tau_table'][:4]):.0f}",
        frac_l=f"{100 * G['L2kb_vs_M0']['pooled'] / G['M0_vs_S0']['pooled']:.0f}%",
        cap_m0=f"{100 * C['M0']['pooled']:.0f}", cap_m2b=f"{100 * C['M2b']['pooled']:.0f}", cap_l=f"{100 * C['L2kb']['pooled']:.0f}",
        wp_m0=f"{100 * C['M0']['within_patient']:.0f}", wp_m2b=f"{100 * C['M2b']['within_patient']:.0f}", wp_l=f"{100 * C['L2kb']['within_patient']:.0f}",
        plugA=S["plug"]["plugA"]["n_with_capped_bins"], plugAn=S["plug"]["plugA"]["n"],
        plugB=S["plug"]["plugB"]["n_with_capped_bins"], plugBn=S["plug"]["plugB"]["n"],
        plugAmax=S["plug"]["plugA"]["max_single_patient_onsets"], plugBmax=S["plug"]["plugB"]["max_single_patient_onsets"],
        plugAmed=f"{S['plug']['plugA']['onsets_median']:.0f}", plugBmed=f"{S['plug']['plugB']['onsets_median']:.0f}",
        top5=f"{100 * F['seizures_per_patient']['top5_share']:.0f}", n96=F["patients_recorded_ge_h"]["96"],
        fp_pooled=_fp(S, "pooled", pre), fp_pooled_all=_fp(S, "pooled", pre), neg_pooled=_fp(S, "pooled", pre, "below"),
        fp_equal_A=_fp(S, "equal", ("nullA",)), fp_equal_B=_fp(S, "equal", ("nullB",)), fp_equal_C=_fp(S, "equal", ("nullC",)),
        fp_drop5_A=_fp(S, "drop5", ("nullA",)), fp_drop5_B=_fp(S, "drop5", ("nullB",)), fp_drop5_C=_fp(S, "drop5", ("nullC",)),
        fp_drop5_all=_fp(S, "drop5", pre),
        fp_pooled_L=_fp(S, "pooled", post), fp_equal_L=_fp(S, "equal", post), fp_drop5_L=_fp(S, "drop5", post),
        null_max=f"{_null_ext(S, pre, 'max'):+.3f}", null_min=f"{_null_ext(S, pre, 'min'):+.3f}", null_max_L=f"{_null_ext(S, post, 'max'):+.3f}",
        l2kb_real=f"{G['L2kb_vs_M0']['pooled']:+.3f}",
        onA=f"{nA['onsets']['mean']:.0f}" if nA else "n/a", onB=f"{nB['onsets']['mean']:.0f}" if nB else "n/a",
        onC=f"{nC['onsets']['mean']:.0f}" if nC else "n/a", zA=f"{nA['zero_seizure_patients']['mean']:.0f}" if nA else "n/a",
        hr_a=hrs(real["full_par"]["M2a"]["w"], [1 / 60, 10 / 60, 0.5, 1, 4, 12]),
        hr_b=hrs(real["full_par"]["M2b"]["w"], [1 / 60, 10 / 60, 0.5, 1, 4, 12, 48]),
        hr_b4=hrs(real["fold_par"]["M2b"][4]["w"], [1 / 60, 10 / 60, 0.5, 1, 4, 12, 48]),
        hr_l=hrs(real["full_par"]["L2kb"]["w"], [1 / 60, 10 / 60, 0.5, 1, 4, 12, 48, 72]),
        dr_1=", ".join(f"{v:.2f}" for v in P.drift_hr(real["full_par"]["M1"]["c"], [24, 48, 96, 144, 192])),
        dr_rng=", ".join(f"{min(P.drift_hr(fp['c'], [t])[0] for fp in real['fold_par']['M1']):.2f}-{max(P.drift_hr(fp['c'], [t])[0] for fp in real['fold_par']['M1']):.2f}"
                         for t in (24, 48, 96, 144, 192)),
        f4=", ".join(f"{p['sub']} ({p['n']} seizures)" for p in sorted(real["patients"], key=lambda p: -p["n"]) if p["fold"] == 4 and p["n"] >= 20),
        maxrun=f"{F['run_len_max_h']:.1f}",
        m0p=f"{G['M0_vs_S0']['pooled']:.1f}", l2kbp=f"{G['L2kb_vs_M0']['pooled']:.1f}",
        ins_m1=f"{(real['full_nll_nats']['M0'] - real['full_nll_nats']['M1']) / F['n_event_bins'] / P.LN2:+.4f}",
        maxgrad=f"{max(max(v['gmax']) for v in real['conv'].values()):.3f}",
        l_a=f"{real['full_par']['L2kb']['a']:.2f}", l_b=f"{real['full_par']['L2kb']['b']:.1f}",
    )
    for kind in ("recP", "recL", "recLa", "recS"):
        r = S["recovery"].get(kind)
        if r is None:
            K.update({f"{kind}_gain": "n/a", f"{kind}_ref": "n/a", f"{kind}_rng": "n/a"}); continue
        g = r["gains"][f"{r['truth']['true']}_vs_M0"]
        K[f"{kind}_gain"] = f"{g['mean']:+.3f} on average (interval above zero in {g['n_ci_above_zero']} of {r['n_analysed']} replicates)"
        K[f"{kind}_ref"] = f"{r['ref_gain_known_weights']['mean']:+.3f}"
        K[f"{kind}_rng"] = f"{g['min']:+.3f} to {g['max']:+.3f}"
    rm = [r["gains"][f"{r['truth']['true']}_vs_M0"]["max"] for r in S["recovery"].values()]
    K["rec_max"] = f"{max(rm):+.3f}" if rm else "n/a"
    return K


NARRATIVE_TOP = """**Short version: in the form written, the events-only part of Proposal 2 mostly does not hold up. The patient rate carries almost all of the skill, drift shows none, and the clustering kernel as specified forecasts no better than having no kernel on held-out patients (point estimate worse). There is a real clustering signal underneath, but it is modest, concentrated in a few patients, and only shows up with a differently built kernel that was added after the fact.**

Answer to the pre-fixed events-only question ("do drift (M1) and clustering (M2) add held-out log-likelihood over a patient-rate baseline (M0)?"): no for drift, no for clustering as specified.

1. **The patient rate is the big effect.** M0 beats one constant population rate by {m0} bits per seizure. The 10% of minutes M0 rates riskiest contain {cap_m0}% of all seizures. That skill is about who the patient is, not about when: inside a patient, M0's top 10% of minutes contain only {wp_m0}% of that patient's seizures (chance is 10%).
2. **No evidence that drift helps.** M1 against M0: {m1}, slightly but reliably worse. Observed and M0-expected seizure counts agree to within {tau_dev}% in every block of the first 72 recorded hours. Beyond 96 h only {n96} of the 96 patients are still recorded and the fitted curve is set by one or two people: {d1} alone accounts for {d1d} of the {m1_tot} bits M1 loses. One caveat from the recovery check: because the patient rate itself keeps updating, it absorbs most of a sustained drift, so this test is mainly sensitive to early changes and had little power for a slow, lasting one.
3. **The clustering kernel as specified fails on held-out patients.** M2a: {m2a}; M2b: {m2b}. Neither interval excludes zero and both point estimates are negative. Two patients with dense clusters produce the loss ({w1}, {w1n} seizures: {w1d} bits; {w2}, {w2n} seizures: {w2d} bits; whole cohort {m2b_tot} bits). The cause is structural: with the kernel inside the exponent, the hazard ratios of all recent seizures multiply, so inside a cluster the model predicts a near-certain seizure minute after minute. Used as a simulator, the model fitted to the real data runs away (one patient producing hundreds to thousands of seizures) in {plugA} of {plugAn} simulated cohorts with the M2a fit and {plugB} of {plugBn} with the M2b fit.
4. **There is a clustering signal underneath, and it is modest.** With no kernel model at all, seizures occur {r0} times as often as M0 expects in the 10 minutes after a seizure, {r1} times at 10-30 min, {r2} times at 30-60 min and {r3} times at 1-2 h. After 24-72 h without a seizure they occur {r24} times as often ({o24} observed, {e24} expected). A post-hoc kernel that looks only at the most recent seizure, so that nothing multiplies, gains {l2kb} bits per seizure over M0 under the zero-gap assumption and is positive in all five folds. The version that respects run boundaries gains {l2ka}, not distinguishable from zero. For scale, the zero-gap gain is {frac_l} of what the patient rate alone gives. In forecasting terms the kernels help with timing inside a patient (top 10% of each patient's own minutes: {wp_m2b}% of seizures for M2b, {wp_l}% post-hoc, 10% by chance) but barely move the pooled figure ({cap_m0}% for M0, {cap_m2b}% for M2b, {cap_l}% post-hoc).
5. **No refractory dip.** The all-patient kernels start above 1 and decay; they do not dip and then rise. Only the fit that leaves out the fold with the two most cluster-heavy patients starts near 1 and peaks later, and even it does not go clearly below 1. Annotations cannot settle this, because very close onsets may be one clinical event entered as several rows.
6. **The positive-looking secondary numbers cannot be trusted.** With each patient weighted equally, or with the five highest-count patients ({top5}% of all seizures) removed, M2 shows small positive gains (M2kb equal-weight {m2kb_eq}; M2b top-5 removed from scoring {m2b_d5}, from fitting and scoring {m2b_refit}). The null simulations show why not to lean on them: in worlds with no clustering at all, the equal-weight interval sat above zero in {fp_equal_C} model-replicates when the patients' rates were the real, non-gamma ones, and the top-5-removed interval in {fp_drop5_C} in that same world. Only the pooled interval behaved ({fp_pooled_all} false positives over all null worlds), and the pooled result for the pre-specified models is null.
7. **Controls.** Null worlds: pooled gains over M0 were about zero and mostly slightly negative for every model (largest single value {null_max} for the pre-specified models and {null_max_L} for the post-hoc ones, against {l2kb_real} for the post-hoc model on the real data). Recovery: the kernel shape is recovered from simulated data, but clustering that is stable in this model family is worth at most a few hundredths of a bit per seizure, which a cohort of this size mostly cannot detect.
"""

NARRATIVE_POSTHOC = """This model was added after the pre-specified results were seen, to find out whether M2 fails because of the multiplying kernel or because there is no clustering. It is exploratory and does not count as a pre-specified pass. L2k uses the same five exponentials, but of the time since the most recent earlier seizure only, so the hazard ratio is bounded (largest held-out probability for a single minute: {maxp}).

- L2kb (zero-gap): pooled {l2kb}; equal-weight {l2kb_eq}; top-5 removed from scoring {l2kb_d5}; top-5 removed from fitting and scoring {l2kb_refit}; per fold {folds_b}.
- L2ka (same run only, respects hard rule 4): pooled {l2ka}; equal-weight {l2ka_eq}; top-5 removed from scoring {l2ka_d5}; from fitting and scoring {l2ka_refit}; per fold {folds_a}.

Three cautions. (1) Only the zero-gap version clears zero, and the zero-gap assumption cannot be checked here because the real gaps are unknown. (2) Much of its gain comes from long lags: the fitted hazard ratio drops below 1 once several hours have passed since the last seizure (see the kernel plot). That says "a patient who has been quiet for a day is less likely to seize than their running average suggests", which is a slowly changing patient rate (for example medication restored once enough seizures were recorded), not a post-seizure physiological effect. (3) It was chosen after looking at the data.

The same simulated null datasets as in controlled check 2, scored with these two models:
"""

NARRATIVE_REC_INTRO = """The obvious recovery test, simulating from the model fitted to the real data, cannot be used: that model is not a stable process. Simulated on the real exposure with the fitted parameters, at least one patient ran into the simulator's probability cap (0.5 per minute) in {plugA} of {plugAn} cohorts for the M2a fit (up to {plugAmax} onsets in a single patient) and {plugB} of {plugBn} for the M2b fit (up to {plugBmax}); the median cohort had {plugAmed} / {plugBmed} onsets against 702 real ones. Design tests (8 seeds each, `scratch/p2ev/t4.py` and `t5.py`, fixed gamma patient rates, zero-gap) gave the same picture for dip-then-rise kernels: a kernel peaking at a hazard ratio of 1.66 or 1.47 hit the cap in 8 of 8 cohorts, 1.34 in 5 of 8, 1.23 in 1 of 8. With the exact model form (updating patient rate), every dip-then-rise kernel tried ran away. This is a property of putting a summed kernel inside the exponent, not of the data.

The recovery truths were therefore chosen to be stable. Each is simulated on the real exposure structure (same patients, runs and durations) and analysed with exactly the code used for the real data.
"""
NARRATIVE_REC_OUT = """Reading of the recovery check:

- **The kernel shape is recovered.** In all four worlds the fitted kernel follows the true one (tables above). The refractory dip in the first minutes is found in R0, R1 and R2 and the short excitation in R3. The small later rise in R1/R2 (true peak hazard ratio 1.23) is recovered on average but varies between replicates, and for M2a (R2) the kernel at 48 h is poorly pinned down, as expected when no run is longer than a day.
- **The drift curve is recovered only when the model form is exactly right.** In R0 the fitted multiplier tracks the truth at every time point. In R1-R3, where patients have fixed rates, only the early rise is found: the fitted curve returns to about 1 by 192 h although the true multiplier stays at 1.65. The updating patient rate absorbs a sustained shift, so the drift term can only pick up early changes. Individual drift and kernel weights are not identifiable in any world (the basis functions overlap); only the curves are.
- **Held-out gain is recovered when the model form is exactly right, and it is small.** R0, in bits per seizure: fitted M2b gains {recP_gain}; with the true weights plugged in the gain is {recP_ref}. Even here a single replicate can go negative (range of the fitted gain: {recP_rng}).
- **With fixed patient rates, the realistic case, the held-out gain is about zero although drift and clustering are truly present.** R1: {recL_gain} (true weights: {recL_ref}). R2: {recLa_gain} (true weights: {recLa_ref}). R3: {recS_gain} (true weights: {recS_ref}). Two things are going on. A clustering process that is stable in this model family carries very little information per seizure. And multiplying an updating patient rate by drift and kernel terms is not the right combination rule (the rate update should divide by the multiplier-weighted exposure, not by plain hours), which is the likely reason even the true weights do not beat M0.
- **What that means for the real-data numbers.** A null held-out result for M2 is not proof of no clustering: this design has little power for effects of the size a stable process can have. The same goes for drift. Conversely, the post-hoc held-out gain on the real data ({l2kb_real}) is larger than any held-out gain seen in these stable worlds (largest single replicate {rec_max}), which points to a few patients with intense clusters or to slowly changing patient rates, not to a universal post-seizure kernel.
"""

NARRATIVE_NULL_INTRO = """Three null worlds on the real exposure structure. In all of them a patient's rate is constant (no drift, no clustering), and each simulated cohort is analysed exactly like the real data.

- **A (the required check):** patient rates drawn from the gamma distribution that M0 fits to the real data. It yields more seizures than the real cohort (about {onA} per cohort against 702), because in the real data high-rate patients were recorded for fewer hours, and about {zA} patients per cohort with no seizure.
- **B:** as A, but each patient is redrawn until they have at least one seizure, as every real training patient does (about {onB} seizures per cohort).
- **C:** each patient's rate is their real seizure count divided by their real hours (about {onC} seizures per cohort). This keeps the real spread, which is far from gamma, so M0 is misspecified in the same way as on the real data.
"""

NARRATIVE_NULL_OUT = """Reading of the null check:

- **Pooled statistic (the headline one).** Across the three worlds and all pre-specified models, the pooled interval lay wholly above zero in {fp_pooled} model-replicates. Pooled gains are about zero and mostly slightly negative, the cost of the extra parameters: the largest single value was {null_max} bits per seizure and the most negative {null_min}. The interval lay wholly below zero in {neg_pooled}; that is the richer model being correctly marked as slightly worse, not a false claim of gain.
- **Equal-weight statistic: not reliable.** Its interval lay above zero in {fp_equal_A} model-replicates in world A, {fp_equal_B} in B and {fp_equal_C} in C. With the real spread of rates (C) it reports a gain that is not there. This is the known trap in a slightly different coat: differences between patients are read as structure in time, probably because equal weighting lets the many low-count patients reward whatever shift in a and b the richer model happens to make.
- **Top-5-removed statistic:** above zero in {fp_drop5_A} (A), {fp_drop5_B} (B) and {fp_drop5_C} (C).
- **Post-hoc L2k models on the same null data:** pooled interval above zero in {fp_pooled_L}; equal-weight in {fp_equal_L}; top-5-removed in {fp_drop5_L}. The largest pooled null gain was {null_max_L} bits per seizure, against {l2kb_real} on the real data.
- **Net:** on the real data only the pooled numbers should be read as evidence. They say: no gain from the pre-specified drift or kernel, and a gain from the post-hoc bounded kernel under the zero-gap assumption.
"""

NARRATIVE_PLOTS = """What the plots show:

- **Kernel, all-patient fits.** Hazard ratio at 1 min, 10 min, 30 min, 1 h, 4 h and 12 h after a single seizure: M2a {hr_a}; M2b (plus 48 h) {hr_b}. Risk is roughly doubled right after a seizure and is back near 1 within about 1-4 h. Four of the five fold fits agree closely. The fifth, fitted without fold 4 (which holds {f4}), gives {hr_b4} for M2b: no immediate excess and a later, lower peak. The short end of the kernel is therefore set by two or three patients.
- **M2a cannot see far.** Nothing beyond {maxrun} h (the longest run) can be learned, and little beyond a few hours; the shaded area is extrapolation.
- **Post-hoc last-seizure kernel (zero-gap)** at 1 min, 10 min, 30 min, 1 h, 4 h, 12 h, 48 h and 72 h: {hr_l}. Above 1 for about the first four hours, clearly below 1 from 12 h on. These ratios are relative to this model's own, lower baseline (a = {l_a}, b = {l_b} h), so they are not directly comparable with the M2 values.
- **Drift.** M1 all-patient multiplier at 24, 48, 96, 144 and 192 recorded hours: {dr_1}; range over the five fold fits: {dr_rng}. Up to 48 h the curve stays near 1 in every fold. From 96 h on the folds fan out, and beyond 144 h, where only a handful of patients are still recorded, they differ several-fold.
"""

NARRATIVE_IMPL = """1. **Keep the patient-rate baseline; it is the indispensable part.** It is worth about {m0p} bits per seizure and puts {cap_m0}% of all seizures into a tenth of the minutes. Any pre-ictal result on SeizeIT2 that is not compared against it is mostly measuring who the patient is. This supports the proposal's premise.
2. **Drop the population drift term f(tau), or change what it means.** No held-out gain, an in-sample gain of only {ins_m1} bits per seizure, and no trend in the raw observed/expected ratios over the first three days. The recovery check shows the test had little power for a slow, lasting drift, so this is absence of evidence; but a term that cannot earn its four parameters on 96 patients should not be in the model. Recorded time since the first run does not look like a usable stand-in for a taper schedule. If slow change matters it is patient-specific (see the deficit at long lags in Result 3), and a patient rate that gradually forgets old data would be the natural replacement.
3. **Do not build the kernel as written, in either form.** The proposal's additive kernel can make the intensity negative when it dips. The pilot's fix (kernel inside the exponent, summed over seizures) is explosive: it generalises no better than no kernel, and at the fitted values it is not a stable process. A workable design needs a bounded effect, for example a kernel of the time since the last seizure only (the post-hoc model), or a non-negative additive excitation with a separate multiplicative refractory factor.
4. **Expect clustering to explain little.** The best estimate, post-hoc and zero-gap only, is {l2kbp} bits per seizure against {m0p} for the patient rate. Result (b) of the proposal ("drift and clustering explain the skill, and the model measures how much") would read, for this cohort: the patient rate explains most of it, drift none, clustering a little and mainly in a handful of patients. That is a legitimate finding but a thin one.
5. **Fix the combination rule before adding physiology.** Multiplying an updating patient rate by drift, kernel or physiology terms double counts: seizures set off inside a cluster are also taken as evidence of a high baseline. In the recovery simulations with fixed patient rates even the true drift and kernel weights did not beat M0. The rate update should use the multiplier-weighted exposure, or the patient effect should be a proper random effect.
6. **For the physiology test (M3 against M2), use M0 plus a bounded kernel as the reference.** Keep the pre-fixed requirement that the gain survives on seizures with no seizure in the previous 4 h: risk is raised for one to two hours after a seizure, so post-seizure physiology is a live confound. Judge it on the pooled statistic only; the equal-weight statistic gave false positives in the null.
7. **The run-boundary problem is real.** Half of the runs are an hour or shorter, so the kernel that respects run boundaries keeps losing its history, and everything learned about lags beyond a few hours rests on the zero-gap assumption. Recovering true run start times from the source would matter more than any modelling refinement here.

**Is Proposal 2 worth building?** The events-only scaffold is cheap and partly necessary: M0 plus a bounded short kernel is the baseline every later claim has to be measured against. On its own it is not a paper. Proposal 2 stands or falls on the physiology term, which this pilot did not test. What the pilot does fix is the bar physiology has to clear: about {m0p} bits per seizure of skill that comes from patient identity, and roughly {l2kbp} more from the timing of recent seizures.
"""

NARRATIVE_LIMITS = """- Events only, 96 training patients, 701 event bins. Five patients hold {top5}% of the seizures, so every pooled number depends on a handful of people; that is why the intervals are wide.
- The bootstrap resamples patients with the fold fits held fixed. It does not include the variability of refitting.
- The fit that leaves fold 4 out differs visibly from the other four (kernel plot): the fitted kernel depends on which high-count patients are in the training set.
- M0 as the task defines it uses seizure counts from earlier runs. That is a history sum across run boundaries; it needs no gap lengths, but it is not strictly inside hard rule 4.
- The last bin of each run is shorter than a minute and its true length is used as exposure (the task text says 1 min for every bin). T_before is recorded hours, including the few minutes inside seizures. A numerical guard caps the expected onsets per bin at e^3; held-out predictions never reached it.
- Not in the original task list, added here: the post-hoc L2k models (chosen after seeing the results), null worlds B and C, the refit without the top five patients, and the within-patient and top-1% forecasting figures.
- The recovery truths had to be weak to be stable, so the recovery check does not cover effects as strong as the clusters in the real top patients.
- Replicate counts are small (20-30 per null world, 8-10 per recovery world), so false-positive rates are known only roughly.
- Optimiser check on the real data (`scratch/p2ev/t6.py`, not part of the pipeline): an independent re-evaluation of the likelihood matches, a restart from a distant starting point reaches the same optimum, and the largest gradient component over all fold fits is {maxgrad} nats.
"""


def stage_report(real):
    sims = load_sims()
    S = dict(null={k: null_summary(v) for k, v in sims.items() if k.startswith("null")},
             recovery={k: rec_summary(k, v) for k, v in sims.items() if k.startswith("rec")},
             plug={k: plug_summary(v) for k, v in sims.items() if k.startswith("plug")})
    out = dict(
        meta=dict(seed=P.SEED, kernel_time_constants_h=P.TK.tolist(), drift_time_constants_h=P.DRIFT_S.tolist(),
                  ridge=P.RIDGE, n_boot=P.N_BOOT, bin_s=60, units="gains in bits per seizure (held-out log-likelihood)",
                  models={m: P.MODELS[m] for m in P.ORDER + P.POSTHOC}, prespecified=P.ORDER, posthoc=P.POSTHOC,
                  split="training patients sub-001..096 only; test split never read"),
        real={k: v for k, v in real.items() if k != "emp_rates"},
        sims=S,
        sim_replicates={k: v for k, v in sims.items()},
    )
    jdump(out, os.path.join(RES, "p2ev.json"))
    plot_kernel(real, os.path.join(RES, "p2ev_kernel.png"))
    plot_drift(real, os.path.join(RES, "p2ev_drift.png"))
    with open(os.path.join(RES, "p2ev.md"), "w", encoding="utf-8") as f:
        f.write(make_md(real, S))
    log("report written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "real", "sims", "report"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--only", default="", help="comma-separated simulation kinds (default: all)")
    a = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True); os.makedirs(RES, exist_ok=True)
    real = stage_real(a.fresh and a.stage in ("all", "real")) if a.stage != "report" else jload(os.path.join(CACHE, "real.json"))
    if a.stage in ("all", "sims"):
        stage_sims(real, a.workers, a.fresh, [k for k in a.only.split(",") if k])
    if a.stage in ("all", "report"):
        stage_report(real)
