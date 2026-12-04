"""Stage 4, notebook 1 (STAGE4_SPEC.md): H1 and H2 on patients no earlier stage touched.

H1  heart rate leads at low false-alarm rates: `ecg` - `eeg` event sensitivity at 6 false / 24 h >= +0.05, lower bound > 0.
H2  label-free change detection adds to supervised detection: `hybrid2` = max(percentile `all`, percentile `SH`)
    minus `all` at 24 false / 24 h >= +0.05, lower bound > 0.

Two passes so it fits in memory for 71 patients: pass 1 draws the training samples, pass 2 predicts per patient.

usage: python scripts/s4_hybrid.py --feat FEAT_DIR --out OUT_DIR [--subs unseen71] [--smoke]
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from folds import FOLD, SEED  # noqa: E402
import s3lib as L3  # noqa: E402
import s4lib as L  # noqa: E402

rp1 = L.rp1
warnings.filterwarnings("ignore")
DETS = {"eeg": L3.ctx_cols(L3.BLOCKS["eeg"]), "ecg": L3.ctx_cols(L3.BLOCKS["ecg"]), "all": list(range(3 * L3.NC))}
PAIRS = [("ecg", "eeg"), ("hybrid2", "all"), ("hybrid3", "all"), ("SH", "all"), ("all", "eeg"), ("ecg", "all")]


def pct_score(ref, x):
    """Empirical percentile of x against the sorted reference sample, in [0, 1). Values above the reference
    maximum keep their order through a tie-break below the resolution of the percentile grid."""
    n = len(ref)
    pct = np.searchsorted(ref, x, side="right") / (n + 1.0)
    top = x > ref[-1]
    if top.any():
        span = max(float(np.nanmax(x[top]) - ref[-1]), 1e-12)
        pct[top] += (x[top] - ref[-1]) / span * (0.5 / (n + 1.0))
    return pct.astype(np.float64)


def reg():
    return lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                             n_jobs=4, verbose=-1, random_state=SEED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subs", default="unseen71")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    t_start = time.time()
    rp1.FEAT = Path(a.feat)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n_boot = 200 if a.smoke else 2000
    ev = pd.read_csv(L.ROOT / "data" / "index" / "events_all.csv")
    info, subs = L.integrity(L.patient_set(a.subs), a.feat)
    L.log("integrity", json.dumps(info, default=str))
    fold = {s: FOLD[s] for s in subs}
    folds = sorted(set(fold.values()))
    if len(folds) < 2:
        fold = {s: i % 3 for i, s in enumerate(subs)}
        folds = sorted(set(fold.values()))
    L.log(f"{len(subs)} patients; folds", {k: sum(v == k for v in fold.values()) for k in folds})

    # ---- pass 1: detector training sample (pilot rule) + 2% regression sample (no labels)
    rng, rrng = np.random.default_rng(SEED), np.random.default_rng(SEED + 3)
    S = dict(X=[], y=[], w=[], f=[])
    R = dict(T=[], B=[], f=[])
    for s in subs:
        d = L.prep(s, ev)
        X = rp1.context(d["df"])
        pos = d["szm"] & ~d["impd"]
        neg = ~d["near"] & ~d["impd"] & (rng.random(len(pos)) < 0.04)
        take = pos | neg
        S["X"].append(X[take]); S["y"].append(pos[take]); S["w"].append(d["w"][take]); S["f"].append(np.full(take.sum(), fold[s]))
        T, B = L.own_history(d["df"])
        rs = ~d["impd"] & (rrng.random(len(pos)) < 0.02)
        R["T"].append(T[rs]); R["B"].append(B[rs]); R["f"].append(np.full(rs.sum(), fold[s]))
        del d, X, T, B
    Xs = np.vstack(S["X"]); ys = np.concatenate(S["y"]).astype(int); ws = np.concatenate(S["w"]); fs = np.concatenate(S["f"])
    RT, RB, rf = np.vstack(R["T"]), np.vstack(R["B"]), np.concatenate(R["f"])
    del S, R
    L.log("training sample", Xs.shape, "positives", int(ys.sum()), "| regression sample", RT.shape)

    # ---- fold models
    M = {d: {} for d in DETS}
    for d, cols in DETS.items():
        for k in folds:
            M[d][k] = L.det_model().fit(Xs[fs != k][:, cols], ys[fs != k], sample_weight=ws[fs != k])
        L.log("detector", d, "fitted")
    H, scale = {}, {}
    for k in folds:
        for t in range(RT.shape[1]):
            m = (rf != k) & np.isfinite(RT[:, t])
            H[(k, t)] = reg().fit(RB[m, t][:, None], RT[m, t])
            res = RT[m, t] - H[(k, t)].predict(RB[m, t][:, None])
            scale[(k, t)] = 1.4826 * float(np.median(np.abs(res))) or 1.0
    del Xs, RT, RB
    L.log("own-history regressors fitted")

    # ---- pass 2: per-patient out-of-fold scores
    P = {}
    for s in subs:
        d = L.prep(s, ev)
        X = rp1.context(d["df"])
        k = fold[s]
        rec = dict(runs=d["runs"], szm=d["szm"], impd=d["impd"], near=d["near"], sz=d["sz"], hours=d["hours"])
        for det, cols in DETS.items():
            p = M[det][k].predict_proba(X[:, cols])[:, 1].astype(np.float32)
            p[d["impd"]] = 0.0
            rec[det] = p
        T, B = L.own_history(d["df"])
        z = np.full(T.shape, np.nan, np.float32)
        for t in range(T.shape[1]):
            z[:, t] = (T[:, t] - H[(k, t)].predict(B[:, [t]])) / scale[(k, t)]
        r10 = L.roll10_mean(np.clip(z, 0, None), d["df"]["run"].to_numpy())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sh = np.nanmean(r10, axis=1)
        sh = np.nan_to_num(sh, nan=0.0).astype(np.float32)
        sh[d["impd"]] = 0.0
        rec["SH"] = sh
        P[s] = rec
        del d, X, T, B, z, r10
    L.log("pass 2 done")

    # ---- percentile fusion (label-free score scales from the other folds' out-of-fold scores)
    for k in folds:
        other = [s for s in subs if fold[s] != k]
        ref = {d: np.sort(np.concatenate([P[s][d][::50] for s in other])) for d in ("all", "SH", "ecg")}
        for s in subs:
            if fold[s] == k:
                pct = {d: pct_score(ref[d], P[s][d]) for d in ref}
                P[s]["hybrid2"] = np.maximum(pct["all"], pct["SH"])
                P[s]["hybrid3"] = np.maximum(P[s]["hybrid2"], pct["ecg"])
                for h in ("hybrid2", "hybrid3"):
                    P[s][h][P[s]["impd"]] = 0.0
    dets = ["eeg", "ecg", "all", "SH", "hybrid2", "hybrid3"]
    auc = L.per_second_auc(P, subs, dets)
    L.log("per-second AUROC", {d: round(v, 3) for d, v in auc.items()})

    # ---- event level
    hours = sum(P[s]["hours"] for s in subs)
    hours_of = {s: P[s]["hours"] for s in subs}
    nsz = {s: len(P[s]["sz"]) for s in subs}
    cand, thr, tabs = {}, {}, {}
    for d in dets:
        thr[d] = (L.thr_rp1 if d in DETS else L.thr_quantile)(P, d, subs, hours, L3.FP_PERM)
        cand[d] = {s: L.cands(P[s][d], P[s]["runs"], P[s]["sz"], thr[d]) for s in subs}
        tabs[d] = L.tables(cand[d], {s: cand[d][s]["score"] for s in subs}, nsz)
        L.log("candidates", d, f"thr {thr[d]:.5f}", sum(len(c["score"]) for c in cand[d].values()))
    masks = L3.group_masks(P, subs)
    ev_res = L.sens_tables(tabs, subs, hours_of, masks, PAIRS, n_boot, primary=(6.0, 24.0))
    for fa, v in ev_res["sensitivity"].items():
        L.log("FA", fa, {d: round(v[d]["all"], 3) for d in dets})

    # ---- robustness for H1: top-5 removed and leave-one-patient-out
    top5 = sorted(subs, key=lambda s: -nsz[s])[:5]
    rest = [s for s in subs if s not in top5]
    rob = {"top5": top5, "top5_removed": {fa: ({d: L3.sens(tabs[d], rest, hours_of, float(fa))["all"] for d in dets} if rest else None)
                                          for fa in ("6", "24")}, "lopo_ecg_minus_eeg_6": {}}
    if len(subs) > 1:
        for s in subs:
            q = [x for x in subs if x != s]
            rob["lopo_ecg_minus_eeg_6"][s] = L3.sens(tabs["ecg"], q, hours_of, 6.0)["all"] - L3.sens(tabs["eeg"], q, hours_of, 6.0)["all"]
    lo = list(rob["lopo_ecg_minus_eeg_6"].values()) or [float("nan")]
    rob["lopo_range"] = [float(min(lo)), float(max(lo))]

    # ---- verdicts
    s6, s24 = ev_res["sensitivity"]["6"], ev_res["sensitivity"]["24"]
    h1g = s6["ecg"]["all"] - s6["eeg"]["all"]
    h1c = ev_res["diff_ci"]["6"]["ecg-eeg"]["all"]
    h2g = s24["hybrid2"]["all"] - s24["all"]["all"]
    h2c = ev_res["diff_ci"]["24"]["hybrid2-all"]["all"]
    res = dict(stage="4", notebook="1 (H1, H2)", env=L.env_info(), integrity=info, patients=subs, n_patients=len(subs),
               hours=hours, n_seizures=int(sum(nsz.values())), group_counts=L3.group_counts(P, subs, masks),
               per_second_auroc=auc, permissive_threshold=thr, event=ev_res, robustness=rob,
               H1=dict(gain=h1g, ci95=h1c, pass_=bool(h1g >= 0.05 and h1c and h1c[0] > 0)),
               H2=dict(gain=h2g, ci95=h2c, pass_=bool(h2g >= 0.05 and h2c and h2c[0] > 0)),
               runtime_min=(time.time() - t_start) / 60, smoke=a.smoke)
    L.log("H1", res["H1"], "| H2", res["H2"])

    rows = []
    for s in subs:
        z = P[s]["sz"]
        for i in range(len(z)):
            rows.append(dict(sub=s, sz_id=int(z["sz_id"].iloc[i]), eventType=z["eventType"].iloc[i], duration=float(z["duration"].iloc[i]),
                             **{c: z[c].iloc[i] for c in L3.GROUP_COLS}, **{f"best_{d}": float(tabs[d][s]["best"][i]) for d in dets}))
    tag = "_smoke" if a.smoke else ""
    pd.DataFrame(rows).to_csv(out / f"s4_hybrid_seizures{tag}.csv", index=False)
    (out / f"s4_hybrid{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    f3 = lambda x: "n/a" if x is None or x != x else f"{x:.3f}"
    ci = lambda c: "-" if not c else f"{c[0]:.3f} to {c[1]:.3f}"
    md = [f"# Stage 4, notebook 1: H1 and H2{' (SMOKE TEST, not a result)' if a.smoke else ''}", "",
          f"{len(subs)} patients ({a.subs}), {hours:.0f} h, {res['n_seizures']} seizures. Commit {res['env'].get('commit')}. "
          f"Bars fixed in STAGE4_SPEC.md.", "",
          L.md_table(["Test", "Bar", "Result", "95% interval", "Verdict"], [
              ["H1 heart rate vs EEG at 6 false / 24 h", ">= +0.05, lower bound > 0",
               f"{f3(s6['ecg']['all'])} - {f3(s6['eeg']['all'])} = {h1g:+.3f}", ci(h1c), "**pass**" if res["H1"]["pass_"] else "fail"],
              ["H2 hybrid2 vs all at 24 false / 24 h", ">= +0.05, lower bound > 0",
               f"{f3(s24['hybrid2']['all'])} - {f3(s24['all']['all'])} = {h2g:+.3f}", ci(h2c), "**pass**" if res["H2"]["pass_"] else "fail"]]),
          "", "Event sensitivity, all seizures:", "",
          L.md_table(["Detector"] + [f"{fa} / 24 h" for fa in ev_res["sensitivity"]],
                     [[d] + [f3(ev_res["sensitivity"][fa][d]["all"]) for fa in ev_res["sensitivity"]] for d in dets]),
          "", "At 24 false / 24 h by group:", "",
          L.md_table(["Group (seizures)"] + dets,
                     [[f"{g} ({res['group_counts'][g]})"] + [f3(s24[d][g]) for d in dets] for g in res["group_counts"] if not g.endswith((":un", ":other"))]),
          "", f"H1 robustness: top-5 removed, at 6 / 24 h: ecg {f3((rob['top5_removed']['6'] or {}).get('ecg'))} vs eeg {f3((rob['top5_removed']['6'] or {}).get('eeg'))}; "
              f"leave-one-patient-out, ecg - eeg at 6 / 24 h ranges {rob['lopo_range'][0]:+.3f} to {rob['lopo_range'][1]:+.3f}.",
          "", "Per-second AUROC: " + ", ".join(f"{k} {v:.3f}" for k, v in auc.items()) + f". Runtime {res['runtime_min']:.0f} min."]
    (out / f"s4_hybrid{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
