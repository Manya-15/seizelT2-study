"""Stage 4, notebook 2 (STAGE4_SPEC.md): Idea A (seizure-history prior) and Idea B (patient-adaptive detector).

A  candidates of the `all` detector re-ranked by an L2 logistic model with deployable history features
   (from the patient's earlier candidates, zero-gap clock): `rerank_hist` minus the stronger of the raw
   peak score and `rerank_base`, at 24 false / 24 h, >= +0.05 with lower bound > 0.
B  `adapt` = pilot detector on the raw context features plus the context of each signal z-scored against
   the patient's own earlier seconds (no labels): `adapt` minus `all` at 24 false / 24 h, >= +0.05, lower bound > 0.

usage: python scripts/s4_history_adapt.py --feat FEAT_DIR --out OUT_DIR [--subs unseen71] [--smoke]
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from folds import FOLD, SEED  # noqa: E402
import s3lib as L3  # noqa: E402
import s4lib as L  # noqa: E402

rp1 = L.rp1
warnings.filterwarnings("ignore")
CAP_S = 48 * 3600.0
A0, B0 = 0.6, 5.0
HIST = ["h_log_gap_prev", "h_prev_peak", "h_log_gap_strong", "h_n_1h", "h_n_6h", "h_rate", "h_log_hours"]
DIARY = ["d_log_gap_sz", "d_rate"]
BASE = ["b_logit_peak", "b_mean", "b_logdur"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def cand_frame(s, c, runs, sz):
    """One row per candidate with zero-gap times; diary features from annotated seizures."""
    off = L.zero_gap_offsets(runs)
    f = pd.DataFrame(dict(sub=s, run=c["run"], t0=[off[r] + x for r, x in zip(c["run"], c["start"])],
                          t1=[off[r] + x for r, x in zip(c["run"], c["end"])], peak=c["score"], mean=c["mean"],
                          dur=c["dur"], true=c["true"], ci=np.arange(len(c["score"]))))
    f["b_logit_peak"], f["b_mean"], f["b_logdur"] = logit(f["peak"].to_numpy()), f["mean"], np.log(f["dur"].clip(lower=1))
    # diary (annotated seizures): only seizures that ended more than the 60-s true-candidate tolerance before t0
    z_end = np.sort(np.array([off[int(r)] + o for r, o in zip(sz["run"], sz["offset"]) if int(r) in off]))
    t0 = f["t0"].to_numpy(float)
    j = np.searchsorted(z_end, t0 - rp1.TOL_POST, side="left")
    last = np.where(j > 0, z_end[np.maximum(j - 1, 0)], np.nan)
    f["d_log_gap_sz"] = np.log1p(np.minimum(np.nan_to_num(t0 - last, nan=CAP_S), CAP_S) / 60.0)
    f["d_rate"] = np.log((A0 + j) / (B0 + t0 / 3600.0))
    return f.sort_values("t0", kind="stable").reset_index(drop=True)


def add_history(f, strong_thr):
    """Deployable history features from the same patient's earlier candidates (strictly before t0)."""
    f = f.copy()
    out = {k: np.full(len(f), np.nan) for k in HIST}
    for s, g in f.groupby("sub", sort=False):
        idx = g.index.to_numpy()
        t0, t1, pk = g["t0"].to_numpy(float), g["t1"].to_numpy(float), g["peak"].to_numpy(float)
        strong = pk >= strong_thr
        for n, i in enumerate(idx):
            prev = t1[:n] < t0[n]                                     # earlier candidates that had ended
            if prev.any():
                last = np.flatnonzero(prev)[-1]
                out["h_log_gap_prev"][i] = np.log1p(min(t0[n] - t1[last], CAP_S) / 60.0)
                out["h_prev_peak"][i] = pk[last]
            else:
                out["h_log_gap_prev"][i] = np.log1p(CAP_S / 60.0)
            ps = prev & strong[:n] if n else prev
            out["h_log_gap_strong"][i] = np.log1p(min(t0[n] - t1[np.flatnonzero(ps)[-1]], CAP_S) / 60.0) if ps.any() else np.log1p(CAP_S / 60.0)
            out["h_n_1h"][i] = int(((t1[:n] < t0[n]) & (t1[:n] >= t0[n] - 3600)).sum())
            out["h_n_6h"][i] = int(((t1[:n] < t0[n]) & (t1[:n] >= t0[n] - 6 * 3600)).sum())
            out["h_rate"][i] = np.log((A0 + int(ps.sum())) / (B0 + t0[n] / 3600.0))
            out["h_log_hours"][i] = np.log1p(t0[n] / 3600.0)
    for k, v in out.items():
        f[k] = v
    return f


def lr_scores(F, cols, fold_of, folds):
    s = np.full(len(F), np.nan)
    for k in folds:
        tr, te = fold_of != k, fold_of == k
        y = F.loc[tr, "true"].to_numpy().astype(int)
        if y.sum() < 5 or (1 - y).sum() < 5 or te.sum() == 0:
            continue
        Xtr, Xte = F.loc[tr, cols].to_numpy(float), F.loc[te, cols].to_numpy(float)
        med = np.nanmedian(Xtr, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        Xtr, Xte = np.where(np.isnan(Xtr), med, Xtr), np.where(np.isnan(Xte), med, Xte)
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED).fit((Xtr - mu) / sd, y)
        s[te] = m.decision_function((Xte - mu) / sd)
    return s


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

    # ---- pass 1: training sample with raw and patient-normalised context features
    rng = np.random.default_rng(SEED)
    S = dict(X=[], y=[], w=[], f=[])
    for s in subs:
        d = L.prep(s, ev)
        X = rp1.context(d["df"])
        Xz = rp1.context(L.patient_z(d["df"], d["impd"]))
        pos = d["szm"] & ~d["impd"]
        neg = ~d["near"] & ~d["impd"] & (rng.random(len(pos)) < 0.04)
        take = pos | neg
        S["X"].append(np.hstack([X[take], Xz[take]])); S["y"].append(pos[take]); S["w"].append(d["w"][take]); S["f"].append(np.full(take.sum(), fold[s]))
        del d, X, Xz
    Xs = np.vstack(S["X"]); ys = np.concatenate(S["y"]).astype(int); ws = np.concatenate(S["w"]); fs = np.concatenate(S["f"])
    del S
    L.log("training sample", Xs.shape, "positives", int(ys.sum()))
    nc = 3 * L3.NC
    cols = {"all": list(range(nc)), "adapt": list(range(2 * nc))}
    M = {d: {k: L.det_model().fit(Xs[fs != k][:, c], ys[fs != k], sample_weight=ws[fs != k]) for k in folds} for d, c in cols.items()}
    del Xs
    L.log("detectors fitted")

    # ---- pass 2: per-patient out-of-fold scores
    P = {}
    for s in subs:
        d = L.prep(s, ev)
        X = rp1.context(d["df"])
        Xz = rp1.context(L.patient_z(d["df"], d["impd"]))
        k = fold[s]
        rec = dict(runs=d["runs"], szm=d["szm"], impd=d["impd"], near=d["near"], sz=d["sz"], hours=d["hours"])
        for det in cols:
            Z = X if det == "all" else np.hstack([X, Xz])
            p = M[det][k].predict_proba(Z)[:, 1].astype(np.float32)
            p[d["impd"]] = 0.0
            rec[det] = p
        P[s] = rec
        del d, X, Xz
    L.log("pass 2 done")
    auc = L.per_second_auc(P, subs, list(cols))
    hours = sum(P[s]["hours"] for s in subs)
    hours_of = {s: P[s]["hours"] for s in subs}
    nsz = {s: len(P[s]["sz"]) for s in subs}
    masks = L3.group_masks(P, subs)

    # ---- Idea B
    candB, tabsB, thr = {}, {}, {}
    for det in cols:
        thr[det] = L.thr_rp1(P, det, subs, hours, L3.FP_PERM)
        candB[det] = {s: L.cands(P[s][det], P[s]["runs"], P[s]["sz"], thr[det], with_info=(det == "all")) for s in subs}
        tabsB[det] = L.tables(candB[det], {s: candB[det][s]["score"] for s in subs}, nsz)
        L.log("candidates", det, f"thr {thr[det]:.5f}", sum(len(c["score"]) for c in candB[det].values()))
    evB = L.sens_tables(tabsB, subs, hours_of, masks, [("adapt", "all")], n_boot, primary=(24.0,))
    spread = {}
    for det in cols:
        tau = L3.cutoff(np.concatenate([tabsB[det][s]["false"] for s in subs]), hours, 24.0)
        fa = np.array([(tabsB[det][s]["false"] > tau).sum() / hours_of[s] * 24 for s in subs])
        spread[det] = dict(median=float(np.median(fa)), p90=float(np.percentile(fa, 90)), max=float(fa.max()),
                           cv=float(fa.std() / fa.mean()) if fa.mean() > 0 else None, n_above_3x=int((fa > 3 * 24.0).sum()))
    sB = evB["sensitivity"]["24"]
    bg, bc = sB["adapt"]["all"] - sB["all"]["all"], evB["diff_ci"]["24"]["adapt-all"]["all"]
    resB = dict(gain=bg, ci95=bc, pass_=bool(bg >= 0.05 and bc and bc[0] > 0), false_alarm_spread_at_24=spread)
    L.log("B", resB)

    # ---- Idea A: rerank the `all` candidates
    F = pd.concat([cand_frame(s, candB["all"][s], P[s]["runs"], P[s]["sz"]) for s in subs], ignore_index=True)
    fold_of = F["sub"].map(fold).to_numpy()
    sc = {"raw": F["peak"].to_numpy(float), "rerank_base": lr_scores(F, BASE, fold_of, folds),
          "rerank_diary": lr_scores(F, BASE + DIARY, fold_of, folds), "rerank_hist": np.full(len(F), np.nan)}
    for k in folds:
        if not (fold_of != k).any() or not (fold_of == k).any():
            continue                                            # no training (or no held-out) candidates for this fold
        strong = float(np.quantile(F.loc[fold_of != k, "peak"], 0.90))
        Fk = add_history(F, strong)
        s_k = lr_scores(Fk, BASE + HIST, fold_of, [k])          # train on folds != k, score fold k
        sc["rerank_hist"][fold_of == k] = s_k[fold_of == k]
    # candidate order inside F follows t0; map back to each patient's candidate list order
    tabsA = {}
    for name, v in sc.items():
        by_sub = {}
        for s in subs:
            m = (F["sub"] == s).to_numpy()
            arr = np.full(len(candB["all"][s]["score"]), -np.inf)
            arr[F.loc[m, "ci"].to_numpy()] = np.nan_to_num(v[m], nan=-np.inf)
            by_sub[s] = arr
        tabsA[name] = L.tables(candB["all"], by_sub, nsz)
    evA = L.sens_tables(tabsA, subs, hours_of, masks, [("rerank_hist", "raw"), ("rerank_hist", "rerank_base"), ("rerank_diary", "raw"),
                                                        ("rerank_base", "raw")], n_boot, primary=(24.0,))
    sA = evA["sensitivity"]["24"]
    ref = "raw" if sA["raw"]["all"] >= sA["rerank_base"]["all"] else "rerank_base"
    ag, ac = sA["rerank_hist"]["all"] - sA[ref]["all"], evA["diff_ci"]["24"][f"rerank_hist-{ref}"]["all"]
    resA = dict(reference=ref, gain=ag, ci95=ac, pass_=bool(ag >= 0.05 and ac and ac[0] > 0))
    L.log("A", resA)

    res = dict(stage="4", notebook="2 (A, B)", env=L.env_info(), integrity=info, patients=subs, n_patients=len(subs), hours=hours,
               n_seizures=int(sum(nsz.values())), group_counts=L3.group_counts(P, subs, masks), per_second_auroc=auc,
               permissive_threshold=thr, n_candidates_all=int(len(F)), B=resB, event_B=evB, A=resA, event_A=evA,
               runtime_min=(time.time() - t_start) / 60, smoke=a.smoke)
    tag = "_smoke" if a.smoke else ""
    F.assign(**{f"score_{k}": v for k, v in sc.items()}).to_csv(out / f"s4_history_cands{tag}.csv", index=False)
    (out / f"s4_history_adapt{tag}.json").write_text(json.dumps(res, indent=1, default=float))
    f3 = lambda x: "n/a" if x is None or x != x else f"{x:.3f}"
    ci = lambda c: "-" if not c else f"{c[0]:.3f} to {c[1]:.3f}"
    md = [f"# Stage 4, notebook 2: Ideas A and B{' (SMOKE TEST, not a result)' if a.smoke else ''}", "",
          f"{len(subs)} patients ({a.subs}), {hours:.0f} h, {res['n_seizures']} seizures. Commit {res['env'].get('commit')}. Bars fixed in STAGE4_SPEC.md.", "",
          L.md_table(["Test", "Bar", "Result", "95% interval", "Verdict"], [
              ["A history reranker vs the stronger of raw / rerank_base, 24 false / 24 h", ">= +0.05, lower bound > 0",
               f"{f3(sA['rerank_hist']['all'])} - {f3(sA[ref]['all'])} ({ref}) = {ag:+.3f}", ci(ac), "**pass**" if resA["pass_"] else "fail"],
              ["B adapt vs all, 24 false / 24 h", ">= +0.05, lower bound > 0",
               f"{f3(sB['adapt']['all'])} - {f3(sB['all']['all'])} = {bg:+.3f}", ci(bc), "**pass**" if resB["pass_"] else "fail"]]),
          "", "Idea A, event sensitivity (same candidate list, different ranking):", "",
          L.md_table(["Ranking"] + [f"{fa} / 24 h" for fa in evA["sensitivity"]],
                     [[k] + [f3(evA["sensitivity"][fa][k]["all"]) for fa in evA["sensitivity"]] for k in sc]),
          "", "Idea B, event sensitivity:", "",
          L.md_table(["Detector"] + [f"{fa} / 24 h" for fa in evB["sensitivity"]],
                     [[k] + [f3(evB["sensitivity"][fa][k]["all"]) for fa in evB["sensitivity"]] for k in cols]),
          "", "Idea B, false alarms per 24 h per patient at the pooled 24 / 24 h cutoff: "
          + "; ".join(f"{k}: median {v['median']:.1f}, 90th pct {v['p90']:.1f}, max {v['max']:.1f}, patients above 72: {v['n_above_3x']}" for k, v in spread.items()),
          "", "Per-second AUROC: " + ", ".join(f"{k} {v:.3f}" for k, v in auc.items()) + f". Runtime {res['runtime_min']:.0f} min."]
    (out / f"s4_history_adapt{tag}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
