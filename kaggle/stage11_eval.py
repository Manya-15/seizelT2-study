"""Stage 11 metric suite (STAGE11_SPEC.md section 6): threshold-free sample metrics, SzCORE-style event scoring,
sample scoring at thresholds chosen on other folds, patient bootstrap and paired differences against B0.

Per patient, `rec` holds: runs [(run, lo, hi)], szm, impd, n, and sz (DataFrame with run, onset, offset in seconds of
the run). Scores p are per second, impedance seconds 0.
"""
from __future__ import annotations

import numpy as np

ENGINE_EV11 = "stage11-eval 2026-12-07"
TOL_PRE, TOL_POST = 30, 60            # SzCORE: reference event extended 30 s before onset, 60 s after offset
MERGE, MAXLEN = 90, 300               # SzCORE: predicted events < 90 s apart merged, longer than 5 min split
GRID = np.unique(np.concatenate([1 / (1 + np.exp(-np.linspace(-6, 6, 61))), [0.5]]))
COUNTS = ("n_ref", "tp_ref", "n_pred", "tp_pred", "tp_s", "fp_s", "fn_s", "tn_s", "hours")


def ref_events(rec):
    """[(start, end_excl, ext_start, ext_end_excl)] in row indices, one per seizure (order of rec['sz'])."""
    out = []
    runs = {int(r): (lo, hi) for r, lo, hi in rec["runs"]}
    sz = rec["sz"]
    for _, z in sz.iterrows():
        lo, hi = runs.get(int(z["run"]), (None, None))
        if lo is None:
            continue
        a = lo + int(z["onset"])
        b = min(lo + int(np.ceil(z["offset"])), hi)
        out.append((a, max(b, a + 1), max(lo, a - TOL_PRE), min(hi, b + TOL_POST)))
    return out


def pred_events(b, rec):
    """Predicted events (start, end_excl) from a boolean per-second vector: runs of True within each run, merged when
    the gap is < MERGE s, split into pieces of at most MAXLEN s."""
    out = []
    for _, lo, hi in rec["runs"]:
        x = b[lo:hi].astype(np.int8)
        if not x.any():
            continue
        d = np.diff(np.concatenate([[0], x, [0]]))
        st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        keep = np.concatenate([[True], (st[1:] - en[:-1]) >= MERGE])
        gs = np.cumsum(keep) - 1
        ms = st[keep]
        me = np.zeros(len(ms), np.int64)
        np.maximum.at(me, gs, en)
        for s, e in zip(ms, me):
            while e - s > MAXLEN:
                out.append((lo + s, lo + s + MAXLEN))
                s += MAXLEN
            out.append((lo + s, lo + e))
    return out


def score_at(p, rec, thr, refs=None, detail=False):
    """Counts (and, with detail, per-seizure detection and latency) of one patient at threshold thr."""
    refs = ref_events(rec) if refs is None else refs
    valid = ~rec["impd"]
    b = (p > thr) & valid
    ev = pred_events(b, rec)
    y = rec["szm"] & valid
    nb = valid.sum()
    tp_s = int((b & y).sum()); fp_s = int(b.sum()) - tp_s; fn_s = int(y.sum()) - tp_s
    c = dict(n_ref=len(refs), n_pred=len(ev), tp_s=tp_s, fp_s=fp_s, fn_s=fn_s, tn_s=int(nb) - tp_s - fp_s - fn_s,
             hours=rec["n"] / 3600.0)
    if ev and refs:
        E = np.array(ev)
        R = np.array([(r[2], r[3]) for r in refs])
        ov = (E[:, None, 0] < R[None, :, 1]) & (R[None, :, 0] < E[:, None, 1])
        c["tp_pred"] = int(ov.any(1).sum())
        det = ov.any(0)
    else:
        c["tp_pred"] = 0
        det = np.zeros(len(refs), bool)
    c["tp_ref"] = int(det.sum())
    if detail:
        lat = np.full(len(refs), np.nan)
        for j in np.flatnonzero(det):
            a, _, ea, eb = refs[j]
            w = np.flatnonzero(b[ea:eb])
            if w.size:
                lat[j] = ea + w[0] - a
        c["det"], c["lat"] = det, lat
    return c


def grid_counts(p, rec):
    """Counts at every threshold of GRID: array (len(GRID), len(COUNTS))."""
    refs = ref_events(rec)
    return np.array([[score_at(p, rec, t, refs)[k] for k in COUNTS] for t in GRID], np.float64)


def _f(c, which):
    """Metrics from summed counts (dict or arrays with the COUNTS keys); 0 / 0 gives NaN."""
    c = {k: np.asarray(v, np.float64) for k, v in c.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        if which == "event":
            se = c["tp_ref"] / c["n_ref"]
            pr = c["tp_pred"] / c["n_pred"]
        else:
            se = c["tp_s"] / (c["tp_s"] + c["fn_s"])
            pr = c["tp_s"] / (c["tp_s"] + c["fp_s"])
        f1 = 2 * se * pr / (se + pr)
    return se, pr, f1


def choose_thresholds(G, subs, fmap, which):
    """Per fold k: the GRID threshold maximising pooled F1 (event or sample) over the other folds' patients.
    G[s]: grid counts of patient s."""
    out = {}
    for k in sorted(set(fmap[s] for s in subs)):
        tot = sum(G[s] for s in subs if fmap[s] != k)
        if isinstance(tot, int):
            out[k] = 0.5
            continue
        c = {key: tot[:, i] for i, key in enumerate(COUNTS)}
        f1 = np.nan_to_num(_f(c, which)[2], nan=-1)
        out[k] = float(GRID[int(np.argmax(f1))])
    return out


def threshold_free(P, REC, subs):
    """Pooled and patient-averaged AUROC / AUPR over all non-impedance seconds."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    ys, ps, per = [], [], {}
    for s in subs:
        v = ~REC[s]["impd"]
        y, p = REC[s]["szm"][v], np.asarray(P[s], np.float32)[v]
        ys.append(y); ps.append(p)
        if 0 < y.sum() < y.size:
            per[s] = (float(roc_auc_score(y, p)), float(average_precision_score(y, p)))
    y, p = np.concatenate(ys), np.concatenate(ps)
    return dict(auroc_pooled=float(roc_auc_score(y, p)), aupr_pooled=float(average_precision_score(y, p)),
                prevalence=float(y.mean())), per


class ArmEval:
    """All metrics of one arm: per-patient grid counts, fold thresholds for the three rules, per-patient counts and
    detail at the chosen thresholds, threshold-free metrics."""

    RULES = ("p0.5", "evF1-cv", "sampF1-cv")

    def __init__(self, P, REC, subs, fmap):
        self.subs, self.fmap = list(subs), fmap
        self.G = {s: grid_counts(P[s], REC[s]) for s in self.subs}
        self.thr = {"p0.5": {k: 0.5 for k in set(fmap[s] for s in self.subs)},
                    "evF1-cv": choose_thresholds(self.G, self.subs, fmap, "event"),
                    "sampF1-cv": choose_thresholds(self.G, self.subs, fmap, "sample")}
        self.at = {}
        for rule, th in self.thr.items():
            self.at[rule] = {s: score_at(P[s], REC[s], th[fmap[s]], detail=True) for s in self.subs}
        self.tf, self.tf_patient = threshold_free(P, REC, self.subs)

    def counts(self, rule):
        """(n_patients, len(COUNTS)) at the rule's thresholds."""
        return np.array([[self.at[rule][s][k] for k in COUNTS] for s in self.subs], np.float64)


def metrics_from(C, per_det, lat, auc_pat):
    """C: summed counts dict; per_det: list of per-patient detection arrays; lat: concatenated latencies;
    auc_pat: list of (auroc, aupr) of patients with seizures."""
    ese, epr, ef1 = _f(C, "event")
    sse, spr, sf1 = _f(C, "sample")
    C = {k: np.float64(v) for k, v in C.items()}
    with np.errstate(invalid="ignore", divide="ignore"):
        spec = C["tn_s"] / (C["tn_s"] + C["fp_s"])
        fp24 = (C["n_pred"] - C["tp_pred"]) / C["hours"] * 24
    pse = np.array([d.mean() for d in per_det if len(d)])
    pse3 = np.array([d.mean() for d in per_det if len(d) >= 3])
    fin = lat[np.isfinite(lat)] if lat.size else lat
    a = np.array(auc_pat) if auc_pat else np.zeros((0, 2))
    return dict(event_sens=ese, event_prec=epr, event_f1=ef1, event_fp_per_24h=fp24,
                event_sens_pw=float(pse.mean()) if pse.size else np.nan,
                event_sens_worst_q=float(np.percentile(pse3, 25)) if pse3.size else np.nan,
                latency_median=float(np.median(fin)) if fin.size else np.nan,
                sample_sens=sse, sample_spec=spec, sample_prec=spr, sample_f1=sf1,
                auroc_patient_mean=float(a[:, 0].mean()) if len(a) else np.nan,
                aupr_patient_mean=float(a[:, 1].mean()) if len(a) else np.nan)


def arm_metrics(A, rule, idx=None):
    """Metrics of ArmEval A at a threshold rule on patients idx (indices into A.subs; with repeats for bootstrap)."""
    ss = A.subs if idx is None else [A.subs[i] for i in idx]
    at = A.at[rule]
    C = {k: sum(at[s][k] for s in ss) for k in COUNTS}
    det = [at[s]["det"] for s in ss]
    lat = np.concatenate([at[s]["lat"] for s in ss]) if ss else np.zeros(0)
    aucp = [A.tf_patient[s] for s in ss if s in A.tf_patient]
    return metrics_from(C, det, lat, aucp)


def bootstrap(arms, base, rule, n_boot, seed, alpha=0.025):
    """Per arm: point metrics, 95 % patient-bootstrap intervals, and paired differences arm - base with intervals.
    arms: dict name -> ArmEval (same patients)."""
    names = list(arms)
    subs = arms[names[0]].subs
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(subs), (n_boot, len(subs)))
    out = {}
    pts = {a: arm_metrics(arms[a], rule) for a in names}
    bs = {a: [arm_metrics(arms[a], rule, d) for d in draws] for a in names} if n_boot else {}
    for a in names:
        res = dict(point=pts[a], ci={}, diff={}, diff_ci={})
        for m in pts[a]:
            if n_boot:
                v = np.array([b[m] for b in bs[a]], float)
                v = v[np.isfinite(v)]
                res["ci"][m] = [float(np.percentile(v, 100 * alpha)), float(np.percentile(v, 100 * (1 - alpha)))] if v.size >= 20 else None
            if a != base:
                res["diff"][m] = pts[a][m] - pts[base][m]
                if n_boot:
                    dv = np.array([x[m] - y[m] for x, y in zip(bs[a], bs[base])], float)
                    dv = dv[np.isfinite(dv)]
                    res["diff_ci"][m] = [float(np.percentile(dv, 100 * alpha)), float(np.percentile(dv, 100 * (1 - alpha)))] if dv.size >= 20 else None
        out[a] = res
    return out
