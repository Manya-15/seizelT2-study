"""Stage 11 session (STAGE11_SPEC.md): new causal feature families, feature selection on a 125-patient pool (minus the
held-out fold), the frozen B0 LightGBM on the 96 training patients, and the full metric table. Descriptive: no verdict.
"""
from __future__ import annotations

import gc
import json
import multiprocessing
import os
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import stage4_engine as E
import stage6_core as C
import stage9_common as K
import stage9_runs as R9
import stage11_eval as V
import stage11_feats as F

ENGINE_R11 = "stage11-runs 2026-12-07"
FP_KNOWN = ("0e6abc5f8523c7ae", "61469e1d829ae571")
SE_CV_B0, SE_CV_TOL = 0.658, 0.005
NEG_FRAC = 0.04
ARMS = ("B0", "B0+M", "ALL", "SEL32", "SEL64", "SEL128", "SELG64")
TOPS = (32, 64, 128)
CODE_FILES = ("stage11_feats.py", "stage11_eval.py", "stage11_runs.py", "stage9_common.py", "stage9_runs.py",
              "stage7_integ.py", "stage6_core.py", "stage4_engine.py", "feats.py", "folds.py")
CFG11 = dict(miss_max=0.5, corr_max=0.95, corr_rows=200_000, rank_fits=3, rank_frac=2 / 3, neg_frac=NEG_FRAC)


# ============================================================================ worker processes (spawn-safe)
def _setup(lib, index_dir, feat_dir):
    for p in (lib, str(Path(lib).parent / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    import stage4_engine as E_
    E_.configure(index_dir, feat_dir)
    return E_


def _w_features(args):
    """Pool rows of one patient: given rows (training patients) or the stage-4 sample rule (extra pool patients)."""
    lib, index_dir, feat_dir, sub, rows, seed = args
    E_ = _setup(lib, index_dir, feat_dir)
    import stage11_feats as F_
    df = E_.load(sub)
    X = F_.features(sub, df)
    if rows is not None:
        return sub, X[rows], None, None, None
    d = E_.prep(sub, E_.events_table())
    rng = np.random.default_rng(seed)
    pos = d["szm"] & ~d["impd"]
    neg = ~d["near"] & ~d["impd"] & (rng.random(len(pos)) < NEG_FRAC)
    take = pos | neg
    return sub, X[take], pos[take].astype(np.int8), d["w"][take], dict(n_sz=int(len(d["sz"])), hours=float(d["hours"]))


def _w_score(args):
    """Every second of one patient for every arm of its fold (models pickled on disk)."""
    lib, index_dir, feat_dir, sub, model_files = args
    E_ = _setup(lib, index_dir, feat_dir)
    import stage11_feats as F_
    X = F_.features(sub, E_.load(sub))
    out = {}
    for arm, (path, cols) in model_files.items():
        with open(path, "rb") as fh:
            m = pickle.load(fh)
        m.set_params(n_jobs=1)
        out[arm] = m.predict_proba(X[:, cols])[:, 1].astype(np.float32)
    return sub, out


# ============================================================================ feature selection
def select(X, y, w, pid, seed):
    """Label-free filter (missingness, zero variance, |r| > 0.95 greedy in family order) then LightGBM gain ranking
    averaged over fits on random two-thirds of the pool's patients."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    r = np.sort(rng.choice(len(X), min(len(X), CFG11["corr_rows"]), replace=False))
    Xr = X[r].astype(np.float64)
    miss = np.isnan(Xr).mean(0)
    with np.errstate(invalid="ignore"):
        sd = np.nanstd(Xr, 0)
    keep = np.flatnonzero((miss <= CFG11["miss_max"]) & np.isfinite(sd) & (sd > 0))
    Z = Xr[:, keep]
    del Xr
    med = np.nanmedian(Z, 0)
    Z = np.where(np.isnan(Z), med, Z)
    Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
    R = np.abs(Z.T @ Z / len(Z))
    kept = []
    for j in range(len(keep)):
        if not kept or R[j, kept].max() <= CFG11["corr_max"]:
            kept.append(j)
    cols = keep[kept]
    pats = np.unique(pid)
    gain = np.zeros(len(cols))
    for f in range(CFG11["rank_fits"]):
        sel = rng.choice(pats, max(2, int(round(len(pats) * CFG11["rank_frac"]))), replace=False)
        m = np.isin(pid, sel)
        mdl = E.det_model(K.SEED + f).fit(X[m][:, cols], y[m], sample_weight=w[m])
        g = mdl.booster_.feature_importance("gain").astype(float)
        gain += g / max(g.sum(), 1e-12)
    gain /= CFG11["rank_fits"]
    order = np.argsort(-gain, kind="stable")
    ranked = [(int(cols[i]), float(gain[i])) for i in order]
    return dict(n_filtered_missing=int(len(X[0]) - len(keep)), n_after_filter=int(len(keep)), n_after_corr=int(len(cols)),
                ranked=ranked, sec=round(time.time() - t0, 1))


# ============================================================================ session
class Session11(R9.Session):
    WHO = "S11"

    def __init__(self, subs, extra, ev, cache_dir, out_dir, scores_dir, lib_dir, index_dir, feat_dir, smoke=False,
                 spec_path=None, jobs=3):
        super().__init__(subs, ev, cache_dir, out_dir, scores_dir, lib_dir, smoke=smoke, design_path=spec_path)
        self.extra = sorted(extra)
        if set(self.extra) & set(self.subs):
            raise SystemExit("refused: extra pool patients overlap the training patients")
        if not smoke and set(self.extra) - C.LOCKED:
            raise SystemExit("the full run's extra pool must be sub-097..125")
        self.index_dir, self.feat_dir, self.jobs = str(index_dir), str(feat_dir), int(jobs)
        (self.out / "models").mkdir(parents=True, exist_ok=True)
        self.R.update(engine=[ENGINE_R11, F.ENGINE_F11, V.ENGINE_EV11, K.ENGINE9, C.CORE, E.ENGINE],
                      rules=["Descriptive stage: every metric for every arm, differences vs B0 with 95 % patient-bootstrap "
                             "intervals; no pass/fail rule (STAGE11_SPEC.md).",
                             "sub-097..125 labels are used for feature selection (user decision, 7 Dec 2026); they are no "
                             "longer a clean test set. Fold k's features are selected without fold k's patients."],
                      spec_sha256=self.R.pop("design_sha256", None), cfg11=dict(CFG11), arms=list(ARMS),
                      extra_pool=self.extra, code_sha256=K.code_hashes(lib_dir, CODE_FILES),
                      n_features=F.NFEAT, families={f: F.FAMILY.count(f) for f in F.FAMILIES})
        try:
            self.R["env"] = C.env6(files=CODE_FILES)
        except Exception as e:  # noqa: BLE001
            self.R["env"] = f"unavailable: {e}"
        self.tabs = []

    def save(self):
        self.R["times_min"] = {k: round(v / 60, 2) for k, v in K.TIMES.items()}
        self.R["peak_rss_gb"] = K.free_ram_gb()
        p = lambda name: self.out / R9._tagged(f"s11_{name}", self.tag)
        K.jdump(self.R, p("results.json"))
        for name, rows in (("fa_metrics.csv", self.logs["metric"]), ("patient_outcomes.csv.gz", self.logs["patient"]),
                           ("seizure_outcomes.csv.gz", self.logs["seizure"]), ("metrics.csv", self.tabs)):
            if rows:
                pd.DataFrame(rows).to_csv(p(name), index=False)

    def _pool_map(self, fn, jobs_args):
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max(1, min(self.jobs, len(jobs_args))), mp_context=ctx) as ex:
            yield from ex.map(fn, jobs_args)

    # ---------------------------------------------------------------- pool
    def part_pool(self):
        """Feature rows of the selection pool: the 96 patients' stage 4-9 sample rows and the extra patients' rows
        drawn by the same rule."""
        lib = self.lib
        args = [(lib, self.index_dir, self.feat_dir, s, self.S["idx"][self.S["pid"] == i], None) for i, s in enumerate(self.S["subs"])]
        args += [(lib, self.index_dir, self.feat_dir, s, None, K.SEED + 1000 + int(s[4:])) for s in self.extra]
        got = {}
        with K.timer("pool_features"):
            for sub, X, y, w, info in self._pool_map(_w_features, args):
                got[sub] = (X, y, w, info)
                K.log(f"pool features {sub}: {len(X)} rows")
        pool_subs = list(self.S["subs"]) + self.extra
        Xs, ys, ws, ps, fs = [], [], [], [], []
        for i, s in enumerate(pool_subs):
            X, y, w, info = got[s]
            if i < len(self.S["subs"]):
                m = self.S["pid"] == i
                y, w, fold = self.S["y"][m], self.S["w"][m], self.fmap[s]
            else:
                fold = -1
                self.R.setdefault("extra_info", {})[s] = info
            Xs.append(X); ys.append(np.asarray(y, np.int8)); ws.append(np.asarray(w, np.float32))
            ps.append(np.full(len(X), i, np.int32)); fs.append(np.full(len(X), fold, np.int8))
        self.pool = dict(X=np.vstack(Xs), y=np.concatenate(ys), w=np.concatenate(ws), pid=np.concatenate(ps),
                         fold=np.concatenate(fs), subs=pool_subs, n96=len(self.S["subs"]))
        del Xs, got
        gc.collect()
        n96 = int((self.pool["pid"] < self.pool["n96"]).sum())
        a, b = self.pool["X"][:n96, :66], self.S["X"]
        same = bool(np.array_equal(np.isnan(a), np.isnan(b)) and np.nanmax(np.abs(a - b)) == 0)
        self.R["pool"] = dict(n_rows=int(len(self.pool["y"])), n_pos=int(self.pool["y"].sum()), n_rows_96=n96,
                              n_rows_extra=int(len(self.pool["y"]) - n96), n_patients=len(pool_subs),
                              f0_equals_b0_inputs=same, gb=round(self.pool["X"].nbytes / 1e9, 2))
        K.log("pool:", self.R["pool"])
        if not same:
            raise RuntimeError("F0 features differ from B0's cached inputs")

    # ---------------------------------------------------------------- selection
    def part_select(self):
        P = self.pool
        folds = sorted(set(self.fmap[s] for s in self.subs))
        ck = self.out / f"selection{self.tag}.pkl"
        self.SEL = pickle.loads(ck.read_bytes()) if ck.exists() else {}
        for k in folds + ["global"]:
            if k in self.SEL:
                continue
            m = np.ones(len(P["y"]), bool) if k == "global" else P["fold"] != k
            with K.timer("select"):
                r = select(P["X"][m], P["y"][m], P["w"][m], P["pid"][m], K.SEED + (99 if k == "global" else k))
            self.SEL[k] = r
            ck.write_bytes(pickle.dumps(self.SEL))
            K.log(f"selection {k}: {r['n_after_filter']} after filter, {r['n_after_corr']} after correlation pruning, {r['sec']} s")
        top = lambda k, n: [c for c, _ in self.SEL[k]["ranked"][:n]]
        stab = {}
        for n in TOPS:
            cnt = {}
            for k in folds:
                for c in top(k, n):
                    cnt[c] = cnt.get(c, 0) + 1
            stab[n] = cnt
        fam = lambda cols: {f: sum(F.FAMILY[c] == f for c in cols) for f in F.FAMILIES}
        self.R["selection"] = dict(
            per_fold={str(k): dict(n_after_filter=v["n_after_filter"], n_after_corr=v["n_after_corr"],
                                   top64=[F.NAMES[c] for c in top(k, 64)], families_top64=fam(top(k, 64)))
                      for k, v in self.SEL.items()},
            global_top128=[(F.NAMES[c], g) for c, g in self.SEL["global"]["ranked"][:128]],
            stable_top64=sorted(((F.NAMES[c], n) for c, n in stab[64].items()), key=lambda x: (-x[1], x[0])),
            families_global_top64=fam(top("global", 64)))

    def arm_cols(self, arm, k):
        if arm == "B0":
            return list(range(66))
        if arm == "B0+M":
            return F.family_cols("F0", "F8")
        if arm == "ALL":
            return list(range(F.NFEAT))
        if arm == "SELG64":
            return sorted(c for c, _ in self.SEL["global"]["ranked"][:64])
        n = int(arm[3:])
        return sorted(c for c, _ in self.SEL[k]["ranked"][:n])

    # ---------------------------------------------------------------- training and scoring
    def part_train(self):
        P = self.pool
        folds = sorted(set(self.fmap[s] for s in self.subs))
        is96 = P["pid"] < P["n96"]
        self.MODELS = {}
        for arm in ARMS:
            for k in folds:
                path = self.out / "models" / f"{arm}_f{k}.pkl"
                cols = self.arm_cols(arm, k)
                self.MODELS[(arm, k)] = (str(path), cols)
                if path.exists():
                    continue
                tr = is96 & (P["fold"] != k)
                with K.timer(f"train_{arm}"):
                    m = K.lgb_fit(P["X"][tr][:, cols], P["y"][tr], P["w"][tr])
                with open(path, "wb") as fh:
                    pickle.dump(m, fh)
            K.log(f"trained {arm}")
        self.R["arm_n_features"] = {a: {str(k): len(self.arm_cols(a, k)) for k in folds} for a in ARMS}

    def part_score(self):
        todo = [s for s in self.subs if not all(self.store.has(a, [s]) for a in ARMS)]
        args = [(self.lib, self.index_dir, self.feat_dir, s,
                 {a: self.MODELS[(a, self.fmap[s])] for a in ARMS}) for s in todo]
        with K.timer("score"):
            for sub, out in self._pool_map(_w_score, args):
                for a, p in out.items():
                    self.store.put(a, sub, p, self.REC[sub])
        # B0 from the feature module must equal the stage 4-10 detector scored from the cached inputs
        s = self.subs[0]
        with open(self.MODELS[("B0", self.fmap[s])][0], "rb") as fh:
            p_cache = K.lgb_score(pickle.load(fh), s, self.cache)
        self.R["b0_score_check_max_abs"] = float(np.abs(p_cache - self.store.get("B0", s)).max())

    # ---------------------------------------------------------------- evaluation
    def b0_check(self):
        chk = K.b0_check(self.store, self.REC, self.subs, self.fmap, "B0")
        se = self.R["results"]["arms"]["B0"]["by_k"][str(K.PRIMARY_K)]["point"]["se_pooled"]
        chk.update(fingerprint_expected=list(FP_KNOWN), fingerprint_ok=chk["fingerprint"] in FP_KNOWN, se_cv=se,
                   se_cv_expected=SE_CV_B0, se_cv_ok=bool(abs(se - SE_CV_B0) <= SE_CV_TOL))
        self.R["b0_check"] = chk
        K.log("B0 check:", chk)
        return chk

    def part_eval(self):
        for a in ARMS:
            self.record(a)
        self.b0_check()
        self.AE = {}
        for a in ARMS:
            with K.timer("metrics11"):
                P = {s: self.store.get(a, s) for s in self.subs}
                self.AE[a] = V.ArmEval(P, self.REC, self.subs, self.fmap)
            K.log(f"metrics {a}: thresholds {self.AE[a].thr['evF1-cv']}")
        T = self.R["results"].setdefault("metrics11", {})
        self.tabs = []
        for rule in V.ArmEval.RULES:
            with K.timer("bootstrap11"):
                T[rule] = V.bootstrap(self.AE, "B0", rule, K.CFG["n_boot"], K.SEED)
            for a, r in T[rule].items():
                for m, v in r["point"].items():
                    ci, d, dci = (r["ci"].get(m) or [None, None]), r["diff"].get(m), (r["diff_ci"].get(m) or [None, None])
                    self.tabs.append(dict(arm=a, rule=rule, metric=m, value=v, lo=ci[0], hi=ci[1], diff_vs_B0=d,
                                          diff_lo=dci[0], diff_hi=dci[1]))
        tf = {a: dict(self.AE[a].tf) for a in ARMS}
        for a in ARMS:
            pat = list(self.AE[a].tf_patient.values())
            tf[a].update(auroc_patient_mean=float(np.mean([x[0] for x in pat])) if pat else None,
                         aupr_patient_mean=float(np.mean([x[1] for x in pat])) if pat else None)
            for m in ("auroc_pooled", "aupr_pooled"):
                self.tabs.append(dict(arm=a, rule="threshold-free", metric=m, value=tf[a][m]))
        self.R["results"]["threshold_free"] = tf
        self.R["results"]["thresholds"] = {a: {r: {str(k): v for k, v in self.AE[a].thr[r].items()} for r in V.ArmEval.RULES}
                                           for a in ARMS}

    def export(self):
        K.export_scores_f16(self.store, list(ARMS), self.subs, self.out / "export" / "scores")
        K.jdump(dict(session=self.WHO, keys=list(ARMS), fold_variant=0, subs=self.subs), self.out / "export" / "export_info.json")


# ============================================================================ report
_f = R9._f
SHOW = [("event_sens", "Ev Se"), ("event_prec", "Ev Prec"), ("event_f1", "Ev F1"), ("event_fp_per_24h", "FP/24h"),
        ("event_sens_pw", "Ev Se pw"), ("event_sens_worst_q", "worst-q Se"), ("latency_median", "latency s"),
        ("sample_sens", "Smp Se"), ("sample_spec", "Smp Spec"), ("sample_prec", "Smp Prec"), ("sample_f1", "Smp F1")]
RULE_TXT = {"p0.5": "fixed threshold p = 0.5",
            "evF1-cv": "threshold maximising event F1 on the other folds' patients",
            "sampF1-cv": "threshold maximising sample F1 on the other folds' patients"}


def _ci(r, m, diff=False):
    v = (r["diff"] if diff else r["point"]).get(m)
    ci = (r["diff_ci"] if diff else r["ci"]).get(m)
    fmt = "{:+.3f}" if diff else "{:.3f}"
    if m in ("event_fp_per_24h", "latency_median"):
        fmt = "{:+.1f}" if diff else "{:.1f}"
    s = _f(v, fmt)
    if ci:
        s += f" [{_f(ci[0], fmt)}, {_f(ci[1], fmt)}]"
    return s


def write_report(sess, path):
    R = sess.R
    L = [f"# Stage 11 · new feature sets, selection over 125 patients, full metric table{' (SMOKE: not a result)' if R['smoke'] else ''}", "",
         f"Engines: {', '.join(R['engine'])}. Spec SHA-256: `{R.get('spec_sha256')}`. Started {R['started']}.", "",
         "> sub-097..125 were used, labels included, to select features (user decision, 7 Dec 2026). They are no longer a "
         "clean test set. Each fold's features were selected without that fold's patients; SELG64 was selected on all 125 "
         "patients, so its cross-validated scores are optimistic.", ""]
    if R.get("b0_check"):
        b = R["b0_check"]
        L += [f"**B0 sanity check:** Se_CV {_f(b['se_cv'])} at 24 FA / 24 h (expected {b['se_cv_expected']} ± {SE_CV_TOL}): "
              f"{'OK' if b['se_cv_ok'] else 'FAILED'}; fingerprint `{b['fingerprint']}` ({'known' if b['fingerprint_ok'] else 'NEW'}).", ""]
    if R.get("pool"):
        p = R["pool"]
        L += [f"Selection pool: {p['n_patients']} patients, {p['n_rows']:,} sample rows ({p['n_rows_extra']:,} from the extra "
              f"patients), {p['n_pos']:,} seizure rows. {R['n_features']} candidate features in families {R['families']}.", ""]
    tf = R["results"].get("threshold_free")
    if tf:
        L += ["## Threshold-free (1-s samples, impedance excluded)", "", "| Arm | AUROC pooled | AUPR pooled | AUROC patient mean | AUPR patient mean |",
              "| --- | --- | --- | --- | --- |"]
        for a, v in tf.items():
            L.append(f"| {a} | {_f(v['auroc_pooled'])} | {_f(v['aupr_pooled'])} | {_f(v.get('auroc_patient_mean'))} | {_f(v.get('aupr_patient_mean'))} |")
    for rule, res in R["results"].get("metrics11", {}).items():
        L += ["", f"## Event (SzCORE-style) and sample metrics · {RULE_TXT[rule]}", "",
              "Point [95 % patient-bootstrap interval].", "", "| Arm | " + " | ".join(t for _, t in SHOW) + " |",
              "| --- |" + " --- |" * len(SHOW)]
        for a, r in res.items():
            L.append(f"| {a} | " + " | ".join(_ci(r, m) for m, _ in SHOW) + " |")
        L += ["", "Difference arm − B0 (paired) [95 % interval]:", "", "| Arm | " + " | ".join(t for _, t in SHOW) + " |",
              "| --- |" + " --- |" * len(SHOW)]
        for a, r in res.items():
            if a != "B0":
                L.append(f"| {a} | " + " | ".join(_ci(r, m, diff=True) for m, _ in SHOW) + " |")
    arms = R["results"].get("arms", {})
    if arms:
        L += ["", "## Alarm-budget metrics of stages 7-10 (8-of-10-s rule, held-out-fold cutoffs; for continuity)", "",
              "| Arm | Se @2 | Se @6 | Se @24 | Se_pw @24 | realised FA @24 | pAUF 1–24 |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for a, r in arms.items():
            g = lambda k, m: r["by_k"].get(str(k), {}).get("point", {}).get(m)
            L.append(f"| {a} | {_f(g(2.0, 'se_pooled'))} | {_f(g(6.0, 'se_pooled'))} | {_f(g(24.0, 'se_pooled'))} | "
                     f"{_f(g(24.0, 'se_pw'))} | {_f(r['by_k'].get('24.0', {}).get('rate'), '{:.1f}')} | {_f(r.get('pAUF_1_24'))} |")
    sel = R.get("selection")
    if sel:
        L += ["", "## Feature selection", "", "| Pool | after filter | after correlation pruning | families of the top 64 |", "| --- | --- | --- | --- |"]
        for k, v in sel["per_fold"].items():
            L.append(f"| {'all 125' if k == 'global' else 'fold ' + k + ' held out'} | {v['n_after_filter']} | {v['n_after_corr']} | {v['families_top64']} |")
        st = [f"`{n}` ({c}/5)" for n, c in sel["stable_top64"] if c >= 4][:40]
        L += ["", f"Features in the top 64 of at least 4 of 5 folds ({len(st)} shown): " + ", ".join(st)]
        L += ["", "Global top 20 (all 125 patients): " + ", ".join(f"`{n}`" for n, _ in sel["global_top128"][:20])]
    th = R["results"].get("thresholds")
    if th:
        L += ["", "Thresholds chosen on other folds (per fold): " + "; ".join(
            f"{a}: event-F1 {sorted(set(round(x, 3) for x in v['evF1-cv'].values()))}" for a, v in th.items())]
    if R.get("errors"):
        L += ["", "## Errors", ""] + [f"- **{k}**: `{v.strip().splitlines()[-1]}`" for k, v in R["errors"].items()]
    L += ["", f"Run time per part (min): {R.get('part_min')}", f"Timers (min): {R.get('times_min')}"]
    Path(path).write_text("\n".join(L), encoding="utf-8")
    return path


_ = json
