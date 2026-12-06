"""Stage 8: the one-time evaluation of the frozen detector on the locked patients sub-097..125 (STAGE8_SPEC.md).

Train once on the 96 training patients, fix every threshold from their out-of-fold scores, then score the 29 locked
patients a single time. Parts (each isolated; an error is recorded and the others still run):
  EVENTS  P1 (primary), S1, S2, S3, S5, S6, S7 of the spec: event metrics of `all` and `eeg` at the frozen cutoffs
  AUC     S4: per-second AUROC and AUPR
  M8      the stage-7 rule M (Idea 1 v2 vs a pooled cutoff at a matched alarm rate) on the locked patients
Every rule is in RULES8 and in STAGE8_SPEC.md, fixed before the run. The locked patients are refused unless the
notebook is in MODE = "locked" with the confirmation phrase; MODE = "smoke" uses fold-0 training patients as a
stand-in test set and never reads a locked patient.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import stage4_engine as E
import stage6_core as C
import stage6_r1 as R1
import stage7_integ as S7
from folds import FOLD, SEED, TRAIN_SUBS

ENGINE8 = "stage8-heldout 2026-12-06"
TEST_SUBS = [f"sub-{i:03d}" for i in range(97, 126)]
UNLOCK_PHRASE = "I confirm STAGE8_SPEC.md is pushed and this is the one locked run"
DETS8 = ("all", "eeg")
KS = (2.0, 6.0, 24.0)
PRIMARY_K = 24.0
KS_EVT = (1.0, 2.0, 6.0)
U_B0, U_EVT, U_SVM = 100.0, 200.0, 300.0
K_SVM = 264.0                      # 11.0 false alarms per hour, the published SVM's rate
P_PAPER = 0.5                      # the paper's Table 2 threshold
T_C, DELTA = 24.0, 0.1
NEG_FRAC_AUC = 0.02
PUBLISHED = {
    "source": "Bhagubai et al., SeizeIT2: Wearable Dataset Of Patients With Focal Epilepsy, Scientific Data 2025, Table 2 "
              "(validation set sub-097..125, bte-EEG only, threshold 0.5, epoch-based / any-overlap scoring)",
    "SVM": dict(sens=0.711, fa_per_h=11.0, auroc=0.6995, aupr=0.0810, ausf=0.7229),
    "ChronoNet": dict(sens=0.842, fa_per_h=100.5, auroc=0.7921, aupr=0.1042, ausf=0.7953),
}
RULES8 = {
    "P1 (primary)": [
        "`all` detector at the pooled cutoff B0 fixed on the training patients for k = 24 false alarms / 24 h: pooled event "
        "sensitivity and realised false alarms / 24 h on the locked patients, 95 % patient-bootstrap intervals.",
        "GENERALISES if locked sensitivity >= Se_CV - 0.10 (Se_CV = out-of-fold pooled sensitivity of `all` at B0 k = 24 on "
        "the 96 training patients, recomputed in this run) AND realised false alarms <= 36 / 24 h. DEGRADES otherwise.",
    ],
    "Secondary (descriptive)": [
        "S1 `eeg` as P1. S2 both detectors at k = 2, 6, 24: Se pooled, Se_pw, FA/24 h and /h, precision, F1, compliance, "
        "time-to-alarm. S3 all - eeg paired differences. S4 per-second AUROC / AUPR. S5 context points: probability 0.5 "
        "and the 11 / h cutoff. S6 sensitivity by seizure group. S7 latency at base level vs at the applied cutoff.",
    ],
    "M8 (stage-7 rule M on unseen patients)": [
        "Idea 1 v2 (shape from the training patients at u(200), grid [-1, 0.6]; delta 0.1; each locked patient's first "
        "24 h, no labels) vs B0 moved to v2's pooled false-alarm rate on the evaluable locked patients, k = 1, 2, 6.",
        "ADVANTAGE SHOWN if the compliance difference v2 - B0 has lower bound > 0 at >= 2 of the 3 k. EQUIVALENCE SHOWN if "
        "the whole compliance interval lies within +-0.10 at all 3 k. NO ADVANTAGE SHOWN otherwise.",
    ],
    "Run rules": [
        "Thresholds and detectors are fixed from the training patients before any locked patient is scored. One locked "
        "run; a restart is allowed only after a technical error before any locked metric exists, and is reported. "
        "Nothing is changed after locked scores exist. The JSON records the SHA-256 of STAGE8_SPEC.md and of the code.",
    ],
}
_STATE = {"unlocked": False}


# ============================================================================ patients and the lock
def resolve(mode, unlock="", n_smoke_test=6, n_smoke_train=None):
    """(train, test) patient lists. 'locked' needs the exact confirmation phrase; 'smoke' uses fold-0 training patients
    as the stand-in test set and the other folds for training (no locked patient is ever listed)."""
    if mode == "locked":
        if str(unlock).strip() != UNLOCK_PHRASE:
            raise SystemExit("refused: MODE = 'locked' needs UNLOCK set to the exact confirmation phrase in RULES8 / "
                             "STAGE8_SPEC.md (push the spec first)")
        _STATE["unlocked"] = True
        return list(TRAIN_SUBS), list(TEST_SUBS)
    if mode == "smoke":
        _STATE["unlocked"] = False
        test = [s for s in TRAIN_SUBS if FOLD[s] == 0][:n_smoke_test]
        train = [s for s in TRAIN_SUBS if FOLD[s] != 0]
        return (train[:n_smoke_train] if n_smoke_train else train), test
    raise SystemExit(f"unknown MODE {mode!r}: use 'smoke' or 'locked'")


def check_test(subs):
    if set(subs) & C.LOCKED and not _STATE["unlocked"]:
        raise SystemExit("refused: locked patients requested outside MODE = 'locked'")
    return list(subs)


def sha_file(path):
    """SHA-256 of a text file with line endings normalised to LF and trailing newlines removed, so the hash of the copy
    written by the notebook equals the hash of the committed file on any OS (python -c on the repository file gives
    the same value)."""
    p = Path(path)
    if not p.exists():
        return None
    return hashlib.sha256(p.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip("\n").encode("utf-8")).hexdigest()


# ============================================================================ helpers
def cand(p, rec, u):
    c = C.cand_table(p, rec, u)
    c["u_p"] = u
    return c


def ev_patient(c, p, thr, t0=0.0):
    """stage-7 patient_eval plus the alarm counts needed for precision."""
    r = S7.patient_eval(c, p, thr, t0)
    alarm = (c["peak"] > thr) & (c["t"] >= t0)
    r["n_alarm"] = int(alarm.sum())
    r["n_true_alarm"] = int((alarm & c["true"]).sum())
    r["thr"] = float(thr)
    return r


def metrics8(P, ss, k):
    m = S7.metrics(P, ss, k)
    na = sum(P[s]["n_alarm"] for s in ss)
    nt = sum(P[s]["n_true_alarm"] for s in ss)
    nf = sum(P[s]["n_false"] for s in ss)
    days = sum(P[s]["days"] for s in ss if P[s]["days"] > 0)
    prec = nt / na if na else float("nan")
    se = m["se_pooled"]
    m.update(fa_per_24h=nf / days if days else float("nan"), fa_per_h=nf / days / 24 if days else float("nan"),
             precision=prec, f1=2 * prec * se / (prec + se) if na and (prec + se) > 0 else float("nan"),
             n_alarms=int(na), n_false=int(nf), hours=float(days * 24))
    return m


BOOT_KEYS = ("se_pooled", "se_pw", "fa_per_24h", "fa_per_h", "precision", "f1", "comp", "tta_median", "within30")


def boot_metrics(P, ss, k, n_boot, seed):
    return C.boot_diff(lambda x: {m: metrics8(P, x, k)[m] for m in BOOT_KEYS}, ss, n_boot, seed) if n_boot else {}


def diff8(PA, PB, k):
    def f(ss):
        a, b = metrics8(PA, ss, k), metrics8(PB, ss, k)
        la, lb = S7.paired_lat(PA, PB, ss)
        both = np.isfinite(la) & np.isfinite(lb)
        return dict(se_pooled=a["se_pooled"] - b["se_pooled"], se_pw=a["se_pw"] - b["se_pw"],
                    precision=a["precision"] - b["precision"], f1=a["f1"] - b["f1"], comp=a["comp"] - b["comp"],
                    tta_paired_median=float(np.median(la[both] - lb[both])) if both.any() else float("nan"))
    return f


def compare8(PA, PB, k, n_boot, seed):
    ss = sorted(set(PA) & set(PB))
    f = diff8(PA, PB, k)
    point = f(ss)
    la, lb = S7.paired_lat(PA, PB, ss)
    point["n_coalarmed"] = int((np.isfinite(la) & np.isfinite(lb)).sum())
    return dict(diff=point, ci=C.boot_diff(f, ss, n_boot, seed) if n_boot else {})


def _match_level(rate_fn, target, lo=1e-3, hi=1e4, n_iter=40):
    """Largest budget level (log-bisection) whose realised pooled false-alarm rate is <= target (stage 7)."""
    if rate_fn(lo) > target:
        return lo
    for _ in range(n_iter):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if rate_fn(mid) <= target else (lo, mid)
    return lo


def _pooled_rate(P):
    nf = sum(P[s]["n_false"] for s in P)
    d = sum(P[s]["days"] for s in P if P[s]["days"] > 0)
    return nf / d if d > 0 else float("nan")


def base_latency(c, thr):
    """Stage 6's latency: rule time at the base level (tdet) minus onset, earliest alarm per seizure."""
    lat = np.full(c["n_sz"], np.nan)
    for i in np.flatnonzero((c["peak"] > thr) & c["true"]):
        for j in c["hits"][i]:
            d = int(c["tdet"][i]) - c["onset"][j]
            if not d >= lat[j]:
                lat[j] = d
    return lat


def lo(ci, m):
    return ((ci or {}).get(m) or [float("nan"), float("nan")])[0]


def hi(ci, m):
    return ((ci or {}).get(m) or [float("nan"), float("nan")])[1]


# ============================================================================ the session
class Stage8:
    def __init__(self, mode, train, test, out_dir, ev, cache_dir, smoke=False, spec_path=None, n_boot=None, n_boot_auc=None,
                 B=None):
        self.mode, self.train, self.test, self.ev, self.cache_dir, self.smoke = mode, list(train), check_test(test), ev, cache_dir, smoke
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.n_boot = int(n_boot or (200 if smoke else 2000))
        self.n_boot_auc = int(n_boot_auc or (100 if smoke else 1000))
        self.B = int(B or (60 if smoke else 250))
        self.tag = "_smoke" if smoke else ""
        self.t0 = time.time()
        R1._FC.clear()
        S7.OUTCOMES.clear()
        self.OUT = {}          # (detector, scheme, k) -> {patient: ev_patient output}, for the exports
        here = Path(__file__).resolve().parent
        self.R = dict(engine=ENGINE8, mode=mode, smoke=smoke, rules=RULES8, published=PUBLISHED,
                      spec_sha256=sha_file(spec_path) if spec_path else None,
                      code_sha256={f: sha_file(here / f) for f in ("stage8_heldout.py", "stage7_integ.py", "stage6_r1.py",
                                                                    "stage6_core.py", "stage4_engine.py", "feats.py", "folds.py")},
                      env=C.env6(extra=("stage6_r1.py", "stage7_integ.py", "stage8_heldout.py")),
                      config=dict(detectors=list(DETS8), budgets=list(KS), primary_k=PRIMARY_K, ks_evt=list(KS_EVT),
                                  base_levels=dict(b0=U_B0, evt=U_EVT, svm_point=U_SVM), k_svm=K_SVM, p_paper=P_PAPER,
                                  T_c=T_C, delta=DELTA, n_boot=self.n_boot, n_boot_auc=self.n_boot_auc, B_cal=self.B,
                                  neg_frac_auc=NEG_FRAC_AUC, seed=SEED, xi_grid=[float(S7.XI_GRID_V2[0]), float(S7.XI_GRID_V2[-1])],
                                  detector=repr(E.det_model(SEED).get_params())),
                      results={}, errors={})

    # ------------------------------------------------------------------ training side (no locked patient involved)
    def prepare_train(self):
        info, train = E.integrity(self.train)
        self.train = C.guard(train)
        self.fmap = C.fold_map(self.train)
        self.R.update(train_integrity=info, n_train=len(self.train), train_subjects=self.train,
                      fold_map_sha=hashlib.sha256(json.dumps(sorted(self.fmap.items())).encode()).hexdigest()[:16])
        with C.timer("sample_and_cache"):
            self.S, self.REC = C.build_sample(self.train, self.ev, self.cache_dir, keep_aux=False)
        with C.timer("fit_oof"):
            M = C.fit_fold_models(self.S, self.fmap, dets=DETS8)
        with C.timer("score_oof"):
            C.score_patients(self.train, self.REC, M, self.fmap, self.ev, self.cache_dir)
        del M
        with C.timer("fit_final"):
            self.models = {d: E.det_model(SEED).fit(self.S["X"][:, C.DETS[d]], self.S["y"], sample_weight=self.S["w"])
                           for d in DETS8}
        n_rows, n_pos = int(len(self.S["y"])), int(self.S["y"].sum())
        del self.S
        with C.timer("thresholds"):
            self._thresholds()
        # cross-validated reference for P1 (the stage-7 B0 procedure, per-fold base levels and cutoffs)
        cv = {}
        for d in DETS8:
            P = S7.eval_scheme(self.REC, self.train, self.fmap, d, "b0", (PRIMARY_K,), U_B0)[0][PRIMARY_K]
            cv[d] = S7.metrics(P, self.train, PRIMARY_K)
        self.R["train_check"] = dict(fingerprint_all_oof=C.fingerprint(self.REC, self.train, "all"),
                                     per_second_auc_oof=S7.per_second_auc(self.REC, self.train, list(DETS8)),
                                     se_cv_b0_k24={d: cv[d]["se_pooled"] for d in DETS8}, cv_metrics_k24=cv,
                                     n_training_rows=n_rows, n_positive_rows=n_pos)
        C.log("training check:", {k: v for k, v in self.R["train_check"].items() if k != "cv_metrics_k24"})
        self.save()

    def _thresholds(self):
        REC, tr = self.REC, self.train
        TH = {}
        for d in DETS8:
            u = {r: C.permissive_level(REC, d, tr, r) for r in (U_B0, U_SVM)}
            CT = {r: {s: cand(REC[s][d], REC[s], u[r]) for s in tr} for r in u}
            TH[d] = dict(u=u, cut={k: C.false_rate_level(CT[U_B0], tr, k) for k in KS},
                         cut_svm=C.false_rate_level(CT[U_SVM], tr, K_SVM))
        u200 = C.permissive_level(REC, "all", tr, U_EVT)
        self.CT200 = {s: cand(REC[s]["all"], REC[s], u200) for s in tr}
        old = R1.XI_GRID
        R1.XI_GRID = S7.XI_GRID_V2
        try:
            self.fit = R1.train_fit([R1.p_struct(self.CT200[s], REC[s], REC[s]["all"]) for s in tr])
        finally:
            R1.XI_GRID = old
        TH["all"]["u_evt"] = u200
        self.TH = TH
        self.R["thresholds"] = {d: dict(u={str(r): v for r, v in TH[d]["u"].items()},
                                        cut={str(k): v for k, v in TH[d]["cut"].items()}, cut_svm=TH[d]["cut_svm"])
                                for d in DETS8}
        self.R["thresholds"]["all"]["u_evt"] = u200
        self.R["thresholds"]["evt_fit"] = dict(xi=float(self.fit["xi"]), n_used=int(self.fit["n_used"]),
                                               at_grid_edge=bool(self.fit["xi"] in (S7.XI_GRID_V2[0], S7.XI_GRID_V2[-1])))
        C.log("thresholds fixed:", self.R["thresholds"])

    # ------------------------------------------------------------------ test side
    def score_test(self):
        """Score each test patient once with the final models. Thresholds already exist, so nothing below can change them."""
        assert hasattr(self, "TH"), "prepare_train() first: thresholds must be fixed before any test patient is scored"
        info, test = E.integrity(check_test(self.test))
        self.R["test_integrity"] = info
        self.test = test
        self.RT = {}
        with C.timer("score_test"):
            for s in test:
                d = E.prep(s, self.ev)
                X = E.context(d["df"])
                rec = dict(runs=d["runs"], szm=d["szm"], impd=d["impd"], sz=d["sz"], hours=d["hours"], n=len(d["df"]))
                for det in DETS8:
                    p = self.models[det].predict_proba(X[:, C.DETS[det]])[:, 1].astype(np.float32)
                    p[rec["impd"]] = 0.0
                    rec[det] = p
                self.RT[s] = rec
                del d, X
        n_sz = {s: int(len(self.RT[s]["sz"])) for s in test}
        self.R["test_cohort"] = dict(n_patients=len(test), subjects=test, hours=float(sum(self.RT[s]["hours"] for s in test)),
                                     n_seizures=int(sum(n_sz.values())), patients_with_seizures=int(sum(v > 0 for v in n_sz.values())),
                                     seizures_per_patient=n_sz,
                                     evaluable_idea1=[s for s in test if self.RT[s]["n"] >= (T_C + 24) * 3600],
                                     fingerprint_all=C.fingerprint(self.RT, test, "all"))
        C.log("test cohort:", {k: v for k, v in self.R["test_cohort"].items() if k not in ("subjects", "seizures_per_patient")})
        self.save()

    # ------------------------------------------------------------------ parts
    def run(self, part):
        fn = {"EVENTS": self.part_events, "AUC": self.part_auc, "M8": self.part_m8}[part]
        t = time.time()
        try:
            with C.timer(f"part_{part}"):
                self.R["results"][part] = fn()
            self.R["errors"].pop(part, None)
            print(f"[{part}] done in {(time.time() - t) / 60:.1f} min:", self.R["results"][part].get("decision"))
        except Exception:  # noqa: BLE001
            self.R["errors"][part] = traceback.format_exc()
            print(f"[{part}] FAILED:", self.R["errors"][part].strip().splitlines()[-1])
        self.save()
        return self.R["results"].get(part)

    def part_events(self):
        RT, test, TH, nb = self.RT, self.test, self.TH, self.n_boot
        res = {"by_detector": {}, "context_points": {}, "all_minus_eeg": {}, "groups": {}, "latency_bias": {}}
        P = {}
        for d in DETS8:
            Cb = {s: cand(RT[s][d], RT[s], TH[d]["u"][U_B0]) for s in test}
            P[d] = {k: {s: ev_patient(Cb[s], RT[s][d], TH[d]["cut"][k]) for s in test} for k in KS}
            res["by_detector"][d] = {str(k): dict(point=metrics8(P[d][k], test, k), cut=TH[d]["cut"][k],
                                                  ci=boot_metrics(P[d][k], test, k, nb, SEED + 801 + int(k)))
                                     for k in KS}
            for k in KS:
                self.OUT[(d, "b0", k)] = P[d][k]
            # context points (section 6): probability 0.5 without a base level, and the cutoff for 11 / h
            C05 = {s: cand(RT[s][d], RT[s], P_PAPER) for s in test}
            P05 = {s: ev_patient(C05[s], RT[s][d], P_PAPER) for s in test}
            Csv = {s: cand(RT[s][d], RT[s], TH[d]["u"][U_SVM]) for s in test}
            Psv = {s: ev_patient(Csv[s], RT[s][d], TH[d]["cut_svm"]) for s in test}
            self.OUT[(d, "p0.5", K_SVM)] = P05
            self.OUT[(d, "fa11h", K_SVM)] = Psv
            res["context_points"][d] = {
                "prob_0.5": dict(point=metrics8(P05, test, K_SVM), ci=boot_metrics(P05, test, K_SVM, nb, SEED + 831)),
                "fa_11_per_h": dict(point=metrics8(Psv, test, K_SVM), cut=TH[d]["cut_svm"],
                                    ci=boot_metrics(Psv, test, K_SVM, nb, SEED + 832))}
            # seizure groups (descriptive)
            res["groups"][d] = {}
            for k in (6.0, 24.0):
                rows = []
                for s in test:
                    z = RT[s]["sz"]
                    for j in range(len(z)):
                        rows.append(dict(det=bool(P[d][k][s]["det"][j]), **{g: str(z[g].iloc[j]) for g in ("aware", "motor", "lobe", "vig")}))
                df = pd.DataFrame(rows)
                res["groups"][d][str(k)] = {g: {v: dict(n=int(len(x)), se=float(x["det"].mean())) for v, x in df.groupby(g)}
                                            for g in ("aware", "motor", "lobe", "vig")} if len(df) else {}
            # latency bias (stage 6's base-level latency vs the corrected one), `all` only
            if d == "all":
                for k in (6.0, 24.0):
                    old = np.concatenate([base_latency(Cb[s], TH[d]["cut"][k]) for s in test])
                    new = np.concatenate([P[d][k][s]["lat"] for s in test])
                    m = np.isfinite(old) & np.isfinite(new)
                    res["latency_bias"][str(k)] = dict(
                        base_level_median=float(np.median(old[m])) if m.any() else None,
                        applied_cutoff_median=float(np.median(new[m])) if m.any() else None,
                        median_shift=float(np.median(new[m] - old[m])) if m.any() else None, n=int(m.sum()))
        res["all_minus_eeg"] = {str(k): compare8(P["all"][k], P["eeg"][k], k, nb, SEED + 851) for k in KS}
        # primary decision
        se_cv = self.R["train_check"]["se_cv_b0_k24"]["all"]
        p1 = res["by_detector"]["all"][str(PRIMARY_K)]["point"]
        ok_se = p1["se_pooled"] >= se_cv - 0.10
        ok_fa = p1["fa_per_24h"] <= 1.5 * PRIMARY_K
        res["decision"] = dict(decision="GENERALISES" if ok_se and ok_fa else "DEGRADES",
                               criteria=dict(se_locked=p1["se_pooled"], se_cv=se_cv, bar=se_cv - 0.10, se_ok=bool(ok_se),
                                             fa_locked=p1["fa_per_24h"], fa_bar=1.5 * PRIMARY_K, fa_ok=bool(ok_fa)))
        return res

    def part_auc(self):
        from sklearn.metrics import average_precision_score, roc_auc_score
        RT, test = self.RT, self.test
        y = np.concatenate([RT[s]["szm"][~RT[s]["impd"]] for s in test])
        res = {"point": {}, "ci": {}, "n_seconds": int(len(y)), "n_seizure_seconds": int(y.sum())}
        for d in DETS8:
            p = np.concatenate([RT[s][d][~RT[s]["impd"]] for s in test])
            res["point"][d] = dict(auroc=float(roc_auc_score(y, p)), aupr=float(average_precision_score(y, p)))
            del p
        rng = np.random.default_rng(SEED + 861)
        sub = {}
        for s in test:
            ok = ~RT[s]["impd"]
            m = ok & (RT[s]["szm"] | (rng.random(RT[s]["n"]) < NEG_FRAC_AUC))
            yy = RT[s]["szm"][m]
            sub[s] = dict(y=yy, w=np.where(yy, 1.0, 1.0 / NEG_FRAC_AUC), **{d: RT[s][d][m] for d in DETS8})
        draws = {d: {"auroc": [], "aupr": []} for d in DETS8}
        for _ in range(self.n_boot_auc):
            pick = rng.choice(test, len(test))
            yy = np.concatenate([sub[s]["y"] for s in pick])
            if yy.all() or not yy.any():
                continue
            ww = np.concatenate([sub[s]["w"] for s in pick])
            for d in DETS8:
                pp = np.concatenate([sub[s][d] for s in pick])
                draws[d]["auroc"].append(roc_auc_score(yy, pp, sample_weight=ww))
                draws[d]["aupr"].append(average_precision_score(yy, pp, sample_weight=ww))
        res["ci"] = {d: {m: C.ci95(v) for m, v in x.items()} for d, x in draws.items()}
        res["decision"] = "descriptive"
        return res

    def part_m8(self):
        RT, test, nb = self.RT, self.test, self.n_boot
        u200, fit = self.TH["all"]["u_evt"], self.fit
        ev = [s for s in test if RT[s]["n"] >= (T_C + 24) * 3600]
        t0 = T_C * 3600
        C200 = {s: cand(RT[s]["all"], RT[s], u200) for s in ev}
        rng = np.random.default_rng(SEED + 11)
        PE = {k: {} for k in KS_EVT}
        for s in ev:
            cal = R1.calibrate(R1.p_struct(C200[s], RT[s], RT[s]["all"]), fit, T_C, KS_EVT, {}, B=self.B, rng=rng)
            for k in KS_EVT:
                PE[k][s] = ev_patient(C200[s], RT[s]["all"], float(S7.sig(cal[f"ub{DELTA}"][k])), t0)
        days = sum((C200[s]["n_sec"] - t0) / 86400 for s in ev)

        def cut(kk):
            return C.false_rate_level(self.CT200, self.train, kk)

        def rate_b0(kk):
            c_ = cut(kk)
            return sum(int(((C200[s]["peak"] > c_) & ~C200[s]["true"] & (C200[s]["t"] >= t0)).sum()) for s in ev) / days

        res = {"n_evaluable": len(ev), "evaluable": ev, "by_k": {}}
        for k in KS_EVT:
            self.OUT[("all", "idea1_v2", k)] = PE[k]
            target = _pooled_rate(PE[k])
            kk = _match_level(rate_b0, target)
            PB = {s: ev_patient(C200[s], RT[s]["all"], cut(kk), t0) for s in ev}
            self.OUT[("all", "b0_matched", k)] = PB
            PN = {s: ev_patient(C200[s], RT[s]["all"], cut(k), t0) for s in ev}
            self.OUT[("all", "b0_nominal_after_tc", k)] = PN
            res["by_k"][str(k)] = dict(v2=metrics8(PE[k], ev, k), b0_matched=metrics8(PB, ev, k), b0_nominal=metrics8(PN, ev, k),
                                       v2_pooled_rate=target, b0_level=kk, b0_pooled_rate=_pooled_rate(PB),
                                       matched=bool(_pooled_rate(PB) <= target + 1e-9),
                                       v2_minus_b0=S7.compare(PE[k], PB, k, nb, SEED + 811))
        cmp = {k: res["by_k"][str(k)]["v2_minus_b0"] for k in KS_EVT}
        adv = sum(S7.lb(cmp[k], "comp") > 0 for k in KS_EVT) >= 2
        equiv = all(S7.lb(cmp[k], "comp") >= -0.10 and S7.ub(cmp[k], "comp") <= 0.10 for k in KS_EVT)
        res["decision"] = dict(decision="ADVANTAGE SHOWN" if adv else ("EQUIVALENCE SHOWN" if equiv else "NO ADVANTAGE SHOWN"),
                               criteria=dict(matched_all=all(res["by_k"][str(k)]["matched"] for k in KS_EVT)))
        return res

    # ------------------------------------------------------------------ outputs
    def finish(self):
        self.R["decisions"] = {p: (r or {}).get("decision") for p, r in self.R["results"].items()}
        self.save()
        write_exports(self)
        write_report(self.R, self.out / f"s8_report{self.tag}.md")
        return self.R

    def save(self):
        self.R["timing_min"] = {k: round(v / 60, 2) for k, v in C.TIMES.items()}
        self.R["runtime_min"] = (time.time() - self.t0) / 60
        self.R["peak_rss_gb"] = C.peak_rss_gb()
        C.jdump(self.R, self.out / f"s8_results{self.tag}.json")


# ============================================================================ exports and report
def flatten(obj, path=()):
    rows = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            rows += flatten(v, path + (str(k),))
    elif isinstance(obj, (int, float, np.integer, np.floating)) and not isinstance(obj, bool):
        rows.append(("/".join(path[:-1]), path[-1], float(obj)))
    return rows


def write_exports(sess):
    out, tag, R = sess.out, sess.tag, sess.R
    # point values only (intervals are lists, which flatten skips; they go to s8_intervals.csv)
    m = [r for part in ("EVENTS", "AUC", "M8") if part in R["results"] for r in flatten(R["results"][part], (part,))]
    pd.DataFrame(m, columns=["path", "metric", "value"]).to_csv(out / f"s8_metrics{tag}.csv", index=False)
    cmp = []
    for part in ("EVENTS", "AUC", "M8"):
        for path, ci in _cis(R["results"].get(part, {}), (part,)):
            for meas, iv in ci.items():
                if iv:
                    cmp.append(("/".join(path), meas, iv[0], iv[1]))
    pd.DataFrame(cmp, columns=["path", "measure", "ci_lo", "ci_hi"]).to_csv(out / f"s8_intervals{tag}.csv", index=False)
    pr, sr = [], []
    for (d, scheme, k), P in sess.OUT.items():
        for s, r in P.items():
            pr.append(dict(detector=d, scheme=scheme, k=k, patient=s, n_false=r["n_false"], n_alarm=r["n_alarm"],
                           n_true_alarm=r["n_true_alarm"], days=r["days"], thr=r["thr"], n_sz=len(r["det"])))
            z = sess.RT[s]["sz"]
            for i, j in enumerate(r["sz"]):
                sr.append(dict(detector=d, scheme=scheme, k=k, patient=s, seizure=int(j), detected=bool(r["det"][i]),
                               tta_s=r["lat"][i], **{g: str(z[g].iloc[j]) for g in ("aware", "motor", "lobe", "vig")}))
    pd.DataFrame(pr).to_csv(out / f"s8_patient_outcomes{tag}.csv.gz", index=False)
    pd.DataFrame(sr).to_csv(out / f"s8_seizure_outcomes{tag}.csv.gz", index=False)
    C.jdump(dict(config=R["config"], rules=R["rules"], spec_sha256=R["spec_sha256"], code_sha256=R["code_sha256"],
                 thresholds=R.get("thresholds")), out / f"s8_config{tag}.json")


def _cis(obj, path):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "ci" and isinstance(v, dict) and all(isinstance(x, (list, type(None))) for x in v.values()):
                out.append((path, v))
            elif k == "ci" and isinstance(v, dict):
                for d, x in v.items():
                    if isinstance(x, dict):
                        out.append((path + (d,), x))
            else:
                out += _cis(v, path + (str(k),))
    return out


def _f(x, f="{:.3f}"):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f.format(x)


def _ci(ci, m, f="{:.3f}"):
    v = (ci or {}).get(m)
    return "" if not v else f" ({_f(v[0], f)} to {_f(v[1], f)})"


def write_report(R, path):
    L = [f"# Stage 8: the locked-patient evaluation{' (SMOKE RUN: stand-in test patients, not a result)' if R['smoke'] else ''}", "",
         f"Mode **{R['mode']}**. Spec SHA-256 `{R.get('spec_sha256')}`. Every decision follows RULES8 / STAGE8_SPEC.md, "
         "fixed before the run.", ""]
    tc, tr = R.get("test_cohort", {}), R.get("train_check", {})
    L += ["## Cohort", "",
          f"- Training: {R.get('n_train')} patients; out-of-fold `all` AUROC {_f(tr.get('per_second_auc_oof', {}).get('all'))}; "
          f"Se_CV (B0 k = 24) all {_f(tr.get('se_cv_b0_k24', {}).get('all'))}, eeg {_f(tr.get('se_cv_b0_k24', {}).get('eeg'))}.",
          f"- Test: {tc.get('n_patients')} patients, {_f(tc.get('hours'), '{:.0f}')} h, {tc.get('n_seizures')} seizures in "
          f"{tc.get('patients_with_seizures')} patients; {len(tc.get('evaluable_idea1', []))} with >= 48 h (Idea 1).",
          f"- Missing test patients: {R.get('test_integrity', {}).get('missing')}", ""]
    if R["errors"]:
        L += ["## Errors", ""] + [f"- {k}: `{v.strip().splitlines()[-1]}`" for k, v in R["errors"].items()] + [""]
    ev = R["results"].get("EVENTS")
    if ev:
        d = ev["decision"]
        c = d["criteria"]
        L += ["## P1 (primary)", "", f"**{d['decision']}**: locked sensitivity {_f(c['se_locked'])} vs bar {_f(c['bar'])} "
              f"(Se_CV {_f(c['se_cv'])} - 0.10); realised false alarms {_f(c['fa_locked'], '{:.1f}')} / 24 h vs bar "
              f"{_f(c['fa_bar'], '{:.0f}')}.", "", "## S1-S2: event metrics at the frozen cutoffs", "",
              "| Detector | k / 24 h | Se pooled | Se_pw | FA / 24 h | FA / h | Precision | F1 | Compliance | median TTA (s) | within 30 s |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for det, byk in ev["by_detector"].items():
            for k, r in byk.items():
                p, ci = r["point"], r["ci"]
                L.append(f"| {det} | {k} | {_f(p['se_pooled'])}{_ci(ci, 'se_pooled')} | {_f(p['se_pw'])}{_ci(ci, 'se_pw')} | "
                         f"{_f(p['fa_per_24h'], '{:.1f}')}{_ci(ci, 'fa_per_24h', '{:.1f}')} | {_f(p['fa_per_h'], '{:.2f}')} | "
                         f"{_f(p['precision'])}{_ci(ci, 'precision')} | {_f(p['f1'])}{_ci(ci, 'f1')} | {_f(p['comp'], '{:.2f}')} | "
                         f"{_f(p['tta_median'], '{:.0f}')} | {_f(p['within30'], '{:.2f}')} |")
        L += ["", "## S3: multimodal gain (all - eeg, paired)", "",
              "| k | Se pooled | Se_pw | Precision | paired median TTA (s) | co-alarmed |", "| --- | --- | --- | --- | --- | --- |"]
        for k, r in ev["all_minus_eeg"].items():
            x, ci = r["diff"], r["ci"]
            L.append(f"| {k} | {_f(x['se_pooled'], '{:+.3f}')}{_ci(ci, 'se_pooled', '{:+.3f}')} | {_f(x['se_pw'], '{:+.3f}')}"
                     f"{_ci(ci, 'se_pw', '{:+.3f}')} | {_f(x['precision'], '{:+.3f}')}{_ci(ci, 'precision', '{:+.3f}')} | "
                     f"{_f(x['tta_paired_median'], '{:+.1f}')}{_ci(ci, 'tta_paired_median', '{:+.1f}')} | {x['n_coalarmed']} |")
        L += ["", "## S5: context points next to the published baselines (descriptive; different scoring, see the spec)", "",
              "| Model | Signals | Operating point | Sensitivity | FA / h | Precision | F1 |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for n in ("SVM", "ChronoNet"):
            q = PUBLISHED[n]
            L.append(f"| {n} (published) | bte-EEG | threshold 0.5 | {q['sens']:.3f} | {q['fa_per_h']} | n/a | n/a |")
        for det, cp in ev["context_points"].items():
            for name, r in cp.items():
                p = r["point"]
                L.append(f"| ours `{det}` | {'all wearable' if det == 'all' else 'bte-EEG'} | {name} | {_f(p['se_pooled'])}"
                         f"{_ci(r['ci'], 'se_pooled')} | {_f(p['fa_per_h'], '{:.2f}')} | {_f(p['precision'])} | {_f(p['f1'])} |")
        L += ["", "## S6: sensitivity by seizure group (descriptive)", ""]
        for det, byk in ev["groups"].items():
            for k, g in byk.items():
                L.append(f"- `{det}` k = {k}: " + "; ".join(f"{grp}: " + ", ".join(f"{v} {x['se']:.2f} (n={x['n']})" for v, x in vals.items())
                                                           for grp, vals in g.items()))
        L += ["", "## S7: latency measurement bias (`all`)", ""]
        for k, b in ev["latency_bias"].items():
            L.append(f"- k = {k}: base level {_f(b['base_level_median'], '{:.0f}')} s -> applied cutoff "
                     f"{_f(b['applied_cutoff_median'], '{:.0f}')} s (median shift {_f(b['median_shift'], '{:+.0f}')} s, n = {b['n']})")
    au = R["results"].get("AUC")
    if au:
        L += ["", "## S4: per-second AUROC and AUPR", "", "| Model | AUROC | AUPR |", "| --- | --- | --- |"]
        for n in ("SVM", "ChronoNet"):
            L.append(f"| {n} (published, 2-s epochs) | {PUBLISHED[n]['auroc']} | {PUBLISHED[n]['aupr']} |")
        for det, p in au["point"].items():
            L.append(f"| ours `{det}` (1-s) | {_f(p['auroc'])}{_ci(au['ci'].get(det), 'auroc')} | {_f(p['aupr'])}{_ci(au['ci'].get(det), 'aupr')} |")
    m8 = R["results"].get("M8")
    if m8:
        L += ["", f"## M8: Idea 1 v2 vs pooled cutoff at a matched rate ({m8['n_evaluable']} evaluable patients)", "",
              f"**{m8['decision']['decision']}**", "",
              "| k | v2 rate | B0 rate (matched) | v2 comp / Se_pw | B0 comp / Se_pw | v2 - B0 comp | v2 - B0 Se_pw |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for k, r in m8["by_k"].items():
            c = r["v2_minus_b0"]
            L.append(f"| {k} | {_f(r['v2_pooled_rate'], '{:.2f}')} | {_f(r['b0_pooled_rate'], '{:.2f}')}{'' if r['matched'] else ' (not matched)'} | "
                     f"{_f(r['v2']['comp'], '{:.2f}')} / {_f(r['v2']['se_pw'])} | {_f(r['b0_matched']['comp'], '{:.2f}')} / "
                     f"{_f(r['b0_matched']['se_pw'])} | {_f(c['diff']['comp'], '{:+.2f}')}{_ci(c['ci'], 'comp', '{:+.2f}')} | "
                     f"{_f(c['diff']['se_pw'], '{:+.3f}')}{_ci(c['ci'], 'se_pw', '{:+.3f}')} |")
    L += ["", "Timing (min): " + ", ".join(f"{k} {v}" for k, v in R.get("timing_min", {}).items()),
          f"Runtime {_f(R.get('runtime_min'), '{:.0f}')} min, peak RAM {_f(R.get('peak_rss_gb'), '{:.1f}')} GB."]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def make_figures(R, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs, tag = [], "_smoke" if R["smoke"] else ""
    ev, m8 = R["results"].get("EVENTS"), R["results"].get("M8")
    if ev:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for det, col in (("all", "C0"), ("eeg", "C1")):
            pts = [(r["point"]["fa_per_h"], r["point"]["se_pooled"], r["ci"].get("se_pooled")) for r in ev["by_detector"][det].values()]
            pts += [(r["point"]["fa_per_h"], r["point"]["se_pooled"], r["ci"].get("se_pooled")) for r in ev["context_points"][det].values()]
            pts.sort()
            x = [p[0] for p in pts]
            y = [p[1] for p in pts]
            e = np.array([[p[1] - p[2][0], p[2][1] - p[1]] if p[2] else [0, 0] for p in pts]).T
            ax.errorbar(x, y, yerr=e, fmt="o-", color=col, capsize=3, label=f"ours `{det}` (locked patients)")
        for n, mk in (("SVM", "s"), ("ChronoNet", "^")):
            ax.plot(PUBLISHED[n]["fa_per_h"], PUBLISHED[n]["sens"], mk, color="k", ms=8, label=f"{n} (published, EEG, other scoring)")
        ax.set_xscale("log")
        ax.set_xlabel("false alarms per hour")
        ax.set_ylabel("event sensitivity")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        ax.set_title("Locked patients sub-097..125")
        p = Path(out_dir) / f"s8_fig_operating_points{tag}.png"
        fig.tight_layout()
        fig.savefig(p, dpi=120)
        plt.close(fig)
        figs.append(str(p))
    if m8:
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ks = list(m8["by_k"])
        d = [m8["by_k"][k]["v2_minus_b0"]["diff"]["comp"] for k in ks]
        ci = [m8["by_k"][k]["v2_minus_b0"]["ci"].get("comp") or [v, v] for k, v in zip(ks, d)]
        ax.errorbar(range(len(ks)), d, yerr=np.array([[v - c[0], c[1] - v] for v, c in zip(d, ci)]).T, fmt="o", capsize=4)
        ax.axhline(0, color="grey", lw=0.8)
        for b in (-0.10, 0.10):
            ax.axhline(b, color="grey", lw=0.6, ls=":")
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([f"k={k}" for k in ks])
        ax.set_ylabel("compliance v2 - B0 (matched rate)")
        ax.set_title("M8: Idea 1 on unseen patients")
        p = Path(out_dir) / f"s8_fig_m8{tag}.png"
        fig.tight_layout()
        fig.savefig(p, dpi=120)
        plt.close(fig)
        figs.append(str(p))
    return figs
