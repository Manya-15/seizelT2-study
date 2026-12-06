"""Stage 7 as three parallel Kaggle sessions (exploratory, training split only).

The split follows the computational layers, so that every paired comparison stays inside one session (stage 6 showed
that two Kaggle machines give slightly different LightGBM scores, so scores are never paired across sessions):

  S1  threshold layer: baselines and the alarm-budget framework. Detectors all / eeg / ecg (15 fits).
        V     Idea 1 v1 vs v2                                     (stage7_integ.part_v, rule V)
        M     v2 against the baselines B0 (pooled cutoff), B2 (per-patient empirical quantile), B3 (105 % of day-1
              maximum), at nominal budgets and at a MATCHED pooled false-alarm rate     (rules M, M-B2)
        SENS  sensitivity of v2 to its settings (T_c, delta, base level) and to the detector     (descriptive)
        T1    time-to-alarm by modality, corrected measurement   (stage7_integ.part_t1, rule T1)
        T3    time-to-alarm of post-processors at matched budgets (stage7_integ.part_t3, rule T3)
  S2  detector layer, primary: the pre-registered component arms (stage7_integ.part_a, rules A-*). 25 fits.
  S3  detector layer, robustness: the same components under other settings, each family with its own baseline.
        VAR    hyperparameter variants (onset window and weight, hard-negative fraction and weight), plus the two
               primary arms as anchors (reproducibility of S2 on another machine)
        SEED   another LightGBM seed (baseline, mining and arms)
        SPLIT  another patient partition into 5 folds
        EEG    the EEG-only detector (generalisation to a reduced wearable)
      Rule R (robustness) is evaluated here; the consolidator combines it with S2's rules.

No session needs another's output at run time. kaggle/s7_consolidate.py merges the three result zips afterwards.
Every rule is fixed in RULES7 (stage7_integ.py) and RULES7S (here) before any data is read.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import traceback
from pathlib import Path

import numpy as np

import stage4_engine as E
import stage6_core as C
import stage6_r1 as R1
import stage7_integ as S7
from folds import SEED

ENGINE7S = "stage7-sessions 2026-12-06"
KS_V = (0.29, 1.0, 2.0, 6.0, 24.0)

ROLES = {"S1": "threshold layer: baselines (B0, B2, B3, Idea 1 v1) vs Idea 1 v2; settings sensitivity; time-to-alarm (T1, T3)",
         "S2": "detector layer, primary: onset weighting and hard-negative components vs the baseline detector (part A)",
         "S3": "detector layer, robustness: component variants, another seed, another partition, EEG-only detector"}
PARTS = {"S1": ("V", "M", "SENS", "T1", "T3"), "S2": ("A",), "S3": ("VAR", "SEED", "SPLIT", "EEG")}
BASE_DETS = {"S1": ("all", "eeg", "ecg"), "S2": ("all",), "S3": ("all",)}

RULES7S = {
    "M (Idea 1 v2 vs pooled cutoff at a matched alarm rate)": [
        "For each k in {1, 2, 6}: B0's budget is moved until its pooled false-alarm rate over the same patients and the "
        "same period (after T_c) is at most Idea 1 v2's. This uses the evaluation labels, so it is an evaluation device "
        "that favours the baseline, not a method.",
        "PASS (the core claim survives the fair comparison): at every k, v2 - B0(matched) compliance >= +0.10 with "
        "lower bound > 0, AND patient-weighted sensitivity difference lower bound > -0.05. Compliance passing alone "
        "-> 'trade-off, not dominance'.",
    ],
    "M-B2 (is the tail model needed?)": [
        "Same matching against B2, the per-patient empirical quantile of the first T_c hours, matched by rank: every "
        "patient's threshold is their (j+1)-th highest day-1 candidate, j = 0 being the day-1 maximum; the largest j "
        "whose pooled rate is at most v2's is used. A k at which even j = 0 alarms more than v2 is 'not matched' and "
        "excluded (the same applies to B0; rule M needs B0 matched at all three k).",
        "PASS (the EVT machinery is justified): at every matched k among 1 and 2, v2 - B2(matched) compliance has "
        "lower bound > 0. No matched k -> 'not evaluable'. Otherwise the simpler B2 does as well and the paper must say so.",
    ],
    "SENS": ["Descriptive only. Never used to choose a setting for any other part or for a confirmatory run."],
    "R (robustness of a detector component, S3)": [
        "Settings: onset -> onset10, onset40, onset20x10 (VAR), SEED, SPLIT, EEG; hn1 -> hn1_f002, hn1_f01 (VAR), SEED, "
        "SPLIT, EEG; hn3 -> hn3_f002, hn3_f01, hn10 (VAR), SEED, SPLIT, EEG. Each compared with its own family baseline.",
        "Measure: onset = paired median time-to-alarm difference at B0 k = 6 (favourable < 0); hn = patient-weighted "
        "sensitivity difference under Idea 1 v2 at k = 2 (favourable > 0).",
        "ROBUST: favourable point estimate in all settings but at most one, AND no setting with the interval entirely "
        "on the unfavourable side, AND (hn only) no setting where Idea 1 v2 compliance at k = 2 drops by > 0.05. A "
        "missing setting makes the result 'incomplete'.",
    ],
    "Final mapping (consolidator)": [
        "A component is retained as a supporting component only if it passes its S2 rule AND is ROBUST in S3. Passing "
        "S2 but not robust -> 'not retained (fragile)'. Failing S2 -> not retained; S3 variants never rescue it "
        "(that would be tuning until something passes).",
        "Time-to-alarm: S1 T1 or T3 PASS -> co-endpoint of Idea 1 with its own results section; otherwise a "
        "descriptive co-endpoint. Onset weighting retained only as above.",
        "Top-push: hn1 or hn3 retained as above -> 'supporting component only (GBDT hard negatives)'; otherwise discard.",
    ],
}

ROBUST_SETTINGS = {
    "onset": [("VAR", "onset10"), ("VAR", "onset40"), ("VAR", "onset20x10"), ("SEED", "onset"), ("SPLIT", "onset"), ("EEG", "onset")],
    "hn1": [("VAR", "hn1_f002"), ("VAR", "hn1_f01"), ("SEED", "hn1"), ("SPLIT", "hn1"), ("EEG", "hn1")],
    "hn3": [("VAR", "hn3_f002"), ("VAR", "hn3_f01"), ("VAR", "hn10"), ("SEED", "hn3"), ("SPLIT", "hn3"), ("EEG", "hn3")],
}
_SAME_ARMS = {"onset": dict(onset=(20, 3.0)), "hn1": dict(frac=0.005, gamma=1.0), "hn3": dict(frac=0.005, gamma=3.0)}
FAMILIES = {
    "VAR": dict(seed=SEED, variant=0, det="all", fracs=(0.002, 0.005, 0.01),
                arms={"onset": dict(onset=(20, 3.0)), "hn3": dict(frac=0.005, gamma=3.0),          # anchors (= S2 arms)
                      "onset10": dict(onset=(10, 3.0)), "onset40": dict(onset=(40, 3.0)), "onset20x10": dict(onset=(20, 10.0)),
                      "hn1_f002": dict(frac=0.002, gamma=1.0), "hn1_f01": dict(frac=0.01, gamma=1.0),
                      "hn3_f002": dict(frac=0.002, gamma=3.0), "hn3_f01": dict(frac=0.01, gamma=3.0),
                      "hn10": dict(frac=0.005, gamma=10.0)}),
    "SEED": dict(seed=SEED + 1, variant=0, det="all", fracs=(0.005,), arms=_SAME_ARMS),
    "SPLIT": dict(seed=SEED, variant=1, det="all", fracs=(0.005,), arms=_SAME_ARMS),
    "EEG": dict(seed=SEED, variant=0, det="eeg", fracs=(0.005,), arms=_SAME_ARMS),
}

# settings a user may change in the notebook; any change marks the run as "modified" (not the pre-registered run)
OVERRIDABLE = {"n_boot": None, "B_cal": None, "onset_secs": "ONSET_S", "onset_mult": "ONSET_X", "hn_frac": "HN_FRAC"}


def common_config(n_boot, B):
    """The experimental configuration every session prints, saves and the consolidator compares."""
    d = E.det_model(SEED).get_params()
    return dict(
        seed=SEED, patients="training split sub-001..096 (sub-097..125 refused by the code)",
        folds="src/folds.py fixed 5 patient folds; S3 SPLIT also uses partition variant 1 (seed SEED + 101)",
        detector={k: d[k] for k in ("n_estimators", "learning_rate", "num_leaves", "min_child_samples", "subsample",
                                    "subsample_freq", "colsample_bytree")},
        training_sample="all seizure seconds + 4 % of seconds outside the near-seizure zone; impedance seconds dropped; "
                        "seizure seconds weighted min(1, 60 s / duration)",
        features="frozen feats.py, 66 causal context features (3 x 22)",
        candidate_rule="8 of 10 s, merge < 90 s, split at 300 s", tolerance_s=[E.TOL_PRE, E.TOL_POST],
        budgets=dict(v=KS_V, b0=S7.KS_B0, evt=S7.KS_EVT),
        idea1_v1=dict(xi_grid=[float(S7.XI_GRID_V1[0]), float(S7.XI_GRID_V1[-1])], base_rate=S7.U_V1, T_c_h=S7.T_C, delta=0.1),
        idea1_v2=dict(xi_grid=[float(S7.XI_GRID_V2[0]), float(S7.XI_GRID_V2[-1])], base_rate=S7.U_V2, T_c_h=S7.T_C, delta=0.1),
        onset=dict(secs=S7.ONSET_S, mult=S7.ONSET_X), hard_negatives=dict(frac=S7.HN_FRAC, stride=S7.HN_STRIDE, gammas=[1.0, 3.0]),
        n_boot=n_boot, B_cal=B, time_to_alarm="onset to the counted alarm (first second at/after the rule time with "
                                                "score above the applied threshold); paired on co-detected seizures")


# ============================================================================ S1 parts
def _pooled_rate(P):
    nf = sum(P[s]["n_false"] for s in P)
    d = sum(P[s]["days"] for s in P if P[s]["days"] > 0)
    return nf / d if d > 0 else float("nan")


def _match_level(rate_fn, target, lo=1e-3, hi=1e4, n_iter=40):
    """Largest budget level (log-bisection) whose realised pooled false-alarm rate is <= target."""
    if rate_fn(lo) > target:
        return lo
    for _ in range(n_iter):
        mid = math.sqrt(lo * hi)
        if rate_fn(mid) <= target:
            lo = mid
        else:
            hi = mid
    return lo


def part_m(sess):
    REC, subs, fmap, n_boot, B = sess.REC, sess.subs, sess.fmap, sess.n_boot, sess.B
    res = {"rules": {k: v for k, v in RULES7S.items() if k.startswith("M")}}
    PE, _ = S7.eval_scheme(REC, subs, fmap, "all", "evt", KS_V, S7.U_V2, B=B)
    PO = {"B0": S7.eval_scheme(REC, subs, fmap, "all", "b0", KS_V, S7.U_V2, after_tc=True)[0],
          "B2": S7.eval_scheme(REC, subs, fmap, "all", "b2", KS_V, S7.U_V2)[0],
          "B3": S7.eval_scheme(REC, subs, fmap, "all", "b3", KS_V, S7.U_V2)[0]}
    res["nominal"] = {"v2": {str(k): S7.metrics(PE[k], sorted(PE[k]), k) for k in KS_V}}
    for n, P in PO.items():
        res["nominal"][n] = {str(k): S7.metrics(P[k], sorted(P[k]), k) for k in KS_V}
    res["nominal_v2_minus"] = {n: {str(k): S7.compare(PE[k], P[k], k, n_boot, SEED + 401) for k in KS_V} for n, P in PO.items()}
    # matched pooled false-alarm rate (same patients, same period after T_c)
    Cs, CT, _ = R1.fcands(REC, "all", subs, fmap, rate=S7.U_V2)
    ev_subs = S7.evaluable(REC, subs)
    t0 = S7.T_C * 3600
    days = sum((Cs[s]["n_sec"] - t0) / 86400 for s in ev_subs)
    ps = {s: R1.p_struct(Cs[s]) for s in ev_subs}

    def nf(s, thr):
        c = Cs[s]
        return int(((c["peak"] > thr) & ~c["true"] & (c["t"] >= t0)).sum())

    def rate_b0(kk):
        cut = C.heldout_cutoffs(CT, kk)
        return sum(nf(s, cut[fmap[s]]) for s in ev_subs) / days

    # B2 matched by rank: threshold = the patient's (j+1)-th highest day-1 candidate (j = 0: the day-1 maximum), the
    # same j for every patient. Rank instead of stage 6's budget argument, which cannot go stricter than j = 1.
    cal = {s: np.sort(ps[s]["z"][ps[s]["t"] < t0])[::-1] for s in ev_subs}
    thr_b2 = lambda s, j: float(S7.sig(cal[s][j] if len(cal[s]) > j else ps[s]["u"]))
    j_max = max([len(v) for v in cal.values()] + [1])

    def rate_b2(j):
        return sum(nf(s, thr_b2(s, j)) for s in ev_subs) / days

    def eval_b2(j):
        P = {s: S7.patient_eval(Cs[s], REC[s]["all"], thr_b2(s, j), t0) for s in ev_subs}
        S7.OUTCOMES[("all", "b2_rank", float(S7.U_V2), (8, 10), float(S7.T_C), 0.1, True, "v2", float(j))] = P
        return P

    res["matched"] = {}
    for k in KS_V:
        target = _pooled_rate(PE[k])
        row = {"v2_pooled_rate": target}
        kk = _match_level(rate_b0, target)
        P0 = S7.eval_scheme(REC, subs, fmap, "all", "b0", (kk,), S7.U_V2, after_tc=True)[0][float(kk)]
        j = 0
        while j + 1 < j_max and rate_b2(j + 1) <= target:      # the rate never falls as j grows
            j += 1
        P2 = eval_b2(j)
        for n, P, lvl in (("B0", P0, kk), ("B2", P2, j)):
            r = _pooled_rate(P)
            row[n] = dict(level=lvl, pooled_rate=r, matched=bool(r <= target + 1e-9),
                          metrics=S7.metrics(P, sorted(P), k), v2_minus=S7.compare(PE[k], P, k, n_boot, SEED + 411))
        res["matched"][str(k)] = row
    mt = res["matched"]
    ks_b0 = [k for k in (1.0, 2.0, 6.0) if mt[str(k)]["B0"]["matched"]]
    ks_b2 = [k for k in (1.0, 2.0) if mt[str(k)]["B2"]["matched"]]
    comp_ok = bool(ks_b0) and len(ks_b0) == 3 and all(
        mt[str(k)]["B0"]["v2_minus"]["diff"]["comp"] >= 0.10 and S7.lb(mt[str(k)]["B0"]["v2_minus"], "comp") > 0 for k in ks_b0)
    se_ok = bool(ks_b0) and all(S7.lb(mt[str(k)]["B0"]["v2_minus"], "se_pw") > -0.05 for k in ks_b0)
    b2_ok = bool(ks_b2) and all(S7.lb(mt[str(k)]["B2"]["v2_minus"], "comp") > 0 for k in ks_b2)
    m_dec = ("not evaluable (B0 could not be matched at every k)" if len(ks_b0) < 3 else
             "PASS" if comp_ok and se_ok else ("trade-off, not dominance" if comp_ok else "FAIL"))
    b2_dec = ("not evaluable (B2 cannot be made as strict as v2 at k = 1, 2: even its day-1-maximum threshold alarms more)"
              if not ks_b2 else "PASS" if b2_ok else "FAIL (B2 does as well)")
    res["decision"] = {"M": m_dec, "M-B2": b2_dec,
                       "criteria": dict(compliance_gain=comp_ok, sensitivity_noninferior=se_ok, beats_b2=b2_ok,
                                        matched_k_b0=ks_b0, matched_k_b2=ks_b2)}
    res["decision"]["decision"] = f"M: {res['decision']['M']}; M-B2: {res['decision']['M-B2']}"
    return res


SENS_VARIANTS = {"T_c 12 h": dict(T_c=12.0), "T_c 48 h": dict(T_c=48.0), "delta 0.2": dict(delta=0.2),
                 "base level 150": dict(rate=150.0), "base level 300": dict(rate=300.0),
                 "detector eeg": dict(key="eeg"), "detector ecg": dict(key="ecg")}


def part_sens(sess):
    REC, subs, fmap, n_boot, B = sess.REC, sess.subs, sess.fmap, sess.n_boot, sess.B
    res = {"rules": RULES7S["SENS"], "variants": {k: {a: v for a, v in d.items()} for k, d in SENS_VARIANTS.items()}}
    P0, _ = S7.eval_scheme(REC, subs, fmap, "all", "evt", KS_V, S7.U_V2, B=B)
    res["by_variant"] = {"v2 (primary)": {str(k): S7.metrics(P0[k], sorted(P0[k]), k) for k in KS_V}}
    res["minus_primary"] = {}
    for name, v in SENS_VARIANTS.items():
        P, info = S7.eval_scheme(REC, subs, fmap, v.get("key", "all"), "evt", KS_V, v.get("rate", S7.U_V2), B=B,
                                 T_c=v.get("T_c", S7.T_C), delta=v.get("delta", 0.1))
        res["by_variant"][name] = {str(k): S7.metrics(P[k], sorted(P[k]), k) for k in KS_V}
        res["by_variant"][name]["xi"] = {str(f): x["xi"] for f, x in info.items()}
        res["minus_primary"][name] = {str(k): S7.compare(P[k], P0[k], k, n_boot, SEED + 421) for k in KS_V}
    res["decision"] = {"decision": "descriptive (no rule)"}
    return res


# ============================================================================ S3 families
def run_family(sess, fam):
    F = FAMILIES[fam]
    REC, subs, S = sess.REC, sess.subs, sess.S
    fmap = sess.fmap if F["variant"] == 0 else C.fold_map(subs, variant=F["variant"])
    cols = C.DETS[F["det"]]
    model_fn = lambda: E.det_model(F["seed"])
    pre = f"{fam.lower()}_"
    base_key = "all" if fam == "VAR" else pre + "base"
    res = {"family": dict(F),
           "fold_partition_variant": F["variant"], "baseline": base_key, "fit_min": {}}
    Ms = {}
    if fam != "VAR":
        t0 = time.perf_counter()
        Ms[base_key] = S7.fit_arm(S, fmap, S["w"], None, None, model_fn, cols)
        res["fit_min"]["base"] = (time.perf_counter() - t0) / 60
    hard = None
    if any("gamma" in a for a in F["arms"].values()):
        t0 = time.perf_counter()
        with C.timer(f"hn_mining_{fam}"):
            hard = S7.mine_hard_negatives(S, REC, fmap, sess.ev, sess.cache_dir, model_fn, fracs=F["fracs"], cols=cols,
                                          seed=F["seed"])
        res["mining_min"] = (time.perf_counter() - t0) / 60
        res["hard_negative_rows_per_fold"] = {str(f): {int(k): int(len(x)) for k, x in h.items()} for f, h in hard.items()}
    for arm, a in F["arms"].items():
        t0 = time.perf_counter()
        w = S7.onset_weights(S, REC, *a["onset"]) if "onset" in a else S["w"]
        hn = hard[float(a["frac"])] if "gamma" in a else None
        with C.timer(f"fit_{fam}"):
            Ms[pre + arm] = S7.fit_arm(S, fmap, w, hn, a.get("gamma"), model_fn, cols)
        res["fit_min"][arm] = (time.perf_counter() - t0) / 60
    t0 = time.perf_counter()
    C.score_patients(subs, REC, Ms, fmap, sess.ev, sess.cache_dir, dets=list(Ms), cols_of=lambda d: cols)
    res["score_min"] = (time.perf_counter() - t0) / 60
    del Ms, hard
    keys = [base_key] + [pre + a for a in F["arms"]]
    ev_res, _, _ = S7.eval_arms(REC, subs, fmap, keys, base_key, sess.n_boot, sess.B, label="base", seeds=(431, 441))
    strip = lambda d: {(k[len(pre):] if k.startswith(pre) else ("base" if k == base_key else k)): v for k, v in d.items()}
    for k, v in ev_res.items():
        res[k] = strip(v)
    for k in keys:                                  # free the family's score vectors (the primary "all" stays)
        if k != "all":
            for s in subs:
                REC[s].pop(k, None)
    res["decision"] = {"decision": "see rule R (robustness summary)"}
    return res


def robustness(results):
    """Rule R from the S3 family results (independent of S2; the consolidator combines both)."""
    out = {}
    for comp, settings in ROBUST_SETTINGS.items():
        rows, missing = [], []
        for fam, arm in settings:
            r = (results.get(fam) or {})
            if "b0_vs_base" not in r or arm not in r.get("b0_vs_base", {}):
                missing.append(f"{fam}/{arm}")
                continue
            if comp == "onset":
                x = r["b0_vs_base"][arm]["6.0"]
                d, lo, hi = x["diff"]["tta_paired_median"], S7.lb(x, "tta_paired_median"), S7.ub(x, "tta_paired_median")
                fav, bad = (d < 0) if np.isfinite(d) else False, bool(np.isfinite(lo) and lo > 0)
                comp_drop = None
            else:
                x = r["evt_vs_base"][arm]["2.0"]
                d, lo, hi = x["diff"]["se_pw"], S7.lb(x, "se_pw"), S7.ub(x, "se_pw")
                comp_drop = x["diff"]["comp"]
                fav = (d > 0) if np.isfinite(d) else False
                bad = bool((np.isfinite(hi) and hi < 0) or (comp_drop is not None and np.isfinite(comp_drop) and comp_drop < -0.05))
            rows.append(dict(setting=f"{fam}/{arm}", diff=d, ci=[lo, hi], favourable=bool(fav), unfavourable_significant=bad,
                             compliance_diff=comp_drop))
        n_fav = sum(r["favourable"] for r in rows)
        if missing:
            verdict = "incomplete"
        else:
            verdict = "ROBUST" if (n_fav >= len(rows) - 1 and not any(r["unfavourable_significant"] for r in rows)) else "NOT ROBUST"
        out[comp] = dict(verdict=verdict, n_favourable=n_fav, n_settings=len(settings), rows=rows, missing=missing)
    return out


# ============================================================================ session driver
def apply_overrides(ov):
    ov = dict(ov or {})
    bad = sorted(set(ov) - set(OVERRIDABLE))
    if bad:
        raise ValueError(f"not overridable: {bad}; allowed: {sorted(OVERRIDABLE)}")
    for k, v in ov.items():
        if OVERRIDABLE[k]:
            setattr(S7, OVERRIDABLE[k], v)
    return ov


class Session:
    def __init__(self, sid, subs_spec, out_dir, ev, cache_dir, smoke=False, overrides=None):
        assert sid in PARTS, sid
        self.sid, self.subs_spec, self.ev, self.cache_dir, self.smoke = sid, subs_spec, ev, cache_dir, smoke
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.overrides = apply_overrides(overrides)
        self.n_boot = int(self.overrides.get("n_boot", 200 if smoke else 2000))
        self.B = int(self.overrides.get("B_cal", 60 if smoke else 250))
        self.tag = "_smoke" if smoke else ""
        self.t0 = time.time()
        S7.OUTCOMES.clear()
        R1._FC.clear()
        self.R = dict(engine=ENGINE7S, engine_lib=S7.ENGINE7, session=sid, role=ROLES[sid], smoke=smoke,
                      overrides=self.overrides, modified_config=bool(self.overrides) and not smoke,
                      config=common_config(self.n_boot, self.B), rules={**S7.RULES7, **RULES7S},
                      env=C.env6(extra=("stage6_r1.py", "stage7_integ.py", "stage7_sessions.py")), results={}, errors={})

    def prepare(self):
        info, subs = E.integrity(E.patient_set(self.subs_spec))
        self.subs = C.guard(subs)
        self.fmap = C.fold_map(self.subs)
        self.R.update(integrity=info, n_patients=len(self.subs), subjects=list(self.subs),
                      fold_map_sha=hashlib.sha256(json.dumps(sorted(self.fmap.items())).encode()).hexdigest()[:16])
        with C.timer("sample_and_cache"):
            self.S, self.REC = S7.build_sample_idx(self.subs, self.ev, self.cache_dir)
        with C.timer("fit_base"):
            M = C.fit_fold_models(self.S, self.fmap, dets=BASE_DETS[self.sid])
        with C.timer("score_base"):
            C.score_patients(self.subs, self.REC, M, self.fmap, self.ev, self.cache_dir)
        del M
        P = S7.eval_scheme(self.REC, self.subs, self.fmap, "all", "b0", (24.0,), S7.U_V2)[0][24.0]
        self.R["baseline_check"] = dict(fingerprint_all=C.fingerprint(self.REC, self.subs, "all"),
                                        per_second_auc_all=S7.per_second_auc(self.REC, self.subs, ["all"])["all"],
                                        b0_k24_se_pooled_all=S7.metrics(P, self.subs, 24.0)["se_pooled"],
                                        n_training_rows=int(len(self.S["y"])), n_positive_rows=int(self.S["y"].sum()))
        C.log("baseline check:", self.R["baseline_check"])
        self.save()

    def run(self, part):
        assert part in PARTS[self.sid], f"{part} is not a part of {self.sid}: {PARTS[self.sid]}"
        fn = {"V": lambda: S7.part_v(self.REC, self.subs, self.fmap, self.n_boot, self.B),
              "M": lambda: part_m(self), "SENS": lambda: part_sens(self),
              "T1": lambda: S7.part_t1(self.REC, self.subs, self.fmap, self.n_boot),
              "T3": lambda: S7.part_t3(self.REC, self.subs, self.fmap, self.n_boot),
              "A": lambda: S7.part_a(self.S, self.REC, self.subs, self.fmap, self.ev, self.cache_dir, self.n_boot, self.B),
              }.get(part, lambda: run_family(self, part))
        t = time.time()
        try:
            with C.timer(f"part_{part}"):
                self.R["results"][part] = fn()
            self.R["errors"].pop(part, None)
            print(f"[{self.sid} {part}] done in {(time.time() - t) / 60:.1f} min:", self.R["results"][part].get("decision"))
        except Exception:  # noqa: BLE001
            self.R["errors"][part] = traceback.format_exc()
            print(f"[{self.sid} {part}] FAILED:", self.R["errors"][part].strip().splitlines()[-1])
        self.save()                                  # checkpoint after every part
        return self.R["results"].get(part)

    def finish(self):
        if self.sid == "S3":
            self.R["robustness"] = robustness(self.R["results"])
        self.R["decisions"] = {p: (r or {}).get("decision") for p, r in self.R["results"].items()}
        self.save()
        write_exports(self)
        write_session_report(self.R, self.out / f"s7_{self.sid}_decisions{self.tag}.md")
        return self.R

    def save(self):
        self.R["timing_min"] = {k: round(v / 60, 2) for k, v in C.TIMES.items()}
        self.R["runtime_min"] = (time.time() - self.t0) / 60
        self.R["peak_rss_gb"] = C.peak_rss_gb()
        C.jdump(self.R, self.out / f"s7_{self.sid}_results{self.tag}.json")


# ============================================================================ exports (CSV / JSON)
def flatten(obj, path=()):
    """Long-format rows from a results tree: metric dicts (have se_pooled and n_seizures) and comparison dicts (have
    diff and ci). The path names part / scheme / arm / budget in the order the result stores them."""
    mets, comps = [], []
    if isinstance(obj, dict):
        if isinstance(obj.get("diff"), dict) and "ci" in obj:
            for m, v in obj["diff"].items():
                ci = (obj.get("ci") or {}).get(m) or [float("nan"), float("nan")]
                comps.append(dict(path="/".join(path), measure=m, diff=v, ci_lo=ci[0], ci_hi=ci[1]))
            return mets, comps
        if "se_pooled" in obj and "n_seizures" in obj:
            for m, v in obj.items():
                mets.append(dict(path="/".join(path), metric=m, value=v))
            return mets, comps
        for k, v in obj.items():
            if k in ("rules",):
                continue
            a, b = flatten(v, path + (str(k),))
            mets += a
            comps += b
    return mets, comps


def write_exports(sess):
    import pandas as pd
    sid, out, tag = sess.sid, sess.out, sess.tag
    mets, comps = [], []
    for part, r in sess.R["results"].items():
        a, b = flatten(r, (part,))
        mets += a
        comps += b
    pd.DataFrame(mets, columns=["path", "metric", "value"]).assign(session=sid).to_csv(out / f"s7_{sid}_metrics{tag}.csv", index=False)
    pd.DataFrame(comps, columns=["path", "measure", "diff", "ci_lo", "ci_hi"]).assign(session=sid).to_csv(
        out / f"s7_{sid}_comparisons{tag}.csv", index=False)
    sz_rows, pt_rows = [], []
    for (key, scheme, rate, rule, T_c, delta, after_tc, grid, k), P in S7.OUTCOMES.items():
        base = dict(session=sid, score=key, scheme=scheme, base_rate=rate, rule=f"{rule[0]}/{rule[1]}", T_c=T_c, delta=delta,
                    after_tc=after_tc, xi_grid=grid, k=k)
        for s, r in P.items():
            pt_rows.append(dict(base, patient=s, n_false=r["n_false"], days=r["days"], n_seizures=len(r["det"])))
            for j, dt, la in zip(r["sz"], r["det"], r["lat"]):
                sz_rows.append(dict(base, patient=s, seizure=int(j), detected=bool(dt), tta_s=float(la)))
    pd.DataFrame(pt_rows).to_csv(out / f"s7_{sid}_patient_outcomes{tag}.csv.gz", index=False, compression="gzip")
    pd.DataFrame(sz_rows).to_csv(out / f"s7_{sid}_seizure_outcomes{tag}.csv.gz", index=False, compression="gzip")
    C.jdump(dict(session=sid, config=sess.R["config"], overrides=sess.overrides, rules=sess.R["rules"]),
            out / f"s7_{sid}_config{tag}.json")


# ============================================================================ report
def _f(x, f="{:.3f}"):
    return S7._m(x, f)


def write_session_report(R, path):
    tag = " (SMOKE RUN, not a result)" if R["smoke"] else ""
    mod = " **Modified configuration: not the pre-registered run.**" if R.get("modified_config") else ""
    L = [f"# Stage 7 · session {R['session']}{tag}", "", f"Role: {R['role']}.", "",
         f"{R.get('n_patients')} training patients, {ENGINE7S}, runtime {R['runtime_min']:.0f} min, peak RAM "
         f"{R['peak_rss_gb']:.1f} GB, GPUs found: {R['env'].get('n_gpu', 0)} (none used: gradient boosting on CPU).{mod}", "",
         f"Baseline check (compared across sessions by the consolidator): {R.get('baseline_check')}", ""]
    if R["errors"]:
        L += ["**Errors:** " + "; ".join(f"{p}: {e.strip().splitlines()[-1]}" for p, e in R["errors"].items()), ""]
    res = R["results"]
    base = {k: res[k] for k in ("V", "T1", "T3", "A") if k in res}
    if base:
        tmp = Path(str(path) + ".lib.md")
        S7.write_report(dict(R, results=base, recommendation={"time_to_alarm": "-", "top_push": "-"}), tmp)
        text = tmp.read_text(encoding="utf-8")
        tmp.unlink()
        cut = min(i for i in (text.find("\n## " + h) for h in ("V.", "T1.", "T3.", "A.")) if i >= 0)
        L += [text[cut + 1:]]
    if "M" in res:
        m = res["M"]
        L += ["## M. Idea 1 v2 against the baselines", "", f"Decision: **{m['decision']['decision']}**", "",
              "Nominal budgets (all on the Idea-1-evaluable patients, after T_c):", "",
              C.md_table(["Method", *[f"k={k}: comp / Se_pw / med TTA" for k in KS_V]],
                         [[n, *[f"{_f(v[str(k)]['comp'], '{:.2f}')} / {_f(v[str(k)]['se_pw'], '{:.2f}')} / {_f(v[str(k)]['tta_median'], '{:.0f}')}"
                                for k in KS_V]] for n, v in m["nominal"].items()]), "",
              "Matched pooled false-alarm rate:", "",
              C.md_table(["k", "v2 rate", "B0 budget / rate", "v2 - B0 comp", "v2 - B0 Se_pw", "B2 rank j / rate", "v2 - B2 comp", "v2 - B2 Se_pw"],
                         [[k, _f(r["v2_pooled_rate"], "{:.2f}"),
                           f"{_f(r['B0']['level'], '{:.2f}')} / {_f(r['B0']['pooled_rate'], '{:.2f}')}"
                           + ("" if r["B0"].get("matched", True) else " (not matched)"),
                           S7._d(r["B0"]["v2_minus"], "comp", "{:+.2f}"), S7._d(r["B0"]["v2_minus"], "se_pw"),
                           f"{r['B2']['level']} / {_f(r['B2']['pooled_rate'], '{:.2f}')}"
                           + ("" if r["B2"].get("matched", True) else " (not matched)"),
                           S7._d(r["B2"]["v2_minus"], "comp", "{:+.2f}"), S7._d(r["B2"]["v2_minus"], "se_pw")]
                          for k, r in m["matched"].items()]), "",
              "'not matched': even the baseline's strictest setting alarms more than v2; that k is excluded from the rule.", ""]
    if "SENS" in res:
        s = res["SENS"]
        L += ["## SENS. Idea 1 v2 settings sensitivity (descriptive)", "",
              C.md_table(["Variant", *[f"k={k}: comp / Se_pw / med TTA" for k in KS_V]],
                         [[n, *[f"{_f(v[str(k)]['comp'], '{:.2f}')} / {_f(v[str(k)]['se_pw'], '{:.2f}')} / {_f(v[str(k)]['tta_median'], '{:.0f}')}"
                                for k in KS_V]] for n, v in s["by_variant"].items()]), ""]
    fams = [f for f in ("VAR", "SEED", "SPLIT", "EEG") if f in res]
    for f in fams:
        r = res[f]
        arms = list(r["b0"])
        L += [f"## {f}. Components vs the family baseline ({r['baseline']})", "",
              C.md_table(["Arm", "AUROC", *[f"B0 k={k}: Se / med TTA" for k in S7.KS_B0], *[f"v2 k={k}: comp / Se_pw" for k in S7.KS_EVT]],
                         [[a, _f(r["per_second_auc"].get(a)), *[f"{_f(r['b0'][a][str(k)]['se_pooled'])} / {_f(r['b0'][a][str(k)]['tta_median'], '{:.0f}')}" for k in S7.KS_B0],
                           *[f"{_f(r['evt'][a][str(k)]['comp'], '{:.2f}')} / {_f(r['evt'][a][str(k)]['se_pw'])}" for k in S7.KS_EVT]] for a in arms]), "",
              C.md_table(["Arm - base", "TTA diff B0 k=6 (s)", "Se pooled diff B0 k=2", "Se_pw diff v2 k=2", "comp diff v2 k=2"],
                         [[a, S7._d(r["b0_vs_base"][a]["6.0"], "tta_paired_median", "{:+.1f}"), S7._d(r["b0_vs_base"][a]["2.0"], "se_pooled"),
                           S7._d(r["evt_vs_base"][a]["2.0"], "se_pw"), S7._d(r["evt_vs_base"][a]["2.0"], "comp", "{:+.2f}")]
                          for a in r["b0_vs_base"]]), ""]
    if "robustness" in R:
        L += ["## R. Robustness (rule R)", ""]
        for comp, v in R["robustness"].items():
            L += [f"- **{comp}: {v['verdict']}** ({v['n_favourable']} of {len(v['rows'])} settings favourable"
                  + (f"; missing {v['missing']}" if v["missing"] else "") + ")"]
            L += [f"  - {r['setting']}: {r['diff']:+.3f} ({r['ci'][0]:+.3f} to {r['ci'][1]:+.3f})"
                  + (" favourable" if r["favourable"] else "") + (" UNFAVOURABLE (significant)" if r["unfavourable_significant"] else "")
                  for r in v["rows"] if np.isfinite(r["diff"])]
        L += [""]
    L += ["## Decisions of this session (final recommendations come from the consolidator)", "",
          *[f"- {p}: {d}" for p, d in (R.get("decisions") or {}).items()], ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")



# ============================================================================ figures
def make_figures(R, out_dir):
    """Session figures as PNG files (returns their paths). Each figure is skipped, with a message, if its part is
    missing or failed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    res, out, tag, paths = R["results"], Path(out_dir), ("_smoke" if R["smoke"] else ""), []

    def save(fig, name):
        p = out / f"s7_{R['session']}_fig_{name}{tag}.png"
        fig.tight_layout()
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(str(p))

    def guard(name, fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print(f"figure {name} skipped: {e!r}")

    def fig_methods():
        m = res["M"]
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
        for n, v in m["nominal"].items():
            ax[0].plot(KS_V, [v[str(k)]["comp"] for k in KS_V], marker="o", label=n)
            ax[1].plot(KS_V, [v[str(k)]["se_pw"] for k in KS_V], marker="o", label=n)
        for a, t in zip(ax[:2], ("share of patients within budget", "patient-weighted sensitivity")):
            a.set_xscale("log"); a.set_xlabel("budget k (false alarms / 24 h)"); a.set_title(t); a.legend(fontsize=8)
        for j, n in enumerate(("B0", "B2")):
            d = [m["matched"][str(k)][n]["v2_minus"] for k in KS_V]
            y = [x["diff"]["comp"] for x in d]
            lo = [y[i] - (S7.lb(x, "comp") if np.isfinite(S7.lb(x, "comp")) else y[i]) for i, x in enumerate(d)]
            hi = [(S7.ub(x, "comp") if np.isfinite(S7.ub(x, "comp")) else y[i]) - y[i] for i, x in enumerate(d)]
            ax[2].errorbar(np.array(KS_V) * (1 + 0.08 * j), y, yerr=[lo, hi], marker="o", capsize=3, label=f"v2 - {n} (matched rate)")
        ax[2].axhline(0, color="grey", lw=0.8); ax[2].set_xscale("log"); ax[2].set_xlabel("budget k")
        ax[2].set_title("compliance gain at a matched pooled alarm rate"); ax[2].legend(fontsize=8)
        save(fig, "baselines")

    def fig_t1():
        t = res["T1"]["by_detector"]
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for a, k in zip(ax, ("6.0", "24.0")):
            ds = list(t)
            a.bar(ds, [t[d][k]["tta_median"] for d in ds], color="#4C78A8")
            a.errorbar(ds, [t[d][k]["tta_median"] for d in ds],
                       yerr=[[0] * len(ds), [t[d][k]["tta_q75"] - t[d][k]["tta_median"] for d in ds]], fmt="none", ecolor="k", capsize=4)
            a.set_title(f"time-to-alarm, B0 k = {k} (bar median, whisker q75)"); a.set_ylabel("seconds after onset")
        save(fig, "t1_tta")

    def fig_t3():
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for a, k in zip(ax, ("6.0", "24.0")):
            for n, v in res["T3"]["by_pp"].items():
                a.scatter(v[k]["tta_median"], v[k]["se_pooled"], s=60)
                a.annotate(n, (v[k]["tta_median"], v[k]["se_pooled"]), fontsize=8)
            a.set_xlabel("median time-to-alarm (s)"); a.set_ylabel("sensitivity"); a.set_title(f"post-processors at matched k = {k}")
        save(fig, "t3_tradeoff")

    def fig_sens():
        s = res["SENS"]["by_variant"]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
        for n, v in s.items():
            ax[0].plot(KS_V, [v[str(k)]["comp"] for k in KS_V], marker="o", label=n)
            ax[1].plot(KS_V, [v[str(k)]["se_pw"] for k in KS_V], marker="o", label=n)
        for a, t in zip(ax, ("within budget", "patient-weighted sensitivity")):
            a.set_xscale("log"); a.set_xlabel("budget k"); a.set_title(f"Idea 1 v2 settings: {t}"); a.legend(fontsize=7)
        save(fig, "sens")

    def fig_components(r, name, ref):
        arms = list(r["b0"])
        x = np.arange(len(arms))
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
        for j, k in enumerate(S7.KS_B0):
            ax[0].bar(x + (j - 1) * 0.27, [r["b0"][a][str(k)]["se_pooled"] for a in arms], 0.27, label=f"B0 k={k}")
        for j, k in enumerate(S7.KS_EVT):
            ax[1].bar(x + (j - 1) * 0.27, [r["evt"][a][str(k)]["se_pw"] for a in arms], 0.27, label=f"Idea 1 v2 k={k}")
        ax[2].bar(x, [r["b0"][a]["6.0"]["tta_median"] for a in arms])
        for a_, t in zip(ax, ("pooled sensitivity", "patient-weighted sensitivity", "median time-to-alarm (s), B0 k = 6")):
            a_.set_xticks(x); a_.set_xticklabels(arms, rotation=30, ha="right", fontsize=8); a_.set_ylabel(t)
        ax[0].legend(fontsize=7); ax[1].legend(fontsize=7)
        fig.suptitle(f"{name}: arms vs baseline {ref}")
        save(fig, f"components_{name.lower()}")

    def fig_forest():
        rb = R["robustness"]
        fig, ax = plt.subplots(1, len(rb), figsize=(6 * len(rb), 4.3))
        for a, (comp, v) in zip(np.atleast_1d(ax), rb.items()):
            rows = [r for r in v["rows"] if np.isfinite(r["diff"])]
            y = np.arange(len(rows))
            a.errorbar([r["diff"] for r in rows], y,
                       xerr=[[r["diff"] - (r["ci"][0] if np.isfinite(r["ci"][0]) else r["diff"]) for r in rows],
                             [(r["ci"][1] if np.isfinite(r["ci"][1]) else r["diff"]) - r["diff"] for r in rows]],
                       fmt="o", capsize=3)
            a.axvline(0, color="grey", lw=0.8); a.set_yticks(y); a.set_yticklabels([r["setting"] for r in rows], fontsize=8)
            a.set_xlabel("TTA diff (s), B0 k = 6" if comp == "onset" else "Se_pw diff, Idea 1 v2 k = 2")
            a.set_title(f"{comp}: {v['verdict']}")
        save(fig, "robustness")

    if "M" in res:
        guard("baselines", fig_methods)
    if "T1" in res:
        guard("t1", fig_t1)
    if "T3" in res:
        guard("t3", fig_t3)
    if "SENS" in res:
        guard("sens", fig_sens)
    if "A" in res:
        guard("components", lambda: fig_components(res["A"], "A", "all"))
    for f in ("VAR", "SEED", "SPLIT", "EEG"):
        if f in res:
            guard(f, lambda f=f: fig_components(res[f], f, res[f]["baseline"]))
    if "robustness" in R:
        guard("robustness", fig_forest)
    return paths
