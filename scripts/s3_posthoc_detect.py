"""POST HOC (written after seeing results/s3_detect.json): is the heart-rate-only detector really
ahead of the EEG-only and all-signal detectors at low false-alarm rates, or is that a few patients?

Refits the `eeg`, `ecg` and `all` detectors exactly as scripts/s3_detect.py does (same sample, same
settings, same folds). Then:
- bootstraps ecg - eeg and ecg - all at 6 / 12 / 24 / 50 false alarms per 24 h, overall and by group;
- reports the result with the top-5 seizure patients removed and leave-one-patient-out;
- counts the seizures each detector reaches that the other misses, at 6 and 24 per 24 h.

Writes results/s3_posthoc_detect.json.
usage: python scripts/s3_posthoc_detect.py
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from folds import FOLD, SEED  # noqa: E402
import s3lib as L  # noqa: E402

_spec = importlib.util.spec_from_file_location("s3_detect", ROOT / "scripts" / "s3_detect.py")
sd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sd)
rp1 = L.rp1
USE = ("eeg", "ecg", "all")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    rng = np.random.default_rng(SEED)
    ev = pd.read_csv(ROOT / "data" / "index" / "events_all.csv")
    rp1.FEAT = ROOT / "data" / "feat"
    subs = [s for s in sorted(p.name[2:-8] for p in rp1.FEAT.glob("A_sub-*.parquet")) if s in FOLD]
    P, Xtr, ytr, wtr, ftr = {}, [], [], [], []
    for s in subs:
        df = rp1.load(s)
        X = rp1.context(df)
        sz = L.seizures(ev, s)
        runs = L.run_bounds(df["run"].to_numpy())
        szm = df["sz"].to_numpy().astype(bool)
        impd = df["impd"].to_numpy().astype(bool)
        near = np.zeros(len(df), bool)
        w = np.ones(len(df), np.float32)
        for r, lo, hi in runs:
            for _, z in sz[sz["run"] == r].iterrows():
                near[lo + max(int(z["onset"]) - rp1.TOL_PRE, 0):min(lo + int(np.ceil(z["offset"])) + rp1.TOL_POST, hi)] = True
                w[lo + int(z["onset"]):min(lo + int(np.ceil(z["offset"])), hi)] = min(1.0, 60.0 / max(z["duration"], 1.0))
        pos = szm & ~impd
        neg = ~near & ~impd & (rng.random(len(df)) < 0.04)
        take = pos | neg
        Xtr.append(X[take]); ytr.append(pos[take]); wtr.append(w[take]); ftr.append(np.full(take.sum(), FOLD[s]))
        P[s] = dict(X=X, runs=runs, szm=szm, impd=impd, sz=sz, hours=len(df) / 3600.0)
        del df
    Xtr = np.vstack(Xtr); ytr = np.concatenate(ytr).astype(int); wtr = np.concatenate(wtr); ftr = np.concatenate(ftr)
    hours = sum(P[s]["hours"] for s in subs)
    hours_of = {s: P[s]["hours"] for s in subs}
    for d in USE:
        cols = sd.DETS[d]
        for k in sorted(set(FOLD[s] for s in subs)):
            m = sd.det_model().fit(Xtr[ftr != k][:, cols], ytr[ftr != k], sample_weight=wtr[ftr != k])
            for s in subs:
                if FOLD[s] == k:
                    p = m.predict_proba(P[s]["X"][:, cols])[:, 1].astype(np.float32)
                    p[P[s]["impd"]] = 0.0
                    P[s][d] = p
        log("detector", d)
    for s in subs:
        del P[s]["X"]
    tabs = {d: L.event_tables(P, d, subs, L.thr_rp1(P, d, subs, hours, L.FP_PERM)) for d in USE}
    masks = L.group_masks(P, subs)
    res = {"sensitivity": {}, "diff_ci": {}, "top5_removed": {}, "leave_one_patient_out": {}, "exclusive": {}}
    nsz = {s: len(P[s]["sz"]) for s in subs}
    top5 = sorted(subs, key=lambda s: -nsz[s])[:5]
    for fa in L.FA_LEVELS:
        key = str(int(fa))
        res["sensitivity"][key] = {d: L.sens(tabs[d], subs, hours_of, fa, masks) for d in USE}
        _, res["diff_ci"][key] = L.boot_sens(tabs, subs, hours_of, fa, masks, 2000, np.random.default_rng(SEED + 100 + int(fa)),
                                             [("ecg", "eeg"), ("ecg", "all"), ("all", "eeg")])
        rest = [s for s in subs if s not in top5]
        res["top5_removed"][key] = {d: L.sens(tabs[d], rest, hours_of, fa)["all"] for d in USE}
        res["leave_one_patient_out"][key] = {s: {d: L.sens(tabs[d], [q for q in subs if q != s], hours_of, fa)["all"] for d in ("eeg", "ecg")} for s in subs}
        taus = {d: L.cutoff(np.concatenate([tabs[d][s]["false"] for s in subs]), hours, fa) for d in USE}
        det = {d: np.concatenate([tabs[d][s]["best"] > taus[d] for s in subs]) for d in USE}
        grp = pd.concat([P[s]["sz"] for s in subs])
        res["exclusive"][key] = dict(ecg_not_eeg=int((det["ecg"] & ~det["eeg"]).sum()), eeg_not_ecg=int((det["eeg"] & ~det["ecg"]).sum()),
                                     both=int((det["ecg"] & det["eeg"]).sum()),
                                     ecg_not_eeg_by_lobe=grp.loc[det["ecg"] & ~det["eeg"], "lobe"].value_counts().to_dict(),
                                     ecg_not_eeg_patients=int(grp.loc[det["ecg"] & ~det["eeg"], "sub"].nunique()))
        log("FA", key, {d: round(res["sensitivity"][key][d]["all"], 3) for d in USE}, res["diff_ci"][key]["ecg-eeg"]["all"])
    lo = {k: (min(v[s]["ecg"] - v[s]["eeg"] for s in v), max(v[s]["ecg"] - v[s]["eeg"] for s in v)) for k, v in res["leave_one_patient_out"].items()}
    res["leave_one_patient_out_ecg_minus_eeg_range"] = lo
    res["top5"] = top5
    (ROOT / "results" / "s3_posthoc_detect.json").write_text(json.dumps(res, indent=1, default=float))
    log("done")


if __name__ == "__main__":
    main()
