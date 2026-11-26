"""POST HOC (written after seeing results/s3_types.json): why did the pre-registered seizure-type test
fail, and is there type information that a model failed to use?

1. Patient-level label control: labels made constant within each patient and randomly reassigned to
   patients (patient-block permutation, 50 draws), same features, same leave-one-patient-out
   logistic model. If held-out AUROC sits far below 0.5 here too, the observed inversion is what
   leave-one-patient-out does when labels follow patients, not evidence of a reversed signal.
2. Single signals with a direction fixed by physiology, no fitting:
   - motor: ictal accelerometer increase, higher = motor;
   - sleep: pre-ictal heart rate, lower = asleep;
   - awareness: ictal accelerometer increase and post-ictal delta change.
   Pooled, patient-weighted, and patient-bootstrap intervals.
3. Within-patient comparison for awareness: patients with both FA and FIA seizures.

Reads results/s3_types_seizures.csv. Writes results/s3_posthoc_types.json.
usage: python scripts/s3_posthoc_types.py
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from folds import SEED  # noqa: E402

_spec = importlib.util.spec_from_file_location("s3_types", ROOT / "scripts" / "s3_types.py")
st = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(st)


def boot(y, s, sub, rng, n=2000, w=False):
    ids = np.unique(sub)
    idx = {p: np.flatnonzero(sub == p) for p in ids}
    out = []
    for _ in range(n):
        pk = np.concatenate([idx[p] for p in rng.choice(ids, len(ids))])
        if 0 < y[pk].sum() < len(pk):
            ww = 1.0 / pd.Series(sub[pk]).map(pd.Series(sub[pk]).value_counts()).to_numpy() if w else None
            out.append(roc_auc_score(y[pk], s[pk], sample_weight=ww))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def main():
    T = pd.read_csv(ROOT / "results" / "s3_types_seizures.csv")
    rng = np.random.default_rng(SEED + 50)
    res = {}

    # 1. patient-block permutation control for each task
    for task in ("aware", "motor", "sleep"):
        D = T[T[task] >= 0].reset_index(drop=True)
        sub = D["sub"].to_numpy()
        X = D[st.FEATS].to_numpy(np.float64)
        maj = D.groupby("sub")[task].mean().round().astype(int)
        null = []
        for _ in range(50):
            lab = dict(zip(maj.index, rng.permutation(maj.to_numpy())))
            yp = np.array([lab[p] for p in sub])
            if 0 < yp.sum() < len(yp):
                null.append(st.auc(yp, st.lopo(X, yp, sub)))
        null = np.array([v for v in null if v == v])
        res[f"{task}_patient_block_null"] = dict(n=len(null), mean=float(null.mean()), p05=float(np.percentile(null, 5)),
                                                 p95=float(np.percentile(null, 95)), min=float(null.min()), max=float(null.max()))

    # 2. single signals, direction fixed by physiology (no fitting)
    rules = {"motor": [("ictal_acc", +1), ("ictal_gyr", +1), ("ictal_emg", +1)],
             "sleep": [("base_hr", -1), ("base_acc", -1)],
             "aware": [("ictal_acc", +1), ("post_delta", +1), ("ictal_hr", +1)]}
    res["single_signal_rules"] = {}
    for task, rr in rules.items():
        D = T[T[task] >= 0]
        for f, sgn in rr:
            d = D[np.isfinite(D[f])]
            y, s, sub = d[task].to_numpy(), sgn * d[f].to_numpy(), d["sub"].to_numpy()
            w = 1.0 / pd.Series(sub).map(pd.Series(sub).value_counts()).to_numpy()
            res["single_signal_rules"][f"{task}:{'+' if sgn > 0 else '-'}{f}"] = dict(
                n=int(len(y)), auroc=float(roc_auc_score(y, s)), ci95=boot(y, s, sub, rng),
                patient_weighted=float(roc_auc_score(y, s, sample_weight=w)), patient_weighted_ci95=boot(y, s, sub, rng, w=True))

    # 3. within-patient awareness: patients with both FA and FIA
    D = T[T["aware"] >= 0]
    both = [p for p, g in D.groupby("sub") if 0 < g["aware"].sum() < len(g)]
    wp = {}
    for p in both:
        g = D[D["sub"] == p]
        wp[p] = dict(n_FA=int((g["aware"] == 0).sum()), n_FIA=int((g["aware"] == 1).sum()),
                     **{f: (float(g.loc[g["aware"] == 1, f].median() - g.loc[g["aware"] == 0, f].median())
                            if g[f].notna().sum() > 2 else None) for f in ("ictal_acc", "ictal_hr", "post_delta", "post_acc", "logdur")})
    res["aware_within_patient_median_FIA_minus_FA"] = wp
    (ROOT / "results" / "s3_posthoc_types.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
