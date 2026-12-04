"""Stage 4, notebook 1: analyses added after seeing the results (post hoc; no verdict changes).

Reads the Kaggle run's outputs (results/s4_hybrid.json, results/s4_hybrid_seizures.csv) and, for comparison, the
pilot's per-seizure table (results/s3_detect_seizures.csv). Writes results/s4_posthoc_hybrid.json and prints a summary.

Detection of each seizure at an operating point is recovered from the per-seizure best candidate score: at a given
level a detector catches the n seizures with the highest best score, n = sensitivity x seizures (checked for ties).

usage: python scripts/s4_posthoc_hybrid.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def detected(sz, res, level, det):
    n = len(sz)
    m = int(round(res["event"]["sensitivity"][level][det]["all"] * n))
    sc = sz[f"best_{det}"].fillna(-np.inf).to_numpy()
    if m == 0:
        return np.zeros(n, bool)
    cut = np.sort(sc)[::-1][m - 1]
    hit = sc >= cut
    assert hit.sum() == m, (level, det, hit.sum(), m)
    return hit


def makeup(sz, hours):
    per = sz.groupby("sub").size()
    return {"patients": int(per.size), "hours": round(hours, 1), "seizures": int(len(sz)),
            "seizures_per_day": round(len(sz) / hours * 24, 2),
            "median_duration_s": float(sz.duration.median()),
            "share_shorter_than_20s": round(float(np.mean(sz.duration < 20)), 3),
            "top_patient_share": round(per.max() / len(sz), 3),
            "top5_share": round(per.sort_values().tail(5).sum() / len(sz), 3),
            **{f"share_{c}": sz[c].value_counts(normalize=True).round(3).to_dict() for c in ("lobe", "motor", "vig")}}


def main():
    res = json.loads((RES / "s4_hybrid.json").read_text(encoding="utf-8"))
    assert res["n_patients"] == 71 and not res["smoke"]
    sz = pd.read_csv(RES / "s4_hybrid_seizures.csv")
    for lv, det in (("6", "eeg"), ("6", "ecg"), ("6", "all"), ("6", "hybrid2"), ("24", "all"), ("24", "hybrid2")):
        sz[f"{det}{lv}"] = detected(sz, res, lv, det)
    out = {"note": "post hoc; no verdict in STAGE4_SPEC.md changes"}

    # H1: who drives ecg - eeg at 6 / 24 h
    g = sz.groupby("sub").agg(n=("sz_id", "size"), eeg6=("eeg6", "sum"), ecg6=("ecg6", "sum"),
                              all24=("all24", "sum"), hybrid2_24=("hybrid224", "sum"))
    g["h1"] = g.ecg6 - g.eeg6
    g["h2"] = g.hybrid2_24 - g.all24
    out["H1_by_patient"] = {"ecg_better": int((g.h1 > 0).sum()), "eeg_better": int((g.h1 < 0).sum()),
                            "tie": int((g.h1 == 0).sum()),
                            "largest_for_eeg": g.sort_values("h1").head(4)[["n", "eeg6", "ecg6"]].T.to_dict(),
                            "largest_for_ecg": g.sort_values("h1").tail(4)[["n", "eeg6", "ecg6"]].T.to_dict()}
    out["H1_by_seizure"] = {"eeg_only": int((sz.eeg6 & ~sz.ecg6).sum()), "ecg_only": int((sz.ecg6 & ~sz.eeg6).sum()),
                            "both": int((sz.eeg6 & sz.ecg6).sum()), "neither": int((~sz.eeg6 & ~sz.ecg6).sum())}
    pw = sz.groupby("sub")[["eeg6", "ecg6", "all24", "hybrid224", "all6", "hybrid26"]].mean().mean()
    out["patient_weighted"] = {k: round(float(v), 3) for k, v in pw.items()}

    # H2: which seizures hybrid2 gains and loses at 24 / 24 h
    gain = sz[sz.hybrid224 & ~sz.all24]
    loss = sz[~sz.hybrid224 & sz.all24]
    cols = ["sub", "lobe", "motor", "vig", "duration"]
    out["H2_by_seizure"] = {"gained": len(gain), "lost": len(loss),
                            "gained_list": gain[cols].to_dict("records"), "lost_list": loss[cols].to_dict("records")}
    out["H2_by_patient"] = {"hybrid2_better": int((g.h2 > 0).sum()), "all_better": int((g.h2 < 0).sum()),
                            "tie": int((g.h2 == 0).sum())}
    s34 = sz[sz["sub"] != "sub-034"]
    out["H2_without_sub034"] = round(float(s34.hybrid224.mean() - s34.all24.mean()), 3)
    out["hybrid2_minus_all_at_6"] = {"gain": round(float(sz.hybrid26.mean() - sz.all6.mean()), 3),
                                     "ci95": res["event"]["diff_ci"]["6"]["hybrid2-all"]["all"]}

    # by seizure duration
    sz["dur"] = pd.cut(sz.duration, [0, 30, 60, 120, 1e9], labels=["<30 s", "30-60 s", "60-120 s", ">120 s"])
    t = sz.groupby("dur", observed=True).agg(n=("sz_id", "size"), eeg6=("eeg6", "mean"), ecg6=("ecg6", "mean"),
                                             all24=("all24", "mean"), hybrid2_24=("hybrid224", "mean")).round(3)
    out["by_duration"] = t.T.to_dict()

    # why the pilot looked different: who the patients are
    pilot = pd.read_csv(RES / "s3_detect_seizures.csv")
    out["makeup"] = {"unseen71": makeup(sz, res["hours"]), "pilot25": makeup(pilot, 1116.9)}

    (RES / "s4_posthoc_hybrid.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("H2_by_seizure",)}, indent=1, default=str))
    print("H2 gained:", len(gain), gain.groupby(["lobe", "motor"]).size().to_dict(), "| lost:", len(loss),
          loss.groupby(["lobe", "motor"]).size().to_dict())


if __name__ == "__main__":
    main()
