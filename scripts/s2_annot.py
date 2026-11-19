"""Stage 2, annotation-only checks (STAGE2_SPEC.md: T5 power, event budget on the training split).

Reads data/index/events_all.csv and data/index/runs.csv for the 96 training patients only.
Writes results/s2_annot.json and results/s2_annot.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from folds import TRAIN_SUBS  # noqa: E402

PILOT = ("sub-087,sub-035,sub-047,sub-060,sub-039,sub-056,sub-055,sub-059,sub-042,sub-077,sub-002,sub-079,"
         "sub-051,sub-004,sub-067,sub-064,sub-036,sub-090,sub-091,sub-013,sub-037,sub-041,sub-053,sub-014,sub-016").split(",")


def timeline(runs, ev):
    """Seizure onsets on each patient's zero-gap clock (runs back to back in run-number order), in minutes,
    with the run they belong to and the minutes of recording before the onset inside that run."""
    out = []
    for sub, rr in runs.groupby("sub"):
        rr = rr.sort_values("run")
        start = dict(zip(rr["run"], np.concatenate([[0.0], np.cumsum(rr["rec_dur"].to_numpy())[:-1]]) / 60))
        z = ev[(ev["sub"] == sub)].sort_values(["run", "onset"])
        for r in z.itertuples():
            out.append((sub, r.run, start[r.run] + r.onset / 60, r.onset / 60, (r.onset + r.duration) / 60))
    t = pd.DataFrame(out, columns=["sub", "run", "clock", "in_run", "off_in_run"]).sort_values(["sub", "clock"])
    t["prev_gap"] = t.groupby("sub")["clock"].diff()           # minutes since the previous onset (zero-gap)
    return t


def budget(t, subs):
    t = t[t["sub"].isin(subs)]
    rows = {}
    for name, gap, need in (("lead >= 4 h", 240, 0), ("lead >= 4 h, 35 min before onset in the same run", 240, 35),
                            ("lead >= 4 h, 65 min before onset in the same run", 240, 65), ("lead >= 1 h", 60, 0),
                            ("lead >= 30 min", 30, 0)):
        m = (t["prev_gap"].isna() | (t["prev_gap"] >= gap)) & (t["in_run"] >= need)
        per = m.groupby(t["sub"]).sum()
        rows[name] = dict(lead_seizures=int(m.sum()), patients_ge3=int((per >= 3).sum()), patients_ge5=int((per >= 5).sum()),
                          patients_ge1=int((per >= 1).sum()))
    return dict(patients=len(subs), seizures=int(len(t)), rules=rows)


def main():
    ev = pd.read_csv("data/index/events_all.csv")
    runs = pd.read_csv("data/index/runs.csv")
    ev = ev[ev["sub"].isin(TRAIN_SUBS) & ev["eventType"].str.startswith("sz")]
    runs = runs[runs["sub"].isin(TRAIN_SUBS)]
    t = timeline(runs, ev)
    res = dict(training=budget(t, TRAIN_SUBS), pilot=budget(t, PILOT))

    # T5: power of a full-data P2 run, from the spread of the pilot's 20 circular-shift gains
    p = json.load(open("results/p2phys.json"))
    n_pilot = p["lead_bins"]["n_seizures"]                       # lead seizure minutes the pilot scored
    n_full = res["training"]["rules"]["lead >= 4 h"]["lead_seizures"]
    e20 = 3.735                                                  # expected range of 20 normal draws, in SDs
    power = {}
    for c in ("lin", "gbm"):
        s = p["shift_null"][c]
        sd = (s["shifted_max"] - s["shifted_min"]) / e20
        sd_full = sd * np.sqrt(n_pilot / n_full)
        power[c] = dict(pilot_shift_sd_bits=round(sd, 3), projected_full_sd_bits=round(sd_full, 3),
                        min_detectable_timing_gain_bits=round(2 * sd_full, 3))
    res["t5_power"] = dict(pilot_lead_seizures=n_pilot, full_lead_seizures=n_full, by_model=power,
                           note="SD estimated from the range of 20 shifts; scaling by sqrt(lead seizures) is a rough guide")

    # P1: how many clean true candidates a full run could give, and the AUROC interval that buys
    clean_true_pilot, sz_pilot, false_pilot = 111, 380, 2325
    n1 = round(clean_true_pilot * len(ev) / sz_pilot)
    def hm_se(a, n1, n2):
        q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
        return float(np.sqrt((a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n2 - 1) * (q2 - a * a)) / (n1 * n2)))
    res["p1_power"] = dict(pilot_clean_true=clean_true_pilot, projected_full_clean_true=n1,
                           auroc_halfwidth_pilot_at_0p70=round(1.96 * hm_se(0.70, clean_true_pilot, false_pilot), 3),
                           auroc_halfwidth_full_at_0p70=round(1.96 * hm_se(0.70, n1, round(false_pilot * len(ev) / sz_pilot)), 3),
                           note="Hanley-McNeil, independent candidates assumed; patient clustering widens both")
    Path("results/s2_annot.json").write_text(json.dumps(res, indent=1))

    md = ["# Stage 2: annotation-only checks", "",
          "Training split only (sub-001..096); onsets on each patient's zero-gap clock. Script: `scripts/s2_annot.py`.", "",
          "## Usable prediction events", "", "| Rule | Pilot (25) lead seizures | Pilot patients with >= 3 | Training (96) lead seizures | Training patients with >= 3 | Training patients with >= 5 |",
          "| --- | --- | --- | --- | --- | --- |"]
    for k in res["training"]["rules"]:
        a, b = res["pilot"]["rules"][k], res["training"]["rules"][k]
        md.append(f"| {k} | {a['lead_seizures']} | {a['patients_ge3']} | {b['lead_seizures']} | {b['patients_ge3']} | {b['patients_ge5']} |")
    md += ["", f"Seizures: pilot {res['pilot']['seizures']}, training {res['training']['seizures']}.", "",
           "## T5: what a full P2 run could detect", "",
           f"Lead seizures scored: pilot {n_pilot}, full training split {n_full}.", "",
           "| Model | Spread of pilot shift null (SD, bits) | Projected SD on full data | Smallest detectable timing gain (2 SD) |",
           "| --- | --- | --- | --- |"]
    for c, v in power.items():
        md.append(f"| {c} | {v['pilot_shift_sd_bits']} | {v['projected_full_sd_bits']} | {v['min_detectable_timing_gain_bits']} |")
    pp = res["p1_power"]
    md += ["", "## P1: what a full run would add", "",
           f"Clean true candidates: pilot {pp['pilot_clean_true']}, projected for all 96 patients about {pp['projected_full_clean_true']}. "
           f"At AUROC 0.70 the 95% half-width is about {pp['auroc_halfwidth_pilot_at_0p70']} on the pilot and {pp['auroc_halfwidth_full_at_0p70']} on full data "
           "(Hanley-McNeil, candidates treated as independent; patient clustering widens both)."]
    Path("results/s2_annot.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
