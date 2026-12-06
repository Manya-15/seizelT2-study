"""Merge the stage-6 result zips of both researchers into STAGE6_PRELIM_REPORT.md (run locally after the Kaggle runs).

usage: python kaggle/s6_consolidate.py <s6_R1_results.zip> [<s6_R2_results.zip>] [<s6_R2b_results.zip>]
Missing zips are reported as "pending"; smoke files (*_smoke.json) are ignored unless --smoke is given.
"""
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

IDEAS = {  # idea -> (owner, hypothesis, what a positive answer would be worth)
    "Idea 1": ("R1", "A label-free, per-patient threshold from the first day of wear (EVT return level of unlabelled "
               "candidate peaks) keeps each patient's false alarms within a chosen budget far more often than a pooled "
               "cutoff, at little sensitivity cost.",
               "Main paper: per-patient alarm-budget guarantees for wearable seizure detection."),
    "Idea 9": ("R1", "Post-processing rules look better or worse mainly because they change the false-alarm rate; at a "
               "matched budget their ranking changes, and refractory periods help because false alarms cluster.",
               "A section of the Idea-1 paper (matched-budget comparison of published post-processing)."),
    "Idea 3": ("R1", "Label-free day-1 information predicts which patients the calibrated detector will serve well.",
               "Secondary aim of Idea 1 (patient suitability)."),
    "Idea 7": ("R1", "Modalities differ in detection latency at matched false-alarm budgets.",
               "Optional section; standalone only if differences are large."),
    "Idea 2": ("R1", "Earlier pre-registered comparisons on SeizeIT2 can reverse under plausible cohort selection more "
               "than under seeds or fold splits.",
               "Fallback / companion paper on conclusion fragility."),
    "Idea 5": ("R2", "Modality-dropout training keeps a single detector robust when a signal is missing.",
               "Short methods paper or a robustness section."),
    "Idea 6": ("R2", "A loss that pushes positives above the hardest negatives improves sensitivity at low false-alarm "
               "budgets.", "Methods contribution if it transfers to the LightGBM-level backbone."),
    "Idea 4": ("R2b", "Cross-modal self-supervised pretraining on raw EEG and ECG improves a raw-signal detector.",
               "Representation-learning paper if competitive with features."),
    "Idea 8": ("R2", "A one-shot seizure template personalises detection.", "Blocked: needs untouched patients."),
}


def load(zips, smoke=False):
    out, fp = {}, {}
    for z in zips:
        with zipfile.ZipFile(z) as f:
            for n in f.namelist():
                base = Path(n).name
                if not (base.startswith("s6_") and base.endswith(".json") and "_results" in base):
                    continue
                if base.endswith("_smoke.json") != smoke:
                    continue
                R = json.loads(f.read(n))
                who = base.split("_")[1]
                fp[who] = R.get("fingerprint_all")
                res = R.get("results", {})
                if who == "R2b":
                    res = {"Idea 4": res} if res else {}
                for idea, v in res.items():
                    if idea in IDEAS:
                        out[idea] = dict(result=v, who=who, smoke=R.get("smoke"), runtime=R.get("runtime_min"),
                                         error=R.get("errors", {}).get(idea))
                for idea, err in R.get("errors", {}).items():
                    if idea in IDEAS and idea not in out:
                        out[idea] = dict(result=None, who=who, error=err)
    return out, fp


def main(argv):
    smoke = "--smoke" in argv
    zips = [a for a in argv if not a.startswith("--")]
    got, fp = load(zips, smoke)
    L = ["# Stage 6: preliminary GO / NO-GO report (consolidated)", "",
         f"Inputs: {', '.join(Path(z).name for z in zips) or 'none'}." + (" SMOKE files: not results." if smoke else ""), ""]
    if fp.get("R1") and fp.get("R2"):
        L.append(f"Detector fingerprint R1 `{fp['R1']}` vs R2 `{fp['R2']}`: "
                 + ("**match** (same scores in both sessions)." if fp["R1"] == fp["R2"] else
                    "**MISMATCH**: the sessions did not produce identical LightGBM scores (library or hardware difference); "
                    "comparisons within a notebook are unaffected, comparisons across notebooks must say so."))
        L.append("")
    rows = []
    for idea, (who, _, _) in IDEAS.items():
        g = got.get(idea)
        if g is None:
            st = "pending (not run)"
        elif g["result"] is None or "decision" not in (g["result"] or {}):
            st = "not completed (error)"
        else:
            st = g["result"]["decision"]["decision"]
        rows.append([idea, who, f"**{st}**"])
    L += ["| Idea | Owner | Decision |", "| --- | --- | --- |"] + [f"| {a} | {b} | {c} |" for a, b, c in rows] + [""]
    for idea, (who, hyp, worth) in IDEAS.items():
        g = got.get(idea)
        L += [f"## {idea}", "", f"**A. Hypothesis.** {hyp}", ""]
        if g is None:
            L += ["**B. Comparison.** Not run yet.", "", f"**C. Potential.** {worth}", "", "**D. Decision.** Pending.", ""]
            continue
        r = g["result"] or {}
        crit = (r.get("decision") or {}).get("criteria", {})
        L += ["**B. Comparison.** Pre-registered rule: " + " ".join(r.get("rules", [])), "",
              "Criteria as measured: " + (", ".join(f"{k} = {round(v, 3) if isinstance(v, float) else v}" for k, v in crit.items()) or "none"), ""]
        if g.get("error"):
            L += ["Error: `" + g["error"].strip().splitlines()[-1] + "`", ""]
        L += [f"**C. Potential.** {worth}", "", f"**D. Decision.** {(r.get('decision') or {}).get('decision', 'not completed')}", ""]
    out = ROOT / ("STAGE6_PRELIM_REPORT_smoke.md" if smoke else "STAGE6_PRELIM_REPORT.md")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])
