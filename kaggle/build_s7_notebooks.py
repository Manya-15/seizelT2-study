"""Build the three self-contained stage-7 Kaggle notebooks (one per parallel session). No git at run time: every
module is written into the notebook.

usage: python kaggle/build_s7_notebooks.py
"""
import json

import build_s6_notebooks as B

LIBS = ["folds.py", "feats.py", "stage4_engine.py", "stage6_core.py", "stage6_r1.py", "stage7_integ.py", "stage7_sessions.py"]
FILES = dict(B.LIB_FILES, **{"stage7_integ.py": "kaggle/stage7_integ.py", "stage7_sessions.py": "kaggle/stage7_sessions.py"})

COMMON = """
**The three stage-7 sessions** run at the same time on three Kaggle accounts. None needs another's output.

| Session | Notebook | Layer | What it decides |
| --- | --- | --- | --- |
| S1 | `s7_S1_threshold_baselines.ipynb` | threshold method | Idea 1 v2 against B0 / B2 / B3 / v1 (rules V, M, M-B2); settings sensitivity; time-to-alarm by modality (T1) and by post-processor (T3) |
| S2 | `s7_S2_components.ipynb` | detector, primary | onset weighting and hard negatives (the gradient-boosting form of top-push) against the baseline detector (rules A-*) |
| S3 | `s7_S3_robustness.ipynb` | detector, robustness | the same components under other hyperparameters, another seed, another patient partition and the EEG-only detector (rule R) |

**Shared by all three.** The code (`stage7_sessions.py` on top of the frozen feature pipeline) and the 96 training
patients are identical across sessions. So are the 5 patient folds of `folds.py` (seed 20261118), the LightGBM detector
(300 trees), the 8-of-10-s candidate rule, the event tolerances (30 s before, 60 s after), the budgets, the bootstrap
(2,000 patient draws) and the result format.

Each session refits its own baseline detector, so every paired comparison is made on one machine. Stage 6 showed
that two Kaggle machines give slightly different LightGBM scores. The consolidator compares the three sessions'
baselines to check that they agree.

**Leakage control.**
- Every detector is scored only on patients outside its training folds.
- Pooled cutoffs (B0) and the Idea-1 tail fit use training-fold labels only.
- Idea 1's per-patient thresholds use only the first 24 h of each held-out patient, without labels.
- Hard negatives are mined by inner models fitted on the other half of the training patients.
- The locked test split sub-097..125 is refused by the code.

**Why no GPU.** Stage 7 is gradient boosting on 66 tabular features, plus event-level evaluation in NumPy. Kaggle's
LightGBM has no CUDA build, and switching to a GPU booster would change the frozen detector, breaking comparability
with stages 4–6. A GPU would sit idle. Choose **Accelerator: None** and keep the accounts' GPU quota. The accelerator
cell still reports what the session has, and the run works unchanged on a GPU machine.

**Not confirmatory.** These are the 96 training patients that informed the stage-7 design. A pass justifies a
pre-registered run on new patients, not a claim.
"""

PART_DOCS = {
    "V": """### Part V · Idea 1 v1 vs v2 (rule V)
Version 2 fixes the two stage-6 defects:
- the tail-shape grid is widened to [−1, 0.6] (it sat at the −0.4 edge in every fold);
- the base level is raised from 100 to 200 candidates / 24 h (k = 24 sat too close to it).

Both versions are evaluated on the same patients after the 24-h calibration window, at k = 0.29–24.""",
    "M": """### Part M · Idea 1 v2 against the baselines (rules M, M-B2)
Baselines, all on the same evaluable patients and the same period after calibration:
- **B0**: pooled cutoff learned from the training folds;
- **B2**: each patient's empirical quantile of their first 24 h (label-free, no tail model);
- **B3**: 105 % of the day-1 maximum.

**Matched rate.** At nominal budgets the methods raise different numbers of alarms. So B0 and B2 are also moved to
the budget at which their pooled false-alarm rate is at most v2's, and the comparison is repeated at that matched
rate. Matching uses the evaluation labels, which favours the baselines.""",
    "SENS": """### Part SENS · settings sensitivity of Idea 1 v2 (descriptive)
Each setting is changed one at a time:
- calibration window 12 or 48 h instead of 24 h;
- upper-bound level δ = 0.2 instead of 0.1;
- base level 150 or 300 per 24 h instead of 200;
- the EEG-only and ECG-only detectors instead of `all`.

Descriptive only: never used to pick a setting.""",
    "T1": """### Part T1 · time-to-alarm by modality (rule T1)
- **Measure:** time-to-alarm, taken at the threshold actually applied (stage 6 measured it at the permissive base
  level).
- **Detectors and budgets:** EEG, ECG and all, at pooled-cutoff budgets k = 6 and 24.
- **Pairing:** paired on seizures both detectors detect.
- **Also reported:** the size of the stage-6 measurement bias.""",
    "T3": """### Part T3 · time-to-alarm of post-processors at matched budgets (rule T3)
- **Rules compared:** 8 of 10 s (the standard), 5 of 10, 15 of 30, and a cumulative mean of 10/30/90-s averages.
- **Question:** does a rule that gains sensitivity at a matched alarm rate pay for it in delay?""",
    "A": """### Part A · detector components (rules A-onset, A-hn, A-full)
**Arms**, all the same 300-tree LightGBM trained on the same rows:
- `all`: the baseline;
- `onset`: the first 20 s of every seizure weighted ×3;
- `hn1` / `hn3`: each training patient's top 0.5 % highest-scoring non-seizure seconds, mined by inner cross-fitting,
  added with weight 1 / 3;
- `full`: onset + hn3.

**Evaluation:** under the pooled cutoff (k = 2, 6, 24) and under Idea 1 v2 per-patient thresholds (k = 1, 2, 6).
`full` is also compared with each component, to check for interference.""",
    "VAR": """### Family VAR · hyperparameter variants (rule R)
Baseline: `all`. The arms vary one hyperparameter at a time:
- onset window 10 / 40 s, and weight ×10;
- hard-negative fraction 0.2 % / 1 % at weight 1 and 3;
- hard-negative weight 10.

The two primary arms (`onset`, `hn3`) are rerun as anchors. They show whether S2's result reproduces on another
machine.""",
    "SEED": """### Family SEED · another LightGBM seed (rule R)
- **Refitted with seed 20261119:** the baseline, the hard-negative mining models and the arms `onset`, `hn1`, `hn3`.
- **Why:** LightGBM subsamples rows and columns, so the seed changes the models.""",
    "SPLIT": """### Family SPLIT · another patient partition (rule R)
- **What changes:** the 96 patients are re-split into 5 different folds (seed 20261118 + 101).
- **What is redone:** everything, including the pooled cutoffs and the tail fit, for the baseline, `onset`, `hn1`
  and `hn3`.""",
    "EEG": """### Family EEG · EEG-only detector (rule R)
- **Detector:** the components applied to the EEG-only detector (behind-the-ear EEG features only).
- **Question:** do they generalise to a reduced wearable?""",
}

SESSIONS = {
    "S1": dict(role='Compares the alarm-threshold methods on one fixed detector: the proposed per-patient alarm budget (Idea 1 v2) against the pooled cutoff (B0), two simple per-patient baselines (B2, B3) and the stage-6 version (v1). Tests how sensitive v2 is to its settings, and measures time-to-alarm by modality and by post-processing rule.',
               file="s7_S1_threshold_baselines.ipynb", title="threshold layer: baselines, Idea 1 v2, time-to-alarm",
               parts=["V", "M", "SENS", "T1", "T3"], time="45-60 min download and features, then about 1.5-2.5 h"),
    "S2": dict(role='The primary, pre-registered test of the two detector components carried over from rejected ideas: onset weighting (time-to-alarm as a training signal, from Idea 7) and hard-negative mining (the gradient-boosting form of top-push, from Idea 6). Each is compared with the baseline detector under both threshold methods.',
               file="s7_S2_components.ipynb", title="detector components (primary, pre-registered arms)",
               parts=["A"], time="45-60 min download and features, then about 1.5-2.5 h"),
    "S3": dict(role="Checks whether S2's component effects hold up under other hyperparameters, another LightGBM seed, another patient partition and the EEG-only detector, with its own baseline in each family. It decides nothing alone: the consolidator combines its rule R with S2's rules.",
               file="s7_S3_robustness.ipynb", title="robustness of the detector components",
               parts=["VAR", "SEED", "SPLIT", "EEG"], time="45-60 min download and features, then about 4-6 h; split with RUN_PARTS if needed"),
}

IMPORT_EXTRA = """import stage6_r1 as R1
import stage7_integ as S7
import stage7_sessions as SS
print(SS.ENGINE7S, "|", S7.ENGINE7)"""

CONFIG_CELL = r'''
# The common experimental configuration (identical in all three sessions) and the rules this session applies.
import json as _json
SS.apply_overrides(OVERRIDES)
print(_json.dumps(SS.common_config(200 if SMOKE else int(OVERRIDES.get("n_boot", 2000)),
                                   60 if SMOKE else int(OVERRIDES.get("B_cal", 250))), indent=1, default=str))
for name, rule in {**S7.RULES7, **SS.RULES7S}.items():
    if any(p in name for p in __PARTS__) or name.startswith(("Recommendation", "Final")):
        print(f"\n[{name}]"); [print(" -", r) for r in rule]
'''

PREP_CELL = r'''
# Training sample (all seizure seconds + 4 % of the other seconds, same random draws as stages 4-6), the context-feature
# cache, this session's baseline detectors (5 folds each) and their out-of-fold scores for every patient.
sess = SS.Session(SID, PATIENT_SET, OUT, ev, CTX, smoke=SMOKE, overrides=OVERRIDES)
sess.prepare()
print("baseline check:", sess.R["baseline_check"])
'''

FINISH_CELL = r'''
# Decisions, robustness summary (S3), JSON + CSV exports and the session report.
R = sess.finish()
print("decisions:", R["decisions"])
print("errors:", {k: v.strip().splitlines()[-1] for k, v in R["errors"].items()})
print("runtime %.0f min, peak RAM %.1f GB" % (R["runtime_min"], R["peak_rss_gb"]))
rep = f"{OUT}/s7_{SID}_decisions{'_smoke' if SMOKE else ''}.md"
try:
    from IPython.display import Markdown, display
    display(Markdown(open(rep, encoding="utf-8").read()))
except ImportError:
    print(open(rep, encoding="utf-8").read())
'''

FIG_CELL = r'''
from IPython.display import Image, display
for p in SS.make_figures(sess.R, OUT):
    display(Image(p))
'''

ZIP_CELL = r'''
print(sorted(os.listdir(OUT)))
shutil.make_archive(f"{WORK}/s7_{SID}_results", "zip", OUT)
print(f"Results zipped to {WORK}/s7_{SID}_results.zip: download it from the Output panel.")
'''

EXPORTS = """
**Files written to `results/` and zipped to `s7___SID___results.zip`** (`_smoke` is appended in smoke runs):

| File | Content |
| --- | --- |
| `s7___SID___results.json` | everything: configuration, rules, environment, per-part metrics, comparisons with 95 % intervals, decisions, timings. Checkpointed after every part. |
| `s7___SID___decisions.md` | the session report |
| `s7___SID___metrics.csv` | long format: `path` (part / scheme / arm / budget), `metric`, `value` |
| `s7___SID___comparisons.csv` | long format: `path`, `measure`, `diff`, `ci_lo`, `ci_hi` |
| `s7___SID___patient_outcomes.csv.gz` | per patient and method: false alarms, days evaluated |
| `s7___SID___seizure_outcomes.csv.gz` | per seizure and method: detected, time-to-alarm (s) |
| `s7___SID___config.json` | the common configuration, any overrides, the rules |
| `s7___SID___fig_*.png` | figures |

The outcome files let any metric be recomputed later without re-running the session.
"""

AFTER = """
**After the run.** Download `s7___SID___results.zip`. When all three are in, run locally:

    python kaggle/s7_consolidate.py s7_S1_results.zip s7_S2_results.zip s7_S3_results.zip

This writes `STAGE7_REPORT.md` (from `STAGE7_REPORT_TEMPLATE.md`) and the merged CSV files in `results/s7/`.

- Every decision follows only the rule printed in the configuration cell, fixed before the run.
- A part that fails records its error and the other parts still run.
- Re-running a part's cell after a fix updates the checkpoint.
"""


def howto(sid):
    s = SESSIONS[sid]
    return (B.HOWTO.split("**Shared conventions")[0]
            .replace("__ACCEL__", "None (CPU)")
            .replace("__TIME__", s["time"] + ". The S1 / S2 / S3 sessions run in parallel, so the stage takes as long as the "
                     "slowest session. If a session nears Kaggle's 12-h limit, run it twice with complementary `RUN_PARTS`.")
            + "\n" + COMMON)


def build(sid):
    s = SESSIONS[sid]
    cfg = B.cfg_cell(f'SID = "{sid}"\n'
                     f'RUN_PARTS = {s["parts"]!r}   # this session\'s parts, run in this order; each is isolated\n'
                     'OVERRIDES = {}   # e.g. {"n_boot": 1000}; allowed keys: n_boot, B_cal, onset_secs, onset_mult, hn_frac.\n'
                     '                 # Any override marks the run as modified (not the pre-registered run).\n')
    lib_cells = [B.writefile(f"{B.LIB}/{n}", (B.ROOT / FILES[n]).read_text(encoding="utf-8")) for n in LIBS]
    cells = [B.md(f"# SeizeIT2 stage 7 · session {sid} · {s['title']}\n\n**This session.** {s['role']}"),
             B.md(howto(sid)), B.code(cfg), B.code(B.SETUP),
             B.md("## Accelerator check\nReports what this session really has. Nothing in stage 7 uses a GPU (see above)."),
             B.code(B.GPU_CHECK.replace("__GPU_NOTE__", 'print("Stage 7 runs on the CPU: LightGBM + NumPy. A GPU, if present, stays idle.")')),
             B.md("## Code\nHidden cells write the study code to files:\n"
                  "- the unchanged feature pipeline and stage-4/6 engines;\n"
                  "- `stage7_integ.py`: experiments and `RULES7`;\n"
                  "- `stage7_sessions.py`: the three sessions, `RULES7S`, exports and figures."),
             *lib_cells, B.code(B.IMPORT.replace("__IMPORTS__", IMPORT_EXTRA).replace(
                 'for m in ("stage6_ssl",', 'for m in ("stage7_sessions", "stage7_integ", "stage6_ssl",')),
             B.md("## Common experimental configuration and this session's rules"),
             B.code(CONFIG_CELL.replace("__PARTS__", repr(tuple(s["parts"])))),
             B.md("## 1. File list and seizure index from OpenNeuro"), B.code(B.INDEX_CELL),
             B.md("## 2. Download the signals and build the feature tables\nThe unchanged stage-2 feature pipeline "
                  "(`feats.py`), from the literature-based preprocessing of stages 2–3. Raw files are deleted once their "
                  "features are built."), B.code(B.FETCH_CELL),
             B.md("## 3. Training sample and baseline detectors"), B.code(PREP_CELL),
             B.md("## 4. Experiments\nEach part is one cell. A failure is recorded and does not stop the later parts.")]
    for p in s["parts"]:
        cells += [B.md(PART_DOCS[p]), B.code(f'if "{p}" in RUN_PARTS:\n    sess.run("{p}")\n')]
    cells += [B.md("## 5. Decisions and exports" + EXPORTS.replace("__SID__", sid)), B.code(FINISH_CELL),
              B.md("## 6. Figures"), B.code(FIG_CELL),
              B.md("## 7. Results zip"), B.code(ZIP_CELL),
              B.md(AFTER.replace("__SID__", sid))]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}


if __name__ == "__main__":
    for sid, s in SESSIONS.items():
        nb = build(sid)
        out = B.OUT / s["file"]
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", out, len(nb["cells"]), "cells")
