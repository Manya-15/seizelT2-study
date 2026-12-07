"""Build the self-contained stage-11 Kaggle notebook (STAGE11_SPEC.md). No git and no repository access at run time.

usage: python kaggle/build_s11_notebook.py
"""
import json

import build_s6_notebooks as B

LIBS = {"folds.py": "src/folds.py", "feats.py": "src/feats.py", "stage4_engine.py": "kaggle/stage4_engine.py",
        "stage6_core.py": "kaggle/stage6_core.py", "stage6_r1.py": "kaggle/stage6_r1.py",
        "stage7_integ.py": "kaggle/stage7_integ.py", "stage9_common.py": "kaggle/stage9_common.py",
        "stage9_runs.py": "kaggle/stage9_runs.py", "stage10_inputs.py": "kaggle/stage10_inputs.py",
        "stage11_feats.py": "kaggle/stage11_feats.py", "stage11_eval.py": "kaggle/stage11_eval.py",
        "stage11_runs.py": "kaggle/stage11_runs.py", "STAGE11_SPEC.md": "STAGE11_SPEC.md"}

TITLE = """
# SeizeIT2 stage 11 · New feature sets, feature selection over 125 patients, full metric table

**Question.** Stages 4-10 changed the model and kept B0's 66 features; every new model ended up near B0 or below.
Stage 11 holds the model fixed (the B0 LightGBM) and changes the inputs. Do richer causal features, chosen with more
patients' data, detect more seizures in unseen patients? And how do the methods compare on every metric SeizeIT2
papers report?

**Features.** 345 causal features in 9 families:
- F0 = B0's 66;
- multi-scale means, variability, trends, peaks;
- longer baselines, run normalisation;
- EEG ratios and asymmetry;
- the previous minute's spectral, heart-rate-variability and activity features.

**Selection.** Fold k's features are chosen on the 125 patients minus fold k's patients:
- missingness, variance and correlation filter;
- then LightGBM gain ranking, keeping the top 32 / 64 / 128.

**Arms**, all the same LightGBM trained on the 96 training patients only:

| Arm | Features |
| --- | --- |
| B0 | the 66 stage 4-10 features |
| B0+M | B0 + per-minute features |
| ALL | all 345 |
| SEL32, SEL64, SEL128 | per-fold selection |
| SELG64 | selected once on all 125 patients (optimistic) |

**Metrics, all reported, none primary:**
- AUROC and AUPR (pooled and per patient);
- SzCORE-style event sensitivity, precision, F1, false positives / 24 h and latency;
- sample sensitivity, specificity, precision and F1.

The thresholds are p = 0.5, or chosen on the other folds to maximise event or sample F1. The stage 7-10 alarm-budget
metrics are also kept. Every arm is compared with B0 by paired patient bootstrap.

> **sub-097..125:** their recordings **and seizure labels** are used for feature selection (user decision, 7 Dec 2026).
> They are therefore no longer a clean test set. No detector is trained on them and no score is computed for them.
"""

HOWTO = """
**How to run.**
1. **Push `STAGE11_SPEC.md` to `main` first.** Its SHA-256 goes into the results.
2. Kaggle → *File → Import Notebook* (this `.ipynb`). Right panel:
   - **Accelerator: None** (CPU is enough: LightGBM runs on the CPU; a GPU session also works);
   - **Internet: On**;
   - *Add Input* → `manyajoshi1507/siezelt2full`. Its complete EDF files are used; the rest are downloaded, and every
     file's source is logged.
3. **Smoke run first:** keep `SMOKE = True`, then *Run All* (10 training patients; 6 other training patients stand in
   for sub-097..125; 100 bootstrap draws). Files end in `_smoke` and are not results.
4. **Full run:** `SMOKE = False`, `PATIENT_SET = "all96"`, then *Save Version → Save & Run All (Commit)*.
   Every part is checkpointed (feature tables, models, scores).
5. Download `s11_results.zip` from the Output panel.

**Expected time (estimate):** feature tables for 125 patients 60-90 min; pool features and selection about 40 min;
7 arms × 5 folds about 1.5-2.5 h; scoring and metrics about 1 h. Total about 4-5 h.
"""

CFG = r'''
# ---- Settings ---------------------------------------------------------------------------------------------
SMOKE = True            # True: dry run; files end in _smoke and are NOT results.
PATIENT_SET = "sub-002,sub-004,sub-013,sub-014,sub-016,sub-035,sub-036,sub-037,sub-039,sub-041"
                        # full run: "all96". Training and scoring use only these patients.
SMOKE_EXTRA = "sub-042,sub-047,sub-051,sub-053,sub-055,sub-056"   # smoke only: stand-ins for sub-097..125
LOCAL_BIDS = "auto"     # attached Kaggle copy where its EDF files are complete, download the rest; None: always download
REUSE_FEAT = None       # folder of feature tables from an earlier run attached as a Kaggle dataset
'''

IMPORT = r'''
for m in ("stage11_runs", "stage11_eval", "stage11_feats", "stage10_inputs", "stage9_runs", "stage9_common",
          "stage7_integ", "stage6_r1", "stage6_core", "stage4_engine", "feats", "folds"):
    sys.modules.pop(m, None)
import stage4_engine as E
E.configure(INDEX, FEAT)
import stage6_core as C
import stage9_common as K
import stage10_inputs as SI
import stage11_runs as RU
SUBS = E.patient_set(PATIENT_SET)
C.guard(SUBS)
EXTRA = [s.strip() for s in SMOKE_EXTRA.split(",")] if SMOKE else sorted(C.LOCKED)
assert not set(EXTRA) & set(SUBS)
SCORES = f"{RAW_ROOT}/s11_scores"
print(RU.ENGINE_R11, "|", K.ENGINE9, "|", C.CORE, "|", E.ENGINE, "|", len(SUBS), "training patients |", len(EXTRA),
      "extra pool patients | smoke", SMOKE)
print("spec SHA-256:", K.sha_text(f"{LIB}/STAGE11_SPEC.md"))
SI.use_local_bids(LOCAL_BIDS)
'''

INDEX_CELL = r'''
# File list and events files of the training patients and the extra pool patients (a few MB).
index_info = E.build_index(SUBS + EXTRA)
ev = E.events_table()
'''

FETCH = r'''
# Read (attached copy) or download each patient's EDF files, build the stage-4 feature tables (unchanged feats.py),
# delete the local copies. Re-running resumes.
import time as _t
_t0 = _t.time()
E.fetch_and_build(SUBS + EXTRA, RAW, chunk_gb=CHUNK_GB, workers=16, jobs=JOBS, reuse=REUSE_FEAT)
info, usable = E.integrity(SUBS + EXTRA)
C.TIMES["fetch_and_build"] = _t.time() - _t0
print("integrity:", info)
print("data source:", {k: v for k, v in SI.SOURCE.items() if k != "files"})
'''

SESSION = r'''
sess = RU.Session11(SUBS, EXTRA, ev, CTX, OUT, SCORES, LIB, INDEX, FEAT, smoke=SMOKE,
                    spec_path=f"{LIB}/STAGE11_SPEC.md", jobs=JOBS)
sess.part("data", sess.data)
print(sess.R["cohort"])
'''

PARTS = [
    ("Selection pool: 345 features for the sample rows of the 96 and of the extra patients", 'sess.part("pool", sess.part_pool)\nprint(sess.R.get("pool"))'),
    ("Feature selection: each fold without its own patients, and once on all 125", 'sess.part("select", sess.part_select)\nprint({k: v["families_top64"] for k, v in sess.R["selection"]["per_fold"].items()})'),
    ("Training: 7 arms × 5 folds, the B0 LightGBM, 96 training patients only", 'sess.part("train", sess.part_train)\nprint(sess.R.get("arm_n_features"))'),
    ("Out-of-fold scoring of every second", 'sess.part("score", sess.part_score)\nprint("B0 score check (max abs difference vs cached inputs):", sess.R.get("b0_score_check_max_abs"))'),
    ("Every metric, thresholds chosen on other folds, patient bootstrap, differences vs B0", 'sess.part("eval", sess.part_eval)\nprint(sess.R.get("b0_check"))'),
]

FINISH = r'''
sess.save()
SI_files = SI.SOURCE.get("files") or {}
if SI_files:
    import pandas as pd
    pd.DataFrame(sorted(SI_files.items()), columns=["key", "source"]).to_csv(f"{OUT}/s11_data_source{sess.tag}.csv.gz", index=False)
rep = RU.write_report(sess, f"{OUT}/s11_report{sess.tag}.md")
print("errors:", {k: v.strip().splitlines()[-1] for k, v in sess.R["errors"].items()})
try:
    from IPython.display import Markdown, display
    display(Markdown(open(rep, encoding="utf-8").read()))
except ImportError:
    print(open(rep, encoding="utf-8").read())
'''

ZIP = r'''
sess.export()
name = f"{WORK}/s11_results{sess.tag}"
shutil.make_archive(name, "zip", OUT)
print(f"Results zipped to {name}.zip ({os.path.getsize(name + '.zip') / 1e6:.0f} MB): download it from the Output panel.")
'''


def build():
    libs = [B.writefile(f"{B.LIB}/{n}", (B.ROOT / p).read_text(encoding="utf-8")) for n, p in LIBS.items()]
    cells = [B.md(TITLE), B.md(HOWTO), B.code(CFG), B.code(B.SETUP),
             B.md("## Code and protocol\nHidden cells write the unchanged engines of stages 4-9, the data-source hook of "
                  "stage 10, the stage-11 modules (`stage11_feats.py` features, `stage11_eval.py` metrics, "
                  "`stage11_runs.py` session) and `STAGE11_SPEC.md`."),
             *libs, B.code(IMPORT),
             B.md("## 1. File list, seizure index, EDF files (attached copy or OpenNeuro), feature tables"),
             B.code(INDEX_CELL), B.code(FETCH),
             B.md("## Session and data (training sample of the 96, context cache)"), B.code(SESSION)]
    for i, (title, src) in enumerate(PARTS, 2):
        cells += [B.md(f"## {i}. {title}"), B.code(src)]
    cells += [B.md("## Report"), B.code(FINISH), B.md("## Results zip"), B.code(ZIP),
              B.md("**After the run.** Download `s11_results.zip` and give it to the local session. It holds the results "
                   "JSON (selection lists, thresholds, every metric with intervals), `s11_metrics.csv` (long table), the "
                   "stage 7-10 alarm metrics, patient and seizure outcomes, the models and the out-of-fold scores.")]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 4}


if __name__ == "__main__":
    d = build()
    out = B.OUT / "Stage11_Feature_Sets.ipynb"
    out.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, len(d["cells"]), "cells")
