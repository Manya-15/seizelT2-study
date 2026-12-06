"""Build the self-contained stage-8 Kaggle notebook: the one-time evaluation on the locked patients sub-097..125
(STAGE8_SPEC.md). No git at run time: every module and the spec itself are written into the notebook.

usage: python kaggle/build_s8_notebook.py
"""
import json

import build_s6_notebooks as B

LIBS = {"folds.py": "src/folds.py", "feats.py": "src/feats.py", "stage4_engine.py": "kaggle/stage4_engine.py",
        "stage6_core.py": "kaggle/stage6_core.py", "stage6_r1.py": "kaggle/stage6_r1.py",
        "stage7_integ.py": "kaggle/stage7_integ.py", "stage8_heldout.py": "kaggle/stage8_heldout.py",
        "STAGE8_SPEC.md": "STAGE8_SPEC.md"}
FILE = "s8_heldout.ipynb"

TITLE = """
# SeizeIT2 stage 8 · the one-time evaluation on the locked patients (sub-097..125)

This notebook trains the frozen detector once on the 96 training patients and fixes every threshold from them. Only
then does it score the 29 locked patients, a single time. These are the same patients on which the SeizeIT2 dataset
paper reports its baselines (Bhagubai et al., *Scientific Data* 2025, Table 2).

The protocol is `STAGE8_SPEC.md`; it is embedded below, and its SHA-256 goes into the results. The rules are `RULES8`
in `stage8_heldout.py`.

| Endpoint | What | Rule fixed before the run |
| --- | --- | --- |
| **P1** (primary) | `all` detector, pooled cutoff for 24 false alarms / 24 h: event sensitivity and realised false alarms | GENERALISES if sensitivity ≥ cross-validated value − 0.10 and false alarms ≤ 36 / 24 h |
| S1–S7 | EEG-only detector, k = 2 / 6 / 24, precision, F1, time-to-alarm, all − eeg, AUROC / AUPR, context points next to the paper, seizure groups, latency bias | descriptive, with 95 % patient-bootstrap intervals |
| M8 | Idea 1 v2 vs pooled cutoff at a matched alarm rate (stage 7's rule M on unseen patients) | ADVANTAGE / EQUIVALENCE / NO ADVANTAGE SHOWN |
"""

HOWTO = """
**How to run.**

1. **Push `STAGE8_SPEC.md` to `main` first.** The locked run is only valid after that.
2. Kaggle: File → Import Notebook (this `.ipynb`). Right panel: **Internet: On**, **Accelerator: None**.
3. **Dry run first (recommended):** keep `MODE = "smoke"` and Save & Run All.
   - It trains on 16 training patients and uses six other training patients as a stand-in test set.
   - It never reads a locked patient. Its files end in `_smoke` and are not results.
4. **The real run:**
   - set `MODE = "locked"`;
   - paste the confirmation phrase (below) into `UNLOCK`;
   - Save Version → **Save & Run All (Commit)**.

   Run it **once**. A restart is allowed only if it stops with a technical error before any locked-patient metric is
   written. Report any restart.

Confirmation phrase (copy exactly):

    I confirm STAGE8_SPEC.md is pushed and this is the one locked run

**Expected time:** about 2–2.5 h in total. The bulk is download and features for 125 patients (about 45–60 min),
training (about 30 min), fixing thresholds and the cross-validated reference (about 20 min). This is an estimate from
stage 7, not measured.

**Why no GPU.** LightGBM on Kaggle has no CUDA build, and a GPU booster would change the frozen detector (same as stage 7).

**Order is enforced in code.**
- Thresholds are fixed from the training patients before any test patient is scored: `score_test()` refuses to run
  earlier.
- The locked patients are refused unless `MODE = "locked"` with the exact phrase.
- The locked patients' event files are downloaded with the index, but no label is read until `score_test()`.
"""

CFG = r'''
# ---- Settings ---------------------------------------------------------------------------------------------
MODE = "smoke"      # "smoke": dry run on stand-in training patients (never reads a locked patient; not a result).
                    # "locked": THE one evaluation on sub-097..125. Push STAGE8_SPEC.md first.
UNLOCK = ""         # MODE = "locked" only: paste the confirmation phrase from the text above, exactly.
SMOKE_TRAIN = 16    # smoke only: number of training patients (the locked run always uses all 96)
REUSE_FEAT = None   # Folder of feature tables from an earlier run attached as a Kaggle dataset
                    # (e.g. "/kaggle/input/<dataset-name>/feat"); those patients are not downloaded again.
'''

IMPORT = r'''
for m in ("stage8_heldout", "stage7_integ", "stage6_r1", "stage6_core", "stage4_engine", "feats", "folds"):
    sys.modules.pop(m, None)
import stage4_engine as E
E.configure(INDEX, FEAT)
import stage6_core as C
import stage6_r1 as R1
import stage7_integ as S7
import stage8_heldout as H
SMOKE = MODE != "locked"
TRAIN, TEST = H.resolve(MODE, UNLOCK, n_smoke_train=SMOKE_TRAIN)
SUBS = sorted(set(TRAIN) | set(TEST))
print(H.ENGINE8, "|", S7.ENGINE7, "|", C.CORE, "|", E.ENGINE)
print(f"MODE {MODE}: {len(TRAIN)} training patients, {len(TEST)} test patients {TEST}")
print("spec SHA-256:", H.sha_file(f"{LIB}/STAGE8_SPEC.md"))
for name, rule in H.RULES8.items():
    print(f"\n[{name}]"); [print(" -", r) for r in rule]
'''

TRAIN_CELL = r'''
# Training sample (all seizure seconds + 4 % of the other seconds, same draws as stages 4-7), out-of-fold detectors
# (5 fixed folds) and their scores, the final detectors fitted once on all training patients, every threshold, and the
# cross-validated reference Se_CV for P1. No test patient is involved.
st = H.Stage8(MODE, TRAIN, TEST, OUT, ev, CTX, smoke=SMOKE, spec_path=f"{LIB}/STAGE8_SPEC.md")
st.prepare_train()
print("thresholds:", st.R["thresholds"])
print("Se_CV (B0 k = 24):", st.R["train_check"]["se_cv_b0_k24"])
'''

TEST_CELL = r'''
# Score each test patient ONCE with the final detectors. From here on nothing can change a detector or a threshold.
st.score_test()
print({k: v for k, v in st.R["test_cohort"].items() if k not in ("subjects", "seizures_per_patient")})
'''

FINISH = r'''
R = st.finish()
print("decisions:", R["decisions"])
print("errors:", {k: v.strip().splitlines()[-1] for k, v in R["errors"].items()})
rep = f"{OUT}/s8_report{'_smoke' if SMOKE else ''}.md"
try:
    from IPython.display import Markdown, display
    display(Markdown(open(rep, encoding="utf-8").read()))
except ImportError:
    print(open(rep, encoding="utf-8").read())
'''

FIGS = r'''
from IPython.display import Image, display
for p in H.make_figures(st.R, OUT):
    display(Image(p))
'''

ZIP = r'''
print(sorted(os.listdir(OUT)))
name = f"{WORK}/s8_heldout_results{'_smoke' if SMOKE else ''}"
shutil.make_archive(name, "zip", OUT)
print(f"Results zipped to {name}.zip: download it from the Output panel.")
'''

AFTER = """
**After the run.** Download `s8_heldout_results.zip` (or `_smoke.zip`) and give it to the local session for review.

- `s8_results.json` has everything: configuration, rules, spec and code hashes, thresholds, metrics with 95 % intervals,
  and decisions.
- `s8_report.md` is the readable report.
- `s8_metrics.csv` and `s8_intervals.csv` are the same numbers in long format.
- The per-patient and per-seizure outcome files let any metric be recomputed without re-running.

Every decision follows only the rule fixed in `STAGE8_SPEC.md`.
"""


def build():
    lib_cells = [B.writefile(f"{B.LIB}/{n}", (B.ROOT / p).read_text(encoding="utf-8")) for n, p in LIBS.items()]
    cells = [B.md(TITLE), B.md(HOWTO), B.code(CFG), B.code(B.SETUP),
             B.md("## Accelerator check\nReports what this session really has. Nothing here uses a GPU."),
             B.code(B.GPU_CHECK.replace("__GPU_NOTE__", 'print("Stage 8 runs on the CPU: LightGBM + NumPy.")')),
             B.md("## Code and protocol\nHidden cells write the files:\n"
                  "- the unchanged feature pipeline and the stage-4/6/7 engines;\n"
                  "- `stage8_heldout.py`: this evaluation and `RULES8`;\n"
                  "- `STAGE8_SPEC.md`: the protocol, hashed into the results."),
             *lib_cells, B.code(IMPORT),
             B.md("## 1. File list and seizure index from OpenNeuro"), B.code(B.INDEX_CELL),
             B.md("## 2. Download the signals and build the feature tables\nThe unchanged feature pipeline (`feats.py`). "
                  "Raw files are deleted once their features are built."), B.code(B.FETCH_CELL),
             B.md("## 3. Training side: detectors and every threshold (no test patient involved)"), B.code(TRAIN_CELL),
             B.md("## 4. Score the test patients once"), B.code(TEST_CELL),
             B.md("## 5. Endpoints\nEach part is one cell. A failure is recorded and does not stop the others.\n\n"
                  "**EVENTS**: P1 (primary) and S1–S3, S5–S7."), B.code('st.run("EVENTS")'),
             B.md("**AUC**: S4, per-second AUROC and AUPR."), B.code('st.run("AUC")'),
             B.md("**M8**: Idea 1 v2 against a pooled cutoff at a matched alarm rate."), B.code('st.run("M8")'),
             B.md("## 6. Decisions, exports and report"), B.code(FINISH),
             B.md("## 7. Figures"), B.code(FIGS),
             B.md("## 8. Results zip"), B.code(ZIP), B.md(AFTER)]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}


if __name__ == "__main__":
    nb = build()
    out = B.OUT / FILE
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", out, len(nb["cells"]), "cells")
