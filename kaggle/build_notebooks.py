"""Build the two self-contained stage-4 notebooks (no git, no repository at run time).

Each notebook embeds src/folds.py, src/feats.py and kaggle/stage4_engine.py as %%writefile cells and reads every
data file (file list, events, EDF signals) from the OpenNeuro bucket.

usage: python kaggle/build_notebooks.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "kaggle"
LIB = "seizeit2_lib"


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def writefile(path, src):
    return {"cell_type": "code", "execution_count": None, "metadata": {"jupyter": {"source_hidden": True}}, "outputs": [],
            "source": (f"%%writefile {path}\n" + src).splitlines(keepends=True)}


HOWTO = """
**How to run (Kaggle).**
1. Create a new notebook, then File → Import Notebook to upload this `.ipynb`.
2. In the right panel, set **Internet: On**. The data comes from OpenNeuro's public bucket; this needs a
   phone-verified Kaggle account. **Accelerator: None** is enough: these are feature-level tests and LightGBM runs on the CPU.
3. Run all cells, or Save Version → Save & Run All to run it unattended.

**Colab.** Runtime → Run all works the same way, with files under `/content`.

**What this notebook needs from outside.** Only the OpenNeuro bucket for dataset ds005873. There is no repository and no git:
all code is in the cells below (the long hidden cells write `folds.py`, `feats.py` and `stage4_engine.py`, then import
them). Raw files are deleted after their features are built. The test split (sub-097..125) is refused by the code.
"""

CONFIG = r'''
# ---- Settings -------------------------------------------------------------------------------------------
PATIENT_SET = "unseen71"   # The pre-registered confirmation set: the 71 training patients outside the 25-patient
                           # pilot (322 seizures, 7,598 h, 82.7 GB). Other choices, NOT confirmation:
                           #   "all96"      all training patients (25 of them were used to find these hypotheses)
                           #   "pilot25"    the discovery patients only
                           #   "unseen71:5" the first 5 unseen patients, for a quick dry run (use with SMOKE = True)
                           #   "sub-001,sub-003,..." an explicit list. The test split sub-097..125 is refused.
SMOKE = False              # True: fewer bootstrap draws, for a dry run only. Results marked SMOKE are not results.
REUSE_FEAT = None          # Folder with feature tables from the other stage-4 notebook (e.g. its output attached as a
                           # Kaggle dataset: "/kaggle/input/<dataset-name>/feat"); those patients are not re-downloaded.
'''

SETUP = r'''
# Paths and packages. Safe to re-run.
import os, sys, shutil, subprocess, importlib.metadata as md

ON_KAGGLE = os.path.isdir("/kaggle/working")
ON_COLAB = (not ON_KAGGLE) and os.path.isdir("/content")
WORK = "/kaggle/working" if ON_KAGGLE else ("/content" if ON_COLAB else os.getcwd())
os.chdir(WORK)

def free_gb(path):
    try:
        os.makedirs(path, exist_ok=True)
        return shutil.disk_usage(path).free / 1e9
    except OSError:
        return -1.0

# Raw EDF files are big and temporary: put them on the disk with the most free space.
raw_candidates = ("/kaggle/temp", "/tmp", WORK) if ON_KAGGLE else (("/content", "/tmp") if ON_COLAB else (WORK,))
RAW_ROOT = max([p for p in raw_candidates if free_gb(p) > 0], key=free_gb)
RAW = f"{RAW_ROOT}/seizeit2_raw"
LIB = f"{WORK}/__LIB__"          # code written by the cells below
INDEX = f"{WORK}/index"          # file list, events and run index built from OpenNeuro
FEAT = f"{WORK}/feat"            # feature tables (about 3 GB for 71 patients), kept in the output
OUT = f"{WORK}/results"
CHUNK_GB = max(2.0, min(10.0, 0.4 * free_gb(RAW_ROOT)))
JOBS = min(4, os.cpu_count() or 2)
os.makedirs(LIB, exist_ok=True)
if LIB not in sys.path:
    sys.path.insert(0, LIB)

# The code needs pandas < 3 (install before pandas is first imported in this session).
need = ["pandas<3"] if int(md.version("pandas").split(".")[0]) >= 3 else []
for pkg in ("lightgbm", "pyarrow", "scikit-learn", "scipy"):
    try:
        md.version(pkg)
    except md.PackageNotFoundError:
        need.append(pkg)
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
print({p: md.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "pyarrow")})
print(f"CPUs {os.cpu_count()}; raw files under {RAW} ({free_gb(RAW_ROOT):.0f} GB free, chunks of {CHUNK_GB:.0f} GB); "
      f"features in {FEAT}; results in {OUT}")
'''.replace("__LIB__", LIB)

IMPORT = r'''
# Import the code written above (re-import cleanly if this cell is run again).
for m in ("stage4_engine", "feats", "folds"):
    sys.modules.pop(m, None)
import stage4_engine as E
E.configure(INDEX, FEAT)
SUBS = E.patient_set(PATIENT_SET)
print(E.ENGINE, "|", len(SUBS), "patients:", ", ".join(SUBS))
'''

INDEX_CELL = r'''
# List the patients' files in the OpenNeuro bucket and download their events files (a few MB):
# writes index/manifest.csv, index/events_all.csv and index/runs.csv.
index_info = E.build_index(SUBS)
'''

FETCH_CELL = r'''
# Download each patient's EDF files from OpenNeuro, build the feature tables, delete the raw files, next chunk.
# Re-running skips patients already built.
E.fetch_and_build(SUBS, RAW, chunk_gb=CHUNK_GB, workers=16, jobs=JOBS, reuse=REUSE_FEAT)
info, usable = E.integrity(SUBS)
print("integrity:", info)
'''

SHOW = r'''
import json
tag = "_smoke" if SMOKE else ""
report = open(f"{OUT}/__NAME__{tag}.md", encoding="utf-8").read()
try:
    from IPython.display import Markdown, display
    display(Markdown(report))
except ImportError:
    print(report)
shutil.copytree(INDEX, f"{OUT}/index", dirs_exist_ok=True, ignore=shutil.ignore_patterns("events"))
shutil.make_archive(f"{WORK}/__ZIP__", "zip", OUT)
print(f"Results zipped to {WORK}/__ZIP__.zip: download it from the Output panel (Kaggle) or the Files pane (Colab).")
'''

AFTER = """
**After the run.**
- Download the results zip from the Output panel and send it to the local Claude Code session. The verdicts
  are decided only by the pre-registered bars in `STAGE4_SPEC.md`.
- Saving a version keeps `/kaggle/working/feat` (about 3 GB of feature tables). You can turn that output into a dataset
  and set `REUSE_FEAT` in the other stage-4 notebook to skip its download.
"""


def notebook(title_md, run_cell, name, zipname):
    lib_cells = [writefile(f"{LIB}/{n}", (ROOT / p).read_text(encoding="utf-8"))
                 for n, p in (("folds.py", "src/folds.py"), ("feats.py", "src/feats.py"), ("stage4_engine.py", "kaggle/stage4_engine.py"))]
    cells = [md(title_md), md(HOWTO), code(CONFIG), code(SETUP),
             md("## Code\nThe next three cells write the study code to files (hidden by default; expand to read). "
                "`feats.py` is the unchanged pilot feature pipeline; `stage4_engine.py` holds the OpenNeuro access and the tests."),
             *lib_cells, code(IMPORT),
             md("## 1. File list and seizure index from OpenNeuro"), code(INDEX_CELL),
             md("## 2. Download the signals and build the feature tables"), code(FETCH_CELL),
             md("## 3. Run the pre-registered tests"), code(run_cell),
             md("## 4. Results"), code(SHOW.replace("__NAME__", name).replace("__ZIP__", zipname)),
             md(AFTER)]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}


NB1_TITLE = """
# SeizeIT2 stage 4, notebook 1: H1 and H2 on 71 unseen patients

A self-contained confirmation run, pre-registered in `STAGE4_SPEC.md` (bars fixed before any stage-4 data was
downloaded).

| Hypothesis (seen post hoc on the 25 pilot patients) | Test on unseen patients | Bar |
| --- | --- | --- |
| **H1** heart rate leads at low false-alarm rates | `ecg` − `eeg` event sensitivity at 6 false alarms per 24 h | ≥ +0.05, patient-bootstrap lower bound > 0 |
| **H2** label-free change detection adds to supervised detection | `hybrid2` = max(percentile `all`, percentile `SH`) − `all` at 24 per 24 h | ≥ +0.05, lower bound > 0 |

Expected time on a Kaggle CPU session: about 1 h to download and build features, then about 1.5-2 h for the tests.
"""

NB2_TITLE = """
# SeizeIT2 stage 4, notebook 2: Ideas A and B on 71 unseen patients

A self-contained run, pre-registered in `STAGE4_SPEC.md` (bars fixed before any stage-4 data was downloaded).
Neither idea has been tested before.

| Idea | Test | Bar |
| --- | --- | --- |
| **A** detector with a seizure-history prior | the `all` detector's candidates re-ranked with history from the patient's earlier detections (`rerank_hist`), against the stronger of the raw peak score and `rerank_base`, at 24 false alarms per 24 h | ≥ +0.05, patient-bootstrap lower bound > 0 |
| **B** detector that adapts to each patient without labels | `adapt` (raw features + each signal z-scored against the patient's own earlier seconds) − `all` at 24 per 24 h | ≥ +0.05, lower bound > 0 |

Also reported: a "diary" variant of A that uses annotated seizures instead of detections, and how evenly false alarms
spread across patients for B.

Expected time on a Kaggle CPU session: about 1 h to download and build features (skipped for patients found in
`REUSE_FEAT`), then about 1-1.5 h for the tests.
"""

for fname, title, run, name, zipname in (
        ("s4_nb1_hybrid.ipynb", NB1_TITLE, "res = E.run_hybrid(PATIENT_SET, OUT, smoke=SMOKE)\nprint('H1:', res['H1'])\nprint('H2:', res['H2'])",
         "s4_hybrid", "stage4_nb1_results"),
        ("s4_nb2_history_adapt.ipynb", NB2_TITLE, "res = E.run_history_adapt(PATIENT_SET, OUT, smoke=SMOKE)\nprint('A:', res['A'])\nprint('B:', {k: v for k, v in res['B'].items() if k != 'false_alarm_spread_at_24'})",
         "s4_history_adapt", "stage4_nb2_results")):
    nb = notebook(title, run, name, zipname)
    (OUT / fname).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", OUT / fname, len(nb["cells"]), "cells")
