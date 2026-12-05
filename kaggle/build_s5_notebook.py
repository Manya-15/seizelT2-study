"""Build the self-contained stage-5 notebook for Ideas D and E (STAGE5DE_SPEC.md): no git, no repository at run time.

Embeds src/folds.py, src/feats.py, kaggle/stage4_engine.py and kaggle/stage5de_engine.py as %%writefile cells and
reads every data file (file list, events, EDF signals) from the OpenNeuro bucket.

usage: python kaggle/build_s5_notebook.py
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


TITLE = """
# SeizeIT2 stage 5: Idea D (category feature sets) and Idea E (one-shot personalisation)

A self-contained run of the frozen protocol `STAGE5DE_SPEC.md` on the 96 training patients (sub-001..096, 5 fixed
patient folds). The test split sub-097..125 is refused by the code.

| Idea | Test | Bar |
| --- | --- | --- |
| **D1** transfer | share of each held-out patient's responsible-set features (`F_c`) that keep the training direction | >= 0.70, patient-bootstrap lower bound > 0.60 |
| **D2** responsibility | `D_c[F_c]` - median of 20 same-size random sets, c-seizures, 24 false / 24 h, mean over categories | >= +0.05, lower bound > 0 |
| **E1** one-shot gain | `S_hybrid` - `S_shared` after Seizure #1, patient-weighted, 24 false / 24 h; and `S_hybrid` - `all106` >= 0 | >= +0.05, lower bound > 0 |
| **E2** own template | `S_hybrid` - `S_hybrid_x` (another patient's template) | > 0, lower bound > 0 |

Stage 2A (Idea D) is scored and its thresholds written before Stage 2B (Idea E) reads any Seizure-1 label.
Results go to separate files: `s5_ideaD_*` and `s5_ideaE_*`.
"""

HOWTO = """
**How to run (Kaggle).**
1. Create a new notebook, then File → Import Notebook and upload this `.ipynb`.
2. In the right panel set **Internet: On** (data comes from OpenNeuro's public bucket; needs a phone-verified account)
   and **Accelerator: None** (LightGBM runs on the CPU).
3. **Save Version → Save & Run All (Commit)** so it runs unattended (an editor session stops when idle).

**Expected time** (projected from the local smoke run on the 25 pilot patients): __PROJECTION__

**What this notebook needs from outside.** Only the OpenNeuro bucket for dataset ds005873. All code is in the hidden
cells below (`folds.py`, `feats.py`, `stage4_engine.py`, `stage5de_engine.py`). Raw files are deleted after their
features are built.
"""

CONFIG = r'''
# ---- Settings -------------------------------------------------------------------------------------------
PATIENT_SET = "all96"   # The pre-registered set: all 96 training patients. For a quick dry run only:
                        #   "sub-002,sub-004,..." an explicit list (with SMOKE = True). The test split is refused.
SMOKE = False           # True: 3 random sets and 200 bootstrap draws, for a dry run. Results marked SMOKE are not results.
REUSE_FEAT = None       # Folder of feature tables from an earlier run (e.g. a stage-4 notebook's output attached as a
                        # dataset: "/kaggle/input/<dataset-name>/feat"); those patients are not downloaded again.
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

raw_candidates = ("/kaggle/temp", "/tmp", WORK) if ON_KAGGLE else (("/content", "/tmp") if ON_COLAB else (WORK,))
RAW_ROOT = max([p for p in raw_candidates if free_gb(p) > 0], key=free_gb)
RAW = f"{RAW_ROOT}/seizeit2_raw"
LIB = f"{WORK}/__LIB__"
INDEX = f"{WORK}/index"
FEAT = f"{WORK}/feat"            # feature tables (about 4 GB for 96 patients), kept in the output
OUT = f"{WORK}/results"
CHUNK_GB = max(2.0, min(10.0, 0.4 * free_gb(RAW_ROOT)))
JOBS = min(4, os.cpu_count() or 2)
os.makedirs(LIB, exist_ok=True)
if LIB not in sys.path:
    sys.path.insert(0, LIB)

need = ["pandas<3"] if int(md.version("pandas").split(".")[0]) >= 3 else []
for pkg in ("lightgbm", "pyarrow", "scikit-learn", "scipy"):
    try:
        md.version(pkg)
    except md.PackageNotFoundError:
        need.append(pkg)
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)
print({p: md.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "pyarrow")})
print(f"CPUs {os.cpu_count()}; raw files under {RAW} ({free_gb(RAW_ROOT):.0f} GB free); features in {FEAT}; results in {OUT}")
'''.replace("__LIB__", LIB)

IMPORT = r'''
for m in ("stage5de_engine", "stage4_engine", "feats", "folds"):
    sys.modules.pop(m, None)
import stage4_engine as E
import stage5de_engine as S5
E.configure(INDEX, FEAT)
SUBS = E.patient_set(PATIENT_SET)
print(S5.ENGINE5, "|", E.ENGINE, "|", len(SUBS), "patients")
'''

INDEX_CELL = r'''
# File list and events files from OpenNeuro (a few MB): index/manifest.csv, events_all.csv, runs.csv.
index_info = E.build_index(SUBS)
'''

FETCH_CELL = r'''
# Download each patient's EDF files, build the feature tables, delete the raw files, next chunk. Re-running resumes.
E.fetch_and_build(SUBS, RAW, chunk_gb=CHUNK_GB, workers=16, jobs=JOBS, reuse=REUSE_FEAT)
info, usable = E.integrity(SUBS)
print("integrity:", info)
'''

RUN_D = r"""
# Step 1 discovery on all 96 patients, then Stage 2A (Idea D) for category pair __PAIR__ only.
# The part file results/s5_D_part_*.pkl is joined with the other three parts by S5.combine_d() (done locally).
res = S5.run_de(PATIENT_SET, OUT, smoke=SMOKE, stages="D", pairs=[__IDX__])
print("timing:", {k: round(v / 60, 1) for k, v in res["timing"].items() if k.endswith("_s")}, "min")
"""

RUN_E = r"""
# Step 1 discovery on all 96 patients, then Stage 2B (Idea E). all106 is fitted here for the reference.
res = S5.run_de(PATIENT_SET, OUT, smoke=SMOKE, stages="E")
print("E1:", res["E"]["E1"])
print("E2:", res["E"]["E2"])
"""

SHOW = r"""
tag = "_smoke" if SMOKE else ""
summary = f"{OUT}/s5_ideaE_summary{tag}.md"
if os.path.exists(summary):
    try:
        from IPython.display import Markdown, display
        display(Markdown(open(summary, encoding="utf-8").read()))
    except ImportError:
        print(open(summary, encoding="utf-8").read())
print(sorted(os.listdir(OUT)))
shutil.copytree(INDEX, f"{OUT}/index", dirs_exist_ok=True, ignore=shutil.ignore_patterns("events"))
shutil.make_archive(f"{WORK}/__ZIP__", "zip", OUT)
print(f"Results zipped to {WORK}/__ZIP__.zip: download it from the Output panel.")
"""

AFTER = """
**After the run.** Download the results zip from the Output panel and bring it back to the local Claude Code session.
Idea D is decided only after all four D parts are joined (`combine_d`); Idea E is decided from its own notebook.
The verdicts follow only the bars in `STAGE5DE_SPEC.md`.
"""

PARTS = [  # file, title, run cell, zip
    ("s5_D1_motor.ipynb", "Idea D, part 1 of 4: motor / non-motor", RUN_D.replace("__PAIR__", "motor / non-motor").replace("__IDX__", "0"), "stage5_D1_motor_results"),
    ("s5_D2_vigilance.ipynb", "Idea D, part 2 of 4: asleep / awake", RUN_D.replace("__PAIR__", "asleep / awake").replace("__IDX__", "1"), "stage5_D2_vigilance_results"),
    ("s5_D3_awareness.ipynb", "Idea D, part 3 of 4: FIA / FA", RUN_D.replace("__PAIR__", "FIA / FA").replace("__IDX__", "2"), "stage5_D3_awareness_results"),
    ("s5_D4_lobe.ipynb", "Idea D, part 4 of 4: frontal / temporal", RUN_D.replace("__PAIR__", "frontal / temporal").replace("__IDX__", "3"), "stage5_D4_lobe_results"),
    ("s5_E_oneshot.ipynb", "Idea E: one-shot personalisation", RUN_E, "stage5_E_results"),
]


def build(part_title, run_cell, zipname, projection):
    files = (("folds.py", "src/folds.py"), ("feats.py", "src/feats.py"),
             ("stage4_engine.py", "kaggle/stage4_engine.py"), ("stage5de_engine.py", "kaggle/stage5de_engine.py"))
    lib_cells = [writefile(f"{LIB}/{n}", (ROOT / p).read_text(encoding="utf-8")) for n, p in files]
    title = TITLE.replace("# SeizeIT2 stage 5: Idea D (category feature sets) and Idea E (one-shot personalisation)",
                          f"# SeizeIT2 stage 5 — {part_title}")
    cells = [md(title), md(HOWTO.replace("__PROJECTION__", projection)), code(CONFIG), code(SETUP),
             md("## Code\nThe next four cells write the study code to files (hidden by default; expand to read). "
                "`feats.py` is the unchanged feature pipeline; `stage4_engine.py` holds OpenNeuro access and the stage-4 "
                "event machinery; `stage5de_engine.py` holds Ideas D and E. All five stage-5 notebooks embed identical code."),
             *lib_cells, code(IMPORT),
             md("## 1. File list and seizure index from OpenNeuro"), code(INDEX_CELL),
             md("## 2. Download the signals and build the feature tables"), code(FETCH_CELL),
             md(f"## 3. Run: {part_title}"), code(run_cell),
             md("## 4. Results"), code(SHOW.replace("__ZIP__", zipname)), md(AFTER)]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}


if __name__ == "__main__":
    import sys
    proj = dict(D=sys.argv[1] if len(sys.argv) > 1 else "see the smoke-run projection.",
                E=sys.argv[2] if len(sys.argv) > 2 else "see the smoke-run projection.")
    for fname, title, run, zipname in PARTS:
        nb = build(title, run, zipname, proj["E" if fname.startswith("s5_E") else "D"])
        (OUT / fname).write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", OUT / fname, len(nb["cells"]), "cells")
