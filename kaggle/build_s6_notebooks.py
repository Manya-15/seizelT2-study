"""Build the three self-contained stage-6 notebooks (preliminary GO/NO-GO experiments): no git, no repository at run time.

  s6_R1_operating_point.ipynb   Researcher 1, CPU   Ideas 1, 9, 3, 7, 2
  s6_R2_detector_ideas.ipynb    Researcher 2, GPU   Ideas 5, 6 (+ the Idea 8 blocker)
  s6_R2b_ssl_raw.ipynb          Researcher 2, GPU   Idea 4 pilot (raw-signal SSL encoder)

Each notebook embeds src/folds.py, src/feats.py, kaggle/stage4_engine.py, kaggle/stage6_core.py and its own experiment
module(s) as %%writefile cells, and reads every data file from the OpenNeuro bucket.

usage: python kaggle/build_s6_notebooks.py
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


# ============================================================================ shared cells
HOWTO = """
**How to run (Kaggle).**
1. Create a new notebook, then File → Import Notebook and upload this `.ipynb`.
2. Right panel: **Internet: On** (data comes from OpenNeuro's public bucket; needs a phone-verified account) and
   **Accelerator: __ACCEL__**.
3. Optional dry run first: set `SMOKE = True` and `PATIENT_SET = "pilot"`-style short list in the settings cell. Files
   produced by a smoke run end in `_smoke` and are not results.
4. **Save Version → Save & Run All (Commit)** so it runs unattended.

**Expected time:** __TIME__ These are estimates from the size of the earlier stages, **not measured**: this notebook has
not been run yet.

**What it needs from outside.** Only the OpenNeuro bucket for dataset ds005873. All code is in the hidden cells below.
Raw files are deleted after their features are built. Nothing reads or scores the locked test split sub-097..125:
the code refuses those patients.

**Shared conventions (both researchers).** Same code (`stage6_core.py`), same 96 patients, same 5 fixed patient folds
(seed 20261118), same detector settings, same candidate rule (8 of 10 s, merge < 90 s, split at 300 s), same event
tolerances (30 s before, 60 s after onset/offset). Result files are named `s6_{R1|R2|R2b}_*`; checkpoints
`s6_R2_idea6_{loss}_fold{k}.pt` and `s6_R2b_idea4_{variant}_fold{k}.pt`. Both researcher notebooks print
`fingerprint(all)`, a hash of the LightGBM-all out-of-fold scores: the two values must match (if they do not, the
sessions differ in code or library versions, and the report says so).
"""

SETUP = r'''
# Paths and packages. Safe to re-run.
import os, sys, shutil, subprocess, importlib.metadata as md, random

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
CTX = f"{RAW_ROOT}/seizeit2_ctx"       # per-patient context-feature cache (float32, about 8 GB for 96 patients)
R64 = f"{RAW_ROOT}/seizeit2_r64"       # 64 Hz raw-signal files (Idea 4 only, about 12 GB)
LIB = f"{WORK}/__LIB__"
INDEX = f"{WORK}/index"
FEAT = f"{RAW_ROOT}/feat"              # feature tables (about 4 GB); kept out of the output folder
OUT = f"{WORK}/results"
CHUNK_GB = max(2.0, min(10.0, 0.3 * free_gb(RAW_ROOT)))
JOBS = min(4, os.cpu_count() or 2)
for d in (LIB, OUT, FEAT):
    os.makedirs(d, exist_ok=True)
if LIB not in sys.path:
    sys.path.insert(0, LIB)

need = ["pandas<3"] if int(md.version("pandas").split(".")[0]) >= 3 else []
for pkg in ("lightgbm", "pyarrow", "scikit-learn", "scipy", "matplotlib"):
    try:
        md.version(pkg)
    except md.PackageNotFoundError:
        need.append(pkg)
if need:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *need], check=True)

import numpy as np
random.seed(20261118); np.random.seed(20261118)
print({p: md.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "pyarrow")})
print(f"CPUs {os.cpu_count()}; scratch {RAW_ROOT} ({free_gb(RAW_ROOT):.0f} GB free); results in {OUT}")
'''.replace("__LIB__", LIB)

GPU_CHECK = r'''
# What accelerator does this session really have? (Never assume two GPUs.)
import subprocess, json
try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"],
                         capture_output=True, text=True, timeout=30).stdout or "nvidia-smi: no output")
except Exception as e:
    print("nvidia-smi not available:", e)
try:
    import torch
    print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count(),
          [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
    torch.manual_seed(20261118)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
except ImportError:
    print("torch is not installed in this image")
__GPU_NOTE__
'''

IMPORT = r'''
for m in ("stage6_ssl", "stage6_r2", "stage6_r1", "stage6_core", "stage4_engine", "feats", "folds"):
    sys.modules.pop(m, None)
import stage4_engine as E
E.configure(INDEX, FEAT)
import stage6_core as C
__IMPORTS__
SUBS = E.patient_set(PATIENT_SET)
C.guard(SUBS)
print(C.CORE, "|", E.ENGINE, "|", len(SUBS), "patients")
'''

INDEX_CELL = r'''
# File list and events files from OpenNeuro (a few MB): index/manifest.csv, events_all.csv, runs.csv.
index_info = E.build_index(SUBS)
ev = E.events_table()
'''

FETCH_CELL = r'''
# Download each patient's EDF files, build the feature tables with the unchanged feats.py, delete the raw files.
# Re-running resumes. With REUSE_FEAT set, existing tables are copied instead of rebuilt.
import time as _t
_t0 = _t.time()
E.fetch_and_build(SUBS, RAW, chunk_gb=CHUNK_GB, workers=16, jobs=JOBS, reuse=REUSE_FEAT)
info, usable = E.integrity(SUBS)
C.TIMES["fetch_and_build"] = _t.time() - _t0
print("integrity:", info)
'''

SHOW = r'''
import glob
tag = "_smoke" if SMOKE else ""
rep = f"{OUT}/s6___WHO___decisions{tag}.md"
if os.path.exists(rep):
    try:
        from IPython.display import Markdown, display
        display(Markdown(open(rep, encoding="utf-8").read()))
    except ImportError:
        print(open(rep, encoding="utf-8").read())
print(sorted(os.listdir(OUT)))
shutil.make_archive(f"{WORK}/s6___WHO___results", "zip", OUT)
print(f"Results zipped to {WORK}/s6___WHO___results.zip: download it from the Output panel.")
'''

AFTER = """
**After the run.** Download `s6___WHO___results.zip` and give it to the local session; `kaggle/s6_consolidate.py`
merges both researchers' zips into `STAGE6_PRELIM_REPORT.md`. Every decision above follows only the rule printed next
to it, fixed before the run (see `STAGE6_PRELIM_PLAN.md`). A notebook that stops with an error records it in the JSON
and still writes the other ideas' results.
"""


def cfg_cell(extra=""):
    return r'''
# ---- Settings ---------------------------------------------------------------------------------------------
PATIENT_SET = "all96"   # The pre-registered set: all 96 training patients. Dry run only: an explicit short list,
                        # e.g. "sub-002,sub-004,sub-013,sub-014,sub-016,sub-035,sub-036,sub-037,sub-039,sub-041" with
                        # SMOKE = True. The locked test split (sub-097..125) is refused.
SMOKE = False           # True: fewer bootstrap draws / epochs / repetitions. Files end in _smoke; they are not results.
REUSE_FEAT = None       # Folder of feature tables from an earlier run attached as a Kaggle dataset
                        # (e.g. "/kaggle/input/<dataset-name>/feat"); those patients are not downloaded again.
''' + extra


# ============================================================================ R1
R1_TITLE = """
# SeizeIT2 stage 6 · Researcher 1 · operating-point ideas (1, 9, 3, 7, 2)

Preliminary GO / NO-GO experiments for the research ideas of the doc *SeizeIT2 Research Direction* that keep the
detector fixed and study **where to put the threshold** and **how firm earlier conclusions are**. All on the 96
training patients with held-out-patient folds; LightGBM detectors `all`, `eeg`, `ecg` exactly as in stages 3-5.

| Idea | What is tested here | Pre-registered decision (full rule in the code cell `RULES`) |
| --- | --- | --- |
| **1** label-free per-patient alarm budget | E5 planted gate (simulator) · E1 burden audit · E2 compliance and E3 sensitivity vs B0-B5 · E4 per-day stationarity + online update · E6 eeg / ecg detectors · ablations (shape per patient, Poisson rate, trimming, state-conditioned rate, T_c 6/12/48 h, base level 50/200 per day) | GO if gate and C1-C4 pass |
| **9** budget-matched post-processing | extremal index of false alarms · 6 post-processors (8/10, 5/10, firing power 15/30, cumulative mean, 5-min and 30-min refractory) at matched budget vs a fixed 0.5 threshold | GO if false alarms cluster and a refractory rule gains ≥ 0.03 |
| **3** suitability from day 1 | ridge on 5 label-free day-1 predictors → realised sensitivity under Idea 1, leave-one-out c-index | GO if c ≥ 0.65, lower bound > 0.5 |
| **7** latency by modality | latency frontier and paired median differences at B0 budgets 6 and 24 | GO if a pair differs ≥ 5 s at both levels |
| **2** conclusion fragility | reversal probability of 4 earlier comparisons under random / selected cohorts, 2 seeds, 2 fold splits | GO if reversal ≥ 0.20 and cohort SD ≥ 2 × seed/split SD |

**Leakage rules.** A held-out patient's threshold uses only other folds' patients' labels (B0, B1s, B4, the shape and
priors of Idea 1) or that patient's own unlabelled first `T_c` hours (Idea 1, B2, B3). B5 (labelled oracle) is an upper
bound only. Idea 2 reproduces the earlier stages' in-sample pooled evaluation on purpose (it re-examines their claims).

**Not in this notebook:** Idea 1 E6-scalp (needs another dataset), E8 locked-set confirmation (never run in a
preliminary study), Ideas 4/5/6/8 (Researcher 2).
"""

R1_RUN = r'''
# Runs every idea in RUN_IDEAS; an idea that fails is recorded and the others continue.
R, REC = R1.run_r1(PATIENT_SET, OUT, ev, CTX, ideas=RUN_IDEAS, smoke=SMOKE)
print("fingerprint(all):", R["fingerprint_all"])
print({k: (v.get("decision") if isinstance(v, dict) else None) for k, v in R["results"].items()})
print("errors:", {k: v.strip().splitlines()[-1] for k, v in R["errors"].items()})
print("runtime %.0f min, peak RAM %.1f GB" % (R["runtime_min"], R["peak_rss_gb"]))
'''

R1_PLOTS = r'''
# Figures (saved as s6_R1_fig_*.png). Each figure is skipped with a message if its idea did not run.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display
res = R["results"]
figs = []

def save(fig, name):
    p = f"{OUT}/s6_R1_fig_{name}.png"
    fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig); figs.append(p)

try:   # Idea 1: per-patient false-alarm rate, B0 vs EVT, k = 6 and 24
    r1 = res["Idea 1"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, k in zip(ax, ("6.0", "24.0")):
        b0 = np.array(r1["E1_burden"]["all"][k]["rates_heldout"])
        evt = np.array([x["rate"] for x in r1["per_patient"]["EVT@0.1"][k]])
        bins = np.logspace(-1, 3, 40)
        a.hist(np.clip(b0, 0.1, None), bins, alpha=0.6, label="B0 pooled cutoff (whole record)")
        a.hist(np.clip(evt, 0.1, None), bins, alpha=0.6, label="EVT label-free (after day 1)")
        a.axvline(float(k), color="k", ls="--", label=f"budget k = {k}")
        a.set_xscale("log"); a.set_xlabel("false alarms per 24 h (per patient)"); a.set_ylabel("patients"); a.legend(fontsize=7)
    save(fig, "idea1_rates")
    fig, ax = plt.subplots(figsize=(7, 4))
    ks = list(C.FA_K)
    for m in ("EVT@0.1", "EVT@0.2", "EVT+online@0.1", "B0", "B1s", "B2", "B3", "B4@0.1"):
        if m in r1["E2_E3"]:
            ax.plot(ks, [r1["E2_E3"][m][str(k)]["comp_raw"] for k in ks], "o-", label=m)
    ax.axhline(0.9, color="k", ls=":"); ax.set_xscale("log"); ax.set_xlabel("budget k (false alarms / 24 h)")
    ax.set_ylabel("share of patients within budget"); ax.legend(fontsize=7)
    save(fig, "idea1_compliance")
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, v in r1["E4_per_day"].items():
        for k, rows in v.items():
            ax.plot([x["day"] for x in rows], [x["comp"] for x in rows], "o-", label=f"{m} k={k}")
    ax.set_xlabel("day after calibration"); ax.set_ylabel("share within budget that day"); ax.legend(fontsize=7)
    save(fig, "idea1_per_day")
except Exception as e:
    print("Idea 1 figures skipped:", repr(e))
try:   # Idea 9: extremal index per patient
    th = [v for v in res["Idea 9"]["extremal_index"]["24.0"]["per_patient"].values() if v == v]
    fig, ax = plt.subplots(figsize=(6, 3.5)); ax.hist(th, 20)
    ax.set_xlabel("extremal index of false alarms (k = 24, B0)"); ax.set_ylabel("patients")
    save(fig, "idea9_extremal_index")
except Exception as e:
    print("Idea 9 figure skipped:", repr(e))
try:   # Idea 7: latency frontier
    fr = res["Idea 7"]["frontier"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for a, k in zip(ax, ("6.0", "24.0")):
        for d, v in fr[k].items():
            xs = [0, 10, 20, 30, 60, 120]
            a.plot(xs, [v[str(x)] for x in xs], "o-", label=d)
        a.set_title(f"k = {k}"); a.set_xlabel("latency L (s)"); a.set_ylabel("share of seizures detected within L"); a.legend()
    save(fig, "idea7_frontier")
except Exception as e:
    print("Idea 7 figure skipped:", repr(e))
try:   # Idea 2: cohort spread vs seed / split spread
    r2 = res["Idea 2"]
    names = list(r2["full96"])
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, n in enumerate(names):
        c = r2["cohorts"]["random25"][n]
        ax.plot([i, i], [c["q05"], c["q95"]], lw=6, alpha=0.4, color="C0")
        ax.plot(i, r2["full96"][n], "ko")
        ax.plot([i + 0.15] * len(r2["seeds"][n]["values"]), r2["seeds"][n]["values"], "s", color="C1")
        ax.plot([i + 0.3] * len(r2["splits"][n]["values"]), r2["splits"][n]["values"], "^", color="C2")
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(len(names))); ax.set_xticklabels([n.split(":")[0] for n in names], fontsize=7)
    ax.set_ylabel("sensitivity difference"); ax.set_title("bar: 5-95 % of random 25-patient cohorts; dot: all 96; squares: seeds; triangles: splits")
    save(fig, "idea2_fragility")
except Exception as e:
    print("Idea 2 figure skipped:", repr(e))
for p in figs:
    display(Image(p))
'''

# ============================================================================ R2
R2_TITLE = """
# SeizeIT2 stage 6 · Researcher 2 · detector ideas (5, 6; 8 documented)

Preliminary GO / NO-GO experiments for the ideas that **change the detector**. Same 96 training patients, same folds,
same LightGBM baseline and the same event evaluation as Researcher 1 (stages 3-5: out-of-fold scores, pooled cutoff
at k false candidates per 24 h, patient bootstrap).

| Idea | What is tested here | Pre-registered decision (full rule in `RULES`) |
| --- | --- | --- |
| **5** missing-modality robustness | modality-dropout augmentation (ECG 0.25, motion 0.25, EEG channel 1 0.15, none 0.35) vs the unchanged detector and vs detectors retrained without the missing block ("routing"), under 5 test scenarios | GO if no cost when nothing is missing and ≥ +0.05 in 2 scenarios, not worse than routing |
| **6** budget-aware (top-push) loss | MLP 69-256-256-1 with BCE vs BCE + λ·top-push (λ 0.5, 2; q 0.01), sensitivity q 0.002 / 0.05; LightGBM as reference; AMP on GPU; inference time | GO if ≥ +0.03 over BCE (lower bound > 0) and within 0.02 of LightGBM |
| **8** one-shot template | not run: blocker documented (needs untouched patients) | NO-GO (blocked) |

**Imbalance.** Training rows are all seizure seconds plus 4 % of seconds outside the near-seizure zone, seizure seconds
weighted min(1, 60 s / duration), exactly as the baseline. The same rows train every model.
"""

R2_RUN = r'''
R, REC = R2.run_r2(PATIENT_SET, OUT, ev, CTX, ideas=RUN_IDEAS, smoke=SMOKE)
print("fingerprint(all):", R["fingerprint_all"], "(compare with Researcher 1)")
print({k: v["decision"] for k, v in R["results"].items()})
print("errors:", {k: v.strip().splitlines()[-1] for k, v in R["errors"].items()})
print("runtime %.0f min, peak RAM %.1f GB" % (R["runtime_min"], R["peak_rss_gb"]))
'''

R2_PLOTS = r'''
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display
res = R["results"]
figs = []

def save(fig, name):
    p = f"{OUT}/s6_R2_fig_{name}.png"
    fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig); figs.append(p)

try:   # Idea 5: sensitivity per scenario
    s = res["Idea 5"]["eval"]["sens"]
    sc = list(R2.SCENARIOS)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, k in zip(ax, ("6.0", "24.0")):
        x = np.arange(len(sc))
        for j, (pre, lab) in enumerate((("base", "unchanged"), ("aug", "dropout-augmented"), ("route", "retrained (routing)"))):
            v = [s[k].get(f"{pre}_{n}_all", np.nan) for n in sc]
            a.bar(x + (j - 1) * 0.27, v, 0.27, label=lab)
        a.set_xticks(x); a.set_xticklabels(sc, rotation=20); a.set_ylabel(f"event sensitivity @ {k}/24h"); a.legend(fontsize=7)
    save(fig, "idea5_scenarios")
except Exception as e:
    print("Idea 5 figure skipped:", repr(e))
try:   # Idea 6: training loss and sensitivity
    r6 = res["Idea 6"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, v in r6["train"].items():
        if name.endswith("fold0"):
            ax[0].plot(v["loss"], label=name)
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("training loss (fold 0)"); ax[0].legend(fontsize=7)
    keys = list(r6["eval"]["sens"]["24.0"])
    ax[1].bar(range(len(keys)), [r6["eval"]["sens"]["24.0"][k] for k in keys])
    ax[1].set_xticks(range(len(keys))); ax[1].set_xticklabels(keys, rotation=30, fontsize=7); ax[1].set_ylabel("Se @ 24/24h")
    save(fig, "idea6")
except Exception as e:
    print("Idea 6 figure skipped:", repr(e))
for p in figs:
    display(Image(p))
'''

# ============================================================================ R2b
R2B_TITLE = """
# SeizeIT2 stage 6 · Researcher 2 (second session) · Idea 4 pilot: self-supervised raw-signal encoder

Does cross-modal self-supervised pretraining (EEG ↔ ECG, CLIP-style InfoNCE) on **raw signals** give a detector that
beats a scratch-trained network and comes close to the LightGBM feature detector? Pilot on one held-out fold
(`PILOT_FOLDS`, default fold 0, about 19 patients); pretraining and supervised training use only the other folds.

| Variant | Encoders | Training |
| --- | --- | --- |
| A scratch | random init | supervised, all weights |
| B linear probe | SSL-pretrained, frozen | head only |
| C fine-tune | SSL-pretrained | all weights (encoders at lr / 10) |
| LightGBM all / eeg | 66 / 45 context features | same training patients |

**Preprocessing (literature-aligned, see the module docstring).** Zero-phase 4th-order Butterworth (EEG 0.5 Hz
high-pass, 60 Hz low-pass, 50 Hz band-stop; ECG 0.5-40 Hz), 256 → 64 Hz, fixed scaling. Each 10-s window covers
[t-8, t+2) s of row t: aligned to the feature table's 2-s window, so the network and LightGBM see the same future
(1-2 s). Zero-phase filtering adds a few seconds of look-ahead inside the window's edge effects; a causal variant is
a planned check if Idea 4 is GO.

**Decision (pre-registered):** GO if C − A ≥ +0.05 with lower bound > 0 at 24 false / 24 h and C − LightGBM-all ≥ −0.02;
CONDITIONAL GO if C − A ≥ +0.03 and C ≥ LightGBM-eeg (then run all five folds); NO-GO otherwise. With one fold the
interval is wide: a CONDITIONAL GO is the most a pilot can usually show.
"""

R2B_FETCH = r'''
# Download each patient's EDF files; build feature tables (for the LightGBM comparators) and the 64 Hz signal files
# from the same download; delete the raw files. Patients with existing tables only download EEG and ECG.
import time as _t
_t0 = _t.time()
SS.fetch_build_ssl(SUBS, RAW, R64, chunk_gb=CHUNK_GB, workers=16, jobs=JOBS, reuse=REUSE_FEAT)
info, usable = E.integrity(SUBS)
C.TIMES["fetch_and_build"] = _t.time() - _t0
print("integrity:", info, "| 64 Hz files:", len([f for f in os.listdir(R64) if f.endswith(".json")]))
'''

R2B_RUN = r'''
R, REC = SS.run_ssl(PATIENT_SET, OUT, ev, R64, pilot_folds=PILOT_FOLDS, smoke=SMOKE)
print(R["results"].get("decision"))
print("runtime %.0f min, peak RAM %.1f GB" % (R["runtime_min"], R["peak_rss_gb"]))
'''

R2B_PLOTS = r'''
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display
figs = []
try:
    h = [v for k, v in R["results"].items() if k.endswith("_train")][0]["hist"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h["ssl"]); ax[0].set_xlabel("step / 50"); ax[0].set_ylabel("InfoNCE loss (pretraining)")
    for n in ("A_scratch", "B_probe", "C_finetune"):
        ax[1].plot(h[n], "o-", label=n)
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("weighted BCE"); ax[1].legend()
    p = f"{OUT}/s6_R2b_fig_training.png"; fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig); figs.append(p)
    s = R["results"]["eval"]["sens"]
    fig, ax = plt.subplots(figsize=(7, 4))
    keys = list(s["24.0"]); x = np.arange(len(keys))
    ax.bar(x - 0.2, [s["6.0"][k] for k in keys], 0.4, label="6 / 24 h"); ax.bar(x + 0.2, [s["24.0"][k] for k in keys], 0.4, label="24 / 24 h")
    ax.set_xticks(x); ax.set_xticklabels(keys, rotation=20); ax.set_ylabel("event sensitivity (pilot fold)"); ax.legend()
    p = f"{OUT}/s6_R2b_fig_sensitivity.png"; fig.tight_layout(); fig.savefig(p, dpi=120); plt.close(fig); figs.append(p)
except Exception as e:
    print("figures skipped:", repr(e))
for p in figs:
    display(Image(p))
'''

LIB_FILES = {"folds.py": "src/folds.py", "feats.py": "src/feats.py", "stage4_engine.py": "kaggle/stage4_engine.py",
             "stage6_core.py": "kaggle/stage6_core.py", "stage6_r1.py": "kaggle/stage6_r1.py",
             "stage6_r2.py": "kaggle/stage6_r2.py", "stage6_ssl.py": "kaggle/stage6_ssl.py"}

NOTEBOOKS = [
    dict(file="s6_R1_operating_point.ipynb", who="R1", title=R1_TITLE, accel="None (CPU). A GPU session also works; no GPU is used",
         time="feature build about 45-60 min, experiments about 4-7 h (Idea 2's four refits are the largest part; "
              "set RUN_IDEAS to split the work across two sessions if needed, e.g. ['1','9','3','7'] then ['2']).",
         libs=["folds.py", "feats.py", "stage4_engine.py", "stage6_core.py", "stage6_r1.py"],
         imports="import stage6_r1 as R1\nprint(R1.ENGINE_R1)",
         extra='RUN_IDEAS = ["1", "9", "3", "7", "2"]   # Idea 3 needs Idea 1; Idea 9 and 7 reuse its candidates if present\n',
         gpu_note='print("Researcher 1 uses the CPU only (LightGBM, numpy, scipy).")',
         fetch=FETCH_CELL, run=R1_RUN, plots=R1_PLOTS),
    dict(file="s6_R2_detector_ideas.ipynb", who="R2", title=R2_TITLE, accel="GPU T4 x2 (Idea 6 uses one GPU; Idea 5 is CPU)",
         time="feature build about 45-60 min, Idea 5 about 1.5-2.5 h (25 extra LightGBM fits, 14 scoring passes), "
              "Idea 6 about 0.5-1 h on one T4.",
         libs=["folds.py", "feats.py", "stage4_engine.py", "stage6_core.py", "stage6_r2.py"],
         imports="import stage6_r2 as R2\nprint(R2.ENGINE_R2)",
         extra='RUN_IDEAS = ["5", "6", "8"]\n',
         gpu_note='print("Idea 6 trains on one GPU if CUDA is available, otherwise on the CPU (slower, same code).")',
         fetch=FETCH_CELL, run=R2_RUN, plots=R2_PLOTS),
    dict(file="s6_R2b_ssl_raw.ipynb", who="R2b", title=R2B_TITLE, accel="GPU T4 x2 (DataParallel only if 2 GPUs are found)",
         time="download + feature and 64 Hz build about 1-1.5 h, pretraining + 3 supervised variants about 1-2 h per pilot "
              "fold on a T4, scoring the held-out fold about 10-20 min.",
         libs=["folds.py", "feats.py", "stage4_engine.py", "stage6_core.py", "stage6_r2.py", "stage6_ssl.py"],
         imports="import stage6_r2 as R2\nimport stage6_ssl as SS\nprint(SS.ENGINE_SSL)",
         extra='PILOT_FOLDS = [0]      # held-out fold(s) of the pilot; [0, 1, 2, 3, 4] = full cross-validation (5x longer)\n',
         gpu_note='print("Idea 4 needs a GPU for a practical run time; on CPU use SMOKE = True only.")',
         fetch=R2B_FETCH, run=R2B_RUN, plots=R2B_PLOTS),
]


def build(nb):
    who = nb["who"]
    lib_cells = [writefile(f"{LIB}/{n}", (ROOT / LIB_FILES[n]).read_text(encoding="utf-8")) for n in nb["libs"]]
    cells = [md(nb["title"]), md(HOWTO.replace("__ACCEL__", nb["accel"]).replace("__TIME__", nb["time"])),
             code(cfg_cell(nb["extra"])), code(SETUP),
             md("## 0. Accelerator check"), code(GPU_CHECK.replace("__GPU_NOTE__", nb["gpu_note"])),
             md("## Code\nThe next cells write the study code to files (hidden by default; expand to read). `feats.py` is "
                "the unchanged feature pipeline; `stage4_engine.py` holds OpenNeuro access and the event machinery; "
                "`stage6_core.py` is shared by every stage-6 notebook; the `stage6_*` module after it holds this "
                "notebook's experiments and their decision rules (`RULES`)."),
             *lib_cells, code(IMPORT.replace("__IMPORTS__", nb["imports"])),
             md("## 1. File list and seizure index from OpenNeuro"), code(INDEX_CELL),
             md("## 2. Download the signals and build the inputs"), code(nb["fetch"]),
             md("## 3. Run the experiments"), code(nb["run"]),
             md("## 4. Figures"), code(nb["plots"]),
             md("## 5. GO / NO-GO report and results zip"), code(SHOW.replace("__WHO__", who)),
             md(AFTER.replace("__WHO__", who))]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}


if __name__ == "__main__":
    for nb in NOTEBOOKS:
        d = build(nb)
        (OUT / nb["file"]).write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", OUT / nb["file"], len(d["cells"]), "cells")
