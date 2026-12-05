# Handover: run stage 2 locally with Claude Code

Written 19 Nov 2026 for a Claude Code session running on Manya's Windows machine. That session
continues the work from here. The cloud session that wrote this could not reach OpenNeuro, so
everything that needs the data happens locally.

## 1. Where things stand

- **Pilot (18-19 Nov):** P1 and P2 failed their kill tests on 25 patients. See [REPORT.md](REPORT.md) and [README.md](README.md).
- **Review (19 Nov):** two weaknesses could have hidden a real P1 effect.
  - When a seizure follows a recent one, P1's "before" window sits inside the previous seizure's
    aftermath. That reverses the comparison: post hoc, AUROC 0.41 for those candidates, 0.59 for clean
    ones, 0.70 for focal impaired awareness seizures with clean baselines.
  - P1's gradient-boosting second stage overfits: it loses to the raw detector score.
- **Stage 2 is pre-registered** in [STAGE2_SPEC.md](STAGE2_SPEC.md): one cheap test per open
  question for P1-P5 on the same 25 patients. Each test has a fixed pass bar and a rule for whether
  a full 96-patient run is worth it. Do not change bars, features, windows or models after seeing
  results; anything added later is labelled post hoc.
- **Done and pushed to `main`:**
  - the protocol;
  - literature points in [LITERATURE_NOTES.md](LITERATURE_NOTES.md);
  - annotation-only checks in [results/s2_annot.md](results/s2_annot.md);
  - test code `scripts/s2_p1.py`, `s2_p2.py`, `s2_shortcuts.py`, `s2_r0_check.py`, smoke-tested
    on synthetic tables only.
- **Done locally (19-20 Nov):** download, feature rebuild, R0 (reproduced exactly), T1-T4, T6, T7,
  [results/s2_summary.md](results/s2_summary.md), [DECISIONS.md](DECISIONS.md). Sections 3-8 below are
  kept as the record of how that was run.
- **Stage 3 (26 Nov):** three new-model ideas tested offline, all dropped; two post-hoc hypotheses
  (heart rate leads at low false-alarm rates; label-free change detection complements supervised
  detection) await confirmation on the 71 other training patients. See
  [STAGE3_SPEC.md](STAGE3_SPEC.md) and the stage-3 section of [DECISIONS.md](DECISIONS.md).
- **Stage 4 (4 Dec):** pre-registered in [STAGE4_SPEC.md](STAGE4_SPEC.md); two Kaggle notebooks in `kaggle/` test H1, H2
  and Ideas A, B on the 71 unseen training patients, reading the data directly from OpenNeuro. Run 4 Dec: all four
  fail ([results/s4_summary.md](results/s4_summary.md)).
- **Stage 5 (4-5 Dec):** the user's gated expert network (Idea C), pre-registered in [STAGE5_SPEC.md](STAGE5_SPEC.md)
  and run on Kaggle on all 96 training patients. C1 (similar patients transfer better) and C2 (the network beats the
  pooled detector) both fail; Idea C is dropped ([results/s5_summary.md](results/s5_summary.md)).
- **Stage 5, Ideas D and E (5 Dec):** frozen with the co-author in [STAGE5DE_SPEC.md](STAGE5DE_SPEC.md); code in
  `kaggle/stage5de_engine.py`, five notebooks from `kaggle/build_s5_notebook.py`. Idea E ran on Kaggle and fails
  (E1 -0.016, E2 +0.017); Idea D's four notebooks await their run. See [results/s5DE_summary.md](results/s5DE_summary.md).
- **Not done:** T8 and the P4 reproduction (need Manya's CHB-MIT paths); the P5 full run (needs Manya's
  go for 82.7 GB more download and a stage-3 protocol first). See DECISIONS.md, "What to do next".

## 2. Rules (from PILOT_SPEC.md and STAGE2_SPEC.md)

1. The test split sub-097..125 is locked: no signals, no models, no scoring.
2. Evaluate by held-out patient with `src/folds.py`; uncertainty by resampling patients; seed 20261118.
3. No window, sequence or history sum crosses a run boundary, except in a run explicitly named zero-gap.
4. Report what you measured. A null is a valid result. Do not tune until something passes.
5. Work and push on `main` only. No new branches.
6. Machine limits: 4 cores, 7.7 GB RAM, no usable GPU. Use at most 3 worker processes and stay under
   about 2.5 GB RAM per process. Run long jobs in the background and poll their logs.
7. The shell is Windows PowerShell 5.1, which has no `&&`: put commands on separate lines. Windows
   limits paths to 260 characters, so keep the clone path short (the downloader already shortens
   file names).

## 3. Setup (PowerShell)

```powershell
cd "F:\ACADEMIC RESEARCH PAPERS\SEIZEL_STUDY"
git clone https://github.com/Manya-15/seizelT2-study.git
cd seizelT2-study
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install numpy scipy "pandas<3" pyarrow scikit-learn lightgbm pyedflib matplotlib joblib
```

The loose `scripts`, `src`, `data`, `manifest` folders and the `.md` files directly under
`SEIZEL_STUDY` are copies the cloud session placed there. The clone replaces them, and they can be deleted.
Keep `pandas<3`: the pilot code was written for pandas 2.

## 4. Download the pilot subset (12.1 GB, 771 files)

```powershell
.venv\Scripts\python scripts\download.py manifest\manifest.csv data\raw "(\.edf|_events\.tsv)$" --subjects sub-087,sub-035,sub-047,sub-060,sub-039,sub-056,sub-055,sub-059,sub-042,sub-077,sub-002,sub-079,sub-051,sub-004,sub-067,sub-064,sub-036,sub-090,sub-091,sub-013,sub-037,sub-041,sub-053,sub-014,sub-016
```

Re-running it skips complete files. Check afterwards: 608 EDF files and 163 events files under
`data\raw`, with no `.part` files left.

## 5. Build the features

```powershell
.venv\Scripts\python scripts\build_feats.py --all --jobs 3
```

The pilot logged about 1-1.5 s of compute per recorded hour per process. For 1,117 hours over 3
workers, expect about 10-20 minutes. Check `data\feat\_log.csv` for errors: every run must have a
line, and the `error` column should be empty apart from the known missing-signal notes.

## 6. R0: reproduce the pilot before any new test

The pilot scripts write to fixed paths in `results\`, so move their new outputs aside and restore the
committed pilot files:

```powershell
.venv\Scripts\python scripts\run_p1.py
.venv\Scripts\python scripts\run_p2phys.py
New-Item -ItemType Directory -Force results\r0 | Out-Null
Move-Item -Force results\p1.json, results\p1_cands.csv, results\p2phys.json results\r0\
git checkout -- results/p1.json results/p1_cands.csv results/p2phys.json
.venv\Scripts\python scripts\s2_r0_check.py
```

`results\s2_r0.md` says whether the rebuild reproduces the pilot (candidate counts identical; AUROC
and gains within 0.02). If it does not, continue anyway, and state the difference in the summary
(STAGE2_SPEC.md says so). Small LightGBM or library-version differences are the likely cause.

## 7. Run the stage-2 tests

```powershell
.venv\Scripts\python scripts\s2_p1.py --cands results\r0\p1_cands.csv
.venv\Scripts\python scripts\s2_p2.py
.venv\Scripts\python scripts\s2_shortcuts.py
```

| Script | Tests | Main output | Pass fields |
| --- | --- | --- | --- |
| `s2_p1.py` | T1 clean-baseline postictal test, T2 false-alarm value, T3 heart rate / motion on missed seizures | `results\s2_p1.json` | `t1_primary.pass`, `t1_secondary["focal impaired awareness"].passes_primary_bar`, `t2.pass`, `t3.pass` |
| `s2_p2.py` | T4 patient-normalised and short-horizon physiology | `results\s2_p2.json` | `sets.norm.pass`, `sets.short.pass`, `pass_any` |
| `s2_shortcuts.py` | T6 standard protocol vs controls, T7 detection leakage | `results\s2_shortcuts.json` | `t6.p5_premise.pass`, `t6.p3_premise.pass`, `t7.pass` |

`s2_p2.py` runs 20 circular shifts for each of two feature sets and is the slowest; run it in the
background and poll. If a script crashes, fix the bug, note the fix in the commit message and rerun.
Never change a bar or a feature list to make a test pass.

## 8. Decide and write up

Apply the decision rules in STAGE2_SPEC.md mechanically:

| Proposal | Full 96-patient run if |
| --- | --- |
| P1 | T1 passes; or T1's focal-impaired-awareness result passes the same bar AND T2 passes. Only T3 passes: reframe P1 around an ECG-led seizure state. Otherwise shelve P1. |
| P2 | T4 passes for either feature set. Otherwise close P2 as a modelling paper and move its events-only findings into P5. |
| P3 | P2's full run is triggered AND the P3 premise passes. |
| P4 | T7 passes or T8 confirms the CHB-MIT budget. |
| P5 | The P5 premise passes (a, b and c in T6). |

Then:

1. Write `results\s2_summary.md`: one table of every test against its bar (number, interval, pass or
   fail), the R0 verdict, and anything post hoc clearly labelled.
2. Write `DECISIONS.md`: one row per proposal with go / no-go for a full run, the reason in one line,
   and what the full run would cost (about 85 GB more download for all 96 training patients). Then
   say what to do next.
3. Update the stage-2 status table in `README.md`.
4. Commit and push to `main` after each step that produces results, so the GitHub repo stays current.
   Raw signals and feature tables stay out of git (`.gitignore` already excludes them).

## 9. Deferred, needs Manya

- **T8 (CHB-MIT event budget) and the P4 reproduction** need the local CHB-MIT and Siena folders and
  the notebooks from the handoff (`final/`, `CHB-MIT DB timestamp.csv`). Their paths are not known
  yet: ask for them.
- **A full 96-patient run** (about 85 GB more) only goes ahead for a proposal whose decision row says so.

## 10. Context outside this repo

- The proposals document (P1-P5, 17 Nov) and two research reports live in claude.ai (project "EEG").
  `LITERATURE_NOTES.md` carries the points the tests need. Ask Manya if more is needed.
- Day-1 facts about the dataset (timestamps anonymised, `channels` empty, 883 seizures, 256 Hz) are in
  PILOT_SPEC.md.
