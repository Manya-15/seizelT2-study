# SeizeIT2 stage 4: confirmation on unseen patients (protocol)

Written 4 Dec 2026, before any stage-4 data was downloaded or any stage-4 test was run. The bars,
features, windows, models and decision rules below are fixed; anything added after seeing results is
labelled post hoc. Runs on Kaggle (or Colab), with data read directly from the OpenNeuro bucket.

## Why stage 4

Stage 3 ([STAGE3_SPEC.md](STAGE3_SPEC.md), [results/s3_summary.md](results/s3_summary.md)) dropped its
three ideas but left two post-hoc hypotheses, H1 and H2, seen on the 25 pilot patients. Two earlier
model ideas from 20 Nov (A and B) were never tested. Stage 4 tests all four on patients that no
earlier stage has touched.

## Patients

- **Primary set (`unseen71`):** the 71 training-split patients that are not in the 25-patient pilot
  (sub-001..096 minus the pilot list in `src/s4lib.py`). They hold 322 seizures and 7,598 h; 82.7 GB
  of EDF and events files.
- The test split (sub-097..125) stays locked.
- Folds: the fixed patient folds of `src/folds.py` (15 / 13 / 15 / 15 / 13 patients). Uncertainty
  comes from resampling patients (2,000 draws), seed 20261118.
- Another patient set can be chosen in the notebooks (`all96`, `pilot25`), but only `unseen71`
  counts as confirmation of H1 and H2.

## Data and features

- **Download.** Each patient's EDF and events files come from
  `https://s3.amazonaws.com/openneuro.org/ds005873/` (the repository's `manifest/manifest.csv`), in
  chunks of at most about 10 GB. They are deleted once that chunk's features are built.
- **Features.** Built with the unchanged `src/feats.py` (`feats.build_patient`) into the same
  per-second (Table A) and per-minute (Table B) tables as the pilot. They are read with
  `scripts/run_p1.py: load()`.
- **Integrity check, before any test.** Every patient in the set has both tables, and the build log
  has no run errors. A patient missing either is reported and left out; nothing else changes.
- **Shared machinery** (`src/s4lib.py`), identical to stage 3:
  - the per-second LightGBM detector settings, training sample and weights;
  - candidate rule;
  - the permissive candidate list at 100 false candidates per 24 h;
  - event sensitivity at 6 / 12 / 24 / 50 false alarms per 24 h;
  - seizure groups;
  - the patient bootstrap.

## Notebook 1: H1 and H2, the heart-rate-led hybrid (`scripts/s4_hybrid.py`)

Detectors, out of fold:
- `eeg`, `ecg`, `all`: the stage-3 per-second LightGBM detectors on the EEG, heart-rate and all
  blocks.
- `SH`: the stage-3 label-free own-history change score. For 5 targets (heart rate, EEG delta, line
  length, gamma, EMG), a LightGBM regressor predicts each from its own mean over the 300 s ending
  10 s earlier. It is trained on 2% of the training folds' non-impedance seconds, with no seizure
  labels. The score is the mean over targets of the positive standardised residual, averaged over
  the last 10 s.
- **Score scale for fusion.** Each score becomes a percentile through the empirical distribution of
  the out-of-fold scores of the patients in the other folds (label-free, every 50th second).
- `hybrid2` = max(percentile of `all`, percentile of `SH`).
- `hybrid3` = max(percentile of `all`, percentile of `SH`, percentile of `ecg`).

Tests:
- **H1, heart rate leads at low false-alarm rates.** `ecg` minus `eeg` event sensitivity at **6**
  false alarms per 24 h **>= +0.05, patient-bootstrap lower bound > 0**.
- **H2, label-free change detection adds to supervised detection.** `hybrid2` minus `all` at
  **24** false alarms per 24 h **>= +0.05, lower bound > 0**.
- Reported, not decisive:
  - every detector at every operating point and by group (lobe, motor, awareness, vigilance);
  - `hybrid3` against `all` at 6 and 24;
  - `SH` against `all` on frontal and hyperkinetic seizures;
  - the results with the top-5 seizure patients removed and leave-one-patient-out ranges for H1.

## Notebook 2: Ideas A and B (`scripts/s4_history_adapt.py`)

**Idea A, detector with a seizure-history prior.**
- *Candidates.* The `all` detector's permissive list (100 false per 24 h).
- *History clock.* Each patient's runs placed back to back in run-number order: the zero-gap clock,
  a named use.
- *Deployable history features,* computed only from earlier candidates of the same patient on that
  clock:
  - log time since the previous candidate;
  - peak score of the previous candidate;
  - log time since the previous strong candidate (peak at or above the 90th percentile of
    training-fold candidate peaks);
  - number of candidates in the previous 1 h and 6 h;
  - running candidate rate log((0.6 + strong candidates so far) / (5 h + hours so far));
  - log hours so far.

  Times are capped at 48 h.
- *Rerankers.* `rerank_base`: L2 logistic regression (C = 1, class-balanced, standardised and
  median-imputed on training folds) on [logit peak score, mean score, log duration].
  `rerank_hist`: the same model plus the history features. Trained on training-fold candidates,
  scored on held-out candidates.
- **Test A: `rerank_hist` minus the reference at 24 false alarms per 24 h >= +0.05, lower bound > 0.**
  The reference is whichever of the raw peak score and `rerank_base` has the higher sensitivity at
  24, so it is the stronger of the two.
- Reported, not decisive:
  - `rerank_diary`, with history from annotated seizures instead of detections. Its features are
    log time since the last annotated seizure ended (capped at 48 h) and the running patient rate
    log((0.6 + seizures so far) / (5 h + hours so far)). This stands in for a patient diary.
  - all operating points and groups.

**Idea B, detector that adapts to each patient without labels.**
- *Normalisation.* Each of the 22 per-second signals is z-scored against the same patient's earlier
  seconds: causal expanding mean and SD on the zero-gap clock, impedance seconds excluded, seizure
  seconds included (no labels). Undefined until 3,600 valid seconds have passed.
- *Detector `adapt`.* The pilot detector settings on the 66 raw context features plus the 66 context
  features of the z-scored signals.
- **Test B: `adapt` minus `all` at 24 false alarms per 24 h >= +0.05, lower bound > 0.**
- Reported, not decisive:
  - per-patient false alarms at the pooled cutoff (spread across patients, and the number of
    patients above 3 times the pooled rate) for `all` and `adapt`;
  - all operating points and groups.

## Decision

- **H1, H2, A and B are each decided on their own.** One that passes becomes a component of the GPU
  model (raw-signal encoders on Kaggle / Colab, then the lab VM). That model gets its own protocol,
  written before it is trained.
- **One that fails is dropped**, not retuned on these patients.
- **If nothing passes**, stage 4 ends with the stage-2 decisions (P4 and P5) as the remaining work.

Nothing above changes after seeing results.
