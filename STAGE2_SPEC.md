# SeizeIT2 stage 2: is a full-dataset run worth it? (protocol)

Written 19 Nov 2026, before any stage-2 test was run. Thresholds below are fixed; results go to
`results/s2_*`. The hard rules of [PILOT_SPEC.md](PILOT_SPEC.md) still apply: the test split
(sub-097..125) stays locked, every evaluation is by held-out patient using `src/folds.py`,
uncertainty comes from resampling patients (2,000 draws), seed 20261118.

## Why stage 2

The pilot ([REPORT.md](REPORT.md)) failed P1 and P2 on their kill tests. A review on 19 Nov found
two weaknesses that could have hidden a real effect, and the other proposals (P3-P5) have never been
tested at all. Stage 2 runs one cheap test per open question on the same 25-patient pilot subset,
then decides, proposal by proposal, whether the full training split (96 patients, about 85 GB more
download) is worth it. Points taken from the literature are in [LITERATURE_NOTES.md](LITERATURE_NOTES.md).

## Data

- The same 25 training patients as the pilot, re-downloaded and rebuilt with the unchanged
  `src/feats.py` (the pilot's own copy of the data was not available).
- Annotation-only checks use all 96 training patients' events (`data/index/events_all.csv`).

## R0. Reproduction check (runs first)

Rebuild the features and rerun `scripts/run_p1.py` and `scripts/run_p2phys.py` unchanged.
Pass: candidate counts identical to the pilot (2,518 candidates, 193 true), P1 within-fold AUROC and
P2 gains within 0.02 of the pilot. If R0 fails, stage-2 numbers are reported against the rebuild and
the difference is stated.

## P1: seizure-lifecycle detector (postictal footprint)

**T1. Clean-baseline postictal test (re-test of the pilot's kill test).** The review found that
when a seizure follows a recent one, the "before" window lies inside the previous seizure's
aftermath, which reverses the after-minus-before contrast (post hoc: AUROC 0.41 for those, 0.59 for
the rest).

- Candidates: the R0 rerun of the pilot's detector (same threshold rule, 50 false candidates per 24 h).
- Clean rule, applied to true and false candidates alike: no annotated seizure ended in the 1,800 s
  before the candidate start in the same run (for a true candidate, the seizure it hits does not
  count), and the before-window [start-600, start-120] s holds at least 120 usable seconds.
- After-window: the pilot's primary window [end+30, end+330) s with annotated seizure seconds removed,
  at least 150 usable seconds.
- Features, fixed in advance (8): after-minus-before change in EEG slowing index (mean over both
  channels of (delta+theta)/2 - (alpha+beta)/2), delta power (mean of both channels), line length
  (mean of both channels), heart rate, EMG, accelerometer (larger of the two devices), gyroscope
  (larger of the two devices), and the within-window trend of the slowing index (second half minus
  first half). One missing-value flag each for heart rate, motion and EMG.
- Model: L2 logistic regression, C = 0.1, class-balanced, standardised and median-imputed on
  training folds only. (The pilot's gradient boosting lost to the raw detector score, so it overfits.)
- Statistic: within-fold AUROC, patient-bootstrap 95% interval; also within-patient mean and
  top-5 patients removed; 20 within-patient label shuffles as a null.
- **Pass: within-fold AUROC >= 0.70 with the interval's lower bound > 0.60, and above all 20 shuffles.**
- Secondary, reported but not decisive: focal impaired awareness only (true FIAS vs all false);
  awake / asleep; a deployable clean rule (no earlier candidate in the 1,800 s before, instead of
  annotated seizures).

**T2. Does the postictal evidence cut false alarms?**

- Reference: the better of the raw detector score (peak per-second probability) and an L2 logistic
  model on [peak score, mean score, log duration]. Combined: the same logistic model plus T1's features.
- Candidates: all with valid before- and after-windows (clean or not: a deployed system cannot choose).
- **Pass: >= 30% fewer false alarms per 24 h at 30% event sensitivity, patient-bootstrap lower bound > 0.**

**T3. Do non-EEG signals see seizures the EEG detector misses? (premise of the EEG-silent state)**
The `channels` field is empty, so the state cannot be labelled; this asks whether it could be learned.

- Every annotated seizure in the subset with heart-rate coverage. Ictal change = mean heart rate in
  [onset, onset + min(duration, 60 s)) minus mean in [onset-300, onset-30) s. Controls: 10 random
  times per seizure in the same run, at least 1,800 s from any seizure, same computation.
- Split by whether the R0 detector's candidates reached the seizure.
- **Pass: AUROC (seizure vs control, no model, heart-rate change alone) >= 0.70 among missed
  seizures, lower bound > 0.60, with at least 50 missed seizures evaluable.** Motion is reported the
  same way.

**Decision.** Full-data P1 run if T1 passes; or if T1's FIAS-only result passes the same bar and T2
passes. If only T3 passes, P1 is reframed around an ECG-led seizure state. Otherwise P1 is shelved.

## P2: decomposed seizure hazard

The pilot found no timing information in trailing medians of minute features. Two untested feature
sets could still carry it.

**T4. Physiology timing test with two new feature sets.**

- (a) Patient-normalised: each of the pilot's 19 minute features z-scored against that patient's own
  earlier minutes (expanding mean and SD, causal, runs in run-number order: a named zero-gap use).
- (b) Short-horizon: last 5-minute slope of heart rate; last minute minus the 60-minute trailing
  median for heart rate, line length, relative delta power, activity fraction and EMG.
- Reference M2 and everything else exactly as `scripts/run_p2phys.py` (patient rate + bounded
  kernel + recorded hours; logistic and LightGBM; 1-minute gap).
- Statistic: timing-specific gain = real gain minus the mean of 20 within-run circular shifts.
- **Pass (per feature set): real gain above at least 19 of 20 shifts AND timing-specific gain > 0,
  for both model classes, on all minutes AND on lead-only minutes (no seizure in the previous 4 h).**

**T5. Power for a full run (annotations only).** Count lead seizures in the pilot subset and in all
96 training patients; scale the spread of the pilot's shift null by the square root of the ratio;
report the smallest timing-specific gain a full run could detect (2 SD).

**Decision.** Full-data P2 run only if T4 passes for either feature set. Otherwise P2 is closed as a
modelling paper and its events-only findings move into P5.

## P3 and P5: shortcuts in standard pre-ictal protocols

**T6. Does a standard protocol inflate pre-ictal results on wearable data?** (Table B, lead seizures)

- Pre-ictal = minutes in [onset-35, onset-5) before lead seizures (no seizure in the previous 4 h,
  all 35 minutes inside the same run). Interictal = minutes at least 4 h from any seizure.
- Features: the pilot's 19 minute features as 5- and 30-minute trailing medians (what a typical
  pipeline uses). Model: LightGBM with the pilot's P2 settings.
- (i) Random minute-level 5-fold split (the leaky standard protocol); (ii) patient-grouped folds.
- Label-shift control: the pre-ictal window moved 120 minutes earlier ([onset-155, onset-125)), same rules.
- Fake-seizure control (West et al. 2023): as many fake onsets per patient as real lead seizures,
  placed at random in interictal stretches; their 30 minutes before become "pre-ictal".
- Shortcut-only model: minutes since run start, run index, patient identity, activity medians.
- Identity probe: patient identity from the 19 features (5-minute medians) on interictal minutes.
- Alarm view (descriptive): patient-split scores thresholded at 0.15 false alarms per hour, 30-minute
  refractory; sensitivity against the rate-matched chance level and patients above chance.
- **P5 premise passes if all hold: (a) random-split AUROC >= 0.75; (b) patient-split AUROC at least
  0.10 lower; (c) label-shifted or fake-seizure random-split AUROC >= 0.70.**
- **P3 premise passes if: shortcut-only random-split AUROC >= 0.65 AND patient identity balanced
  accuracy >= 0.20 (5 times chance for 25 patients).**

**Decision.** P5 full run (96 patients) if its premise passes. P3 only if P2's full run is triggered
and P3's premise passes.

## P4: CHB-MIT and Siena audit

**T7. Does detection leakage carry over to wearable data?** Per-second LightGBM on Table A features:
(i) random second-level split vs (ii) patient split. **Pass: random-split AUROC at least 0.10 higher.**

**T8. CHB-MIT event budget.** If CHB-MIT summary files can be obtained, recompute 198 seizures ->
67 lead -> 50 / 33 / 14 usable at SOP 10 / 30 / 60 min. **Pass: each count within 2 of the handoff.**
The Abdelhameed & Bayoumi reproduction itself needs the CHB-MIT EDFs on the local machine and is not
part of stage 2.

**Decision.** P4 goes ahead if T7 passes or T8 confirms the budget (its main data are already local).

## What is not changed after seeing results

Feature lists, windows, models, bars and decision rules above. Anything added later is labelled
post hoc in the results.
