# SeizeIT2 stage 3: three new-model ideas, offline kill tests (protocol)

Written 26 Nov 2026, before any stage-3 test was run. The bars, features, windows, models and
decision rules below are fixed; anything added after seeing results is labelled post hoc. Results go
to `results/s3_*`. The hard rules of [PILOT_SPEC.md](PILOT_SPEC.md) still apply:
- the test split (sub-097..125) stays locked;
- every evaluation is by held-out patient using `src/folds.py` (folds), or leave-one-patient-out
  where stated;
- uncertainty comes from resampling patients (2,000 draws), seed 20261118.

## Why stage 3

Stage 2 ([DECISIONS.md](DECISIONS.md)) closed the two modelling proposals (P1, P2). The two that
remain (P4, P5) are evaluation papers. This stage asks whether SeizeIT2's non-EEG signals (ECG, EMG,
two motion sensors) and its seizure-type labels (ILAE 2017 type, lobe, sleep/wake) support a new
model.

The official SeizeIT2 baseline uses only the two behind-the-ear EEG channels. The pilot detector
reached 35% of frontal seizures against 65% of temporal ones, and 39% of non-motor seizures (R0
candidates, 50 false per 24 h). Each idea gets one cheap test on the same 25 pilot patients and the
existing feature tables (CPU only). An idea that passes goes to a GPU stage (Colab / Kaggle, raw
signals, all 96 training patients). An idea that fails is dropped.

Literature check (26 Nov 2026):
- **Idea 1.** Overall EEG + ECG + EMG fusion on SeizeIT2 is already published: Zhang et al. 2024,
  arXiv 2403.13066, and PhysioWave-T, arXiv 2611.08969 (61% to 79% sensitivity at 11 false alarms
  per hour). Neither reports results by seizure type or lobe, so Idea 1's new claim is only the
  blind-spot claim (M2).
- **Ideas 2 and 3.** No prior wearable seizure-type classifier and no cross-modal-residual detector
  were found.

## Shared setup

- Data: the 25 pilot patients, `data/feat/A_sub-XXX.parquet` (1 row per second), read with
  `scripts/run_p1.py: load()` (same masks as the pilot: dead EMG, unreliable heart rate and bad EEG set
  to NaN; sub-036 accelerometer NaN).
- Modality blocks of the pilot's 22 per-second signals (`run_p1.COLS`):
  - EEG: 14 band / line-length / RMS values plus the 2 slowing indices;
  - ECG: heart rate;
  - MOV: EMG plus accelerometer and gyroscope of both devices.

  Detector features are `run_p1.context()` of the chosen columns. That gives, per signal, the value,
  the 10-s mean, and the value minus the mean of the 300 s that ended 10 s earlier; causal, never
  across a run boundary.
- Seizure groups, from the annotation:
  - lobe: frontal, temporal, other / unknown (first part of `localization`);
  - motor: hyperkinetic, other motor (including focal-to-bilateral tonic-clonic), non-motor, unknown;
  - awareness: aware (FA), impaired (FIA), other;
  - vigilance: awake, asleep, unknown.
- **Event-level evaluation (Ideas 1 and 3).**
  - *Candidates.* Per-second scores become candidate events with the pilot's rule (8 of the last
    10 s above threshold, merged if < 90 s apart, at most 300 s).
  - *Permissive list.* Each detector gets its own permissive list: the threshold is set by bisection
    so the pooled list holds 100 false candidates per 24 h.
  - *True or false.* A candidate is true if it overlaps [onset - 30 s, offset + 60 s] of a seizure.
    It may hit several seizures.
  - *Operating point.* Candidates are ranked by peak score. At an operating point of F false alarms
    per 24 h, the cutoff is the (k+1)-th highest false-candidate score, k = floor(F x hours / 24). A
    seizure counts as detected if a true candidate hitting it scores above the cutoff.
  - *Reported sensitivity.* Event sensitivity at F = 6, 12, 24, 50 per 24 h, overall and per group.
    **The primary operating point is F = 24 (one false alarm per hour).**
  - *Bootstrap.* Each draw resamples patients and recomputes the cutoff on the drawn patients.

## Idea 1: multimodal detector for the blind spot of behind-the-ear EEG

**Test M.**
- Per-second LightGBM detectors with the pilot detector's exact settings, training sample (all ictal
  seconds outside impedance checks plus 4% of seconds outside the [onset - 30, offset + 60] zones,
  same random draw) and weights. Out-of-fold scores, 5 patient folds. Models:
  - `eeg`: EEG block only;
  - `ecg`: ECG block only;
  - `mov`: MOV block only;
  - `all`: all three blocks (this is the pilot detector; at 50 false per 24 h it must give the
    pilot's 2,518 candidates, an exactness check);
  - `all_noecg`, `all_nomov`: leave-one-block-out ablations;
  - `stack`: L2 logistic regression (C = 1) on the logits of `eeg`, `ecg`, `mov` plus three
    availability flags (heart rate valid, motion present, EEG good). It is trained on inner
    out-of-fold expert scores (nested 4-fold inside each training split), so no test-fold label
    reaches it.
- **M1 (overall): `all` minus `eeg` event sensitivity at 24 false per 24 h >= +0.10, patient-bootstrap
  lower bound > 0.**
- **M2 (blind spot): the same gain on frontal seizures >= +0.15, lower bound > 0.**
- Reported, not decisive:
  - the same gain on non-motor, hyperkinetic, temporal, asleep and awake seizures;
  - the frontal-minus-temporal difference in gain;
  - `stack` against `eeg` and `all`;
  - the ablations and per-modality LightGBM gain importance;
  - per-patient sensitivities, and the result with the top-5 seizure patients removed.
- **Decision.** GPU stage (per-modality raw-signal encoders with a learned gate, against the official
  EEG-only ChronoNet) if M1 and M2 both pass. If only M1 passes, Idea 1 is dropped as already published.

## Idea 2: automatic seizure-type diary

**Test T.** Every annotated seizure of the 25 patients with a known label for the task. Timing comes
from the annotation (oracle segmentation).
- Signals: slowing index, delta, line length, gamma (each the mean of the 2 channels), heart rate,
  EMG, accelerometer and gyroscope (each the larger of the 2 devices).
- Windows, relative to onset / offset:
  - base [onset - 300, onset - 30);
  - ictal [onset, onset + min(duration, 60));
  - post [offset + 30, offset + 330), annotated seizure seconds removed.
- Features (33): base level; ictal mean minus base; ictal max minus base; post mean minus base
  (8 signals each); log duration. Plus one missing-value flag for heart rate and one for motion.
- Model: L2 logistic regression, C = 0.1, class-balanced, median-imputed and standardised inside
  training only. Leave-one-patient-out.
- Tasks:
  - **aware**: FIA (1) vs FA (0);
  - **motor**: motor, any `_m` type or focal-to-bilateral (1) vs non-motor `_nm` (0);
  - **sleep**: asleep (1) vs awake (0).
- Statistics:
  - pooled AUROC of the held-out scores, patient-bootstrap 95% interval;
  - patient-weighted AUROC (each seizure weighted 1 / its patient's seizure count in the task);
  - 20 label permutations across seizures, refitted;
  - a base-only control (only the 8 base-level features).
- **Pass, aware and motor: pooled AUROC >= 0.75, lower bound > 0.60, patient-weighted AUROC >= 0.70,
  at least 0.05 above the base-only control, and above all 20 permutations.**
- **Pass, sleep: pooled AUROC >= 0.80, lower bound > 0.65, above all 20 permutations.**
- Reported, not decisive:
  - LightGBM in place of logistic regression (100 trees, 7 leaves, at least 10 per leaf);
  - block ablations (ictal only, post only, no motion, no heart rate);
  - within-patient AUROC for patients with at least 2 seizures of each class;
  - the same trained models scored on detected seizures, using the R0 candidate start and end
    instead of the annotation.
- **Decision.** GPU stage if **aware** passes, because impaired awareness is the clinically decisive
  label. If only motor or sleep pass, they are reported but Idea 2 is not taken forward alone.

## Idea 3: label-free detection from cross-modal consistency

**Test X.**
- Per-second targets (5):
  - heart rate;
  - EEG delta (mean of 2 channels);
  - EEG line length (mean);
  - EEG gamma (mean);
  - EMG.
- Cross-modal model `X`: a LightGBM regressor per target. Inputs are motion (accelerometer and
  gyroscope of both devices: value and 10-s and 60-s causal means), plus the target's own mean over
  the 300 s ending 10 s earlier.
- Own-history control `H`: the same regressor with only that 300-s own-baseline input.
- Training uses 2% of all seconds outside impedance checks in the training folds, seizure seconds
  included, so no seizure label is used. Settings: 200 trees, learning rate 0.05, 31 leaves, at
  least 100 per leaf.
- Residuals are standardised by 1.4826 x the median absolute residual on the training sample. The
  score per second is the mean over available targets of the positive part of the standardised
  residual, averaged over the last 10 s (causal).
- **X1: per-second AUROC of the `X` score, ictal seconds vs seconds outside the [onset - 30,
  offset + 60] zones, held-out patients, pooled >= 0.75 with patient-bootstrap lower bound > 0.65.**
  For the AUROC and its bootstrap, all ictal seconds are used, plus a fixed 5% random sample of the
  other seconds.
- **X2: `X` minus `H` per-second AUROC >= 0.05, lower bound > 0.**
- Reported, not decisive:
  - per-target AUROC;
  - per-group AUROC (lobe, motor, awareness, vigilance);
  - within-patient mean AUROC;
  - the max over targets instead of the mean;
  - event sensitivity of the `X` and `H` scores at 6 / 12 / 24 / 50 false per 24 h;
  - the supervised `all` detector with the 5 standardised residuals and their 10-s means added
    (`all+X`) against `all` at 24 false per 24 h.
- **Decision.** GPU stage (cross-modal self-supervised pretraining on the unlabelled hours) if X1 and
  X2 both pass. If only X1 passes, the label-free score is reported as a change detector, with no
  cross-modal claim.

## What happens next

- Ideas that pass go to a GPU protocol written before that stage starts. Kaggle or Colab can read
  the OpenNeuro bucket directly, so the 96-patient download need not go through the local connection.
- An idea that fails is not retuned on these 25 patients.
- Nothing above changes after seeing results.
