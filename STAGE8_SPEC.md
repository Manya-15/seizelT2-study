# SeizeIT2 stage 8: one-time evaluation on the locked patients sub-097..125 (protocol)

**Status: draft, 6 Dec 2026. Not frozen until committed and pushed.** It must be pushed to `main` before the notebook
`kaggle/s8_heldout.ipynb` runs on the locked patients. From that commit on, the detector, thresholds, metrics and
interpretation rules below are fixed. Anything computed after seeing the locked-patient results is labelled post hoc
and changes no verdict below.

## 1. Purpose

This is the first and only use of the 29 locked patients (sub-097..125). Stages 2–7 never read or scored them. They are
the same 29 patients on which the dataset paper reports its baselines (Bhagubai et al., "SeizeIT2: Wearable Dataset Of
Patients With Focal Epilepsy", *Scientific Data* 2025, Table 2, "validation set"). The stage answers three questions:

1. **Generalisation.** Does the frozen detector, built and tuned only on sub-001..096, keep its cross-validated
   performance on unseen patients?
2. **Context.** How does it compare with the paper's published baselines (SVM, ChronoNet) on the same patients? The
   comparison is descriptive: different scoring and signals (section 6).
3. **Method lesson.** Does stage 7's finding hold on unseen patients? That finding was that the per-patient alarm budget
   (Idea 1 v2) gives no gain over a pooled cutoff at a matched alarm rate.

## 2. What is frozen (no choice is left open)

**Training data.** All 96 training patients (sub-001..096). The training sample is exactly that of stages 4–7: all
seizure seconds plus 4 % of the other seconds outside the near-seizure zone, with impedance seconds dropped. Seizure
seconds are weighted min(1, 60 s / duration). Random draws use seed 20261118.

**Features.** The unchanged stage-2 pipeline (`src/feats.py`). The detector uses the 66 causal context features of
`stage4_engine.context` (value, 10-s mean and deviation from the 300-s baseline for 22 signals).

**Detectors.** LightGBM as in stages 4–7: 300 trees, learning rate 0.05, 31 leaves, min child samples 50, subsample
0.8, colsample 0.7, seed 20261118.
- **`all`:** all 66 features (EEG, ECG, EMG, accelerometer, gyroscope). This is the primary detector.
- **`eeg`:** the behind-the-ear EEG features only. This is the fair counterpart of the paper's EEG-only baselines.

Each detector is fitted **once on all 96 training patients** and applied unchanged to the locked patients. Impedance
seconds score 0, as in every stage.

**Thresholds.** Every threshold is fixed from the training patients only, before any locked patient is scored. They come
from the training patients' out-of-fold scores: 5 fixed folds of `src/folds.py`, each patient scored by a model that
did not see it. This is exactly the stage-7 B0 procedure.
- **Base level u (rate r):** the probability at which the training patients produce r false candidate events per 24 h,
  using the 8-of-10-s rule, merge < 90 s and split at 300 s.
- **Pooled cutoff B0 at budget k:** the threshold on candidate peak giving k false alarms per 24 h over the training
  patients' candidates at u(100).

| Operating point | Base level | Cutoff | Role |
| --- | --- | --- | --- |
| B0 k = 24 per 24 h (1 per hour) | u(100) | B0(24) | **primary** |
| B0 k = 6 and k = 2 per 24 h | u(100) | B0(6), B0(2) | secondary |
| 11 false alarms per hour (264 per 24 h, the SVM's published rate) | u(300) | B0(264) | context (section 6) |
| fixed probability 0.5, no base level (as the paper's Table 2) | none | 0.5 | context (section 6) |

The base level u(300) is used only for the 264-per-day point, because u(100) cannot produce that many alarms.

**Idea 1 v2 (method lesson only):**
- tail shape fitted on the training patients' candidates at u(200), shape grid [−1, 0.6];
- each locked patient's threshold is the 90 % upper bound (δ = 0.1) from its own first 24 h of wear, without labels,
  B = 250;
- evaluated from hour 24 on, at k = 1, 2 and 6 per 24 h;
- only patients with at least 48 h of wear;
- all exactly as `kaggle/stage7_integ.py` (`XI_GRID_V2`, `U_V2`).

## 3. Scoring (SzCORE-style events, as in stages 3–7)

- **Event tolerance.** An alarm event is true if it overlaps [onset − 30 s, offset + 60 s] of a seizure. Events merge
  across gaps < 90 s and are split at 300 s.
- **Sensitivity.**
  - Pooled sensitivity is the share of all locked-patient seizures detected.
  - Patient-weighted sensitivity (Se_pw) is the mean over patients with ≥ 1 seizure.
- **False alarms** are false alarm events per 24 h and per hour, pooled over the locked patients' recorded time.
- **Precision and F1.**
  - Precision is true alarm events / all alarm events.
  - F1 = 2 · precision · pooled sensitivity / (precision + pooled sensitivity).
- **Time-to-alarm** uses the stage-7 corrected definition. It is the first second at or after the rule time with a score
  above the applied cutoff, minus onset, taking the earliest alarm per seizure. Reported as median, 75th percentile and
  share within 30 s.
- **Compliance** is the share of patients whose own false-alarm rate is ≤ k.
- **Per-second AUROC and AUPR.**
  - Computed over all non-impedance seconds of the locked patients; label = seizure second.
  - The point estimate uses every second.
  - The intervals use all seizure seconds plus 2 % of the other seconds, re-weighted ×50 so AUPR stays unbiased.
- **Intervals.** 95 % patient bootstrap over the locked patients, seed 20261118.
  - 2,000 draws for event metrics.
  - 1,000 draws for AUROC / AUPR.
- **Not computed:** AUSF. The paper names it but does not define it.

## 4. Endpoints and interpretation rules

### Primary (P1)

`all` detector at B0 k = 24 on the 29 locked patients:
- pooled event sensitivity, with its 95 % interval;
- realised false alarms per 24 h, with its 95 % interval.

**Interpretation, fixed now.** Se_CV is the out-of-fold pooled sensitivity of `all` at B0 k = 24 on the 96 training
patients, recomputed in the same run. It was 0.671 in stage 7.
- **GENERALISES:** locked sensitivity ≥ Se_CV − 0.10 AND realised false alarms ≤ 36 per 24 h (1.5 × budget).
- **DEGRADES:** otherwise. The report states which condition failed.

Both outcomes are results and are reported in full.

### Secondary (descriptive, each with intervals)

- **S1.** `eeg` detector, the same endpoints as P1.
- **S2.** Both detectors at B0 k = 2, 6 and 24:
  - pooled sensitivity, Se_pw, false alarms per 24 h and per hour, precision, F1, compliance;
  - time-to-alarm: median, 75th percentile, share within 30 s.
- **S3.** Multimodal gain: `all` − `eeg` paired differences, at k = 2, 6, 24, in:
  - pooled sensitivity and Se_pw;
  - precision;
  - paired median time-to-alarm.
- **S4.** Per-second AUROC and AUPR of both detectors.
- **S5.** Context points (section 6): sensitivity, false alarms per hour, precision and F1 of both detectors at
  probability 0.5 and at the 11-per-hour cutoff.
- **S6.** Sensitivity of `all` and `eeg` at k = 6 and 24 by seizure group, with counts:
  - awareness (focal aware / impaired awareness);
  - motor / non-motor;
  - lobe (temporal / frontal / other);
  - vigilance.
- **S7.** Latency measurement bias: on the same detected seizures, median time-to-alarm at the base level (stage 6's
  measure) vs at the applied cutoff, for `all` at k = 6 and 24.

### Method lesson (M8): stage-7 rule M on unseen patients

- **Setting:** at k = 1, 2, 6 on the evaluable locked patients, v2 is compared with B0 set to v2's own pooled false-alarm
  rate on those patients. This matching uses the locked labels, which favours B0, as in stage 7.
- **Measures:** differences v2 − B0 in compliance and Se_pw, with 95 % intervals.

**Interpretation, fixed now.**
- **ADVANTAGE SHOWN:** compliance difference lower bound > 0 at ≥ 2 of the 3 k values. This would contradict stage 7.
- **EQUIVALENCE SHOWN:** the whole compliance interval lies within ±0.10 at all 3 k.
- **NO ADVANTAGE SHOWN:** otherwise. This is the expected result given stage 7. The intervals will be wide with about
  25 patients.

## 5. Rules of the single run

1. The notebook refuses the locked patients unless a confirmation phrase is typed in its settings cell. A dry run
   (`MODE = "smoke"`) never reads them: it uses fold-0 training patients as a stand-in test set.
2. **One full locked run.** If it stops with a technical error before any locked-patient metric is written, it may be
   restarted unchanged. Any restart is reported.
   - No setting, detector or threshold is changed after locked-patient scores exist.
   - Nothing is re-run to "improve" a result.
3. The results JSON records the SHA-256 of this file and of every code file. They must match the pushed commit.
4. No locked-patient information goes back into training, thresholds or any later model selection. After this run, the
   29 patients are no longer an untouched test set for this project.
5. Deviations (missing patients, failed downloads, library versions) are reported with their effect.

## 6. Comparison with the published baselines (context, not a test)

Bhagubai et al. 2025, Table 2, on the same 29 patients:

| Model | Signals | Sensitivity | FA/h | AUROC | AUPR | AUSF |
| --- | --- | --- | --- | --- | --- | --- |
| SVM | bte-EEG | 71.1 % | 11.0 | 0.6995 | 0.0810 | 0.7229 |
| ChronoNet | bte-EEG | 84.2 % | 100.5 | 0.7921 | 0.1042 | 0.7953 |

Why the comparison is descriptive only:
- **Scoring.** Their sensitivity and false alarms come from epoch-based and any-overlap scoring (Shah et al. 2021) at
  probability 0.5. Ours is SzCORE-style event scoring.
- **AUROC / AUPR windows.** Theirs come from 2-s epochs, ours from 1-s seconds.
- **Signals.** They use EEG only; `all` adds ECG, EMG and motion.
- **Fairest pairing.** The `eeg` detector against their models, with both scoring differences stated.

A like-for-like comparison would need their SVM re-run under our scoring. That is a later step (an addendum written and
pushed before it runs); it does not change anything in this file.

## 7. Notebook and compute

- **Notebook:** `kaggle/s8_heldout.ipynb` (built by `kaggle/build_s8_notebook.py`), self-contained: data from the
  OpenNeuro bucket, code in hidden cells.
- **Code:** `kaggle/stage8_heldout.py` on top of the unchanged `stage4_engine.py`, `stage6_core.py`, `stage6_r1.py` and
  `stage7_integ.py`.
- **Compute:** CPU only, about 1.5 h download and features (125 patients), then about 1 h. No GPU (same reasons as stage
  7: LightGBM on Kaggle has no CUDA build, and a GPU booster would change the frozen detector).
- **Outputs:**
  - `s8_results.json`, `s8_report.md`, `s8_metrics.csv`, `s8_comparisons.csv`;
  - per-patient and per-seizure outcome files;
  - figures;
  - all zipped to `s8_heldout_results.zip`.
