# SeizeIT2 stage 10: learned temporal and spectral encoders fused with the frozen detector (protocol)

**Status: draft, 7 Dec 2026. Not frozen until committed and pushed.** It must be pushed to `main` before any full
stage-10 run. From that commit on, the arms, settings, endpoints and decision rules below are fixed. Anything computed
after seeing stage-10 results is labelled post hoc and changes no verdict.

Source: the "Stage 10 draft" section of the review doc *Wearable Seizure Papers: Comparative Analysis*
(https://claude.ai/artifact/3Kctqg6q9hFat72Dg7wkMs), with its five open choices resolved as in section 9.

## 1. Question

Does a learned encoder that sees how the signals change over time add detection sensitivity to the frozen LightGBM
detector (B0), at a matched false-alarm rate, on the 96 training patients?

Three encoders are tested, one per Kaggle session:

| Session | Arm | What the encoder sees |
| --- | --- | --- |
| S10-S | **S**, sequence | the 66 causal context features over the past 120 s |
| S10-R | **R**, raw multimodal | the raw signals of all four sensors over the past 10 s |
| S10-I | **I**, image | log-power spectrograms of all four sensors over the past 30 s |

## 2. Why this stage

- B0 sees each feature through two fixed summaries: a 10-s mean and a 5-min baseline lagged by 10 s. It cannot learn
  the shape of a seizure's evolution, the spectral pattern inside a window, or how the signals move together.
- The only raw-signal encoder tested so far (stage 6, Idea 4) was under-powered: one fold, 2 minutes of pretraining
  (3,000 steps, loss still falling), EEG and ECG only. Pretraining still added +0.155 over training from scratch
  (95 % interval −0.008 to +0.280).
- Stage 9 trained networks on the 66 features: every neural arm trailed B0 (N2: A0 − B0 = −0.067), and plain late
  fusion beat the gated fusion (N1). Stage 10 therefore asks the more realistic question: does a learned encoder add
  to B0 when the two scores are fused, rather than replace it?
- The 2026 SeizeIT2 papers reviewed in the doc use CNN-BiLSTM, contrastive multimodal fusion and ECG front ends. None
  reports a patient-level, matched-alarm-rate comparison against a strong feature detector.

## 3. Data, folds and what stays frozen

- **Patients:** sub-001..096 only. The code refuses sub-097..125 (stage-8 locked patients).
- **Signals:** read from an attached Kaggle copy of the dataset when its EDF files are complete (size equal to the
  OpenNeuro listing); otherwise downloaded from OpenNeuro ds005873 as in stages 4-9. The source of every file is
  logged. The data are identical either way (size-checked).
- **Folds:** the 5 fixed patient folds of `src/folds.py`, seed 20261118; every score is out-of-fold.
- **Features and B0:** the unchanged 66 causal context features and the frozen detector (`stage4_engine.det_model`).
- **Training rows:** the stage 4-9 sample: all seizure seconds plus 4 % of the seconds outside the near-seizure zone,
  impedance seconds dropped; seizure seconds weighted min(1, 60 s / duration). Arms R and I use all seizure rows of
  that sample and a fixed 25 % of its non-seizure rows (so 1 % of the eligible seconds, the stage-6 rate), because
  their windows are 30-100 times larger than a feature row; the weights are unchanged.
- **Scoring:** event rules, the pooled B0 cutoff from other folds' candidates at base level u(100), budgets k = 2, 6, 24
  false alarms / 24 h (**24 primary**), the per-arm matched realised rate (5 % rule) and the patient bootstrap
  (2,000 resamples, paired by patient) are the stage-9 engine (`stage9_common.py`), unchanged.
- **Causality:** every input ends where feature row t's own window ends (t + 2 s), so no arm sees later data than B0.
- **Reproduction gate:** B0 must reproduce Se_CV = 0.658 (± 0.005) at k = 24. The fingerprint is recorded and must be one
  of the two seen before (`0e6abc5f8523c7ae`, stages 6-8; `61469e1d829ae571`, stage 9). If the Se_CV gate fails,
  nothing in that session is judged.

## 4. Arms

### 4.1 References (every session)

| Arm | Definition |
| --- | --- |
| **B0** | the frozen LightGBM detector, refit per fold as in stages 4-9 |
| **B0b** | the same detector with bagging seed 20261118 + 1 (only used inside F-B0) |
| **F-B0** | ensemble control: 0.5 · logit(p_B0) + 0.5 · logit(p_B0b) |

### 4.2 Encoders

Shared by every encoder: AdamW (learning rate 1e-3, weight decay 1e-4), gradient-norm clip 5, mixed precision on
CUDA, the stage-9 patient-block batch sampler (uniform rows + patients with seizures, each giving seizure and own
non-seizure rows), weighted BCE with the B0 row weights, 3 seeds (20261118 + 0, 1, 2) whose probabilities are averaged.
Each seed's scores are also stored.

**S, sequence (session S10-S).**
- Input: the 66 features robust-scaled on the training folds (median / IQR, clip ±8, NaN → 0) plus 4 modality-missing
  flags, for the 120 seconds [t − 119, t] of the same run; seconds before the run start are zero with a padding mask.
- Network: 2-layer bidirectional LSTM (64 units per direction, dropout 0.2), attention pooling over time (padding
  masked), embedding 128, linear head.
- Sampler: stage-9 sizes (1,024 uniform rows + 32 patients × 16 seizure + 16 non-seizure rows). 6 epochs of
  ceil(n / 1,024) steps.

**R, raw multimodal (session S10-R).**
- Input, window [t − 8, t + 2) s:
  - EEG (2 behind-the-ear channels) and ECG at 64 Hz, filtered as in stage 6 (zero-phase 4th-order Butterworth; EEG
    0.5 Hz high-pass, 60 Hz low-pass, 49.5-50.5 Hz band-stop; ECG 0.5-40 Hz), scaled EEG / 50, ECG / 500, clipped ±10;
  - EMG envelope at 64 Hz: 20-120 Hz band-pass, rectified, resampled, log1p(x / 10);
  - motion at 25 Hz, 4 channels: dynamic acceleration magnitude (acceleration minus its 0.3 Hz low-pass) and gyroscope
    magnitude, for each of the two devices, log1p(x / 0.05) and log1p(x / 0.02).
- Network: one encoder per modality (EEG, ECG, EMG, motion): a Conv1d stack (stride 2, as stage 6) and a bidirectional
  GRU (64), giving a 64-d embedding; attention fusion over the 4 modality embeddings; linear head.
- Pretraining: label-free, on 300,000 random non-impedance windows of the training folds only, per fold. Loss: the mean
  of three CLIP-style InfoNCE terms between the EEG embedding and the ECG, EMG and motion embeddings (temperature 0.1),
  each over the windows where both modalities are present. 30,000 steps (10 × stage 6), batch 512, one-cycle schedule.
- Fine-tuning: all weights, encoders at learning rate / 10, 4 epochs. Sampler: 512 uniform rows + 16 patients × 16 + 16.
- **R-scratch** (secondary): the same network and fine-tuning without pretraining, all weights at the full learning
  rate.

**I, spectrogram image (session S10-I).**
- Input, window [t − 28, t + 2) s, from the same signal files as R:
  - 64 Hz signals (EEG × 2, ECG, EMG envelope): short-time Fourier transform with a 2-s Hann window and 1-s hop
    (29 frames), 0.5-32 Hz (64 bins), log(power + 1e-3): a 4 × 64 × 29 image;
  - motion (4 channels, 25 Hz): 2-s window, 1-s hop, 0.5-12.5 Hz (25 bins): a 4 × 25 × 29 image.
  The spectrograms are computed on the GPU from the cached signals.
- Network: two 2D-CNN stems (64-Hz image: 4 blocks of 32, 64, 128, 256 filters; motion image: 4 blocks of 16, 32, 64,
  128), each block Conv 3 × 3 + BatchNorm + GELU + 2 × 2 max-pool, global average pooling; concatenation, embedding
  128, linear head. 4 epochs. Sampler as R.

### 4.3 Fusion (the primary comparison)

F-x = 0.5 · logit(p_B0) + 0.5 · logit(p_x), probabilities clipped to [1e-6, 1 − 1e-6]. Nothing is tuned. Per-seed
fusions F-x#j use the single-seed scores of x.

### 4.4 Shortcut checks (descriptive)

- **Patient-identity probe** (every encoder): fold-0 model, seed 0. For 40 training patients of fold 0 (seed 20261118,
  at least 2 h of recording), 400 non-seizure, non-impedance seconds spread evenly over time; the first 250 by time
  train a multinomial logistic regression on the encoder's embedding, the last 150 test it. The same probe on B0's 66
  features is reported beside it. Chance = 1 / 40.
- **Fake-label control** (S only): S (seed 0) retrained with every seizure moved to a random position of the same
  patient's recording that does not touch the near-seizure zone (same duration), on all folds. Its per-second AUROC
  against the fake labels on the held-out folds is reported. **S is flagged shortcut-prone if it exceeds 0.60.**

## 5. Endpoints and decision rules (`RULES10`)

There are three primary hypotheses (one per session), so their intervals are **98.33 %** (Bonferroni, 0.833 % per
tail); all other intervals are 95 %.

**Primary P10-S, P10-R, P10-I:** F-x − B0, pooled event sensitivity at k = 24, matched realised rate.

PASS requires all three:
1. the difference is ≥ +0.05 and its 98.33 % lower bound is > 0;
2. **guard:** F-x − F-B0 has a 98.33 % lower bound > 0 (the gain comes from the encoder, not from averaging two models);
3. **no harm:** patient-weighted sensitivity F-x − B0 has a 98.33 % lower bound > −0.03.

Otherwise FAIL.

**Robustness.** A PASS becomes FRAGILE unless:
- F-x − B0 ≥ +0.03 in at least 2 of the 3 single-seed fusions F-x#j; and
- F-x − B0 ≥ +0.03 on fold partition variant 1 (seed 20261118 + 101). Partition variant 1 is computed only for an arm
  whose primary passes on partition 0 (B0, the encoder with 3 seeds, F-x), to save GPU time. It is skipped, and
  recorded as skipped, otherwise.

**NOT JUDGED** if the B0 reproduction gate fails.

**Secondary (descriptive, no verdict):**
- the standalone encoder x − B0 at k = 2, 6, 24: does the deep model alone beat LightGBM?
- R − R-scratch (pretraining effect at full scale);
- every arm at k = 2, 6, 24: pooled and patient-weighted sensitivity, false alarms / 24 h, precision, F1, worst-quartile
  patient sensitivity;
- sensitivity in the high-burden group (≥ 15 training seizures) and in the rest; sub-039 and sub-047 reported
  individually (they drove the neural gap in stage 9);
- per-second AUROC and AUPR; corrected time-to-alarm; pAUF over 1-24 false alarms / 24 h;
- the identity probe and the fake-label control (section 4.4).

## 6. Run rules

- **Smoke mode first** (10 training patients, 1 seed, 1 epoch, short pretraining, 100 bootstrap draws). It checks code
  paths, timing and memory and judges nothing. Its files end in `_smoke`.
- One full run per session. A restart is allowed only after a technical error before any endpoint is written, and is
  reported. Every part is checkpointed (models, scores, results JSON after each part).
- No setting in sections 3-5 changes after this spec is pushed. A failing arm is dropped, not retuned.
- The results JSON records the SHA-256 of this spec and of every code file (line endings normalised), the B0
  reproduction gate, the data source of every EDF file, the accelerator, and the timings.

## 7. What a result would support

| Outcome | Claim allowed |
| --- | --- |
| P10-x PASS (robust) | A learned sequence / raw multimodal / spectrogram encoder adds cross-patient sensitivity to a strong handcrafted-feature detector at a matched false-alarm rate (cross-validated, 96 patients) |
| P10-x PASS but FRAGILE | A lead only, not a finding |
| A standalone encoder beats B0 (secondary) | A lead only; it needs its own primary test |
| All FAIL | A null: on SeizeIT2, learned encoders add nothing measurable over handcrafted features at a matched alarm rate. A useful check on the high numbers reported for CNN-BiLSTM models on this dataset |

## 8. Compute (estimates until the smoke runs measure them)

One Kaggle GPU session per encoder, run in parallel on three accounts:

| Session | Main costs | Estimate |
| --- | --- | --- |
| S10-S | feature build 45-60 min; B0 + B0b 15 min; S 3 seeds × 5 folds; fake-label control; evaluation | 3-4 h |
| S10-R | feature + signal-file build 60-90 min; pretraining 5 × 30,000 steps; R and R-scratch 3 seeds × 5 folds; scoring every second of 96 patients; evaluation | 8-10 h |
| S10-I | feature + signal-file build 60-90 min; I 3 seeds × 5 folds; scoring; evaluation | 5-7 h |

The signal files (64 Hz and 25 Hz, float16) need about 25 GB of scratch disk; the context cache about 8 GB.

## 9. Choices resolved from the review draft

1. **Primary endpoint: fusion** (F-x − B0), as drafted. The standalone comparison is secondary.
2. **Windows:** 120 s (S), 10 s (R), 30 s (I), as drafted.
3. **Order with stage 9:** stage 9's N1 and N2 have run (Ideas 1 and 2 NO-GO). Stage 10 uses plain weighted BCE so the
   two stages stay separate; no stage-9 loss is reused.
4. **Whitening + cepstral ECG front end (R-W): not included in this version.** The draft made it conditional on paper
   1's full text defining the method exactly; that text has not been read yet. It can be added as a pre-run amendment
   once the method is specified, or tested in a later stage.
5. **Confirmation after a PASS:** not part of this stage. As in stage 9, the locked 29 patients (second use, disclosed)
   or an external wearable dataset, under its own spec.

## References

- Bhagubai M. et al., "SeizeIT2: Wearable Dataset Of Patients With Focal Epilepsy", *Scientific Data* 2025.
- Radford A. et al., "Learning Transferable Visual Models From Natural Language Supervision" (CLIP), ICML 2021.
- Stage 6 Idea 4 (`kaggle/stage6_ssl.py`, `STAGE6_PRELIM_REVIEW.md`); stage 9 (`STAGE9_DESIGN.md`).
