# Stage 5, Idea E: one-shot personalisation

70 held-out patients with >= 2 seizures (all96), 606 later seizures, 4578 h after offset_1 + 60 s. alpha = 0.5. stage5de-engine 2026-12-05. Bars fixed in STAGE5DE_SPEC.md.

| Test | Bar | Result | 95% interval | Verdict |
| --- | --- | --- | --- | --- |
| E1 S_hybrid - S_shared (patient-weighted, 24 false / 24 h); and S_hybrid - all106 | >= +0.05, lower bound > 0; and >= 0 | -0.016; -0.079 | -0.057 to 0.033 | fail |
| E2 S_hybrid - S_hybrid_x (other patient's template) | > 0, lower bound > 0 | 0.017 | -0.010 to 0.045 | fail |

Patient-weighted sensitivity (pooled in brackets) on post-Seizure-1 recordings:

| Score | 6 / 24 h | 12 / 24 h | 24 / 24 h | 50 / 24 h |
| --- | --- | --- | --- | --- |
| S_shared | 0.374 (0.249) | 0.441 (0.347) | 0.610 (0.485) | 0.707 (0.624) |
| P | 0.077 (0.043) | 0.176 (0.124) | 0.322 (0.269) | 0.470 (0.449) |
| S_hybrid | 0.325 (0.248) | 0.493 (0.361) | 0.594 (0.467) | 0.720 (0.640) |
| S_hybrid_x | 0.304 (0.231) | 0.464 (0.348) | 0.577 (0.457) | 0.712 (0.622) |
| all106 | 0.455 (0.368) | 0.547 (0.470) | 0.673 (0.584) | 0.776 (0.729) |

Subgroups at 24 false / 24 h (patient-weighted):

| Subgroup | Patients | S_shared | P | S_hybrid | S_hybrid_x | all106 |
| --- | --- | --- | --- | --- | --- | --- |
| later seizure in the same recording as Seizure #1 | 30 | 0.596 | 0.436 | 0.582 | 0.559 | 0.609 |
| later seizure in a subsequent recording | 58 | 0.601 | 0.286 | 0.591 | 0.569 | 0.674 |
| concordant (one seizure type) | 29 | 0.651 | 0.540 | 0.615 | 0.615 | 0.601 |
| discordant (more than one type) | 41 | 0.579 | 0.138 | 0.581 | 0.567 | 0.718 |
| top-5-seizure patients removed | 65 | 0.633 | 0.351 | 0.634 | 0.616 | 0.687 |

Templates built (>= 5 valid ictal s in Seizure #1): 69 of 70.

Partition (feature: folds / 5, patient-identifiability AUROC):

- **F_shared** (mean identifiability 0.619; families {'EEG': 57, 'motion': 3}): A:e1_rms 5 / 0.652, A:e1_rms~m10 5 / 0.657, A:e1_a 5 / 0.652, A:e1_rms~dev 5 / 0.517, A:e1_b~m10 4 / 0.642, A:e1_b 4 / 0.637, A:e1_d~m10 4 / 0.661, A:e0_rms~m10 3 / 0.652, A:e1_th~m10 3 / 0.690, A:e0_ll~dev 3 / 0.516, A:e1_a~m10 2 / 0.671, A:e1_b~dev 2 / 0.515, A:acc_e~m10 2 / 0.635, A:e0_g~dev 2 / 0.515, A:e1_th 2 / 0.669, A:e1_ll~dev 1 / 0.516, A:e1_g~dev 1 / 0.514, A:e0_b~dev 1 / 0.515, A:e1_d 1 / 0.639, A:e0_a~m10 1 / 0.672, A:e0_a 1 / 0.656, A:e0_rms 1 / 0.648, A:e1_g 1 / 0.625, A:acc_e 1 / 0.630
- **F_pers** (mean identifiability 0.609; families {'EEG': 88, 'ECG': 13, 'motion': 17, 'EMG': 2}): A:slow1~m10 5 / 0.637, B:rp_th 5 / 0.616, B:hr_mean 5 / 0.659, A:slow0~m10 5 / 0.624, B:rp_th_1 5 / 0.625, B:rp_th_0 5 / 0.604, A:slow1~dev 5 / 0.507, B:rp_g_1 5 / 0.617, A:slow1 5 / 0.613, B:ap_exp_1 5 / 0.617, B:rp_b_1 5 / 0.632, B:ap_exp 5 / 0.619, B:rp_g_0 5 / 0.613, B:sp_ent_1 5 / 0.619, B:gyr_c 4 / 0.653, B:rp_b 4 / 0.636, A:gyr_c~dev 3 / 0.510, A:hr~m10 3 / 0.657, A:gyr_e~dev 3 / 0.515, A:slow0 3 / 0.600, A:e1_g~dev 3 / 0.514, B:rp_a 3 / 0.633, B:acc_c 3 / 0.653, A:hr~dev 2 / 0.512, B:rp_g 2 / 0.617, B:rp_a_1 2 / 0.636, B:act_frac 2 / 0.609, B:rmssd 2 / 0.678, A:acc_e~dev 1 / 0.516, A:acc_c~dev 1 / 0.518

Leakage rules (checked in code):

- 1. Held-out patients never enter discovery, set selection (F_c, F_shared, F_pers), LightGBM training, z_train, control-template draws or random-set draws (each fold uses its 4 training folds only).
- 2. Per-patient normalisation (Idea E) uses only that patient's unlabelled data up to offset_1 + 60 s.
- 3. Every model, set, scaling and weight is fitted on training patients only; nothing is tuned on held-out patients.
- 4. Table B values come from the previous complete minute; Table A context windows are causal and never cross a run.
- 5. Idea E: only [onset_1, offset_1] of Seizure #1 is read for the template; scoring and evaluation use t > offset_1 + 60 s.
- 6. The test split sub-097..125 is refused by patient_set() and never downloaded.
