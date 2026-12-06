# Stage 6, Researcher 2b: Idea 4 pilot (SSL raw-signal encoder)

stage6-R2b 2026-12-05. Pilot folds [0], device cuda (2 GPU used), runtime 20 min, peak RAM 9.1 GB, model parameters 187361.

Rules: Pilot on the held-out fold(s) in PILOT_FOLDS (default fold 0, about 19 patients); pooled event sensitivity at 24 / 24 h primary, 6 / 24 h secondary; patient bootstrap 95 % intervals. SSL benefit: C (SSL + fine-tune) - A (scratch) >= +0.05 with lower bound > 0 at 24 / 24 h. Competitive: C - LightGBM-all >= -0.02 (point estimate) at 24 / 24 h. GO: benefit and competitive. CONDITIONAL GO: C - A >= +0.03 and C - LightGBM-eeg >= 0 (point estimates): run all five folds before deciding. NO-GO otherwise.

**Decision: NO-GO**  C_minus_A=0.155, C_minus_A_lower=-0.008, C_minus_lgb_all=-0.186, C_minus_lgb_eeg=-0.021, n_test_patients=20

| Score | Se @ 6.0/24h | Se @ 24.0/24h | per-second AUROC |
| --- | --- | --- | --- |
| A_scratch | 0.247 | 0.423 | 0.734 |
| B_probe | 0.278 | 0.505 | 0.877 |
| C_finetune | 0.268 | 0.577 | 0.844 |
| lgb_all | 0.619 | 0.763 | 0.933 |
| lgb_eeg | 0.464 | 0.598 | 0.871 |

| Difference | @ 6.0/24h (95 % CI) | @ 24.0/24h (95 % CI) |
| --- | --- | --- |
| C_finetune-A_scratch | +0.021 (-0.062 to +0.221) | +0.155 (-0.008 to +0.280) |
| B_probe-A_scratch | +0.031 (-0.119 to +0.204) | +0.082 (-0.167 to +0.316) |
| C_finetune-lgb_all | -0.351 (-0.524 to -0.052) | -0.186 (-0.433 to +0.059) |
| C_finetune-lgb_eeg | -0.196 (-0.416 to +0.096) | -0.021 (-0.291 to +0.241) |
| A_scratch-lgb_eeg | -0.216 (-0.420 to -0.036) | -0.175 (-0.396 to +0.040) |

- fold0_train: 76 training / 20 held-out patients, inference 26.1 us per window; last SSL loss 2.569

Timing (min): fetch_and_build 39.43, sample 1.78, lgb_all 0.5, lgb_eeg 0.39, gather_unlab 0.6, gather_lab 0.1, ssl_pretrain 2.07, train_A_scratch 2.01, train_B_probe 1.59, train_C_finetune 2.02, candidates 0.18, eval 0.22
