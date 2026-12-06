# Stage 6, Researcher 2: GO/NO-GO report

96 training patients, held-out-patient folds, seed 20261118. stage6-R2 2026-12-05. GPU: 2 x Tesla T4, Tesla T4. Runtime 67 min, peak RAM 5.3 GB. Fingerprint(all) `61469e1d829ae571`.

| Idea | Decision (pre-registered rule) | Criteria |
| --- | --- | --- |
| Idea 5 | **NO-GO** | cost=False, gain_scenarios=['no_ecg'], gain=False, mean_vs_routing=0.004273504273504286 |
| Idea 6 | **NO-GO** | best_lambda=tp2, diff_vs_bce_24=-0.008547008547008517, lower_bound=-0.057301181452135065, gap_vs_lightgbm_24=-0.0854700854700855 |
| Idea 8 | **NO-GO (blocked, not tested)** | tested=False |

## Idea 5

Rules: Primary level 24 false / 24 h, secondary 6. Difference = augmented - unchanged detector, pooled event sensitivity, patient bootstrap 95 % interval. Cost: at scenario 'none' the augmented detector's lower bound must be > -0.02. Gain: >= +0.05 with lower bound > 0 in at least two of no_ecg, no_mov, no_eeg1, eeg_only at 24 / 24 h. Versus routing (detector retrained without the missing block): mean difference over the four scenarios >= -0.02. GO: cost, gain and routing. CONDITIONAL GO: cost and gain only (routing is as good: the cheaper single-model story is the contribution). NO-GO otherwise.

| Score | Se @ 6.0/24h | Se @ 24.0/24h | per-second AUROC |
| --- | --- | --- | --- |
| base_none_all | 0.452 | 0.655 | 0.903 |
| aug_none_all | 0.415 | 0.620 | 0.899 |
| base_no_ecg_all | 0.292 | 0.494 | 0.878 |
| aug_no_ecg_all | 0.261 | 0.546 | 0.877 |
| route_no_ecg_all | 0.296 | 0.513 | 0.877 |
| base_no_mov_all | 0.276 | 0.538 | 0.857 |
| aug_no_mov_all | 0.406 | 0.623 | 0.887 |
| route_no_mov_all | 0.385 | 0.608 | 0.887 |
| base_no_eeg1_all | 0.298 | 0.560 | 0.863 |
| aug_no_eeg1_all | 0.407 | 0.611 | 0.880 |
| route_no_eeg1_all | 0.402 | 0.625 | 0.881 |
| base_eeg_only_all | 0.274 | 0.513 | 0.851 |
| aug_eeg_only_all | 0.291 | 0.523 | 0.864 |
| route_eeg_only_all | 0.318 | 0.538 | 0.869 |

| Difference | @ 6.0/24h (95 % CI) | @ 24.0/24h (95 % CI) |
| --- | --- | --- |
| aug_none_all-base_none_all | -0.037 (-0.086 to +0.004) | -0.036 (-0.095 to +0.009) |
| aug_no_ecg_all-base_no_ecg_all | -0.031 (-0.069 to +0.044) | +0.051 (+0.004 to +0.079) |
| aug_no_ecg_all-route_no_ecg_all | -0.036 (-0.060 to +0.011) | +0.033 (-0.004 to +0.055) |
| aug_no_mov_all-base_no_mov_all | +0.130 (+0.043 to +0.200) | +0.084 (-0.019 to +0.187) |
| aug_no_mov_all-route_no_mov_all | +0.021 (-0.020 to +0.053) | +0.014 (-0.020 to +0.056) |
| aug_no_eeg1_all-base_no_eeg1_all | +0.110 (+0.038 to +0.164) | +0.051 (-0.006 to +0.135) |
| aug_no_eeg1_all-route_no_eeg1_all | +0.006 (-0.028 to +0.026) | -0.014 (-0.051 to +0.018) |
| aug_eeg_only_all-base_eeg_only_all | +0.017 (-0.048 to +0.115) | +0.010 (-0.079 to +0.114) |
| aug_eeg_only_all-route_eeg_only_all | -0.027 (-0.066 to +0.010) | -0.016 (-0.045 to +0.029) |

## Idea 6

Rules: Difference = MLP(BCE + top-push, best lambda chosen on 6 / 24 h) - MLP(BCE) at 24 / 24 h; the chosen lambda is reported with its own interval at both levels (selection noted as post hoc for the second level). GO: difference >= +0.03 with lower bound > 0 at 24 / 24 h AND the top-push MLP is within 0.02 of LightGBM-all (point estimate) or better. CONDITIONAL GO: difference >= +0.03 with lower bound > 0, but the MLP backbone stays > 0.02 below LightGBM (the loss works; the backbone is the limit). NO-GO otherwise.

| Score | Se @ 6.0/24h | Se @ 24.0/24h | per-second AUROC |
| --- | --- | --- | --- |
| all | 0.452 | 0.655 | 0.903 |
| mlp_bce | 0.379 | 0.578 | 0.863 |
| mlp_tp0.5 | 0.410 | 0.577 | 0.839 |
| mlp_tp2 | 0.419 | 0.570 | 0.804 |
| mlp_tp2_q0.002 | 0.450 | 0.577 | 0.753 |
| mlp_tp2_q0.05 | 0.386 | 0.558 | 0.842 |

| Difference | @ 6.0/24h (95 % CI) | @ 24.0/24h (95 % CI) |
| --- | --- | --- |
| mlp_tp0.5-mlp_bce | +0.031 (-0.000 to +0.077) | -0.001 (-0.050 to +0.067) |
| mlp_tp2-mlp_bce | +0.040 (-0.003 to +0.098) | -0.009 (-0.057 to +0.069) |
| mlp_tp2_q0.002-mlp_bce | +0.071 (+0.020 to +0.138) | -0.001 (-0.067 to +0.081) |
| mlp_tp2_q0.05-mlp_bce | +0.007 (-0.027 to +0.039) | -0.020 (-0.052 to +0.031) |
| mlp_bce-all | -0.073 (-0.109 to -0.023) | -0.077 (-0.125 to -0.027) |
| mlp_tp0.5-all | -0.041 (-0.074 to +0.010) | -0.078 (-0.134 to -0.014) |
| mlp_tp2-all | -0.033 (-0.076 to +0.022) | -0.085 (-0.144 to -0.012) |
| mlp_tp2_q0.002-all | -0.001 (-0.047 to +0.056) | -0.078 (-0.151 to +0.000) |
| mlp_tp2_q0.05-all | -0.066 (-0.108 to -0.018) | -0.097 (-0.137 to -0.046) |

Device cuda, 2 GPU(s) used; MLP parameters 83969; inference 0.09 us per row (one second of recording).

## Idea 8

Idea 8 (one-shot seizure template) is blocked, not tested:
1. Its only positive lead (the stage-5 one-shot result) was found post hoc; stage-5 E1, the pre-registered test, failed
   (difference -0.016, bar +0.05).
2. A confirmatory test needs patients not used to find the lead. On the training split all 96 patients were used;
   the only untouched patients are the locked test split sub-097..125, which this study does not open for exploration.
3. A new data source (another cohort with >= 2 seizures per patient) would be needed. No such source is attached.
Decision: NO-GO for now; revisit only with an external cohort or a pre-registered single use of the locked split.


Timing (min): fetch_and_build 21.86, sample_and_cache 1.97, fit_all 5.13, fit_base 2.57, predict_all 29.32, score_base 2.87, idea5_augment 0.0, idea5_fit_aug 2.56, fit_no_ecg 2.51, fit_no_mov 2.05, fit_no_eeg1 1.9, fit_eeg_only 1.94, idea5_fit_route 8.4, idea5_score 37.81, predict_no_ecg 2.73, predict_no_mov 2.55, predict_no_eeg1 2.69, predict_eeg_only 2.52, candidates 3.97, idea5_eval 3.32, idea5_auc 0.12, idea5 52.22, idea6_train_bce 0.89, idea6_train_tp0.5 1.09, idea6_train_tp2 1.08, idea6_train_tp2_q0.002 1.08, idea6_train_tp2_q0.05 1.08, idea6_eval 1.39, idea6 7.41
