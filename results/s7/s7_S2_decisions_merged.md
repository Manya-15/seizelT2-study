# Stage 7 · session S2

Role: detector layer, primary: onset weighting and hard-negative components vs the baseline detector (part A).

96 training patients, stage7-sessions 2026-12-06, runtime 69 min, peak RAM 3.2 GB, GPUs found: 0 (none used: gradient boosting on CPU).

Baseline check (compared across sessions by the consolidator): {'fingerprint_all': '0e6abc5f8523c7ae', 'per_second_auc_all': 0.9039040325999803, 'b0_k24_se_pooled_all': 0.6709401709401709, 'n_training_rows': 1287943, 'n_positive_rows': 41798}

## A. Detector components (each vs the stage-6 detector `all`)

Decisions: **{'A-onset': 'FAIL', 'A-hn1': 'FAIL', 'A-hn3': 'FAIL', 'A-full': 'not justified (reported as ablation only)'}**

Hard-negative rows per fold: {'0': 128143, '1': 126974, '2': 126105, '3': 117821, '4': 128233}; onset rows up-weighted: 11872. Fit time (min): {'onset': 3.6, 'hn1': 3.8, 'hn3': 3.7, 'full': 3.9}. every arm is the same 300-tree LightGBM: inference cost is unchanged; overhead is in training.

| Arm | AUROC | B0 k=2.0: Se / med TTA | B0 k=6.0: Se / med TTA | B0 k=24.0: Se / med TTA | Idea 1 v2 k=1.0: comp / Se_pw / med TTA | Idea 1 v2 k=2.0: comp / Se_pw / med TTA | Idea 1 v2 k=6.0: comp / Se_pw / med TTA |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | 0.904 | 0.325 / 24 | 0.447 / 18 | 0.671 / 11 | 0.70 / 0.416 / 29 | 0.76 / 0.440 / 28 | 0.85 / 0.530 / 23 |
| onset | 0.903 | 0.318 / 24 | 0.443 / 20 | 0.625 / 11 | 0.63 / 0.459 / 28 | 0.72 / 0.499 / 29 | 0.81 / 0.546 / 23 |
| hn1 | 0.898 | 0.288 / 27 | 0.395 / 21 | 0.574 / 14 | 0.73 / 0.411 / 31 | 0.82 / 0.420 / 30 | 0.89 / 0.506 / 28 |
| hn3 | 0.889 | 0.248 / 29 | 0.346 / 27 | 0.584 / 16 | 0.80 / 0.308 / 34 | 0.85 / 0.361 / 34 | 0.87 / 0.474 / 31 |
| full | 0.886 | 0.231 / 30 | 0.323 / 24 | 0.527 / 15 | 0.75 / 0.356 / 32 | 0.76 / 0.394 / 31 | 0.85 / 0.501 / 29 |

| Arm - all | measure | B0 k=2.0 | B0 k=6.0 | B0 k=24.0 |
| --- | --- | --- | --- | --- |
| onset | se_pooled | -0.007 (-0.027 to +0.015) | -0.004 (-0.032 to +0.024) | -0.046 (-0.089 to -0.004) |
| onset | tta_paired_median | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) |
| hn1 | se_pooled | -0.037 (-0.063 to -0.003) | -0.053 (-0.088 to -0.016) | -0.097 (-0.154 to -0.031) |
| hn1 | tta_paired_median | +1.0 (+0.0 to +2.0) | +1.0 (+0.0 to +2.0) | +1.0 (+0.0 to +2.0) |
| hn3 | se_pooled | -0.077 (-0.121 to -0.034) | -0.101 (-0.139 to -0.059) | -0.087 (-0.163 to -0.023) |
| hn3 | tta_paired_median | +3.0 (+2.0 to +4.0) | +4.0 (+1.0 to +6.0) | +4.0 (+3.0 to +5.0) |
| full | se_pooled | -0.094 (-0.140 to -0.044) | -0.124 (-0.170 to -0.067) | -0.144 (-0.249 to -0.048) |
| full | tta_paired_median | +4.0 (+2.0 to +6.0) | +3.0 (+1.0 to +5.0) | +3.0 (+2.0 to +4.0) |

| Arm - all | measure | Idea 1 v2 k=1.0 | Idea 1 v2 k=2.0 | Idea 1 v2 k=6.0 |
| --- | --- | --- | --- | --- |
| onset | se_pw | +0.043 (-0.017 to +0.110) | +0.059 (+0.001 to +0.127) | +0.016 (-0.019 to +0.057) |
| onset | comp | -0.06 (-0.14 to +0.00) | -0.04 (-0.11 to +0.04) | -0.04 (-0.10 to +0.03) |
| onset | tta_paired_median | +0.0 (-1.0 to +0.0) | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) |
| hn1 | se_pw | -0.006 (-0.078 to +0.076) | -0.019 (-0.092 to +0.064) | -0.024 (-0.091 to +0.047) |
| hn1 | comp | +0.04 (-0.08 to +0.15) | +0.06 (-0.04 to +0.16) | +0.04 (-0.04 to +0.13) |
| hn1 | tta_paired_median | +2.0 (+1.0 to +4.0) | +2.0 (+1.0 to +3.0) | +3.0 (+2.0 to +4.0) |
| hn3 | se_pw | -0.108 (-0.209 to -0.016) | -0.079 (-0.185 to +0.023) | -0.056 (-0.136 to +0.026) |
| hn3 | comp | +0.10 (-0.01 to +0.22) | +0.09 (-0.01 to +0.18) | +0.03 (-0.06 to +0.11) |
| hn3 | tta_paired_median | +6.0 (+3.0 to +9.0) | +5.0 (+2.0 to +7.0) | +6.0 (+2.0 to +7.0) |
| full | se_pw | -0.060 (-0.145 to +0.026) | -0.046 (-0.130 to +0.043) | -0.029 (-0.110 to +0.056) |
| full | comp | +0.05 (-0.05 to +0.15) | +0.00 (-0.10 to +0.11) | +0.00 (-0.10 to +0.09) |
| full | tta_paired_median | +3.0 (+0.0 to +4.0) | +3.5 (+0.0 to +4.0) | +4.0 (+2.0 to +5.0) |


Timing (min): fetch_and_build 39.79, sample_and_cache 2.61, fit_all 3.73, fit_base 3.73, predict_all 3.63, score_base 3.8, u_all 1.4, hn_inner_fit 3.79, hn_inner_score 8.27, hn_mining 12.6, fit_onset 3.63, fit_hn1 3.78, fit_hn3 3.7, fit_full 3.94, predict_onset 3.81, predict_hn1 3.27, predict_hn3 3.11, predict_full 3.26, u_onset 1.37, u_hn1 1.38, u_hn3 1.38, u_full 1.42, part_A 56.9

## Decisions of this session (final recommendations come from the consolidator)

- A: {'A-onset': 'FAIL', 'A-hn1': 'FAIL', 'A-hn3': 'FAIL', 'A-full': 'not justified (reported as ablation only)'}
