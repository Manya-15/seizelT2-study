# Stage 7 · session S1

Role: threshold layer: baselines (B0, B2, B3, Idea 1 v1) vs Idea 1 v2; settings sensitivity; time-to-alarm (T1, T3).

96 training patients, stage7-sessions 2026-12-06, runtime 53 min, peak RAM 2.9 GB, GPUs found: 0 (none used: gradient boosting on CPU).

Baseline check (compared across sessions by the consolidator): {'fingerprint_all': '0e6abc5f8523c7ae', 'per_second_auc_all': 0.9039040325999803, 'b0_k24_se_pooled_all': 0.6709401709401709, 'n_training_rows': 1287943, 'n_positive_rows': 41798}

## V. Idea 1 v1 vs v2

Decision: **v2 did not help (still used: it removes the grid-edge defect)**. Shape per fold v1 [-0.4, -0.4, -0.4, -0.4, -0.4], v2 [-0.54, -0.54, -0.56, -0.56, -0.56].

| k | v1 comp / Se_pw | v2 comp / Se_pw | B0 comp / Se_pw (same patients, whole record) | v2 - v1 comp |
| --- | --- | --- | --- | --- |
| 0.29 | 0.89 / 0.17 | 0.59 / 0.36 | 0.80 / 0.26 | -0.29 (-0.39 to -0.19) |
| 1.0 | 0.95 / 0.30 | 0.70 / 0.42 | 0.76 / 0.37 | -0.25 (-0.35 to -0.16) |
| 2.0 | 0.96 / 0.40 | 0.76 / 0.44 | 0.70 / 0.45 | -0.20 (-0.29 to -0.11) |
| 6.0 | 0.84 / 0.57 | 0.85 / 0.53 | 0.72 / 0.59 | +0.01 (-0.06 to +0.09) |
| 24.0 | 0.58 / 0.76 | 0.84 / 0.71 | 0.67 / 0.72 | +0.25 (+0.14 to +0.35) |

## T1. Idea 7 with corrected time-to-alarm

Decision: **FAIL**

| Detector | k | Se | alarmed | median TTA (s) | TTA q75 | within 30 s of alarmed |
| --- | --- | --- | --- | --- | --- | --- |
| eeg | 6.0 | 0.355 | 0.355 | 23 | 37 | 0.631 |
| eeg | 24.0 | 0.530 | 0.530 | 14 | 30 | 0.750 |
| ecg | 6.0 | 0.377 | 0.377 | 26 | 45 | 0.592 |
| ecg | 24.0 | 0.547 | 0.547 | 16 | 32 | 0.727 |
| all | 6.0 | 0.460 | 0.460 | 18 | 34 | 0.709 |
| all | 24.0 | 0.658 | 0.658 | 11 | 24 | 0.794 |

| Pair | k | paired median TTA diff (s) | within 30 s of alarmed, diff | co-alarmed seizures |
| --- | --- | --- | --- | --- |
| ecg-eeg | 6.0 | +4.0 (-3.0 to +11.0) | -0.038 (-0.158 to +0.080) | 145 |
| ecg-eeg | 24.0 | +1.0 (-6.0 to +5.5) | -0.023 (-0.127 to +0.066) | 254 |
| all-eeg | 6.0 | -2.0 (-4.0 to +0.0) | +0.078 (+0.004 to +0.143) | 214 |
| all-eeg | 24.0 | -3.0 (-5.0 to -1.0) | +0.044 (-0.024 to +0.105) | 338 |
| all-ecg | 6.0 | -4.0 (-8.0 to +0.0) | +0.117 (+0.013 to +0.215) | 206 |
| all-ecg | 24.0 | -4.0 (-6.0 to +0.0) | +0.068 (-0.011 to +0.150) | 329 |

Stage-6 bias (latency at base level vs at the applied cutoff, same seizures): k=6.0: 5 s -> 18 s (shift +16 s, n=323); k=24.0: 5 s -> 11 s (shift +8 s, n=462)

## T3. Time-to-alarm of post-processors at matched budgets

Decision: **FAIL** {'best_by_sensitivity': {'6.0': 'PP3 cumulative', '24.0': 'PP3 cumulative'}, 'later_by_5s': False}

| Post-processor | k | Se | median TTA (s) | within 10 s | within 30 s |
| --- | --- | --- | --- | --- | --- |
| PP0 8/10 | 6.0 | 0.460 | 18 | 0.145 | 0.326 |
| PP0 8/10 | 24.0 | 0.658 | 11 | 0.312 | 0.523 |
| PP1 5/10 | 6.0 | 0.456 | 18 | 0.148 | 0.322 |
| PP1 5/10 | 24.0 | 0.655 | 11 | 0.319 | 0.527 |
| PP2 15/30 | 6.0 | 0.462 | 19 | 0.127 | 0.326 |
| PP2 15/30 | 24.0 | 0.668 | 14 | 0.264 | 0.527 |
| PP3 cumulative | 6.0 | 0.487 | 22 | 0.131 | 0.326 |
| PP3 cumulative | 24.0 | 0.671 | 12 | 0.311 | 0.544 |

| vs PP0 | k | Se diff | paired median TTA diff (s) |
| --- | --- | --- | --- |
| PP1 5/10 | 6.0 | -0.004 (-0.009 to +0.000) | +0.0 (+0.0 to +0.0) |
| PP1 5/10 | 24.0 | -0.003 (-0.013 to +0.009) | +0.0 (+0.0 to +0.0) |
| PP2 15/30 | 6.0 | +0.001 (-0.003 to +0.007) | +0.0 (+0.0 to +0.0) |
| PP2 15/30 | 24.0 | +0.010 (+0.002 to +0.020) | +0.0 (+0.0 to +0.0) |
| PP3 cumulative | 6.0 | +0.027 (-0.004 to +0.058) | +1.0 (+1.0 to +2.0) |
| PP3 cumulative | 24.0 | +0.013 (-0.014 to +0.040) | +0.0 (+0.0 to +1.0) |


Timing (min): fetch_and_build 31.87, sample_and_cache 3.17, fit_all 3.17, fit_eeg 2.42, fit_ecg 0.97, fit_base 6.57, predict_all 3.79, predict_eeg 3.35, predict_ecg 2.93, score_base 10.27, u_all 7.18, part_V 2.82, part_M 4.75, u_eeg 2.39, u_ecg 2.22, part_SENS 16.01, part_T1 3.32, u_pp_cum 1.01, part_T3 4.59

## M. Idea 1 v2 against the baselines

Decision: **M: FAIL; M-B2: FAIL (B2 does as well)**

Nominal budgets (all on the Idea-1-evaluable patients, after T_c):

| Method | k=0.29: comp / Se_pw / med TTA | k=1.0: comp / Se_pw / med TTA | k=2.0: comp / Se_pw / med TTA | k=6.0: comp / Se_pw / med TTA | k=24.0: comp / Se_pw / med TTA |
| --- | --- | --- | --- | --- | --- |
| v2 | 0.59 / 0.36 / 30 | 0.70 / 0.42 / 29 | 0.76 / 0.44 / 28 | 0.85 / 0.53 / 23 | 0.84 / 0.71 / 14 |
| B0 | 0.80 / 0.28 / 35 | 0.71 / 0.39 / 28 | 0.70 / 0.46 / 24 | 0.70 / 0.63 / 18 | 0.65 / 0.75 / 11 |
| B2 | 0.16 / 0.54 / 24 | 0.35 / 0.54 / 24 | 0.37 / 0.59 / 20 | 0.38 / 0.67 / 16 | 0.35 / 0.78 / 10 |
| B3 | 0.51 / 0.36 / 29 | 0.66 / 0.36 / 29 | 0.76 / 0.36 / 29 | 0.95 / 0.36 / 29 | 1.00 / 0.36 / 29 |

Matched pooled false-alarm rate:

| k | v2 rate | B0 budget / rate | v2 - B0 comp | v2 - B0 Se_pw | B2 rank j / rate | v2 - B2 comp | v2 - B2 Se_pw |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.29 | 0.85 | 0.80 / 0.85 | +0.09 (-0.04 to +0.23) | -0.006 (-0.101 to +0.092) | 0 / 1.54 (not matched) | +0.15 (+0.08 to +0.24) | -0.028 (-0.058 to -0.005) |
| 1.0 | 1.19 | 1.09 / 1.19 | +0.05 (-0.09 to +0.18) | +0.013 (-0.068 to +0.095) | 0 / 1.54 (not matched) | +0.08 (+0.01 to +0.15) | +0.026 (-0.004 to +0.066) |
| 2.0 | 1.65 | 1.52 / 1.65 | -0.03 (-0.16 to +0.10) | -0.004 (-0.090 to +0.079) | 0 / 1.54 | +0.00 (-0.04 to +0.04) | +0.050 (+0.018 to +0.092) |
| 6.0 | 3.35 | 3.32 / 3.35 | -0.03 (-0.14 to +0.09) | -0.013 (-0.084 to +0.057) | 1 / 3.20 | +0.01 (-0.04 to +0.08) | -0.006 (-0.045 to +0.027) |
| 24.0 | 16.30 | 16.19 / 16.29 | -0.01 (-0.13 to +0.10) | -0.020 (-0.064 to +0.021) | 9 / 16.28 | +0.04 (-0.04 to +0.11) | -0.003 (-0.023 to +0.016) |

'not matched': even the baseline's strictest setting alarms more than v2; that k is excluded from the rule.

## SENS. Idea 1 v2 settings sensitivity (descriptive)

| Variant | k=0.29: comp / Se_pw / med TTA | k=1.0: comp / Se_pw / med TTA | k=2.0: comp / Se_pw / med TTA | k=6.0: comp / Se_pw / med TTA | k=24.0: comp / Se_pw / med TTA |
| --- | --- | --- | --- | --- | --- |
| v2 (primary) | 0.59 / 0.36 / 30 | 0.70 / 0.42 / 29 | 0.76 / 0.44 / 28 | 0.85 / 0.53 / 23 | 0.84 / 0.71 / 14 |
| T_c 12 h | 0.39 / 0.39 / 28 | 0.51 / 0.43 / 27 | 0.63 / 0.44 / 26 | 0.71 / 0.57 / 23 | 0.65 / 0.73 / 15 |
| T_c 48 h | 0.63 / 0.39 / 31 | 0.75 / 0.41 / 30 | 0.79 / 0.47 / 30 | 0.89 / 0.58 / 26 | 0.89 / 0.72 / 16 |
| delta 0.2 | 0.56 / 0.38 / 30 | 0.66 / 0.42 / 28 | 0.75 / 0.46 / 28 | 0.85 / 0.54 / 23 | 0.81 / 0.72 / 14 |
| base level 150 | 0.61 / 0.36 / 29 | 0.71 / 0.41 / 29 | 0.78 / 0.44 / 27 | 0.82 / 0.54 / 23 | 0.73 / 0.73 / 14 |
| base level 300 | 0.46 / 0.38 / 27 | 0.59 / 0.41 / 28 | 0.73 / 0.42 / 27 | 0.86 / 0.46 / 26 | 0.90 / 0.69 / 18 |
| detector eeg | 0.61 / 0.25 / 31 | 0.76 / 0.27 / 31 | 0.85 / 0.30 / 27 | 0.91 / 0.41 / 27 | 0.89 / 0.63 / 20 |
| detector ecg | 0.70 / 0.21 / 42 | 0.70 / 0.27 / 34 | 0.77 / 0.29 / 36 | 0.81 / 0.37 / 30 | 0.82 / 0.57 / 19 |

## Decisions of this session (final recommendations come from the consolidator)

- V: {'decision': 'v2 did not help (still used: it removes the grid-edge defect)', 'criteria': {'comp24_v1': 0.5822784810126582, 'comp24_v2': 0.8354430379746836, 'xi_v2': {'0': -0.54, '1': -0.54, '2': -0.56, '3': -0.56, '4': -0.56}}}
- M: {'M': 'FAIL', 'M-B2': 'FAIL (B2 does as well)', 'criteria': {'compliance_gain': False, 'sensitivity_noninferior': False, 'beats_b2': False, 'matched_k_b0': [1.0, 2.0, 6.0], 'matched_k_b2': [2.0]}, 'decision': 'M: FAIL; M-B2: FAIL (B2 does as well)'}
- SENS: {'decision': 'descriptive (no rule)'}
- T1: {'decision': 'FAIL', 'criteria': {'any_pair_5s_both_k': False}}
- T3: {'decision': 'FAIL', 'criteria': {'best_by_sensitivity': {'6.0': 'PP3 cumulative', '24.0': 'PP3 cumulative'}, 'later_by_5s': False}}
