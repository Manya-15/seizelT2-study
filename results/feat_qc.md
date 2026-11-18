# Feature pipeline QC: sub-004, sub-090, sub-091

Built with `scripts/build_feats.py --subs sub-004,sub-090,sub-091 --jobs 3` (code in `src/feats.py`). All numbers below were computed from `data/feat/*.parquet` and `data/feat/_log.csv` by `scratch/feat/qc.py` and `scratch/feat/qc_md.py`. This is a plumbing check on 3 patients and 13 seizures. It says the features are computed and move during seizures. It is not evidence for or against P1 or P2.

## 1. What was written

| sub | runs | hours | A_rows | B_rows | A_cols | B_cols | seizures | sz_seconds | events_sz_seconds | n_on | impd_seconds | dup_keys | inf_values |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sub-004 | 1 | 18.50 | 66600 | 1110 | 31 | 55 | 4 | 314 | 314 | 4 | 0 | 0 | 0 |
| sub-090 | 4 | 3.55 | 12780 | 215 | 31 | 55 | 4 | 1685 | 1685 | 4 | 0 | 0 | 0 |
| sub-091 | 5 | 1.06 | 3812 | 65 | 31 | 55 | 5 | 285 | 285 | 5 | 0 | 0 | 0 |

- Table A has one row per recorded second and Table B one row per started minute. Seizure seconds in Table A equal the summed seizure durations in the events files for all three patients, and `n_on` sums to 13 seizures.
- No duplicate (run, t) or (run, m) keys and no infinite values.
- `sz_id` order was checked against `data/index/events_all.csv` for all 96 training patients (702 seizures): 0 patients mismatch. Events only; the test split was not read.
- Signal lengths agreed with `recordingDuration` in every run (no length mismatch logged). None of these runs has an impedance-check row, so the `impd` label path was exercised only by the stress test in section 4 and by a synthetic unit check (a negative-duration row labels [onset+duration, onset]).

## 2. Fraction of NaN per column

Table A (columns not listed are 0 in all three patients):

| column | sub-004 | sub-090 | sub-091 |
|---|---|---|---|
| hr | 0.165 | 0.018 | 0.041 |
| acc_e | 0.000 | 1.000 | 1.000 |
| acc_c | 0.000 | 1.000 | 1.000 |
| gyr_e | 0.000 | 1.000 | 1.000 |
| gyr_c | 0.000 | 1.000 | 1.000 |

Table B (columns not listed are 0 in all three patients; per-channel `_0` / `_1` EEG columns have the same NaN fraction as the unsuffixed ones here):

| column | sub-004 | sub-090 | sub-091 |
|---|---|---|---|
| rp_d | 0.000 | 0.005 | 0.000 |
| rp_th | 0.000 | 0.005 | 0.000 |
| rp_a | 0.000 | 0.005 | 0.000 |
| rp_b | 0.000 | 0.005 | 0.000 |
| rp_g | 0.000 | 0.005 | 0.000 |
| tot_lp | 0.000 | 0.005 | 0.000 |
| pk_f | 0.000 | 0.005 | 0.000 |
| pk_pw | 0.000 | 0.005 | 0.000 |
| sp_ent | 0.000 | 0.005 | 0.000 |
| ll | 0.000 | 0.005 | 0.000 |
| ap_exp | 0.000 | 0.005 | 0.000 |
| hr_mean | 0.034 | 0.005 | 0.000 |
| hr_sd | 0.034 | 0.005 | 0.000 |
| rmssd | 0.041 | 0.005 | 0.000 |
| hr_slope | 0.054 | 0.005 | 0.015 |
| acc_e | 0.000 | 1.000 | 1.000 |
| acc_c | 0.000 | 1.000 | 1.000 |
| gyr_e | 0.000 | 1.000 | 1.000 |
| gyr_c | 0.000 | 1.000 | 1.000 |
| act_frac | 0.000 | 1.000 | 1.000 |

- sub-090 and sub-091 have no motion file at all, so all motion columns are NaN with `has_mov` = 0. Motion features exist for sub-004 only.
- The 1 NaN EEG minute in sub-090 is a final partial minute with fewer than 10 usable windows (partial final minutes: 4 in sub-090, 5 in sub-091).

## 3. Heart rate

| sub | hr_p5 | hr_median | hr_p95 | hr_min | hr_max | hr_ok_frac | B_hr_mean_median | B_rmssd_median | B_ecg_ok_mean |
|---|---|---|---|---|---|---|---|---|---|
| sub-004 | 56.03 | 66.54 | 85.83 | 47.39 | 118.37 | 0.84 | 69.24 | 25.43 | 0.86 |
| sub-090 | 80.40 | 84.44 | 102.68 | 77.13 | 119.04 | 0.98 | 84.49 | 3.51 | 0.99 |
| sub-091 | 51.40 | 55.97 | 76.76 | 46.45 | 89.22 | 0.96 | 56.54 | 42.78 | 0.96 |

`hr_*` are over Table A seconds with `hr_ok` = 1 (beats/min); `B_*` are medians / means over Table B minutes (`rmssd` in ms).

## 4. Speed and memory

| sub | runs | builds | hours | sec_fastest | sec_slowest | s_per_h_fastest | s_per_h_slowest | peak_mb |
|---|---|---|---|---|---|---|---|---|
| sub-004 | 1 | 3 | 18.50 | 17.69 | 24.38 | 0.96 | 1.32 | 726 |
| sub-090 | 4 | 3 | 3.55 | 4.62 | 7.18 | 1.30 | 2.02 | 151 |
| sub-091 | 5 | 4 | 1.06 | 0.91 | 3.67 | 0.86 | 3.47 | 154 |

- The three patients were built more than once; per run the fastest and slowest logged times are shown. Over all 23.1 recorded hours: 1.00 to 1.52 s of compute per recorded hour per process (target 6), peak resident memory 726 MB (target 2,500). Times include reading the EDF files.
- Stress test outside the three pilot patients (output kept in `scratch/feat/outcold`, not in `data/feat`): sub-016 3 runs, 48.0 h, 34 s = 0.71 s/h, 0 problems logged; sub-042 10 runs, 73.2 h, 48 s = 0.65 s/h, 0 problems logged. Longest run 23.2 h, peak 961 MB (both patients in one process). These runs include runs with no ECG/EMG and motion files holding only one device or no gyroscope; all were handled.
- Caveat: the files had been written or read shortly before, so they were probably in the operating-system file cache. With a cold disk, reading about 11 MB per recorded hour is added. Timing also moved by 52% between builds, with other jobs running on the machine.
- A damaged copy of sub-091 (garbage ECG file, EEG file cut in half, EMG file deleted, a run with events only, ECG 5 s short, EMG 400 s short, a borrowed one-device motion file) was built without a crash: every problem was logged and the affected features were NaN with flag 0.

## 5. Do the features respond to seizures? (Table A)

For each seizure: mean of the feature over its seizure rows minus the mean over the 5 minutes before it (rows onset-300 .. onset-2 of the same run, outside any seizure or impedance check). 12 of 13 seizures are evaluable; the other starts 5 s into its run (sub-090 run 2) and has no baseline. `median_diff` is the median over seizures (log10 units, except `hr` in beats/min); `n_up` counts seizures where the feature rose; `median_z` is the difference divided by the SD of the 5-minute baseline; the last three columns are per-patient medians of the difference.

| feature | n_seizures | pre_mean | ictal_mean | median_diff | n_up | median_z | sub-004 | sub-090 | sub-091 |
|---|---|---|---|---|---|---|---|---|---|
| e0_d | 12 | 1.101 | 1.460 | 0.268 | 11 | 0.981 | 0.106 | 0.732 | 0.329 |
| e0_th | 12 | 0.837 | 1.261 | 0.418 | 11 | 1.463 | 0.246 | 0.850 | 0.496 |
| e0_a | 12 | 0.833 | 1.396 | 0.636 | 10 | 2.478 | 0.046 | 1.011 | 0.899 |
| e0_b | 12 | 1.055 | 1.875 | 0.891 | 10 | 4.354 | 0.087 | 0.849 | 1.373 |
| e0_g | 12 | 0.599 | 1.616 | 0.927 | 10 | 3.266 | 0.121 | 0.729 | 2.010 |
| e0_ll | 12 | 3.040 | 3.493 | 0.451 | 10 | 4.366 | 0.058 | 0.394 | 0.801 |
| e0_rms | 12 | 0.868 | 1.218 | 0.459 | 10 | 4.663 | 0.049 | 0.446 | 0.554 |
| e1_d | 12 | 1.681 | 2.081 | 0.359 | 10 | 1.167 | 0.534 | 0.436 | 0.279 |
| e1_th | 12 | 1.417 | 1.923 | 0.463 | 11 | 1.604 | 0.733 | 0.809 | 0.364 |
| e1_a | 12 | 1.341 | 1.968 | 0.675 | 11 | 2.590 | 0.498 | 0.883 | 0.751 |
| e1_b | 12 | 1.475 | 2.221 | 0.805 | 10 | 3.956 | 0.159 | 0.748 | 1.210 |
| e1_g | 12 | 0.885 | 1.861 | 0.826 | 9 | 3.155 | 0.134 | 0.459 | 2.027 |
| e1_ll | 12 | 3.229 | 3.645 | 0.405 | 10 | 4.684 | 0.104 | 0.305 | 0.747 |
| e1_rms | 12 | 1.118 | 1.460 | 0.357 | 11 | 3.687 | 0.234 | 0.320 | 0.470 |
| hr | 12 | 69.913 | 85.230 | 15.109 | 12 | 7.109 | 12.311 | 6.266 | 25.542 |
| emg | 12 | 1.008 | 1.354 | 0.225 | 9 | 3.150 | -0.021 | 0.108 | 0.814 |
| acc_e | 4 | -2.759 | -2.660 | 0.052 | 2 | 0.175 | 0.052 | n/a | n/a |
| acc_c | 4 | -2.615 | -2.494 | 0.012 | 2 | 0.028 | 0.012 | n/a | n/a |
| gyr_e | 4 | -2.041 | -1.996 | -0.015 | 2 | 0.041 | -0.015 | n/a | n/a |
| gyr_c | 4 | -1.977 | -1.916 | -0.057 | 2 | -0.063 | -0.057 | n/a | n/a |

Per seizure (differences, seizure minus the 5 min before; `hrok_pre` / `hrok_ict` are the fractions of rows with `hr_ok` = 1 before / during, `bad_ict` the fraction with `bad_eeg` = 1 during; no differences are given for the seizure without a baseline):

| sub | run | sz_id | onset | dur | pre_rows | d_hr | d_e0_ll | d_e1_ll | d_e0_g | d_e1_g | d_emg | d_acc_c | hrok_pre | hrok_ict | bad_ict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sub-004 | 1 | 0 | 1359 | 42 | 299 | 6.59 | -0.14 | -0.06 | -0.31 | -0.23 | -0.18 | -0.09 | 0.54 | 0.64 | 0.00 |
| sub-004 | 1 | 1 | 8300 | 81 | 299 | 10.94 | 0.39 | 0.38 | 0.84 | 0.83 | 0.40 | 0.62 | 0.94 | 0.43 | 0.00 |
| sub-004 | 1 | 2 | 19956 | 106 | 299 | 13.68 | 0.13 | 0.19 | 0.27 | 0.30 | 0.14 | 0.11 | 0.58 | 0.36 | 0.00 |
| sub-004 | 1 | 3 | 26559 | 85 | 299 | 20.21 | -0.01 | 0.02 | -0.03 | -0.03 | -0.21 | -0.16 | 0.34 | 0.44 | 0.00 |
| sub-090 | 1 | 0 | 1721 | 962 | 299 | 2.00 | 0.02 | -0.04 | 0.04 | -0.10 | -0.08 | n/a | 0.99 | 0.94 | 0.00 |
| sub-090 | 2 | 1 | 5 | 377 | 4 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.96 | 0.00 |
| sub-090 | 3 | 2 | 2355 | 170 | 299 | 6.27 | 0.39 | 0.30 | 0.73 | 0.46 | 0.11 | n/a | 1.00 | 1.00 | 0.00 |
| sub-090 | 4 | 3 | 2641 | 176 | 299 | 7.31 | 0.55 | 0.53 | 1.11 | 1.06 | 0.25 | n/a | 1.00 | 0.95 | 0.00 |
| sub-091 | 1 | 0 | 111 | 82 | 110 | 19.98 | 0.97 | 0.84 | 2.15 | 2.09 | 0.60 | n/a | 0.91 | 0.44 | 0.00 |
| sub-091 | 2 | 1 | 240 | 42 | 239 | 25.54 | 0.80 | 0.73 | 2.01 | 2.02 | 0.81 | n/a | 0.96 | 0.86 | 0.00 |
| sub-091 | 3 | 2 | 269 | 51 | 268 | 25.80 | 0.79 | 0.75 | 1.86 | 2.03 | 0.92 | n/a | 0.97 | 1.00 | 0.00 |
| sub-091 | 4 | 3 | 284 | 86 | 283 | 28.95 | 1.05 | 0.93 | 2.51 | 2.47 | 1.19 | n/a | 0.96 | 0.72 | 0.00 |
| sub-091 | 5 | 4 | 294 | 24 | 293 | 16.54 | 0.51 | 0.43 | 1.01 | 0.82 | 0.20 | n/a | 0.97 | 0.92 | 0.00 |

## 6. Same check on Table B

Seizure value = mean over the minutes the seizure touches, weighted by `sz_frac`; baseline = the up to 5 seizure-free minutes before the onset minute (at least 2 required). Short seizures are diluted by the non-seizure part of their minute.

| feature | n_seizures | pre_mean | ictal_mean | median_diff | n_up |
|---|---|---|---|---|---|
| rp_d | 11 | 0.326 | 0.275 | -0.130 | 4 |
| rp_th | 11 | 0.168 | 0.133 | 0.002 | 6 |
| rp_a | 11 | 0.159 | 0.122 | -0.000 | 5 |
| rp_b | 11 | 0.240 | 0.316 | 0.025 | 6 |
| rp_g | 11 | 0.108 | 0.154 | 0.009 | 6 |
| tot_lp | 11 | 2.089 | 2.728 | 0.773 | 9 |
| pk_f | 11 | 9.007 | 9.922 | 1.023 | 9 |
| pk_pw | 11 | 0.361 | 0.461 | 0.069 | 7 |
| sp_ent | 11 | 0.861 | 0.875 | -0.006 | 5 |
| ll | 11 | 3.195 | 3.529 | 0.354 | 8 |
| ap_exp | 11 | 1.085 | 0.541 | -0.234 | 5 |
| hr_mean | 11 | 72.167 | 82.663 | 8.768 | 11 |
| hr_sd | 11 | 4.291 | 7.083 | 2.153 | 8 |
| rmssd | 11 | 30.680 | 25.167 | 0.723 | 6 |
| hr_slope | 11 | 3.812 | 6.442 | 0.949 | 6 |
| ecg_ok | 11 | 0.866 | 0.839 | -0.010 | 4 |
| emg | 11 | 1.022 | 1.248 | 0.109 | 8 |
| acc_e | 4 | -2.753 | -2.719 | 0.027 | 2 |
| acc_c | 4 | -2.619 | -2.541 | -0.002 | 2 |
| gyr_e | 4 | -2.036 | -2.031 | 0.029 | 2 |
| gyr_c | 4 | -1.968 | -1.947 | -0.029 | 2 |
| act_frac | 4 | 0.164 | 0.139 | -0.027 | 2 |
| bad_frac | 11 | 0.000 | 0.000 | 0.000 | 0 |

## 7. What looks off, stated plainly

1. **Heart rate goes missing during seizures.** `hr_ok` inside vs outside seizures: sub-004 0.44 vs 0.84, sub-090 0.95 vs 0.99, sub-091 0.73 vs 0.98. Heart rate rose in 12 of 12 evaluable seizures (median +15.1 beats/min), but that is measured on the seconds that survived. The missingness itself carries seizure information (movement and muscle noise), so a model can learn from `hr_ok` or from NaN patterns; any P1 result should be checked with and without it.
2. **sub-004 has a weak ECG.** 16.5% of its seconds have no heart rate; by hour the usable fraction ranges 0.32 to 0.98. The first valid heart rate in that run is at 255 s. In the plots the QRS complex is only about 50-100 uV and daytime muscle noise is of similar size.
3. **The R-peak detector has no ground truth.** It was judged by eye on plotted segments from these three patients, and its rejection thresholds (RR within 30% of the trailing median, noise index at most 0.10, 3 of the last 5 intervals clean) were set after looking at them. An independent zero-phase detector on four 7-10 minute clean segments gave beat counts within 1.2% and RMSSD 6-14% higher than the pipeline (part of that is its whole-sample timing). Heart rates above roughly 180 beats/min may be rejected as noise; none occur here, so this is untested.
4. **sub-090 has very low beat-to-beat variability.** Median per-minute RMSSD 3.5 ms is below one sample period (3.9 ms at 256 Hz), so it rests on sub-sample peak interpolation and sits at the resolution limit. The heart-rate trace of this patient is visibly metronomic, so it may be real, but RMSSD values this small should not be compared across patients with confidence.
5. **The EEG response in sub-091 looks like muscle, not brain.** Gamma power rose by 2.01 / 2.03 log10 units (about 100x) on the two channels with EMG up 0.81, and in Table B the aperiodic exponent of this patient falls to about zero or below in seizure minutes (seizure-minute values -0.22 to -0.06; baseline 0.77 to 2.00). A flat or rising spectrum is typical of muscle artefact. The table shows the features move; it cannot show they carry cerebral activity.
6. **The EEG response in sub-004 is small and mixed.** Median line-length change +0.06 log10 units on channel 0; two of its four seizures have lower channel-0 line length than their own baseline (differences -0.14 and -0.01), and those baselines were themselves noisy (`hr_ok` before onset 0.54 and 0.34). The 962-s seizure of sub-090 also shows almost no change in any feature (heart rate +2.0 beats/min).
7. **Motion features are essentially unvalidated.** Only sub-004 has a motion file (4 seizures) and there the accelerometer and gyroscope features rose in 2 of 4. The gyroscope unit is unknown (the EDF header says `g`).
8. **`bad_eeg` almost never fires and is not an artefact flag.** Flagged rows: sub-004 10, sub-090 28, sub-091 12; none inside a seizure. It only marks flat lines and saturation plateaus. Seconds with 1-45 Hz RMS above 100 uV on either channel that are NOT flagged: sub-004 0.2%, sub-090 3.9%, sub-091 0.0%. The EDF files are rescaled per file, so the amplifier rail is not known; plateaus near 2,587 uV were seen in sub-090 but samples also exceed that value.
9. **`pk_f` is often not a real peak.** It sits on the 2-Hz lower edge in 35% of sub-004 minutes, 42% of sub-090 minutes, 2% of sub-091 minutes. It is the largest excess over the fitted 1/f line (a raw-spectrum maximum would always be at 2 Hz); the extra column `pk_pw` gives that excess, and where it is small `pk_f` is noise.
10. **`ap_exp` is low and sometimes negative.** Median / 5th / 95th percentile: sub-004 0.95 / -0.03 / 1.33, sub-090 0.80 / 0.18 / 1.62, sub-091 1.59 / -0.29 / 1.99; negative in 5%, 2%, 9% of minutes. The fit is an unweighted straight line over 0.5-Hz bins from 2 to 40 Hz as specified, so the high frequencies, where muscle activity flattens the spectrum, dominate it. Across seizures it fell in 6 of 11.
11. **`hr_slope` is noisy** (SD across minutes: sub-004 11.6, sub-090 4.0, sub-091 10.6 beats/min per minute) because it is a regression inside a single minute.
12. **sub-090 and sub-091 are not continuous monitoring.** Their runs are short clips (sub-091: five runs of roughly 10 to 17 minutes, each with one seizure about 2 to 5 minutes in; sub-090: four runs of 24-71 minutes, each with one seizure), 3.55 h and 1.06 h in total. Such patients contribute seizures but almost no background time, which matters for false alarms per 24 h (P1) and for any hazard model (P2).
13. **Design choices a user must know.** Row t looks ahead to t+2 s by specification, and the heart-rate columns a further 0.4 s (beat confirmation). The feature window of row onset-1 already contains the first seizure second. The last row of each run uses a 1-s window. No beat is accepted in the first 3 s of a run; the first valid heart rate came (median over runs) 7.5 s in for sub-090 and 9.0 s for sub-091. EEG channel 1 is `CROSStop` in these three patients but a second lateral channel in others, so `e1_*` is not the same derivation across patients. `sz_id` follows events_all.csv order, which is file-name order (run-100 sorts before run-11) for patients with more than 99 runs, while table rows are in numeric run order. EMG and ECG flat lines are not flagged (EMG rows at the floor value: sub-004 2, sub-090 1, sub-091 10).

