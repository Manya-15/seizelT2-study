# SeizeIT2 pilot: protocol

Purpose: a cheap, honest first look at whether P1 (postictal footprint) and P2 (decomposed hazard)
are worth building. Thresholds and controls below were fixed before any model was run.

## Environment

- Working directory: this folder. It is NOT a git repo. Paths under it are long, and Windows limits
  paths to 260 characters, so keep new file and folder names short and shallow.
- Python: a dedicated 3.12 virtual environment (numpy, scipy, pandas, scikit-learn, pyedflib, pyarrow,
  lightgbm, matplotlib, joblib), not the system `python`.
- Shell is Windows PowerShell 5.1 (no `&&`). Long jobs: run in the background and poll the log.
- Machine: 4 cores / 8 threads, 7.7 GB RAM, no usable GPU. Other jobs may be running at the same time.
  Stay under ~2.5 GB RAM per process and at most 3 worker processes. Use float32. Process one run at a time.
- Fixed seed everywhere: 20261118.

## Data on disk

- `data/raw/sub-XXX/sub-XXX_run-NN_{eeg,ecg,emg,mov}.edf` and `..._events.tsv` (short local names; the
  BIDS `_ses-01_task-szMonitoring` part is stripped). Events exist for all 125 patients. Signals exist
  only for the pilot subset (25 training-split patients, 11.3 GB).
- `data/index/events_all.csv` (every events row, all patients) and `data/index/runs.csv`
  (one row per run: duration, EDF sizes per signal; size 0 = that signal is missing for the run).
- `manifest/manifest.csv`: every object in the remote dataset with size.

## Facts already verified (day-1 checks)

- Seizure count in this copy: 883 `sz_*` rows (the README says 886). 2,850 runs, 11,626 h, 125 patients.
- `channels` and `confidence` are `n/a` for all 883 seizures. There is no label saying whether a seizure
  is visible on the wearable EEG.
- Every EDF header start time and every events `dateTime` is `2000-01-01 00:00:00` (mov files carry a
  2025 conversion date). The gaps between runs are therefore UNKNOWN. Sidecars say `RecordingType: discontinuous`.
- Sampling: EEG/ECG/EMG at 256 Hz (not 250). EEG has 2 channels whose labels vary by patient
  (`BTEleft SD` or `BTEright SD`, then `CROSStop SD` or a second lateral channel). ECG label `ECG SD`,
  EMG label `EMG SD`. mov is 25 Hz, 12 channels: `EEG SD ACC X/Y/Z`, `EEG SD GYR A/B/C`,
  `ECGEMG SD ACC X/Y/Z`, `ECGEMG SD GYR A/B/C`. Some runs have no ecg/emg/mov file at all (e.g. sub-090 has no mov).
- Events: `onset` and `duration` are seconds from run start. `eventType`: `bckg` (placeholder row, no event),
  `impd` (impedance check; 5 rows have negative duration: treat the interval as [onset+duration, onset]),
  `sz_*` (seizure). `recordingDuration` is the run length in seconds. Seizure duration: median 33 s, max 962 s.
- Seizures are very concentrated: 9 patients hold about half of all seizures; the median patient has 3.
- Official split: sub-001..096 train (702 seizures, 8,715 h), sub-097..125 test (181 seizures).

## Hard rules

1. The test split (sub-097..125) is locked. No analysis, not even events-only, may read it.
2. Every evaluation is by held-out PATIENT. Folds: 5 patient-grouped folds over sub-001..096, assigned by
   `src/folds.py` (fixed seed) and reused by every experiment. A patient never appears in both train and test.
3. Nothing computed for time t may use data after t unless the experiment states the look-ahead explicitly.
4. No window, sequence or history sum crosses a run boundary, except in an explicitly named
   "zero-gap" sensitivity run that treats a patient's runs as back-to-back in run-number order.
5. Report uncertainty by resampling PATIENTS (cluster bootstrap, 2,000 draws), never rows.
   Because a few patients dominate, also report the result with each patient weighted equally and with the
   five highest-seizure-count patients removed.
6. Report what you measured. A null or negative result is a valid, useful outcome. Do not tune until it passes.
7. Write code under `src/` and `scripts/`, outputs under `results/`. Only touch the files your task names.

## Feature tables (built by `scripts/build_feats.py`, one pair of files per patient)

`data/feat/A_sub-XXX.parquet`: one row per second per run (P1). Row `t` summarises the 2-s window [t, t+2) s.
- keys: `sub`, `run` (int), `t` (int seconds from run start)
- EEG per channel c in {0,1}: `e{c}_d`, `e{c}_th`, `e{c}_a`, `e{c}_b`, `e{c}_g` = log10 band power in
  1-4, 4-8, 8-13, 13-30, 30-45 Hz; `e{c}_ll` = log10 line length; `e{c}_rms` = log10 RMS (1-45 Hz band)
- ECG: `hr` (beats/min from R-peaks, NaN where unreliable), `hr_ok` (0/1)
- EMG: `emg` = log10 RMS in 20-100 Hz
- motion: `acc_e`, `acc_c` = log10 std of accelerometer magnitude (EEG device, chest device);
  `gyr_e`, `gyr_c` = log10 mean absolute gyroscope magnitude
- flags: `has_ecg`, `has_emg`, `has_mov`, `bad_eeg` (flat line or saturation in the window)
- labels: `sz` (second lies inside a seizure), `impd` (inside an impedance check), `sz_id` (index of the
  seizure in `events_all.csv` order within the patient, -1 if none)
- A missing signal gives NaN features and a 0 flag, never zeros.

`data/feat/B_sub-XXX.parquet`: one row per minute per run (P2). Row `m` covers [60m, 60m+60) s.
- keys: `sub`, `run`, `m`
- EEG (mean of the two channels, plus per channel where cheap): relative band powers `rp_d, rp_th, rp_a, rp_b, rp_g`,
  `tot_lp` (log10 total 1-45 Hz power), `pk_f` (peak frequency 2-30 Hz), `sp_ent` (spectral entropy),
  `ll` (log10 line length), `ap_exp` (aperiodic exponent: slope of log power vs log frequency, 2-40 Hz, sign so that steeper = larger)
- ECG: `hr_mean`, `hr_sd`, `rmssd`, `hr_slope` (beats/min per minute, within the minute), `ecg_ok` (fraction of usable seconds)
- EMG/motion: `emg`, `acc_e`, `acc_c`, `gyr_e`, `gyr_c` (minute means of the per-second values), `act_frac` (fraction of seconds above a fixed motion threshold)
- labels: `n_on` (seizure onsets in the minute), `sz_frac`, `impd_frac`
- flags: `has_ecg`, `has_emg`, `has_mov`, `bad_frac`

## Pre-fixed decision rules

P1 (kill test from the proposal, with the ictal-leakage fix):
- Pass: AUROC >= 0.70 for true seizure vs false alarm from postictal features alone, on held-out patients,
  using a post window that excludes the seizure itself, with the patient-bootstrap lower bound above 0.60.
- Worth building: adding the postictal score removes >= 30% of false alarms per 24 h at matched event sensitivity.

P2:
- Events-only (all 96 training patients): do drift (M1) and clustering (M2) add held-out log-likelihood
  over a patient-rate baseline (M0)?
- Physiology (25-patient subset): M3 beats M2 on held-out log-likelihood with a patient-bootstrap interval
  excluding zero, AND the gain disappears when the physiology is circularly shifted within each run,
  AND it is not explained by post-seizure physiology (gain must survive on seizures with no seizure in the previous 4 h).
