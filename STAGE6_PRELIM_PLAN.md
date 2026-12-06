# Stage 6: preliminary GO / NO-GO experiments (plan, 5 Dec 2026)

Status: **executed on Kaggle (5 Dec 2026), all three notebooks, full runs, no errors.** Decisions:
[STAGE6_PRELIM_REPORT.md](STAGE6_PRELIM_REPORT.md); review and comments: [STAGE6_PRELIM_REVIEW.md](STAGE6_PRELIM_REVIEW.md);
files: [results/s6/](results/s6/). The text below is the plan as written before the runs. Its runtime estimates
turned out 2–4 times too high.

Source of the ideas: the Claude Doc *SeizeIT2 Research Direction*
(https://claude.ai/artifact/1VwLgbA7a1SjWfuyuytZdw), sections 4–13.

## Who runs what

| Notebook | Researcher | Kaggle accelerator | Ideas | Estimated time (not measured) |
| --- | --- | --- | --- | --- |
| [kaggle/s6_R1_operating_point.ipynb](kaggle/s6_R1_operating_point.ipynb) | Researcher 1 | None (CPU) | 1, 9, 3, 7, 2 | 45–60 min download + features, 4–7 h experiments |
| [kaggle/s6_R2_detector_ideas.ipynb](kaggle/s6_R2_detector_ideas.ipynb) | Researcher 2 | GPU T4 x2 (one GPU used) | 5, 6 (8 documented) | 45–60 min + 2–3.5 h |
| [kaggle/s6_R2b_ssl_raw.ipynb](kaggle/s6_R2b_ssl_raw.ipynb) | Researcher 2, second session | GPU T4 x2 (DataParallel if 2 GPUs found) | 4 (pilot, fold 0) | 1–1.5 h + 1.5–2.5 h |

The two researchers' sessions do not depend on each other. Each notebook downloads the data and builds the features
itself (or copies them from `REUSE_FEAT`). If an R1 run would exceed Kaggle's 12-hour limit, split it with
`RUN_IDEAS = ["1","9","3","7"]` and then `["2"]`.

Deviation from the brief: one notebook per researcher session with a `RUN_IDEAS` setting, not one notebook per
idea. Ideas 1, 9, 3 and 7 share the same detector scores and candidates, so separate notebooks would rebuild the same
inputs (about 1 h each) four times.

## Shared conventions

- Code: every notebook embeds the same `stage6_core.py` (folds, detector, candidates, evaluation) on top of the
  frozen `feats.py` and `stage4_engine.py`. Build the notebooks with `python kaggle/build_s6_notebooks.py`.
- Patients: the 96 training patients sub-001..096. The code refuses sub-097..125.
- Splits: the 5 fixed patient folds of `src/folds.py`, seed 20261118. Idea 2 also uses 2 other random partitions (seeds 20261118 + 101, + 102).
- Detector: LightGBM (300 trees, lr 0.05, 31 leaves), training rows = all seizure seconds + 4 % of seconds outside
  the near-seizure zone, seizure seconds weighted min(1, 60 s / duration). This is how class imbalance is handled
  for every model, the MLP and the SSL network included.
- Events: "8 of 10 s" rule, merge < 90 s, split at 300 s, true if overlapping [onset − 30 s, offset + 60 s].
- Budgets k: 0.29, 1, 2, 6, 24 false alarms per 24 h.
- Intervals: patient bootstrap, 2,000 draws (200 in smoke runs).
- Names: results `results/s6_{R1|R2|R2b}_results.json`, `s6_*_decisions.md`, figures `s6_*_fig_*.png`, checkpoints
  `s6_R2_idea6_{loss}_fold{k}.pt`, `s6_R2b_idea4_{variant}_fold{k}.pt`. Smoke runs add `_smoke`.
- Consistency check: R1 and R2 both print `fingerprint(all)`, a hash of the LightGBM-all out-of-fold scores. They must match.
- Each results JSON records library versions, file hashes, the GPU found, the time per step and peak RAM.

## Experiment checklist (from the doc)

| Idea | Experiment | Where | Status |
| --- | --- | --- | --- |
| 1 | E5 planted simulator gate (Poisson ξ ±0.1, bursty) | R1 | implemented |
| 1 | E1 burden audit: per-patient false-alarm rates under the pooled cutoff (held-out and in-sample) | R1 | implemented |
| 1 | E2 compliance (raw and Poisson-count) and E3 sensitivity vs B0 pooled, B1s first-hour z-normalised, B2 empirical day-1 quantile, B3 105 % of the day-1 maximum, B4 Learn-then-Test, B5 labelled oracle | R1 | implemented |
| 1 | Rate calibration (randomised PIT, KS test) | R1 | implemented |
| 1 | E4 per-day compliance; online threshold update (6-h windows) | R1 | implemented |
| 1 | E6 other detectors (eeg, ecg) | R1 | implemented |
| 1 | E6 scalp-EEG / other dataset | – | **pending**: needs another dataset |
| 1 | Ablations: shape per patient, Poisson rate, trimming 1/2, state-conditioned rates, T_c 6/12/48 h, base level 50/200 per day | R1 | implemented |
| 1 | E8 confirmation on the locked split | – | **not run** (never in a preliminary study) |
| 9 | Extremal index of false alarms; 6 post-processors at matched budgets vs fixed 0.5 threshold; ranking change | R1 | implemented |
| 3 | Day-1 label-free predictors → realised sensitivity, LOO ridge, c-index, bootstrap, permutation | R1 | implemented |
| 7 | Latency frontier, paired medians, by seizure group, at B0 budgets 6 and 24 | R1 | implemented |
| 2 | Reversal probability under random 25/48 cohorts and 5 selected cohorts; seed and split variance | R1 | implemented |
| 5 | Modality-dropout LightGBM vs unchanged vs retrained-without-block, 5 scenarios | R2 | implemented |
| 6 | MLP BCE vs BCE + top-push (λ 0.5, 2; q 0.01; q 0.002/0.05 sensitivity), LightGBM reference, inference time | R2 | implemented |
| 8 | One-shot template | R2 | **blocked**: see the blocker text in `stage6_r2.py` |
| 4 | SSL (EEG↔ECG InfoNCE) raw encoder: scratch / probe / fine-tune vs LightGBM all and eeg, fold-0 pilot | R2b | implemented |

## Decision rules (fixed before any run)

The exact rules are the `RULES` dictionaries in [kaggle/stage6_r1.py](kaggle/stage6_r1.py),
[kaggle/stage6_r2.py](kaggle/stage6_r2.py) and [kaggle/stage6_ssl.py](kaggle/stage6_ssl.py). Each notebook prints them
next to its decision. Summary:

| Idea | GO | CONDITIONAL GO |
| --- | --- | --- |
| 1 | planted gate, raw compliance ≥ 0.80 at k = 6 and 24, count compliance ≥ 0.80 at k = 1 and 2, +0.15 over B0 with lower bound > 0, sensitivity not below B3 by more than 0.02 | gate, the +0.15 gain, and either compliance criterion |
| 9 | median extremal index ≤ 0.80 and a refractory rule gains ≥ 0.03 (lower bound > 0) at a matched budget | the best rule changes between fixed-threshold and matched-budget ranking (a section of Idea 1) |
| 3 | c ≥ 0.65, lower bound > 0.5 | c ≥ 0.58, permutation p < 0.10 |
| 7 | a modality pair differs by ≥ 5 s at k = 6 and 24 (interval excludes 0) or by ≥ 0.05 in share detected within 30 s | – |
| 2 | random-25 reversal probability ≥ 0.20 and cohort SD ≥ 2 × seed/split SD | reversal ≥ 0.20 only, or no comparison below 0.05 |
| 5 | no cost when nothing is missing, ≥ +0.05 in 2 scenarios, not worse than routing by > 0.02 | first two only |
| 6 | ≥ +0.03 over BCE (lower bound > 0) and within 0.02 of LightGBM | the gain without matching LightGBM |
| 4 | C − A ≥ +0.05 (lower bound > 0) and C ≥ LightGBM-all − 0.02 | C − A ≥ +0.03 and C ≥ LightGBM-eeg; then run 5 folds |

## How to run

1. `python kaggle/build_s6_notebooks.py` (already done; re-run after any code change).
2. Optional dry run on Kaggle: `SMOKE = True` with a 10-patient list. Smoke files end in `_smoke`; they are not results.
3. Full run: import the notebook, set Internet On and the accelerator in the table, then Save & Run All (Commit).
4. Download `s6_{R1|R2|R2b}_results.zip` from each run.
5. Locally: `python kaggle/s6_consolidate.py <R1 zip> <R2 zip> <R2b zip>` writes `STAGE6_PRELIM_REPORT.md`. Each idea gets
   A hypothesis, B comparison against the pre-registered rule, C potential and D decision. A missing zip shows as "pending".

## Verification so far (local, synthetic data only, 5 Dec 2026)

Not a result about SeizeIT2. These checks only show that the code runs and computes what it claims:

- `extract_rule(8, 10)` gives the same events as the frozen `stage4_engine.extract_events` (30 random score series).
- GPD return level inverts the tail; scale MLE recovers σ; extremal index ≈ 0.91 for Poisson times and 0.23 for
  clustered times; c-index extremes.
- Planted gate at the notebook's settings (96 simulated patients, B = 200): EVT true-rate compliance 0.90–0.96
  under Poisson arrivals (gate passes). Under bursty arrivals it is 0.69–0.85, below nominal at k = 6 and 24.
  **Known risk:** the method assumes Poisson-like false alarms within a patient. If real false alarms are bursty,
  expect under-coverage. Idea 9's extremal index and E4's per-day compliance measure exactly that.
- End to end on 15 synthetic patients (fake scores, fake context cache, small LightGBM): Ideas 1, 9, 3, 7, 2 and 5
  all run and write their JSON and report. Their decisions there mean nothing.
- Torch parts, tested with PyTorch 2.15 on the CPU (a scratch install; the project `.venv` is unchanged): the top-push
  loss matches a hand example. MLP training reduces the loss for λ = 0 and λ = 2. The Idea 6 driver runs end to end
  on the synthetic patients and writes 25 checkpoints, about 1.3 µs per row on the CPU.
- Idea 4 raw pipeline, tested on synthetic EDF files (2 runs, ECG missing in run 2):
  - the 64 Hz file has one window per feature row;
  - the 8-s padding means a window never crosses into the previous run;
  - row 300's window starts at second 292;
  - EEG keeps its scaled amplitude after filtering.
- Idea 4 model, same synthetic data:
  - InfoNCE pretraining runs;
  - linear probe leaves the encoders frozen, scratch and fine-tune update them;
  - scoring gives one probability per feature row.
- Not tested locally (needs the real data or Kaggle): the download/build cells, the drivers `run_r1`, `run_r2` and
  `run_ssl` on real feature tables, run time, memory, and GPU behaviour (AMP, two-GPU DataParallel).
- All three notebooks are valid nbformat-4 JSON, every code cell parses, and the embedded code is byte-identical to
  the files in `kaggle/` and `src/`.

## Open points

- Zero-phase vs causal filtering for Idea 4: zero-phase (the literature's choice) is used. A causal re-run is
  planned only if Idea 4 is GO.
- Idea 8 needs an external cohort, or a pre-registered single use of the locked split.
- E6 on scalp EEG needs another dataset.
