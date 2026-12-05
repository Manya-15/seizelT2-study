# Stage 5 summary: the gated expert network (Idea C)

The bars for both tests were fixed in [STAGE5_SPEC.md](../STAGE5_SPEC.md) (Amendments 1-2) before any stage-5 result
existed. The run used all 96 training patients (8,715 h, 702 seizures) by held-out patient: 5 folds from
`src/folds.py`, patient-bootstrap intervals (2,000 draws), seed 20261118. The test split stays locked.

## Run (Kaggle, 4-5 Dec 2026)

Files:
- [s5_premise.md](s5_premise.md), [s5_premise.json](s5_premise.json), [s5_premise_targets.csv](s5_premise_targets.csv)
  (C1);
- [s5_experts.md](s5_experts.md), [s5_experts.json](s5_experts.json), [s5_experts_seizures.csv](s5_experts_seizures.csv)
  and [s5_gate_params.json](s5_gate_params.json) (C2).

**Run checks.**
- Kaggle CPU session (4 CPUs): Python 3.13.18, pandas 2.3.3, LightGBM 4.6.0, PyTorch 2.11.
- The embedded code is byte-identical to `kaggle/stage5_engine.py` (with the Amendment-2 fix),
  `kaggle/stage4_engine.py`, `src/feats.py` and `src/folds.py`.
- 96 of 96 patients were usable: 2,072 runs, 0 build errors.
- The run and seizure index equals the repository's `data/index` for these 96 patients.
- Not a smoke run.
- Timing: download and build 30 min, pass 1 3 min, C1 76 min, C2 115 min; 3 h 44 min in all.

## Decisive results

| Test | Bar | Result | 95% interval | Verdict |
| --- | --- | --- | --- | --- |
| C1 nearest vs random sources at 24 false / 24 h | >= +0.05, lower bound > 0, and nearest > farthest | 0.547 - 0.537 = **+0.010** (nearest - farthest +0.053) | -0.060 to 0.078 | **fail** |
| C2 `G_full` vs `all` at 24 false / 24 h | >= +0.05, lower bound > 0, and >= 0 at 6 / 24 h | 0.654 - 0.655 = **-0.001** (at 6 / 24 h +0.013) | -0.060 to 0.058 | **fail** |

By the spec's decision table, C1 fail and C2 fail mean **Idea C is dropped**. The remaining work is P4 and P5.

## C1: do similar patients transfer better?

Each target patient's detector was trained on 10 source patients with 3 seizures each (55 eligible sources per target,
461 distinct source sets).

| Sources | 6 / 24 h | 12 / 24 h | 24 / 24 h | 50 / 24 h | Within-patient AUROC |
| --- | --- | --- | --- | --- | --- |
| nearest 10 | 0.355 | 0.442 | 0.547 | 0.687 | 0.869 |
| random 10 (mean of 3 draws) | 0.271 | 0.383 | 0.537 | 0.699 | 0.855 |
| farthest 10 | 0.171 | 0.321 | 0.494 | 0.657 | 0.821 |

**Reported, not decisive (pre-registered).**
- **By false-alarm level.** Nearest - random: +0.084 at 6 / 24 h (0.006 to 0.167), +0.059 at 12 (-0.004 to 0.133),
  +0.010 at 24, -0.012 at 50. Nearest - farthest: +0.184 at 6 (0.027 to 0.319).
- **Distance and accuracy.** Targets whose nearest sources are closer get higher within-patient AUROC: Spearman
  rho -0.30, p 0.003.
- **After the fingerprint window** (87 patients, 468 seizures): nearest - random +0.037 (-0.061 to 0.115).

**Post hoc.**
- Within-patient AUROC favours nearest over random in 64% of the 96 targets, by +0.014 on average (interval -0.002 to
  0.030). The 71 non-pilot targets carry it (+0.017); for the 25 pilot targets it is +0.004.
- Data volume matters far more than similarity. The C1 detectors see 30 seizures. `all` in C2, trained on about 77
  patients, scores 0.655 at 24 / 24 h, against 0.547 for nearest-10.

**Reading.** Patient similarity carries a small, consistent signal:
- the ordering nearest > random > farthest holds at 6 and 12 false alarms / 24 h and in within-patient AUROC;
- the closer the sources, the better the detector.

At the pre-registered 24 / 24 h level the signal is +0.010, a fifth of the bar. The strict-level gain at 6 / 24 h is
one of eight reported comparisons, and its lower bound is barely above 0. It is a lead, not a finding.

## C2: does the gated expert network beat the pooled detector?

Event sensitivity, all 702 seizures (difference from `all` at 24 / 24 h, 95% interval):

| Score | 6 | 12 | 24 | 50 | minus `all` at 24 |
| --- | --- | --- | --- | --- | --- |
| `all` (pooled detector) | 0.444 | 0.548 | 0.655 | 0.781 | - |
| `G_full` (gate + generalised mean + offset, 5 experts) | 0.457 | 0.554 | 0.654 | 0.769 | -0.001 (-0.060 to 0.058) |
| `G_mod` (no cluster expert) | 0.453 | 0.546 | 0.640 | 0.778 | -0.016 (-0.079 to 0.043) |
| `clu` (cluster experts only) | 0.452 | 0.554 | 0.655 | 0.771 | +0.000 (-0.044 to 0.045) |
| `uniform` (no routing) | 0.446 | 0.544 | 0.654 | 0.779 | -0.001 (-0.046 to 0.052) |
| `beta0` (no patient offset) | 0.464 | 0.561 | 0.665 | 0.781 | +0.010 (-0.048 to 0.066) |
| `stack` (logistic regression) | 0.439 | 0.551 | 0.660 | 0.791 | +0.004 (-0.059 to 0.051) |
| `tau0` / `tau1` / `tau4` | | | 0.647 / 0.645 / 0.630 | | -0.009 / -0.010 / -0.026 |
| `eeg` / `hr` / `mov` experts | 0.353 / 0.362 / 0.120 | | 0.528 / 0.551 / 0.286 | | -0.127 / -0.104 / -0.369 |

**What the network learned.**
- **Gate weights** (eeg, hr, mov, all, clu): 0.21, 0.19, 0.16, 0.22, 0.22 overall. At seizure seconds the shift is
  small: about 0.27 on `all` and 0.12 on `mov`, in every seizure group. The gate hardly routes; it is close to an
  average.
- **Merge.** tau is +0.11 to +0.35 in the five folds, close to a plain mean of logits.
- **Patient offset.** beta is about 0.24 (0 in fold 2). Dropping it (`beta0`) does slightly better, as stage 4's B
  suggested.
- **Clusters.** 3-4 clusters per fold, each with 77-231 seizures.

**Reported, not decisive (pre-registered).**
- **After the fingerprint window** (87 patients): `G_full` - `all` +0.028 at 24 / 24 h (0.000 to 0.072). Every
  combined score is +0.02 to +0.03 there; none has a lower bound above 0.
- **False alarms per patient** at the pooled 24 / 24 h cutoff:
  - `all`: median 18.7, max 155.6, 5 patients above 3 times the pooled rate;
  - `G_full`: median 20.1, max 101.2, 4 patients above it.
- **Per-second AUROC:** `all` 0.904, `G_full` 0.901, `clu` 0.886.

**Reading.** Every expert is a LightGBM model on a subset of the same 66 features that `all` already uses. Combining
them, however cleverly, recovers `all` and no more:
- every variant is within ±0.03 of `all`;
- every interval spans 0.

## Defect: the `push` variant diverged (no effect on C1 or C2)

`push` scores 0 at every level, and its per-second AUROC is 0.500. Its gate fits diverged in all five folds:
- intercept c went to 119-313;
- cross-entropy went to 117-308, against 0.054-0.061 for the other variants;
- tau and beta sat at their limits, 4 and 1.

Every second therefore got probability 1. The cause is in the spec's push loss combined with the global intercept
added by Amendment 1:
- q is held fixed within an iteration, with no gradient through it;
- raising c lifts every seizure's peak above the stale q;
- the push term rewards this with a slope up to 2 per unit, while the cross-entropy resists with a slope at most 1;
- q then catches up, and the cycle repeats.

The tau 4 / beta 1 saturation in the dry run was the early sign; it was misread as harmless. Check 2c did not catch
it, because its synthetic seizures were already far above q. `push` was reported, not decisive. **Its row is
invalid and says nothing about push losses.** It is not re-run: the spec allows no retuning after results.
