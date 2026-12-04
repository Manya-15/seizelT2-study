# Stage 4 summary

Every test against the bar fixed in [STAGE4_SPEC.md](../STAGE4_SPEC.md) before any stage-4 data was downloaded.
71 unseen training patients (`unseen71`: 7,598 h, 322 seizures), held-out patients (5 folds from `src/folds.py`),
patient-bootstrap intervals (2,000 draws), seed 20261118.

## Notebook 1: H1 and H2 (run on Kaggle, 4 Dec 2026)

Files: [s4_hybrid.md](s4_hybrid.md), [s4_hybrid.json](s4_hybrid.json), [s4_hybrid_seizures.csv](s4_hybrid_seizures.csv);
post hoc: [s4_posthoc_hybrid.json](s4_posthoc_hybrid.json) (`scripts/s4_posthoc_hybrid.py`).

**Run checks.**
- Kaggle CPU session (4 CPUs) with Python 3.13, pandas 2.3.3 and LightGBM 4.6.0.
- The embedded code was identical to `kaggle/stage4_engine.py`, `src/feats.py` and `src/folds.py`.
- 71 of 71 patients were usable: 1,909 runs and 0 build errors.
- The seizure and run index built from OpenNeuro equals the repository's `data/index` for these 71 patients.
- It was not a smoke run.
- It took 21 min to download and build, then 27 min for the tests.

| Test | Bar | Result | 95% interval | Verdict |
| --- | --- | --- | --- | --- |
| H1 heart rate vs EEG at 6 false / 24 h | `ecg` - `eeg` >= +0.05, lower bound > 0 | 0.466 - 0.547 = **-0.081** | -0.230 to 0.040 | **fail** |
| H2 hybrid2 vs all at 24 false / 24 h | `hybrid2` - `all` >= +0.05, lower bound > 0 | 0.789 - 0.764 = **+0.025** | -0.025 to 0.058 | **fail** |

Event sensitivity, all 322 seizures (false alarms per 24 h):

| Detector | 6 | 12 | 24 | 50 |
| --- | --- | --- | --- | --- |
| eeg | 0.547 | 0.661 | 0.758 | 0.842 |
| ecg | 0.466 | 0.575 | 0.661 | 0.764 |
| all | 0.658 | 0.714 | 0.764 | 0.873 |
| SH (label-free) | 0.301 | 0.413 | 0.540 | 0.752 |
| hybrid2 | 0.624 | 0.699 | 0.789 | 0.901 |
| hybrid3 | 0.621 | 0.699 | 0.786 | 0.894 |

Per-second AUROC: eeg 0.889, ecg 0.848, all 0.914, SH 0.888, hybrid2 0.918, hybrid3 0.915.

**Reported, not decisive (pre-registered):**
- `hybrid3` - `all`: -0.037 at 6 and +0.022 at 24.
- `SH` against `all` at 24:
  - frontal: 0.757 vs 0.772;
  - hyperkinetic: 0.743 vs 0.761.
- H1 robustness:
  - With the top-5 seizure patients removed, at 6 / 24 h: ecg 0.408 vs eeg 0.525.
  - Leave-one-patient-out, ecg - eeg ranges from -0.150 to -0.058; it is negative whichever patient is left out.

## Decisions (rules of STAGE4_SPEC.md applied mechanically)

| Hypothesis | Decision | Reason |
| --- | --- | --- |
| H1 heart rate leads at low false-alarm rates | **drop** | Reversed on unseen patients: EEG beats heart rate by 8 points at 6 / 24 h. |
| H2 label-free change score adds to supervised detection | **drop** | +0.025 at 24 / 24 h, half the bar, interval includes 0. |

## Analyses added after seeing the results (post hoc)

None of these changes a verdict above.

**1. Why the pilot pointed the other way: the pilot patients were unusual.** The 25 pilot patients were picked for
seizures per GB. Their seizures are a different population:

| | pilot 25 | unseen 71 |
| --- | --- | --- |
| Seizures per day | 8.2 | 1.0 |
| Median seizure duration | 14 s | 72 s |
| Seizures shorter than 20 s | 61% | 8% |
| Share of seizures from the top 5 patients | 69% | 44% |
| Lobe: other/unknown, frontal, temporal | 50%, 30%, 20% | 16%, 42%, 42% |

On these 71 patients every detector is far more sensitive than on the pilot. For example, `all` at 24 / 24 h
catches 0.764 here against 0.355 there. This is not a code difference. The same stage-4 code, re-run locally on the 25 pilot
patients, reproduces the stage-3 pilot numbers exactly for `eeg`, `ecg`, `all` and `SH` at all four operating points,
and gives H1 +0.132 (0.005 to 0.197) there ([s4_hybrid_pilot25_check.md](s4_hybrid_pilot25_check.md); a
consistency check, not a test). Same code, different patients, opposite answer. A subset picked for seizure density
changes both how hard detection looks and which signal looks best.

**2. H1 in detail.**
- By patient: EEG does better in 28 patients, heart rate in 19, with 24 ties.
- By seizure, at 6 / 24 h:
  - EEG alone catches 71 seizures and heart rate alone 45;
  - both catch 105, and neither catches 101.
- Patient-weighted (each patient counts once): eeg 0.553 vs ecg 0.434.
- By seizure duration, EEG leads in every band: <30 s 0.29 vs 0.17, 30-60 s 0.57 vs 0.39, 60-120 s 0.63 vs 0.61,
  >120 s 0.62 vs 0.56.
- The one patient strongly in heart rate's favour is sub-073: 75 seizures (23% of all), 54 caught vs 49.

**3. H2 in detail: one patient, one seizure type.**
- At 24 / 24 h, `hybrid2` catches 11 seizures that `all` misses and misses 3 that `all` catches, a net +8 of 322.
- Of the 11 gained, 9 are frontal hyperkinetic and 6 come from one patient (sub-034: 30 short frontal hyperkinetic
  seizures). All 3 lost are temporal.
- Without sub-034 the gain is +0.007.
- 63 of 71 patients are unchanged.
- At 6 / 24 h, `hybrid2` is worse than `all`: -0.034, interval -0.073 to -0.006. At low false-alarm rates the
  label-free score's false alarms crowd out the supervised detector's.
- The direction matches the pilot (more frontal, hyperkinetic and sleep seizures; fewer temporal ones). At 24 / 24 h:
  - frontal 0.838 vs 0.772;
  - hyperkinetic 0.844 vs 0.761;
  - asleep 0.898 vs 0.847;
  - temporal 0.794 vs 0.801.

  The effect is too small and too concentrated to build a model on.
- In the pilot check, `hybrid2` - `all` at 24 / 24 h was only +0.003 as well. The stage-3 lead was that `SH` matched
  `all` while covering different seizures. The pre-registered max-of-percentiles fusion did not turn that into a gain
  even on the patients where it was seen.

**4. What does hold.** Early fusion of all signals (`all`) is the best single detector at low false-alarm rates.
- At 6 / 24 h, `all` - `eeg` = +0.111 (interval -0.004 to 0.205).
- `all` - `ecg` is positive at every operating point, with lower bounds above 0.

This is the published multimodal result, not a new finding.

## Notebook 2: Ideas A and B (run on Kaggle, 4 Dec 2026)

Files: [s4_history_adapt.md](s4_history_adapt.md), [s4_history_adapt.json](s4_history_adapt.json). The candidate
list (`s4_history_cands.csv`, 8 MB) is kept out of git.

**Run checks.**
- Kaggle CPU session (4 CPUs) with Python 3.13, pandas 2.3.3 and LightGBM 4.6.0.
- The embedded code was identical to `kaggle/stage4_engine.py`, `src/feats.py` and `src/folds.py` (SHA-256 with
  line endings normalised).
- 71 of 71 patients were usable: 1,909 runs and 0 build errors.
- The run and seizure index in the results equals the repository's `data/index` for these 71 patients.
- It was not a smoke run. The tests took 25 min.

| Test | Bar | Result | 95% interval | Verdict |
| --- | --- | --- | --- | --- |
| A `rerank_hist` vs the stronger of raw / `rerank_base` at 24 false / 24 h | >= +0.05, lower bound > 0 | 0.811 - 0.795 (`rerank_base`) = **+0.016** | -0.007 to 0.041 | **fail** |
| B `adapt` vs `all` at 24 false / 24 h | >= +0.05, lower bound > 0 | 0.783 - 0.773 = **+0.009** | -0.041 to 0.050 | **fail** |

Event sensitivity, all 322 seizures (false alarms per 24 h):

| Ranking or detector | 6 | 12 | 24 | 50 |
| --- | --- | --- | --- | --- |
| raw (`all` candidates, peak score) | 0.655 | 0.714 | 0.773 | 0.888 |
| `rerank_base` | 0.655 | 0.708 | 0.795 | 0.879 |
| `rerank_hist` | 0.686 | 0.736 | 0.811 | 0.885 |
| `rerank_diary` (annotated seizures as history) | 0.665 | 0.748 | 0.814 | 0.894 |
| `adapt` | 0.671 | 0.733 | 0.783 | 0.882 |

Per-second AUROC: all 0.914, adapt 0.926.

**Reported, not decisive (pre-registered):**
- `rerank_hist` - raw: +0.031 at 6 (-0.010 to 0.079), +0.022 at 12 (0.003 to 0.075), +0.037 at 24 (0.007 to 0.074),
  -0.003 at 50.
- `rerank_hist` - `rerank_base`: +0.031 at 6, +0.028 at 12 (0.002 to 0.073), +0.016 at 24, +0.006 at 50.
- `rerank_diary` - raw: +0.034 at 12 (0.006 to 0.100), +0.040 at 24 (0.012 to 0.080). Even true seizure history
  adds about 4 points, below the bar.
- `adapt` - `all`: +0.016 at 6, +0.019 at 12, -0.006 at 50; every interval includes 0.
- False alarms per patient at the pooled 24 / 24 h cutoff: `all` median 20.2, 90th percentile 41.3, max 143.2;
  `adapt` median 21.9, 90th percentile 43.7, max 93.1. One patient is above 3 times the pooled rate with each.
- Group intervals (lobe, motor type, awareness, vigilance) are wide with 322 seizures; none is read as a finding.
- `all` scores 0.773 at 24 / 24 h here and 0.764 in notebook 1 on the same patients. Checked post hoc (5 Dec):
  - both notebooks train `all` on the same rows (same sampling seed and sequence), with the same 66 float32
    columns, the same LightGBM 4.6.0 settings and seed;
  - the fitted models still differ: permissive threshold 0.01095 vs 0.01067, per-second AUROC 0.9144 vs 0.9138;
  - the only recorded environment difference is the Python patch version (3.13.16 vs 3.13.18), so the two runs
    used different Kaggle images and most likely different machines.

  The likely cause is LightGBM's multi-threaded floating-point sums giving slightly different trees on different
  hardware. So about 0.01 at 24 / 24 h is run-to-run noise between Kaggle sessions, a fifth of the +0.05 bar.
  Comparisons within one run share the same models and are not affected.

## Decisions for notebook 2 (rules of STAGE4_SPEC.md applied mechanically)

| Idea | Decision | Reason |
| --- | --- | --- |
| A seizure-history prior | **drop** | +0.016 over `rerank_base` at 24 / 24 h, a third of the bar, interval includes 0. |
| B patient-adaptive detector | **drop** | +0.009 at 24 / 24 h, interval -0.041 to 0.050. |

**Stage 4 outcome:** none of H1, H2, A and B passes. By the spec's rule, stage 4 ends with the stage-2 decisions
(P4 and P5) as the remaining work, and no stage-4 component goes into a GPU model.
