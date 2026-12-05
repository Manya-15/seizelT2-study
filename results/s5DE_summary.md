# Stage 5 summary: Ideas D and E

Written with the co-author. Idea C (gated expert network) is summarised separately in
[s5_summary.md](s5_summary.md).

Every test against the bars fixed in [STAGE5DE_SPEC.md](../STAGE5DE_SPEC.md) (frozen 5 Dec 2026, before any Idea D
or Idea E code was written). All 96 training patients (sub-001..096: 8,715 h, 702 seizures), held-out patients
(5 folds from `src/folds.py`), patient-bootstrap intervals (2,000 draws), seed 20261118. The test split stays locked.

- **Idea E:** run on Kaggle 5 Dec 2026. **E1 and E2 both fail.** Dropped by the spec rule.
- **Idea D:** four notebooks (one per category pair) built; results not yet returned.

## Code and checks before handover (5 Dec, local, 25 pilot patients)

Code: `kaggle/stage5de_engine.py` (on top of `kaggle/stage4_engine.py`); notebooks from `kaggle/build_s5_notebook.py`.

**Feature count corrected before any code ran.** The frozen text counted Table B as 40 columns (106 features). The
measures it names give 43 (11 EEG measures x 3 = 33, not 30), so there are 109 features. The code uses every named
measure; the count is corrected in the spec, and the reference keeps its name `all106`.

**Split rule applied.** The smoke run (25 pilot patients, 4.0 M seconds, full model settings, 3 random sets) took
21 min. Scaled to 96 patients (7.8x the seconds) and 22 models per category, the whole run projected to about
11-12 h, over the spec's 8 h line and at Kaggle's 12 h limit. So Idea D runs as four notebooks (one per category
pair) and Idea E as a fifth. Each notebook builds the features itself.

| Check (spec, "Checks before the notebook is handed over") | Result |
| --- | --- |
| Smoke run, both stages end to end, separate output files (numbers not read) | pass |
| Idea D leakage: held-out labels of fold 1 shuffled; `F_c` and every Stage-2A score unchanged | pass (bit-for-bit, 6 held-out patients) |
| Idea E leakage: held-out labels after `offset_1 + 60 s` shuffled; `F_shared`, `F_pers`, scaling, `mu`, `S_hybrid`, `S_hybrid_x` unchanged | pass (bit-for-bit, 6 patients) |
| Planted feature 1 (rises in every patient): in every `F_c` and `F_shared`; D1 near 1 | pass (38 of 38 category sets, 5 of 5 shared sets; direction kept in 100% of held-out patients) |
| Planted feature 2 (rises in half the patients, drops in half): out of `F_shared`, in `F_pers`, strong E1 gain, positive E2 | **fail** (see below) |
| Not in the spec: the four D parts joined, and the E-only notebook, equal one single run | pass (identical results) |

**Why planted test 2 failed.** The partition worked: the planted feature was rejected from `F_shared` in every fold
(consistency 0.50-0.74) and entered `F_pers` in every fold (spread about 0.96). The template found it in every
patient, with the right sign and about 3 SD in size. The template score `P` alone separated seizure seconds from
background (median per-second AUROC 0.88). But E1 was only +0.011 (interval -0.022 to 0.070) and E2 +0.019.

The cause is the frozen combination `S_hybrid = z_train(S_shared) + 0.5 z_train(P)`:
- Cosine similarity is at most 1, so `0.5 z_train(P)` cannot exceed about +1.3.
- The false-alarm tail of `z_train(S_shared)`, where the 24 / 24 h cutoff sits, reaches +6.5 to +10.8 (planted run).

So the personal score can move a seizure's rank only a little, whatever the personal signal is. This was reported to
the user before the run. The E notebook was then run as frozen.

## Idea E result (run on Kaggle, 5 Dec 2026)

Files: [s5_ideaE_summary.md](s5_ideaE_summary.md), [s5_ideaE_metrics.json](s5_ideaE_metrics.json),
[s5_ideaE_timing.json](s5_ideaE_timing.json).

**Run checks.**
- Kaggle CPU session (4 CPUs), Python 3.13, pandas 2.3.3, LightGBM 4.6.0.
- The embedded code is identical to `kaggle/stage5de_engine.py`, `kaggle/stage4_engine.py`, `src/feats.py` and
  `src/folds.py` (hashes match after normalising line endings).
- 96 of 96 patients usable: 2,072 runs, 0 build errors, 8,715 h, 702 seizures.
- The seizure and run index built from OpenNeuro equals `data/index` for these 96 patients; it holds no test-split
  patient.
- Not a smoke run. Tests took 56 min after the feature build; peak memory 3.2 GB.

**Cohort.** 70 held-out patients with at least 2 seizures; 606 later seizures; 4,578 h after `offset_1 + 60 s`.
A template was built for 69 of 70 (one first seizure had fewer than 5 valid seconds).

| Test | Bar | Result | 95% interval | Verdict |
| --- | --- | --- | --- | --- |
| **E1** `S_hybrid` - `S_shared`, patient-weighted, 24 false / 24 h | >= +0.05, lower bound > 0 | 0.594 - 0.610 = **-0.016** | -0.057 to 0.033 | **fail** |
| E1 guard: `S_hybrid` - `all106` | >= 0 | 0.594 - 0.673 = **-0.079** | -0.171 to 0.031 | fail |
| **E2** `S_hybrid` - `S_hybrid_x` (another patient's template) | > 0, lower bound > 0 | **+0.017** | -0.010 to 0.045 | **fail** |

Patient-weighted event sensitivity on post-Seizure-1 recordings (pooled in brackets), by false alarms per 24 h:

| Score | 6 | 12 | 24 | 50 |
| --- | --- | --- | --- | --- |
| `S_shared` | 0.374 (0.249) | 0.441 (0.347) | 0.610 (0.485) | 0.707 (0.624) |
| `P` (template alone) | 0.077 (0.043) | 0.176 (0.124) | 0.322 (0.269) | 0.470 (0.449) |
| `S_hybrid` | 0.325 (0.248) | 0.493 (0.361) | 0.594 (0.467) | 0.720 (0.640) |
| `S_hybrid_x` | 0.304 (0.231) | 0.464 (0.348) | 0.577 (0.457) | 0.712 (0.622) |
| `all106` | 0.455 (0.368) | 0.547 (0.470) | 0.673 (0.584) | 0.776 (0.729) |

`S_hybrid` - `S_shared` at the other operating points: -0.049 at 6 (-0.132 to 0.056), +0.053 at 12 (-0.041 to
0.103), +0.013 at 50 (-0.018 to 0.025). No operating point has a lower bound above 0.

**Reported, not decisive (pre-registered), at 24 / 24 h, patient-weighted:**

| Subgroup | Patients | `S_shared` | `P` | `S_hybrid` | `S_hybrid_x` | `all106` |
| --- | --- | --- | --- | --- | --- | --- |
| Later seizure in the same recording as Seizure #1 | 30 | 0.596 | 0.436 | 0.582 | 0.559 | 0.609 |
| Later seizure in a later recording | 58 | 0.601 | 0.286 | 0.591 | 0.569 | 0.674 |
| Concordant (all seizures one type) | 29 | 0.651 | 0.540 | 0.615 | 0.615 | 0.601 |
| Discordant (more than one type) | 41 | 0.579 | 0.138 | 0.581 | 0.567 | 0.718 |
| Top-5-seizure patients removed | 65 | 0.633 | 0.351 | 0.634 | 0.616 | 0.687 |

Partition (both chosen by the primary rules in every fold):
- `F_shared`: 12 features per fold, nearly all EEG (57 of 60 selections; 3 accelerometer). Channel-1 EEG RMS and
  alpha power are chosen in every fold.
- `F_pers`: 24 features per fold, mostly per-minute EEG (theta and gamma relative power, aperiodic exponent, slow
  waves), plus heart rate mean and RMSSD and gyroscope / accelerometer.
- Patient identifiability (single feature, one patient against the rest, background only): mean 0.62 for `F_shared`
  and 0.61 for `F_pers`. The personal set is not more patient-specific than the shared one.

## Decision (rule of STAGE5DE_SPEC.md applied mechanically)

| Idea | Decision | Reason |
| --- | --- | --- |
| E one-shot personalisation | **drop; the null is reported** | E1 fails (-0.016, interval -0.057 to 0.033) and E2 fails (+0.017, interval -0.010 to 0.045). |

## How to read the Idea E null

Not part of the verdict.

1. **The test had little power to show a gain.** The pre-handover planted test 2 failed for a reason built into
   the frozen formula. On the real data the cap is the same: across the 5 folds `0.5 z_train(P)` cannot exceed
   1.08-1.30, while a shared-detector probability of 0.5 is already `z_train(S_shared)` = 7.4-12.0. The null
   therefore says that this combination does not help. It cannot say that a patient's first seizure carries no
   useful personal information.
2. **The template on its own carries some signal, mostly within a patient's same seizure type** (post hoc reading
   of the pre-registered subgroups):
   - `P` alone catches 0.540 of later seizures in patients whose seizures are all one type, against 0.138 in
     patients with more than one type.
   - It catches 0.436 when the later seizure is in the same recording as Seizure #1, against 0.286 in a later
     recording. Part of the same-recording figure may be carry-over of the recording's baseline.
   - `P` alone stays far below `S_shared` (0.322 vs 0.610), and the own-template advantage over another patient's
     template inside the hybrid is +0.017.
3. **Any repaired version is now exploratory.** These 96 patients have been used for this test. A changed
   combination (for example percentile scales, or the template only for concordant patients) tested on them would be
   post hoc. A confirmatory test would need its own spec and the locked test split, and by the spec's rule a failed
   idea gets no confirmation run.
