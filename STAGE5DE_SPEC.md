# SeizeIT2 stage 5: Idea D (category feature sets) & Idea E (one-shot personalisation) (protocol)

**Status: frozen 5 Dec 2026** (approved by the user and co-author), before any Idea D or Idea E code was written and
before any Idea D or Idea E test was run. From this commit on, the tests, bars, features, models, settings and
decision rules below are fixed. Anything added after seeing results is labelled post hoc and changes no verdict.

**Disclosure (earlier related work).** A related one-shot template test (first seizure as a matched filter, drafted
4 Dec as a stage-4 variant) has code that was never run on the full data. It is parked outside the repository. Its
Kaggle quick run on 6 pilot patients (smoke settings, collapsed folds) was looked at. Idea E below is a new design
and does not reuse that code or its settings.

**Relation to the other stage-5 file.** [STAGE5_SPEC.md](STAGE5_SPEC.md) (Idea C, gated expert network) is a separate
draft. This file depends on nothing in it: every shared definition is repeated here or taken from stage 4
([STAGE4_SPEC.md](STAGE4_SPEC.md), `kaggle/stage4_engine.py`).

**Execution structure:** Both ideas share the exact same feature pipeline (`Table A + Table B`), 5-fold patient split,
and event-scoring machinery, so they run inside one Kaggle notebook to avoid rebuilding features twice (see
"Notebook and compute" for the split rule if the run is too long). However, **Idea D and Idea E are strictly isolated
in evaluation, decisive bars, and reported results**: Idea D runs first, and no held-out label is read before its
scores are fixed; Idea E runs second using only the first seizure of multi-seizure held-out patients, and its outputs
are written to separate result files and judged independently.

---

## The two ideas in plain words

### Idea D: Category feature sets that transfer blindly to new patients (zero-shot)
For each seizure category (for example "non-motor seizures"), first **find the set of features that carries it**:
the EEG, heart, muscle and movement measures that change during that kind of seizure in the same direction in most
patients. Then **use only that set, blindly, on patients the search never saw**, and check two things:
1. does the set still point the same way in the new patients (transfer);
2. does a detector built on that set find that category's seizures in new patients better than a detector built on
   an arbitrary set of the same size (the set is "responsible", not just "some features").

### Idea E: Shared + personal detector from one recorded seizure (one-shot)
Doctors know that one patient's seizures tend to look alike each time, with a similar mix of EEG, heart and movement
changes. Instead of treating patient-specific variance purely as noise to remove, split the features into two parts:
1. **Shared part (`F_shared`):** features whose link to seizures holds in the same direction across most patients.
   These feed a general detector trained on other patients that works immediately on a new patient with zero labels.
2. **Personal part (`F_pers`):** features whose seizure response varies strongly from patient to patient. Once a new
   patient has **one recorded seizure**, its pattern across `F_pers` becomes a personal template, and later
   recordings are scanned for anything that resembles it alongside the shared detector.

---

## Why they are built this way (what stage 3 already showed)

Stage 3, Idea 2 tried to *classify* the category of a seizure across patients (FIA vs FA, motor vs non-motor,
asleep vs awake) and all three tests failed ([results/s3_summary.md](results/s3_summary.md)). The cause: categories
are nearly constant within a patient (only 9 of 96 training patients have both FA and FIA seizures), and patient
identity is 99.5% decodable from the features (stage 2, T6). A cross-patient classifier mostly learns who the patient
is.

Both Idea D and Idea E avoid pooling patients during feature discovery. Every effect is measured **inside one patient**:
that patient's ictal seconds against **that patient's own** seizure-free background. Patient identity cancels out,
so it cannot drive which features are chosen or how they score. Idea D tests whether consistent within-patient
category signatures transfer blindly; Idea E tests whether inconsistent within-patient features can be captured
from a single seizure per patient.

---

## Shared data, splits, features and event metrics (as stage 4 unless stated)

- **Patients.** All 96 training-split patients, sub-001..096 (702 seizures, 8,715 h). All were used in earlier
  stages, so this is development under fixed bars, not confirmation.
  - *Idea D cohort:* for each category value c, the held-out patients with >= 20 ictal seconds of c-seizures.
  - *Idea E cohort:* held-out patients with >= 2 seizures (70 of 96 patients have >= 2 seizures; 55 have >= 3;
    27 have >= 5).
- **Test split.** sub-097..125 stays locked. If Idea D or Idea E passes, the passing idea gets one confirmation
  there, under its own short spec written before it runs.
- **Folds.** The 5 fixed patient folds of `src/folds.py`. Discovery and training use the 4 training folds only; the
  held-out fold is scored only.
- **Uncertainty.** Patient bootstrap, 2,000 draws, seed 20261118, 95% percentile intervals; differences computed
  inside each draw.
- **Event metrics.** As stage 4 (`kaggle/stage4_engine.py`): candidates "8 of last 10 s", merged if < 90 s apart,
  at most 300 s; a candidate is true if it overlaps [onset - 30 s, offset + 60 s]; impedance seconds score 0.
  - *Thresholds, as in every earlier stage:* the permissive candidate threshold (100 false candidates / 24 h) and
    the operating cutoffs at 6 / 12 / 24 / 50 false / 24 h are computed from the pooled out-of-fold scores of the
    evaluated patients (cutoff = (k+1)-th highest false score). These are evaluation operating points, not model
    parameters; everything that is fitted is fitted on training patients only (leakage rule 1).
  - *Pooled sensitivity (default):* caught seizures / all seizures of the evaluated patients, at that cutoff.
  - *Category filtering (Idea D only):* for a category c, seizures of other categories are **neither true nor false**:
    candidates overlapping them are dropped before counting.
  - *Post-enrollment window (Idea E only):* for a multi-seizure patient p, metrics are computed **strictly** on
    recording time after `[offset_1 + 60 s]` of Seizure #1. Seizure #1 and all time up to `offset_1 + 60 s` are
    excluded from both sensitivity and false-alarm denominators.
  - *Seizure order (Idea E):* seizures are ordered by (run number, onset). Run numbers are assumed chronological;
    the recording dates in the dataset are anonymised, so this cannot be checked.

## Categories (Idea D)

From the seizure annotations (`data/index/events_all.csv`), using the stage-4 engine's group functions. Eight
category values in four pairs:

| Pair | Values | Mapping from the annotations |
| --- | --- | --- |
| Motor | motor, non-motor | motor = engine groups "hyperkinetic" + "other motor" (codes with `_m_`, ending `_m`, or `f2b`); non-motor = codes with `_nm` |
| Vigilance | asleep, awake | `vigilance` column |
| Awareness | impaired (FIA), aware (FA) | FIA = codes starting `sz_foc_ia`; FA = codes starting `sz_foc_a` |
| Onset lobe | frontal, temporal | `localization` starting `front` / `temp` |

Seizures with an unknown or other value for a pair (motor "unknown" `_um`; awareness unknown `sz_foc_ua`, focal to
bilateral `f2b` and `sz_uo`; vigilance "un"; lobe other/unknown) are left out of that pair only.

## Features: every signal in the dataset, all causal

- **Per-second block (Table A, 66 columns).** `run_p1.context()` on the 22 base signals: 14 behind-the-ear EEG band
  and line-length measures (2 channels), 2 slow-wave, heart rate, EMG, 2 accelerometer and 2 gyroscope magnitudes;
  each as value, 10-s mean and deviation from the 300-s mean that ended 10 s earlier.
- **Per-minute block (Table B, 43 columns).** EEG relative band power (5 bands), total power, peak frequency and
  power, spectral entropy, line length and aperiodic exponent, combined and per channel (33); heart rate mean, SD,
  RMSSD and slope from the ECG (4); EMG, 2 accelerometer and 2 gyroscope magnitudes and activity fraction (6). Each
  second takes the values of the **previous complete minute**, so nothing looks ahead. Quality flags and the
  label-derived columns (`sz_frac`, `impd_frac`) are not features.
- 109 features in total. No feature uses labels; `src/feats.py` is unchanged.
- *Count correction (5 Dec 2026, before any code ran):* the frozen text counted the 11 named EEG measures x 3
  (combined and per channel) as 30; it is 33, so Table B has 43 columns and there are 109 features. The named
  list is the definition and is unchanged; only the count was wrong. The reference keeps its name `all106`.
- **Reference detector `all106`:** the stage-3 `all` LightGBM settings on all 106 features, trained on all seizures.
  It is named `all106` so it is not confused with the 66-feature `all` of stages 3-4.

---

## Step 1: Discovery (inside each outer fold, training patients only)

For any target seizure group g (where g is one of the 8 category values c for **Idea D**, or `g = any` across all
seizures for **Idea E**), each training patient p and each feature j:
- **Within-patient effect** `a_pj` = AUROC of p's ictal seconds of g-seizures (impedance seconds out) against up to
  20,000 sampled seconds of p's own background, outside `[onset - 30 s, offset + 60 s]` of any seizure.
- p counts for `(g, j)` if it has >= 20 ictal seconds of g-seizures and >= 600 background seconds with j present.
- **Direction** `d_j` = sign of the median of `a_pj - 0.5`.
- **Strength** `m_j` = median of `d_j (a_pj - 0.5)`.
- **Consistency** `k_j` = share of counted patients with `d_j (a_pj - 0.5) >= 0.05`.
- **Spread** `s_j` = interquartile range (IQR) across counted patients of `a_pj`.

### Step 1A: Idea D responsible category sets (`F_c`)
- For each category value c: `F_c` consists of features with `m_j >= 0.05`, `k_j >= 0.60` and >= 8 counted patients,
  ranked by `k_j` (ties: `m_j`), at most 12. If fewer than 6 qualify, take the top 6 by `k_j`.
- If c has fewer than 8 counting training patients in a fold, c is skipped in that fold and reported as such.

### Step 1B: Idea E shared vs. personal partition (`F_shared`, `F_pers`)
- Computed on `g = any` (all seizures vs. background) in the 4 training folds:
  - **Shared set `F_shared`:** features with `m_j >= 0.05`, `k_j >= 0.60` and >= 8 counted patients, ranked by `k_j`
    (ties: `m_j`), at most 12 (fallback: top 6 by `k_j`).
  - **Personal candidate set `F_pers`:** features NOT in `F_shared` (`106 \ F_shared`) that have >= 8 counted
    patients and high across-patient effect spread (`s_j >= 0.15`), ranked by `s_j`, up to 24 features (fallback:
    all non-shared features with `s_j >= 0.10`, or top 12 by `s_j`).
- **Patient-identity diagnostic (reported, not used for filtering):** on the 4 training folds, compute each
  feature's single-feature patient-identifiability AUROC (Stage 2 T6 setup) and log alongside `k_j`, `m_j`, `s_j`.

---

## Step 2: Evaluation (held-out fold, executed in two isolated stages)

### Stage 2A: Idea D blind category transfer
- **Detector `D_c[F]`:** the stage-3 `all` LightGBM settings (4% background sample, seizure-duration weights), trained
  on the training patients with c-seizure seconds as positives and background as negatives, using feature set F.
- Models scored blindly on the held-out fold:
  - `D_c[F_c]`: on the responsible set.
  - `D_c[R_i]`, i = 1..20: on random sets of the same size as `F_c`, drawn from the 106 features (seed 20261118 + i).
  - `all106` (reference only).
- No held-out label is read before all Stage 2A scores are fixed and written.

### Stage 2B: Idea E one-shot personalisation (runs strictly after Stage 2A finishes)
For each held-out patient p with >= 2 seizures:
1. **Shared baseline score `S_shared(t)`:** LightGBM detector `D_any[F_shared]` trained on the 4 training folds
   (all seizures vs. 4% background, seizure-duration weights) using `F_shared` only, applied blindly to p.
2. **Per-patient scaling (causal, label-free):** for each feature in `F_pers`, centre = median and scale =
   1.4826 x MAD over p's seconds up to `offset_1 + 60 s` (impedance seconds out). If that span holds fewer than
   1,800 valid seconds, p's first 1,800 valid seconds are used instead. Scale floored at 1e-6; z clipped to +-10.
   No data after `offset_1 + 60 s` enters the scaling.
3. **One-shot enrollment (Seizure #1 only):** read labels **only** for Seizure #1 (`[onset_1, offset_1]`). No labels
   after `offset_1 + 60 s` are accessed before scoring.
   - Personal template `mu_{p,1}` = median of the scaled `F_pers` vector over Seizure #1's ictal seconds (impedance
     seconds excluded).
   - If Seizure #1 has < 5 valid ictal seconds, `P_p(t) = 0` for all t (falls back to the shared model).
4. **Personal template score `P_p(t)`:** for every second t strictly after `offset_1 + 60 s`, the cosine similarity
   between p's scaled `x_p(t)[F_pers]` and `mu_{p,1}` (0 during impedance).
5. **Hybrid score `S_hybrid(t) = z_train(S_shared(t)) + alpha * z_train(P_p(t))`**, alpha = 0.5 (fixed a priori;
   no tuning on held-out patients).
   - `z_train` uses the mean and SD of `S_shared` and of `P` over the training-fold patients' own post-Seizure-1
     seconds. For this, each multi-seizure *training* patient gets its own `P` from its own Seizure #1, built exactly
     as in steps 2-4, with `S_shared` from inner folds (the model scoring a training patient is never trained on it).
6. **Other-patient control `S_hybrid_x(t)`:** identical to `S_hybrid`, but `mu` is the Seizure #1 template of one
   training-fold patient drawn at random (seeded, seed 20261118 + patient index), built in that patient's own
   scaling and compared with p's own scaled features.
7. **Reference (`all106`)** evaluated on the exact same post-Seizure-1 window (`t > offset_1 + 60 s`).

**Patient-weighted sensitivity (Idea E):** one cutoff per score at the given false-alarm rate, from the cohort's
pooled post-enrollment false scores; for each patient, the share of its later seizures caught at that cutoff; the
mean of those shares over patients (each patient weight 1). The bootstrap resamples patients.

---

## Decisive tests (judged separately per idea)

### Idea D decisive bars
| Test | Question | Bar (fixed) |
| --- | --- | --- |
| **D1 transfer** | Do the responsible features point the same way in new patients? | For each held-out patient and each category c for which it has >= 20 ictal s: share of `F_c` features whose within-patient effect has the training direction. Average each patient over its categories, then mean over patients (each patient weight 1): **>= 0.70, patient-bootstrap lower bound > 0.60** |
| **D2 responsibility** | Does the responsible set detect c-seizures in new patients better than an arbitrary set of the same size? | Mean over the category values evaluated (a category skipped in a fold contributes from the other folds; a category skipped in every fold is left out and reported) of `[D_c[F_c] - median over i of D_c[R_i]]`, pooled event sensitivity on c-seizures at 24 false / 24 h: **>= +0.05, lower bound > 0** |

### Idea E decisive bars
| Test | Question | Bar (fixed) |
| --- | --- | --- |
| **E1 one-shot gain** | After seeing 1 seizure, does adding the personal template catch more of a patient's later seizures than the shared detector alone, without falling behind the full detector? | On held-out patients with >= 2 seizures, strictly after `offset_1 + 60 s`, patient-weighted sensitivity at 24 false / 24 h: `S_hybrid - S_shared` **>= +0.05, patient-bootstrap lower bound > 0**, and `S_hybrid - all106` **>= 0** (point estimate) |
| **E2 own template matters** | Is the gain personal, not just "looks like a seizure"? | Same cohort, window and metric: `S_hybrid - S_hybrid_x` **> 0, patient-bootstrap lower bound > 0** |

D1, D2, E1 and E2 are decided independently.

---

## Reported, not decisive (stored and analysed separately)

### Idea D report (`results/s5_ideaD_summary.md` & `results/s5_ideaD_metrics.json`)
- Per category value: `F_c` (features, selection frequency across the 5 folds, and mean patient-identifiability AUROC),
  D1 share, D2 gain with 95% CI, at 6 / 12 / 24 / 50 false / 24 h.
- `D_c[F_c] - all106` on c-seizures (how much a small set loses against everything).
- Specificity: overlap (Jaccard) of the two sets in each pair; `D_c[F_c']` on c-seizures, using the *other* value's
  set (does "motor" need different features from "non-motor").
- Signal families in each `F_c`: EEG, ECG/heart rate, EMG, motion.
- Sensitivity check with top-5-seizure patients removed.

### Idea E report (`results/s5_ideaE_summary.md` & `results/s5_ideaE_metrics.json`)
- Partition summary: features in `F_shared` and `F_pers`, fold stability, signal families, and patient-identifiability
  AUROC comparison between `F_shared` and `F_pers`.
- Patient-weighted and pooled event sensitivity, and false alarms / 24 h, for `S_shared`, `P_p` alone, `S_hybrid`,
  `S_hybrid_x` and `all106` at 6 / 12 / 24 / 50 false / 24 h on post-Seizure-1 recordings.
- Subgroup breakdowns:
  - Later seizures occurring in **subsequent recordings** vs. **same recording** as Seizure #1 (testing whether
    carryover baseline effects inflate same-run similarity).
  - Multi-seizure patients with **concordant** seizure categories vs. **discordant** seizure categories (e.g., the
    9 patients having both FA and FIA seizures).
  - Sensitivity check with top-5-seizure patients removed.

---

## Leakage rules (checked in code, listed in both result files)

1. Held-out patients never enter discovery, set selection (`F_c`, `F_shared`, `F_pers`), LightGBM training,
   `z_train` scaling parameters, control-template draws, or random-set draws. Evaluation operating points follow
   "Event metrics" above.
2. Every per-patient normalisation uses that patient's own unlabelled data (for Idea E, only data up to
   `offset_1 + 60 s`). No held-out label is read before the scores of the stage that uses it are fixed and written.
3. Every model, set, scaling and weight is fitted on training patients only; nothing is tuned on held-out patients.
4. Table B values come from the previous complete minute; Table A context windows are causal and never cross a run.
5. **Idea E one-shot causality:** during Stage 2B, only `[onset_1, offset_1]` of Seizure #1 is read to build `mu_{p,1}`.
   Scoring and event evaluation run strictly on `t > offset_1 + 60 s`; Seizure #1 is never scored.
6. The locked test split (`sub-097..125`) is not downloaded.

---

## Checks before the notebook is handed over (local, 25 pilot patients, no result read)

- **Smoke run** with collapsed folds: both Stage 2A and Stage 2B run end to end and write separate output files;
  numbers are not read. The smoke run also records the time per LightGBM fit and prediction and peak memory, to
  project the full run (see "Notebook and compute").
- **Idea D leakage test:** shuffling all held-out labels leaves `F_c` and Stage 2A scores unchanged in every fold.
- **Idea E leakage test:** shuffling held-out labels strictly after `offset_1 + 60 s` leaves `F_shared`, `F_pers`,
  the scaling, `mu_{p,1}`, `S_hybrid(t)` and `S_hybrid_x(t)` bit-for-bit identical.
- **Planted-feature test 1 (shared/category):** a synthetic feature that rises during c-seizures in every patient is
  selected into `F_c` (and `F_shared`) and yields D1 near 1.
- **Planted-feature test 2 (personal):** a synthetic feature that spikes during seizures in 50% of patients and
  drops in 50% of patients is rejected from `F_shared` (`k_j ~ 0.50`), selected into `F_pers` (`s_j` high), and
  yields a strong positive E1 gain and a positive E2 difference.

---

## Notebook and compute

Kaggle CPU (4 cores, 12 h session limit), self-contained like stage 4: code embedded with `%%writefile`, data streamed
from OpenNeuro, features built once with the unchanged pipeline (about 1 h for 96 patients).

- **Cost.** Stage 2A fits and scores 8 categories x 21 models x 5 folds = 840 LightGBM models. Stage-4 notebook 1
  took 27 min for about 15-20 fits on 71 patients, so Stage 2A is expected to take several hours (rough estimate
  5-9 h), not minutes. Stage 2B is small (about 0.5 h).
- **Split rule (changes no test):** if the smoke run projects more than 8 h for build + 2A + 2B, the notebook saves
  the feature tables and Stage 2A runs as its own notebook from them, followed by Stage 2B in a third. The tests,
  seeds and results are the same either way.
- **Memory.** 106 features over about 31 million seconds is about 13 GB in float32, so features are loaded per fold
  and per patient, never all at once.
- Results zip brought back containing separate summaries and metric artifacts for Idea D and Idea E.

---

## Decisions (independent per idea)

### Idea D decision
- **D1 and D2 pass:** write up the category transferability map as a result, and pre-register one confirmation on
  the locked 29 patients.
- **D1 passes, D2 fails:** report the map as descriptive (the features transfer but give no detection gain); no
  confirmation run.
- **D1 fails:** drop Idea D; the nulls are reported.

### Idea E decision
- **E1 and E2 pass:** write up one-shot personalisation as a result, and pre-register one confirmation on the locked
  29 patients (multi-seizure subset).
- **E1 passes, E2 fails:** the gain is generic seizure-likeness, not personalisation; report it, no confirmation run.
- **E1 fails:** drop Idea E; the null is reported (including the same-run vs. cross-run diagnostic).

Nothing above changes after seeing results.
