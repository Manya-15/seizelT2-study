# SeizeIT2 stage 11: new feature sets, feature selection over 125 patients, and a full metric table (protocol)

**Status: draft, 7 Dec 2026.** Push it to `main` before the full run. Stage 11 is **descriptive**: it computes every
metric for every arm with patient-bootstrap intervals and makes no pass/fail decision. The user and Manya choose what
to take forward after reading the table. Anything added after the run is labelled post hoc.

## 1. Question

Stages 4-10 changed the model and kept B0's 66 features. Every new model ended up near B0 or below it.

Stage 11 holds the model fixed and changes the inputs:
- Do richer causal features, chosen with more patients' data, detect more seizures in unseen patients?
- How do all the methods compare on the metrics that SeizeIT2 papers report?

## 2. Patients and the use of sub-097..125

- **Training and evaluation:** the 96 training patients sub-001..096, the 5 fixed patient folds of `src/folds.py`
  (seed 20261118). Every score is out-of-fold, and no detector is trained on sub-097..125.
- **Feature selection pool:** the user decided on 7 Dec 2026 that sub-097..125 may be used for feature creation and
  selection, **labels included** ("allow feature selection / feature set creation from all 125 patients while during
  training use only 96 patients").
  - Consequence: sub-097..125 are **no longer a clean test set**. They were used once before, in stage 8, and now
    their labels shape the features. Every report states this.
  - To keep the cross-validated scores honest, fold k's features are selected on the 125 patients **minus fold k's
    held-out patients**. The 29 extra patients join every fold's pool, but a patient is never in the pool that chooses
    the features its own scores are computed with.
  - One extra arm (SELG) uses a single feature set selected on all 125 patients. That is the set to deploy, but its
    cross-validated scores are optimistic and are labelled so.

## 3. Features (all causal, all label-free; computed per second, nothing crosses a run boundary)

Base signals: the 22 per-second columns of B0 (EEG band log-powers, line length and RMS on two channels, two slowing
indices, heart rate, EMG, accelerometer and gyroscope of two devices).

| Family | Features | n |
| --- | --- | --- |
| F0 (= B0) | value, 10-s mean, value minus the 5-min mean that ended 10 s ago | 66 |
| F1 multi-scale | 30-s and 60-s means | 44 |
| F2 variability | 10-s and 60-s standard deviations | 44 |
| F3 trend | 10-s mean minus 60-s mean; 10-s mean minus the 10-s mean 10 s earlier | 44 |
| F4 peak | 10-s maximum | 22 |
| F5 baseline | 10-s mean minus the 30-min mean that ended 10 s ago; 10-s mean minus the 5-min mean, divided by the 5-min SD | 44 |
| F6 run-normalised | 10-s mean minus the mean of the run so far (ending 10 s ago) | 22 |
| F7 EEG shape | per channel: theta − alpha and delta − beta (10-s means); left-right absolute difference of the 7 EEG measures | 11 |
| F8 per-minute | the stage-4 Table-B features of the previous complete minute: relative band powers, spectral entropy, peak frequency, aperiodic exponent, line length (both channels and pooled), heart rate mean / SD / RMSSD / slope, EMG, motion, activity fraction, signal-presence flags | 48 |

Total: 345 features. Table-B label columns (`sz_frac`, `n_on`, `impd_frac`, `n_s`) are never used.

## 4. Feature selection (per fold, inside the cross-validation)

On the pool's training sample (section 5):
1. **Label-free filter.**
   - Drop features missing in more than 50 % of rows or with zero variance.
   - Then drop a feature if its absolute Pearson correlation with an earlier-kept one exceeds 0.95. Features are taken
     in family order F0 → F8, so B0's features are kept first.
2. **Ranking.**
   - Fit the B0 LightGBM three times, each on a random two-thirds of the pool's patients (seeds 20261118 + 0, 1, 2).
   - Rank features by their mean normalised gain.
3. **Selected sets:** the top 32, 64 and 128 features.

The selected lists, their family counts and their stability across folds are reported.

## 5. Arms (one model, so the comparison is about features)

Every arm uses the frozen B0 LightGBM settings (`stage4_engine.det_model`, seed 20261118). It is trained on the
training folds of the 96 with the stage 4-9 sample:
- all seizure seconds;
- 4 % of the seconds outside the near-seizure zone;
- impedance seconds dropped;
- seizure seconds weighted min(1, 60 s / duration).

| Arm | Features |
| --- | --- |
| **B0** | F0 (66), the reference; must reproduce Se_CV = 0.658 ± 0.005 at 24 FA / 24 h (sanity check) |
| B0+M | F0 + F8 (114): adds only the per-minute table |
| ALL | all 345 |
| SEL32, SEL64, SEL128 | top 32 / 64 / 128 from the fold's pool (section 4) |
| SELG64 | top 64 selected once on all 125 patients (optimistic, labelled) |

## 6. Metrics (all computed, all reported; none is primary)

Per-second out-of-fold probabilities of the 96 patients. Impedance seconds are excluded from sample-based metrics and
scored 0 for event-based ones, as in stages 4-10.

**A. Threshold-free, sample-based (1-s samples):**
- pooled AUROC and AUPR over every second;
- patient-averaged AUROC and AUPR (patients with seizures).

**B. Event-based, SzCORE-style** (Dan et al. 2024; the standard for SeizeIT2 benchmarks):
- predicted events are runs of seconds above threshold, merged when less than 90 s apart and split at 5 min;
- a reference seizure counts as detected if a predicted event overlaps [onset − 30 s, offset + 60 s];
- a predicted event is a true positive if it overlaps any such extended seizure.

Reported: sensitivity, precision, F1, false positives / 24 h, median latency (first predicted second minus onset),
patient-averaged sensitivity and worst-quartile patient sensitivity.

**C. Sample-based at a threshold:** sensitivity, specificity, precision, F1 over 1-s samples.

**Thresholds** (B and C), never chosen on the evaluated patient:
1. p = 0.5 (conventional);
2. the threshold maximising pooled event F1 on the *other* folds' patients;
3. the threshold maximising pooled sample F1 on the *other* folds' patients.

**D. Stage 7-10 alarm metrics, kept for continuity:** event sensitivity at 2, 6 and 24 false alarms / 24 h
(held-out-fold cutoffs, 8-of-10-s rule), pAUF over 1-24 false alarms / 24 h. Not matched, not primary.

**Comparisons:** every arm minus B0, for every metric above. These are paired patient-bootstrap differences (2,000
resamples, seed 20261118) with 95 % intervals. With this many comparisons, an interval excluding 0 is a lead, not a
finding.

## 7. Run rules

- Smoke mode first: 10 training patients, 100 bootstrap draws. Spare training patients stand in for the 29 extra pool
  patients. Smoke files end in `_smoke` and are not results.
- One full run. Every part is checkpointed.
- The results JSON records:
  - the SHA-256 of this spec and of every code file;
  - B0's fingerprint and Se_CV;
  - the data source of every EDF file;
  - the selected feature lists.

## 8. Compute (estimate)

Kaggle CPU or GPU session; LightGBM runs on the CPU.

| Step | Estimate |
| --- | --- |
| feature tables for 125 patients | 60-90 min (fewer with `REUSE_FEAT` or the attached copy) |
| features and selection | about 30 min |
| 7 arms × 5 folds | 1.5-2.5 h |
| scoring and metrics | about 1 h |
| **total** | **about 4-5 h** |
