# SeizeIT2 stage 5: the gated expert network (Idea C), protocol

Drafted 4 Dec 2026, before any stage-5 code was written or any stage-5 test was run. Once this file is committed,
the tests, bars, features, models, settings and decision rules below are fixed. Anything added after seeing results
is labelled post hoc and changes no verdict. Background, literature and design reasoning:
[IDEA_PATIENT_EXPERTS.md](IDEA_PATIENT_EXPERTS.md).

## What is being built and what it outputs

A seizure **detector**. It does not forecast the next seizure.
- Every second it outputs a probability that the second belongs to a seizure.
- The existing event rule turns those probabilities into alarms with start and end times.

The probability comes from a **gated network of experts**:
- **Experts:** several LightGBM detectors, each looking at different signals, plus one built from groups of similar
  patients.
- **Gate:** a small learned model. Second by second, it decides how much to trust each expert from the current state
  (movement, signal quality, heart-rate change, time of day).
- **Merge:** a learned *generalised mean*. One parameter, tau, slides it between "average the experts" and "trust the
  most alarmed expert".
- **Patient offset:** a learned shift that lowers the score of patients whose baseline scores run high.

## The two questions, each with its own decisive test

| Test | Question in plain words | Bar (fixed) |
| --- | --- | --- |
| **C1 premise** | Does a detector trained on patients who *resemble* a new patient do better than one trained on the same amount of data from random patients? | `nearest` - `random` event sensitivity at 24 false alarms / 24 h **>= +0.05, patient-bootstrap lower bound > 0**, and `nearest` - `farthest` > 0 (point estimate) |
| **C2 model** | Does the full gated expert network beat the single pooled all-signal detector on held-out patients? | `G_full` - `all` at 24 / 24 h **>= +0.05, lower bound > 0**, and `G_full` - `all` at 6 / 24 h **>= 0** (point estimate) |

The two tests are decided independently. Everything else listed below is reported but not decisive.

## Patients and evaluation (unchanged from stages 3-4 unless stated)

- **Patients.** All 96 training-split patients, sub-001..096: 702 seizures, 8,715 h.
  - Every one has been used in an earlier stage, so stage 5 is development under fixed bars, not confirmation.
- **Test split.** sub-097..125 stays locked.
  - Only its seizure counts have been read (4 Dec, on the user's request).
  - A model that passes C2 is confirmed in stage 6: one evaluation on these 29 patients under its own short spec,
    written before it runs.
- **Folds.** The 5 fixed patient folds of `src/folds.py` (20 / 19 / 19 / 19 / 19 patients). A patient's data never
  trains a model that scores that patient.
- **Uncertainty.** Patient bootstrap, 2,000 draws, seed 20261118, 95% percentile intervals. A difference is computed
  inside each draw.
- **Event metrics** (identical to stage 4):
  - candidates are "8 of the last 10 s above threshold", merged if < 90 s apart, at most 300 s long;
  - a candidate is true if it overlaps [onset − 30 s, offset + 60 s];
  - the permissive candidate list is set at 100 false candidates / 24 h;
  - sensitivity is reported at 6 / 12 / 24 / 50 false alarms / 24 h, pooled over patients;
  - the cutoff is the (k+1)-th highest false score;
  - impedance seconds score 0.
- **Groups reported.** Lobe, motor, awareness and vigilance, as in stage 4.
- **Primary operating point.** 24 false alarms / 24 h. The 6 / 24 h point is a guard in C2.

## Data and features

- **Download and build.** As in stage 4: the notebook streams EDF and events files from the OpenNeuro bucket and
  builds Table A with the unchanged `src/feats.py`.
  - Feature tables from earlier notebooks can be reused (`REUSE_FEAT`).
  - The integrity check runs before any test. A patient missing tables, or with build errors, is reported and left
    out; nothing else changes.
- **Per-second signals (22),** read with `load()`:
  - EEG: 2 channels × {delta, theta, alpha, beta, gamma, line length, RMS}, plus 2 "slow" ratios (16 in all);
  - heart rate `hr`;
  - `emg`;
  - motion `acc_e`, `acc_c`, `gyr_e`, `gyr_c`.
- **Detector features.** `context()` gives 66: each signal's value, 10-s mean, and deviation from the mean of the 300 s
  ending 10 s earlier.
- **Detector training sample** (stage-3/4 rule):
  - all seizure seconds (not impedance);
  - plus 4% of non-impedance seconds outside every seizure's [onset − 30, offset + 60] zone;
  - seizure seconds weighted min(1, 60 / duration).
- **LightGBM settings for every expert** (`det_model`): 300 trees, learning rate 0.05, 31 leaves, min child samples 50,
  subsample 0.8 (every round), column sample 0.7, seed 20261118.

### Patient fingerprint (label-free, used by C1 and C2)

**Window.** The patient's first 24 h on the zero-gap clock: runs back to back in run-number order, impedance seconds
excluded. If the patient has less than 24 h, all of it is used.

**Look-ahead, stated as rule 3 of PILOT_SPEC.md requires.** The fingerprint and the patient offset come from this
window and are applied to the whole recording, including the window itself. They use no labels. A secondary analysis
scores only the hours after the window.

**Contents.** 91 numbers:
- *Motion level* per second = max(`acc_e`, `acc_c`), ignoring missing values.
- *Rest* seconds are at or below the patient's median motion level over the window; *active* seconds are above it.
  If a patient has no motion data, both states use all seconds.
- For each of the 22 signals: median and interquartile range, separately in rest and active seconds (88 numbers).
- Coverage: the share of window seconds with valid `hr`, valid `emg` and any motion data (3 numbers).

**Distance.**
- Each of the 91 numbers is z-scored with the mean and SD of the reference patients: the eligible sources in C1, the
  training patients in C2.
- A missing value becomes 0 after z-scoring.
- Distance = Euclidean distance / sqrt(91).

## Test C1: premise, "similar patients transfer better"

**Targets.** Each of the 96 patients in turn.

**Eligible sources** for a target are the training patients other than the target with at least 3 seizures (55
patients; 54 when the target is one of them).
- Each source always contributes **exactly 3 seizures**. They are chosen at random once per patient (seed 20261118 +
  patient number) and are the same in every condition.
- Its negative seconds follow the 4% rule.
- Seizure seconds of its other seizures, and their [onset − 30, offset + 60] zones, are excluded from both positives
  and negatives.

**Conditions** for each target, each with **k = 10 sources**, so every condition has exactly 10 patients and 30
seizures:
- `nearest`: the 10 eligible sources closest to the target by fingerprint distance.
- `random`: 10 eligible sources drawn at random, in 3 independent draws (seeds 20261118 + 1000·r + patient number,
  r = 1, 2, 3).
- `farthest`: the 10 eligible sources farthest from the target.

**Model and scoring.**
- For each target and condition, one LightGBM detector on all 66 features is trained on the sources' sample.
- It scores every second of the target.
- That makes 96 × 5 = 480 fits.

**Evaluation.**
- For each condition, the targets' scores are pooled and event sensitivity is computed at the 4 operating points.
- `random` is the mean of the three draws' sensitivities. In the bootstrap, each draw is recomputed on the resampled
  patients, then averaged.

**Decisive.** `nearest` − `random` at 24 / 24 h >= +0.05 with lower bound > 0, **and** `nearest` − `farthest` > 0.

**Reported:**
- all operating points and groups;
- per-second AUROC within each target, averaged over targets;
- the same difference using only hours after the fingerprint window;
- the Spearman correlation between the mean distance to the chosen sources and the target's per-second AUROC;
- the per-target source lists and distances.

## Test C2: the gated expert network

### Experts

All LightGBM experts have the settings above and are trained on their patients' training samples.

| Expert | Inputs | Trained on |
| --- | --- | --- |
| `eeg` | the 48 context features of the 16 EEG signals | all training patients |
| `hr` | the 3 context features of `hr` | all training patients |
| `mov` | the 15 context features of `emg` and the 4 motion signals | all training patients |
| `all` | all 66 features (the reference detector, as in stages 3-4) | all training patients |
| `clu` (cluster-routed) | all 66 features | see below |

**How `clu` is built.**
1. Cluster the training patients' fingerprints with k-means: M = 4, k-means++ initialisation, 20 restarts, seed
   20261118.
2. If any cluster holds fewer than 30 seizures, refit with M − 1, down to M = 2.
3. Train one LightGBM detector per cluster on that cluster's patients.
4. For a scored patient with fingerprint f, the cluster weights are fixed (not learned):
   pi_m(f) = softmax_m( −d(f, c_m)² / (2 sigma²) ).
   Here c_m are the cluster centres, and sigma is the median distance of the training patients to their own centre.
5. The `clu` logit is sum_m pi_m(f) · logit(p_m).

### Gate, merge and offset

**Notation, at second t.**
- z_k = logit of expert k's probability, clipped to [1e-6, 1 − 1e-6].
- s_t = the **10 state features**:
  1. motion level, 10-s mean;
  2. motion level minus its 300-s baseline;
  3. `hr` deviation;
  4. EEG line-length deviation (mean of the 2 channels);
  5. share of the last 10 s with bad EEG;
  6. share of the last 10 s with valid `hr`;
  7. valid-EMG flag;
  8. rest flag: motion 10-s mean at or below the patient's fingerprint-window median;
  9. sin of clock time;
  10. cos of clock time.

  Clock time is the run's `dateTime` plus t. The features are standardised on the gate's training rows, and a missing
  value becomes 0.

**Gate.** g_k(t) = softmax_k( a_k + w_k · s_t ), with learned a_k and w_k.

**Merge (generalised mean).** z(t) = (1/tau) · log sum_k g_k(t) · exp(tau · z_k(t)).
- tau = 4 · tanh(u) is learned, so tau lies in (−4, 4).
- When |tau| < 1e-3, the limit sum_k g_k z_k is used.

**Patient offset.** z_final(t) = z(t) − beta · b(f).
- b(f) is the median of z over the patient's fingerprint window.
- beta = sigmoid(v) is learned, in (0, 1).

**Output.** p(t) = sigmoid(z_final(t)). Impedance seconds score 0.

**Learned parameters.**
- `G_full` (K = 5 experts: `eeg`, `hr`, `mov`, `all`, `clu`): 5 × 11 + 2 = 57 parameters.
- `G_mod` (K = 4, no `clu`): 46 parameters.

**Loss.**
- Weighted cross-entropy on the gate's training rows (the detector-sample rule and weights).
- Plus a load-balancing term 0.01 · K · sum_k (mean_t g_k)², so the gate does not send everything to one expert.
- Plus L2 regularisation 1e-3 · ||w||².

**Fit.**
- Full-batch L-BFGS (PyTorch, strong Wolfe line search), at most 200 iterations.
- Initial values: a = 0, w = 0, u = 0 (tau = 0) and v = 0 (beta = 0.5).
- The gate is trained on at most 400,000 rows: all positive rows, plus negatives sampled at random with seed 20261118
  and their weights scaled up to match.
- If a fit returns a non-finite loss, that fold uses the uniform gate with learned tau and beta, and is flagged. There
  are no re-runs with other settings.

### Nested training (so the gate never sees an expert's score on that expert's own training patients)

For each outer fold k, the training patients T_k are the other 4 folds.

1. **Inner loop:** for each fold i in T_k,
   - fit the clusters and train all experts on T_k \ i;
   - score fold i's gate rows:
     - its detector-sample rows;
     - 2,000 random non-impedance seconds from each patient's fingerprint window, used only for b(f).
2. **Fit the gate** (a, w, tau, beta) on these out-of-fold expert scores.
3. **Refit** the clusters and all experts on all of T_k.
4. **Score** every second of fold k's patients and apply the gate. b(f) comes from all non-impedance seconds in the
   patient's window.

### Decisive

`G_full` − `all` at 24 / 24 h **>= +0.05 with lower bound > 0**, and `G_full` − `all` at 6 / 24 h **>= 0** (point
estimate). `all` is the outer-fold `all` expert.

### Reported, not decisive

Each variant uses the same nested scheme and is compared with `all` at every operating point.

| Variant | What it isolates |
| --- | --- |
| `G_mod` | the moment gate without patient routing; also `G_full` − `G_mod` |
| `clu` alone | zero-shot patient routing without a gate |
| `eeg`, `hr`, `mov` alone | single-modality experts |
| uniform gate (a = w = 0 fixed; tau, beta learned) | the value of learned routing |
| tau fixed at 0 / 1 / 4 | the merge rule: mean of logits / linear pool of odds / near-max |
| beta fixed at 0 | the value of the patient offset |
| + push loss | a low-false-alarm training target (below) |
| stacked logistic regression on [z_1..z_K, s_t] | a standard stacker, L2, C = 1, standardised, same nested rows |

**Push loss.** The cross-entropy plus 1.0 × the mean over training seizures of
softplus( (q − max_{t in seizure} z_final(t)) / 0.5 ).
- q is the 99.9th percentile of the negative rows' z_final.
- q is recomputed every iteration, with no gradient through it.

**Also reported:**
- tau and beta learned in each outer fold;
- mean gate weights overall and at seizure seconds, by seizure group;
- per-patient false alarms at the pooled 24 / 24 h cutoff for `all` and `G_full`: their spread, and the number of
  patients above 3 times the pooled rate;
- all results restricted to hours after the fingerprint window;
- per-second AUROC of every score.

## Checks before the notebook is handed over (run locally, no stage-5 result seen)

1. **Reference exactness.** On the 25 pilot patients, the stage-5 code's `all`, `eeg`, `hr` and `mov` experts, under
   the outer folds, reproduce the stage-3 pilot event sensitivities exactly (for example, `all` 0.355 and `eeg`
   0.258 at 24 / 24 h).
2. **Gate unit test, on synthetic data.**
   - One synthetic expert is informative only when "rest" = 1, another only when "rest" = 0.
   - The fitted gate must put more than 70% of its weight on the right expert in each state.
   - With tau free and the experts' errors set up so that max beats the mean, the fit must reach tau > 1.
3. **Merge limits.** The pool equals the mean of logits as tau → 0, and the max and min for large ±tau. This is checked
   numerically: done 4 Dec, matches to 1e-6.
4. **Leakage guard.** Assertion: no expert scoring a patient was trained on rows from that patient, in either loop.
5. **Dry run** of the notebook end to end on 6 pilot patients (`SMOKE = True`), in a folder with no repository.

Smoke results and local check outputs are plumbing only and are not reported as findings.

## Notebook and compute

**Where it runs.** One self-contained Kaggle notebook, `kaggle/s5_patient_experts.ipynb`, built by
`kaggle/build_notebooks.py`.
- The code is embedded, and the data comes from OpenNeuro only.
- `PATIENT_SET = "all96"` is the default. The test split is refused.
- `RUN = ("C1", "C2")`. Results are saved after each test.

**Estimated time on a Kaggle CPU session** (4 CPUs), extrapolated from notebook 1's timings:

| Step | Estimate |
| --- | --- |
| Download and build all 96 patients | about 30 min |
| C1: 480 small fits and 480 target scorings | about 1.5 h |
| C2: 200 expert fits, about 50 gate fits, scoring and bootstrap | about 2 h |
| Total | about 4 h, within Kaggle's 12-h session limit |

**Outputs** (zipped):
- `s5_premise.json` / `.md`
- `s5_premise_targets.csv`
- `s5_experts.json` / `.md`
- `s5_experts_seizures.csv`
- `s5_gate_params.json`
- the index

## Decision

| C1 | C2 | Next |
| --- | --- | --- |
| any | **pass** | Stage 6: freeze `G_full` (experts and gate refit on all 96 by the same recipe), then one evaluation on the 29 test patients under its own spec, bar >= +0.05 vs `all` with lower bound > 0. With 29 patients, the final test can confirm a gain of roughly +0.07 or more. If C1 failed, the write-up makes no claim that patient similarity drives the gain. |
| pass | fail | Patient similarity matters, but this network does not use it well. The result is written up. A few-shot variant (routing after a patient's first seizures) needs a new spec. No stage 6 for this model. |
| fail | fail | Idea C is dropped. The remaining work is P4 and P5 (stage-2 decisions). |

A test that fails is not retuned on these patients. Nothing above changes after seeing results.

## Amendment 1 (4 Dec 2026, after the spec was frozen, before any stage-5 code ran on data or any result existed)

Found while writing the code. None of these depend on any stage-5 output.

1. **No clock time.** Every recording's `dateTime` in SeizeIT2 is anonymised: all 2,072 training runs read
   2000-01-01 00:00:00. State features 9 and 10 (sin and cos of clock time) therefore cannot be computed and are
   dropped, leaving s_t with 8 features. The rest flag (feature 8) and motion remain as sleep/wake proxies.
2. **Global intercept.** A learned constant c is added to z_final. It shifts every score equally, so it cannot change
   any ranking or any event result. Without it, beta · b(f) would double as an intercept, because b is about the same
   for most patients, and beta could not do its job.
3. **Small tau.** For |tau| < 1e-3 the pool uses the second-order expansion
   sum_k g_k z_k + (tau/2) · (sum_k g_k z_k² − (sum_k g_k z_k)²) instead of the first-order limit. The value differs
   by O(tau). With the first-order limit, tau would have zero gradient at its starting value 0, and L-BFGS could
   never move it.
4. **Parameter counts after 1 and 2.**
   - `G_full`: 5 × 9 + 3 = 48 parameters.
   - `G_mod`: 4 × 9 + 3 = 39 parameters.
5. **Clarifications (no change).**
   - The fingerprint window is the first 86,400 non-impedance seconds on the zero-gap clock.
   - The permissive threshold is searched with `thr_rp1` for the four single-signal reference experts (`eeg`, `hr`,
     `mov`, `all`, as for the stage-3/4 detectors). It is searched with `thr_quantile` for every combined score,
     including `clu` (as stage 4 did for its non-detector scores).
   - The gate is fitted with PyTorch's L-BFGS in float64.
   - Check 5 (dry run) uses 9 pilot patients instead of 6: sub-004, -013, -036, -037, -041, -051, -053, -090,
     -091. With 6, C1 has too few eligible source patients (3 or more seizures, not the target) to draw nearest,
     random and farthest sets. In the dry run only, k is half the eligible set instead of 10. The run is
     plumbing only.

## Amendment 2 (4 Dec 2026, found in the check-5 dry run; plumbing only, no stage-5 result seen)

**Push loss, how q is held.** The spec says q "is recomputed every iteration". The first code recomputed it at every
function evaluation, including the evaluations inside L-BFGS's line search. That way the objective changes while the
line search is measuring it, and the line search fails. In the dry run the `push` gate kept its starting tau and beta
in every fold. On synthetic data it stopped after 4 iterations, with a cross-entropy of 0.33 vs 0.032 without push.

The code now follows the spec's wording:
- q is computed once before each L-BFGS iteration, then held fixed during that iteration's line search;
- it carries no gradient;
- the optimiser keeps its history across iterations;
- the fit stops after 200 iterations, or when no parameter moves by more than 1e-10.

On the same synthetic data the fit now runs 106 iterations, with a cross-entropy of 0.0323 (0.0323 without push).
Local check 2c guards this. Nothing else changes.
