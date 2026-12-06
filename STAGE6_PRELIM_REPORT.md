# Stage 6: preliminary GO / NO-GO report (consolidated)

Inputs: s6_R1_results.zip, s6_R2_results.zip, s6_R2b_results.zip.

Detector fingerprint R1 `0e6abc5f8523c7ae` vs R2 `61469e1d829ae571`: **MISMATCH**: the sessions did not produce identical LightGBM scores (library or hardware difference); comparisons within a notebook are unaffected, comparisons across notebooks must say so.

| Idea | Owner | Decision |
| --- | --- | --- |
| Idea 1 | R1 | **CONDITIONAL GO** |
| Idea 9 | R1 | **CONDITIONAL GO** |
| Idea 3 | R1 | **GO** |
| Idea 7 | R1 | **GO** |
| Idea 2 | R1 | **GO** |
| Idea 5 | R2 | **NO-GO** |
| Idea 6 | R2 | **NO-GO** |
| Idea 4 | R2b | **NO-GO** |
| Idea 8 | R2 | **NO-GO (blocked, not tested)** |

## Idea 1

**A. Hypothesis.** A label-free, per-patient threshold from the first day of wear (EVT return level of unlabelled candidate peaks) keeps each patient's false alarms within a chosen budget far more often than a pooled cutoff, at little sensitivity cost.

**B. Comparison.** Pre-registered rule: Gate (E5, planted, Poisson arrivals): true-rate compliance of EVT >= 0.85 at every k in {0.29, 1, 6, 24} (delta 0.1), and B2 at least 0.10 below EVT at k <= 1. If the gate fails, Idea 1 is NO-GO. C1: EVT raw compliance (realised rate <= k) >= 0.80 at k = 6 and k = 24 (detector all, delta 0.1, T_c = 24 h). C2: EVT count compliance (count <= Poisson 90 % quantile at k) >= 0.80 at k = 1 and k = 2. C3: EVT raw compliance - B0 >= +0.15 at k = 6 or k = 24, patient-bootstrap lower bound > 0. C4: EVT patient-weighted sensitivity - B3 (105 %-of-max) lower bound > -0.02 at k = 6 and k = 24. GO: gate and C1-C4. CONDITIONAL GO: gate, C3 and (C1 or C2). Otherwise NO-GO.

Criteria as measured: gate = True, C1 = False, C2 = True, C3 = True, C4 = True

**C. Potential.** Main paper: per-patient alarm-budget guarantees for wearable seizure detection.

**D. Decision.** CONDITIONAL GO

## Idea 9

**A. Hypothesis.** Post-processing rules look better or worse mainly because they change the false-alarm rate; at a matched budget their ranking changes, and refractory periods help because false alarms cluster.

**B. Comparison.** Pre-registered rule: G9: median per-patient extremal index of false alarms (k = 24, B0 cutoff) <= 0.80 (false alarms cluster). R: a refractory post-processor (PP4 or PP5) gains >= +0.03 pooled sensitivity over PP0 at matched k (6 or 24), lower bound > 0. M: the post-processor ranked first by sensitivity at the fixed 0.5 threshold differs from the one ranked first at matched k = 24, and the fixed-threshold false-alarm rates span >= 2-fold. GO: G9 and R. CONDITIONAL GO (as a section of Idea 1, not a paper): M. Otherwise NO-GO.

Criteria as measured: G9 = True, R = False, M = True

**C. Potential.** A section of the Idea-1 paper (matched-budget comparison of published post-processing).

**D. Decision.** CONDITIONAL GO

## Idea 3

**A. Hypothesis.** Label-free day-1 information predicts which patients the calibrated detector will serve well.

**B. Comparison.** Pre-registered rule: Outcome: realised sensitivity under EVT (all, k = 24, delta 0.1) for patients with >= 2 evaluation seizures. Model: ridge on 5 pre-specified label-free day-1 predictors (log rate, log GPD scale, median heart rate, median delta power, active share), leave-one-patient-out. GO (as a secondary aim of Idea 1): c-index >= 0.65 and bootstrap lower bound > 0.50. CONDITIONAL GO: c >= 0.58 and permutation p < 0.10. Otherwise NO-GO.

Criteria as measured: c = 0.7, ci_lower = 0.568, p_perm = 0.002

**C. Potential.** Secondary aim of Idea 1 (patient suitability).

**D. Decision.** GO

## Idea 7

**A. Hypothesis.** Modalities differ in detection latency at matched false-alarm budgets.

**B. Comparison.** Pre-registered rule: GO (as an optional section): for some detector pair (ecg-eeg, all-eeg, all-ecg) the paired median latency differs by >= 5 s with a bootstrap interval excluding 0 at both k = 6 and k = 24, or the share detected within 30 s of onset differs by >= 0.05 with interval excluding 0. Otherwise NO-GO as a standalone contribution (descriptive only).

Criteria as measured: any_pair_passes = True

**C. Potential.** Optional section; standalone only if differences are large.

**D. Decision.** GO

## Idea 2

**A. Hypothesis.** Earlier pre-registered comparisons on SeizeIT2 can reverse under plausible cohort selection more than under seeds or fold splits.

**B. Comparison.** Pre-registered rule: a: for at least one pre-registered comparison, the probability that a random 25-patient cohort reverses the sign found on all 96 is >= 0.20. b: for that comparison the between-cohort SD is >= 2x the larger of the between-seed and between-split SDs. GO: a and b. CONDITIONAL GO: a only. NO-GO: every reversal probability < 0.05. Otherwise CONDITIONAL GO.

Criteria as measured: a = True, a_and_b = True, all_reversal_below_0_05 = False

**C. Potential.** Fallback / companion paper on conclusion fragility.

**D. Decision.** GO

## Idea 5

**A. Hypothesis.** Modality-dropout training keeps a single detector robust when a signal is missing.

**B. Comparison.** Pre-registered rule: Primary level 24 false / 24 h, secondary 6. Difference = augmented - unchanged detector, pooled event sensitivity, patient bootstrap 95 % interval. Cost: at scenario 'none' the augmented detector's lower bound must be > -0.02. Gain: >= +0.05 with lower bound > 0 in at least two of no_ecg, no_mov, no_eeg1, eeg_only at 24 / 24 h. Versus routing (detector retrained without the missing block): mean difference over the four scenarios >= -0.02. GO: cost, gain and routing. CONDITIONAL GO: cost and gain only (routing is as good: the cheaper single-model story is the contribution). NO-GO otherwise.

Criteria as measured: cost = False, gain_scenarios = ['no_ecg'], gain = False, mean_vs_routing = 0.004

**C. Potential.** Short methods paper or a robustness section.

**D. Decision.** NO-GO

## Idea 6

**A. Hypothesis.** A loss that pushes positives above the hardest negatives improves sensitivity at low false-alarm budgets.

**B. Comparison.** Pre-registered rule: Difference = MLP(BCE + top-push, best lambda chosen on 6 / 24 h) - MLP(BCE) at 24 / 24 h; the chosen lambda is reported with its own interval at both levels (selection noted as post hoc for the second level). GO: difference >= +0.03 with lower bound > 0 at 24 / 24 h AND the top-push MLP is within 0.02 of LightGBM-all (point estimate) or better. CONDITIONAL GO: difference >= +0.03 with lower bound > 0, but the MLP backbone stays > 0.02 below LightGBM (the loss works; the backbone is the limit). NO-GO otherwise.

Criteria as measured: best_lambda = tp2, diff_vs_bce_24 = -0.009, lower_bound = -0.057, gap_vs_lightgbm_24 = -0.085

**C. Potential.** Methods contribution if it transfers to the LightGBM-level backbone.

**D. Decision.** NO-GO

## Idea 4

**A. Hypothesis.** Cross-modal self-supervised pretraining on raw EEG and ECG improves a raw-signal detector.

**B. Comparison.** Pre-registered rule: 

Criteria as measured: C_minus_A = 0.155, C_minus_A_lower = -0.008, C_minus_lgb_all = -0.186, C_minus_lgb_eeg = -0.021, n_test_patients = 20

**C. Potential.** Representation-learning paper if competitive with features.

**D. Decision.** NO-GO

## Idea 8

**A. Hypothesis.** A one-shot seizure template personalises detection.

**B. Comparison.** Pre-registered rule: Not run: see BLOCKER_8.

Criteria as measured: tested = False

**C. Potential.** Blocked: needs untouched patients.

**D. Decision.** NO-GO (blocked, not tested)

