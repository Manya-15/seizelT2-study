# Stage 7: reassessing time-to-alarm (Idea 7) and top-push (Idea 6), and what can be reused across ideas (6 Dec 2026)

Status: **the plan below has been run (6 Dec 2026). The results are in [STAGE7_REPORT.md](STAGE7_REPORT.md):**
- time-to-alarm is kept only as a descriptive co-endpoint;
- top-push is discarded;
- onset weighting is not retained;
- Idea 1 fails the matched-rate comparison (M).

The original plan follows unchanged. The diagnoses below use only the
stage-6 results ([STAGE6_PRELIM_REVIEW.md](STAGE6_PRELIM_REVIEW.md)). The recommendations in section 5 are provisional
until the three stage-7 session notebooks have run. Their split, setup and exports are described in
[STAGE7_EXECUTION.md](STAGE7_EXECUTION.md); that document replaces the single notebook first planned here. The rules
are fixed now, before any data is seen:
- `RULES7` in [kaggle/stage7_integ.py](kaggle/stage7_integ.py);
- `RULES7S` in [kaggle/stage7_sessions.py](kaggle/stage7_sessions.py), which adds the matched-rate baseline
  comparison, the robustness rule R and the final mapping.

Per CLAUDE.md, these files and the code are the stage-7 spec: push them before the run.

All of stage 7 is **exploratory**. It uses the same 96 training patients that informed the fixes it tests. A
positive result justifies a confirmatory, pre-registered run; it is not a claim. The locked split is not touched.

## 0. Summary

| | Time-to-alarm (Idea 7) | Top-push loss (Idea 6) |
| --- | --- | --- |
| Stage-6 rule | GO | NO-GO |
| My stage-6 reading | NO-GO as a contribution | NO-GO |
| Main reason | the rule passed on detection rate, not on latency; latencies differ by 1–3 s between modalities | no gain at the pre-registered level (24 / 24 h); the MLP backbone is 0.08 below LightGBM |
| Where the limitation lies | design (the rule) and evaluation (latency measured at the wrong threshold); the hypothesis was narrow; the concept is not refuted | backbone and evaluation level; formulation partly (batch-level loss for an event-level target); no sign of optimisation or stability problems |
| What is worth keeping | time-to-alarm as an endpoint of the alarm-budget method, and as a check on post-processing | the principle (train against the negatives that cause false alarms at strict budgets), in a gradient-boosting form |
| Provisional recommendation | **integrate into Idea 1** as a co-endpoint; not an idea of its own | **discard the MLP loss**; the gradient-boosting form is **modified and revalidated**: a supporting component only if it passes, discarded if not |

A note on naming: the research-direction doc has no "Idea 7B". Its Idea 7 is the latency idea, "time-to-alarm by
modality". Stage 6 gave it GO by rule and NO-GO by my reading, not "conditional NO-GO". This document treats it as
that idea.

## 1. Time-to-alarm (Idea 7)

### 1.1 Why it got its assessment

- **Hypothesis tested:** some pair of modalities (EEG, ECG, all) differs by at least 5 s in time-to-alarm at 6 and at
  24 false alarms / 24 h, OR by at least 0.05 in the share of seizures detected within 30 s.
- **What happened:** the rule passed through the second clause. The share detected within 30 s mixes two things,
  whether a seizure is detected at all and how fast. `all` detects more seizures (0.46 against 0.35 / 0.38 at
  6 / 24 h), so it passes on detection rate alone.
- **The latency itself:** on seizures both detectors catch, the paired median differences are 1–3 s, with intervals
  that include 0 or nearly do. Median latencies are 5–10 s for every detector.
- So the evidence on the stated hypothesis (modalities differ in speed) is **null**. GO was an artefact of a rule I
  wrote badly.

### 1.2 Which part failed: concept, implementation, design or evaluation

| Level | Verdict | Evidence |
| --- | --- | --- |
| Concept (time-to-alarm matters) | **not refuted** | Clinically, time-to-alarm is the second endpoint after sensitivity: a late alarm cannot trigger help during the seizure. Stage 6 tested only one narrow question about it. |
| Hypothesis (modalities differ in speed) | **narrow, and probably small** | The 8-of-10 rule gives every detector a floor of about 8 s, so there is little room for differences. Stage 6 found 1–3 s. |
| Design (decision rule) | **flawed** | The within-30-s clause confounds detection rate with speed. Fixed in stage 7: only paired latency on co-detected seizures counts. |
| Evaluation (measurement) | **biased, found in this reassessment** | Stage 6 timed each alarm at the moment the rule fired at the permissive *base level* (100 candidates / 24 h). The alarm that the detection count uses fires only when the score passes the *applied* threshold, which is the same moment or later. So stage 6 underestimated every latency, and more so at strict budgets. |
| Implementation | **correct otherwise** | Same candidates and tolerance windows as every stage. |

**The question stage 6 never asked is the one that matters for this project.** Idea 1 replaces the pooled cutoff
with stricter per-patient thresholds, so it can delay alarms even when it still detects the seizure. Compliance and
sensitivity cannot show that cost; only time-to-alarm can.

### 1.3 Can it be integrated?

| Option | Assessment |
| --- | --- |
| **Co-endpoint of Idea 1** (compliance, sensitivity, time-to-alarm for every method) | Recommended. Costs nothing: the times are already computed. It is the only way to see a delay cost of per-patient thresholds. |
| **Check inside Idea 9** (matched-budget post-processing) | Worth testing (part T3). Post-processors with longer windows can gain sensitivity at a matched budget by alarming later, and the sensitivity ranking alone hides that. |
| **Training signal** (weight the first seconds of seizures) | Worth one test (part A, arm `onset`). It is the only way time-to-alarm could improve the detector rather than describe it. |
| **Decision mechanism** (delay-aware thresholds, alarm early on a lower threshold) | Not proposed. It adds a second threshold and a new trade-off, and there is no evidence yet of a delay problem to solve. Revisit only if T1 / A show Idea 1 delays alarms. |
| **Independent idea** | No. As a stand-alone contribution, "modalities differ in speed" was null. |

## 2. Top-push loss (Idea 6)

### 2.1 Why it failed

| Possible cause | Verdict | Evidence |
| --- | --- | --- |
| No gain over existing losses | **yes, at the pre-registered level** | At 24 / 24 h, top-push − BCE = −0.009 (CI −0.057 to +0.069). |
| Backbone | **main cause** | The MLP stays 0.08 below LightGBM at 24 / 24 h, whatever the loss. Even a real loss effect cannot close that gap. |
| Evaluation level | **wrong level for the hypothesis** | Top-push concentrates on the highest-scoring negatives. Those set the threshold at *strict* budgets. The primary level was 24 / 24 h, the loosest. Post hoc, at 6 / 24 h every λ gains +0.03 to +0.07, and q = 0.002 gains +0.071 (CI +0.020 to +0.138). That q was picked from four variants, so it is a lead, not a finding. |
| Formulation | **partly** | The loss pushes positive seconds above the top q of negative seconds *in each batch*. The training sample holds only 4 % of negative seconds, chosen at random. So the batch's "top" negatives are not the record's hardest negatives, and the hardest negatives were mostly never sampled. Seconds are also not the unit that matters: a false alarm is an event formed by the 8-of-10 rule. |
| Optimisation or stability | **no evidence of a problem** | The loss fell in training. The effect has the same sign for every λ at 6 / 24 h. Per-second AUROC fell (0.86 → 0.75), which is the expected trade of global ranking for the top of the ranking, not instability. |

### 2.2 What remains useful

- **Useful:** the principle that at a strict alarm budget, only the few highest-scoring negative periods matter, and
  training should concentrate on them.
- **Not useful:**
  - the MLP backbone;
  - the per-batch pairwise hinge;
  - per-second AUROC as a criterion. Top-push lowers it by design, so it is reported but never used for a decision.

### 2.3 How the principle could enter a gradient-boosting detector

| Form | Assessment |
| --- | --- |
| Auxiliary loss next to BCE in the MLP | Rejected: the backbone is the limit. |
| Custom LightGBM objective with a top-push gradient | Rejected for now. A hinge on pairs has zero second derivative, which gradient boosting needs. The pairs must be rebuilt every iteration. It is a lot of code to test a principle. |
| LambdaRank with one query per patient | Rejected. Queries would be about 250,000 seconds long. It ranks seconds, not alarm events. |
| **Hard-negative mining** (chosen) | The minimal faithful form. Per patient, find the negative seconds a model scores highest, then add them to training with extra weight. To avoid leakage, an inner model trained on the other half of the training patients finds them. Cost: two extra fits per fold. The final model is the same 300-tree LightGBM, so inference is unchanged. |

Per the brief, top-push is not forced into the method. If the hard-negative arms fail their rule, the idea is
discarded in every form.

## 3. Compatibility matrix: reusable components from every idea

| Component | Original idea | Potential integration | Expected benefit | Technical challenges | Tested in stage 7 |
| --- | --- | --- | --- | --- | --- |
| Time-to-alarm, measured at the applied threshold | 7 | Co-endpoint of Idea 1 (every method, every budget) | Shows whether per-patient thresholds delay alarms | Must use the same alarm as the detection count (fixed); compare on co-detected seizures only | V, T1, A |
| Time-to-alarm under matched post-processing | 7 × 9 | Section of the Idea 9 analysis | Reveals sensitivity bought with delay | Longer windows delay by design; needs a paired comparison | T3 |
| Onset weighting (first 20 s ×3) | 7 | Detector training | Earlier alarms | May add early false alarms; needs row-to-second indices in the sample | A (`onset`) |
| Hard-negative mining | 6 | Detector training under strict budgets | Fewer high-scoring false alarms → more sensitivity at k ≤ 2 | Leakage (solved by inner cross-fitting); hard negatives may be artefacts or unlabelled seizures; it reshapes the score tail that Idea 1's tail model fits | A (`hn1`, `hn3`) |
| Idea 1 v2 (shape grid [−1, 0.6], base level 200 / 24 h) | 1 (stage-6 fixes) | Core method | Removes the grid-edge defect; better compliance at k = 24 (0.58 → 0.77 in the stage-6 ablation) | Post hoc fixes on the same patients | V |
| Matched-budget comparison | 9 | Method of every comparison in Idea 1 | Fair ranking of post-processors and detectors | None | already used (B0 matching in T3 and A) |
| Refractory-period cost | 9 | Deployment guidance in Idea 1 | Avoids losing clustered seizures | Needs a seizure-cluster count to explain it | no (cheap descriptive check, later) |
| Extremal index / declustering | 9 | Rate model of Idea 1 | Corrects under-coverage when false alarms come in bursts | Median θ = 0.79 is mild; negative-binomial rates already absorb overdispersion; Poisson vs NB changed almost nothing in stage 6 | no: low expected value |
| Day-1 suitability score | 3 | Triage / abstention: flag patients the budget will cost sensitivity | Tells clinicians when not to trust the per-patient threshold | May be mechanical (outcome uses the same day-1 rate); needs the B0-outcome check first | no: a separate small check |
| Routing to a detector trained on the signals present | 5 | Deployment of Idea 1 (one calibration per route) | Keeps thresholds valid when a signal drops out (`all` falls 0.655 → 0.49 without ECG) | Per-route calibration; engineering, not a contribution | no |
| Modality-dropout augmentation | 5 | none | – | Routing does as well (+0.004) | – |
| Cohort-variance decomposition | 2 | Statistics section (why patient bootstrap; power of the locked split) | Justifies the evaluation design | None | no (already measured) |
| SSL raw encoder | 4 | Future feature source | Possibly better EEG features | 0.19 below LightGBM-all; under-powered pilot | no: parked |
| One-shot template | 8 | none | – | Untested (blocked) | – |

**Do these form one method?** Yes, but only around Idea 1. The core is a label-free per-patient alarm budget on a
fixed detector. Ideas 9, 7, 2 and 3 contribute evaluation and reporting: how methods are compared, which endpoints are
reported, how uncertainty is estimated, and which patients to flag. They add almost no complexity to the method
itself. Detector changes (onset weighting, hard negatives) are optional, and enter only with evidence.

## 4. Integration experiments (the stage-7 notebook)

One notebook, CPU only, same 96 patients, folds and LightGBM detector as stage 6. Patient bootstrap, 2,000 draws.

### 4.1 Arms and comparisons

| Part | Baseline | + component | Modified integration | Full / ablation |
| --- | --- | --- | --- | --- |
| V | Idea 1 v1 (stage 6) | – | Idea 1 v2 (both fixes) | B0 on the same patients as reference |
| T1 | – | time-to-alarm per detector (eeg, ecg, all) at B0 k = 6, 24 | measurement corrected (applied threshold) | size of the stage-6 bias (base level vs applied threshold, same seizures) |
| T3 | PP0: 8 of 10 s | PP1 5/10, PP2 15/30, PP3 cumulative mean, all at matched B0 budgets | – | – |
| A | detector `all` | `onset`; `hn1` (weight 1); `hn3` (weight 3) | – | `full` = onset + hn3, compared with `all` and with each component (interference) |

Every arm in part A is evaluated twice:
- under the pooled held-out cutoff B0, at k = 2, 6, 24;
- under Idea 1 v2 per-patient thresholds, at k = 1, 2, 6.

A component has to work inside the framework, not only on its own.

### 4.2 Metrics (and why these)

- Event sensitivity, pooled and patient-weighted (Idea 1's unit is the patient).
- Share of patients within budget (Idea 1's primary claim).
- **Time-to-alarm:**
  - definition: onset to the first second at which the counted alarm fires;
  - summaries: median, 75th percentile, share within 10 s and 30 s;
  - paired differences: only on seizures both arms detect, so detection rate cannot leak into the comparison.
- False-alarm rate per patient (median), as a check.
- Per-second AUROC: reported, never decisive (see 2.2).
- Cost: training minutes per arm. Inference is unchanged, since every arm is the same model size.

### 4.3 Decision rules (fixed in `RULES7`)

| Rule | Passes if |
| --- | --- |
| V | v2's compliance at k = 24 ≥ v1 + 0.10, and not lower than v1 by > 0.05 at k = 1, 2, 6. Later parts use v2 either way. |
| T1 | some detector pair differs by ≥ 5 s in paired median time-to-alarm, interval excluding 0, at both k = 6 and 24 |
| T3 | at k = 6 or 24, the most sensitive post-processor is not PP0 **and** alarms ≥ 5 s later than PP0 (paired, interval excluding 0) |
| A-onset | paired median time-to-alarm ≤ −3 s (interval upper bound < 0) at B0 k = 6, **and** pooled sensitivity lower bound > −0.03 at k = 6 and 24 |
| A-hn (hn1, hn3 separately) | (+0.03 patient-weighted sensitivity under Idea 1 v2 at k = 2 **or** +0.03 pooled under B0 at k = 2, lower bound > 0) **and** B0 at k = 24 lower bound > −0.03 **and** Idea 1 v2 compliance at k = 2 not lower by > 0.05 |
| A-full | justified only if A-onset and some A-hn pass; interference if full alarms ≥ 2 s later than `onset`, or loses > 0.02 sensitivity against `hn3` (interval excluding 0) |

### 4.4 Optimisation conflicts checked

- **Hard negatives against Idea 1's tail model.** Hard negatives push down the highest false scores. That reshapes the
  tail that Idea 1 fits on day 1, so a detector change could break compliance. The A-hn rule therefore requires
  compliance under Idea 1 v2 not to drop by more than 0.05.
- **Onset weighting against false alarms.** Up-weighting early seizure seconds can raise scores on look-alike
  non-seizure periods. Evaluating at a fixed false-alarm budget makes that show up as lost sensitivity, which the
  A-onset rule bounds.
- **Combining both.** `full` is compared with each component on that component's own measure.
- **Decision rules and the full methodology.** No rule requires a combination to win: combining is not assumed to help.

### 4.5 Deliberately not tested here

| Not tested | Why |
| --- | --- |
| Extremal index in the rate model | Low expected value (mild clustering; the rate model already absorbs it) |
| Idea 3 B0-outcome check | A separate 10-minute analysis on the stage-6 outputs; no integration question |
| Routing | Engineering. Stage 6 settled it: routing matches dropout. |
| Drift term / daily recalibration of Idea 1 | A method change of its own. It belongs in the confirmatory Idea 1 spec, not in a reuse test. |

## 5. Recommendations

| Component | Provisional recommendation (now) | Final recommendation, by stage-7 outcome |
| --- | --- | --- |
| Time-to-alarm | **Integrate into Idea 1** as a co-endpoint, reported for every method and budget. Not retained as an independent idea. | T1 or T3 passes → also a results section (time-to-alarm carries information that sensitivity hides). Neither passes → a descriptive endpoint only. A-onset passes → onset weighting is also kept as a supporting detector component. |
| Top-push, MLP loss | **Discard.** | – |
| Top-push principle as GBDT hard negatives | **Modify and revalidate** (part A). | hn1 or hn3 passes → **supporting component only**, needing confirmation on new patients. Both fail → **discard** in every form. |

Scientific reasoning in one line each:
- Time-to-alarm measures something the budget method can change and nothing else measures. That makes it an
  endpoint, whatever the modality result.
- Top-push answers a detector question, and the project's contribution is not a new detector. The idea earns a place
  only if it improves the budget method's sensitivity at strict budgets without costing compliance.

## 6. Resulting methodology (if stage 7 confirms the provisional reading)

1. **Core:** a label-free per-patient alarm budget (Idea 1 v2) on a fixed multimodal LightGBM detector, calibrated on
   the first 24 h.
2. **Endpoints:**
   - share of patients within budget;
   - patient-weighted and pooled sensitivity;
   - time-to-alarm.
3. **Comparison method:** matched-budget comparisons for every detector and post-processor (Idea 9), with the
   refractory-period caution.
4. **Supporting sections:**
   - day-1 suitability as a triage flag (Idea 3, after its check);
   - variance decomposition justifying the patient bootstrap and the locked-split size (Idea 2);
   - routing for missing signals (Idea 5, deployment note).
5. **Optional detector components:** hard negatives and onset weighting, each only if its stage-7 rule passes.
6. **Excluded:**
   - the top-push MLP;
   - SSL raw encoder (parked);
   - dropout augmentation;
   - one-shot template.

## 7. How to run

Superseded by [STAGE7_EXECUTION.md](STAGE7_EXECUTION.md). The single notebook first planned here became three
parallel sessions:
- **S1:** threshold layer and baselines (parts V, M, SENS, T1, T3);
- **S2:** the component arms of part A;
- **S3:** robustness of the components.

Build them with `python kaggle/build_s7_notebooks.py`.

## 8. Verification so far (local, synthetic data only)

These checks only show that the code runs and computes what it claims. They say nothing about SeizeIT2:
- Time-to-alarm matches hand examples: the alarm comes at the first second above the cutoff at or after the rule time; the earliest alarm counts per seizure; no alarm above the peak gives NaN.
- On 15 synthetic patients, for all three detectors and two budgets, "seizure detected" and "seizure has a time-to-alarm" agree for every seizure. A first version of the latency failed this check: it used a stricter alarm than the detection count, and that is how the definition in 1.2 was settled.
- Onset weighting multiplies 900 synthetic rows by 3 and lowers none.
- Parts V, T1, T3 and A run end to end on the synthetic patients and write their JSON and report (20 / 20 checks pass).
- The notebook is valid nbformat 4. Every code cell parses, and the embedded `stage7_integ.py`, `stage6_core.py`, `stage6_r1.py` and `folds.py` match the files on disk.
- Not tested locally (needs the real data): the download cells, `build_sample_idx` on real feature tables, run time and memory.

## 9. Limitations

- Exploratory: the v2 fixes were chosen after seeing these patients. Passing parts justify a confirmatory spec, not a
  claim.
- With the corrected definition, the stage-6 latency figures (medians 5–10 s) are lower bounds. T1 reports how much
  they move.
- The hard-negative fraction (0.5 % of each patient's seconds) and weights (1, 3) are single choices, not tuned.
  Tuning them until something passes is ruled out.
- A-full combines onset with hn3 only, the stronger top-push emphasis. If only hn1 passes, the combination tested is
  not the one that passed; the report says so.
