# Stage 6 preliminary results: review and comments (5 Dec 2026)

Inputs: `s6_R1_results.zip`, `s6_R2_results.zip`, `s6_R2b_results.zip`, from full Kaggle runs (no smoke files).
The rule-based report is [STAGE6_PRELIM_REPORT.md](STAGE6_PRELIM_REPORT.md). Result files (JSON, decision
reports, figures) are in [results/s6/](results/s6/). Checkpoints are left in the zips.

The decisions below are the ones the pre-registered rules give. Comments marked **post hoc** were made after
seeing the results. They do not change any decision, but some show where a rule I wrote did not test what it was
meant to test.

## 1. Did the runs work?

| Check | R1 | R2 | R2b |
| --- | --- | --- | --- |
| Patients / runs / seizures | 96 / 2,072 / 702 | same | same |
| Runs with errors, ideas with errors | 0, none | 0, none | 0, none |
| Code hashes, library versions | identical across the three | | |
| Hardware | 4 CPUs, no GPU | 4 CPUs, 2 × T4 | 4 CPUs, 2 × T4 |
| Runtime after download | 113 min | 67 min | 20 min |

- **Reproduces the earlier stages.** R2's baseline `all` detector gives 0.655 at 24 false / 24 h, the same as stages
  4 and 5. At 6 / 24 h it gives 0.452, against 0.444 in stage 5.
- **Fingerprint mismatch** (R1 `0e6abc5f…`, R2 `61469e1d…`). Data, code and library versions are identical; the
  sessions ran on different Kaggle machines (CPU image vs GPU image). The fingerprint hashes score sums to 3
  decimals, so last-bit floating-point differences from the feature build or LightGBM's threaded training already
  change it. My reading: a hardware difference, not a code or data error. No decision compares numbers across
  notebooks, so no decision is affected. The fingerprint was too strict; next time compare event sensitivity
  instead.
- The R2 report says Idea 6 used "2 GPU(s)". That field counts the GPUs found. The MLP code used one GPU.
- The runtime estimates I gave (4–7 h for R1) were 2–4 times too high.

## 2. Decisions, and my reading of them

| Idea | Rule gives | My reading | Why (details below) |
| --- | --- | --- | --- |
| 1 alarm budget | CONDITIONAL GO | CONDITIONAL GO, needs a fix before a confirmatory run | works at k ≤ 6, fails at k = 24; tail shape at the grid edge; costs sensitivity against B0 |
| 9 matched post-processing | CONDITIONAL GO | CONDITIONAL GO, as a section of Idea 1 | rankings flip at a matched budget; refractory periods cost sensitivity |
| 3 suitability | GO | CONDITIONAL GO | real signal, but it comes from one predictor and may be partly mechanical |
| 7 latency | GO | NO-GO as a contribution | the rule passed on detection rate, not latency |
| 2 fragility | GO | CONDITIONAL GO, at most a short note | passed on a comparison whose effect is about zero |
| 5 missing modality | NO-GO | NO-GO | retraining without the missing signal does as well |
| 6 top-push loss | NO-GO | NO-GO | helps at 6 / 24 h only; the MLP is 0.08 below LightGBM |
| 4 SSL raw encoder | NO-GO | NO-GO for now (under-powered trial) | SSL beats scratch by +0.155, but the network stays 0.19 below LightGBM |
| 8 one-shot template | NO-GO (blocked) | NO-GO | not tested |

## 3. Researcher 1

### Idea 1: label-free per-patient alarm budget (rule: CONDITIONAL GO)

Evaluable patients: 79 of 96 (17 have less than 48 h of wear). Detector `all`, calibration on the first 24 h, δ = 0.1.

| k / 24 h | 0.29 | 1 | 2 | 6 | 24 |
| --- | --- | --- | --- | --- | --- |
| Within budget, EVT | 0.89 | 0.95 | 0.96 | 0.84 | **0.58** |
| Within budget, B0 (pooled cutoff) | 0.72 | 0.68 | 0.71 | 0.67 | 0.62 |
| EVT − B0, within budget (95 % CI) | +0.16 (+0.06, +0.25) | +0.27 (+0.17, +0.35) | +0.25 (+0.14, +0.37) | +0.16 (+0.03, +0.29) | −0.04 (−0.19, +0.11) |
| EVT − B0, patient-weighted sensitivity (95 % CI) | **−0.13** (−0.21, −0.06) | **−0.11** (−0.18, −0.04) | **−0.08** (−0.16, −0.01) | −0.07 (−0.14, 0.00) | +0.01 (−0.05, +0.07) |

What holds:
- The planted gate passes: under Poisson arrivals, 0.90–0.96 of simulated patients are within budget.
- At k ≤ 6, EVT keeps 84–96 % of real patients within budget, against 67–72 % for the pooled cutoff. Under B0, about
  a third of patients exceed every budget (E1), so the problem Idea 1 targets is real.
- The same holds for the EEG-only detector: 0.90 vs 0.62 within budget at k = 6.
- Calibrating on 6 h instead of 24 h gives about the same compliance (0.89 at k = 6), useful for a clinical story.

What does not hold, or needs fixing:
1. **The tail-shape estimate sits at the edge of the grid.** The shared shape ξ is −0.4 in all 5 folds, the lowest
   value the grid allows (−0.4 to 0.6, my choice). The true tail is probably lighter still. That makes the
   thresholds too high at small k, which matches the next two points. Rate calibration is rejected (KS p < 0.001 at
   k ≥ 1). The mean predictive p-value of 0.68–0.78 means patients have fewer alarms than predicted: the method is
   conservative, not calibrated.
2. **Part of the compliance gain is bought with sensitivity.** At k ≤ 2, EVT detects 8–13 points fewer seizures
   (patient-weighted) than B0, with intervals that exclude 0. Its median patient has 0 false alarms at k = 1, so most
   of the budget goes unused. The pre-registered sensitivity criterion C4 compares with B3 (105 % of the day-1
   maximum), a weak baseline at large k. The relevant comparison is with B0, and there EVT loses at small k.
   - Post hoc, rough: B0's whole-record rates have 83–86 % of patients within twice the budget. EVT is ahead even
     against that looser bar.
   - The fair comparison is a compliance–sensitivity curve at matched pooled alarm rate; it has not been run yet.
3. **k = 24 fails, and day 1 does not represent later days.** At k = 24, the share within budget falls each day
   after calibration: 0.61, 0.57, 0.50, then 0.18 by day 4 (n = 11). B0 stays flat at 0.64–0.71.
   - False alarms rise over the stay (plausibly medication tapering in the monitoring unit; not checked).
   - The online update does not fix it.
   - With the base level at 100 candidates per day, k = 24 sits only 4× below it. A base level of 200 per day gives
     0.77 within budget at k = 24, against 0.58 (ablation).
4. **Ablations:** shape per patient, Poisson instead of negative-binomial rates, and activity-state rates change
   almost nothing. Trimming makes compliance worse.

Recommended next step, as a new pre-registered stage before any locked-split use:
- widen or free the shape (for example ξ ∈ [−1, 0.6]), or model the bounded probability scale directly;
- set the base level at 200 per day;
- add a drift term, or recalibrate daily;
- make the matched-alarm-rate compliance–sensitivity curve against B0 a primary endpoint.

### Idea 9: matched-budget post-processing (rule: CONDITIONAL GO)

- **Rankings flip once the alarm rate is matched.** At the fixed 0.5 threshold, the post-processors' false-alarm
  rates differ 9-fold (0.7 to 6.6 per 24 h). The 5-of-10 rule ranks first there, but only because it alarms most.
  At a matched 24 / 24 h, the cumulative-mean rule ranks first; Kendall τ between the two rankings is −0.2. Gains at
  matched budgets are small: +0.01 to +0.03, and only the firing-power rule's +0.010 at 24 / 24 h has an interval
  excluding 0.
- **Refractory periods hurt.** At a matched budget, a 5-min refractory loses 0.024 (CI excludes 0) and a 30-min one
  loses 0.10 at 6 / 24 h and 0.31 at 24 / 24 h.
  - Likely cause (post hoc, not checked): seizures in this monitoring-unit data come in clusters, so a refractory
    period after one detection suppresses the next seizure.
  - This needs a check: count seizures within 30 min of the previous one. If confirmed, report cluster-level
    sensitivity beside event-level.
- **False alarms cluster only mildly.** The median extremal index is 0.79, just under the 0.80 bar, so the GO
  condition G9 passes by a hair.
- Verdict: a clear, simple result, but a section of the Idea 1 paper, not a paper of its own.

### Idea 3: suitability from day 1 (rule: GO)

- **The numbers:** c-index 0.70 (95 % CI 0.57–0.82), permutation p = 0.002, 44 patients.
- **It rests on one predictor.** The candidate rate on day 1 alone gives c = 0.74, so the 5-predictor model adds
  nothing.
- **It may be partly mechanical.** The outcome is sensitivity under the EVT threshold, and that threshold is itself
  computed from the day-1 rate. Day-1 candidates also include that patient's seizures, which are unlabelled but
  counted. So "suitability" may partly mean "this patient's seizures were already visible on day 1".
- **A check is needed before claiming GO.** Repeat the analysis with sensitivity under B0 as the outcome, and report
  the direction of the effect.
- One single-predictor c-index is 0.09 (activity share): leave-one-out ridge on a pure-noise predictor can do that.
  It is not a finding.

### Idea 7: latency by modality (rule: GO; my reading: NO-GO as a contribution)

- **The rule passed on detection rate, not latency.** It accepted a difference of ≥ 0.05 in the share of seizures
  detected within 30 s. That share mixes detection rate and speed. `all` detects more seizures than `eeg` or `ecg`
  (0.46 vs 0.35 / 0.38 at 6 / 24 h), so the 30-s share passes for that reason.
- **The latencies themselves barely differ.** For seizures that both detectors catch, the paired median differences
  are 1–3 s, with intervals that include 0 or nearly do. Median latencies are 5–10 s for every detector.
- This was a flaw in my rule. Use it as a descriptive table in the Idea 1 paper.

### Idea 2: conclusion fragility (rule: GO)

- **The rule passed on a comparison with no real effect.** It passed through H1 (heart rate vs EEG at 6 / 24 h),
  whose effect on all 96 patients is +0.009. For any near-zero effect, a random 25-patient cohort flips the sign
  about half the time (0.58 here), so this shows nothing about fragility.
- **The real effects are robust.**
  - The multimodal gains (+0.13 at 24 / 24 h, +0.09 at 6 / 24 h) flip in only 3 % of random 25-patient cohorts and
    in none of the 48-patient cohorts.
  - The actual 25-patient pilot kept every sign.
- **What does hold, for all four comparisons:** with 25 patients, the spread between cohorts (SD 0.04–0.09) is 2–5×
  the spread between seeds or fold splits. Selecting by seizure density matters: the 25 lowest-density patients
  erase the +0.13 multimodal gain (0.00) and reverse H1 (−0.11).
- Verdict: a supporting paragraph or short note ("seed and split variance is small; patient sampling dominates"),
  not a paper. My rule should have excluded comparisons with near-zero effects.

## 4. Researcher 2

### Idea 5: modality dropout (rule: NO-GO)

- **The cost condition fails.** With nothing missing, the augmented detector loses 0.036 at 24 / 24 h (CI −0.095 to
  +0.009).
- **The gain against the unchanged detector is real** when motion or EEG channel 1 is missing: +0.13 and +0.11 at
  6 / 24 h.
- **Routing matches dropout in every scenario.** Routing means switching to a detector retrained on the remaining
  signals; the mean difference is +0.004.
- **Practical point for the paper:** the unchanged `all` detector degrades badly when a signal drops out (0.655 →
  0.49 without ECG). Any deployment should route to a detector trained on the signals actually present. That is
  engineering, not a contribution.

### Idea 6: top-push loss (rule: NO-GO)

- **At 24 / 24 h, no change.** Top-push minus BCE is −0.009 (CI −0.057 to +0.069).
- **The backbone is the limit.** The MLP stays 0.08 below LightGBM at 24 / 24 h, whatever the loss.
- **Post hoc: the effect appears where theory puts it, at the strict end.** At 6 / 24 h every λ gains +0.03 to
  +0.07. The variant with q = 0.002 gains +0.071 (CI +0.020 to +0.138) and reaches LightGBM's 0.45. Per-second AUROC
  falls (0.86 → 0.75) as the loss trades overall ranking for the top of the ranking.
  - The pre-registered primary level (24) was the wrong level for this hypothesis.
  - The q = 0.002 result was picked from four variants, so it is a lead to retest at 6 / 24 h, not a finding.
- Worth reviving only as a loss for a gradient-boosting objective (for example a custom LightGBM objective), since
  the MLP backbone costs more than the loss gains.

### Idea 4: SSL raw-signal encoder, fold-0 trial (rule: NO-GO)

| 24 / 24 h, 20 held-out patients | Sensitivity | Per-second AUROC |
| --- | --- | --- |
| A scratch | 0.423 | 0.734 |
| B SSL + linear probe | 0.505 | 0.877 |
| C SSL + fine-tune | 0.577 | 0.844 |
| LightGBM eeg | 0.598 | 0.871 |
| LightGBM all | 0.763 | 0.933 |

- **SSL clearly helps a raw-signal network.** C − A is +0.155 at 24 / 24 h (CI −0.008 to +0.280), and the per-second
  AUROC rises from 0.73 to 0.84–0.88. The interval misses the bar only just, with 20 patients.
- **It does not come close to the feature detector:** C is 0.19 below LightGBM-all, and level with LightGBM-eeg
  (−0.02).
- **The trial was small.**
  - The InfoNCE loss was still falling when pretraining stopped (2 min of GPU time, 3,000 steps).
  - Supervised training took about 2 min per variant.
  - The network sees EEG and ECG only; LightGBM-all also has EMG and motion. A fairer reference would be LightGBM on
    EEG + heart rate, which was not run.
- Verdict: NO-GO as the main direction. If it is ever revisited:
  - pretrain about 10× longer;
  - add the motion channels;
  - run all 5 folds;
  - compare with LightGBM on the same signals.

## 5. What this means for the direction

1. **Idea 1 stays the main line.** The core claim ("a label-free per-patient threshold keeps most patients within
   budget where a pooled cutoff leaves a third over") holds at k ≤ 6 on real data. Three issues must be fixed before
   a confirmatory stage:
   - the tail-shape boundary;
   - the drift after day 1;
   - the sensitivity cost against B0.
2. Idea 9 (matched-budget comparison, the refractory cost) and Idea 3 (after the B0-outcome check) become sections
   of the same paper. Idea 7 and Idea 2 give a descriptive table and a paragraph.
3. Ideas 4, 5, 6 and 8 are parked.
4. Nothing here touched the locked split. A future confirmatory run there needs its own pre-registered spec, written
   before any further tuning on the 96.
