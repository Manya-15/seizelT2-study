# Stage 2 decisions: which proposals get a full 96-patient run

20 Nov 2026 (tests run on the night of 19 Nov). Each decision applies the rule fixed in [STAGE2_SPEC.md](STAGE2_SPEC.md) before any test ran.
Every number is in [results/s2_summary.md](results/s2_summary.md). The rebuild reproduced the pilot exactly
(R0, [results/s2_r0.md](results/s2_r0.md)), so stage-2 numbers sit on the same data as the pilot.

| Proposal | Full run | Reason | Cost of the full run |
| --- | --- | --- | --- |
| P1 seizure-lifecycle detector | **no-go: shelve** | Clean baselines did not rescue the postictal test: T1 0.58 against a 0.70 bar; the focal-impaired-awareness subset reached 0.75, but its lower bound was 0.54; T2 −53% (more false alarms, not fewer); T3 lower bound 0.55. | Not spent |
| P2 decomposed seizure hazard | **no-go: close as a modelling paper** | Neither new physiology set beats its own time-shifted copies (T4); the events-only findings (patient rate +1.20 bits, short-term clustering) move into P5. | Not spent |
| P3 (stretch) | **no-go** | Its premise holds (shortcut-only model 0.93, patient identity 0.995 from 19 features), but the rule also needs P2's full run, which is not triggered. The shortcut evidence goes into P5. | Not spent |
| P4 CHB-MIT / Siena audit | **go** | T7: a random second-level split inflates detection AUROC on wearable data too (0.95 vs 0.76 by patient). | No SeizeIT2 download. Needs the local CHB-MIT and Siena data; T8 runs first. |
| P5 falsification benchmark | **go** | All three parts of the premise hold. The standard protocol scores 0.96 with a random split and 0.42 by patient. Label-shifted windows score 0.97 and fake seizures 0.93, so the protocol "predicts" things that are not pre-ictal. | 82.7 GB more download (EDF + events for the 71 remaining training patients): about 15-23 h at the 1.0-1.6 MB/s measured on this machine, about 3 GB of features, under an hour of compute. 136 GB free on F:. |

## What to do next

1. **P5 full run (needs Manya's go for the download).** Before downloading, freeze a short P5
   protocol that names the reported numbers:
   - the T6 battery unchanged on all 96 training patients (250 lead seizures, 215 with 35 minutes in the same run);
   - the alarm view against chance per patient;
   - the patient-rate and clustering baselines carried over from P2.

   Then run `scripts/download.py` for the 71 remaining training patients, `scripts/build_feats.py --all --jobs 3`
   and `scripts/s2_shortcuts.py`. The test split stays locked until the final, pre-registered evaluation.
2. **P4 (needs Manya's paths).** Send the locations of the CHB-MIT and Siena folders, the `final/` notebooks
   and `CHB-MIT DB timestamp.csv`. Then run T8 (recount 198 seizures → 67 lead → 50 / 33 / 14 usable at
   SOP 10 / 30 / 60 min; pass if each count is within 2), and after it the Abdelhameed & Bayoumi
   reproduction.
3. **P1, P2, P3.** No further runs. Their nulls are results in their own right and belong in the P5 write-up:
   - the postictal footprint is real but weak (single features 0.64-0.70);
   - wearable physiology carries no timing information beyond its time-shifted copies;
   - a running patient rate beats every physiology model tested.

   One caveat for anyone reopening P1: T2's pre-registered combined model is built on a logistic
   reference that loses to the raw detector score (0.54 vs 0.66). So T2 understates what postictal
   features could add to a stronger detector. T1's failure decides P1 regardless.

# Stage 3 decisions: three new-model ideas (26 Nov 2026)

Pre-registered in [STAGE3_SPEC.md](STAGE3_SPEC.md); every number is in
[results/s3_summary.md](results/s3_summary.md). Each idea had one offline test on the 25 pilot patients.
None passed, so none goes to a GPU stage as written.

| Idea | Decision | Reason |
| --- | --- | --- |
| 1. Multimodal detector for the blind spot of behind-the-ear EEG | **drop** | Fusion gains +0.10 overall (bar +0.10, lower bound -0.004) and +0.09 on frontal seizures (bar +0.15). The gain is larger on temporal seizures than frontal ones, the opposite of the blind-spot claim. Overall fusion is already published. |
| 2. Seizure-type diary | **drop** | Awareness cannot be separated from patient identity: 12 vs 12 patients, 5 with both types, and only 9 such patients in the whole training split. Motor and sleep tagging need one obvious signal each (motion, pre-ictal heart rate), not a new model. |
| 3. Label-free cross-modal detection | **drop** | The cross-modal score reaches 0.749 per-second AUROC (bar 0.75) and is *worse* than the same model without motion (0.770). |

## What the failures point to (post hoc, needs new patients)

Two observations came out of the analysis after the tests. Neither was a pre-registered test, and both
were seen on the same 25 patients. They are hypotheses, not results:

- **H1, heart rate leads at low false-alarm rates.** At 6 false alarms per 24 h, a heart-rate-only
  detector reaches 18% of seizures against 5% for EEG only (+0.13, interval 0.003 to 0.20). The gain
  holds whichever single patient is left out. Early fusion loses this advantage (14%).
- **H2, label-free change detection complements supervised detection.** A detector with no seizure
  labels (each signal against its own recent baseline) matches the supervised all-signal detector
  overall (36% vs 36% at 24 per 24 h). It covers frontal, hyperkinetic and sleep seizures better,
  and temporal ones worse.

Together they suggest one new model: a heart-rate-led, label-efficient hybrid detector. It would
combine a supervised detector, a label-free change score and a heart-rate pathway kept separate so
fusion does not wash out its low-false-alarm advantage.

**Next step.** Confirm H1 and H2 on patients these 25 never touched: the 71 other training patients.
1. Pre-register H1 and H2 with fixed bars first.
2. Run the data download, feature build and tests on Kaggle or Colab, which read the OpenNeuro
   bucket directly (the 82.7 GB would take 15-23 h on the local connection).
3. Only if H1 or H2 holds there does a raw-signal GPU model get built.

The test split (sub-097..125) stays locked throughout.

# Stage 4: confirmation on unseen patients (pre-registered 4 Dec 2026)

H1 and H2 from stage 3, and Ideas A (seizure-history prior) and B (patient-adaptive detector) from 20 Nov, are
pre-registered in [STAGE4_SPEC.md](STAGE4_SPEC.md). They will be tested on the 71 training patients that no earlier
stage touched. The runs use two notebooks in `kaggle/`, which read the data directly from OpenNeuro. Each test needs
+0.05 event sensitivity with a patient-bootstrap lower bound above 0.

A test that passes becomes a component of a raw-signal GPU model, which gets its own protocol first. A test that
fails is dropped.

## Notebook 1 result (run on Kaggle 4 Dec 2026): H1 and H2 both dropped

Every number is in [results/s4_summary.md](results/s4_summary.md).

| Hypothesis | Decision | Result |
| --- | --- | --- |
| H1 heart rate leads at low false-alarm rates | **drop** | Reversed: `ecg` - `eeg` = -0.081 at 6 / 24 h (interval -0.230 to 0.040). It is negative whichever patient is left out. |
| H2 label-free change score adds to supervised detection | **drop** | `hybrid2` - `all` = +0.025 at 24 / 24 h (interval -0.025 to 0.058), half the bar. It is +0.007 without one patient, and negative at 6 / 24 h. |

Post hoc: the 25 pilot patients were picked for seizures per GB. Their seizures are short (median 14 s vs 72 s) and
dense (8.2 vs 1.0 per day), so leads seen there did not carry over. The heart-rate-led hybrid model is not built.

## Notebook 2 result (run on Kaggle 4 Dec 2026): Ideas A and B both dropped

| Idea | Decision | Result |
| --- | --- | --- |
| A seizure-history prior | **drop** | `rerank_hist` - `rerank_base` = +0.016 at 24 / 24 h (interval -0.007 to 0.041). True seizure history (`rerank_diary`) adds +0.040 over the raw score, still below the bar. |
| B patient-adaptive detector | **drop** | `adapt` - `all` = +0.009 at 24 / 24 h (interval -0.041 to 0.050). |

**Status:** stage 4 is closed: none of H1, H2, A and B passes. By the rule in STAGE4_SPEC.md, P4 and P5 are the
remaining work. Personalising the detector, with history or with per-patient normalisation, moved event sensitivity
by 1 to 4 points on unseen patients.

# Stage 5: the gated expert network, Idea C (pre-registered 4 Dec 2026)

The user's idea: separate expert models merged by a learned network that routes each input to the experts that suit
it. It is pre-registered in [STAGE5_SPEC.md](STAGE5_SPEC.md); Amendment 1 was written before any stage-5 code ran on
data. Two tests run on the 96 training patients, by held-out patient:
- **C1:** similar patients transfer better than random ones;
- **C2:** the gated expert network beats the pooled detector `all`.

The bars are +0.05 at 24 / 24 h with lower bound > 0, as in stage 4.

| C1 | C2 | Next |
| --- | --- | --- |
| any | pass | Stage 6: freeze the network and test it once on the 29 locked test patients, under its own spec |
| pass | fail | Write up; a few-shot variant would need a new spec |
| fail | fail | Idea C dropped; P4 and P5 remain |

**Status:** notebook `kaggle/s5_patient_experts.ipynb` built and checked locally (4 Dec). Not yet run on Kaggle.

**Expectation, written before the run (5 Dec, after stage 4 closed).** Stage 4's changes to the pooled detector moved
sensitivity at 24 / 24 h by +0.01 to +0.04 on 71 of these 96 patients. So a C2 pass is unlikely, and C1 is the part
most likely to teach something new. Tests and bars are unchanged: changing them now would mean choosing them after
seeing results on most of the same patients. Between Kaggle sessions the same detector varies by about 0.01. C2
compares scores from one run, so this does not affect it.

## Result (run on Kaggle 4-5 Dec 2026): C1 and C2 both fail; Idea C dropped

Every number is in [results/s5_summary.md](results/s5_summary.md).

| Test | Decision | Result |
| --- | --- | --- |
| C1 similar patients transfer better | **fail** | nearest - random = +0.010 at 24 / 24 h (interval -0.060 to 0.078). At 6 / 24 h it is +0.084 (0.006 to 0.167), reported, not decisive. |
| C2 gated expert network beats `all` | **fail** | `G_full` - `all` = -0.001 at 24 / 24 h (interval -0.060 to 0.058). The gate stays close to an average; every variant is within ±0.03. |

**Decision (spec table, fail / fail):** Idea C is dropped. The remaining work is P4 and P5. The `push` variant's fit
diverged, so its row is invalid; it was reported only.

Across stages 4 and 5, five pre-registered changes to the pooled feature-level detector were tested on patients they
were not designed on. At 24 / 24 h none moved event sensitivity by more than about +0.04:
- H2, a label-free change score: +0.025;
- A, seizure history: +0.016 over `rerank_base`, +0.037 over the raw score;
- B, per-patient normalisation: +0.009;
- C1, similar-patient training: +0.010;
- C2, the gated expert network: -0.001.

# Stage 5, Ideas D and E (frozen 5 Dec 2026)

Ideas D (category feature sets that transfer blindly) and E (one-shot personal template) were pre-registered with the
co-author in [STAGE5DE_SPEC.md](STAGE5DE_SPEC.md), on the 96 training patients under fixed bars. Every number is in
[results/s5DE_summary.md](results/s5DE_summary.md).

## Idea E result (run on Kaggle 5 Dec 2026): dropped

| Test | Decision | Result |
| --- | --- | --- |
| E1 template adds to the shared detector | **fail** | `S_hybrid` - `S_shared` = -0.016 at 24 / 24 h, patient-weighted (interval -0.057 to 0.033); `S_hybrid` - `all106` = -0.079 |
| E2 own template beats another patient's | **fail** | +0.017 (interval -0.010 to 0.045) |

**Decision (spec rule):** Idea E is dropped and its null reported; no confirmation run.

**Caveat reported with the null.** The pre-handover planted test 2 failed. The frozen formula
`z(S_shared) + 0.5 z(P)` caps the template's contribution at about +1.1 to +1.3 on the real data, while a
shared-detector probability of 0.5 already scores +7.4 to +12.0. So the test could hardly show a gain. The null
rules out this combination, not the value of a patient's first seizure. Post hoc, the template alone does better for
patients with a single seizure type (0.540 vs 0.138). Any repaired version tested on these 96 patients would be
exploratory.

With E, six pre-registered changes to the pooled feature-level detector have now been tested on patients they were
not designed on; E's -0.016 at 24 / 24 h fits the stage-4 and Idea C pattern above (none above about +0.04).

## Stage 7 result (run on Kaggle 6 Dec 2026): no component retained; Idea 1 fails at a matched alarm rate

Full report: [STAGE7_REPORT.md](STAGE7_REPORT.md). Every decision was mapped from `RULES7` / `RULES7S`, which were fixed
before the runs.

| Item | Decision |
| --- | --- |
| Time-to-alarm (Idea 7) | descriptive co-endpoint only (T1, T3 fail: modality and post-processor differences ≤ 4 s) |
| Onset weighting | not retained (median change 0 s; Se_pooled −0.046 at B0 k = 24) |
| Top-push as hard negatives (hn1, hn3) | discarded (Se −0.04 to −0.10, alarms later in 71–84 % of seizures for hn3) |
| Idea 1 v2 vs pooled cutoff at a matched rate (M) | **fail**: compliance −0.03 to +0.09, all intervals include 0 |
| Idea 1 vs empirical day-1 quantile (M-B2) | **fail**: B2 does as well where it can be matched |

Two post-hoc findings come out of the review:
- **Corrected latency.** Stage 6's latency was measured at the base level. At the applied cutoff it is about 8 to 16 s
  longer (median 18 s at k = 6, 11 s at k = 24).
- **Idea 1 misses its coverage target.** It does not reach 1 − δ = 0.90 at low budgets (v2: 0.59 at k = 0.29).

**Open decision:** how the research direction proceeds now that the per-patient alarm-budget method has no measured
advantage over a pooled cutoff at the same alarm rate.

**Next step chosen (6 Dec 2026):** a paper built on a one-time evaluation of the frozen detector on the locked patients.
- Protocol: [STAGE8_SPEC.md](STAGE8_SPEC.md), draft.
- Notebook: `kaggle/s8_heldout.ipynb`, built and checked on synthetic data only, not run.
- The spec must be pushed before the locked run.

## Idea D: pending

Four Kaggle notebooks (`kaggle/s5_D1_motor.ipynb` .. `s5_D4_lobe.ipynb`, one per category pair) are built and checked;
their parts are joined locally with `combine_d()` before D1 and D2 are judged.
