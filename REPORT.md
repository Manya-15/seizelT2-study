# SeizeIT2 pilot: what happened (18-19 Nov 2026)

## In one line

A two-day pilot on 25 patients tested the P1 and P2 proposals against thresholds fixed beforehand.
Neither cleared its kill test. This is evidence against building them as written, not proof.

## What was done, in order

1. **Read the proposal** (17 Nov version: P1 lifecycle detector, P2 decomposed hazard, P3 stretch, P4/P5
   evaluation papers) and listed four design faults to check.
2. **Listed the whole dataset** on OpenNeuro (ds005873): 24,877 files, 125.9 GB.
3. **Downloaded the annotation files** for all 125 patients and ran the proposal's day-1 checks on them.
4. **Wrote the protocol** ([PILOT_SPEC.md](PILOT_SPEC.md)) with pass/fail thresholds before running any model.
5. **Downloaded signals for 25 training-split patients**: 608 EDF files, 11.3 GB, 1,117 hours, 380 seizures.
   They were picked for seizures per GB.
6. **Built feature tables**: one row per second (for P1) and one row per minute (for P2), all filters causal.
7. **Ran P2 on annotations only**, on all 96 training patients (702 seizures, 8,715 hours).
8. **Ran P2 with physiology** on the 25 patients.
9. **Ran the P1 kill test** on the 25 patients.
10. **Pushed code, protocol and results** to the GitHub repository.

## Day-1 checks

| Check | Answer | Consequence |
| --- | --- | --- |
| Does `channels` say which electrodes saw the seizure? | `n/a` for every seizure, as is `confidence` | P1's EEG-silent state has no labels |
| Do EDF headers carry run start times? | No, all read `2000-01-01 00:00:00` | Gaps between runs are unknown |
| 883 or 886 seizures? | 883 | Report 883 |
| Sampling rate | 256 Hz (motion 25 Hz) | Not 250 Hz |

Seizures are very concentrated: 9 patients hold about half of them and the median patient has 3.

## Results against the pre-fixed bars

| Question | Bar | Result | Verdict |
| --- | --- | --- | --- |
| P1: do postictal windows separate true seizures from false alarms? | AUROC >= 0.70 | 0.52 (0.55 within patient) | Fail |
| P1: does postictal evidence cut false alarms at matched sensitivity? | >= 30% fewer | -9% to +5%, intervals span zero | Fail |
| P2: do drift and clustering add skill over a patient rate? | gain > 0 | drift -0.17 bits; kernel as specified -0.37 bits | Fail as specified |
| P2: does physiology add skill over patient rate + recent seizures? | gain > 0, survives controls | -0.31 / -0.11 bits; same when time-shifted | Fail |

## What held up

- **A running patient rate is a very strong baseline.** It gains 1.20 bits per seizure over a constant rate,
  and its riskiest 10% of minutes hold 55% of seizures. That is knowing who the patient is, not when they
  will seize.
- **Seizures cluster briefly.** The rate is 3.6 times expected in the 10 minutes after a seizure and back to
  baseline within about 2 hours. A bounded kernel is worth about 0.2 bits, found after the fact and only if
  runs are assumed back to back.
- **A postictal footprint exists but is weak.** More movement, more delta power and a slightly higher heart
  rate after real seizures (single-feature AUROC 0.59-0.62). It is clearer for focal impaired awareness
  seizures (0.66) and absent for focal aware seizures (0.48), the largest group.

## What it means for the plan

- **P1:** the footprint is too weak to filter alarms, and the EEG-silent state cannot be labelled.
- **P2:** physiology lined up with the seizures does no better than the same physiology shifted in time.
  The proposal's kernel is also unstable: additive it can go negative, inside the exponent it runs away
  in a cluster.
- **P3:** the gates table says to skip it when P2's physiology test fails.
- **P4 and P5:** strengthened. The patient-rate baseline and the physiology null are what the falsification
  benchmark is built to state.

## What went wrong along the way

- The first annotation download failed silently because Windows limits paths to 260 characters. File names
  were shortened and the downloader now reports failures.
- The multi-agent build and review was stopped part-way. The feature code got two independent reviews.
  The P1 and P2-physiology scripts were smoke-tested but not independently reviewed.
- In P1, pooling scores across folds read AUROC about 0.07 too low (shuffled labels gave 0.41, not 0.50).
  The calculation was changed after the first run. The first run's numbers lead to the same verdict.

## Limits

- The 25 patients seize about four times as often as the cohort, and 5 of them hold 69% of the subset's seizures.
- Models were hand-made features with gradient boosting, not the per-signal networks or the semi-Markov
  decoder in the proposal.
- The candidate detector reaches only 49% of seizures at 50 false candidates per 24 hours.
- Test split (sub-097 to 125): its annotation files were downloaded and counted in the day-1 totals only.
  No signals were downloaded and no model was fit or scored on it.

## Open decision

Confirm the P2 physiology null on all 96 training patients. It needs about 85 GB more download and roughly
5 hours. Not started.

## Where everything is

Repository: https://github.com/Manya-15/seizelT2-study (branch `main`). Full tables are in
[README.md](README.md); the drift and clustering detail is in [results/p2ev.md](results/p2ev.md).
Raw signals and feature tables are not in the repository; the scripts recreate them.
