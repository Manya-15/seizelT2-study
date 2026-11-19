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

1. **P5 full run (needs Manya's go for the download).** Before downloading, freeze a short stage-3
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
