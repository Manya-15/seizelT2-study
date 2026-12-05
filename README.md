# SeizeIT2 study: pilot

A small, cheap test of the two model proposals (P1 seizure-lifecycle detector, P2 decomposed seizure
hazard) on a subset of SeizeIT2 (OpenNeuro ds005873), run 18-19 Nov 2026 to decide whether they are
worth building. Pass/fail thresholds were written down in [PILOT_SPEC.md](PILOT_SPEC.md) before any
model was run.

## Stage 2 (19-20 Nov 2026, done except T8)

One cheap test per open question, on the same 25 patients, to decide proposal by proposal whether a
full-dataset run is worth it. Protocol and pass bars, fixed before running: [STAGE2_SPEC.md](STAGE2_SPEC.md).
Literature points behind each test: [LITERATURE_NOTES.md](LITERATURE_NOTES.md).

| Step | Status |
| --- | --- |
| Protocol pre-registered | done |
| Annotation-only checks (event budget, power of a full run): [results/s2_annot.md](results/s2_annot.md) | done |
| Test code (`scripts/s2_p1.py`, `s2_p2.py`, `s2_shortcuts.py`), smoke-tested on synthetic tables, then on 3 real patients | done |
| Re-download and rebuild the 25-patient features (608 EDF + 163 events files, 1,117 h, no build errors) | done locally, 19 Nov |
| R0 reproduction: [results/s2_r0.md](results/s2_r0.md) | done: reproduced exactly (8 of 8 checks; candidate file byte-identical) |
| T1-T4, T6, T7: [results/s2_summary.md](results/s2_summary.md) | done |
| Go / no-go per proposal: [DECISIONS.md](DECISIONS.md) | done |
| T8 (CHB-MIT event budget) | waiting for the local CHB-MIT paths |

| Proposal | Deciding test(s) | Result | Full 96-patient run |
| --- | --- | --- | --- |
| P1 lifecycle detector | T1 clean-baseline postictal test (bar 0.70) | 0.58 (0.47-0.73); FIAS-only 0.75 (0.54-0.88); T2 and T3 fail | no-go: shelve |
| P2 decomposed hazard | T4 new physiology sets vs their time-shifted copies | no timing gain beyond the shift null, either set | no-go: close; events-only findings move to P5 |
| P3 stretch | T6 shortcut and identity probes, plus P2 trigger | premise holds (0.93, 0.995), P2 not triggered | no-go |
| P4 CHB-MIT / Siena audit | T7 detection leakage (gap >= 0.10) | random split 0.95 vs patient 0.76 | go |
| P5 falsification benchmark | T6 standard protocol and controls | random 0.96, patient 0.42, label-shifted 0.97, fake seizures 0.93 | go (82.7 GB more download) |

## Stage 3 (26 Nov 2026): three new-model ideas, offline tests

Three ideas built on what SeizeIT2 has beyond EEG were each tested once on the 25 pilot patients
(CPU only). The non-EEG signals are ECG, EMG and two motion sensors; the labels include seizure type,
lobe and sleep/wake. Bars were fixed before running in [STAGE3_SPEC.md](STAGE3_SPEC.md); results are in
[results/s3_summary.md](results/s3_summary.md), decisions in [DECISIONS.md](DECISIONS.md).

| Idea | Deciding test | Result | Decision |
| --- | --- | --- | --- |
| 1. Multimodal detector for the blind spot of behind-the-ear EEG | fusion gain at 24 false alarms / 24 h, overall (bar +0.10) and frontal (bar +0.15) | +0.097 (-0.004 to 0.19); frontal +0.088 | drop |
| 2. Seizure-type diary (impaired awareness, motor, sleep) | impaired vs aware, leave-one-patient-out (bar 0.75) | 0.16: awareness is confounded with patient identity | drop |
| 3. Label-free detection from cross-modal consistency | per-second AUROC (bar 0.75) and gain over an own-history control (bar +0.05) | 0.749; -0.022 | drop |

Two post-hoc observations are carried forward as hypotheses for new patients:
- **Heart rate leads at low false-alarm rates.** At 6 false alarms per 24 h, heart rate alone reaches
  18% of seizures against 5% for EEG.
- **Label-free change detection complements supervised detection.** It matches the supervised
  detector overall and covers frontal, hyperkinetic and sleep seizures better.

Both are to be confirmed on the 71 other training patients, on Kaggle or Colab, before any GPU model is built.

## Stage 4 (pre-registered 4 Dec 2026): confirmation on 71 unseen patients

Bars are in [STAGE4_SPEC.md](STAGE4_SPEC.md). Two Kaggle notebooks (they also run on Colab) download SeizeIT2
straight from the OpenNeuro bucket, build the features with the unchanged pipeline and run the tests. They use the
71 training patients that no earlier stage touched (322 seizures, 7,598 h); the test split stays locked.

| Notebook | Tests | Bar (each) |
| --- | --- | --- |
| [kaggle/s4_nb1_hybrid.ipynb](kaggle/s4_nb1_hybrid.ipynb) | H1 heart rate vs EEG at 6 false alarms / 24 h; H2 supervised + label-free change score vs supervised at 24 / 24 h | >= +0.05, lower bound > 0 |
| [kaggle/s4_nb2_history_adapt.ipynb](kaggle/s4_nb2_history_adapt.ipynb) | A candidates re-ranked with a seizure-history prior; B detector with per-patient label-free normalisation, both at 24 / 24 h | >= +0.05, lower bound > 0 |

The notebooks are self-contained:
- **No repository or git at run time.** `kaggle/build_notebooks.py` embeds `src/folds.py`, `src/feats.py` and
  `kaggle/stage4_engine.py` as `%%writefile` cells.
- **Everything else comes from OpenNeuro.** That includes the file list and the seizure index.
- **Verified locally:**
  - the engine reproduces `scripts/s4_*.py` exactly on 6 pilot patients;
  - the index built from OpenNeuro equals `data/index`;
  - both notebooks run end to end with no repository on the path.

**Notebook 1 result (4 Dec): H1 and H2 both fail** ([results/s4_summary.md](results/s4_summary.md)).
- Heart rate does *worse* than EEG at 6 false alarms / 24 h: 0.466 vs 0.547.
- The hybrid adds +0.025 at 24 / 24 h, against a bar of +0.05; most of that comes from one patient.
- The pilot leads came from its unusual patients, with short and dense seizures.

**Notebook 2 result (4 Dec): Ideas A and B both fail** ([results/s4_summary.md](results/s4_summary.md)).
- A seizure-history prior adds +0.016 at 24 / 24 h over the plain reranker (interval -0.007 to 0.041); even true
  seizure history (`rerank_diary`) adds only about 4 points over the raw score.
- Per-patient label-free normalisation adds +0.009 (interval -0.041 to 0.050).
- Nothing in stage 4 passes, so stage 4 ends with P4 and P5 as the remaining work.

## Stage 5 (pre-registered 4 Dec 2026): the gated expert network (Idea C)

The protocol is in [STAGE5_SPEC.md](STAGE5_SPEC.md), including Amendment 1. The idea is in
[IDEA_PATIENT_EXPERTS.md](IDEA_PATIENT_EXPERTS.md).

The model is a seizure **detector**, not a forecaster: every second it gives the probability that a seizure is
happening now.
- **Experts.** Five detectors: `eeg`, `hr`, `mov` and `all`, plus `clu`, a mix of detectors trained on clusters of
  similar patients.
- **Gate.** Routes each second to the experts that suit the patient's current state (rest or movement, signal
  quality, heart-rate and EEG deviation).
- **Merge.** A learned generalised mean.
- **Offset.** A per-patient correction taken from the patient's first day.

It runs on all 96 training patients, by held-out patient. The test split stays locked.

| Test | Question | Bar |
| --- | --- | --- |
| C1 | Does a detector trained on the 10 most similar patients beat one trained on 10 random patients? | nearest - random >= +0.05 at 24 / 24 h, lower bound > 0, and nearest > farthest |
| C2 | Does the gated expert network beat the pooled detector `all`? | `G_full` - `all` >= +0.05 at 24 / 24 h, lower bound > 0, and not worse at 6 / 24 h |

If C2 passes, the network is frozen and tested once on the 29 locked test patients (stage 6).

| Notebook | Checked locally |
| --- | --- |
| [kaggle/s5_patient_experts.ipynb](kaggle/s5_patient_experts.ipynb) | `scripts/s5_checks.py`: the experts reproduce the stage-3 pilot sensitivities exactly; gate, merge and leakage unit tests pass; the notebook runs end to end with no repository |

**Result (Kaggle, 4-5 Dec 2026): C1 and C2 both fail; Idea C dropped** ([results/s5_summary.md](results/s5_summary.md)).
- **C1.** Detectors trained on the 10 most similar patients beat those trained on 10 random patients by only +0.010 at
  24 / 24 h (interval -0.060 to 0.078). The ordering nearest > random > farthest does show at 6 and 12 false alarms
  / 24 h (+0.084 at 6, reported, not decisive). Similarity is a small signal; data volume matters far more.
- **C2.** The gated expert network scores 0.654 against 0.655 for the pooled detector `all` (-0.001, interval -0.060
  to 0.058). Its gate stays close to an average, and every variant is within ±0.03 of `all`.
- **Defect.** The `push` variant's fit diverged and its row is invalid. It was reported only, so the verdicts are
  unaffected.

## Stage 5, Ideas D and E (frozen 5 Dec 2026, written with the co-author)

Bars are in [STAGE5DE_SPEC.md](STAGE5DE_SPEC.md); every number is in [results/s5DE_summary.md](results/s5DE_summary.md).

| Idea | Notebooks | Tests | Result |
| --- | --- | --- | --- |
| D: per-category feature sets found inside each patient, used blindly on new patients | `kaggle/s5_D1_motor.ipynb`, `s5_D2_vigilance.ipynb`, `s5_D3_awareness.ipynb`, `s5_D4_lobe.ipynb` | D1 direction kept >= 0.70; D2 beats random same-size sets by >= +0.05 | pending |
| E: shared detector plus a template from each patient's first seizure | `kaggle/s5_E_oneshot.ipynb` | E1 gain >= +0.05 over the shared detector; E2 own template beats another patient's | **both fail** (5 Dec) |

**Idea E result (5 Dec): E1 and E2 both fail.**
- Adding the first-seizure template gives -0.016 at 24 / 24 h (interval -0.057 to 0.033); the full detector `all106`
  stays best.
- The own template beats another patient's by +0.017 (interval -0.010 to 0.045).
- A pre-run planted test had shown that the frozen formula caps the template's effect, so this null rules out the
  combination rather than personalisation as such.

## Pilot verdict

On this pilot, neither proposal clears its own kill test.

| Question | Pre-fixed bar | Result | Verdict |
| --- | --- | --- | --- |
| P1: do postictal windows separate true seizures from false alarms? | AUROC >= 0.70 | 0.52 (0.55 within patient) | Fail |
| P1: does postictal evidence cut false alarms at matched sensitivity? | >= 30% fewer | -9% to +5%, intervals span zero | Fail |
| P2: do drift and clustering add forecast skill over a patient rate? | gain > 0 | drift -0.17 bits; kernel as specified -0.37 bits | Fail as specified |
| P2: does physiology add skill over patient rate + recent seizures? | gain > 0, survives controls | -0.31 / -0.11 bits; identical when physiology is time-shifted | Fail |

What did hold up:

- **A running patient rate is a very strong baseline**: +1.20 bits per seizure over a constant rate; the
  10% of minutes it rates riskiest hold 55% of seizures. Any SeizeIT2 "prediction" result that does not
  beat it is measuring who the patient is.
- **Seizures cluster in the short term**: 3.6 times the expected rate in the 10 minutes after a seizure,
  back to baseline within about 2 hours. A bounded kernel is worth about +0.2 bits (post-hoc, and only if
  runs are assumed back to back).
- **A postictal footprint exists but is weak**: more movement, more delta power and a slightly higher heart
  rate after real seizures (single-feature AUROC 0.59-0.62). It is clearer for focal impaired awareness
  (0.66) and focal-to-bilateral tonic-clonic seizures (0.71, 5 events) and absent for focal aware seizures (0.48).

This is a 25-patient pilot with simple models, so it is evidence against the proposals, not proof. See
"Limits" below.

## Day-1 data checks (all 125 patients, annotations only)

| Check from the proposal | Answer | Consequence |
| --- | --- | --- |
| Does `channels` name wearable or scalp electrodes? | `n/a` for every seizure, as is `confidence` | P1's EEG-silent state has no labels |
| Do EDF headers carry run start times? | No, all are `2000-01-01 00:00:00` | Gaps between runs are unknown |
| 883 or 886 seizures? | 883 | Report 883 |
| Sampling rate | 256 Hz (motion 25 Hz, 12 channels) | Not 250 Hz |

Also: 9 patients hold about half of the 883 seizures and the median patient has 3. Half of all runs are
65 minutes or shorter.

## P2, annotations only (96 training patients, 702 seizures, 8,715 h)

Held-out log-likelihood gain in bits per seizure, 95% patient-bootstrap interval. Full report:
[results/p2ev.md](results/p2ev.md).

| Model | Gain | Interval |
| --- | --- | --- |
| Patient rate vs constant rate | +1.20 | +0.71 to +1.57 |
| + drift | -0.17 | -0.41 to -0.02 |
| + clustering kernel as specified, history restarts each run | -0.38 | -1.00 to +0.10 |
| + clustering kernel as specified, runs back to back | -0.37 | -0.89 to +0.11 |
| Post-hoc bounded kernel (last seizure only), runs back to back | +0.23 | +0.05 to +0.39 |
| Post-hoc bounded kernel, history restarts each run | +0.12 | -0.14 to +0.32 |

Two design faults surfaced. The proposal's additive kernel can make the intensity negative when it dips.
Moving it inside the exponent fixes that but makes the hazard ratios of recent seizures multiply, which
runs away inside a cluster.

## P2, physiology (25 patients, 1,114 h, 379 seizure minutes)

M2 = patient rate + bounded kernel + recorded hours. M3 = M2 + trailing 5/30/120-minute medians of 19
minute-level EEG, heart, EMG and motion features. Numbers: [results/p2phys.json](results/p2phys.json).

| Test | Logistic | Gradient boosting |
| --- | --- | --- |
| M3 vs M2 | -0.31 (-0.71 to -0.02) | -0.11 (-0.44 to +0.31) |
| Same, physiology circularly shifted within each run (mean of 20) | -0.31 | -0.11 |
| Timing-specific gain (real minus shifted) | -0.001 | -0.002 |
| M3 vs M2, only seizures with none in the previous 4 h (77) | -0.30 (-0.65 to -0.05) | -0.13 (-0.27 to -0.01) |
| M3 vs M2 with a 5-minute gap | -0.29 | -0.19 |
| Physiology alone vs patient rate | -0.90 | -0.64 |

Physiology aligned to the seizures does no better than the same physiology misaligned, so these features
carry no detectable pre-seizure timing information here.

## P1 (25 patients, 1,117 h, 380 seizures)

A simple detector (per-second AUROC 0.82) produced 2,518 candidates at 50 false candidates per 24 h:
193 true, 2,325 false, reaching 49% of seizures. A second classifier then tried to tell true from false
using only the change in each signal after the candidate. Numbers: [results/p1.json](results/p1.json).

| Window after the candidate | AUROC within fold | Within patient | Top-5 patients removed |
| --- | --- | --- | --- |
| First 5 min (the proposal's wording; contains the seizure) | 0.63 | 0.63 | 0.64 |
| 30 s to 5.5 min after it ends, seizure seconds removed (pre-fixed primary) | 0.52 | 0.55 | 0.61 |
| 2 to 7 min after it ends, seizure seconds removed | 0.55 | 0.58 | 0.62 |
| Shuffled labels (10 runs) | 0.41 to 0.59 | | |

Adding the postictal score to the detector's own evidence changed false alarms per 24 h by +5%, -9% and
-2% at 20%, 30% and 40% sensitivity (positive = fewer); every interval spans zero.

## Limits

- **Subset bias.** The 25 patients were picked for seizures per GB. Their seizure rate is about four times
  the cohort's, and 5 of them hold 69% of the subset's seizures. False-alarm rates are not representative.
- **Simple models.** Hand-made features with gradient boosting, not the per-signal networks or the
  semi-Markov decoder the proposal describes. A learned encoder could find more.
- **Weak detector.** The candidate detector misses half the seizures; a stronger one yields different false alarms.
- **Review status.** The feature code was checked by two independent reviewers (no blockers; open notes in
  `src/feats.py`'s docstring). The annotation-only P2 analysis was only spot-checked: the patient-rate result
  was re-derived independently and matched (1.20 vs 1.197). `scripts/run_p1.py` and `scripts/run_p2phys.py`
  were smoke-tested but not independently reviewed.
- **One analysis change after seeing results (P1).** Pooling held-out scores across folds biased AUROC
  low (shuffled labels gave 0.41). Class-balanced training and within-fold AUROC were added; the first
  run's numbers (pooled 0.49, within patient 0.56) lead to the same verdict.
- Test split (sub-097 to 125): its annotation files were downloaded and counted in the day-1 totals only.
  No signals were downloaded and no model was fit or scored on it.

## Reproduce

Python 3.12 with numpy, scipy, pandas, scikit-learn, pyedflib, pyarrow, lightgbm, matplotlib, joblib.

```
python scripts/list_bucket.py manifest/manifest.csv
python scripts/download.py manifest/manifest.csv data/raw "(_events\.tsv|participants\.tsv)$"
python scripts/index_events.py data/raw data/index/events_all.csv
python scripts/download.py manifest/manifest.csv data/raw "\.edf$" --subjects sub-087,sub-035,sub-047,sub-060,sub-039,sub-056,sub-055,sub-059,sub-042,sub-077,sub-002,sub-079,sub-051,sub-004,sub-067,sub-064,sub-036,sub-090,sub-091,sub-013,sub-037,sub-041,sub-053,sub-014,sub-016
python scripts/build_feats.py --all --jobs 3
python scripts/run_p2ev.py
python scripts/run_p2phys.py
python scripts/run_p1.py
```

Raw signals (11.3 GB) and feature tables are not in the repository; the commands above recreate them.

## Layout

- `PILOT_SPEC.md`: protocol, verified dataset facts, pre-fixed decision rules
- `STAGE2_SPEC.md`: stage-2 protocol; `STAGE3_SPEC.md`: stage-3 protocol; `DECISIONS.md`: go / no-go per proposal and idea, and next steps
- `src/s3lib.py`: stage-3 event-level evaluation; `scripts/s3_*.py`: stage-3 tests (`s3_posthoc_*` are post hoc)
- `src/s4lib.py`, `scripts/s4_*.py`, `kaggle/`: stage-4 streaming fetch from OpenNeuro, tests and notebooks
- `STAGE5_SPEC.md`, `kaggle/stage5_engine.py`, `scripts/s5_checks.py`: stage-5 gated expert network, its notebook
  and local checks
- `PROJECT_LOG.md`: what was proposed, found and decided, in order
- `src/feats.py`: per-second and per-minute feature tables; `src/folds.py`: fixed patient folds; `src/p2ev.py`: annotation-only hazard models
- `scripts/`: download, indexing, feature build and the three experiments
- `results/`: outputs of every experiment
- `data/index/`: seizure and run index for all 125 patients; `manifest/`: remote file list with sizes
