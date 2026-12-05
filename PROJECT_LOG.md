# SeizeIT2 study: project log

What was proposed and when, what each test found, and what was done next. Compiled 4 Dec 2026 from
the working conversation with Claude Code and the repository history (`git log`). Numbers come from
the committed results files linked in each section.

## Timeline at a glance

| Date (2026) | What | Outcome | Record |
| --- | --- | --- | --- |
| to 17 Nov | 2.5 years of CHB-MIT / Siena work; audit names a SeizeIT2 wearable benchmark as the top pick | Background; nothing published | `../../RESEARCH_HANDOFF.md` |
| 17 Nov | Proposals P1-P5 written (claude.ai project "EEG") | P1, P2 modelling; P3 stretch; P4, P5 evaluation | not in repo |
| 18-19 Nov | Pilot on 25 SeizeIT2 patients (cloud session) | P1 and P2 fail their kill tests | [REPORT.md](REPORT.md), commit `4684d01` |
| 19 Nov | Review finds two weaknesses; stage 2 pre-registered; handover written | Tests T1-T8 with fixed bars | [STAGE2_SPEC.md](STAGE2_SPEC.md), `4a62f8e`-`6be603e` |
| 19 Nov evening | Local session: data download, feature rebuild, R0 reproduction | Pilot reproduced exactly | `f700234` |
| 19-20 Nov night | Stage 2 tests run, decisions made | P1 shelved, P2 closed, P3 no-go, P4 go, P5 go | [DECISIONS.md](DECISIONS.md), `36da993`, `b2a9e0a` |
| 20 Nov | Brainstorm: user wants a new model, not a benchmark | Official SeizeIT2 repo studied; three multimodal ideas proposed | this log, section 4 |
| 26 Nov | Stage 3: three ideas pre-registered and tested offline | All three fail; two post-hoc leads (H1, H2) | [STAGE3_SPEC.md](STAGE3_SPEC.md), `e328194`, `571413f` |
| 4 Dec | Repository checked: GitHub up to date; local folder renamed `seizelT2-study_offline` | This log added | - |
| 4 Dec | Stage 4 pre-registered: H1, H2, Ideas A, B on 71 unseen patients; two Kaggle notebooks that read OpenNeuro directly | Ready to run on Kaggle | [STAGE4_SPEC.md](STAGE4_SPEC.md), `297c120`, `c417936` |
| 4 Dec | Stage 4 notebook 1 run on Kaggle (71 unseen patients) | H1 and H2 both fail; heart-rate-led hybrid dropped | [results/s4_summary.md](results/s4_summary.md) |
| 4 Dec | Stage 4 notebook 2 run on Kaggle (71 unseen patients) | Ideas A and B both fail; stage 4 closed | [results/s4_summary.md](results/s4_summary.md) |
| 4 Dec | User's Idea C (gated expert network) pre-registered as stage 5; notebook built, local checks and two dry runs pass | Ready to run on Kaggle | [STAGE5_SPEC.md](STAGE5_SPEC.md), `53db559` |
| 4-5 Dec | Stage 5 run on Kaggle (all 96 training patients) | C1 and C2 both fail; Idea C dropped | [results/s5_summary.md](results/s5_summary.md) |
| 5 Dec | Stage 5 Ideas D (category feature sets that transfer) and E (one-shot personal template) pre-registered with the co-author | Frozen before any code; tests D1, D2, E1, E2 on the 96 training patients | [STAGE5DE_SPEC.md](STAGE5DE_SPEC.md) |
| 5 Dec | Ideas D and E: code and local checks; split into 5 Kaggle notebooks (4 for D, 1 for E) | All checks pass except planted test 2 (the E formula caps the template's effect) | [results/s5DE_summary.md](results/s5DE_summary.md) |
| 5 Dec | Idea E run on Kaggle (96 patients, 70 with >= 2 seizures) | E1 and E2 both fail; Idea E dropped. Idea D results pending | [results/s5DE_summary.md](results/s5DE_summary.md) |

---

## 0. Before this study (to 17 Nov 2026)

Source: `F:\ACADEMIC RESEARCH PAPERS\RESEARCH_HANDOFF.md` (compiled 17 Nov 2026).

- About 2.5 years on scalp EEG (CHB-MIT, Siena). The main pieces of work were:
  - a 4-class PSD-peak-feature framework;
  - a parameter-verified reproduction of Abdelhameed & Bayoumi (98.79% on CHB-MIT);
  - a hand-built 197-row seizure-interval sheet (`CHB-MIT DB timestamp.csv`);
  - two 15-paper literature reviews.
- Key finding of the November audit: CHB-MIT holds only about 33 usable prediction events at a
  30-minute pre-ictal window, so published 90-99% prediction results there cannot be measuring what
  they claim.
- The audit ranked a first prediction benchmark on **SeizeIT2** (OpenNeuro ds005873: 125 patients,
  ~11,600 h, wearable EEG + ECG + EMG + motion) as the top direction.
- The **17 Nov proposals document** turned this into five proposals:
  - **P1** seizure-lifecycle detector: a postictal footprint to filter false alarms, plus an
    "EEG-silent" seizure state;
  - **P2** decomposed seizure hazard: patient rate, drift, clustering kernel, physiology;
  - **P3** stretch: shortcut learning in pre-ictal protocols;
  - **P4** CHB-MIT / Siena evaluation audit;
  - **P5** falsification benchmark on SeizeIT2.

## 1. Pilot (18-19 Nov, cloud session)

Protocol fixed first in [PILOT_SPEC.md](PILOT_SPEC.md); results in [REPORT.md](REPORT.md) and [README.md](README.md).

**Day-1 data facts (all 125 patients, annotations only).**
- `channels` and `confidence` are empty for every seizure, so P1's EEG-silent state cannot be
  labelled.
- All timestamps read 2000-01-01, so gaps between runs are unknown.
- The copy holds 883 seizures (the README says 886). Sampling is 256 Hz, motion 25 Hz.
- Official split: sub-001..096 for training, sub-097..125 for testing. The test split has been
  locked ever since.

**Pilot subset.** 25 training patients picked for seizures per GB: 608 EDF files, 1,117 h, 380
seizures. Features: one row per second (Table A) and one row per minute (Table B), all causal.

| Proposal | Test | Result | Verdict |
| --- | --- | --- | --- |
| P1 | Postictal change separates true from false detector candidates (bar AUROC 0.70) | 0.52 (0.55 within patient) | fail |
| P1 | Postictal evidence cuts false alarms by >= 30% | -9% to +5% | fail |
| P2 | Drift and clustering kernel add skill over a patient rate | -0.17 / -0.37 bits | fail as specified |
| P2 | Physiology adds skill over patient rate + recent seizures | -0.31 / -0.11 bits, identical when time-shifted | fail |

**What held up.**
- A running patient rate is a very strong baseline: +1.20 bits per seizure, and its riskiest 10%
  of minutes hold 55% of seizures.
- Seizures cluster: 3.6 times the expected rate in the 10 minutes after a seizure, back to
  baseline in about 2 h.
- A weak postictal footprint exists (single features 0.59-0.62). It is clearer for focal impaired
  awareness seizures (FIAS, 0.66) and absent for focal aware ones (0.48).

## 2. Review and stage-2 pre-registration (19 Nov, cloud session)

A review found two weaknesses that could have hidden a real P1 effect:
- **Contaminated baselines.** When a seizure follows a recent one, P1's "before" window sits inside
  the previous seizure's aftermath. Post hoc AUROC was 0.41 for those candidates, 0.59 for clean
  ones, and 0.70 for FIAS with clean baselines.
- **Overfitting second stage.** P1's gradient-boosting classifier lost to the raw detector score.

Stage 2 was then pre-registered in [STAGE2_SPEC.md](STAGE2_SPEC.md):
- T1-T3 for P1 (clean-baseline postictal test, false-alarm value, heart rate on missed seizures);
- T4 for P2 (two new physiology feature sets) and T5 (power);
- T6 for P3/P5 (standard pre-ictal protocol against label-shift, fake-seizure and identity
  controls);
- T7 and T8 for P4 (detection leakage, CHB-MIT event budget).

Annotation-only checks ([results/s2_annot.md](results/s2_annot.md)): 250 lead seizures in the 96
training patients, 77 in the pilot. The test code was smoke-tested on synthetic tables. The cloud
session could not reach OpenNeuro, so it wrote [HANDOVER.md](HANDOVER.md) for a local session.

## 3. Stage 2 run locally (19-20 Nov, this conversation)

**Request (19 Nov).** "Access the GitHub to see what is going on, and read HANDOVER.md to know what
to do."

**Setup and data.**
- Cloned the repo and created `.venv` (Python 3.11.6, pandas < 3).
- Downloaded the pilot subset: 771 files, 12.1 GB, 0 failures. The connection ran at 1-1.6 MB/s
  (measured: the link, not the server, was the limit), so it took about 2.2 h.
- Built features patient by patient while the download ran (`scratch/build_loop.py`): 25 patients,
  163 runs, 1,116.9 h, no build errors.

**Smoke test and one fix.**
- Ran every script on 3 real patients before the full run.
- `s2_p1.py` crashed when every bootstrap draw was undefined. It now reports no interval in that
  case and counts it as a fail. No bar or model changed (commit `f790609`).
- `scripts/s2_summary.py` was written **before any result was seen**, to apply the decision rules
  mechanically.

**R0: does the rebuild reproduce the pilot?** Yes, exactly: 8 of 8 checks pass, with 2,518
candidates / 193 true. The rebuilt candidate file is byte-identical to the pilot's (`f700234`,
[results/s2_r0.md](results/s2_r0.md)).

**Stage 2 results** ([results/s2_summary.md](results/s2_summary.md)):

| Test | Bar | Result | Verdict |
| --- | --- | --- | --- |
| T1 clean-baseline postictal | AUROC >= 0.70, lower bound > 0.60 | 0.58 (0.47-0.73) | fail |
| T1, FIAS only | same bar | 0.75 (0.54-0.88) | fail |
| T2 false alarms at 30% sensitivity | >= 30% fewer | 53% more | fail |
| T3 heart rate on missed seizures | AUROC >= 0.70, lower bound > 0.60 | 0.72 (0.55-0.81), 100 seizures | fail |
| T4 normalised / short-horizon physiology | beats 19 of 20 time-shifted copies | no timing gain | fail |
| T6 P5 premise | random split >= 0.75; patient split 0.10 lower; controls >= 0.70 | 0.96; 0.42; label shift 0.97, fake seizures 0.93 | pass |
| T6 P3 premise | shortcut-only >= 0.65; identity >= 0.20 | 0.93; 0.995 | pass |
| T7 detection leakage | random split >= patient split + 0.10 | 0.95 vs 0.76 | pass |

**Decisions** ([DECISIONS.md](DECISIONS.md), commits `36da993`, `b2a9e0a`):
- P1 shelved;
- P2 closed as a modelling paper, its events-only findings moved into P5;
- P3 no-go, because P2's full run was not triggered;
- **P4 go**: needs T8 and the local CHB-MIT data;
- **P5 go**: needs 82.7 GB more download for the 71 remaining training patients.

A caveat was also recorded. T2's combined model is built on a logistic reference that loses to
the raw detector score (0.54 vs 0.66), so T2 understates what postictal features could add.

## 4. Choosing what next: "a new model, not a benchmark" (20 Nov)

**User:** "What ideas do we have to work on?" Answer: P5 as the strongest paper, P4 as its
scalp-EEG companion, the closed proposals' findings folded into P5, and a few post-hoc leads.

**User:** "Both P4 and P5 are benchmark papers, no new finding. I want a new model." The evidence
says forecasting is dead on this dataset but detection has headroom: the official baseline gives
11 false alarms per hour. First round of model ideas:
- **A.** Detector with a seizure-history prior (patient rate + clustering kernel, the parts of P2
  that held).
- **B.** Detector that adapts to each new patient without labels (patient identity is 99.5%
  decodable).
- **C.** ECG / motion-led detection for seizures the EEG cannot see.
- A self-supervised foundation model was ruled out on this machine (no GPU; EEG foundation models
  barely beat random initialisation on SeizeIT2).

**User:** shared the official repo [mbhagubai/seizeit2](https://github.com/mbhagubai/seizeit2):
"SeizeIT2 has a lot more than EEG; maybe something unique." Findings:
- **Official baseline.** The ChronoNet baseline uses **only the 2 behind-the-ear EEG channels**.
  ECG, EMG and motion (about 78 GB of the dataset) are unused.
- **Official split.** The official code uses the same 29 patients (sub-097..125) for validation and
  test.
- **Labels.** Every seizure carries an ILAE 2017 type (awareness, motor / non-motor, motor subtype),
  onset side, onset lobe and sleep/wake state.
- **Montage.** Electrodes were placed on the suspected seizure side, but the montage does **not**
  reliably match the recorded side (sub-056, sub-090, sub-004, sub-059 mismatch).
- **Training-split label counts (96 patients, 702 seizures).**
  - Awareness: FIA 289 (54 patients), FA 274 (27), FBTC 33.
  - Motor 317, non-motor 249.
  - Onset side: left 325, right 77, unknown 293.
  - Onset lobe: frontal 249, temporal 213.
  - Asleep 274, awake 344.
  - Side and lobe are nearly constant per patient. Only 9 patients have both FA and FIA seizures.
- **Pilot detector blind spot.** At 50 false alarms per 24 h it reached 35% of frontal vs 65% of
  temporal seizures, and 39% of non-motor seizures.

**User's compute plan:** small offline tests first; then Kaggle / Colab GPU for bigger tests; the
lab GPU VM only for ideas that are clearly worth it.

**Second round, three multimodal ideas:**
1. **Multimodal detector for the blind spot** of behind-the-ear EEG (frontal, non-motor seizures).
2. **Automatic seizure-type diary:** impaired awareness, motor, sleep.
3. **Label-free detection from cross-modal consistency:** seizures break the normal link between
   movement and heart rate / EEG.

## 5. Stage 3: offline tests of the three ideas (26 Nov)

**User:** "Yes, run the tests", then "do in-depth testing and analysis offline; for intensive work
we will use Colab and Kaggle."

**Literature check:**
- Overall EEG + ECG + EMG fusion on SeizeIT2 is already published: Zhang et al. 2024, arXiv
  2403.13066, and PhysioWave-T, arXiv 2611.08969 (61% to 79% sensitivity at 11 false alarms per
  hour). Idea 1 therefore rested only on its blind-spot claim.
- No wearable seizure-type classifier and no cross-modal-residual detector were found.

**Pre-registration.** [STAGE3_SPEC.md](STAGE3_SPEC.md) was committed and pushed before any run
(`e328194`). Each idea got one test with fixed bars on the 25 pilot patients, CPU only.

**Code:**
- [src/s3lib.py](src/s3lib.py): event-level evaluation, with sensitivity at 6 / 12 / 24 / 50 false
  alarms per 24 h, seizure groups and a patient bootstrap;
- [scripts/s3_detect.py](scripts/s3_detect.py) (Idea 1), [scripts/s3_types.py](scripts/s3_types.py)
  (Idea 2), [scripts/s3_xmodal.py](scripts/s3_xmodal.py) (Idea 3).

All were smoke-tested on 3 patients first. The rebuilt pilot detector again gave exactly 2,518 / 193
candidates.

**Results** ([results/s3_summary.md](results/s3_summary.md), commit `571413f`):

| Idea | Deciding test (bar) | Result | Decision |
| --- | --- | --- | --- |
| 1. Multimodal blind-spot detector | fusion gain at 24 false alarms / 24 h: overall >= +0.10, frontal >= +0.15 | +0.097 (-0.004 to 0.19); frontal +0.088 | drop |
| 2. Seizure-type diary | impaired vs aware, leave-one-patient-out, AUROC >= 0.75 | 0.16; motor 0.58; sleep 0.76 | drop |
| 3. Cross-modal consistency | per-second AUROC >= 0.75 and >= +0.05 over an own-history control | 0.749; -0.022 | drop |

Why each failed:
- **Idea 1.** Fusion helps temporal seizures (+0.18) more than frontal ones (+0.09), the opposite of
  the hypothesis. Even with all signals, 79% of frontal seizures stay missed.
- **Idea 2.** Awareness is almost a per-patient constant, so held-out-patient models learn who the
  patient is.
  - Post hoc: random patient-level labels give held-out AUROCs from 0.20 to 0.78, so the test had
    no power.
  - Motor and sleep need one obvious signal each: motion during the seizure 0.88; heart rate before
    it 0.90.
- **Idea 3.** Conditioning on movement removed the seizure's own movement-linked changes along with
  the artefacts. Every target got worse than its own-history control.

**Post-hoc leads** (not pre-registered, seen on the same 25 patients, so hypotheses only;
[scripts/s3_posthoc_detect.py](scripts/s3_posthoc_detect.py),
[scripts/s3_posthoc_types.py](scripts/s3_posthoc_types.py)):
- **H1, heart rate leads at low false-alarm rates.**
  - At 6 false alarms per 24 h, heart rate alone reaches 18.4% of seizures vs 5.3% for EEG alone
    (+0.13, 0.003 to 0.20).
  - It holds whichever single patient is left out (+0.10 to +0.15).
  - Early fusion of all signals loses this advantage (14.2%). The lead disappears by 50 false
    alarms per 24 h.
- **H2, label-free change detection complements supervised detection.**
  - Comparing each signal with its own recent baseline, with no seizure labels, reaches 36% at
    24 / 24 h, the same as the supervised all-signal detector.
  - It catches more frontal (26% vs 21%), hyperkinetic (49% vs 43%) and sleep (43% vs 36%)
    seizures, and fewer temporal ones (29% vs 52%).

Together H1 and H2 suggest one candidate model: a **heart-rate-led hybrid detector**. It would
combine a supervised detector, a label-free change score and a separate heart-rate pathway.

**Proposed next step (awaiting the user's go).**
1. Pre-register H1 and H2.
2. Confirm them on the **71 training patients these tests never touched**, on Kaggle or Colab,
   which read the OpenNeuro bucket directly.
3. Build a raw-signal GPU model only if a hypothesis holds there.

## 6. 4 Dec

- **User:** "Update the git with everything." GitHub `main` already equalled the local copy
  (`571413f`). Raw signals, feature tables, `.venv` and `scratch/` stay out of git by design.
- The local folder had been renamed from `seizelT2-study` to `seizelT2-study_offline`. Same
  repository, same remote.
- This log was added.
- **User:** "We will run these 2 [stage 4 and Ideas A / B]. Make 2 Kaggle notebooks; take the dataset directly from
  OpenNeuro and load it there only. We will do it for 80 patients."
  - Only **71** training patients are untouched by earlier stages; the 25 pilot patients were used to find H1 and H2,
    and the 29 test-split patients are locked. The notebooks therefore default to `unseen71`. The patient set is one
    setting (`all96`, an explicit list), but only `unseen71` counts as confirmation.
  - [STAGE4_SPEC.md](STAGE4_SPEC.md) was pushed before any stage-4 data was downloaded (`297c120`).
  - Code (`src/s4lib.py`, `scripts/s4_*.py`) and notebooks (`kaggle/`) followed (`c417936`).
  - Smoke tests: one patient re-fetched from OpenNeuro gave feature tables identical to the pilot build, and both
    analysis scripts ran end to end on 6 pilot patients (plumbing only).
- **First Kaggle attempt failed at `git clone`** (Kaggle could not authenticate to GitHub).
  - **User:** "Why are you connecting git to the Kaggle notebook? No need. Fix both notebooks." Also: "Don't commit to
    GitHub; ask me before any commit."
  - Each notebook is now self-contained. The code is embedded as `%%writefile` cells: `folds.py`, `feats.py` and
    `kaggle/stage4_engine.py`. File list, events index and signals come from OpenNeuro inside the notebook.
  - Checks before handover:
    - the engine's output equals `scripts/s4_*.py` exactly on 6 pilot patients;
    - the index rebuilt from OpenNeuro equals the repository's;
    - both notebooks ran end to end in a folder with no repository.
- **Notebook 1 run on Kaggle** (user, 4 Dec). The run checks out:
  - 71 of 71 patients usable, 1,909 runs, 0 build errors;
  - the embedded code was identical to the local files;
  - download and build took 21 min, the tests 27 min.

  **Both pre-registered tests fail:**
  - **H1 reversed.** Heart rate 0.466 vs EEG 0.547 at 6 false alarms / 24 h: -0.081, interval -0.230 to 0.040. It
    is negative whichever patient is left out, and EEG leads in every seizure-duration band.
  - **H2 too small.** `hybrid2` 0.789 vs `all` 0.764 at 24 / 24 h: +0.025, interval -0.025 to 0.058. Of the 11
    seizures gained, 6 come from one patient (sub-034); without that patient the gain is +0.007. At 6 / 24 h the
    hybrid is worse (-0.034, interval -0.073 to -0.006).
  - **Post hoc.** The pilot patients were picked for seizures per GB:
    - median seizure 14 s vs 72 s here;
    - 8.2 seizures per day vs 1.0;
    - 61% of seizures under 20 s vs 8%.

    Every detector is far more sensitive on the unseen patients: `all` at 24 / 24 h scores 0.764 vs 0.355, and `eeg`
    at 6 / 24 h 0.547 vs 0.053. The same code re-run locally on the pilot reproduces the
    stage-3 numbers exactly (H1 +0.132 there), so the difference is the patients, not the code. The pilot's leads were properties of those patients.
  - **Decision (STAGE4_SPEC rule):** H1 and H2 dropped; no heart-rate-led hybrid model.
- **Notebook 2 run on Kaggle** (user, 4 Dec). 71 of 71 patients usable, 0 build errors, embedded code identical to the
  local files, index equal to `data/index`; tests took 25 min. **Both pre-registered tests fail:**
  - **A:** `rerank_hist` 0.811 vs `rerank_base` 0.795 at 24 / 24 h: +0.016, interval -0.007 to 0.041. True seizure
    history (`rerank_diary`) reaches 0.814, +0.040 over the raw score.
  - **B:** `adapt` 0.783 vs `all` 0.773 at 24 / 24 h: +0.009, interval -0.041 to 0.050.
  - **Decision (STAGE4_SPEC rule):** A and B dropped. Stage 4 closes with nothing passing; P4 and P5 remain.
  - **Post hoc (5 Dec):** `all` scored 0.764 in notebook 1 and 0.773 here, on the same patients.
    - The training rows, columns, seed and LightGBM version were identical; the fitted models were not.
    - The two sessions ran on different Kaggle images, so most likely on different machines.
    - About 0.01 at 24 / 24 h is therefore run-to-run noise between Kaggle sessions
      ([results/s4_summary.md](results/s4_summary.md)).
- **User's new idea (Idea C):** train separate per-patient models on all signals, merge them, and route a new patient
  to the patterns it resembles. Version 2 is a network whose units are experts, with learned weights, routing and a
  final activation. Literature scan, feasibility and a refined design are in
  [IDEA_PATIENT_EXPERTS.md](IDEA_PATIENT_EXPERTS.md). Not pre-registered, not implemented.
  - The idea is a mixture of experts (1991 onward). Its pieces exist in seizure work; a gated expert network for
    multimodal wearable detection did not turn up.
  - Constraint: over all 125 patients there are 883 seizures; 28 patients have a single seizure, and only 38 have 5 or
    more. So the experts are built on patient neighbourhoods, not single patients.
  - A new final activation cannot change sensitivity at a fixed false-alarm rate, because only the order of scores
    matters. The maths goes into the merge instead: a gated generalised mean with learned order.
  - On the user's request, the test split's annotations were read for seizure counts only (no signals, no models).
- **User:** "Let's try the expert idea. Write the tests fully detailed, then we run the bigger test on Kaggle."
  [STAGE5_SPEC.md](STAGE5_SPEC.md) is drafted with two decisive tests on the 96 training patients:
  - **C1:** training on similar patients beats training on random ones;
  - **C2:** the gated expert network beats the pooled detector.

  A pass on C2 leads to one confirmation on the locked 29 (stage 6). The spec was frozen and pushed (53db559).
- **User:** "Yes, make the notebook." `kaggle/s5_patient_experts.ipynb` is built by `kaggle/build_notebooks.py` from
  `kaggle/stage5_engine.py` (plus the unchanged stage-4 engine, `src/feats.py` and `src/folds.py`).
  - **Amendment 1** to the spec, written before any stage-5 code ran on data:
    - SeizeIT2's recording times are anonymised (every run starts 2000-01-01 00:00), so the two clock-time state
      features are dropped, leaving 8;
    - the gate gets a global intercept;
    - the merge uses a second-order expansion at small tau, so tau has a gradient at the start;
    - gate sizes and threshold rules are spelled out.
  - **Local checks 1-4 pass** (`scripts/s5_checks.py`):
    - the stage-5 `eeg`, `hr`, `mov` and `all` experts reproduce the 16 stage-3 pilot sensitivities exactly;
    - on synthetic data the gate routes by state (more than 92% weight on the right expert) and learns tau > 1 when
      max beats the mean;
    - the merge reaches its mean, odds, max and min limits;
    - the leakage guard fires;
    - the numpy scorer reproduces the torch fit's loss.
  - **Check 5:** the notebook runs end to end in an empty folder on 9 pilot patients (`SMOKE = True`). Plumbing
    only; no stage-5 result is reported.
  - **Amendment 2** (found in that dry run): the push-loss gate's L-BFGS stalled. Its threshold q was recomputed
    inside the line search, not once per iteration as the spec says. Fixed to the spec's wording; new check 2c shows
    the fit now converges.
- **Expectation for stage 5, written before it runs (5 Dec, after notebook 2).** On the 71 unseen patients, 74% of
  the 96 that stage 5 uses, every stage-4 change to the pooled detector moved sensitivity at 24 / 24 h by +0.009 to +0.037.
  - True seizure history moved it by +0.040.
  - B (label-free per-patient normalisation) is close in spirit to the gate's patient offset; it gave +0.009.

  A C2 pass (+0.05) is therefore unlikely. C1 asks a question stage 4 did not. Tests and bars are unchanged.
- **Stage 5 run on Kaggle** (user, 4-5 Dec): all 96 patients, 0 build errors, embedded code identical to the local
  files, index equal to `data/index`; 3 h 44 min in all. **Both tests fail**
  ([results/s5_summary.md](results/s5_summary.md)):
  - **C1:** nearest - random = +0.010 at 24 / 24 h (interval -0.060 to 0.078).
    - Reported, not decisive: nearest > random > farthest at 6 and 12 / 24 h (+0.084 at 6, interval 0.006 to 0.167)
      and in within-patient AUROC (0.869 / 0.855 / 0.821).
    - Closer sources give better detectors: Spearman rho -0.30.
    - Similarity is a small signal. `all`, with far more data, beats nearest-10 by about 0.11.
  - **C2:** `G_full` 0.654 vs `all` 0.655 at 24 / 24 h: -0.001, interval -0.060 to 0.058.
    - The gate stays close to an average (weights 0.16-0.22) and tau is near 0 (a mean of logits).
    - The patient offset does not help (`beta0` +0.010).
    - Every variant is within ±0.03 of `all`.
  - **Defect:** the `push` variant diverged in every fold (intercept 119-313, every score 1), so its row is invalid.
    - The cause is the spec's push loss: q carries no gradient, combined with the Amendment-1 intercept.
    - The dry run's tau 4 / beta 1 saturation was the missed early sign.
    - Reported only; the verdicts are unaffected.
  - **Decision (STAGE5_SPEC table, C1 fail and C2 fail):** Idea C is dropped. P4 and P5 remain.
- **Ideas D and E (5 Dec).** Two more stage-5 ideas were written with the co-author and,
  after a review round, frozen in [STAGE5DE_SPEC.md](STAGE5DE_SPEC.md):
  - **D:** for each seizure category, find the features that change the same way in most patients, then test blindly
    on held-out patients whether they keep their direction (D1) and detect that category better than random
    same-size sets (D2).
  - **E:** split the features into a shared part (one general detector) and a personal part (a template from each
    patient's first seizure); E1 asks whether the template adds to the shared detector, E2 whether the patient's own
    template beats another patient's.
- **Code and checks (5 Dec).**
  - `kaggle/stage5de_engine.py` implements both ideas (notebooks from `kaggle/build_s5_notebook.py`). The spec's
    feature count was corrected before any code ran: 109 features, not 106.
  - The smoke run projected 11-12 h for everything, so the split rule gave five notebooks: four for D (one per
    category pair) and one for E.
  - Leakage tests for D and E, planted test 1 and a split-equals-single-run test all pass.
  - **Planted test 2 fails.** The frozen formula `z(S_shared) + 0.5 z(P)` caps the template's contribution at
    about +1.3, while the shared detector's false alarms reach +6.5 to +10.8. The user was told before the run.
- **Idea E run on Kaggle (user, 5 Dec), as frozen.** 96 of 96 patients, 0 build errors, embedded code identical to
  the local files, index equal to `data/index`. **Both tests fail** ([results/s5DE_summary.md](results/s5DE_summary.md)):
  - **E1:** `S_hybrid` 0.594 vs `S_shared` 0.610 at 24 / 24 h, patient-weighted: -0.016, interval -0.057 to 0.033.
    `all106` scores 0.673.
  - **E2:** own template vs another patient's: +0.017, interval -0.010 to 0.045.
  - **Decision (STAGE5DE_SPEC rule):** Idea E dropped; the null is reported together with planted test 2, which
    shows that the formula had little room to show a gain.
  - **Post hoc:** the template alone catches 0.540 of later seizures in patients with one seizure type, against
    0.138 with mixed types. Any repaired version on these patients is exploratory.

## 7. Where things stand

| Item | State | Needs |
| --- | --- | --- |
| P5 falsification benchmark | go (stage 2) | user's go for 82.7 GB download (about 15-23 h locally, or run on Kaggle / Colab); a P5 protocol first |
| P4 CHB-MIT / Siena audit | go (stage 2) | T8 event budget, then the Abdelhameed & Bayoumi reproduction. Inputs appear to be on disk in `F:\ACADEMIC RESEARCH PAPERS`: `chb-mit-scalp-eeg-database-1.0.0/`, `siena-scalp-eeg-database-1.0.0/`, `final/`, `CHB-MIT DB timestamp.csv` |
| H1 / H2 confirmation (stage 4) | **both fail on unseen71; dropped** (4 Dec) | nothing; see [results/s4_summary.md](results/s4_summary.md) |
| Ideas A (history prior) and B (patient-adaptive detector) from 20 Nov | **both fail on unseen71; dropped** (4 Dec) | nothing; see [results/s4_summary.md](results/s4_summary.md) |
| Idea C, gated expert network (stage 5) | **C1 and C2 both fail on all 96; dropped** (5 Dec) | nothing; see [results/s5_summary.md](results/s5_summary.md) |
| Idea D (category feature sets), stage 5 | code checked, four notebooks built (`kaggle/s5_D1_motor.ipynb` .. `s5_D4_lobe.ipynb`) | user runs them on Kaggle; join the four parts with `combine_d()` and judge D1, D2 |
| Idea E (one-shot personal template), stage 5 | **E1 and E2 fail on all 96; dropped** (5 Dec) | nothing; see [results/s5DE_summary.md](results/s5DE_summary.md) |
| P1, P2, P3; stage-3 Ideas 1-3 | closed | their nulls are results for the P5 write-up |
| Test split sub-097..125 | locked | untouched until a final, pre-registered evaluation |

## 8. Rules followed throughout

- Bars, features, windows and models are fixed in a spec and pushed **before** a test runs.
  Anything decided after seeing results is labelled post hoc and changes no verdict.
- Evaluation is always by held-out patient (`src/folds.py`, seed 20261118), with patient-bootstrap
  intervals (2,000 draws).
- The test split is never read.
- Nulls are reported as results. Nothing is retuned on the same patients after it fails.
- Every step that produces results is committed and pushed to `main`, but only after the user says yes (from 4 Dec).

## 9. Where everything is

- Protocols: [PILOT_SPEC.md](PILOT_SPEC.md), [STAGE2_SPEC.md](STAGE2_SPEC.md), [STAGE3_SPEC.md](STAGE3_SPEC.md),
  [STAGE4_SPEC.md](STAGE4_SPEC.md), [STAGE5_SPEC.md](STAGE5_SPEC.md), [STAGE5DE_SPEC.md](STAGE5DE_SPEC.md)
- Decisions: [DECISIONS.md](DECISIONS.md); overview: [README.md](README.md); pilot story: [REPORT.md](REPORT.md)
- Results: `results/` (`p1*`, `p2*` pilot; `s2_*` stage 2; `s3_*` stage 3; `s4_*` stage 4; `s5_*` stage 5; `r0/` the
  reproduction)
- Code: `src/feats.py` (features), `src/folds.py` (patient folds), `src/s3lib.py` (stage-3
  evaluation), `scripts/` (download, build, tests), `kaggle/` (stage-4 and stage-5 engines and notebooks;
  `scripts/s5_checks.py` runs the stage-5 local checks)
- Literature points: [LITERATURE_NOTES.md](LITERATURE_NOTES.md)
- Repository: https://github.com/Manya-15/seizelT2-study (branch `main`)
