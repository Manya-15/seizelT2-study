# Stage 7: execution plan for three parallel Kaggle sessions (6 Dec 2026)

Status: **all three sessions run on Kaggle by the user (6 Dec 2026). Every integrity check passed, and no part had
an error.** The consolidated results and the review are in [STAGE7_REPORT.md](STAGE7_REPORT.md). Before the runs, the
code had been checked on synthetic patients only (section 9). The scientific design and the reasons behind it are in
[STAGE7_REASSESSMENT.md](STAGE7_REASSESSMENT.md). The rules are `RULES7` in
[kaggle/stage7_integ.py](kaggle/stage7_integ.py) and `RULES7S` in [kaggle/stage7_sessions.py](kaggle/stage7_sessions.py),
both fixed before any run. Per CLAUDE.md, push them before the runs.

## 1. How the work is split, and why

| Session | Notebook | Responsibility | Fits | Estimated time after features |
| --- | --- | --- | --- | --- |
| S1 | [kaggle/s7_S1_threshold_baselines.ipynb](kaggle/s7_S1_threshold_baselines.ipynb) | **Threshold layer, baselines.** Idea 1 v2 against B0 (pooled cutoff), B2 (per-patient day-1 quantile), B3 (105 % of day-1 max) and v1, at nominal and at matched alarm rates (rules V, M, M-B2). Settings sensitivity of v2 (descriptive). Time-to-alarm by modality (T1) and by post-processor (T3). | 15 | 1.5–2.5 h |
| S2 | [kaggle/s7_S2_components.ipynb](kaggle/s7_S2_components.ipynb) | **Proposed components, primary test.** Onset weighting, hard negatives (weight 1 and 3), both combined, each against the baseline detector under both threshold methods (rules A-*). | 35 | 1.5–2.5 h |
| S3 | [kaggle/s7_S3_robustness.ipynb](kaggle/s7_S3_robustness.ipynb) | **Ablation and robustness.** Hyperparameter variants of each component; another LightGBM seed; another patient partition; the EEG-only detector. Each setting has its own baseline (rule R). The two primary arms are rerun as anchors. | 155 | 4–6 h |

All times are estimates, not measurements; stage 6 ran 2–4× faster than estimated. Each session also needs 45–60 min to
download the data and build features.

**Deviation from the suggested baseline / proposed / ablation split.** A literal split would put the baseline detector
in session 1 and the proposed arms in session 2. Every paired comparison (arm minus baseline, on the same seizures)
would then cross two machines. Stage 6 showed that two Kaggle machines give slightly different LightGBM scores (its
fingerprints differed with identical code and data). So the split follows the computational layer instead:
- Each session carries its own baseline, and all its comparisons are made within it.
- The baselines in the brief's sense (B0, B2, B3, v1, the detector `all`) are all in S1 for the threshold layer.
- The ablations are in S2 (the `full` arm against its components) and in S3.

**Dependencies.** None at run time: the three sessions start together. Afterwards,
[kaggle/s7_consolidate.py](kaggle/s7_consolidate.py) merges the three result zips (section 7). The final
recommendation needs S2 and S3 together: a component is retained only if it passes its S2 rule **and** is robust in S3.

**Duplication, kept deliberately small.**
- Each session downloads the data and builds features itself. That is about 1 h, but in parallel, and it beats waiting
  for one session to publish a dataset.
- S3 refits the baseline `all` (5 fits) and the two primary arms (10 fits), as an in-session reference and a
  cross-machine reproducibility check.
- One mining pass serves all three hard-negative fractions in S3.

## 2. Dataset setup and execution (per account)

1. Kaggle → Create → New Notebook → File → Import Notebook: upload that session's `.ipynb`.
2. Right panel:
   - **Internet: On.** The data comes from OpenNeuro's public S3 bucket, ds005873; the account needs phone
     verification.
   - **Accelerator: None.**
3. Optional dry run (about 20–30 min):
   - in the settings cell, set `SMOKE = True` and `PATIENT_SET = "sub-002,sub-004,sub-013,sub-014,sub-016,sub-035,sub-036,sub-037,sub-039,sub-041"`;
   - files end in `_smoke` and are not results.
4. Full run: settings back to `PATIENT_SET = "all96"` and `SMOKE = False`. Then **Save Version → Save & Run All
   (Commit)**, so it runs unattended.
5. Download `s7_S1_results.zip`, `s7_S2_results.zip` or `s7_S3_results.zip` from the version's Output.

**Optional: skip the second and third downloads.** If one account saves its `feat/` folder as a Kaggle dataset, the
others can set `REUSE_FEAT = "/kaggle/input/<dataset>/feat"`. That saves about 30–45 min each, but they must wait for
the first session's download. Running all three at once is usually faster.

**If a session approaches Kaggle's 12-h limit** (S3 is the only candidate), run it as two versions with
complementary parts: `RUN_PARTS = ["VAR", "SEED"]`, then `["SPLIT", "EEG"]`. Give both zips to the consolidator: it
merges parts of the same session and recomputes rule R. Results are checkpointed to the JSON after every part.

## 3. Hardware: why no GPU

- **The workload:** gradient boosting (LightGBM, 300 trees) on 66 tabular features, followed by event extraction,
  extreme-value threshold fitting and patient bootstrap in NumPy. Nothing in it runs on a GPU.
- **No GPU booster:** Kaggle's LightGBM is a CPU build. Replacing it with a GPU booster (for example XGBoost on CUDA)
  would change the frozen detector of stages 4–6 and break comparability.
- **What was dropped:** the deep-learning parts that needed a GPU (the top-push MLP, the SSL encoder) were dropped in
  the reassessment.
- **So:** select **Accelerator: None** and keep the three accounts' weekly GPU quota.
- **Verification in the notebook:** each notebook prints the accelerator it actually has (`nvidia-smi`, `torch.cuda`)
  and records it in the results JSON. A run on a GPU machine works unchanged, with the GPU idle.
- **Not applicable:** mixed precision, GPU data loaders and batch sizes (there is no neural network).
- **Efficiency measures used instead:**
  - a per-patient feature cache (memory-mapped float32);
  - one scoring pass per family for all its arms;
  - a single mining pass for every hard-negative fraction;
  - LightGBM on all CPU cores.

**Expected resources per session:**
- RAM: about 6–12 GB peak (not measured; stage 6 peaked lower).
- Disk: about 15 GB scratch (features 4 GB, context cache 8 GB, raw-file chunks).
- Results: under 50 MB.

## 4. Common experimental configuration (identical in all sessions)

The notebooks print this, save it as `s7_S*_config.json`, and the consolidator checks it is equal across sessions.

| Item | Value |
| --- | --- |
| Patients | training split sub-001..096; the code refuses the locked split sub-097..125 |
| Folds | 5 fixed patient folds of `src/folds.py`, seed 20261118; S3 SPLIT also uses partition variant 1 (seed 20261118 + 101) |
| Features | frozen `feats.py`, 66 causal context features (literature-based preprocessing of stages 2–3) |
| Training rows | all seizure seconds + 4 % of seconds outside the near-seizure zone; impedance seconds dropped; seizure seconds weighted min(1, 60 s / duration) |
| Detector | LightGBM, 300 trees, learning rate 0.05, 31 leaves, min child 50, subsample 0.8, column sample 0.7, seed 20261118 |
| Events | 8 of 10 s above threshold, merge < 90 s, split at 300 s; true if overlapping [onset − 30 s, offset + 60 s] |
| Budgets (false alarms / 24 h) | 0.29, 1, 2, 6, 24 (S1); B0 2, 6, 24 and Idea 1 v2 1, 2, 6 (component tests) |
| Idea 1 v1 / v2 | shape grid [−0.4, 0.6] / [−1, 0.6]; base level 100 / 200 per 24 h; calibration 24 h; upper bound δ = 0.1; 250 calibration draws |
| Components | onset: first 20 s × 3; hard negatives: top 0.5 % of each patient's seconds (stride 2, inner cross-fitting), weight 1 or 3 |
| Time-to-alarm | onset to the counted alarm (first second at or after the rule time with score above the applied threshold); paired on co-detected seizures matched by seizure index |
| Intervals | patient bootstrap, 2,000 draws (200 in smoke runs), seeds fixed per comparison |

**Changing it.** `OVERRIDES` in the settings cell accepts only `n_boot`, `B_cal`, `onset_secs`, `onset_mult` and
`hn_frac`. Any override marks the run "modified (not the pre-registered run)" in every output.

## 5. Experimental integrity

- **Leakage:**
  - every detector scores only patients outside its training folds;
  - B0 cutoffs and the tail fit use training-fold labels only;
  - Idea 1's per-patient thresholds see only the first 24 h of a held-out patient, without labels;
  - hard negatives are mined by inner models that never see the patients whose seconds they rank;
  - the matched-rate comparison (part M) uses evaluation labels to set the baselines' level. That is stated as an
    evaluation device which favours the baselines, never a method.
- **Fair comparisons:**
  - every arm is the same model size, trained on the same rows;
  - comparisons are within one session and paired on patients (and on seizures for time-to-alarm);
  - Idea 1 and its baselines are compared on the same patients and the same evaluation period.
- **Statistics:** patient-bootstrap 95 % intervals for every difference. Decisions follow the pre-registered rules
  only.
- **Multiplicity:**
  - S3 results and SENS are descriptive and can never rescue a failed component;
  - no setting is chosen from them.
- **Metrics:**
  - event sensitivity (pooled and per patient);
  - share of patients within budget;
  - time-to-alarm (median, q75, share within 10 / 30 s);
  - false-alarm rate per patient;
  - per-second AUROC (reported, never decisive).
- **Reproducibility:**
  - fixed seeds;
  - code hashes, library versions and hardware recorded in each JSON;
  - the cross-session baseline check (AUROC within 0.005, sensitivity within 0.01);
  - S3's anchor arms rerun S2's primary arms on another machine.

## 6. Result export (per session, in the zip)

| File | Format | Content |
| --- | --- | --- |
| `s7_S*_results.json` | JSON | configuration, rules, environment, every metric, comparison (difference + 95 % interval) and decision; timings; checkpointed after each part |
| `s7_S*_metrics.csv` | CSV, long | `session, path, metric, value`; `path` = part / scheme / arm / budget |
| `s7_S*_comparisons.csv` | CSV, long | `session, path, measure, diff, ci_lo, ci_hi` |
| `s7_S*_patient_outcomes.csv.gz` | CSV | per patient and method: score, scheme, base rate, rule, T_c, δ, k, false alarms, days |
| `s7_S*_seizure_outcomes.csv.gz` | CSV | per seizure and method: detected, time-to-alarm (s) |
| `s7_S*_config.json` | JSON | common configuration, overrides, rules |
| `s7_S*_decisions.md`, `s7_S*_fig_*.png` | Markdown, PNG | session report and figures |

The outcome files allow any metric to be recomputed, or a new one added, without re-running Kaggle.

## 7. Consolidated comparison framework

Run:

    python kaggle/s7_consolidate.py s7_S1_results.zip s7_S2_results.zip s7_S3_results.zip

What it does:
- copies each zip's files to `results/s7/raw/<zip name>/`, merging two zips of the same session if a session was split;
- checks, across sessions:
  - same patients, fold map, code hashes, library versions and configuration;
  - baseline agreement;
- writes `results/s7/s7_all_metrics.csv` and `s7_all_comparisons.csv` (all sessions, long format);
- writes `s7_S*_results_merged.json` and `s7_S*_decisions_merged.md` (re-rendered from the merged results with the
  notebooks' own code; rule R recomputed);
- writes `STAGE7_REPORT.md`, which:
  - applies the final mapping of `RULES7S`;
  - puts S2's primary arms next to their S3 anchors.

Any subset of zips works: missing sessions show as "pending".

## 8. Report template

[STAGE7_REPORT_TEMPLATE.md](STAGE7_REPORT_TEMPLATE.md). The consolidator fills sections 1–7 and 10:
- run integrity;
- final recommendations;
- decisions by rule;
- threshold layer;
- time-to-alarm;
- components;
- robustness and anchor check;
- files.

Sections 8 (reviewer comments, each marked post hoc) and 9 (what can and cannot be claimed) are written by hand after
reading.

## 9. Verification so far (local, synthetic data only)

Run on 15 synthetic patients with fake scores, a fake feature cache and a small LightGBM. This shows only that the code
runs and computes what it claims:
- all parts of S1, S2 and S3 run end to end and write every export file;
- S3's anchor arms reproduce S2's arms exactly on the same machine (the mining and fitting are deterministic);
- every baseline marked "matched" has a pooled false-alarm rate at or below v2's, and the others are flagged;
- rule R gives a verdict for each component;
- the figures are written;
- the consolidator turns the three zips into a filled report with merged CSV files.

Three defects were found by these tests and fixed:
- **Rounding:** float32 scores were compared with a float64 threshold equal to a candidate's own peak, which made an
  alarm with no second above threshold (B2 thresholds).
- **Pairing:** paired time-to-alarm did not match seizures when two methods evaluate different periods.
- **Matching:** B2's matching silently stopped at its strictest stage-6 setting (the second-highest day-1 candidate)
  even when that still alarmed more than v2. B2 is now matched by rank, starting from the day-1 maximum. Any budget
  where a baseline still cannot be made as strict as v2 is flagged "not matched" and excluded from rules M and M-B2.

**Not tested locally** (needs Kaggle and the real data): download and feature cells, run time, memory, the
accelerator report on Kaggle hardware.
