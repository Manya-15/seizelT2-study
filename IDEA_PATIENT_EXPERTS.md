# Idea C: similarity-routed patient experts (draft, 4 Dec 2026; not pre-registered, not implemented)

## The idea as proposed (user, 4 Dec)

Do not pool every patient's features into one model:
1. Learn models or patterns per patient, using all signals (EEG, ECG / heart rate, EMG, motion).
2. Merge them by bagging, boosting or a dedicated merging algorithm.
3. When a new patient arrives, find which known patterns it resembles and predict from those.

## What the literature already has

From about ten targeted searches, 4 Dec 2026. This is a scan, not a systematic review.

| Thread | Closest work | What it shows |
| --- | --- | --- |
| Mixture of experts with a gating network | Seizure-MoE, subtype classification across subjects ([TNSRE 2023](https://doi.org/10.1109/tnsre.2023.3337802)); Mixture of Checkpoint Experts on wearables ([Sci Rep 2025](https://www.nature.com/articles/s41598-025-27610-9)); early ME detectors ([2006](https://www.sciencedirect.com/science/article/abs/pii/S0957417406000844)) | Gating works, but the experts are checkpoints or generic sub-networks, not patients. |
| Each patient as a domain, many sources | BF-EML ([AAAI](https://ojs.aaai.org/index.php/AAAI/article/download/39896/43857)); per-patient source models ([MSF-SSDA](https://www.researchgate.net/publication/375289264_Privacy-preserving_multi-source_semi-supervised_domain_adaptation_for_seizure_prediction)); multi-subject adversarial adaptation ([arXiv 2103.00606](https://arxiv.org/pdf/2103.00606)) | Treats patients as separate domains. Most methods need unlabelled data from the new patient. Mixing in poorly matched source patients can hurt (negative transfer). |
| Pick the most similar source patients | Cao et al.: target plus the 2 most similar patients by KL divergence, intracranial EEG prediction, F1 up to +51% for data-poor patients ([OpenReview](https://openreview.net/pdf?id=37O3OnjUCX), [Illinois](https://experts.illinois.edu/en/publications/a-transfer-learning-based-model-for-individualized-clustered-seiz/)); a training cohort chosen by DTW similarity to one reference seizure ([Technologies 2026](https://doi.org/10.3390/technologies14060358)); Siamese network from a single seizure ([arXiv 2011.08982](https://arxiv.org/pdf/2011.08982)) | The closest prior work. Similarity is measured on the new patient's seizures, so it needs at least one labelled seizure (few-shot). |
| One model per patient cluster | Cluster-based zero-shot and fine-tuned TCN on paediatric EEG ([Springer 2026](https://link.springer.com/chapter/10.1007/978-3-032-39379-1_12)) | Patients clustered by ictal spectra, with one model per cluster. The rule for routing an unseen patient is unclear from the abstract. |
| Pick a classifier per sample | Dynamic classifier selection, cross-subject emotion EEG ([JKSU 2025](https://doaj.org/article/83304f30bf0549f1bdcb42412d588a10)); aggregating per-subject classifiers in BCI ([arXiv 1805.04740](https://arxiv.org/pdf/1805.04740)) | Not seizure work. |
| Cautions | No clear patient clusters found in a personalised GNN ([arXiv 2304.06038](https://arxiv.org/pdf/2304.06038)). Behind-the-ear EEG: patient-specific beats generic when there are enough seizures, but generic beats patient-specific for ECG, since there is one heart-rate change per seizure ([Vandecasteele 2021](https://pubmed.ncbi.nlm.nih.gov/34240748/)). A wearable pilot needed at least 5 seizures per patient ([Clin Neurophysiol 2022](https://sciencedirect.com/science/article/pii/S1388245722000219)). | Patient-specific models need enough seizures, and clusters may not exist. |
| Benchmark context | SzCORE: best F1 32% on unseen data ([arXiv 2505.18191](https://arxiv.org/html/2505.18191v2)). SeizeIT2 papers so far are ECG-only anomaly detection ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12736484/)) or EEG-only self-supervised work ([medRxiv 2026](https://www.medrxiv.org/content/10.64898/2026.07.20.26358450v1.full)). | Generalising to new patients is the recognised open problem. |

**Novelty.** No paper in this scan combines all four of:
- wearable multimodal signals (behind-the-ear EEG, ECG, EMG, motion);
- one expert per patient or per patient neighbourhood;
- label-free routing of an unseen patient to the training patients it resembles;
- a patient-held-out test on SeizeIT2.

Each piece exists, so the contribution would be the combination plus an honest answer to one question: does
resemblance-based routing beat one pooled model for new patients?

## Feasibility on our data

**1. One seizure model per patient is starved.** These are counts for all 125 patients, using the seizure
definition of the stage-3/4 code (`seizures()` on `data/index/events_all.csv`).

The test-split column was added on the user's request, 4 Dec. It uses that split's annotations only, for counts and
durations: no signals were read and no model was run on it. The index already held these rows from stage 2.

| | all 125 | training 96 | test 29 (locked) |
| --- | --- | --- | --- |
| Seizures | 883 | 702 | 181 |
| Recording | 11,626 h | 8,715 h | 2,912 h |
| Seizures per day | 1.8 | 1.9 | 1.5 |
| Median seizures per patient | 3 | 3 | 4 |
| Median seizure duration | 33 s | 36 s | 26 s |
| Median seizure time per patient | 214 s | 194 s | 215 s |
| Patients with exactly 1 seizure | 28 | 26 | 2 |
| Patients with at least 3 (seizures held) | 71 (803) | 55 (646) | 16 (157) |
| Patients with at least 5 (seizures held) | 38 (684) | 27 (546) | 11 (138) |
| Patients with at least 10 (seizures held) | 19 (550) | 12 (440) | 7 (110) |
| Share of seizures in the top 5 patients | 35% | 44% | 50% |

Even over all 125 patients, 28 have a single seizure and only 38 have 5 or more. The median patient has about 3.5
minutes of seizure against about 90 h of recording. A per-patient seizure detector would overfit, so the experts
have to be built on neighbourhoods or clusters of patients. Only the 96 training patients can be used to build them.

**Power of the final test.** The 29 test patients, holding 181 seizures, are the only clean confirmation set left.
On 71 patients the patient-bootstrap interval for a difference was about 0.08 wide. On 29 patients it should be
about 1.5 times wider, around 0.13 (a rough square-root estimate). So the final test can confirm a gain of
roughly +0.07 or more, not +0.05.

**2. Bagging or boosting alone gives nothing new.**
- Averaging per-patient models with equal weights is a weaker version of the pooled model.
- LightGBM is already a boosted ensemble.
- Any gain has to come from the routing: weights that depend on who the new patient resembles. The idea therefore
  rests on one premise: *label-free resemblance predicts which training patients' models transfer.*

**3. That premise is uncertain.** Patients are easy to tell apart: P3 identified the patient at 0.995 from 19
background features. Much of that difference is probably device fit, daily routine and sleep rather than seizure
physiology. The literature's clustering attempt found no clear clusters.

**4. Headroom is limited.** The pooled `all` detector already catches 0.764 of seizures at 24 false alarms / 24 h on
unseen patients (stage 4). A +0.05 gain is a real bar.

**5. There are no untouched training patients left.** Once notebook 2 runs, all 96 training patients will have
been used in some test. Idea C would be developed by cross-validation on the 96 and confirmed once, pre-registered,
on the locked 29-patient test split.

**6. Compute is fine.** Every step works on the existing per-second feature tables, with LightGBM on CPU.
Features for all 96 exist: the pilot's locally, and the unseen patients' in the notebook 1 Kaggle output.

## Refined design

**Per-patient part: a fingerprint, not a seizure model.** Every patient has 50-100+ h of non-seizure recording.
That is where per-patient data is rich and needs no labels.
- The fingerprint uses the first 24 h of a patient's recording, which is label-free and causal.
- It holds medians and spreads of the 22 per-second signals, split into resting and active periods (motion level as
  the proxy):
  - heart rate and its variability;
  - EEG band powers and line length;
  - EMG;
  - motion.

**Experts.**
1. The pooled detector (`all`) is always included as a fallback.
2. Neighbourhood experts: for each training patient with at least 5 seizures (27), one expert trained on that patient
   plus its k nearest patients by fingerprint, so each expert sees enough seizures. Clustering is the simpler variant.
3. A boosting form of the merge: each expert learns a correction on top of the pooled model's score for its
   neighbourhood, rather than a model from scratch.

**Routing and merge for a new patient.**
- Compute the fingerprint from the new patient's first 24 h.
- Turn similarity to each expert's neighbourhood into weights: a softmax with temperature fixed in advance.
- Final score = pooled score + weighted expert corrections.
- k, temperature, the fingerprint window and the distance measure are all fixed before testing.

**Three deployment modes, reported separately.**
- **Zero-shot:** fingerprint only.
- **Clinical prior:** the patient's known epilepsy lobe from the clinical workup (70 of 96 training patients have a
  single lobe label).
- **Few-shot:** after the patient's first 1-2 seizures, route by seizure similarity (as Cao et al. do) and score
  only the later seizures.

## Version 2 (user, 4 Dec): a network whose units are experts

**The proposal.** Build a neural network whose neurons are experts. Training learns:
- the weight of each expert;
- how the network routes each input to one or more experts;
- a final activation, either an existing one or a new one derived mathematically.

**It exists, and it is trainable.** The idea has a name: a *mixture of experts*.
- **One layer of experts with a learned gate:** Jacobs, Jordan, Nowlan and Hinton (1991).
- **A tree or network of gates with experts at the leaves:** the hierarchical mixture of experts (Jordan & Jacobs 1994).
- **Layers of experts, each layer with its own gate:** the deep mixture of experts ([Eigen, Ranzato & Sutskever 2013](https://arxiv.org/pdf/1312.4314v1)). It was shown only to depth 2, on MNIST.
- **Routing each input to only the top-k experts:** sparse gating ([Shazeer et al. 2017](https://ar5iv.labs.arxiv.org/html/1701.06538)).

The same scan found no wearable seizure detector with explicit gated experts. The multimodal work uses fixed late
fusion, early fusion or attention-style fusion, for example
[arXiv 2403.13066](https://arxiv.org/pdf/2403.13066) and
[medRxiv 2026](https://www.medrxiv.org/content/10.64898/2026.07.20.26358450v1.full).

### What it would look like here: a two-level gated expert network

```
input at second t: 66 context features (22 signals: EEG, heart rate, EMG, motion)  +  patient fingerprint f
        |                                                            |
        v                                                            v
  moment gate  g_M(x_t)  (small MLP on ~10 state features:     patient gate  g_P(f)  (kernel on fingerprint,
  motion level, rest/active, signal quality, HR trend)          1-2 parameters: there are only ~77 training
        |                                                       patients per fold to learn it from)
        v                                                            v
  modality experts: EEG | heart rate | EMG | motion | all      neighbourhood experts: 4-6 patient clusters
        \______________________________  ______________________________/
                                       \/
            merge: weighted pool of expert scores (formula below), plus a patient offset b(f)
                                       |
                              sigmoid -> probability -> event rule (8 of 10 s) -> alarm
```

- **The two gates answer different questions.** The patient gate asks who this person resembles; it is slow and
  constant per patient. The moment gate asks which signal to trust right now. The moment gate is what the stage-4
  result points to: `hybrid2` helped frontal hyperkinetic seizures and hurt temporal ones, so no single fixed weighting
  is right for every seizure.
- **Size follows the data.** The patient gate has almost nothing to learn from (96 patients), so it must be a fixed
  formula with one or two parameters, not a network. The moment gate sees millions of seconds but only about 700
  seizures: one hidden layer, about 16 units.

### The maths of the merge, and why a new final activation would not help

**A final activation changes nothing on its own.** Event sensitivity at k false alarms per 24 h depends only on how
the scores are *ordered*: the threshold is the (k+1)-th highest false score. Any increasing function applied to one
combined score (sigmoid, tanh, a new one) leaves that order, and therefore the result, unchanged.

Three things do change the order, and that is where the maths belongs:
- (a) how the experts are combined;
- (b) the patient offset, since one threshold is shared by all patients;
- (c) the training loss.

**(a) Combination: one learned parameter covers the known rules.** Notation:
- s_k is expert k's probability for second t, and z_k = logit(s_k);
- g_k are the gate weights, with sum 1;
- r is the learned order of the mean.

| Rule | Formula | Behaviour |
| --- | --- | --- |
| Linear pool (classic mixture of experts) | p = sum_k g_k s_k | Law of total probability, with g_k = P(regime k \| input). Balanced. |
| Log pool / product of experts | logit p = sum_k g_k z_k | An expert can veto: one confident "no" pulls the result down. Fewer false alarms. |
| Max / noisy-OR | p = max_k s_k, or 1 - prod_k (1 - s_k)^g_k | Any confident expert fires. More seizures caught, more false alarms. |
| **Generalised mean (proposed merge)** | z = (1/tau) log sum_k g_k exp(tau z_k) | tau -> 0: log pool (gated mean of logits); tau = 1: linear pool of odds; tau -> +inf: max; tau -> -inf: min (all must agree). The power mean p = (sum_k g_k s_k^r)^(1/r) on probabilities is the same idea, with r = 1 the linear pool. |

Stage-4 data shows why the order should be learned. The max of percentiles (`hybrid2`, tau -> +inf) gained +0.025
at 24 / 24 h and lost 0.034 at 6 / 24 h. A learned tau can sit between averaging and max.

Generalised means are not new mathematics: GeM pooling is used in vision, and a 2026 preprint reports that orders
between geometric and linear help most when merging distributions
([arXiv 2603.04204](https://arxiv.org/html/2603.04204)). The novelty would be using a gated, learned-order pool to
fuse wearable seizure experts.

**(b) Patient offset.** z_final = z - b(f), where b(f) is the patient's typical score level, estimated without
labels from the fingerprint period. It changes the order across patients, so that alarms are not dominated by a few
"noisy" patients. This is close to Idea B in notebook 2.

**(c) Loss.** The tests reward sensitivity at a fixed false-alarm rate, not accuracy. Add a top-push term to the
usual cross-entropy. It penalises each seizure whose highest score falls below a soft version of the
(1 - alpha) quantile of non-seizure scores:

L_push = mean over seizures of softplus(q_alpha(non-seizure scores) - max score inside the seizure window)

This is a differentiable stand-in for "caught at k false alarms per 24 h". It belongs to the family of partial-AUC
and top-push losses. I have not checked whether it has been used for event-level seizure detection.

A load-balancing term on the gate (Shazeer et al. 2017) stops the network from sending everything to one expert.

### How to train it without fooling ourselves

- **If the experts are LightGBM models** (not differentiable), train in stages with nested cross-validation:
  1. Inside each outer training fold, make out-of-fold expert predictions for every training patient.
  2. Fit the gates, tau and b on those predictions.
  3. Refit the experts on the whole outer training fold.
  4. Score the outer held-out patients.

  If the gate saw experts' predictions on the patients they were trained on, it would learn to trust whichever expert
  memorised its patients, which is leakage.
- **If the experts are small neural networks** (on the 66 features, or raw-signal encoders at the GPU stage), the
  whole network trains end to end. The staged version comes first, on CPU; end to end comes only if the staged
  version shows a gain.
- **Ablations, each against the pooled `all` detector at 6 and 24 / 24 h:**
  - uniform weights (no gate);
  - no patient gate;
  - no moment gate;
  - tau fixed at the log pool, the linear pool and max;
  - no push term.

## Kill test first (cheap, CPU, before building anything)

**Premise:** training on patients who resemble the new patient beats training on the same amount of data from
patients who do not.

For each held-out patient, in cross-validation on the 96 training patients, train the existing LightGBM detector on:
- (i) its k most similar training patients;
- (ii) k random training patients;
- (iii) its k least similar training patients.

All three sets are matched on total seizure count, so that "more seizures" cannot explain a difference.

Bar, to be fixed in a spec: event sensitivity at 24 / 24 h, nearest minus random >= +0.05 with a
patient-bootstrap lower bound > 0, and nearest above farthest. If it fails, zero-shot routing is dropped. Few-shot
routing can still be tested on its own premise.

An alternative premise test is a transfer matrix over the 27 patients with at least 5 seizures: train on patient i,
test on patient j, then check whether fingerprint similarity correlates with transfer, using a Mantel test with a
patient permutation.

**Order.** Run notebook 2 first. Idea B is the simplest label-free personalisation (each signal against the
patient's own past); if it fails, that is a warning for zero-shot routing.

**Protocol.** The tests are fixed in [STAGE5_SPEC.md](STAGE5_SPEC.md) (C1 premise, C2 gated expert network).
