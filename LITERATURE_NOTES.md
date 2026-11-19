# Literature points used in stage 2

Collected from the two research reports made for this project (17 Nov 2026) and the 17 Nov proposals
document. Each row says which stage-2 test it informs. Numbers are as reported by the cited source.

## SeizeIT2 itself

| Point | Source | Informs |
| --- | --- | --- |
| 125 patients, 5 centres, 2-channel behind-the-ear EEG + ECG + EMG + motion; scalp video-EEG used for labels is not released | [Bhagubai et al., Sci Data 2025](https://www.nature.com/articles/s41597-025-05580-x), [arXiv](https://arxiv.org/abs/2502.01224) | all |
| Official baselines: SVM 71.1% sensitivity at 11.0 false alarms per hour; ChronoNet 84.2% at 100.5 per hour | same | T1-T3 scale of the detection problem |
| Clinical validation (192 adults): sensitivity 0.71 for seizures with a visible ictal EEG pattern vs 0.02 without; 0.47 temporal vs 0.06 frontal onset | [Swinnen et al., Epilepsia Open 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13238671/) | T3 (seizures the EEG cannot see) |
| Same study: algorithm alone 73% sensitivity; after expert review 31%, precision 0.83 | same | T2 (value of false-alarm filtering) |
| Wearable EEG sensitivity 52% in hospital vs 23% at home | [Macea et al., Epilepsia 2023](https://cureepilepsy.org/news/in-hospital-and-home-based-long-term-monitoring-of-focal-epilepsy-with-a-wearable-electroencephalography-device-diagnostic-yield-and-user-experience) | context |
| Tonic-clonic seizures: EEG + EMG + accelerometer fusion 90.9% sensitivity at 0.1 false positives per 24 h | [Zhang et al. 2024](https://arxiv.org/abs/2403.13066) | T1 (motor seizures carry a strong motion footprint) |
| Only published prediction paper on SeizeIT2 reports 83.1% sensitivity at 0.38 false predictions per hour with no chance or surrogate control | [FedCareX, Sensors 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667505) | T6 (what an uncontrolled protocol reports) |
| Frozen EEG foundation models on SeizeIT2 detection mostly match a randomly initialised network | [NeuroAtlas, arXiv 2605.14698](https://arxiv.org/html/2605.14698) | context for P5 baselines |
| Automatic correction of video-EEG labels on wearable EEG already exists | [Zhang et al. 2022](https://pubmed.ncbi.nlm.nih.gov/35158349/) | T3 (the EEG-silent idea must add more than label cleaning) |

## Postictal and multimodal signatures

| Point | Source | Informs |
| --- | --- | --- |
| Wearable seizure signatures (heart rate, skin conductance) persist long after tonic-clonic onset and were only partly used by detectors | [Halimeh et al. 2023](https://pubmed.ncbi.nlm.nih.gov/37336056/) | T1, T2 |
| End-to-end event learning instead of hand-made post-processing (EventNet) | [Seeuws, De Vos, Bertrand](https://arxiv.org/abs/2209.11007) | T2 reference must be fair |
| 4-state HMMs (interictal, pre-ictal, ictal, postictal) and coupled HMMs exist for scalp and intracranial EEG | [review](https://arxiv.org/pdf/2012.06104), [Craley et al.](https://arxiv.org/abs/1808.03630) | P1 novelty, not a test |

## Prediction methodology

| Point | Source | Informs |
| --- | --- | --- |
| Fake seizures decoupled from biology are "predicted" above chance because of slow drift and temporal proximity of windows | [West et al., J Neural Eng 2023](https://iopscience.iop.org/article/10.1088/1741-2552/acae09) | T6 fake-seizure and label-shift controls |
| Same pipeline: 50 of 56 patients beat surrogates when scored by samples, 6 of 46 when scored by alarms | [Andrade et al., Front Neurosci 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11284155/) | T6 alarm view |
| Changing only the alarm post-processing moved sensitivity from 0.24 to 0.49 | [Batista et al., Sci Rep 2024](https://doi.org/10.1038/s41598-023-50609-z) | T2, T6 (post-processing fixed in advance) |
| Wristband forecasting (heart rate, skin conductance, motion) beat chance in 43.5% of patients (30 of 69) | Meisel et al., Epilepsia 2020 (cited in the 17 Nov research report) | T4 expectations |
| Seizure clustering modelled as a self-exciting process on diaries, with patient-level covariates | [Kanaster et al. 2026](https://arxiv.org/abs/2605.22038) | T4, T5 (clustering is the reference to beat) |
| Cycle-based forecasting needs months of data and clock time; SeizeIT2 has neither | [Proix et al. 2021](https://escholarship.org/content/qt4x778199/qt4x778199.pdf) | rules out cycle features |
| Risk-controlling calibration (Learn then Test) already caps prediction false-alarm rates | [Segal et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10543660/) | P5 framing |

## Evaluation and leakage

| Point | Source | Informs |
| --- | --- | --- |
| Blind SzCORE challenge: best event F1 32% (v2 of the report; v1 said 43%) against 80-89% self-reported | [Dan et al., arXiv 2505.18191v2](https://arxiv.org/html/2505.18191v2) | T7 (gap between reported and blind performance) |
| Random window splitting on CHB-MIT leaks information between train and test | Ali et al., R Soc Open Sci 2024 (cited in the handoff) | T7 |
| Abdelhameed & Bayoumi report 98.79% on CHB-MIT with normalisation before the split and segment-wise folds | [Front Comput Neurosci 2021](https://doi.org/10.3389/fncom.2021.650050) | P4 |
| Subject and dataset identity are decodable from EEG embeddings at or near ceiling | arXiv 2607.24519 (cited in the handoff) | T6 identity probe |
