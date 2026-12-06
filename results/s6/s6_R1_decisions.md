# Stage 6, Researcher 1: GO/NO-GO report

96 training patients, held-out-patient folds, seed 20261118. stage6-R1 2026-12-05. Runtime 113 min, peak RAM 3.4 GB. Fingerprint(all) `0e6abc5f8523c7ae`.

| Idea | Decision (pre-registered rule) | Criteria |
| --- | --- | --- |
| Idea 1 | **CONDITIONAL GO** | gate=True, C1=False, C2=True, C3=True, C4=True |
| Idea 9 | **CONDITIONAL GO** | G9=True, R=False, M=True |
| Idea 3 | **GO** | c=0.7003841229193342, ci_lower=0.5680329951274824, p_perm=0.001996007984031936 |
| Idea 7 | **GO** | any_pair_passes=True |
| Idea 2 | **GO** | a=True, a_and_b=True, all_reversal_below_0_05=False |

## Idea 1: planted gate (E5)

| Scenario | EVT true-rate compliance by k | B2 |
| --- | --- | --- |
| poisson_xi+0.1 | 0.29: 0.90, 1.0: 0.91, 6.0: 0.92, 24.0: 0.92 | 0.29: 0.10, 1.0: 0.36, 6.0: 0.46, 24.0: 0.53 |
| poisson_xi-0.1 | 0.29: 0.94, 1.0: 0.94, 6.0: 0.96, 24.0: 0.95 | 0.29: 0.20, 1.0: 0.48, 6.0: 0.47, 24.0: 0.53 |
| bursty_xi+0.1 | 0.29: 0.85, 1.0: 0.85, 6.0: 0.79, 24.0: 0.69 | 0.29: 0.07, 1.0: 0.33, 6.0: 0.42, 24.0: 0.50 |

Gate pass: **True** {'evt_nominal': True, 'b2_fails_low_k': True}

## Idea 1: compliance and sensitivity (detector all, T_c = 24 h)

Patients with < 48 h of wear (not evaluable): 17.

| Method | k=0.29: comp raw / count / Se_pw | k=1.0: comp raw / count / Se_pw | k=2.0: comp raw / count / Se_pw | k=6.0: comp raw / count / Se_pw | k=24.0: comp raw / count / Se_pw |
| --- | --- | --- | --- | --- | --- |
| EVT@0.1 | 0.89 / 0.96 / 0.17 | 0.95 / 0.99 / 0.30 | 0.96 / 0.99 / 0.40 | 0.84 / 0.95 / 0.57 | 0.58 / 0.65 / 0.76 |
| EVT+online@0.1 | 0.90 / 0.97 / 0.16 | 0.92 / 1.00 / 0.32 | 0.87 / 1.00 / 0.40 | 0.76 / 1.00 / 0.60 | 0.53 / 0.92 / 0.70 |
| EVT@0.2 | 0.85 / 0.95 / 0.21 | 0.94 / 0.99 / 0.32 | 0.94 / 0.96 / 0.41 | 0.78 / 0.90 / 0.57 | 0.51 / 0.62 / 0.76 |
| EVT+online@0.2 | 0.89 / 0.96 / 0.19 | 0.91 / 1.00 / 0.33 | 0.86 / 1.00 / 0.43 | 0.73 / 0.96 / 0.61 | 0.49 / 0.95 / 0.69 |
| B0 | 0.72 / 0.90 / 0.30 | 0.68 / 0.90 / 0.40 | 0.71 / 0.86 / 0.48 | 0.67 / 0.82 / 0.64 | 0.62 / 0.76 / 0.75 |
| B1s | 0.95 / 0.96 / 0.05 | 0.91 / 0.91 / 0.09 | 0.90 / 0.90 / 0.15 | 0.82 / 0.85 / 0.39 | 0.65 / 0.72 / 0.68 |
| B2 | 0.15 / 0.33 / 0.54 | 0.35 / 0.52 / 0.54 | 0.37 / 0.52 / 0.59 | 0.38 / 0.52 / 0.67 | 0.37 / 0.49 / 0.79 |
| B3 | 0.52 / 0.66 / 0.36 | 0.66 / 0.77 / 0.36 | 0.77 / 0.94 / 0.36 | 0.95 / 0.97 / 0.36 | 1.00 / 1.00 / 0.36 |
| B4@0.1 | 0.99 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 | 1.00 / 1.00 / 0.00 |
| B4@0.2 | 0.99 / 1.00 / 0.00 | 0.94 / 0.99 / 0.27 | 0.92 / 0.96 / 0.36 | 0.95 / 0.96 / 0.44 | 0.91 / 0.92 / 0.68 |
| B5 | 1.00 / 1.00 / 0.36 | 1.00 / 1.00 / 0.47 | 1.00 / 1.00 / 0.52 | 1.00 / 1.00 / 0.65 | 1.00 / 1.00 / 0.76 |

EVT@0.1 minus B0 (raw compliance; patient-bootstrap 95 % interval): k=0.29: +0.16 (+0.063 to +0.253); k=1.0: +0.27 (+0.165 to +0.354); k=2.0: +0.25 (+0.139 to +0.367); k=6.0: +0.16 (+0.025 to +0.291); k=24.0: -0.04 (-0.190 to +0.114)

EVT@0.1 minus B3 (patient-weighted sensitivity): k=0.29: -0.191 (-0.276 to -0.110); k=1.0: -0.068 (-0.131 to -0.009); k=2.0: +0.036 (-0.037 to +0.113); k=6.0: +0.206 (+0.127 to +0.290); k=24.0: +0.396 (+0.300 to +0.491)

Rate calibration (KS p of predictive p-values): k=0.29: 0.430, k=1.0: 0.000, k=2.0: 0.000, k=6.0: 0.000, k=24.0: 0.000

E1 burden under B0 (held-out pooled cutoff), detector all: k=0.29: over budget 0.25, median 0.0, p90 0.9, max 8.2; k=1.0: over budget 0.31, median 0.6, p90 2.9, max 20.0; k=2.0: over budget 0.31, median 1.1, p90 6.0, max 32.3; k=6.0: over budget 0.31, median 3.9, p90 19.0, max 58.3; k=24.0: over budget 0.34, median 17.9, p90 57.0, max 158.4

## Idea 9

Rules: G9: median per-patient extremal index of false alarms (k = 24, B0 cutoff) <= 0.80 (false alarms cluster). R: a refractory post-processor (PP4 or PP5) gains >= +0.03 pooled sensitivity over PP0 at matched k (6 or 24), lower bound > 0. M: the post-processor ranked first by sensitivity at the fixed 0.5 threshold differs from the one ranked first at matched k = 24, and the fixed-threshold false-alarm rates span >= 2-fold. GO: G9 and R. CONDITIONAL GO (as a section of Idea 1, not a paper): M. Otherwise NO-GO.

```
{
 "extremal_index": {
  "6.0": {
   "median": 0.7886594560661602,
   "q25": 0.6383587702944243,
   "q75": 0.9599868329051372,
   "n_patients": 73,
   "per_patient": {
    "sub-001": NaN,
    "sub-002": 0.8515582166653867,
    "sub-003": NaN,
    "sub-004": NaN,
    "sub-005": 0.41274829189561263,
    "sub-006": 0.9163042406896039,
    "sub-007": 1.0,
    "sub-008": 0.7886594560661602,
    "sub-009": 0.38325041021226586,
    "sub-010": 0.7996350630712684,
    "sub-011": 0.5886199173666642,
    "sub-012": NaN,
    "sub-013": 0.7400223298324224,
    "sub-014": 0.9840388257009228,
    "sub-015": NaN,
    "sub-016": 0.9853625787705024,
    "sub-017": 0.7995394842975008,
    "sub-018": 0.7323062159056615,
    "sub-019": 0.8555727098818825,
    "sub-020": NaN,
    "sub-021": 0.5261446237713757,
    "sub-022": 0.6533796939104797,
    "sub-023": 0.7567021902408739,
    "sub-024": 0.6383587702944243,
    "sub-025": 0.5137631769180568,
    "sub-026": NaN,
    "sub-027": 1.0,
    "sub-028": 1.0,
    "sub-029": 0.9200769162712066,
    "sub-030": 0.7332796584631874,
    "sub-031": 0.6611146126512549,
    "sub-032": 0.78961568867109,
    "sub-033": 0.7214862386751588,
    "sub-034": 0.7565941557981286,
    "sub-035": 1.0,
    "sub-036": 0.9823669345859245,
    "sub-037": 0.8249459466968364,
    "sub-038": 0.9338574680284684,
    "sub-039": 0.8136756295302446,
    "sub-040": NaN,
    "sub-041": NaN,
    "sub-042": 0.48043864740154685,
    "sub-043": 0.20154133712100467,
    "sub-044": 0.300381693041332,
    "sub-045": NaN,
    "sub-046": 0.738468480018503,
    "sub-047": 0.4682224530184861,
    "sub-048": 0.7398264844891518,
    "sub-049": NaN,
    "sub-050": 0.7071395570658532,
    "sub-051": NaN,
    "sub-052": 1.0,
    "sub-053": 0.989553438750784,
    "sub-054": 0.8973028794048514,
    "sub-055": 0.8642662040252018,
    "sub-056": NaN,
    "sub-057": NaN,
    "sub-058": 1.0,
    "sub-059": 0.9019726431757704,
    "sub-060": 1.0,
    "sub-061": 1.0,
    "sub-062": 1.0,
    "sub-063": 0.5337409336619864,
    "sub-064": NaN,
    "sub-065": 0.9339748985647873,
    "sub-066": NaN,
    "sub-067": NaN,
    "sub-068": 0.9880665288908197,
    "sub-069": 1.0,
    "sub-070": 0.7372923917686226,
    "sub-071": 0.6220707051297395,
    "sub-072": 0.7512608192629607,
    "sub-073": 0.9578113587016136,
    "sub-074": 0.969559351672544,
    "sub-075": 0.9325463190449267,
    "sub-076": 1.0,
    "sub-077": 0.9007511212306363,
    "sub-078": 0.6680883015701691,
    "sub-079": 0.7692781957379818,
    "sub-080": 0.5227959931734197,
    "sub-081": 0.5940571506748042,
    "sub-082": 0.691567712763102,
    "sub-083": 0.9694236585074034,
    "sub-084": NaN,
    "sub-085": 0.5016472726793778,
    "sub-086": 0.9599868329051372,
    "sub-087": NaN,
    "sub-088": 0.6455631742136442,
    "sub-089": NaN,
    "sub-090": NaN,
    "sub-091": NaN,
    "sub-092": 0.465713124145161,
    "sub-093": 0.6375736823706284,
    "sub-094": NaN,
    "sub-095": 0.5564523709843836,
    "sub-096": 0.4387230746387882
   }
  },
  "24.0": {
   "median": 0.790939861754539,
   "q25": 0.6691132974836023,
   "q75": 0.9380364963346588,
   "n_patients": 90,
   "per_patient": {
    "sub-001": 1.0,
    "sub-002": 0.7722464177947287,
    "sub-003": 1.0,
    "sub-004": 1.0,
    "sub-005": 0.6648572008385811,
    "sub-006": 0.7835568135080531,
    "sub-007": 0.8376551762264368,
    "sub-008": 0.5817157391998901,
    "sub-009": 0.6818815874186657,
    "sub-010": 0.8723691275613011,
    "sub-011": 0.5085481247603034,
    "sub-012": NaN,
    "sub-013": 1.0,
    "sub-014": 0.7444118521989721,
    "sub-015": 0.736584369909593,
    "sub-016": 0.7400764526369913,
    "sub-017": 0.7137846214416623,
    "sub-018": 0.3167468172204831,
    "sub-019": 0.7149536161054838,
    "sub-020": NaN,
    "sub-021": 0.2702822209302788,
    "sub-022": 0.83138102358173,
    "sub-023": 0.3753935503905777,
    "sub-024": 0.713682574585516,
    "sub-025": 0.8171039480108804,
    "sub-026": 1.0,
    "sub-027": 1.0,
    "sub-028": 0.8786383658138852,
    "sub-029": 0.7033501579258153,
    "sub-030": 0.9014723367191755,
    "sub-031": 0.5317079402782277,
    "sub-032": 0.9058399209493956,
    "sub-033": 0.6930731356561789,
    "sub-034": 0.6499547410569476,
    "sub-035": 0.9388717793032075,
    "sub-036": 0.9998500714724791,
    "sub-037": 0.8789007959443185,
    "sub-038": 0.6982435730366543,
    "sub-039": 0.963816304187769,
    "sub-040": 1.0,
    "sub-041": NaN,
    "sub-042": 0.8141137162996224,
    "sub-043": 0.14271231536117837,
    "sub-044": 0.39791814446812573,
    "sub-045": 0.6448174391093037,
    "sub-046": 0.7882852156799268,
    "sub-047": 0.6323854341030449,
    "sub-048": 0.507887182518847,
    "sub-049": NaN,
    "sub-050": 0.5369517227700574,
    "sub-051": NaN,
    "sub-052": 0.9148906673431006,
    "sub-053": 0.7060407574612265,
    "sub-054": 0.9355306474290125,
    "sub-055": 0.7935945078291512,
    "sub-056": 1.0,
    "sub-057": 0.932676981135784,
    "sub-058": 0.7169956835150847,
    "sub-059": 1.0,
    "sub-060": 1.0,
    "sub-061": 0.8666377472028672,
    "sub-062": 0.9038335099215659,
    "sub-063": 0.45939809498887696,
    "sub-064": 1.0,
    "sub-065": 0.9405128923607082,
    "sub-066": 1.0,
    "sub-067": 0.8810176465075653,
    "sub-068": 0.7151445109571941,
    "sub-069": 0.7991887190839654,
    "sub-070": 0.8879540496504585,
    "sub-071": 0.45546641546596933,
    "sub-072": 0.9212075528155645,
    "sub-073": 0.8771394078637598,
    "sub-074": 0.8493019843965848,
    "sub-075": 0.6991332803548076,
    "sub-076": 1.0,
    "sub-077": 0.7336436490422007,
    "sub-078": 0.6637494466967442,
    "sub-079": 0.7999977370413556,
    "sub-080": 0.5538456057755093,
    "sub-081": 1.0,
    "sub-082": 0.7079621062930449,
    "sub-083": 0.5497688533205509,
    "sub-084": 1.0,
    "sub-085": 0.4548258610965244,
    "sub-086": 0.7588590664953768,
    "sub-087": 1.0,
    "sub-088": 1.0,
    "sub-089": 0.9427130557068386,
    "sub-090": 1.0,
    "sub-091": NaN,
    "sub-0
... (truncated; full values in the JSON)
```

## Idea 3

Rules: Outcome: realised sensitivity under EVT (all, k = 24, delta 0.1) for patients with >= 2 evaluation seizures. Model: ridge on 5 pre-specified label-free day-1 predictors (log rate, log GPD scale, median heart rate, median delta power, active share), leave-one-patient-out. GO (as a secondary aim of Idea 1): c-index >= 0.65 and bootstrap lower bound > 0.50. CONDITIONAL GO: c >= 0.58 and permutation p < 0.10. Otherwise NO-GO.

```
{
 "n_patients": 44,
 "c_index": 0.7003841229193342,
 "ci": [
  0.5680329951274824,
  0.8200224585380834
 ],
 "p_perm": 0.001996007984031936,
 "single_predictor_c": {
  "log_rate": 0.7387964148527529,
  "log_excess_mean": 0.5966709346991037,
  "hr_median": 0.38412291933418696,
  "delta_median": 0.5108834827144686,
  "active_share": 0.08962868117797695
 },
 "outcome_mean": 0.6915216542960445,
 "decision": {
  "decision": "GO",
  "criteria": {
   "c": 0.7003841229193342,
   "ci_lower": 0.5680329951274824,
   "p_perm": 0.001996007984031936
  }
 }
}
```

## Idea 7

Rules: GO (as an optional section): for some detector pair (ecg-eeg, all-eeg, all-ecg) the paired median latency differs by >= 5 s with a bootstrap interval excluding 0 at both k = 6 and k = 24, or the share detected within 30 s of onset differs by >= 0.05 with interval excluding 0. Otherwise NO-GO as a standalone contribution (descriptive only).

```
{
 "frontier": {
  "6.0": {
   "eeg": {
    "0": 0.11965811965811966,
    "10": 0.21082621082621084,
    "20": 0.2792022792022792,
    "30": 0.31339031339031337,
    "60": 0.3433048433048433,
    "120": 0.35185185185185186,
    "detected": 0.3547008547008547,
    "median_latency": 8.0
   },
   "ecg": {
    "0": 0.15384615384615385,
    "10": 0.2022792022792023,
    "20": 0.2777777777777778,
    "30": 0.3262108262108262,
    "60": 0.3561253561253561,
    "120": 0.37037037037037035,
    "detected": 0.37749287749287747,
    "median_latency": 9.0
   },
   "all": {
    "0": 0.20512820512820512,
    "10": 0.33048433048433046,
    "20": 0.39316239316239315,
    "30": 0.42592592592592593,
    "60": 0.4515669515669516,
    "120": 0.45726495726495725,
    "detected": 0.4601139601139601,
    "median_latency": 5.0
   }
  },
  "24.0": {
   "eeg": {
    "0": 0.19230769230769232,
    "10": 0.3262108262108262,
    "20": 0.42450142450142453,
    "30": 0.4672364672364672,
    "60": 0.5113960113960114,
    "120": 0.5256410256410257,
    "detected": 0.5299145299145299,
    "median_latency": 7.0
   },
   "ecg": {
    "0": 0.2037037037037037,
    "10": 0.28347578347578345,
    "20": 0.4031339031339031,
    "30": 0.46438746438746437,
    "60": 0.5242165242165242,
    "120": 0.5398860398860399,
    "detected": 0.5470085470085471,
    "median_latency": 10.0
   },
   "all": {
    "0": 0.28347578347578345,
    "10": 0.47293447293447294,
    "20": 0.5626780626780626,
    "30": 0.6054131054131054,
    "60": 0.6467236467236467,
    "120": 0.6552706552706553,
    "detected": 0.6581196581196581,
    "median_latency": 5.0
   }
  }
 },
 "paired": {
  "6.0": {
   "ecg-eeg": {
    "median_paired_diff_s": 2.0,
    "ci": [
     -1.0,
     6.0
    ],
    "within30_diff": 0.01282051282051283,
    "within30_ci": [
     -0.09603794326241137,
     0.11867084219510143
    ],
    "n_codetected": 145
   },
   "all-eeg": {
    "median_paired_diff_s": -1.0,
    "ci": [
     -2.0,
     0.0
    ],
    "within30_diff": 0.11253561253561256,
    "within30_ci": [
     0.05506442731277531,
     0.15819412266796729
    ],
    "n_codetected": 214
   },
   "all-ecg": {
    "median_paired_diff_s": -3.0,
    "ci": [
     -5.0,
     0.0
    ],
    "within30_diff": 0.09971509971509973,
    "within30_ci": [
     0.013851063469238525,
     0.18699076625185582
    ],
    "n_codetected": 206
   }
  },
  "24.0": {
   "ecg-eeg": {
    "median_paired_diff_s": 2.0,
    "ci": [
     -0.5,
     8.012499999999932
    ],
    "within30_diff": -0.0028490028490028574,
    "within30_ci": [
     -0.11597420363494237,
     0.08752479315888531
    ],
    "n_codetected": 254
   },
   "all-eeg": {
    "median_paired_diff_s": -1.0,
    "ci": [
     -2.0,
     0.0
    ],
    "within30_diff": 0.13817663817663822,
    "within30_ci": [
     0.07440813953488372,
     0.18783616380879303
    ],
    "n_codetected": 338
   },
   "all-ecg": {
    "median_paired_diff_s": -3.0,
    "ci": [
     -6.0,
     -1.0
    ],
    "within30_diff": 0.14102564102564108,
    "within30_ci": [
     0.06143570311560207,
     0.23358921309838052
    ],
    "n_codetected": 329
   }
  }
 },
 "decision": {
  "decision": "GO",
  "criteria": {
   "any_pair_passes": true
  }
 }
}
```

## Idea 2

Rules: a: for at least one pre-registered comparison, the probability that a random 25-patient cohort reverses the sign found on all 96 is >= 0.20. b: for that comparison the between-cohort SD is >= 2x the larger of the between-seed and between-split SDs. GO: a and b. CONDITIONAL GO: a only. NO-GO: every reversal probability < 0.05. Otherwise CONDITIONAL GO.

```
{
 "full96": {
  "H1 (stage 4): heart rate vs EEG at 6/24 h": 0.008547008547008572,
  "M1 (stage 3): multimodal gain at 24/24 h": 0.12678062678062685,
  "all vs heart rate at 24/24 h": 0.10398860398860399,
  "multimodal gain at 6/24 h": 0.09116809116809116
 },
 "cohort_sizes": {
  "random25": 25,
  "random48": 48
 },
 "cohorts": {
  "random25": {
   "H1 (stage 4): heart rate vs EEG at 6/24 h": {
    "reversal_p": 0.582,
    "sd": 0.08387575016398367,
    "q05": -0.16196555217831812,
    "q95": 0.11351965601965602
   },
   "M1 (stage 3): multimodal gain at 24/24 h": {
    "reversal_p": 0.029,
    "sd": 0.05289187021402752,
    "q05": 0.01639213451125683,
    "q95": 0.18868584245942732
   },
   "all vs heart rate at 24/24 h": {
    "reversal_p": 0.112,
    "sd": 0.09134773755324985,
    "q05": -0.02104493971501647,
    "q95": 0.2766273435854223
   },
   "multimodal gain at 6/24 h": {
    "reversal_p": 0.026,
    "sd": 0.0421067290856296,
    "q05": 0.018747079439252325,
    "q95": 0.1568767507002801
   }
  },
  "random48": {
   "H1 (stage 4): heart rate vs EEG at 6/24 h": {
    "reversal_p": 0.425,
    "sd": 0.05327543879026099,
    "q05": -0.08749161261462757,
    "q95": 0.08198649951783989
   },
   "M1 (stage 3): multimodal gain at 24/24 h": {
    "reversal_p": 0.0,
    "sd": 0.02898905273694493,
    "q05": 0.07027316293929715,
    "q95": 0.16274289851445323
   },
   "all vs heart rate at 24/24 h": {
    "reversal_p": 0.023,
    "sd": 0.05486492221262718,
    "q05": 0.014398301907006701,
    "q95": 0.19346541492929845
   },
   "multimodal gain at 6/24 h": {
    "reversal_p": 0.0,
    "sd": 0.0251846393803263,
    "q05": 0.05166966763578695,
    "q95": 0.13545146001874933
   }
  },
  "pilot25": {
   "H1 (stage 4): heart rate vs EEG at 6/24 h": {
    "delta": 0.02105263157894738,
    "reversed": false,
    "n": 25
   },
   "M1 (stage 3): multimodal gain at 24/24 h": {
    "delta": 0.08421052631578951,
    "reversed": false,
    "n": 25
   },
   "all vs heart rate at 24/24 h": {
    "delta": 0.09473684210526317,
    "reversed": false,
    "n": 25
   },
   "multimodal gain at 6/24 h": {
    "delta": 0.02105263157894738,
    "reversed": false,
    "n": 25
   }
  },
  "top25_density": {
   "H1 (stage 4): heart rate vs EEG at 6/24 h": {
    "delta": 0.01953125,
    "reversed": false,
    "n": 25
   },
   "M1 (stage 3): multimodal gain at 24/24 h": {
    "delta": 0.115234375,
    "reversed": false,
    "n": 25
   },
   "all vs heart rate at 24/24 h": {
    "delta": 0.1171875,
    "reversed": false,
    "n": 25
   },
   "multimodal gain at 6/24 h": {
    "delta": 0.0703125,
    "reversed": false,
    "n": 25
   }
  },
  "top25_count": {
   "H1 (stage 4): heart rate vs EEG at 6/24 h": {
    "delta": 0.05223880597014924,
    "reversed": false,
    "n": 25
   },
   "M1 (stage 3): multimodal gain at 24/24 h": {
    "delta": 0.13432835820895517,
    "reversed": false,
    "n": 25
   },
   "all vs heart rate at 24/24 h": {
    "delta": 0.07835820895522383,
    "reversed": false,
    "n": 25
   },
   "multimodal gain at 6/24 h": {
    "delta": 0.09141791044776115,
    "reversed": false,
    "n": 25
   }
  },
  "bottom25_density": {
   "H1 (stage 4): heart rate vs EEG at 6/24 h": {
    "delta": -0.11111111111111116,
    "reversed": true,
    "n": 25
   },
   "M1 (stage 3): multimodal gain at 24/24 h": {
    "delta": 0.0,
    "reversed": true,
    "n": 25
   },
   "all vs heart rate at 24/24 h": {
    "delta": 0.2592592592592592,
    "reversed": false,
    "n": 25
   },
   "multimodal gain at 6/24 h": {
    "delta": 0.11111111111111105,
    "reversed": false,
    "n": 25
   }
  },
  "min3_seizures": {
   "H1 (stage 4): heart rate vs EEG at 6/24 h": {
    "delta": 0.026315789473684237,
    "reversed": false,
    "n": 55
   },
   "M1 (stage 3): multimodal gain at 24/24 h": {
    "delta": 0.11609907120743035,
    "reversed": false,
    "n": 55
   },
   "all vs heart rate at 24/24 h": {
    "delta": 0.07894736842105265,
    "reversed": false,
    "n": 55
   },
   "multimodal gain at 6/24 h": {
    "delta": 0.0851393188854489,
    "reversed": false,
    "n": 55
   }
  }
 },
 "seeds": {
  "H1 (stage 4): heart rate vs EEG at 6/24 h": {
   "values": [
    0.008547008547008572,
    0.03703703703703709,
    0.03276353276353278
   ],
   "sd": 0.015364377670810487
  },
  "M1 (stage 3): multimodal gain at 24/24 h": {
   "values": [
    0.12678062678062685,
    0.0854700854700855,
    0.10256410256410264
   ],
   "sd": 0.02075735327102983
  },
  "all vs heart rate at 24/24 h": {
   "values": [
    0.10398860398860399,
    0.07407407407407418,
    0.08119658119658124
   ],
   "sd": 0.015626289337041105
  },
  "multimodal gain at 6/24 h": {
   "values": [
    0.09116809116809116,
    0.09544159544159547,
    0.11823361823361822
   ],
   "sd": 0.014550383139643448
  }
 },
 "splits": {
  "H1 (stage 4): heart rate vs EEG at 6/24 h": {
   "values": [
    0.008547008547008572,
    0.024216524216524205,
    0.007122507122507116
   ],
   "sd": 0.009484797889571774
  },
  "M1 (stage 3): multimodal gain at 24/24 h": {
   "values": [
    0.12678062678062685,
    0.12250712250712259,
    0.07834757834757844
   ],
   "sd": 0.026814449959155735
  },
  "all vs heart rate at 24/24 h": {
   "values": [
    0.10398860398860399,
    0.0826210826210827,
    0.05555555555555558
   ],
   "sd": 0.024272322733394212
  },
  "multimodal gain at 6/24 h": {
   "values": [
    0.09116809116809116,
    0.09971509971509973,
    0.07692307692307693
   ],
   "sd": 0.011514107932556644
  }
 },
 "decision": {
  "decision": "GO",
  "criteria": {
   "a": true,
   "a_and_b": true,
   "all_reversal_below_0_05": false
  }
 }
}
```


Timing (min): fetch_and_build 32.16, idea1_planted 0.98, sample_and_cache 3.17, fit_all 16.65, fit_eeg 12.87, fit_ecg 5.2, fit_base 7.38, predict_all 20.08, predict_eeg 17.72, predict_ecg 15.06, score_base 11.4, u_all 4.95, idea1_cands_all 4.15, idea1_fit_all 1.12, idea1_cal_all 2.11, u_eeg 1.07, idea1_cands_eeg 1.17, idea1_fit_eeg 0.16, idea1_cal_eeg 0.18, u_ecg 1.05, idea1_cands_ecg 1.14, idea1_fit_ecg 0.16, idea1_cal_ecg 0.17, idea1 10.46, u_pp_fp30 1.11, u_pp_cum 1.27, idea9 4.33, idea3 0.58, idea7 0.11, idea2 74.07
