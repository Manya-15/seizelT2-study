# Stage 4, notebook 1: H1 and H2

25 patients (pilot25), 1117 h, 380 seizures. Commit 548bd8945a8dc3b80ceb488b4a252251e1c6254a. Bars fixed in STAGE4_SPEC.md.

| Test | Bar | Result | 95% interval | Verdict |
| --- | --- | --- | --- | --- |
| H1 heart rate vs EEG at 6 false / 24 h | >= +0.05, lower bound > 0 | 0.184 - 0.053 = +0.132 | 0.005 to 0.197 | **pass** |
| H2 hybrid2 vs all at 24 false / 24 h | >= +0.05, lower bound > 0 | 0.358 - 0.355 = +0.003 | -0.056 to 0.078 | fail |

Event sensitivity, all seizures:

| Detector | 6 / 24 h | 12 / 24 h | 24 / 24 h | 50 / 24 h |
| --- | --- | --- | --- | --- |
| eeg | 0.053 | 0.121 | 0.258 | 0.489 |
| ecg | 0.184 | 0.226 | 0.308 | 0.418 |
| all | 0.142 | 0.239 | 0.355 | 0.537 |
| SH | 0.089 | 0.187 | 0.361 | 0.518 |
| hybrid2 | 0.134 | 0.224 | 0.358 | 0.547 |
| hybrid3 | 0.176 | 0.247 | 0.355 | 0.518 |

At 24 false / 24 h by group:

| Group (seizures) | eeg | ecg | all | SH | hybrid2 | hybrid3 |
| --- | --- | --- | --- | --- | --- | --- |
| lobe:frontal (113) | 0.124 | 0.124 | 0.212 | 0.257 | 0.221 | 0.204 |
| lobe:other/unknown (190) | 0.305 | 0.432 | 0.374 | 0.453 | 0.400 | 0.421 |
| lobe:temporal (77) | 0.338 | 0.273 | 0.519 | 0.286 | 0.455 | 0.416 |
| motor:hyperkinetic (130) | 0.223 | 0.338 | 0.431 | 0.492 | 0.438 | 0.454 |
| motor:non-motor (184) | 0.255 | 0.261 | 0.277 | 0.223 | 0.239 | 0.217 |
| motor:other motor (10) | 0.600 | 0.600 | 0.600 | 0.600 | 0.700 | 0.700 |
| motor:unknown (56) | 0.286 | 0.339 | 0.393 | 0.464 | 0.500 | 0.518 |
| aware:FA (176) | 0.170 | 0.193 | 0.375 | 0.290 | 0.312 | 0.301 |
| aware:FIA (123) | 0.293 | 0.415 | 0.309 | 0.390 | 0.366 | 0.366 |
| vig:asleep (176) | 0.324 | 0.347 | 0.358 | 0.426 | 0.364 | 0.381 |
| vig:awake (150) | 0.187 | 0.360 | 0.347 | 0.353 | 0.340 | 0.340 |

H1 robustness: top-5 removed, at 6 / 24 h: ecg 0.235 vs eeg 0.084; leave-one-patient-out, ecg - eeg at 6 / 24 h ranges +0.105 to +0.151.

Per-second AUROC: eeg 0.732, ecg 0.676, all 0.823, SH 0.770, hybrid2 0.813, hybrid3 0.794. Runtime 12 min.
