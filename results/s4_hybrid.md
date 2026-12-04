# Stage 4, notebook 1: H1 and H2

71 patients (unseen71), 7598 h, 322 seizures. stage4-engine 2026-12-04. Bars fixed in STAGE4_SPEC.md.

| Test | Bar | Result | 95% interval | Verdict |
| --- | --- | --- | --- | --- |
| H1 heart rate vs EEG at 6 false / 24 h | >= +0.05, lower bound > 0 | 0.466 - 0.547 = -0.081 | -0.230 to 0.040 | fail |
| H2 hybrid2 vs all at 24 false / 24 h | >= +0.05, lower bound > 0 | 0.789 - 0.764 = +0.025 | -0.025 to 0.058 | fail |

Event sensitivity, all seizures:

| Detector | 6 / 24 h | 12 / 24 h | 24 / 24 h | 50 / 24 h |
| --- | --- | --- | --- | --- |
| eeg | 0.547 | 0.661 | 0.758 | 0.842 |
| ecg | 0.466 | 0.575 | 0.661 | 0.764 |
| all | 0.658 | 0.714 | 0.764 | 0.873 |
| SH | 0.301 | 0.413 | 0.540 | 0.752 |
| hybrid2 | 0.624 | 0.699 | 0.789 | 0.901 |
| hybrid3 | 0.621 | 0.699 | 0.786 | 0.894 |

At 24 false / 24 h by group:

| Group (seizures) | eeg | ecg | all | SH | hybrid2 | hybrid3 |
| --- | --- | --- | --- | --- | --- | --- |
| lobe:frontal (136) | 0.801 | 0.706 | 0.772 | 0.757 | 0.838 | 0.824 |
| lobe:other/unknown (50) | 0.580 | 0.580 | 0.640 | 0.360 | 0.640 | 0.680 |
| lobe:temporal (136) | 0.779 | 0.647 | 0.801 | 0.390 | 0.794 | 0.787 |
| motor:hyperkinetic (109) | 0.780 | 0.697 | 0.761 | 0.743 | 0.844 | 0.817 |
| motor:non-motor (65) | 0.569 | 0.585 | 0.677 | 0.292 | 0.708 | 0.692 |
| motor:other motor (101) | 0.901 | 0.624 | 0.832 | 0.505 | 0.812 | 0.832 |
| motor:unknown (47) | 0.660 | 0.766 | 0.745 | 0.489 | 0.723 | 0.745 |
| aware:FA (98) | 0.765 | 0.806 | 0.857 | 0.633 | 0.857 | 0.857 |
| aware:FIA (166) | 0.777 | 0.602 | 0.723 | 0.458 | 0.759 | 0.753 |
| vig:asleep (98) | 0.837 | 0.786 | 0.847 | 0.816 | 0.898 | 0.898 |
| vig:awake (194) | 0.722 | 0.634 | 0.753 | 0.443 | 0.773 | 0.773 |

H1 robustness: top-5 removed, at 6 / 24 h: ecg 0.408 vs eeg 0.525; leave-one-patient-out, ecg - eeg at 6 / 24 h ranges -0.150 to -0.058.

Per-second AUROC: eeg 0.889, ecg 0.848, all 0.914, SH 0.888, hybrid2 0.918, hybrid3 0.915. Runtime 27 min.
