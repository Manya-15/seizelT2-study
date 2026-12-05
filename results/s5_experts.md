# Stage 5, C2: the gated expert network

96 patients, 8715 h, 702 seizures. stage5-engine 2026-12-04. Bars fixed in STAGE5_SPEC.md (Amendment 1).

| Test | Bar | Result | 95% interval | Verdict |
| --- | --- | --- | --- | --- |
| C2 G_full vs all at 24 false / 24 h | >= +0.05, lower bound > 0; at 6 / 24 h >= 0 | 0.654 - 0.655 = -0.001 (at 6 / 24 h +0.013) | -0.060 to 0.058 | fail |

Event sensitivity, all seizures:

| Score | 6 / 24 h | 12 / 24 h | 24 / 24 h | 50 / 24 h | minus all at 24 (95% interval) |
| --- | --- | --- | --- | --- | --- |
| eeg | 0.353 | 0.433 | 0.528 | 0.667 | -0.127 (-0.173 to -0.056) |
| hr | 0.362 | 0.440 | 0.551 | 0.682 | -0.104 (-0.206 to -0.011) |
| mov | 0.120 | 0.177 | 0.286 | 0.494 | -0.369 (-0.456 to -0.269) |
| all | 0.444 | 0.548 | 0.655 | 0.781 | - |
| clu | 0.452 | 0.554 | 0.655 | 0.771 | +0.000 (-0.044 to 0.045) |
| G_full | 0.457 | 0.554 | 0.654 | 0.769 | -0.001 (-0.060 to 0.058) |
| G_mod | 0.453 | 0.546 | 0.640 | 0.778 | -0.016 (-0.079 to 0.043) |
| uniform | 0.446 | 0.544 | 0.654 | 0.779 | -0.001 (-0.046 to 0.052) |
| tau0 | 0.449 | 0.536 | 0.647 | 0.772 | -0.009 (-0.080 to 0.055) |
| tau1 | 0.460 | 0.544 | 0.645 | 0.769 | -0.010 (-0.044 to 0.034) |
| tau4 | 0.442 | 0.527 | 0.630 | 0.745 | -0.026 (-0.063 to 0.019) |
| beta0 | 0.464 | 0.561 | 0.665 | 0.781 | +0.010 (-0.048 to 0.066) |
| push | 0.000 | 0.000 | 0.000 | 0.000 | -0.655 (-0.756 to -0.556) |
| stack | 0.439 | 0.551 | 0.660 | 0.791 | +0.004 (-0.059 to 0.051) |

At 24 / 24 h by group:

| Group (seizures) | all | G_full | G_mod | clu |
| --- | --- | --- | --- | --- |
| lobe:frontal (249) | 0.598 | 0.574 | 0.574 | 0.566 |
| lobe:other/unknown (240) | 0.621 | 0.662 | 0.637 | 0.683 |
| lobe:temporal (213) | 0.761 | 0.737 | 0.718 | 0.728 |
| motor:hyperkinetic (239) | 0.669 | 0.661 | 0.669 | 0.649 |
| motor:non-motor (249) | 0.582 | 0.550 | 0.518 | 0.582 |
| motor:other motor (111) | 0.784 | 0.856 | 0.847 | 0.838 |
| motor:unknown (103) | 0.660 | 0.670 | 0.641 | 0.650 |
| aware:FA (274) | 0.646 | 0.588 | 0.566 | 0.617 |
| aware:FIA (289) | 0.671 | 0.692 | 0.685 | 0.682 |
| vig:asleep (274) | 0.628 | 0.642 | 0.650 | 0.624 |
| vig:awake (344) | 0.686 | 0.712 | 0.689 | 0.712 |

Learned merge per outer fold (G_full): fold 0: tau +0.11, beta 0.25; fold 1: tau +0.20, beta 0.23; fold 2: tau +0.35, beta 0.00; fold 3: tau +0.20, beta 0.24; fold 4: tau +0.14, beta 0.24.
Mean G_full gate weights (eeg, hr, mov, all, clu): overall 0.21, 0.19, 0.16, 0.22, 0.22.
False alarms per patient at the pooled 24 / 24 h cutoff: all median 18.7, max 155.6, above 72: 5; G_full median 20.1, max 101.2, above 72: 4.
Hours after the fingerprint window only (87 patients): G_full - all at 24 / 24 h +0.028 (0.000 to 0.072).
Per-second AUROC: eeg 0.869, hr 0.807, mov 0.772, all 0.904, clu 0.886, G_full 0.901, G_mod 0.899, uniform 0.898, tau0 0.901, tau1 0.891, tau4 0.876, beta0 0.902, push 0.500, stack 0.900. Runtime 115 min.
