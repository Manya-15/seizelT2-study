# Stage 5, C1 premise: do similar patients transfer better?

96 targets, 702 seizures, 8715 h; each detector trained on k = 10 source patients x 3 seizures. stage5-engine 2026-12-04. Bars fixed in STAGE5_SPEC.md.

| Test | Bar | Result | 95% interval | Verdict |
| --- | --- | --- | --- | --- |
| C1 nearest vs random at 24 false / 24 h | >= +0.05, lower bound > 0; nearest > farthest | 0.547 - 0.537 = +0.010 (nearest - farthest +0.053) | -0.060 to 0.078 | fail |

Event sensitivity, all seizures (random = mean of 3 draws):

| Condition | 6 / 24 h | 12 / 24 h | 24 / 24 h | 50 / 24 h |
| --- | --- | --- | --- | --- |
| nearest | 0.355 | 0.442 | 0.547 | 0.687 |
| random | 0.271 | 0.383 | 0.537 | 0.699 |
| farthest | 0.171 | 0.321 | 0.494 | 0.657 |

At 24 / 24 h by group:

| Group (seizures) | nearest | random | farthest |
| --- | --- | --- | --- |
| lobe:frontal (249) | 0.470 | 0.474 | 0.426 |
| lobe:other/unknown (240) | 0.500 | 0.494 | 0.508 |
| lobe:temporal (213) | 0.690 | 0.659 | 0.559 |
| motor:hyperkinetic (239) | 0.540 | 0.520 | 0.444 |
| motor:non-motor (249) | 0.434 | 0.471 | 0.510 |
| motor:other motor (111) | 0.757 | 0.733 | 0.486 |
| motor:unknown (103) | 0.612 | 0.524 | 0.583 |
| aware:FA (274) | 0.555 | 0.523 | 0.551 |
| aware:FIA (289) | 0.536 | 0.558 | 0.478 |
| vig:asleep (274) | 0.544 | 0.524 | 0.427 |
| vig:awake (344) | 0.555 | 0.549 | 0.509 |

Within-patient per-second AUROC (mean over targets): nearest 0.869, random 0.855, farthest 0.821.
Spearman, mean distance to nearest sources vs nearest AUROC: rho -0.296 (p 0.003); all conditions pooled: rho -0.241.
Hours after the fingerprint window only (87 patients, 468 seizures): nearest - random +0.037 (-0.061 to 0.115).
Runtime 76 min.
