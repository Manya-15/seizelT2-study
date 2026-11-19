# Stage 2: annotation-only checks

Training split only (sub-001..096); onsets on each patient's zero-gap clock. Script: `scripts/s2_annot.py`.

## Usable prediction events

| Rule | Pilot (25) lead seizures | Pilot patients with >= 3 | Training (96) lead seizures | Training patients with >= 3 | Training patients with >= 5 |
| --- | --- | --- | --- | --- | --- |
| lead >= 4 h | 77 | 12 | 250 | 39 | 16 |
| lead >= 4 h, 35 min before onset in the same run | 70 | 12 | 215 | 32 | 12 |
| lead >= 4 h, 65 min before onset in the same run | 69 | 11 | 187 | 27 | 9 |
| lead >= 1 h | 148 | 15 | 400 | 49 | 23 |
| lead >= 30 min | 192 | 17 | 482 | 51 | 24 |

Seizures: pilot 380, training 702.

## T5: what a full P2 run could detect

Lead seizures scored: pilot 77, full training split 250.

| Model | Spread of pilot shift null (SD, bits) | Projected SD on full data | Smallest detectable timing gain (2 SD) |
| --- | --- | --- | --- |
| lin | 0.113 | 0.063 | 0.126 |
| gbm | 0.094 | 0.052 | 0.104 |

## P1: what a full run would add

Clean true candidates: pilot 111, projected for all 96 patients about 205. At AUROC 0.70 the 95% half-width is about 0.055 on the pilot and 0.041 on full data (Hanley-McNeil, candidates treated as independent; patient clustering widens both).
