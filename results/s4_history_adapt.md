# Stage 4, notebook 2: Ideas A and B

71 patients (unseen71), 7598 h, 322 seizures. stage4-engine 2026-12-04. Bars fixed in STAGE4_SPEC.md.

| Test | Bar | Result | 95% interval | Verdict |
| --- | --- | --- | --- | --- |
| A history reranker vs the stronger of raw / rerank_base, 24 false / 24 h | >= +0.05, lower bound > 0 | 0.811 - 0.795 (rerank_base) = +0.016 | -0.007 to 0.041 | fail |
| B adapt vs all, 24 false / 24 h | >= +0.05, lower bound > 0 | 0.783 - 0.773 = +0.009 | -0.041 to 0.050 | fail |

Idea A, event sensitivity (same candidate list, different ranking):

| Ranking | 6 / 24 h | 12 / 24 h | 24 / 24 h | 50 / 24 h |
| --- | --- | --- | --- | --- |
| raw | 0.655 | 0.714 | 0.773 | 0.888 |
| rerank_base | 0.655 | 0.708 | 0.795 | 0.879 |
| rerank_diary | 0.665 | 0.748 | 0.814 | 0.894 |
| rerank_hist | 0.686 | 0.736 | 0.811 | 0.885 |

Idea B, event sensitivity:

| Detector | 6 / 24 h | 12 / 24 h | 24 / 24 h | 50 / 24 h |
| --- | --- | --- | --- | --- |
| all | 0.655 | 0.714 | 0.773 | 0.888 |
| adapt | 0.671 | 0.733 | 0.783 | 0.882 |

Idea B, false alarms per 24 h per patient at the pooled 24 / 24 h cutoff: all: median 20.2, 90th pct 41.3, max 143.2, patients above 72: 1; adapt: median 21.9, 90th pct 43.7, max 93.1, patients above 72: 1

Per-second AUROC: all 0.914, adapt 0.926. Runtime 25 min.
