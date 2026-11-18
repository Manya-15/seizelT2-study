# Proposal 2, annotation-only pilot: patient rate, drift and post-seizure clustering

Everything here uses seizure annotations and run durations only (no signals), on the 96 training patients (sub-001..096). The test split was never read. All numbers are produced by `scripts/run_p2ev.py` (model code in `src/p2ev.py`) and stored in `results/p2ev.json`. Gains are held-out log-likelihood per seizure in bits (positive = better forecast than the reference model); intervals are 95% patient-bootstrap intervals (2,000 draws, patients resampled, model fits held fixed).

## Bottom line

**Short version: in the form written, the events-only part of Proposal 2 mostly does not hold up. The patient rate carries almost all of the skill, drift carries none, and the clustering kernel as specified forecasts no better than having no kernel on held-out patients (point estimate worse). There is a real clustering signal underneath, but it is modest, concentrated in a few patients, and only shows up with a differently built kernel that was added after the fact.**

1. **The patient rate is the big effect.** M0 beats one constant population rate by +1.197 [+0.713, +1.567] bits per seizure. The 10% of minutes M0 rates riskiest contain 55% of all seizures. That skill is about who the patient is, not about when: inside a patient, M0's top 10% of minutes contain only 5% of that patient's seizures (chance is 10%).
2. **Drift adds nothing.** M1 against M0: -0.165 [-0.411, -0.022], slightly but reliably worse. Observed and M0-expected seizure counts agree to within 6% in every block of the first 72 recorded hours. Beyond 96 h only 42 of the 96 patients are still recorded and the fitted curve is set by one or two people: sub-073 alone accounts for 95 of the 116 bits M1 loses.
3. **The clustering kernel as specified fails on held-out patients.** M2a: -0.379 [-0.996, +0.101]; M2b: -0.368 [-0.894, +0.105]. Neither interval excludes zero and both point estimates are negative. Two patients with dense clusters produce the loss (sub-047, 63 seizures: -187 bits; sub-073, 75 seizures: -106 bits; whole cohort -258 bits). The cause is structural: with the kernel inside the exponent, the hazard ratios of all recent seizures multiply, so inside a cluster the model predicts a near-certain seizure minute after minute. Used as a simulator, the model fitted to the real data runs away (one patient producing hundreds to thousands of seizures) in 10 of 20 simulated cohorts with the M2a fit and 3 of 20 with the M2b fit.
4. **There is a clustering signal underneath, and it is modest.** With no kernel model at all, seizures occur 3.6 times as often as M0 expects in the 10 minutes after a seizure, 2.0 times at 10-30 min, 1.6 times at 30-60 min and 1.3 times at 1-2 h. After 24-72 h without a seizure they occur 0.18 times as often (12 observed, 68 expected). A post-hoc kernel that looks only at the most recent seizure, so that nothing multiplies, gains +0.225 [+0.047, +0.389] bits per seizure over M0 under the zero-gap assumption and is positive in all five folds. The version that respects run boundaries gains +0.116 [-0.141, +0.322], not distinguishable from zero. For scale, the zero-gap gain is 19% of what the patient rate alone gives. In forecasting terms the kernels help with timing inside a patient (top 10% of each patient's own minutes: 15% of seizures for M2b, 17% post-hoc, 10% by chance) but barely move the pooled figure (55% for M0, 52% for M2b, 59% post-hoc).
5. **No refractory dip.** The all-patient kernels start above 1 and decay; they do not dip and then rise. Only the fit that leaves out the fold with the two most cluster-heavy patients starts near 1 and peaks later, and even it does not go clearly below 1. Annotations cannot settle this, because very close onsets may be one clinical event entered as several rows.
6. **The positive-looking secondary numbers cannot be trusted.** With each patient weighted equally, or with the five highest-count patients (44% of all seizures) removed, M2 shows small positive gains (M2kb equal-weight +0.107 [+0.031, +0.163]; M2b top-5 removed from scoring +0.074 [+0.020, +0.141], from fitting and scoring +0.105 [+0.009, +0.197]). The null simulations show why not to lean on them: in worlds with no clustering at all, the equal-weight interval sat above zero in 21 of 33 model-replicates when the patients' rates were the real, non-gamma ones, and the top-5-removed interval in 7 of 126. Only the pooled interval behaved (0 of 126 false positives), and the pooled result for the pre-specified models is null.
7. **Controls.** Null worlds: pooled gains of M1/M2 over M0 were about zero and slightly negative (largest positive value +0.011; the real post-hoc gain is far outside that range). Recovery: the kernel shape is recovered from simulated data, but stable simulated clustering is worth only a few hundredths of a bit per seizure, which this cohort size mostly cannot detect.

## Data and set-up

- 96 patients, 2072 runs, 8715 recorded hours, 702 seizure onsets. Every training patient has at least one seizure (median 3, maximum 75); the five highest-count patients hold 44% of all seizures: sub-039 (75 in 92 h), sub-073 (75 in 281 h), sub-047 (63 in 68 h), sub-035 (55 in 72 h), sub-087 (42 in 21 h).
- Grid: 523,898 one-minute bins; 266 bins lying wholly inside an ongoing seizure were dropped, leaving 523,632 at-risk bins (8710 h). The last bin of a run is usually shorter than a minute; its true length is used as exposure. 1 bin holds two onsets and is counted as one event, so the likelihood sees 701 events.
- Runs are short: the median run is 60 min, 51% of runs are 65 min or shorter (they hold 11% of the hours), the longest is 24.2 h. So the run-restart variant (M2a) cannot see anything slower than a day and loses history often: 396 of 701 event bins have an earlier seizure in the same run, 605 have one earlier in the same patient.
- Close pairs: of 397 consecutive same-run onset pairs, 32 are less than 2 min apart, 118 less than 10 min, 264 less than 1 h; 4 pairs overlap (the next onset is annotated before the previous seizure ends). Some of the very short gaps may be one clinical event annotated as several rows; that cannot be told apart from true clusters with annotations alone.
- Recording length: median 90 h per patient, maximum 397 h. Patients still being recorded after 48 h: 79; after 96 h: 42; after 144 h: 7; after 192 h: 5.
- Patient clock tau = cumulative recorded time since the patient's first run, runs in run-number order. Real gaps between runs are unknown (all timestamps are 2000-01-01).
- Models (all causal; rate per hour, P(onset in bin) = 1 - exp(-rate x bin length)):
  - S0: one constant population rate.
  - M0: rate = (a + N_before) / (b + T_before), N_before = the patient's onsets in all earlier bins (earlier runs included, as the task defines it), T_before = recorded hours so far. Fitted on all 96 patients: a = 0.60, b = 5.0 h (a new patient starts at 0.120 seizures/h).
  - M1: M0 x exp(f(tau)), f(tau) = sum_j c_j (1 - exp(-tau/S_j)), S_j = 6, 24, 72, 240 h (4 parameters, smooth, f(0) = 0, saturating).
  - M2a / M2b: M1 x exp(sum_k w_k g_k), g_k = sum over earlier onsets of exp(-(t - t_i)/T_k), T_k = 10 min, 1 h, 4 h, 12 h, 48 h, weights free in sign. M2a restarts the history at each run start (hard rule 4); M2b is the named zero-gap sensitivity run.
  - M2ka / M2kb: the same kernels on M0 without the drift term.
  - Drift and kernel weights carry a light ridge penalty (0.5 x 0.1 x sum of squares, in nats). The penalty is not part of the reported held-out likelihood.
- **Departure from the proposal, as instructed:** the proposal writes the kernel as an ADDITIVE term outside the exponential. With weights free in sign that intensity can go negative when the kernel dips, so this pilot keeps the kernel inside the exponent (a hazard ratio). That choice has its own serious problem, reported below: the hazard ratios of several recent seizures multiply.
- Fit: maximum likelihood on 4 patient folds, scored on the 5th (folds from `src/folds.py`), the five held-out folds pooled.

## Result 1: held-out gain on the real data (pre-specified models)

| model (gain over M0 unless stated) | pooled | each patient weighted equally | top-5 patients removed from scoring | top-5 removed from fitting and scoring | patients with a gain | per fold 0-4 |
|---|---|---|---|---|---|---|
| M0 patient rate, vs S0 constant rate | +1.197 [+0.713, +1.567] | +2.007 [+1.258, +2.999] | +0.668 [+0.406, +1.008] | n/a | 61% | +0.79, +0.42, +1.02, +1.52, +1.57 |
| M1 = M0 x drift | -0.165 [-0.411, -0.022] | -0.042 [-0.094, +0.003] | -0.041 [-0.065, -0.019] | +0.032 [-0.021, +0.087] | 35% | -0.03, -0.06, -0.05, -0.59, -0.03 |
| M2a = M1 x kernel, history restarts each run | -0.379 [-0.996, +0.101] | +0.042 [-0.068, +0.124] | +0.051 [+0.003, +0.109] | +0.068 [-0.017, +0.148] | 65% | +0.04, +0.18, +0.12, -0.51, -1.06 |
| M2b = M1 x kernel, zero-gap | -0.368 [-0.894, +0.105] | +0.075 [-0.029, +0.157] | +0.074 [+0.020, +0.141] | +0.105 [+0.009, +0.197] | 69% | +0.05, +0.20, +0.11, -0.73, -0.86 |
| M2ka = M0 x kernel (no drift), restarts each run | -0.227 [-0.818, +0.139] | +0.054 [-0.034, +0.113] | +0.066 [+0.029, +0.111] | +0.021 [-0.048, +0.084] | 86% | +0.03, +0.18, +0.15, -0.01, -0.96 |
| M2kb = M0 x kernel (no drift), zero-gap | -0.146 [-0.605, +0.150] | +0.107 [+0.031, +0.163] | +0.102 [+0.057, +0.159] | +0.065 [-0.035, +0.144] | 86% | +0.03, +0.25, +0.17, -0.06, -0.69 |

Bits per seizure, 95% patient-bootstrap interval. "Equal" = mean over patients of that patient's gain per seizure. In-sample (fitted and scored on all 96 patients) the kernel looks useful: M2b improves on M0 by +0.265 bits per seizure and M2a by +0.248; M1 improves on M0 by only +0.002. The held-out numbers above are the ones that count.

Where the held-out loss comes from (M2b minus M0, total bits per patient; the whole cohort sums to -258 bits):

| patient | fold | seizures | recorded h | M1 | M2a | M2b | M2kb | post-hoc L2kb |
|---|---|---|---|---|---|---|---|---|
| sub-047 | 4 | 63 | 68 | -1.7 | -223.8 | -187.5 | -157.1 | +36.7 |
| sub-073 | 3 | 75 | 281 | -95.4 | -71.2 | -105.6 | -1.1 | +29.0 |
| sub-087 | 3 | 42 | 21 | -1.7 | -15.8 | -15.5 | -10.6 | -19.9 |
| sub-071 | 1 | 6 | 195 | -1.6 | -1.1 | -2.0 | +0.5 | +0.5 |
| sub-035 | 2 | 55 | 72 | -0.2 | +23.5 | +18.4 | +22.0 | +41.0 |
| sub-059 | 1 | 8 | 47 | +0.0 | +6.1 | +8.3 | +7.3 | +13.7 |
| sub-055 | 1 | 8 | 42 | +0.1 | +5.0 | +4.7 | +4.8 | +6.7 |

The mechanism: under M2a/M2b the model predicts a seizure probability above 0.5 for a single minute in 76 / 71 held-out bins (maximum 0.95); M0 never exceeds 0.026. Those bins belong to patients with several seizures within minutes, where the per-seizure hazard ratios multiply.

## Result 2: plain-language forecasting skill

Share of all seizures that fall in the 10% of minutes each model rates as highest risk (held-out predictions).

| model | top 10% of all minutes, patients pooled | top 10% of each patient's own minutes | top 1% of all minutes, pooled |
|---|---|---|---|
| S0 constant rate | 10% by construction | 10% | 1% by construction |
| M0 | 55% [34, 67] | 5% | 13% |
| M1 | 50% [28, 67] | 6% | 14% |
| M2a | 52% [31, 68] | 15% | 20% |
| M2b | 52% [31, 68] | 15% | 19% |
| M2ka | 56% [35, 67] | 15% | 17% |
| M2kb | 55% [35, 67] | 14% | 20% |
| L2ka (post-hoc) | 56% [35, 68] | 18% | 19% |
| L2kb (post-hoc) | 59% [39, 70] | 17% | 20% |

The pooled column is mostly "which patient is this": the minutes of high-rate patients fill the top 10%. The within-patient column removes that and asks only about timing. The interval is a patient bootstrap with the risk threshold held fixed. (S0 is constant within a training fold; ranked across folds it scores 6%, an artefact of the fold rates differing, so the by-construction value is shown.)

## Result 3: what the data look like without any kernel model

Observed seizures against the number M0 expected (held-out M0), by time since the patient's previous seizure. Zero-gap clock (runs back to back):

| time since previous seizure | hours at risk | observed | expected under M0 | observed / expected | patients with an event | share from the top 2 patients | observed / expected without those 2 |
|---|---|---|---|---|---|---|---|
| 0-10 min | 97 | 121 | 33.8 | 3.58 | 11 | 65% | 1.57 |
| 10-30 min | 174 | 98 | 50.1 | 1.96 | 17 | 41% | 2.01 |
| 30-60 min | 217 | 82 | 50.3 | 1.63 | 16 | 38% | 1.17 |
| 1-2 h | 344 | 86 | 67.5 | 1.27 | 30 | 37% | 1.11 |
| 2-4 h | 533 | 64 | 87.0 | 0.74 | 30 | 28% | 0.64 |
| 4-12 h | 1389 | 93 | 161.5 | 0.58 | 45 | 17% | 0.51 |
| 12-24 h | 1105 | 46 | 75.3 | 0.61 | 29 | 13% | 0.56 |
| 24-72 h | 1615 | 12 | 67.6 | 0.18 | 12 | 17% | 0.15 |
| >72 h | 429 | 3 | 6.2 | 0.49 | 3 | 67% | 0.18 |
| no earlier seizure | 2808 | 96 | 88.4 | 1.09 | 96 | 2% | 1.08 |

Same, counting only earlier seizures of the same run:

| time since previous seizure | hours at risk | observed | expected under M0 | observed / expected | patients with an event | share from the top 2 patients | observed / expected without those 2 |
|---|---|---|---|---|---|---|---|
| 0-10 min | 92 | 118 | 31.7 | 3.72 | 11 | 66% | 1.59 |
| 10-30 min | 149 | 78 | 43.3 | 1.80 | 15 | 40% | 1.61 |
| 30-60 min | 165 | 67 | 40.5 | 1.65 | 14 | 40% | 1.15 |
| 1-2 h | 227 | 61 | 47.4 | 1.29 | 19 | 44% | 1.09 |
| 2-4 h | 259 | 36 | 42.9 | 0.84 | 21 | 31% | 0.70 |
| 4-12 h | 342 | 30 | 37.8 | 0.79 | 21 | 23% | 0.65 |
| 12-24 h | 53 | 6 | 3.9 | 1.54 | 6 | 33% | 1.04 |
| no earlier seizure | 7423 | 305 | 440.1 | 0.69 | 96 | 16% | 0.62 |

Observed against M0-expected by cumulative recorded time (this is what the drift term has to explain):

| recorded hours so far | hours at risk | patients contributing | observed | expected under M0 | observed / expected |
|---|---|---|---|---|---|
| 0-12 h | 1132 | 96 | 119 | 119.8 | 0.99 |
| 12-24 h | 1100 | 94 | 115 | 108.7 | 1.06 |
| 24-48 h | 2015 | 87 | 183 | 173.1 | 1.06 |
| 48-72 h | 1715 | 79 | 135 | 136.2 | 0.99 |
| 72-96 h | 1326 | 63 | 65 | 78.0 | 0.83 |
| 96-144 h | 834 | 42 | 18 | 32.5 | 0.55 |
| 144-192 h | 260 | 7 | 41 | 12.5 | 3.29 |
| 192-inf h | 329 | 5 | 25 | 26.9 | 0.93 |

## Result 4 (post-hoc, exploratory): a kernel that cannot multiply

This model was added after the pre-specified results were seen, to find out whether M2 fails because of the multiplying kernel or because there is no clustering. It is exploratory and does not count as a pre-specified pass. L2k uses the same five exponentials, but of the time since the most recent earlier seizure only, so the hazard ratio is bounded (largest held-out probability for a single minute: 0.14).

- L2kb (zero-gap): pooled +0.225 [+0.047, +0.389]; equal-weight +0.337 [+0.220, +0.463]; top-5 removed from scoring +0.213 [+0.104, +0.339]; top-5 removed from fitting and scoring +0.173 [+0.077, +0.261]; per fold +0.05, +0.57, +0.38, +0.02, +0.22.
- L2ka (same run only, respects hard rule 4): pooled +0.116 [-0.141, +0.322]; equal-weight +0.132 [+0.036, +0.222]; top-5 removed from scoring +0.086 [-0.003, +0.174]; from fitting and scoring +0.063 [-0.031, +0.153]; per fold -0.00, +0.30, +0.25, -0.16, +0.22.

Three cautions. (1) Only the zero-gap version clears zero, and the zero-gap assumption cannot be checked here because the real gaps are unknown. (2) Much of its gain comes from long lags: the fitted hazard ratio drops below 1 once several hours have passed since the last seizure (see the kernel plot). That says "a patient who has been quiet for a day is less likely to seize than their running average suggests", which is a slowly changing patient rate (for example medication restored once enough seizures were recorded), not a post-seizure physiological effect. (3) It was chosen after looking at the data.

The same simulated null datasets as in controlled check 2, scored with these two models:

| null world (no drift, no clustering) | model | replicates | pooled gain over M0: mean (range) | pooled interval above 0 | equal-weight interval above 0 | top-5-removed interval above 0 |
|---|---|---|---|---|---|---|
| A: gamma rates (matched to the real M0 fit) | L2ka | 20 | -0.0047 (-0.013 to +0.001) | 0/20 | 0/20 | 0/20 |
| A: gamma rates (matched to the real M0 fit) | L2kb | 20 | -0.0046 (-0.012 to +0.002) | 0/20 | 3/20 | 0/20 |
| B: gamma rates, every patient forced to have >= 1 seizure | L2ka | 20 | -0.0033 (-0.008 to +0.005) | 0/20 | 0/20 | 0/20 |
| B: gamma rates, every patient forced to have >= 1 seizure | L2kb | 20 | -0.0034 (-0.008 to +0.003) | 0/20 | 0/20 | 0/20 |
| C: each patient's rate = their real seizures / real hours | L2ka | 20 | -0.0048 (-0.015 to +0.003) | 0/20 | 8/20 | 1/20 |
| C: each patient's rate = their real seizures / real hours | L2kb | 20 | +0.0018 (-0.007 to +0.015) | 0/20 | 18/20 | 1/20 |

## Controlled check 1: recovery of known parameters

The obvious recovery test, simulating from the model fitted to the real data, cannot be used: that model is not a stable process. Simulated on the real exposure with the fitted parameters, at least one patient ran into the simulator's probability cap (0.5 per minute) in 10 of 20 cohorts for the M2a fit (up to 3311 onsets in a single patient) and 3 of 20 for the M2b fit (up to 1103); the median cohort had 1364 / 692 onsets against 702 real ones. Design tests (8 seeds each, `scratch/p2ev/t4.py` and `t5.py`, fixed gamma patient rates, zero-gap) gave the same picture for dip-then-rise kernels: a kernel peaking at a hazard ratio of 1.66 or 1.47 hit the cap in 8 of 8 cohorts, 1.34 in 5 of 8, 1.23 in 1 of 8. With the exact model form (updating patient rate), every dip-then-rise kernel tried ran away. This is a property of putting a summed kernel inside the exponent, not of the data.

The recovery truths were therefore chosen to be stable. Each is simulated on the real exposure structure (same patients, runs and durations) and analysed with exactly the code used for the real data.

**R0: exact model form (updating patient rate) x drift x refractory-only kernel, zero-gap; fitted with M2b** (8 of 8 replicates analysed; 0 ran away, 0 hit the probability cap; 1099 onsets per replicate on average, range 858-1290).

| kernel hazard ratio at | 1 min | 10 min | 30 min | 1 h | 4 h | 12 h | 48 h |
|---|---|---|---|---|---|---|---|
| truth | 0.16 | 0.48 | 0.91 | 1.00 | 1.00 | 1.00 | 1.00 |
| fitted, geometric mean | 0.14 | 0.45 | 0.88 | 0.98 | 1.00 | 1.00 | 1.00 |
| fitted, min-max over replicates | 0.11-0.19 | 0.41-0.50 | 0.77-0.95 | 0.92-1.02 | 0.97-1.01 | 0.98-1.02 | 1.00-1.01 |

| drift multiplier at recorded hours | 12 h | 24 h | 48 h | 96 h | 192 h |
|---|---|---|---|---|---|
| truth | 1.22 | 1.37 | 1.54 | 1.63 | 1.65 |
| fitted, geometric mean | 1.28 | 1.41 | 1.53 | 1.60 | 1.58 |
| fitted, min-max over replicates | 1.09-1.59 | 1.21-1.72 | 1.36-1.76 | 1.41-1.75 | 1.36-1.76 |

| parameter | a | b | c[6 h] | c[24 h] | c[72 h] | c[240 h] | w[10 min] | w[1 h] | w[4 h] | w[12 h] | w[48 h] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| truth | 0.60 | 10.00 | 0.00 | 0.50 | 0.00 | 0.00 | -2.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| fitted mean | 0.62 | 10.64 | 0.16 | 0.22 | 0.28 | -0.34 | -2.10 | -0.04 | 0.03 | -0.03 | 0.01 |
| fitted sd | 0.13 | 1.78 | 0.33 | 0.47 | 0.57 | 0.52 | 0.33 | 0.26 | 0.18 | 0.10 | 0.02 |

Held-out gain, bits per seizure. M1 over M0: mean +0.054 (sd 0.012), interval above zero in 8/8; M2b over M0: mean +0.064 (sd 0.045), interval above zero in 7/8; M2b over M1: mean +0.010 (sd 0.036), interval above zero in 6/8. Reference with the true drift and kernel weights plugged in (only a, b fitted): mean +0.094 (sd 0.012); fitted M2b minus that reference: mean -0.030 (sd 0.044).

**R1: fixed gamma patient rates x drift x dip-then-rise kernel, zero-gap; fitted with M2b** (10 of 10 replicates analysed; 0 ran away, 0 hit the probability cap; 809 onsets per replicate on average, range 572-1091).

| kernel hazard ratio at | 1 min | 10 min | 30 min | 1 h | 4 h | 12 h | 48 h |
|---|---|---|---|---|---|---|---|
| truth | 0.27 | 0.73 | 1.23 | 1.20 | 1.01 | 1.00 | 1.00 |
| fitted, geometric mean | 0.30 | 0.75 | 1.21 | 1.18 | 1.00 | 0.99 | 1.00 |
| fitted, min-max over replicates | 0.18-0.52 | 0.66-0.97 | 1.05-1.32 | 1.10-1.24 | 0.97-1.03 | 0.96-1.01 | 0.99-1.02 |

| drift multiplier at recorded hours | 12 h | 24 h | 48 h | 96 h | 192 h |
|---|---|---|---|---|---|
| truth | 1.22 | 1.37 | 1.54 | 1.63 | 1.65 |
| fitted, geometric mean | 1.26 | 1.32 | 1.29 | 1.15 | 1.03 |
| fitted, min-max over replicates | 0.94-1.62 | 1.15-1.57 | 1.14-1.49 | 1.07-1.24 | 0.77-1.20 |

| parameter | a | b | c[6 h] | c[24 h] | c[72 h] | c[240 h] | w[10 min] | w[1 h] | w[4 h] | w[12 h] | w[48 h] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| truth | 0.60 | 10.00 | 0.00 | 0.50 | 0.00 | 0.00 | -2.00 | 0.50 | 0.00 | 0.00 | 0.00 |
| fitted mean | 0.61 | 12.53 | 0.17 | 0.50 | -0.74 | 0.09 | -1.84 | 0.45 | 0.07 | -0.06 | 0.01 |
| fitted sd | 0.13 | 4.26 | 0.59 | 1.26 | 1.52 | 1.54 | 0.53 | 0.27 | 0.20 | 0.10 | 0.02 |

Held-out gain, bits per seizure. M1 over M0: mean +0.005 (sd 0.009), interval above zero in 0/10; M2a over M0: mean +0.007 (sd 0.027), interval above zero in 2/10; M2b over M0: mean +0.010 (sd 0.024), interval above zero in 3/10; M2a over M1: mean +0.002 (sd 0.027), interval above zero in 3/10; M2b over M1: mean +0.005 (sd 0.024), interval above zero in 3/10. Reference with the true drift and kernel weights plugged in (only a, b fitted): mean -0.018 (sd 0.019); fitted M2b minus that reference: mean +0.028 (sd 0.024).

**R2: as R1 but history restarts at each run start; fitted with M2a** (10 of 10 replicates analysed; 0 ran away, 0 hit the probability cap; 750 onsets per replicate on average, range 511-943).

| kernel hazard ratio at | 1 min | 10 min | 30 min | 1 h | 4 h | 12 h | 48 h |
|---|---|---|---|---|---|---|---|
| truth | 0.27 | 0.73 | 1.23 | 1.20 | 1.01 | 1.00 | 1.00 |
| fitted, geometric mean | 0.23 | 0.67 | 1.16 | 1.12 | 0.99 | 0.98 | 0.92 |
| fitted, min-max over replicates | 0.12-0.36 | 0.49-0.77 | 0.91-1.35 | 1.04-1.23 | 0.92-1.05 | 0.92-1.03 | 0.75-1.16 |

| drift multiplier at recorded hours | 12 h | 24 h | 48 h | 96 h | 192 h |
|---|---|---|---|---|---|
| truth | 1.22 | 1.37 | 1.54 | 1.63 | 1.65 |
| fitted, geometric mean | 1.31 | 1.34 | 1.29 | 1.19 | 1.05 |
| fitted, min-max over replicates | 1.03-1.67 | 1.06-1.73 | 1.07-1.56 | 1.01-1.31 | 0.75-1.39 |

| parameter | a | b | c[6 h] | c[24 h] | c[72 h] | c[240 h] | w[10 min] | w[1 h] | w[4 h] | w[12 h] | w[48 h] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| truth | 0.60 | 10.00 | 0.00 | 0.50 | 0.00 | 0.00 | -2.00 | 0.50 | 0.00 | 0.00 | 0.00 |
| fitted mean | 0.60 | 13.51 | 0.33 | 0.04 | -0.02 | -0.56 | -2.18 | 0.72 | -0.54 | 0.58 | -0.27 |
| fitted sd | 0.11 | 5.43 | 0.42 | 0.80 | 0.98 | 0.86 | 0.58 | 0.57 | 0.77 | 0.88 | 0.41 |

Held-out gain, bits per seizure. M1 over M0: mean +0.010 (sd 0.008), interval above zero in 1/10; M2a over M0: mean +0.018 (sd 0.013), interval above zero in 4/10; M2a over M1: mean +0.008 (sd 0.009), interval above zero in 2/10. Reference with the true drift and kernel weights plugged in (only a, b fitted): mean -0.015 (sd 0.019); fitted M2a minus that reference: mean +0.033 (sd 0.021).

**R3: fixed gamma patient rates x drift x short excitation only (the shape the real fit prefers), zero-gap; fitted with M2b** (10 of 10 replicates analysed; 0 ran away, 0 hit the probability cap; 792 onsets per replicate on average, range 641-938).

| kernel hazard ratio at | 1 min | 10 min | 30 min | 1 h | 4 h | 12 h | 48 h |
|---|---|---|---|---|---|---|---|
| truth | 1.88 | 1.29 | 1.04 | 1.00 | 1.00 | 1.00 | 1.00 |
| fitted, geometric mean | 1.97 | 1.30 | 1.01 | 0.98 | 0.98 | 0.99 | 1.00 |
| fitted, min-max over replicates | 1.37-2.49 | 1.17-1.42 | 0.94-1.10 | 0.94-1.03 | 0.95-1.01 | 0.97-1.02 | 0.99-1.01 |

| drift multiplier at recorded hours | 12 h | 24 h | 48 h | 96 h | 192 h |
|---|---|---|---|---|---|
| truth | 1.22 | 1.37 | 1.54 | 1.63 | 1.65 |
| fitted, geometric mean | 1.17 | 1.23 | 1.24 | 1.14 | 1.02 |
| fitted, min-max over replicates | 0.90-1.47 | 1.05-1.37 | 1.15-1.37 | 1.04-1.26 | 0.84-1.17 |

| parameter | a | b | c[6 h] | c[24 h] | c[72 h] | c[240 h] | w[10 min] | w[1 h] | w[4 h] | w[12 h] | w[48 h] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| truth | 0.60 | 10.00 | 0.00 | 0.50 | 0.00 | 0.00 | 0.70 | 0.00 | 0.00 | 0.00 | 0.00 |
| fitted mean | 0.59 | 9.90 | 0.04 | 0.51 | -0.52 | -0.10 | 0.77 | 0.00 | -0.01 | -0.02 | -0.00 |
| fitted sd | 0.10 | 3.11 | 0.40 | 0.64 | 0.55 | 0.61 | 0.30 | 0.21 | 0.16 | 0.08 | 0.02 |

Held-out gain, bits per seizure. M1 over M0: mean -0.000 (sd 0.007), interval above zero in 0/10; M2b over M0: mean -0.009 (sd 0.018), interval above zero in 0/10; M2kb over M0: mean +0.002 (sd 0.014), interval above zero in 1/10; M2b over M1: mean -0.009 (sd 0.018), interval above zero in 0/10. Reference with the true drift and kernel weights plugged in (only a, b fitted): mean -0.032 (sd 0.018); fitted M2b minus that reference: mean +0.023 (sd 0.016).

Reading of the recovery check:

- **The kernel shape is recovered.** In all four worlds the fitted kernel follows the true one (tables above). The refractory dip in the first minutes is found in R0, R1 and R2 and the short excitation in R3. The small later rise in R1/R2 (true peak hazard ratio 1.23) is recovered only roughly, and the kernel beyond 12 h is poorly pinned down.
- **The drift curve is recovered in direction, with wide scatter.** The true multiplier rises to about 1.5 by 96 h; the fitted geometric means rise too, but single replicates range widely, most of all after 96 h where few patients remain. Individual drift and kernel weights are not identifiable (the basis functions overlap); only the curves are.
- **Held-out gain is recovered when the model form is exactly right, and it is small.** R0: fitted M2b gains +0.064 on average (interval above zero in 7 of 8 replicates) bits per seizure against +0.094 with the true weights plugged in. Even here one replicate can go clearly negative (range of the fitted gain: -0.037 to +0.105).
- **With fixed patient rates, the realistic case, the held-out gain is about zero although drift and clustering are truly present.** R1: +0.010 on average (interval above zero in 3 of 10 replicates) (true weights: -0.018). R2: +0.018 on average (interval above zero in 4 of 10 replicates) (true weights: -0.015). R3: -0.009 on average (interval above zero in 0 of 10 replicates) (true weights: -0.032). Two things are going on. A clustering process that is stable in this model family carries very little information per seizure. And multiplying an updating patient rate by drift and kernel terms is not the right combination rule (the rate update should divide by the multiplier-weighted exposure, not by plain hours), which is the likely reason even the true weights do not beat M0.
- **What that means for the real-data numbers.** A null held-out result for M2 is not proof of no clustering: this design has little power for effects of the size a stable process can have. Conversely, the in-sample kernel gain on the real data and the post-hoc gain of about +0.2 bits are several times larger than anything these stable worlds produce, which points to a few patients with intense clusters or to slowly changing patient rates, not to a universal post-seizure kernel.

## Controlled check 2: null worlds (patients differ, no drift, no clustering)

Three null worlds on the real exposure structure. In all of them a patient's rate is constant (no drift, no clustering), and each simulated cohort is analysed exactly like the real data.

- **A (the required check):** patient rates drawn from the gamma distribution that M0 fits to the real data. It yields more seizures than the real cohort (about 1076 per cohort against 702), because in the real data high-rate patients were recorded for fewer hours, and about 19 patients per cohort with no seizure.
- **B:** as A, but each patient is redrawn until they have at least one seizure, as every real training patient does (about 1271 seizures per cohort).
- **C:** each patient's rate is their real seizure count divided by their real hours (about 692 seizures per cohort). This keeps the real spread, which is far from gamma, so M0 is misspecified in the same way as on the real data.

| null world | model vs M0 | replicates | pooled gain: mean (range), bits/seizure | pooled interval above 0 (false positive) | pooled interval below 0 | equal-weight interval above 0 | top-5-removed interval above 0 |
|---|---|---|---|---|---|---|---|
| A: gamma rates (matched to the real M0 fit) | M1 | 12 | -0.0067 (-0.045 to +0.001) | 0/12 | 2/12 | 0/12 | 0/12 |
| A: gamma rates (matched to the real M0 fit) | M2a | 12 | -0.0105 (-0.051 to +0.001) | 0/12 | 4/12 | 0/12 | 0/12 |
| A: gamma rates (matched to the real M0 fit) | M2b | 12 | -0.0151 (-0.051 to -0.005) | 0/12 | 8/12 | 0/12 | 0/12 |
| A: gamma rates (matched to the real M0 fit) | M2ka | 12 | -0.0034 (-0.012 to +0.003) | 0/12 | 3/12 | 0/12 | 0/12 |
| A: gamma rates (matched to the real M0 fit) | M2kb | 12 | -0.0061 (-0.014 to -0.001) | 0/12 | 6/12 | 2/12 | 0/12 |
| B: gamma rates, every patient forced to have >= 1 seizure | M1 | 11 | -0.0073 (-0.039 to -0.000) | 0/11 | 1/11 | 0/11 | 0/11 |
| B: gamma rates, every patient forced to have >= 1 seizure | M2a | 11 | -0.0117 (-0.047 to -0.000) | 0/11 | 6/11 | 0/11 | 0/11 |
| B: gamma rates, every patient forced to have >= 1 seizure | M2b | 11 | -0.0111 (-0.048 to -0.001) | 0/11 | 3/11 | 0/11 | 0/11 |
| C: each patient's rate = their real seizures / real hours | M1 | 11 | -0.0029 (-0.010 to +0.006) | 0/11 | 0/11 | 3/11 | 1/11 |
| C: each patient's rate = their real seizures / real hours | M2a | 11 | -0.0309 (-0.129 to -0.006) | 0/11 | 3/11 | 7/11 | 2/11 |
| C: each patient's rate = their real seizures / real hours | M2b | 11 | -0.0015 (-0.009 to +0.011) | 0/11 | 0/11 | 11/11 | 4/11 |

Reading of the null check:

- **Pooled statistic (the headline one).** Across the three worlds and all pre-specified models, the pooled interval lay wholly above zero in 0 of 126 model-replicates. Pooled gains are about zero and mostly slightly negative, the cost of the extra parameters: the largest single value was +0.011 bits per seizure and the most negative -0.129. The interval lay wholly below zero in 36 of 126; that is the richer model being correctly marked as slightly worse, not a false claim of gain.
- **Equal-weight statistic: not reliable.** Its interval lay above zero in 2 of 60 model-replicates in world A, 0 of 33 in B and 21 of 33 in C. With the real spread of rates (C) it reports a gain that is not there. This is the known trap in a slightly different coat: differences between patients are read as structure in time, because equal weighting lets the many low-count patients reward whatever shift in a and b the richer model happens to make.
- **Top-5-removed statistic:** above zero in 0 of 60 (A), 0 of 33 (B) and 7 of 33 (C).
- **Post-hoc L2k models on the same null data:** pooled interval above zero in 0 of 120; equal-weight in 29 of 120; top-5-removed in 2 of 120. The largest pooled null gain was +0.015 bits per seizure, against +0.225 on the real data.
- **Net:** on the real data only the pooled numbers should be read as evidence. They say: no gain from the pre-specified drift or kernel, and a gain from the post-hoc bounded kernel under the zero-gap assumption.

## Interpretation plots

- `results/p2ev_kernel.png`: learned kernel as a hazard ratio against time since a single seizure (10 min to 72 h), M2a and M2b, each with the five fold fits, plus the post-hoc last-seizure kernel. Green dots are the model-free observed/expected ratios from Result 3.
- `results/p2ev_drift.png`: drift multiplier against recorded hours for M1 and M2b with fold spread, and how many patients are still recorded at each point.

What the plots show:

- **Kernel, all-patient fits.** Hazard ratio at 1 min, 10 min, 30 min, 1 h, 4 h and 12 h after a single seizure: M2a 2.17, 1.45, 1.14, 1.10, 1.04, 0.98; M2b (plus 48 h) 2.11, 1.48, 1.18, 1.11, 1.03, 1.00, 0.99. Risk is roughly doubled right after a seizure and is back near 1 within about 1-4 h. Four of the five fold fits agree closely. The fifth, fitted without fold 4 (which holds sub-039 (75 seizures), sub-047 (63 seizures), sub-072 (20 seizures)), gives 0.96, 1.46, 1.59, 1.30, 0.98, 1.02, 0.99 for M2b: no immediate excess and a later, lower peak. The short end of the kernel is therefore set by two or three patients.
- **M2a cannot see far.** Nothing beyond 24.2 h (the longest run) can be learned, and little beyond a few hours; the shaded area is extrapolation.
- **Post-hoc last-seizure kernel (zero-gap)** at 1 min, 10 min, 30 min, 1 h, 4 h, 12 h, 48 h and 72 h: 7.57, 4.49, 2.72, 1.96, 1.05, 0.55, 0.44, 0.59. Above 1 for the first hour or two, below 1 from about 12 h on.
- **Drift.** M1 all-patient multiplier at 24, 48, 96, 144 and 192 recorded hours: 1.03, 0.99, 1.07, 1.15, 1.18; range over the five fold fits: 0.96-1.13, 0.89-1.06, 0.64-1.21, 0.38-1.35, 0.25-1.34. Up to about 96 h the curve stays near 1 and the folds roughly agree. After that they fan out widely, where only a handful of patients are still recorded.

## What this implies for Proposal 2

1. **Keep the patient-rate baseline; it is the indispensable part.** It is worth about 1.2 bits per seizure and puts 55% of all seizures into a tenth of the minutes. Any pre-ictal result on SeizeIT2 that is not compared against it is mostly measuring who the patient is. This supports the proposal's premise.
2. **Drop the population drift term f(tau), or change what it means.** No held-out gain, an in-sample gain of only +0.0024 bits per seizure, and no trend in the raw observed/expected ratios over the first three to four days. Recorded time since the first run is evidently not a usable stand-in for a taper schedule. If slow change matters it is patient-specific (see the deficit at long lags in Result 3), and a patient rate that gradually forgets old data would be the natural replacement.
3. **Do not build the kernel as written, in either form.** The proposal's additive kernel can make the intensity negative when it dips. The pilot's fix (kernel inside the exponent, summed over seizures) is explosive: it generalises no better than no kernel, and at the fitted values it is not a stable process. A workable design needs a bounded effect, for example a kernel of the time since the last seizure only (the post-hoc model), or a non-negative additive excitation with a separate multiplicative refractory factor.
4. **Expect clustering to explain little.** The best estimate, post-hoc and zero-gap only, is 0.2 bits per seizure against 1.2 for the patient rate. Result (b) of the proposal ("drift and clustering explain the skill, and the model measures how much") would read, for this cohort: the patient rate explains most of it, drift none, clustering a little and mainly in a handful of patients. That is a legitimate finding but a thin one.
5. **Fix the combination rule before adding physiology.** Multiplying an updating patient rate by drift, kernel or physiology terms double counts: seizures set off inside a cluster are also taken as evidence of a high baseline. In the recovery simulations with fixed patient rates even the true drift and kernel weights did not beat M0. The rate update should use the multiplier-weighted exposure, or the patient effect should be a proper random effect.
6. **For the physiology test (M3 against M2), use M0 plus a bounded kernel as the reference.** Keep the pre-fixed requirement that the gain survives on seizures with no seizure in the previous 4 h: risk is raised for one to two hours after a seizure, so post-seizure physiology is a live confound. Judge it on the pooled statistic only; the equal-weight statistic gave false positives in the null.
7. **The run-boundary problem is real.** Half of the runs are an hour or shorter, so the kernel that respects run boundaries keeps losing its history, and everything learned about lags beyond a few hours rests on the zero-gap assumption. Recovering true run start times from the source would matter more than any modelling refinement here.

**Is Proposal 2 worth building?** The events-only scaffold is cheap and partly necessary: M0 plus a bounded short kernel is the baseline every later claim has to be measured against. On its own it is not a paper. Proposal 2 stands or falls on the physiology term, which this pilot did not test. What the pilot does fix is the bar physiology has to clear: about 1.2 bits per seizure of skill that comes from patient identity, and roughly 0.2 more from the timing of recent seizures.

## Limits of this pilot

- Events only, 96 training patients, 701 event bins. Five patients hold 44% of the seizures, so every pooled number depends on a handful of people; that is why the intervals are wide.
- The bootstrap resamples patients with the fold fits held fixed. It does not include the variability of refitting.
- The fit that leaves fold 4 out differs visibly from the other four (kernel plot): the fitted kernel depends on which high-count patients are in the training set.
- M0 as the task defines it uses seizure counts from earlier runs. That is a history sum across run boundaries; it needs no gap lengths, but it is not strictly inside hard rule 4.
- The last bin of each run is shorter than a minute and its true length is used as exposure (the task text says 1 min for every bin). T_before is recorded hours, including the few minutes inside seizures. A numerical guard caps the expected onsets per bin at e^3; held-out predictions never reached it.
- Not in the original task list, added here: the post-hoc L2k models (chosen after seeing the results), null worlds B and C, the refit without the top five patients, and the within-patient and top-1% forecasting figures.
- The recovery truths had to be weak to be stable, so the recovery check does not cover effects as strong as the clusters in the real top patients.
- Replicate counts are small (20-30 per null world, 8-10 per recovery world), so false-positive rates are known only roughly.
- Optimiser check on the real data (`scratch/p2ev/t6.py`, not part of the pipeline): an independent re-evaluation of the likelihood matches, a restart from a distant starting point reaches the same optimum, and the largest gradient component over all fold fits is 0.008 nats.

