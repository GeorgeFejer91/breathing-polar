---
title: Tracking breathing with Polar H10 alone
layout: default
---

# Tracking breathing with Polar H10 alone

The original **10-second paced setup followed by a Polar-only chest-tilt filter** uses Polar acceleration and the study's breathing cue. Once setup ends, the displayed level uses only current and past accelerometer packets. On the two pilot recordings it achieved signed Vernier correlations of **0.737 and 0.568**, with expansion/contraction balanced accuracy of **78% and 65%**.

A subsequent search reached **0.909** against the six-breath/min target on 24 reserved trials with a motion guard. Vernier reached **0.938** on the same samples. [Paced waveform results, hold test and limits of breath-specific tracking](correlation/)

[Expansion and contraction detection benchmark](direction/)

## How much calibration matters

The same 70 tracking trials, 35 per recording, were used for each comparison. The first trial supplied the paced-setup proxy and was reserved across all comparisons. The candidate bank compared 403 combinations of filter, axis or polarity, display gain and setup duration. In each direction, hyperparameter selection used the other recording. Methods with dedicated setup used the receiving recording's setup interval to initialize their prescribed parameters. Each table cell lists the results for pilots 1 and 2 in that order.

| Setup | Signed r | Direction accuracy |
| --- | ---: | ---: |
| None | 0.188, −0.251 | 52%, 45% |
| Donor FIR, no setup | −0.198, 0.140 | 40%, 56% |
| Uncued Polar, 5–30 s | −0.026, −0.240 to −0.234 | 47%, 46% |
| **Paced Polar, 10 s** | **0.737, 0.568** | **78%, 65%** |
| Paced Polar, 20 s | 0.729, 0.492 | 75%, 61% |
| Paced Polar, 30 s | 0.719, 0.462 | 71%, 61% |
| Paired Polar and Vernier | 0.668, 0.460 | 76%, 61% |

The best fixed zero-setup recipe found by looking at **both** pilots was negative X chest tilt minus a trailing six-second mean, scaled with a fixed 0.04 span on the normalized tilt axis. It averaged **0.540** signed correlation, **69%** direction accuracy and **1.16 s** absolute waveform offset. The two-recording search used both scores to pick this axis and filter. It is a useful candidate for a controlled mounting protocol. Selecting polarity and filter settings on one pilot alone transferred poorly.

The best fixed uncued setup used recursive tangent PCA and a 30-second Polar-only range. Its average signed correlation was **0.537** and direction accuracy **68%**. The 5-, 10-, 15- and 30-second windows were centered in the recorded calibration interval using the start and end markers. They are proxies for a dedicated uncued setup. That setup can estimate signal scale and an axis of motion. A variance-based axis alone leaves two possible signs.

Rate and cycle timing can be estimated without fixing that sign. Signed expansion/contraction and relative depth have additional requirements. The old replay's short calibration FIR, signed tilt, recursive PCA and projected waveform alternatives all use initial paired Vernier data for some combination of orientation, polarity, scale or regression coefficients. The trial gain is a display transform. The Phan-derived event rate is available from Polar data alone after its automatic baseline warm-up. It provides event counts and a rate with a different latency and output than the signed feedback waveform. [Replay signal definitions](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#central-waveform-reference-csv)

## Runtime settings for the next study

1. Average the most recent 120 ms of acceleration inside each received packet. Use the latest packet on a 10 Hz clock. Treat packets older than 750 ms as unavailable and reset the filter history when fresh data resumes.
2. Smooth XYZ with a 0.2 s exponential filter, normalize to a unit vector, and subtract its trailing 12 s mean. The mean uses available history while the filter starts up. Form a feature vector from the current three components and their values 0.3 and 0.6 s earlier.
3. For the first 10 seconds, pair the features with the paced cue. Center those features and the cue, solve ridge regression with the penalty set to 0.01 times the trace of the feature covariance sum, and normalize the coefficients to unit length. Freeze those coefficients and the gain when setup ends. Apply the projection using Polar data alone.
4. Let the display span be 2.8 times the 5th–95th percentile width of the setup projection, with a lower bound of 0.010 on this scale. Set the display midpoint to 0.5. The benchmark scores the unclipped level. A study screen can clamp that level to its visible range.

Halving the original setup-derived gain reduced the share of samples outside the display range from about **19% to 1.4%**. Normalized waveform RMSE fell from **0.291 to 0.225**. Signed correlation and direction accuracy stayed the same. The gain improvement changes display amplitude and avoids saturation. The paced fit provides the improvement in tracking shape and direction.

## What the pilot evidence supports

The 10-second paced candidate had mean absolute waveform offset of **0.65 s**, based on unshifted causal estimates and a separate signed cross-correlation diagnostic. The 20-second setup had a slightly smaller offset of **0.57 s** and weaker waveform and direction scores. Correlations and direction accuracy in the table use the original timestamps. Positive offsets mean the estimate trails Vernier. The lag diagnostic searched within ±2 s, and offsets at the search limit are flagged in the analysis output.

The Vernier signal is a reference for chest expansion and contraction. The first-trial paced setup is a retrospective proxy because the original trial was conducted under the existing Vernier-based protocol. There are two recording-level units, one paced rate in the human data (6 breaths/min), and an inferred packet clock. Simulations at 6, 10 and 14 breaths/min tested a short packet gap, a hold and a reversal of the sensor's expansion direction. At each simulated rate, the paced setup recovered the sign for both simulated orientations. The fixed no-setup candidate reversed when the simulated sensor direction reversed. Hardware-to-screen delay, breathing in motion, unpaced breathing and airflow phase require new recordings.

The next study can compare a frozen 10-second paced Polar setup with the fixed negative-X baseline using consistent strap mounting. Log physical packet arrival and display times and use an independent reference during validation. During the biofeedback experiment, only the Polar needs to drive the display.

[Reproduce the benchmark from the local pilot exports](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#polar-only-biofeedback-benchmark) · [Open the pilot replay](../)

### Sources

- Schipper et al. (2021). Estimation of respiratory rate and effort from a chest-worn accelerometer using constrained and recursive principal component analysis. [University publication record](https://research.tue.nl/p/en/research-outputs/estimation-of-respiratory-rate-and-effort-from-a-chest-worn-accel)
- Schipper et al. (2023). A deep-learning approach to assess respiratory effort with a chest-worn accelerometer during sleep. [Full text](https://pure.tue.nl/ws/portalfiles/portal/293605002/1_s2.0_S1746809423001593_main.pdf)
- Kassis et al. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. [arXiv](https://arxiv.org/abs/2609.00065)
