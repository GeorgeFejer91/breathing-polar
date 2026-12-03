---
title: How closely can Polar H10 track the paced breathing waveform?
layout: default
---

# How closely can Polar H10 track the paced breathing waveform?

**Polar reached a signed correlation of 0.913 with the paced target on 24 reserved trials. Vernier reached 0.938 on the same samples.** A version that attenuates the display when chest motion subsides retained **0.909** and is the candidate for a live paced-feedback test. **Neither setup nor tracking needs a Vernier belt.** The wearer breathes normally for 30 seconds with the Polar H10 on, then follows a software-generated visual cue for 20 seconds. The cue depends only on elapsed time. The tracker then runs from Polar acceleration alone. A regression test erased the recorded belt, stored target and all paired-calibration projections and reproduced the same fitted weights and sample-by-sample outputs. [Belt-independence test](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/test_polar_paced_tracker.py)

The result concerns the shared six-breath/min rhythm. The guarded Polar waveform correlated **0.860** with the actual belt waveform. After removing the regular paced cycle from both, their residual correlation was **0.077**. These measurements support tracking the pacer more strongly than tracking individual departures in breath timing or shape.

## Same-sample comparisons

[Plot all three variants on a scored trial](../../?plot=harmonic#screen-box) · [Open the leaderboard for these 24 trials](../../?benchmark=reserved#feedback-benchmark)

| Waveform | Against target | Against Vernier |
| --- | ---: | ---: |
| Vernier belt | 0.938 | 1.000 |
| Previous 10 s paced tilt | 0.649 | 0.615 |
| Two tilt signals, paced harmonic fit | **0.913** | **0.864** |
| With motion guard | **0.909** | **0.860** |
| With motion guard and off-rate fallback | 0.907 | 0.856 |

Sixteen of the 24 individual trials reached 0.90 against the target with the guard. On Pilot 1 the guarded result was **0.888** versus Vernier’s **0.891**. On Pilot 2 it was **0.931** versus **0.985**. Across all **70** trials following the initial setup trial, the same frozen guarded recipe scored **0.887** against the target and **0.836** against Vernier. The original paced tilt and Vernier scored **0.659** and **0.933** against the target on that larger set. Guarded target correlations on the reserved repeats ranged from **0.862** for deep breathing with the gray target to **0.939** for deep breathing with the color target.

## What was held out

The recordings contain 36 trials per pilot across six breathing-depth and feedback conditions. Polar motion in the first chronological trial of each pilot supplied the paced setup example. The fit generated its own cue from elapsed seconds. We compared **7,243** settings on the remaining 70 trials. Another **324** settings could consume up to three chronological trials of setup, so the common comparison of **7,567** settings used trials 4–36 in each pilot.

Of these settings, **4,811 required no Vernier calibration**. On that common set, **42 trials** from repetitions 1–4 selected the belt-free recipe with the highest condition-balanced target correlation. Optimizing agreement with the actual belt across *all* settings on those 42 trials selected the same recipe. Repetitions 5 and 6 in every condition supplied the **24 reserved trials**. Each wearer’s fit used only their initial setup. These pilots also informed earlier tracker development. The repetition split measures transfer to other trials of the same wearers, and the later guard and fallback checks are exploratory.

Selecting a belt-free recipe using just the opposite pilot produced target correlations of **0.856** on Pilot 1 and **0.712** on Pilot 2 across the 66 common trials. Choosing among all recipes using the opposite pilot allowed a paired-calibration recipe that reversed sign on Pilot 2 (−0.605). The best development-selected option requiring no personal setup at all scored **0.619** against the target on the 24 reserved trials. A stable 0.90 result on a new wearer remains open.

## How the tracker works

**Plain language.** Two signals describe how the chest strap tips. One measures tilt along the strap’s X axis relative to its recent position. The other follows the main direction of chest motion across all three axes. Thirty seconds of uncued Polar data sets the scale of the second signal. The display draws a unitless cue from its own clock, `0.5 + 0.25 × sin(2π × 0.1 × elapsed seconds)`. Twenty seconds following the pacer teaches the tracker how to combine their current position and phase. During a trial, the sensor determines the amplitude and phase of a six-breath/min estimate. No trial target, belt reading or target phase enters the tracker.

**Technical calculation.** At 10 Hz, take the mean of the last 12 samples of the latest available 36-sample, 100 Hz XYZ packet. Gaps over 0.75 s reset state. Smooth for 0.2 s and normalize XYZ. The first level is 0.5 plus negative X tilt relative to its 6 s trailing mean, divided by 0.04. The second uses a negative-X-anchored tangent PCA projection with 4 s gravity and 8 s covariance time constants. Divide it by 1.4 times its uncued 5th–95th percentile width (floor 0.005), then add 0.5.

For each level, apply `0.2 × tanh((level − 0.5) / 0.2)`. Estimate an intercept and two 0.1 Hz sinusoidal coefficients with exponentially decreasing weights and a 20 s time constant. At a trial start or after a gap, initialize the missing past with the first fresh measurement. Center the four setup features, scale each cosine/sine pair by its joint RMS (floor 0.01) and fit the centered setup cue by ridge regression with penalty 0.003 times the trace of the scaled Gram matrix. Freeze the four weights. If their projection gives displacement `y` and its quarter-cycle component `q`, the level is `0.5 + 0.2 × y / max(0.10, hypot(y, q))`. Amplitude compression limits how much breath depth this level can convey.

**Sources.** The paced harmonic fit, setup and guard are study-developed. The second tilt input adapts recursive, constrained PCA work on chest accelerometry. The authors’ subsequent neural estimator compared respiratory effort during sleep using delay-compensated training references. We scored original-time signed waveforms in seated paced trials. [Streaming implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_paced_tracker.py) · [Schipper et al., recursive PCA](https://doi.org/10.1088/1361-6579/abf01f) · [Schipper et al., neural effort estimator](https://doi.org/10.1016/j.bspc.2023.104726)

## Holds, rate changes and individual breaths

**Motion guard.** Smooth each limited tilt signal with a 0.35 s time constant. Compute each axis’s peak-to-peak range over the past 2 s and take their Euclidean norm. Multiply displacement by this value divided by a quarter of its setup median (threshold floor 0.0001, gain capped at 1). When both projections were frozen after 60 s of simulated oscillation, the last excursion greater than 0.02 of the display range occurred **2.5 s** into the hold. Without the guard it occurred at **59.4 s**. In a separate raw-XYZ simulation with 2 mg of sensor noise, a stationary hold still produced excursions up to **0.132** between 20 and 40 s after motion stopped at the paced rate.

**Off-rate fallback.** An optional eight-frequency filter bank monitors both Polar levels. After 8 s it blends toward a direct setup-fitted tilt projection if another rhythm has more power than 6 breaths/min. In the 2 mg simulation the guarded, fixed-rate fit scored **−0.650** at 10 and **−0.153** at 14 breaths/min. The fallback reached **0.715** and **0.760**. Human recordings cover only 6 breaths/min. [Filter bank, blend and setup settings](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_paced_tracker.py)

**Breath-specific agreement.** On the reserved trials, we compared each guarded estimate to its own belt and then to the other repetition’s belt from the same wearer and condition, aligned by trial time. On their shared samples the signed correlations were **0.861** and **0.855**. We also removed an independently fitted intercept, sine and cosine at 0.1 Hz from both signals within each trial. The remaining correlation was **0.077**. A short regression trained on the opposite pilot’s belt deviations increased this to **0.090**, with target correlation **0.912** and belt correlation **0.864**. The opposite-pilot belt fit was a diagnostic comparison. The recommended tracker uses only the wearer’s Polar readings for its fit. The assay has little evidence for recovering breath-specific detail beyond the shared rhythm.

## How the search was scored

**Plain language.** The benchmark compares waveform shape, direction and timing. A waveform that rises on exhalation loses credit. Every method and the belt comparator see the same scored seconds. The target describes the instructed breathing pattern, and the Vernier belt measures chest effort.

**Technical calculation.** Use the longest common continuous span of at least 30 s on each trial’s 10 Hz inference clock. Hold the last emitted target position and interpolate the two bracketing belt observations across gaps up to 0.3 s. Score unclipped levels with signed Pearson correlation at their recorded alignment. Compute the median within each pilot and condition, then average the six conditions and two pilots equally. The full 70-trial comparison contains 27,931 matched time points. Quantized public timestamps, within-trial boundaries and belt interpolation give small differences from the native-stream benchmark. All replay scores here use the same public reconstruction.

The search covered single projections and projection blends, bandpass and slope compensation, repeated-cycle averaging, fixed and signal-selected harmonic fits, amplitude compression, and setup-trained harmonic and finite impulse response regressions. Initial paired-belt methods were eligible only in the comparison that allowed that setup. The uncertainty that matters most is transfer between wearers, remounts and breathing rates. The next validation needs a new recording with measured packet timing, an independent respiratory reference, holds and changes of pace.

**Sources.** The search and scoring code records each parameter grid, split, aggregate result and input checksum. Individual trial scores stay in the local analysis directory. [Reproducible benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_polar_correlation.py) · [Aggregate results](scores.json) · [Earlier Polar-only comparison](../)
