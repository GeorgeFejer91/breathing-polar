---
title: Tracking expansion and contraction with Polar H10
layout: default
---

# Tracking expansion and contraction with Polar H10

[Faster direction detection benchmark](refinement/)

A direction detector can ignore a brief reversal by requiring opposite
evidence before switching. It observes the recent Polar chest-motion trend
and keeps its current state while the evidence is weak. This decision rule
can stabilize a direction indicator. The continuous waveform can still move
within that state.

The direction window only sees data already received. The transition can
appear later because an opposite trend has to persist. A fixed detector
polarity also matters. A reversed waveform can make the detector label
expansion as contraction for an entire trial.

## Benchmark

The two best stability settings cut short flip-backs by **88–91%** compared
with the previous detectors. They improved turn detection within a
two-second matching window and incurred a timing cost. The replay measured
70 trials, 833 eligible belt turns, and 7,728 source and rule combinations.

| Polar direction detector | Balanced accuracy | Turn F1 |
| --- | ---: | ---: |
| Previous paced setup | 72.0% | 0.439 |
| **10 s paced setup with reversal guard** | **69.3%** | **0.597** |
| Previous zero-setup detector | 69.3% | 0.433 |
| **Fixed-mount rolling tilt PCA with reversal guard** | **69.2%** | **0.593** |

- **With a dedicated Polar-only setup.** Fit the [10-second paced tilt projection](../#runtime-settings-for-the-next-study)
  using the first cue and accelerometer data. Freeze its weights and gain.
  Use the change in projected level over **1.2 s** for expansion or contraction.
  Short flip-backs fell from **23.35 to 2.02 per minute**, and unmatched
  predicted turns fell from **33.73 to 9.86 per minute**. Typical absolute
  matched-turn offset increased from **0.45 to 0.88 s**.
- **Without dedicated setup.** Use the same strap orientation as the pilots.
  Smooth XYZ with a 0.2 s exponential filter and normalize it to unit length.
  Project normalized tilt through a causal **0.04–0.45 Hz bandpass** and a
  **16 s rolling PCA** updated once per second. Orient and blend the
  projection toward negative X. Scale it by dividing by 0.04 and adding 0.5,
  then use the level change over **0.3 s**.
  Short flip-backs fell from **22.59 to 2.75 per minute**, and unmatched turns
  fell from **30.40 to 9.57 per minute**. Typical absolute matched-turn offset
  increased from **0.47 to 0.83 s**.

Both use a 10 Hz clock. Compare the slope with 15% of its trailing
12-second RMS, with an RMS floor of 0.005 waveform units/s. Require two
consecutive updates past that threshold in the new direction and at least
0.8 seconds since the last declared switch. Keep the current state in the
deadband. Use an unknown state on startup or stale data and requalify using
fresh samples. Use the same 0.75 s packet freshness limit as the waveform
benchmark. Both winners returned a direction on all scored samples in these
recordings. They matched 64% of eligible reference turns within two seconds,
compared with 70% for the previous paced detector and 69% for the previous
fixed-mount detector.

For a faster starting point, the paced detector with a **0.8 s** slope window
and the same guard reached **70.7%** balanced accuracy, **0.574** turn F1
and **0.75 s** absolute offset. With no setup, the simpler negative-X tilt
with a trailing six-second baseline, a **0.5 s** slope and the same guard
reached **70.1%**, **0.552** and **0.64 s**, respectively. These alternatives
were selected retrospectively from the same benchmark.

## Comparison with previous detectors

The improvement depends on what the biofeedback needs. At a stricter
**one-second** turn tolerance, turn F1 went from **0.351 to 0.386** without
setup and from **0.396 to 0.357** with paced setup. Within two seconds both
new methods exceeded the earlier paired Vernier FIR's **0.468** turn F1.
The paired FIR kept a higher **74.3%** pointwise direction accuracy.

On the common 48 later trials, the earlier logistic model trained on paired
Vernier trials from the same session retained **87.5%** pointwise accuracy.
The two new methods scored **71.6%** without setup and **72.4%** with paced
setup. Their turn F1 scores of **0.614** and **0.607** were close to the
paired logistic model's **0.602**, with typical absolute matched-turn offsets
of **0.83 s**, **0.82 s** and **0.50 s**, respectively. The logistic
comparison uses three chronological training blocks with earlier Vernier
labels. It answers what is possible when each recording has that reference.

Opposite-recording selection was weaker than the pooled choice.
Balanced accuracy was **59.8%** without setup and **63.3%** with paced setup.
Deliberately negating either fitted waveform after setup dropped balanced
accuracy to about **31%** while leaving the short flip count unchanged.
Smoothing cannot correct sustained polarity inversion. Use the same
mounting orientation for zero-setup deployment and verify polarity on
remounts before treating it as reliable.

In the simulated 6, 10 and 14 breaths/min jitter screen, the guarded rules
also reduced short flip-backs with a timing cost. The simulated signal used
known turn times, Gaussian noise and brief pulses. These checks complement
the seated paced recordings. They leave spontaneous breathing and motion
for prospective validation.

## How direction was scored

Both pilots used 6 breaths/min pacing. The first trial supplied a retrospective
proxy for a Polar-only setup with the visual pacing cue. Every method was
scored on the same 35 later trials in each recording, with six conditions
weighted equally. The candidate rules use only Polar acceleration during
tracking. Vernier was used offline to label belt expansion and contraction.
Directional balanced accuracy weights expansion and contraction equally.
Unknown predictions count as errors on direction-labeled samples.

A belt turn requires two sustained, opposite-direction runs of at least
0.5 seconds on each side. The midpoint between those runs is the reference
time. A predicted turn must enter the same direction within two seconds and
match only one reference turn. Turn F1 combines precision and recall.
A short flip-back is an excursion of at most 0.8 seconds surrounded by
the opposite state. An unmatched turn is a prediction with no matched belt
turn. Absolute timing offsets are computed from matched turns and can look
small when many turns are missed. Typical offset averages the condition
medians equally across both recordings. The reference measures belt tension.
Its turns include local motion and do not establish airflow reversals.

The reported fixed winners maximize the mean of directional balanced accuracy
and turn F1 over the two pilot recordings. Opposite-recording selection
chooses the source and settings on one pilot and tests them on the other.
Both analyses reuse the exploratory pilots. The inferred packet clock leaves
sensor-to-screen delay unmeasured.

[Waveform benchmark and paced setup](../) · [Reproduce the direction benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#polar-only-direction-and-false-reversal-benchmark)
