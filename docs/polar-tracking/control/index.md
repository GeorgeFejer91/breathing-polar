---
title: Can Polar follow changes in breathing depth?
layout: default
---

# Can Polar follow changes in breathing depth?

The existing fast Polar readout gave the closest overall match to Vernier
of the three estimates tested here. A new acceleration correction reproduced
a little more of each rise and fall, but missed more of the timing. A
different method learned the direction of breathing from a minute of rest
and struggled to carry that direction forward to later trials.
[Compare all three waveforms in the replay](../../?plot=control#axis-comparison)

## What the two pilots measured

The 24 reserved paced trials come from two wearers, with each wearer and
condition equally weighted. The difference scores compare attempts 5 and 6
at the same cue in each of 12 pairs. A difference gain of 1 would mean that
the estimated change between attempts grew one setup unit per unit of
measured belt change. The two wearers saw Vernier-driven feedback during the
original paced experiment.

| Polar readout | Vernier r | Phase locking | Rise / fall gain | Difference r | Difference gain |
|---|---:|---:|---:|---:|---:|
| Fast Polar | 0.700 | 0.905 | 0.417 / 0.436 | 0.182 | 0.195 |
| Radial correction | 0.663 | 0.858 | 0.457 / 0.466 | 0.179 | 0.222 |
| SOBI tilt | 0.441 | 0.911 | 0.426 / 0.438 | 0.140 | 0.229 |

During the final three-minute baselines, the target stream was silent. In
Pilot 1, the radial correction reproduced 1.003 times the Vernier rise and
1.000 times the fall, but averaged 0.927 setup spans above the belt. In
Pilot 2 it reproduced 0.396 of the rise and 0.371 of the fall. Its respective
correlations were 0.576 and 0.585. SOBI tilt reached 0.665 and 0.428, and
averaged roughly one span high in both people. The plotted traces retain
these offsets. [View both complete baselines](../../?plot=control#axis-comparison)

## Radial correction

**Plain language.** The fast Polar estimate uses the way the strap tilts.
This variant also measures a short change in the *strength* of acceleration.
That change can reflect the chest speeding up or slowing down as it moves.
After the motion settles, the strap angle supplies the steady level.

**Technical calculation.** At 10 Hz, sum the change in acceleration
magnitude over two successive 0.8 s moving sums with time-step weighting.
Subtract the corresponding result delayed by 0.8 s to remove constant
acceleration bias. For ideal motion along gravity this gives a third finite
difference of displacement. Fit its scale to the same difference of the
known 20 s setup cue with a 10% energy penalty. During tracking, apply
one quarter of the discrepancy from the fast tilt estimate’s third difference,
limiting the added term to ±0.25 setup spans. The output itself can pass
beyond the setup range. After a gap, retain direct feedback until 2.4 s of
continuous shared input are available. Across the same trials, removing
the acceleration contribution gave r = 0.662. Most of the change in the
waveform came from the tilt history.

**Sources.** This causal H10 implementation uses only recent measurements.
Earlier work on displacement estimation used an IMU and a Kalman smoother
and reported reduced accuracy at slower breathing frequencies.
[H10 implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_translation.py) · [Johnson, Pianosi and Rajamani (2022)](https://experts.umn.edu/en/publications/estimation-of-three-dimensional-thoracoabdominal-displacements-du/)

## SOBI tilt

**Plain language.** During a minute of rest, the Polar looks for motions that
repeat over different lengths of time. It chooses the direction whose
movement most consistently falls in the breathing-frequency range. It then
freezes that direction, sign and scale. The wearer can move beyond the levels
observed during setup and hold a measured angle.

**Technical calculation.** In the plane perpendicular to mean gravity,
whiten the two tilt coordinates and jointly diagonalize their lagged
covariances at 0.3, 0.6, 1, 1.5, 2.5 and 4 s. Select the component with
the greatest share of setup power between 0.06 and 0.55 Hz. Use the
strap’s negative X axis to assign sign, and the earlier Polar range capture
to set midpoint and scale. Apply the projection with a causal 0.2 s
exponential smoother at gain 1. A simpler matched principal-component
projection reached paced r = 0.463. Working directly on all three raw
accelerometer coordinates gave SOBI r = 0.437. No belt enters either fit.

**Sources.** The separation stage adapts second-order blind identification
(SOBI). The respiratory component selection and fixed display mapping were
tested on the two original Polar recordings.
[Polar implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_blind_axes.py) · [Belouchrani et al. (1997)](https://doi.org/10.1109/78.554307)

## How much information did recent Polar motion carry?

As a diagnostic, train a separate regression for each person with access
to their earlier Vernier data. Each fit used 18 trials through trial 19,
before either wearer’s first reserved trial. Using raw XYZ at six times
from the present to two seconds back gave these results on the 12 reserved
trials per person. This diagnostic requires same-wearer belt calibration.

| Earlier-belt fit | Whole waveform r | Difference r | Difference gain |
|---|---:|---:|---:|
| Pilot 1 | 0.819 | 0.494 | 0.583 |
| Pilot 2 | 0.754 | 0.032 | 0.027 |

Even allowing a separate linear projection to see the belt difference
it was evaluated against, the average maximum difference correlation
was 0.719 in Pilot 1 and 0.431 in Pilot 2. These bounds apply to these
18 inputs on these records. In each of six pairs per wearer, we randomized
the phases of the belt difference 64 times while preserving its frequency
content and repeated the same fit. The six within-pair 95th percentiles
averaged 0.658 and 0.477. Pilot 1’s measured value was above this descriptive
comparison and Pilot 2’s was below it.
[Timing splits, features and diagnostic scores](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_axis_information.py)

## What happened on holds?

In simulated H10 packets, a strap that kept its tilt during a high or low
hold gave distinct sustained levels. On four-second high and low holds the
radial estimate averaged 1.881 and −0.877 in the last second, with residual
movement of 0.023 and 0.043 spans. On nine-second holds it settled at 1.89
and −0.89. When the simulated
chest moved vertically through the same positions while the sensor kept
a constant orientation, both holds ended at 0.50. At constant orientation,
a stationary accelerometer reads the same gravity vector at either height.
[Simulated transitions and holds](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_translation.py)

Two public recordings from other devices pair an inertial signal with a
strain gauge and distinguish holds after inhaling and exhaling. In the two
mixed-pattern test files, the smoothed estimate ranked every scored high
hold above every scored low hold. Only post-setup bouts lasting at least
four seconds qualified. The measured high–low separation was
1.15 times the gauge separation for iNode (3 high and 3 low holds) and
1.51 times for WitMotion (2 high and 5 low). These estimates use each
sensor’s own starting range. WitMotion supplied a scalar tilt signal.

The gauge often moved during the labeled high holds. Requiring its
5th–95th percentile range to stay within 10% of its setup range during
the first four seconds left **zero qualifying high holds** in either test
file. At a 20% threshold, one high and five low holds qualified in the
WitMotion file. From the first to the last one-second mean within that
four-second window, its smoothed signal fell 0.401 setup spans while the
gauge fell 0.067. The recordings provide
evidence about level ordering on these devices. H10 performance during
an airflow-verified four-second hold still requires a wearer recording.
[Dataset and recording protocol](https://www.nature.com/articles/s41597-025-04625-5) · [Hold analysis](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_signed_plateaus.py) · [Polar wearer protocol](https://github.com/GeorgeFejer91/breathing-polar/blob/main/preregistration/respyra-h10-validation.md#wearer-directed-bio-responsiveness-development-block)

For a new H10 box-breathing recording, the scorer now compares the
separation between independently verified high and low holds in the
Vernier belt, the emitted Polar estimate and the participant’s display.
In a software test, Polar retained the full separation (gain 1.00), while
clipping at the screen edges reduced the displayed gain to 0.714.
[Score a wearer-directed recording](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#score-a-wearer-directed-recording)
