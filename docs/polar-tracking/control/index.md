---
title: Can Polar follow changes in breathing depth?
layout: default
---

# Can Polar follow changes in breathing depth?

During two setup breaths, the Polar H10 measures how the chest strap tilts as
the wearer breathes. A version that adds pauses to a copy of those setup
breaths reproduced about 79% of the Vernier belt’s rise and fall on 24 later
paced trials. Its correlation with Vernier was 0.757. During uncued rest,
it often missed small changes and moved during all 18 intervals when the
belt was low and steady.
Setting the middle height from normal-depth setup breaths reduced the average absolute error at Vernier’s peaks from 0.734 to 0.562 setup spans and at troughs from 0.778 to 0.606. All of that improvement came from Pilot 1. [Plot the normal-breath midpoint against Vernier](../../?plot=control&readout=control_stage_normal_center&pilot=1&condition=normal&repeat=5#waveform-comparison)

## What does “bio-responsive” mean here?

For this project, a bio-responsive readout should let a wearer choose when to rise, how far to go, how long to hold, and when to return. The tracker estimates tilt in two directions. When both readings settle and their recent history clears, the timing correction reaches zero. If `q` is the resulting tilt along the calibrated breathing direction, the output holds at `0.5 + gain × (q − midpoint)`, plus the fixed offset when normal-midpoint setup is used. The gain is fixed and positive. A larger sustained `q` gives a higher settled level, including past the setup guides. Sideways movement can still affect the timing correction while `q` stays constant. Tracking uses no breathing clock.

The remaining question is what movement the H10 actually measures. If the strap tilts while a person holds their breath, the feedback can move too. We check that separately using agreement with Vernier over time, the fraction of each rise and fall reproduced, and steadiness and height error during quiet intervals. The two archived wearers saw Vernier-driven feedback. Deliberate high and low holds and freely chosen changes while watching Polar still need a wearer recording. [Explore the quiet intervals](../../?plot=control#quiet-window-replay)

## What the two pilots measured

The 24 reserved paced trials come from two wearers, with each wearer and
condition equally weighted. The difference scores compare attempts 5 and 6
at the same cue in each of 12 pairs. A difference gain of 1 would mean that
the estimated change between attempts grew one setup unit per unit of
measured belt change. The two wearers saw Vernier-driven feedback during the
original paced experiment.

| Waveform | Vernier r | Phase locking | Rise / fall gain | Difference r | Difference gain |
|---|---:|---:|---:|---:|---:|
| Fast Polar | 0.700 | 0.905 | 0.417 / 0.436 | 0.182 | 0.195 |
| Two-breath setup | 0.700 | 0.912 | 0.427 / 0.447 | 0.194 | 0.225 |
| Two-breath setup · calibrated gain | 0.731 | 0.900 | 0.721 / 0.731 | 0.232 | 0.418 |
| Two-breath setup · matched timing | 0.743 | 0.923 | 0.774 / 0.783 | 0.228 | 0.434 |
| Repeated tilt direction | 0.711 | 0.917 | 0.721 / 0.726 | 0.244 | 0.474 |
| Rest-adjusted tilt · either midpoint | 0.752 | 0.923 | 0.778 / 0.781 | 0.249 | 0.478 |
| Rest-adjusted tilt · pause-trained | 0.757 | 0.925 | 0.790 / 0.794 | 0.247 | 0.476 |
| Pause-trained tilt · normal-breath midpoint | 0.757 | 0.925 | 0.790 / 0.794 | 0.247 | 0.476 |
| Completed-packet history | 0.745 | 0.922 | 0.729 / 0.751 | 0.226 | 0.405 |
| Localized motion correction | 0.729 | 0.913 | 0.734 / 0.732 | 0.221 | 0.420 |
| Radial correction | 0.663 | 0.858 | 0.457 / 0.466 | 0.179 | 0.222 |
| SOBI tilt | 0.441 | 0.911 | 0.426 / 0.438 | 0.140 | 0.229 |
| Recorded cue alone | 0.938 | 0.986 | 0.699 / 0.726 | 0.008 | 0.006 |

During the final three-minute baselines, the target stream was silent. In
Pilot 1, the radial correction reproduced 1.003 times the Vernier rise and
1.000 times the fall, but averaged 0.927 setup spans above the belt. In
Pilot 2 it reproduced 0.396 of the rise and 0.371 of the fall. Its respective
correlations were 0.576 and 0.585. SOBI tilt reached 0.665 and 0.428, and
averaged roughly one span high in both people. The plotted traces retain
these offsets. [View both complete baselines](../../?plot=control#axis-comparison)

### How close are the highs and lows?

**Plain language.** Pause-trained Polar reproduced about 79% of a typical rise or fall, yet in one wearer the whole trace sat high. At the times when Pilot 1’s Vernier belt reached its lows, its average level was −0.015. Polar averaged 1.368 at those same moments. Pilot 2’s corresponding levels were 0.143 and 0.253. On this fixed scale the low and high setup guides are one unit apart. [Compare peak and trough height errors for every waveform](../../?plot=control#control-benchmark-title)

| Reserved paced trials | Vernier at peaks / troughs | Pause-trained Polar at those times | Mean absolute error at peaks / troughs |
|---|---:|---:|---:|
| Pilot 1 | 0.944 / −0.015 | 2.115 / 1.368 | 1.171 / 1.383 |
| Pilot 2 | 0.882 / 0.143 | 0.867 / 0.253 | 0.297 / 0.173 |
| Both wearers, equally weighted | 0.913 / 0.064 | 1.491 / 0.810 | 0.734 / 0.778 |

**Technical calculation.** Smooth Vernier over time with a Gaussian (0.15 s standard deviation). Detect peaks and troughs at least 1.5 s apart for like turns, with prominence of at least 10% of the trial’s 5th–95th percentile belt range. At each detected time, read the original unsmoothed Vernier and Polar levels, using the common 10 Hz clock. Average absolute errors separately for the 101 peaks and 101 troughs by first averaging within each trial, then taking the median across repeats and weighting conditions and wearers equally. Fix the scale from setup and retain values beyond the guides.

We also paired the high and low ends of 77 eligible rises and 101 falls. If their signed Polar-minus-Vernier errors are `h` and `l`, the shared height error is `(h + l)/2` and the error in half the excursion is `(h − l)/2`. Their squares add to the mean squared error of the two ends. For pause-trained Polar, **95.8% of that squared error was in the shared height term**. The typical size of that term (root mean square) was 0.936 spans, versus 0.197 for half the excursion. The signed shared height error averaged +1.272 in Pilot 1 and +0.048 in Pilot 2. The calculation uses each pair’s own midpoint. How accurately a wearer can set a useful common level from Polar alone is a separate calibration question.

**Sources.** [Vernier turn and excursion rules](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_volitional_feedback.py) · [Paired height error calculation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_turn_levels.py) · [Recorded aggregate scores](../../replay/pilot-control-scores.json)

## Which trials reached 0.90 against Vernier?

**Plain language.** Matched timing reached the correlation target on two
of the 24 reserved trials. Both came from Pilot 1. In the shallow trial
the Polar trace moved farther than the belt during each typical rise and
fall. In the deep trial it moved about two-thirds as far. In both, the
Polar trace also sat about one setup span higher than the belt. The
recorded cue alone reached 0.90 on 19 trials, including these two.

| Pilot 1 trial | Matched timing r | Phase locking | Rise gain | Fall gain | Level RMSE (setup spans) |
|---|---:|---:|---:|---:|---:|
| [Shallow, color, repeat 5](../../?plot=control&readout=control_projection_matched&pilot=1&condition=shallow&repeat=5#waveform-comparison) | 0.909 | 0.955 | 1.154 | 1.173 | 1.235 |
| [Deep, color, repeat 6](../../?plot=control&readout=control_projection_matched&pilot=1&condition=deep&repeat=6#waveform-comparison) | 0.922 | 0.965 | 0.699 | 0.656 | 0.979 |

**Technical calculation.** For each readout, count the individual trials
where full-precision signed Pearson r with concurrent Vernier is at least
0.90. Use the same scored intervals, timestamps and setup scale as the
aggregate leaderboard. Each person contributes 12 trials. The two examples
are all the qualifying matched-timing trials. Packet history reached
0.90 on the same two trials. Pause-trained tilt also qualified on those
two trials and reached 0.905 on [Pilot 2’s normal, color, repeat 6](../../?plot=control&readout=control_stage_pause&pilot=2&condition=normal&repeat=6#waveform-comparison).
With limited timing adjustment, only Pilot 1’s shallow repeat 5 qualified (r = 0.912).
Across all 17 readouts, these remained the three distinct qualifying trials. Rise and fall gains measure the median
ratio of the two signals’ changes between Vernier turns. Level RMSE
includes any sustained difference in height. The mean signed Polar minus
Vernier level was +1.218 setup spans in the shallow trial and +0.963 in
the deep trial.

We also asked how much agreement remained after removing the shared
ten-second rhythm. Within each trial, fit an offset, sine and cosine at
0.1 Hz separately to the belt and each candidate, then correlate what
remains at the original times. Matched timing's residual correlation
was **0.801** in the shallow trial and **0.471** in the deep trial.
Across all 24 trials it was **0.240**. Packet history gave **0.247**
overall and the recorded cue alone gave **0.013**. This retrospective
check shows that some movement in the shallow trial was shared by both
sensors beyond the simple paced rhythm. The residual also contains
repeated breath shapes, posture changes and noise. The pilot recordings
cannot identify which of those changes the wearer deliberately made.

Removing the same rhythm from the rest-adjusted traces gave residual r = 0.256 with the original paced midpoint and 0.257 with pause training across the 24 trials. The pause-trained trace’s residual r was 0.793, 0.475 and 0.421 on its three trials that reached whole-waveform r ≥ 0.90. This helps explain why strong paced agreement alone gives limited evidence about a wearer’s control.

**Sources.** [Individual trial scores](../../replay/pilot-control-scores.json) · [Raw-to-replay calculation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/export_control_replay.py) · [Paced-rhythm analysis](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_cue_control.py)

## Can combining the Polar waveforms reach 0.90?

The best hindsight mix of the **17 Polar waveforms** averaged **r = 0.90154** against measured Vernier across the 24 reserved trials. Each trial supplied its entire belt recording to choose its own weights, and **13 of 24** reached 0.90. When we kept the weights from repeat 5 and applied them to repeat 6 in the same wearer and condition, the mean fell to **0.73290**, with **4 of 12** reaching 0.90. Using Polar alone at tracking time, the new readout with limited timing adjustment averaged **0.676**. Its normal-midpoint parent averaged **0.757** and reached 0.90 in **3 of 24**. [Compare the normal-midpoint estimate and the 17-waveform hindsight fit on each trial](../../?plot=control#feedback-span)

The original comparison used 16 waveforms. Its best hindsight mix averaged **0.899266**, with the same count of **13 of 24** trials reaching 0.90. Pilot 1 supplied seven and Pilot 2 supplied six. The additional waveform limits the timing adjustment relative to the current H10 reading. That nonlinear operation gives the 17-waveform fit another way to match each trial.

This is an upper bound for **constant linear combinations of these 16 waveforms on these two recordings**. The fit can give any waveform a negative weight, uses belt measurements from the future of each trial, and optimizes correlation without a requirement to reproduce height. To see how well the fitted weights travelled, we froze each condition’s repeat-5 weights and applied them to repeat 6 in the same wearer. Mean r dropped to **0.735**, with four of 12 trials reaching 0.90. After removing the common ten-second rhythm from each signal, the best hindsight fit averaged **0.566**, with one trial reaching 0.90. Fitting the *difference* between two attempts at the same cue separately for each pair gave **0.568** across 12 pairs, with none reaching 0.90.

**Why did precision matter with 16 waveforms?** We rebuilt the original Polar waveforms from the H10 packets on all 9,579 scored ticks. After subtracting each trial’s mean, the 16 waveforms contained **11 independent directions**. Five traces could be reproduced from the others within 8.4 × 10⁻¹⁵ setup spans. Projecting the measured belt onto those 11 directions gives the best attainable trial correlation for that set. Treating six-decimal rounding in the public traces as extra signal directions falsely raises the mean to **0.900238**. Accounting for the rounding reproduces **0.899266**. Independently interpolating the original Vernier samples on the native Polar clock gives **0.899267** and the same 13 qualifying trials. [Projection, clock and precision checks](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_feedback_span.py)

### Can changing the Polar height scale reach 0.90?

**Plain language.** We let each of 24 reserved trials use its entire
Vernier recording to find the best increasing conversion from the
current Polar height. The average could reach at most **r = 0.838**.
Even with separate curves for recent rises, falls and steady readings,
the upper bound was **0.869**. The simpler fit typically flattened a
range of **0.275 setup spans** into a single output height. A curve
learned from Polar setup alone kept responding outside the setup range,
with correlation near **0.777** and **0 of 12** low quiet windows
meeting both height and steadiness criteria.

**Technical calculation.** Use the published vibration-corrected waveform
on its original clock. The hindsight fit uses least-squares isotonic
regression with ties, which gives the highest possible positive signed
correlation when the fitted waveform varies. Both hindsight fits may
use a different curve for every trial. The directional fit branches on
the latest height change over 0.4 s, with a ±0.03-span deadband. The
Polar-only alternative assigns evenly spaced output heights to five
percentiles from two setup breaths and extends with unit slope at both
ends. Its phase locking was 0.933. These bounds cover remaps of the tested
Polar height. A paired wearer test is still needed to verify height and holds
while the wearer watches Polar-driven feedback.

**Sources.** [Reproduce the bounds and the Polar-only remap](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#bound-what-an-increasing-polar-height-curve-can-recover) · [Isotonic regression and least squares](https://doi.org/10.1080/01621459.1972.10481216)

### How much error comes from breathing height, swing size, and timing?

**Plain language.** We compared the vibration-corrected Polar line with the
Vernier belt over 85 complete breaths from the 24 reserved paced trials and
98 breaths from six uncued breaks or rests. In the paced breaths, differences
in average height accounted for **77%** of squared error, differences in
swing size for **11%**, and remaining shape and timing differences for **12%**.
Matching the average height of every breath cut the typical scale of the
paced error by about half. Even matching height and swing with help from
Vernier left correlation at **0.853** on the original clock.

| Fit for each breath | Paced r | Uncued r |
|---|---:|---:|
| Recorded Polar waveform | 0.784 | 0.350 |
| Match average height | 0.837 | 0.468 |
| Fit height and swing | 0.853 | 0.762 |
| Also allow up to 1 s of earlier Polar data | 0.866 | 0.773 |
| Also allow up to 0.5 s earlier or later | 0.897 | 0.827 |
| Also allow up to 1 s earlier or later | 0.907 | 0.848 |

The 0.907 fit used later Polar samples for **56 of 85** paced breaths.
These are hindsight comparisons using the full Vernier recordings. A height
offset alone also left the Polar line moving too much in all 12 low quiet
windows, even though it brought six within 0.10 setup spans of belt height.
The archived quiet windows measure agreement when Vernier was steady. The
wearer still needs to demonstrate chosen high and low holds and changes in
pace while watching live Polar feedback.

**Technical calculation.** Use the three-axis Polar tilt and 5–30 Hz vibration
correction from five completed packets. Two cued Polar breaths set the fixed
scale and train the vibration correction on observed Polar movement. The
recorded Polar calculation then uses arrived packets and marked rests. Use
Vernier to find one prominent peak between adjacent troughs, with prominence
of at least 0.10 setup spans. Require continuous Polar coverage through the
closing trough.
On the original 10 Hz clock, score each breath up to the closing trough so a
shared trough is counted once. The squared error splits into the squared
difference in means, the squared difference in standard deviations, and
twice the difference between the standard-deviation product and covariance.
For each timing row, choose a shift in 0.1 s steps and fit a per-breath
offset and nonnegative gain to minimize squared error against Vernier.
Every fit is evaluated on the same Vernier timestamps. Compute signed
Pearson r over the retained samples in each trial or rest, then average
blocks within wearer and weight the two wearers equally. In the 12 later
four-second quiet windows, subtract the median Polar-minus-Vernier error
from Polar and compare mean absolute error and the 5th–95th percentile
spread with the same 0.10-span tolerance.

**Sources.** [Reproduce the error breakdown and hindsight fits](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#separate-breathing-height-swing-size-and-timing-errors) · [Vibration-corrected Polar replay](../../?plot=control&readout=control_packet_coupling&pilot=1&condition=normal&repeat=5#waveform-comparison)

### How much error survives a one-second average?

**Plain language.** Most of the disagreement between Polar and Vernier
survived averaging. In the 24 reserved paced trials, differences in the
four-second averages accounted for **86%** of squared error. When we let
Vernier choose the best possible correction to the motion *within* each
second, keeping each Polar average fixed, mean correlation could reach at
most **0.814**. When we used Vernier to set each one-second average instead,
leaving Polar's movement within that second intact, r reached **0.961**.
That difference points to the need for a better estimate of breathing
height over time.

| Block | Best r with Polar mean fixed | r with Vernier mean matched |
|---|---:|---:|
| 0.2 s | 0.787 | 0.996 |
| 1 s | 0.814 | 0.961 |
| 2 s | 0.848 | 0.926 |
| 4 s | 0.912 | 0.872 |

The recorded signal scored **0.785** on these same ticks. Both fits use
Vernier in hindsight. In the **12** low quiet windows, even perfect
within-second correction could bring at most **2 of 12** windows within
0.10 setup spans of belt height while keeping the observed one-second
means. The best median height error under that rule was **0.445 spans**.
These windows came from uncued pilot rests. Deliberate holds with live
Polar feedback still need wearer validation.

**Technical calculation.** Use the frozen three-axis vibration-corrected
Polar tilt and independently scaled Vernier on the original 10 Hz clock.
The existing Polar readout uses two cued setup breaths. Retain all fully
paired four-second blocks. Averaging the signed residual over nested
blocks of 0.1, 0.2, 1, 2 and 4 s separates components whose squared errors
add up to the original squared error. For the fixed-mean bound, project
centered Vernier onto the space of changes with zero mean within each
block plus the positive ray of Polar's centered block means. Take the
length of that projection relative to the length of centered Vernier.
To match the mean, add a single fixed-scale offset to each block so its
mean matches Vernier. Average signed correlations within
wearer and then across wearers. In each quiet interval, the absolute
value of the mean residual in a block is the minimum possible average
absolute height error there if its mean is fixed.

**Sources.** [Reproduce the time-scale analysis and bounds](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#separate-fast-and-sustained-polar-errors) · [Plot the vibration-corrected comparison](../../?plot=control&readout=control_packet_coupling&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Can sideways tilt and acceleration magnitude recover height?

**Plain language.** During setup, Polar learns how sideways tilt and the
strength of the acceleration vector usually change as the chest rises. The
correction uses departures from that relationship to adjust breathing height.
A wearer who holds steady along the setup path keeps the same level. The
correction can also show levels beyond the setup range.

| Polar readout | r | Height error |
| --- | ---: | ---: |
| Vibration comparator | 0.778 | 0.441 |
| Magnitude, earlier selection | 0.777 | 0.441 |
| Magnitude, lowest height error | 0.768 | 0.426 |
| Sideways tilt, highest r | 0.786 | 0.485 |
| Both, lowest height error | 0.759 | 0.436 |

Scores use the Vernier belt as the reference on 24 reserved trials. Height
error is one-second RMSE in setup spans.
The lowest-error magnitude setting improved peak and trough agreement and
reduced median quiet height error from 0.470 to 0.429 spans. Phase locking
fell from 0.933 to 0.927. It passed **0 of 12** low quiet windows and
recovered **0 of 65** uncued pace changes, compared with **2 of 65** for the
vibration comparator. Giving each reserved trial its own Vernier-fitted
linear correction from both measurements reached mean r of **0.825**.

**Technical calculation.** Fit a fixed path through two Polar setup breaths.
Regress height variations during earlier relaxation and differences between
the two setup breaths on off-path measurements. Compare the latest values
and trailing one-second averages, including fits that apply the same
correction to the marked-rest anchor. In simulation the joint model removed
both generated disturbances and preserved four-second plateaus at −0.40 and
1.40 spans plus 0.06-span changes after the one-second window settled.
Deliberate holds with live Polar feedback still need wearer confirmation.

**Sources.** [Reproduce the benchmark and see peak and trough scores](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#correct-height-using-sideways-tilt-and-acceleration-magnitude) · [Plot the vibration-corrected comparator](../../?plot=control&readout=control_packet_coupling&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Does remembering more Polar motion help recover height?

**Plain language.** Two periods can look similar to the Polar sensor while
the Vernier belt puts them at different breathing heights. Remembering more
motion helped tell the paced breaths apart. Some of the differences during
uncued rest remained even with eight seconds of raw Polar measurements.

We asked how closely any fit could match Vernier if 10 mg of difference
in the Polar histories could move the output by at most 0.20 setup spans.
The fit could also use the marked rest level. The table shows the smallest
possible error on the worst window, in setup spans, with the larger rest
excursions excluded. The tolerance was 0.10 spans.

| Polar history | Pilot 1 | Pilot 2 |
| --- | ---: | ---: |
| 2 s of packet means | 0.407 | 0.245 |
| 8 s of packet means | 0.330 | 0.182 |
| 8 s of raw XYZ | 0.327 | 0.162 |

With eight seconds of raw XYZ, the retrospective fit could match all **76**
paced endpoints within 0.10 spans. With uncued rest included, at least
**10 of 155** endpoints had to fall outside the tolerance. The fit used
Vernier in hindsight. These results test how much recent Polar measurements
could tell apart at the stated sensitivity. Voluntary control still needs
to be tested with a wearer using live Polar feedback.

**Sources.** [Reproduce the sensitivity bounds and see the unrestricted results](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#measure-the-sensitivity-needed-to-match-vernier-from-polar-history)

### Can a learned correction use more Polar history?

During setup, Polar learns which recent movement patterns predict a small
change in its own measured tilt. During tracking, each correction uses
only Polar measurements that have already arrived. It goes to zero once
measured breathing tilt stays steady for half a second, leaving the held
height intact. The height can still exceed the setup guides.

| Readout | r | Height error |
| --- | ---: | ---: |
| Vibration comparator | 0.77769 | 0.438 |
| Polar lead, 2 s history | 0.77745 | 0.433 |
| Polar lead, 8 s history | 0.77716 | 0.435 |
| Donor fit, 2 s history | 0.77233 | 0.410 |

The table gives signed correlation and one-second height RMSE in setup
spans against Vernier in 24 reserved trials. The two-second lead used only Polar
in setup and improved peak and trough error slightly. It recovered **2 of
65** uncued pace changes, matching the vibration comparator. The donor fit
learned from the other pilot's earlier belt data and recovered **0 of 65**.
All tested variants passed **0 of 12** low quiet windows.

Even letting Vernier choose each tick's correction within the largest
tested allowance gave a mean r of at most **0.856** for the donor fit.
In simulation the learned corrections preserved four-second high and low
holds and 0.06-span changes after half a second of steady measured tilt.
Those properties still need testing with live Polar feedback and a wearer.

**Sources.** [Reproduce the forecasts and see rise and fall agreement](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#learn-a-causal-correction-using-recent-polar-history) · [Plot the vibration comparator](../../?plot=control&readout=control_packet_coupling&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Does the readout transfer to another chest sensor?

EmoWear provides synchronized chest acceleration and a BioHarness breathing
belt. We used one minute of each person's initial seated rest to set the
tilt direction and scale, then tested the fixed settings in later recordings
from 36 held-out wearers. The simulated H10 timing releases 36 samples at a
time. It uses the same measured acceleration as the other readouts.

| Readout | Seated | Walking |
| --- | ---: | ---: |
| Native tilt | 0.401 | 0.151 |
| H10-sized packets | 0.294 | 0.015 |
| Packets with Polar-only forecast | 0.267 | 0.016 |
| Offline narrow-band filter | 0.432 | 0.049 |

The table gives signed correlation. Native tilt reached r ≥ 0.90 in
**2 of 1,339** seated clips. Its rise and fall gains were **0.35** and
**0.33**, or about a third of the
belt's change in setup spans. Its median height RMSE was **2.210 spans**.
Removing the average discrepancy in each clip in hindsight reduced that
error to **0.285 spans**. Correlation stayed at 0.401. Both the belt and
the accelerometer had shifted from their starting levels.

All readouts missed the height and steadiness tolerance in the **348**
quiet belt windows. These recordings used BioHarness hardware and had no
wearer-directed holds under live Polar feedback.

**Sources.** [Reproduce the EmoWear comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#transfer-frozen-accelerometer-readouts-to-emowear) · [EmoWear data](https://doi.org/10.5281/zenodo.10407279) · [Study protocol and sensor placement](https://doi.org/10.1038/s41597-024-03429-3)

### Does training on more wearers preserve depth control?

We trained on 12 EmoWear recordings and froze the correction before
testing it on Polar H10. The Polar wearers' own setup and tracking used
accelerometry alone. The table shows signed correlation and one-second
height error against Vernier on 24 reserved H10 trials.

| Readout | r | Height error |
| --- | ---: | ---: |
| Vibration comparator | 0.778 | 0.438 |
| Comparator with half gain | 0.778 | 0.278 |
| Transferred fit on changes | 0.757 | 0.303 |
| Restored gain, 12 wearers | 0.775 | 0.450 |
| Restored gain, 48 wearers | 0.777 | 0.436 |

Halving the feedback improved the height error while cutting each
measured rise and fall in half. The transferred fit that gave the lowest
height error reproduced **42%** of Vernier's rise and fall size. Restoring
full gain in that fit brought the rises and falls back to **91% and 92%**
of Vernier's. With 48 training wearers and restored gain, those values
were **98% and 99%**. That fit recovered **0 of 65** uncued pace changes,
compared with **2 of 65** for the vibration comparator. The transferred
fits on that comparator passed **0 of 12** low quiet windows.

**Sources.** [Reproduce the training and transfer analysis](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#train-on-emowear-and-transfer-the-fitted-correction-to-polar) · [EmoWear data](https://doi.org/10.5281/zenodo.10407279)

### Can a nonlinear height correction transfer to Polar?

We trained two corrections on EmoWear chest recordings. One adjusts height
when the H10 tilts away from the path measured during setup. The other
uses the latest two seconds of movement and goes to zero
after half a second at a steady measured tilt. The height term keeps at
least a quarter of the direct response when the other two components stay
fixed, and full response along the setup path. The correction stays active
at a held level and applies no height ceiling.

| Readout | r | Height error |
| --- | ---: | ---: |
| Vibration comparator | 0.778 | 0.438 |
| Height correction | 0.766 | 1.370 |
| Height, corrected rest mark | 0.766 | 0.497 |
| Height and timing, corrected rest mark | 0.744 | 0.483 |
| Height and timing, 48 training wearers | 0.722 | 0.531 |

Height error is one-second RMSE in setup spans on 24 reserved H10 trials.
Using the same correction at the Polar rest mark removed much of the
transferred height error. The height and timing fit trained on 12 wearers
reduced typical low-window height error from **0.470 to 0.374 spans**,
while movement in those windows grew from **0.351 to 0.410 spans**. It
reproduced **106%** of Vernier's rise and **103%** of its fall. All ten
variants passed zero of 12 low windows for both height and steadiness.
In simulation, the six fitted corrections preserved **0.06-span** changes
outside the setup range and held the new levels after half a second.

[Reproduce the nonlinear transfer benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#transfer-nonlinear-height-and-motion-corrections-to-polar) · [Plot the vibration comparator against Vernier](../../?plot=control&readout=control_packet_coupling&pilot=1&condition=normal&repeat=5#waveform-comparison) · [EmoWear recordings](https://zenodo.org/records/10407279)

### Does a back sensor help separate breathing from leaning?

In **438 seated intervals** from 12 people, we measured movement at the
back separately from the chest. Subtracting half the apparent height
change predicted from the back reduced error against the BioHarness belt
from **1.259 to 0.970 setup spans**. Median waveform correlation changed
from **0.311 to 0.313**. The second sensor helped with the overall height
of the signal. It helped much less with the shape of each breath.

We then trained a correction on eight other recordings to estimate the
back sensor's contribution from chest accelerometry alone. On 24 reserved
H10 trials, this correction used Polar during setup and replay and Vernier
for scoring. The table shows signed correlation and one-second height error.

| H10 readout | r | Height error |
| --- | ---: | ---: |
| Vibration comparator | 0.778 | 0.438 |
| Half correction | 0.773 | 0.421 |
| Full correction | 0.764 | 0.411 |

The full correction reproduced **103%** of Vernier's rise and fall size.
It lowered median height error in later low windows from **0.470 to 0.384
spans**. All variants passed **zero of 12** windows for both height and
steadiness and recovered **two of 65** recorded pace changes. Those pilot
recordings used Vernier-driven feedback. They show how the correction
tracks the belt without establishing how well a wearer can control it.

[Reproduce the back-motion comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-a-measured-back-motion-reference-and-chest-only-transfer) · [Plot both Polar corrections and the vibration comparator against Vernier](../../?plot=control&readout=control_packet_coupling&readout=control_posture_half&readout=control_posture_full&pilot=1&condition=normal&repeat=5#waveform-comparison) · [EmoWear study](https://doi.org/10.1038/s41597-024-03429-3)

Both strengths can be selected in the live recorder. The tracker matched
the pilot replay on the available samples in a software test. A generated
recording also verified the display assignment and the export of both traces.
[Live setup and recording guide](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#record-either-posture-correction-as-live-feedback)

### How much would Polar need to move to match Vernier heights?

On 24 reserved H10 trials, letting the recorded Vernier waveform guide each
Polar correction in hindsight raised mean correlation from **0.778** to
**0.900** with adjustments of at most **0.098 setup spans**. A setup span
is the distance between the low and high levels measured during setup.
Phase locking reached **0.976**. Even with this advantage, none of the
24 trials could also match every peak, trough, and breath swing within
the tolerances below.

| Requirement | Correction needed |
| --- | ---: |
| Mean correlation of 0.90 | 0.098 spans |
| Match peaks, troughs, and swings in the median trial | 0.526 spans |
| Mean correlation and matching turns across all 24 trials | 1.505 spans |
| Meet both quiet-window limits in the median low window | 0.398–0.485 spans |

We allowed a **0.10-span** height error at each Vernier peak or trough
and **80–120%** of Vernier's rise or fall. In half the trials, meeting the
height and swing limits required the correction itself to change faster
than **0.10 spans per second**. Across all trials, the minimum speed limit
that worked was **0.905 spans per second** at the shared correction budget.
A steady baseline shift cannot make those changes. The 12 four-second low
windows also needed corrections for both steady height and limited movement.
These are bounds calculated with Vernier in hindsight. Live Polar-only
tracking still has to infer those changes from its own measurements.

[Reproduce the joint correction bounds](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#bound-the-correction-needed-to-match-vernier-heights) · [Plot the vibration comparator against Vernier](../../?plot=control&readout=control_packet_coupling&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Can Polar separate breathing from other movement during setup?

We fitted two ways to combine the H10's accelerometer axes. FastICA looks
for movements with independent patterns. The second method looks for
movements that become more or less variable in different parts of setup.
Each uses the two normal setup breaths to identify the likely breathing
component, then keeps its weights fixed. Vernier was used to score the
outputs on 24 reserved trials.

| Readout | r | Height error |
| --- | ---: | ---: |
| Vibration comparator | 0.778 | 0.441 |
| FastICA, earlier selection | 0.738 | 0.450 |
| Changing variance, lowest error | 0.740 | 0.393 |
| Changing variance, highest r | 0.749 | 0.398 |

Here r is signed correlation. Height error is one-second RMSE in setup spans. The best height result kept
**94%** of Vernier's rise and **98%** of its fall. Across all 16 variants,
none passed the joint height and steadiness test in any of the **12 low
quiet windows**. In a simulation with fixed mixing between breathing and
other movements, both methods held high and low levels for four seconds
and reproduced **0.06-span** changes beyond the setup range. That same
separation was weaker on the recordings.

[Reproduce the source separation benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#separate-breathing-sources-during-polar-setup) · [Plot the vibration comparator against Vernier](../../?plot=control&readout=control_packet_coupling&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Can Polar choose a useful timing weight during setup?

The normal-midpoint waveform adds a correction based on recent movement to direct tilt. Once the tilt stops moving and its history settles, that correction falls to zero. This lets us change its strength while preserving the original positive response to a sustained tilt. For a retrospective check, we let Vernier choose the best strength separately for every trial. Between zero and full strength the mean best r was **0.760235** (3/24 at 0.90). Allowing any real strength, including a reversed correction, gave **0.782156** (6/24). Changing this one weight leaves much less flexibility than combining all 16 waveforms.

We also tested a weight the wearer could obtain using Polar alone. During the first two breaths of a second normal-depth, color-cued trial, we chose the fraction of the existing timing correction that best followed the setup cue after removing each breath’s mean. The fractions were **0.123 for Pilot 1 and 0.930 for Pilot 2**. Repeating the setup on the third normal/color trial gave **0.407 and 0.591**. Each fit used only its own setup breaths and froze the weight before scoring. The table shows both results on the same later trials and uncued intervals.

| How weights were chosen | Paced Vernier r | Rise / fall gain | Correct small / large changes at rest | Quiet on Polar |
|---|---:|---:|---:|---:|
| Current normal-midpoint estimate | 0.757 | 0.790 / 0.794 | 23/55 · 71/93 | 0/18 |
| Direct tilt alone, same midpoint | 0.566 | 0.565 / 0.542 | 32/55 · 65/93 | 6/18 |
| Timing strength from second normal/color trial | 0.736 | 0.806 / 0.800 | 32/55 · 73/93 | 0/18 |
| Timing strength from third normal/color trial | 0.726 | 0.701 / 0.699 | 28/55 · 71/93 | 1/18 |

The second-trial setup followed nine more small changes in the right direction. Its phase locking was 0.917 compared with 0.925 for the current estimate. Across 21 material differences in breath depth between same-cue attempts, it independently detected and reproduced five changes in the correct direction by at least 0.05 setup spans. The current estimate reproduced eight. Using the belt’s turn times instead gave 12/21 for both. The third-trial setup independently reproduced six. Across the 12 same-cue pairs, correlation between the repeat-to-repeat differences was 0.247 with the current estimate, 0.229 with the second-trial setup and 0.240 with the third-trial setup. These were reanalyses of the same two wearers, whose original displayed feedback came from Vernier. A wearer’s ability to command depth and sustain a hold while watching Polar feedback still needs a direct test. [Timing-strength calculation and same-cue comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_timing_strength.py)

### Do weights learned from another wearer transfer?

We fitted nonnegative weights that sum to one on the other wearer’s repetitions 1–4, giving each available condition equal weight. Only the donor’s belt entered the fit. There were 23 eligible donor trials when training on Pilot 2 and 17 when training on Pilot 1. On the receiving wearer’s reserved trials, mean r was **0.670**, phase locking was 0.912, and the mix reproduced **0.507 of the belt’s rise and 0.525 of its fall**. Paced height RMSE rose from 0.618 to 0.860 setup spans. The mix stayed quiet in five of 18 windows, up from zero, while typical quiet-window height error rose from **0.260 to 0.844 setup spans**. A quieter display could still be too far from the belt or too small during genuine breaths.

Trial order differed across conditions, so we repeated the fit using only donor trials recorded before the donor’s first reserved trial. This left 18 donor trials for Pilot 2 and 12 for Pilot 1. Paced r was 0.699, two of 18 windows stayed quiet and quiet height error was 0.743 spans. [Donor training and receiving-wearer results](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_feedback_mix.py)

An independent H10 project illustrates why the feedback mechanism matters for box breathing. Avery Bedows subtracted a trailing five-second mean from the H10’s Z axis and detected crossings to trigger an expanding or shrinking VR sphere. The animation predicted its duration from previous breaths. Bedows specifically reports that this version failed on box breathing. Our fixed-tilt readout can hold a constant level in a simulation. The pilots’ quiet-window and depth results show why a recorded test with cued high and low holds is still important. [Bedows’s H10 biofeedback implementation](https://www.averybedows.com/respiration-biofeedback)

## Repeat-setup tilt

**Plain language.** During setup, the wearer breathes through a comfortable
range, then follows two ten-second breaths. The H10 measures which way the
strap tips as the cue rises. Comparing the two repetitions tells it how
much sideways movement to subtract or add. The calibrated-gain version
also learns where to put the low and high levels from those breaths.
These settings stay fixed. During feedback, the wearer’s recent strap
motion determines the level. A larger measured tilt can take it beyond
the setup range. [Plot fixed gain](../../?plot=control&readout=control_repeat_setup#waveform-comparison) · [Plot calibrated gain](../../?plot=control&readout=control_repeat_setup_gain#waveform-comparison)

**Technical calculation.** At 10 Hz, apply the between-packet magnitude
correction to the mean of the last 120 ms of XYZ from the latest completed
packet. Smooth with a 0.12 s exponential time constant. Project the unit
gravity vector onto the setup breathing axis and its perpendicular in the
tilt plane. Center each coordinate at its median in the 30 s Polar range
capture. Divide both by 1.4 times the 5th–95th percentile span along the
breathing axis, with a minimum denominator of 0.002. Pair the 100 ticks of
the first paced breath with the same ticks of the second. Median-center
their two-coordinate differences and form the scatter matrix `C`.
The fixed sideways weight is `−Cxy / (Cyy + λ × trace(C))`, with a
denominator floor of 1e−10. The forward weight stays at one. Add a ridge
fit to the setup cue residual from changes in both coordinates over the
past 0.4, 0.8, 1.2, 1.6 and 2.0 s. These terms settle to zero on a
steady measured tilt.

The fixed-gain readout uses λ = 0.25 and gain 0.8. The calibrated-gain
readout uses λ = 0.03 and maps the mean of the two setup breaths’ 10th
and 90th percentiles to the corresponding cue percentiles. It requires a
measured setup span of at least 0.05. Vernier enters only the evaluation.
At λ = 0.03 with gain fixed at 0.8, waveform correlation was already
0.731, while rise and fall gains were 0.416 and 0.422. Increasing the
gain accounted for the deeper excursions. Fixing both center and gain
during setup reduced paced level RMSE from 0.883 for gain adjustment alone
to 0.672 setup units. Fast Polar still had lower level RMSE at 0.488.

The gain-calibrated readout identified which attempt was deeper in
13 of 20 qualifying paired breaths. Fast Polar got 12 of 20. The new
readout’s correlation with same-cue differences was 0.370 for Pilot 1
and 0.094 for Pilot 2. In the final three-minute uncued baselines its
whole-waveform correlations were 0.543 and 0.572. The trace averaged
1.017 setup units above Vernier in Pilot 1 and 0.094 units below it in
Pilot 2. The two pilots have been used throughout method development.
Reproducing voluntary control in a new wearer remains an open test.

**Sources.** The two-cycle weighting and scale comparison were developed
on this project. The benchmark includes ordinary tilt, three penalty
strengths, static-only projections, and fixed versus setup-derived scale.
[Streaming estimator](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_repeat_setup.py) · [Reproducible benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_repeat_setup.py)

### Could a timing offset explain the missing changes?

Compare the two attempts at each cue again after shifting both Polar
traces by the same amount, from 1.5 s earlier to 1.5 s later in 0.1 s
steps. Every shift uses the same 4,427 interior test ticks. With the
calibrated-gain readout, repeat-difference correlation was 0.221 at
the recorded time. Even choosing the best common shift with access to
the test belts only raised it to 0.224. Choosing a separate shift for
each test pair raised the average to 0.301. These are retrospective
checks. A single fixed delay explains little of the missing agreement.
[Timing diagnostic](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_paired_deviations.py)

## Matched timing

**Plain language.** Two setup breaths tell Polar how much forward and sideways
tilt to combine into a single signal. The earlier calibrated-gain version
learned its timing adjustment from forward tilt before adding the sideways
contribution. The new version learns the adjustment after combining both.
Once setup ends, only recent H10 measurements move the trace. Deeper
movements can take it past the setup range. A steady tilt keeps its level
once the two-second motion history settles.
[Open this waveform in the replay](../../?plot=control&readout=control_projection_matched#waveform-comparison)

**Technical calculation.** Keep the two-breath projection with sideways
shrinkage 0.03. Fit the ten lagged-coordinate differences to the setup
cue residual after subtracting the combined static projection. Use the
same ridge penalty of 0.03, then recompute the two fixed scale anchors
using this adjusted signal. Vernier scores the output afterward. Paced
waveform r increased from 0.731 to 0.743 and PLV from 0.900 to 0.923.
Absolute level RMSE went from 0.672 to 0.678 setup spans. Between
attempts at the same cue, correlation went from 0.232 to 0.228 and gain
from 0.418 to 0.434. Both versions identified the deeper attempt in 13
of 20 qualifying paired breaths.

**Sources.** This variant arose during development on the two archived
pilots. In their final uncued baselines its waveform r was 0.537 and 0.616,
and its mean level was 1.021 spans above and 0.121 spans below Vernier,
respectively. [Streaming calculation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_repeat_setup.py) · [Benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_repeat_setup.py)

### Does it matter which breaths Polar learns from?

**Plain language.** The first paced trial gave each wearer four ten-second
breaths. In Pilot 1, the belt followed the setup cue closely in the first
half (r = 0.824) and barely followed it in the second (r = 0.098). Yet
in that second half, Polar using the first fit still tracked Vernier at
r = 0.873. A wearer can depart from the cue while producing a movement
both sensors detect. Pilot 2 followed the cue in both halves (0.942 and
0.964), but the later fit also performed worse on subsequent trials.

| Polar setup | Paced Vernier r | Phase locking | Rise / fall gain | Between-attempt r / gain | Final uncued r, Pilot 1 / 2 |
|---|---:|---:|---:|---:|---:|
| First two breaths | 0.743 | 0.923 | 0.774 / 0.783 | 0.228 / 0.434 | 0.537 / 0.616 |
| Last two breaths | 0.450 | 0.896 | 0.466 / 0.441 | 0.137 / 0.266 | −0.540 / 0.320 |
| Equal mean of both fits | 0.682 | 0.921 | 0.619 / 0.599 | 0.216 / 0.350 | −0.135 / 0.489 |

**Technical calculation.** Fit the matched-timing readout separately on
seconds 0–20 and 20–40, reusing the original Polar range capture and the
same clock-generated cue. Freeze both fits. Evaluate each one and their
pointwise mean on the same 24 reserved trials and both final rests. In
all four setup halves the emitted target matched the clock at r > 0.999.
Vernier enters only the scoring. With two wearers we cannot use
agreement with the setup cue to establish when to accept or reject a fit.

We also tested a direction that allows the strap to tilt a little ahead
of or behind the setup cue. For each of two ten-second breaths, calculate
the sine and cosine components of tilt along both axes in the gravity
tangent plane. Pick the direction that maximizes the dot product between
the two breaths’ sine/cosine coefficient pairs. Orient it toward the
cue-aligned tilt and use the original direction if there is no distinct
positive solution or its sign is unresolved. Refit the lateral adjustment,
finite timing correction and scale on those two breaths. No cue enters
tracking. Using the first pair lowered subsequent Vernier r from 0.743
to 0.711 and raised between-attempt r from 0.228 to 0.244. Using the
second pair raised subsequent r from 0.450 to 0.511. That sensitivity to
which breaths were used still matters for a new wearer.
[Plot repeated tilt direction](../../?plot=control&readout=control_repeated_axis#waveform-comparison)

**Sources.** [Disjoint setup comparison and cue audit](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_setup_repeatability.py) · [Frozen tilt calculation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_repeat_setup.py)

### Does resting posture help during setup?

**Plain language.** We added three minutes of quiet rest to the setup.
If the strap tilted sideways as the wearer settled, the estimate could
give that direction less weight on future breaths. With this adjustment,
the signal reproduced 78% of the measured rise and fall. It recovered
8 of 21 changes in depth between comparable attempts from its own peaks
and troughs. Matched timing recovered 6 of 21. Both estimates still
understated some changes and missed others.

| Setup | Vernier r, earlier 46 trials | Vernier r, reserved 24 | Level RMSE, earlier / reserved (setup spans) |
|---|---:|---:|---:|
| Matched timing | 0.672 | 0.743 | 0.490 / 0.678 |
| Rest-adjusted tilt · range midpoint | 0.667 | 0.752 | 0.822 / 1.103 |
| Rest-adjusted tilt · paced midpoint, tested after seeing the range result | 0.667 | 0.752 | 0.540 / 0.789 |

**Technical calculation.** Use the preceding 30-second range capture,
three-minute rest, and two paced ten-second breaths. For each setup
stage, find the median of its ten-second median tilt positions. Give
equal weight to the scatter of those three positions and to the
scatter of the differences between the paced breaths at matching times.
Hold forward gain at one and fit a single sideways coefficient with ridge
shrinkage 0.03. Refit the existing finite-history timing correction and
positive gain. The primary method sets its midpoint from the range
capture’s 5th and 95th percentiles. The follow-up uses the paced setup
anchors. Changing the midpoint shifts the entire trace by one constant
per wearer, so the two variants have identical rise, fall and correlation.
The originally specified projection and range midpoint were scored on the
earlier trials before scoring the reserved trials. Both wearers contributed
to earlier method development. The archived trials are an exploratory comparison.

The [live tracker and participant display](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#run-the-two-breath-setup-as-live-polar-feedback) can now show either midpoint while recording both. After setup the wearer controls the signal by changing the measured tilt. A steady tilt settles at a steady level, and the signal can pass either setup endpoint. In a separate software test, small upward and downward tilts each moved the signal by 0.060 setup spans and settled within 0.001 spans of their final level in 2.3 seconds. On the archived pilots the live calculation reproduced both plotted traces at replay precision in all 72 trials.

**Sources.** [Polar setup calculation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_stage_centers.py) · [Independent depth marking](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_paired_breaths.py) · [Plot the range midpoint](../../?plot=control&readout=control_stage_range#waveform-comparison) · [Plot the paced midpoint](../../?plot=control&readout=control_stage_cue#waveform-comparison)

### Can Polar separate a lean from a breath using rotations?

**Plain language.** A torso lean can change the tilt of the Polar strap
while the wearer holds the same breath. We tested whether a single known
lean direction could be removed from the three-axis reading. In simulated
box breathing, the correction followed both four-second holds exactly
when given the true lean axis. With the axis off by 5°, mean hold error
was 0.236 setup spans. In the actual pilots, learning the lean from ordinary
rest removed about 85% of one wearer's signed setup breath motion before
limiting the correction. Ordinary rest provides weak evidence about the
direction of a lean at a known breath level.

| Readout | Vernier r | Phase locking |
|---|---:|---:|
| Fixed tilt with timing | 0.626 | 0.907 |
| Linear lean correction with timing | 0.502 | 0.791 |
| Rotation correction with timing | 0.500 | 0.790 |
| Vibration-corrected tilt | 0.778 | 0.933 |

The rotation correction reproduced 59% of Vernier's rise and 54% of its
fall. Its typical error during quiet low windows was 0.826 setup spans.
It kept one of 12 windows steady and passed zero on both steadiness and
height. The comparison favors the vibration-corrected tilt for the
existing placement. Assess lean correction with deliberate, marked
posture changes at stable chest levels in the paired wearer study.

**Technical calculation.** Use the latest packet mean on the original
10 Hz grid, the existing magnitude correction and 0.12 s exponential
smoothing on XYZ. Estimate a putative
lean axis from the dominant direction of the 18 ten-second Polar gravity
medians during the initial rest. Treat the observed gravity as the result
of torso lean followed by breathing rotation. Solve for the signed breathing
angle that brings gravity back onto the circle for the modeled lean.
The comparison also tests a linear projection and direct signed tilt.
Shrink the correction during setup to retain at least 75% of the signed
within-breath variation across the two normal setup breaths. Freeze that weight,
midpoint and gain, with no clipping at the setup endpoints. The timing
variants add signed differences over 0.4–2.0 s of past tilt, so those
terms vanish for a held tilt. Only Polar enters the estimates after
setup. Scores use 24 reserved trials and 12 low, steady four-second
Vernier windows on the original recording clock. This is a retrospective
screen on the two pilots used in earlier analyses.

**Sources.** [Rotation and pilot benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_rotation_posture.py) · [Study of accelerometer placement and posture](https://doi.org/10.3389/fphys.2020.00823) · [Plot vibration-corrected tilt](../../?plot=control&readout=control_packet_coupling#waveform-comparison)

### Does adding pauses to the setup help?

**Plain language.** The wearer breathes through a comfortable range, rests for three minutes, then follows two paced breaths. The software makes a second copy of the last two breaths. In the copy, it holds the measured strap position still for four seconds at the top and bottom of each instructed breath. Comparing both versions helps it learn how much recent movement should affect the displayed height. After setup, the display follows the strap. The wearer can move it past either setup level or keep it there by maintaining the same tilt. Vernier supplies the reference for scoring. [Plot the pause-trained trace](../../?plot=control&readout=control_stage_pause#waveform-comparison)

| What the software adds to the measured setup | Vernier r | Phase locking | Rise / fall gain | Level RMSE (setup spans) |
|---|---:|---:|---:|---:|
| Original setup only | 0.752 | 0.923 | 0.778 / 0.781 | 0.789 |
| Faster and slower copies | 0.745 | 0.917 | 0.749 / 0.752 | 0.767 |
| Copy with four pauses | 0.757 | 0.925 | 0.790 / 0.794 | 0.785 |
| Faster, slower and paused copies | 0.749 | 0.919 | 0.759 / 0.763 | 0.769 |

We specified the combined version as the primary comparison before scoring. The pause-only version is an exploratory choice from this comparison. Against the original setup, its correlation rose on 17 of 24 reserved trials. Pilot 1’s average was nearly unchanged (0.778 to 0.777), and Pilot 2’s rose from 0.727 to 0.736. Three trials reached 0.90. Both people had contributed data to earlier rounds of method development.

**Four-second holds.** With simulated strap movements, a four-second rise, hold, fall and hold gave final heights of 1.312 and −0.312 on a scale where the setup anchors are 0 and 1. Taking two or six seconds to move between the same angles produced the same held heights to six decimal places. On the recorded wearers, this version stayed within the steadiness threshold in **0 of 18** low, quiet Vernier windows. The pilots have no confirmed four-second high holds. They also showed little agreement on small uncued changes (23/55 correct directions), compared with 71/93 larger changes. Whether a wearer can deliberately hold a high or low *breath* level while watching Polar remains open. [Inspect the measured quiet windows](../../?plot=control#quiet-window-replay)

During each wearer’s final three minutes of uncued breathing, pause-trained Polar correlated with Vernier at 0.519 and 0.634. Across those rests the belt showed 22 changes in breath duration of at least one second. Our breath-matching rule found no matching sequence of three consecutive Polar troughs for any of the 22, so the two traces could not confirm any individual pace change under that rule. [How changes in breathing pace were scored](#did-polar-follow-changes-in-breathing-pace-without-a-cue)

**Technical calculation.** Keep the rest-adjusted tilt direction. At each maximum and minimum of the two setup cues, duplicate the corresponding observed two-axis tilt and cue for 40 additional 10 Hz ticks in the paused copy. For each training view, drop its first two seconds, center the five lag differences per axis and the cue residual, and calculate their covariance and cross-products. Average those quantities with equal weight per view and fit a ridge correction with penalty 0.03 times the covariance trace. The speed comparison resamples tilt and cue together at ⅔ and 1½ times their recorded speed. Fit the positive gain and midpoint on the two original breaths. During tracking, only the present and past Polar packets enter the calculation. At a constant measured position the lag differences settle to zero.

**Sources.** [Training calculation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_setup_tempo.py) · [Pilot and box-pattern benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_setup_tempo.py) · [Live tracker and display instructions](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#run-the-two-breath-setup-as-live-polar-feedback)

### Can a second normal-breath setup correct the height?

**Plain language.** Pilot 1 originally learned the movement and height scale during a deep-breathing trial. Almost every later paced reading (4,784 of 4,791) was above the 90th-percentile height of those two setup breaths. We used the first two normal-depth breaths as a second chance to set the middle. They moved Pilot 1’s Polar trace down by 0.343 setup spans. Its gain, timing, and ability to stay above or below the guides were identical. Pilot 2’s original setup was already at normal depth, so the procedure gave a shift of zero. [Plot Pilot 1 after the second setup](../../?plot=control&readout=control_stage_normal_center&pilot=1&condition=normal&repeat=5#waveform-comparison)

| What the normal-depth setup updates | Vernier r | Rise / fall gain | Peak / trough height error | Overall level RMSE |
|---|---:|---:|---:|---:|
| Original pause-trained setup | 0.757 | 0.790 / 0.794 | 0.734 / 0.778 | 0.785 |
| Update height offset only | 0.757 | 0.790 / 0.794 | 0.562 / 0.606 | 0.618 |
| Refit the entire tracker | 0.754 | 0.658 / 0.654 | 0.354 / 0.509 | 0.475 |

In Pilot 1, the offset update brought peak and trough errors down to **0.828 and 1.040 spans**. That is still roughly a whole setup span at the lows. Across the 18 low, steady belt windows, typical absolute height error fell from 0.380 to 0.260, and **0 of 18** Polar windows met the steadiness criterion. The full refit gave smaller absolute errors but reproduced only about 65% of the belt excursion and followed 67 of 93 larger uncued changes, versus 71 with the offset update. We added the offset-only option to the live tracker and replay.

**Technical calculation.** Keep the original pause-trained setup. Use the first 20 s of the first normal/color trial, trial 7 in Pilot 1 and trial 1 in Pilot 2. At 10 Hz, find the 10th and 90th percentiles within each of the two cycles for the existing Polar estimate and its setup instruction. The difference between the average instructed and measured heights over these four anchors is the single additive correction. Freeze it before tracking. The replay starts this comparison after the entire designated setup trial and scores the same 24 reserved trials as before. Vernier enters only the evaluation. The proposal followed inspection of the original pilots’ height errors. Setup depth and elapsed time changed together in Pilot 1, so these recordings cannot isolate the cause of the improvement.

We also ran the live acquisition and participant display with simulated packets. During the final second of four-second high and low holds, the displayed levels were 1.172 and −0.375 on the scale with setup guides at 0 and 1. These levels were sustained beyond both guides. Running both pilots’ recorded H10 packets through the streaming calculation reproduced every published trial sample at six decimal places, including the withheld setup periods in the replay.

**Sources.** [Original-clock comparison of updating the offset and refitting](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_normal_setup.py) · [Fixed offset calculation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_setup_tempo.py) · [Live tracker instructions](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#run-the-two-breath-setup-as-live-polar-feedback)

### Does a second normal trial improve depth control?

**Plain language.** We asked whether two separate normal-breathing trials could show which sideways motion to subtract from the H10 reading. The new direction captured a little more of the belt’s rise and fall. It also made the peaks and troughs less accurate overall. Averaging the two setup heights while keeping the original direction gave the smallest overall height error, though Pilot 2’s error increased from 0.264 to 0.281 spans.

| Polar setup | Vernier r | Phase locking | Rise / fall gain | Level RMSE | Resolved same-cue depth changes from own turns (of 21) |
|---|---:|---:|---:|---:|---:|
| Current normal midpoint | 0.757 | 0.925 | 0.790 / 0.794 | 0.618 | 8 |
| Average both setup heights | 0.757 | 0.925 | 0.790 / 0.794 | 0.600 | 8 |
| Also adjust the sideways weight | 0.749 | 0.927 | 0.821 / 0.823 | 0.657 | 10 |

**Technical calculation.** Use the first two 10-second breaths of each of the first two normal/color trials (7 and 8 in Pilot 1, 1 and 2 in Pilot 2). Interpolate the two sets of tilt coordinates to their shared cue phases. Choose one sideways coefficient to reduce the mean squared difference between repetitions. Penalize departure from the original coefficient by 0.10 times the mean squared distance between corresponding tilt points. Freeze this coefficient and the mean of the two setup offsets. Keep the original gain and timing correction. All three methods scored the same subsequent 24 trials. The sideways adjustment recovered two more material same-cue depth changes but followed fewer uncued movements in their measured direction (21/55 small and 69/93 larger, versus 23/55 and 71/93).

**Sources.** [Repeat-normal comparison with `--two-normal-pairs`](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_normal_setup.py) · [Paired-breath criteria](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_paired_breaths.py)

### Can all three movement axes recover the deeper breath?

**Plain language.** We compared attempts at the same cue in which Vernier measured a change in breath depth. At the times when Vernier marked the high and low points, the total 3D change in the Polar strap’s angle identified the deeper attempt in 11 of 21 pairs. Using just the part of that movement along the fitted breathing axis got 14 right. The current waveform got 15 right. With Polar locating its own turns, all three got 9 right and 8 pairs had ambiguous Polar turns. These counts ask only whether the depth changed in the right direction. The resolved-change score above also requires a change of at least 0.05 setup spans.

**Technical calculation.** Use the normalized XYZ directions from completed packets on the same recorded clock. Take the completed-packet directions within half a second on either side of each endpoint. Between the high and low neighborhoods, compute the median angle from the full chord between directions and the median angle from its absolute projection onto the fitted static axis. The projected angle retained a median 38% of the total angle across those 42 breaths. Total movement includes changes in other directions. It cannot by itself distinguish inhalation from exhalation.

We also tested a curved path through five measured setup positions and mapped each incoming reading to its nearest point along that path. The path doubled back through 157° in Pilot 2. Although the sensor kept moving, its projected position landed on a corner on 4,439 of 4,788 scored ticks, including a complete trial. The final waveform’s correlation fell to 0.517 and it reproduced only 42% and 45% of measured rises and falls. The path extended beyond both setup ends and passed a four-second simulated hold on a straight path. The recorded geometry exposed a loss of control inside the setup range.

**Sources.** [Angular depth on the same 21 paired breaths](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_paired_angular_depth.py) · [Curved path, linear comparison and projection checks](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_setup_arc.py)

### Does adding a middle height anchor help?

We used the measured middle of each wearer’s two setup breaths as a third reference point. This lets increases above and below that point have different gains. All four settings use the same pause-trained Polar waveform as input, hold their gain fixed during tracking, and extend beyond the setup range.

| Fixed setup scale | Vernier r | Rise / fall gain | Peak / trough height error | Steady in the 12 later low windows |
|---|---:|---:|---:|---:|
| Original low and high anchors | 0.757 | 0.790 / 0.794 | 0.734 / 0.778 | 0 |
| Add middle, keep original slope beyond setup | 0.749 | 0.770 / 0.765 | 0.756 / 0.767 | 0 |
| Add middle, extend each side at its own slope | 0.748 | 0.938 / 0.932 | 0.946 / 0.769 | 1 |
| Move the midpoint only | 0.757 | 0.790 / 0.794 | 0.759 / 0.775 | 0 |

For each setup cycle, measure the 10th, 50th and 90th percentiles of both the Polar estimate and the instructed height. Average the corresponding landmarks across the two cycles. The primary three-point comparison joins these pairs by straight lines and uses the original gain past the outer points. The other two rows test extending the new slopes and changing only the offset. Extending the slopes brought the excursion gains closer to one, but increased the peak height error to 0.946 setup spans. [Reproduce the scale comparison with `--compare-level-scale`](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_setup_tempo.py)

All four scales followed **23 of 55 small** and **71 of 93 larger** uncued changes. There is a mathematical reason. Each endpoint of these changes is the median of five samples. Any fixed, strictly increasing scale keeps the middle sample in the middle and preserves which endpoint is higher. Changing the height scale alone therefore cannot recover any of the missed directions on this test. [See the measured uncued changes](../../?plot=control#uncued-change-scores)

### Can Polar identify which attempt was deeper?

**Plain language.** Sometimes the Polar trace moved farther on the
deeper attempt, but had too many small peaks to identify that breath
unambiguously. Packet history had one clear peak and following trough
in both attempts for 14 of 20 eligible pairs in Pilot 1 and 5 of 24
in Pilot 2. In the second wearer, 30 of the 48 individual Polar slots
contained extra turns. Vernier had one peak and following trough in all 48.

| Packet-history measurement | Pilot 1 | Pilot 2 | Both |
|---|---:|---:|---:|
| Paired breaths with a Vernier depth difference of at least 0.05 setup spans | 16 | 5 | 21 |
| Polar changed ≥0.05 in the belt’s direction using its own peak and trough | 6 | 0 | 6 |
| Polar changed ≥0.05 in the belt’s direction at Vernier’s peak and trough | 10 | 2 | 12 |

**Technical calculation.** Pair repetitions 5 and 6 within each wearer
and condition. Within each 40-second trial, detect turns separately
for each waveform using Gaussian smoothing (0.15 s standard deviation),
at least 1.5 s between like turns, and 10% of its 5th–95th percentile
span as prominence. Within each ten-second slot, require a unique peak
followed by a unique trough and at least 90 valid 10 Hz ticks. Depth
is their difference on the original waveform. Vernier supplied 44
usable pairs out of 48. A change scores when Polar’s difference is at
least 0.05 spans in the belt’s direction. Missing or ambiguous Polar
turns stay in the denominator. The independently marked packet trace
also followed 7 of 24 shifts in peak time and 6 of 23 shifts in trough
time (Vernier change ≥0.30 s, Polar change ≥0.10 s in the same direction).
These comparisons concern repeated paced breaths; intended effort was unrecorded.

Pause-trained Polar recognized **8 of 21** depth changes from its own turns and **12 of 21** when sampled at Vernier’s turns. Eight pairs lacked an unambiguous pair of Polar breaths. The original paced-midpoint readout reached the same counts. For Pilot 1, in the second breath of normal gray trials 32 and 33, Vernier measured depths of 0.743 and 0.950. Polar’s own turns gave 1.169 and 1.456, capturing the larger second breath. For Pilot 2, the fourth breath of deep gray trials 23 and 24 grew from 1.097 to 1.163 on Vernier while Polar’s own excursion fell from 1.596 to 1.553. These examples were selected by closeness to each pilot’s median material Vernier change. Across eight whole-trial deep–shallow comparisons, each method reproduced the larger deep excursion in all four Pilot 2 contrasts and reversed it in all four Pilot 1 contrasts. [See the paired-depth scores](../../?plot=control#paired-breath-depth)

**Sources.** [Paired landmarks, thresholds and matching sensitivity](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_paired_breaths.py)

### Did the display show the extra depth in a larger box breath?

**Plain language.** Two box breaths can follow the same timing and still
have different depths. The new scoring compares what changed between a
smaller and larger attempt on Vernier, in the Polar output, and on the
feedback display. In a synthetic recording the displayed difference had
**r = 0.945** against Vernier. The display kept only **43%** of the added
depth because the dot hit its limits. The emitted Polar level kept the
full difference.

**Technical calculation.** Use elapsed time since the corresponding
recorded cues. Compare the difference waveforms on the Vernier clock and
calculate how much the independently reviewed high and low four-second
holds changed on the belt and each output. The synthetic recording used
separate clocks for all five streams and linked **1,001** display frames
to their emissions. The test verifies the scoring path. A new paired
wearer recording is needed to measure voluntary control.

**Sources.** [Mark and score a pair of box breaths](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-a-smaller-and-larger-box-breath) · [Verification fixture](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/test_export_wearer_control.py)

### Can the live display time a paired box-breath test?

**Plain language.** The live display can cue one smaller and one larger
box breath with the same Polar setup and feedback scale. The wearer rests
between attempts. Each instruction is timestamped when its frame swaps.
The dot follows Polar throughout the test, and airflow shows when the
wearer actually held their breath.

**Technical calculation.** Start each of the four phases from the actual
software swap and keep its cue visible for at least **4 seconds**. Record
the depth request and cue timestamps in the same XDF as the fixed-scale
display, Polar, Vernier and airflow. In a Windows software loopback,
all **13** markers matched their display swaps and the eight phases ran
**4.014–4.018 seconds**. The dot went blank during a generated Polar
dropout. Physical screen timing and wearer-controlled results are pending.

**Sources.** [Record a pair with on-screen cues](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#show-and-record-the-paired-box-cues-on-the-live-display) · [Display implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_control_display.py) · [Wearer protocol](https://github.com/GeorgeFejer91/breathing-polar/blob/main/preregistration/respyra-h10-validation.md#wearer-directed-bio-responsiveness-development-block)

### Could a late box cue look like a deeper breath?

In a synthetic test, the exhale cue appeared one second later in one
attempt. The dot showed the same breath depth in both attempts. Matching
only the first cue made the timing difference look like a depth change,
with **r = 0.418** against the difference measured by Vernier. Matching
the recorded phase cues showed **zero change** in the displayed depth.

The scorer now compares the same number of seconds into each phase,
using the shorter of the two recorded durations. This applies to paired
box-breath differences. The main Polar–Vernier waveform comparison stays
on the original recording clock. The automatic cues also mark inhales and
exhales for blinded review. A generated recording carried both exhales into
the release scorer with a preceding airflow-verified high hold. [Paired box scoring and test](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#read-the-paired-depth-scores)

### Did the strap move farther on deep trials?

**Plain language.** In both wearers, the Vernier belt moved farther in
the deep condition in all four reserved comparisons. The matched-timing
Polar trace followed that difference in all four comparisons for Pilot 2
and reversed it in all four for Pilot 1. Looking at the original sensor
measurements tells us where the mismatch first appears.
[Plot the eight depth differences](../../?plot=control#depth-conditions)

| Pilot | Target | Repeat | Vernier change (setup spans) | Polar change (setup spans) | Raw Vernier change (N) | Raw Polar angular change (°) |
|---|---|---:|---:|---:|---:|---:|
| 1 | Color | 5 | +0.225 | −0.340 | +1.750 | −0.795 |
| 1 | Gray | 5 | +0.565 | −0.547 | +4.465 | −2.483 |
| 1 | Color | 6 | +0.337 | −0.219 | +2.636 | −0.491 |
| 1 | Gray | 6 | +0.584 | −0.111 | +4.571 | −0.467 |
| 2 | Color | 5 | +0.675 | +0.570 | +3.681 | +1.918 |
| 2 | Gray | 5 | +0.603 | +1.228 | +3.314 | +4.476 |
| 2 | Color | 6 | +0.685 | +1.044 | +3.783 | +3.352 |
| 2 | Gray | 6 | +0.652 | +1.016 | +3.577 | +3.954 |

**Technical calculation.** Subtract shallow-trial excursion from deep-trial
excursion within each wearer, repetition and target color. Take each
trial’s median excursion across the same ten-second slots in its deep,
normal and shallow conditions. All 96 slots from the 24 trials qualified.
Excursion is the 90th minus 10th percentile on each signal’s fixed scale
before trial display gain. For the raw acceleration check, average the 36
XYZ measurements in each native packet and normalize that vector. Use the
90th percentile of the angles between all pairs of distinct packet
directions in the slot. Apply the scalar excursion calculation separately
to the native Vernier force in newtons.

We also projected the native unit vectors onto each of 180 directions,
one degree apart, perpendicular to mean setup gravity. We measured the
90th–10th percentile spread of the signed inclination on each axis.
**Zero of 180 axes** gave a larger excursion in all four deep trials for
Pilot 1. **All 180** did for Pilot 2. This tests static projections on
these recordings. The grouped trial order, unmeasured posture and
absence of an independent chest-displacement channel leave the cause open.

We also checked the 36 original acceleration samples inside each packet.
In Pilot 2, both the spread of acceleration magnitude and the amount of
movement within a packet increased in all four deep trials. In Pilot 1,
magnitude spread increased in three comparisons and within-packet movement
in two. The smallest differences (0.018 and −0.020 mg) changed sign when
calculated from odd versus even samples. Magnitude spread uses the
90th minus 10th percentile of the native vector lengths within each slot.
Within-packet movement uses the median packet RMS distance from its own
mean XYZ vector. Both measure movement intensity. Steady high and low
positions can each have zero within-packet movement.

**Sources.** [Condition scoring and all three trial depths](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_depth_conditions.py) · [Native force, angles and axis sweep](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_depth_sensor_range.py)

### Can deep and shallow setup trials resolve the reversal?

**Plain language.** We tried teaching Polar which direction of strap
motion distinguished a deep trial from a shallow one. Each wearer’s
first gray-target examples came before the reserved trials. Their labels
were an imperfect guide. In Pilot 1 the earlier deep example had a
smaller measured belt excursion by 0.106 spans, while matched timing
gave it a larger excursion by 0.318. In Pilot 2 both measures were
larger on the deep example (0.610 and 0.750 spans).

**Technical calculation.** Use the first two ten-second slots in each
example. Within each slot, center the two Polar tilt coordinates and
calculate their covariance. Find the direction maximizing the difference
between the deep and shallow covariance matrices. Orient it toward the
setup inhalation direction. Rotate the matched-timing axis halfway
toward this direction, then refit the timing correction and fixed scale
on the original two paced setup breaths. Subsequent output uses Polar
alone. Across the 24 reserved trials, r fell from 0.743 to 0.604,
phase locking from 0.923 to 0.916 and rise/fall gains from 0.774/0.783
to 0.684/0.707. The four deep–shallow comparisons still reversed in
Pilot 1 and agreed in Pilot 2. On the separate same-cue comparison,
the number of depth changes recognized using Polar’s own turns rose
from 6 to 9 of 21. The original paced experiment used Vernier for feedback.

**Sources.** [Depth-axis setup, tracking and chronological evaluation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_depth_axis.py)

### Can a live detector confirm a turn?

**Plain language.** Waiting for a reversal lets a live detector register
an earlier peak or trough. On the same-cue trials this raised the number of
depth changes recovered from 6 to 9 of 21 for packet history, all in
Pilot 1. The underlying level stayed identical. In the six breaks the
detector picked up 142 of 181 Vernier turns and reported 434 extras.

**Technical calculation.** Compare reversals of 0.05, 0.10, 0.15, 0.20,
0.30 and 0.40 fixed setup spans on 46 development trials. Select the
highest equal-wearer F1 within one second, subject to median confirmation
delay ≤1 s and 90th percentile ≤2.5 s in each wearer. The selected
0.15-span rule matched 153 of 202 reserved paced turns within one second
at the stored extrema, with 120 extras. At the actual confirmation
times only 88 of 202 matched. The median confirmation delay was 0.7 s
and the 90th percentile was 2.5 s. The existing offline detector matched
159 of 202 paced turns with 107 extras and 87 of 181 uncued turns with
107 extras. The fixed reversal rule needs no cue, rate input or forced
decay. It cannot confirm a plateau until the wearer reverses far enough.

**Sources.** [Streaming turn detector and development selection](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_streaming_turns.py) · [Peak, confirmation and gap tests](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/test_streaming_turns.py)

### What happened when the cue was off between blocks?

**Plain language.** Both wearers took three 90-second breaks with the
instruments still recording. During Pilot 2’s middle break, the two
waveforms had essentially zero correlation and the median Polar movement
went the opposite way at the belt’s rises and falls. In Pilot 1’s last
break, Polar averaged 2.29 setup spans above Vernier. The recordings
leave breathing, posture changes and other movement mixed together.
[See all six breaks on the original scale](../../?plot=control#between-block-rest)

| Pilot | Break after trial | Vernier r | Phase locking | Rise / fall gain | Mean Polar minus Vernier | Level RMSE |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 9 | 0.230 | 0.464 | 0.335 / 0.504 | −0.109 | 0.694 |
| 1 | 18 | 0.649 | 0.643 | 1.278 / 1.436 | 0.368 | 0.901 |
| 1 | 27 | 0.260 | 0.182 | 0.156 / 0.298 | 2.288 | 2.689 |
| 2 | 9 | 0.551 | 0.521 | 0.750 / 0.555 | 0.309 | 1.202 |
| 2 | 18 | 0.009 | 0.285 | −0.031 / −0.257 | 0.009 | 0.980 |
| 2 | 27 | 0.053 | 0.326 | 0.868 / 1.023 | 0.521 | 1.280 |

**Technical calculation.** Keep the original first-two-breath
matched-timing fit and 10 Hz clock running across all trials and breaks.
Each interval uses its recorded rest start and end. All 5,402 ticks had
both Polar and Vernier readings and the target stream was silent. Use
the original fixed scale, measure level error in setup spans and score
each interval on its own. The phase score describes agreement of the two
recorded waveforms. The breaks have no independent airflow, posture or
instructed hold labels.

**Sources.** [Inter-block rest scores for three frozen readouts](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_rest_breaks.py) · [Plotted samples](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/plot_rest_breaks.py)

At the start of the recorded target stream in the 24 reserved trials,
matched timing followed 16 of 19 measurable Vernier changes in the right
direction by at least 0.05 setup spans. At the end it followed 11 of 21.
The correlations between the sizes of all 24 changes were 0.673 at onset
and 0.030 at offset. Packet history followed 16 of 19 and 10 of 21.
For each change, subtract the median level in the four seconds before
the boundary from the median in the four seconds after. The first target
sample appeared during the countdown, about three seconds before the
tracking marker. These comparisons use stream timestamps. The recordings
provide no independent label of an intentional change at either boundary.
[Continuous cue-boundary analysis](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_cue_transitions.py)

### Can the H10 flag an unreliable level on its own?

**Plain language.** We flagged movements that differed from the wearer’s
own 30-second range setup. During the 24 reserved trials this kept
32% of samples. Their mean absolute error against Vernier was **0.819**
setup spans, compared with **0.607** among the flagged samples.
During the six breaks, excluding flagged samples helped in one wearer and
increased error in the other. The warning was evaluated separately from
the displayed waveform.

**Technical calculation.** Fit a plane through the origin to setup
acceleration directions. For each completed packet, measure distance
from that plane, deviation of the median acceleration magnitude from
setup, and the root-mean-square rate of XYZ change within the packet.
Flag the tick if any measure exceeds its own setup 95th percentile,
with a one-count floor for each feature. Retain the latest fresh packet
for up to 0.75 s. Weight the two wearers equally when summarizing error
and coverage. The warning flagged 35% of paced samples whose error
reached 0.5 setup spans and 74% of samples with smaller errors.
It missed a settled simulated lean in the breathing direction even
though it detected a sideways lean. A flagged sample indicates motion
outside the range seen in setup.

**Sources.** [Warning features and error by coverage](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_polar_quality.py) · [Simulated holds and lean](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/test_polar_quality.py)

## Does Polar recognize deeper uncued breaths?

**Plain language.** During each wearer’s final three-minute rest, a
larger Vernier breath usually produced a larger Polar rise. The table
compares the two sensors at the belt’s trough and following peak.
Depth rank correlation measures whether breaths appear in the same order
from shallowest to deepest. A median rise gain of 1 means equal movement.
[Plot all 44 breaths](../../?plot=control#uncued-breath-depth)

| Polar readout | Depth rank correlation, Pilot 1 / 2 | Median rise gain, Pilot 1 / 2 |
|---|---:|---:|
| Fast Polar | 0.650 / 0.659 | 0.882 / 0.358 |
| Two-breath calibrated gain | 0.815 / 0.608 | 1.333 / 0.598 |
| Two-breath matched timing | 0.817 / 0.642 | 1.251 / 0.707 |

**Technical calculation.** Detect turns for scoring after Gaussian smoothing
with a 0.15 s standard deviation. Require 1.5 s between peaks of the same
kind and 10% of the channel’s 5th–95th percentile span as prominence. Score
unsmoothed rises and falls on complete belt trough–peak–trough cycles.
Matched timing moved in the belt’s direction on all 27 cycles in Pilot 1
and 17 in Pilot 2. Compared with the preceding breath, it agreed whether
depth increased or decreased on 21 of 26 and 12 of 16 transitions.

Finding the turns from Polar alone was harder. Within one second, 27 of 30
Polar peaks matched 29 belt peaks in Pilot 1. In Pilot 2 only 15 of 30
matched 19 belt peaks. Each turn could match once. Only 9 complete cycles
in Pilot 1 and none in Pilot 2 had both troughs and the intervening peak
independently matched. The baselines show natural changes in chest movement.
Neither contained an instructed hold or a record of the wearer’s intended depth.

**Sources.** The scoring script includes detector and timing-tolerance
sensitivity checks. [Uncued-breath analysis](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_uncued_breaths.py) · [Per-breath measurements](../../replay/pilot-uncued-depth.csv)

### Did Polar follow changes in breathing pace without a cue?

**Plain language.** We looked for two neighboring breaths where Vernier
showed that the second was at least one second shorter or longer than the
first. Across the six breaks and both final rests, matched-timing Polar
showed a change of at least one second in the same direction in **4 of 79**
cases. Often the Polar trace had extra turns or missed one, so two
corresponding breaths could not be identified. These are naturally
occurring changes. The wearers’ intended pace was unrecorded.

| Recording | Belt changes of ≥1 s | Both breaths identified from Polar | Same direction and ≥1 s on Polar |
|---|---:|---:|---:|
| Pilot 1, three breaks | 30 | 2 | 2 |
| Pilot 1, final rest | 13 | 2 | 2 |
| Pilot 2, three breaks | 27 | 1 | 0 |
| Pilot 2, final rest | 9 | 0 | 0 |

**Technical calculation.** Time each complete breath from trough to
trough with one intervening peak. Compare consecutive breath durations
that share the middle trough, within each uninterrupted Vernier interval.
Mark each waveform's turns independently using the settings above.
All three troughs and both peaks must match one-to-one within one second,
with complete consecutive Polar cycles and continuous coverage.
Every qualifying belt change stays in the denominator. Requiring only
three consecutive matched Polar troughs recovered 6 of 79. Smoothing
only the Polar trace more heavily for marking (1 s Gaussian standard
deviation) recovered 2 of 79 using all five turns. These marks were
calculated offline on the original feedback waveform.

**Sources.** [Breath periods, matching and final rests](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_uncued_breaths.py) · [Six recorded breaks](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_rest_breaks.py)

### Did the feedback speed up and slow down with the wearer?

**Plain language.** Two traces can both have a median of 10 breaths a minute even
if just one speeds up and slows down. The scorer now checks each measured
pace change. In a simulation, the responsive signal followed **3 of 3**
changes. The fixed-rate signal recovered **0 of 3** despite the same
median breathing rate.

**Technical calculation.** Match two consecutive complete breaths on the
original timestamps for Vernier, emitted Polar and the display. Compare
changes of at least one second in breath period. Keep each eligible
Vernier change in the denominator when output is missing or its turns
cannot be matched. In six later uncued blocks from the two pilots, live
rest + gain recovered **1 of 65** changes and vibration-corrected tilt
recovered **2 of 65**. On the reserved paced trials, vibration correction
reached **r = 0.778** and phase locking of **0.933**. The archived trials
used Vernier-driven feedback. Voluntary pace control with Polar-driven
feedback still needs a wearer recording.

**Sources.** [Pace change scoring and pilot comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#score-changes-in-uncued-pace)

### Does removing short spikes restore control of breathing pace?

**Plain language.** Two filters removed isolated spikes during simulated
holds and preserved the final height after a small adjustment. On the
recorded Polar signal, the spike detector replaced only **19 of 6,602**
uncued readings. It recovered **0 of 65** measured pace changes, the same
as delaying the signal by one tick without removing spikes.

**Technical calculation.** Compare a one-tick delayed spike switch with
a robust slope fit that uses only the latest five, seven or nine readings.
On the vibration-corrected signal, the nine-reading fit recovered
**2 of 65** uncued changes, equal to the existing readout. Paced signed
correlation fell from **0.778 to 0.770**. The clean simulation preserved
both **0.48 mm** adjustments near the ends of the drum's travel, while a
six-tick disturbance still produced the full **0.25-span** error. Keep
the existing live feedback for a paired wearer recording.

**Sources.** [Reproduce the two pilot and simulation comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-short-spike-filters-without-flattening-held-levels) · [Sen's slope estimator](https://doi.org/10.1080/01621459.1968.10480934)

### Can the wearer see movement past the display range?

**Plain language.** The previous live meter stopped its dot at −1 and 2,
even while the Polar number kept changing. In one 90-second break, the
dot would have stayed at the top for **44.7 seconds**. The Polar signal
actually moved between 2.16 and 4.65 during that stretch. The new
meter gives these levels distinct positions, from 77% to 91% of its
height. These are reconstructed display positions. Both pilots in the
original experiment received Vernier feedback.
[Compare the two meter positions in the replay](../../?plot=control#live-display-range)

**Technical calculation.** Apply both live display mappings to the
matched-timing Polar output on the same 10 Hz ticks, with the original
setup scale. Across 24 reserved trials, 485 of 9,579 Polar readings lay
outside the old linear display bounds. Across the six breaks the count
was 1,252 of 5,402. During the longest pinned interval (Pilot 1, after
trial 27), 447 consecutive ticks mapped to the upper edge. They span
44.6 seconds from first sample to last, or 44.7 seconds of 10 Hz updates.

The new dot keeps its linear response from −1 to 2. Beyond those levels
it enters a fixed margin on either side. Each margin uses `m = 1.5`
setup spans. At distance `d` outside the linear interval, the dot moves
another `m × d / (m + d)` into the margin. A steady input gives a
steady position. This allocates less screen space to each unit of
movement. At the default 680-pixel window height, the distance from the
low to high setup guide is about 66 logical pixels, down from 131.
Alongside the stationary guides, a graduated ruler shows the original
Polar value at the dot. Its tick spacing stays fixed even in the outer
margins. At the default size a 0.1-unit change moves the reading by
6.6 logical pixels relative to the graduations. Both the ruler and dot
stop moving when the sensor level is steady.
The scorer records the dot’s displayed displacement in setup-guide units
and the original sensor output separately.
[See the live meter at a simulated Polar level of 5.10](../../replay/polar-live-meter.png)

**Sources.** [Meter mapping and participant display](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_control_display.py) · [Archived signals on both meter scales](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_display_range.py) · [Plotted samples](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/plot_display_range.py)

### Does feedback keep moving beyond the setup levels?

**Plain language.** Suppose someone is already above their setup level
and breathes in a little more. The dot should still rise. We tested the
live meter with a simulated input that copied Vernier exactly. A clipped
dot followed the overall waveform with **r = 0.987**, yet stayed still
during both extra movements near the limits. The compressed dot showed
**79%** of each extra movement. This test isolates what the screen does
with the signal it receives.

**Technical calculation.** Start each extra change at a simulated
meter bound of −0.2 or 1.2 and move another 0.40 setup spans. Divide the
emitted or displayed change by the measured Vernier change at the same
times. The mapper with a 1.5-span outer margin moved another 0.316 spans
in each direction. The scorer also checks native output continuity. One
blank frame between Vernier ticks reduced complete depth coverage from
six cycles to five in a separate simulation with r = 1.000. Wearer tests
with concurrent Vernier and independent airflow are still pending.

**Sources.** [Scoring instructions and test inputs](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#score-movement-beyond-the-setup-anchors) · [Wearer-control scorer](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/score_wearer_control.py)

### How soon does the dot respond after a hold?

After a high hold, a dot that is pinned to the edge can stay there
while the Polar signal has already begun to fall.
In a generated recording, Polar reached the release threshold **25 ms**
after Vernier. The clipped dot took **342 ms** and the compressed dot
took **82 ms** to reach the same threshold.

The scorer times the first quarter of the measured Vernier movement
using the original belt, emission, and display clocks.
Both versions used a generated 17 ms emission-to-swap delay. The
scorer links a marked release to the preceding reviewed hold and keeps
track of airflow verification. In a separate simulation, inserting one
blank frame between two Vernier samples left the measured endpoint
movement intact and made the arrival time unavailable. [Hold-release measurement and test results](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#score-response-timing-after-a-hold) · [Wearer-control scorer](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/score_wearer_control.py)

### Can finer motion history improve feedback?

**Plain language.** The H10 delivers many measurements together. By the
time a packet arrives, it can tell us more about how the chest moved a
second ago than the display knew at that moment. Using this finer history
slightly improved paced correlation. The improvement came with less
movement per breath and weaker agreement during uncued rest. A second
approach gave more weight to patterns of movement seen during setup.
[Plot packet history against Vernier](../../?plot=control&readout=control_packet_history#waveform-comparison) · [Plot local motion against Vernier](../../?plot=control&readout=control_local_motion#waveform-comparison)

| Polar calculation | Paced Vernier r | Phase locking | Rise / fall gain | Between-attempt r / gain | Uncued r, Pilot 1 / 2 |
|---|---:|---:|---:|---:|---:|
| Current matched timing | 0.743 | 0.923 | 0.774 / 0.783 | 0.228 / 0.434 | 0.537 / 0.616 |
| History inside completed packets | 0.745 | 0.922 | 0.729 / 0.751 | 0.226 / 0.405 | 0.501 / 0.608 |
| Motion resembling the setup breaths | 0.729 | 0.913 | 0.734 / 0.732 | 0.221 / 0.420 | 0.613 / 0.590 |

**Technical calculation.** Both alternatives use the original two-breath
geometry. The packet method smooths acceleration at its native 100 Hz
rate with a trailing 120 ms average, magnitude correction and 120 ms
exponential time constant. At a 10 Hz output tick, it uses the last row
of the latest available packet and native rows for delays of 0.4 to
2.0 s, allowing for time since packet receipt. It refits the timing
correction and two anchors using the setup cue. Reusing the earlier display
scale gave the same r and rise/fall gains of 0.758/0.781.

The nonlinear alternative fits residual setup error using a local linear
kernel on the ten recent tilt changes. Inputs are divided by setup RMS
motion length. Kernel width is 1 and the ridge penalty is 0.03 times
the kernel trace. The correction goes to zero on a steady input. Across
five width and penalty settings, paced r ranged from 0.703 to 0.743.

In a simulated box breath, strap tilt rose for four seconds, stayed high
for four, fell for four, then stayed low for four. Packet history kept
the trace above 1 throughout the high hold and below 0 throughout the
low hold. It still moved by 0.104 and 0.127 setup spans across those
holds as the filter settled. In the last second it averaged 1.161 and
−0.161, with less than 0.00002 spans of movement in either. Localized
motion correction also kept the two levels distinct. Both simulations
assume the strap keeps its tilt when the chest holds its position.
[Four-second box test](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/test_setup_motion_screen.py)

**Sources.** Each paced result uses 24 reserved trials from the same
two development pilots. Run the two-breath benchmark with `--motion-alternatives`.
[Motion calculations](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_setup_motion_screen.py) · [Benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_repeat_setup.py)

### Does a smoother trace mean fewer false peaks?

**Plain language.** Peak counts depend on what the scoring software calls
a peak. Looking across a longer window can ignore little bumps. Applying
that smoothing to the level the wearer sees can also flatten a real rise.
[See the two sets of peak marks on one waveform](../../?plot=control#rest-peak-markers)

**Technical calculation.** Keep the Vernier peaks fixed. To mark Polar peaks
offline, change the standard deviation of the symmetric Gaussian smoother
from 0.15 to 1 s. Each detected peak can match one belt peak within 1 s.
In Pilot 2, this changed 15 matches and 15 extra peaks to 17 matches and
one extra, out of 19 belt peaks. The feedback samples stayed identical.
In Pilot 1, matches fell from 27 to 24 and extra peaks stayed at three.

Applying the 1 s smoother to the actual Pilot 2 waveform instead changed
its r from 0.616 to 0.640 while reducing its median rise at belt turn times
from 0.707 to 0.445. At this setting, the smoother uses samples up to
four seconds ahead of the point being labeled. A causal 0.6 s
exponential smoother gave r = 0.479 and a median rise gain of 0.547.
Even granting individual native rows before their packets arrived left
14 extra Pilot 2 peaks with the original peak rule.

**Sources.** These are sensitivity checks on the two recorded three-minute
baselines. The peak counts do not measure a person’s ability to hold a
level. [Turn and packet comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_turn_sources.py)

### How closely do other chest belts follow Vernier?

In an independent study of 104 adults, we compared an upper-chest
inductive belt (RIP) and a mid-chest piezoelectric belt (PZT) with the
Vernier worn below them. Each belt used its own first 30 s of natural
breathing to set its scale. We scored the next 60 s of natural breathing
and seconds 5–65 of breathing paced at 12 breaths/min. We kept each
sensor’s recorded polarity and used identical published row times. The
authors aligned the independently recorded Vernier after acquisition.
[Study and placement](https://doi.org/10.1038/s41597-026-08572-7) · [Original recordings](https://doi.org/10.5281/zenodo.22101287)

| Belt compared with Vernier | Median natural r | People at r ≥ 0.90 | Median paced r | People at r ≥ 0.90 |
|---|---:|---:|---:|---:|
| Upper chest (RIP) | 0.566 | 4 / 104 | 0.386 | 0 / 104 |
| Mid chest (PZT) | 0.647 | 8 / 104 | 0.402 | 5 / 104 |

Sensor location, sensing principle and residual timing differences all
affect this comparison. These cross-belt results provide context for the
0.90 target. Assessing the H10 against that target requires its own paired
recordings. A separate public study did record 20 people with both the
H10 and Vernier. Its released Polar files contain heart and breathing
summaries; the raw XYZ needed to run the tracker is absent.
[Cross-belt analysis](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_reference_belts.py) · [20-person H10 and Vernier archive](https://doi.org/10.6084/m9.figshare.33286755.v2)

Two other studies paired these devices. BreathePulse used the H10 for ECG
and the Vernier for breathing. Its fan cued a slower pace based on the
wearer's baseline. The Gong et al. archive includes Vernier force,
respiratory rate and heart rate during daily movements. Neither source
provides a paired H10 acceleration waveform with which to test this
tracker during user-controlled holds.
[BreathePulse measurements, section 4.3](https://lab.plopes.org/published/2024-IMWUT-BreathPulse.pdf#page=9) · [Gong et al. study](https://doi.org/10.1145/3463517) · [Gong et al. data](https://github.com/jamesdeep/VitalSign)

### Does combining two chest belts improve agreement with Vernier?

**Plain language.** Combining the two chest measurements helped, but the
best mix still reached a median signed correlation of 0.717 in natural
breathing and 0.546 in paced breathing across 70 held-out people. Those two
results used different timing settings. The paced version also had lower
phase locking than the simple mix. None of the tested versions stayed
both steady and at the right level in the 56 four-second quiet low
intervals. The recordings supplied no eligible high intervals or
instructed holds.

| Input to the comparison | Natural r | Paced r |
|---|---:|---:|
| Upper belt alone | 0.596 | 0.393 |
| Mid belt alone | 0.672 | 0.416 |
| 25% upper + 75% mid | 0.717 | 0.465 |
| Selected mix, no delays | 0.660 | 0.442 |
| Selected mix, fixed delays | 0.600 | 0.546 |

The 25/75 mix without delays reached r ≥ 0.90 in 7 of 70 natural trials.
It reproduced 61% of Vernier's rise and 59% of its fall at the median.
The selected delayed mix reached r ≥ 0.90 in 2 of 70 paced trials and
reproduced 30% of the rise and 27% of the fall. Even selecting the best
tested mix and delays separately after seeing each reserved Vernier trace
gave median r of 0.828 natural and 0.755 paced. This was an external belt
comparison. Translating either weight into a linkage ratio would require
paired measurements of actual tape travel, rotor output and Vernier force
on the intended mount.

**Technical calculation.** Scale each sensor independently with its own
5th and 95th percentiles from the first 30 s of natural breathing. Freeze
those scales and combine the upper and mid sensors with nonnegative weights
summing to one. The output has no clipping or moving baseline. Use the same
60 s windows and published 10 Hz row timing as the cross-belt comparison.
On 34 development participants, choose weights in five-percentage-point
steps and independent delays of 0–1.0 s in 0.1 s steps. Maximize the average
of the natural and paced median signed correlations with Vernier. The
selected no-delay weights were 70% upper and 30% mid. The selected delayed
weights were 25% upper and 75% mid, with delays of 0.9 and 0.2 s. A reserved
participant's Vernier signal is used only for scoring the fixed recipes.
Compute gain between Vernier turn times and phase locking in the 0.04–0.45 Hz
respiration band. Select nonoverlapping four-second windows where the Vernier
5th-to-95th percentile span is at most 0.10 setup spans and its median
level is ≤0.25 or ≥0.75. Success requires output excursion and mean absolute
error against Vernier to each be at most 0.10 setup spans. The recordings
contain chest belts with different sensing mechanisms and placements.

**Sources.** [Study and placement](https://doi.org/10.1038/s41597-026-08572-7) · [Original recordings](https://doi.org/10.5281/zenodo.22101287) · [Reproduce the two-belt comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_reference_belt_fusion.py)

## What can the cue predict on its own?

**Plain language.** Even a trace made entirely from the pacing cue scored
r = 0.938 against Vernier. When a person followed the same cue differently
on the next attempt, the cue was nearly identical. Its correlation with
those measured differences was only 0.008.

**Technical calculation.** Score the actual recorded cue on the same
24 paced windows and 12 matched pairs as each Polar trace. To measure
a change in timing, fit the ten-second fundamental to each eligible cycle
at its recorded times, then subtract the second attempt’s phase delay from
the first. Of 48 matched cycle pairs, 14 differed by at least 0.30 s on
Vernier, all in Pilot 1. The calibrated-gain Polar trace identified the
direction of 11 of those shifts with a change of at least one 0.1 s
inference tick. Matched timing identified 10 of 14. The recorded cue
produced zero such responses.

**Sources.** These phase fits are retrospective timing measurements.
The tracker receives no cue during these trials.
[Cue and timing comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_cue_control.py)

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

Using each wearer’s first uncued baseline to learn the belt relationship
from the same six XYZ time points reached r = 0.779 and 0.725 on their final
uncued baseline. Even fitting the linear weights to the final interval itself
gave at most 0.854 and 0.762 with those inputs. These are diagnostics for
this particular input set, computed with access to the wearer’s Vernier data.

## What happened on holds?

### When Vernier was steady for four seconds

**Plain language.** In six uncued breaks and two final rests, we found
18 separate four-second intervals when Vernier was both low and steady.
In every one, the matched-timing Polar estimate moved more than the belt
stability threshold. These recordings contained no comparable steady high
interval and no independent airflow or hold instruction. They show the
movement a wearer would have seen during quiet belt measurements.
[See one measured example from each wearer](../../?plot=control#quiet-vernier-levels)

| Wearer | Low and quiet Vernier windows | Also quiet on matched Polar | Median movement, Vernier / Polar (setup spans) |
|---|---:|---:|---:|
| Pilot 1 | 8 | 0 | 0.083 / 0.466 |
| Pilot 2 | 10 | 0 | 0.048 / 0.289 |

**Technical calculation.** Divide each marked rest into nonoverlapping
four-second windows starting at its beginning. All 222 windows had
complete coverage. Low means a median at or below 0.25 on the original
setup scale, and high means at or above 0.75. Quiet means the 95th
minus 5th percentile spans at most 0.10 setup units. To check for missed
high levels at the edges of these windows, move the start every 0.1 s
within the marked rests. Even allowing twice as much movement yielded
zero high windows. Overlapping windows only check coverage.

Removing the timing correction while keeping the fitted tilt, gain and
offset fixed made 5 of the 18 windows quiet on Polar, all in Pilot 2.
The median Polar movement then fell to 0.428 and 0.102 spans in the two
wearers. The same change reduced paced Vernier r from 0.743 to 0.547.
The repeated tilt direction stayed quiet in 2 of 18 windows, both in
Pilot 2. Rest-adjusted tilt stayed quiet in 0 of 18 with either midpoint,
despite its higher paced waveform correlation.
That trade-off matters for a display that should follow both a moving
breath and a held level.

The [replay leaderboard](../../?plot=control#control-benchmark-title) shows two rest measurements for each plotted Polar readout. **Quiet windows** counts how many of the 18 also met the 0.10-span movement threshold on Polar. **Quiet level error** measures how far apart the two traces were vertically. Take the absolute distance at each shared sample time, average it within each window, then take the median over the windows. The setup anchors are one span apart. A line can stay still at the wrong height, so read both columns together. Uncorrected tilt and direct tilt each stayed steady in 7 of 18 windows, with typical height errors of 0.444 and 0.740 spans. The normal-breath midpoint had a typical height error of 0.260 spans and stayed steady in 0 of 18. Limiting its timing adjustment reduced that error to 0.231 spans and stayed steady in 2 of 18. Completed-packet history had an error of 0.276 spans and stayed steady in 1 of 18.

Select any count to open [the four-second replay](../../?plot=control#quiet-window-replay). Choose a wearer’s interval to see the belt and Polar on the same vertical scale. The caption reports that interval’s measured Polar movement and its mean distance from Vernier.

**Sources.** [Quiet-window criteria](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_quiet_levels.py) · [Four-second leaderboard calculation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/export_control_replay.py) · [Representative measured traces](../../replay/quiet-vernier-levels.svg)

### What happens when the measured tilt stops?

**Plain language.** Suppose a wearer reaches the top or bottom of a breath and the H10 becomes perfectly still. Would the feedback stay at the height they saw when they stopped? We simulated 142 such stops after recorded movement. Neither wearer was asked to hold their breath at these points. With the normal-breath midpoint and timing correction, the display stayed within 0.10 setup spans of its starting height in **63 of 142** stops. In Pilot 1 it typically rose a little farther after a peak and fell farther after a trough. In Pilot 2 it typically fell after a peak and rose after a trough. [See the four seconds after each stop](../../?plot=control#turn-stop-simulation)

| Wearer | Simulated peaks / troughs | Median shift after 4 s at a peak | Median shift after 4 s at a trough | Median time to settle, all stops |
|---|---:|---:|---:|---:|
| Pilot 1 | 35 / 35 | +0.054 spans | −0.067 spans | 0.25 s |
| Pilot 2 | 36 / 36 | −0.152 spans | +0.178 spans | 1.20 s |

**Technical calculation.** Of 96 ten-second slots in the 24 reserved trials, 71 contained one measurable Vernier peak followed by one trough. Vernier identified the times to test. At each turn, we copied the running Polar tracker and repeated the same three-axis reading from the last available H10 packet every 0.1 seconds for four seconds. The median of the largest absolute departures from the starting height was **0.125 spans**. All 142 settled within 0.05 spans of the final static level by 2.0 seconds (median 0.7 seconds). The usual quiet-window score measures the 95th minus 5th percentile over the first 40 ticks. It classified 71 of 142 as quiet because it can miss brief departures from the starting height.

Removing only the timing correction kept 141 of 142 stops within 0.10 spans of their starting height, and all 142 met the quiet-window criterion. On the *recorded* low, steady Vernier intervals, direct tilt stayed quiet in 6 of 18 and the full readout in 0 of 18. Keeping the correction improved paced waveform correlation from 0.566 to 0.757. [Stop simulation and scoring](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_turn_stops.py)

### Can Polar limit movement after a stop?

Yes, if the H10 keeps sending the same acceleration reading. The replay option **Tilt with limited timing adjustment** uses the latest packet to calculate the height where feedback would settle if that reading continued. It allows the usual normal-midpoint estimate to move up to 0.05 setup spans above or below that height. When the packet value stays identical, those two limits stay 0.10 spans apart. Even with movement in the tracker's recent history, the feedback can therefore move at most 0.10 spans from its height at the stop. When the wearer changes tilt, both limits move with it, including beyond the original setup heights. [Plot the limited adjustment against Vernier in Pilot 2](../../?plot=control&readout=control_hold_stable&pilot=2&condition=normal&repeat=5#waveform-comparison)

The limited adjustment met that guarantee in **142 of 142** simulated stops. During the **18 recorded intervals** where Vernier stayed low and steady, the H10 continued to register small changes. Only **2 of 18** Polar intervals met the quiet-window criterion. The typical absolute height error in those windows was 0.231 setup spans. The two wearers saw Vernier feedback during paced trials and received no hold commands in these rest intervals.

We also tested a different use of the same two Polar setup breaths. At each of 180 times with two seconds of preceding data, we simulated a stop lasting four seconds. We refit the ten timing coefficients once, giving equal weight to preserving the original setup waveform and reducing movement after each simulated stop (λ = 1). The tilt direction, positive gain and normal-breath midpoint stayed fixed. This research variant held within 0.10 spans of entry in **92 of 142** simulated stops. Its median settling time fell from 0.7 to 0.3 seconds. It stayed quiet in **1 of 18** measured intervals. [Setup-only timing refit and scoring](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_stop_training.py)

In a second fit, we required each of the 40 feedback updates after each setup stop to stay within 0.10 spans of the entry height. Both wearers' setups admitted a solution. On the later trials it met the entry limit at **112 of 142** simulated stops, up from 92. It stayed quiet in **2 of 18** measured intervals. The stricter fit also reduced the sizes of the measured rises and falls and lowered paced correlation to **0.670**. We kept it as a research comparison. [Setup constraints and held-out comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_stop_training.py)

| Polar readout | Paced r / PLV | Rise / fall gain | Peak / trough height error (spans) |
|---|---:|---:|---:|
| Normal-breath midpoint | 0.757 / 0.925 | 0.790 / 0.794 | 0.562 / 0.606 |
| Timing refit on simulated stops | 0.728 / 0.923 | 0.692 / 0.690 | 0.548 / 0.619 |
| Timing refit with a 0.10-span setup limit | 0.670 / 0.906 | 0.613 / 0.595 | 0.527 / 0.640 |
| Tilt with limited timing adjustment | 0.676 / 0.927 | 0.612 / 0.603 | 0.537 / 0.651 |

Across the 24 reserved trials, limiting the adjustment preserved phase agreement (PLV 0.92692), but waveform correlation fell to 0.67554. At Vernier’s peaks the mean absolute height error fell by 0.025 spans, while at its troughs it rose by 0.045 spans. Pilot 2’s feedback reproduced only 33% of the belt’s rise and 31% of its fall. During unpaced breaks and final rests, the limited adjustment followed **31/55 small** and **70/93 larger** changes in the correct direction. The normal-breath midpoint followed 23/55 and 71/93, and the timing refit followed 28/55 and 71/93. Following the wearer’s smaller changes and reproducing the full height of a paced breath remain separate requirements. [Compare the measured changes](../../?plot=control#uncued-change-scores)

### What could any trace inside the shaded band recover?

**Plain language.** The shaded strip in the replay follows the height measured by the latest Polar packet. The timing calculation can move the feedback anywhere inside that strip. In Pilot 1 the whole strip moved during all eight low, steady Vernier intervals. In Pilot 2 a steady line could have fit inside it in seven of ten intervals. The live calculation stayed steady in two. In the linked Pilot 2 example a perfectly flat line could have fit for four seconds, while the actual feedback moved 0.146 setup spans. [Plot the Pilot 2 interval](../../?plot=control&quiet=control_hold_stable&quietZoom=1&quietWindow=2-final-168#quiet-window-replay) · [See the strip move in Pilot 1](../../?plot=control&quiet=control_hold_stable&quietZoom=1&quietWindow=1-18-36#quiet-window-replay)

| What the ±0.05-span rule allows on these recordings | Actual limited-timing feedback | Best possible within the strip |
|---|---:|---:|
| Mean signed correlation with Vernier over 24 paced trials | 0.676 | 0.795 |
| Paced trials reaching 0.90 | 1 of 24 | 6 of 24 |
| Low Vernier intervals with Polar movement ≤0.10 spans | 2 of 18 | 7 of 18 |
| Intervals staying within 0.10 spans of the actual starting Polar height at every tick | 2 of 18 | 6 of 18 |

**Technical calculation.** At each of 9,579 paced samples, allow every height within ±0.05 setup spans of the latest packet’s settled height. For each trial, use its entire recorded Vernier waveform to find the sequence inside those limits with the greatest signed Pearson correlation. The average of those per-trial maxima is 0.795. A common half-width of **0.12825** spans was needed before even this hindsight calculation could average 0.90. A wider strip gives the live calculation more choices. Finding the right choice from Polar alone is a separate task. These limits apply to this mapping and these recordings.

For quietness, score the middle 90% of the 40 heights in each four-second interval. To find the smallest possible spread, try holding a single height, move it to the nearest allowed edge whenever it falls outside the strip, and choose the height giving the least spread over the window. Eleven windows had too much movement to meet the 0.10-span criterion anywhere inside the strip. Among the five additional windows that could have passed, the actual smoothed direct-tilt trace met the criterion and lay inside the strip throughout four. This analysis permits looking ahead through a whole interval. These were naturally quiet, low Vernier levels. There were no instructed box-breathing holds.

**Sources.** [Correlation limits and independent optimization](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_packet_band.py) · [Quiet-window calculation and export](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_quiet_packet_band.py) · [Plotted packet heights and per-window limits](../../replay/pilot-quiet-packet-band.json)

### Does changing the display gain recover breath depth?

**Plain language.** Two adjustments changed different parts of the feedback. Turning up the gain made a breath move the display farther. Recentering once during a scheduled rest moved the whole next trace up or down. Together they reproduced about **93% of Vernier’s rise and fall** on the 24 reserved paced trials, and brought the average peak and trough closer to the measured heights. Pilot 1 benefited much more than Pilot 2. Neither adjustment changes when a breath turns. Both leave the wearer free to move past the setup guides. [Plot each adjustment and their combination against measured Vernier](../../?plot=control#height-adjustment-replay)

| Polar calculation, 24 paced trials | Mean rise / fall gain (ideal 1) | Absolute peak / trough error (setup spans) | Overall height error (RMSE, spans) |
|---|---:|---:|---:|
| Original normal-breath midpoint | 0.790 / 0.794 | 0.562 / 0.606 | 0.618 |
| Gain and midpoint from two additional normal setup breaths | 0.929 / 0.932 | 0.621 / 0.651 | 0.664 |
| One height adjustment during each preceding rest | 0.790 / 0.794 | 0.292 / 0.340 | 0.360 |
| Setup gain plus the preceding rest adjustment | 0.929 / 0.932 | 0.358 / 0.332 | 0.398 |

All four rows had **r = 0.757 and phase locking = 0.925** against Vernier. A constant shift and positive gain preserve within-trial correlation. With both adjustments, paced height error improved in 12 of 12 trials for Pilot 1 and two of 12 for Pilot 2. During the eight uncued rests, mean height error **rose** from 1.159 to 1.264 spans with both adjustments. Recentering alone lowered it to 1.093 and helped in four rests. A scheduled rest gives no assurance that the wearer returned to the same lung level. The archive contains no user-requested reset or wearer viewing this feedback.

**Technical calculation.** Start with the normal-midpoint Polar readout. During the first two complete breaths of the second normal/color trial, measure the middle 80% of the Polar heights and of the normal setup cue, separately by breath, then average the endpoints. Their span ratio gives a fixed positive gain of 1.009 for Pilot 1 and 1.368 for Pilot 2. The gain-only setup row also matches the setup medians. Applying the same gain around the original Polar midpoint gave the same excursions and correlation, with overall height error 0.670. The cue serves only during setup. Every later change comes from the strap.

For recentering, save the median Polar height in the first marked ten-second pretrial rest after the original setup. Treat the ten-second rest before each later trial as an opportunity to return to that height. Shift the subsequent readout once and hold the shift fixed. The combined version multiplies movement from the recent rest by the frozen setup gain, then adds the original rest height. For uncued testing, mark the first ten seconds of each break or final rest and score only the remaining 80 or 170 seconds. Vernier supplies the scores alone.

We also tested a fixed curve with five height anchors from the same setup pair, positive slopes and uncapped straight extensions. It reproduced 0.811/0.815 of the rises and falls, with r = 0.757. Repeating the setup with the next pair gave 0.840/0.838, with r = 0.755. Even allowing a separate increasing height curve to use each trial’s entire Vernier recording, the best possible mean r on the original normal-midpoint trace was **0.820** (five of 24 trials reached 0.90). The corresponding limits were 0.751 for limited timing and 0.667 for the latest packet’s settled height. A height adjustment can correct how far the display moves. Recovering a missed reversal requires additional information about the movement.

**Sources.** [Polar-only gain fits and best possible order-preserving calibration](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_feedback_gain_curve.py) · [Rest anchors, peak and trough errors, and uncued scores](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_marked_rest_offset.py)

### Does setting the Polar height once improve the feedback?

**Plain language.** We tried setting the display height once from either
the first marked rest or the middle of two normal setup breaths. A fixed
height adjustment moves the entire trace up or down. In simulation, deep
and shallow movements retained their size, and four-second high, low and
intermediate plateaus stayed flat. In the two pilot recordings, both fixed
settings made the peaks and troughs farther from Vernier than the current
marked-rest adjustment.

| Height anchor | Peak / trough error | Quiet error |
|---|---:|---:|
| Median at each rest | 0.367 / 0.323 | 0.470 |
| First rest only | 0.626 / 0.621 | 0.353 |
| Two setup breaths | 0.609 / 0.646 | 0.426 |
| 20th percentile at each rest | 0.461 / 0.407 | 0.498 |

**Technical calculation.** Errors are in setup spans. The comparison uses
the same vibration-corrected Polar trace, gain and 24 reserved paced trials
for all four settings. Each setting adds a constant within each scored block,
so all four have the same r of **0.778** and phase locking of **0.933**.
The quiet column is the median absolute error across 12 naturally quiet low
intervals. Zero intervals passed both height and steadiness under any setting.
Even with Vernier available afterward to choose the best fixed offset for
each wearer, the pooled paced error was **0.381 setup spans RMS**, compared
with **0.445** for the current method. Allowing a different hindsight offset
for every trial lowered that to **0.255**. Together, these show the size of
the trial-to-trial height changes and the error that remains within each trial.

**Sources.** [Replay the current Polar trace against Vernier](../../?plot=control&readout=control_packet_coupling#waveform-comparison) · [Benchmark and simulation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_level_anchor.py) · [Calculation details](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-fixed-and-marked-polar-height-anchors)

### Can I try the rest adjustment as live Polar feedback?

Yes. The research tracker can send the adjusted height directly to the participant display. After the usual Polar setup, it measures the strap during ten seconds of comfortable rest and two further normal setup breaths. It uses those measurements to set the resting height and how far the feedback moves. Holding the same tilt holds the same settled height. The wearer can move beyond both setup guides. The screen has a linear central range and compresses larger excursions into its outer margins.

**What “bio-responsive” means here.** Between rest marks, if the original Polar estimate moves by one unit, the adjusted estimate moves by exactly the frozen positive gain times that unit. An upward change stays upward, a downward change stays downward, and a steady input retains its settled height. A breathing clock never advances the feedback on its own. These are properties of the calculation. The separate wearer test is whether a person can reliably make the sensor register a chosen depth, hold or change of pace while watching it.

The original and adjusted signals are recorded together. An operator can explicitly mark another ten-second rest between scored blocks. While the new reference is being measured, the adjusted display goes blank. If a required reading is missing, a new mark is needed. The scorer excludes any block spanning a change of reference so the operator’s action cannot earn credit as a voluntary breath. [Run the tracker and display](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#try-the-live-gain-and-marked-rest-adjustment) · [Tracker CLI](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_voluntary_tracker.py)

Replaying the original Polar packets one update at a time reproduced the retrospective calculation to within 0.000000000001 setup spans on all **9,579 paced samples** and **8,203 uncued samples**. The measured paced result is **r = 0.757** with rise/fall gains of **0.929/0.932**. Data Replay draws the adjusted trace after the second normal setup, starting at recorded trial 9 for Pilot 1 and trial 3 for Pilot 2. Select either wearer or their paired average in Display settings. The score for the individual trial appears when you select one wearer and one Polar readout. [Play the combined adjustment against Vernier](../../?plot=control&readout=polar_rest_gain&pilot=1&condition=normal&repeat=5#waveform-comparison) · [Reproduce the sample check](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/verify_rest_gain_live.py)

In the recorded rest periods, Vernier showed **18 four-second intervals** of low, steady chest expansion. The adjusted Polar trace stayed within the quiet-window criterion in **0 of 18**, and the median window's absolute height error was **0.477 setup spans**. Each window had complete paired data. The criterion requires the middle 90% of Polar heights to span at most 0.10 of the setup range. Both wearers saw Vernier feedback during paced trials. These naturally quiet intervals are the closest recorded comparison we have to a hold. [Recorded scores and setup anchors](../../replay/pilot-rest-gain.json) · [Quiet-window methods](#why-does-polar-move-while-vernier-is-steady)

**What happens in a four-second box breath?** We simulated a strap rising for four seconds, holding high for four, falling for four and holding low for four. Each simulation used the direction and range measured in that wearer’s normal setup breaths (2.21° for Pilot 1 and 0.54° for Pilot 2), their recorded packet timing and their frozen calibration. During the high and low holds, the feedback moved at most **0.127 and 0.113 setup spans** from its entry height for Pilot 1, and **0.044 and 0.034** for Pilot 2. In the last second of each hold the total change from minimum to maximum was under 0.00001 span. The wearer’s setup matters even with identical breathing instructions. [See the simulated box breath in Data Replay](../../?plot=control#rest-gain-box)

An end-to-end software test sent deliberately larger tilt changes through the tracker and participant display. After the simulated strap stopped, the readout moved a further 0.78 spans at the high hold and 0.79 at the low hold. It took about 2.2 seconds to stay within 0.10 spans of the final height. A steady strap can hold a level indefinitely in the algorithm, but how soon the display reaches that level depends on the preceding movement. Both simulations assume perfectly steady strap orientation during a hold.

### Can speed-adaptive smoothing preserve breath depth and holds?

**Plain language.** We tested whether Polar could smooth more when the signal moved slowly and respond faster during a breath. The earlier-trial selection kept **Live rest + gain** as it was. The best real-time result for steadiness passed **5 of 12** later quiet-window checks but reproduced only about half of Vernier’s rises and falls. It also recovered **1 of 48** uncued pace changes, compared with **4 of 48** for Live rest + gain. The 12 checks came from the two later breaks and final rest of each wearer. The full leaderboard also includes the six quiet windows from the first breaks.

| Polar calculation | Vernier r | Phase locking | Rise / fall gain | Quiet windows | Quiet height error |
|---|---:|---:|---:|---:|---:|
| Live rest + gain | 0.757 | 0.925 | 0.929 / 0.932 | 0 / 12 | 0.460 |
| Quietest causal setting | 0.505 | 0.928 | 0.522 / 0.506 | 5 / 12 | 0.461 |
| Forward-and-backward smoothing, 0.25 Hz | 0.788 | 0.950 | 0.859 / 0.844 | 1 / 12 | 0.464 |
| Forward-and-backward smoothing, 0.12 Hz | 0.759 | 0.960 | 0.562 / 0.554 | 6 / 12 | 0.482 |

**Technical calculation.** At 10 Hz we tested 44 one-pole filters on the Polar feedback or the latest packet’s settled tilt. The minimum cutoffs were 0.12, 0.25, 0.5 and 1 Hz. The filter estimates speed with a 1 Hz smoother, then multiplies the absolute speed in setup spans per second by 0, 0.5, 2 or 8 and adds that term to the cutoff. One variant also multiplies that term by the ratio of the absolute signed speed to the smoothed absolute speed. Repeated direction changes reduce the ratio. This variant omits the zero-gain settings, which duplicate fixed smoothing. The quietest live-capable result on later data used the latest packet’s tilt, this direction check, a 0.25 Hz minimum and a speed coefficient of 0.5. After a constant input settles, each filter retains that height. All filters use the same frozen Polar gain and resting-height adjustment. Vernier enters the development selection and scoring. It supplies no calibration data to the wearer’s tracker.

The selection used 30 post-setup trials from repetitions 2–4 and each wearer’s first uncued break. Some fourth repetitions occurred after the first reserved trial of another condition. Restricting the selection to the **20** development trials before any reserved trial also selected Live rest + gain. The rule allowed losses of up to 0.025 in paced correlation and 0.02 in phase locking, increases of up to 0.03 spans in overall height RMSE and 0.10 in rise or fall gain error, and at most one fewer correctly directed uncued movement in each size band. Among qualifying settings, we preferred more quiet windows, then smaller quiet-window excursions. Held-out scoring used 24 paced trials from repeats 5–6 and six rest periods. A quiet window had low, steady Vernier readings and a pass required the middle 90% of Polar heights to span at most 0.10 setup spans. Quiet height error is the median across windows of the mean absolute deviation from Vernier, in setup spans. Pace changes were successive breathing cycles that differed by at least one second. A recovery required Polar to match both complete cycles and change their duration in the same direction by at least one second.

The bottom two rows soften the existing feedback with a second-order Butterworth filter passed forward and backward to avoid filter lag. They use future Polar samples and cannot drive real-time feedback. The 0.25 Hz setting had the highest correlation of the four cutoffs tested this way. Using future data still left a trade-off between quietness and breath depth in these recordings.

**Sources.** [Reproduce the adaptive and forward-and-backward comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_adaptive_feedback.py) · [Speed-based smoothing by Casiez, Roussel and Vogel](https://gery.casiez.net/1euro/) · [Plot the current live readout against Vernier](../../?plot=control&readout=polar_rest_gain&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Does motion within a Polar packet improve feedback?

**Plain language.** A Polar packet contains 36 three-axis readings. The live tracker uses the average of the last 12. We tested whether the path within a packet could tell us that a small breath was starting or ending. The setting chosen before the reserved trials followed **24 of 51** small uncued changes in the right direction, up from **21 of 51**, and recovered **5 of 48** pace changes, up from four. At the same time, agreement across whole breaths fell and the quiet intervals showed more movement.

| Polar calculation | Vernier r | Phase locking | Rise / fall gain | Quiet windows | Typical quiet movement |
|---|---:|---:|---:|---:|---:|
| Live rest + gain | 0.757 | 0.925 | 0.929 / 0.932 | 0 / 12 | 0.378 |
| Packet averages plus motion within all 36 samples | 0.745 | 0.930 | 0.914 / 0.917 | 0 / 12 | 0.429 |

**Technical calculation.** At each packet end, fit a quadratic to each axis over the last 12 or all 36 samples at 100 Hz. Keep its slope and curvature. Separately compute the first and second time differences of consecutive packet averages. The four input sets were those differences alone, the 12-sample fit, the 36-sample fit, and the 36-sample fit combined with the differences. No feature uses a packet before its estimated arrival. For each of three ridge penalties (0.1, 1, 10), fit the difference between the normal setup cue and the original Polar estimate during two ten-second breaths. The fit has no applied intercept. The derived correction adds exactly zero once repeated input packets are constant. The original tracker’s settling time still applies.

The selection used the first uncued break and **20** post-setup trials completed before the first reserved trial in each pilot, using the same acceptance rule as the [adaptive smoothing comparison](#can-speed-adaptive-smoothing-preserve-breath-depth-and-holds). It selected the combined input set with ridge penalty 1. The table uses 24 reserved trials and 12 naturally quiet windows in the two later breaks and final rest of each wearer. Typical quiet movement is the median spread of the middle 90% of Polar heights in those windows, in setup spans. The two retained excursion gains were close to the original, but neither approach met the 0.10-span quiet criterion. A heavier penalty on the 36-sample fit alone gave the highest reserved correlation, an increase of just **0.00011** over the current readout.

As a diagnostic, we also fitted all 108 within-packet deviations from their axis means and six between-packet features to earlier Vernier recordings. The coefficients were frozen before the first reserved trial. This fit used eight earlier trials from Pilot 1 and twelve from Pilot 2. On the 24 reserved paced trials it reached **r = 0.723**. These comparisons support keeping Live rest + gain as the current readout. The pilots give no direct test of the wearer controlling this feedback during a hold.

**Sources.** [Reproduce the native packet comparison and paired diagnostic](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_native_correction.py) · [Least-squares slope and curvature estimation](https://pubs.acs.org/doi/10.1021/ac60214a047) · [Play Live rest + gain against Vernier](../../?plot=control&readout=polar_rest_gain&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Can a still strap keep the feedback at the same height?

**Plain language.** We tried keeping the last timing correction until the strap moved again. With identical incoming readings, the display held its entry height in **all 142 simulated stops**, compared with **60 of 142** within 0.10 setup spans for Live rest + gain. The price was a less repeatable height. In simulation the same middle strap angle gave different levels depending on the direction of approach. The difference was **0.125 setup spans** using Pilot 1’s calibration and **0.291** using Pilot 2’s. On the recorded quiet windows, the strap continued to move and the new readout passed **0 of 12**. The pilots give no direct test of the wearer controlling this signal during a hold.

| Polar calculation | Vernier r | Phase locking | Rise / fall gain | Recorded quiet windows | Simulated stops within 0.10 spans of entry |
|---|---:|---:|---:|---:|---:|
| Live rest + gain | 0.757 | 0.925 | 0.929 / 0.932 | 0 / 12 | 60 / 142 |
| Direction-dependent timing weights, equal cue and stop loss | 0.684 | 0.903 | 0.736 / 0.716 | 1 / 12 | 96 / 142 |
| Update timing only when strap height changes | 0.752 | 0.928 | 0.920 / 0.922 | 0 / 12 | 142 / 142 |
| Update only on movement, limit the correction to ±0.05 spans | 0.661 | 0.928 | 0.658 / 0.641 | 1 / 12 | 142 / 142 |

**Technical calculation.** The third row starts from the latest packet’s settled height and adds a stored timing correction. When that settled height changes, replace the correction with the difference between the current live estimate and the latest packet’s settled height. When it stays the same, retain the previous correction. The process uses only the latest packet and history of the Polar estimate. A missing input resets it. We also tested partial updates with weights equal to the absolute height change divided by that change plus 0.02 or 0.08 setup spans. Limiting only the correction to ±0.05, ±0.10 or ±0.20 spans reduces the difference between two approaches to the same angle. The underlying height can still pass both setup guide lines.

The second row is one of ten fits that change the timing weights continuously. Split the original correction parallel and perpendicular to the fitted breathing direction. Fit either two fixed weights or six weights covering those two axes for rising, falling and near-still or sideways motion. The relative amounts of rising and falling motion come from the corresponding signed 0.4-second tilt displacement, divided by the sum of absolute parallel and perpendicular travel and the wearer’s median absolute parallel travel during setup. Fit the weights from the two normal setup breaths and 180 possible four-second stops per wearer. Compare stop-loss weights of 0, 0.3, 1, 3 and 10, with all weights bounded between 0 and 1.5. The tilt gain and resting height remain fixed. The fit uses Polar and the setup cue.

The [development selection](#can-speed-adaptive-smoothing-preserve-breath-depth-and-holds) used the first uncued break and 20 post-setup trials recorded before any reserved trial. It kept Live rest + gain. The replay scores use 24 reserved trials, 12 later low, steady Vernier intervals, and 142 simulated stops at measured turns. Polar passes a quiet interval if the middle 90% of its heights spans at most 0.10 setup spans. Simulated stops repeat the same Polar packet for four seconds. The approach test used four-second ramps to the same angle from above and below, fresh packets every 0.36 seconds, and identical input through each hold. The movement-only version stayed flat, but just **24 of its 142** simulated stops were within 0.05 spans of the angle’s usual settled height. Stability and arriving at a repeatable level are separate requirements for biofeedback.

**Sources.** [Reproduce the timing and same-angle comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_contextual_timing.py) · [Measured turns and simulated stop scoring](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_turn_stops.py) · [Play the current live estimation method against Vernier](../../?plot=control&readout=polar_rest_gain&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Would faster delivery from the Polar strap improve feedback?

**Plain language.** We replayed the same recorded 100 Hz H10 samples as if they arrived in smaller bundles. With the existing setup and tracker, the fastest modeled delivery increased Vernier correlation from **0.757 to 0.770** and brought the rise and fall gains from about 93% to 97% of the belt’s excursion. It still passed **0 of 12** recorded quiet-window checks and followed **1 of 48** uncued pace changes, compared with four at recorded delivery. Faster delivery helped alignment on these pilot trials. It did little for steady holds or changes in pace.

| Polar calculation | Vernier r | Phase locking | Rise / fall gain | Recorded quiet windows | Recovered pace changes |
|---|---:|---:|---:|---:|---:|
| Live rest + gain with recorded bundles | 0.757 | 0.925 | 0.929 / 0.932 | 0 / 12 | 4 / 48 |
| Reduce timing when recent packet steps disagree | 0.724 | 0.919 | 0.831 / 0.816 | 0 / 12 | 2 / 48 |
| Modeled 120 ms delivery | 0.766 | 0.929 | 0.967 / 0.963 | 0 / 12 | 1 / 48 |
| Modeled 10 ms delivery | 0.770 | 0.929 | 0.968 / 0.967 | 0 / 12 | 1 / 48 |

**Technical calculation.** The delivery comparison divides each recorded 36-sample packet into groups of 18, 12, 6 or one. A group becomes available at its final sample time, with timestamps reconstructed from the archive. At a packet overlap, a release waits until the previous packet end. If several groups become available at the same instant, use the most recent in recorded sample order. Average the last available 12 readings at each release, restarting after recording gaps. Drive the same frozen Polar geometry, reference gain, rest adjustment and 10 Hz inference clock. Shorter bundles reduced the median time since the most recent modeled release from about 175 ms to 5 ms in both pilots. These are replay ages computed from sample timestamps. Actual device-to-screen latency also depends on transport and rendering.

As a sensitivity check, we spread overlapping native samples evenly between successive original packet ends. The 10 ms result was again **r = 0.770**, with **0 of 12** quiet intervals. We also refitted the timing coefficients for each modeled delivery using the same two earlier Polar setup breaths. The fit minimizes squared error to the setup cue after mean removal, with shrinkage toward the original timing weights. The penalty is 3% of the total variation of the setup timing features in the fit. The refits scored **r = 0.584–0.670** under the primary timing reconstruction. They retained the original angle, gain and height calibration. None reached the original tracker’s correlation.

At recorded packet delivery, the second row multiplies the usual timing correction by the ratio of net motion to total travel across the prior two packet-to-packet changes. A fresh packet at the same height zeroes the correction. The alternatives used one, two or three packet-to-packet changes and reduced the correction further when the latest step was small relative to the typical setup step. The setting was selected using the first uncued break and 20 post-setup trials recorded before any reserved trial. On 142 simulated stops it settled within 0.05 spans of the final height after a median **0.1 seconds**, compared with **0.8 seconds** for Live rest + gain. It stayed within 0.10 spans of entry at **76 of 142** stops, compared with 60. The reduced depth gains and lack of improvement during recorded quiet intervals favor keeping the existing live readout. The held-out scores use 24 paced trials and the later uncued rests. None of the paced trials tested someone holding a chosen level while watching Polar feedback.

**Sources.** [Reproduce the packet and motion comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_packet_latency.py) · [Polar SDK sample timestamps](https://github.com/polarofficial/polar-ble-sdk/blob/master/documentation/TimeSystemExplained.md) · [Play the current Polar readout and Vernier](../../?plot=control&readout=polar_rest_gain&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Can a shorter packet average help below the xiphoid?

We modeled 200 Hz Polar delivery on the same recorded chest motion from
about 4 cm below the xiphoid. Averaging the last **120 ms** of each
packet with a short, bounded timing prediction reached median belt
**r = 0.931** and phase locking of **0.996**. Three of five reserved
wearers reached 0.90. Breath-to-breath depth agreement was **0.701**
for rises and **0.664** for falls.

The **60 ms** average with the same prediction reduced the largest error
in the first second of the simulated holds from **0.153 to 0.126** of the
setup range. Its correlation on the recorded breathing was **0.897**.
Both versions retained at least 95% of the two simulated small depth
adjustments after settling. The original sensor array measured quiet
breathing while people lay on their backs. A synchronized H10 and
Vernier recording at the lower site would test whether these results
carry over to wearer-directed feedback.

[Reproduce the four averages](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-packet-averages-below-the-xiphoid) · [Original sensor array](https://doi.org/10.17632/scn464x7xd.2)

### Does checking the newest part of a packet help at breath holds?

**Plain language.** We tested whether the tracker should advance the
display only if the newest part of the packet still shows movement in
the same direction. On five reserved lower-chest recordings, depth
agreement improved for changes from breath to breath, while median
waveform correlation fell from **0.931 to 0.920**. In the simulated
four-second holds, both methods had the same late error and retained
**96%** of small changes beyond the setup range. Keep the existing
120 ms readout for the first synchronized lower-chest H10 test.

**Technical calculation.** Keep the same Polar-only 30-second range,
120 ms packet average and 0.12 s smoother. Compare the projected
levels of the last two 60 ms halves of each completed packet. Allow
the existing three-packet prediction only when that local change has
the same sign. A second variant also limits the size of the prediction
to what that local rate would imply. The limit applies to the timing
correction. The held height can extend beyond the setup range. The
lower-chest array used modeled 200 Hz delivery and its own abdominal
belt. On the original 100 Hz H10 pilots, both variants reduced
correlation with measured Vernier and passed **0 of 12** low quiet
windows for both height and steadiness.

**Sources.** [Reproduce the packet and hold comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#confirm-the-lower-site-timing-advance-with-the-newest-packet-motion) · [Chest array recordings](https://doi.org/10.17632/scn464x7xd.2)

### Can I try the lower-site readout live?

The tracker now records the **60 ms and 120 ms** averages together,
each with and without the short timing prediction. The wearer marks
high and low levels to set direction, then breathes at a comfortable
pace to set the scale. The **120 ms version with prediction** is the
default display. All four estimates come from the same Polar packets.

In the software rehearsal, the tracker preserved held values near
**1.93 and −0.67**, went blank during packet loss and returned when
delivery recovered. Replaying all four estimates across **183 ticks**
reproduced the emitted values exactly. The live comparison is ready
for simultaneous H10, Vernier and airflow recording on a wearer.

[Setup commands and recording procedure](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#run-the-lower-site-packet-comparison-live)

### Does the lower-site calculation transfer to the original pilots?

On the original Polar placement and 100 Hz packets, the 120 ms
calculation reached **r = 0.474** against Vernier. Learning the tilt
direction from the first two setup breaths raised it to **0.485**
across 24 reserved trials. The vibration-corrected comparator reached
**0.778** on those same trials.

With the learned direction and an opening quiet-breath setup, direct
120 ms feedback reproduced **98% of the belt's rises and 100% of its
falls**. The typical absolute height error increased. For the best
waveform setting, giving each trial the best constant height shift in
hindsight still left **0.350 setup spans** of error. It matched both
height and steadiness in **0 of 12** low quiet intervals.

Keep the vibration-corrected comparator for the original placement.
Testing the lower placement at 200 Hz with a wearer watching Polar
feedback will answer whether the higher correlation seen in the chest
array carries over to the H10 and Vernier.

[Reproduce the original-pilot comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#replay-the-live-calculation-on-the-original-h10-pilots)

### How much tilt can the lower-site readout tolerate?

I added slow modeled torso tilts to the recorded lower-chest signal
while keeping the belt reference fixed. Just **0.25° in the direction
the sensor moves with breathing** lowered median waveform correlation
from **0.931 to 0.852**. At **0.50°** it fell to **0.700**. The same
0.50° perpendicular to breathing had little effect.

At 0.50° in the breathing direction, the tracker reproduced the
small deliberate adjustment in **16 of 20** generated tests. It passed
the absolute height and steadiness check in **0 of 20**. The modeled
tilt shifted both held levels even when the change between them was
visible on the feedback trace.

The five reserved setups had a median ideal tolerance of **0.211°**
for a height error of one tenth of the setup range. The tolerable
angle varied with the measured setup range. In the wearer test, compare
the H10 trace with Vernier during the lean and after returning, and use
the independent motion reference to measure shifts at that scale.

[Reproduce the rotation and hold tests](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#measure-the-lower-site-tolerance-to-posture-motion)

### Does moving the sensor sideways help during a lean?

I compared all 16 recorded chest locations under the same modeled
**0.25° rotations**. The location about **4 cm below the xiphoid on
the midline** remained the first choice on the development recordings.
On the five reserved wearers, it reached median **r = 0.852** under
the more disruptive rotation. Its two neighboring locations reached
**0.750** and **0.799**.

A Polar-only setup rule chose a neighbor for one of the five wearers.
The median correlation stayed at **0.852**, and both approaches passed
**8 of 20** generated tests that required an accurate held height and a
visible small depth adjustment. The original measurements came from
people lying down. The next H10–Vernier test can start at the lower
midline and check the same outcomes while the wearer controls the
display.

[Reproduce the placement comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-nearby-placements-under-the-same-modeled-lean)

### Can setup pick a better strap position?

**Plain language.** Choosing the nearby position with the widest
tilt range during setup improved later belt correlation from
**0.617 to 0.885** for one of five reserved wearers. The other four
kept the lower-midline position. Picking the position with the clearest
rhythm lowered the group's median correlation from **0.931 to 0.917**
and made it harder to follow changes in depth. Even choosing from up to
**16 positions** after looking at the later belt signal left two of the
five below 0.90.

**Technical calculation.** Compare the 5th–95th percentile angle
range with a signal-to-noise measure that requires movement in the
breathing direction within **0.10–0.65 Hz** in both 15-second setup
halves. Freeze the selected location and score later quiet supine
breathing from the chest array against its abdominal belt. In a separate
simulation with **0.25°** leans, the fixed lower-midline setup preserved
held height, steadiness and a small deliberate adjustment in **27 of 40**
cases. Selecting by widest range passed **25 of 40**. Start the
synchronized H10 and Vernier comparison at the lower midline.

**Sources.** [Reproduce the placement and hold comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#choose-a-strap-placement-from-setup-motion-alone) · [Chest array recordings](https://doi.org/10.17632/scn464x7xd.2)

### Does repeating the breathing range improve calibration?

**Plain language.** For the first lower-chest H10 test, keep the setup
in the posture the wearer will use for feedback. Mark the low and high
positions so that inhaling moves the display up, then collect 30 seconds
of comfortable breathing. Those samples give the trace a center and
determine how far it moves for a given tilt. After setup, the scale stays
fixed. The trace can go higher or lower than the practice breaths and
can stay there while the sensor stays still.

On five reserved lower-chest recordings, all three setups gave a median
**r = 0.931** against the study's abdominal belt. The current setup gave
the smallest errors at the belt's highs and lows, **0.261 and 0.295
setup spans**. Splitting setup into three ranges increased those errors
to **0.354 and 0.568**. On the two original H10 pilots, the repeated
setup followed **6 of 48** later pace changes, up from **2 of 48**.
It also amplified small movements and increased both height errors.

**Technical calculation.** Using the same Polar setup samples and
direction, we compared the time median with the midpoint of the
5th–95th percentile range, then tested the median midpoint and width
of three ten-second intervals. The repeated fit recovered four
simulated holds when one interval had unusually deep breaths.
It missed all four when two intervals shared a temporary posture
shift. The lower-chest archive uses a different accelerometer and
belt. The original H10 pilots used Vernier at the original placement.

**Sources.** [Methods and paired results](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-how-the-30-second-range-sets-height-and-gain) · [Chest array recordings](https://doi.org/10.17632/scn464x7xd.2)

### Can calibration learn which strap motion to discount?

**Plain language.** We tested a calibration that pays less attention to
the directions the strap wobbles during the high and low setup marks.
For simulated four-second holds, it cut the largest average height error
from **0.113 to 0.053** of the setup range when the later drift followed
the same direction. When that direction changed, error rose to **0.171**.
Both small deliberate changes beyond the setup range stayed visible.
On the original Polar pilots, correlation with Vernier rose from
**0.485 to 0.505** for the lower-site calculation replayed at the
original placement. On the separate lower-chest archive, all three
calibration directions reached about **0.93** against its abdominal belt.

**Technical calculation.** Learn an angular axis from the two Polar
marks and estimate how each gravity direction varies within them.
Use a regularization term of **0.25** times total within-mark variance
to favor a stable axis. Freeze it with the original 30-second range
fit and **120 ms** packet average. At the original H10 placement,
the cue supplies the high and low setup windows and Vernier scores
later trials. All variants passed **0 of 12** low quiet windows for
both height and steadiness. Keep the fixed axis for the first
synchronized lower-chest comparison.

**Sources.** [Reproduce the setup-axis comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-breathing-axes-from-stable-setup-marks) · [Chest array recordings](https://doi.org/10.17632/scn464x7xd.2)

### Where does the lower-chest height error come from?

**Plain language.** The lower-chest trace can rise and fall with the
belt while sitting too high or too low. Across five reserved chest
recordings, the difference in average height accounted for **74%**
of squared error. Fitting a height offset and gain afterward
reduced typical error from **0.346 to 0.118 setup spans**. Finding
the best fixed timing shift afterward left the typical error at
**0.118**. Those retrospective fits used the belt throughout each
recording.

A center and gain borrowed from four other wearers made the
reserved breathing swings about **two-thirds** as tall as the
belt's. Keeping each wearer's Polar center and applying a smaller
gain correction brought the swing closer to the belt. The
correction increased peak-height error and passed **7 of 10**
simulated high and low hold checks with small adjustments, compared
with **10 of 10** for the current setup.

**Technical calculation.** We froze the transferred coefficients on
the development wearers. A variant that also used sideways tilt
reduced reserved **r from 0.931 to 0.891**. The hindsight analysis
searched within **±0.6 seconds** on identical reference ticks.
The lower-chest archive used a separate accelerometer and belt.
In the original H10 trials, even fitting gain, offset and timing
afterward brought the vibration-corrected signal to median
**Vernier r = 0.841**.

**Sources.** [Paired calibration and timing methods](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#separate-lower-chest-height-error-from-timing) · [Chest array recordings](https://doi.org/10.17632/scn464x7xd.2)

### Can a low breathing point recover the trace's height?

**Plain language.** Before a new block, compare a low point in the
wearer's breathing with a low point recorded during Polar setup.
Apply the difference once and keep it fixed through the block.
In five reserved lower-chest recordings, a single low brought
peak and trough errors from **0.263 and 0.306** to **0.201 and 0.225
setup spans**. It improved overall height for **3 of 5** wearers.
In the two original H10 pilots, using the median of the whole
rest gave the smallest height error. Only one of 12 later quiet
windows was both accurate and steady with that method.

**Technical calculation.** The replay compared the rest median,
one Polar trough, and two troughs agreeing within **0.10 setup
spans**. All three are constant offsets. They preserve the size
and timing of each change within a scored block. In simulation,
the repeat check caught one misplaced low. It accepted two lows
that were both **0.18 spans** higher than intended and carried
that error into the next hold. The archives supply troughs as
proxies. The wearer test can record deliberate low marks with
independent airflow and posture to see how repeatable they are.

**Sources.** [Zero-check methods and comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-a-low-breathing-height-before-the-next-block) · [Chest array recordings](https://doi.org/10.17632/scn464x7xd.2)

### Does a full breath give a better height check?

**Plain language.** Using a low, a high and a second low before a
block gives the trace another way to recover its starting height.
In the five reserved lower-chest recordings, the midpoint of a
complete breath reduced typical height error from **0.356 to
0.271 setup spans** and helped **4 of 5** wearers. The one-low
check reached **0.277**. The stricter version waited for all three
points to move by about the same amount. It shifted only **2 of
19** lower-chest blocks and **0 of 24** original H10 trials.

**Technical calculation.** Compare a complete Polar cycle with an
earlier setup cycle. Match the midpoint using the high and the
average of the two lows. For the stricter variant, require all
three offsets to agree within **0.10 setup spans**. Freeze the
offset throughout the next block. In a generated deeper breath
with a fixed low point, the midpoint introduced **0.225 spans**
of height error and the agreement check held the original height.
When the three points all shifted together, the check could also
accept a change in the wearer's breathing level. Record explicit
low and high marks with independent airflow and posture before
using this check during live feedback.

**Sources.** [Whole-breath methods and results](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-a-whole-breath-before-resetting-height) · [Chest array recordings](https://doi.org/10.17632/scn464x7xd.2)

### Would a second breath improve the height check?

**Plain language.** We tested whether requiring two complete breaths
in both setup and the later check makes it easier to tell if the
sensor shifted. Only **8 of 19** lower-chest blocks and **0 of 24**
original H10 trials provided both pairs of breaths. Averaging the two
suggested shifts reduced median lower-chest height error from
**0.356 to 0.347 setup spans**. The stricter two-breath rule never
applied a shift on these recordings. The single-breath midpoint
replay gave the lowest error at **0.271 spans**.

**Technical calculation.** Match two consecutive low–high–low cycles
from each completed capture. Average the two midpoint shifts or
require all six corresponding landmark changes to agree within
**0.10 setup spans** before applying that same mean. Each shift stays
fixed for the block. The strict check rejected a simulated
0.18-span breathing change confined to the final check breath.
When both simulated check breaths shifted together without a sensor
shift, both repeated methods left **0.18 spans** of error on the
later holds. Use the existing single-breath comparison for the
wearer recording, with Vernier and airflow to verify the levels.

**Sources.** [Second-breath methods and results](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-a-second-complete-breath-before-resetting-height) · [Chest array recordings](https://doi.org/10.17632/scn464x7xd.2)

### How will the marked height check be tested?

**Plain language.** Record the wearer's low, high and second low
after setup and again before two four-second test holds. The
operator marks tell Polar when to measure. Vernier, airflow
and posture independently check whether the wearer repeated
the same levels. In a generated recording, replaying the
height correction removed a **0.23-span** error. The recorded
display clipped at the high test hold.

**Technical calculation.** Use the last second of Polar data
before each original calibration end mark and freeze the
proposed offset before the later holds. Validate the mark times
against the original XDF. Score the emitted and displayed
levels separately from the replay. In a separate generated
case, asking for a higher peak during the check produced
**0.09 spans** of height error with the whole-breath method.
The agreement rule declined the correction. A physical wearer
take is needed to test control while seeing the corrected feedback.

**Sources.** [Marker sequence and scoring procedure](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#score-a-marked-height-check-before-later-holds) · [Wearer protocol](https://github.com/GeorgeFejer91/breathing-polar/blob/main/preregistration/respyra-h10-validation.md#marked-height-check)

### Can the wearer see the height correction live?

**Plain language.** The lower-chest tracker has an opt-in mode
for a wearer to see the corrected signal. It waits for the
operator to finish marking the check, then moves the trace up
or down by one fixed amount. In a software rehearsal the trace
reached **1.89 and −0.92**, beyond both setup guides, and went
blank during missing data. The original tracker is available
for the comparison take.

**Technical calculation.** The live outlet records which marks
were available at each emission and which offset was applied.
The XDF audit reconstructs the original Polar waveform and the
correction separately. It verified **369 emissions** in the
software rehearsal, including a fixed **−0.253-span** correction
on the test block. Vernier, airflow and posture enter the
evaluation. The live correction uses Polar and the operator
marks. The next comparison needs synchronized wearer data.

**Sources.** [Live command and capture procedure](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#show-the-marked-height-correction-during-live-feedback)

### How do we check the corrected display before recording?

**Plain language.** A moving display can still be showing the wrong
signal. The preflight checks that the screen is following the Polar
signal with the intended height correction. In a software rehearsal
it verified **56 corrected emissions** and **221 linked display
frames** across nine live outlets.

**Technical calculation.** Match the base waveform, offset trace and
corrected waveform on their shared native clock. Verify the display
frames against the recorded mapping and freshness limit. The
preflight caught an uncorrected screen, missing offset samples, and
an offset that was recorded without being applied. Use the subsequent
XDF audit to verify how the actual session's operator marks produced
the correction.

**Sources.** [Live preflight and example command](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-the-corrected-feedback-path-before-recording-a-wearer) · [Wearer protocol](https://github.com/GeorgeFejer91/breathing-polar/blob/main/preregistration/respyra-h10-validation.md#marked-height-check)

### How will the two live feedback modes be compared?

**Plain language.** Record the same wearer with the original
feedback and with the height correction enabled. Keep the
correction active while the wearer chooses how deeply and how
quickly to breathe. Compare the actual display with Vernier,
including the height of four-second holds and whether the
display followed changes in pace.

**Technical calculation.** The scorer uses the uncued interval
inside the marked height-check block. It reports signed
correlation, coverage, phase locking, peak and trough error,
depth gain, and recovered pace changes. It also retains takes
where an assigned correction produced no offset. In a software
example both displays gave **r = 1.00** while their height errors
were **0.18 and 0.00 setup spans**. A fixed-rhythm trace recovered
**0 of 5** planned pace changes. A trace with missing samples
retained high correlation and failed the coverage criterion.

**Sources.** [Paired recording and scoring procedure](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-the-original-and-corrected-live-feedback-takes) · [Wearer protocol](https://github.com/GeorgeFejer91/breathing-polar/blob/main/preregistration/respyra-h10-validation.md#marked-height-check)

### Can one recording compare both feedback modes?

**Plain language.** The wearer can see the original and corrected Polar
feedback in separate blocks of one recording. The same H10 placement,
Polar calibration and display scale apply to both. Set the block order
before recording. After the two four-second holds in each block, the
wearer chooses their own depth and pace.

**Technical calculation.** The tracker uses the planned block names
to enable or bypass the fixed height offset. The offset clears when
each block ends. The XDF export verifies the applied offset against
received operator marks. The scorer compares actual display frames with
the synchronized Vernier in each block, using the same reference scale
for both assignments. It keeps missing blocks and assigned corrections
that stayed at zero.

The software rehearsal verified **1,214 emissions**. The assigned
correction reduced free-breathing height error from **0.266 to 0.087
setup spans** with both waveform correlations near **0.98**. The generated
high and low holds were steady but both stayed more than 0.10 spans from
their reference heights. A physical wearer comparison is still pending.

**Sources.** [One-recording procedure and scoring command](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-both-height-check-feedback-modes-in-one-recording) · [Wearer protocol](https://github.com/GeorgeFejer91/breathing-polar/blob/main/preregistration/respyra-h10-validation.md#marked-height-check)

### Does the usable range shrink during a hold?

**Plain language.** Two displays can have the same average error over
four seconds. One might take too long to reach the held height. The
other might reach it immediately and then drift. The paired Polar
comparison now separates the first and fourth seconds. In a generated
test the display started with **100%** of Vernier's high-to-low range
and retained **60%** by the fourth second.

**Technical calculation.** Match the recorded display to the
synchronized Vernier on the original clock. For each second report
the median signed error and the 95th-percentile absolute error.
Divide the difference between the two displayed median levels by
the corresponding Vernier difference for the high and low holds.
The signed gain requires both complete output windows and adequate
Vernier separation. A blank frame between reference ticks leaves
the corresponding window unscored. These tests use generated input.

**Sources.** [Paired scope and scoring procedure](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-the-original-and-corrected-live-feedback-takes) · [Wearer hold protocol](https://github.com/GeorgeFejer91/breathing-polar/blob/main/preregistration/respyra-h10-validation.md#wearer-directed-scoring)

### Does chest contact force preserve breath depth better?

**Plain language.** A separate study stacked an accelerometer and two
contact-force sensors at the same spot on the chest. We compared them
against a belt around the abdomen. Across 32 reserved recordings, the
acceleration method reached **r = 0.539**. Adding a vibration correction
changed it to **0.540**. The better contact-force sensor reached
**r = 0.402**. None matched both height and steadiness at the high and
low levels in any of the 17 qualifying plateau pairs.

**Technical calculation.** We fixed all readouts before evaluating the
reserved recordings. The vibration correction raised median rise/fall
gains from 0.662/0.647 to 0.683/0.675, while the rank correlation of
individual breath depths went from 0.440 to 0.431. The PZT force sensor
had phase locking of 0.851 and a median absolute phase offset of 34°.
Even choosing a timing shift afterward only took its median r to 0.554.
The comparison used a one-axis accelerometer and an abdominal resistive
belt. Paired H10 and Vernier recordings are still needed to validate
the intended feedback.

**Sources.** [Reproduce the depth and hold comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-acceleration-and-contact-force-at-the-same-chest-location) · [FOSTER sensor setup and study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12328590/) · [FOSTER recordings](https://osf.io/3u6yb/)

### Can Polar tell a steady hold from a small movement?

**Plain language.** We taught a detector what stillness looked like on one wearer’s first uncued break, then tested it on the other wearer’s later breaks. The best-performing two-second linear detector recognized **6 of 9** steady windows and mistook **10 of 51** small movements for stillness. Using it to soften the timing adjustment preserved paced agreement with Vernier and left **0 of 12** separate low, steady windows within the display’s steadiness threshold.

| Polar calculation | Vernier r | Phase locking | Rise / fall gain | Low, steady windows passed | Small movements with the right direction |
|---|---:|---:|---:|---:|---:|
| Live rest + gain | 0.757 | 0.925 | 0.929 / 0.932 | 0 / 12 | 21 / 51 |
| Reduce timing with the two-second linear detector | 0.753 | 0.925 | 0.923 / 0.926 | 0 / 12 | 21 / 51 |
| Direct Polar tilt | 0.568 | 0.912 | 0.617 / 0.595 | 2 / 12 | 32 / 51 |

**Why better detection would only go so far.** We gave a retrospective calculation the exact low, steady windows and let it choose any value between the direct and timing-adjusted traces at each instant. Even with that freedom, only **2 of 12** windows could pass. They were the same two that passed with direct tilt alone. The best achievable typical excursion was **0.259** setup spans, compared with the limit of **0.10**. When both traces move together, changing how much weight each receives can leave the display moving. These windows came from uncued rests and measure steadiness against Vernier. Four-second breath holds while watching Polar feedback still await a wearer test.

**Technical calculation.** The detector sees the preceding two or four seconds of Polar data. Its inputs describe motion along the Polar-only setup axes and changes in total acceleration. Each fit used belt labels from the other wearer’s first break. Test windows covered disjoint four-second intervals in later breaks. For the classification task, belt steadiness required a 5th-to-95th percentile spread of at most 0.10 setup spans and an absolute net change below 0.05. Small movements had absolute net changes from 0.05 to below 0.20. The two-second linear classifier averaged **0.868 AUC** across wearers, versus **0.763** for the nonlinear two-second classifier that the training-only selection chose in both directions. The table uses the established 24 paced trials and the separate registered set of 12 low, steady windows to score the resulting feedback.

**Sources.** [Reproduce the cross-wearer classification and feedback bounds](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_quiet_discrimination.py) · [See the measured quiet windows in Data Replay](../../?plot=control&quiet=polar_rest_gain&quietZoom=1#quiet-window-replay)

### Does motion inside a Polar packet help identify stillness?

**Plain language.** Two packets can have the same average even when the
strap moves within one of them. We added measurements of that movement and
the faster vibrations inside each packet. The movement detector found two
more quiet intervals, but it also mistook seven more small changes for
stillness. Applying it to the feedback kept the paced correlation near
the current method and passed zero of 12 separate quiet low windows for
both height and steadiness.

| Detector input | Quiet detected | Small moves marked quiet |
|---|---:|---:|
| Packet averages | 6 / 9 | 10 / 51 |
| Averages and native movement | 8 / 9 | 17 / 51 |
| Averages and native vibration | 5 / 9 | 19 / 51 |
| All three | 4 / 9 | 15 / 51 |

With the movement detector, paced correlation and phase locking were
0.773 and 0.931, compared with 0.778 and 0.933 for vibration-corrected tilt.
Rise and fall gains were 0.982 and 0.995. Both versions followed 19 of 51
small uncued changes in the correct direction. Direct tilt followed 32 of
51 but had lower paced correlation (0.568) and passed zero quiet low
windows for both height and steadiness. These are exploratory recordings
of two wearers, with naturally quiet intervals during uncued rest.

**Technical calculation.** At each 10 Hz update, use only completed
36-sample H10 packets at 100 Hz. Split a packet into thirds and measure
consistent motion in the breathing, sideways and gravity directions.
Also measure 5–30 Hz vibration power and cross-axis coupling after
detrending in the packet's gravity frame. Subtract the median of each
native feature from the wearer's own two normal setup breaths. Take the
median of those features across the latest two seconds and compare with
summaries of packet-average motion over the same period. Fit logistic
classifiers with Vernier labels from the other wearer's first uncued break
and freeze the decision threshold at a budget of at most 10% of that
donor's small movements. Later classifications use Polar only. The gate
reduces the adjustment away from direct tilt by up to 80%. It applies no
limiter to the direct level. Score the same 24 reserved paced trials and
12 low quiet windows as the packet-average comparison above.

**Sources.** [Native stillness benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_native_stillness.py) · [Independent study of respiratory volume and chest vibration](https://pubmed.ncbi.nlm.nih.gov/31946963/) · [Plot the vibration-corrected comparison](../../?plot=control&readout=control_packet_coupling#waveform-comparison)

### Does motion agree inside and between Polar packets?

**Plain language.** A series of Polar packet averages can slope upward while
the samples inside each packet stay nearly flat. We tested whether that
difference helps distinguish a small breath from motion during a quiet
interval. Adding this check recognized **8 of 9** quiet windows and mistook
**19 of 51** small movements for quiet. Using packet averages and their
recent movement alone gave **6 of 9** and **10 of 51**. At the same false
quiet allowance, both recognized **4 of 9**.

**Technical calculation.** Project the 100 Hz XYZ samples onto the Polar
setup breathing and sideways axes, with acceleration magnitude as a third
coordinate. Normalize by each coordinate's 5th–95th percentile spread during
the two normal setup breaths. Fit slopes inside and between groups of three
and five completed 36-sample packets. Use the disagreement in slopes,
movement not explained by the within-packet trend, and residual variation.
Train the classifiers on one wearer's first uncued break using Vernier
labels. Test them on the other wearer's later breaks. For feedback, use
quiet evidence to reduce the timing correction. Bound each step by both
input traces' observed changes. On **24** reserved paced trials the added
check gave Vernier **r = 0.778** and **PLV = 0.930**. The fixed-midpoint
baseline gave **0.785** and **0.932**. Both passed **0 of 12** separate
four-second low quiet windows.

With the same generated packet means, the within-packet rate was
**0.060** setup spans per second for a smooth change and nearly zero
when the levels jumped only between packets. A smooth lean matched
to the breathing motion produced the same signal as the simulated breath.
In the recorded uncued data, static tilt followed **33 of 51** small
changes in the right direction, versus **19 of 51** for the baseline.
Static tilt scored **r = 0.576** on the paced waveform. Reproduce with
`uv run analysis/benchmark_polar_packet_continuity.py`.

**Sources.** [Packet-continuity benchmark and generated comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_polar_packet_continuity.py) · [Held-window and movement labels](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_quiet_discrimination.py)

### Why does Polar move while Vernier is steady?

**Plain language.** In Pilot 1, the direct tilt estimate moved during all eight low, steady Vernier intervals. In Pilot 2, the tilt alone would have stayed within the steadiness threshold in six of ten intervals. The timing correction carried some earlier movement into those intervals. At 108–112 seconds of Pilot 2’s final rest, movement fell from 0.302 setup spans to 0.047 when we removed that correction. Open the comparison to see the measured belt, the usual Polar feedback, and a dotted green line showing what Polar would have displayed using tilt alone. The linked examples zoom the vertical axis to the displayed traces. Clear “Zoom to interval” to restore the scale shared by all windows. These were naturally quiet intervals during rest. [Plot Pilot 1](../../?plot=control&quiet=control_stage_normal_center&direct=1&quietZoom=1&quietWindow=1-18-60#quiet-window-replay) · [Plot Pilot 2](../../?plot=control&quiet=control_stage_normal_center&direct=1&quietZoom=1&quietWindow=2-final-108#quiet-window-replay)

| Share of the full Polar excursion across low, quiet windows | Pilot 1 (8 windows) | Pilot 2 (10 windows) |
|---|---:|---:|
| Direct tilt | 85% | 32% |
| Timing from before the window | 7% | 48% |
| Timing from inside the window | 8% | 20% |
| Steady using direct tilt alone | 0 of 8 | 6 of 10 |
| Steady with the full waveform | 0 of 8 | 0 of 10 |

**Technical calculation.** Keep the fitted direction, positive gain, fixed offset and 10 Hz clock of the normal-midpoint readout. Remove only its timing term to draw the direct trace. To isolate pre-window memory, replace every earlier stored tilt point that the correction still uses with the first smoothed tilt point in the window. Subtract the recalculated timing term from the original one. This measures the effect of stored readings on the display. Physical motion may have occurred earlier because the readings were smoothed. To attribute movement, find the sample times and interpolation weights for the full readout’s 95th and 5th percentiles. Take each component’s signed difference at those same times. The three differences sum to the full excursion. The percentages divide each wearer’s summed contributions by that wearer’s summed excursions. Separately compute the direct trace’s own percentile spread to decide whether it meets the 0.10-span steadiness criterion.

The dotted trace also shows the trade-off in using direct tilt alone as feedback. On 24 paced trials its correlation with Vernier was 0.566, versus 0.757 with timing correction. It reproduced 57% of Vernier’s rise and 54% of its fall, versus 79% in both directions. Pilot 1’s direct trace reproduced 93% and 92%. Pilot 2’s reproduced only 20% and 17%. Across uncued intervals it followed more small changes in the right direction (32/55 versus 23/55) and fewer larger changes (65/93 versus 71/93).

We then refit the timing correction using shorter histories. With 0.4 seconds of history, a simulated step settled within 10% of its final height after 0.4 seconds, versus 2.1 seconds with the current two-second history. On the recorded trials, correlation fell to 0.687 and rise/fall gains fell to 0.676/0.685. A 0.8-second history reached 0.725 and gains of 0.730/0.748. Neither shortened fit stayed steady in any of the 18 windows. The two-second version remains available as the live feedback setting.

Another version reduced the strength of the timing correction when the direct tilt had moved very little over the preceding 0.8 seconds. We set its gain from the original setup breaths and kept it fixed. It maintained simulated levels beyond the setup guides. This version stayed steady in one of 18 quiet windows. Its paced correlation fell to 0.694 and rise/fall gains fell to 0.679/0.670.

**Sources.** [Exact window-by-window decomposition and export](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_quiet_components.py) · [Short-history refits and four-second step tests](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_pause_memory.py) · [Plotted direct-tilt samples](../../replay/pilot-quiet-direct.json)

### Does Polar follow small rises and falls?

**Plain language.** With the pacing cue off, the matched-timing readout moved in the Vernier belt’s direction in **23 of 55 small changes** and **72 of 93 larger changes**. The rest-adjusted paced-midpoint readout got 22 and 71 correct, respectively. Localized motion correction got 28/55 small changes right, with a median gain of 0.08 for small changes and 0.87 for larger changes. Limiting the timing adjustment got 31/55 small changes right, with gains of 0.66 and 0.56, respectively. A method can follow the timing of paced breaths quite well and still send the feedback in the wrong direction during a small change. These participants saw Vernier feedback during the paced trials. The rest periods give us a comparison between sensors without a cue. [Compare the plotted readouts](../../?plot=control#uncued-change-scores)

**Technical calculation.** Split the later breaks after trials 18 and 27 and each final rest into four-second windows starting at the rest marker. All 178 disjoint windows had paired coverage (89 per wearer). For each sensor, subtract the median of the first five 10 Hz samples from the median of the last five. The measured Vernier change defines the size group. A small change spans at least 0.05 and less than 0.20 of the setup range. A larger change spans at least 0.20. The remaining 30 windows had smaller changes. Count a correct direction when both changes have the same strict sign. The gain for one window is the signed Polar change divided by the signed Vernier change. A gain of +1 means equal movement, 0 means no response, and a negative gain means opposite movement. The table shows the median gain in each group.

For example, during seconds 8–12 of Pilot 2’s break after trial 18, Vernier fell by 0.245 spans while matched-timing Polar rose by 1.086. In the first four seconds of the corresponding Pilot 1 break, both rose, by 1.201 spans on Vernier and 1.463 on Polar. These are each wearer’s first qualifying larger change. They illustrate the variation behind the counts.

We checked whether the small changes came from the way Vernier was sampled for replay. Using the original belt measurements, the mean and median over each half-second endpoint preserved the measured direction of all 55 small and all 93 larger changes. Varying the endpoints from 0.3 to 0.8 seconds kept the same direction in 54 of 55 and all 93. Matched timing followed the belt in 22 of those 54 small changes and 72 of 93 larger ones. The endpoints were reproducible even when the strap and belt disagreed. [Native Vernier endpoint comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_reference_endpoints.py)

**Sources.** [Change counts and signed gains in the replay](../../replay/pilot-control-scores.json) · [Reference selection, source coverage and individual examples](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_curved_setup.py)

### When two H10 tilt histories look alike

**Plain language.** A close match in H10 tilt often meant a closer match in belt height. Sometimes the same wearer produced almost the same two seconds of strap tilt at quite different belt heights. The replay shows the closest pair for each wearer, chosen using the accelerometer alone. In Pilot 1, the matched intervals ended at Vernier levels of 0.748 and 0.829 spans. In Pilot 2 they ended at 0.442 and 0.102, although the strap directions differed by only 0.095° on average (root mean square). The matched-timing Polar readout ended at 0.425 and 0.509. [See the measured traces](../../?plot=control#similar-tilt)

| Among the closest quarter of two-second matches | Pilot 1 | Pilot 2 |
|---|---:|---:|
| Maximum angular mismatch in that quarter | 0.370° | 0.347° |
| Window comparisons / distinct pairs | 52 / 35 | 51 / 38 |
| Median difference in Vernier level | 0.173 spans | 0.110 spans |
| Typical difference against all eligible other intervals for those same windows | 0.351 spans | 0.248 spans |
| Vernier levels at least 0.25 spans apart | 16 / 52 | 13 / 51 |
| Also less than 0.10 spans apart on matched-timing Polar | 14 / 52 | 8 / 51 |

**Technical calculation.** Take nonoverlapping four-second blocks from each wearer’s 12 reserved paced trial scoring intervals, three inter-block breaks and final rest. For each of the 207 and 203 eligible blocks respectively, find the block in another interval of the same wearer with the smallest root-mean-square angular difference over the final 20 ticks. At each tick compare the directions of the two three-axis acceleration vectors in device coordinates. The matching uses the latest available packet, with a 0.50 s age limit. It uses no belt values, phase shift, or rotation to align the vectors. A partner can be earlier or later and can be selected more than once. Compare median belt and Polar heights in the final five ticks. These comparisons describe a two-second tilt measurement. Other input features or a longer history could distinguish some of these pairs.

We asked whether the original acceleration samples could distinguish those same 52 and 51 intervals more precisely. For each interval, we took the five closest tilt matches from other intervals, then compared their gravity magnitude and the pattern of XYZ movement inside each packet. With this additional information, the typical belt-height difference increased from 0.173 to 0.201 spans in Pilot 1 and from 0.110 to 0.152 in Pilot 2. Selecting within the same recording interval, at least eight seconds apart, gave smaller differences with the extra information in both wearers. The improvement did not carry across intervals. [Raw-packet matching calculation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_packet_neighbors.py)

**Sources.** [Native packet calculation and sensitivity to history length](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_tilt_neighbors.py) · [Pilot 1 plot](../../replay/similar-tilt-pilot-1.svg) · [Pilot 2 plot](../../replay/similar-tilt-pilot-2.svg)

### Can reducing timing correction separate two similar Polar steps?

**Plain language.** In seven of 160 four-second windows, the Polar line
moved by at least 0.10 setup spans while Vernier stayed nearly flat. We
matched five of those windows with separate windows from the same wearer
where Polar moved about the same amount and Vernier also moved. In the
closest pair, Polar fell **0.179 and 0.170 spans**. Vernier fell **0.008
and 0.286 spans**. The Polar line alone made two different measured changes
look alike.

Removing all timing correction left direct tilt close to Vernier in **2 of
7** quiet-belt windows. Even choosing a separate blend of direct tilt and
the two timing readouts for each window in hindsight could match the quiet
step in only **3 of 7**. In the five paired comparisons, only **1 of 5**
could both suppress the apparent step during quiet and preserve the real
step to within 20% of Vernier. The saved recordings show where the readings
disagreed. Identifying a strap shift requires a separate measurement.

**Technical calculation.** In the six later uncued blocks, take disjoint
four-second windows with native Polar and Vernier coverage. Subtract the
mean of the first half-second from the mean of the last half-second on
the shared 10 Hz clock. A quiet-belt window requires less than 0.05 spans
of Vernier endpoint change and at most 0.10 spans of Vernier percentile
spread. Match each quiet step to a same-direction Polar step within 0.15
spans in a different block with at least 0.10 spans of same-direction
Vernier movement. Use each comparison once. Blend the direct three-axis
tilt, live rest + gain, and 5–30 Hz vibration-corrected tilt with
nonnegative weights that sum to one. Test whether the blended step
comes within 0.05 spans of the quiet-belt step and keeps 80–120% of the
Vernier movement in the other window. Use the fixed scale from two cued
Polar setup breaths throughout. In a separate gravity-only simulation, a
rigid rotation and a breath-related tilt change produced identical 100 Hz
XYZ samples even though their reference steps were 0 and 0.18 spans.
Testing that ambiguity on a wearer requires independent observations of
both posture and airflow.

**Sources.** [Reproduce the matched steps and simulation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#match-apparent-polar-steps-against-vernier) · [Research on posture effects in chest accelerometry](https://doi.org/10.1088/1361-6579/abf01f)

### How is posture checked during the wearer comparison?

**Plain language.** The paired test records a deliberate change in chest
level and a repositioning while the wearer aims to keep the same chest
level. Independent fore-aft and sideways angles show when the torso or
strap actually moved. The scorer compares what Polar emitted and what
the wearer saw with Vernier. A generated recording with a **4°** change
in posture recovered **0.12 setup spans** of false settled movement on
the display. In the simulated depth attempt, the displayed change
matched Vernier with gain **1.0**.

**Technical calculation.** Match two operator-marked attempts in the same
XDF. Preserve the frozen Polar setup and use only the independent posture,
Vernier and airflow channels in the blinded review. Measure endpoint
changes from the first and last half-seconds. A depth attempt needs a
material signed Vernier change and posture within the qualified stability
limit through the entire episode. The posture control needs an orientation
change with Vernier movement within **0.05 spans** at the endpoint and
**0.10 spans** throughout. Report signed gain, peak and settled false
movement, clipped frames and continuity on the emission and display
clocks. The example verifies the scoring path with generated signals.
Actual movement and voluntary feedback control still require the wearer
recordings.

**Sources.** [Record and score the matched pair](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#record-and-score-a-matched-posture-and-depth-pair) · [Wearer protocol](https://github.com/GeorgeFejer91/breathing-polar/blob/main/preregistration/respyra-h10-validation.md#matched-posture-and-depth-check)

### How precisely must the test measure a return to posture?

**Plain language.** A tiny lean can change the lower-chest Polar
reading while the wearer keeps breathing height steady. Before using
an independent angle sensor to judge a return, check that it can
resolve shifts smaller than the ones that would move the feedback.
In a generated example with a **0.10°** true posture allowance,
the angle check left **0.07°** as the largest acceptable measured
difference. A sensor rounded to **1°** failed even though it appeared
steady through all the small fixture shifts.

**Technical calculation.** Set the modeled angular allowance to one
tenth of the Polar setup tilt span. Check four-second stationary
periods with known forward and sideways angles in both directions.
Bound the relative error from the native sample residuals and the
fixture's angle uncertainty. Subtract this bound from the allowance
and require coverage through both edges of each window. This check
uses the independent angle stream for evaluation. The feedback
continues to use Polar alone. The examples use generated recordings.

**Sources.** [Fixture procedure and example](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#qualify-the-independent-angle-reference-for-lower-chest-holds) · [Lower-site posture sensitivity](#how-much-tilt-can-the-lower-site-readout-tolerate)

### Can smoothing steady the trace and preserve voluntary changes?

**Plain language.** We tried smoothing the incoming Polar readings, smoothing the displayed height, and reducing the timing correction when two successive tilt changes pointed in different directions. Each method still lets a maintained tilt settle at its own level. On the later pilot intervals, none of the alternatives below made Polar steady when Vernier was low and steady. Stronger smoothing also made a small commanded change appear later in simulation.

| Polar calculation | Also quiet on Polar (later rests) | Paced Vernier r | Phase locking | Rise / fall gain |
|---|---:|---:|---:|---:|
| Matched timing | 0 / 12 | 0.743 | 0.923 | 0.774 / 0.783 |
| Reduce timing correction when tilt changes disagree | 0 / 12 | 0.725 | 0.920 | 0.742 / 0.751 |
| Median of the last 3 incoming packets | 0 / 12 | 0.706 | 0.926 | 0.722 / 0.725 |
| Median of the last 9 displayed samples | 0 / 12 | 0.696 | 0.925 | 0.710 / 0.714 |
| Remove timing correction entirely | 5 / 12 | 0.547 | 0.910 | 0.565 / 0.542 |

**Technical calculation.** Both checks reserved the last two repetitions (24 paced trials), the breaks after trials 18 and 27, and the final rest for each wearer. Twelve four-second windows qualified in those six later rests. We compared four settings for reducing the timing correction using the earlier repetitions and first break. The selected setting compared adjacent 0.5-second tilt displacements and kept at least half the correction. A separate check compared trailing medians of 3, 5 and 9 samples, applied either to the packet coordinates or the 10 Hz output. With the earlier trials through trial 18 and the first break, its selection rule retained matched timing. The two median rows show sensitivity to filtering. In a small simulated tilt step, the original output reached half the change in 0.2 s going up and 0.3 s going down. With a 3-packet median that took 0.6 s in both directions. The pilot windows measure sensor agreement. A wearer deliberately holding a chosen level with Polar feedback remains untested.

A separate motion-capture study measured how chest motion varied with breathed volume in 16 people. Agreement with the spirometer depended on which movement and body location the researchers measured. That helps explain why smoothing a single strap reading has limits. The study used different instruments and participants. [Laufer et al., 2023](https://www.mdpi.com/1424-8220/23/3/1278)

**Sources.** [Directional timing comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_motion_agreement.py) · [Trailing median and small-step comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_quiet_medians.py)

We tried smoothing just the part of the pause-trained estimate that responds to recent motion, while passing the current tilt directly to the display. A mean over the last five 10 Hz ticks increased phase locking from 0.925 to 0.934 but reduced paced correlation to 0.752. Typical movement in the 12 later low, quiet windows increased from 0.312 to 0.363 setup spans. Small uncued changes stayed at 23 of 55 correct and larger changes fell from 71 to 70 of 93. [Timing-only smoothing comparison with `--smooth-correction`](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_setup_tempo.py)

We also changed how the latest 12 raw accelerometer samples in each completed H10 packet are combined before estimating tilt. Three estimates that give outliers less weight all reduced paced correlation (0.747–0.751 versus 0.752 with an ordinary mean). The spatial median reduced typical movement in the 12 later quiet windows from 0.307 to 0.278 setup spans, but none met the 0.10-span steadiness threshold. When we injected a single 80 mg acceleration spike into every packet tail in a simulation, the spatial median reduced the largest late-hold error from 0.084 to about 0.0001 spans. It handled isolated spikes better, while the quiet-window discrepancies in the pilots persisted. [Robust packet benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_packet_location.py)

### Does fitting a short trend preserve the height of feedback?

**Plain language.** We fitted a smoother path through recent Polar
readings while allowing a steady level to stay where the wearer held it.
The setting chosen on earlier data followed **23 of 51** small uncued
movements in the right direction, up from **19 of 51**. It still passed
**0 of 12** low, quiet windows for both height and steadiness. Correlation
against Vernier changed from **0.778 to 0.775**, and peak and trough
heights were slightly less accurate.

**Technical calculation.** Penalize jumps between fitted heights or
changes in their slopes over the latest five or nine 10 Hz ticks, or
three or five completed packets. Use only the newest fitted value. The
selected robust five-packet slope fit used penalty weight 2 and reduced
the influence of deviations above 0.05 setup spans. Across 24 reserved
trials, it gave phase locking of **0.929** versus **0.933** and rise/fall
gains of 1.030 / 1.039 versus 0.991 / 1.006. Correlation of differences
between attempts under the same cue was **0.240** versus 0.246. Simulated
high and low levels stayed at their measured height once the fit settled.
The fit took longer to reach those heights, with a first-second mean
absolute error of up to **0.115 setup spans** in the clean simulation.

**Sources.** [Reproduce the trailing trend comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#fit-trailing-trends-without-changing-the-polar-setup-scale) · [Penalized least-squares smoothing](https://doi.org/10.1021/ac034173t) · [Play Polar and Vernier on a reserved trial](../../?plot=control&readout=control_packet_coupling&pilot=2&condition=normal&repeat=5#waveform-comparison)

### Can a small correction smooth Polar enough to reach 0.90?

I tested eight short fits that limit how much each reading can change.
They retained clean simulated high and low holds and both small depth
adjustments. On the recorded Polar pilots, the selected fit made quiet
windows slightly steadier. Correlation with Vernier slipped from **0.778
to 0.777**, and it recovered zero of the 65 uncued pace changes, compared
with two for the existing vibration-corrected readout.

The largest tested correction was 0.08 setup spans at any reading.
Even allowing the whole Vernier recording to choose each correction
afterward, the highest mean correlation across 24 reserved trials was
**0.885**. A correction range of at least **±0.0983 spans** was needed
before 0.90 became possible under that idealized calculation. At 0.08
spans, at least one of the height and steadiness requirements was already
impossible in eleven of twelve quiet windows. [Benchmark and correction limits](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-a-trailing-fit-with-absolute-slope-penalties)

### Can early rest help filter Polar jitter?

**Plain language.** We measured how Polar readings jittered during the
minute before the first trial and used that pattern to smooth later
readings. On 24 reserved trials, a six-packet line with the learned jitter
weights and a limit on the correction scored **0.775** against Vernier,
compared with **0.778** for the original. It moved in the right direction
on **21 of 51** small uncued movements, up from **19 of 51**. Both readouts
passed **0 of 12** low, quiet windows for both height and steadiness.

**Technical calculation.** Estimate correlations between successive
packet residuals from the earlier Polar baseline. Use those correlations
to fit the latest completed measurements at their actual packet times.
Test four, six, or eight packets with lines and quadratics. Limit the
six-packet correction in the highlighted comparison to 1.5 estimated
standard deviations from the latest read. The estimate retains its fixed
level scale and can exceed the setup range. In simulation this setting
reduced the worst final-second hold width from **0.111 to 0.029 setup
spans** with matching jitter. When the jitter frequency changed after
setup, the width fell from **0.104 to 0.055 spans**. It took longer to
reach the simulated held levels. The original vibration-corrected tilt
remains the stronger trial comparator.

**Sources.** [Reproduce the jitter comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#learn-packet-jitter-from-earlier-polar-rest) · [Noise-weighted polynomial filters](https://arxiv.org/abs/1912.08341)

### Can Polar adjust how many packets it uses?

**Plain language.** We tried using more Polar readings when short and
long fits agreed. When they differed, the estimate could follow the
shorter history. This cuts noise without pulling the signal back toward
a preset height. The selected version held the simulated high and low
levels and preserved both 0.06-span adjustments on clean input. On the
recorded trials, it scored **r = 0.771** against Vernier versus **0.778**
for the original vibration-corrected tilt. Neither passed any of the
12 low quiet windows for both height and steadiness.

**Technical calculation.** Fit a constant or a line to the latest 3, 5,
or 8 completed packets on their arrival clock. Use Polar-only jitter
from the last minute of initial rest to weight each fit. Read the
estimate at the latest packet time. The adaptive rule uses the longest
fit whose endpoint agrees with all shorter fits within 1, 2, or 3
estimated standard deviations of their difference. We also tested two
mixtures of the constant and line, weighted by evidence of movement.
Earlier trials selected the 3-SD adaptive line. On the 24 reserved trials
it gave **0.936** phase locking and **1.057 / 1.037** rise and fall gain.
It recovered **0 of 65** eligible uncued pace changes versus **2 of 65**
for the original. Even replacing each original quiet segment with its
own four-second median in hindsight matched belt height in only **2
of 12** windows. The pilots used Vernier-driven feedback.

**Sources.** [Reproduce the packet-window comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#adjust-the-polar-packet-window-using-earlier-jitter) · [Adaptive window selection](https://doi.org/10.1214/aos/1030741083)

### Can more samples make each Polar packet less noisy?

**Plain language.** The live readout averages the last 12 measurements in each 36-sample H10 packet. We tried fitting a line across the whole packet and reading it at the midpoint of those same 12 measurements. This uses more samples without waiting for another packet. The fit chosen on earlier data reached **r = 0.759** against Vernier, up from **0.757**. Its feedback moved more when Vernier was steady and followed two fewer changes in uncued pace.

| Packet calculation | Vernier r | Phase locking | Rise / fall gain | Low, steady windows passed | Pace changes recovered |
|---|---:|---:|---:|---:|---:|
| Last 12, ordinary mean | 0.757 | 0.925 | 0.929 / 0.932 | 0 / 12 | 4 / 48 |
| Last 12, robust mean | 0.754 | 0.924 | 0.934 / 0.935 | 0 / 12 | 4 / 48 |
| Last 12, robust line | 0.754 | 0.922 | 0.933 / 0.935 | 0 / 12 | 4 / 48 |
| All 36, ordinary line | 0.759 | 0.927 | 0.950 / 0.939 | 0 / 12 | 2 / 48 |
| All 36, robust line | 0.756 | 0.925 | 0.961 / 0.949 | 0 / 12 | 2 / 48 |
| Blend both robust lines | 0.755 | 0.923 | 0.937 / 0.938 | 0 / 12 | 4 / 48 |

**Technical calculation.** Each fit outputs one XYZ estimate at the original packet release time. The robust fit lowers the weight of samples with large three-axis residuals. The blend compares the displacement between the median positions of the first, middle and last thirds of the packet. When the two displacements differ, it puts more weight on the last third. All methods use the same frozen Polar geometry, timing coefficients, rest marks and gain. Selection used 20 chronological development trials and the first uncued break. Scoring used 24 later paced trials and the later uncued rests, with Vernier as the primary waveform reference.

On simulated linear motion with a short pulse, the blended estimate reduced the maximum packet error from **4.00 mg to 0.60 mg**. It also recovered a sustained 18 mg step that began at the last third of a packet. The full robust fit had a **0.49 mg** pulse error and a **3.49 mg** error on that same step. In the recordings, the blend retained four of 48 pace changes and followed 20 of 51 small movements in the right direction, compared with 21 of 51 for the existing readout. The stronger rise and fall gains of the full robust fit came with similar peak and trough errors and no quiet-window passes. These results favor keeping the existing live readout for the wearer-directed test.

**Sources.** [Reproduce the packet fits and injected signals](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_packet_motion_fit.py) · [Play the current Polar readout and Vernier](../../?plot=control&readout=polar_rest_gain&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Does removing heartbeat motion help the breathing estimate?

**Plain language.** The H10 can pick up small chest vibrations from the heartbeat. We learned their typical shape from an early rest and subtracted it before estimating breathing. The best acceleration-only subtraction reached **r = 0.758** against Vernier, compared with **0.757** for the current live readout. It passed **0 of 12** low, steady windows and followed **4 of 48** changes in uncued pace, the same counts as the live readout. [Chest accelerometry study](https://pubmed.ncbi.nlm.nih.gov/33018571/)

| Polar calculation | Vernier r | Phase locking | Rise / fall gain | Low, steady windows passed | Pace changes recovered |
|---|---:|---:|---:|---:|---:|
| Current live readout | 0.757 | 0.925 | 0.929 / 0.932 | 0 / 12 | 4 / 48 |
| Subtract confirmed acceleration beats | 0.757 | 0.926 | 0.929 / 0.930 | 0 / 12 | 4 / 48 |
| Filter the native samples at 1.2 Hz | 0.752 | 0.932 | 0.915 / 0.907 | 0 / 12 | 3 / 48 |
| Fit subtraction strength within each packet | 0.758 | 0.926 | 0.929 / 0.931 | 0 / 12 | 4 / 48 |
| Subtract acceleration beats retrospectively | 0.757 | 0.926 | 0.931 / 0.927 | 0 / 12 | 4 / 48 |
| Subtract beats using offline ECG | 0.757 | 0.925 | 0.930 / 0.933 | 0 / 12 | 4 / 48 |

**Technical calculation.** Each wearer supplied a fixed three-axis acceleration template from 90 seconds of the initial marked rest. A candidate beat becomes available 140 ms after its peak, rounded to the release of the packet containing the confirmation sample. Once a beat is available, subtraction can change the samples in that packet and later packets. The optional strength fit uses only available samples in the packet and estimates the beat amplitude after removing a quadratic trajectory from the fit. All rows reuse the original Polar setup, rest marks, timing and scale. The table scores 24 reserved paced trials and the later uncued rests against Vernier.

On the unused tail of the initial rest, the packet-fitted version reduced the RMS of the beat-locked acceleration template from **0.543 to 0.447 mg** and **0.649 to 0.504 mg** in the two pilots. Those checks used the ECG marks only for alignment during scoring. Retrospective subtraction using acceleration events reduced those values to 0.443 and 0.347 mg, with little change in the Vernier scores. The offline ECG-timed subtraction used a separate template and one offset per wearer. Its timing precision and suppression varied across the two recordings.

With known pulse shapes and levels in a simulation, causal subtraction reduced packet error from **0.975 to 0.885 mg RMS**. It left the largest plateau error at 1.970 mg because some pulses were confirmed after the affected packet was released. Retrospective removal recovered the clean simulation exactly. In the recordings, native low-pass filtering reduced typical movement during steady windows from 0.378 to 0.350 setup spans and increased phase locking. Its lower waveform and pace scores favor keeping the current live readout for wearer validation.

**Sources.** [Reproduce the beat subtraction and simulation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_cardiac_subtraction.py) · [Play the current Polar readout and Vernier](../../?plot=control&readout=polar_rest_gain&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Can tracking position and speed recover uncued changes?

**Plain language.** We tested a filter that estimates how high the Polar signal is and how fast it is moving each time a fresh packet arrives. One setting followed **9 of 48** changes in uncued pace and **31 of 51** small rises or falls. The live readout followed 4 and 21. That setting reached **r = 0.592** on paced trials, below the live readout’s **0.757**. This points to a trade-off between tracking small uncued changes and matching the full paced waveform. [Kalman filtering paper](https://doi.org/10.1115/1.3662552)

| Polar calculation | Vernier r | Phase locking | Rise / fall gain | Low, steady windows passed | Small movements matched | Pace changes recovered |
|---|---:|---:|---:|---:|---:|---:|
| Current live readout | 0.757 | 0.925 | 0.929 / 0.932 | 0 / 12 | 21 / 51 | 4 / 48 |
| Half packet estimate, selected on earlier data | 0.718 | 0.923 | 0.780 / 0.773 | 1 / 12 | 26 / 51 | 1 / 48 |
| Quarter packet estimate, highest correlation among blends | 0.748 | 0.928 | 0.874 / 0.875 | 0 / 12 | 19 / 51 | 3 / 48 |
| Half packet estimate, tied for most pace changes among blends | 0.720 | 0.917 | 0.804 / 0.796 | 1 / 12 | 25 / 51 | 6 / 48 |
| Packet estimate, best at changes in pace | 0.592 | 0.903 | 0.677 / 0.654 | 2 / 12 | 31 / 51 | 9 / 48 |
| Packet estimate, tied for most quiet windows passed | 0.598 | 0.934 | 0.687 / 0.694 | 4 / 12 | 24 / 51 | 1 / 48 |

**Technical calculation.** A constant-velocity Kalman filter updates once per received packet using its measured static Polar level. It allows velocity to change and can advance the estimate partway toward the current display time. Some settings downweight packets whose native samples vary more than expected from a straight path during the last 120 ms. The variance scale is fixed from the wearer’s initial Polar rest. We compared 40 packet settings and blends with 25% or 50% weight on each. All used the same Polar setup and settled height scale as the live readout. The selection used 20 earlier paced trials and the first uncued break, with 24 later paced trials and the later uncued rests for scoring. The best-on-later rows describe the observed trade-offs.

On simulated clean high and low plateaus, the packet setting that best tracked recorded pace settled to within 0.027 setup spans of the commanded levels in the last second of each four-second hold. The setting with the most quiet-window passes still differed by up to 0.415 spans in the same simulation. In the recordings, its typical height error during the low quiet windows was 0.555 spans, compared with 0.460 for the live readout. With a constant measured position the filter preserves that position, including beyond the setup range. After a sudden stop it can take time to settle, especially when it expects gradual changes.

**Sources.** [Reproduce packet state tracking and the hold test](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_packet_kalman.py) · [Play the current Polar readout and Vernier](../../?plot=control&readout=polar_rest_gain&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Can Polar choose which readout to trust?

**Plain language.** We taught a blend when to favor either the live readout or the packet-timed readout that picked up more uncued pace changes. Each blend learned from the other wearer’s earlier recordings and saw only Polar data during tracking. The tree model followed **7 of 48** pace changes and **25 of 51** small rises or falls. Its typical waveform error fell, while correlation dropped from **0.757 to 0.735** and it passed **0 of 12** low, steady-window checks. [Adaptive mixtures research](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf)

| Polar calculation | Vernier r | Phase locking | Rise / fall gain | Level RMSE (spans) | Low, steady windows passed | Small movements matched | Pace changes recovered |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current live readout | 0.757 | 0.925 | 0.929 / 0.932 | 0.398 | 0 / 12 | 21 / 51 | 4 / 48 |
| Packet estimate that tracked pace best | 0.592 | 0.903 | 0.677 / 0.654 | 0.425 | 2 / 12 | 31 / 51 | 9 / 48 |
| Equal blend | 0.720 | 0.917 | 0.804 / 0.796 | 0.398 | 1 / 12 | 25 / 51 | 6 / 48 |
| Linear blend learned from the other wearer | 0.725 | 0.920 | 0.859 / 0.837 | 0.426 | 1 / 12 | 25 / 51 | 5 / 48 |
| Tree blend learned from the other wearer | 0.735 | 0.914 | 0.893 / 0.868 | 0.380 | 0 / 12 | 25 / 51 | 7 / 48 |

**What could perfect selection recover?** We allowed a retrospective calculation to pick any value between the available estimates at each instant, using the whole Vernier waveform. With the two favored traces it could reach a mean **r of 0.829**. Using all 40 packet states plus the live readout raised the limit to **0.894**, with per-pilot means of **0.922** and **0.866**. Widening that range by about **0.004 setup spans at each edge** would let the hindsight calculation reach a mean correlation of 0.90. This measures the flexibility of the tested readouts with the belt already known.

| Readouts available at each tick | Highest mean Vernier r | Trials that could reach 0.90 | Lowest mean peak / trough error (spans) | Windows that could stay steady | Steady and within 0.10 spans of Vernier throughout |
|---|---:|---:|---:|---:|---:|
| Live readout and pace-tracking packet state | 0.829 | 6 / 24 | 0.240 / 0.261 | 2 / 12 | 0 / 12 |
| Live readout and all 40 packet states | 0.894 | 14 / 24 | 0.166 / 0.213 | 9 / 12 | 2 / 12 |

**Technical calculation.** Both learned blends use the current difference between the two readouts, packet age and noise, and the previous two seconds of Polar movement. The training label is the mixing weight that gets closest to Vernier at that moment. Donor training uses earlier paced trials and the first uncued break. Correlation is scored on 24 reserved trials and movement on later uncued rests. The choice of packet setting came from the preceding pace comparison on these same pilots, so the results are exploratory. In the retrospective check, separate calculations maximize correlation, minimize peak or trough error, and minimize movement during a hold. To check steadiness at the measured height, intersect the range at every tick with a band 0.10 spans on either side of Vernier and ask whether a trace with a 5th-to-95th percentile spread of at most 0.10 spans can fit. A flat trace at the wrong height explains why the two hold columns differ.

**Sources.** [Reproduce the transferred blends and pointwise bounds](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_state_blend.py) · [Play the current Polar readout and Vernier](../../?plot=control&readout=polar_rest_gain&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Can acceleration measure travel between breath levels?

**Plain language.** A chest can move up or down while the strap keeps almost the same angle. We tried estimating that travel from the acceleration during each rise or fall and carrying the correction forward after the turn. On the 24 reserved trials, the smaller correction brought Polar’s rise and fall gains closer to Vernier. A control that used the same turn timing with zero acceleration contribution produced nearly the same gains. Both passed **0 of 12** low, steady-window checks. [Thoracoabdominal displacement study](https://www.sciencedirect.com/science/article/pii/S1746809424005524)

| Polar calculation | Vernier r | Phase locking | Rise / fall gain | Peak / trough MAE (spans) | Low, steady windows passed | Pace changes recovered |
|---|---:|---:|---:|---:|---:|---:|
| Current live readout | 0.757 | 0.925 | 0.929 / 0.932 | 0.358 / 0.332 | 0 / 12 | 4 / 48 |
| Smaller acceleration correction | 0.755 | 0.926 | 0.968 / 0.958 | 0.367 / 0.325 | 0 / 12 | 4 / 48 |
| Same smaller correction with zero acceleration contribution | 0.754 | 0.922 | 0.976 / 0.967 | 0.373 / 0.332 | 0 / 12 | 4 / 48 |
| Larger acceleration correction | 0.725 | 0.919 | 0.995 / 0.989 | 0.385 / 0.337 | 0 / 12 | 3 / 48 |

**What the sensor can resolve.** In an idealized simulation, the strap moved vertically by 5 mm with a fixed orientation and zero speed at both ends. Over 0.8 seconds the peak acceleration was 3.93 mg, and all 64 tested orientations recovered the motion within 1 mm after rounding the axes to whole mg. Over four seconds the peak was 0.16 mg, and only **2 of 64** orientations recovered it within 1 mm. With unrounded samples, the four-second estimate was **4.98 mm**. The archived H10 samples use whole-mg axis values. This test assumes noiseless acceleration along gravity and illustrates why integration can lose a slow movement. [Polar H10 accelerometer data format](https://github.com/polarofficial/polar-ble-sdk/blob/master/documentation/products/PolarH10.md)

**Technical calculation.** Subtract the time-weighted mean from the measured acceleration magnitude between two turns. With zero velocity at both ends, this removes a constant bias. Integrate the remaining acceleration twice to estimate signed travel along gravity, valid for the simulated direction of motion. Three prescribed rises and falls during the Polar-only setup set the conversion from metres to setup spans. At runtime a reversal of at least 0.08 spans confirms a turn. Apply a quarter or half of the accumulated discrepancy between estimated travel and change in static tilt. Limit that accumulated correction before mixing and keep the live signal’s full height range. A reversal can be confirmed after a hold, so the estimate can arrive too late to correct the held level. A replay that spreads samples over each measured packet interval gave **r = 0.757** for the smaller correction and also passed zero steady-window checks.

Even when the recorded Vernier supplied the start and end times, the estimated depth changes from acceleration reached **r = 0.707** and **0.241** in the two pilots, compared with **0.891** and **0.938** from the live readout at those same turns. The belt marks supply turn timing. Zero vertical velocity at those times is an assumption.

**Sources.** [Reproduce the turn integration, controls and simulation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_turn_displacement.py) · [Play the current Polar readout and Vernier](../../?plot=control&readout=polar_rest_gain&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Can vibrations shared across Polar axes improve feedback?

**Plain language.** Two directions of the accelerometer can vibrate together even when their individual vibration strengths stay the same. Adding this information to the live tilt estimate improved paced agreement with Vernier. One version learned its correction from the wearer’s own recorded tilt during setup and brought both rise and fall sizes close to the belt’s. The quiet windows still moved, and agreement on differences between repeated attempts stayed about the same.

| Polar calculation | Vernier r | Phase locking | Rise / fall gain | Peak / trough MAE | Repeat-difference r |
|---|---:|---:|---:|---:|---:|
| Current live rest + gain | 0.757 | 0.925 | 0.929 / 0.932 | 0.358 / 0.332 | 0.247 |
| Change in vibration strength, cue setup | 0.770 | 0.926 | 0.983 / 0.970 | 0.364 / 0.335 | 0.250 |
| Shared vibration across axes, cue setup | 0.777 | 0.912 | 1.104 / 1.151 | 0.404 / 0.324 | 0.229 |
| Vibration strength and shared motion, tilt setup | 0.778 | 0.933 | 0.991 / 1.006 | 0.367 / 0.323 | 0.246 |

**Technical calculation.** Remove a quadratic trend from each completed 36-sample H10 packet. Multiply by a Hann window and compute the real spectral cross products across the three axes from 5 to 30 Hz. Average the last one, three or five contiguous packet matrices. Compare log power on each axis, the normalized cross products, and their combination. Also test their change since two completed packets earlier. Freeze the correction after the two setup breaths. Fit it to either the setup cue minus the parent tilt estimate, or the change in that observed tilt over the next 0.3 s within setup. Tracking uses only arrived Polar packets. The fixed correction is additive, allowing the direct tilt signal to keep moving beyond the setup levels.

The table uses settings selected on 20 earlier trials and compares 24 reserved paced trials. With the combined tilt-trained setting, r moved from **0.777 to 0.771** in Pilot 1 and from **0.736 to 0.785** in Pilot 2. The repeat-difference column compares the actual Vernier differences between 12 pairs of attempts with the same cue. Level errors are in setup spans. The best observed paced result across all settings was **r = 0.788**, selected retrospectively on the reserved trials. All variants passed **0 of 12** later low, quiet-window checks. The strength-change setting recovered three of 48 uncued pace changes, the combined tilt-trained setting recovered five, and the live readout recovered four. The quiet-window check uses archived low Vernier levels. Testing deliberate high and low holds under Polar-driven feedback requires a new recording.

The replay calls the tilt-trained readout **Vibration-corrected tilt**. Its quiet-window viewer includes all 18 measured intervals, with **0 of 18** rated steady. [Plot a reserved paced trial alongside Vernier](../../?plot=control&readout=control_packet_coupling&pilot=2&condition=normal&repeat=5#waveform-comparison) · [Plot a recorded quiet window](../../?plot=control&quiet=control_packet_coupling&quietWindow=2-final-108#quiet-window-replay)

The live tracker can record Vibration-corrected tilt alongside the original tilt and live rest + gain. The opt-in mode uses the same five-packet calculation and fits the correction during the two completed gain-setup breaths. It sends a blank corrected value when the required native packet is missing or while a marked rest is in progress. A software comparison reproduced the archived waveform from both pilots, and a synthetic XDF round trip preserved all three readings and the rest marks. Physical testing with the H10 and wearer-directed holds remains pending. [Run the live comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#record-the-vibration-corrected-comparison-live)

**Sources.** [Reproduce the cross-axis vibration benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_packet_coupling.py) · [Research on respiratory effects in chest vibration](https://pubmed.ncbi.nlm.nih.gov/41051471/)

### Can vibration adjust timing while preserving held height?

**Plain language.** We tested a version where vibration changes how far
ahead the tracker projects a tilt it has already seen moving. When the
measured tilt stays still, the extra correction is zero. In simulation
this preserved four-second high and low levels beyond the setup range,
including a small rise of 0.12 setup spans. On 24 reserved pilot trials,
the new version had less lag-like error than the current methods. It
followed 22 of 51 small uncued changes, compared with 19 for the original
vibration correction. Both passed zero of 12 quiet low windows for
steadiness and correct height.

| Readout | Vernier r | Equivalent lag |
|---|---:|---:|
| Rest + gain | 0.757 | 0.246 s |
| Additive vibration correction | 0.778 | 0.233 s |
| Fixed lead on measured velocity | 0.756 | 0.196 s |
| Vibration controls lead | 0.756 | 0.192 s |

For the additive vibration correction, an average offset within each
trial accounted for about 68% of squared level error. The lag-like part
accounted for about 3%. With vibration controlling lead, phase locking
was 0.928 and rise and fall gains were both about 0.95. It followed one
of 48 uncued pace changes, compared with five for the additive correction.
The recorded quiet windows came from natural rest, and the pilot wearers
saw Vernier feedback.

**Technical calculation.** Divide the change in latest packet tilt by the
time between completed packets. Fit a constant lead and a lead that can
vary with the existing 5–30 Hz vibration features. During the two completed
normal setup breaths, ridge regression fits the measured Polar change
0.3 s ahead as the product of observed velocity and the lead. Freeze the
fit and bound the lead to 0–0.45 s. Limit the added change to ±0.25 setup
spans, leaving the underlying level uncapped. For offline scoring, split
the error against Vernier into mean offset, error proportional to the
measured belt level, error proportional to its smoothed slope after
removing the level component, and the remainder. The equivalent lag is the
coefficient of that slope component with the sign reversed. Physical
sensor-to-screen delay requires independent timing measurements.

**Sources.** [Reproduce the lead and error decomposition](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_vibration_lead_only.py) · [Independent measurements of chest vibrations during breath holds](https://pubmed.ncbi.nlm.nih.gov/39095411/) · [Plot the vibration-corrected comparison](../../?plot=control&readout=control_packet_coupling#waveform-comparison)

### Do narrower vibration bands improve the Polar waveform?

**Plain language.** Using only 13–21 Hz brought the Polar’s peaks and troughs closer to Vernier’s on the paced trials. The full 5–30 Hz band still tracked the overall waveform more closely. Measuring which axis leads or lags another gave very little extra correlation. None of the tested versions kept the signal steady in the 12 later low, quiet windows.

| Polar calculation | Vernier r | Phase locking | Rise / fall gain | Peak / trough MAE | Steady low windows |
|---|---:|---:|---:|---:|---:|
| Current live rest + gain | 0.7566 | 0.925 | 0.929 / 0.932 | 0.358 / 0.332 | 0 of 12 |
| Vibration-corrected tilt, 5–30 Hz | 0.7777 | 0.933 | 0.991 / 1.006 | 0.367 / 0.323 | 0 of 12 |
| 13–21 Hz, selected for steadiness | 0.7564 | 0.924 | 0.903 / 0.924 | 0.331 / 0.309 | 0 of 12 |
| 5–30 Hz with axis phase, selected for waveform agreement | 0.7782 | 0.932 | 0.990 / 1.005 | 0.364 / 0.318 | 0 of 12 |

**Technical calculation.** Compare 112 settings at the original 10 Hz inference times. Use three narrower bands spanning 5–30 Hz, the full band, and a 30–45 Hz band. Also compare concatenating the band features. Estimate log power, cross-axis Fourier terms that measure shared vibration, and their imaginary component that distinguishes which axis leads. One variant expresses each axis’s band power relative to its total 5–45 Hz power. Combine the last three or five contiguous 36-sample packets and compare ridge penalties of 0.1 and 1. Fit the correction to the observed 0.3-second advance in Polar tilt inside the two completed setup breaths. Keep the range and gain fixed.

Choose settings on 20 earlier trials and six earlier quiet windows, using the published 5–30 Hz version as the comparison. The table shows performance on 24 reserved trials and 12 later quiet windows. The narrower setting followed 22 of 51 small uncued changes and 3 of 48 complete-cycle pace changes. Vibration-corrected tilt followed 19 and 5, respectively. Phase differences between axes had little effect on agreement between repeated attempts at the same cue. That correlation was 0.245 with phase and 0.246 without it.

For the simulation, keep the tilt fixed during high and low holds and repeat one centered setup packet as background vibration for each wearer's fitted model. Add a 3 mg vibration on one axis, coupled into the two others, at four test frequencies between 8.33 and 38.89 Hz. Leave tilt and setup fixed. At 16.67 Hz, the narrow band's largest shift reached 0.507 setup spans for Pilot 1's fit. The largest shift across all four frequencies for the full band changed from 0.205 to 0.126 spans when axis phase was included. For Pilot 2's fit, it changed from 0.029 to 0.055. The simulation tests sensitivity to added vibration at a held tilt. Wearer-directed holds remain unverified.

**Sources.** [Reproduce the frequency and phase comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_vibration_bands.py) · [Frequency analysis of breathing-related chest vibrations](https://pubmed.ncbi.nlm.nih.gov/24111326/)

### Does measuring vibration relative to gravity help?

**Plain language.** A tilt can move the same vibration from one accelerometer
axis to another. Expressing the vibration relative to gravity removed that
effect in simulated holds. In the recorded pilots it gave similar agreement
with Vernier, and all 72 settings missed the steadiness criterion in the 12
later low, quiet windows.

| Polar calculation | Vernier r | Phase locking | Rise / fall gain | Uncued pace changes |
|---|---:|---:|---:|---:|
| Current live rest + gain | 0.7566 | 0.9252 | 0.929 / 0.932 | 4 of 48 |
| Device axes, published correction | 0.7777 | 0.9328 | 0.991 / 1.006 | 5 of 48 |
| Gravity and setup axes, matched settings | 0.7731 | 0.9311 | 0.973 / 0.985 | 5 of 48 |
| Vibration strengths independent of rotation, selected for steadiness | 0.7649 | 0.9298 | 0.954 / 0.955 | 4 of 48 |

**Technical calculation.** Rotate each completed packet's vibration
covariance into axes defined by the packet mean gravity vector and the
wearer's frozen setup. Also test the three covariance eigenvalues, which
carry the strengths of vibration independent of axis orientation. Compare
the 5–30 and 13–21 Hz bands, one, three or five contiguous packets, the
features or their change from the previous packet, and two ridge weights.
Fit to the next 0.3 seconds of measured tilt inside the completed Polar
setup. Use only arrived Polar data for feedback. Select on 20 earlier trials
and score on 24 reserved trials, with Vernier as the waveform reference.

In the simulated four-second holds, the true level and vibration in room
coordinates were fixed within each hold. Relative to the simulated neutral
angle, the device-axis correction added up to 0.041 setup spans of final
height error. Both alternatives reduced that error below 0.001 spans.
That simulation isolates the vibration term, with the underlying tilt
supplied exactly. The archived participants saw Vernier feedback.

**Sources.** [Reproduce the coordinate-frame benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_vibration_frame.py) · [Recorded Polar and Vernier pilot data](../../data/)

### Can fast vibration help separate unwanted motion from tilt?

**Plain language.** When the strap rotates, the direction measured by the
accelerometer changes while the strength of gravity stays the same. We
tested whether a change in total acceleration could flag unwanted motion.
Fast vibration in the latest Polar packet suggested which direction to
correct. In simulated holds, this cut height error from **0.048 to 0.013
setup spans** when the unwanted motion changed total acceleration. Motion
perpendicular to gravity remained hard to distinguish from tilt.

| Correction | Vernier r | Pace changes followed |
|---|---:|---:|
| Published vibration correction | 0.7777 | 5 of 48 |
| Fixed direction, chosen on earlier trials | 0.7776 | 4 of 48 |
| Latest packet, highest r seen in comparison | 0.7791 | 2 of 48 |

**Technical calculation.** For each completed H10 packet, estimate the
5–30 Hz acceleration covariance along and across gravity. Use their shared
variation to estimate sideways acceleration from how far the packet mean's
magnitude departs from the setup magnitude. Keep the existing setup scale
and use only arrived packets. The comparison covered 24 reserved trials.
The latest-packet variant had phase locking of **0.934** and rise/fall gains
of **0.995/1.015**. Its typical peak and trough errors were **0.370/0.323
setup spans**. Every setting passed zero of 12 naturally quiet low intervals
for correct height and steadiness together. The measured comparison favors
keeping the published vibration correction for prospective validation.

**Sources.** [Replay the published Polar trace against Vernier](../../?plot=control&readout=control_packet_coupling#waveform-comparison) · [Benchmark and simulations](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_adaptive_gravity.py) · [Acceleration and tilt measurement](https://www.analog.com/en/resources/app-notes/2020/07/22/16/49/an-1057.html)

### Can Polar separate vibration from tilt before averaging?

**Plain language.** Correcting individual readings for vibration made
simulated high and low holds much steadier when the vibration changed
direction. In the recordings, agreement with Vernier barely moved, from
**0.77769 to 0.77830**. The correction passed **0 of 12** quiet windows
and followed **one of 48** uncued changes in pace, versus five for the
published readout. Sideways acceleration can also hide a real tilt
change. In one simulation, two levels 0.8 setup spans apart produced
identical raw samples for one packet.

**Technical calculation.** Use the main direction of 5–30 Hz variation
in each completed packet. Move each of its last 12 measurements along
that direction toward the nearest point consistent with the setup
gravity magnitude. Attenuate uncertain corrections and then average.
Choose settings on 20 earlier trials and score 24 reserved trials.
Phase locking was **0.933** for both methods. In the interference
simulation, the new correction reduced level RMSE from **0.102 to
0.015 spans**, and a 0.12-span rise retained 0.112 spans. With purely
sideways interference, all methods had errors of 0.163 spans RMS. The
recorded trials used live Vernier feedback. The simulated holds and
the quiet windows provide separate checks from a wearer-directed hold.

**Sources.** [Reproduce the individual-sample comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#estimate-gravity-before-averaging-the-packet-samples) · [Accelerometer tilt and motion](https://www.nxp.com/docs/en/application-note/AN3461.pdf) · [Replay the published Polar signal](../../?plot=control&readout=control_packet_coupling#waveform-comparison)

### Can a local gravity fit separate tilt from movement?

**Plain language.** We checked whether the three Polar accelerometer axes could
reveal a sideways acceleration that only looked like a breath. A full-strength
correction lowered agreement with Vernier from **0.7850 to 0.7646**. Applying an
eighth of the estimated correction raised it slightly to **0.7876**, with less
error at the peaks and more at the troughs. None of the tested versions kept
any of the **12** low quiet windows both steady and close in height.

**Technical calculation.** Fit a shared offset to the 100 Hz XYZ samples from
1, 3 or 7 completed packets using the gravity magnitude from Polar-only setup.
Read the final 120 ms of each packet only for validation. Compare fits with
1, 4 and 12 mg regularization and require the fit to reduce the mean absolute
magnitude error on those last samples by more than 0 or 0.2 mg. Subtract the
sideways part of the offset from the latest packet mean and add the resulting
tilt change to the sideways half correction at 10 Hz. Revise the offset only
when packet motion reaches 2 mg. This holds the correction through steady
inputs. Choose separate full-strength and attenuated settings on 20 earlier
trials and score 24 reserved trials on the original clock before gain.

The seven-packet full correction moved **52 of 52** modified packets closer to
the known angle under a simulated constant shift. With varying local movement, it
moved **58 of 59** farther from the known angle. The late hold error then rose
from **0.104 to 0.541 setup spans**. A better fit to the measured magnitude was
insufficient evidence that the estimate was closer to true tilt. Reproduce
with `uv run analysis/benchmark_local_gravity_center.py`.

**Sources.** [Benchmark implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_local_gravity_center.py) · [STMicroelectronics sphere-fitting application note](https://www.st.com/resource/en/design_tip/dt0059-ellipsoid-or-sphere-fitting-for-sensor-calibration-stmicroelectronics.pdf)

### Can removing native packet spikes steady the Polar waveform?

**Plain language.** A brief jolt can change both the angle Polar measures
and the vibration it uses to adjust that angle. We repaired abrupt jumps
that lasted only one or two of the 100 Hz readings and had nearly identical
readings on either side. In simulation the 20 mg rule repaired all **135
injected outlier samples** and cut the worst late-hold error from **0.551 to
0.021 setup spans**.
It left a sustained false shift at **0.455 spans**. Here mg means one
thousandth of standard gravity.

On 24 reserved trials, r against Vernier changed from **0.77769 to 0.77759**
using the setting chosen on earlier trials. Across all settings, the largest
change in any of the 12 low quiet windows was **0.014 setup spans**. Every
setting passed **0 of 12** windows for both height and steadiness and
followed **2 of 65** uncued pace changes. The spike repair removed a real
failure mode in simulation. The pilot quiet-window errors persisted.

**Technical calculation.** Search within each completed 36-sample XYZ
packet. Test one-sample runs and runs up to two samples long. Replace a run
with the line between its neighbors when all of its samples deviate by at
least 10, 20 or 40 mg in three-dimensional distance and the surrounding
differences stay within half that cutoff. Compare repairing the final
120 ms tilt mean, the 5–30 Hz cross-axis vibration calculation over five
packets, or both. Preserve the existing Polar setup and rest offsets, and
evaluate against Vernier on the original output clock. The two-sample
10 mg setting chosen on 20 earlier trials repaired 211 of 565,668 samples
after setup. Phase locking remained 0.933. The pilots used live Vernier
feedback. Deliberate holds and depth changes with Polar-driven feedback
still need wearer validation.

**Sources.** [Reproduce the repair, pilot comparison and simulation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#repair-brief-xyz-impulses-before-tilt-and-vibration) · [Related work on detecting transient spikes](https://ascelibrary.org/doi/10.1061/%28ASCE%290733-9429%282002%29128%3A1%28117%29) · [Plot the vibration-corrected comparator](../../?plot=control&readout=control_packet_coupling&pilot=1&condition=normal&repeat=5#waveform-comparison)

### How much can timing alone improve Polar agreement?

**Plain language.** We asked how closely the strongest recorded Polar
readout could follow Vernier if we were allowed to choose which earlier
measurement to show, while keeping its original height. Even with the
entire Vernier recording available to make those choices, using heights
seen in the preceding second could reach at most **mean r = 0.878**.
The best fixed delay learned from the other wearer was zero for both
pilots.

**Technical calculation.** On the same interior ticks of the 24 reserved
trials, recorded timing gave r = 0.789. Allowing both past and future
Polar values within one second raised an ordered timing fit to
**r = 0.844**. With the requirement for time to stay in order removed,
the optimistic bound was 0.959. These two fits use Vernier after
recording. The ordered fit used the measured heights directly. Even the
more permissive range could plausibly match height and steadiness in at
most **3 of 12** low, quiet windows. Those windows were uncued rests.
Voluntary holds still need a wearer-directed recording.

**Sources.** [Reproduce the timing and height limits](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-how-much-timing-can-repair-with-fixed-polar-heights) · [See the measured quiet windows in Data Replay](../../?plot=control&quiet=control_packet_coupling&quietZoom=1#quiet-window-replay)

### How much delay can the measured breathing waveform tolerate?

**Plain language.** Give an ideal sensor the same breath heights that
the Vernier belt recorded, then delay them. In the paced trials the
correlation stayed above 0.90 through **600 ms** of delay, but by that
point the peak error was already **0.108 setup spans**. In the two
uncued recordings, the last tested delay at or above 0.90 was
**400 ms**. In a simulated four-second hold, a 500 ms delay caused up
to **0.378 spans** of first-second height error. The held level and a
small further movement were fully visible by the fourth second.

**Technical calculation.** Compare constant delays in 100 ms steps
on the measured belt waveform. Replay an ideal height sensor on the
inferred Polar packet clock with a final 120 ms mean, 10 Hz updates
and a 750 ms sample-age limit. Adding 250 ms of modeled delivery time
gave **r = 0.937** on 24 paced trials and **0.896** in the two final
uncued intervals. Using the last ideal packet sample at that same
delay gave uncued **r = 0.916** and about **81%** of the belt's rise
and fall. In the same paced windows, the recorded Polar
readout gave **r = 0.799**. Advancing it 200 ms in hindsight gave
**0.807**. Letting each trial choose its own shift reached **0.828**.
The best per-recording shifts in the uncued data gave **0.741**.
The packet replay assumes exact height samples. The equipment test
measures actual delay from the device through the display.

**Sources.** [Reproduce the delay and hold checks](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#separate-packet-timing-from-polar-waveform-error-against-vernier) · [Shared-clock equipment protocol](https://github.com/GeorgeFejer91/breathing-polar/blob/main/preregistration/respyra-h10-validation.md#equipment-timing-and-recording)

### Can a short timing correction preserve breath holds?

**Plain language.** A small boost based on recent movement made the
simulated feedback follow fast breaths more closely. Once the sensor
level settled, the correction returned to zero and the display stayed
at the measured height. On the real Polar recordings, the best
corrected version went from **r = 0.778**
to **r = 0.777** against Vernier and recovered the same two uncued pace
changes out of 65. The original readout remains the comparator.

**Technical calculation.** At 10 Hz, add weighted differences from up
to 1.2 seconds of prior measurement. The weights limit overshoot after
an isolated step to 10% or 25% of the step size. The steady gain stays
at one. With modeled packet jitter and no sensor noise, the design with
a 73 ms low-frequency advance raised fast-breathing r from
**0.619 to 0.714**. Phase locking fell from 0.977 to 0.922. It recovered
both 0.06-span adjustments on the
simulated held levels by the fourth second. In the 24 reserved pilot
trials, no tested setting improved r, and no setting passed both height
and motion limits in the 12 low, quiet Vernier windows.

**Sources.** [Reproduce the timing comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-a-timing-advance-that-preserves-held-height) · [Predictive finite-history filters](https://eurasip.org/Proceedings/Eusipco/2002/articles/paper118.pdf)

### Does sideways tilt need different timing from breath height?

**Plain language.** We split Polar tilt into motion along the fitted
breathing direction and motion sideways to it. We changed how the two
parts lined up in time while keeping each part's response magnitude.
In simulation, delaying an early sideways correction by the known
**0.4 s** removed a false movement of **0.260 setup spans** during a hold.

**Technical calculation.** Split the frozen six-tap linear filter into
two perpendicular branches. Its breathing branch already had minimum
delay at the same frequency response magnitude in both wearers. Compare
delays of 0–0.4 s for that branch and 0–0.8 s for the sideways branch.
Also test two finite sideways filters with frequency-dependent delay.
The setting chosen on 20 earlier trials delayed sideways timing by 0.4 s.
On 24 reserved trials, phase locking rose from **0.933 to 0.942** and Vernier
correlation fell from **0.778 to 0.769**. It followed **23 of 51** small
level changes compared with **19 of 51** and increased median quiet
movement from **0.351 to 0.462** setup spans. The frequency-dependent
filter with all nonunit zeros reflected followed **30 of 51** small
changes and reached **r = 0.739**. All settings passed **0 of 12** quiet
windows for both height and steadiness.

**Sources.** [Reproduce the two-axis timing comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-the-timing-of-breathing-and-sideways-tilt) · [Minimum-phase filters and group delay](https://ocw.mit.edu/courses/6-341-discrete-time-signal-processing-fall-2005/resources/lec03/)

### Can measured movement keep the vibration correction out of holds?

**Plain language.** We asked the Polar to use less timing correction when its own tilt stayed still. This let the signal settle exactly at the measured tilt during simulated high and low holds, including a small rise to a new held level. Two of the 12 later low, quiet Vernier windows became steady. Both stayed more than 0.10 setup spans from the belt on average. The vibration correction by itself followed the paced Vernier waveform more closely.

| Polar calculation | Vernier r | Phase locking | Rise / fall gain | Steady low windows | Median quiet width | Uncued pace changes |
|---|---:|---:|---:|---:|---:|---:|
| Current live rest + gain | 0.757 | 0.925 | 0.929 / 0.932 | 0 of 12 | 0.378 | 4 of 48 |
| Latest packet tilt | 0.568 | 0.912 | 0.617 / 0.595 | 2 of 12 | 0.349 | 1 of 48 |
| Vibration-corrected tilt | 0.778 | 0.933 | 0.991 / 1.006 | 0 of 12 | 0.351 | 5 of 48 |
| Attenuate vibration using within-packet motion, 0.01 spans | 0.761 | 0.927 | 0.951 / 0.945 | 0 of 12 | 0.355 | 4 of 48 |
| Refit vibration using within-packet motion, 0.01 spans | 0.760 | 0.923 | 0.958 / 0.950 | 0 of 12 | 0.385 | 4 of 48 |
| Attenuate all timing using both motion checks, 0.03 spans | 0.620 | 0.915 | 0.612 / 0.622 | 2 of 12 | 0.311 | 2 of 48 |

**Technical calculation.** Split each arrived 36-sample H10 packet into three 120 ms blocks. Project the median XYZ of each block onto the fixed setup tilt axis. When both tilt steps have the same direction, take twice the smaller step magnitude as the measured motion. One version also requires agreement with the direction between the latest two packet tilts and takes the smaller of the two motion magnitudes. Use motion divided by motion plus 0.01, 0.03, or 0.06 setup spans as the correction weight. Apply it only to the vibration term, or to the whole difference between the corrected estimate and the latest packet tilt. A third arm fits the six vibration features with this weight included, using the next 0.3 seconds of measured tilt within the two completed setup breaths. Tracking uses only arrived Polar data.

Selection on 20 earlier trials and six earlier quiet windows retained live rest + gain. The table shows comparisons on 24 reserved trials and 12 later four-second windows. A steady window has a 5th-to-95th percentile width of at most 0.10 setup spans. No setting passed both that check and mean absolute height error of at most 0.10 spans in any of the later quiet windows. With the strongest quiet-window setting, peak/trough error was 0.294/0.423 spans. It tracked the direction of 26 of 51 small uncued changes, versus 19 with ungated vibration. In the simulated holds, the latest measured tilt was stable by construction and the timing terms deliberately varied. The all-timing rule reached each commanded hold height within 0.3 simulated seconds and had zero variation in the final second. The archive has no deliberate holds performed while viewing Polar feedback.

**Sources.** [Reproduce the movement and hold benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_vibration_motion.py) · [Respiratory tilt and other motion in chest accelerometry](https://doi.org/10.1088/1361-6579/abf01f)

### Can sideways tilt distinguish a lean from a breath?

**Plain language.** We learned how much sideways tilt normally goes
with each Polar height during setup. The new estimate adjusted for
the sideways motion that departed from that path. In simulation it
brought a high hold back from **1.200 to 1.392** setup spans during an
oblique lean, with a true level of 1.400. A lean along the breathing
path produced the same sensor movement as a breath in that model.

**Technical calculation.** Fit a constant, straight or five-bin
sideways path from two normal setup breaths. Estimate the correction
from Polar relaxation, repeated setup breaths, or both. The selected
setting used five bins with linear extensions and relaxation data.
On 24 reserved trials it reduced peak-height error
from **0.367 to 0.322** spans and reduced waveform correlation from
**0.778 to 0.774**. The highest observed correlation was **0.786**,
with larger peak and trough errors of 0.412 and 0.441 spans. Every
variant passed **0 of 12** low quiet windows for both height and
steadiness. A hindsight fit of the original waveform and the sideways
residual to each trial's Vernier reached mean r of 0.812.

**Sources.** [Reproduce the sideways-tilt comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#correct-sideways-tilt-relative-to-the-setup-breathing-path) · [Chest accelerometry under changing posture](https://doi.org/10.1088/1361-6579/abf01f)

### Does the Polar tilt follow a different path on the rise and fall?

**Plain language.** We let the Polar learn separate sideways positions for
rising and falling breaths. On 24 later trials that raised waveform correlation
with the measured Vernier belt from **0.785 to 0.801**. It also made peak and
trough heights less accurate. Using just the direction-dependent part gave
**0.787**. None of the 38 variants passed any of the **12** low quiet windows
for both height and steadiness.

**Technical calculation.** Project the three Polar accelerometer axes onto the
breathing and sideways directions from the existing setup. At 10 Hz, blend
between the rising and falling paths according to recent measured travel over
0.06, 0.12 or 0.24 setup spans. This blend stays fixed during a steady input.
Estimate the sideways-to-height coupling from earlier Polar rest. Apply the
whole correction or its direction term to the fixed-scale sideways half
correction. The 0.24-span, full-strength setting chosen on the 20 earlier trials
gave phase locking of **0.933**, with rise and fall gains of **0.932 and 0.938**.
Vernier was used for scoring on the original clock before gain.

Fit each of the two setup breaths in turn and check the other. The directional
path reduced sideways prediction error for Pilot 1 and increased it for Pilot 2.
Enabling the correction only when this prediction improved gave later r of
**0.799**. It kept the simulated high and low plateaus steady without interference,
but turned a 0.06-span downward adjustment at the high hold into a small upward
change. Reproduce with `uv run analysis/benchmark_polar_directional_path.py`.

**Sources.** [Benchmark implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_polar_directional_path.py) · [Chest accelerometry under changing posture](https://doi.org/10.1088/1361-6579/abf01f)

### Can Polar solve for breath height and sideways motion together?

**Plain language.** A sideways lean can shift the height the Polar reports and
change which breathing direction it infers. We calculated the breath height and
the lean together. In simulation this recovered both **0.06-span** adjustments
exactly when the setup described the imposed motion. On the 24 reserved pilot
trials, correlation with Vernier stayed at **0.801** compared with the earlier
direction-aware correction. Peak and trough errors fell from **0.426 and 0.474**
to **0.383 and 0.405 setup spans** after fixing the height at the original Polar
rest level. All **12** low quiet windows still missed the combined height and
steadiness requirement.

**Technical calculation.** At 10 Hz let the measured breathing coordinate be
`h = x + w*q` and the measured sideways coordinate be `s = f(x,b) + q`. Here `x`
is breath height, `q` is sideways motion and `w` is the coupling estimated from
early Polar rest. Fit `f(x,b)` as a straight path from the existing three-axis
Polar setup, with an optional offset for the rising or falling direction. Solve
`x - w*f(x,b) = h - w*s` in the same tick, using the last recovered height state
to determine `b`. Compare travel widths of 0.06, 0.12 and 0.24 spans and half or
full correction. The settings chosen on 20 earlier trials used 0.24 spans and
full correction. The optional rest anchor is one constant measured during setup.
Tracking uses Polar alone. The reserved scores use concurrent Vernier before gain.

A wrong motion relationship can leave an apparently steady trace at the wrong
height. Reversing the simulated path inflated both small adjustments to **2.68
times** their true size. In the archived pilots the fitted motion coupling varied
between the two halves of early rest. A controlled posture check with independent
airflow is needed to tell whether this coupling transfers to real voluntary holds.
Reproduce with `uv run analysis/benchmark_polar_inverse_path.py`.

**Sources.** [Benchmark implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_polar_inverse_path.py) · [Earlier direction-aware comparison](#does-the-polar-tilt-follow-a-different-path-on-the-rise-and-fall)

### Would a better sideways calibration close the Vernier gap?

**Plain language.** We compared how much sideways motion appeared to affect
breath height during Polar rest and during two repeated setup breaths. The two
estimates pointed in opposite directions for Pilot 2. Applying only the amount
both estimates supported kept the rise and fall gains close to one, with Vernier
correlation of **0.789**. Using the full rest estimate gave **0.801** with more
height error at the peaks and troughs. None of these versions passed any of
the **12** low quiet windows.

**Technical calculation.** Keep the three-axis Polar setup and the 0.24-span
rising/falling path. Fit the sideways coupling from ten-second rest medians or
one-second medians of differences between the two setup breaths at matched
times. Also fit each rest half separately. When comparing two or three fits,
retain the smallest magnitude with a shared sign and use zero when the signs
disagree. Freeze one coupling and rest anchor before tracking. The strictest rule
had rise and fall gains of **0.986 and 0.994**, compared with **0.940 and 0.946**
from pooled rest. Vernier was used to score 24 reserved trials on their original
clock before gain.

For a hindsight check, test **121** fixed coupling values for each wearer and
choose using the reserved Vernier data. One choice per wearer reached **0.802**.
Choosing again for each trial reached **0.815** overall, with **4 of 24** trials at
or above 0.90. Even choosing separately for each quiet window gave **0 of 12**
passes. This checks how much better a sideways weight could make this particular
model on the recorded data. Reproduce with
`uv run analysis/benchmark_polar_coupling_transfer.py`.

**Sources.** [Benchmark implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_polar_coupling_transfer.py) · [Joint breath-height and motion model](#can-polar-solve-for-breath-height-and-sideways-motion-together)

### Can combining Polar waveforms close the Vernier gap?

**Plain language.** We combined 28 causal Polar waveforms that all use a fixed
height scale. A blend trained on the other pilot reduced peak and trough errors
from **0.353 and 0.307** to **0.330 and 0.293 setup spans**, with essentially the
same correlation (**0.785**). It still missed all **12** low quiet-window
checks. Even choosing a new positive blend after seeing Vernier for each trial
reached only **0.824** across the 24 trials.

**Technical calculation.** At each 10 Hz tick, combine the 26 released
fixed-scale readouts and two research readouts from the joint height experiment.
Freeze the weights using the other wearer's earlier trials. Compare positive
weights fit to height or centered waveform and a signed correction to the
sideways half correction. The signed version keeps weights summing to one and
allows at most 0.25 summed negative weight. It adds no time shift, gain changes
or clipping. Use the same 24 reserved Vernier spans before gain for scoring.

The hindsight calculation projects each centered Vernier trial onto the set of
positive mixtures. Unrestricted subtraction reached **0.936** in hindsight,
with a median sum of absolute weights above **157,000**. Those weights are
sensitive to tiny differences between the computed traces. When fitted on the
other wearer with bounded subtraction, the two settings reached **0.785 and
0.784**. A separate hindsight fit could keep **2 of 12** low quiet windows within
0.10 spans of Vernier on average, with movement of at most 0.10 spans across
all four seconds. These windows needed individually chosen weights. Reproduce
with `uv run analysis/benchmark_polar_waveform_mix.py`.

**Sources.** [Benchmark implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_polar_waveform_mix.py) · [Earlier 16-readout transfer comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_feedback_mix.py)

### Can changing the Polar blend at each tick recover depth and timing?

**Plain language.** We tested a rule that uses the other Polar readouts to temper
unusually large steps in the sideways half correction. On the reserved trials it
kept correlation at **0.785**, retained rise and fall gains of **0.989 and 1.000**,
and increased complete breath matches within one second from **12 to 13 of 85**.
It passed **0 of 12** low quiet windows. Giving all the readouts equal say in
each step made the breaths smaller and lowered correlation to **0.726**.

**Technical calculation.** At 10 Hz, bound the next displayed height by the current
Polar levels and by the smallest and largest changes since the prior
tick. Propose the median change or the baseline change limited by quantiles
across the 26 released fixed-scale readouts. Pull the estimate toward the median
or baseline level in proportion to measured travel, with no pull when all
inputs are stationary. Select settings on 28 earlier trials and score the same
24 reserved trials on the original Vernier clock before gain. The selected
baseline version used a 0.15-span travel constant and 10th–90th percentile
change limits. Quiet-window replay initializes the blend at each slice start.

In hindsight, choosing the available height closest to Vernier at every tick
across 28 readouts reached **0.909**, with rise and fall gains of **0.968 and
0.954**. Choosing by waveform shape alone reached **0.9995** and reproduced
about **48%** of the rise and fall. Both calculations use Vernier at every tick.
They show what the available levels can represent when the correct choice is
known. Reproduce with `uv run analysis/benchmark_polar_change_mix.py`.

**Sources.** [Benchmark implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_polar_change_mix.py) · [Fixed-weight comparison](#can-combining-polar-waveforms-close-the-vernier-gap)

### Can Polar learn which height to trust from another wearer?

**Plain language.** We taught a model to choose among 28 Polar estimates
using one wearer's earlier Vernier recordings. The other wearer used a
Polar-only setup. Across 24 reserved trials, the best learned correlation
was **0.765**, compared with **0.785** for the sideways half correction.
The model with the lowest average height error reduced peak error from
**0.353 to 0.272** setup spans. It reproduced about **74%** of the belt's
rise and fall. Every version passed **0 of 12** four-second low
quiet windows. The pilots were looking at Vernier feedback.

**Technical calculation.** At each 10 Hz tick, use each estimate's
difference from the sideways half correction. The history models add
the baseline and the 10th, 50th, and 90th percentiles of changes over
0.1, 0.3, and 1.0 seconds. Train two ridge models (penalty 20) and an
80-round tree model (at most seven leaves per tree, at least 100 samples
per leaf, L2 penalty 1) to predict the
closest available height to donor Vernier. Use the 12 earlier usable
trials from Pilot 2 to predict Pilot 1 and the eight from Pilot 1 to
predict Pilot 2. Conditions carry equal fit weight. Summarize held-out
scores with equal weight per pilot and condition. The model receives
current and past Polar readings during replay. One tree variant also
limits each output step to the smallest and largest measured Polar
changes. If every input stays exactly still, that estimate stays at its
previous height. The measured range moves with the inputs.

The best learned score for differences between breaths taken to the
same cue was **r = 0.243** after accounting for the small cue differences,
versus **0.233** for the baseline. Its gain for those waveform
differences fell from **0.513 to 0.346**. Fitting a wearer's own earlier
Vernier drove reserved correlation as high as **0.798**, with rise and
fall gains of **0.725 and 0.741**. In the generated high and low holds,
the movement-limited tree gave a worst final-second mean absolute error
below **0.001** spans when readout differences exposed the disturbance.
A shared disturbance raised that error to **0.107** spans.
Reproduce with `uv run analysis/benchmark_polar_envelope_selector.py`.

**Sources.** [Benchmark implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_polar_envelope_selector.py) · [Same-cue comparison method](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_paired_deviations.py) · [Wearer-directed validation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/preregistration/respyra-h10-validation.md#wearer-directed-bio-responsiveness-development-block)

### Can Polar stay close to Vernier without inventing motion?

**Plain language.** At every replay tick, the 28 Polar estimates provide a
range of available heights and a range of observed movement since the last
tick. We used the Vernier recording to find the closest trace that stays
inside both ranges. On 24 reserved trials it reached **r = 0.907** and
**phase locking = 0.971**. Choosing at each tick with only the Vernier
reading at that moment reached **r = 0.903**. A live Polar-only tracker
would have to infer those heights from the strap.

**Technical calculation.** At 10 Hz, require the output level to be
between the lowest and highest Polar estimate and its next step between
the smallest and largest observed increments. These are moving bounds.
When all input levels stay still, the permitted step is exactly zero.
Minimize squared height error on the original Vernier clock before trial
gain, weighting both pilots and all six conditions equally. Separately
maximize positive signed correlation through a positively scaled and
shifted projection. That shape-only result reached **r = 0.997** and
reproduced only **53–54%** of Vernier's rise and fall.

Even with the whole Vernier recording available, only **11 of 24** trials
could reach r ≥ 0.90, match every peak and trough within 0.10 setup spans,
and keep each scored rise and fall between 80% and 120% of the belt's.
Allowing any step size still gave 11 trials. The joint check passed
**1 of 12** trials in Pilot 1 and **10 of 12** in Pilot 2. At 30 of 101
peaks and 37 of 101 troughs, every Polar height was more than 0.10 spans
from Vernier at the belt's turn. The 28 Polar levels supported an
accurate, steady trace in **8 of 12** four-second low quiet
windows in hindsight. The check requires mean height error and the
5th–95th percentile width each to stay within 0.10 spans. A common error
across the generated readouts gave waveform r above **0.999** while
making all **four** simulated held levels fail. Reproduce with
`uv run analysis/benchmark_polar_step_bounds.py`.

**Sources.** [Benchmark implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_polar_step_bounds.py) · [Turn and level tolerances](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_joint_correction.py) · [Clarabel projection solver](https://clarabel.org/stable/python/getting_started_py/)

### Can Polar-only setup improve height without shrinking breaths?

**Plain language.** A fixed height shift from two Polar setup breaths
lowered overall height error from **0.381 to 0.337** setup spans across
24 reserved trials. It kept the size of every movement, and correlation
with Vernier was **0.785**. The fuller range calibration lowered error
to **0.233** spans with a rise and fall about half the size of the belt's.
Every calibration passed **0 of 12** four-second low quiet windows.

**Technical calculation.** Reproject the completed H10 range capture
at 10 Hz with the existing Polar breathing and sideways axes, using
the pause-trained timing weights. Read the 5th and 95th percentiles in
the first, middle and last 15-second blocks of the marked range capture.
Map the median endpoints to the padded display span or use their
separation as gain while keeping the first marked rest height or
setting the normal-breath midpoint to 0.5. Compute that midpoint
from the 10th and 90th percentiles of the completed 20-second normal
setup. Freeze the map immediately after setup. Score the unchanged
Vernier waveform, giving equal weight to pilots and conditions.

Shifting only the midpoint reduced the typical low quiet height error
from **0.350 to 0.215** spans. The quiet movement width stayed **0.351**
spans. Capping the amount of gain reduction at 20% within the normal
range and returning to full gain beyond it produced rise and fall gains
of **0.914 and 0.919**, height error **0.315** spans, and Vernier
correlation **0.783**. At the two recorded setups, the gain from the
independently timed 15-second blocks varied between **0.479 and 1.027**
for Pilot 1 and **0.349 and 0.545** for Pilot 2. The diagnostic using
the exact Vernier calibration times gave height error of **0.750** spans.
Reproduce with `uv run analysis/benchmark_polar_range_transfer.py`.

**Sources.** [Benchmark implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_polar_range_transfer.py) · [Original Polar timing and setup](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_stage_centers.py) · [Vernier calibration reconstruction](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/reconstruct_pilot_feedback.py)

[Plot the fixed midpoint shift with Vernier](../../?readout=control_pose_step_midpoint#waveform-comparison) · [Find it on the standard leaderboard](../../#feedback-benchmark)

### Which Polar setup should we test next?

Keep the fixed midpoint shift from two comfortable normal setup breaths as
the comparison. Its additive shift was −0.102 spans in Pilot 1 and −0.276 in
Pilot 2. Derive a new shift for each mounting and keep the gain of that
shift at one. This improved measured height error while retaining each
movement. A positive fixed gain and offset leave Pearson correlation
unchanged. Raising waveform agreement requires a better estimate of which
strap movements come from breathing. Fitting the sideways interaction from
early rest increased correlation to 0.801 in the [pilot comparison](#would-a-better-sideways-calibration-close-the-vernier-gap).
It also increased peak and trough error and passed zero of 12 low quiet
windows.

The next Polar-only test is a marked posture-and-depth setup. With the strap
in its intended position, repeat comfortable low and high holds and a middle
level. At the low and high levels, record separate small left–right and
forward–back leans while trying to maintain the same breath. Use these
captures to estimate how those two posture movements influence the breath
axis, and test that the correction still preserves a clear low-to-high
change. Collect actual shallow and deeper breaths and separate four-second
holds at both heights. Use a short sequence at a different pace to check
the setup before freezing it. During feedback, use the measured Polar signal,
with linear response beyond the setup anchors and timing set by the
wearer's movements.

Compare repeated captures at the same held level against the separation
between the low and high levels. If that separation is comparable to the
variation between repeats, check strap position and fit before adjusting
gain. Use separate breaths and leans to check the fitted mapping.

The [marked-lean tracker](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#live-setup-with-marked-posture-changes)
offers a separate comparison with a depth check. In simulation, a
depth-dependent posture map reduced high-hold error from 0.665 to 0.015
spans in one modeled case. Low-hold error rose from 0.033 to 0.067 spans.
The simulated sensor driven by measured optical chest motion showed
little benefit from that fit. The
two Polar pilots have no matching low/high lean calibration, so there is
no observed correlation gain for this proposed setup.

Keep a second torso-orientation sensor and an airflow channel for validation,
and compare the resulting waveform with synchronized Vernier on separate
breaths, pace changes and holds. Multi-IMU experiments support separating
whole-body orientation from local chest movement. Their breathing-rate
results are a different endpoint from absolute height or held level.
[Multi-IMU breathing study](https://doi.org/10.1007/s13239-023-00657-3) · [Matched wearer comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/preregistration/respyra-h10-validation.md#wearer-directed-bio-responsiveness-development-block)

### What does the balanced posture setup record?

**Plain language.** The new setup samples forward, back, left and right
leans at comfortable low, middle and high chest levels. A second sweep
checks the three possible mappings with fresh captures. The recorder can
display one mapping and records all fitted alternatives on the same clock.
If the repeated upright levels overlap or the new mapping fails the
repeat check, the tracker defaults to direct Polar tilt.

**Technical calculation.** The first sweep uses only the Polar H10's
three accelerometer axes to fit a direct map, a single posture correction
and a map whose low, middle and high anchors move separately with
sideways tilt. The two corrected maps are eligible for automatic selection
when low, middle and high repeat interquartile ranges remain ordered and
disjoint upright and within each lean, and the worst held lean error drops.
Each repeat-lean error must stay within the direct map's error plus half
the repeat upright interquartile width at that level. Freeze the selected parameters before
tracking. The output extends linearly beyond the breathing anchors and
leaves gaps during stale input. The repeat is a setup check. Separate
wearer-directed attempts establish agreement with Vernier and voluntary
control while viewing Polar feedback.

In the generated depth-dependent lean, the selected map reduced high-hold
error from **0.665 to 0.067** setup spans. Low-hold error rose from
**0.033 to 0.041**. When the simulated lean and breath shared one axis,
the direct map stayed selected. The two archived pilots lack the repeated
marked leans needed to fit this setup. Start the experimental recorder
with `--balanced-posture-setup`.

In a separate generated repeat, a correction reduced the worst hold
error from **0.452 to 0.324** setup spans while putting the high forward-lean
level below the middle level, **0.680 versus 0.700**. The order check kept
direct tilt for that setup.

**Sources.** [Acquisition and recording instructions](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#record-a-balanced-posture-and-depth-setup) · [Fitting and independent repeat check](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_depth_posture.py) · [Simulation and pilot setup audit](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_voluntary_anchors.py)

### Would wider setup leans help during breath holds?

**Plain language.** In simulation, a wider setup helped when the sensor's
posture response kept growing past the original setup leans. When that
response had already leveled off, the standard setup estimated held
levels more accurately. Both setups used the same three comfortable
breathing levels. Only the range of leans changed.

**Technical calculation.** Four generated responses agree inside the
original ±0.030 radian setup range and differ beyond it. A wider setup
reached ±0.066 radians and used a separate repeat to select the mapping.
Over the eight leaned four-second holds in each simulation, its largest
error across scenarios was **0.263 setup spans**, compared with **0.499**
for the standard setup. Half of a spacing-constrained correction beyond
the original range gave **0.260**. Extending the full correction made
results worse when the sensor response leveled off. When posture effects
grew differently by depth, the smallest gain with wider setup was **34%**
of the imposed depth change, even with waveform r = **0.959**.

[Simulation protocol and per-scenario errors](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-a-wider-posture-setup-with-extrapolation)

### Would measuring two lean sizes improve calibration?

**Plain language.** The new setup samples both small and larger leans at
each of the same three breath levels. The tracker estimates the levels
between those measurements. A fresh repeat checks whether the correction
still lets a deeper breath move the signal up. If the measured depth
levels overlap, the tracker can use one of the simpler alternatives.

**Simulation.** With a curved posture effect and added sensor noise, the
worst four-second hold error fell from **0.152 to 0.015** of the calibrated
range. The weakest response captured **97%** of the imposed depth change,
up from **81%** with the earlier wider setup. With higher noise, the measured
depth levels overlapped and the tracker rejected the table. Use
`--two-lean-sizes-setup` to record the four comparisons together. The
archived pilots lack these setup marks.

[Recording instructions and simulation details](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#record-both-small-and-larger-setup-leans)

### Should the wearer stay in the same lean during setup?

**Plain language.** The recorder now asks the wearer to take the low,
middle and high breath measurements in the same lean, with normal
breathing between marks. The setup file records how much the Polar's
sideways angle changed across each group of three.

**Simulation.** With moderate repositioning error, staying in the lean
with some drift reduced the median worst four-second hold error from
**0.286 to 0.156** of the calibrated range. The median weakest depth
response captured **76%** of the imposed change, up from **65%** when
recreating the lean for each mark. With larger forward repositioning,
median hold error stayed at **0.413** and the weakest depth response at
**55%** across all tested capture orders.

[Paired simulation and setup diagnostics](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-how-well-each-setup-lean-was-repeated)

### Can the repeat be shorter?

**Plain language.** With `--stop-failed-repeat`, the recorder starts the
repeat with the larger leans. If those measurements already rule out
every posture correction, it uses direct tilt and saves **12 marks**.
Any correction still in contention gets checked on the smaller leans too.

**Simulation.** The early stop saved those marks in **48 of 120** setups
and selected the same feedback as the full repeat in all 120. Always
skipping the smaller leans missed some errors confined to small leans. It
selected feedback with a worst four-second hold error more than 0.04
setup spans above direct tilt in 48 setups. The simulations compared
choices on the same captured poses. Repeating the test with wearers will
show whether they reproduce those poses in either order.

[Recording option and paired comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#stop-the-repeat-early-when-all-corrections-fail)

### Can each calibration mark be shorter?

**Plain language.** Polar sends its accelerometer samples in batches.
The recorder now remembers the timing of the earlier batches so it can
recognize the first fresh one after you start a mark. Only samples within
the mark count toward calibration.

**Packet timing replay.** Across **166,967** possible starts from the two
pilot exports, a one-second mark received samples from at least two
batches every time with the timing history retained, up from **80.2%**
when the first fresh batch was discarded. At half a second, **98.8%** of
starts had enough samples to fit a level. At one second all starts met
that sample minimum. The timing check establishes sample coverage.
Whether a wearer can hold each level reliably over that shorter window
still needs a separate test.

[Packet timing benchmark and shorter setup option](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-how-short-a-calibration-mark-can-be)

### Which part of a calibration mark should we use?

**Plain language.** With `--quieter-anchor-window`, the Polar recorder
captures the full mark and compares the first and last seconds. It uses
the part with less tilt movement and records which window it picked. The
choice is made once during setup.

**Simulation.** Using the quieter second reduced the median worst
four-second hold error from **0.387 to 0.069** setup spans when motion was
settling at the start of the mark. When motion began late, error fell from
**0.397 to 0.018**. With settled marks both methods gave errors below
0.020. In the archived pilots' 88 quietest rest windows by Vernier, the
first second and the full 1.5 seconds gave Polar tilt directions that
differed by a median **0.127°**. Those were ordinary rests. A wearer
test is needed to compare accuracy during marked setup and later holds.

[Paired duration benchmark and recording option](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#fit-from-the-quieter-part-of-a-calibration-mark)

### Can a quiet calibration mark still be wrong?

**Plain language.** A wearer can shift position and then hold it steady.
The recorder checks whether the mark contains two clearly separated
tilt levels. With `--repeat-shifted-anchors`, it asks for one fresh
capture at the same intended breath level and keeps both records for
review. A wrong position held throughout the mark can look steady to
the sensor.

**Simulation.** The check found **92.5%** of the inserted shifts. When a
mark shifted into a wrong position after starting correctly, a settled
second attempt reduced median worst four-second hold error from **0.498
to 0.029** setup spans. When the mark began at a wrong position and moved
into the intended one, error fell from **0.598 to 0.398**. An offset held
throughout a mark escaped the check.

[Recording instructions and simulated rechecks](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#repeat-a-calibration-mark-after-a-detected-tilt-shift)

### Would repeating the three upright calibration marks help?

The low, middle and high upright marks set the feedback's direction and
height scale. One alternative is to capture each level three times,
returning to the same supported position before each attempt. Keep the
capture whose Polar direction is closest overall to the other two. Use
a separate set of marks to check the fit. The chosen anchors set the
scale, and the feedback can move beyond both ends during breathing.

In 48 simulated setups with occasional upright errors, repeating the
upright marks cut the 90th percentile of the worst four-second hold error
from **0.383 to 0.144** of the calibrated range. It added 12 marks to the
full two-lean-size setup. When every attempt repeated the same wrong
upright posture, the corresponding error rose from **0.574 to 1.463**
on the 47 setups usable by both methods. Check that the wearer returns
to the intended position before each mark.

The comparison uses archived Polar packet timing and generated movement.
The next wearer comparison needs independent Vernier and airflow during
high and low holds and freely chosen changes of depth and pace.

`--repeat-upright-anchors` enables this setup in the live recorder's
two-lean-size mode. The setup file lists the three attempts at each
upright level for fitting and qualification and identifies the six
captures used by the tracker.

A software loopback with generated Polar packets verified the six
capture choices and sustained four-second holds at **1.380** and
**−0.340** on the setup scale.

[Setup procedure and reproducible benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-repeating-just-the-upright-calibration-marks)

### How can we compare the two calibrations in one recording?

With `--compare-upright-anchors`, the tracker runs two separate fits from
the same setup. One uses the first upright attempt at each level. The
other uses the most consistent attempt. Both use the same lean captures
and produce a level from the same Polar samples at each tick.

Record both estimates alongside Vernier and airflow. The scorer compares
waveforms, changes in depth, and held levels against the same independent
belt scale. A separate set of takes with each estimate driving the
display is needed to compare how easily wearers can control the two
versions.

In a software loopback with an angle offset in the first captures, the
first fit read **1.060** and **−0.660** on two four-second holds. The
repeated fit recovered the imposed **1.380** and **−0.340** levels on the
same ticks.

[Same-recording calibration instructions](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-first-attempt-and-repeated-setups-in-one-wearer-take)

### What did the wearer actually see in each calibration take?

The paired-take scorer checks which calibration drove the display in
each recording. It scores matching blocks on the same Vernier scale
using independent reference marks from the earlier take. It reports
the tracker output and the displayed level separately.

In a generated pair, the repeated setup lowered the tracker high-hold
error by **0.20** of the setup range. Both holds hit the display ceiling,
so the wearer-visible error stayed the same.

The same scorer compares the middle-checked and endpoint-checked
nine-mark setups. In generated recordings the fresh endpoint check
reduced high-hold error by **0.20** setup spans in the tracker and by
**0.092** with a compressed display margin. The displayed error stayed
the same with hard clipping. A paired wearer recording is still needed
to measure how people change their breathing with each assignment.

[Instructions for scoring both recorded takes](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#score-two-takes-with-different-displayed-calibrations)

### Can Polar practice give the display more room?

An unscored Polar practice block can set wider fixed display bounds.
The display keeps the same scale during the scored take. It starts to
compress movement farther beyond the setup guides, so the dot can
show more of a deep breath before movement becomes hard to see.

Across the reserved trials, the number of Polar ticks in the
compression margins fell from **456 to 57** in Pilot 1 and from
**29 to 0** in Pilot 2. In the later uncued periods, Pilot 1's median
displayed gain for changes of at least 0.10 spans beyond a setup guide
rose from **0.65 to 0.90**. Fewer later steps fell below one logical
pixel in both pilots. The wider view also brought the setup guides
closer together.

This preserves more of the measured Polar movement. In the later
uncued periods it increased level error against Vernier in both
pilots. The next wearer recording needs to check both display
visibility and agreement with the belt.

[Practice command and archived comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#choose-fixed-display-headroom-from-polar-practice)

### What if a few calibration leans are wrong?

A fit that uses all the marked leans can tolerate an occasional bad
angle. The new comparison keeps the upright marks fixed and fits a
curve through the lean measurements. A separate set of marks still
checks that the low, middle, and high levels stay ordered.

With angle errors in the fitting sweep and a clean check sweep, the
median worst four-second hold error fell from **0.378 to 0.261**
setup spans. Median waveform correlation rose from **0.862 to 0.958**
against imposed simulated movement. With errors in both sweeps,
only one of 48 setups selected the robust fit.

These are simulated movements with the archived Polar packet timing.
The comparison preserves the original table when it already passes
and wins the existing setup check. The wearer test still needs
independently measured Vernier and airflow.

The live tracker now offers `--robust-lean-fallback`. In a generated
OSC loopback it selected that fit after a bad calibration mark. It
tracked four holds beyond the setup limits. It reduced errors on the
two high holds and increased errors on the two low holds. The
recording workflow keeps both the direct and chosen posture estimates
on the same clock for the wearer test.

[Robust fit and repeat-check benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#try-a-robust-fit-when-some-calibration-leans-disagree)

### Can extra calibration marks improve high and low holds?

Start with comfortable low, middle, and high breath levels. Then mark a
little beyond the comfortable low and high levels while upright, leaning
left, and leaning right. Repeat those six marks independently. Polar uses
the upright movement as the scale and checks whether the extra marks help
it recover the same reach from the two leans.

In 48 simulated setups where lean changed the response beyond the
original marks, median low-hold error fell from **0.147 to 0.115** setup
spans and high-hold error fell from **0.085 to 0.045**. The correction
changes how much the output moves past the setup guides. It keeps
responding past the extra marks and keeps its height when tilt is steady.

When simulated breath depth changed with lean in the same way during both
setup sweeps, the repeat check still accepted corrections. Low-hold error
rose from **0.055 to 0.129** spans and high-hold error rose from
**0.068 to 0.125**. Check matched breath depth with Vernier and independent
airflow before adopting this version. The original pilots supply packet
timing for the simulation. The fit itself uses Polar alone.

[Extra-mark benchmark and repeat checks](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-breath-gain-beyond-the-setup-marks)

### Can one breath hold improve the lean calibration?

At a comfortable high or low level, start upright, lean gently to one
side, and return upright during the same four-second hold. Estimate the
upright height at the time of the lean from the two upright readings.
This gives each lean its own comparison, even when the next hold starts
at a different height. Repeat each direction and level to check the fit.

When simulated holds started at different heights, using the same breath
reduced low-hold error from **0.135 to 0.050** setup spans and high-hold
error from **0.120 to 0.071**, compared with fitting separate marks.
When depth changed during the lean and recovered on return, errors
instead reached **0.135** and **0.125** with the same-breath fit.

The two archived pilots provide timing for the simulation. To test the
calibration itself, record Vernier and independent airflow throughout
each maneuver. The fit uses only Polar. The separate signals can check
whether the held breath changed during the lean.

[Same-breath benchmark and procedure](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-a-lean-with-the-upright-readings-in-the-same-breath-hold)

### Can reversing the depth marks separate drift from breathing?

While seated in the intended feedback posture, mark low, middle, and
high, then go back from high through middle to low. Finish with one
more middle mark. A slow tilt drift should build up more between the
two low marks than between the two adjacent high marks. The final
middle reading checks where the fitted drift would place the wearer
at the end of setup.

With slow simulated drift, the checked fit reduced low-hold error from
**0.484 to 0.002** of the setup range and high-hold error from
**0.263 to 0.003**. The final middle reading also helped choose the
first pass when all three levels shifted in the second pass. When only
the second pass's range widened, both middle readings still agreed and
the hold errors were **0.151** at both ends.

The original pilots provided the timing for these simulations. Keep
the fit experimental. A wearer comparison needs synchronized Vernier
and independent airflow across all seven marks and the later holds.

[Reverse-order calibration benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-upright-calibration-marks-in-reverse-order)

### Can fresh low and high marks check breathing depth?

After the two calibration passes, make fresh low and high marks before
the final middle mark. Each fitted scale has to read both ends correctly
to qualify. The fresh marks help choose a scale. Feedback still responds
to deeper breaths beyond the marks.

When a simulated second pass used a wider range, fresh marks matching
the original range cut median hold error at both ends from
**0.151 to 0.002** of the setup range. Fresh marks
that repeated the wider range increased those errors to **0.255** and
**0.254**. When the two fresh marks disagreed about the range, all 48
setups had no qualifying fit.

The original pilots provide timing for this simulation. The fresh marks
check repeatability. A wearer recording with synchronized Vernier and
independent airflow is needed to tell whether the repeated depths were
accurate and whether the feedback follows later holds and depth changes.

The Polar recorder offers the nine-mark setup as `--order-balanced-setup`.
It records both scales on the same ticks so their held heights can be
scored against the same Vernier recording. A failed endpoint check
leaves its trace blank.

[Record both upright calibrations live](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#record-the-upright-range-check-live) · [Upright range check and simulation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-both-ends-of-the-upright-calibration-range)

### Can a longer calibration mark change the scale?

The recorder now gives each repeated mark equal weight. In a controlled
example, moving one extra identical sample per mark from the first pass
to the second moved the high-hold estimate from **1.380 to 1.107** setup
spans. With equal mark weights, both versions read **1.218**. The same
fit still checks the samples within each mark for overlap between levels.

[Equal-weight calibration comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#give-repeated-upright-marks-equal-weight)

### Can Polar correct a posture shift during calibration?

The comparison tests a lasting shift between calibration marks. It
looks for the same change in at least two repeated levels and checks
the result against fresh low, middle, and high marks. The fit is then
held fixed for feedback.

When simulated posture shifted just after both high marks, the
correction reduced four-second high-hold error from **1.230 to 0.002**
of the setup range. A real depth change during calibration produced
the same simulated Polar readings. On that input, both held levels
still had errors of about **0.30** spans even with waveform correlation
of **0.998**.

When the fresh high was too high, the correction picked the wrong
shift time in 46 of 48 setups. The comparison remains experimental.
The wearer session needs simultaneous Vernier and airflow through
the calibration marks as well as the later holds.

[Setup posture-shift benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-for-a-posture-step-between-calibration-marks)

### Can one more breath mark resolve a setup disagreement?

The comparison requests one fresh low or high mark where the possible
fits disagree most. It tries the ordinary calibration again with the
fresh mark. A posture correction also needs the original reading to
agree with the fresh one.

When a simulated high check was too high and the repeat was accurate,
four-second high-hold error fell from **0.307 to 0.002** setup spans.
When the repeat made the same error, the method still chose the wrong
posture correction in **36 of 48** setups. A clean high repeat also
left errors when the low mark still captured the wrong depth. The
retake remains an experimental calibration check.

[Benchmark of one extra breath mark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#repeat-the-endpoint-that-separates-competing-setup-fits)

### Does earlier sideways tilt help correct a shift?

**Plain language.** A sideways movement might register on the Polar before
it shifts the measured breath height. We compared recent sideways readings
with the current one to see if they could help. With a known 0.4 s delay
in simulation, the largest height error fell from **0.350 to 0.014** setup
spans. Both estimates settled at the imposed height of 1.400 spans.

**Technical calculation.** At 10 Hz, add a fixed correction for how far
the sideways residual moved in the last 0.2, 0.4, 0.8 or 1.2 s. Fit it
from Polar relaxation, differences between the two setup breaths, or
both. Use straight and five-bin paths with linear extensions. The
setting chosen on 20 earlier trials used the five-bin path, relaxation
and 0.8 s of history. On 24 reserved trials it reduced median quiet
movement from **0.319 to 0.315** spans and reduced Vernier correlation
from **0.774 to 0.772** against the immediate correction. Both had phase
locking of 0.932. All 24 history settings passed **0 of 12** low quiet
windows for both height and steadiness. A fit with hindsight using all
four delays and each trial's Vernier reached mean r of **0.829**.

**Sources.** [Reproduce the history and hold comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#use-recent-sideways-tilt-to-correct-a-delayed-shift)

### Can a different tilt calculation recover control?

**Plain language.** We tried changing how the Polar setup handles sideways motion, how it learns timing from two breaths, and how much it suppresses small reversals. The curved correction gave nearly the same results as linear tilt. Giving more weight to differences between the setup breaths improved phase locking, but worsened height error and correlation. Suppressing reversals made some later windows quieter at the cost of smaller breaths and a different resting height depending on which way the signal arrived.

| Calculation | Vernier r | Phase locking | Rise / fall gain | Level RMSE (spans) | Also quiet on Polar |
|---|---:|---:|---:|---:|---:|
| Rest-adjusted tilt, paced midpoint | 0.752 | 0.923 | 0.778 / 0.781 | 0.789 | 0 / 12 |
| Curved sideways correction | 0.752 | 0.923 | 0.775 / 0.781 | 0.778 | 0 / 12 |
| Fourfold weight on differences between setup breaths | 0.725 | 0.936 | 0.790 / 0.785 | 0.928 | 0 / 12 |
| Use one setup breath to estimate timing in the other | 0.735 | 0.893 | 0.696 / 0.719 | 0.667 | 0 / 12 |
| Strongest reversal suppression tested | 0.625 | 0.903 | 0.528 / 0.509 | 0.802 | 4 / 12 |

**Technical calculation.** Each comparison used the same 24 reserved paced trials and 12 later low, quiet Vernier windows in the original two wearers. The curved fit keeps a positive forward gain and uses one or two bends in the sideways correction, fixed after setup. Its earlier-data selection chose bends at the two terciles. The timing fits use the history shared across the two paced setup breaths and the differences between them. The third approach keeps a remembered output within a fixed distance of the current level and always passes through a fraction of each change. We compared distances of 0.05, 0.10 and 0.20 setup spans with direct fractions of 25% and 50%. All six reduced development correlation enough to miss the preset criteria. The last row shows the 0.20-span, 25% setting as a sensitivity check. Even on perfectly steady simulated input, this rule can leave two outputs up to 0.30 spans apart at the same final tilt, depending on the direction of approach. None of these alternatives qualified as an improvement for live feedback.

**Sources.** [Curved sideways setup](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_curved_setup.py) · [Timing shared between breaths](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_timing_repeatability.py) · [Reversal suppression and simulated holds](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_tilt_hysteresis.py)

### Can reversing the effect of strap play restore small breaths?

**Plain language.** A strap or mount that gives slightly when movement
changes direction can make small chest movements look smaller. We tested
a correction that boosts those movements while keeping the displayed
height fixed when the input is steady. It recovered a known loss in
simulation. In the pilots it also amplified quiet movement, and no
four-second quiet window met both the height and steadiness limits.

**Technical calculation.** Model the measurement as a mix of direct
height and remembered height within a fixed movement range. Invert that
mix using the current Polar level and the last remembered level. With a
radius of **0.10 setup spans** and **75% direct** transmission, the
inverse gave Vernier correlation of **0.780** on vibration-corrected
tilt and **0.588** on the 120 ms mean across 24 reserved trials. The
corresponding uncorrected values were **0.778** and **0.568**. The first
correction increased median quiet movement from **0.351** to **0.368**
spans. Neither correction recovered additional changes in uncued pace.
On a direct simulated linkage, the correction raised mean absolute
error from **0.013** to **0.031** spans with the imposed noise.

**Sources.** [Reproduce the pilot and simulation comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-whether-correcting-strap-play-restores-small-adjustments) · [Benchmark implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_inverse_play.py) · [Play operators and inversion](https://dml.cz/handle/10338.dmlcz/151937)

### Can the bench distinguish strap play from noisy Polar feedback?

**Plain language.** The bench measures how far the strap moved and how
far the drum actually turned. This lets it test whether a small movement
was lost in the mount before applying a correction to Polar. The fitting
uses the middle position. The high and low movements and the box holds
are checked separately.

**Technical calculation.** Fit a play model to the two middle reversals
using only the synchronized strap and carriage gauges. Freeze the fit
and replay the correction using the recorded Polar signal. In a generated
**3:2** fixture recording, the fit recovered a **0.10 mm** play radius
and **55%** direct motion. All four later reversal gains rose from
**0.719** to **1.000**, and four hold-height errors fell from **0.045 mm**
to below **0.001 mm**. A direct fixture with noisy Polar readings stayed
within the gauge repeat tolerance, so it received no correction. The
physical fixture and wearer-directed validation are still pending.

**Sources.** [Run the bench check](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#check-whether-a-measured-reversal-loss-can-be-corrected) · [Fit and verification details](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-a-strap-play-correction-on-held-out-bench-movements) · [Bench implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/check_back_strap_play.py)

### Can a rotating mount preserve held levels across recline angles?

**Plain language.** A strip that lengthens as the chest expands could turn the Polar so it keeps reporting that position throughout a hold. We simulated the mount using previously recorded chest motion. With the axle tilted 30° away from the across-chest direction, five of eight wearers passed setup at every modeled recline angle. The same geometry followed the rise into a hold and the release with median correlation around 0.97. During irregular breathing, faster delivery helped, but a direct reading of the same strip’s length still reached only 0.683 against the recorded strain belt.

| Modeled body elevation | Wearers passing setup | Later four-second hold windows | r around holds | Held level error | Entry / release gain |
|---|---:|---:|---:|---:|---:|
| 0° (lying flat) | 5 / 8 | 15 | 0.974 | 0.086 | 1.15 / 1.12 |
| 30° | 5 / 8 | 15 | 0.970 | 0.084 | 1.15 / 1.13 |
| 60° | 5 / 8 | 15 | 0.976 | 0.084 | 1.12 / 1.16 |
| 90° (virtual upright) | 5 / 8 | 15 | 0.976 | 0.081 | 1.10 / 1.19 |

**Technical calculation.** Convert longitudinal marker distance to rotation using a 15 mm drum. The 30° axle points partly toward the chest. The setup requires 5° of rotor excursion and at least 0.20 g of gravity in its rotation plane at the fifth percentile of the setup baseline. A perpendicular axle on the outer strip met both requirements in just one of eight wearers when modeled lying flat. For each recording, fix the offset and gain from the first marked high hold and its preceding baseline, or from the first 30 seconds in irregular breathing. Scale the reference separately. Average the most recent 120 ms of simulated whole-mg acceleration and apply a 0.25 s exponential smoother to the level. This uses completed packets, and a steady angle settles to its own level without a decay toward baseline. The hold comparison uses 360 ms packet delivery and separately measured optical markers on the belt. The level error is the mean absolute difference during each four-second held window, in setup spans. Gain of 1 means the movement between levels matches the reference magnitude. Aggregate by median within each wearer, then across wearers.

| Readout of the same strip during irregular breathing | r at 360 ms | r at 100 ms | Phase locking at 100 ms | Peak / trough MAE at 100 ms |
|---|---:|---:|---:|---:|
| 30° axle, virtual upright | 0.551 | 0.611 | 0.624 | 0.386 / 0.520 |
| Perpendicular axle, virtual upright | 0.587 | 0.643 | 0.651 | 0.397 / 0.431 |
| Direct length with the same packet timing | 0.592 | 0.649 | 0.651 | 0.397 / 0.424 |
| Direct length at every display update | 0.683 | 0.683 | 0.647 | 0.377 / 0.433 |

The irregular comparison uses five recordings against a synchronous BIOPAC strain belt. Removing whole-mg rounding changed correlation by less than 0.001 for the two upright rotor configurations shown. Strip travel exceeded the bench design’s illustrative ±7.5 mm range in all five recordings, reaching 13.7 mm from the setup position on the strip shown. The simulation changes the direction of gravity around recorded supine chest motion. It leaves out actual upright chest mechanics, strap play and sensor motion unrelated to gravity. The holds are at a raised chest level in the archive. A physical Polar–Vernier recording is still required to check both high and low holds and wearer control of freely chosen depth and pace.

**Sources.** [Reproduce the rotating mount and packet-timing comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_linkage_axis.py) · [Optical chest recordings and marker layout](https://doi.org/10.1038/sdata.2017.52) · [Linkage bench design](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench)

### Does combining two strips capture more of each breath?

**Plain language.** A chest can expand sideways as well as lengthwise. We simulated using both movements to turn one Polar pod. With the strip locations fixed, the simulated readout reached median **r = 0.814** during ordinary breathing across 16 recordings from five other wearers. After exercise, three of four recordings from the geometry development group reached 0.90. The median was **0.909**, and the fourth recording reached **0.128**. Both comparisons use a recorded BIOPAC strain belt. The two-strip design improved waveform and height agreement during ordinary and post-exercise breathing, while the lengthwise strip tracked transitions around holds more closely.

| Breathing recordings with both setups accepted | Wearers / windows | One-strip r | Two-strip r | Two-strip phase locking | Two-strip level RMSE |
|---|---:|---:|---:|---:|---:|
| Irregular breathing | 4 / 4 | 0.633 | 0.694 | 0.681 | 0.526 |
| Ordinary breathing, other wearers | 3 / 9 | 0.204 | 0.796 | 0.935 | 0.412 |
| After exercise | 4 / 4 | 0.833 | 0.909 | 0.935 | 0.180 |
| Around four-second high holds | 4 / 12 | 0.967 | 0.928 | — | — |

**Technical calculation.** Average the change in length across the third marker row and along the second marker column, counting from the head and from the side used in the original strip comparison. Drive the same modeled 15 mm drum with its axle at 30°. This table uses the newest sample in each simulated 100 ms packet and a causal 0.25 s smoother. Require at least 5° of observed rotor excursion in setup. Fit scale only during the first 30 s of the breathing records or from the first marked high hold and its preceding baseline. The references use their own scales and never enter tracking. Score BIOPAC strain during breathing and separate optical belt-marker height around holds. Table results compare identical recordings that met setup requirements for both readouts. Level and drift errors are in setup spans.

Among 28 candidate paths evaluated on five irregular recordings, direct optical length for the selected pair reached **r = 0.731**, versus **0.683** for the lengthwise strip. Selecting the path using other wearers for each irregular test gave **r = 0.706** for direct length in all five and **0.681** for the rotor in the four who passed setup. Effective drum travel exceeded 7.5 mm in one of five irregular recordings with the pair and in all five with the lengthwise strip.

On the 12 matched hold windows the two-strip readout reduced median held height error from **0.098 to 0.093** setup spans, while drift error rose from **0.026 to 0.068** and release gain increased from **1.29 to 1.35**. The simulation uses previously recorded supine motion and whole-mg rounding, with no mechanical slack or actual H10 packet noise. Testing a real mount with high and low holds and wearer-selected breathing depth still requires Polar-driven feedback recorded alongside Vernier.

The bench design combines the two strip movements with a moving pulley. Two gauges measure the inputs so we can compute their average. A third gauge measures the carriage that drives the H10. This can check whether either input controls the output, whether held levels drift, and whether trading motion between inputs at the same measured average produces a false breath. During movements of varying depth and pace, the bench scorer measures waveform agreement, rise and fall gains, and cycle timing through the pulley and through the H10. Artificial delay and loss of depth in synthetic XDF appeared at the stage where they were introduced. The printable carriage and sheave align with the wide drum and support **40 mm** of modeled carriage travel. The CAD sweep includes equal and opposite input motion with the carriage staying still. The bench instructions give the stage positions for **2:1, 3:1 and 4:1** reductions and for the fixed 25% chest and 75% waist combination. The assembled rig still needs to be measured. [Download the carriage and sheave](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#build-the-moving-carriage)

The bench program now repeats **18 small reversals** and **four box cycles** at each selected reduction. It checks the movement that the gauges actually recorded before assigning a reversal score. For each of the **eight box holds**, it measures the held height and how much the output moves over the recorded interval. In synthetic XDF, the report recovered a known response of 60% of the input movement at the Polar even when waveform correlation exceeded 0.99. [Run the bench program](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#run-the-same-motion-program-at-each-ratio)

The serial bridge records the three independent gauges as one LSL sample and keeps each request's timing bounds in a separate audit log. With a 10 ms round-trip limit, a fresh measurement taken within the request window has at most 5 ms of timestamp uncertainty on the bridge clock. A local loopback confirmed the sample times stayed within the logged bounds when replies were delayed or missing. The assembled rig and its physical gauges still need qualification. [Record the three displacement gauges](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#record-the-three-displacement-gauges)

**Sources.** [Reproduce the two-strip and matched-window comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_combined_linkage.py) · [Optical recordings and belt channel](https://pmc.ncbi.nlm.nih.gov/articles/PMC5404625/) · [Bench scoring instructions](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#score-the-combined-strip-bench)

### Do upper and lower expansion paths preserve held height?

**Plain language.** A single lengthwise strip preserved held height more
often in these recordings. On the same later holds, it passed **5 of 9** late high and low
windows. The blend with 25% upper and 75% lower movement passed **2 of 9**.
A blend weighted toward the upper strip reached correlation **r = 0.982**
on its smaller matched sample and missed all three late low heights.

**Technical calculation.** Average pairs of upper and lower crosswise
surface paths from the recorded chest markers. Run each blend through the
same modeled 15 mm rotor as the single lengthwise path, with 180 ms packet
delivery. Test the final four seconds ending 1.5 s before release against
separate optical belt markers. A pass requires the level error and movement
range each to be within 0.10 setup spans. In five irregular recordings,
the single strip and 25% upper blend reached **r = 0.601** and **0.593**
against BIOPAC strain. These measurements cover local surface paths and
deliberate holds with a simulated Polar readout.

**Sources.** [Reproduce the regional hold comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-upper-and-lower-expansion-paths-during-recorded-holds) · [Study and recordings](https://doi.org/10.1038/sdata.2017.52)

### What limits the lengthwise strip during irregular breathing?

**Plain language.** Stabilizing the modeled mount raised correlation with
electrical belt strain from **0.601 to 0.657** in five irregular recordings.
It recovered **12 of 61** changes in pace. The stabilized readout gave
slightly too much movement for shallow breaths and about half the rise and
fall of deeper breaths. The same readout reached **r = 0.873** against
optical markers on the belt. The two references agreed at **r = 0.465**.

**Technical calculation.** Freeze each channel's scale in the first 30 s.
Compare a rotor that follows the measured local support angle with a rotor
whose support angle stays at its setup value. On the electrical strain
reference, median rise and fall gains were **1.077 / 1.197** below half a
setup span and **0.535 / 0.545** for deeper cycles. Even the immediate strip
length with the best retrospective increasing level map and a constant
shift of up to 0.6 s gave a median electrical strain **r = 0.735**. That is
a diagnostic bound for this strip and these recordings. The optical markers
and electrical belt capture different aspects of movement. Live Polar
agreement with Vernier remains to be measured.

**Sources.** [Reproduce the irregular breathing comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-what-limits-the-lengthwise-strip-during-irregular-breathing) · [Study and recordings](https://doi.org/10.1038/sdata.2017.52)

### Can a chest-and-waist linkage preserve breath depth?

**Plain language.** Combining movement around the chest and waist followed changes in breathing depth more closely than the chest alone. In a separate human archive with measured airflow, giving the waist three times the influence of the chest kept median within-breath correlation above **0.90** in normal, deep and fast breathing. The combination increased its output for all 18 held-out subjects whose measured breath volume increased in the deep-breathing trial. It recovered a median **94%** of their depth change. Chest alone recovered **156%** and waist alone **78%**.

| Displacement on held-out recordings | Normal r | Deep r | Fast r |
|---|---:|---:|---:|
| Chest tape alone | 0.896 | 0.951 | 0.807 |
| Waist tape alone | 0.968 | 0.946 | 0.872 |
| Equal chest and waist | 0.946 | 0.967 | 0.929 |
| 25% chest, 75% waist | 0.954 | 0.966 | 0.904 |

**Technical calculation.** Use two circumference tapes and the airflow recorded during separate tests at zero set pressure. Choose the fixed transmission ratio on ten subjects and test it on twenty others. Set separate motion and reference scales from the initial 20 seconds of normal breathing. Integrate airflow within each complete breath and compare waveforms on the recorded clock. Measure excursion by how far the output moves between the reference breath onset and peak, and from peak to the next onset. The values above are medians across subjects of signed within-breath correlations.

Using the reported 15 mm rotor and the current fixture's 15 mm range, a fourfold reduction gave at least 5° of setup motion and enough travel for the central 90% of the movement in all three trials for **15 of 20** held-out subjects. In that subset a modeled rotor delivered every **100 ms** kept correlation at **0.948** for normal breathing and **0.965** for deep breathing, with deep rise and fall gains of **0.93** and **0.92**. At the pilot's modeled **360 ms** delivery, those correlations were **0.894** and **0.915**. Fast breathing fell from **0.867** at 100 ms to **0.193** at 360 ms. At 100 ms, peak-based phase locking was **0.995** for normal breathing and **0.996** for deep breathing, with a median deep-breath peak delay of **0.33 seconds**. The archive used encoder tapes and airflow. The rotor and delivery timing were simulated. Testing the attachment, verifying high and low holds, and comparing against Vernier require physical recordings.

**Sources.** [Original circumference and airflow recordings](https://doi.org/10.13026/25q9-y416) · [Reproduce the linkage and packet comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_circumference_linkage.py)

### Does the chest-and-waist weighting transfer to a second archive?

**Plain language.** Combining chest and waist movement continued to
follow breathing in a separate set of recordings. With the original
25% chest and 75% waist weights, measured tape motion reached median
**r = 0.919** against airflow-derived volume. The simulated H10 drum
reached **r = 0.907** in the eligible recordings that fit its range.
On the setup-normalized scale, its rises reproduced 69% of the
measured rise, and its falls reproduced 126% of the measured fall.
The waveform agreement leaves a substantial height error to resolve.

| Input to the comparison | People scored against airflow | Airflow-derived volume r | Peak phase locking | Rise / fall gain |
|---|---:|---:|---:|---:|
| Waist tape alone | 46 | 0.879 | 0.987 | 0.693 / 1.302 |
| 25% chest, 75% waist | 46 | 0.919 | 0.993 | 0.742 / 1.393 |
| Equal chest and waist weights | 46 | 0.919 | 0.993 | 0.754 / 1.363 |
| Chest tape alone | 45 | 0.882 | 0.992 | 0.674 / 1.222 |
| Simulated H10 drum, 25% chest and 75% waist | 36 | 0.907 | 0.991 | 0.689 / 1.263 |

**Technical calculation.** Screen the first minute of 80 seated
recordings with no CPAP pressure support. The mask and short expiratory
occlusions were part of the recording protocol. Fix scales in seconds
2–20 and evaluate complete qualifying breaths in seconds 20–55. On
the 46 recordings with sufficient airflow-defined breaths, the
fixed weighting reached r ≥ 0.90 in 27. The 40 mm model with
100 ms packets and 0.10 mm of lost motion gave a visible setup and
fit all observed movement in 66 of 80 recordings. Twenty of the 36
scored modeled recordings reached r ≥ 0.90. Their raw weighted
tape r was 0.919 on the same recordings. The median peak delay shifted
from near zero on the weighted tape to 0.178 s for the model.

Across 74 recordings with usable electrical impedance tomography
(EIT) aeration, whole-window r was 0.899 for the original weighting
and 0.911 for equal weights on the published alignment. Both exceeded
waist alone when shifting that alignment by ±0.25 s. These results
measure tape motion and a simulated linkage against airflow and
aeration. The archive has no Polar or Vernier recordings and no
deliberate four-second holds.

**Sources.** [Reproduce the transfer and amplitude scoring](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#transfer-the-chest-and-waist-drive-to-a-separate-respiratory-archive) · [PhysioNet expiratory occlusion archive](https://doi.org/10.13026/d767-e709)

### Does the mount preserve the level between breaths?

**Plain language.** A trace can follow individual breaths while missing a
lasting change in their starting height. We compared chest and waist movement
with measured lung aeration as breathing continued under changing mask
pressure. In the simulated Polar mount, giving the chest and waist equal
weight reduced error in that lasting height change from **0.333 to 0.155 setup
spans**. Within-breath correlation rose from **0.892 to 0.902**. With the
equal-weight mount fixed at 2:1, it reached **0.914**. The output still
recovered only about two-thirds of each breath's rise and fall.

**Technical calculation.** Qualify 20-second windows from the recorded mask
pressure. Compare the median level at the aeration troughs with each
wearer's unpressurized baseline. Use one fixed gain and center from early
motion. On 216 matched windows and 813 breaths from 13 reserved wearers,
the 180 ms model with equal weights gave **0.978 peak phase locking** and
rise/fall gains of **0.665 / 0.664**. Estimating areas from circumference
gave similar performance. In a separate simulated four-second step test,
with 0.10 mm of drum play, a 2:1 gear kept **58%** of the smaller outer
reversal, versus **12%** at 4:1. Both gears held their settled height. The
correlation here is against lung aeration using recorded tape motion and
simulated hardware. The wearer test uses actual Polar feedback with
independent Vernier and airflow.

**Sources.** [Reproduce the level and waveform comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-the-level-between-breaths-as-pressure-changes) · [Pressure, tape, and aeration archive](https://doi.org/10.13026/d767-e709)

### Can more gain restore breath depth without shifting the held level?

**Plain language.** We tested giving small movements a bigger
response. A fixed center always displayed the same height for a
given input. A center that moved with the signal also stayed steady
on a hold, but could display different heights for the same input
depending on whether the wearer approached it from above or below.

**Technical calculation.** In the equal chest-and-waist virtual
mount with 2:1 reduction, keep the normal setup zero and use
positive inner and outer gains. On 813 breaths from 13 reserved
wearers, the selected moving-center map reached within-breath
correlation **0.942** with aeration and whole-window correlation
**0.871**. The original fixed gain gave **0.914** and **0.841**.
The moving-center map increased sustained height error from
**0.157 to 0.324 setup spans**. It also allowed two steady
outputs **0.375 spans** apart at the same simulated input.
At the original gain, hypothetical **10 ms** delivery brought
within-breath correlation to **0.954** and whole-window
correlation to **0.860**. It recovered about 70% of rise and fall
height. Even a hindsight static increasing curve fit to the
10 ms output reached a median of **0.870**. A separate hindsight
fit of independent chest and waist gains to the raw tapes reached
**0.892**. The reference was measured aeration during continued
breathing under mask pressure.

**Sources.** [Reproduce the gain and delivery comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#amplify-small-mount-movements-while-preserving-held-levels) · [Pressure, tape, and aeration archive](https://doi.org/10.13026/d767-e709)

### Does reading chest and waist motion separately preserve breath height?

**Plain language.** Keeping the two movements separate let each
independently move the feedback up or down. When both readings stayed
steady, the feedback held its height. In simulation, a separate readout
for each tape improved agreement over the full recording windows, but
it captured only about half the height of each rise and fall.

**Technical calculation.** Compare a single equal-weight virtual mount
with two independent virtual 2:1 rotors releasing readings every
180 ms. Scale each input from its own simulated motion in seconds 2–20.
Fit the positive weights on development wearers, then use current
rotor readings alone with frozen weights. Across 13 reserved wearers,
the best two-rotor median whole-window correlation was **0.863** versus
**0.841** for the single mount. Peak phase locking was **0.982** and **0.981**. The
two-rotor rise and fall gains were **0.491 / 0.491** on a scale where 1
matches the reference. Its gain for sustained level changes was
**0.990**. A fixed multiplier still left about **34%** error on the
most under- and overestimated median gains. Development scoring selected
the equal-weight mount. The recorded reference was measured aeration
during pressure changes. The two rotors and four-second holds were
simulated, and the physical Polar–Vernier test with wearer-directed
feedback remains pending.

**Sources.** [Reproduce the separate chest and waist comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#keep-chest-and-waist-motion-separate-through-the-feedback-calculation) · [Pressure, tape, and aeration archive](https://doi.org/10.13026/d767-e709)

### Can setup motion choose how much chest and waist movement to use?

**Plain language.** We tested whether a short period of normal breathing
could tell us how heavily to weight the chest and waist. Balancing the
two tapes improved agreement with airflow for fast breathing from
**r = 0.904 to 0.938**. It also exaggerated the change from normal to
deep breathing, reproducing 131% of the depth increase versus 94%
with fixed weights. In the 180 ms drum simulation, fast-breath agreement
fell from **0.663 to 0.551** with full balancing. Moving halfway toward
balance brought the simulated deep-breath change to 101% of the reference,
while fast-breath agreement fell to 0.622. The fixed weights remain the
first comparison for the physical fixture.

**Technical calculation.** Set the weights once from 20 s of normal
tape motion or from seconds 2–20 in the separate archive. Use the ratio
of waist range to combined range for the chest fraction. Compare full and
halfway adjustment with fixed 25% and 50% chest weights and a short
breath-variability rule. The variability rule qualified in 2 of 20 and
17 of 80 setup records. Score signed correlation within breaths, depth
gain, rise and fall gain, and peak phase locking on matching recordings.
At a simulated 10 ms delivery interval, fixed and halfway weights reached
fast-breath r of **0.912 and 0.931**. Their rise/fall gains were
**0.528 / 0.530** and **0.446 / 0.451**. The weight stays fixed through
tracking. If both tape levels stay steady, so does their weighted value.
The software scale extends beyond the setup range. These were tape
recordings and simulated H10 delivery. Paired Polar and Vernier recordings
during wearer-controlled feedback are still needed to verify peak and
trough heights and deliberate holds.

**Sources.** [Reproduce the setup-weight comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#set-chest-and-waist-weights-from-setup-motion-alone) · [Depth and pace recordings](https://doi.org/10.13026/25q9-y416) · [Transfer recordings](https://doi.org/10.13026/d767-e709) · [Natural-breathing calibration](https://doi.org/10.1152/jappl.1989.66.1.410)

### Where does the fast-breath amplitude go?

**Plain language.** Much of the missing movement is already absent from
the chest-and-waist tapes. Even using their largest swing anywhere in
each fast breath, they captured only **61–64%** of the change measured
by airflow after normal-breath setup. Faster simulated updates recovered
some timing. One constant gain could bring the median rise and fall for
normal, deep and fast breathing within 20% of the reference in only
**4 of 18** wearers with all three styles, even with hindsight.

**Technical calculation.** Use the same airflow-defined cycles across
readouts for 20 reserved wearers with the fixed 25% chest and 75% waist
weights. An alternative scale based on complete setup breaths gave
fast rise/fall gains of **0.463 / 0.427** from raw tape. With 0.10 mm of
modeled drum play and 180 ms packets, projecting 90 ms forward from the
latest packet raised fast-breath r from **0.635 to 0.787** and rise/fall
gain from 0.312 / 0.281 to 0.685 / 0.630. Peak phase locking fell from
**0.910 to 0.852**. The forecast returns to the measured level once the
packet contains steady values and the scale stays fixed after setup.
These are airflow and simulated feedback results. A paired wearer test
is needed to measure the heights and holds against the Vernier belt.

**Sources.** [Reproduce the amplitude and scale comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#locate-fast-breath-amplitude-loss-before-feedback) · [PhysioNet depth and pace dataset](https://doi.org/10.13026/25q9-y416) · [Study's measurement protocol](https://doi.org/10.1038/s41597-023-02326-5)

### Where does the difference between rise and fall gain come from?

**Plain language.** On the same 164 breathing cycles, the airflow-derived
volume fell about half as far as it rose. The separate aeration signal
returned almost to its starting level. Scoring the modeled H10 linkage
against aeration gave **78% of the rise and 76% of the fall**. Both
movements were too small, but the large difference between rise and
fall gains depended on the reference.

| Simulated H10 readout | Airflow volume r | Aeration r | Aeration rise / fall gain |
|---|---:|---:|---:|
| 100 ms packets, latest sample | 0.910 | 0.927 | 0.783 / 0.759 |
| 100 ms packets, lead only on consistent movement | 0.909 | 0.929 | 0.783 / 0.741 |
| 360 ms packets, latest sample | 0.862 | 0.835 | 0.761 / 0.749 |
| 360 ms packets, linear lead | 0.885 | 0.899 | 0.769 / 0.769 |

**Technical calculation.** In 29 recordings with both references, pair
complete airflow and aeration cycles whose intervals overlap by at least
65% of their union. The median fall-to-rise ratio was 0.503 for
flow-derived volume and 1.000 for aeration. The table scores each
reference on its own complete cycles on the published alignment. An
additional check shifts aeration by ±0.25 s. This measures a disagreement
between the references and leaves its cause open.

Use the same simulated 40 mm linkage and setup for the timing comparison.
The lead predicts a half-packet ahead from samples inside the latest
complete packet. To test amplitude separately, fit a single positive gain
from aeration in seven development recordings. On 22 reserved
recordings, the gain of 1.632 changed the typical aeration rise and fall
gains from 0.787/0.787 to 1.284/1.285. This gain overshot on transfer.
The archive provides tape and reference recordings for simulation. The
real-time H10 target is still evaluated against Vernier in new wearer trials.

**Sources.** [Reproduce the timing and amplitude comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#separate-linkage-amplitude-from-reference-disagreement) · [PhysioNet expiratory occlusion archive](https://doi.org/10.13026/d767-e709)

### How does the bench combine the two tapes mechanically?

**Plain language.** Two printable drums turn pulls on the chest and
waist tapes into movement at the averaging pulley. A 16 mm pull at
the chest should move the pulley 1 mm at the 4:1 setting. The same
pull at the waist should move it 3 mm. The three preset pairs use
different drum sizes and leave the ratio fixed during feedback.
Five gauges can check where a small movement is lost. Two measure the
original tape pulls, two measure the capstan outputs and one measures
the final carriage. The H10 records its own readout alongside them.

**Technical calculation.** Both capstans have a 72 mm input pitch
radius. Their output radii are 9 and 27 mm at 4:1. The existing
pulley averages the output travel. The cord paths provide clearance
for up to ±110 mm on each input, subject to the separate ±20 mm
carriage travel. The CAD checks test this geometry. The printed
parts and their friction, tension, and usable travel still need
bench measurements before any wearer test. The scorer compares the
travel predicted from the measured tape pulls with each stage's
measured travel. It reports signed reversal gain and the difference
between predicted and measured drift during marked holds. In a
synthetic XDF, it measured 60% of the expected chest capstan movement
and full transfer from the stage mean to the carriage.

**Sources.** [Assembly dimensions and printable parts](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#convert-raw-tape-motion-before-the-averaging-pulley) · [Reproduce the geometry checks](https://github.com/GeorgeFejer91/breathing-polar/blob/main/experiment/polar-linkage-bench/check_tape_reducer.py) · [Record and score the five gauges](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#record-the-raw-tape-inputs-with-the-three-displacement-gauges)

### How can the bench test equal chest and waist motion?

**Plain language.** The equal-weight 2:1 setup uses two identical capstans
so a millimeter of chest pull and a millimeter of waist pull count equally.
The test checks small changes on each tape separately and with both tapes
together. It also checks four-second holds near both ends of travel, where
a loose part can have more effect on the movement that reaches the display.

**Technical calculation.** Both output grooves have a 36 mm pitch radius.
An outward 0.96 mm pull on one tape or 0.48 mm on each gives the same nominal
0.24 mm carriage step. The exported plan includes raw and post-capstan
commands. The scorer uses the recorded tape and carriage gauges to measure
actual gain and timing. A generated XDF with 0.05 mm lost in each tape feed
and 0.03 mm at the carriage recovered 0.370 mm of the 0.48 mm input with
both tapes moving and 0.395 mm with one moving. It verified all 18
reversals and eight outer holds. With an intentionally unequal simulated
pair, all six cancellation controls produced spurious Polar movement.
Physical measurements of the printed assembly and wearer validation remain
open.

**Sources.** [Assembly and plan commands](https://github.com/GeorgeFejer91/breathing-polar/blob/main/experiment/polar-linkage-bench/README.md#set-up-equal-chest-and-waist-input-at-21) · [Gauge and XDF checks](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-the-equal-weight-21-capstans-on-the-same-gauges)

### Can a spring let Polar measure strap tension?

**Plain language.** A strap can pull on a spring and turn the Polar H10
as its tension changes. The H10 reads that angle. Known loads set the
scale, and steady tension can stay at the same height. A virtual
fixture tracked archived belt tension with median **r = 0.984** at
200 Hz. Those same recorded forces drove the simulation. The result
measures how the fixture transfers a known load. Agreement between
separately worn straps still needs a recording.

**Technical calculation.** Model a **0.6 N/mm** spring and a **15 mm**
drum with a **10 N** neutral load. Set the scale from independent loads
of **7.6, 10.0, and 12.4 N**. Replay 36-sample H10 packets and use
the latest 30 ms of each packet. With the support fixed and 0.03 mm
of modeled play, the output recovered about **93%** of both 0.20 N
reversals near the low and high holds. At 0.10 mm of play it recovered
about **72%**. When the mount tilted two degrees during a steady load,
the final height error reached **0.360 N** and the next small increase
appeared as a decrease. The bench test checks load, reversal, and
support angle independently before any wearer test.

**Sources.** [Vernier's strap tension measurement](https://www.vernier.com/manuals/gdx-rb/) · [Reproduce the spring comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#replay-recorded-strap-tension-through-a-polar-rotor) · [Bench setup and known-load check](https://github.com/GeorgeFejer91/breathing-polar/blob/main/experiment/polar-linkage-bench/README.md#bench-test-strap-tension-with-a-return-spring)

### Can a weighted pivot preserve small tension changes?

**Plain language.** A weighted pivot lets the Polar mount hang more
nearly upright as the body moves. I tested it using recorded torso
motion and a simulated **0.20 N** change in strap tension. With the
cable forces balanced, the weighted pivot preserved **213 of 223**
high-tension changes and their matched holds. A small imbalance
reduced that to **139 of 223**, even though **218 of 223** fixed-load
controls still passed. A quiet display can therefore miss a real
change. A simulated fixed stand passed every check at both loads.

**Technical calculation.** Use four-second motion intervals from
13 reserved participants. Apply measured roll and estimated lateral
acceleration to the 0.6 N/mm spring and 15 mm rotor model. Impose
paired fixed loads and half-second reversals at 1 and 19 N. Read the
latest 30 ms of each 200 Hz Polar packet. With the center of mass
50 mm below the pivot, compare a balanced cable with residual
torque equal to tension times an effective 5 μm moment arm. Score
height, steadiness, direction, size, and response time. Earlier
motion records selected damping of 0.35. At a smaller 2.5 μm
imbalance, that setting passed **198 of 223** high-load pairs.
The motion was recorded. The loads, support, and H10 were modeled.

**Sources.** [Original torso-motion recordings](https://doi.org/10.17866/rd.salford.32587968.v3) · [Reproduce the tension and movement comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-tension-reversals-during-recorded-torso-motion) · [Bench check for the cable and pivot](https://github.com/GeorgeFejer91/breathing-polar/blob/main/experiment/polar-linkage-bench/README.md#check-cable-routing-under-low-and-high-tension)

### Can cable friction hide a small breath change?

**Plain language.** A cable can move freely during a large breath and
stick when the wearer makes a small adjustment. In the fixed-stand
simulation, the cable fully absorbed a **0.20 N** change at high
tension while the broader waveform still matched its input at
**median r = 0.982**. I added two bench measurements, one where
the strap pulls and one where the cable turns the Polar drum, so
we can tell where a real change is lost.

**Technical calculation.** Set the force range on either side of
the cable from the capstan model, using friction times total bend
angle. The transmitted force stays where it was until one of these
bounds moves past it. At a modeled friction-by-bend product of
0.01, the 19 N downward reversal delivered zero change at the
drum. Straightening the modeled path at fixed 19 N produced a
**0.170 N** step at the drum. For the waveform comparison, the
same 24 archived Vernier loads drove and scored a virtual 200 Hz
Polar. The bench scorer now uses independent input and drum force
measurements on the recorded clock alongside emitted Polar levels.

**Sources.** [Bowden cable force measurements](https://doi.org/10.1155/2022/5552166) · [Reproduce the cable transfer test](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#measure-force-on-both-sides-of-the-polar-cable) · [Record the two bench gauges](https://github.com/GeorgeFejer91/breathing-polar/blob/main/experiment/polar-linkage-bench/README.md#record-both-ends-of-the-tension-cable)

### Can archived radar independently verify Vernier holds?

**Plain language.** A public archive pairs contactless chest-motion radar
with Vernier belt force. We checked whether the radar could show how much
the chest moved and whether it stayed steady at the top and bottom of a
breath. We found two identical force files under different pair labels
and excluded both. Only three of the 18 remaining force traces contained
a four-second low plateau, and none contained a high plateau. These were
steady belt readings. The release provides no airflow labels to show
whether the wearers held their breath.

**Technical calculation.** Use the first 30 seconds of each 20 Hz radar
recording to select range and angle. Read phase directly, with a fixed
center fitted during setup, or by accumulating phase changes. Follow the
release's final-180-second Vernier crop. As a sensitivity check, use
40–84 seconds to fit sign and a clock shift up to ±8 seconds, then score
94–170 seconds against raw force. Across the three readouts, median
signed correlation was **0.092–0.110** and median phase locking was
**0.239–0.276**. Each readout reached 0.90 in **0 of 18** assigned
comparisons, and each met the combined peak, trough and excursion criteria
in **0 of 18**. The opposite-side controls produced similar correlations.
These scores depend on inferred alignment and participant assignment.
The physical Polar comparison still needs concurrent Vernier and
independent airflow on a verified clock.

**Sources.** [Radar and Vernier archive, version 2](https://doi.org/10.6084/m9.figshare.33286755.v2) · [Reproduce the comparison and force audit](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#audit-paired-radar-and-vernier-force-recordings)

### How much looseness can hide a small breath adjustment?

**Plain language.** When breathing changes direction, a loose part can move
before it pulls the next part. At 4:1 reduction, **0.10 mm** of play at the
carriage cut a simulated **0.48 mm** adjustment to as little as **0.057 mm**
even with tight tape feeds. With **0.05 mm** of play at each feed and
**0.03 mm** at the carriage, at least **0.306 mm** reached the readout.
All 18 tests with both tapes moving exceeded the detection threshold within
a second, including at the high and low held levels.

**Technical calculation.** Apply independent play to the two feeds and the
carriage, then replay quantized readings every 180 ms. At 4:1, carriage
play counts four times in tape units. Waist play counts three times as
much as chest play because the waist contributes 75% of the input.
With the tighter setting, correlation against recorded airflow-derived
volume was **0.917** for normal breathing, **0.935** for deep breathing and
**0.686** for fast breathing. The archive measured tape movement and
airflow. The mount and Polar readout were modeled. The fixture program checks
18 reversals and six fixed-sum controls using five displacement gauges.
It times the response from observed tape movement and traces the loss through
each stage to the Polar readout. A generated XDF verified the scoring.
The physical run is still pending.

**Sources.** [Reproduce the play comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#budget-play-across-both-tape-feeds-and-the-carriage) · [Five-gauge fixture instructions](https://github.com/GeorgeFejer91/breathing-polar/blob/main/experiment/polar-linkage-bench/README.md#check-play-from-the-raw-tape-inputs) · [PhysioNet recordings](https://physionet.org/content/pressure-flow-circum-cpap/1.0.0/)

### Do faster packets help the chest-and-waist mount?

**Plain language.** We fed recorded chest and waist tape motion through
the simulated mount and the live feedback code. With modeled 200 Hz
delivery, the live timing adjustment followed normal and deep breaths
well. It also reached **r = 0.919** against an independent aeration
recording, while reproducing about 80% of its rise and fall. A shorter
prediction tracked panting and entered the simulated box holds faster.
Panting still fell well below 0.90.

| Reference | Live timing r | Shorter prediction r |
|---|---:|---:|
| Normal airflow | 0.927 | 0.8997 |
| Deep airflow | 0.948 | 0.936 |
| Panting airflow | −0.097 | 0.467 |
| Seated airflow | 0.895 | 0.890 |
| Seated aeration | 0.919 | 0.8998 |

**Technical calculation.** Model 36 XYZ samples per packet at 200 Hz,
one update every 180 ms, and a 10 Hz display. Use the fixed 25% chest,
75% waist weights, a 40 mm travel limit, and 0.10 mm carriage play.
The live timing adjustment uses up to three packets. The shorter
prediction uses consistent movement across the last three 30 ms blocks
within one packet. The table shows median signed correlation across
19 normal or deep, 20 panting, 36 seated airflow, and 29 seated
aeration recordings. Take the median across three packet start offsets
for each wearer before aggregating. At all three offsets, 12/19 normal,
13/19 deep and 16/29 aeration recordings reached 0.90 with the live
timing adjustment. Its phase locking was 0.987, 0.994 and 0.982.
Rise/fall gains were 0.879/1.070, 0.917/0.954, and 0.812/0.778.

In the simulated 4:1 box program, the shorter prediction reduced worst
first-second error from 0.395 to 0.139 mm. Its worst final-second error
was 0.089 mm, compared with 0.064 mm for the live adjustment. These
are modeled packets and carriage positions. The archives supply tape,
airflow and aeration signals. The physical mount still needs tests
against Vernier and independently verified holds.

The shorter prediction is available in the live comparison. One
recording can capture all four readouts on the same display ticks.
In a 200 Hz software loopback they retained the same high, middle,
and low levels and recovered together after a simulated dropout.
The physical bench scorer reports entry and final height error
against the same carriage measurements.

**Sources.** [Reproduce packet timing, gains and holds](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#replay-the-weighted-mount-through-the-live-packet-tracker) · [Record all four readouts](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-shorter-packet-readouts-in-a-live-recording) · [Measured H10 packet size at 200 Hz](https://arxiv.org/html/2611.30774v1#S2.SS1)

### Do more frequent feedback updates help during fast breathing?

**Plain language.** During panting, a breath lasted about 0.76 seconds at
the median in the archive. We tested whether updating the feedback more
often would help even when there were still 180 ms between new packets.
At 50 updates per second, the existing short prediction reached
**r = 0.707** for panting and **r = 0.923** against the separate seated
aeration reference. A more aggressive fit improved panting slightly and
gave worse settled heights in the simulated box holds.

| Readout | Panting r | Seated aeration r |
|---|---:|---:|
| Live timing at 10 Hz | −0.097 | 0.919 |
| Local line at 10 Hz | 0.641 | 0.912 |
| Short prediction at 50 Hz | 0.707 | 0.923 |
| Local quadratic at 50 Hz | 0.720 | 0.892 |
| Immediate readings at 50 Hz | 0.886 | 0.935 |

**Technical calculation.** Keep the modeled 200 Hz sensor and 36-sample
packets. On ten development wearers, select the local fit that best
follows panting while preserving normal and deep agreement and gains.
The selected 10 Hz forecast fits the last 90 ms, and the 50 Hz forecast
fits a quadratic over all 180 ms. Both act on measured motion alone.
On 19 held-out wearers the 10 Hz line reached r = 0.930 and 0.956
for normal and deep breathing. On the 20 panting recordings, the
50 Hz short prediction's rise/fall gains were 0.443/0.396.
The immediate-reading control assumes a new rotor measurement at every
output tick.

For the 50 Hz short prediction, worst first-second box error was
0.204 mm versus 0.395 mm for the current 10 Hz timing adjustment.
The final-second errors were 0.097 and 0.064 mm, respectively.
These agreement and box-hold scores come from simulations. The physical
comparison still needs independently recorded carriage motion, and the
wearer validation still needs Vernier and airflow.

The live tracker now offers 50 Hz output as an option with the
three-level Polar-only setup. In a Windows software loopback the tracker
emitted 49.0 updates per second and the feedback window showed 49.1
distinct updates per second. It held the simulated levels, blanked
during an injected packet gap, and recovered when packets returned.
This tests the software path from synthetic packets to the display
buffer. Timing from the physical H10 to the screen still needs measuring.

**Sources.** [Reproduce the two-rate comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-local-packet-forecasts-at-two-output-rates) · [Run the live tracker at 50 Hz](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-shorter-packet-readouts-in-a-live-recording) · [Original normal, deep and panting recordings](https://doi.org/10.13026/25q9-y416)

### What happens when real Polar packets arrive late?

**Plain language.** We used arrival times from actual H10 accelerometer
packets to drive a simulation of the chest-and-waist mount. On the two
quiet wireless traces, the 50 Hz short prediction stayed available for all
48 simulated four-second holds. Its worst final-second error was **0.10 mm**.
When the study forced Bluetooth to share a busy Wi-Fi channel, only **8 of
48 holds** had both continuous feedback and a recent packet throughout.
In some other holds, the displayed level was closer to the previous breath
than to the height the simulated wearer was holding.

**Technical calculation.** We reassembled 36-sample acceleration notifications
at the receiving computer and used their device timestamps to estimate extra
delay above the fastest packet in each capture. The quiet runs had 95th
percentile extra delays of 61 and 65 ms. The two forced-overlap runs reached
7.79 and 1.85 seconds at the same percentile. We transferred their arrival
patterns and missing packets to the modeled rotor. A recent packet here has
a simulated endpoint no more than 750 ms old. The replay measures the effect
of these arrival patterns. With quiet timing, the 50 Hz short prediction
reached r = 0.906 and 0.940 against airflow-derived volume during normal
and deep breathing, and r = 0.904 against seated lung aeration. Against
aeration, peak phase locking was 0.936 and rise/fall gains were 0.76/0.75
relative to setup spans. Under forced overlap, r was 0.764 on the 12% of
seated aeration breaths with a complete trace. Absolute sensor-to-screen
timing, Vernier agreement and wearer-controlled holds still need paired
physical recordings.

**Sources.** [Reproduce the timing and hold comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#replay-measured-h10-packet-delays) · [Public chamber captures](https://doi.org/10.5281/zenodo.23750299) · [Wireless timing study](https://arxiv.org/abs/2611.30774)

### Can Polar catch up when a packet is briefly delayed?

**Plain language.** We tested a short prediction based on how the wearer
was already moving. It starts from the latest measured level and uses the
last 120 ms of motion to estimate where the wearer is now. It only adds a
prediction when three recent groups of samples agree on direction. When
those samples stay level, the display stays at that level, including above
or below the setup range.

**Technical calculation.** With quiet wireless timings, the prediction
that accounted for packet delay reached **r = 0.914 for normal breathing**,
**0.952 for deep breathing** and **0.579 for panting** against airflow-derived
volume. Against seated aeration, it reached r = 0.914, peak phase locking
of 0.925, and rise/fall gains of 0.77/0.76. All 48 quiet simulated holds
kept recent feedback, with 0.089 mm worst final-second error. Under forced
Wi-Fi overlap, only 8 of 48 holds had recent feedback throughout. On
the 24 reserved trials from the original H10 pilots, the forecast reached
r = 0.458 against Vernier. Adding a quarter of its timing correction to
vibration-corrected tilt gave r = 0.776, compared with 0.778 for that tilt
signal alone. Both passed zero of 12 quiet windows. These recordings used
a chest strap and reconstructed packet timing. The chest-and-waist mount
still needs a paired wearer recording.

**Sources.** [Reproduce the prediction and hold comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-a-forecast-that-accounts-for-packet-delay) · [Public H10 arrival traces](https://doi.org/10.5281/zenodo.23750299)

### Can a setup movement reveal that the display is showing old data?

**Plain language.** A delayed packet can show a perfectly steady level
while the wearer has already started breathing again. We tested a check
that uses the time of one known setup movement to put an upper limit on
the age of later Polar measurements. The check leaves timely feedback
at its measured height and blanks it when the age might exceed 750 ms.
This uses a timing mark and requires no Vernier calibration.

**Technical calculation.** The H10 exposes sample timestamps but offers
no clock readback through Polar’s SDK. In the public capture, the start
request preceded the first complete accelerometer packet by 0.451 to
30.106 seconds. We modeled an identified setup movement with a 50 ms
timing bound and replayed the measured arrivals. With quiet timing it
kept all 48 four-second holds. Under forced Wi-Fi overlap it blanked all
**4,956 stale updates** the existing tracker had displayed and retained
**88% of available fresh updates**. Seven of 48 holds retained feedback
throughout. The test assumed the setup movement was correctly identified.
That identification and the source-to-screen timing need a physical test.

**Sources.** [Reproduce the age and coverage check](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-a-marked-setup-movement-for-packet-freshness) · [Polar H10 clock readback API](https://github.com/polarofficial/polar-ble-sdk/blob/c1b1036868a0b5a762b2c0711dd55710a7b236ce/sources/Android/android-communications/library/src/sdk/java/com/polar/sdk/api/PolarBleApi.kt) · [Public H10 arrival traces](https://doi.org/10.5281/zenodo.23750299)

### Can Polar recognize the setup timing mark?

**Plain language.** A bench fixture makes four brief movements at uneven
intervals. An independent switch timestamps the contacts, and the scorer
looks for the same pattern in raw Polar acceleration. It accepts a mark
only when there is one matching pattern and the movement can be timed
within 50 ms. The timing check leaves the breathing level and its scale
alone.

**Technical calculation.** The scorer found no matches in about
**123 minutes of original Polar pilot motion** or among **96 simulated
incomplete or mistimed patterns**. With stronger simulated movements
and measured quiet H10 delivery, the 200 Hz model matched 48 of 48
patterns and timed 46 within 50 ms. At 100 Hz, 12 of 48 met the same
timing bound even with the strongest tested movement. Under forced Wi-Fi
overlap the 200 Hz model timed only 4 of 48 within 50 ms. This establishes
software behavior on recorded backgrounds and simulated contacts.
The physical fixture still needs to produce and record the mark.

**Sources.** [Reproduce the timing marker screen](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#identify-a-setup-timing-mark-in-raw-polar-packets) · [Run the contact fixture check](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#record-a-setup-timing-mark)

### Can we replay the exact packets used for feedback?

**Plain language.** The live tracker can now save the acceleration
packets it receives in the same recording as the feedback and the
reference sensors. A later comparison can start from the same raw
measurements, including the packet gaps and the time when each
measurement became available. In a three-level setup the tracker
also logs which packets it had actually taken for each tick. The
export checks whether those batches reproduce the recorded feedback.

**Technical calculation.** The optional raw OSC outlet records the
original datagram bytes, a receive sequence, and the local receipt
time. The XDF export checks that finite feedback values reference
recorded packets received by inference time. The raw CSV retains
XYZ, packet membership, and the exact device timestamp. For three-level
OSC comparisons with the inference log, replay uses the recorded packet
batches, frozen Polar-only setup and original inference times. The export
requires the two or four readouts and the active output to match within
0.0000000001 setup spans, with exact agreement on source receipt times
and missing values.

A Windows software loopback recorded **133 packets and 4,788
acceleration samples** from synthetic input. The audit used the 105
packets logged in the tested interval and reproduced all four readouts
on **1,010 of 1,010 feedback ticks** with zero numerical error. This
included 931 finite ticks and 79 missing ones. The export linked 1,172
software display frames from the same XDF. Physical H10 capture and
wearer-directed validation remain open.

**Sources.** [Record and export the original packet stream](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#record-the-exact-osc-acceleration-packets-in-the-xdf) · [Replay the recorded packet batches](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/packet_feedback_audit.py)

### Do more output updates help the recorded H10?

**Plain language.** We replayed the two original chest-mounted H10
recordings and compared both update rates against the measured Vernier
belt. Increasing the output rate from 10 to 50 Hz made little
difference. The earlier vibration-corrected tracker still followed the
belt more closely. It remains the stronger comparison for the original
chest placement.

| Readout | 10 Hz r | 50 Hz r |
|---|---:|---:|
| 120 ms average with prediction | 0.562 | 0.566 |
| Short prediction | 0.413 | 0.418 |
| Line fitted to the full packet | 0.531 | 0.534 |
| Vibration-corrected tilt | 0.7777 | — |
| Vibration-corrected tilt plus one quarter of the short prediction adjustment | 0.772 | 0.773 |

**Technical calculation.** Keep the recorded 100 Hz acceleration and
36-sample packets. Use their reconstructed end times as the earliest
release and replay the four live packet readouts plus six local fits
with a fixed Polar-only setup. Also add a quarter or a half of the short
prediction's adjustment to the original 10 Hz vibration-corrected
trace. Compare against Vernier on the common
evaluation clock with zero retrospective shift. Keep the 24 trials in
repeats 5 and 6 reserved. Aligning the output clock to the scoring clock
gave 0.567 and 0.566 for the 120 ms prediction, so the small difference
between rates changed sign.

At 50 Hz the 120 ms prediction had phase locking of 0.897 and rise and
fall gains of 0.686 and 0.629. Two of 12 later quiet intervals met the
motion threshold, with a median height error of 0.509 setup spans across
the 12. Vibration-corrected tilt gave phase locking of 0.933 and rise and
fall gains of 0.991 and 1.006. It reached 0.90 in 3 of 24 trials, and
none of the 12 quiet windows met the motion threshold. Adding the
short prediction's adjustment still passed 0 of 12 and reduced the
number of matched uncued pace changes from 5 to 3 out of 48 at the
50 Hz setting. The wearers saw Vernier-driven feedback.
These archived windows alone cannot establish that the wearer could
hold a chosen level with Polar feedback.

**Sources.** [Replay the native H10 packets against Vernier](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#replay-native-pilot-packets-at-10-and-50-output-updates-per-second) · [See the vibration-corrected trace alongside Vernier](../../?plot=control&readout=control_packet_coupling&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Can Polar learn to predict between packets?

**Plain language.** We used the earlier uncued Polar recording to learn
how much the strap usually moves between packets. A second version also
learned from artificial examples where the movement stopped. In simulated
box breathing, the stop-trained version reduced first-second error at the
high hold from 0.088 to 0.080 setup spans and at the low hold from 0.204 to
0.177. By the fourth second, both errors were below 0.014 spans. It retained
a simulated 0.12-span rise between two low holds, with gain 1.14.

| Readout | Vernier r | Small changes followed |
|---|---:|---:|
| Latest packet tilt | 0.568 | 32 / 51 |
| Forecast from earlier Polar | 0.542 | 33 / 51 |
| Forecast trained with stops | 0.551 | 33 / 51 |
| Vibration-corrected tilt | 0.778 | 19 / 51 |
| Vibration correction plus part of the stop forecast | 0.778 | 20 / 51 |

None of these readouts passed both the height and steadiness checks on the
12 quiet low windows. The stop-trained forecast gave phase locking of 0.909
and reproduced 63% of Vernier's rise and 60% of its fall. The combined
readout gave phase locking of 0.933 and rise and fall gains of 0.994 and
1.006. These scores are from 24 reserved pilot trials and the later uncued
rests. The displayed feedback in the pilots came from Vernier.

**Technical calculation.** Apply the existing Polar setup to the native
100 Hz XYZ levels. Compare six groups of six samples in the latest
packet and the preceding two packet tails with the latest 12-sample mean.
Train on 131 and 108 packet groups from the two earlier three-minute rests.
Use only groups whose reconstructed packet intervals are within 40 ms of
360 ms. Fit ridge predictors for changes over 0, 120, 240 and 360 ms, with
no cue or Vernier target. The stop examples flatten the newest 12 samples
and set the future change to zero. At each 10 Hz update, interpolate the
correction by the age of the latest complete packet. Limit only the added
correction to ±0.25 setup spans. Score against Vernier on the original
timestamps. The two pilots' raw receive times were unavailable, so use the
same reconstructed packet times as the preceding replay.

**Sources.** [Reproduce the setup forecast and hold comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_setup_packet_forecast.py) · [Background on lag and jitter in real-time filtering](https://gery.casiez.net/1euro/) · [Plot the vibration-corrected comparison](../../?plot=control&readout=control_packet_coupling#waveform-comparison)

### Can recent Polar packets tell us which forecast to trust?

**Plain language.** Between packets, the tracker can keep the last measured
breathing height or project it forward using a short or long stretch of
recent movement. When the next Polar packet arrives, it can compare those
forecasts with what it actually measured. We tested giving more weight to
forecasts that had been accurate recently. This helped simulated fast breaths.
In both recorded final rests, simply keeping the last measurement predicted
the next Polar levels more accurately than any tested weighting rule.

On 24 reserved trials, the vibration-corrected readout gave **r = 0.778**
against Vernier. The blend selected on earlier trials reached **0.773**, with
phase locking of **0.933** and rise and fall gains of **1.001 / 1.001**.
Both tracked two of 65 uncued pace changes and passed **0 of 12** low quiet
windows for both height and steadiness. Even choosing the best forecast
weight using the entire Vernier recording gave an upper bound of **0.814**
on mean paced correlation. This family of forecasts supplied too little
correction to reach 0.90.

**Technical calculation.** Use the set-up three-axis breathing tilt and mean
of the newest 12 samples in each completed 100 Hz packet as the height. The
existing two cued Polar breaths set the fixed scale. Compare keeping that
height with fitting slopes to the last 12, 24 or 36 samples. Require the
slopes to agree with the newest 12-sample trend. Compare each forecast to
three 12-sample means in the next packet once it arrives. Update a discounted
squared error with a half-life of 0.72, 2.16 or 7.2 s. Divide the negative
error by the square of 0.05 setup spans and exponentiate to weight each slope.
Also compare equal weights. Multiply the combined slope by the age of the
latest available sample, up to 0.36 s, and limit the added correction to
±0.25 setup spans. The measured height can move beyond the setup range.
Add one-quarter or one-half of the correction to the vibration-corrected
output. The upper bound lets Vernier pick any fraction of the strongest
available correction separately at each tick. It still rules out every
low quiet window for meeting both 0.10-span tolerances. The archived pilots
used Vernier-driven feedback. A live wearer comparison must still test
intentional high and low holds and changes in depth and pace.

**Sources.** [Reproduce the packet forecast and its limits](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#weight-forecasts-by-recent-polar-packet-errors) · [Forecast weighting by discounted error](https://discovery.ucl.ac.uk/id/eprint/10191316/) · [Plot vibration-corrected tilt against Vernier](../../?plot=control&readout=control_packet_coupling&pilot=1&condition=normal&repeat=5#waveform-comparison)

### Can one setup leave enough room for both shallow and deep breaths?

**Plain language.** A deep breath can run out of mechanical travel even when a normal breath fits. We used one mid-point from the normal-breathing setup and kept it through the deep and fast recordings. With the current 15 mm travel budget, the centered 4:1 drive kept the whole measured movement in range and gave a readable setup for **8 of 20** held-out participants. A modeled 30 mm range with a choice of two fixed ratios based on the setup covered **18 of 20**. A 40 mm range with three ratio presets covered **20 of 20**.

| Modeled drive | Range and setup | With 0.5 mm error |
|---|---:|---:|
| 15 mm, centered 4:1 | 8/20 | 6/20 |
| 15 mm, one selected ratio | 8/20 | 7/20 |
| 15 mm, progressive drive | 10/20 | 8/20 |
| 30 mm, 2:1 or 3:1 presets | 18/20 | 17/20 |
| 40 mm, 2:1, 3:1 or 4:1 presets | 20/20 | 20/20 |

**Technical calculation.** Keep the same 25% chest and 75% waist input and the original file offsets. Count every recorded minimum and maximum across the three trials against the same physical travel limits. Select the constant and progressive designs on ten participants. For the preset designs, choose a fixed ratio from the first 20 seconds of normal breathing as observed by the simulated rotor. Hold that ratio and the neutral fixed. The 40 mm design biases the neutral 2.5 mm toward the low end to leave more room for deep inhalation. Its modeled 100 ms output with 0.10 mm of carriage play reached median within-breath **r = 0.917** for normal breathing and **0.947** for deep breathing against airflow-derived volume, with 19 recordings scored in each style. Peak-based phase locking was **0.995** and **0.992**. Median deep rise and fall gains were **0.92** and **0.94**.

Small changes near a held level still depend on mechanical play. In the simulated 0.5 mm reversal test at high and low levels, 0.10 mm of carriage play left at least **59%** of the movement with a constant 2:1 drive and **22%** with the progressive drive. The archived trials had no deliberate holds. The modeled levels assume the tape measurements shared a zero across the three recordings.

The printable bench drum for **40 mm of travel** retains the 15 mm pitch radius and moves the cord anchors farther around the drum. The geometry leaves at least **58.6° of cord wrap** at both endpoints. Five CAD poses were checked for interference. The printed fit, actual travel and small reversals still need to be measured with the H10. [Download the wide drum and view the routing instructions](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#print-the-40-mm-travel-drum)

**Sources.** [Original circumference and airflow recordings](https://doi.org/10.13026/25q9-y416) · [Reproduce the fixed-neutral and reversal checks](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_linkage_headroom.py)

### Can a mount read outward chest movement relative to nearby points?

**Plain language.** We modeled a mount with feet on the chest and a contact point between them. The contact turns the Polar as the chest bulges relative to the feet. This geometry rejects rigid movement of all the points together. The version chosen using both irregular breathing and holds followed ordinary breaths reasonably well in the optical recordings. During holds it could overshoot on release by about three times the motion measured at the belt.

| Virtual mount, matched recordings | Ordinary strain r | Held-out irregular strain r | Optical hold r | Hold MAE | Release gain |
|---|---:|---:|---:|---:|---:|
| Single longitudinal strip | 0.237 | 0.546 | 0.961 | 0.101 | 1.151 |
| Combined across- and along-chest strips | 0.642 | 0.626 | 0.936 | 0.096 | 1.271 |
| Relative chest-height mount, selected with holds | 0.713 | 0.519 | 0.717 | 0.214 | 3.006 |

**Technical calculation.** Measure the signed distance from the interior marker or marker average to a plane through three supports, or to the plane defined by the corners' mean axes and center. Compare five footprints, four choices of three supports plus the four-support approximation, two lever ratios and both directions of rotation. The selected geometry uses the lower-left patch of the archived grid, omits its lower-right support and doubles inward motion before driving the 15 mm rotor. Model the recorded supine position. Use the same fixed setup, 30° axle, whole-mg rounding, 360 ms packet delivery and 0.25 s causal smoothing as the strip comparison. For each irregular score, select using both tasks from the other wearers. First favor coverage across both tasks, then give equal weight to irregular waveform correlation and a hold score combining correlation with level error.

The table uses 10 ordinary recordings from four other wearers, four held-out irregular recordings and 12 later holds from four wearers. The hold column tests the single geometry chosen across the two tasks. BIOPAC strain is the reference during breaths, and optical marker motion at the belt is the reference around holds. Hold MAE is in setup spans. A release gain of one matches the reference movement. The mount's largest modeled excursion was 21.95 mm in the hold set, beyond the bench fixture's current ±7.5 mm range. At 100 ms modeled delivery, its matched held-out irregular correlation was 0.520 and matched hold correlation was 0.690. Even before modeling the rotor, the best available ideal-geometry correlation across all eight hold wearers was 0.709. The simulation treats the optical points as freely moving. Measuring how a physical mount affects the chest and the H10 still requires a bench and wearer test.

**Sources.** [Original optical recordings](https://doi.org/10.6084/m9.figshare.c.3258022) · [Recording protocol and marker locations](https://doi.org/10.1038/sdata.2017.52) · [Reproduce the mount comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_chest_bridge.py)

### Why did one post-exercise recording score so low?

**Plain language.** For much of the recording, the strain belt barely changed even as its optical marker moved up and down and the skin strips changed length. This happened in **27 of 38 four-second windows**. The simulated Polar trace followed the optical marker much more closely. In an offline timing check, shifting the Polar estimate by up to one second in either direction still gave a best correlation of **0.128** against strain on the same trimmed samples. The original belt score remains in the comparison.

| Signals compared | Post-exercise trial 2 | Irregular trial 2, same wearer |
|---|---:|---:|
| Simulated Polar and strain belt | 0.128 | 0.282 |
| Optical belt marker and strain belt | 0.114 | 0.299 |
| Simulated Polar and optical belt marker | 0.944 | 0.945 |

**Technical calculation.** Screen consecutive four-second windows starting 30 seconds into the raw recordings. Mark disagreement when strain voltage spans at most 0.002 V while the vertical position of belt marker M2 and the combined strip length each span at least 1 mm between their 5th and 95th percentiles. Screen all **61 recordings**, including those set aside by the original authors. Apart from post-exercise trial 2, this rule flagged 20 windows across two ordinary-breathing recordings that the original authors excluded. It flagged no irregular windows, even though the same wearer's irregular trace also agreed poorly with strain. The values in the table are signed correlations on the common display clock after setup, without time shifts. The nasal channel measures temperature near a nostril and supplies no independent measurement of chest level.

The audit shows the strain channel can stay nearly flat during visible movement. It leaves the cause open, and agreement with an optical marker cannot establish Polar–Vernier agreement. In the wearer study, use the known-load Vernier check and airflow to distinguish held levels, recorded effort and actual airflow.

**Sources.** [Reproduce the strain-reference audit](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/audit_optical_strain_reference.py) · [Original recordings, references and exclusions](https://pmc.ncbi.nlm.nih.gov/articles/PMC5404625/) · [Known-load Vernier check](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-the-vernier-force-reference-before-scoring-holds)

### How much breath depth does local chest tilt capture in standing people?

**Plain language.** We compared skin motion at the lower breastbone with the air a person breathed out. On the same 321 breaths from 21 standing people, local tilt moved in the expected direction on 246 breaths. Its correlation with breath depth was 0.325 for the median person. Using markers around the whole chest raised that correlation to 0.895. A sensor can pick up individual breaths yet still give a poor estimate of which breaths were deeper. This was an optical recording of ordinary breathing. The archive has no H10 signal or instructed holds.

**Technical calculation.** From each person’s first trial, use optical chest thickness to fix the sign of the central skin angle. Keep that sign on the remaining 62 trials. Align the optical and spirometer clocks offline using a deep inspiration in the second half of each trial, then score earlier ordinary expirations. At spirometer peaks and subsequent troughs, compare the angle change in degrees and the change in whole-chest marker volume with exhaled liters. Compute correlation across breaths within each person, then take the median across people. Of 333 eligible expirations, 321 had complete coverage for both measures. A separate clock-alignment check agreed within half a second on 57 of the 62 trials. Restricted to those trials, median depth correlations were 0.340 for tilt and 0.908 for chest shape on each method’s available breaths.

**Sources.** [Handley et al., recording protocol and marker locations](https://doi.org/10.3390/s26185793) · [Versioned marker and spirometer recordings](https://doi.org/10.17866/rd.salford.32587968.v3) · [Reproduce the standing chest-depth comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_standing_chest_depth.py)

### Does removing torso rotation help chest tilt track breath depth?

**Plain language.** We used four back markers to measure how the torso
turned in the standing recordings. Subtracting either half or all of that
rotation from the lower-breastbone angle gave poorer overall agreement with
spirometry. A measurement that captured the shape of the whole chest
followed both the breathing waveform and how deep each breath was much more
closely.

| Measure | Wave r | Depth r |
|---|---:|---:|
| Fixed chest tilt | 0.575 | 0.325 |
| Half correction | 0.527 | 0.175 |
| Full correction | 0.461 | 0.017 |
| Chest shape | 0.941 | 0.895 |

**Technical calculation.** Compare 321 expirations across 62 later trials
in 21 people. Align the optical and spirometry clocks with the same sync
breath for every method, and use matched waveform samples and breaths.
Report median participant correlations.
Freeze each tilt sign from the first trial's optical chest thickness. For
the corrected angle, measure the local breastbone segment against the
instantaneous up and forward axes from back markers near the shoulders and
pelvis. In the 57 trials where two alignment checks agreed within half a
second, removing half the rotation improved median depth r from 0.332 to
0.380. Its median waveform r still fell from 0.575 to 0.527.

The geometry preserved a simulated shallow change and four-second held
angles during imposed rigid torso rotations. The measured back can also
move during breathing. The archive contains ordinary standing breathing
recorded with cameras and spirometry. Deliberate Polar feedback holds
still need paired H10, Vernier and airflow recordings.

**Sources.** [Original camera and spirometer recordings](https://doi.org/10.17866/rd.salford.32587968.v3) · [Study and marker placements](https://doi.org/10.3390/s26185793) · [Reproduce the back-frame comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_standing_chest_depth.py)

### Can a strap across the back drive the Polar?

**Plain language.** We measured the length of a path across three skin
markers on the back. In 21 standing people, that simple expansion measure
followed the spirometer waveform with **r = 0.902**. It was better at telling
which breaths were deeper than the same kind of path across the front of the
chest. The modeled H10 readout lost some of that advantage once we added
packet timing, measurement rounding, and mechanical play.

| Measure | Wave r | Depth r |
|---|---:|---:|
| Front path | 0.575 | 0.263 |
| Back path | 0.902 | 0.768 |
| H10 latest sample | 0.872 | 0.710 |
| H10 packet mean | 0.864 | 0.737 |
| H10 mean with lead | 0.886 | 0.635 |

**Technical calculation.** Match 321 expirations across 62 later trials.
Drive the modeled H10 with the back path through a 2:1 reduction into a
15 mm drum, with 0.10 mm of modeled play and new data every 180 ms. Freeze
the center and scale from the first 20 seconds of the first recording.
The 2:1 reduction kept all 21 wearers' modeled travel within **±20 mm**
and gave a readable setup span. The packet average gave phase locking of
**0.942** and a median fall gain of **0.948**. Projecting it forward by one
packet raised waveform correlation and lowered phase locking to **0.697**.
The lead term vanishes once the last two completed packets are steady.

This compares marker-derived movement and a simulated H10 with
spirometry during ordinary standing breathing. A physical back strap,
sustained holds and wearer control against Vernier remain to be tested.

**Sources.** [Original camera and spirometer recordings](https://doi.org/10.17866/rd.salford.32587968.v3) · [Study and marker placements](https://doi.org/10.3390/s26185793) · [Reproduce the strap-path comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_standing_strap.py)

### Can a longer packet history improve the back-strap signal?

**Plain language.** We estimated movement from several completed packets
to avoid reacting to every jump in the accelerometer. In recordings from
13 reserved wearers, a short prediction based on five packets improved
waveform, depth and phase agreement over the plain packet average. A
larger prediction reached **r = 0.902** in the simulated H10. It tracked
the timing of individual breaths and their depth less well.

| Readout | Wave / depth r | Phase locking |
|---|---:|---:|
| Packet mean | 0.838 / 0.738 | 0.942 |
| Five-packet trend | 0.877 / 0.749 | 0.946 |
| Three-packet fit | 0.902 / 0.675 | 0.782 |

**Technical calculation.** Screen 78 timing settings using a fixed gain
and no breathing cue. Compare 236 matched expirations in the reserved
standing recordings against spirometry. The five-packet estimator uses the
median slope between completed packet pairs and projects by 90 ms. In the
24 reserved trials of the original chest-mounted H10, it reached **r =
0.775** against Vernier. The published correction reached **0.778** and
followed five of 48 uncued pace changes versus two for the new forecast.
Every setting tested on those recordings passed zero of 12 quiet intervals
for both height and steadiness.

All four forecasts tested in the hold simulation stayed steady through the
last second of each four-second hold. For a shallow reversal of **0.12 setup
spans**, the recovered step was **0.067** with 0.10 mm of modeled rotor play,
**0.097** with 0.05 mm, and **0.120** with zero play. The forecasts could
change how quickly the new level appeared. The lost travel remained after
settling. This is a hardware measurement to make before testing wearer
control with a physical strap.

**Sources.** [Reproduce the packet and hold benchmarks](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_packet_trends.py) · [Original standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3) · [Replay the measured Polar and Vernier comparison](../../?plot=control&readout=control_packet_coupling#waveform-comparison)

### How will the back-strap bench test detect lost movement?

**Plain language.** The new single-input program moves the strap by
0.48 mm at low, middle, and high levels in both directions. A gauge
measures what moved before the reduction. A second gauge measures what
reached the drum. Comparing those two readings with the H10 shows where
a shallow breath could disappear. The same program includes two box
cycles and a block that changes pace and depth.

**Technical calculation.** At 2:1 reduction, the 0.48 mm input should turn
the drum by 0.24 mm of cord travel. In a synthetic XDF, the scorer read
0.14 mm at the carriage and 0.12 mm from the H10-equivalent trace. It
recovered the injected 0.10 mm linkage loss and the separate 0.02 mm
readout loss in all six checks. It also checked the duration, stability
and final height of the four recorded box holds. Physical measurements
are still needed to qualify the strap and test voluntary control.

**Sources.** [Generate and record the single-input program](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#run-the-single-input-back-strap-check) · [Read the scorer](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/check_back_strap_bench.py)

### Would a straight span between two back anchors work?

**Plain language.** Most of the signal came from the two outer back markers
moving apart and together. A guide in the middle can report movement while
the anchors stay still, which could make a held breath look as if its level
is changing. In a geometry test, moving only the middle guide by 2 mm added
0.12 mm of apparent strap motion. Raising the guide by 10 mm increased that
error to 0.49 mm. For comparison, a small real expansion in the same model
moved the anchors 0.67 mm. A straight-span fixture would need clearance
from the body between its two contact points.

| Simulated H10 | Guided | Straight |
|---|---:|---:|
| Waveform r | 0.877 | 0.880 |
| Depth r | 0.719 | 0.728 |
| Phase locking | 0.932 | 0.946 |

**Technical calculation.** Compare 321 expirations in 62 later standing
trials from 21 people with spirometry. Before simulating the H10, the
marker paths with 200 ms smoothing reached waveform r = 0.902 for the
guided path and 0.893 for the straight span. The table
applies the same 2:1 drive, simulated H10 packets, and short timing
correction to each path. The straight span's peak and trough errors were
0.362 and 0.370 setup spans. The guided path gave 0.405 and 0.377. One
straight-span setup had less than 5° of rotor motion at 2:1. Direct 1:1
drive for that setup brought the modeled fit and readability count from
20 to 21, without changing the displayed group medians at this precision.
The archive uses optical markers and spirometry. The straight-span
mount and its hold behavior still need physical testing.

**Sources.** [Reproduce the geometry and packet comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_back_path_geometry.py) · [Original standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3) · [Marker placements](https://doi.org/10.3390/s26185793)

### Does adding a middle guide improve the live readout?

**Plain language.** A strap routed through a middle guide can register
motion even when the two outer anchors stay fixed. In this comparison,
the guide gave little improvement in waveform tracking and made a
simulated held breath appear to change height. Combining half of the
guide's path with half of the straight path reduced those false changes.

| Route | Waveform r with variable delay | False held-height changes |
|---|---:|---:|
| Straight | 0.822 | 0 / 234 |
| Half guided | 0.821 | 39 / 234 |
| Guided | 0.818 | 108 / 234 |

With the same 30 ms readout, depth agreement ranged from 0.707 to 0.715
and phase locking from 0.868 to 0.873. One guided case required **20.65 mm**
of modeled drum travel. All straight and half-guided cases fit within
the modeled ±20 mm range. The straight path with smoothing and no
prediction was the development choice when also scoring the guide test.

**Technical calculation.** Match 236 expirations from 13 reserved standing
participants using spirometry. Use 3:2 reduction, 0.05 mm of play and
18.75% support tilt transfer for every route. Compare the same packets and
10 Hz inference with four live readouts. The table shows the last 30 ms
readout at 200 Hz with variable delays. In the hold simulation, perturb
only the guide by 2 mm in either direction at three recorded setup
widths and at each of three packet phases. A displayed change of at least
0.24 mm is a false step. Route selection used eight development participants
and required zero false steps before ranking the waveform and depth scores.
The guide motion and Polar mount were simulated. Wearer control against
Vernier remains to be measured.

**Sources.** [Reproduce the live route comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_back_guide_packets.py) · [Original standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3)

### Can a moving strap guide make a held breath look like movement?

**Plain language.** The bench test fixes the two outer anchors at a high
position and then a low one. At each position, it nudges the middle guide
inward and outward. Separate gauges measure the guide and the drum.
If the guide moves the drum while the anchors stay still, that movement
could show up as a change in breathing depth on the feedback display.

**Technical calculation.** The test commands four 2 mm guide strokes and
verifies anchor stability throughout, including between the steady
positions. A generated recording with known errors recovered **0.24 mm**
of false drum movement and **0.20 mm** in the Polar-equivalent trace for
each stroke. It also checked whether either signal stayed offset after
the guide returned. When a separate generated recording included a
**0.50 mm** anchor slip during one transition, the scorer rejected that
stroke and kept the other three. These values test the scoring method
with known inputs. Physical guide-motion measurements are pending.

**Sources.** [Set up the guide-motion test](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#test-center-guide-movement-during-a-hold) · [Read the scorer](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/check_back_strap_bench.py)

### Does a second strap location help track breath depth?

**Plain language.** Adding a measurement from higher on the back helped
estimate which breaths were deeper. It also made the displayed peaks
and troughs less accurate. That matters for feedback. The display can
follow the rhythm of a breath while showing the wrong height when the
wearer reaches the top or bottom.

| Measure | Mid-back | With upper back |
|---|---:|---:|
| Waveform r | 0.879 | 0.866 |
| Depth r | 0.734 | 0.767 |
| Phase locking | 0.949 | 0.960 |
| Peak error | 0.419 | 0.632 |
| Trough error | 0.435 | 0.599 |

**Technical calculation.** Screen 17 marker distances and mixtures with
the same simulated H10 drive and timing. Select the fixed 75% mid-back
and 25% upper-back mix on eight participants. The table uses medians from
13 other participants and 236 matched expirations, with errors in setup
spans. Adding 25% mean flank distance instead reached waveform r = 0.889
and improved waveform agreement for eight of 13 people. It improved
depth agreement for seven. At 2:1 the mid-back span cleared readability
and travel for 12 of 13, compared with 11 for either mix. The measurements
come from optical markers and spirometry. The straight mid-back span
remains the first physical comparison.

**Sources.** [Reproduce the placement screen](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_torso_span_placement.py) · [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3) · [Marker placements](https://www.mdpi.com/1424-8220/26/18/5793)

### Does combining chest width and depth improve the modeled Polar signal?

**Plain language.** A strap that measures width and front-to-back depth
could capture more of the chest's expansion. We tested fixed weights
based on those two distances at setup. Adding depth improved the score
in the first group. In the 13 held-out participants, the selected mix
had lower waveform and breath-depth correlation and larger errors at
the peaks and troughs than back width alone.

**Technical calculation.** Approximate the chest section by an ellipse.
Set the lever weights to the rate at which area or perimeter changes
with each distance at setup. Score simulated **2:1** Polar rotor
readouts on the same **236 expirations**, with spirometry as the
reference. The perimeter-based mix gave r = **0.855** for waveform and
**0.702** for depth. Back width alone gave **0.879** and **0.734**.
Peak and trough errors rose from **0.419 / 0.435** to **0.530 / 0.455**
setup spans. The mix cleared the modeled setup and travel checks in
**13 of 13**, and back width in **12 of 13**. The signals come from
optical motion with a simulated rotor. Wearer-directed holds remain to
be tested with Polar and Vernier.

**Sources.** [Reproduce the geometry and rotor comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-chest-width-and-depth-with-fixed-geometric-weights) · [Benchmark implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_torso_span_placement.py) · [Original standing study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13611248/)

### Can a depth camera preserve the height of a breath hold?

**Plain language.** We compared a chest-depth camera with a belt in
recordings of deliberate breath holds. In six of eight late windows where
the belt stayed low, the camera showed a level above its own setup
midpoint. The mismatch persisted when we varied the clock alignment.
Smoothing the camera signal made it less noisy, but none of the tested
readouts stayed both steady and close to the belt in the late windows.

**Technical calculation.** Use raw depth and belt resistance from 12
recordings. Set the signal scales and refine the clock offset using
seconds 10–40 of the camera recording. Compare four-second windows
at seconds 3–7 and 15–19 of the annotated hold. Seven early and eight late
windows had a belt at least 0.15 setup spans below its midpoint, with a
middle-90% range of at most 0.10 spans. A 0.20-second smoother kept height
error and signal range within 0.10 spans in one early window. Subtracting a
five-second moving baseline raised median pre-hold waveform r from
0.217 to 0.373 and passed zero late windows. The hold windows come from
the published belt-derived annotations. No airflow or Polar acceleration
was recorded.

**Sources.** [Original depth and belt recordings](https://doi.org/10.58032/AGH/EGVPXQ) · [Study methods](https://arxiv.org/abs/2611.34599) · [Reproduce the hold comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_optical_hold_levels.py)

### Can a 3:2 drive preserve smaller changes with room for deep breaths?

**Plain language.** A 3:2 drive moves the drum farther for a small change
in strap length than a 2:1 drive. The model suggests it could make a
small correction easier to see without using up the space needed for a
deep breath. That is a reason to compare the two ratios on the bench.

| Simulated drive | 2:1 | 3:2 |
|---|---:|---:|
| Readable setups with full travel | 19 of 21 | 21 of 21 |
| Smallest reversal retained | 56% | 69% |
| Waveform r vs. spirometry | 0.880 | 0.880 |

**Technical calculation.** Model a straight mid-back span, ±20 mm of
drum travel, and up to 0.5 mm of centering error. The reversal test uses
a 0.48 mm strap movement in both directions at three levels, with
0.10 mm of simulated play. Halving that play raised the worst 3:2
reversal from 69% to 82%. The waveform comparison uses 237 matched
expirations from 13 participants held out from drive selection. Phase
locking was 0.946 at 3:2 and 0.949 at 2:1. The 3:2 bench program expects
0.32 mm of drum travel before losses. Physical measurements are pending.

**Sources.** [Reproduce the drive comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_straight_back_drive.py) · [Run the bench test](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#run-the-single-input-back-strap-check) · [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3)

### Can support tilt move the display during a hold?

**Plain language.** The H10 can turn when the strap moves the drum or
when the drum's support tips. Both can change the displayed breathing
height. Using the same recorded standing motions, a front-to-back
axle produced less false movement during a simulated hold than a
left-to-right axle.

| Axle | Full tilt transfer | One-quarter transfer |
|---|---:|---:|
| Front to back | 402 / 446 | 446 / 446 |
| Left to right | 182 / 446 | 441 / 446 |

**Technical calculation.** Select the axle on eight people and replay
223 four-second torso-motion blocks from 13 other people at two fixed
strap heights. Each check requires height error and signal range to
stay within 0.10 setup spans. With actual changing strap length and
front-to-back support tilt, waveform r against spirometry was 0.873
at full transfer and 0.879 at one-quarter transfer. The fixed-support
model gave 0.880. The tilt levels are simulations driven by optical
torso motion. The fixture still needs an independent angle and
held-height measurement.

**Sources.** [Reproduce the support comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_straight_back_support.py) · [Check support tilt on the bench](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#check-support-tilt-with-fixed-strap-length) · [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3)

### Will a small breath adjustment survive support motion?

**Plain language.** We replayed the same support motion twice, once
with a small change in strap length and once with the strap held
still. If the feedback moves during the second replay, some of the
motion being shown comes from the support.

| Simulated support tilt | Small adjustments detected | False steps |
|---|---:|---:|
| Full transfer | 401 / 444 | 18 / 444 |
| One-quarter transfer | 444 / 444 | 0 / 444 |

**Technical calculation.** Use 74 eight-second standing motion blocks
from 13 participants held out from axle selection. Replay a 0.48 mm
reversal in both directions at three strap heights. Count a reversal
when the settled change reaches 0.24 mm in the intended direction.
Count a false step when the control moves that far in either direction.
The table uses a 3:2
drive with 0.10 mm of modeled play. At one-quarter tilt transfer,
reducing play to 0.05 mm raised median retained movement from
69% to 84%. The support motion is measured by optical markers and
the strap changes are simulated. The combined physical test is pending.

**Sources.** [Reproduce the reversal comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_straight_back_reversals.py) · [Test a reversal on the bench](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#test-a-shallow-reversal-while-the-support-tilts) · [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3)

### How much support tilt can the back strap tolerate?

**Plain language.** A strap can pick up a small adjustment and still show
a held breath at the wrong height. With the axle pointing front to back,
0.10 mm of modeled play and 25% tilt transfer, it detected **1,332 of 1,332**
small adjustments. Only **1,296 of 1,332** matched holds stayed both steady
and at the intended height. Reducing the play to 0.05 mm made all of those
holds pass at that alignment and tilt transfer.

| Modeled play | Axle pointing front to back | All tested angles within ±30° |
|---|---:|---:|
| 0.05 mm | 25% | 18.75% |
| 0.10 mm | 18.75% | 12.5% |
| 0.15 mm | 0% | 0% |

The table gives the largest tested fraction of support tilt that still
passed every check at the listed alignment. With 0.15 mm of play, even
the smallest positive transfer tested caused some reversals to fall
below the detection threshold.

**Technical calculation.** Use 74 optical motion blocks from 13 participants
reserved from the prior axle selection. Model a 3:2 drive with 0.48 mm
reversals in both directions at three heights and replay each block at
three packet phases. Test angles of 0°, ±7.5°, ±15° and ±30°. Model 36-sample
packets at 200 Hz, variable delivery delay and the last 30 ms readout at
10 Hz. A reversal must move the output at least 0.24 mm in the correct
direction. Its matched hold must avoid a false step and keep both mean
height error and the 5th-to-95th percentile width within 10% of the setup
span. These are targets for the physical bench. The motion blocks are
measured and the strap movements are programmed.

**Sources.** [Reproduce the alignment comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_straight_back_alignment.py) · [Measure support tilt on the bench](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#check-support-tilt-with-fixed-strap-length) · [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3)

### How can the bench separate tilt from real strap movement?

**Plain language.** Hold the strap at one length and rotate the support.
One gauge measures the support angle and another measures any actual drum
motion. The bench report compares both with the Polar display level. It
also checks for a brief false movement between the marked holds, even if
the display eventually returns to the right height.

**Technical calculation.** Record the support angle, anchor separation,
drum travel and Polar feedback on the same XDF clock. Convert the Polar
level back to angle using the frozen Polar setup. Subtract the measured
drum rotation from the Polar angle change, then divide by the independently
measured support rotation. In generated XDF tests, a 5° support step and
0.30 mm of drum motion gave **0.429** total transfer and **0.20** residual
transfer in both directions. The scorer rejected a temporary anchor slip and records with
missing plateau data. These tests use known software inputs. The physical
mount and paired wearer measurements are pending.

**Sources.** [Run the tilt measurement](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#check-support-tilt-with-fixed-strap-length) · [Read the XDF scorer](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/check_support_tilt.py)

### Can Polar distinguish a small reversal from the same support tilt?

**Plain language.** Repeat the same support rotation twice. Move the strap
in one run and keep it at the same length in the other. The scorer checks
that the mount actually rotated the same way in both runs. It reports how
much of the small strap movement reached the Polar and whether the
display moved during the fixed-length control.

**Technical calculation.** Compare the independently recorded anchor,
drum and support measurements with feedback from the frozen Polar setup.
Match support trajectories on the marked transition clock. In generated
XDFs, the matched comparison recovered **0.34 mm** of a **0.48 mm** reversal
in both directions. The checker flagged a **0.464 mm** transient in one
fixed-length control, whose settled change was **0.08 mm**. A separate
control with a temporary support mismatch was rejected even though its
settled support angle matched. The test is ready for measurements on
the physical assembly.

**Sources.** [Run the paired reversal test](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#test-a-shallow-reversal-while-the-support-tilts) · [Read the XDF scorer](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/check_tilt_reversals.py)

### Would a second Polar help stop the support from moving the feedback?

**Plain language.** A second Polar could measure how much the mount
tips, so that motion can be subtracted from the breathing signal. In
simulation, matching the time of the two readings raised the number of
accurate, steady holds from **401 to 446 out of 446** and removed all
**11** false settled steps. One simulated Polar with a mount that
passed through only a quarter of the support tilt also passed all
446 holds and responded slightly faster. Under uneven delivery its
correlation with recorded standing spirometry was **0.842**, versus
**0.809** for the synchronized pair.

**Technical calculation.** Simulate two 200 Hz accelerometers with
parallel sensing axes, one on the drum and one on its support. Subtract
the newest 30 ms measurement window that both sensors recorded at the
same time and have delivered. Median reversal response was **0.80 s**, versus
**0.76 s** for one sensor with quarter tilt transfer. Interrupt only
the support stream and the median rises to **1.38 s**. A residual clock
rate mismatch of 1% lowered standing correlation to **0.671**. The
comparison uses measured torso motion and spirometry with simulated
Polar signals. The archived Polar–Vernier pilots have one H10 each.
The paired simulation favors qualifying the mechanically isolated
one-sensor mount first.

**Sources.** [Reproduce the two-sensor comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-two-polars-at-the-same-sample-time) · [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3) · [Polar device timestamps](https://github.com/polarofficial/polar-ble-sdk/blob/master/documentation/TimeSystemExplained.md)

### Can three setup poses align two Polars?

**Plain language.** Lock the breathing drum at its middle mark and tilt the
mount to three still positions. This teaches the two Polars which directions
correspond, so the support sensor can help subtract movement of the mount.
In a simulated four-second high and low hold test with a 20° difference
between sensor mounts, 95% of the settled height errors were within
**0.036 mm** after alignment, compared with **6.082 mm** when the method
assumed both sensors faced the same way. The aligned pair also preserved the
imposed **0.48 mm** reversals. The scale went past the
setup marks and held its height without a built-in decay.

**Technical calculation.** Fit a fixed rotation to gravity measurements
from both sensors at the three locked poses. Estimate the relative drum
angle from the newest co-timed 30 ms window after both packets arrive. A
30 ms clock offset cut the smallest recovered reversal to **0.352 mm**. An
acceleration of 30 mg at the drum alone increased hold error to **0.242 mm**.
In 39 held-out standing trials, the aligned pair with uneven packet delivery
reached waveform **r = 0.804**, phase locking **0.797** and depth **r = 0.716**.
The modeled mechanically isolated single sensor reached **0.842**, **0.872**
and **0.720**, respectively. These standing scores compare simulated Polar
signals against recorded spirometry. Agreement with the Vernier belt and
voluntary control remain open until paired wearer testing.

**Sources.** [Reproduce the two-sensor alignment comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#align-two-polar-accelerometers-using-locked-poses) · [Rotation fit](https://doi.org/10.1107/S0567739476001873) · [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3)

### Can sensor offsets move the Polar trace during a hold?

**Plain language.** A constant error in a Polar's acceleration
measurements can make the display move when the support tilts and the
strap length stays fixed. In the simulation, estimating each sensor's
offset from six stationary orientations reduced the 95th percentile
error across high and low holds from **0.216 to 0.062 mm**.

**Technical calculation.** Fit a sphere to the six stationary XYZ
measurements from each sensor. Subtract their fitted centers before
fitting support rotation and the rotor's three-mark scale. With imposed
sensor offsets, maximum error on twelve separate locked poses fell from
**0.593 to 0.016 mm**. Moving the support sensor 2° after setup raised
that error to **0.544 mm**. Estimated waveform correlation stayed at
**0.865** against recorded spirometry. The holds used simulated motion
and sensor offsets. Test the assembled mount at known heights before
using this correction in a wearer session.

**Sources.** [Run the offset comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-fixed-accelerometer-offsets-in-the-paired-setup) · [Stationary IMU calibration study](https://albertopretto.altervista.org/papers/tpm_icra2014.pdf) · [Standing camera and spirometer study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13611248/)

### Can the live paired tracker correct sensor offsets?

**Plain language.** The paired tracker can now use a six-orientation
setup to correct constant errors in the two sensors. The three marked
drum levels set the display scale. The correction aims to keep a held
level steady when the support tips. The mode is available for a bench
comparison with a displacement gauge.

**Technical calculation.** Fit a fixed XYZ offset per sensor from the
stationary poses. Refit the rotor scale from the original three
captures and subtract the offsets before time-matched packet averaging.
In a Windows loopback, the live tracker held imposed levels of **1.8**
and **−0.7** for four seconds each within **0.001 setup spans**. The
generated XDF reproduced all **688** updates, including gaps during
support loss. Physical fixture performance and voluntary control still
require recordings with the assembled mount and independent references.

**Sources.** [Run the offset-corrected bench mode](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#run-the-sensor-offset-correction-on-a-paired-bench-fixture) · [Audit the paired recording](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#audit-paired-polar-feedback-against-vernier)

### Can a displacement gauge check paired Polar feedback?

**Plain language.** The bench check measures how far the strap and drum
actually move, then compares the Polar feedback with those readings.
It can compare the correction for constant sensor errors with the
ordinary paired readout on the same motion and timing. In a Windows
rehearsal with simulated gauges, the drum moved **0.320 mm** after a
small reversal and Polar reported **0.319 mm**.

**Technical calculation.** Reproduce the emitted signal from both raw
packet streams before scoring holds and reversals. Score both paired
methods on their common available ticks against the same gauge. In the
rehearsal, the final-second hold error was about **0.002 mm** with the
correction and **0.167–0.231 mm** with the ordinary fit. A generated
test with imposed gauge disagreement reproduced every emitted tick and
still measured **0.800 mm** of held level error. Verify the assembled
mount before using the feedback in a wearer test.

**Sources.** [Run the paired gauge check](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-the-live-paired-tracker-against-a-displacement-gauge) · [Back strap bench program](https://github.com/GeorgeFejer91/breathing-polar/blob/main/experiment/polar-linkage-bench/README.md#score-the-paired-back-strap-using-the-same-gauge-program)

### How can we check that two Polars agree on time?

**Plain language.** Lock the sensors together and tap the mount in the
same four-tap pattern three times. The first two sets show how far apart
the clocks are and whether one clock runs faster. Use the third set to
check the alignment. If the readings are too far apart in time, shared
motion can show up as a change in breathing height.

**Technical calculation.** Match four impulses per set in each native
stream. Fit relative offset and rate from eight events, then score four
later events with the same fit. In a generated 200 Hz recording with
375 ppm relative drift and 45 ms of unequal delivery lag, the maximum
reserved residual was below **0.1 ms** on a shared simulated sample grid.
A **30 ms** clock jump failed the example **10 ms** limit without changing
the fit. The bench check still needs two physical H10 recordings.

**Sources.** [Run the two-sensor clock check](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#qualify-the-relative-clocks-of-two-polar-sensors) · [Polar device timestamps](https://github.com/polarofficial/polar-ble-sdk/blob/master/documentation/TimeSystemExplained.md)

### Can two Polars produce live feedback during a hold?

**Plain language.** The live readout compares the drum's angle with the
angle of its support. When both tip together, the tip cancels out. A change
in the drum's angle relative to the support still moves the feedback. In a
Windows software test, the readout stayed within **0.001 setup spans** of
both commanded heights for four seconds each, even beyond the setup marks.
It blanked when the support feed dropped out and recovered when it returned.

**Technical calculation.** At each 50 Hz tick, average a shared **30 ms**
sample window using only arrived data and the frozen clock map. In a separate
simulation with imposed changes in depth and pace, the pair reached
**r = 0.990** and phase locking of **0.976**. The drum sensor alone reached
**r = 0.807** and phase locking of **0.103** under the same shared tilt.
The reference was the imposed drum height. A hardware comparison still
needs an independent drum gauge and a wearer comparison against Vernier.

**Sources.** [Live instructions and benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#show-clock-aligned-feedback-from-two-polars) · [LSL clock behavior](https://labstreaminglayer.readthedocs.io/info/time_synchronization.html)

### Can we verify paired Polar feedback before scoring it against Vernier?

**Plain language.** Replay both raw Polar streams to verify the feedback
sent to the display. The audit uses the packets available at each original
feedback tick. Vernier sets its own three reference levels from marks taken
before the test. Those levels are used only for scoring.

**Technical calculation.** The Windows software loopback reproduced **686**
feedback ticks exactly from raw data packaged in an XDF. A separate generated
recording gave a mean absolute error of **0.400 setup spans** during a four-second hold
even though the emitted Polar signal replayed exactly. The exporter
rejected a changed output shared by the signal and display logs and a
support packet assigned before receipt. A wearer recording is needed to
measure the paired method's actual agreement with Vernier.

**Sources.** [Run the paired export and audit](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#audit-paired-polar-feedback-against-vernier)

### Can the paired setup sustain four seconds of visible feedback?

**Plain language.** Before a wearer test, the live check can confirm that
the display stays visible without clipping for four seconds. It also
checks that the two Polars are still streaming from the same connections
used to align their clocks, and that Vernier and airflow are sending samples.

**Technical calculation.** Check both raw stream identities and packet
sequences. Use the live Polar capture, receipt, inference and emission
times to check timing. Measure consecutive visible and unclipped display
swaps within the chosen gap limit. The Windows rehearsal found all
eight outlets and about **5.9 seconds** of uninterrupted simulated
display feedback. It rejected repeated blanks and a stale support stream
identity. The generated XDF reproduced **686** emitted ticks exactly.
The rehearsal used simulated references and display swaps. Physical
timing and voluntary holds require wearer recordings.

**Sources.** [Run the paired live check](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-both-polar-inputs-before-a-paired-wearer-take) · [LSL stream discovery and collection](https://labstreaminglayer.readthedocs.io/info/intro.html)

### What changes when two Polars average over a longer window?

**Plain language.** Averaging more samples steadied the feedback during
simulated holds. With a 60 ms window, hold error was **0.050 mm**, compared
with **0.061 mm** for 30 ms. The 60 ms window still recovered **0.476 mm**
of an imposed **0.48 mm** adjustment.

**Technical calculation.** On 39 reserved standing trials with simulated
Polar packets and unequal delivery, the 60 ms window raised phase locking
from **0.797 to 0.891**. Its waveform correlation with recorded spirometry
fell from **0.807 to 0.796**. A 120 ms lead brought correlation to **0.840**
and phase locking to **0.616**. The live tracker can record a fixed averaging
window for the physical comparison. Vernier agreement and wearer control
require new recordings.

**Sources.** [Reproduce the live-window comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-paired-averaging-windows-and-short-timing-corrections) · [Standing camera and spirometer dataset](https://salford-repository.worktribe.com/output/5333692/accuracy-of-depth-camera-estimations-of-tidal-volumes)

### What does the support Polar add on the same breath?

**Plain language.** The export can reconstruct what the drum's Polar would
have reported by itself. One estimate uses the same samples as the pair.
The other uses the newest drum samples available at each feedback update.
The comparison also scores how much each trace rises and falls. A trace
with half the breathing depth can still have **r = 1.00**.

**Technical calculation.** In an imposed-motion test, the paired median
rise gain was **0.873**, compared with **0.407** from the same rotor samples
alone. Fall gains were **0.830** and **0.859**. The scorer compares waveform
and phase on common ticks and derives depth gains at the Vernier turning
points on fully covered breaths. In the standing replay with simulated
uneven delivery, the newest drum-only trace reached **r = 0.842** against
recorded spirometry, compared with **0.807** for the pair. In a separate
simulated tipping hold, height error was **0.061 mm** for the pair and
**3.487 mm** for the drum alone at the same times. A new wearer take is
needed to measure these effects against Vernier.

**Sources.** [Run the same-trial comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-the-paired-readout-with-the-same-drum-polar-alone) · [Standing camera and spirometer dataset](https://salford-repository.worktribe.com/output/5333692/accuracy-of-depth-camera-estimations-of-tidal-volumes)

### Can estimating a late support reading help?

**Plain language.** Estimating the support’s motion can let the display use
a newer drum measurement. During a simulated sudden tip, a straight-line
estimate made a steady hold appear to move by up to **2.493 mm**.
Checking the estimate against recent measurements reduced that error to
**0.267 mm**. Waiting for measured samples from both sensors kept it to
**0.086 mm**.

**Technical calculation.** Test forecasts up to 100 ms ahead during
uneven delivery. On 39 reserved standing trials with simulated Polar
packets, linear prediction changed correlation with recorded spirometry
from **r = 0.804 to 0.811**, while depth correlation fell from **0.716 to
0.704**. A check on the change in displayed height improved phase
locking to **0.859** and gave waveform **r = 0.804**.

**Sources.** [Run the prediction comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-predictions-for-a-late-support-packet) · [Differential accelerometer study](https://www.mdpi.com/1424-8220/22/24/9953)

### Do matching packet boundaries make the pair faster?

**Plain language.** Two sensors can agree on when each measurement happened
and still send their packets at different points in time. In the quiet-radio
replay, lining up the packet boundaries reduced the median age of the
feedback from **169 ms to 135 ms**. All twelve simulated four-second holds
kept feedback. With the recorded Wi-Fi interference delays, the paired
output went blank at least once during every simulated hold at each offset.

**Technical calculation.** Apply separately recorded H10 receipt patterns
to simulated paired 200 Hz streams with 36 samples per packet. On 39
reserved standing trials, waveform agreement with recorded spirometry
reached **r = 0.865** with aligned boundaries and **0.843** with a 90 ms
offset. The bench clock check now reports packet-boundary separation on
the calibrated device clocks, including how it changes over the capture.

**Sources.** [Run the packet-boundary comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-aligned-and-staggered-polar-packet-boundaries) · [Polar device timestamps](https://github.com/polarofficial/polar-ble-sdk/blob/master/documentation/TimeSystemExplained.md)

### Does a short lead from paired samples improve feedback?

**Plain language.** We tested whether the tracker could show a breath
change sooner by checking whether the latest three measured heights
were all moving in the same direction. It raised waveform correlation
with recorded spirometry from **0.865 to 0.872** in the aligned-packet
simulation. Phase locking fell from **0.868 to 0.812** with the
40 ms lead. It detected the small adjustment after an imposed hold at
the same median time as the measured trace.

**Technical calculation.** Compare three consecutive 30 ms windows
containing only co-timed samples from arrived packets. Advance by the
smaller agreeing slope after applying a noise margin. When the signal
is steady, the lead is zero. Every method kept all twelve simulated
four-second holds even during a sudden shared tip. Lowering the margin
increased the worst settled hold error from **0.079 to 0.093 mm** across
the two motion scenarios. The development score favored the measured
trace. The waveform comparison used 236 recorded expirations and a
simulated Polar tracker. Wearer control still needs a Vernier recording.

**Sources.** [Run the paired lead comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-a-short-lead-from-paired-samples-that-already-arrived) · [Standing camera and spirometer study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13611248/)

### Does a middle guide help the paired back strap?

**Plain language.** A strap that crosses the back in a straight line
measures how far apart its two anchors move. A raised guide adds a
third point that can move during a hold. In the simulation, raising
the guide gave a small improvement in following the breathing waveform.
When the guide alone moved 2 mm during a hold, it caused about 0.43 mm
of false breathing movement. The straight strap showed no false step
and still picked up the next small change in strap length.

**Technical calculation.** Compare four modeled paths over the same
236 recorded expirations from 13 reserved participants. With aligned
packet boundaries, the straight and raised-guide paths reached
spirometry waveform **r = 0.865 and 0.869**, phase locking **0.868 and
0.857**, and normalized fall gain **0.896 and 0.866**, respectively.
All paths kept feedback through both simulated four-second holds. New
wearer recordings with Vernier are needed to measure actual breath holds
and voluntary changes in depth and pace under Polar feedback.

**Sources.** [Run the paired strap-path comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-back-strap-paths-with-paired-polar-timing) · [Standing camera and spirometer study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13611248/)

### Can a weighted pivot stay level while the wearer moves?

**Plain language.** A small weight below the mount's pivot can help
keep the Polar level when the support tips. The modeled pivot passed
all **446** steady holds under recorded torso motion. The fragile part
was the cord pull. An opposing torque of **0.025 mN·m** preserved all
**444** small reversals, while **0.100 mN·m** left only **14 of 444**
large enough to count. The same pull caused zero false settled steps
when the strap stayed at a fixed length. A bench test needs to check
both conditions so it can catch real movements that disappear.

**Technical calculation.** Model a 75 g assembly with its center of
mass 25 mm below the pivot. Use the 3:2 drive and 0.10 mm of modeled
play. Require the 0.48 mm commanded reversal to produce at least
0.24 mm at the readout. With the lightest damping, recorded standing
spirometry gave waveform **r = 0.842** and phase locking **0.872**
under uneven delivery, using the simulated drum and H10. The cord
loads are simulated. The bench target is to measure the net load
on the assembled pivot and verify small, held changes in both directions.

**Sources.** [Reproduce the weighted-pivot comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-a-gravity-weighted-support-under-cord-load) · [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3) · [Bench load check](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#check-cord-load-on-a-weighted-pivot)

### Does sideways motion make a held level move?

**Plain language.** We used recorded sideways movement from 13 people
standing to test the simulated Polar back strap. With a rigid mount,
adding that movement made the display show a false step in **14 of 444**
fixed-length controls, up from **2 of 444**. The lightly damped pivot
showed **zero** false steps within one second and picked up
**441 of 444** commanded adjustments in the simulation. It passed
**445 of 446** four-second holds. This favors testing the lightly damped
pivot on the physical mount.

**Technical calculation.** Estimate lateral acceleration from the optical
strap-anchor midpoint and replay it along with the recorded torso roll.
Hold the strap length fixed for the controls and move it by **0.48 mm** for
the matched reversals. Detect a step of at least **0.24 mm** using completed
200 Hz Polar packets with simulated uneven delivery. Across 39 recorded
standing trials, waveform agreement against spirometry stayed near
**r = 0.842** with phase locking **0.872**. The Polar signal, hold and
reversal movements were simulated. Changes in cord load were excluded.

**Sources.** [Reproduce the translation comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#replay-measured-sideways-motion-through-the-weighted-pivot) · [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3) · [Moving-base bench check](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#check-sideways-translation-with-fixed-strap-length)

### What if the cord pulls while the wearer moves sideways?

**Plain language.** When we modeled cord pull and sideways motion together,
putting the mount’s center of mass farther below its pivot helped small
adjustments stay visible. At the same cord load, **390 of 444** simulated
adjustments and their fixed-length controls passed with the center of mass
50 mm below the pivot, compared with **317 of 444** at 25 mm. Six controls
still showed false steps after the first second with either mount. More
damping, selected on eight separate participants, improved the loaded
result to **403 of 444** with one false step. It slightly reduced the
number of adjustments detected when the cord carried no added load.

**Technical calculation.** Apply an opposing torque of **0.050 mN·m**
during a **0.48 mm** reversal and the matched fixed-length control. Require
at least **0.24 mm** of correctly directed movement by one second and
at the end of the hold. Reject sustained false steps anywhere in the
four-second control. Use recorded torso roll and sideways acceleration
estimated with a 25-sample optical window. With a 41-sample window, the
light-damping comparison gave **429** and **444** passing pairs at 25 and
50 mm. The more damped 50 mm mount passed **437** in that same condition.
The torque and Polar outputs were simulated. The standing waveform
comparison without added torque gave **r = 0.842** against spirometry for
both offsets at light damping.

**Sources.** [Reproduce the combined-motion comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#combine-sideways-motion-and-opposing-cord-pull) · [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3) · [Moving-base bench check](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#check-sideways-translation-with-fixed-strap-length)

### Can mount friction hide a small breath adjustment?

A bearing that sticks can carry body tilt into the Polar reading.
In the model, increasing the torque needed to start the bearing from
zero to **0.40 mN·m** reduced passing small adjustments and their
fixed-length controls from **412 to 356 of 444**. Eight controls
showed false movement. The smallest retained movement dropped from
**0.247 to 0.148 mm**, below the **0.24 mm** threshold.

The simulation applied the same **0.48 mm** reversal and **0.050 mN·m**
opposing cord load to measured standing torso motion. Overall
waveform correlation against spirometry stayed near **0.84** across the
friction settings. The Polar packets and bearing forces were modeled.
The bench protocol measures starting torque and tests whether the
assembled mount preserves small adjustments through a four-second
hold. [Simulation and results](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-how-bearing-friction-affects-a-weighted-polar-mount)

### Does adding damping help when the mount sticks?

Among 12 simulated settings, a center of mass **50 mm** below the pivot
gave better results than **25 mm** in the development recordings.
Heavier damping also improved the worst development result, from
**168 to 174 of 228** passing adjustment-and-hold pairs.

That damping advantage disappeared in the reserved recordings. With
the shorter motion estimate, opposing cord load, and **0.40 mN·m**
of starting friction, passes fell from **356 to 354 of 444** and false
steps during fixed-length holds increased from **8 to 13**. Waveform
correlation against spirometry stayed near **0.84**. The bench procedure
now measures how strongly the cord housings pull the carrier as the
chassis tilts. [Selection and test results](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#select-a-weighted-mount-setting-with-bearing-friction)

### How can the weighted pivot be tested with a real H10?

**Plain language.** Two printable parts attach a weighted support to the
existing bench fixture. The H10 still turns when the cord moves, and the
support can swing independently when the fixture tilts. The weight slides
along a slot so the same assembly can be compared at different balance
points. The brackets keep both cord guides on the moving support.

**Technical calculation.** The CAD uses two sets of bearings on separate,
coaxial 5 mm shafts. At the 15 mm winding radius, the geometry was checked
through ±20 mm of cord travel and ±12° of support swing. A deliberately
offset cord made contact in the clearance check. The printed fit, damping,
and readout during a physical four-second hold still require measurement.

**Sources.** [Assembly and printable parts](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#assemble-the-adjustable-weighted-pivot) · [Combined-motion benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#combine-sideways-motion-and-opposing-cord-pull)

### Can Polar preserve breath height when the drum shaft tips?

**Plain language.** The default three-mark setup can underestimate a large
drum movement when the shaft is inclined. The new option uses the same three
Polar readings to learn the plane the drum turns in. At a fixed **45°**
inclination, simulated hold error fell from **2.13 to 0.12 mm** near the
ends of the drum’s 40 mm travel. When the shaft inclination varied by **±12°**,
the error fell from **5.89 to 0.14 mm**. The smaller of the two measured
adjustments in that test was **0.46 mm** for a **0.48 mm** command.

**Technical calculation.** Fit a plane to the low, middle, and high gravity
directions at **−4, 0, and +4 mm**. Use the signed two-axis angle in that
plane for both anchors and live samples. Run matched generated **200 Hz**
packets with **2 mg** noise through the 50 Hz last-30-ms readout. The hold
errors are 95th percentiles over the final three seconds of the **±20 mm**
holds, summarized by the median across 12 trials. The results describe
simulated drum movement. Physical measurement and wearer validation remain
pending.

**Sources.** [Simulation and calibration](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#calibrate-the-drum-around-its-measured-shaft) · [Bench recording command](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#calibrate-the-wide-drum-at-an-inclined-shaft)

### Can a six-face calibration preserve held drum height?

**Plain language.** A waveform can follow the timing of the breath closely
while showing the wrong height during a hold. In a simulated drum with
changing shaft angle, waveform correlation stayed near **0.999**, while a
six-face sensor calibration reduced held-height error from **0.889 mm** to
**0.212 mm** with 1° of setup-pose error. It retained **0.438 mm** of a
**0.48 mm** reversal. With 3° of setup-pose error, correcting only the
sensor zero and each axis's gain gave **0.416 mm** hold error, compared
with **0.526 mm** for the full correction.

**Technical calculation.** Use six stationary directions to estimate the
accelerometer's zero, axis gains and cross-axis response. Check the fit
on separate known directions before using it on a live sensor. In a
separate simulation, 24 reserved Vernier waveforms drove the virtual drum
as known displacement. Correlation between simulated Polar output and
that displacement rose from **0.9871 to 0.9887**. The next physical check
uses stationary poses, measured drum travel and holds. Wearer control
still needs a session with Polar feedback.

**Sources.** [Simulation code](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_sensor_affine.py) · [Six-face simulation and results](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-axis-gain-and-cross-axis-errors-on-the-polar-drum) · [Physical capture procedure](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#audit-the-sensor-in-six-stationary-orientations)

### Can Polar calibrate without measuring the setup angles?

**Plain language.** When the H10 is resting, turning it changes how gravity
is divided among its three axes. The total strength should stay the same.
The new fit uses that fact to correct the sensor from 18 stationary readings
without measuring their angles. With **8°** of pose placement error in
simulation, held drum-height error was **0.100 mm** with this fit and
**1.333 mm** with the six-face correction that used the nominal angles.
The new fit measured **0.477 mm** of a **0.48 mm** reversal.

**Technical calculation.** Fit a three-dimensional ellipsoid to the median
XYZ readings. Subtract its center and use its shape to scale measurements
back to constant gravity strength. The three marked drum positions define
the tracking axis after that correction. Scores use the 95th percentile of
absolute error during the settled portions of four-second holds at ±20 mm,
then the median across eight simulations. Separately, using the 24 reserved
Vernier traces as the virtual drum's input gave **r = 0.9888** and
**PLV = 0.9996**. Physical drum accuracy and wearer control with Polar
feedback still need to be measured.

**Sources.** [Simulation and fit](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#fit-drum-sensor-calibration-without-measured-pose-angles) · [Stationary capture procedure](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#calibrate-using-stationary-poses-without-measured-angles) · [Ellipsoid calibration method](https://www.st.com/resource/en/design_tip/dt0059-ellipsoid-or-sphere-fitting-for-sensor-calibration-stmicroelectronics.pdf)

### How are the stationary calibration poses recorded?

**Plain language.** Connect the H10 through Polar Stream Mini and follow
the terminal prompts. Rest the sensor roughly in each indicated
orientation and press Enter. The command keeps **18 calibration poses**
and **four check poses** that are held out of the fit. If the sensor moves
or the stream drops out, the command prompts for that pose again.

**Technical calculation.** Record raw XYZ from complete OSC packets for
**1.5 seconds** per pose by default. Require at least 12 finite samples.
The default movement check allows up to **15 mg** at the 95th percentile
of XYZ distance from the window's median vector. Save the raw readings,
window times and measured variation for the calibration audit.

In a software test through the OSC input, a moving pose triggered a retry.
The audit reduced the worst gravity magnitude error from **31.87 to 0.68 mg**
across the four check poses. The packets used a simulated sensor response.

**Sources.** [Live capture code](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/capture_polar_calibration.py) · [Capture and fitting commands](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#calibrate-using-stationary-poses-without-measured-angles)

### Can the live tracker apply that calibration?

**Plain language.** The OSC tracker can load the H10's stationary calibration
before fitting the three drum marks. It then uses the same fixed correction
on each packet while tracking. The recording keeps the original accelerometer
readings so the displayed values can be checked later.

**Technical calculation.** Apply the saved XYZ offset and response matrix
to the raw setup captures and each completed packet. At 200 Hz, the 30 ms
readout averages the six latest corrected samples. At each 50 Hz tracker
update, the angular map uses the original three marked positions
to scale the latest available measurement. The XDF audit rebuilds the
setup and checks the emitted levels on the recorded inference clock.

In a software rehearsal using the live OSC input, error during simulated
holds fell from **1.56 mm to 0.085 mm** on the same recorded packets. The
audit reproduced **all 1,519 captured tracker updates** exactly. The next
check measures the actual drum's travel with an independent gauge.

**Sources.** [Live tracker and exact replay](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#run-the-rotor-sensor-correction-on-live-packets) · [Bench recording command](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#calibrate-using-stationary-poses-without-measured-angles)

### Can one recording compare calibrated and raw Polar estimates?

**Plain language.** Record the calibrated tracker and the drum gauge once.
The replay calculates what the same tracker would have reported from the
original accelerometer readings before correction. Both estimates can be
scored against the same physical motion, even when the drum moves a little
differently each time you repeat a hold.

**Technical calculation.** Fit a second scale from the three uncorrected
drum-mark captures. Apply the same packet window and readout on the
original inference clock. Score both estimates where they have a value.
With a wearer recording, the scorer uses shared Vernier samples and can
compare phase locking and depth on breaths covered by both traces.

In a software rehearsal with a simulated gauge, the two estimates shared
**1,446 valid tracker updates**. In the last second of the high hold,
95th-percentile absolute height error fell from **0.601 to 0.089 mm**. In
the low hold it fell from **0.990 to 0.081 mm**. The calibrated signal
would drive feedback in this comparison. Testing how a wearer responds
to it requires a live session.

**Sources.** [Shared-packet scoring and results](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-the-correction-with-uncorrected-polar-on-the-same-recorded-ticks) · [Gauge recording and scoring](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#calibrate-using-stationary-poses-without-measured-angles)

### How small a reversal can the Polar drum resolve?

**Plain language.** A small change in breath height first has to move
the drum, then the Polar has to pick up that movement. Mechanical
play can absorb the first part of a reversal before the drum turns.
At a 30° shaft inclination, rounding alone could hide up to **0.024 mm**
of modeled drum travel. Giving the linkage **0.050 mm** of play had a
larger effect on the small reversals we tested.

**Technical calculation.** Round each predicted gravity component to
whole milligravity across ±20 mm of modeled drum travel. Replay
variation from the two original 100 Hz Polar rest recordings and
average the samples in each completed 360 ms packet. For an ideal
**0.240 mm** reversal, **135 of 144** paired tests passed with 0.025 mm
of play and **46 of 144** with 0.050 mm. Passing requires a timely
turn, 80–120% of the command at the held level, and a quiet
fixed-length control. The commands and the fixture movement were
simulated. The physical comparison uses separate tape and drum gauges.

**Sources.** [Reproduce the reversal and resolution benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#separate-drum-quantization-packet-variation-and-linkage-play) · [Bench comparison](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#measure-small-reversals-before-changing-the-readout)

### How does packet averaging affect entry into a hold?

**Plain language.** A longer average includes more of the motion
that happened just before a hold. It can take longer to reach the new
height. In a software rehearsal, the 30 ms and whole-packet readouts
both reached the held height, but the whole-packet readout had more
error in the first second.

**Technical calculation.** Reproduce the original Polar output from
its raw XYZ packets and recorded inference ticks. Compare 30 ms,
60 ms, 120 ms, and whole-packet averages only on ticks valid for all
four. A generated 200 Hz recording gave **931 shared valid ticks**.
The low hold's first-second error at the 95th percentile was
**0.039 mm** with 30 ms and **0.082 mm** with a whole packet. All
four finished within **0.001 mm** of the simulated drum position and
preserved the same **1.23 s** gap. The fixture scorer can now make
that comparison against a measured drum in one physical recording.

**Sources.** [Replay and scoring procedure](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#score-the-single-input-back-strap) · [Bench recording command](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#run-the-single-input-back-strap-check)

### Can tilt along the shaft distinguish a lean from a breath?

**Plain language.** A breath turns the drum around its shaft, leaving the
acceleration measured along that shaft unchanged. A lean can change that
component. We used the difference to estimate how much the support had
turned. With a simulated lean in the same direction as setup, the largest
late-hold error fell from **2.447 to 0.570 mm**. With the opposite
relationship between the two angles, it rose from **2.463 to 4.372 mm**.

**Technical calculation.** Fit a fixed slope from inclination to projected
rotation while the drum is locked at the middle mark. Use a 0.5° ridge and
require at least 0.5° of inclination change for the fit. Subtract the
slope times the current change in inclination from each measured angle.
Model a 15 mm drum with 3:2 reduction and 0.10 mm of play. Compare half
and full correction using the final 30 ms of each 36-sample modeled 200 Hz
packet and a 10 Hz output. With one quarter of measured standing
support motion applied to the virtual mount, full correction changed
successful 0.48 mm reversal pairs from **441 to 442 of 444**. With full
transfer, it changed passes from **356 to 352 of 444** and false control
steps from **29 to 34**. Median waveform r against standing spirometry
stayed near **0.82**. The cameras and spirometer recorded human movement.
The drum, reversals and Polar samples were modeled.

**Sources.** [Reproduce the locked-drum comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#correct-drum-height-from-the-tilt-along-its-shaft) · [Standing camera and spirometer recordings](https://salford-repository.worktribe.com/output/5333692/accuracy-of-depth-camera-estimations-of-tidal-volumes) · [Accelerometer inclination geometry](https://www.analog.com/en/resources/app-notes/an-1057.html)

### Does moving the H10 away from the axle distort small adjustments?

**Plain language.** A sensor off the axle feels extra acceleration as
the drum speeds up or slows down. With a simulated sensor **20 mm** above
the axle, the direct readout differed from the centered one by up to
**0.198 mm** during a fast **0.48 mm** reversal. The short prediction
increased that difference to **0.945 mm**. The smaller settled reversal on
the direct readout was **0.454 mm** at either location.

**Technical calculation.** Model the inward and tangential acceleration
at the sensor using angular speed, angular acceleration and the offset.
Use a 15 mm drum, 3:2 reduction for the simulated bench, and the same
200 Hz, 36-sample packets and variable receipt timing at every position.
Estimate motion within each completed packet to subtract its modeled
acceleration. This reduced the largest difference at a large hold entry
from **0.268 to 0.132 mm**, and the difference during the fast small step
rose from **0.198 to 0.355 mm**. Driving the model with recorded chest and
waist tape data, deep-breath correlation with integrated airflow for the
short prediction was **0.910** on the axle, **0.892** above it and **0.890**
with correction. The actual H10 mounting offset remains to be measured.

**Sources.** [Reproduce the sensor placement comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-acceleration-from-an-h10-mounted-away-from-the-axle) · [Circumference and airflow recordings](https://physionet.org/content/pressure-flow-circum-cpap/1.0.0/) · [Fixed-axis rotational acceleration](https://openstax.org/books/university-physics-volume-1/pages/10-3-relating-angular-and-translational-quantities)

### Can Polar limit prediction when the mount throws off tilt?

**Plain language.** A prediction can make the feedback move sooner. It
can also make a small adjustment look much larger than it was. With
the simulated H10 **20 mm** above the axle, a fast **0.48 mm** adjustment
overshot by as much as **1.633 mm** with the full prediction. Reducing the
prediction when two height estimates disagreed lowered that overshoot
to **0.147 mm**. The direct readout reached the same overshoot and was
steadier during the hold.

**Technical calculation.** Use the two Polar acceleration axes in the
modeled drum plane to estimate tilt over the last **30 ms** of each
received packet. Keep that measured height and taper the timing addition
linearly to zero as the largest gap from either motion-corrected height
reaches **1%** of the fixed Polar setup span. The direct readout varied by
up to **0.054 mm** in the last
second of the simulated hold, compared with **0.240 mm** under this rule.
Checking that the predictions pointed in the same direction left the
worst overshoot unchanged. With recorded chest and waist tape driving
the virtual mount, median deep-breath correlation with integrated airflow
across **19 people** and three packet timings was **0.877** direct,
**0.879** with the height check and **0.892** with the full prediction.
Measuring agreement with Vernier and voluntary control still requires a
wearer session with Polar-driven feedback.

**Sources.** [Reproduce the prediction comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#limit-prediction-when-the-rotor-measurements-disagree) · [Benchmark code](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_guard_rotor_prediction.py) · [Circumference and airflow recordings](https://physionet.org/content/pressure-flow-circum-cpap/1.0.0/)

### How much of the latest Polar packet should we average?

**Plain language.** Averaging the last **60 ms** of Polar acceleration
improved correlation with Vernier from **0.500** to **0.537** across 24
reserved pilot trials. In the simulated mount, a fast **0.48 mm**
adjustment overshot by **0.081 mm** with the 60 ms average and **0.147 mm**
with the 30 ms average. Both took a median **0.50 s** to confirm the
adjustment, including the time required to check that it persisted.

**Technical calculation.** Average the latest 10, 20, 30 or 60 ms of
XYZ within each received Polar packet, then apply the same fixed setup
tilt map at **10 Hz**. Also test 30 and 60 ms with more weight on newer
samples or with a line evaluated at the last sample. The 60 ms average
raised pilot phase locking from **0.843** to **0.885** and passed the
steadiness criterion in **1 of 12** low Vernier windows. In a separate
test driven by recorded chest and waist movement, the virtual H10 was
20 mm above the axle. Median deep-breath correlation with integrated
airflow fell from **0.877** to **0.870**. The pilots used Vernier-driven
feedback. The physical comparison will test both averages with
synchronized Polar and Vernier.

**Sources.** [Plot both averages with Vernier](../../?plot=control&readout=control_packet_mean_30ms&readout=control_packet_mean_60ms&pilot=1&condition=normal&repeat=5#waveform-comparison) · [Reproduce the packet comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#measure-height-at-the-end-of-each-completed-packet) · [Benchmark code](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_packet_endpoint.py) · [Circumference and airflow recordings](https://physionet.org/content/pressure-flow-circum-cpap/1.0.0/)

### Can one bench recording compare both Polar averages?

**Plain language.** A single bench recording can now compare the
**30 ms** and **60 ms** Polar averages against the same displacement
gauge. It uses the packets the tracker actually processed at each
update. In a software loopback with a simulated gauge, both averages
settled at the high and low hold levels.

**Technical calculation.** Match each raw XYZ packet to its recorded
inference tick and reproduce the four live readouts and their gaps.
The generated recording reproduced **1,010** ticks with zero error.
At **200 Hz**, average the last **12 samples** of each confirmed packet,
then use the same fixed Polar tilt map and score against the gauge on
the original output clock. Both averages had **931** usable ticks.
At the high hold, first-second error at the 95th percentile was
**0.024 mm** with 30 ms and **0.032 mm** with 60 ms. Last-second errors
for both imposed holds were below **0.001 mm** with either average.
The physical test still needs the assembled mount and measured travel.

**Sources.** [Record and score the comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#score-the-single-input-back-strap) · [Exact packet audit code](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/packet_feedback_audit.py)

### Can the 60 ms Polar average drive the live display?

**Plain language.** The **60 ms** average is now selectable as live
feedback. The dot follows the measured tilt and stays at the same
height while that tilt is steady. The tracker records the **30 ms**
average alongside it, using the same Polar setup, so both traces
can be scored against Vernier.

**Technical calculation.** At **200 Hz**, average the last **12 XYZ
samples** of each confirmed packet for the 60 ms reading. Apply the
fixed signed tilt map and keep the result until the next accepted
packet or a dropout. The export checks which average actually drove
the display and reproduces both estimates from the consumed packets.
A software loopback reproduced **1,014** ticks with zero replay error
and held levels above and below the setup marks. Wearer control and
Vernier agreement still require a synchronized human session.

**Sources.** [Run the live comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#run-the-30-and-60-ms-averages-as-live-feedback) · [Tracker implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_voluntary_tracker.py)

### Does varying the Polar averaging window improve control?

**Plain language.** We tested whether a Polar estimate could use a short
average during a clear change and a longer average when movement was
uncertain. Across 24 reserved pilot trials, the fixed **120 ms** average
reached **0.568** correlation with Vernier and passed **2 of 12** quiet
windows for steadiness. Their mean height errors against Vernier were
**0.443** and **0.679** setup spans. The fixed **60 ms** average reached
**0.537** and passed **1 of 12**. It recovered **4 of 48** uncued pace changes,
compared with **1 of 48** for the 120 ms average.

**Technical calculation.** Average XYZ over the last **30 ms** and over
**60 or 120 ms** of each confirmed Polar packet. Give the short estimate
more weight when the last three 30 ms blocks show two tilt changes in
the same direction. Also test weights that account for sample noise or
require agreement with the previous packet. The noise-weighted 120 ms
blend reached **0.559** against Vernier and recovered zero pace changes.
In a simulated fast **0.48 mm** reversal, the fixed 120 ms average
overshot by **0.051 mm** and the fixed 60 ms average by **0.081 mm**.
The pilots used Vernier-driven feedback. Voluntary control still needs a
wearer recording with Polar driving the display.

**Sources.** [Reproduce the adaptive comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-fixed-and-adaptive-packet-averages) · [Benchmark code](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_adaptive_packet_means.py) · [Speed-adaptive filtering](https://gery.casiez.net/publications/CHI2012-casiez.pdf)

### Can the 120 ms average drive a live hold test?

**Plain language.** The **120 ms** Polar average can now drive the
feedback display during a hold test. If the measured tilt stays steady,
the estimate stays at the same height, even above or below the setup
marks. The tracker records **30 ms** and **60 ms** estimates alongside it
so their speed and hold accuracy can be compared on the same breaths.

**Technical calculation.** At **200 Hz**, average the last **24 XYZ
samples** of each confirmed packet and apply the fixed signed tilt map.
Keep the last confirmed estimate until a new packet or a gap. All three
outputs blank when the shared packet data are insufficient. A software
loopback reconstructed **1,013** ticks exactly and scored two generated
four-second holds. Hold accuracy and voluntary control on a person still
need a session with simultaneous Vernier and airflow.

**Sources.** [Plot all three averages with Vernier](../../?plot=control&readout=control_packet_mean_30ms&readout=control_packet_mean_60ms&readout=control_packet_mean_120ms&pilot=1&condition=normal&repeat=5#waveform-comparison) · [Run the live hold comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#run-the-120-ms-average-in-a-live-hold-comparison) · [Tracker implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/polar_voluntary_tracker.py)

### How can the bench locate the H10 sensing element?

**Plain language.** The part of the H10 that measures acceleration can
sit away from the center of its housing. The bench can find its position
relative to the axle by recording how the Polar readings
change while an independent gauge measures the actual drum rotation.
In a generated recording, the scorer recovered **11.96 mm by −7.95 mm**
from a sensor placed at **12 mm by −8 mm** in the drum's plane.

**Technical calculation.** Match native Polar XYZ samples to a drum
gauge through the independent four-contact timing mark. In the fitted
rotor plane, use gauge angle to account for gravity. Fit the remaining
inward and tangential acceleration as a function of angular speed and
acceleration. Choose the clock and offset on the first sweep. On a
separate faster sweep, the generated recording gave **1.19 mg** residual
with the fitted offset and **11.20 mg** with the centered model. The two
offset estimates differed by **0.17 mm**. Moving the sensor between
sweeps in a second generated recording produced a **13.56 mm** discrepancy
and failed the repeatability check. The actual H10's
position requires a physical bench recording.

**Sources.** [Reproduce the offset measurement](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#estimate-the-h10-offset-from-a-drum-gauge) · [Physical bench procedure](https://github.com/GeorgeFejer91/breathing-polar/blob/main/experiment/polar-linkage-bench/README.md#check-the-h10-position-relative-to-the-axle) · [Fixed-axis acceleration model](https://mechanicsmap.psu.edu/websites/12_rigid_body_kinematics/12-2_fixed_axis_rotation_vector/fixed_axis_rotation_vector.html)

### Can the feedback dot show a small change near a deep hold?

**Plain language.** The wide drum can move farther than the marks used
to set up the feedback. The display can now keep the same movement scale
through the full drum travel. In a simulation, a **0.48 mm** adjustment
during a high or low hold moved the dot a median **4 pixels** at the
default window size. The same input on the default display moved it a
median **1 to 1.5 pixels**. The setup guides stayed in the same place.

**Technical calculation.** With setup marks at **−4, 0, and +4 mm**, the
dot remains linear through **±22 mm** and compresses smoothly beyond
that. The test rendered the settled Polar estimate before and after each
adjustment near **±20 mm** in 12 simulations. At the smallest window size,
both median steps went from **1 to 2 pixels**. The new scale showed
movement in all 24 adjustments at both sizes. A wearer recording is
needed to find out whether people can use that movement as feedback.

**Sources.** [Reproduce the rendered comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_rotor_display.py) · [Set the fixed display scale](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#keep-the-full-drum-travel-linear-on-the-display)

### Can the bench detect a breath adjustment that the display hides?

**Plain language.** The bench recording now measures how hard the cord
pulls while a small movement is made and while the strap stays fixed.
In a generated recording, the strap moved **0.48 mm** and Polar showed
only **0.18 mm**. The fixed-length control moved **0.08 mm** the other
way. Subtracting the control gives a number above the detection threshold,
but that is more movement than the wearer would have seen. The report
flags the displayed movement as too small.

**Technical calculation.** Compare independently recorded force, carrier
angle, drum travel and the emitted Polar level on the same clock. Before
scoring, check that the move and control have matching load histories
and that the measured load opposes the motion. The scorer kept the raw
displayed step and measured variation and drift during the first four
seconds after the movement. Generated tests also rejected mismatched or
late loads and missing force or angle readings. Qualification of the
physical mount still requires a bench recording.

**Sources.** [Reproduce the loaded-reversal check](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#score-a-loaded-reversal-and-its-fixed-length-control) · [Bench recording procedure](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#check-cord-load-on-a-weighted-pivot)

### Did the two runs get the same sideways motion?

**Plain language.** The bench scorer now uses an independent position
encoder to check that the slide moved the same way during a small strap
adjustment and its fixed-length control. In generated recordings it
rejected a stationary control, a shift in the timing of the slide, and
missing encoder samples. It also caught a false movement that appeared
after the first second and an adjustment that faded before the hold ended.

**Technical calculation.** Compare encoder positions on the original
clock from one second before the marked change through the four-second
hold. Require the measured slide sweep and the difference between the
two traces to meet the configured tolerances. The Polar readout must
reach **0.24 mm** in the correct direction for **0.20 s** by one second
and retain that change at the end. The control must stay clear of sustained
false movement and end within the threshold. The serial bridge and XDF
scorer were tested with generated inputs. Physical qualification is pending.

**Sources.** [Recording and scoring procedure](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#record-and-score-the-slide-encoder) · [Scoring definitions and tests](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#score-matched-sideways-motion-and-the-full-hold)

### How do late or missing packets affect the back strap signal?

**Plain language.** When we made packets arrive unevenly, the readout using
the last 30 ms of samples showed every simulated small adjustment within
one second. At 200 Hz it took a median of 0.8 seconds. When packets went
missing around the change, no readout reliably showed it within one second.
The short forecast sometimes showed a change while the strap length stayed
fixed and the readout was still using measurements from before the gap.

| 200 Hz readout | Changes within 1 s with variable delay | False changes with packet loss |
|---|---:|---:|
| Live smoothed level | 442 / 444 | 0 / 444 |
| Live smoothed level with lead | 444 / 444 | 0 / 444 |
| Last 30 ms of samples | 444 / 444 | 0 / 444 |
| Last 30 ms with short forecast | 443 / 444 | 4 / 444 |

**Box breathing.** During a separate simulated four-second high or low hold,
packet loss blanked the 200 Hz output for 0.5 to 0.7 seconds in the first two
seconds of the hold. After recovery, the final two seconds stayed flat within
0.09 mm of the imposed height at both ±12 mm, beyond the ±4 mm setup range.
The box test used a fixed support.

**Technical calculation.** Send the 444 simulated 0.48 mm reversals and their
matched posture-only controls through the live packet readout. Use batches
of 36 rounded acceleration samples at 100 and 200 Hz, a 10 Hz output, 0.10 mm
of modeled play and one-quarter support tilt transfer. Add a repeating 20 to
160 ms delay, then also omit packets in a 0.95-second window around the
change. Count a response after three consecutive output updates at least
0.24 mm from baseline. With packet loss the median response for the last
30 ms readout was 1.5 seconds at 200 Hz and 1.7 seconds at 100 Hz.
This compares readout behavior under simulated delivery. Measure the
transport and compare the strap against Vernier during wearer-directed
breathing to assess biofeedback performance.

**Physical bench comparison.** The same bench recording can score all four
live readouts against an independent carriage gauge. The scorer checks that
the four readouts share the displayed output's original timestamps and gaps.
It reports each readout's reversal gain, hold height and drift, and
waveform and phase agreement. The scorer has been tested with synthetic XDFs.
The measured carriage and wearer results are pending.

**Sources.** [Reproduce the packet comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_straight_back_packets.py) · [Run the physical bench comparison](https://github.com/GeorgeFejer91/breathing-polar/tree/main/experiment/polar-linkage-bench#run-the-single-input-back-strap-check) · [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3)

### Which live readout best follows standing breathing?

**Plain language.** Predicting ahead made the waveform more similar to
recorded spirometry, but it picked out individual breathing cycles less
consistently. The smoothed readout without prediction scored best across
the development tests that also considered breath depth and height.
The comparison uses a simulated back-mounted Polar and breathing volume
recorded by spirometry from standing participants. The table shows
200 Hz sampling with variable delay.

| Readout | Waveform r | Phase locking |
|---|---:|---:|
| Smoothed (selected) | 0.717 | 0.970 |
| 25% lead | 0.764 | 0.909 |
| Last 30 ms | 0.820 | 0.873 |
| Full lead | 0.855 | 0.580 |

With variable delay, depth correlation was 0.720 for the chosen readout,
0.705 for the last 30 ms and 0.672 for full lead. They reproduced about
78%, 83% and 94% of the spirometer's normalized drop during exhalation.

With regular delivery, the chosen readout reached **r = 0.782**. The highest
simulated Polar waveform correlation was **0.881** with full lead, with
phase locking of **0.623**. The optical back width itself reached **0.886**.
With variable delay, the chosen readout's peak and trough errors were
**0.417 and 0.487** of an independently set spirometer range. These are
standing waveform comparisons against spirometry. The
[recorded Polar–Vernier comparison](#can-vibrations-shared-across-polar-axes-improve-feedback)
and the [four-second hold simulation](#how-do-late-or-missing-packets-affect-the-back-strap-signal)
provide different checks.

**Technical calculation.** Use the 3:2 drive with 0.10 mm of modeled play
and transfer one-quarter of the optically measured support angle. Set fixed
levels at the 5th, 50th and 95th percentiles of modeled rotor travel in the
first 20 seconds of the first recording. Scale spirometry independently.
Compare 36-sample packets at 100 and 200 Hz with regular arrival and
repeating delays of 20 to 160 ms, all updated at 10 Hz. Account for the
shared synchronization breath and score at the resulting clock alignment.
Choose among the 200 Hz readouts on eight development participants using
the weaker of the two delivery scores. Each score weights waveform r, depth
r, phase locking, fall gain agreement, and peak and trough height agreement
equally. The table uses 235 matched expirations in 39 trials from 13 reserved
participants. A physical Polar–Vernier comparison remains pending.

**Sources.** [Reproduce the standing packet comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_straight_back_packets.py) · [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3)

### Does a fixed prediction avoid false movement during packet loss?

**Plain language.** Estimate how fast the strap is moving only when the
latest packet and the change since the preceding packet point in the
same direction. Update the prediction when a new packet arrives. In the
back-strap simulation this made small movements appear slightly sooner
and prevented the false movements seen with the short forecast during
packet loss. The two recorded Polar–Vernier pilots favored the existing
vibration-corrected tilt readout.

| Readout | Simulated response with variable delay | False moves during loss |
|---|---:|---:|
| Last 30 ms | 0.8 s | 0 / 444 |
| Short forecast | 0.7 s | 4 / 444 |
| Fixed 60 ms advance | 0.7 s | 0 / 444 |

All three fixed advances kept the last two seconds of the simulated box
holds within 0.09 mm of the imposed high or low level after delivery
resumed. The 60 ms advance reached waveform **r = 0.829** and phase locking
**0.780** with variable delay against recorded standing spirometry. The
last 30 ms readout reached **0.820** and **0.873**. The smoothed readout
without prediction remained the development choice across the waveform,
phase and depth measures. On 24 reserved trials from the two actual H10
pilots, the 60 ms advance reached **r = 0.480** against Vernier. The
vibration-corrected Polar comparator reached **0.778**.

**Technical calculation.** Use the last 30 ms of each packet as the base
level. Compare it with the first 30 ms of the final 90 ms and with the
end of the preceding contiguous packet. Take the smaller signed speed
when they agree. Multiply by a fixed 60, 100 or 150 ms, then limit the
correction to 0.125 setup spans. The base level keeps its full range.
Apply the live freshness rules and preserve missing ticks. The reversal
bench uses 444 matched motion and no-motion pairs at 200 Hz. The standing
comparison uses 236 matched expirations from 13 participants reserved from
selection. The original 100 Hz pilots used Vernier feedback. A wearer
test is still needed for voluntary control under Polar feedback.

**Sources.** [Reproduce the fixed-advance comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_confirmed_packet_lead.py) · [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3) · [Original pilot data](../../data/)

### Would showing each Polar packet sooner improve the feedback?

**Plain language.** Showing a new packet on the next screen refresh
reduced the modeled wait after arrival from **50 ms to 8 ms**. In the
back-strap simulation with uneven delivery, correlation against recorded
standing spirometry rose from **0.802 to 0.840**. It barely changed the
actual Polar–Vernier replay, from **0.494 to 0.500** for the same readout.
The vibration-corrected comparator still reached **0.778**.

**Technical calculation.** Send the last-30-ms measurement through
10 Hz, 50 Hz or next-frame inference on a modeled 60 Hz display. With
variable delivery their standing phase locking was **0.870, 0.866 and
0.870**. All three displayed 444 simulated shallow reversals within one
second and had zero false responses in matched fixed-length controls.
After packet loss the median response took at least 1.42 s for every
schedule. Their simulated high and low holds settled to within 0.082 mm
of the input. All three failed the steadiness check on the 12 recorded
quiet Vernier windows. The standing waveform uses a modeled mount, and
the pilot receipt times were reconstructed. Actual on-screen timing and
wearer control still require the paired recording.

**Sources.** [Reproduce the display timing comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#show-each-complete-packet-on-the-next-display-frame) · [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3) · [Original pilot data](../../data/)

### Does a frozen tilt signal transfer from standing rest to a later task?

**Plain language.** We tested two accelerometers against chest and abdominal
respiration bands recorded in the same shirt. Faster simulated delivery
helped the Faros estimate at standing rest. During the later standing task,
it reproduced about a third of the shirt's rise and fall. Both shirt bands
agreed much more closely with each other during that later task. The result
supports testing a mount that measures expansion directly.

| Task | Faros r (chest / abdomen) | Band pair r |
|---|---:|---:|
| Standing rest | 0.381 / 0.462 | 0.798 |
| Level walk | 0.201 / 0.281 | 0.688 |
| Later standing task | 0.202 / 0.213 | 0.893 |
| Uphill walk | 0.166 / 0.219 | 0.813 |

**Technical calculation.** The table shows median signed Pearson r across
nine reserved wearers at the modeled 200 Hz setting, with 36 samples per
notification and 10 Hz display updates. Four other wearers selected the
axis rule and its sign. The first minute of acceleration setup in standing
rest set each wearer's center and scale. The table uses two minutes per
task on the archive's ECG-aligned clock. With modeled 100 Hz delivery,
Faros chest / abdomen r at rest was 0.359 / 0.396. At 200 Hz, its chest
phase locking was 0.638 at rest and 0.324 during the later standing task.
The Hexoskin accelerometer reached a maximum task median of 0.222 against
the chest band. The recordings have other accelerometers and shirt bands,
with no independently verified holds.

**Sources.** [Recordings, sensors and task timing](https://physionet.org/content/simultaneous-measurements/1.0.2/) · [Reproduce waveform and height scores](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-frozen-accelerometer-levels-against-two-shirt-respiration-channels)

### Does removing footsteps preserve the breathing waveform?

**Plain language.** In a new chest-accelerometer archive, we could
estimate stride duration within about **10 ms** from the chest signal.
Averaging over a stride reduced the typical free-walking error from
**1.218 to 0.676 setup spans** after removing each trace's average
height error for this comparison. The typical rises and falls retained
about **6%** of the belt amplitude. Subtracting a repeating stride
pattern retained just over half of it. It still left large height errors
and produced false movement after a simulated stop, including **0.550 spans** of error
in the fourth second of a hold.

**Technical calculation.** Use the **400 Hz RespiBAN** chest acceleration
and simultaneous belt signal from 14 people. Use four for the common
sign rule and reserve ten. Freeze each wearer's movement axis, center
and range from 30 seconds of rest. On modeled **200 Hz** packet delivery,
estimate stride duration from the last six seconds of acceleration
magnitude. Average across that duration or subtract a zero-mean pattern
learned from four completed strides. The separate gait channel identifies
walking intervals and checks stride estimates. No walking trial reached
**r = 0.90** with any readout. The reference here is the RespiBAN belt,
and the holds are generated inputs. Keep the standing or seated
posture-specific H10–Vernier test as the next wearer comparison.

**Sources.** [Reproduce the treadmill and simulated-stop checks](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#transfer-a-rest-calibration-to-treadmill-breathing) · [Molina Arias et al. treadmill recordings](https://doi.org/10.58032/AGH/D5WLM0)

### Does subtracting shared motion preserve breath depth?

**Plain language.** Two body-worn accelerometers can both move when the
wearer sways. We aligned their XYZ readings and tested whether subtracting
part of the second reading helped the first follow breathing. In simulation,
full subtraction kept **100%, 50%, or 0%** of the difference between high and
low four-second holds when the second sensor measured none, half, or all
of the breathing motion, respectively.

**Technical calculation.** Use the Faros and Hexoskin accelerometers with
modeled 200 Hz sampling. Average the last 120 ms of each 36-sample
notification and apply 0.12 s smoothing on the 10 Hz clock. Use seconds
15–75 of initial standing rest to align changes in the gravity planes and
freeze the scale. Data from four development wearers favored subtracting a
quarter of the aligned Hexoskin tilt on the Faros scale. Across nine
reserved wearers, this changed chest-band
r from **0.381 to 0.448** at rest and from **0.202 to 0.113** during the later
standing task. Resting breath-depth r was −0.009. Aligning during the
earlier walk and subtracting the full angle brought later standing r to
**0.264** and increased peak and trough errors to **4.071 and 4.001** setup
spans. These recordings used shirt respiration bands and different
accelerometers. They include no independently verified holds.

**Sources.** [Reproduce the paired comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#subtract-motion-shared-by-two-body-worn-accelerometers) · [PhysioNet recordings](https://physionet.org/content/simultaneous-measurements/1.0.2/) · [Differential sensing with two purpose-placed accelerometers](https://doi.org/10.1126/sciadv.abg3092)

### Can a frozen chest axis follow uncued breathing over time?

**Plain language.** We tested whether one minute of setup could let a
chest accelerometer follow uncued breathing through repeated periods
of standing and walking. The direction learned from four wearers often
pointed the wrong way for the other twelve. Even if we let the belt
choose the better sign after each minute, none of the tested
calculations reached 0.90 in any minute.

| Readout | Signed r | Absolute r |
|---|---:|---:|
| Shared vest axis | −0.083 | 0.376 |
| Setup band PCA | −0.229 | 0.354 |
| Setup SOBI | −0.112 | 0.288 |
| Setup breathing-band ratio | −0.275 | 0.325 |

**Technical calculation.** The Equivital archive recorded acceleration
at 256 Hz and chest expansion at 25.6 Hz on the same clock. Give each
estimate only the preceding 120 ms of acceleration. Use 60 seconds
from the first standstill to set the axis and scale. The shared
direction and polarity come from the four development wearers. The
other wearers use acceleration alone for their own setup. Use the
published group-motion boundaries to define the bouts. For the 619
complete minutes of later standstill, take the median within each wearer
and then across wearers. Absolute r allows the better sign in each
minute. Score 216 complete walking minutes separately.

The shared axis gave phase locking of 0.524 in later standstill.
Only 3 of 140 quiet four-second belt windows met both the height and
steadiness tolerances with that axis. Band PCA also passed three.
The performance had no instructed breath holds. In the 24 reserved
Polar H10 pilot trials against Vernier, the axis chosen by relative
breathing-band power reached **r = 0.461** and phase locking of 0.916.
It reproduced about 42% of the belt's rises and 43% of its falls.

**Sources.** [Original Equivital vest recordings and protocol](https://doi.org/10.5281/zenodo.21964815) · [Reproduce the standing and H10 comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-a-frozen-chest-axis-across-repeated-standstill-and-walking)

### Does acceleration history recover spontaneous breathing height?

**Plain language.** We tested whether following the last few seconds
of chest motion could recover how far someone inhaled or exhaled.
The new fit followed some of the changes, but the rise and fall were
much smaller than they were on the independently recorded belt.

**Technical calculation.** Read the three normalized Equivital
acceleration axes and the original acceleration magnitude. Compare
each current reading with readings from up to three seconds earlier.
Freeze the weights after training on four participants, then use
only acceleration for setup and tracking on 12 reserved wearers.
The selected three-second model gave median signed r **0.142** and
phase locking **0.370** across 619 later standstill minutes. It
recovered about **5%** of typical rise and fall height and passed
**0 of 140** quiet-window checks. Fitting the same causal inputs to
each minute's belt waveform in hindsight reached median r **0.746**,
with **55 of 619** minutes at or above **0.90**. Using the first half of
each minute to fit the weights and testing only on its later segment
gave median r **0.559**. The archive records
spontaneous breathing in an Equivital vest with its own thoracic belt.

**Sources.** [Reproduce the acceleration history benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-whether-past-acceleration-improves-the-standing-breathing-waveform) · [Original Equivital recordings](https://doi.org/10.5281/zenodo.21964815)

### Did both shoulders track belt movement during standing?

**Plain language.** These recordings followed people standing with
accelerometers on their shoulders and a belt around their chest.
Learning the relationship early in each recording did little to recover
the size of later breaths. The estimate moved about **2–3% as far as
the belt** on a typical rise or fall.

**Technical calculation.** Average both sensors' three axes over the
preceding 120 ms at 10 Hz. From seconds 20–100, fit a regularized linear
projection of the six axes and choose a time shift within two seconds
of the start-time offset. Freeze this fit for the later comparisons.
Across **57 later windows from 21 wearers**, median signed r was
**0.061** with the correct session's belt and **0.019** with the same
person's belt from their other session. Same-session phase locking was
**0.157**. Peak and trough errors were **0.495 and 0.521** belt setup
spans. Even refitting all six weights within each later window gave
median r **0.193** with the correct belt. This archive used Delsys
shoulder sensors and separately started SweetZpot belts. The recording
and clock check applies to those instruments and that placement.

**Sources.** [Original Headphones–Speakers recordings](https://doi.org/10.5281/zenodo.22040643) · [Reproduce the timing and waveform check](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-standing-shoulder-acceleration-against-the-same-session-belt)

### Does breathing tilt stay calibrated after a posture change?

**Plain language.** A torso sensor can keep time with breathing while its trace
moves in the wrong direction or sits at the wrong height. In a separate
overnight archive, keeping a saved tilt direction, center, and scale for each
setup posture gave **0.981 phase locking** and **0.195 signed correlation** when
those postures recurred. The trace moved about **1.32 times** as far as the
elastic band on rises and **1.34 times** as far on falls. In unfamiliar
postures those gains fell to **0.14 and 0.18**. High phase locking can survive
a direction reversal because the phase difference stays consistent.

**Technical calculation.** Compare five causal readouts from synchronized
ASPEN acceleration and elastic displacement. Set up on quiet early minutes
and freeze the settings before the second half of each recording. The
stored-projection method picks the closest setup posture from current
acceleration. The comparison used 354 matched minutes in recurring secondary
setup postures and 367 in unseen postures. A single fixed hinge reached signed
r = 0.590 in the recurring secondary postures, with larger errors in absolute
height. Even allowing hindsight polarity on every minute gave a median
absolute r of only 0.817 for the stored projections in that group. The archive
contains neither Vernier measurements nor instructed breath holds. In a
simulation with a known hinge, subtracting saved posture offsets recovered
two four-second levels beyond the setup range within 0.001 setup spans and
kept them flat. A wearer setup needs a deliberate rise to establish the
positive direction and a check of height after posture changes.

**Sources.** [Reproduce the comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-whether-a-breathing-calibration-transfers-across-postures) · [ASPEN archive](https://doi.org/10.6084/m9.figshare.33399838.v1) · [Acquisition and validation study](https://www.mdpi.com/2413-4155/8/9/233)

### Can posture calibration hold the right height?

In the ASPEN recordings, both elastic bands stayed steady and low for
**1,934 four-second intervals**. Across three wearers, none of the five
accelerometer mappings was both steady and close to the first band in
any of those intervals. Both tests used a tolerance of **0.10** of the
initial calibration range. The recordings contained zero qualifying high
intervals.

The two bands were within 0.10 of each other on their normalized scales
in **338** of the low intervals, all from one wearer. Of those, 201
were in unfamiliar postures.
The mapping that picked the closest saved posture was steady in **131 of
201** and passed the combined height and steadiness check in **0 of 201**.
The result comes from a garment accelerometer during sleep. The live
Polar comparison still needs airflow-verified high and low holds and a
Vernier height check after the wearer returns to the setup posture.

[Reproduce the steady-height check](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-steady-height-in-recurring-and-unfamiliar-postures)

### Does Polar return to the same height after a lean?

The wearer makes separate four-second holds high and low, breathes while
shifting position, then repeats both holds after returning to the starting
posture. An independent angle sensor verifies the shift and return.
Airflow verifies the four holds. Vernier measures their height while the
Polar calibration stays fixed.

In a generated recording, the scorer verified a **4°** lean and measured
a **0.18-span** error on return even though the high-to-low separation
was preserved. It also checks the actual screen, where clipping can
reduce how much of that separation the wearer can see. The test is ready
for a synchronized wearer recording.

[Operator markers and scoring procedure](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#score-holds-after-returning-to-the-starting-posture)

### Can a fixed sternum sensor follow breathing during speech?

**Plain language.** A separate recording lets us compare an upper-sternum
accelerometer with chest and abdomen belts while one person rests and
reads. The fixed accelerometer readout followed the chest belt well at
rest while lying down (**r = 0.978**) or seated (**r = 0.914**). The seated
changes were about **1.6 times** the belt changes on their respective
setup scales. During standing speech, accelerometer agreement fell to
**0.281**, while the two belts agreed at **0.934**.

**Technical calculation.** Freeze an accelerometer-only axis and scale
after a minute of rest in each posture. Replay through modeled 200 Hz
packets with a fixed offset from the archive’s task marks. In the actual
24 reserved H10–Vernier trials, adding a five-reading trailing median to
live rest + gain lowered signed r from **0.757 to 0.734**. The baseline
recovered **4 of 48** uncued pace changes, compared with **2 of 48** after
smoothing. The median preserved imposed four-second holds in simulation
with a 0.2 s step delay. The external recording used a different sensor,
and the user control goal still requires new wearer recordings.

**Sources.** [Original study](https://doi.org/10.1111/psyp.70021) · [Reproduce the two comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-a-fixed-sternum-axis-during-quiet-breathing-and-speech)

### Does looking at the chest improve the radar comparison?

**Plain language.** We checked whether an earlier comparison underestimated chest accelerometry because it used the radar example’s first distance channel. That channel is labeled 0 m in the archive, while the study places the chest about 0.5 m from the radar. Reading the nearest stored distance improved the median correlation in all four conditions. In seated rest it rose from **0.246 to 0.301**. The chest accelerometer calculation and the recordings in each comparison stayed fixed.

| Recorded condition | Matched recordings | Example 0 m bin | Closest to 0.5 m | Strongest nearby bin |
|---|---:|---:|---:|---:|
| Lying, at rest | 108 | 0.514 | 0.552 | 0.550 |
| Sitting, at rest | 105 | 0.246 | 0.301 | 0.301 |
| Lying, after exercise | 109 | 0.228 | 0.314 | 0.314 |
| Sitting, after exercise | 106 | 0.174 | 0.206 | 0.206 |

**Technical calculation.** In the public Movesense recordings, average the radar’s virtual channels at the selected range and unwrap their phase. Compare the original bin, the bin nearest the published chest distance (nominally 0.634 m), and the strongest bin from 0.20 to 0.85 m by median channel-averaged power during setup. Neither alternative uses acceleration to select the radar bin. Compare the same chest-accelerometer axis and fixed scale against each radar trace outside marked holds. The table shows median absolute Pearson correlation because anatomical polarity was unavailable. With the nearest bin, only one of 428 matched recordings reached absolute r of 0.90.

The nearest bin classified 78 seated holds as steady by the radar motion criterion, compared with 56 using the example’s bin. On the holds that all three radar choices classified as steady, the accelerometer’s median movement during four seconds was **0.186 setup spans** lying down and **0.258** sitting. Radar measures motion along its line of sight, and the archive contains Movesense acceleration. The Polar–Vernier comparison and airflow-verified wearer control still require the paired study.

**Sources.** [Reproduce the matched range-bin comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_movesense_radar.py) · [Radar placement and recorded protocol](https://doi.org/10.1038/s41597-026-07172-9) · [Versioned archive and reference example](https://doi.org/10.5281/zenodo.18599983)

### Does downweighting jolts make breathing feedback steadier?

**Plain language.** We tested three ways to keep a few unusual Polar readings from moving the feedback. They cleared brief jolts from simulated box-breathing holds. All three still moved the feedback by about a full setup span when we tipped the simulated sensor by two degrees without changing the breath. The filters preserved the chosen high and low levels during clean holds, including levels beyond the setup breaths.

**Technical calculation.** Use the three axes from each completed 36-sample Polar H10 packet. Compare the median of each axis, a mean favoring samples near the setup gravity magnitude, and a mean favoring samples near the packet’s median vector. In both weighted means, 25 mg of deviation gives half weight. Smooth the difference from ordinary tilt with a 0.22 s time constant and add it to the vibration-corrected trace. Freeze the Polar setup and use only Vernier for scoring. Correlation on 24 reserved trials was **0.7754–0.7775** versus **0.7777** for the original trace. Phase locking was **0.931–0.933**. All versions passed **0 of 12** quiet-window checks and recovered **2 of 65** pace changes.

In a separate Shimmer dataset with a chest impedance reference, nine people had matched lying recordings after exercise. With an earlier lying setup instead of a seated setup, median absolute correlation rose from **0.222 to 0.538** using the ordinary packet mean. One seated-setup clip had signed correlation **0.914** while the estimate moved through only **4.4%** of the reference’s setup-scaled swing. The two signals rose and fell together and the estimated swing was much smaller.

**Sources.** [Reproduce the packet and posture comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-packet-weighting-with-ordinary-body-movement) · [Independent Shimmer recordings](https://doi.org/10.5281/zenodo.17565754)

### Can two chest sensors separate a lean from a breath hold?

**Plain language.** Two virtual chest sensors made the feedback less sensitive to a shared lean. In the upright gravity model, a two-degree lean moved the paired estimate by **0.082 setup spans**, compared with **0.755** for one sensor. The paired estimate still reproduced only **28%** of the typical rise into a hold measured by the strain belt. It matched height and steadiness in **3 of 5** qualifying late hold windows, compared with **1 of 5** for one sensor.

**Technical calculation.** Model two three-axis accelerometers from markers on the front of the chest while participants lay on their backs. Align their gravity measurements from five setup poses, then take the signed angle between the two vectors in the breathing plane. Use the last 120 ms of each completed 100 Hz packet, a 0.22 s smoothing time constant, and a fixed scale from the first marked hold. With placement selected on other people, the paired method reached **0.755** signed correlation and **0.880** phase locking against the recorded strain belt on 19 later holds from seven people. In a separate simulated lean, using the newest available reading from each sensor while one was delayed by 120 ms increased the mean hold error from **0.023 to 0.143 setup spans**. Pairing readings from the same time restored lean rejection to **0.023 spans**, with belt correlation of **0.693** in that delayed, moving condition.

The reference changed the result. Across the same 12 holds where all mounts had usable setup, one modeled expansion strip reached **0.978 correlation with the optical belt markers** and **0.232 with the simultaneously recorded strain belt**. The cameras and belt tracked different aspects of chest movement in these recordings. The recorded holds used a nasal temperature sensor, a strain belt from a different manufacturer, and virtual accelerometers.

**Sources.** [Measurements, setup and held-out comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-paired-chest-tilt-against-the-recorded-strain-belt) · [Original recordings](https://doi.org/10.1038/sdata.2017.52)

### Does a motion-weighted height filter preserve control?

**Plain language.** Giving shaky Polar packets less weight reduced typical quiet-window height error from **0.470 to 0.449** setup spans. Signed correlation with Vernier fell from **0.7777 to 0.7737**, and pace-change recovery fell from **2 of 65 to 0 of 65**. Every version passed **0 of 12** windows for both quiet height and steadiness.

**Technical calculation.** At each 10 Hz tick, advance an estimate of height and its speed, then correct both with the observed Polar height. Estimate jitter from the residual XYZ motion after removing a straight trend in the last 120 ms of a completed packet. Set the observation weight using the two Polar setup breaths. The speed estimate slows when supported by steady readings. The output retains the measured height and can settle beyond the setup range. The filter uses the existing 10 Hz vibration-corrected H10 trace. Vernier supplies the scores.

In independent PPG-DaLiA recordings, trunk acceleration and an inductive belt share one chest device and clock. On 13 matched late seated segments, the fixed-axis correlation was **0.633** and the faster motion-weighted version was **0.643**. A fresh accelerometer-only setup in the later sitting period raised the median rise gain from **0.468 to 0.663** on those same samples. In one recording, correlation stayed near **0.94** while the recovered rise rose from **28% to 82%** of the belt’s change. The archive contains daily activities recorded with a RespiBAN device. None of the 39 steady belt windows passed both height and steadiness.

**Sources.** [Reproduce the H10 and independent chest-belt comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-a-motion-weighted-height-estimate) · [PPG-DaLiA archive](https://doi.org/10.24432/C53890) · [Constant-velocity respiratory estimator](https://doi.org/10.3390/rs8090773)

### Do repeated Polar setups preserve breath depth?

**Plain language.** Two repeat setups can have very different breathing swings even when the person follows the same pacing cue. In one pilot, the last setup's tilt swing was about one fifth of the first even as its vibration-corrected swing nearly doubled. We tried changing the gain and changing the direction of tilt the tracker listens to. Both versions use earlier Polar measurements and keep their settings fixed through each breath or hold.

**Technical calculation.** At 10 Hz, rotate each earlier setup axis by the shortest rotation between its 10 s rest orientation and the current marked rest. Compare the newest and closest setup, and the saved direction with the smallest summed distance to the other rotated directions. For the gain comparison, divide the first setup's 10th-to-90th percentile span by the median span from the completed setups. All setup breaths precede the 24 reserved trials. The cue supplies phase during the two 10 s setup breaths. Vernier supplies the scores.

- Median gain reduced peak and trough error from **0.367 / 0.323 to 0.272 / 0.306 setup spans**. It reproduced **81% / 82%** of the belt's rises and falls. The original trace reproduced **99% / 101%**. Signed correlation and phase locking remained **0.778** and **0.933**.
- The shared direction reproduced **107% / 108%** of the belt's rises and falls. Signed correlation fell to **0.754** and phase locking was **0.931**. In the 12 later quiet windows, median height error fell from **0.470 to 0.296 setup spans**. Across all 18 quiet windows shown in the replay, error fell from **0.474 to 0.430 setup spans**. Neither method passed any quiet window for both height and steadiness. Each recovered **2 of 65** eligible changes in uncued pace.

In the simulation, a fixed axis retained about **64%** of the imposed level after a 50° sensor rotation about gravity. The resting XYZ direction stayed the same. Supplying the true rotated axis recovered all four imposed levels, including high and low four-second holds and 0.12-span adjustments. The simulation tests the geometry with known input. The two pilot wearers saw Vernier feedback, so their recordings cannot show how a wearer responds while watching either Polar trace.

**Sources.** [Plot both recalibrations with Vernier](../../?plot=control&readout=control_packet_coupling&readout=control_setup_median_span&readout=control_setup_consensus_direction&pilot=1&condition=normal&repeat=5#waveform-comparison) · [Full comparison and setup rules](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#repeat-polar-setup-at-marked-rests) · [Independent accelerometer placement and posture study](https://pmc.ncbi.nlm.nih.gov/articles/PMC7363979/)

### Can two poses restore a Polar setup after a remount?

**Plain language.** A chest sensor can twist while the person is upright and still give the same reading of gravity. Leaning in a repeatable direction gives it a second view. If the sensor is refitted at the same place, the two views can let it use the earlier breathing scale again. The wearer need only repeat the two poses.

**Technical calculation.** Use two normalized median XYZ vectors from completed marked poses at least 15° apart and at least 15° away from opposite. Keep the primary vector exact and use the cross product and the second vector's perpendicular component to span three axes. Rotate new accelerometer packets into the original frame and feed the same vibration-corrected estimator. The gain comes from the original Polar setup and the Vernier belt supplies the scores.

On the 24 reserved H10 trials, imposing a **50°** rotation around gravity reduced signed Vernier correlation from **0.778 to 0.040**. With the second pose modeled **3°** off, the primary-anchored correction recovered **0.776** correlation, **0.931** phase locking, and **97%** of both the Vernier rise and fall. It passed **0 of 12** later quiet-window checks and recovered **2 of 65** eligible pace changes.

In the known-input simulation, a 30° pair with up to 3° repeat error retained at least **99.6%** of both 0.12-span adjustments with the primary pose held exact. The four-second high and low levels stayed within **0.007 setup spans** of the imposed values. Fitting both poses equally could shift the held height by **0.523 spans** when the second lean was short or long.

In six independent HOPE-R recordings, the standing-to-lying angle differed by about **7°** between recordings. After an imposed +50° remount, holding the primary pose exact reduced the error relative to the original accelerometer trace from **1.163 to 0.384 setup spans**. Correction still gave median signed **r = −0.472** against independently recorded thoracic impedance. This archive used a Shimmer accelerometer and ordinary standing and lying activity, with no physically marked remounts or deliberate holds.

The recorded remount check reserves a third sideways pose to test the fit. It uses the original Polar scale to score separate airflow-verified high and low holds against Vernier. In a generated recording, the sideways pose exposed a wrong lean direction that left the angle between the two setup poses unchanged. In a separate generated recording the pose check passed while the recovered breathing depth was only **60%** of Vernier's. [Guided recording and remount scorer](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#qualify-a-recorded-polar-remount)

**Sources.** [Replay procedure and full scores](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#restore-the-accelerometer-frame-after-a-remount) · [HOPE-R archive](https://doi.org/10.5281/zenodo.17565754) · [HOPE-R sensor and activity labels](https://doi.org/10.1038/s41597-026-06703-8) · [Least-squares rotation fit](https://doi.org/10.1107/S0567739476001873)

### Can a sideways step correct a height error?

**Plain language.** A sideways shift can move the Polar estimate even when the wearer's breathing level stays steady. We tested keeping the height correction fixed between detected shifts. The replay shows a version that applies half the estimated correction after a detected shift.

**Technical calculation.** At 10 Hz, compare two 0.8 s windows separated by 0.3 s. Require both windows to be steady relative to the shift, a sideways median difference of at least 0.90 Polar sideways setup spans, and a height shift of 50–150% of the error predicted from earlier Polar rest. Use the latest confirmed side position to update the fixed correction. Use Vernier to score the output.

On 24 reserved H10 trials, the half correction raised signed correlation from **0.778 to 0.785** and kept phase locking near **0.932**. It reduced typical later quiet height error from **0.470 to 0.350 setup spans**. Across all 18 quiet windows in the leaderboard, error fell from **0.474 to 0.460 setup spans**. It passed **0 of 12** later quiet-window checks, reproduced **99%** of Vernier's rises and **100%** of its falls, and recovered **1 of 65** eligible changes in uncued pace, compared with two for the original trace.

In simulation, the full correction restored the intended height within a four-second hold after a sideways shift introduced a known error. When an imposed voluntary breath change produced the same Polar motion as a posture shift, the full correction removed the intended change and the half correction removed half. In 15 independent later seated chest recordings, the confirmation rule detected no shifts, so all confirmed versions gave identical results to the fixed projection. The H10 pilots used Vernier-driven feedback.

**Sources.** [Replay the half correction](../../?plot=control&readout=control_packet_coupling&readout=control_pose_step_half&pilot=1&condition=deep_no_feedback&repeat=5#waveform-comparison) · [Full comparison and simulation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#correct-height-after-a-detected-sideways-step) · [Independent chest recording archive](https://doi.org/10.24432/C53890) · [Chest accelerometry under changing posture](https://doi.org/10.1088/1361-6579/abf01f)

Processing one sample at a time reproduced the plotted half correction
at all **33,020** available ticks across both pilots. A gap clears the
evidence for a new lean while keeping the last accepted correction.
The live tracker can now show the sideways half correction or the
vibration-corrected comparison using the same Polar-only setup. The XDF
check reconstructs the half correction at each recorded tick and
verifies when the operator reset the resting position. It still needs
to be tested with wearers who can see and control the Polar feedback.
[Live tracker and recording instructions](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#record-the-detected-sideways-half-correction-live)

### Does a sideways shift need a different correction in each direction?

**Plain language.** We let the Polar estimate learn a different
height correction for shifts to either side of the resting position.
That helped when the simulated shift was known. In the real
recordings, the version selected on earlier trials reached
**r = 0.781** against Vernier versus **0.785** for the existing
half correction. Typical quiet height error rose from **0.350 to
0.563 setup spans**.

**Technical calculation.** Fit a continuous, two-slope relationship
between sideways position and apparent breath height using the first
Polar-only rest. At 10 Hz, apply half or all of the predicted error
between the rest mark and the last confirmed sideways pose. Only
change the correction when a step is confirmed. Across the 24
reserved trials, the largest signed r in the eight new variants
was **0.786**, and all passed **0 of 12** later quiet-window checks.
The selected version recovered **2 of 65** uncued pace changes,
compared with **1 of 65** for the symmetric half correction. In
simulation it detected both shifts, held a steady level, and
preserved +0.06 and −0.06 span changes at fixed posture. Independent
posture and airflow measurements are needed to identify the cause
when a deliberate breath and a lean produce the same Polar readings.

**Sources.** [Reproduce the directional correction and simulation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-separate-gains-for-shifts-to-either-side) · [Paired posture and depth protocol](https://github.com/GeorgeFejer91/breathing-polar/blob/main/preregistration/respyra-h10-validation.md#matched-posture-and-depth-check)

### Can the timing of a lean protect the breath signal?

The sideways correction can also check whether the two Polar axes
move together throughout a suspected lean. In simulation, this
preserved a voluntary rise that began **0.20 s** before the sideways
movement. A stricter check also left a real posture error in place when
the wearer was simulated to change breath depth during a lean. If a
breath and a lean produce the same recorded motion, their timing provides
no way to tell them apart.

Across 24 reserved trials, the best timing-check variant reached signed
**r = 0.781** against Vernier, compared with **0.785** for the existing
half correction. None passed the 12 later quiet-window checks.
[Timing settings, simulation and results](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-the-timing-of-both-axes-before-correcting-a-sideways-step)

### Can changes at the high and low points correct a slow lean?

**Plain language.** A slow lean may shift both the high and low points
of a breath. We tested using sideways tilt to decide whether to shift
the Polar baseline. One version checked that both points moved
together. Another checked their average change. The correction stays
fixed through a pause. A deliberate change that produces the same
Polar motion as a lean can lose height.

**Technical calculation.** At 10 Hz, confirm a high or low point after
a reversal of 0.15 setup spans. Form a high and low pair after a whole
breath or at each newly confirmed reversal. Compare how far both
points moved with the shift predicted from sideways tilt using earlier
Polar rest. Apply a fixed fraction of the prediction and keep that
offset fixed between updates. On 24 held-out trials the
best latest-turn version reached **0.781** signed correlation with
Vernier and passed **0 of 12** later quiet-window checks. The existing
sideways half correction reached **0.785**. In a separate calculation
with hindsight access to Vernier, the upper bounds were **0.839**
with whole-breath updates, **0.891** after an initial high and low pair,
and **0.906** with updates at every confirmed turn. No Polar-only rule
tested here reproduced the offsets needed for that last result.

**Sources.** [Reproduce the turn and hold comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-baseline-updates-after-breaths-and-reversals)

### Can setup identify a lean at the first confirmed turn?

**Plain language.** We learned how sideways tilt and acceleration
magnitude usually changed with chest height during setup. That let
the Polar estimate an offset as soon as it confirmed a high or low
point, without waiting for another breath. If a lean started during
a steady hold, the method had to wait for the next reversal.

**Technical calculation.** Learn the expected sideways tilt and
acceleration magnitude from two Polar setup breaths. Fit the
correction from earlier Polar rest or differences between those
breaths. Update the estimate continuously or at confirmed turns
using the latest measurement or the one at the extremum. On 24
held-out trials, the best turn-based readout reached **0.7804**
against Vernier, compared with **0.7850** for the existing sideways
half correction. The best continuous variant reached **0.7868** with
larger peak, trough and quiet-level errors than the sideways half
correction. None of the new readouts passed the 12 low quiet-window
checks. Even using hindsight access to Vernier to fit these inputs
with freely chosen linear weights gave a best mean correlation of
**0.847**. The earlier **0.906** timing bound allowed arbitrary
offsets at turns.

**Sources.** [Reproduce the first-turn and held-level comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#estimate-a-correction-at-the-first-confirmed-polar-turn)

### Can a fitted rotation axis preserve Polar breath height?

**Plain language.** The three Polar acceleration axes show how the
strap is tilted. We tried measuring how far the strap rotated around
an axis found during setup. In simulation, a known axis preserved
steady high and low holds and let a 2° adjustment through at either
height. On the recorded pilots, the fitted axis varied with the
setup segment and the results stayed near the existing readout.

**Technical calculation.** At 10 Hz, convert the latest Polar XYZ
packet mean to a gravity direction. Fit the rotation axis on either
two 10-second normal breaths or the earlier 30-second range capture,
then measure angle around that axis. Use the setup breaths and
completed Polar rest marks to keep the original gain and zero
conventions. On 24 reserved trials, the earlier-selected angular
readout gave signed r **0.77417** against Vernier. The highest
reserved angular result was **0.78543** versus **0.78503** for the
existing sideways half correction. Its level error increased from
**0.3810 to 0.3858** setup spans. Both passed **0 of 12** quiet
windows and recovered **1 of 65** uncued pace changes. The deployed
readout remains the sideways half correction.

**Sources.** [Reproduce the rotation-axis comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#measure-a-polar-rotation-angle-around-a-fixed-breathing-axis) · [Benchmark code](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_polar_rotation_angle.py)

### Can changing gain after a lean recover breath height?

An increasing curve can make some height changes larger and others
smaller. The tested curve is learned from two Polar setup breaths. It
stays fixed during a hold and continues above and below the setup range.
After the sideways half correction, it reached **r = 0.784** against
Vernier on 24 reserved trials, with phase locking of **0.932** and
**0 of 12** later windows both steady and at the right height.

Even a different curve fitted to Vernier for every trial could only
reach mean **r = 0.842** for a fixed increasing map or **0.871** with
separate maps for rises, falls and steady readings. In the 12 quiet
windows, the most permissive curves could match held height by going
flat. Requiring at least half the measured Polar movement to reach the
output made every window infeasible. These are bounds for the tested
signals and curves. [Calculation and benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-increasing-height-curves-after-correcting-sideways-movement)

### Does a breath change still show up during a lean?

A bigger breath and a small lean can move the Polar trace at the same
time. The wearer test compares three attempts from the same starting
level and posture. The wearer changes breath depth alone, leans while
holding steady, and combines the two movements. The order is scheduled
before recording.
Vernier measures the change in breath level, a separate orientation sensor
measures the lean, and airflow helps check what the wearer did.

In a generated recording, the displayed rise during the combined
attempt was the same size as the Vernier rise. The display also rose
during the lean-only control. Subtracting that step from both signals revealed that
the display retained **50%** of the breath change. The scorer reports both
gains and checks that the lean and starting levels match across attempts.
This result comes from a software test. A recording of a wearer using
Polar feedback is still needed. [Wearer procedure and scoring](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#record-and-score-a-matched-posture-and-depth-pair)

### Known-input holds and independent recordings

In a simulated H10 recording, five progressively higher held angles
produced five distinct feedback levels with the fixed-gain two-breath
method. From low to high they were −0.189, 0.153, 0.494, 0.836 and 1.177.
During the last second of the four-second high and low holds, the
noise-free trace moved less than 0.00003 setup units. Adding 0.7 mg of
acceleration noise and a setup timing mismatch left about 0.003 units
of movement. Tilting the whole torso forward by 0.035 radians with
breath level held fixed produced a false rise of about 0.30 units.
Maintaining a measured angle is feasible. Distinguishing that angle
from a change of posture remains a limitation. [Simulated four-second holds and posture changes](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/test_repeat_setup.py)

The same estimator can drive the live participant display. A software
test sent simulated H10 packets through the actual acquisition and
display programs. With calibrated gain, the last-second means were
1.285 for the high hold, −0.289 for the low hold and 0.498 for the middle
hold. The display went blank when packets stopped. The setup also
reports what the frozen mapping predicts for separately marked low,
middle and high positions. This makes a reversed direction visible to
the operator. A wearer following the two setup breaths in the opposite
phase reversed the response in simulation. [Live two-breath setup](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#run-the-two-breath-setup-as-live-polar-feedback)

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

### Can Polar keep up with recorded fast breaths and holds?

**Plain language.** We drove a virtual Polar mount with chest-belt
recordings from 12 people. The best prediction reached **r = 0.698**
during fast breathing, even with exact transfer from belt to mount. A
short average's typical error in the fourth annotated second was
**0.009 setup spans**. A band-pass filter's error was **0.594 spans**
even with phase locking of **0.921** during fast breaths.

**Technical calculation.** At modeled 200 Hz with variable packet delay,
the last-30-ms average gave r = 0.580 and phase locking of 0.958. Fixed
20 ms delivery delay raised r to 0.712, and a shorter modeled packet
raised it to 0.798 at the same delay. A confirmed 150 ms lead with
variable delay recovered 71% of rises and 75% of falls. In the actual
Polar–Vernier pilots at 100 Hz, that lead reached
**r = 0.462** on the reserved trials and vibration-corrected tilt reached
**r = 0.778**. The virtual test uses 23 annotated fast bouts and 24
annotated holds. The external archive's hold times were derived from the
belt rate, and it includes no measured Polar acceleration or independent
airflow.

**Sources.** [Original chest-belt recordings](https://doi.org/10.58032/AGH/EGVPXQ) · [Benchmark methods and results](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#replay-recorded-fast-breathing-and-holds-through-the-h10-tracker)

### Can airflow alone verify that a held level stayed steady?

**Plain language.** Most of the four-second windows with quiet airflow
also showed a steady aeration signal. In **5 of 26** windows, the aeration
signal still moved by more than one tenth of the wearer’s usual breathing
range. Use airflow to help confirm when a hold occurred. Measure how
faithfully Polar follows the held Vernier level separately. Before
counting a hold as verified, check that airflow was recorded throughout.

**Technical calculation.** Screen the first minute of 20 seated
recordings with instructed holds and measured mask airflow. Select
6–16 s runs with a median absolute airflow at or below 0.25 L/s in
every half-second block. Measure global chest aeration using electrical
impedance tomography over the middle four seconds. Its 5th–95th
percentile range had a median of 0.041 of the wearer’s faster-flow
breathing span. The five windows above 0.10 spans stayed above that
threshold after shifting the scoring window by ±0.5 s. At 0.20 and
0.30 L/s the counts were 2 of 13 and 5 of 27. These exploratory
thresholds apply to the archive’s airflow signal. Aeration can change
with internal air redistribution or movement. For the coverage check,
all 26 original windows passed a 50 ms airflow gap limit, including
their start and end. The longest gap was 35 ms. Removing half a second
of samples from each window caused all 26 to fail. The archive has no
Polar H10 or Vernier recordings.

**Sources.** [Reproduce the aeration comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-quiet-airflow-with-held-aeration) · [Review airflow coverage](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#record-and-review-wearer-control-events) · [PhysioNet aeration and airflow archive](https://doi.org/10.13026/e4dt-f689)

### Can one practice hold teach a chest sensor how to follow later breaths?

**Plain language.** Using one practice hold to set the sensor direction
helped it respond at the start of **11 of 14** later holds, compared
with **7 of 14** when the direction came from quiet breathing. Only one
response in each case stayed steady for four seconds. The practice-hold
setup also tracked ordinary breathing poorly. A setup can teach the
sensor which way to move and still leave it sensitive to other motion.

**Technical calculation.** Orient both fixed projections with the first
annotated hold and set their scale from earlier quiet rest without the
belt. Across six people and 39 later rest segments, practice-hold versus
rest direction gave median signed **r = −0.018 versus 0.075**, and phase
locking of **0.334 versus 0.395**. Even fitting the three axes directly
to the belt within each rest segment gave median **r = 0.481**.
Hold steadiness required at most 0.10 of the setup span in both drift
and four-second spread. The BIOPAC belt also drifted during the annotated
holds. A paired test with qualified Vernier and measured airflow is
needed to verify held levels and wearer control with Polar feedback.

**Sources.** [Reproduce the later-breath and hold comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#does-setting-up-on-one-hold-help-the-chest-signal-follow-later-breaths) · [Auricle recordings and protocol](https://doi.org/10.13026/pmet-th75)

### Can correcting belt decay verify a held height?

**Plain language.** We tried undoing the decay in a BIOPAC belt
recording. Across nine later holds in the Auricle archive, the median
change over four seconds fell from **0.405 to 0.006** of a resting
breath span. The same calculation also erased a genuine fall in a
simulation. A steady-looking result gives no independent evidence
that a person kept their chest at that height.

**Technical calculation.** Fit a **3.479-second** time constant on
five holds from two separate development wearers. Treat that
time constant as a first-order high pass and invert it on later holds
from three reserved wearers. Set each reserved belt's offset and scale
from its earlier hold and rest. One further wearer lacked the required
earlier rest. This estimates relative change under an assumed filter.
The sensor chain's DC response requires an independent known-load test.

**Sources.** [Reproduce the inverse-filter comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-whether-reversing-the-belt-decay-recovers-a-known-height) · [Auricle recordings](https://doi.org/10.13026/pmet-th75) · [BIOPAC recording guidance](https://www.biopac.com/wp-content/uploads/Respiration-QA.pdf#page=5)

### Can software restore slow chest motion after filtering?

**Plain language.** A chest sensor that removes slow changes can drift
toward its starting level while the wearer keeps holding. In a simulation,
undoing the filter preserved a high level of 1.50 and a low level of
−0.50 when the filter was known exactly. A small input offset shifted the
final readings to **1.644 and −0.282**. Leaving a weaker version of the
filter made the high hold fall to **0.492**.

**Technical calculation.** CEBSDB records chest acceleration and a
piezoresistive belt on the same clock, with documented lower cutoffs of
0.5 Hz and 0.05 Hz. Compare ordinary smoothing, modeled first-order
cutoff compensation, full restoration with and without a fixed setup
bias estimate, and the strength of fast vibrations. In the released
files, **19 of 20** post-music waveform files exactly repeat the
corresponding baseline bytes. Use the final five minutes of the separate
long recordings for later evaluation. Across 15 reserved participants,
the best median absolute correlation was **0.430** even when polarity
and a fixed time shift could be chosen afterward. The archive used a
different accelerometer and belt. It has no independently verified holds.

**Sources.** [Reproduce the filtering and duplicate-file checks](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-whether-filtering-erases-the-measured-chest-level) · [CEBSDB acquisition and protocol](https://physionet.org/content/cebsdb/1.0.0/) · [Published checksum manifest](https://physionet.org/files/cebsdb/1.0.0/SHA256SUMS.txt)

### Do the highest correlations also preserve breathing depth?

**Plain language.** On the 24 reserved pilot trials, unguarded paced
harmonic tracking ranked highest in correlation with Vernier at **0.864**.
It reproduced roughly half the belt's breath excursion. Full posture
correction reproduced the size of the rises and falls more closely, with
gains of **0.987 and 1.006**, while its mean height was **0.193 setup spans
above Vernier**.

**Technical calculation.** Compare 46 readouts on the leaderboard's
shared ticks before trial gain. Compute Lin's concordance, which includes
mean and scale agreement as well as correlation. For 85 complete Vernier
cycles across the 24 windows, compare the emitted level at the same peak
and trough times and divide each Polar excursion by the measured belt
excursion. Unguarded harmonic tracking had concordance **0.671** and its
peaks were **0.245 spans low** on average. Full posture correction had
concordance **0.541** and its peaks were **0.183 spans high**. The pilots
viewed Vernier feedback, so wearer control with Polar feedback still
needs a live session.

**Sources.** [Pilot comparison and command](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#compare-waveform-agreement-and-height-on-the-reserved-pilots) · [Wearer-control scorer](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/score_wearer_control.py)

### Can a fixed gain or offset close the Vernier gap?

**Plain language.** A fixed gain can make a trace taller and an offset can
move it up or down. Both preserve the timing of its rises, falls and turns.
On the reserved pilots, a gain fitted from earlier data raised harmonic
tracking's agreement in height and excursion. Its Vernier correlation
stayed at **0.864**. A fit that minimized height error for full posture
correction reduced its breathing excursion to about **27%** of Vernier's.

**Technical calculation.** Fit a constant offset, positive least-squares
gain, or gain that matches waveform variance on earlier paired Polar and
Vernier samples. Keep each fit fixed and score 46 readouts on the 24 later
reserved windows. For unguarded harmonic tracking, the variance-matching
fit raised Lin's concordance from **0.671 to 0.794**. For full posture
correction, the least-squares fit reduced level RMSE from **0.374 to
0.232 setup spans** and reduced rise and fall gains from **0.987/1.006
to 0.267/0.274**. The fits use Vernier as a diagnostic so their results
show what fixed height adjustments can achieve.

**Sources.** [Fit and held-out comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#check-fixed-height-corrections-on-later-trials) · [Diagnostic code](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_pilot_height_transfer.py)

### How much does aligning individual breaths help?

**Plain language.** We paired the highs and lows detected independently
in Polar and Vernier, then aligned the paired breaths for an offline
comparison. Unguarded harmonic tracking had a complete match within one
second on **41 of 85** Vernier breaths. On that subset, correlation went
from **0.900 to 0.911** after alignment. The sideways half correction
matched **12 of 85**, with correlation **0.820 before** and **0.815 after**.

**Technical calculation.** Accept a trough–peak–trough pair only when
each of the three turns matches in order and belongs to the same complete
breath. Stretch or compress the inhale and exhale intervals separately
and score on the same recorded ticks before and after. The test retains
the Polar values at the turns and uses the later recorded landmarks to
diagnose timing. At a two-second tolerance the unguarded harmonic matched
**60 of 85** breaths, with rise and fall gains of **0.449 and 0.481**.
Its full-window correlation on the original clock was **0.864** in the
leaderboard. A new wearer session is needed to score deliberate changes
in pace and actual holds.

**Sources.** [Paired-turn comparisons](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#align-independently-detected-polar-and-vernier-turns) · [Diagnostic code](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_pilot_turn_alignment.py)

### Can a short filter remove false turns without losing breath depth?

**Plain language.** Combining recent Polar readings made the fixed-scale trace
register fewer breaths and match more of Vernier's complete breaths. A weighted
average chosen on earlier trials raised the later count from **12 to 30 of 85**.
It also lowered waveform correlation from **0.785 to 0.750**, made the rises and
falls smaller, and missed all **65** measured pace changes in the uncued rest
blocks. The median filter followed **2 of 65**, up from **1 of 65** without
filtering. None of the filters tested on the rests kept any of the **12** low
Vernier windows both steady and close in height for four seconds.

**Technical calculation.** Apply 28 causal filters to the 10 Hz sideways half
correction, which uses all three Polar H10 accelerometer axes and its existing
Polar-only setup. Compare trailing medians, the average of trailing minimum–maximum
and maximum–minimum filters, and a weighted average that favors recent samples
near the median of the last three ticks. Choose each family's setting by complete
matches on 20 earlier trials. Score the frozen settings on 24 reserved trials
against concurrent Vernier before gain, using the original clock and both legs of
each complete breath. The chosen weighted average used 13 ticks, a half-weight age
of 0.6 s, and a Gaussian width of 0.32 setup spans. Its rise and fall gains were
**0.874 and 0.860**, compared with **0.951 and 0.984** unfiltered. An offline shift
chosen on earlier trials advanced that filter by 0.8 s, raising reserved
correlation from **0.760 to 0.805** on the same shortened windows. It uses future
samples. In clean simulations the filters retained high and low four-second
levels and 0.06-span adjustments by the fourth second. With delayed packets and
spikes, the weighted filter's worst first-second hold error was **0.300 spans**,
compared with **0.143** unfiltered. The live comparison keeps the existing
Polar readouts.

**Sources.** [Benchmark and reproduction command](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-causal-filters-for-extra-polar-turns) · [Implementation](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_polar_turn_filters.py) · [Maragos and Schafer on morphological filters](https://robotics.ntua.gr/wp-content/uploads/publications/1987_MaragosSchafer_MorphologicFilters-part1_ieeetASSP_%2Bcorrections1989.pdf) · [Tomasi and Manduchi on bilateral filtering](https://doi.org/10.1109/ICCV.1998.710815)

### Does the feedback reach a held level and stay there?

**Plain language.** A trace can reach the right height by the end of a
hold and still lag or overshoot at the start. The scorer now measures
both seconds separately. It scores what the tracker emitted and where
the feedback dot appeared. In a Windows software loopback with
synthetic 200 Hz Polar packets, the display's errors were larger in the
first second of both holds and below 0.001 setup spans by the fourth.

| Simulated held level | First second | Fourth second |
|---|---:|---:|
| High | 0.062 | &lt;0.001 |
| Low | 0.099 | &lt;0.001 |

**Technical calculation.** The table shows the 95th percentile of
absolute display error against simulated Vernier, in setup spans.
Use the first and fourth seconds of the reviewed hold on the original
clock. An unavailable frame between two belt measurements still makes
that second incomplete. The report keeps the sample coverage and
display clipping count alongside the error. The test linked 1,181
buffer swaps to Polar emissions. A generated XDF combined those
software records with synthetic belt, airflow and operator markers.

The scoring audit checks that the waveform export and blinded review
came from the same XDF. In a separate test it detected two recordings
with identical scored waveform samples and different airflow data.
The next evidence needed is from a wearer using the live feedback
with concurrently recorded Vernier and airflow.

**Sources.** [Record and score a wearer-directed session](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#score-a-wearer-directed-recording) · [Review and synchronization checks](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/test_export_wearer_control.py)

### Does strong waveform agreement transfer when the breathing pattern changes?

**Plain language.** Smoothing the single inertial channel from a public breathing archive gave correlations above 0.90 in several recordings with one repeated pattern. The same calculation fell to 0.326 and 0.416 in recordings that switched between breathing patterns. High correlation alone also missed held height. In one WitMotion recording, the correlation was 0.945 and nine low windows were steady, yet every steady window was at the wrong level. In one iNode recording, the calculation reached 0.909 and held the right level in four of six high windows.

| Recorded task and device | Strain-gauge r | Phase locking | High windows steady and close | Low windows steady and close |
|---|---:|---:|---:|---:|
| Ordinary breathing · iNode | 0.200 | 0.734 | — | — |
| Ordinary breathing · WitMotion | 0.953 | 0.948 | — | — |
| Inhale and stop · iNode | 0.909 | 0.642 | 4 of 6 | — |
| Exhale and stop · WitMotion | 0.945 | 0.544 | — | 0 of 13 |
| Mixed patterns · iNode | 0.326 | 0.373 | 0 of 2 | 0 of 4 |
| Mixed patterns · WitMotion | 0.416 | 0.383 | 0 of 1 | 2 of 8 |

**Technical calculation.** Read the original elapsed times, take the latest available sample on a 10 Hz grid and freeze each channel’s scale at its own first 20 seconds’ 5th and 95th percentiles. Use increasing scalar values as recorded and a causal 0.20 s exponential smoother. No strain data set the inertial sign, offset, scale or smoother. Score on the stored time axes. Phase locking uses trough–peak–trough cycles and their shared timestamps. Select nonoverlapping four-second windows after setup with a strain 5th-to-95th percentile width of at most 0.10 setup spans. Classify them as high at a strain median of at least 0.65 or low at a median of at most 0.35. Require both inertial width and mean absolute error from the strain trace to be at most 0.10 spans. A dash means no window qualified at that height.

Within the mixed files, the ordinary segment after setup reached r = 0.637 for iNode and 0.675 for WitMotion. The later varied segment reached 0.318 and 0.424. Even an offline clock shift of up to half a second in either direction raised the whole mixed-file values only to 0.352 and 0.429. The same fixed calculation in two additional iNode wearers reached 0.462 and −0.218. The archive uses a strain gauge and different inertial devices. It does not record airflow, Polar H10 acceleration, or control while viewing Polar feedback.

**Sources.** [Original archive](https://doi.org/10.34808/ray2-4g53) · [Recording protocol](https://www.nature.com/articles/s41597-025-04625-5) · [Reproduce the fixed-scale comparison](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/benchmark_parallel_waveforms.py)

### Can a Polar mount use forward chest motion alone?

**Plain language.** A chest strap measures stretch around the body. A
depth camera measures how far a patch of the chest moves toward it.
In 12 recordings with both measurements, their breathing rhythms agreed
better early in the recording than later. Turning the measured depth
into virtual Polar packets barely changed the later waveform agreement.

**Technical calculation.** Use raw distance with its sign reversed and
raw belt resistance. For the virtual H10, reduce the distance by 4:1,
drive a 15 mm radius rotor and decode its gravity angle from the last
sample of each 100 or 360 ms packet. Set each scale from its own early
data. Use the first 15–55 seconds of optical time to choose a fixed clock
offset within ±4 seconds. With that offset frozen, later signed
correlation with the belt was **−0.079** for direct depth, **−0.068** for
100 ms packets and **−0.056** for 360 ms packets. These are medians
across the 12 participants after second 85. Faster packets gave median
rise and fall gains of **0.280** and **0.322** against the belt. None of
the three readouts kept any of 50 qualifying low windows both steady
and within **0.10 setup spans** of the belt. There were zero qualifying
high windows. Even choosing the best fixed offset after seeing each
later trace gave a maximum raw-depth correlation of **0.319**. The two
clocks were aligned from the archive and the holds were derived from the
belt. The physical Polar comparison still needs synchronized Vernier
and airflow.

**Sources.** [Benchmark and reproduction command](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#test-a-polar-rotor-driven-by-measured-chest-depth) · [AGH depth and chest belt recordings](https://doi.org/10.58032/AGH/EGVPXQ)
