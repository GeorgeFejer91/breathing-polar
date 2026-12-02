---
title: Faster Polar breathing direction detection
layout: default
---

# Faster Polar breathing direction detection

[Breathing turn recovery benchmark](../recovery/)

Both detectors tracked turns sooner in the pilot replay. The most balanced
variants improved turn detection at both timing tolerances, improved
sample-by-sample direction accuracy, and reduced unmatched turns. A
10-second Polar-plus-cue setup gave the strongest overall result. The
calibration-free variant assumes the same strap orientation as the pilots.
After setup, both use Polar acceleration alone.

| Setup | Turn F1 within 1 s | Typical turn offset |
| --- | ---: | ---: |
| **10 s paced** | 0.357 → **0.463** | 0.88 s → **0.66 s** |
| **No setup** | 0.386 → **0.427** | 0.83 s → **0.65 s** |

With the paced setup, balanced accuracy rose from **69.3% to 77.3%** and turn
F1 within two seconds rose from **0.597 to 0.617**. Unmatched turns fell from
9.86 to 6.55 per minute, and brief flip-backs fell from 2.02 to 1.65 per
minute. Two-second turn recall fell from 64.4% to 59.4%.

With no setup, balanced accuracy rose from **69.2% to 71.0%** and turn F1
within two seconds rose from **0.593 to 0.599**. Unmatched turns fell from
9.57 to 8.28 per minute, and flips of 0.8 seconds or less fell from 2.75
per minute to zero under the longer switch guard. Two-second turn recall
fell from 63.6% to 61.7%. Both recipes retained full coverage on the scored
pilot samples.

## What changed

**10-second paced setup.** Retain the published [tilt projection and gain](../../#runtime-settings-for-the-next-study).
Center the tilt waveform with a 5-second exponential mean. Mix its
current derivative from a bank of oscillators (60%) with its 0.6-second
backward slope (40%). The bank tracks 0.06, 0.08, 0.105, 0.13, 0.16, 0.20,
0.25 and 0.31 Hz using a 2-second exponential envelope and a 4-second
power estimate. Weight each oscillator by the cube of its relative power
with phase extrapolation set to zero. Require two successive 10 Hz updates
past a threshold of 35% of the trailing 12-second slope RMS and at
least 0.8 seconds between declared switches.

**No setup.** Smooth XYZ with a 0.2-second exponential filter, normalize
to a unit vector, and take negative X minus its trailing 6-second mean.
Scale by dividing by 0.04 and adding 0.5. Blend the current **0.3-second
slope (65%)** and **0.8-second slope (35%)**. Require one 10 Hz update past
28% of the trailing 12-second slope RMS and **1.4 seconds between switches**.
The switch lock suppresses 0.8-second flip-backs by construction. The gain
in one-second turn F1 and decrease in unmatched turns quantify behavior
beyond that minimum duration.

Both use a 0.005 floor on slope RMS and return to unknown when data become
stale. The exact values and alternative guard settings are in the analysis
output.

## Transfer, packet gaps and polarity

Across the two recordings, the paced setting scored 79.3% and 75.2%
balanced accuracy. The no-setup setting scored 77.9% and 64.2%. Selection
using one recording and testing the tuned recipe on the other performed
worse than the fixed incumbent. The corresponding pooled one-second turn
F1 scores were 0.238 with paced setup and 0.168 without setup. These
two-recording results support a fixed shortlist for new data.

During the simulated 1.4-second packet gap, both recommendations emitted
unknown throughout the gap. A simulation with changing rates and a quiet
hold produced one false turn during the scored hold with paced setup and
four with no setup, compared with four and seven for the respective
incumbents. This is a controlled waveform test. Deliberately reversing
the recorded waveform still reduced balanced accuracy to 22.7% and 29.0%
respectively. The paced setup or standardized strap mounting remains
necessary to establish the sign.

## How the shortlist was selected

The benchmark replays both published detectors and the new candidates on the
same 70 later trials from two recordings. It uses the same Polar packet clock,
condition weighting, Vernier reference and one-to-one turn matching. The paced
candidate uses the first trial as a proxy for its setup. During tracking, every
candidate operates causally on Polar acceleration alone.

The search compares trailing polynomial derivatives, a bounded position and
velocity observer, an oscillator bank across several possible rates, and
combinations of short and longer slopes. It also tests blending two oriented
Polar signals with trailing amplitude normalization. Published work motivated
polynomial velocity filters and state-space approaches to phase tracking.
The benchmark tests its own implementations on the Respyra data.
[Polynomial filters](https://web.stanford.edu/~inanh/papers/unified-sg.pdf)
· [Causal phase tracking](https://elifesciences.org/articles/68803.pdf)

To qualify, a candidate needs at least a 0.01 increase in turn F1 within
one second. It must keep pointwise balanced accuracy within two percentage
points of the incumbent, turn F1 within two seconds within 0.015, short
flip-backs within 0.5 per minute, unmatched turns within 10%, and scored
direction coverage at or above 95%. Among qualifying recipes, the ranking
weights one-second turn F1 at 45%, balanced accuracy at 30%, and two-second
turn F1 at 25%.

Of the 5,760 distinct combinations, 106 paced and 84 no-setup recipes
cleared those initial limits. The table uses an additional exploratory
screen on the pooled scores. It requires the recipe to maintain or improve
pointwise accuracy, two-second F1, unmatched turns, short flip-backs and
typical turn offset. It uses the same weighted ranking and leaves 41 paced
and 14 no-setup recipes. Under the initial limits alone, the weighted
winners reached one-second F1 of 0.469 paced and 0.437 without setup.
The paced winner had slightly more short flip-backs than
its incumbent, and the no-setup winner had lower two-second F1 than its
incumbent.

The fixed-recipe shortlist is exploratory and uses both recordings. The
opposite-recording analysis chooses on one recording and tests that choice
on the other. The waveform estimates remain on the recorded clock throughout.
Vernier measures belt effort, and the original recordings used one paced rate
of 6 breaths/min. Prospective data are required to establish performance for
new wearers, unpaced breathing and actual sensor-to-screen timing.

[Previous direction benchmark](../) · [Reproduce the refinement](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#polar-direction-refinement)
