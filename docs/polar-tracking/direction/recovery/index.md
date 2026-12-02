---
title: Recovering more breathing turns with Polar H10
layout: default
---

# Recovering more breathing turns with Polar H10

**With a 10-second paced setup, a two-of-three vote recovered more belt turns
in both pilot recordings.** It also improved turn F1 within one and two
seconds. The best pooled calibration-free alternative recovered more turns
on average, with small costs in false turns and direction accuracy. Start
with the existing simpler calibration-free rule when stable output is the
priority.

| Setup | Turn recall within 2 s | Turn F1 within 1 s |
| --- | ---: | ---: |
| **10 s paced, two-of-three vote** | 59.4% → **61.8%** | 0.463 → **0.493** |
| **No setup, adaptive duration** | 61.7% → **63.4%** | 0.427 → **0.434** |

With the paced vote, two-second F1 increased from **0.617 to 0.628** and
balanced direction accuracy increased from **77.3% to 77.8%**. The typical
turn offset went from **0.66 to 0.64 seconds**. Brief flip-backs fell from
**1.65 to 0.17 per minute**. Unmatched turns increased from 6.55 to 6.81
per minute. Two-second recall rose from 59.0% to 62.2% on Pilot 1 and
from 59.7% to 61.5% on Pilot 2.

Without setup, two-second F1 stayed at about **0.599**. Direction accuracy
went from **71.0% to 69.8%**, and unmatched turns increased from **8.28 to
9.15 per minute**. Timing stayed near 0.65 seconds and both variants had
zero short flip-backs. Recall rose from 64.9% to 68.9% on Pilot 1 and fell
from 58.4% to 58.0% on Pilot 2. Both new options retained full direction
coverage on scored pilot samples.

## What changed in the detector

### With a paced setup

Keep the [10-second paced tilt projection and oscillator/slope evidence](../refinement/#what-changed).
All three decision rules use that one Polar waveform. Publish a direction
when at least two rules agree.

| Member | Switch rule |
| --- | --- |
| 1 | Threshold 0.22, minimum 1.3 s between switches, and 14% retreat from the current extremum |
| 2 | Threshold 0.28 and minimum 1.2 s between switches |
| 3 | Blend 70% of the existing evidence with 30% of the slope from the latest two distinct packets. Use the adaptive duration rule with threshold 0.80 and minimum 1.0 s between switches. |

The direct thresholds are in units of trailing 12-second slope RMS.
The extremum retreat is measured against a 6-second exponential estimate
of the centered waveform RMS. A slope from two packets uses their
inferred arrival-time difference even when several display updates reuse
the same packet.

### Without a setup

Use the negative-X anchored recursive tangent PCA from the earlier
benchmark. Its gravity and covariance time constants are 4 and 8 seconds.
Blend the 0.3-second slope at 65% with the 0.8-second slope at 35%.
Use the adaptive duration rule with threshold 0.55 and 1.3 seconds between
switches. The rule adjusts its evidence threshold using the time between
previous declared turns. It still needs a measured opposite slope before
switching. Strap orientation must match the pilot setup.

The adaptive rule retains 62% of accumulated opposite evidence each
update and subtracts a deadband of 0.12 normalized slope units. The recent
phase duration uses 75% of the old interval estimate and 25% of the new one,
with new intervals bounded to 1.4–8 seconds. Before the minimum interval
expires, the rule keeps its previous state. After that interval, the
threshold can range from 60% to 180% of its base value, computed as
`1 + 0.45 × (0.72 − elapsed / recent phase duration)`, then clipped to that
range. Stale data reset the state and duration history.

## Transfer, packet gaps and holds

The paced vote was the only vote recipe that met the preset limits in
both recordings separately. Choosing settings on the other recording,
however, yielded pooled one-second F1 of **0.462** for paced voting and
**0.252** for the focused calibration-free rule search. The corresponding
fixed incumbent scores were **0.463** and **0.427**. The fixed recipes
should be evaluated on new recordings before changing study defaults.

The proposed detectors returned unknown whenever the simulated packet
clock became stale. The paced vote produced two false turns across the
three simulated quiet holds compared with one for its incumbent. The
calibration-free alternative and its incumbent both produced 14. These
rules detect movement direction and can still emit false turns during a
hold. Deliberately reversing the recorded waveform dropped balanced
accuracy to **22.2%** with paced voting and **30.2%** without setup.

## Benchmark method

The benchmark replays both [published refinements](../refinement/) on the
same 70 tracking trials, 35 per recording. It reuses the same 10 Hz packet
clock, Vernier reference and turn-matching rules. The first trial supplies
the paced setup proxy. After that setup, every detector uses the Polar
accelerometer alone. The fixed-mount regime uses the same strap orientation
as the pilots and requires no separate setup.

The candidate rules compare changes on the output clock with slopes fitted
to distinct Polar packet timestamps. Each rule can look for a sustained
change in slope, a withdrawal from the latest peak or trough, or a fresh
packet before declaring a turn. Timing and departure from the most recent
extremum are computed only from observations that have already arrived.
This tests whether extra evidence helps recover a weak true turn without
accepting brief fluctuations. Work on finding breath cycles in wearable
signals motivated the extrema and timing comparison.
[Wearable respiration cycle detection](https://pmc.ncbi.nlm.nih.gov/articles/PMC6223316/)

The first screen compared 3,024 source and switch combinations. No
calibration-free setting qualified in that screen. Two focused follow-ups
compared 378 duration-aware settings and 330 three-member votes. Three
calibration-free duration-aware settings and 25 paced vote settings met
the pooled limits. These follow-ups reuse the same data and remain
exploratory.

To qualify, a candidate needed a gain of at least 1.5 percentage points in
two-second recall. Its one- and two-second F1 could fall at most 0.010 and
0.005, respectively. Direction balanced accuracy could fall at most 1.5
percentage points. Limits were 0.45 more brief flip-backs per minute,
15% more unmatched turns, 0.08 seconds more typical absolute turn offset,
and at least 97% scored direction coverage. The rank weights recall,
one-second F1, two-second F1 and direction accuracy at 35%, 30%, 20%
and 15%. Ties favor fewer unmatched turns and smaller turn offset.

Select fixed settings using the pooled comparison and prefer settings that
also qualify in both recordings separately. Opposite-recording selection
tunes settings on one recording and evaluates that choice on the other.
The same pilots informed the earlier methods, and the human data used
6 breaths/min pacing. The simulation probes detector behavior under added
noise, uneven packet timing, missing packets, shallow motion, rate changes
and a quiet hold. Sensor-to-screen latency and breathing in a new sample
require prospective validation.

[Previous timing benchmark](../refinement/) · [Reproduce the recovery benchmark](https://github.com/GeorgeFejer91/breathing-polar/blob/main/analysis/README.md#polar-turn-recovery-benchmark)
