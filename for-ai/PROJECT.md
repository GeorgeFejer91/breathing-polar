# Project contract

## Purpose

Prepare a paper and publish cleared data from the breathing target-tracking
study conducted with [Respyra 2.0](https://github.com/GeorgeFejer91/respyra-2.0).

## Pilot feedback replay goal

Reconstruct how the recorded breathing would have appeared on the participant
display if a Polar H10 accelerometer estimator had driven the feedback. Show
the candidate traces alongside the original Vernier feedback against the same
target, trial clock, and display gain.

The candidates cover paired Polar and Vernier calibration, paced or uncued
Polar-only setup, and fixed-mount tracking without a dedicated setup. Once
setup ends, each estimate must depend only on available accelerometer packets
and the state carried forward from earlier samples. Use the belt and target
as comparison references.
Preserve warm-up, stale samples, and gaps. Apply the original gain and screen
limits after estimating the waveform.

This replay describes the display for the movements already recorded. The
packet clock is inferred. Measuring delivery latency or how breathing would
change under Polar feedback requires a live test. Follow the
[reconstruction protocol](RECONSTRUCTION.md) and
[verification gates](VERIFICATION.md) before exposing any candidate.

Find and rank the strongest real-time accelerometer-only waveforms against
both the paced target and the Vernier belt across all six recorded conditions.
Use signed Pearson correlation, phase-locking value, and absolute rate error.
Weight each condition equally in the overall ranking, and retain separate
rankings by reference, measure, pilot, and condition to check consistency.
Report simulation results by target rate as engineering evidence. The pilots
provide human data for one paced rate, 6 breaths/min.

### Public metric explanations

Give every published Polar tracker, detector, and benchmark outcome a named
entry under [How the Polar waveforms are estimated](../docs/index.html#waveform-methods).
Publish or update the entry in the same change as the metric. Each entry has
three labeled parts in this order.

1. **Plain language.** Say what the metric estimates or measures. Name the
   Polar accelerometer axes or features it reads, explain the transformation
   in everyday terms, and give the main settings with units. State which inputs
   are needed for setup, tracking, or scoring, including Vernier or a cue.
2. **Technical calculation.** Give the formula or reproducible algorithm with
   defined inputs and outputs, units, and the settings actually used. Include
   applicable windows, cutoffs, lags, fits, thresholds, or gains. For scores,
   name the source waveform, comparison reference, and aggregation.
3. **Sources.** Link to the exact implementation and the paper or upstream
   repository that supplied or inspired the method when applicable. Distinguish
   adaptations, library references, and study-specific choices. Identify
   study-developed metrics and cite their project code or protocol.

Give individually selectable replay markers and current benchmark
configurations their own entries, even when they share an algorithm. Describe
historical parameter sweeps by method family with a link to the full settings.

## Polar-only biofeedback study goal

Use Vernier recordings to benchmark a low-latency, signed chest-motion
waveform that can drive feedback using only Polar H10 accelerometer data.
Measure the tradeoff between cold start, uncued Polar-only setup and brief
paced Polar-only setup. Keep the paired calibration as an offline comparison.

- [x] Audit the paired-calibration dependency and compare 403 causal settings
  on the same 70 later trials from the two pilot recordings.
- [x] Record the [pilot results and runtime settings](../docs/polar-tracking/index.md).
  The strongest candidate used a 10-second paced setup, tilt with current,
  0.3 s and 0.6 s samples, and frozen coefficients and display gain. The
  strongest fixed no-setup recipe used negative X tilt and a 6 s trailing mean.
  Cross-recording method selection without any setup transferred poorly.
- [x] Compare [causal direction rules](../docs/polar-tracking/direction/index.md)
  with previous detectors on common trials. A two-update deadband and 0.8 s
  switch guard reduced brief false reversals in both regimes. The fixed
  no-setup detector used negative-X anchored rolling tilt PCA. Preserve
  the turn timing, stricter tolerance and polarity-inversion results.
- [x] Benchmark [faster causal direction estimators](../docs/polar-tracking/direction/refinement/index.md)
  against the published guarded detectors. Recommend the 10-second paced
  oscillator/slope blend and the fixed-mount dual-slope rule as prospective
  candidates. Both improved one- and two-second F1 in pooled replay.
  Two-second recall and opposite-recording transfer remain limitations.
- [x] Benchmark [Polar turn recovery](../docs/polar-tracking/direction/recovery/index.md)
  against the faster guarded detectors. The paced majority vote improved
  turn recall within two seconds in both recordings. The calibration-free
  duration-aware variant improved pooled recall with more unmatched turns.
  Keep the simpler no-setup incumbent as the default until prospective
  validation.
- [x] Search for a causal Polar waveform reaching signed target correlation
  0.90 and approaching the same-sample Vernier benchmark. Across 7,567
  configurations, 4,811 eligible without a Vernier calibration, the [paced harmonic study](../docs/polar-tracking/correlation/index.md)
  reached 0.913 on 24 reserved repetitions, or 0.909 with the motion guard,
  versus 0.938 for Vernier. Guarded target correlation across all 70
  post-setup trials was 0.887. Removing the paced cycle left a guarded
  Polar–Vernier correlation of 0.077 on the reserved repetitions.
- [x] Rank all 47 plotted Polar candidates in the standard replay and
  leaderboard using signed Vernier correlation before gain on the same
  24 reserved trials. Use these measured scores for marker order across
  table sorts, trial scopes and gain settings. Show undefined
  trial-gain scores with their usable trial counts. Open a reserved
  repetition with Vernier and the three highest-ranked Polar traces,
  and link each ranked configuration to its waveform. Selecting All returns
  the leaderboard to the 24 reserved trials, before gain, sorted by signed
  Vernier correlation. It also checks Vernier and the three highest-ranked
  Polar traces while preserving any additional checked traces.
- [ ] For the prospective study, qualify the frozen candidates on new
  recordings with an independent reference and measured device-to-screen
  timing. Include remounts, paced and spontaneous breathing, and motion.

### Bio-responsiveness with Vernier as the primary reference

Develop a causal Polar H10 feedback signal that preserves how the wearer
changes breathing depth, holds a chosen chest level, and changes their pace.
Use Polar-only setup and tracking. Score on original timestamps against
concurrent Vernier at a fixed, independently set scale. Keep the visual cue
outside the runtime estimate and the primary comparison. The target for
held-out signed Pearson correlation is at least 0.90. Treat phase locking,
upper and lower level agreement, and per-breath depth agreement as
co-primary with correlation. Also report timing, false movement during
holds, and coverage. Evaluate voluntary changes in pace against the
wearer's recorded breathing.

**Bio-responsiveness** means that changing respiratory effort changes the
displayed level in the same direction, by a usable amount. With setup,
posture, and scale fixed, compare two states before and after the wearer
changes effort. Measure control gain as `ΔPolar / ΔVernier` on the same
clock. For reference changes above measurement noise, require positive
gain on both rises and falls. The ideal gain on the shared normalized
scale is one. Measure rise and fall gains, direction success, whether
successive larger efforts still give larger outputs, and drift during
high, low, and intermediate holds. Freeze usable-gain and settling
tolerances before prospective scoring. A trace can be strongly correlated
with Vernier while having too little gain for reliable control.

For fixed sensor placement and posture, the steady display mapping
`F(x)` from measured breathing tilt `x` must satisfy `F(x₂) > F(x₁)`
whenever `x₂ > x₁` over the supported movement range, including excursions
beyond setup. A constant measured level must yield the same output
throughout a hold after any short settling interval. These are estimator
properties. Vernier-referenced gains and the hold and pace trials test
whether those properties translate to control by the wearer.

The estimate must respond beyond the setup range without a digital ceiling
or floor and maintain a level while measured tilt stays steady. Use the same
fixed mapping across trials. A moving baseline, amplitude normalization, or
pace prior that overrides a sustained voluntary input disqualifies the
candidate. Reset scale or offset only for a defined setup or repositioning.
Preserve usable display headroom separately from the signal representation.

- [x] Audit the guarded harmonic tracker on 24 reserved trials. Vernier r = 0.860, PLV = 0.969 and robust excursion was 53% of the belt’s.
- [x] [Compare absolute height and depth on the reserved pilots](../analysis/README.md#compare-waveform-agreement-and-height-on-the-reserved-pilots).
  The wearer scorer now includes concordance, bias, and peak and trough error
  on complete breaths. Across 46 replay readouts, unguarded harmonic led at
  r = 0.864 and CCC = 0.671, with rise and fall gains of 0.453/0.471.
  Full posture correction retained gains of 0.987/1.006 and ran 0.193 setup
  spans above Vernier. The pilots used Vernier feedback.
  The [fixed height transfer diagnostic](../analysis/README.md#check-fixed-height-corrections-on-later-trials)
  fit earlier Vernier offsets and gains separately from the Polar-only
  candidates. The 46 readouts retained their signed r on the 24 reserved
  trials. Full posture least squares lowered RMSE from 0.374 to 0.232
  spans while reducing rise and fall gains to 0.267/0.274.
  The [independent turn diagnostic](../analysis/README.md#align-independently-detected-polar-and-vernier-turns)
  matched 41 of 85 reference breaths for unguarded harmonic tracking and
  12 for sideways half correction at one second. On their respective
  matched ticks, alignment changed r from 0.900 to 0.911 and from 0.820
  to 0.815. Complete-turn coverage and original timing remain necessary.
  The [causal turn-filter screen](../docs/polar-tracking/control/index.md#can-a-short-filter-remove-false-turns-without-losing-breath-depth)
  raised complete matches to 30 of 85 with a trailing weighted average but
  lowered r from 0.785 to 0.750 and rise/fall gains from 0.951/0.984 to
  0.874/0.860. No selected filter passed any of 12 low quiet windows.
  An earlier-selected offline shift raised the weighted trace to 0.805 on
  shortened windows. Retain the unfiltered comparator for the wearer block.
  The [local gravity fit](../docs/polar-tracking/control/index.md#can-a-local-gravity-fit-separate-tilt-from-movement)
  gave reserved r = 0.7876 at one-eighth strength, versus 0.7850 unchanged
  and 0.7646 at full strength. All variants passed zero of 12 low windows.
  A varying simulated acceleration made 58 of 59 full corrections worse despite
  the packet magnitude check. Prefer independent motion measurements in the
  matched posture and depth block.
  The [rising and falling path comparison](../docs/polar-tracking/control/index.md#does-the-polar-tilt-follow-a-different-path-on-the-rise-and-fall)
  reached reserved r = 0.801 versus 0.785, with larger peak and trough errors
  and zero of 12 low quiet passes. Applying the correction only when the two
  Polar setup breaths supported it gave r = 0.799. The selected full path also
  reversed a small simulated adjustment during an otherwise flat hold.
  The [joint height and motion calculation](../docs/polar-tracking/control/index.md#can-polar-solve-for-breath-height-and-sideways-motion-together)
  retained reserved r = 0.801 and reduced peak/trough error from 0.426/0.474
  to 0.383/0.405 spans. It recovered both simulated 0.06-span adjustments at
  the known coupling and reversed one when coupling was set to 0.65 instead
  of 0.50. No setting passed a recorded quiet window. Use the matched posture
  and depth block to check whether the coupling transfers to measured leans.
  The [coupling calibration comparison](../docs/polar-tracking/control/index.md#would-a-better-sideways-calibration-close-the-vernier-gap)
  found opposing rest and setup estimates for Pilot 2. Requiring agreement gave
  r = 0.789 and gains of 0.986/0.994. With 121 tested couplings, choosing from
  reserved Vernier reached r = 0.802 per wearer or 0.815 per trial and passed
  no quiet windows even with individual fitting. This limits the payoff of
  improving the coupling alone in the measured geometry.
  The [fixed waveform mix](../docs/polar-tracking/control/index.md#can-combining-polar-waveforms-close-the-vernier-gap)
  found r = 0.824 for the best per-trial positive mixture in hindsight across
  28 tracks. Allowing unrestricted signed weights raised it to 0.936 with
  median total absolute weight above 157,000. A bounded signed fit transferred
  from the other wearer reduced peak/trough error from 0.353/0.307 to
  0.330/0.293 at r = 0.785, but passed none of 12 quiet windows.
  The [change mixture comparison](../docs/polar-tracking/control/index.md#can-changing-the-polar-blend-at-each-tick-recover-depth-and-timing)
  held r = 0.785 and near-unit gains when bounding baseline steps with the
  other readouts, with no quiet passes. Choosing the closest level to Vernier
  in the 28-track interval at every tick in hindsight reached r = 0.909 and
  gains of 0.968/0.954. The nearly perfect 0.9995 shape-only witness had 0.480
  gains. Test whether independent motion evidence can select useful levels.
  The [learned height selector](../docs/polar-tracking/control/index.md#can-polar-learn-which-height-to-trust-from-another-wearer)
  reached r = 0.765 from another wearer's earlier fit, with gain below 0.64.
  The movement-limited tree reduced peak error to 0.272 spans while
  retaining about 74% of the belt excursion and passing zero of 12 low
  quiet windows. A same-wearer Vernier fit reached r = 0.798. The shared
  simulated disturbance still distorted held height and depth changes.
  Use the planned posture and airflow observations to test shared readout
  error alongside independent depth changes.
  The [observed movement limits](../docs/polar-tracking/control/index.md#can-polar-stay-close-to-vernier-without-inventing-motion)
  still allow a hindsight minimum-height-error trace at r = 0.907, with
  PLV = 0.971 and rises and falls of 0.951/0.937. The strict height and
  excursion checks at r ≥ 0.90 pass only 11 of 24 trials, even with no
  step limit, with one pass in Pilot 1 and ten in Pilot 2. Eight of 12
  recorded low quiet windows permit a joint
  height-and-steadiness match. Use the physical comparison to test
  whether independent evidence of held level adds Polar height range.
  The [original Polar range setup](../docs/polar-tracking/control/index.md#can-polar-only-setup-improve-height-without-shrinking-breaths)
  reduced paced height RMSE to 0.233 spans with about half the belt
  excursion. A fixed normal-center shift reduced RMSE from 0.381 to
  0.337 and median low quiet height error from 0.350 to 0.215, preserving
  r = 0.785 and all measured excursions. The shifted readout bank
  permitted strict hindsight turn fits in 1/12 and 12/12 trials by pilot.
  Every causal variant still passed zero low quiet windows. Test held
  height under posture and independent airflow in the wearer comparison.
  The fixed shift is selectable in All and in the wearer recorder. The
  midpoint recorder emits both sideways readouts together and the XDF
  exporter verifies their fixed relation. Run the preflight with the
  physical sensors before using either selection for scored blocks.
  The [packet-continuity screen](../docs/polar-tracking/control/index.md#does-motion-agree-inside-and-between-polar-packets)
  matched 4/9 quiet windows at the same allowance as packet means.
  Gating timing with this evidence gave r = 0.778 and zero of 12
  joint quiet passes. Static tilt followed 33/51 small changes, versus
  19/51 with timing, while paced r fell to 0.576. The next
  [marked setup comparison](../docs/polar-tracking/control/index.md#which-polar-setup-should-we-test-next)
  isolates posture at comfortable low and high levels and then checks
  breath depth, pace and holds using independent reference recordings.
  The opt-in balanced posture recorder now fits all four signed leans
  at each setup level and uses a separate repeat to select from three
  simultaneous Polar mappings. A generated depth-dependent lean reduced
  high-hold error from 0.665 to 0.067 spans. The indistinguishable
  same-axis simulation retained direct tilt. The repeat also requires
  separated levels within each lean. It rejects a generated correction
  that lowered the worst hold error and reversed an increase in depth.
  The [posture range comparison](../docs/polar-tracking/control/index.md#would-wider-setup-leans-help-during-breath-holds)
  gives worst generated hold error of 0.263 spans after wider setup,
  down from 0.499. A depth-dependent case retains just 34% of a change
  despite r of 0.959. Compare setup ranges with independent posture and
  hold marks before choosing how much lean correction to use.
  The [two-size setup](../analysis/README.md#record-both-small-and-larger-setup-leans)
  now records the table and three comparators together. With a curved
  simulated response and moderate noise, hold error fell from 0.152 to
  0.015 spans and minimum gain rose from 0.805 to 0.970. With stronger
  noise the table was unavailable. Test the opt-in setup in the paired
  wearer recording before using it as a validated feedback method.
  The recorder now [groups breath levels within a lean](../analysis/README.md#check-how-well-each-setup-lean-was-repeated)
  and saves the measured Polar angle spread. In paired simulations with
  moderate pose error, allowing drift while staying in a lean cut median
  worst hold error from 0.286 to 0.156 spans and raised median minimum
  gain from 0.647 to 0.764. Large forward repositioning reduced minimum
  gain to 0.553 across the tested capture orders.
  The [optional early stop](../analysis/README.md#stop-the-repeat-early-when-all-corrections-fail)
  saved 12 repeat marks in 48 of 120 generated setups while matching
  every full-repeat selection. Dropping smaller repeats routinely
  selected worse held levels in 48 setups. Keep the smaller repeat for
  each correction that can still qualify and record capture order.
  The [packet coverage benchmark](../analysis/README.md#check-how-short-a-calibration-mark-can-be)
  now models setup marks on the two recorded pilot receipt clocks. The
  native recorder retains cadence across marks and excludes old rows.
  All 166,967 one-second replay starts gave at least two contributing
  packets. Compare the shorter mark against the full setup in a wearer
  recording before treating it as equivalent for level and hold accuracy.
  The [quieter-window option](../analysis/README.md#fit-from-the-quieter-part-of-a-calibration-mark)
  retains the full capture and chooses a one-second segment during setup.
  It lowered modeled worst hold error from 0.387 to 0.069 spans with early
  settling and from 0.397 to 0.018 with late movement. On 88 ordinary
  pilot rest windows selected by Vernier quietness, first-second versus
  full-window Polar direction differed by a median 0.127°. Compare the
  option in the synchronized wearer recording before adopting it.
  The [optional tilt-shift recheck](../analysis/README.md#repeat-a-calibration-mark-after-a-detected-tilt-shift)
  compares compact groups on either side of candidate splits and records
  both attempts when a mark is repeated. It detected 1,598 of 1,728
  injected steps. A settled replacement reduced simulated worst hold
  error from 0.498 to 0.029 spans for shifts into the wrong position.
  A steady offset throughout a mark remains ambiguous with Polar alone.
  Compare accepted and replaced marks against independent posture in the
  wearer recording.
  The [repeated upright mark comparison](../analysis/README.md#compare-repeating-just-the-upright-calibration-marks)
  added 12 marks and lowered the 90th percentile of worst hold error from
  0.383 to 0.144 spans with occasional simulated upright offsets. When a
  wrong upright offset persisted across all attempts, it rose from 0.574
  to 1.463. The live tracker now offers this setup with
  `--repeat-upright-anchors` and logs the attempts and six selected
  intervals. The [same-take comparison](../analysis/README.md#compare-first-attempt-and-repeated-setups-in-one-wearer-take)
  records both complete setups on the same Polar ticks and scores them
  against the same Vernier scale. Counterbalance which mapping drives
  the display across wearer takes to evaluate voluntary control.
  The [paired-take scorer](../analysis/README.md#score-two-takes-with-different-displayed-calibrations)
  verifies both display assignments and compares matched blocks on the
  first recording's independent Vernier scale. Generated XDFs showed a
  0.20-span improvement in tracker hold error and no displayed gain with
  clipping. Use the paired scorer with an unchanged belt mounting in the
  synchronized wearer comparison.
  The [Polar-only practice display bounds](../analysis/README.md#choose-fixed-display-headroom-from-polar-practice)
  reduced compression in reserved pilot trials from 456 to 57 ticks
  and from 29 to zero. Later Pilot 1 median displayed gain rose from
  0.65 to 0.90 while Vernier level error increased in both pilots.
  Use the same fixed bounds for both wearer takes and check visible
  movement at the planned depth extremes before scoring.
  The [robust posture fallback](../analysis/README.md#try-a-robust-fit-when-some-calibration-leans-disagree)
  reduced simulated worst hold error from 0.378 to 0.261 spans with
  bad fitting leans and clean qualification marks. With errors in
  both sweeps, the check accepted it once in 48 setups. The opt-in
  `--robust-lean-fallback` passed the live OSC loopback. The selected
  readout improved two high simulated holds and worsened two low
  holds. Compare both directions and both hold heights on the same
  wearer ticks before adopting the fit.
  The [extra-mark check](../analysis/README.md#check-breath-gain-beyond-the-setup-marks)
  reduced simulated low/high hold errors from 0.147/0.085 to 0.115/0.045
  spans when lean altered gain beyond the guides. With a repeatable
  posture-linked difference in true calibration depth, every accepted
  correction made its end worse. Keep it as a benchmark candidate and
  check matched depth with synchronized Vernier and airflow.
  The [same-breath lean check](../analysis/README.md#compare-a-lean-with-the-upright-readings-in-the-same-breath-hold)
  reduced simulated errors from 0.135/0.120 to 0.050/0.071 spans when
  holds started at different depths. When depth changed during the lean
  and recovered on return, all accepted corrections worsened their held
  levels. Require independent reference coverage through the lean itself.
  The [reverse-order upright check](../analysis/README.md#check-upright-calibration-marks-in-reverse-order)
  reduced simulated low/high hold errors from 0.484/0.263 to 0.002/0.003
  spans with linear tilt drift. A final middle mark identified a shifted
  pass in all 48 setups. If only the second pass's range changed, errors
  stayed at 0.151/0.151 despite r = 0.998. Compare marked ranges and
  later holds against the independent wearer references.
  The [fresh low and high checks](../analysis/README.md#check-both-ends-of-the-upright-calibration-range)
  selected the intended range in all 48 simulations when both marks
  repeated it. They selected the wider pass in all 48 when both marks
  repeated that error. Conflicting marks left all 48 setups
  unqualified. Check every setup mark with independent wearer references.
  The [live nine-mark comparison](../analysis/README.md#record-the-upright-range-check-live)
  records the middle-checked and qualified endpoint-checked scales on
  the same Polar ticks. The software OSC loopback tracked two over-range
  four-second holds and recovered after packet loss. Use the synchronized
  export to score both mappings. Counterbalance which mapping drives the
  wearer display and preserve the independent reference scale across takes.
  The [paired scorer](../analysis/README.md#score-two-takes-with-different-displayed-calibrations)
  now verifies both nine-mark display assignments. In generated XDFs,
  endpoint checks reduced tracker high-hold error by 0.20 spans and
  displayed error by 0.092 with a compressed margin. With hard clipping
  the displayed error stayed the same. Score both outputs in wearer takes.
  The [equal-weight upright fit](../analysis/README.md#give-repeated-upright-marks-equal-weight)
  keeps a longer marked capture from dominating the depth scale. In a
  controlled case, swapping one identical sample per mark had previously
  changed the high estimate by 0.273 spans. The paired export records
  each fit's weighting and checks it across assignments.
  The [between-mark step benchmark](../analysis/README.md#check-for-a-posture-step-between-calibration-marks)
  recovered simulated high-hold height from 1.230 to 0.002 spans of
  error after posture shifted between setup marks. Equivalent Polar
  readings from a true change in marked depth still left 0.299 spans
  of error at each end. Keep the step fit experimental and observe
  posture and respiration through the complete wearer setup.
  The [targeted endpoint retake](../analysis/README.md#repeat-the-endpoint-that-separates-competing-setup-fits)
  reduced simulated high-hold error from 0.307 to 0.002 spans when a
  single high mark was wrong and the repeat was accurate. Repeating
  the same error still led to 36 wrong fits in 48 setups. A valid high
  retake also left errors when the low mark still used the wrong depth.
  The pilot proxies lack the required calibration captures. Next verify
  actual marked leans, airflow and held levels in the synchronized wearer
  recording.
- [x] Run a [first direct-tilt screen](../analysis/README.md#voluntary-control-benchmark)
  on the raw pilot acceleration. The settings verified in simulation
  preserve over-range movement and stable holds. On the reserved human trials
  the development-selected direct correlation leader reached r = 0.470 and
  the lowest level-error setting reproduced 51% of the belt excursion.
- [x] Screen [lateral posture correction and finite-history phase correction](../analysis/README.md#posture-correction-and-breath-by-breath-level-scoring)
  on the same pilot windows. The lowest level-error setting reached
  Vernier r = 0.669, PLV = 0.906, and 40% of the actual excursion between
  Vernier turns. Simulated lateral lean was separable from a sustained
  hold. Lean in the breathing direction still displaced the estimate.
- [x] Add [bidirectional control scoring](../analysis/README.md#bio-responsiveness) on
  the reserved Vernier turns. The level-error winner moved in the correct
  direction on 95% of rises and 97% of falls, with gains 0.40 and 0.42.
  Higher fixed gain increased them to 0.70 and 0.74 and increased level
  RMSE. The same setup allowed a larger upward and downward command
  and sustained both levels in simulation.
- [x] Evaluate [cross-wearer transfer and adaptive tilt integration](../analysis/README.md#cross-wearer-transfer-and-adaptive-tilt).
  Other-wearer transfer reached Vernier r = 0.369 and 0.570 for the
  joint shape-and-control selections. Integrating motion along an
  adaptive axis preserved a steady value in a controlled input test
  and reached r = 0.618 on the reserved movements. The existing
  fixed-axis timing correction reached r = 0.669.
- [x] Screen [fast motion inside the raw Polar packets](../analysis/README.md#does-fast-polar-motion-add-breathing-information).
  Fixed-center transfer improved Vernier r from 0.338 to 0.437 and from
  0.595 to 0.610. Control gains moved toward one for one wearer and away
  from one for the other. An independent vibration burst displaced the
  high hold by up to 0.090 of full scale in a controlled input test.
- [x] Screen [beat-linked acceleration](../analysis/README.md#beat-linked-motion-as-a-timing-correction).
  Relative beat power gave rise/fall gains of 0.94/0.93 and 0.72/0.68.
  Vernier r was 0.519 and 0.565, with poor absolute level agreement.
  ECG timing improved the absolute-power model's correlation, which
  still reached only about 0.53. Relative power reduced simulated
  nuisance displacement to about 0.01 of the setup scale.
- [x] Screen [native packet timing and four-second level holds](../analysis/README.md#native-packet-timing-and-four-second-level-holds).
  Packet slopes and median variants reached at most r = 0.514 on
  the Polar pilot split. In 75 quiet four-second windows from the
  independent strain-gauge dataset, extrapolation amplified typical
  accelerometer variation even with a guard. A median improved the
  hold readout on one external sensor. Clean simulations alone
  understated this sensitivity to real measured movement.
- [x] Add [scoring for wearer-directed recordings](../analysis/README.md#score-a-wearer-directed-recording).
  Compare emitted Polar and measured display levels on the Vernier
  clock. Score holds, release timing, pace changes, movement gain,
  depth ordering, clipping and coverage. Exercise the scoring contract
  on the existing paced replay and known-input cases.
- [x] Screen [fixed curved levels and nonlinear motion corrections](../analysis/README.md#can-nonlinear-corrections-transfer-across-wearers).
  Other-wearer transfer reached at most r = 0.596 across the two
  selection rules. One cross-wearer curved level recovered gains near
  one and still had large absolute level error. Earlier same-wearer
  belt labels gave r up to 0.788 and 0.686. Simulated steady levels
  stayed fixed once the motion history settled.
- [x] Add an [unclipped Vernier comparison to the replay](../analysis/README.md#bio-responsiveness-view-in-the-replay) with levels beyond the setup range on one fixed axis. The table shows Vernier correlation, phase locking, separate rise/fall gains and absolute level error.
- [x] Add a [real-time Polar-only three-level setup and LSL bridge](../analysis/README.md#live-three-level-polar-calibration).
  Local loopback verified out-of-range levels, explicit absence on
  dropout, recovery at the fixed middle, and output timestamps. The
  two paced pilot setup proxies failed the three-level separation
  checks.
- [x] Add a [live wearer-control display](../analysis/README.md#live-wearer-control-display).
  The original Windows loopback logged 344 Qt swaps, clipping and dropout.
  The [two meter mappings in replay](../docs/polar-tracking/control/index.md#can-the-wearer-see-movement-past-the-display-range) show a 44.7 s pin at the old upper edge.
  The development meter preserves movement beyond either edge, with the displayed dot recorded separately from the raw signal.
  The [photodiode timing check](../analysis/README.md#check-display-timing-with-a-photodiode) detected known delays in XDF and the optical patch matched the live Windows display stream on rises, a fall, and dropout. Physical screen timing and wearer-directed Polar/Vernier recordings remain pending.
- [x] [Mark the paired box instructions on their display swaps](../analysis/README.md#show-and-record-the-paired-box-cues-on-the-live-display).
  Windows loopback matched all 13 markers to swaps while the dot continued
  to follow the independent Polar input. Synthetic XDF review and scoring
  used those phase commands. Collect a paired wearer take with airflow and
  retain the separate uncued pace block.
- [x] [Export a shared-clock wearer-control recording](../analysis/README.md#prepare-a-wearer-control-xdf-for-scoring).
  An XDF fixture with separate clocks verified independent Vernier setup
  scaling, display-to-emission linkage, clipping, dropout, and scoring an
  elevated four-second plateau. The old pilots lack both live output streams.
- [x] Screen [a learned timing correction that preserves held levels](../analysis/README.md#can-a-learned-timing-correction-retain-a-held-level).
  Cross-wearer transfer reached at most r = 0.559. An offline shift
  selected separately with each reserved trial's Vernier gave fixed
  direct tilt r = 0.756. The [later fixed-height retiming check](../analysis/README.md#test-how-much-timing-can-repair-with-fixed-polar-heights) bounded mean r at 0.878 using any height from the past second.
  Even with past and future heights, at most 3/12 quiet windows could meet the separate height and steadiness bounds. Prioritize physical measurements of level, placement, and posture.
- [x] [Audit the reference on open human hold recordings](../analysis/README.md#does-the-reference-preserve-a-held-level).
  The Auricle BIOPAC belt retained a median 33% of the early change
  after four seconds across 21 annotated bouts. It does not qualify as
  an absolute hold reference. Add a raw Vernier static-load check and
  qualify the acquisition chain on the physical fixture before scoring
  sustained levels. The [depth-camera hold comparison](../analysis/README.md#compare-raw-chest-depth-with-belt-height-during-recorded-holds) found six of eight late low-belt windows opposite the midpoint across the clock-offset sweep. A moving baseline raised pre-hold r from 0.217 to 0.373 and passed zero late holds. An [accelerometer-only practice hold setup](../analysis/README.md#does-setting-up-on-one-hold-help-the-chest-signal-follow-later-breaths) responded to 11/14 later BIOPAC holds, with 1/11 steady within 0.10 setup spans. Rest waveform r was −0.018. Keep the known-load and paired wearer tests as the next qualification of held level. The [CEBSDB filtering check](../analysis/README.md#check-whether-filtering-erases-the-measured-chest-level) found 19/20 byte-identical baseline/post-music waveform pairs. The separate long recordings gave median absolute r at most 0.430 even with hindsight timing and polarity. Exact modeled inversion preserved simulated held levels, while a 0.005-span input offset shifted final levels by 0.144 and 0.218 spans. Qualify held levels at the sensor input before treating digital compensation as a control readout.
  The [Auricle inverse-filter diagnostic](../analysis/README.md#test-whether-reversing-the-belt-decay-recovers-a-known-height) reduced the median four-second change from 0.405 to 0.006 spans across nine later annotated holds using a time constant frozen on two separate wearers. The same inverse erased a true reduction in the matched simulation. Keep this archive out of absolute-height qualification and measure the actual Vernier chain with the known-load fixture.
- [x] [Compare simulated placements on measured human chest motion](../analysis/README.md#screen-strap-placement-with-optical-chest-motion).
  Nine optical placements showed a trade-off between shape agreement
  and sensitivity to small torso rotations. A forward-lean calibration
  reached optical r = 0.892 across 18 matched holds, while sideways lean
  produced an error over ten times the setup span. Test forward and
  sideways changes separately in a physical placement comparison.
- [x] [Test a projection constrained against both posture directions](../analysis/README.md#minimize-the-worst-effect-of-posture-in-both-directions).
  The best-supported lower lateral placement still showed a modeled
  posture error near one setup breath span. The fixed-scale Polar
  pilot screen reached at most r = 0.591 among the development-selected
  variants. Equal tilt from breathing and lean remains ambiguous.
- [x] [Record independent opportunity marks and review events](../analysis/README.md#record-and-review-wearer-control-events).
  Local LSL received all operator records through the completion marker.
  A shared-clock XDF fixture verified that the reviewer receives Vernier
  and airflow only, a reviewed time supersedes the operator mark, and
  missing reviews, recorded markers or airflow cannot pass unnoticed.
- [x] Test [positive fixed gain curves and breath-depth ordering](../analysis/README.md#fixed-gain-curves-and-breath-depth-ordering).
  Piecewise gain barely changed depth ordering across wearers. Weighting
  the turn sizes produced up to threefold overshoot in one paced pilot.
  A motion gate removed the added timing correction within 0.4 seconds
  of a simulated hold and reduced held-out waveform agreement.
- [x] [Compare signed heartbeat shape with matched tilt gain](../analysis/README.md#does-heartbeat-shape-add-independent-level-information).
  In the correlation-selected configuration the beat feature improved
  rise/fall gains from 0.59/0.61 to 0.64/0.66 and reduced Vernier r from
  0.662 to 0.654. The stronger beat weight selected for level error lost
  more waveform agreement. A simulated independent change in beat shape
  displaced a stable hold.
- [x] [Stress-test fixed readouts on independent human plateaus](../analysis/README.md#compare-fixed-readouts-on-independent-human-plateaus).
  Three of six held-out FOSTER records had a qualifying belt plateau pair.
  The gated acceleration estimate recovered gains of 2.01, 0.58 and 1.84
  and reached median r = 0.080 during spontaneous breathing. On 32 new held-out FOSTER recordings, the [same-site comparison](../analysis/README.md#compare-acceleration-and-contact-force-at-the-same-chest-location) gave r = 0.539 for gated acceleration, 0.540 with vibration, and 0.402 for PZT contact force. No method passed both levels and drift on any of 17 qualified plateau pairs. The archive
  used one chest acceleration axis and an abdominal belt.
- [x] [Test fixed axis calibration across recorded postures](../analysis/README.md#transfer-a-frozen-breathing-axis-across-postures).
  Penalizing out-of-band setup motion halved simulated lean error but
  reached Vernier r = 0.458 on reserved Polar trials. Standing transfer
  with seated calibration displaced the external patch baseline by
  about two to three display units. In an [independent two-band archive](../analysis/README.md#test-frozen-accelerometer-levels-against-two-shirt-respiration-channels), the 200 Hz model gave chest r = 0.381 at rest and 0.202 during later standing. The latter rise/fall gains were 0.317/0.318, while the two reference bands agreed at r = 0.893. Test physical placement and known-motion calibration on new paired recordings. [Removing measured torso rotation from standing optical tilt](../docs/polar-tracking/control/index.md#does-removing-torso-rotation-help-chest-tilt-track-breath-depth) gave median waveform r = 0.575 fixed, 0.527 with half the correction and 0.461 with the full correction against spirometry. Across 321 expirations, whole-chest shape reached depth r = 0.895 versus 0.325 for fixed local tilt. Favor comparisons of expansion-sensitive mounts as well as controlled posture during paired validation. [A three-marker back path](../docs/polar-tracking/control/index.md#can-a-strap-across-the-back-drive-the-polar) reached r = 0.902 for waveform and 0.768 for depth against standing spirometry. The modeled 2:1 reduction fitted 21/21 over the ±20 mm range. Packet averaging gave r = 0.864, PLV = 0.942 and fall gain = 0.948. Lead raised r to 0.886 with lower phase locking and depth agreement. Qualify back-path motion, play and holds on a physical H10 before comparing against Vernier. [A several-packet timing comparison](../docs/polar-tracking/control/index.md#can-a-longer-packet-history-improve-the-back-strap-signal) found reserved simulated r = 0.877, depth r = 0.749 and PLV = 0.946 with a short median trend. A three-packet fit reached r = 0.902 with PLV = 0.782. No setting improved the native Polar–Vernier comparator. Simulated 0.12-span reversals retained 0.067 spans at 0.10 mm play or 0.097 at 0.05 mm. Measure the 0.48 mm strap-input reversal in both directions with the 2:1 test fixture. The [single-input test program and XDF scorer](../analysis/README.md#score-the-single-input-back-strap) generate six 0.48 mm reversals and two box cycles. A synthetic XDF separated 0.10 mm linkage loss from 0.02 mm readout loss for all six and verified all four holds. Run this 218.25 s program with independent strap and carriage gauges on the assembled fixture. The [straight-span comparison](../docs/polar-tracking/control/index.md#would-a-straight-span-between-two-back-anchors-work) gave simulated waveform r = 0.880 and PLV = 0.946 with comparable depth and lower peak error than the guided path. At 2:1, 20/21 straight-span setups cleared readability and travel, rising to 21/21 with one setup-only direct drive. The [guide-motion bench check](../analysis/README.md#score-the-single-input-back-strap) applies four measured 2 mm guide strokes at fixed high and low levels. Synthetic XDFs recovered 0.24 mm false carriage motion and 0.20 mm H10-equivalent motion and rejected a 0.50 mm anchor slip between plateaus. Run this 292 s program with independent anchor, guide and carriage gauges on both geometries. The [placement screen](../docs/polar-tracking/control/index.md#does-a-second-strap-location-help-track-breath-depth) selected an upper-back contribution on eight participants. On 13 held-out participants it improved depth r from 0.734 to 0.767 but increased peak and trough errors from 0.419/0.435 to 0.632/0.599 setup spans. Keep the single mid-back span as the first physical comparison. The [drive reduction comparison](../docs/polar-tracking/control/index.md#can-a-32-drive-preserve-smaller-changes-with-room-for-deep-breaths) covered 21/21 at 3:2 including a 0.5 mm centering allowance. With 0.10 mm simulated play it kept 69% of a 0.48 mm reversal in the worst direction and level, versus 56% at 2:1. Both gave r = 0.880 against standing spirometry. The 3:2 bench option expects 0.32 mm at the drum. Compare it with 2:1 on the assembled fixture. The [support orientation replay](../analysis/README.md#straight-back-support-orientation) passed 402/446 imposed holds at full front-to-back tilt transfer versus 182/446 for a left-to-right axle. Quarter transfer passed 446/446 on the former with standing spirometry r = 0.879. Measure support angle and drum-relative travel separately on the fixture. The [paired reversal comparison](../docs/polar-tracking/control/index.md#will-a-small-breath-adjustment-survive-support-motion) detected 444/444 at 3:2 with quarter tilt transfer and 0.10 mm play, with zero false steps. Reducing modeled play to 0.05 mm raised median retained motion from 69% to 84%. Compare measured reversals with matched no-change controls on the physical support. [Live packet readout under modeled delay and loss](../docs/polar-tracking/control/index.md#how-do-late-or-missing-packets-affect-the-back-strap-signal) found 444/444 responses within 1 s with 200 Hz and a last-30-ms average under variable delay, with zero false responses. Packet loss raised median response to 1.5 s and produced four false responses with the short forecast. Test the final-30-ms readout alongside the live lead and log actual packet arrivals in the physical comparison. The [single-input bench scorer](../analysis/README.md#score-the-single-input-back-strap) now checks and scores all four recorded readouts on the same clock, including reversals, holds and waveform agreement. Generated XDFs verified alternate gains and rejected mismatched levels, ticks and dropouts. Collect a 3:2 physical take with `polar_packet_short` displayed, then compare the four readouts against the same carriage gauge. [Standing spirometry with the live readouts](../docs/polar-tracking/control/index.md#which-live-readout-best-follows-standing-breathing) reached 200 Hz r = 0.782 and PLV = 0.972 for the development-selected direct readout with regular modeled delivery, or r = 0.717 and PLV = 0.970 with variable delay. Full lead reached r = 0.881 and PLV = 0.623 with regular delivery. Retain the direct and 30 ms readouts in the physical comparison and score depth, gains and holds alongside waveform agreement. [Fixed lead on agreeing packet motion](../docs/polar-tracking/control/index.md#does-a-fixed-prediction-avoid-false-movement-during-packet-loss) shortened median simulated reversals to 0.7 s with zero false controls under packet loss. It lost standing depth and phase agreement. On the actual pilot H10 recordings the strongest fixed lead scored r = 0.480, versus 0.494 for last 30 ms and 0.778 for vibration correction. Keep the existing comparators for the prospective paired recording. The [combined alignment and play model](../docs/polar-tracking/control/index.md#how-much-support-tilt-can-the-back-strap-tolerate) passed at 18.75% transfer for 0.05 mm play or 12.5% transfer for 0.10 mm across the tested ±30° bearings. At 0.10 mm play and 25% tilt transfer, the aligned model recovered 1,332/1,332 reversals but only 1,296/1,332 steady and accurate held heights. Check the combined tolerance on the physical assembly. [Straight versus guided live readouts](../docs/polar-tracking/control/index.md#does-adding-a-middle-guide-improve-the-live-readout) found variable-delay waveform r = 0.822, 0.821 and 0.818 for straight, half-guided and guided routes with the final-30-ms readout. A 2 mm guide-only perturbation caused 0, 39 and 108 false held-height changes in 234 tests per route. The guided route exceeded ±20 mm for one of 13 wearers. Qualify the straight assembly first and use guide-motion holds if testing a guided variant. The [support tilt bench scorer](../analysis/README.md#measure-support-tilt-separately-from-drum-travel) reports total apparent motion and isolates contamination from recorded drum travel. Synthetic XDFs recovered a 0.20 residual transfer for both rotation directions, found between-dwell spikes and rejected a temporary anchor slip. Record the signed angle with the independent gauge and run it alongside the reversal and box holds on the straight assembly. The [paired tilt-reversal scorer](../analysis/README.md#score-a-reversal-during-matched-support-tilt) checks matching support trajectories and records both true reversal gain and false control motion. Synthetic XDFs recovered a 0.34 mm matched step from 0.48 mm and caught between-dwell mismatches and spikes. Run this pair at all three heights and in both directions on the physical straight mount. [Two simulated Polars matched by capture time](../analysis/README.md#compare-two-polars-at-the-same-sample-time) passed all 446 held levels under full support tilt, but gave standing waveform r = 0.809 with uneven delivery and missed the one-second response deadline during support loss. A single sensor with quarter tilt transfer also passed 446/446 and gave r = 0.842. Qualify the single-sensor isolation on the assembled fixture first. The [three-pose alignment comparison](../analysis/README.md#align-two-polar-accelerometers-using-locked-poses) recovered the 0.48 mm reversal and gave 0.035 mm hold error with co-timed readings under simulated shared motion. With uneven delivery it reached r = 0.804 against standing spirometry, versus 0.842 for the isolated single-sensor model. An extra 30 mg at the rotor increased hold error to 0.242 mm. The [gravity-weighted pivot model](../analysis/README.md#check-a-gravity-weighted-support-under-cord-load) detected 444/444 reversals with 0.025 mN·m opposing torque and 14/444 with 0.100 mN·m, with zero false settled controls at either load. The [loaded-reversal scorer](../analysis/README.md#score-a-loaded-reversal-and-its-fixed-length-control) checks the independently measured force and four-second hold. Generated XDFs caught a hidden 0.18 mm display step that would reach 0.26 mm after subtracting the quiet control. If using a weighted pivot, record actual load and verify both directions before the wearer test.
- [x] [Add a live development setup with marked posture changes](../analysis/README.md#live-setup-with-marked-posture-changes).
  Synthetic LSL verified the seven capture windows, held over-range
  level, dropout and low-level recovery. Simulated correction reduced
  one distinct lean's false movement from 0.382 to under 0.001. With
  two differing lean directions, it worsened error at the low hold.
  Run the comparison on independently reviewed paired wearer data.
- [x] [Record and score both posture mappings on the same emission ticks](../analysis/README.md#compare-the-two-posture-mappings-on-one-recording).
  Synthetic LSL delivered 70 paired ticks and the XDF fixture recovered
  opposing effects at high and low holds. The exporter checks the
  displayed mapping, tick alignment and dropout. Paired wearer recordings
  under each displayed mapping are still needed to test voluntary control.
- [x] [Compare posture correction at all three setup levels](../analysis/README.md#check-posture-correction-at-low-and-high-levels).
  Synthetic LSL verified the 11 captures and 60 paired emissions.
  Checking each capture reduced the low-hold regression in the
  two-direction simulation. Only 13 of 34 virtual optical trial/site
  pairs selected a correction and the aggregate changes were small.
  The paired human Polar/Vernier comparison is outstanding.
- [x] [Fit separate posture adjustments at low, middle and high levels](../analysis/README.md#let-posture-shift-the-low-and-high-anchors-independently).
  The ordered anchor lines preserved positive gain and improved
  depth-dependent lean simulations. Optical recordings with virtual
  leans showed small benefits and regressions by site. Keep this
  candidate in the benchmark until physical paired validation. [Single-axis rotation correction](../analysis/README.md#compare-rotation-and-linear-corrections-for-a-single-lean-axis) preserved noiseless simulated holds on the modeled axis, with 0.236 spans mean hold error at 5° mismatch. Inferring lean from initial rest retained only 0.148 of one wearer's setup breath variation before shrinkage. With timing the inverse gave reserved r = 0.500, PLV = 0.790 and 0/12 jointly steady-and-accurate quiet intervals. Retain the vibration comparator and isolate lean from chest level during marked calibration.
- [x] [Compare separate timing offsets for rising and falling tilt](../analysis/README.md#compare-separate-timing-offsets-for-rising-and-falling-tilt).
  At matched gain, Vernier r stayed at 0.66 and PLV rose from 0.913 to 0.919.
  Separate offsets corrected simulated delays and amplified hold noise.
- [x] [Model a passive expansion-to-tilt mount](../analysis/README.md#convert-chest-expansion-into-polar-tilt).
  Optical holds reached r = 0.952 and entry/release gains of 0.95/0.97.
  Near-flat setup caused severe errors. Irregular strain-belt r reached 0.681.
- [x] [Prepare a displacement and hold check for the physical mount](../analysis/README.md#check-a-physical-expansion-to-tilt-mount). [Measured standing translation](../analysis/README.md#replay-measured-sideways-motion-through-the-weighted-pivot) raised early false controls from 2/444 to 14/444 with rigid support. Under [combined motion and cord load](../analysis/README.md#combine-sideways-motion-and-opposing-cord-pull), a longer pivot offset improved full-hold pairs from 317/444 to 390/444 at 0.050 mN·m, and development-selected damping reached 403/444 with one false control. The [adjustable weighted pivot](../experiment/polar-linkage-bench/README.md#assemble-the-adjustable-weighted-pivot) has printable parts for independent rotor and support motion. [Generated XDF tests](../analysis/README.md#score-matched-sideways-motion-and-the-full-hold) verified matched slide and hold scoring. [The Polar-only shaft calibration](../analysis/README.md#calibrate-the-drum-around-its-measured-shaft) reduced modeled endpoint hold error from 5.89 to 0.14 mm as shaft inclination varied around 45°. The [fixed wide-drum display scale](../analysis/README.md#keep-the-full-drum-travel-linear-on-the-display) rendered the 0.48 mm reversal at both endpoints as a median 4 pixels at 760 × 680 and 2 at 420 × 400. Compare both calibrations with measured cord travel and support motion, and record the chosen display scale.
  The [bench fixture](../experiment/polar-linkage-bench/README.md) and [carriage](../experiment/polar-linkage-bench/README.md#build-the-moving-carriage) have printable parts for 40 mm of modeled travel. The [stage program](../experiment/polar-linkage-bench/README.md#run-the-same-motion-program-at-each-ratio) includes 18 reversals, three exchanges and eight box holds. The [printable two-tape feed](../experiment/polar-linkage-bench/README.md#convert-raw-tape-motion-before-the-averaging-pulley) has six meshes. Twenty-one capstan poses and two carriage extremes cleared CAD checks. The [five-gauge bridge and scorer](../experiment/polar-linkage-bench/README.md#record-the-raw-tape-inputs-with-the-three-displacement-gauges) compare tape pulls, capstan outputs and carriage. Synthetic XDF isolated 0.60 gain at the chest capstan and 1.00 gain from the measured stage mean to the carriage. Physical assembly, preload and gauge qualification are pending. The [independent feed and carriage play comparison](../analysis/README.md#budget-play-across-both-tape-feeds-and-the-carriage) retained 0.306 mm of a 0.48 mm imposed reversal at 4:1 with 0.05 mm play per feed and 0.03 mm at the carriage. At 0.10 mm carriage play it kept only 0.057 mm even with ideal feeds. Measure each clearance on the assembled fixture. The [five-gauge raw tape program](../analysis/README.md#check-048-mm-reversals-from-the-raw-tape-inputs) scored 18 reversals and six exchanges in a generated XDF, separated a 0.864 mm feed shortfall from carriage transfer, and checked response timing on the captured clock. Run it at measured high and low positions on the physical assembly.
- [x] [Test starting friction in the weighted Polar support](../analysis/README.md#test-how-bearing-friction-affects-a-weighted-polar-mount).
  With the same integrator and shorter optical derivative, 0.40 mN·m
  of modeled starting torque lowered loaded passes from 412 to 356
  of 444 and introduced eight false controls. Standing correlation
  stayed near 0.84 against spirometry. Measure starting torque at
  the working preload. In a [12-setting screen](../analysis/README.md#select-a-weighted-mount-setting-with-bearing-friction),
  the 50 mm balance offset led on all tested development configurations.
  Increasing damping from 0.50 to 0.80 improved development and lost
  two passes on the shorter, loaded reserved condition at 0.40 mN·m.
  Compare the two damping levels after measuring the assembled carrier's
  starting torque and chassis coupling.
- [x] [Check the relative clock fit on a third shared motion sequence](../analysis/README.md#qualify-the-relative-clocks-of-two-polar-sensors).
  Generated two-H10 XDFs recovered 375 ppm of relative drift and rejected
  a 30 ms jump on the reserved sequence without changing the fit. Use the
  check with two physical H10s locked together before testing paired
  motion cancellation against the displacement gauge.
- [x] [Compare live clock-aligned Polar feedback with the rotor alone](../analysis/README.md#show-clock-aligned-feedback-from-two-polars).
  The Windows OSC-to-LSL loopback preserved two four-second over-range
  holds within 0.001 setup spans and blanked on support loss.
  The 52-second imposed-motion model gave paired r = 0.990, phase
  locking = 0.976 and settled hold error = 0.0008 setup spans RMS.
  Run the paired and single-sensor readouts against the same physical
  gauge before comparing them on a new wearer with Vernier and airflow.
- [x] [Verify both raw packet streams before scoring paired feedback](../analysis/README.md#audit-paired-polar-feedback-against-vernier).
  Windows loopback reproduced all 686 ticks after XDF packaging. The
  generated independent belt hold exposed 0.400 spans of level error.
  Run the same audit and blinded airflow review on the next wearer take.
- [x] [Compare live paired window lengths and short leads](../analysis/README.md#compare-paired-averaging-windows-and-short-timing-corrections).
  On 39 reserved standing trials with uneven delivery, 60 ms raised PLV
  from 0.797 to 0.891 with waveform r = 0.796. It improved the imposed
  hold error from 0.061 to 0.050 mm and retained 0.476 mm of a 0.48 mm
  adjustment. Compare the selectable 60 ms window with 30 ms on the
  physical fixture before new Vernier and airflow recording.
- [x] [Compare paired and drum-only readouts at the same emission ticks](../analysis/README.md#compare-the-paired-readout-with-the-same-drum-polar-alone).
  The export reconstructs the exact shared rotor window and the latest
  rotor-only window. Same-trial scoring includes common-clock waveform,
  phase, breathing depth and coverage. A half-depth synthetic trace kept
  r = 1.00 while rise and fall gains correctly scored 0.50.
  Under variable packet delay on 39 standing trials the newest drum
  trace reached r = 0.842 versus 0.807 for the pair. In the separately
  imposed tipping holds, the pair reduced same-time drum error from
  3.487 to 0.061 mm. Use the comparison on the next wearer take.
- [x] [Compare forecasting the support with waiting for measured samples](../analysis/README.md#test-predictions-for-a-late-support-packet).
  An unchecked linear forecast reached r = 0.811 with uneven delivery
  and produced 2.493 mm worst error during an imposed sudden tip.
  Checking recent motion reduced that error to 0.267 mm. The measured
  pair stayed within 0.086 mm. Use the measured pair for the physical
  hold comparison with a displacement gauge.
- [x] [Compare packet-boundary timing using measured H10 delivery traces](../analysis/README.md#compare-aligned-and-staggered-polar-packet-boundaries).
  Aligning packet ends reduced quiet modeled median sample age from
  169 to 135 ms and improved reserved standing r from 0.843 to 0.865.
  Forced overlap left zero of twelve complete holds at every offset.
  The clock report measures phase early and late. Use it during the next
  two-H10 physical qualification before wearer testing.
- [x] [Test fixed acceleration offsets in the paired setup](../analysis/README.md#check-fixed-accelerometer-offsets-in-the-paired-setup).
  Fitting six stationary poses lowered simulated settled hold p95 error
  from 0.216 to 0.062 mm at the imposed offsets. A 2° support shift after
  setup restored 0.544 mm of error at a reserved locked pose. Check both
  neutral and independent high and low holds on the locked mount and gauge.
- [x] [Run offset correction in the live paired bench tracker](../analysis/README.md#run-the-sensor-offset-correction-on-a-paired-bench-fixture).
  The optional mode preserves all three raw rotor captures and refits
  their signed scale after removing fixed XYZ offsets. The Windows
  loopback held 1.8 and −0.7 for four seconds and the XDF audit
  reproduced all 688 emitted ticks. Compare both modes on the assembled
  fixture with a displacement gauge before choosing a wearer setup.
- [x] [Score paired live feedback against independent gauges](../analysis/README.md#check-the-live-paired-tracker-against-a-displacement-gauge).
  The software rehearsals replayed 1,128 and 1,129 live ticks and recovered a
  0.319 mm estimate for the simulated 0.320 mm carriage reversal.
  Score corrected and ordinary fits on common ticks after auditing the
  original packets. Repeat after physical refit before wearer testing.
- [x] [Compare local leads using only co-timed Polar samples](../analysis/README.md#check-a-short-lead-from-paired-samples-that-already-arrived).
  The 40 ms lead raised reserved aligned waveform r from 0.865 to 0.872
  while phase locking fell from 0.868 to 0.812 and depth r decreased.
  No lead shortened the median response to imposed 0.48 mm reversals.
  Use the measured trace for the physical comparison.
- [x] [Check both clock-qualified Polar inputs before a wearer take](../analysis/README.md#check-both-polar-inputs-before-a-paired-wearer-take).
  The Windows rehearsal found all eight outlets, observed 5.9 seconds of
  uninterrupted simulated display feedback, and rejected repeated blanks
  and a stale support identity. Use these checks and inspect a short XDF
  with the assembled strap and independent references before scoring.
- [x] [Compare four back strap paths on matched breaths](../analysis/README.md#compare-back-strap-paths-with-paired-polar-timing).
  The raised guide reached standing waveform r = 0.869 versus 0.865
  for the straight span. It lowered normalized fall gain from 0.896 to
  0.866 and added up to 0.432 mm of false feedback during imposed holds
  when the guide alone moved. Start physical qualification with the
  straight span and reserve Vernier and airflow for prospective scoring.
- [x] [Use shaft inclination to estimate support motion](../analysis/README.md#correct-drum-height-from-the-tilt-along-its-shaft).
  A locked-drum setup rejected a simulated lean in its learned direction.
  With measured torso motion applied to a virtual mount at full transfer,
  the correction lowered matched reversal passes from 356 to 352 of 444
  and increased false steps from 29 to 34. Standing r stayed near 0.82.
  Prioritize mechanical isolation and measure both axes of support tilt
  if qualifying a correction on an assembled fixture.
- [x] [Model the H10 away from the axle](../analysis/README.md#check-acceleration-from-an-h10-mounted-away-from-the-axle).
  At 20 mm above the axle, the short prediction differed from the centered
  display by 0.945 mm during a simulated 0.48 mm reversal. Deep airflow r
  fell from 0.910 to 0.892 when the virtual sensor moved above the axle.
  Motion fitting reduced large hold entry error and increased the small
  step discrepancy. Include centered and offset sensor placements in
  the physical fixture comparison.
- [x] [Estimate H10 offset from independent drum rotation](../analysis/README.md#estimate-the-h10-offset-from-a-drum-gauge).
  An XDF with exact native packets, contact marks and a drum gauge
  recovered a generated 12 mm by -8 mm offset as 11.96 mm by -7.95 mm.
  The faster check sweep gave 1.19 mg residual, versus 11.20 mg with a
  centered sensor model. Changing the virtual mounting position failed
  repeatability. Measure the actual H10 position before comparing
  packet predictions on the assembled fixture.
- [x] [Test motion checks on the short prediction](../analysis/README.md#limit-prediction-when-the-rotor-measurements-disagree).
  At 20 mm above the axle, tapering the lead at 1% height disagreement
  lowered worst simulated 0.48 mm reversal overshoot from 1.633 to
  0.147 mm. The direct readout matched that overshoot and had lower
  late-hold variation, 0.054 versus 0.240 mm. Carry the direct readout
  into the measured offset and small-adjustment bench comparison.
- [x] [Compare terminal packet averages and fits](../analysis/README.md#measure-height-at-the-end-of-each-completed-packet).
  The 60 ms mean beat the 30 ms mean on reserved pilot Vernier r
  (0.537 vs 0.500) and simulated off-axis overshoot (0.081 vs 0.147 mm).
  Virtual deep airflow r fell from 0.877 to 0.870. Compare both means
  on the same recorded packets and independent gauge in the fixture.
- [x] [Score the 60 ms mean from exact recorded batches](../analysis/README.md#score-the-single-input-back-strap).
  A generated 200 Hz loopback replayed all 1,010 ticks with zero
  difference. Both means had 931 finite ticks and matched the two
  settled generated hold levels. On the physical fixture, record the
  raw packets, original inference journal and independent gauge in one take.
- [x] [Make the 60 ms average selectable for live feedback](../analysis/README.md#run-the-30-and-60-ms-averages-as-live-feedback).
  The software loopback drove the output from 60 ms, recorded both
  averages on 1,014 shared ticks, replayed them exactly, and scored two
  generated holds against the reference. Record which average was shown
  during each prospective wearer take.
- [x] [Plot both packet averages against Vernier in the replay](../analysis/README.md#bio-responsiveness-view-in-the-replay).
  The published scores preserve the 24 reserved trials and 18 quiet
  reference windows. Both direct averages are selectable on the
  original clock and fixed height scale.
- [x] [Compare adaptive packet means against fixed windows](../analysis/README.md#compare-fixed-and-adaptive-packet-averages).
  Fixed 120 ms gave pilot Vernier r = 0.568 and 2/12 steady windows,
  with 1/48 uncued pace changes versus 4/48 at 60 ms. The strongest
  adaptive waveform r was 0.559. Keep the 60 ms readout for paced and
  uncued comparison and test the 120 ms mean as a separate hold comparator.
- [x] [Make the 120 ms hold comparator selectable live](../analysis/README.md#run-the-120-ms-average-in-a-live-hold-comparison).
  The software loopback replayed all 1,013 tracker ticks exactly and scored
  two generated four-second holds. The browser replay shows all three
  averages with Vernier in the trial, quiet-window and score views.
  Record all three on the same packets in the paired wearer test, with
  Vernier and independent airflow.
- [x] [Test an inverse for partially transmitted reversals](../analysis/README.md#test-whether-correcting-strap-play-restores-small-adjustments).
  The matching simulated inverse recovered both small steps and held heights.
  Pilot vibration tilt r moved from 0.778 to 0.780 with no joint quiet passes
  or additional pace changes. Measure small-step gain and quiet noise on the
  assembled fixture before choosing any correction for mechanical play.
- [x] [Fit and score mechanical play on separate bench movements](../analysis/README.md#check-a-strap-play-correction-on-held-out-bench-movements).
  The opt-in XDF check fit only the middle reversals and restored all four
  held-out steps and four box heights in the generated loss case. A direct
  linkage with noisy Polar feedback stayed within measured repeatability.
  Run the same 3:2 profile on the assembled fixture with both gauges.
- [x] [Compare geometric chest-width and depth drives](../docs/polar-tracking/control/index.md#does-combining-chest-width-and-depth-improve-the-modeled-polar-signal).
  The selected perimeter lever gave modeled waveform/depth r of
  0.855/0.702 against standing spirometry in 13 held-out people, with
  worse peak and trough errors than back width alone. Use the mid-back
  width route first in the physical comparison.
- [ ] Record the assembled fixture with an H10 and independent displacement gauge. At modeled 200 Hz with 36-sample packets, the [live timing replay](../analysis/README.md#replay-the-weighted-mount-through-the-live-packet-tracker) gave r = 0.927 normal, 0.948 deep and 0.919 against aeration. With [modeled 50 Hz output](../analysis/README.md#compare-local-packet-forecasts-at-two-output-rates), short prediction gave r = 0.707 panting and 0.923 aeration, with worst first/final simulated box errors of 0.204/0.097 mm. The [four-readout live comparison](../analysis/README.md#compare-shorter-packet-readouts-in-a-live-recording) supports 50 Hz. The [exact OSC audit](../analysis/README.md#record-the-exact-osc-acceleration-packets-in-the-xdf) reproduced 1,010 ticks with zero error and linked 1,172 display frames in a generated XDF. [Next-frame scheduling](../analysis/README.md#show-each-complete-packet-on-the-next-display-frame) improved variable-delay standing replay r from 0.802 to 0.840, with 0.870 phase locking in both cases. The native pilot comparison changed from 0.494 to 0.500 for last-30-ms tilt and passed 0/12 recorded quiet windows at either rate. The [measured H10 receipt replay](../analysis/README.md#replay-measured-h10-packet-delays) gave quiet 50 Hz short-lead r = 0.906 normal, 0.940 deep and 0.904 against aeration. Aeration gains were 0.762/0.754. All 48 quiet simulated holds had recent feedback versus 8/48 under forced Wi-Fi overlap. A [guarded 120 ms line](../analysis/README.md#test-a-forecast-that-accounts-for-packet-delay) raised quiet panting r from 0.536 to 0.579 and aeration r from 0.904 to 0.914. Aeration gains remained 0.769/0.764. On the original strap, the delay-adjusted line gave Vernier r = 0.458. Adding one-quarter of its correction to vibration tilt gave r = 0.776 versus 0.778 alone. Both passed 0/12 quiet windows. The [marked-motion timing bound](../analysis/README.md#test-a-marked-setup-movement-for-packet-freshness) preserved all 48 quiet simulated holds. With a 50 ms timing mark, it removed all 4,956 stale forced-overlap ticks and retained 88% of available fresh ticks. The H10 SDK lacks clock readback. The [four-contact scorer](../analysis/README.md#identify-a-setup-timing-mark-in-raw-polar-packets) found zero marks in both original recordings and qualified 46/48 simulated 200 Hz patterns within 50 ms with quiet delivery. The serial contact bridge captured all four loopback edges within 7.6 ms. Produce this mark on the physical mount and measure screen timing with the photodiode before the paired wearer test.
- [x] [Compare chest and waist tape motion against airflow](../analysis/README.md#combine-chest-and-waist-circumference-against-airflow). A fixed 25% chest and 75% waist drive recovered 94% of the between-condition depth increase and gave held-out within-breath r = 0.954/0.966/0.904 for normal, deep, and fast breathing. The [fixed-neutral check](../analysis/README.md#keep-one-neutral-through-the-full-chest-and-waist-travel) found full travel and readable setup in 8/20 for the modeled 15 mm fixture and 18/20 or 20/20 for 30 or 40 mm with setup-only presets. At 40 mm and 0.10 mm modeled play, normal/deep r was 0.917/0.947. The [wide drum STL](../experiment/polar-linkage-bench/README.md#print-the-40-mm-travel-drum) retains 58.6° minimum modeled wrap with five clear CAD poses. Verify printed fit, actual headroom and reversals. The tape archive lacks Polar, Vernier and deliberate holds. The [separate tape acquisition](../analysis/README.md#transfer-the-chest-and-waist-drive-to-a-separate-respiratory-archive) gave fixed-weight r = 0.919 and modeled 100 ms rotor r = 0.907 against airflow-derived volume. The modeled rise/fall gains were 0.689/1.263. Only 66/80 qualified for setup and travel, with no physical H10 result. The [matched-reference check](../analysis/README.md#separate-linkage-amplitude-from-reference-disagreement) found a fall-to-rise ratio of 0.503 from flow and 1.000 from aeration on the same 164 cycles. The modeled gains against aeration were 0.783/0.759. The single fitted gain overshot on the reserved wearers. [Motion-only setup weights](../analysis/README.md#set-chest-and-waist-weights-from-setup-motion-alone) raised fast tape r from 0.904 to 0.938 with full balancing, with depth-change gain rising from 0.944 to 1.313. The 180 ms model favored fixed weights for fast timing and coverage. Modeled 10 ms delivery gave fast r = 0.912 and gains 0.528/0.530 at 25% chest. Keep 25% as the initial physical comparator and test height against simultaneous Vernier. The [matched-stage amplitude check](../analysis/README.md#locate-fast-breath-amplitude-loss-before-feedback) found that even the largest raw tape excursions covered only 0.608/0.635 of fast airflow rise/fall after normal setup. One gain fit all three breathing styles in 4 of 18 even with hindsight. Compare measured tape travel, drum travel and simultaneous Vernier height across pace changes before adjusting display gain.
- [x] [Stress-test small movements through the linkage](../analysis/README.md#test-how-mount-play-and-relaxation-affect-wearer-control). Modeled 0.5 mm play erased 0.5 mm reversals despite optical hold r = 0.976. [Varying rotor axis and packet delivery](../analysis/README.md#compare-rotation-axes-and-packet-delivery) gave r = 0.970–0.976 around holds at all modeled elevations for five of eight wearers with a 30° axle. A [two-strip simulated linkage](../analysis/README.md#combine-chest-expansion-across-and-along-the-torso) gave r = 0.814 in ordinary breathing from other wearers and 0.909 in separate post-exercise trials against BIOPAC. Leaving out each irregular wearer gave r = 0.681 and 4/5 setup coverage. The combination reduced travel, with higher hold drift error and excessive release gain on matched windows. The [strain-reference audit](../analysis/README.md#check-the-optical-archives-strain-reference) found flat strain during optical motion in 27/38 windows of the post-exercise outlier. Retain the single strip as a hold comparator and independently qualify Vernier in physical validation. The [regional cross-strip comparison](../analysis/README.md#check-upper-and-lower-expansion-paths-during-recorded-holds) passed 2/9 matched late holds with the 25% upper blend versus 5/9 for the lengthwise strip. The 75% upper blend reached r = 0.982 on its smaller matched sample and passed 0/3 late low holds. The optical paths represent local motion measured on the front of the torso. The [irregular strip diagnostic](../analysis/README.md#check-what-limits-the-lengthwise-strip-during-irregular-breathing) reached r = 0.657 against electrical strain after simulated support isolation and recovered 12/61 pace changes. The same readout reached 0.873 against optical belt markers. A retrospective monotone mapping and ±0.6 s shift gave median r = 0.735 for direct strip length against electrical strain. Retain independent reference checks and test wider input geometry before optimizing gain. The [relative chest-height mount](../docs/polar-tracking/control/index.md#can-a-mount-read-outward-chest-movement-relative-to-nearby-points) gave r = 0.713 in ten matched ordinary recordings, 0.519 on four held-out irregular recordings, and optical hold r = 0.717 with release gain 3.006. The combined strip scored 0.642, 0.626 and 0.936 with release gain 1.271 on those same sets. The bridge exceeded the fixture travel.
- [x] [Test fixed tilt against radar across postures](../analysis/README.md#test-frozen-chest-tilt-against-radar-across-postures). Seated-to-lying reuse shifted the median center by 34 setup spans. [Reading the radar bin nearest the documented chest distance](../analysis/README.md#compare-radar-distance-channels-on-matched-recordings) raised seated rest median absolute r from 0.246 to 0.301 on 105 matched trials. One of 428 matched trials reached absolute r ≥ 0.90 at that bin. On holds rated steady by all three bin choices, seated acceleration estimates still moved a median 0.258 setup spans.
- [x] [Test Polar-only directional interference correction](../analysis/README.md#use-acceleration-magnitude-to-correct-directional-interference). The [replay](../analysis/README.md#bio-responsiveness-view-in-the-replay) compares r = 0.691 with matched r = 0.662 and shows the higher-gain option.
- [x] [Pair magnitude correction live](../analysis/README.md#compare-magnitude-correction-during-live-tracking) with synthetic LSL and XDF checks.
- [x] Plot [fast fixed smoothing](../analysis/README.md#bio-responsiveness-view-in-the-replay) against Vernier. On 24 reserved trials r = 0.700, PLV = 0.905 and rise/fall gains were 0.417/0.436.
- [x] Test [packet cadence and voluntary movement](../analysis/README.md#faster-packet-delivery-and-voluntary-breathing). At the lower site modeled 200 Hz reached median r = 0.931 in five supine wearers. In WESAD seated guided breathing the 360 ms timing variant reached 0.267. The lower optical proxy recovered 46% of hold entry and 71% of release. In [repeated standstill and walking](../analysis/README.md#test-a-frozen-chest-axis-across-repeated-standstill-and-walking), none of the 60-second windows from 12 reserved Equivital wearers reached absolute r = 0.90. The shared axis preserved both steadiness and height in 3/140 later quiet windows. The new axis based on relative breathing-band power reached r = 0.461 and rise/fall gains 0.422/0.430 on the 24 reserved H10–Vernier trials. Retain a clearly marked low-to-high setup when testing the physical H10 mount.
- [x] [Compare acceleration histories during spontaneous standing](../analysis/README.md#test-whether-past-acceleration-improves-the-standing-breathing-waveform).
  The selected history reached Equivital belt r = 0.142, rise and
  fall gains near 0.05, and 0/140 quiet passes on 12 reserved wearers.
  Fitting the current and past coordinates within each minute in
  hindsight reached median r = 0.746. Adding future inputs raised it
  to 0.812. Even a belt-assisted fit from the preceding 30 seconds
  reached median r = 0.559 on the next segment. Retain the
  Polar–Vernier comparator and seek new measured
  height through the paired wearer and physical mount tests.
- [x] [Check a separate standing shoulder and belt archive](../analysis/README.md#check-standing-shoulder-acceleration-against-the-same-session-belt).
  Across 57 later windows from 21 wearers, a fixed early fit gave
  same-session r = 0.061 and rise/fall gains of 0.024/0.029.
  The opposite-session control gave r = 0.019. Carry forward the
  original-clock H10, Vernier, and airflow comparison for wearer validation.
- [x] [Separate packet timing from measured Polar waveform error](../analysis/README.md#separate-packet-timing-from-polar-waveform-error-against-vernier).
  An ideal height sensor on the pilot packet schedule with 250 ms added
  delivery scored r = 0.937 paced and 0.896 uncued. Pure delay preserved
  r ≥ 0.90 through 600 ms paced and 400 ms uncued. Even per-trial
  retrospective shifts gave r = 0.828 for the measured Polar signal.
  Check capture, screen timing and held height together on the physical mount.
- [x] [Check direction-specific sideways corrections](../analysis/README.md#compare-separate-gains-for-shifts-to-either-side).
  The earlier-selected variant gave reserved r = 0.781 and quiet height
  MAE 0.563 spans, compared with 0.785 and 0.350 for the symmetric half
  correction. It preserved both simulated 0.06-span changes at fixed
  posture. Use the existing symmetric comparator in the paired
  posture and depth recording.
- [x] Compare [direct and timing-adjusted feedback live](../analysis/README.md#compare-packet-timing-during-live-tracking) using Polar Stream Mini OSC notifications, a shared three-level setup and paired emissions. Software loopbacks verified four-second over-range holds and dropout.
- [x] [Compare repeated attempts at the same cue](../analysis/README.md#does-polar-follow-differences-between-two-attempts-at-the-same-cue). Magnitude correction gave difference r = 0.196 and gain = 0.214 in 12 pairs. Training on the other wearer gave r = 0.087. [Live reversal detection](../docs/polar-tracking/control/index.md#can-a-live-detector-confirm-a-turn) recovered 9/21 depth changes with packet history and produced 434 extra turns in six uncued breaks. Matched timing recovered [4/79 spontaneous changes in breath duration](../docs/polar-tracking/control/index.md#did-polar-follow-changes-in-breathing-pace-without-a-cue) using independently marked complete cycles.
- [x] [Plot both final three-minute baselines](../analysis/README.md#three-minute-relaxation-baselines) with the previously frozen fast settings. Vernier r was 0.570 and 0.630 and mean level error was +0.927 and +0.105 setup units.
- [x] [Fit a fixed Polar projection and gain from two paced setup breaths](../docs/polar-tracking/control/index.md#repeat-setup-tilt). The calibrated-gain replay reached Vernier r = 0.731, rise/fall gain = 0.721/0.731 and same-cue difference r = 0.232. At the final uncued baselines r was 0.543/0.572. The old pilots did not receive this feedback. A delay optimized on the test data made little difference.
- [x] [Run both two-breath estimates through the live display](../analysis/README.md#run-the-two-breath-setup-as-live-polar-feedback). The common online model reproduced the two pilots' replay. Synthetic packet input produced distinct four-second high, middle and low outputs and blanked the display during a dropout. The separate marked levels expose an inverted setup direction. Human closed-loop evidence is still pending.
- [x] [Match the timing correction to the final two-axis projection](../docs/polar-tracking/control/index.md#matched-timing) and compare it with calibrated gain in the replay and live OSC tracker. On 24 paced trials it reached Vernier r = 0.743, PLV = 0.923 and rise/fall gains of 0.774/0.783. Repeat-difference r was 0.228, while the cue alone gave 0.938 for whole waveforms and 0.008 for differences. Across 27 and 17 uncued breaths, matched-timing depth rank correlations were 0.817/0.642, with 15 extra detected peaks in the second pilot. Use the paired wearer-directed block below to test actual control.
- [x] [Compare rest-trained axes, radial acceleration, and labeled high and low plateaus](../docs/polar-tracking/control/index.md). Paced r was 0.441 and 0.663 for the two alternatives. A belt-trained diagnostic reached repeat-difference r = 0.494 and 0.032. The wearer scorer now measures high–low gain separately at emission and display, with explicit missing-data reasons. [External scalar recordings](../docs/polar-tracking/control/index.md#does-strong-waveform-agreement-transfer-when-the-breathing-pattern-changes) reached r > 0.90 on isolated patterns and 0.326/0.416 on mixed patterns. A recording at r = 0.945 had 0/13 steady-and-accurate low windows.
- [x] [Compare finer packet history and peak marking](../docs/polar-tracking/control/index.md#can-finer-motion-history-improve-feedback). Completed packets reached paced r = 0.745 with lower rise/fall gains and lower uncued r in both wearers. A 1 s offline peak marker reduced Pilot 2’s extra peaks from 15 to one at the same waveform r. In the [separate three-belt archive](../docs/polar-tracking/control/index.md#does-combining-two-chest-belts-improve-agreement-with-vernier), the best fixed upper/mid belt mixes gave held-out r = 0.717 natural and 0.546 paced against Vernier, with 0/56 steady-and-accurate quiet low windows. Use paired tape, rotor and Vernier measurements to choose the physical linkage ratio. Neither archive supplies H10-driven wearer-directed holds.
- [x] [Compare disjoint setup breaths](../docs/polar-tracking/control/index.md#does-it-matter-which-breaths-polar-learns-from), independently detected repeat depths and six inter-block rests. Changing setup halves reduced paced r from 0.743 to 0.450. Packet history recovered 6/21 depth changes from its own turns. During breaks matched-timing r ranged from 0.009 to 0.649. Polar-only motion warnings failed to identify accurate levels consistently.
- [x] [Compare deep and shallow trials on both sensors](../docs/polar-tracking/control/index.md#did-the-strap-move-farther-on-deep-trials). Belt force excursion increased in all eight comparisons. Raw H10 angular excursion decreased throughout Pilot 1. No tested fixed axis ordered all four Pilot 1 contrasts correctly. Within-packet motion intensity agreed in 2/4. Depth-label calibration preserved the reversal and reduced paced r to 0.604. [Individual reserved trials](../docs/polar-tracking/control/index.md#which-trials-reached-090-against-vernier) show matched timing reached r ≥ 0.90 in 2/24, both in Pilot 1.
- [x] [Rest-adjusted tilt](../docs/polar-tracking/control/index.md#does-resting-posture-help-during-setup) reached reserved Vernier r = 0.752, PLV = 0.923. [Pause-trained normal-midpoint feedback](../docs/polar-tracking/control/index.md#can-a-second-normal-breath-setup-correct-the-height) runs live, with r = 0.757, PLV = 0.925, rise/fall 0.790/0.794 and 3/24 trials at r ≥ 0.90. A −0.343-span shift in Pilot 1 reduced peak/trough MAE to 0.562/0.606. The replay shows both errors for every control readout. [Quiet-window replay](../docs/polar-tracking/control/index.md#why-does-polar-move-while-vernier-is-steady) shows 0/18 steady with timing and 0/8 and 6/10 with direct tilt alone. [Limiting the timing adjustment](../docs/polar-tracking/control/index.md#can-polar-limit-movement-after-a-stop) kept all 142 simulated stops within 0.10 spans of entry, with r = 0.676 and 2/18 measured low intervals steady. [Fitting all 17 waveforms](../docs/polar-tracking/control/index.md#can-combining-the-polar-waveforms-reach-090) to each trial’s own Vernier reached r = 0.90154 (13/24), and reusing those weights on the next repeat gave 0.733.
- [x] [Score uncued rises and falls](../docs/polar-tracking/control/index.md#does-polar-follow-small-rises-and-falls). The best of 16 full readouts followed 28/55 small and 72/93 larger changes. Nearly identical two-second H10 histories in Pilot 2 differed by 0.095° RMS with a Vernier difference of 0.340 spans. [Closest-path projection](../docs/polar-tracking/control/index.md#can-all-three-movement-axes-recover-the-deeper-breath) pinned on 4,439/4,788 ticks in Pilot 2. Curved sideways correction, cross-breath timing and reversal suppression did not jointly improve paced agreement, height and steadiness. In a [single external sternum recording](../docs/polar-tracking/control/index.md#can-a-fixed-sternum-sensor-follow-breathing-during-speech), supine and seated rest r against RIP were 0.978 and 0.914, with seated gain near 1.6. Standing speech r was 0.281, and a short median lowered the actual reserved H10–Vernier r from 0.757 to 0.734. Keep the existing readout and include matched-posture rest with held levels and depth transfers in new recordings.
- [x] [Bound timing during holds](../docs/polar-tracking/control/index.md#what-could-any-trace-inside-the-shaded-band-recover). The ±0.05-span packet band allows mean r ≤ 0.795 and at most 7/18 quiet windows. [Live rest + gain](../docs/polar-tracking/control/index.md#can-i-try-the-rest-adjustment-as-live-polar-feedback) reproduced 9,579 paced and 8,203 uncued archive samples and is selectable after setup. It reached r = 0.757 and rise/fall gains 0.929/0.932 with 0/18 quiet. The [adaptive smoothing](../docs/polar-tracking/control/index.md#can-speed-adaptive-smoothing-preserve-breath-depth-and-holds) comparison selected this readout using both the repeat-based and 20-trial chronological splits. [Native packet motion](../docs/polar-tracking/control/index.md#does-motion-within-a-polar-packet-improve-feedback) gave r = 0.745, 0/12 quiet intervals and 24/51 small uncued changes versus 21/51. An earlier Vernier fit of all native deviations reached r = 0.723. [Holding the timing correction while tilt stays still](../docs/polar-tracking/control/index.md#can-a-still-strap-keep-the-feedback-at-the-same-height) stayed flat at 142/142 simulated stops with r = 0.752, but different paths to the same angle differed by up to 0.291 spans. On measured quiet intervals it stayed steady at 0/12. [Modeled 10 ms H10 delivery](../docs/polar-tracking/control/index.md#would-faster-delivery-from-the-polar-strap-improve-feedback) reached r = 0.770 and 0/12 recorded quiet intervals under two native clock reconstructions. Gating on two actual packet steps shortened median simulated settling from 0.8 s to 0.1 s with r = 0.724. [Cross-wearer stillness detection](../docs/polar-tracking/control/index.md#can-polar-tell-a-steady-hold-from-a-small-movement) mislabeled 10/51 small movements. [Including within-packet motion](../docs/polar-tracking/control/index.md#does-motion-inside-a-polar-packet-help-identify-stillness) detected 8/9 quiet windows and mislabeled 17/51 small moves. Equalizing the false-stillness budget gave 4/9 with either ranking. The native gate scored r = 0.773 and 0/12 jointly steady-and-accurate quiet intervals. Even pointwise hindsight mixtures of direct and corrected tilt could steady only 2/12 later low windows. [Fitting motion inside each packet](../docs/polar-tracking/control/index.md#can-more-samples-make-each-polar-packet-less-noisy) reached r = 0.759. Blending robust fits protected simulated steps from isolated pulses. All six estimates scored 0/12 recorded quiet intervals. [Subtracting beat-linked vibration](../docs/polar-tracking/control/index.md#does-removing-heartbeat-motion-help-the-breathing-estimate) reduced beat-locked RMS during rest. The packet-fitted version reached r = 0.758, 0/12 recorded quiet intervals and 4/48 pace changes. [Packet-timed position and velocity](../docs/polar-tracking/control/index.md#can-tracking-position-and-speed-recover-uncued-changes) recovered up to 9/48 pace changes versus 4/48 while losing paced correlation. The earlier-selected blend reached r = 0.718, with 1/12 quiet intervals and 26/51 small movements. [Transferring adaptive blends](../docs/polar-tracking/control/index.md#can-polar-choose-which-readout-to-trust) reached r = 0.735 and recovered 7/48 pace changes. Hindsight across all 40 packet states and the live readout reached mean r = 0.894. Nine of 12 windows could stay steady, but only two could also stay within 0.10 spans of Vernier. [Integrating acceleration between turns](../docs/polar-tracking/control/index.md#can-acceleration-measure-travel-between-breath-levels) reached paced r = 0.755 and 0/12 quiet intervals. The matched zero-acceleration control reproduced the gain improvement. Whole-mg rounding concealed most simulated 5 mm movements lasting four seconds. [Fast cross-axis motion](../analysis/README.md#compare-fast-motion-shared-across-polar-axes) raised reserved paced r to 0.778 with setup tilt training. Rise/fall gains were 0.991/1.006, same-cue repeat-difference r was 0.246, and all settings passed 0/12 recorded quiet windows. The vibration-corrected tilt trace is selectable with Vernier in the replay and its quiet-window viewer. The [opt-in live comparison](../analysis/README.md#record-the-vibration-corrected-comparison-live) matched both pilot waveforms in software and preserved the three channels and rest revisions through synthetic XDF export. The [frequency screen](../docs/polar-tracking/control/index.md#do-narrower-vibration-bands-improve-the-polar-waveform) reached r = 0.7782 with phase terms versus 0.7777 without. The 13-21 Hz setting reduced peak/trough error to 0.331/0.309, with r = 0.7564. All settings passed 0/12 recorded quiet windows. [Weighting corrections by measured motion](../docs/polar-tracking/control/index.md#can-measured-movement-keep-the-vibration-correction-out-of-holds) settled simulated holds. On the reserved recordings, damping all timing gave r = 0.620 and two steady low windows, both with height error above 0.10 spans. Requiring motion only for vibration reached r = 0.761 and zero steady windows. The [gravity-coordinate screen](../analysis/README.md#compare-device-and-gravity-coordinates-for-polar-vibration) removed simulated vibration bias. The matched readout gave r = 0.7731 versus 0.7777, and all settings passed 0/12 recorded quiet windows. [Using vibration to adjust lead only](../analysis/README.md#let-vibration-adjust-the-lead-on-measured-tilt-movement) preserved simulated held levels and reduced the equivalent pilot lag from 0.233 to 0.192 s. It reached r = 0.756 and 0/12 jointly steady-and-accurate quiet intervals. The additive correction still had 68% of squared level error in trial offsets and 3% in its lag-like component. [Fixed Polar height anchors](../analysis/README.md#compare-fixed-and-marked-polar-height-anchors) preserved the waveform and simulated holds. Neither fixed anchor improved paired peak or trough error. Even offsets fitted against reserved Vernier left pooled RMSE of 0.381 spans with one offset per wearer or 0.255 with one per trial. Keep the current marked-median comparator. Qualify new height or posture measurements alongside Vernier instead of tuning the original anchor. The [increasing-curve bounds](../analysis/README.md#bound-what-an-increasing-polar-height-curve-can-recover) gave mean hindsight r limits of 0.838 for current height alone and 0.869 when choosing separate maps for rising, falling and steady movement. The Polar-only quantile curve reached r = 0.7772 and passed 0/12 quiet intervals. The pooled least-squares hindsight fit passed one quiet window at a minimum slope of 0.25 and none at 0.50. Include an independent movement or posture observation in the next physical comparison. [Estimating interference direction from fast vibration](../analysis/README.md#estimate-the-direction-of-unwanted-acceleration-from-fast-vibration) reduced simulated hold RMSE from 0.048 to 0.013 spans when motion changed acceleration magnitude. Tangential motion remained at 0.091. The development-selected H10 adjustment gave reserved r = 0.7776. The best reserved variant reached 0.7791, recovered two of 48 pace changes and passed zero of 12 joint quiet checks. [Correcting individual native samples](../analysis/README.md#estimate-gravity-before-averaging-the-packet-samples) reduced simulated error with changing-direction interference, but scored r = 0.77830 and 0/12 joint quiet checks on the reserved pilots. Test physical separation of chest-level changes and posture with the paired recording. The [sideways-path correction](../analysis/README.md#correct-sideways-tilt-relative-to-the-setup-breathing-path) reduced peak error from 0.367 to 0.322 spans with r = 0.774 and zero of 12 joint quiet-window passes. The largest reserved r was 0.786 with larger peak and trough errors. A matched two-weight hindsight fit reached mean r = 0.812. Use measured oblique and breathing-aligned leans in the paired comparison.
- [x] [Compare timing at matched response magnitude](../analysis/README.md#compare-the-timing-of-breathing-and-sideways-tilt).
  Both frozen breathing branches already have minimum delay at their
  frequency response magnitude. A 0.4 s sideways delay followed 23/51
  small changes versus 19/51 and raised phase locking to 0.942, with
  Vernier r = 0.769 and zero of 12 joint quiet passes. Reflecting all
  nonunit sideways zeros followed 30/51 with r = 0.739. Retain the
  original waveform comparator for paired recording.
- [x] [Compare recent sideways tilt](../analysis/README.md#use-recent-sideways-tilt-to-correct-a-delayed-shift).
  The selected 0.8 s history narrowed quiet movement from 0.319 to 0.315
  setup spans and lowered reserved Vernier r from 0.774 to 0.772 versus
  the immediate correction. All 24 delayed settings passed zero of 12
  joint quiet checks. The expanded hindsight fit reached r = 0.829.
  Record the timing of independent strap and posture measurements in
  the paired comparison to test the simulated lead.
- [x] [Compare shared motion in two worn accelerometers](../analysis/README.md#subtract-motion-shared-by-two-body-worn-accelerometers).
  Quarter subtraction raised median resting shirt chest r from 0.381 to
  0.448 and fell to 0.113 during later standing. With walk alignment, full
  subtraction reached 0.264 during later standing and roughly quadrupled
  peak and trough errors. In simulation the recovered high-to-low excursion
  tracked the amount of breath motion absent from the second sensor. If
  using a second sensor, measure its own response to breath and support
  motion separately before subtracting its signal.
- [x] [Compare packet weighting with independently recorded body movement](../analysis/README.md#compare-packet-weighting-with-ordinary-body-movement).
  The three causal H10 alternatives reached Vernier r of 0.7754–0.7775
  versus 0.7777 with the vibration comparator and passed 0/12 quiet
  windows. They removed simulated short jolts. A two-degree simulated
  rotation at constant breath level moved every output by about one setup
  span. Across nine matched Shimmer recordings, lying setup raised median
  absolute r from 0.222 to 0.538 while the swing ratio reached 0.135. Use
  the paired wearer block to measure posture and breath on the same clock.
- [x] [Compare modeled paired chest tilt with a measured strain belt](../analysis/README.md#compare-paired-chest-tilt-against-the-recorded-strain-belt).
  In the held-out upright gravity model the pair reduced imposed lean
  error from 0.755 to 0.082 spans, reached signed r = 0.755 and passed
  3/5 qualifying late holds across the matched recordings. The rise gain
  was 0.28. A modeled expansion strip reached r = 0.978 against the
  optical belt markers and 0.232 against the simultaneous strain belt.
  Use the actual belt alongside independent airflow in the paired wearer test.
- [x] [Test motion-weighted height against the pilot and a separate chest belt](../analysis/README.md#test-a-motion-weighted-height-estimate).
  The typical Polar quiet height error fell from 0.470 to 0.449 setup spans.
  Reserved Vernier r fell from 0.7777 to 0.7737, with 0/12 quiet windows and
  0/65 pace changes recovered. In PPG-DaLiA the faster filter raised median
  signed r from 0.633 to 0.643 on 13 matched late seated segments. On those
  samples, setup at the later seated posture improved median rise gain of
  the faster trace from 0.468 to 0.663. Retain the original live comparator
  and measure the effect of posture-specific Polar setup prospectively.
- [x] [Compare repeated H10 setups at marked rests](../analysis/README.md#repeat-polar-setup-at-marked-rests).
  Retain the original reference scale and reserve trials recorded after
  setup. Median rescaling keeps Vernier r = 0.7777 with rise gain 0.805.
  The shared direction reduces median height error from 0.470 to 0.296
  spans on 12 later quiet windows while r falls to 0.7535. Both recover
  2/65 uncued pace changes and pass 0/12 quiet windows. Both plot in the
  replay. Test fixed mounting and remounts in the physical wearer block.
- [x] [Compare repeated-pose registration after a modeled H10 remount](../analysis/README.md#restore-the-accelerometer-frame-after-a-remount).
  Two poses restored Vernier r from 0.040 to 0.776 after an imposed 50°
  rotation. Keeping the primary pose exact reduced worst modeled hold error
  under a mismatched second lean from 0.523 to 0.006 spans. Six independent
  HOPE-R recordings show that loosely repeated poses can distort the
  recovered trace. Compare a repeatable same-site remount against the
  original mount with Vernier and airflow before adopting the procedure.
- [x] [Guide and qualify the recorded remount comparison](../analysis/README.md#qualify-a-recorded-polar-remount).
  The third pose tests the Polar-only rotation independently of its fit.
  The scorer uses the original frozen scale on reviewed four-second holds.
  Generated XDFs recover known held levels, reject a wrong-plane lean and
  separate a passing pose check from 60% retained breathing depth. Collect
  the paired H10, Vernier and airflow take for measured remount evidence.
- [x] [Test height correction after detected sideways movement](../analysis/README.md#correct-height-after-a-detected-sideways-step).
  The half correction reached reserved Vernier r = 0.7850 and typical later
  quiet height error of 0.350 spans, with 0/12 quiet passes and 1/65 pace
  changes recovered. It is selectable in replay. A modeled voluntary
  change matching the posture signal lost half of its depth. The [timing check](../analysis/README.md#check-the-timing-of-both-axes-before-correcting-a-sideways-step)
  preserved a simulated breath that started 0.20 s before a lean but
  reached at most r = 0.7813 on the reserved pilots, with 0/12 quiet
  passes. A [fixed increasing curve](../analysis/README.md#test-increasing-height-curves-after-correcting-sideways-movement)
  after the half correction reached r = 0.7843. The hindsight bound
  was 0.842 for a static curve and 0.871 for separate direction branches.
  None of 12 quiet windows admitted even a hindsight curve that retained
  half of every input change. Retain the original comparator and record
  independent posture during the wearer test.
- [x] [Compare offsets updated after a breath or a turn](../analysis/README.md#compare-baseline-updates-after-breaths-and-reversals).
  The best new version reached reserved Vernier r = 0.7807 with 0/12
  quiet passes. Hindsight bounds were 0.839 after complete breaths,
  0.891 after an initial high and low pair, and 0.906 when any
  confirmed turn could update. A modeled voluntary change matching
  the Polar pattern of a lean lost height. Keep the existing live
  comparator while qualifying independent posture and airflow.
- [x] [Fit a Polar-only correction for the first confirmed turn](../analysis/README.md#estimate-a-correction-at-the-first-confirmed-polar-turn).
  The earlier selection changed the first-turn readout in 22/24 trials
  and scored Vernier r = 0.7644. The best turn-based setting reached
  0.7804 versus 0.7850 for the existing live candidate. All tested
  settings passed 0/12 quiet windows. With hindsight the tested
  auxiliary features and update schedules reached at most 0.847,
  even though arbitrary offsets at turns allowed 0.906. The measured
  Polar cues need stronger agreement or independent measurement.
- [x] [Fit a fixed Polar rotation axis from setup](../analysis/README.md#measure-a-polar-rotation-angle-around-a-fixed-breathing-axis).
  The earlier selection scored Vernier r = 0.77417 and the best
  reserved angular setting scored 0.78543 versus 0.78503 for the
  existing candidate, with larger level error and 0/12 quiet passes.
  Every axis fit reached its allowed limit and the two range halves
  gave opposite signs. The known-axis simulation preserved held
  angles and small adjustments. Keep the existing comparison and
  use a measured shaft to test the geometric model on the fixture.
- [x] [Verify incremental sideways correction on the original clock](../analysis/README.md#check-the-single-tick-sideways-correction-against-the-replay).
  The shared rest fit and step rule matched all 33,020 finite batch
  outputs across both pilots. Gaps clear step evidence.
- [x] [Connect the sideways half correction to live Polar feedback](../analysis/README.md#record-the-detected-sideways-half-correction-live).
  The tracker records the assigned readout and the sideways evidence
  for its XDF check. A Windows OSC and LSL rehearsal aligned 263 ticks,
  exactly recovered 148 finite correction values and preserved a
  simulated 0.12-span held rise above the setup range. The software
  exercise used a frozen synthetic calibration. Collect the matched
  physical wearer recording with the candidate and the comparator.
- [x] [Compare direct chest depth and an ideal Polar rotor against a concurrent belt](../analysis/README.md#test-a-polar-rotor-driven-by-measured-chest-depth).
  Across 12 external depth recordings, later fixed-scale r was −0.079
  for direct depth and −0.068 for virtual 100 ms packets. A favorable
  fixed time shift reached at most 0.319 on raw depth. None of 50 low
  windows passed after earlier alignment. Keep the circumference-driven
  mount ahead of single-point forward motion for the physical comparison.
- [ ] Compare H10 placement, posture, peak and trough fidelity in the [paired wearer-directed block](../preregistration/respyra-h10-validation.md#wearer-directed-bio-responsiveness-development-block). Validate depth changes, high and low four-second holds, and voluntary pace with isolated cues and independent airflow. The [airflow review](../analysis/README.md#record-and-review-wearer-control-events) checks native sample gaps throughout the verified hold. The [scorer](../analysis/README.md#score-a-wearer-directed-recording) can verify the review and display export against the same XDF and reports first/fourth-second height error with continuous coverage. A 50 Hz software loopback linked 1,181 display frames and separated high/low entry errors of 0.062/0.099 spans from fourth-second errors below 0.001. The [paired box scorer](../analysis/README.md#compare-a-smaller-and-larger-box-breath) matched attempts by cue time and independently verified holds. A synthetic XDF recovered full emitted gain but 43% displayed gain despite difference r = 0.945. [Pace change scoring](../analysis/README.md#score-changes-in-uncued-pace) recovered 3/3 true steps and 0/3 with a constant-rate simulation. With the prospective scorer on the reconstructed pilot clock, live rest + gain recovered 1/65 uncued changes and vibration-corrected tilt 2/65. [Short spike filters](../analysis/README.md#test-short-spike-filters-without-flattening-held-levels) removed one-tick simulated disturbances, but recovered at most 2/65 uncued pilot changes and lowered paced r. The [trailing trend comparison](../analysis/README.md#fit-trailing-trends-without-changing-the-polar-setup-scale) narrowed typical quiet movement from 0.351 to 0.324 setup spans and increased correct small changes from 19/51 to 23/51. The selected fit lowered paced r from 0.778 to 0.775, raised absolute peak and trough error, and kept zero of 12 quiet windows within both limits. Keep the existing live readouts for the paired comparison. The [live preflight](../analysis/README.md#check-the-live-outlets-before-a-wearer-control-block) found all seven synthetic LSL outlets and rejected a blank displayed signal with continuing swaps. No study streams were discovered on the idle PC. Run the preflight with the actual instruments and inspect the short XDF before scoring. Actual wearer-directed evidence remains pending.
- [x] [Compare 10 and 50 Hz output on the native pilot packets](../analysis/README.md#replay-native-pilot-packets-at-10-and-50-output-updates-per-second). The strongest packet readout reached r = 0.567 or less across output clock phases. Adding a quarter of the 50 Hz short timing correction to vibration-corrected tilt reduced r from 0.7777 to 0.7727 with the same quiet-window result and fewer recovered pace changes. A [forecast learned from earlier uncued Polar](../analysis/README.md#learn-a-packet-forecast-from-earlier-polar-motion) reduced simulated hold-entry errors with stop examples. It reached r = 0.551 on its own and 0.77768 when combined with vibration correction, with 0/12 jointly steady-and-accurate quiet intervals. Retain the original vibration correction as the chest-mounted comparator for prospective recording.
- [x] [Test calibration transfer on the ASPEN torso recordings](../analysis/README.md#check-whether-a-breathing-calibration-transfers-across-postures). A saved projection for each setup pose reached PLV 0.981 with signed r = 0.195 on recurring secondary poses. In unfamiliar poses its rise and fall gains fell to 0.14 and 0.18. Keep signed direction and absolute height in the wearer-directed posture checks. ASPEN records two elastic channels with garment acceleration and no released airflow or labeled holds.
  The [steady-height check](../analysis/README.md#check-steady-height-in-recurring-and-unfamiliar-postures) passed 0 of 1,934 low four-second intervals from three wearers across all five mappings. Requiring both bands to agree on height left 338 intervals from one wearer and zero passes. Score absolute Vernier height after the H10 wearer returns to the marked setup posture.
  The [posture return block](../analysis/README.md#score-holds-after-returning-to-the-starting-posture) uses separate airflow-verified high and low holds before and after a measured excursion. A generated XDF recovered a 4° shift and a 0.18-span residual height with unchanged high-to-low separation. Record the block under both display assignments in the physical wearer comparison.
- [x] [Compare terminal averages at the lower chest-array site](../analysis/README.md#compare-packet-averages-below-the-xiphoid). With modeled 200 Hz delivery, the 120 ms bounded lead retained the highest reserved waveform r of 0.931 and PLV of 0.996. Its rise/fall depth correlations were 0.701/0.664. At 60 ms the bounded lead reduced simulated first-second hold error from 0.153 to 0.126 spans and reached waveform r = 0.897. Record the 120 ms candidate and shorter comparison from the same lower-site H10 packets in the synchronized wearer test.
  The [newest-packet motion check](../analysis/README.md#confirm-the-lower-site-timing-advance-with-the-newest-packet-motion) lowered reserved r to 0.920 with no improvement on simulated fourth-second holds or the original pilots' quiet-height checks. Keep the existing 120 ms timing readout in the comparison.
  The [live comparison](../analysis/README.md#run-the-lower-site-packet-comparison-live) records both averages with and without prediction and defaults to the 120 ms lead. A software OSC-to-LSL rehearsal verified over-range holds, dropout recovery and zero replay error on all four estimates across 183 ticks, including the XDF export. Collect the lower-site wearer recording with original packets and independent Vernier and airflow.
  The [original-pilot replay](../analysis/README.md#replay-the-live-calculation-on-the-original-h10-pilots) reached Vernier r = 0.474 with the fixed axis and 0.485 with the early marked direction for the 120 ms lead. The latter passed 0 of 12 quiet height checks and followed 2 of 48 pace changes. Vibration-corrected tilt reached r = 0.778 on those same original-placement trials. Keep it as the original-placement comparator.
  The [lower-site posture sensitivity test](../analysis/README.md#measure-the-lower-site-tolerance-to-posture-motion) applied modeled rotations to the recorded lower-chest array signal. A 0.25° tilt in the breathing plane reduced median waveform r from 0.931 to 0.852. At 0.50° the generated holds passed 0 of 20 while the small adjustment passed 16 of 20. Use each wearer's measured setup range to qualify the independent posture reference for the fixed-level and return comparison.
  The [setup-only placement comparison](../analysis/README.md#choose-a-strap-placement-from-setup-motion-alone) improved one reserved array wearer from r = 0.617 to 0.885 by choosing a nearby position with wider setup movement. A rhythm-quality selector worsened median waveform and depth agreement. Selecting among up to 16 sites using the later belt still left two of five below 0.90. Begin at the fixed lower midline and treat wider movement as a reason to compare a nearby location separately.
  The [independent angle fixture check](../analysis/README.md#qualify-the-independent-angle-reference-for-lower-chest-holds) reserves the measured relative-angle error and fixture uncertainty from each wearer's budget. A generated 0.10° case left 0.07° for the observed return, and the check rejected degree rounding and missing samples. Collect the physical fixture recording with the same posture stream planned for wearer validation.
  The [matched-rotation placement comparison](../analysis/README.md#compare-nearby-placements-under-the-same-modeled-lean) selected the lower midline again across 16 sites. A Polar-only placement check moved to a neighbor for one of five reserved wearers and matched the fixed site's r = 0.852 and 8/20 joint hold and adjustment passes under the stronger modeled rotation. Use the fixed lower midline for the first physical wearer recording.
  The [30-second range comparison](../analysis/README.md#compare-how-the-30-second-range-sets-height-and-gain) kept lower-site r near 0.931 across all three fits. The current pooled time median gave the lowest peak and trough errors on both the five reserved array recordings and the two original H10 pilots. The repeated fit helped when one generated setup interval contained deep breaths and missed all four held heights after a sustained setup-only posture shift. Keep the pooled Polar fit in the first lower-site wearer recording.
  The [setup-axis comparison](../analysis/README.md#compare-breathing-axes-from-stable-setup-marks) increased original-pilot r from 0.485 to 0.505 by weighting against variability within the marks. All of these lower-site readouts passed 0 of 12 original quiet windows. Matched-direction simulated drift favored the weighted axis. Changing the drift direction raised held error to 0.171 spans. Keep the fixed axis for the first wearer comparison.
  The [height and timing comparison](../analysis/README.md#separate-lower-chest-height-error-from-timing) attributed 74% of reserved lower-site squared error to mean height. A per-wearer hindsight affine fit reached RMSE 0.118, with no change in the median when adding a fixed lag. The transferable 0.90 gain retained r = 0.931 and improved swing size but reduced joint simulated hold and adjustment passes from 10/10 to 7/10 without lean. Retain the current scale, and verify absolute starting and held height against Vernier during the paired lower-site recording.
  The [completed low-point comparison](../analysis/README.md#check-a-low-breathing-height-before-the-next-block) lowered median height RMSE from 0.356 to 0.277 on 19 lower-chest array blocks. In the original H10 pilots the whole-rest median improved RMSE more and passed 1/12 joint quiet checks. Retain the current live scale and record explicitly marked lows with independent posture and airflow to test repeatability, including attempts where both lows are similarly displaced.
  The [whole-breath height check](../analysis/README.md#compare-a-whole-breath-before-resetting-height) lowered reserved lower-chest RMSE to 0.271 and improved 4 of 5 wearers. Requiring all three landmarks to agree caught a simulated change in depth but shifted only 2/19 reserved array blocks and 0/24 original H10 trials. Record the intervening high as well as two lows while keeping the current live scale for the wearer comparison.
  The [second-breath comparison](../analysis/README.md#test-a-second-complete-breath-before-resetting-height) found two complete cycles in both captures for 8/19 array blocks and 0/24 original H10 trials. Averaging both offsets reached array RMSE 0.347 against 0.271 for the single-cycle midpoint, and requiring agreement applied zero shifts. A consistent 0.18-span breath-level change fooled both repeated methods in simulation. Keep the planned single-cycle comparison with independent reference checks.
  The [prospective marked height-check scorer](../analysis/README.md#score-a-marked-height-check-before-later-holds) computes offsets from original Polar-only capture times, verifies them against the XDF, and scores subsequent high and low holds. A generated XDF recovered a 0.23-span offset and separate display clipping. Collect the marked block in the synchronized wearer recording before evaluating any live correction.
  The [opt-in live height check](../analysis/README.md#show-the-marked-height-correction-during-live-feedback) applies the fixed correction after the final mark and leaves the original four comparison channels available. The OSC-to-LSL rehearsal preserved over-range levels and blanked on packet loss. XDF replay verified 369 emissions and separated the original waveform from the marker-driven offset. Compare the original and corrected display assignments in the physical wearer recording.
  The [paired display comparison](../analysis/README.md#compare-the-original-and-corrected-live-feedback-takes) scores a free-breathing interval inside the same height-check block and distinguishes actual displayed control from raw emission. Generated data showed r = 1.00 at both 0.18 and 0.00 height RMSE, recovered 5/5 changes with matching pace and 0/5 with a fixed rhythm, and rejected the waveform target at 74% coverage. Collect the two marked feedback assignments with matching block names and synchronized wearer measurements.
  The [corrected-feedback preflight](../analysis/README.md#check-the-corrected-feedback-path-before-recording-a-wearer) checks the source IDs and links the base, offset, emitted signal and actual screen. A generated LSL rehearsal accepted all nine healthy outlets, then rejected a wrong screen, a missing offset tick and an unapplied correction. Run it with the physical instruments and verify the resulting XDF.
  The [one-recording comparison](../analysis/README.md#compare-both-height-check-feedback-modes-in-one-recording) keeps one frozen Polar calibration and switches the assigned feedback at planned block boundaries. The OSC-to-LSL rehearsal and XDF audit verified 1,214 emissions. Generated free-breathing height RMSE fell from 0.266 to 0.087 spans with the correction, but both corrected holds missed the 0.10-span height limit. Use planned block pairs with the lower-site H10, Vernier, independent airflow and posture before claiming improved wearer control.
  The [paired hold score](../docs/polar-tracking/control/index.md#does-the-usable-range-shrink-during-a-hold) reports first- and fourth-second display error and signed high-to-low gain. Generated checks separated a slow entry from a late drop with the same four-second mean error, detected range gain falling from 1.00 to 0.60, and excluded a blank frame between Vernier samples. Use these measures for both assigned displays in the wearer recording.
- [x] [Fit later Polar packets using noise from early rest](../analysis/README.md#learn-packet-jitter-from-earlier-polar-rest). The limited six-packet fit narrowed simulated settled jitter from 0.111 to 0.029 spans and preserved two 0.06-span adjustments. Reserved Vernier r was 0.775 versus 0.778, with 0/12 jointly steady-and-accurate quiet intervals. The result supports retaining the single-H10 comparator.
- [x] [Adapt packet history to agreement among Polar fits](../analysis/README.md#adjust-the-polar-packet-window-using-earlier-jitter). The chosen line preserved clean simulated held levels and reduced matched-noise settled width from 0.111 to 0.011 spans. On 24 reserved trials it gave Vernier r = 0.771 versus 0.778, zero of 12 matched quiet levels, and zero of 65 uncued pace changes. Flattening the original quiet segments at their own median passed height in only two of 12. Prioritize physical input and independent height measurement in the wearer test.
- [x] [Compare between-breath level across sustained pressure changes](../analysis/README.md#check-the-level-between-breaths-as-pressure-changes). With recorded tapes and a virtual H10, equal chest-and-waist weighting improved aeration r from 0.892 to 0.902 and settled level-change error from 0.333 to 0.155 spans across 13 reserved wearers. A fixed 2:1 ratio reached r = 0.914 on the same breaths. Its rise and fall gains remained about 0.67, with gain of 1.324 on sustained changes. Include equal weighting at 2:1 alongside 25% chest in the physical comparison and measure both held height and small reversals.
- [x] [Compare gain and release timing for the equal-weight mount](../analysis/README.md#amplify-small-mount-movements-while-preserving-held-levels).
  The selected moving-center map reached within-breath aeration r = 0.942
  and whole-window r = 0.871. It increased sustained height error and
  allowed a 0.375-span difference at identical simulated held input.
  Ideal 10 ms release with the original gain reached r = 0.954 and
  0.860 respectively, with rise and fall gains still near 0.70.
  Separate nonnegative gains on the raw tapes achieved whole-window
  r = 0.892 when fitted in hindsight to each reserved wearer.
  Retain the original gain for the physical held-level comparison.
- [x] [Keep chest and waist motion separate through the feedback calculation](../analysis/README.md#keep-chest-and-waist-motion-separate-through-the-feedback-calculation).
  The best frozen two-rotor map raised whole-window aeration r from
  0.841 to 0.863 on 13 reserved wearers. Rise and fall gains were both
  0.491 with sustained change gain 0.990. The best fixed multiplier
  still left about 34% gain error. Fitting the nonlinear pair to each
  wearer's own reference in hindsight reached median r = 0.893.
  The identical simulated four-second inputs stayed steady. Keep the
  simpler equal-weight mount for simultaneous physical Vernier and
  airflow validation.
- [x] [Test six-face sensor calibration for the single-H10 drum](../analysis/README.md#check-axis-gain-and-cross-axis-errors-on-the-polar-drum).
  With 1° simulated setup-pose error, full correction reduced changing-inclination
  hold error from 0.889 to 0.212 mm. At 3°, offset and axis gains gave 0.416 mm
  against 0.526 mm with full correction. Check reserved oblique poses and
  gauge-measured holds on the actual unit before applying a correction live.
  The [18-pose gravity-magnitude fit](../analysis/README.md#fit-drum-sensor-calibration-without-measured-pose-angles)
  held simulated error at about 0.10 mm from 0° to 8° of pose placement
  error and recovered at least 0.477 mm of a 0.48 mm reversal. Capture
  unlabeled stationary poses and compare height to the physical drum gauge.
  The [guided OSC capture](../analysis/README.md#capture-calibration-poses-directly-from-polar-osc)
  saves the 18 fit and four check windows in the audit format and retries
  a pose if it moves or loses data. An OSC loopback passed its fitted file
  through the live tracker and reproduced 1,519 recorded updates exactly.
  The physical unit still needs a capture.
  The [live OSC tracker and exact packet audit](../analysis/README.md#run-the-rotor-sensor-correction-on-live-packets)
  now accept the frozen correction, retain the original packets and rebuild
  the marked scale. The software loopback reproduced 1,519 captured ticks
  exactly and reduced simulated hold error from 1.56 to 0.085 mm on the
  same received packets. The physical gauge comparison remains pending.
  The [same-take comparison](../analysis/README.md#compare-the-correction-with-uncorrected-polar-on-the-same-recorded-ticks)
  now scores the calibrated and uncorrected readouts on common ticks against
  a fixture gauge or Vernier. The simulated gauge check shared 1,446 ticks
  and reduced final-second high/low hold error from 0.601/0.990 to
  0.089/0.081 mm. A physical gauge recording can use the same scorer.
- [x] [Separate drum quantization, packet variation, and linkage play](../analysis/README.md#separate-drum-quantization-packet-variation-and-linkage-play).
  Worst clean code ambiguity was 0.024 mm at a 30° shaft inclination.
  In a replay of residuals from both original Polar recordings, a
  0.240 mm ideal drum reversal passed 135/144 with 0.025 mm play and
  46/144 with 0.050 mm. A 0.320 mm command with 0.050 mm play passed
  131/144. Measure tape and drum travel separately using the
  [paired bench test](../experiment/polar-linkage-bench/README.md#measure-small-reversals-before-changing-the-readout).
- [x] [Compare all four packet averages on the same valid fixture ticks](../analysis/README.md#score-the-single-input-back-strap).
  The raw XDF replay recovered the recorded branch on all 1,010 ticks.
  The 30 ms, 60 ms, 120 ms, and whole-packet readouts shared 931 valid
  ticks and the same 1.23 s dropout. In the generated low hold, the
  first-second error rose from 0.039 to 0.082 mm from the shortest to
  the whole-packet average. Use the same comparison on the recorded
  tape and drum gauges before selecting an average for wearer testing.
- [x] [Prepare the equal-weight 2:1 bench configuration](../experiment/polar-linkage-bench/README.md#set-up-equal-chest-and-waist-input-at-21). Both capstans reuse the existing 36 mm mesh. A generated five-gauge XDF verified 18 reversals and eight four-second holds at the chosen outer positions. A deliberately uneven synthetic pair produced spurious movement in all six fixed-sum controls. Run both capstan configurations on the physical gauges before the wearer-directed Vernier and airflow recording.
- [x] [Model direct strap-tension input to a Polar rotor](../analysis/README.md#replay-recorded-strap-tension-through-a-polar-rotor). The virtual 0.6 N/mm spring at 200 Hz gave r = 0.984 when the archived force drove the fixture. The same setup recovered 93% of both 0.20 N reversals at 0.03 mm play and reversed the low step after an imposed two-degree support tilt. The [known-load XDF scorer](../experiment/polar-linkage-bench/README.md#bench-test-strap-tension-with-a-return-spring) passed both steps in a generated recording. Add actual dead travel and stationary-load support controls to the physical qualification before using this input in the wearer comparison.
- [x] [Stress-test tension reversals with recorded torso motion](../analysis/README.md#check-tension-reversals-during-recorded-torso-motion). The stand passed 223/223 pairs at both imposed loads. At 19 N the balanced 50 mm pivot passed 213/223, falling to 139/223 at 5 μm of effective cable imbalance. At 2.5 μm with earlier-selected damping, it passed 198/223. Use the fixed stand as the laboratory comparator and measure the cable reaction at both loads before relying on a mobile support.
- [x] [Add input and drum tension measurements to the fixed-stand bench test](../analysis/README.md#measure-force-on-both-sides-of-the-polar-cable). A cable stress model retained r = 0.982 on the known archived loads while erasing the high 0.20 N reversal at the drum. The serial-to-LSL rehearsal recorded both force channels and preserved a missing reading. A generated XDF separated cable loss from Polar readout loss. Apply both gauges to the straight and curved physical paths before the wearer-directed recording.
- [x] [Score further wearer movement beyond both setup anchors](../analysis/README.md#score-movement-beyond-the-setup-anchors). In simulation, a clipped display showed r = 0.987 with zero gain on both extra changes. The compressed display retained 79% of each change. The cycle scorer detects blank frames between Vernier ticks and the hold scorer excludes the release at four seconds. Use one transition mark per additional deliberate change for the paired wearer block.
- [x] [Audit the paired radar and Vernier release](../analysis/README.md#audit-paired-radar-and-vernier-force-recordings). Two force files are byte-identical across pair labels. Excluding them leaves 18 traces with three low and zero high four-second force plateaus. Three tested radar readouts yielded later median signed r = 0.092–0.110 after early alignment. The opposite-side controls gave comparable scores. Retain the shared-clock, airflow-verified wearer recording for the Polar acceptance test.
- [x] [Replay rapid breathing and holds from recorded belt levels](../analysis/README.md#replay-recorded-fast-breathing-and-holds-through-the-h10-tracker). In a virtual 200 Hz mount, the short lead reached r = 0.698 with variable delivery. An ideal 100 ms packet with 20 ms delivery gave r = 0.798 using a direct short average. The average's fourth-second height error was 0.009 spans with variable delivery, compared with 0.594 after band-pass filtering. Test actual delivery timestamps along with depth and hold height on the paired physical setup.
- [x] [Test a short timing correction with fixed held gain](../analysis/README.md#test-a-timing-advance-that-preserves-held-height). The bounded advance raised synthetic fast-breathing r from 0.619 to 0.714 and kept both clean 0.06-span hold adjustments. On 24 reserved Polar–Vernier trials, vibration-corrected tilt reached r = 0.778 and the best version with this correction reached 0.777. Both recovered 2 of 65 uncued pace changes. Keep the existing comparator and prioritize actual paired recording and delivery timing.
- [x] [Score release on the native emission and display clocks](../analysis/README.md#score-response-timing-after-a-hold). The audited generated XDF measured 25 ms to threshold for the recorded signal, 342 ms for the clipped display and 82 ms for the compressed display. An intersample blank invalidated timing while endpoint gain stayed measurable. Record actual screen timing and verify the preceding hold with airflow in the paired wearer block.
- [x] [Use the recorded phase cues when comparing box-breath depth](../analysis/README.md#read-the-paired-depth-scores). A one-second cue delay gave apparent difference r = 0.418 with identical displayed depth. Phase timing recovered zero depth difference. Both automatic exhales reached the hold-release scorer after blinded review of a generated XDF. Collect the corresponding wearer evidence with the actual instruments.
- [x] [Test absolute slope and level penalties on the live estimator](../analysis/README.md#test-a-trailing-fit-with-absolute-slope-penalties). Eight trailing fits preserved clean simulated holds. The earlier-trial selection scored r = 0.777 and recovered 0 of 65 uncued pace changes. Best possible mean r with at most ±0.08 spans of correction was 0.885 on 24 reserved trials. Retain the vibration comparator and test improved mechanical sensing with concurrent Vernier and airflow.
- [x] [Separate breath height, swing size, and timing errors](../analysis/README.md#separate-breathing-height-swing-size-and-timing-errors). Center-height error accounted for 77% of squared error in complete reserved paced breaths. Per-breath hindsight fits raised r from 0.784 to 0.853 at the original times and 0.866 with earlier Polar samples. Allowing later samples too gave 0.907 paced and 0.848 uncued. Best constant offsets passed 0 of 12 low quiet windows for both height and motion. Evaluate improvements to held-height sensing and timing independently in the paired wearer recordings.
- [x] [Adapt motion forecasts using Polar packets](../analysis/README.md#weight-forecasts-by-recent-polar-packet-errors). The selected blend gave reserved r = 0.773 and two of 65 uncued pace changes. Even retrospectively choosing any weight across the forecast range gave mean r ≤ 0.814 and ruled out all 12 low quiet windows. The clean simulation preserved both 0.06-span adjustments. Retain the vibration comparator and test improved tilt sensing and delivery with the paired recordings.
- [x] [Repair brief XYZ impulses before tilt and vibration](../analysis/README.md#repair-brief-xyz-impulses-before-tilt-and-vibration). The 20 mg two-sample rule removed all 135 injected samples. An offset lasting multiple packets left 0.455 spans of error during a simulated hold. On the reserved trials the selected repair changed r from 0.77769 to 0.77759 and no tested repair altered a measured quiet window by more than 0.014 spans. Preserve the comparator and test sustained sensor movement and held levels in the paired recordings.
- [x] [Match apparent Polar steps against Vernier](../analysis/README.md#match-apparent-polar-steps-against-vernier). Seven of 160 later uncued windows showed a material Polar step with quiet Vernier. With similarly sized Polar steps on each side of five pairs, hindsight adjustment of the three readout weights met both the quiet and movement criteria in one pair. Use the [matched wearer check](../preregistration/respyra-h10-validation.md#matched-posture-and-depth-check) to separate deliberate depth changes from repositioning while recording independent posture, Vernier and airflow.
- [x] [Record and score matched posture and depth](../analysis/README.md#record-and-score-a-matched-posture-and-depth-pair). The preflight and blinded XDF export accept a dedicated two-axis orientation source. The generated XDF recovered a 4° posture-only change and 0.12 spans of false displayed movement. A simultaneous breath change and lean gave displayed gain 1.0 and posture-adjusted gain 0.50. The scorer checks signed orientation, starting levels, independent airflow coverage and gain revisions. Run the preflight with the physical reference and collect all three wearer attempts.
- [x] [Separate fast and sustained Polar errors](../analysis/README.md#separate-fast-and-sustained-polar-errors). Four-second means account for 85.6% of paced squared error on 24 reserved trials. Even arbitrary within-second correction keeping Polar means fixed gave mean r ≤ 0.814 on the primary alignment and left ten of 12 quiet windows outside the level tolerance. Fixed-scale mean offsets from Vernier gave r = 0.961 in hindsight. Seek better held-level information in the paired recordings and preserve voluntary level changes.
- [x] [Correct height using sideways tilt and acceleration magnitude](../analysis/README.md#correct-height-using-sideways-tilt-and-acceleration-magnitude). The earlier selection gave r = 0.777. The lowest observed one-second error was 0.426 spans with magnitude alone, down from 0.441, with r = 0.768, 0 of 12 quiet passes and 0 of 65 pace changes. Per-trial hindsight projection reached 0.825 using both inputs. Keep the existing comparator and use the matched depth and posture recordings to find the source of the remaining height error.
- [x] [Measure the sensitivity needed to match Vernier from Polar history](../analysis/README.md#measure-the-sensitivity-needed-to-match-vernier-from-polar-history). At a 0.20-span output difference per 10 mg RMS input difference, eight seconds of native XYZ allowed a retrospective fit within 0.10 spans on all 76 paced endpoints. With later rests included and two overrange windows excluded, the exact worst errors were at least 0.327 and 0.162 spans, and at least 10 of 155 endpoints had to miss tolerance. Test whether longer state helps without compromising uncued control, and verify depth and posture independently in wearer recordings.
- [x] [Learn a causal correction using recent Polar history](../analysis/README.md#learn-a-causal-correction-using-recent-polar-history). The 2 s Polar-only lead on the vibration readout lowered one-second RMSE from 0.438 to 0.433 and recovered 2 of 65 uncued pace changes. Its r was 0.77745 versus 0.77769 for the comparator. Eight seconds gave no further improvement and all variants passed 0 of 12 low quiet windows. The best exact r ceiling with the tested adjustments was 0.856. Retain the comparator and test stronger steady height sensing with the matched posture and depth recordings.
- [x] [Transfer frozen accelerometer readouts to EmoWear](../analysis/README.md#transfer-frozen-accelerometer-readouts-to-emowear). Across 36 reserved BioHarness wearers, fixed tilt gave median r = 0.401 in seated clips, simulated H10-sized packets gave 0.294 and the Polar-only lead gave 0.267. None of the 348 quiet belt windows passed both height and steadiness. Removing the mean seated offset in hindsight reduced tilt RMSE from 2.210 to 0.285 spans. Keep this archive as an independent transfer test and use the matched posture and airflow recordings to test the source of the height discrepancy.
- [x] [Train on EmoWear and transfer the fitted correction to Polar](../analysis/README.md#train-on-emowear-and-transfer-the-fitted-correction-to-polar). With 12 development wearers, the best H10 height fit achieved RMSE 0.303 spans and 42% of Vernier rise and fall size. A simple half-gain control scored 0.278 spans. With 48 training wearers and restored gain, H10 r was 0.77705 with 98% and 99% excursion gain and zero of 65 uncued pace changes. Retain the vibration comparator and require held-level and gain comparisons when testing new corrections.
- [x] [Bound the correction needed to match Vernier heights](../analysis/README.md#bound-the-correction-needed-to-match-vernier-heights). The hindsight radius for mean r = 0.90 was 0.098 spans. No trial could meet the turn tolerances at that radius. The median turn radius was 0.526, with 1.505 spans and 0.905 spans/s needed for the joint all-trial test. The median quiet-window radius was bounded by 0.398 and 0.485 spans. Use matched posture and depth recordings to distinguish sustained level error from faster tilt changes and compare both against Vernier.
- [x] [Separate breathing sources during Polar setup](../analysis/README.md#separate-breathing-sources-during-polar-setup). Across 16 variants, FastICA and a changing-variance projection reached at most r = 0.749. The best height error was 0.393 versus 0.441 with vibration tilt while preserving 94% and 98% of Vernier rise and fall size. No variant passed a joint turn trial or low quiet window. The simulated fixed mixture retained 0.06-span changes outside setup and held its height. Keep the vibration comparator for the paired posture and depth test.
- [x] [Transfer nonlinear height and motion corrections to Polar](../analysis/README.md#transfer-nonlinear-height-and-motion-corrections-to-polar). With the 12-wearer model and a corrected Polar rest mark, quiet height MAE fell from 0.470 to 0.374 spans while median movement rose from 0.351 to 0.410 and paced r fell from 0.778 to 0.744. All ten variants passed zero quiet windows and joint turn trials. The 48-wearer fit transferred less well. Continue testing independent posture and chest motion information alongside the original Polar baseline.
- [x] [Test a measured back-motion reference and chest-only transfer](../analysis/README.md#test-a-measured-back-motion-reference-and-chest-only-transfer). Across 438 paired seated intervals, half back tilt removal lowered height RMSE from 1.259 to 0.970 spans with r of 0.313 versus 0.311. The chest-only model trained from eight donors reached H10 r = 0.773 at half correction and 0.764 at full correction, with one-second RMSE of 0.421 and 0.411 spans. Full strength reduced median low quiet height MAE from 0.470 to 0.384 with zero joint passes. Keep independent posture and airflow checks in the prospective wearer test.
- [x] [Replay both Polar posture corrections](../docs/index.html?plot=control&readout=control_packet_coupling&readout=control_posture_half&readout=control_posture_full&pilot=1&condition=normal&repeat=5#waveform-comparison). Export the half and full corrections alongside the vibration comparator using the frozen eight-wearer fit. The browser scores the same 24 reserved trials and shows all 18 original low windows. The projection preserves previous trace samples and matches the comparator's availability. Verify both strengths against Vernier during the prospective wearer test.
- [x] [Make both Polar posture corrections available in the wearer recorder](../analysis/README.md#record-either-posture-correction-as-live-feedback). The selectable half and full readouts share 10 Hz emission ticks with vibration tilt and use the same Polar rest calibration. The streaming state matches both archived pilots on available samples, and the XDF exporter checks the assigned display trace and the relation between the two strengths. No LSL outlets were present during the hardware check. Run the preflight with the actual H10, Vernier, airflow and orientation sources before collecting the matched posture and depth take.
- [x] [Transfer a rest calibration to RespiBAN treadmill breathing](../analysis/README.md#transfer-a-rest-calibration-to-treadmill-breathing). Across ten reserved wearers, estimated strides agreed with the independent gait channel to about 0.010 s. Averaging one stride reduced the free-walking offset-removed error to 0.676 spans and retained about 6% of the belt excursion magnitude. Subtracting a stride template retained just over half the magnitude and left 0.550 spans of error in the fourth second of a generated hold after walking stopped. No walking trial reached r = 0.90. Keep the existing readout for the stationary H10 wearer comparison.

## Publication boundary

- Respyra 2.0 owns experiment code, acquisition, and recording contracts.
- This repository tracks the [MPI live breathing comparison patch](../experiment/mpi-feedback-comparison.patch)
  as study methods source. Apply it in the separate MPI experiment checkout.
- This repository owns publication preparation. GitHub Pages serves `docs/`
  from `main`. The breathing replay is the homepage, the pilot data inventory
  is at `/data/`, and `/replay/` redirects to the homepage. Manuscript
  writing and confirmatory analyses are deferred.
- The homepage has a sticky section menu on desktop and a compact
  disclosure on narrow screens. Its links jump to the replay and six
  other sections and respect the browser’s reduced-motion preference.
- The homepage includes the Breathing Live playground for a mock ReSpyra
  run with the Polar-only leaderboard candidates. It requests 100 Hz H10
  acceleration in the browser, fits each candidate with a guided local
  setup, and scores the displayed feedback against the chosen cue.
  Before a run, the breathing circle responds to fixed-midpoint Polar tilt as
  soon as acceleration arrives. It holds its last size during a brief gap.
  The exhale and inhale calibration sets the expansion direction for the
  current strap placement and survives automatic reconnection.
  A dropped or silent Bluetooth link retries the selected H10 without another
  picker. An interrupted scored run must be restarted after reconnecting.
  Practice offers the original 40-second, six-breaths-per-minute run and a
  32-second box run with two rounds of four-second phases. Box results
  report error against the cue and movement during complete holds.
  The candidate picker keeps the default Vernier ranks and extends the
  numbering for the later-trial entries. Its waveform and setup filters
  preserve those numbers and show the selected method’s signal behavior.
  Top live trackers offers one-click access to the three highest-ranked
  live candidates in the default Vernier leaderboard.
  The Vernier-dependent candidates are available through recorded replay.
  The legacy playground URL still redirects to the general ACC playground
  in [Polar Stream Mini](https://georgefejer91.github.io/polar-stream-mini/breathing/).
- On 2026-12-03, the user authorized publication of the two pilots' original
  XDFs, original acceleration CSVs, stream exports with acquisition metadata,
  and derived data. See the [dataset index](../data/README.md). Store the full
  waveform reference CSV with Git LFS. Review the release scope for any
  future recordings separately.
- The [browser replay](../docs/replay/pilot-original-replay.json) uses numbered
  recordings, relative trial and frame timing, condition, repeat, normalized
  target, Vernier and Polar positions, and reconstructed target hue.
- The [feedback benchmark](../docs/replay/pilot-feedback-agreement.json)
  publishes aggregate candidate scores and coverage counts by pilot, condition,
  or simulated rate. The detailed analysis outputs are in `data/`.
- The [winner catalog](../docs/replay/pilot-winners.json) identifies the replay
  shortlist. The derived winner waveforms contain only the existing matched
  slots, numbered tracks, within-trial milliseconds, and calibration-scaled
  levels. The [paced harmonic replay](../docs/replay/pilot-winners-harmonic.json)
  uses that same projection, with null values for each pilot's setup trial.
- Approval to release data and the terms of any data license are separate
  decisions. The data license is **Undecided**.

## Active checklist

- [x] Add an on-page mock trial for all 40 Polar-only leaderboard candidates,
  including the four additional configurations in the 70-trial view. The
  [browser adapter](../analysis/live_playground.py) reuses the benchmark
  estimators and score calculation. The
  [generated-packet test](../analysis/test_live_playground.py) checks each
  candidate's setup, finite feedback and stale-packet handling.
  The prospective study still needs physical H10 and independent Vernier
  verification.

- [x] Read both XDF recordings and both acceleration CSV exports locally.
  The XDF chunk sample totals matched the recorded stream footers.
- [x] Convert both pilot XDFs locally with
  [the XDF converter](../analysis/convert_xdf_to_csv.py). Verified 1,975,441
  sample and marker rows, 8,892 clock offsets, and both metadata sidecars
  against the source recordings. Exports are stored under the
  `data/xdf-csv/` directory with the original LSL sample timestamps.
- [x] Verify the deployed inventory and CSV against the local totals.
  The initial [Pages deployment](https://github.com/GeorgeFejer91/breathing-polar/actions/runs/45835782812)
  succeeded from `main` at `5cdd96f`. Headless Chrome matched the live table
  and CSV download to the checked records.
- [x] Compare the pilot acquisition with published respiration validation
  studies. The [living catalog](../background-literature/README.md) and
  [publication brief](../background-literature/publication-brief.md) document
  the comparison and a proposed analysis. The next analysis step is to verify
  synchronized overlap and trial segmentation in the original XDFs.
- [x] Check the MPI feedback patch against the original experiment source.
  The patched and original tracking loops produced identical display values,
  target output, and CSV rows across 180 simulated frames. Eight focused tests
  passed on the patched source. Physical sensor timing remains unverified.
- [x] Generate the [offline pilot feedback replay](../analysis/README.md)
  from both recordings for analysis-plan development. The CSV contains
  172,773 frames from 72 tracking trials, with all three feedback channels.
  The replay uses target timestamps, inferred Polar packet timing, and the
  calibration markers. It remains development data for any preregistration.
- [x] Run the [exploratory waveform and phase comparison](../analysis/README.md)
  and draft the [prospective protocol](../preregistration/respyra-h10-validation.md)
  and [AsPredicted form](../preregistration/aspredicted.md). Results remain in
  `data/pilot-validation/`. The next prospective step is to qualify
  physical timing and airflow acquisition and approve the model-freeze plan.
- [x] Benchmark [real-time filters](../analysis/polar-processing-plan.md)
  on both pilots. Scores are in `data/pilot-processing/`. Test the
  candidate short-calibration filter on new recordings before model freeze.
- [x] Pair 28,814 original Vernier measurements from the 72 pilot trials with
  real ACC replay through the five Polar Stream Mini waveform modes. Verified
  every belt row and causal Polar packet match against the exports. Keep the
  dataset and [interactive overlay](../analysis/README.md#vernier-and-polar-stream-mini-waveform-overlay)
  in the `data/breathing-benchmark/` directory.
- [x] Export the [condition-ordered pilot segments](../analysis/README.md#condition-ordered-pilot-segments)
  with all 28,814 paired Vernier rows and 292,390 native Polar acceleration
  samples across 72 tracking windows. The export preserves original
  trial numbers, block order and within-trial timing.
- [x] Build the browser trial replay for the 72 pilot trials and both MPI Polar
  feedback candidates. Checked the release payload against the exact approved
  fields and all 57,672 replay frames against the reconstruction. Published
  source at `299161e`. The [Pages deployment](https://github.com/GeorgeFejer91/breathing-polar/actions/runs/46671385202)
  passed. The live replay, assets and payload matched the checkout and passed
  Chrome interaction checks. The chart matches by condition, repeat and trial time.
- [x] Recreate the participant's black tracking display in a single preview
  with settings at the right. Checked 172,773 frames and 72 trial boundaries
  against the reconstruction. The [live original-clock view](https://georgefejer91.github.io/breathing-polar/replay/)
  at `93f8440` matched the checkout and passed Chrome playback, overlay and layout checks.
- [x] Limit the browser display to the 40-second matched trial selected by
  condition and repeat. Local Chrome checked paired values and averages,
  playback, keyboard controls, responsive layout, and both replay file formats.
  GitHub Pages was last verified at `93f8440`.
- [x] Generate the [central waveform reference CSV](../analysis/README.md#central-waveform-reference-csv).
  Reconciled all 1,975,441 native observations and markers, 8,892 clock
  offsets, both metadata documents, 72 trials and 28,814 measured belt rows.
  The aligned rows contain eight Polar waveform estimates, the existing Polar
  Stream Mini modes and the H10 adaptation of Phan's breath-event detector.
  The comparisons are exploratory. The unified CSV is tracked with Git LFS.
- [x] Publish the matched-trial waveform comparison with 21 selectable
  signals. Checked all 28,801 public observations against the waveform CSV.
  Verified the [Pages deployment](https://github.com/GeorgeFejer91/breathing-polar/actions/runs/46699645919)
  at fb7e52c and exercised the live controls in Chrome. The site links to
  the [reconstruction protocol](RECONSTRUCTION.md) for future recordings.
- [x] Play all 36 matched trials on one 24-minute timeline. Each repetition
  runs through the six conditions once, and the waveform comparison follows
  the active 40-second trial. Local Chrome verified all trial slots, continuous
  playback across repetitions, the final stop and restart, keyboard navigation,
  narrow layouts, waveform values, and both replay file formats. This change
  was verified locally.
- [x] Label all six replay conditions by breathing type and target mode.
  The colored boxes carry a vertical playhead on the replay clock. Local
  Chrome verified playback, seeking, repetition changes, keyboard controls,
  and responsive layout.
- [x] Show the [dual-belt avatar](../docs/replay/models/polar-vernier.blend) as
  a uniform gray, flat-chested mannequin seated on a chair with its palms
  resting on its thighs. The side view frames the whole figure, both belts and the chair.
  The avatar panel matches the replay screen's height when side by side. The
  published Vernier samples drive the pose on the replay clock even when the
  waveform is hidden. One scale spans both pilots and all trials. The selected
  average takes precedence, followed by Pilot 1 and Pilot 2. Local replay
  files use their gain-adjusted feedback trace. The live model is the first
  visible avatar on a successful load. The air particles and their phase label
  follow the selected recording’s target position on the replay clock. As the
  target rises, particles move inward and blend toward blue. As it falls,
  they retrace their paths and blend toward amber. They fade with depth,
  stay visible on target holds, and disappear during gaps in the target.
  The pose exaggerates chest
  excursion for visibility. Local Chrome checked synchronization, recorded
  inhale and exhale poses, both replay formats, and the responsive layout.
- [x] Use one waveform selector for the five-second preview and the full-trial
  plot. The initial comparison selected Vernier and short-calibration FIR. Signed
  bandpass tilt and recursive tangent PCA are also available. Each Polar method
  is a signed waveform with median within-trial Pearson r ≥ 0.50 in each
  recording, evaluated on matched samples without trial-specific shifts or fits.
  The [Pages deployment](https://github.com/GeorgeFejer91/breathing-polar/actions/runs/46861429660)
  published the integrated replay at `630be8b`. Live Chrome checks covered
  the traces, all 36 slots, both pilots, their paired average, the avatar,
  participant-view reset and both local replay formats.
- [x] Overlay the recorded target on the 40-second waveform comparison when
  the target is enabled. Local Chrome checked the curve, replay-time marker,
  and values across all 36 slots for both pilots and their paired average.
- [x] Group waveform controls under Vernier belt and Polar accelerometer
  signal. Local Chrome checked the blue square for Vernier and warm-colored
  shapes for the Polar estimates across both plots, including keyboard
  toggles and text reflow at 320 pixels.
- [x] Apply the recorded trial gain to all selected Vernier and Polar
  waveforms in the preview and full-trial plot. Chrome checked the six pilot
  conditions, both recordings and their average, display limits, keyboard
  operation, and narrow layouts. The target cue reflects the original trial.
- [x] Rank 175 real-time Polar waveform configurations against the target and
  Vernier across the six recorded conditions. The common 30-second coverage
  rule retained 61 of 72 trials. Keep the 6, 10, and 14 breaths/min simulations
  separate as a rate screen for future live comparisons.
- [x] Show the six overall measure leaders and the ten additional joint,
  calibration-scale, condition, and pilot winners in the matched-trial preview.
  Number and order all 16 by the condition-balanced display-scale joint rank.
  Start with Vernier and ranks 1–6 selected. Load ranks 7–16 when selected, and
  apply the trial gain through the same controls as the Vernier comparison.
- [x] Verify the original 16-marker preview and the Replay rank column
  across benchmark selections, including when all configurations are visible. Local Chrome checked
  all 182 trial, scale, and metric combinations, plus selection retention,
  lazy loading, waveform values, keyboard focus, and reflow at 1440 and 320
  CSS pixels.
- [x] Rebuild the default 16-marker shortlist from the earlier 16 and nine
  Polar-only candidates on 70 shared later trials. Keep the overall measure
  and tracker-mode leaders, with rank by joint score as the default. Link the
  marker tabs and benchmark tracker filter. Preserve aggregate scores from
  the original wider screen and keep turn detection on its own outcome
  measures. The aggregate contains 25 candidates scored on every later trial.
- [x] Move the replay to the Pages homepage and the inventory to `/data/`.
  Local Jekyll and Chrome checks at 1440 and 320 CSS pixels covered playback,
  asset loading, the inventory CSV, keyboard navigation, and replay bookmarks.
- [x] Start the replay when the initial recordings are ready and show inline
  Play and Pause icons. Local Chrome checked the controls at 1440 and 320 CSS
  pixels, including keyboard playback, seeking, and reduced-motion startup.
- [x] Start the published replay with only Average selected under Recordings
  and Target trail checked. Chrome checked the initial selection, average
  plot, keyboard toggles, and the trail on reload at 1440 and 320 CSS pixels.
  Participant view and local files open on Pilot 1 with the trail off.
- [x] Record the approved release scope for source recordings and working data
  from the two recorded pilots in the [dataset index](../data/README.md).
- [ ] Prepare a manuscript when requested.

The publication goal remains open pending prospective qualification. [Published pilot inventory](https://georgefejer91.github.io/breathing-polar/data/)
