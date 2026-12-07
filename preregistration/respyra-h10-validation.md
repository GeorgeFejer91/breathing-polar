# Prospective validation of Polar H10 respiration estimates during Respyra tracking

Draft for registration · 27 November 2026 · [AsPredicted answers](aspredicted.md) · [Evidence review](../background-literature/polar-validation-evidence.md)

## Scope and data status

This is a paired method-comparison study of a single Polar H10 chest accelerometer. The waveform reference is concurrent Vernier Go Direct force. The physiological phase reference is simultaneous bidirectional oro-nasal airflow. The intended use is real-time feedback during seated Respyra breathing tracking. The primary design leaves the Polar output in parallel recording so that it cannot change the behavior used to validate it. This protocol does not address clinical respiratory monitoring, minute ventilation, or replacement of spirometry.

Two previously acquired Respyra recordings and their waveform replay were examined for feature selection and protocol design. Their full analyses are exploratory and are excluded from prospective tests. The early-stage pilot analysis used belt expansion, contraction and sustained plateaus as proxies. The new experiment verifies breath holds with airflow. If any validation recording exists before submission, disclose its collection and analysis status in Q1 and Q8 and separate it from prospective confirmation. [Registration of existing data](https://doi.org/10.15626/MP.2020.2625)

## Questions and hypotheses

1. **H1, concurrent waveform shape.** The locked causal Polar waveform has participant-average Fisher-transformed trial correlation greater than `atanh(0.70)` with Vernier during the seated paced trials. Report the back-transformed correlation. The threshold is a proposed engineering requirement for this study and will be fixed before recruitment.
2. **H2, improvement in waveform error.** The selected feature model reduces participant-average waveform RMSE versus the fixed `ChestDT` calibration baseline by more than **0.01 normalized display spans**. This unit is based on the Vernier calibration range, with values left unclipped. If the new model misses a reference-valid output time, that absence enters the prespecified penalty below.
3. **H3, improvement in phase.** A locked direct model exceeds the fixed `ChestDT` trailing-slope classifier on participant-level three-class macro-F1 for inhalation, exhalation and verified hold. This endpoint uses airflow-defined states across the four paced and two hold trials. A positive comparison alone supports relative improvement. A practical phase claim also requires cohort-average macro-F1 ≥0.75, hold recall ≥0.70, and valid output coverage ≥0.90 on those trials.

Correlation evaluates shape. Report concordance (Lin's CCC), bias, and RMSE alongside it. For a practical waveform claim require H1 and H2, pooled-by-participant mean CCC ≥0.65 and coverage ≥0.90 on the primary paced trials. These provisional performance gates are protocol choices, informed by the application and the pilot, rather than cutoffs imported from different sensors or clinical populations. If the gating criteria are revised, record the revision before validation data are collected. [Repeated-measures agreement](https://doi.org/10.1371/journal.pone.0168321)

## Participants, design and stopping rule

- **Population.** Adults aged 18–65 who can consent, understand the task instructions and are eligible for the local seated breathing-task protocol. Before enrollment, the approved study team screens for conditions or symptoms that make the instructions or airflow interface unsuitable. Participants may stop or skip a maneuver at any time. Collection is contingent on the site's ethics, consent and equipment procedures.
- **Stage D, development.** Recruit until 20 reference-evaluable participants, maximum 24 enrolled. Use these participants to train, select, and check the locked models. The old pilot recordings may inform feature choices and initialization. They provide no independent airflow-verified hold labels and cannot substitute for this development cohort.
- **Stage V, prospective validation.** Recruit distinct people until 40 reference-evaluable participants, maximum 48 enrolled. Stop when either number is reached. Enroll in order without monitoring algorithm efficacy. Report the full count and reasons for all incomplete or unevaluable sessions. Reference evaluability requires ≥3 of 4 seated paced trials with ≥45 seconds of usable Vernier and airflow samples per trial and ≥2 verified hold episodes across the hold trials. Polar errors and dropouts do not determine enrollment replacement. Report sensitivity analyses using the usable waveforms of reference-eligible participants without two validated holds. Any participant whose data are used in development is ineligible for Stage V.
- **Sample size rationale.** Forty independent participants yield an approximate unadjusted 95% interval half-width of `2.02 × SD/√40`. At a participant-level Fisher-z SD of 0.35 this is about 0.11 z units; at a paired RMSE-difference SD of 0.06 it is about 0.019 normalized units. These are design scenarios. Two pilot files do not identify a credible between-participant variance. Trial and time-sample counts are repeated observations. Explain precision and remaining uncertainty if the enrollment cap is reached first.

## Equipment, timing and recording

Record triaxial raw H10 acceleration at nominal 100 Hz, Vernier raw force at nominal 10 Hz, and calibrated bidirectional airflow at ≥50 Hz. Place the H10 at the same lower-sternum site and orientation across sessions. Use the Vernier manufacturer placement and tension check, with the straps physically clear of each other. Record placement, clothing, configuration, firmware, sampling, tension-check status and refits in the private acquisition log. Check flow polarity and zero with the acquisition system before fitting the mask. Use the same acquisition and analysis builds in both new cohorts. [Vernier manual](https://www.vernier.com/manuals/gdx-rb/) · [Placement and posture effects](https://doi.org/10.3389/fphys.2020.00823)

Capture raw signals, numbered trial and block markers, target and feedback gain, and the generated waveform and class stream in one XDF. Log device sample timestamp, host packet arrival, latest packet used, scheduled 10 Hz inference instant and actual output emission timestamp. Log the time of flip and a photodiode or comparable display measurement when making a sensor-to-display latency claim. Before recruitment run a physical bench check using a shared, timestamped mechanical event for the two chest sensors and the display timing marker. Repeat before or after each session as specified by the equipment SOP and log offset, clock fit and drift. Fix software offsets from this qualification, independent of outcomes. Do not align each evaluated trial by maximizing correlation. Report device age and end-to-end latency separately from signal agreement. [LSL timing model](https://doi.org/10.1162/IMAG.a.136)

Only sensor inputs available by each inference time can contribute to the Polar output. Use a one-second maximum packet age, make absences explicit, and log output times even if a class or waveform value is unavailable. Keep the visual target, markers, airflow, ECG and ongoing Vernier samples outside the deployed estimator after calibration. Markers delimit and describe evaluation periods. The comparison streams are logged in parallel with normal Respyra acquisition. The candidate waveform and phase estimators need to be integrated and qualified before enrollment. The [existing comparison patch](../experiment/mpi-feedback-comparison.patch) is the starting surface.

Before scoring sustained levels, qualify the raw Vernier acquisition
chain on independently applied constant tensile loads. Include rising
and falling steps and both four-second and longer plateaus. Record the
force error, drift, retained step fraction and sample gaps. Test the
strap at fixed extension separately if measuring mechanical relaxation.
Freeze acceptable reference drift and gain before confirmatory
recording. [Static-load check](../analysis/README.md#check-the-vernier-force-reference-before-scoring-holds)

## Session sequence

1. Explain and practice the task; fit the sensors. Run the Polar buffer for at least 20,000 valid samples before scoring so the long detrending window and prior state are comparable across recordings. Record 15 seconds of comfortable breath-range calibration with time-bounded `calibration_active_start` and `calibration_active_end` markers. The device axis, polarity, scale and any allowed person-specific mapping may use this interval only. Repeat a failed calibration once before scored trials using the same rule. Define failure as fewer than 20 usable synchronized force–Polar calibration pairs, nonfinite values, or a degenerate projection range at the live patch's threshold. Record the failure and proceed if safe and the reference remains usable. Polar calibration failure yields unavailable predictions.
2. Record two 60-second spontaneous seated trials with the target and feedback absent. Record four 60-second seated tracking trials with continuous target phase and rates 6, 10 and 14 breaths/min. Each trial uses three 20-second rate segments, in orders `6/10/14`, `10/14/6`, `14/6/10`, or `14/10/6`. Present each order once. Use a seeded, shuffled order of the six trials per participant with seed `9211 + enrollment_index` and record it. Display Vernier feedback with gain 1 only during paced tracking. Rest for 30 seconds between trials. The candidate Polar outputs remain hidden. The spontaneous blocks test transfer outside the cue schedule as secondary evidence.
3. Record two 60-second seated hold trials after primary tracking. Each contains three comfortable, short hold cues, with one end-inspiratory and one end-expiratory cue per block and one extra of each across the two blocks. At 12, 29 and 46 seconds cue the next comfortable target phase, then ask for approximately 2–3 seconds of a voluntary pause before returning to normal breathing. Block one orders end-inspiration, end-expiration, end-inspiration. Block two uses the reverse. Task cues are prompts; airflow determines whether and when a hold occurred. No maximal or prolonged holds are part of this protocol. Pause or stop according to the approved study procedure if needed.
4. Record a secondary 60-second movement challenge with natural breathing and two small seated torso repositionings at 20 and 40 seconds. Preserve these data to assess failure and recovery. No motion observations are included in primary waveform or phase metrics. Use `trial_start`, `tracking_start`, `tracking_end` and `trial_end` as in Respyra, plus `block_kind`, `target_rate_change`, `hold_cue_start`, `hold_cue_end`, and `movement_cue` markers. Every marker carries an anonymous session ID, trial number and schedule type. Log actual timing and any deviation.

## References and scoring definitions

**Waveform.** Use belt force and the raw calibration percentile range. Let `z = 0.5 + (F - c) / (1.4 × (P95 - P05))`, where `c = (P05 + P95)/2` and the `1.4` factor matches the patch's 20% padding at each edge. Keep values unclipped. Align clocks using the fixed procedure above. Score on the preassigned 10 Hz host grid, with retrospective linear interpolation of the reference between original stamps only when the bracket is ≤0.30 s. Remove only reference-side nonfinite or out-of-spec samples, reference gaps, or belt displacement/detachment independently documented before inspecting Polar predictions. No correlation-maximizing offset, amplitude fit or rescaling may be applied to validation trials. The displayed, gain-applied and clipped signal has a separate descriptive comparison.

**Physiological phase.** Use filtered airflow with sign verified during setup. Apply an offline Gaussian smoother of 0.15 s SD to the reference within uninterrupted spans. Set `q` before scoring to the larger of three robust SDs of the bench zero-flow signal and 5% of the 90th percentile of absolute flow from that participant's calibration. Flow greater than `q` is inhale and below `-q` exhale, both requiring two consecutive grid samples. A hold is a near-zero-flow interval of ≥1.0 s in a marked hold opportunity that begins within two seconds of the instructed hold, is bounded by directional flow, and is accepted by a flow reviewer blinded to Polar. The cue is used to locate candidates and provides no state labels. Separate ordinary reversals, unverified prompts, ambiguous boundary samples, mask leaks and missing flow. Outside verified holds, near-zero-flow samples are indeterminate. Two reviewers independently annotate all candidate holds using airflow and event markers, adjudicating disagreements while blinded to candidate outputs. Report their agreement and the adjudicated count.

The raw belt gives a separate descriptive phase reference for effort (rising, falling, plateau). It can be compared with the airflow reference to quantify disagreement between the two measurements. A belt-defined plateau alone cannot establish breath holding. [Effort versus airflow in phase-landmark validation](https://doi.org/10.3390/bioengineering13101205)

## Candidate features, training and freezing

Reuse the same engineering constants as the [pilot analysis](../analysis/pilot-validation-plan.md) wherever possible. Benchmarks are a constant, `ChestPCA`, `ChestDT` and a target-only model for paced trials. The target-only model is trained on Stage D with the contemporaneous and 0.3, 0.7, and 1.5 s historical cue values, and runs separately from Polar. The Phase H3 benchmark derives a 0.6 s trailing slope from the fixed calibration-only `ChestDT` waveform. Use the initial belt calibration to set the slope deadband to 20% of its 90th percentile absolute smoothed slope, minimum 0.01 normalized spans/s. The benchmark emits hold after 0.8 s within the band, preserving an unknown class during ambiguity.

Define the causal feature families before screening:

| Family | Columns |
| --- | --- |
| Calibration-aligned projections | Signed, range-scaled EMA/PCA, short-minus-200 s/PCA, and short-minus-20 s/PCA waveforms. The projection and directions use initial calibration only. |
| Axis levels | Three EMA-smoothed triaxial acceleration axes, with 0.18 s scale parameter. |
| Detrended axes | Per-axis trailing 0.2 s mean minus trailing 20 and 200 s means. |
| Orientation | Smoothed axes divided by vector norm. |
| Motion | Vector norm, within-packet variability, and inter-packet change magnitude. |
| History | 0.3, 0.7 and 1.5 s lags of the calibration projections and trailing differences at 0.3 and 1.0 s. |

Stage D compares the six families individually where defined, projections plus history, projections plus axes and detrending, all families, and leave-one-family-out ablations. Fit ridge regression for waveform and class-weighted multinomial logistic regression for phase. Ridge `alpha ∈ {1, 30}`, logistic `C ∈ {0.05, 0.5}`. Benchmark one bounded tree candidate on all features with 90 boosting iterations, at most nine leaves per tree, and L2 penalty 1. Include a calibration-only 15-second ridge with `alpha=30` on three independently scaled signed projections as a waveform candidate. Use live causality in training features. Retrospective filtering applies only to the references. Standardization coefficients, model weights, and selection choices come from training participants.

Use five outer participant-group folds in Stage D (shuffle participant IDs with seed 9211, split into five groups). Inside each outer training set use four participant-group folds built the same way with seed 9212. Choose tuning parameters by mean participant waveform RMSE or three-class macro-F1. Report fixed-family estimates and the nested selection procedure separately. Pick the final waveform and phase model by mean participant scores in the Stage D outer evaluations. If multiple candidates are within 0.005 normalized RMSE or 0.01 macro-F1 of the leader, choose the simplest in this order: calibration-only projection, calibration-only ridge, supervised linear model with fewer columns, then boosted trees. Break remaining ties lexicographically by the committed candidate IDs. Refit once on all Stage D participants with the selected hyperparameters using the five grouped folds, then record code version, parameters, calibration policy, config, fitted model hashes and the report of cohort separation before acquiring Stage V. No Stage V information informs model updates.

## Validation analysis and decisions

- For H1 calculate zero-shift Pearson r in each prespecified paced trial with ≥45 s valid reference. If waveform coverage is <70% of reference-valid grid points or the prediction is constant or unavailable, assign a trial score of `r=0` for the decision and report the failure. Otherwise compute r where the output is available. Clip r to ±0.999999 for Fisher transformation. Average Fisher z across eligible trials per person. Compare cohort mean z with `atanh(.70)` via a one-sided one-sample t-test. Report the back-transformed mean and participant confidence interval.
- For H2 compute RMSE in the same trials on all reference-valid grid points, assigning an absolute error of 0.50 normalized spans to unavailable predictions for either method. Average trial RMSE per participant separately for each method. Test whether the paired baseline-minus-candidate improvement exceeds 0.01 using a one-sided one-sample t-test on participant differences. Also report paired error on the common available time and unpenalized coverage for both methods.
- For H3 pool each participant's reference-valid samples in the four paced and two hold trials. Score a 3×4 confusion table (three reference states, three outputs plus unknown). Unknown outputs count as misses. Compute equally weighted F1 across the three classes with zero F1 for zero predicted true matches. Test whether the participant-average paired candidate-minus-slope macro-F1 difference is positive using a one-sided one-sample t-test. Report per-class precision and recall, balanced accuracy, and coverage. Score state transitions and hold events separately using one-to-one matches within ±0.5 s, with ±0.25 s and ±1 s in sensitivity analyses. Report signed onset delay, matched absolute error, missed/false hold counts, and duration error. Phase outputs use their actual emission time for latency and receive no retrospective shift.
- Control the three primary directional tests together at familywise α=.05 with Holm adjustment. Report raw and adjusted p-values, participant summaries, and two-sided 95% percentile intervals from 10,000 participant resamples (seed 9213), with stage V resampling only. Treat gain, additional waveform metrics, timing tolerances, different quality thresholds, and subgroup or motion analyses as secondary. Report model comparison with the frozen cue-only benchmark on the four paced trials and the Polar-only metrics in the spontaneous blocks. Analyze variance and bias by trial conditions without filling long gaps. Report error versus coverage and hardware latency distributions.
- Keep artifacts, calibration failures, clipping and dropouts visible in quality tables. Primary per-trial exclusions are based on the reference-valid rules written above. Do not remove individual error outliers. If device sync is missing or a person inadvertently sees Polar-driven feedback, record the protocol deviation, omit the invalid comparison from primary analysis under the technical criteria, and report all recoverable observations descriptively. If a reference fails in Stage V, the blind reviewer determines technical usability before scores are computed.

## Wearer-directed bio-responsiveness development block

This draft block adds a separate development recording for testing whether
the wearer can move and hold the feedback trace. Use concurrent Vernier and
airflow under the equipment and timing procedures above. Register any
later confirmation separately from the participants used to develop this
block. Finalize the sequence, setup, acceptable settling delay, and
control-gain tolerances before recording the confirmation cohort.

1. Use Polar-only setup to establish sign and scale. Collect comfortable
   low, middle, and high chest levels with marked sampling windows. Keep
   Vernier and airflow hidden from the tracker. Use the same frozen mapping
   across subsequent blocks. Record any retensioning or recalibration. The
   [development LSL bridge](../analysis/README.md#live-three-level-polar-calibration)
   emits the Polar level and timing for this setup. Qualify the participant
   display and its timing alongside the bridge before collecting evidence.
   When using the [paired packet averages](../analysis/README.md#run-the-30-and-60-ms-averages-as-live-feedback),
   specify which average drives the display before the take and retain
   the raw packets and inference journal. Score voluntary control for
   the average actually shown to the wearer.
   For a [posture-correction comparison](../analysis/README.md#record-either-posture-correction-as-live-feedback),
   preassign vibration-corrected tilt, half correction, or full correction.
   Record all three on the same Polar ticks and score the actual displayed
   mapping separately. Keep the model and display mapping fixed during the
   matched posture and depth attempts.
   Run the [paired live outlet check](../analysis/README.md#check-both-polar-inputs-before-a-paired-wearer-take)
   with both raw Polar streams, Vernier, airflow, and the planned marker
   outlets. Before scoring holds, verify that the display can sustain a
   four-second interval of visible, unclipped feedback at the qualified
   display-gap limit. Verify the selected streams in a short XDF.
   The [photodiode timing check](../analysis/README.md#check-display-timing-with-a-photodiode)
   links a physical light transition to the recorded Polar emission and
   software swap. Use the shared mechanical event for sensor-to-light timing.
2. Display the Polar feedback with a fixed, visible scale and headroom
   above and below the setup levels. Ask the wearer to move between
   comfortable levels, choosing when to move and when to settle. Include
   upward and downward transitions of different sizes, low and high
   four-second holds, a mid-level hold, and a freely chosen pace change.
   Include a box-breathing block to make the two plateaus directly comparable.
   Display requested levels or phase labels only as instructions. The
   [development display](../analysis/README.md#live-wearer-control-display)
   records presentation timestamps, dot position and viewport clipping
   on the same LSL clock. Specify the meter mapping for the block. The
   extended view preserves the raw Polar reading on a graduated ruler
   and reduces the dot’s movement at the edges. Score the actual dot
   displacement separately from the emitted level, and record which
   visual cue the wearer was instructed to follow. Qualify its physical
   display timing.
3. Record a repeated block after the planned refit or a controlled change
   in torso position. Mark the change independently of breath phase. Record
   the Polar level before rendering, the displayed level, the fixed gain
   and range, and any clipping, dropouts, or recalibration. Timestamp
   instruction changes on the shared recording clock. The measured belt
   and airflow determine what happened and when.

Within the same mounting, repeat a short box sequence with identical phase
timing and the same fixed display scale. Separately ask for a comfortable
smaller or larger breath, counterbalance the order, and record the request
on the event stream. Keep the requested depth and phase outside the Polar
estimator. At matched times compare the difference in displayed Polar
level with the difference in measured belt level. Report signed gain,
which attempt reached higher, and the level retained across each
airflow-verified four-second hold. Report requests the wearer did not
achieve separately from attempts where the belt changed and the display
missed it. Keep this paced comparison alongside the free-pace block.
For the four-second-per-phase sequence, mark the first cue with the same
pair ID and the requested depth in each block. This lets the analysis
compare both attempts by elapsed cue time and by their independently
verified high and low plateaus. [Paired box-breath scoring](../analysis/README.md#compare-a-smaller-and-larger-box-breath)
[Pilot repeat comparison](../analysis/README.md#does-polar-follow-differences-between-two-attempts-at-the-same-cue)

The [optional on-screen box cues](../analysis/README.md#show-and-record-the-paired-box-cues-on-the-live-display)
record the requested depth and phase at the display's software swap.
For paired waveform differences, compare equal elapsed seconds from
each observed phase cue over the duration shared by the two attempts.
Check the marked inhalation and exhalation with the independent review.
Select the counterbalanced order before the take and start each attempt
after a comfortable rest. Use the display's marker source for review and
retain the actual airflow-based onset and end of each hold. Use uncued
feedback and manual markers for the separate free-pace block.

In the separate development block, compare the ordinary lower-sternum
placement with a midline position approximately 4 cm below the xiphoid
and a reproducible lateral placement, if each can be fitted without
moving the Vernier belt. Record the measured offset from the anatomical
landmark and the orientation of the H10. At each position, record a
fresh Polar-only setup.
For the packet timing comparison, record the native H10 sample rate, the
device timestamp and sample count per notification, and its host receipt.
Check the 200 Hz setting on the available hardware. Record both direct and
timing-adjusted levels on each display tick and which one the wearer saw.
Inspect the first second of every hold separately from the settled plateau.
[Live packet timing comparison](../analysis/README.md#compare-packet-timing-during-live-tracking)
For an OSC acquisition, include the live tracker's raw packet outlet in
the XDF before the first setup mark. Retain the packet log next to the setup
JSON. Use the [live outlet check](../analysis/README.md#check-the-live-outlets-before-a-wearer-control-block)
after setup to detect missing reference samples or a blank display before
the first scored block. For the three-level comparison, require the export
to reproduce all recorded levels and dropouts from the frozen setup and
the packets assigned to each original inference tick.
[Raw packet capture and export](../analysis/README.md#record-the-exact-osc-acceleration-packets-in-the-xdf)
The optional shorter comparison records four synchronized readouts from
the same setup and marks which one drove the display. A comparison of
voluntary control across mappings requires wearer sessions with both
display assignments.
[Four-readout recording](../analysis/README.md#compare-shorter-packet-readouts-in-a-live-recording)
Observe short forward/backward and sideways position changes separately,
with both chest level and breathing activity documented by the independent
sensors. Keep the model and gain fixed for the subsequent control blocks.
Include a position with and without a natural back support if available.
[Recorded chest-array screen](../analysis/README.md#compare-sixteen-recorded-chest-placements)
· [Optical placement screen](../analysis/README.md#screen-strap-placement-with-optical-chest-motion)

If the passive expansion-to-tilt mount is prototyped, qualify it on a
bench before the wearer block. Use a displacement gauge to record actual
strip travel as the H10 streams raw acceleration. Record repeated rises,
falls, and four-second holds at several positions on both sides of the
setup range. Test the same steps after a refit and at known forward and
side orientations. Estimate each direction's gain, minimum reproducible
movement, hysteresis, hold drift, and usable travel. Set a minimum angular
setup span and report its rejection rate. The gauge verifies the mechanics
of the mount. Use the same Polar-only wearer setup and concurrent Vernier
and airflow to assess wearable feedback in a separate recording.
[Physical Polar mount check](../analysis/README.md#check-a-physical-expansion-to-tilt-mount)

For a paired mount, use [the fixed-offset comparison](../analysis/README.md#check-fixed-accelerometer-offsets-in-the-paired-setup)
to plan a bench check with the drum locked at neutral in several separate
orientations. Also test known high and low holds on a displacement gauge.
Repeat the separate locked check after a remount. Compare the optional
[live offset correction](../analysis/README.md#run-the-sensor-offset-correction-on-a-paired-bench-fixture)
using the same independent displacement profile. Record which setup
drives the display and retain the original captures for the packet audit.
Use the [paired gauge scorer](../analysis/README.md#check-the-live-paired-tracker-against-a-displacement-gauge)
to compare the offset and ordinary fits against the same physical
motion. Preserve the gauge result and report missing Polar coverage
when a hold cannot be scored.

For the development comparison, the optional posture setup records four
lean captures at the instructed middle level. Review the parallel Vernier
and airflow traces for changes in chest level during these captures.
Compare the frozen direct and corrected maps on later lean-and-hold
episodes, including directions and amounts beyond the setup captures.
Record both hold-level error and calibration acceptance. The marked
captures inform only a Polar-only fit, and the independent review checks
whether the held chest level stayed comparable.
[Live posture setup](../analysis/README.md#live-setup-with-marked-posture-changes)

Record both posture mappings on the same Polar clock during the
development comparison and preserve the actually displayed mapping in
the session metadata. Score each using the same reviewed Vernier and
airflow windows. A comparison of voluntary control under each display
requires wearer sessions with both display assignments.
[Paired mapping recording](../analysis/README.md#compare-the-two-posture-mappings-on-one-recording)

For the optional depth check, also mark forward and lateral leans at
the low and high setup levels. Verify the setup anchors and the intended
level during each lean from the independent references. In later
blocks, assess low and high errors separately and include leans of
different sizes and in directions held out of the depth captures.
[Low and high posture checks](../analysis/README.md#check-posture-correction-at-low-and-high-levels)

### Same-site remount check

For a separate same-site remount comparison, keep Vernier and airflow
running on the same recorded clock before and after refitting the H10.
Mark neutral, forward and sideways poses and comfortable high and low
holds in both blocks. Use neutral and forward to recover the original
Polar coordinates and reserve sideways for the independent check of the
fit. Keep the original gain and rest throughout this comparison. Hide
feedback during the remount check. Review the holds using the independent
references and compare the qualified
settled Polar heights and depth against Vernier. Record the emitted and
displayed waveforms in the wearer-directed trials for an observation of
control while viewing feedback. [Guided recording and remount scorer](../analysis/README.md#qualify-a-recorded-polar-remount)

### Matched posture and depth check

In the wearer-directed development block, pair a deliberate change in chest
level at stable posture with a small controlled repositioning while the
wearer aims to maintain the same chest level. Use the existing comfortable
hold procedure. Include opposite directions and both lower and higher
starting levels when available. Choose the order before recording. Keep
the display assignment, Polar setup, placement and scale fixed across the
pair. Record any refit or recalibration as a separate block. Mark each
instruction and the paired condition on the common recording clock.

Record an independent torso or strap orientation observation on that
clock. Review actual movement using that observation, Vernier and airflow
while blinded to the measured and displayed Polar levels. Keep all
scheduled attempts in the report. Record mixed movements and missing
coverage separately when the references cannot verify the intended
contrast. Compare similar apparent Polar step sizes as an exploratory
analysis, using the [pilot matching procedure](../analysis/README.md#match-apparent-polar-steps-against-vernier).
For the depth change, report direction, gain and the retained height on
the subsequent plateau. For the posture-only control, report peak and
settled false movement against the measured Vernier level. Score the
recorded Polar signal and the actual display separately. The independent
observations provide scoring evidence and stay outside the Polar tracker.
Use the [matched marker, blinded review and scoring procedure](../analysis/README.md#record-and-score-a-matched-posture-and-depth-pair)
to link the two attempts by ID and record independent two-axis posture on
the same clock. Qualify the posture gap, stable-angle and moved-angle
thresholds with the actual instruments before scoring.

Add a combined depth-and-posture attempt to test whether a deliberate
breath change remains visible during the lean. Schedule it under the same
comparison ID. Match starting levels, the signed two-axis posture change
and the signed Vernier depth change to the isolated observations. Review
airflow for a deliberate breath during the combined attempt. Report the
raw gain, direction and settled height against Vernier. Also subtract the
posture-only step from each source before comparing how much of the
deliberate change remains. Compare the resulting step error to the
depth-only step error. Keep unmatched, unreviewed and unavailable
attempts in the accounting. Use the separate airflow-verified hold scoring
for claims about four uninterrupted seconds.

### Posture return check

In the wearer-directed development block, start from the calibrated
feedback posture and record separate comfortable high and low four-second
holds. Ask the wearer to breathe normally, make a small repositioning and
return to the starting posture, then record separate high and low holds again.
Keep the same Polar setup and display assignment throughout. Verify the
excursion and the returned posture from the independent angle stream.
The reviewer uses Vernier and airflow to verify separately matched held
levels while blinded to Polar. Score absolute height, steadiness and the
recovery of high-to-low separation on the emitted and displayed outputs.
[Return marker, review and scoring procedure](../analysis/README.md#score-holds-after-returning-to-the-starting-posture)

For the lower-chest tilt comparison, derive the angular allowance
from each wearer's frozen Polar setup span. Reserve part of it for
the independent reference's measured relative-angle error. Use the
[fixture procedure](../analysis/README.md#qualify-the-independent-angle-reference-for-lower-chest-holds)
to document coverage and determine which return attempts the angle
reference can resolve.

### Marked height check

For the exploratory lower-chest comparison, mark a low, high and
second low after initial setup, and repeat those marks before later
high and low test holds. The original operator end times determine
the Polar capture windows. Use blinded review of Vernier, posture
and airflow to verify the capture and test windows independently.
Compare the currently emitted signal and actual display with the
replay of fixed last-low and whole-cycle offsets. Keep explicitly
altered and unconfirmed calibration breaths in the accounting.
Replay of the original feedback estimates signal fidelity. Evaluate
voluntary control while the wearer sees each assigned display.
Use the [opt-in live mode](../analysis/README.md#show-the-marked-height-correction-during-live-feedback)
for the corrected blocks and record the per-emission marker and offset stream.
Run the [corrected-feedback preflight](../analysis/README.md#check-the-corrected-feedback-path-before-recording-a-wearer)
with the actual tracker and display files before recording.
[Marker sequence and scoring command](../analysis/README.md#score-a-marked-height-check-before-later-holds)

After both test holds, mark the beginning and end of an uncued
breathing interval inside the same block so the assigned feedback
stays active. Let the wearer choose their pace and depth. Prefer
[preassigned block pairs in one recording](../analysis/README.md#compare-both-height-check-feedback-modes-in-one-recording)
with one Polar calibration, strap placement and display scale. Use
opposing block orders across pairs or wearers, with time to breathe
normally between blocks. For separate recordings, use matching block
names and consistent display settings. Use the same scoring limits
for both assignments. Retain assigned corrections that produced zero
change and planned blocks without usable data. Score actual display
frames, the emitted signal and the unadjusted comparison.
For each marked high and low hold, compare the first and fourth
seconds against Vernier on the original clock. Report the signed
high-to-low range gain in each second when both holds have coverage
and Vernier separates the levels. Keep clipping and incomplete
output windows visible in the report.
[Free-breathing and paired scoring procedure](../analysis/README.md#compare-the-original-and-corrected-live-feedback-takes)

### Wearer-directed scoring

Evaluate signed Pearson correlation and phase locking against the original
Vernier time base. Report gains and level errors separately for rises and
falls, large and small movements, and both recorded and displayed levels.
At each confirmed hold, report absolute level error, drift and false
movement after settling, then measure response delay on release. Count
missed or reversed movements and unavailable output in the control results.
For holds lasting at least four seconds, compare the first and fourth
seconds separately against Vernier with the original emission and display
times. Require continuous coverage when computing each window's 95th
percentile absolute height error.
Compare each wearer’s outcomes across posture and refit conditions.
Use airflow for claims about whether a physiological hold occurred.
Freeze the largest allowable gap from the qualified airflow acquisition
before scoring. For each airflow-verified interval, retain the finite
sample count and the largest gap, including the gaps at both boundaries.
Intervals with insufficient airflow coverage can be described as belt
observations with unverified airflow.
Review sustained force and airflow disagreements with the existing
[known-load reference check](../analysis/README.md#check-the-vernier-force-reference-before-scoring-holds)
and acquisition notes while blinded to Polar. The
[optical reference audit](../analysis/README.md#check-the-optical-archives-strain-reference)
shows why flat belt force alone offers weak evidence of a stable chest
level. Apply the prespecified reference exclusions above and report
other disagreements alongside the scores.
Record before the first setup mark. Export the independently scaled
Vernier, emitted Polar and actual display observations from one LabRecorder
XDF on the qualified shared clock. Score one recording with the documented
samples and events format. Use the export audit to verify that the
blinded review and feedback samples came from the same XDF. Preserve
rejected opportunities in the report. Use transition marks for hold release.
Keep a cyclic window open across a freely chosen pace change so both
neighboring breaths can be compared on the recorded clock. Report the
change in cycle length and timing at each matched turn along with median
pace. [Free-pace scoring](../analysis/README.md#score-changes-in-uncued-pace)
[Operator markers and independent reference review](../analysis/README.md#record-and-review-wearer-control-events)
[Synchronized XDF export](../analysis/README.md#prepare-a-wearer-control-xdf-for-scoring)
[Wearer-control scoring](../analysis/README.md#score-a-wearer-directed-recording)

## Documentation and release

Archive the finalized form, this protocol version, scheduled tasks, marker and channel dictionaries, environment lock, release checklist, and model freeze receipt. Report departures with reasons and timing. Share code and a schema and consider an anonymized, approved paired export. Publication and data release depend on the study's existing consent and repository review. The [current inventory](../docs/pilot-data.csv) describes the publicly cataloged pilot data. The prospective protocol remains a draft until the team approves it and completes registration.
