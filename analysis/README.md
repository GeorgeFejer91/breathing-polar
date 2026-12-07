# Reconstructed pilot feedback dataset

The two Respyra pilot recordings predate the [MPI live comparison patch](../experiment/mpi-feedback-comparison.patch). This offline replay estimates the three feedback channels the patch would have produced during their tracking trials. It uses the four relevant streams and clock offsets from the local [XDF CSV exports](convert_xdf_to_csv.py).

From the repository root, regenerate the CSV and its provenance manifest with:

```powershell
uv run analysis/reconstruct_pilot_feedback.py
```

The outputs are `data/reconstructed-feedback/pilot-feedback-reconstructed.csv` and `data/reconstructed-feedback/reconstruction.json`. The CSV has one row per recorded target emission within a tracking interval. Rows carry an explicit `pilot_offline_reconstruction` label and recording IDs that identify files. The manifest gives per-recording frame counts, calibration diagnostics, and SHA-256 checksums for the CSV and patch.

| Columns | Meaning |
| --- | --- |
| `recording_id`, `trial_number`, `condition`, `feedback_gain`, `tracking_frame_index` | Recording, trial marker context, visual gain, and within-trial row index |
| `recording_time_s`, `trial_time_s` | Corrected target timestamp relative to session start and tracking start |
| `target_force_n`, `vernier_force_n` | Recorded target force and most recent available belt sample in newtons |
| `vernier_sample_age_s`, `polar_packet_age_s` | Difference between the frame and the belt sample or inferred Polar packet end used in the replay |
| `vernier_feedback` | Belt trace height after the recorded gain and calibration-based display scaling |
| `polar_chest_pca_feedback` | Polar trace height from the causal 0.18 s exponential smoother projected onto the calibration PCA axis |
| `polar_chest_dt_feedback` | Polar trace height from the trailing 0.2 s mean minus the trailing 200 s mean, using the same PCA axis |

The three feedback values represent fractions of the display range, from 0 to 1. Both Polar traces use the belt calibration to choose polarity, their own percentile display ranges, and the recorded trial gain. `NaN` represents an unavailable value. The Polar replay applies a one-second freshness cutoff to inferred packet ends. The Vernier trace holds its latest sample as the live loop does, and the sample-age column makes stale values visible for analysis.

## Reconstruction choices

- Fit a linear correction from each stream's recorded LSL clock offsets. Use the target emission near the start of each tracking loop as its time anchor. The live comparison timestamps come after the display flip. The pilot files preserve neither those flip timestamps nor the inlet arrival times.
- Apply the Polar filters in stored sample order. The recorded timestamps overlap at packet boundaries. Both pilots support 36-sample groups with regular within-packet spacing and increasing end times. Use each group's last timestamp as its availability estimate, and use only earlier or simultaneous packets when evaluating a frame. Initialize the filters at the start of the recorded Polar stream.
- Reconstruct the active calibration interval from the marked phase. The phase includes operator prompts. Test 15-second windows starting at belt samples and retain those whose percentile-derived center and scaled amplitude match the accepted marker at its recorded precision. Use the middle candidate, taking the earlier middle one for an even count. The exact interval is ambiguous. Use one Polar snapshot per belt sample within that window as an approximation of the live calibration pairs.

Use this dataset to design the analysis, exercise the import and scoring workflow, and document pilot processing in the preregistration. It contains both existing pilot recordings. Confirmatory validation and hardware-to-display timing estimates require separately recorded data. No model was fit to the tracking trials to construct these channels.

## Exploratory waveform and phase validation

The [pilot comparison plan](pilot-validation-plan.md) describes a separate analysis that trains and compares causal estimators in forward trial blocks and across the two recordings. The final run also includes a labeled exploratory refinement using shorter detrending and a cue-plus-Polar comparison. Regenerate the local model tables, phase confusion counts, plots and run manifest from the raw exports and replay with `uv run analysis/validate_pilot_breathing.py`. The outputs and the pilot report are under `data/pilot-validation/`. The [prospective protocol](../preregistration/respyra-h10-validation.md) uses different participants and independent airflow reference labels for physiological phase.

### Tilt-only sensitivity check

Run `uv run analysis/validate_pilot_tilt.py` to write `data/pilot-validation/tilt-sensitivity.csv`. The check smooths and normalizes the accelerometer vector, finds the dominant direction of change perpendicular to the mean gravity estimate, and calculates a signed angle with `atan2`. It learns orientation, polarity and display scale only during the initial calibration. It compares a fixed reference and a trailing 20-second circular reference with both ChestDT filters, using the same pilot grid, belt waveform and phase labels. Pitch and roll estimates from acceleration alone assume that gravity dominates the observed vector. Linear acceleration and whole-torso rotations can still contaminate the estimate. The paced pilot trials do not provide a labeled motion-artifact test. [Inclination sensing](https://www.analog.com/en/resources/app-notes/an-1057.html) · [Respiratory motion and movement detection](https://www.research.ed.ac.uk/en/publications/respiratory-rate-and-flow-waveform-estimation-from-tri-axial-acce/)

### Real-time signal-processing benchmark

Run `uv run analysis/benchmark_polar_processing.py` for the [causal filter comparison](polar-processing-plan.md). The exploratory benchmark uses the initial paired calibration, only current and past Polar measurements during tracking, and the same Vernier waveform and direction labels as the pilot comparison. It compares waveform RMSE, correlation and concordance, plus binary expansion/contraction performance. The paired calibration-only FIR, cross-recording transfer and forward-within-recording results answer different deployment questions. Output tables and a waveform overlay for trial 29 of both recordings are written to `data/pilot-processing/`.

## Vernier and Polar Stream Mini waveform overlay

Run `uv run analysis/build_breathing_benchmark.py` with Cargo installed and the adjacent `polar-stream-mini` checkout available. Use `--polar-repo` for a different checkout location. The generator runs the Polar Stream Mini metric engine used for the guide previews on the recorded ACC. Open `data/breathing-benchmark/breathing-overlay.html` locally, select a tracking trial, and click the legend entries to compare any of the five waveform modes with Vernier. The directory also includes the first trial as a static PNG, `paired-breathing.csv`, and `benchmark.json` with the engine revision, scaling parameters and CSV checksum.

The CSV has 28,814 rows across 72 tracking trials. Each row contains an original Vernier measurement in newtons, its tracking time and condition, the latest available Polar packet's index, corrected end time, age and final X/Y/Z sample in milligravity units, five native waveform outputs, their validity or quality indicators, and display columns ending in `_scaled`. The same Polar packet can pair with several Vernier samples. The join uses a linear correction from the XDF clock offsets and an inferred packet endpoint up to one second before the belt sample. It uses no waveform-based time shift. The filters run on nominal 100 Hz sample order because the recorded timestamps overlap across packet boundaries. Physical device and transport delays remain uncertain.

For the overlay, the Vernier trace uses the initial Respyra calibration. Polar waveforms use their own 5th–95th percentile ranges from the inferred calibration window with the same 20% padding at each edge. Signed Polar waveforms are oriented against the belt during calibration, with no trial-specific rescaling or feedback gain. The rectified mode preserves its unsigned signal shape. ADR PCA relative amplitude retains its native 0–1 scale and stays at zero throughout the first recording's tracking trials. Invalid mode outputs are blank in the display columns. The CSV retains diagnostic values and flags in the corresponding native columns. The comparison uses belt tension as a reference for breathing movement.

## Condition-ordered pilot segments

Run `uv run analysis/export_condition_ordered.py` after building the paired benchmark above. The three CSVs in `data/condition-ordered/` use the same order within each recording. The color-cue conditions are Normal, Deep, and Shallow, followed by the same three gains with a gray dot. Each condition has six repeats, ordered by when they occurred in that recording. `reordered_trial` runs from 1 to 36 within each recording. `trial_number` and `original_block` preserve the exposure order. The pair `recording_id` and `reordered_trial` links the three CSVs.

- `trial-index.csv` lists 72 tracking windows, their position in both orders, and the sample count for each sensor.
- `paired-breathing.csv` keeps all 28,814 original belt rows and their paired Polar packet, acceleration, waveform and validity fields. It adds the ordering columns without transforming the existing values.
- `polar-acceleration.csv` keeps 292,390 native-rate X/Y/Z samples with corrected timestamps inside the marked tracking windows. It preserves acquisition order within each trial. The exported Polar timestamps can overlap at packet boundaries, so use `polar_sample_index` for acquisition order.

Time starts at zero at each `tracking_start` marker, with samples selected from the start inclusive to the end exclusive. These are individually timed trials on their original within-trial clocks. The common order lets you compare the same condition and repeat, while the original order fields retain when each exposure happened.

## Browser trial replay

Run `python analysis/export_trial_replay.py` after the MPI feedback reconstruction and condition-ordered export. Open `data/replay/respyra-original-replay.json` or the 20 Hz `respyra-pilot-replay.json` export with the browser's file picker. The native export keeps each target timestamp to the nearest millisecond, the original tracking boundaries and gaps, four normalized display positions, and the reconstructed target hue. The cue uses the MPI graded error function and the inferred latest Vernier sample. Gray-dot trials use a constant gray target. Exact display flips and sensor-arrival timing remain unobserved by the recording.

Press **Play** to run all 36 matched trials on one 24-minute timeline. Each repetition plays the six conditions once, with 40 seconds per condition. Use the slider to seek anywhere in the sequence, or click a condition beneath it to jump within the current repetition. Select Pilot 1, Pilot 2, or Average to compare recordings at the same point in a matched trial. The average requires a current value from both pilots.

In the published replay, **Belt waveform comparison** controls both the five-second preview beside the avatar and the full 40-second plot. The Vernier belt and Polar ranks 1–6 start selected. Open **Ranks 7–16** for the rest of the shortlist. **Restore participant view** returns to the target and the gain-adjusted Vernier feedback seen during the trial. [Open the published trial replay](https://georgefejer91.github.io/breathing-polar/).

## Central waveform reference CSV

Run `uv run analysis/export_waveform_reference.py` after generating
**data/breathing-benchmark/paired-breathing.csv** with the overlay benchmark.
The export writes **data/waveform-reference.csv**. Run `git lfs pull` to fetch
the committed CSV. It includes both complete XDF CSV exports with the original LSL
timestamps, sample values, clock offsets, and metadata. Reassemble each
recording's metadata by joining its `metadata_json_chunk` fields in source
sample index order. The stream and sample
indices identify each original row within its recording.

Filter to **row_type = plot** for one row per measured Vernier sample during
tracking. Use **trial_time_s** on the horizontal axis and select the recording,
condition, and condition repeat. **vernier_force_n** preserves the measured
force. **vernier_calibrated** expresses the same observation on the unclipped
calibration scale used by the **wave_** estimates. Each trial also has a
**row_type = trial** record with the original trial and block, condition
order, repeat, gain, cue, and tracking boundaries.

The eight **wave_** columns reuse the pilot benchmark's ChestPCA, 200-second
and 20-second ChestDT, bandpass PCA, bandpassed signed tilt, rolling PCA,
recursive tangent PCA, and short-calibration FIR. They use the initial paired
calibration for scale, direction, or fitting where required. During tracking,
their inputs are Polar acceleration only. Each estimate comes from the
latest available 10 Hz reconstruction at or before the exact belt
timestamp. **wave_source_recording_time_s**, **wave_age_s**, and **wave_valid**
record the alignment. The **adr_** columns preserve the five existing Polar
Stream Mini mode outputs, normalized variants, and quality fields from the
prior packet-paired benchmark. All these waveform comparisons are exploratory.

The **phan_** fields use Polar acceleration alone. The adaptation runs in
native sample order over each full recording. It uses 0.2-second and 200-second
means, absolute axis differences, Phan's threshold update scaled to the
recorded rate, the detection buffer, and a 60-second event count. The native
**polar_acc** rows preserve individual event flags and their inferred packet
availability time. Plot rows carry the latest available detector state and the
number of newly available events since the previous belt row in the trial.
**phan_baseline_ready** marks when the long average is full. **polar_packet_gap**
marks packet intervals longer than twice the nominal batch duration.
**polar_packet_age_s** identifies stale data, and comparisons leave estimates
blank when the pairing is unavailable. The detector's unsigned score measures
movement magnitude. The belt measures breathing-related tension, and device
and transport latency are unmeasured. [Phan's Unity source](https://github.com/lynphan/Mobile-Phone-Breathing-Detection/blob/36508a29dc1f84e19af6a6517c093ca14ba81b62/BreathingDetection/Assets/MobilePhoneBreathingDetection.cs)

## Polar-only biofeedback benchmark

Run `uv run analysis/benchmark_polar_only.py` from the main checkout. From
an isolated worktree, pass `--data path/to/the/main/checkout/data`. Inputs are
the existing XDF CSV exports and reconstruction manifest. The default output
is the `data/polar-only-tracking/` directory. It contains the
exploratory leaderboard, opposite-recording selection and scoring, fitted
donor coefficients, cold-start and simulation checks, and input and output
hashes. Only the aggregate [study methods report](../docs/polar-tracking/index.md)
is published.

The candidate waveform functions take current/past Polar packet snapshots and
optional completed setup parameters. Candidate selection and scoring are
offline. The paired baselines, score reference, and donor ridge response use
Vernier offline. The paced setup uses the first 10, 20, or 30 seconds of the
first recorded tracking trial. The first trial stays out of the main score for
every regime. Uncued setup uses a centered 5-, 10-, 15-, or 30-second window
inside the recorded range-calibration markers, with no belt or cue values.
There are 35 main trials per recording and all six conditions remain represented.

Compute each trial's signed correlation at the unmodified timestamps and
balanced accuracy of belt expansion and contraction. Use a 0.5 s backward
difference for the predicted direction and count unavailable directions as
errors on eligible samples. Summarize with trial medians per condition, the
mean across conditions, and equal recording weights. Select by the average of
signed correlation and direction accuracy mapped to the same −1 to +1 scale.
Use RMSE to choose between equal shape/direction scores. Estimate timing
separately by searching ±2 s on the longest common contiguous run and report
the boundary-hit frequency. The sign-insensitive correlation is diagnostic.
The two recordings are the units for transfer, so the results are descriptive
and carry no trial-as-independent population confidence interval.

The approach screens fixed axes, magnitude, detrending, bandpass, recursive and
rolling PCA, gain adaptation, a bank of demodulators, slope compensation,
polynomial extrapolation, and linear models with short sample histories.
The no-setup and paced finalists are an exploratory shortlist for prospective
evaluation with measured hardware timing and a separate reference.

## Polar-only direction and false reversal benchmark

Run `uv run analysis/benchmark_polar_direction.py` after reconstructing the
pilot exports. An isolated worktree can pass `--data path/to/the/main/checkout/data`.
The default output under `data/polar-only-direction/` contains the
configuration scores, per-pilot comparisons, simulation and hashes. The
[aggregate direction report](../docs/polar-tracking/direction/index.md)
gives the winners and their complete causal settings.

Use the first trial only as a proxy for a 10-, 20-, or 30-second paced setup.
Compare fixed mounting with negative-X polarity from the previous study,
and record separate results for both recordings. Reuse the Polar-clock grid,
packets, and reference labels from the waveform benchmark. Compare raw slopes,
trailing mean and median preprocessing, and sliding linear regression slopes
with relative deadbands, consecutive evidence, minimum time between switches,
and returning to unknown after sustained weak evidence. The direction logic
only sees the Polar waveform after setup. It resumes after fresh evidence
following an unavailable sample.

Score all 70 later trials against retrospective Vernier belt expansion and
contraction labels. Unknown predictions count as errors on these samples.
Match turns one-to-one and in the same direction within two seconds. Use the
midpoint between sustained opposite-direction belt runs as the reference turn.
Count short reversals and unmatched predictions separately. Average trial
medians for sample classification and pooled-event metrics within each
condition, then weight conditions and recordings equally. Rank by the mean
of balanced accuracy and turn F1. Break ties with fewer unmatched turns and
smaller absolute offset. Report a one-second tolerance sensitivity check.

Rescore the previous 0.5-second slope on the same Polar waveforms and the
paired FIR on the same held-out trials. Also compare the earlier paired
logistic FIR on common forward windows (trials 13–36 per recording), with its
original preceding blocks as training data. The old logistic comparison uses
earlier Vernier labels from the same session and should be read in that context.
The best fixed recipe across both pilots is exploratory. Opposite-recording
selection shows how tuning settings transfer in these two recordings. Show
the effect of deliberately reversing the signed waveform separately from
transient jitter. Simulated jitter comparisons are engineering checks.

## Polar direction refinement

Run `uv run analysis/benchmark_polar_refinement.py` from the main checkout.
An isolated worktree can pass `--data path/to/the/main/checkout/data`.
The default output under `data/polar-direction-refinement/` records
the configuration scores, finalist and baseline summaries, and input and
output hashes. Keep the aggregate [refinement report](../docs/polar-tracking/direction/refinement/index.md)
with the deployed methods.

The script reproduces the previously published guarded detectors on the same
70 held-out-from-setup pilot trials. It tests short-history polynomial and
dual-slope derivatives, a bounded position/velocity observer, broad
oscillator estimates, oriented signal blends, and several switch guards.
Rank qualifying candidates primarily by turn F1 within one second, with
separate limits on two-second turn F1, pointwise direction accuracy, short
false switches, unmatched turns and coverage. Evaluate fixed candidates
descriptively across the two recordings and use opposite-recording selection
as a transfer check. The separate simulation checks quiet holds, changing
rates, noise pulses and missing data with the same input for the incumbent
and selected decision rule.

To reproduce the published balanced shortlist, group the CSV by regime,
source, method and guard, then average the two pilot rows for each group.
Apply the initial eligibility limits from the report and require direction
accuracy, two-second F1, unmatched turns, short flip-backs and typical
turn offset to match or improve on the pooled incumbent. Use the same
weighted ranking over this narrower set.

## Polar turn recovery benchmark

Run `uv run analysis/benchmark_polar_recovery.py` from the main checkout.
An isolated worktree can pass `--data path/to/the/main/checkout/data`.
The default output under `data/polar-direction-recovery/` contains
the configuration scores, exact incumbent replays, finalists, opposite
recording tests, simulations and input and code hashes. See the [turn recovery
report](../docs/polar-tracking/direction/recovery/index.md) for the comparison
and runtime settings.

The benchmark retains the previous Vernier labels and timing agreement
definitions. It compares causal 10 Hz slopes with slopes fitted to distinct
completed Polar packets, and tries a smaller set of rules covering current
thresholds, accumulating opposite evidence, withdrawal from a recent
extremum, switch lockouts and unknown output during quiet or stale data.
It screens for better two-second recall while capping deterioration in
pointwise accuracy, timing, unmatched turns, brief switches and coverage.
The fixed selection uses both pilots. Selection on the opposite pilot and
the simulated gap and hold tests remain separate evidence.

Run the same script with `--adaptive-duration` and `--consensus` to
reproduce the focused follow-ups. These write to the
`data/polar-direction-duration/` and `data/polar-direction-consensus/`
directories. The published paced recommendation is the vote that qualified
on both pilots separately. The no-setup recommendation is the pooled
duration-aware alternative. Its sensitivity gains come with additional
unmatched turns and weaker accuracy and transfer.

## Reproduce the paced waveform correlation search

Run `uv run analysis/benchmark_polar_correlation.py` from the repository root.
The benchmark reads the four published replay projections in `docs/replay/`.
It writes the aggregate report and per-trial score arrays to
[`data/polar-correlation/`](../data/polar-correlation/). The report includes
SHA-256 hashes of the inputs. The site uses the aggregate summary at
`docs/polar-tracking/correlation/scores.json`.
[Study design, splits and results](../docs/polar-tracking/correlation/index.md)

For the [streaming reference implementation](polar_paced_tracker.py), feed
`PolarTiltViews.fit_uncued` a 300-row, 10 Hz XYZ grid in g. Each row is the
mean of the last 12 native samples of the latest available 36-sample H10
packet. Start the fixed 10 Hz clock at a fresh packet. During the paced setup,
display `paced_setup_cue(elapsed_s)` and collect 200 consecutive outputs of
`views.step(latest_packet_mg, packet_age_s)`. Call
`readout.fit_paced(levels, first_tick_s=offset)`, where the offset is the
first grid tick's time after cue onset (0–0.1 s). The tracker generates the
setup cue from its own clock. On every subsequent tick,
use `readout.step(views.step(latest_packet_mg, packet_age_s))`. Feed a missing
or stale packet on missed ticks to propagate gaps. Continue updating the tilt
views between trials and call `readout.reset()` at each trial start. The
default readout enables the motion guard. Set `rate_fallback=True` to test
the optional off-rate pathway. The output is a relative display level.

## Voluntary control benchmark

Run `uv run analysis/benchmark_volitional_feedback.py` from the repository
root. The script prints aggregate pilot and engineering simulation results.
It reads acceleration from the synchronized XDF exports in `data/xdf-csv/`
and uses the released replay clock and Vernier observations to preserve the
same scoring windows. The [project goal](../for-ai/PROJECT.md#bio-responsiveness-with-vernier-as-the-primary-reference)
defines the waveform and live feedback acceptance criteria.

**Plain language.** These first alternatives turn the Polar strap’s angle
directly into a display level. A short Polar-only setup fixes the direction
and scale. Some versions also fix the center just before each trial, then
keep it steady throughout tracking. Larger movements can produce values
outside the original range. Vernier determines how closely each estimate
reproduces waveform timing and how far the person actually moved the belt.

**Technical calculation.** At 10 Hz, use the mean acceleration from the last
120 ms of the latest available Polar packet. Allow an age of up to 750 ms.
Use signed unit gravity projection or an angle in the plane spanned by the
setup gravity vector and the selected breathing direction. Test negative X,
setup PCA signed toward negative X, and an axis estimated from Polar
motion during the first 20 s of the original paced task with a clock-derived
setup sinusoid. Test 10, 15, and 30 s windows centered in the range-calibration
phase by its markers. Use each Polar projection’s 5th–95th percentile width,
with 20% headroom on either side. Test 0, 0.2 and 0.5 s of exponential
smoothing, with or without a 0.4 s slope lead. Test a fixed center and a center
reset to the median of the five seconds before the trial. Tracking holds the
scale and center constant. A missing packet interval remains missing.

Settle on settings using the 46 post-setup trials from repetitions 1–4 and
score repetitions 5–6 (24 trials). Report signed Pearson r and PLV against
Vernier at the original alignment. For amplitude, take the difference
between each signal’s 95th and 5th percentiles within each trial. Compare
the Polar-to-Vernier excursion ratio, signed upper and lower level errors,
and level RMSE before display clipping or trial gain. Compute per-condition
medians within pilot, then give pilots and conditions equal weight. The
development split selects separate correlation and level-error leaders.

| Candidate on the 24 reserved trials | Vernier r | Vernier PLV | Excursion ratio | Level RMSE |
| --- | ---: | ---: | ---: | ---: |
| Guarded harmonic tracker | 0.860 | 0.969 | 0.533 | 0.191 |
| Earlier 10 s paced tilt | 0.615 | 0.839 | 0.646 | 0.238 |
| Direct tilt selected for correlation | 0.470 | 0.888 | 1.334 | 1.289 |
| Direct tilt selected for level error | 0.454 | 0.891 | 0.515 | 0.312 |

The direct correlation leader produced a wide excursion with the whole
trace shifted high. Its signed upper and lower errors were +1.357 and
+1.039 in normalized display units. A pretrial center reduced the level
error for the direct level-error leader, with a much smaller excursion.
These results show why both level errors and excursion ratio matter.

The independent engineering simulation fixes the plane and scale from two
known Polar angles and drives a noisily measured rotation through 4-second
inhale, hold, exhale and hold, followed by faster, shallower cycles and
longer, deeper holds. With 2 mg of sensor noise and 0.2 s smoothing, the
prototype passed through held levels of 1.142 and −0.108 in normalized units.
The estimated high hold drifted by 0.010 between two late measurement
windows. This establishes that the computation can preserve steady and
over-range inputs. Posture and strap changes are absent from this simulation.
The human pilots contain a single paced rate. Voluntary feedback and
long holds require new paired recordings.

**Sources.** [Direct tilt and scoring implementation](benchmark_volitional_feedback.py) ·
[Pilot waveform scoring](benchmark_feedback_agreement.py) ·
[Paced harmonic comparison](../docs/polar-tracking/correlation/index.md)

### Posture correction and breath-by-breath level scoring

Run `uv run analysis/benchmark_volitional_posture.py`. This evaluates 162
variants on the same 46 development and 24 reserved pilot trials. It also
simulates repeated prior postures and a lean during a prolonged high hold.
The reserved repetitions come from the same two participants as development.
This result is exploratory.

**Plain language.** Estimate the main breathing tilt during Polar-only setup
and track both that direction and the tilt sideways to it. Observations from
before the trials help estimate how much sideways motion also changes the
breathing direction. Subtract that estimated contribution to reduce the
effect of leaning. A separate correction from recent changes can move the
estimate earlier or later as the wearer moves. Steady Polar input removes
the recent-change correction and preserves the direct measured level.

**Technical calculation.** At 10 Hz, apply a 0.12, 0.35, or 0.65 s
exponential smoother to the most recent available Polar acceleration and
normalize the vector. Use mean gravity from 30 s of the marked setup. The
20 s clock cue provides the direction and sign of breathing tilt only during
setup. Project into the tangent plane along that direction and its
orthogonal lateral axis. A fixed span is 1.4 times the 5th–95th percentile
width along the breathing axis during setup. In each trial, use either
the setup median or the preceding five-second Polar median as center.

The lateral coefficient is the negative longitudinal–lateral pose covariance
divided by the lateral variance plus 0.03 or 0.20 times the covariance trace.
Estimate these covariances from the medians of available five-second
pretrial intervals, including the current trial's preceding interval.
The setup-fitted history correction draws on differences between the
current sample and samples 0.4, 0.8, 1.2, 1.6 and 2.0 s earlier along both
axes. Ridge penalties are 0.03 or 0.15 times the training Gram trace.
Use a fixed gain of 0.8, 1.0, or 1.4 and include variants of each correction
set to zero. Tracking keeps the same coefficients and center throughout a
trial. After two seconds of constant tilt, all finite-history differences
are zero apart from smoothing settling and sensor noise.

**Breath-by-breath scoring.** Smooth the Vernier reference only for turn
detection with Gaussian standard deviation 150 ms. Retain peaks and
troughs with 1.5 s minimum within-type separation and prominence at least
10% of the reference's 5th–95th percentile width. At those exact times,
compare unclipped Polar and measured belt levels at the original alignment.
Pair a peak with its preceding trough if the belt excursion meets the
same 10% threshold. Breath depth is the signed Polar excursion between
the two measured turn times divided by the belt excursion. Aggregate by
pilot and condition as in the direct-tilt benchmark.

| Candidate on the 24 reserved trials | Vernier r | PLV | Level RMSE | Upper MAE | Lower MAE | Depth at belt turns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier direct tilt, lowest level error | 0.454 | 0.891 | 0.312 | 0.289 | 0.337 | 30% |
| Posture and history correction, lowest level error | 0.669 | 0.906 | 0.291 | 0.244 | 0.363 | 40% |
| Same settings, lateral correction disabled | 0.640 | 0.910 | 0.302 | 0.252 | 0.344 | 43% |
| Same settings, history correction disabled | 0.494 | 0.916 | 0.315 | 0.276 | 0.389 | 32% |
| Guarded harmonic tracker | 0.860 | 0.969 | 0.191 | 0.261 | 0.273 | 45% |

Upper and lower MAE are absolute errors in normalized display units. Disabling
the history correction removed more of the correlation gain than disabling
the lateral correction. The full method improved upper levels and increased
lower-level error relative to earlier direct tilt. For the separate setting
selected with equal ranks on correlation, phase locking and extrema, results
were r = 0.662, PLV = 0.855, and a 0.495 depth ratio at Vernier turns.

In the constructed oblique-lean case, the late shift during a high hold
dropped from 0.547 to 0.0003 display units with lateral correction.
The estimate reached 1.293 and −0.198 in the deep holds. When simulated
leaning and breathing were in the same direction, both methods shifted by
about 0.62 during the high hold. These are engineering scenarios using one
noise realization. Confirm separability and actual volitional control with
measured high and low holds and voluntary pace changes in new recordings.

**Sources.** [Posture correction implementation](benchmark_volitional_posture.py) ·
[Vernier extrema scoring](benchmark_volitional_feedback.py) ·
[Chest tilt and posture effects in Schipper et al.](https://doi.org/10.1088/1361-6579/abf01f)

### Bio-responsiveness

**Plain language.** The person should be able to move the display up or down
by changing chest effort, move it farther by breathing deeper, and keep it at
a chosen level during a hold. Correlation scores waveform shape. A trace
with half the correct movement can have perfect correlation and offer only
half the control at the specified scale.

**Technical calculation.** Pair each Vernier peak or trough with the most
recent turn of the opposite type, using the same prominence, separation,
and minimum excursion as in the extrema analysis. Measure
`gain = (Polar_end − Polar_start) / (Vernier_end − Vernier_start)` at
the same two times and fixed, independently set scales. Gain above zero
means the trace moves in the correct direction. Gain near one means the
trace moves by a comparable amount. Report median gain and the share
of positive gains separately for rises and falls. The two prospective
requirements are positive, usable gain across a range of chosen levels
and a stable trace when the effort holds steady. Measure drift and absolute
level error after the allowed settling time, then measure response delay
when the wearer changes effort again. Verify both the underlying signal and
the rendered display for clipping or compression. Choose tolerances before
new data are scored.

| Candidate on 24 reserved pilot trials | Vernier r | Rise gain | Fall gain | Rises in correct direction | Falls in correct direction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guarded harmonic tracker | 0.860 | 0.450 | 0.451 | 97% | 97% |
| Direct posture tracker selected for level error | 0.669 | 0.402 | 0.420 | 95% | 97% |
| Same posture tracker with higher fixed gain | 0.669 | 0.704 | 0.736 | 95% | 97% |

Increasing the fixed gain from 0.8 to 1.4 raised the robust trial excursion
to 103% of Vernier's, while the contemporaneous rise and fall gains stayed
below one and level RMSE increased from 0.291 to 0.385. The pilot gains
describe movement during a paced task. The live test needs wearer-chosen
amplitude, timing and holds. The regression test keeps the same Polar-only
setup, then feeds different upward and downward movements and checks that
the larger movements reach farther and hold their levels after settling.

**Sources.** [Bidirectional Vernier scoring](benchmark_volitional_feedback.py) ·
[Controlled-movement regression test](test_benchmark_volitional_feedback.py)

### Cross-wearer transfer and adaptive tilt

Run `uv run analysis/benchmark_volitional_transfer.py` and
`uv run analysis/benchmark_volitional_posture.py --adaptive-axis`.

**Plain language.** The transfer test uses the belt to teach the algorithm on
one person, then gives it to the other person. The second person's setup
uses only Polar. The adaptive-tilt test adjusts the direction it listens to
as motion changes. It adds measured movements to the current level, so
changing the estimated direction alone leaves a steady level undisturbed.

**Technical calculation.** Transfer uses a signed two-axis tangent plane
from Polar-only setup and an independently determined scale. Each candidate
combines an unclipped direct level at fixed gain 0.65–2.0 with a ridge fit to
past-minus-current motion information. The differences use two lookback
sets spanning 0.2–0.8 s or 0.2–2.0 s. The first axis preserves the direct
response. Radial changes, lateral posture correction, and a donor-fitted
constant offset are optional. The receiver uses its own Polar-derived
plane, scale and pretrial center. The timing coefficients and gain come
from the donor. For each receiver, fit 384 settings on the other pilot’s
17 eligible trials from repetitions 1–3. Select on that donor’s six
repetition-4 trials by signed correlation or equal ranks for correlation,
phase locking and control. Refit on those 23 donor trials and assess only
repetitions 5–6 from the receiving pilot.

Adaptive tilt uses a trailing 0.6 s motion difference and an exponentially
weighted covariance with 3, 9 or 20 s time constants. Constrain the
principal axis to agree with the signed setup direction and blend it with
that direction based on its eigenvalue separation. Integrate the projected
increments at a fixed gain, adding an optional finite history correction
fitted during Polar-only setup. Compare 216 settings on the earlier shared
46-development and 24-reserved split. Start from the direct level at each
trial or fresh span. Axis updates do not contribute a position change for
constant input. The integrated estimate can drift when the readout axis
changes during actual movements.

| Selection and receiving data | Vernier r | PLV | Rise gain | Fall gain | Level RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Donor joint selection → Pilot 1 | 0.369 | 0.822 | 0.576 | 0.566 | 0.446 |
| Donor joint selection → Pilot 2 | 0.570 | 0.896 | 1.289 | 1.230 | 0.486 |
| Adaptive tilt selected for level error → both pilots | 0.618 | 0.917 | 0.426 | 0.443 | 0.308 |
| Fixed-axis correction selected for level error → both pilots | 0.669 | 0.906 | 0.402 | 0.420 | 0.291 |

Donor correlation-only selection reached r = 0.352 and 0.596 on Pilots 1
and 2. A controlled input to each transferred model held its value after
the longest lag elapsed. The synthetic input exercises the fitted readout
alone. In the actual pilot data, the first receiving pilot’s changes were
too small and the second pilot’s too large. A new wearer-directed recording
is needed to test scale and posture remedies. [Development recording block](../preregistration/respyra-h10-validation.md#wearer-directed-bio-responsiveness-development-block)

**Sources.** [Transfer benchmark](benchmark_volitional_transfer.py) ·
[Adaptive tilt screen](benchmark_volitional_posture.py) ·
[Causality and steady-input tests](test_benchmark_volitional_feedback.py)

### Does fast Polar motion add breathing information?

Run `uv run analysis/benchmark_volitional_transfer.py --packet-vibration`
or use the pinned dependencies listed in that script.

The chest accelerometer captures slow changes in tilt and also faster
vibrations. Previous seismocardiography research found respiratory
information in the amplitude of heart-related chest vibrations. This
screen tests whether fast motion in the H10 recordings adds useful
information. The power measurements include any source of vibration.
[Multichannel seismocardiography study](https://link.springer.com/article/10.1007/s13246-025-01657-4)

Remove the linear trend from each 36-sample packet, taper it, and measure
power in 3–8, 8–17 and 17–31 Hz on each axis. Make log power available at
the estimated packet arrival time, average it over the last second of
fresh data, and feed only past-minus-current differences to the timing
correction. Keep the receiver's Polar-only center and scale fixed. Split,
select, and score as in the transfer screen above. Each arm searches 384
settings per donor. The matched refit uses the vibration winner's settings
with the vibration columns removed. Both receiving pilots contribute 12
reserved paced trials each.

| Joint selection | Vernier r | PLV | Rise gain | Fall gain | Level RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot 1, tilt only | 0.338 | 0.817 | 0.591 | 0.580 | 0.513 |
| Pilot 1, tilt and packet vibration | 0.437 | 0.823 | 0.505 | 0.496 | 0.442 |
| Pilot 2, tilt only | 0.595 | 0.884 | 1.263 | 1.201 | 0.350 |
| Pilot 2, tilt and packet vibration | 0.610 | 0.869 | 0.914 | 0.886 | 0.264 |

The matched refit without vibration gave r = 0.312 and 0.595. Vibration
therefore added some predictive information in this comparison. It
reduced the first wearer's turn gains to about half of Vernier's and
improved the second wearer's gains toward one. Both models kept a steady
tilt level after the last lag elapsed when the vibration input was
constant. A synthetic burst during a high hold then displaced the
vibration-based readout by up to 0.090 and 0.055 of the normalized scale.
This tests sensitivity to nuisance motion at a known stationary level.
Human hold and free-pace performance remain unmeasured.

### Compare fast motion shared across Polar axes

```powershell
uv run analysis/benchmark_packet_coupling.py
uv run analysis/benchmark_packet_coupling.py --tilt-training
```

Read the native 100 Hz H10 acceleration in completed 36-sample packets.
Remove quadratic trends and taper each packet with a Hann window. Sum
the real Fourier cross products from 5–30 Hz to obtain an in-band
matrix. Average the latest one, three or five packet matrices. The three
log variances measure vibration strength. The three off-diagonal cross
products divided by the corresponding standard deviations measure how
the axes move together. Add the square of a fixed 1 mg noise floor to each variance
before taking logs or normalizing. Compare these descriptors and their
changes over two completed packet steps. Reset packet history after a
gap. Use the same packet availability, rest anchors and display gain as
the live rest-plus-gain readout.

Fit a fixed ridge correction during the two normal setup breaths only.
The standard arm uses the difference between the setup cue and the
Polar parent. The second arm uses the parent’s observed advance over
0.3 seconds, making every training target available by the end of
setup. The correction neither observes later cue or belt measurements
nor predicts from future packets during tracking. Keep the parent’s
direct contribution and use it alone when packet features are stale.
Compare penalties 0.1, 1 and 10. Run the existing 20 earlier / 24 reserved
chronological split, including matched differences across the 12
same-cue repeat pairs.

The earlier-quiet selection with cue setup reached r = 0.770 and a
rise/fall gain of 0.983/0.970. Selecting coupling alone by earlier paced
correlation gave r = 0.777 and larger overshoot. With tilt training,
the earlier paced correlation selected the combined descriptors, which
gave r = 0.778 and gains of 0.991/1.006, compared with 0.929/0.932 for
the live parent. Peak and trough errors were 0.367 and 0.323. A separate
cue-trained setting reached r = 0.788 in hindsight on the reserved
trials. The combined tilt-trained setting gave a repeat-difference
r of 0.246, versus 0.247 for the parent, and every setting passed zero
of 12 later low, quiet windows. [Matched results](../docs/polar-tracking/control/index.md#can-vibrations-shared-across-polar-axes-improve-feedback)

`uv run analysis/export_control_replay.py` exports the earlier-selected
tilt-trained calculation as `control_packet_coupling`. It uses the
Polar rest anchors and frozen gain, starts after the original setup,
and keeps unclipped heights on the shared trial clock. It also scores
all 18 recorded quiet intervals for the display’s window viewer.

### Record the vibration-corrected comparison live

Configure Polar Stream Mini for raw H10 acceleration at 100 Hz. The
correction uses complete notifications of 36 XYZ samples. Substitute the
configured OSC address and use a new session name.

```powershell
uv run analysis/polar_voluntary_tracker.py --vibration-setup --osc-acc-address /H10_ACC --osc-acc-rate 100 --feedback-mapping polar_vibration_corrected --csv .for-ai-local/session-polar.csv
uv run analysis/polar_control_display.py --source-id session-polar --csv .for-ai-local/session-display.csv
```

Follow the [rest and gain setup](#try-the-live-gain-and-marked-rest-adjustment).
The tracker learns the vibration correction during the two normal-depth
gain breaths, from how far measured tilt moves in the next 0.3 seconds
within that completed capture. The default `--feedback-mapping setup-choice`
shows live rest + gain. Selecting `polar_vibration_corrected` displays the
corrected waveform. Both selections record normal-midpoint tilt, live
rest + gain and the corrected waveform at every inference tick.

LabRecorder can capture the raw H10 stream, paired Polar output, display,
Vernier and a separate airflow reference. Use the existing
[synchronized export](#prepare-a-wearer-control-xdf-for-scoring) with the
setup and rest-action sidecars. The setup JSON records the fitted vibration
coefficients. The corrected channel is blank when the required native
features are unavailable or the rest gain is disarmed. A valid parent
reading can still appear in the comparison. The scorer excludes blocks
that cross a rest adjustment.

On the original two pilot clocks, the streaming calculation matched the
replay at equal timestamps. Synthetic software tests checked live output
selection and XDF export. The archive score was r = 0.778 on paced trials
and zero of 12 later low, quiet windows. Testing the physical tracker and
wearer-directed holds, depth and pace under this mode still requires a
new synchronized recording.

### Record either posture correction as live feedback

Use the same 100 Hz Polar Stream Mini OSC input, rest and gain setup, and
shared-clock recording as in the vibration comparison. Choose a new name
for each take and specify the display assignment before the take begins.

```powershell
uv run analysis/polar_voluntary_tracker.py --posture-correction-setup --osc-acc-address /H10_ACC --osc-acc-rate 100 --record-raw-osc --feedback-mapping polar_posture_half --csv .for-ai-local/session-polar.csv
uv run analysis/polar_control_display.py --source-id session-polar --csv .for-ai-local/session-display.csv
```

Use `polar_posture_full` for full strength or `polar_vibration_corrected`
for the comparator. All three are recorded regardless of display assignment.
Only Polar data enters the live estimator. During the completed two-breath
gain capture, use the same normalized auxiliary orientations and setup path
as in the [pilot replay](https://georgefejer91.github.io/breathing-polar/?plot=control&readout=control_packet_coupling&readout=control_posture_half&readout=control_posture_full&pilot=1&condition=normal&repeat=5#waveform-comparison).
The model applies the frozen EmoWear weights at 10 Hz. The posture
correction stays constant once smoothing settles on a steady input. It applies no
ceiling to the emitted level. A stale input clears the smoothing state,
and both posture readouts share the vibration estimate's availability. A
marked rest can update the common height anchor without changing the model.

Retain the setup JSON, the rest-action journal, and both Polar streams.
The [wearer XDF export](#prepare-a-wearer-control-xdf-for-scoring) verifies
the display assignment, shared ticks, the frozen model, and the half-strength
relation. The scorer excludes intervals crossing a rest-calibration revision.
The next wearer-directed recording still needs concurrent Vernier and
independent airflow. Use the paired posture and depth protocol to separate
voluntary chest-level changes from changes in orientation.

On both archived H10 pilots, the streaming posture state reproduced the
replayed corrections on matched available ticks within numerical tolerance.
Synthetic OSC packet and XDF fixtures verified both display assignments,
dropouts, and the exported comparisons. A local software LSL check received
nine paired ticks per assignment with exact agreement between the selected
comparison channel and the primary outlet. A prospective wearer-controlled
recording remains pending.

### Compare vibration bands and timing between axes

`uv run analysis/benchmark_vibration_bands.py` compares 112 settings
using the same gain, rest marks and 20 earlier / 24 reserved trial split.
Run the Fourier transform on each arrived native packet. Sum complex
cross products in 5–13, 13–21, 21–30, and 30–45 Hz bands. Compare
individual bands, the full original 5–30 Hz band, and concatenated
sub-band features. Use power and real, imaginary or both components of
normalized cross-axis motion. Also compare relative power using the
same axis's 5–45 Hz power as the denominator, with the existing 1 mg
floor. Average three or five contiguous packet matrices and compare
ridge penalties 0.1 and 1. Freeze the fit to the 0.3-second advance
of the measured Polar tilt within setup.

Selection on earlier data compared each setting against the published
vibration correction. The 13–21 Hz setting selected for steadiness
reached r = 0.7564 with peak/trough error of 0.331/0.309 setup spans.
Adding cross-axis phase in the full band reached r = 0.7782 versus
0.7777. All settings passed zero of 12 later low windows. The
fixed-tilt simulation repeats an actual centered packet as background
and overlays a separate 3 mg vibration on high and low holds. The
13–21 Hz model shifted by up to 0.507 spans for one pilot's fit and
0.043 for the other. The baseline experimental live mode retains its
original 5–30 Hz calculation.
[Published frequency and hold results](../docs/polar-tracking/control/index.md#do-narrower-vibration-bands-improve-the-polar-waveform)

### Compare device and gravity coordinates for Polar vibration

Run `uv run analysis/benchmark_vibration_frame.py` from the repository root.
The benchmark uses the same archived H10 packets, frozen Polar-only setup,
rest marks and Vernier reference as the frequency comparison above. Each
matrix is a covariance of the detrended, tapered native samples in the
selected frequency band. Use a frame whose vertical axis follows the
packet-mean acceleration and whose horizontal axes are perpendicular
to it and consistent with the transverse direction from setup. Also
compare sorting the three covariance eigenvalues before averaging
across packets. The three strengths survive any rigid rotation of the
packet. This variant omits the directions and signs of shared vibration.

The 72 settings compare three representations, the 5–30 and 13–21 Hz
bands, one, three or five contiguous packets, the current descriptor
or its previous-packet difference, and ridge penalties 0.1 and 1.
Estimate timing coefficients from the next three samples of Polar tilt
within the completed 20 s setup. A difference starts at zero after a
gap and contributes zero if the descriptor stays constant. Selection
uses the 20 chronological development trials and earlier quiet windows.
Score later trials and rests using the established fixed Vernier scale.

The published device-axis control reached r = 0.7777 and the matched
gravity-frame correction reached 0.7731 on 24 reserved trials. Selecting
for development quietness yielded a rotation-invariant 5–30 Hz model with
three packets, direct descriptor and ridge 0.1. Its reserved r was 0.7649,
with phase locking of 0.9298. All 72 settings passed zero of 12 later low,
quiet windows. The matched gravity-frame correction followed five of 48
uncued complete-cycle pace changes, the same count as the device-axis
version. Peak and trough errors were 0.364 and 0.324 setup spans for
gravity coordinates, compared with 0.367 and 0.323 for device coordinates.

In simulation, rotate a fixed two-tone lab vibration and gravity together
as the sensor changes angle. Apply each pilot's fitted correction to the
known level after subtracting the correction at the simulated neutral.
Across the two fits and four held levels, the device-axis correction added
up to 0.041 spans of absolute bias during the last second of a hold.
Both alternatives reduced that isolated error below 0.001 spans.
The simulated comparison supplies ideal tilt and tests one geometric
source of error. The recorded quiet windows provide the independent
check on this source under actual sensor wear.

### Let vibration adjust the lead on measured tilt movement

Run `uv run analysis/benchmark_vibration_lead_only.py`. Read the latest
packet's tilt and the preceding packet's tilt to estimate signed velocity
on the reconstructed receipt clock. A gap above 0.75 s clears that velocity.
Fit a constant lead against the change in Polar tilt 0.3 s ahead during
the two normal setup breaths. Fit a second lead with the same six vibration
features as the additive 5–30 Hz correction. Multiply the feature design by
observed tilt velocity before ridge fitting. Freeze the fit, constrain the
lead to 0–0.45 s, and cap the adjustment at ±0.25 setup spans. An unchanged
measured tilt leaves the added term at zero. The known-level simulation
preserved the high and low levels and the 0.12-span rise during varying
vibration after the entry motion ended.

In each reserved trial, split squared level error into mutually orthogonal
parts. Remove the mean error and project the remainder onto the centered
Vernier waveform. Take its derivative using a nine-tick quadratic polynomial,
discard four edge ticks on either side, and remove the derivative's mean
and its projection on the waveform. The negative slope coefficient has units
of seconds and describes the size of the first-order lag component. Subtract
that component to obtain the residual waveform error. The sum of the four
mean-square errors matches the total for every trial. This reference-based
partition is an offline diagnostic only.

For the released vibration correction, the mean of the per-trial squared
errors was 0.1997 setup spans squared. Offset contributed 0.1351 and lag-like error
0.0054. With vibration controlling the lead, the equivalent lag fell from
0.233 to 0.192 s and waveform r fell from 0.778 to 0.756. This comparison
keeps the existing rest offsets, held-out Vernier timestamps and 12 later
quiet low windows. [Published comparison](../docs/polar-tracking/control/index.md#can-vibration-adjust-timing-while-preserving-held-height)

### Compare fixed and marked Polar height anchors

Run `uv run analysis/benchmark_level_anchor.py`. Keep the causal packet
clock, vibration correction and frozen gain from the released comparison.
Compare its current per-mark median rest with three height settings. The
first locks the offset at the original first rest. The second centers the
Polar 10th–90th percentile midpoints of the two completed normal setup
breaths at 0.5. The third aligns the 20th percentile of each completed
10-second mark with the same percentile of the first rest, using the original
gain and first-rest offset. Those lower samples are a proxy drawn from
unstructured rest. The original task did not request end-exhale holds at
the marks. All candidates use only earlier Polar samples for setup and tracking.

Across the 24 reserved trials, r was 0.777691 and PLV was 0.932760 for all
four offsets. Pooled waveform RMSE in setup spans was 0.445 for the marked
median, 0.766 for the fixed rest, 0.711 for the fixed midpoint and 0.568 for
the marked 20th percentile. A diagnostic fitted subtractive mean errors from
the same Vernier samples. The optimistic residual was 0.381 with one fixed
offset per wearer and 0.255 with one offset per trial. These residuals use
pooled squared sample error and provide floors for offset-only changes at
this gain on these recordings. The held-out waveform score still uses only
the four earlier Polar-based estimates. Each scored zero of 12 later low
quiet intervals for both width and mean absolute height error at most 0.10.

The simulation isolates the height adjustment after the shared waveform
calculation. A single fixed offset carried levels of −0.25, 1.30, 0.32 and
0.44 for four seconds each without drift or clipping. When a later mark kept
its low level and its upper part rose by 0.30, the median adjustment moved by
−0.30 while the 20th-percentile adjustment stayed fixed. Shifting the whole
mark by 0.30 produced a −0.30 adjustment. This is correct for a mount shift
and cancels a real height change if the wearer starts the mark at a different
level. [Published comparison](../docs/polar-tracking/control/index.md#does-setting-the-polar-height-once-improve-the-feedback)

### Estimate the direction of unwanted acceleration from fast vibration

Run `uv run analysis/benchmark_adaptive_gravity.py`. Let `g` be the unit
direction of the latest 120 ms packet-tail mean `x`. Take `C` as its
completed packet's 5–30 Hz covariance, a mean over five contiguous
packets, or a fixed mean from two normal setup breaths. Compute the
covariance vector `Cg` and radial power `s = gᵀCg`. The predicted tangent
component per unit radial acceleration is `(Cg − sg) / (s + σ²)`, with
`σ` of 1 or 3 mg. Subtract this component times the signed departure of
`‖x‖` from the calibrated gravity magnitude outside a 1 mg dead band.
Convert the resulting angular difference into a level adjustment using
the frozen breathing projection and gain. Test adding a quarter or all
of this difference to either marked-rest tilt or its published vibration
correction. With a gravity-only input the new term is zero at every level.
Packet history resets after a stale gap.

In the simulation, vary the direction of interference over four held
levels, including over-range high and low levels and a 0.12-span rise.
The latest packet reduced RMS error from 0.048 to 0.013 spans and worst
hold width from 0.173 to 0.046. Freezing the direction from the first
plateau gave RMS error of 0.078. The correction left purely tangential
interference unchanged at 0.091 spans RMS in the second simulation.

Selection by correlation on earlier pilot trials chose the setup-only
covariance with a 1 mg floor and full strength on the published vibration
trace. On the 24 reserved trials, r was 0.7776 versus 0.7777 without the
extra correction. The largest reserved result across 24 variants was
0.7791 using the latest packet with the same floor and strength. Peak
and trough errors were 0.370 and 0.323 spans, versus 0.367 and 0.323 for
the published trace. That variant followed two of 48 uncued pace changes,
compared with five for the published trace. All variants passed zero of 12
later quiet intervals for both height and steadiness. Simulated recovery
from an acceleration whose direction is visible leaves the ambiguity
between actual breathing tilt and other sources of tilt in the pilots.
[Published comparison](../docs/polar-tracking/control/index.md#can-fast-vibration-help-separate-unwanted-motion-from-tilt)

### Estimate gravity before averaging the packet samples

Run `python analysis/benchmark_geometric_vibration.py` with the native
pilot CSVs. Reuse the frozen Polar setup scale and the published vibration
readout. Find the dominant axis of the 5–30 Hz acceleration covariance
in one completed packet or five contiguous completed packets. For each
of the latest 12 samples, find the nearer intersection of the line
along that axis with the sphere of the setup gravity magnitude. Compare
correcting those samples before averaging with correcting their mean.
Attenuate the adjustment when the covariance has no clear dominant
direction, when the discrepancy is near the 1 mg noise floor or when
the line nearly grazes the sphere. Add either one quarter or all of the
change in tilt projection to the published readout on the original clock.
The estimated steady level has no additional ceiling or decay.

Choose among the eight settings on 20 trials before the first reserved
trial using Vernier for scoring only. The chosen setting used the latest packet with individual sample
correction at full strength. On the 24 reserved trials it gave r =
0.77830 and PLV = 0.93324, versus 0.77769 and 0.93276 for the published
readout. Rise and fall gains were 0.998 and 1.022, versus 0.991 and 1.006.
Peak and trough errors were 0.373 and 0.324 setup spans, versus 0.367
and 0.323. It recovered one of 48 uncued pace changes, versus five.
All eight variants passed zero of 12 quiet windows for correct height
and steadiness together.

With simulated changing-direction interference, root mean squared
level error fell from 0.102 to 0.015 spans. The earlier linear correction
gave 0.019. Its worst hold spread was 0.058 spans, versus 0.072 for
individual sample correction and 0.408 without correction. With the
individual-sample correction, a 0.12-span rise retained 0.112 spans,
and the high and low plateaus settled at 1.399 and −0.493. In the clean
quantized case the correction left both plateaus unchanged. Purely
tangential interference gave level RMSE of 0.163 spans
for all methods.

A separate one-packet example combined two true tilts 0.8 setup spans
apart with different sideways accelerations. They produced identical
quantized XYZ samples throughout the packet. This establishes an
ambiguity for those inputs. The example uses simulated accelerations
and does not identify their source in the pilots. [Published comparison](../docs/polar-tracking/control/index.md#can-polar-separate-vibration-from-tilt-before-averaging)

### Fit a local gravity sphere to completed packets

Run `uv run analysis/benchmark_local_gravity_center.py` with the original pilot
exports. For a gravity vector of known length `R`, readings of the form
`x = gravity + b` lie on a sphere with center `b` while the additive acceleration
is constant. Subtracting the average of the squared-length equations leaves
`(x - mean(x)) · b = (‖x‖² - mean(‖x‖²)) / 2`. The usual sensor calibration
assumes a fixed hardware offset across orientations. This experiment asks whether
the same geometry can remove a local motion offset on the time scale of a
breath. [STMicroelectronics sphere-fitting application note](https://www.st.com/resource/en/design_tip/dt0059-ellipsoid-or-sphere-fitting-for-sensor-calibration-stmicroelectronics.pdf)

Use the fixed Polar-only radius and a history of 1, 3 or 7 completed 36-sample
packets. Keep the final 12 samples of the latest packet apart. The fit's mean
direction defines the local radial axis. Subtract `mean(x) − R × unit(mean(x))`
as a radial nuisance estimate. Project the centered rows onto the perpendicular
plane and regress the centered squared length after radial subtraction on
those two effective dimensions. Add the square of 1, 4 or 12 mg to the diagonal
of the covariance matrix. Limit the fitted perpendicular correction to 25 mg.
This limits the correction while leaving the underlying amplitude scale open.

Compare the radial-only fit with the radial-plus-perpendicular fit on the
last 12 samples. Keep the latter only if its mean absolute radius error improves
by more than 0 or 0.2 mg. At each completed packet, compare the means of its
first and last 12 samples. Retain the previous correction when this change is
below 2 mg. At or above 2 mg, use the new correction or zero if it fails the
check. Restart the history and correction after a gap longer than 0.75 s.
Subtract only the perpendicular part from the latest 120 ms mean, with a strength
of 1, one half, one quarter or one eighth. Add the change in calibrated level to
the published fixed-scale sideways half correction. The runtime has no access to
Vernier or the paced cue after Polar setup.

Select by signed Vernier correlation on the 20 chronological earlier trials.
Select the full-strength and attenuation groups separately and report both on
the same 24 reserved trials. Compute PLV with the existing leaderboard method
and evaluate heights and signed gains at the measured Vernier turns. The 24
trial scores weight both pilots and all six conditions equally.

| Readout | Vernier r | PLV | Peak / trough MAE, spans | Rise / fall gain |
| --- | ---: | ---: | ---: | ---: |
| Published sideways half correction | 0.78503 | 0.932 | 0.353 / 0.307 | 0.989 / 1.000 |
| Full correction, 7 packets, 12 mg ridge, 0.2 mg margin | 0.76463 | 0.923 | 0.343 / 0.357 | 1.020 / 1.025 |
| One eighth, 7 packets, 12 mg ridge, zero margin | 0.78760 | 0.933 | 0.350 / 0.309 | 0.993 / 1.008 |

The one-eighth correction reduced median low quiet-window movement from 0.351
to 0.334 spans and increased median height error from 0.350 to 0.354 spans.
None of the 72 variants passed any of the 12 later low windows with both errors
at most 0.10 spans. The two selected versions recovered zero of 65 measured
changes in uncued pace, compared with one uncorrected. The pilots used live
Vernier feedback during paced tracking.

The simulations use known 3.2° per span rotation, 1 mg rounding and delayed
36-sample delivery. They include over-range four-second holds, 0.06-span level
adjustments and varying breath periods. A constant added acceleration of
`[18, 0, 4]` mg moved all 52 corrected packets closer to the known angle at full
strength, although the worst fourth-second height error stayed at 0.331 spans.
When the simulated acceleration varied within the fit window, 58 of 59
corrected packets moved farther from the known angle and the worst fourth-second
height error rose from 0.104 to 0.541 spans. The one-eighth variant moved 52 of 76
corrected packets farther and raised the same late error to 0.158 spans. With
clean rotating input, the full correction made zero changes. The one-eighth
variant's worst fourth-second error was 0.004 spans, compared with 0.002 spans
uncorrected. The magnitude check does not establish that the local acceleration
is constant or that removing the fitted vector improves chest-angle tracking.

### Correct sideways tilt relative to the setup breathing path

```powershell
uv run analysis/benchmark_off_path_control.py
```

Use the native pilot packets and the existing Polar setup to recover
the direct tilt height and its sideways coordinate. From the two normal
setup breaths, estimate expected sideways tilt at each measured height.
Compare a constant sideways position, a straight line, and a curve
through the median coordinates of five equal-count groups. For the
line and curve, compare flat or linear extensions beyond their end
knots. These choices concern expected sideways tilt. The feedback
height continues to respond beyond the setup range.

At each tick, subtract only the difference between observed and
expected sideways tilt, multiplied by one frozen coefficient. Estimate
it from the covariance of direct height and that sideways difference.
Use medians from 10-second early relaxation segments, differences
between the two setup breaths at matched elapsed times, or both with
equal weight. Add 0.03 or 0.20 of the total two-coordinate variance to
the regression denominator. Limit the coefficient to ±3 and keep the
direct correction's response to height between 0.25 and 1.75 when
sideways tilt is fixed. Apply the adjustment on the original feedback
scale and retain the established marked rest offsets and timing
correction. The adjustment is zero on the learned trajectory and
remaining at a fixed measured position gives a fixed adjustment.
[Chest accelerometry under changing posture](https://doi.org/10.1088/1361-6579/abf01f)

Use the established selection rule on 20 earlier trials and score the
24 reserved trials on their original Vernier timestamps. The rule chose
the five-bin curve with linear extensions, using relaxation and a
variance weight of 0.03. Report the highest reserved correlation
separately as an exploratory comparison.

| Readout | Vernier r | Phase locking | Peak / trough MAE | Low quiet windows meeting height and steadiness |
|---|---:|---:|---:|---:|
| Vibration-corrected tilt | 0.778 | 0.933 | 0.367 / 0.323 | 0 of 12 |
| Five-bin curve, selected on earlier data | 0.774 | 0.932 | 0.322 / 0.326 | 0 of 12 |
| Straight line with linear extensions, highest reserved r | 0.786 | 0.934 | 0.412 / 0.441 | 0 of 12 |

The selected curve gave r = 0.757 and 0.792 across the two wearers,
compared with 0.771 and 0.785 for the original. It reduced median
quiet-window width from 0.351 to 0.319 setup spans and followed two
of 65 pace changes. Same-cue difference r fell from 0.246 to 0.229.
With hindsight, an unrestricted two-weight linear fit of the original
height and sideways residual to each trial's Vernier gave a best mean
r of 0.812 across residual definitions.

In a simulation, an oblique lean shifted a steady height of 0.800
to 1.000 and a steady height of 1.400 to 1.200. The off-path correction
with flat extensions returned 0.791 and 1.341. Linear extensions
returned 0.808 and 1.392. When the lean followed the same path as
breathing, the learned sideways difference could leave the false
change in place. The simulation tests a known geometry. The pilots
used Vernier-driven feedback with no independently verified holds.

### Compare rising and falling Polar setup paths

Run `uv run analysis/benchmark_polar_directional_path.py`. Take forward height
`h` and sideways tilt `s` from the calibrated Polar XYZ coordinates at 10 Hz.
From the first valid height, retain a remembered height `p`. At each tick
constrain `p` to the interval `[h-d, h+d]` using the previous value. The blend
`b = (h-p)/d` spans −1 to +1. It is zero at the first valid tick after a gap,
evolves with measured travel and remains constant during an unchanged hold.
Try `d` of 0.06, 0.12 and 0.24 setup spans. Only the blend has a fixed range.

During the two normal setup breaths fit either a shared straight sideways path
or `s_path = A + B*(h-c) + b*(C + D*u)`, where `c` is the midpoint between the
5th and 95th percentiles of setup height and `u` is distance from that midpoint
divided by the half-range, bounded to [−1, 1]. Use 0.01 spans as the minimum
half-range. Fit `C` alone or both `C` and `D`, with a ridge penalty equal to
0.02 times the setup sample count on those terms. These terms describe different
sideways readings at the same measured height on a rise and fall. A single
height measurement does not determine the recent direction.

Estimate a coupling `w` from the covariance of height and sideways residual
`s-s_path` across complete ten-second rest medians, with 0.03 of their total
variance added to the denominator. Bound `|w|` by 3 and by 0.75 divided by a
bound on the slope of `s_path` with respect to height. The latter is
`|B| + |D|/half_range + (|C|+|D|)/d`. This keeps the static level response
between 0.25 and 1.75 when sideways tilt is fixed, including during a branch
change. It leaves steady levels beyond the setup range representable.

Add `-w*(s-s_path)` to the published sideways half correction or add only
`w*b*(C+D*u)` to isolate what using the direction contributes. Try full and
half strength. As an additional sensitivity check, keep the full path correction
only for wearers whose model predicts sideways tilt in the other setup breath
better than the shared path. Hold the same initial Polar axes fixed and train
the path on each 10 s half in turn for this test. For the selected 0.24-span path,
this reduced held-out setup sideways RMSE from 0.0158 to 0.0099 spans in Pilot 1
and increased it from 0.0518 to 0.0625 in Pilot 2. That version only activated for
Pilot 1. This calibration comparison uses Polar alone.

Select each family by correlation on 20 earlier trials. Score the frozen settings
on the 24 reserved trials on the original Vernier clock before display gain.

| Earlier-selected readout | Vernier r | PLV | Peak / trough MAE, spans | Rise / fall gain |
| --- | ---: | ---: | ---: | ---: |
| Published sideways half correction | 0.7850 | 0.932 | 0.353 / 0.307 | 0.989 / 1.000 |
| Shared straight path | 0.7944 | 0.933 | 0.390 / 0.416 | 0.949 / 0.954 |
| Directional path, 0.24-span width | 0.8008 | 0.933 | 0.426 / 0.474 | 0.932 / 0.938 |
| Direction term only, 0.24-span width | 0.7868 | 0.933 | 0.359 / 0.299 | 1.011 / 1.022 |
| Directional path only if confirmed by repeat setup | 0.7992 | 0.933 | 0.436 / 0.444 | 0.967 / 0.975 |

All 38 corrections failed the joint limit on all 12 low quiet windows. The
check requires both the Polar 5th–95th range and the mean absolute Vernier
error to be at most 0.10 spans over four seconds. The selected methods each
followed one of 65 measured pace changes in the uncued rest blocks, the same
count as the published comparator. The pilots used live Vernier feedback.

The generated comparison includes over-range four-second holds, 0.06-span
adjustments, varying periods and sideways disturbance. When the test loop kept
the training direction, the selected full path correction raised r during
varying pace from 0.899 to 0.987. Reversing the loop reduced that result to 0.964.
With clean input the simulated plateaus stayed flat but the full path moved the
high adjustment in the wrong direction, with gain −0.112. Using just the direction
term gave positive gain of 1.236 for both clean adjustments and a worst late hold
height error of 0.057 spans. The simulation tests the defined geometry and its
failure modes. It does not show that the learned path represents a wearer's
voluntary breathing at a new pace or after a change of posture.

### Solve for Polar breath height and sideways motion together

Run `uv run analysis/benchmark_polar_inverse_path.py`. Use the same two-breath
Polar setup, recorded packet clock, forward and sideways coordinates, and
coupling fit as the rising/falling path comparison. Model `h = x + w*q`,
`s = f(x,b) + q` and `f(x,b) = A + B*(x-c) + C*b`. The measured coordinates are
`h` and `s`. The unknowns are breath height `x` and nuisance displacement `q`.
The fixed setup parameters are coupling `w`, path intercept `A`, slope `B`,
midpoint `c` and direction offset `C`. Set `C = 0` for a shared path.

Eliminate `q` to obtain `(1-w*B)*x - w*C*b = h-w*(s-A+B*c)`. As in the previous
screen, `b` is the current distance from the remembered height `p` divided by
the direction width `d`, bounded to [−1, 1]. In the joint solution, `p` comes from
the previously recovered `x`. The left side is a monotone piecewise linear
function. Solve the central branch exactly and use the appropriate outer branch
if the solution is outside `[p-d, p+d]`. Limit the setup coupling so that
`|w|*(|B| + |C|/d) <= 0.75`, giving a unique solution with positive slope on each
branch. After a missing sample, start with `b=0` and a fresh remembered height.
This changes neither the last emitted value nor the time of its emission. The
recovered level has no ceiling and a constant measured pair gives a constant
output with no fading correction.

Apply the change `x-h` to the published sideways half correction. Compare the
original one-pass correction, a joint solution, and a joint solution whose
correction is centered by its median during the fixed pre-setup Polar rest.
This anchor is constant across the later recording. Compare the shared path
and three directional widths of 0.06, 0.12 and 0.24 spans at half and full
correction, yielding 24 settings. Choose the top one-pass and joint settings by
signed Vernier correlation on the 20 chronological earlier trials, then apply
the anchor to the same selected joint setting. Both families select 0.24 spans
and full correction. Score the 24 reserved trials on their original Vernier
clock before display gain.

| Readout | Vernier r | PLV | Peak / trough MAE, spans | Rise / fall gain |
| --- | ---: | ---: | ---: | ---: |
| Published sideways half correction | 0.78503 | 0.932 | 0.353 / 0.307 | 0.989 / 1.000 |
| Directional path, one pass | 0.80076 | 0.933 | 0.426 / 0.474 | 0.932 / 0.938 |
| Joint directional path | 0.80076 | 0.933 | 0.412 / 0.453 | 0.940 / 0.946 |
| Joint directional path with fixed rest anchor | 0.80076 | 0.933 | 0.383 / 0.405 | 0.940 / 0.946 |

The anchored joint estimate reduced median low quiet-window height MAE from
0.350 to 0.311 spans relative to the published baseline. The median Polar
5th–95th range grew from 0.351 to 0.471 spans, and all 24 variant settings
passed zero of the 12 low windows. Each selected method recovered one of 65
measured uncued pace changes, the same count as the baseline. Splitting initial
rest into two equal parts gave selected path couplings of 0.930 and 2.151 for
Pilot 1, and −1.377 and −0.357 for Pilot 2. These are associations in the raw
setup data. They do not establish which motion caused them.

In the matched generated model, with the path and nuisance coupling known, the
joint solution recovered both 0.06-span adjustments and all four-second held
levels to numerical precision. The one-pass estimate gave adjustment gains of
0.68 and 2.54. With 0.01-span independent noise added to the two channels,
joint gains fell to 0.72 and 0.91. If the true coupling was 0.50 and the setup
used 0.65, the low adjustment reversed sign despite r of 0.954 during changing
pace. Reversing the true direction offset gave gains of 2.68 in both directions
and flat plateaus with up to 0.110 spans of height error. The matched case
verifies the estimator against its model. Prospective posture-only and combined
posture-and-breath trials are needed to check the model against wearer motion.

### Compare independent Polar calibration periods for sideways motion

Run `uv run analysis/benchmark_polar_coupling_transfer.py`. Keep the 0.24-span
directional path and the joint height calculation. Reuse its fixed pre-setup
Polar rest anchor for each candidate coupling. Estimate the coupling from all
initial rest, either half of that rest, or the two normal setup breaths. For
rest, use paired ten-second medians of forward height and sideways path
residual. For the setup comparison, subtract the first ten-second breath from
the second at each corresponding tick and use one-second medians of those
paired differences. Both fits use the same ridge and slope bound. A repeated
setup can contain genuine differences in effort, so the paired fit is a
comparison of calibration evidence.

To combine estimates, take the smallest absolute value among estimates with a
common nonzero sign. Use zero if either fit says zero or if signs disagree.
The two rest halves gave 0.930 and 2.151 for Pilot 1 and −1.377 and −0.357 for
Pilot 2. The repeated-breath estimate was +0.257 for Pilot 1 and +0.700 for
Pilot 2. This gave a correction of +0.257 for Pilot 1 and zero for Pilot 2
under the rule requiring agreement across both rest halves and setup. All
couplings are fixed after Polar-only setup.

| Readout | Vernier r | PLV | Peak / trough MAE, spans | Rise / fall gain |
| --- | ---: | ---: | ---: | ---: |
| Published sideways half correction | 0.7850 | 0.932 | 0.353 / 0.307 | 0.989 / 1.000 |
| Joint correction from pooled rest | 0.8008 | 0.933 | 0.383 / 0.405 | 0.940 / 0.946 |
| Joint correction from repeated setup only | 0.7584 | 0.931 | 0.687 / 0.545 | 1.101 / 1.102 |
| Both rest halves agree | 0.7972 | 0.933 | 0.369 / 0.383 | 0.945 / 0.950 |
| Both rest halves and setup agree | 0.7885 | 0.932 | 0.360 / 0.318 | 0.986 / 0.994 |

Scores use the same 24 reserved trials on the original clock before gain. The
two-rest-halves rule reduced median low quiet-window MAE from 0.350 to 0.279
spans against the published baseline. Median movement increased from 0.351 to
0.417 spans. All settings passed zero of 12 low windows with both height and
motion within 0.10 spans. Each followed one of 65 measured uncued pace changes.

For a retrospective check, replay 121 equally spaced signed couplings spanning
the allowed range from `-limit` to `+limit`, where
`limit = min(3, 0.75 / path_slope_bound)`. Use a fixed Polar rest anchor per
coupling. Choose the grid entry that maximizes average signed r on each wearer's
12 reserved trials. Then give each of the 24 trials its own best grid entry.
The two diagnostics reached r of 0.8022 and 0.8152. Four of 24 trials reached
r ≥ 0.90 under trial-by-trial selection. A separate check could choose a
different weight for each quiet window and still passed zero of 12. These
figures describe the tested grid and model, with the reserved Vernier trace
available for selection. They do not measure transfer to a held-out wearer.

In the matched generated profile with true coupling 0.50, agreement between
estimates of 0.35 and 0.65 used 0.35. This exaggerated the two 0.06-span
adjustments to 1.41 and 2.79 times their intended size. Agreement between 0.65
and 0.80 used 0.65 and reversed the low adjustment. The same-sign rule reduces
how much one calibration can pull the correction, but correlated errors in both
calibrations can still move the display the wrong way. Verify measured posture,
depth changes and holds in the proposed matched wearer block.

### Mix the fixed-scale Polar waveforms on their original clock

Run `uv run analysis/benchmark_polar_waveform_mix.py`. Use the 26 released
fixed-scale tracks plus the one-pass and anchored joint research traces from
the 0.24-span directional recipe. Exclude paired-calibrated trackers, the
recorded cue and the fixed-pace harmonic traces. Reconstruct the two research
traces on the exact trial ticks, validate the sideways half correction against
the release and align the same 12 later low windows. The quiet-window release
uses four-decimal plotted values. Appended research values use full precision.

Fit each receiving wearer's weights on complete trials recorded before the
other wearer's first reserved trial. There were 12 eligible donor trials for
the blend applied to Pilot 1 and eight for the blend applied to Pilot 2. Compare
nonnegative unit-sum weights fitted to normalized raw level error with weights
fitted to each trial's centered waveform. Normalize each shape trial by the
Vernier norm and weight its available conditions equally. At replay a weight
stays constant and an unavailable contributing trace makes the combined value
unavailable. The receiving wearer's belt does not enter setup or tracking.

Also fit signed weights on centered differences from the sideways half
correction, with ridge penalties of 0.001 and 0.01 times the squared norm of the
normalized training reference. Give the baseline the remaining weight so the
sum stays one. If the fitting step yields more than 0.25 total negative weight,
move the entire weight vector toward the baseline until the negative sum is
0.25. Identical movements across all inputs then pass through at unit gain.
That property does not guarantee positive gain when the inputs disagree.

| Readout | Vernier r | PLV | Peak / trough MAE, spans | Rise / fall gain | Complete matches of 85 within 1 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sideways half correction | 0.7850 | 0.932 | 0.353 / 0.307 | 0.989 / 1.000 | 12 |
| Other wearer, positive level fit | 0.7586 | 0.932 | 0.496 / 0.669 | 0.749 / 0.774 | 17 |
| Other wearer, positive shape fit | 0.7554 | 0.930 | 0.352 / 0.521 | 0.656 / 0.636 | 26 |
| Other wearer, bounded signed fit, 0.001 | 0.7847 | 0.931 | 0.330 / 0.293 | 0.960 / 0.971 | 13 |
| Other wearer, bounded signed fit, 0.01 | 0.7836 | 0.931 | 0.315 / 0.291 | 0.927 / 0.936 | 13 |
| Best positive shape on each trial in hindsight | 0.8237 | 0.938 | 0.435 / 0.473 | 0.942 / 0.956 | 20 |

Weights in the final row use the reserved Vernier trace. For centered outputs
`X` and Vernier `y`, project `y` onto the cone of nonnegative combinations of
`X` by nonnegative least squares. The residual is orthogonal to the projection
and has a nonpositive inner product with all vectors in the cone. The projection
therefore maximizes signed Pearson correlation when nonzero. Rescale its weights
to sum to one for the absolute-level scores above. This provides a per-trial
bound for this waveform bank with fixed nonnegative weights. It leaves out
varying weights and different sensor measurements.

An unrestricted signed projection on the reserved trace gave r = 0.936, with
20 of 24 trials at or above 0.90. Its median sum of absolute coefficients was
157,176. Dropping singular directions below 0.001 of the largest singular value
gave 0.925. Neither projection tests transfer or absolute-height fidelity. The
frozen, bounded alternatives above test transfer and retain a common level
scale. Their later quiet-window movement and height errors remained above the
joint limit in all 12 windows.

In hindsight a separate fixed positive blend per quiet window can achieve
height MAE of at most 0.10 spans in eight of 12 windows. Impose a full
maximum-minus-minimum range of at most 0.10 spans as well and two windows are
feasible. That movement limit is stricter than the regular 5th–95th criterion.
Even changing the weights per tick can meet the height requirement in only
nine windows because Vernier can lie outside the range of all input estimates.
In a generated variable-pace box waveform, fixed weights of 0.75 and 0.25
removed equal-and-opposite weighted disturbances and maintained the held level.
Shared disturbances survived with late hold error of 0.108 spans and r of
0.919 during varying pace. These comparisons leave wearer control unvalidated.

### Mix the measured Polar changes without inventing steps

Run `uv run analysis/benchmark_polar_change_mix.py`. Use the 26 released
fixed-scale readouts at the same 10 Hz ticks, starting at each trial’s first
jointly available tick. Use the same two additional research tracks as in the
fixed mixture only for the expanded hindsight envelope. Let `L(t)` and `H(t)`
be the available lower and upper levels and `d_min(t)` and `d_max(t)` the most
negative and positive input changes since the last tick. Keep every output in
the intersection of `[L(t), H(t)]` and
`[output(t-1) + d_min(t), output(t-1) + d_max(t)]`. This intersection exists
when the previous output was in its level interval. If every input is constant,
the change interval contains zero alone. If every input moves in the same
direction, the output cannot move in the opposite direction. These properties
apply to the readout inputs, whose estimates can still share an artefact.

Propose the median input step and compare untrimmed or 10th–90th percentile
level intervals. In a separate family keep the sideways half correction as
the primary signal and limit its proposed step by the 10th–90th or 25th–75th
percentiles of all steps. After advancing by the proposed step, optionally
pull the estimate toward the current median or primary level. The pulling
fraction is `1 - exp(-median(abs(input_steps)) / travel_constant)`. Compare no
pull or constants of 0.05, 0.15 and 0.40 spans for the median family and no
pull or 0.15 and 0.40 spans for the primary family. Apply the level and change
limits last. Restart at the median or primary level after unavailable input.
There is no time-dependent decay or absolute output cap.

Choose the strongest setting in each family using signed r on 28 trials before
the first reserved repetition, weighting the pilots equally. Score the same
24 reserved trials before gain, with both pilots and all six conditions equally
weighted. Count complete trough–peak–trough matches within one second using
independent turns on each trace.

| Readout | Vernier r | PLV | Peak / trough MAE, spans | Rise / fall gain | Matched of 85 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published sideways half correction | 0.7850 | 0.932 | 0.353 / 0.307 | 0.989 / 1.000 | 12 |
| Current median | 0.7164 | 0.915 | 0.375 / 0.594 | 0.602 / 0.603 | 18 |
| Median steps, 0.15-span travel, full level interval | 0.7257 | 0.920 | 0.394 / 0.576 | 0.644 / 0.651 | 13 |
| Primary steps, 0.15-span travel, 10th–90th step limit | 0.7850 | 0.933 | 0.353 / 0.307 | 0.989 / 1.000 | 13 |
| Hindsight best shape, 28 levels per tick | 0.9995 | 1.000 | 0.459 / 0.910 | 0.480 / 0.480 | 52 |
| Hindsight closest height, 28 levels per tick | 0.9088 | 0.972 | 0.084 / 0.142 | 0.968 / 0.954 | 53 |

For the shape bound, use `band_fit` on the observed minimum and maximum at
each tick, with no restriction on the next step. It verifies the projection
onto the cone of positively scaled and shifted in-band trajectories. The shape
result is 0.9994 with only the 26 released levels. For the height bound, clamp
Vernier directly to the observed interval at each tick and score that witness
on the original scale. Its median trial MAE is 0.107 spans. This minimizes
pointwise height error with the measured belt available at every tick. Both
witnesses use freely changing weights from hindsight. Their results do not
measure a causal tracker or voluntary control.

For the 12 four-second quiet slices, start the adaptive state on the first
sample because earlier state is outside the released slice. No causal version
met both 0.10-span limits for height MAE and 5th–95th range. The 28-readout
envelope permits a height MAE of 0.10 or better in nine windows. In six windows
it can stay within a stricter pointwise 0.10-span belt tolerance and still have
a 5th–95th range of 0.10 spans or less. Those choices use Vernier throughout
each window. The actual pilots used Vernier feedback.

In a generated variable-pace box waveform, both selected causal rules held
exact stationary inputs and reproduced both 0.06-span adjustments intact. One
distorted input gave the median-step version late movement of zero and
adjustment gains of 1.00 and 0.85. When three of five readouts shared the same
distortion, the selected rules could reverse an adjustment. A Polar-only way
to identify when several readouts share the same error remains to be verified.

### Transfer a learned Polar height selector

Run `uv run analysis/benchmark_polar_envelope_selector.py` with the original
XDF CSV exports and the released replay. The full trial histories include 26
released fixed-scale estimates and two research readouts from the
[fixed mixture benchmark](#mix-the-fixed-scale-polar-waveforms-on-their-original-clock). In each direction
use only the other wearer's usable trials before trial 20 and repeats 5–6.
Those are eight earlier Pilot 1 trials and 12 earlier Pilot 2 trials.
Separate model fits use all usable samples of the original score spans, with
equal total weights across available conditions and equal trial weights
within a condition. Evaluate on all 24 reserved trials on the same Vernier
clock. Average pilot-condition cells equally. Feature history begins at the
first available tick of each trial and restarts after missing input.

At each tick, the target for learning is donor Vernier clipped to the
current range of the 28 Polar levels, relative to sideways half correction.
All model inputs are expressed as differences from that correction, or as
movements over 0.1, 0.3 and 1.0 seconds. For each of those intervals,
include the correction's own movement and the readout movements at the
10th, 50th and 90th percentiles. Fit linear ridge regression (penalty 20)
with and without those history features and a squared-error gradient-boosted
tree (80 iterations, seven leaves maximum, at least 100 samples per leaf,
L2 penalty 1) with history. Limit all predictions to the current Polar level
range. For one tree variant, intersect that range with the previous output
plus the minimum and maximum observed steps. A static bank forces a static
output after initialization. An identical change in all readouts passes
through at full amplitude, including above or below the setup guides.

| Polar selection | Vernier r | PLV | Height RMSE, spans | Peak / trough MAE, spans | Rise / fall gains | Complete cycles matched within 1 s |
|---|---:|---:|---:|---:|---:|---:|
| Sideways half correction | 0.785 | 0.932 | 0.381 | 0.353 / 0.307 | 0.989 / 1.000 | 12 / 85 |
| Earlier bounded change rule | 0.785 | 0.933 | 0.381 | 0.353 / 0.307 | 0.989 / 1.000 | 13 / 85 |
| Ridge, current levels | 0.765 | 0.919 | 0.416 | 0.313 / 0.478 | 0.633 / 0.614 | 16 / 85 |
| Ridge, with history | 0.732 | 0.911 | 0.476 | 0.327 / 0.572 | 0.561 / 0.550 | 9 / 85 |
| Small tree, with history | 0.748 | 0.919 | 0.320 | 0.275 / 0.317 | 0.722 / 0.721 | 7 / 85 |
| Small tree, with history and step limit | 0.750 | 0.919 | 0.320 | 0.272 / 0.306 | 0.738 / 0.737 | 14 / 85 |

Across 12 matched pairs of the same cued attempt, current-level ridge gave
cue-adjusted difference r = 0.243 and gain 0.346. The sideways half correction
gave r = 0.233 and gain 0.513. History ridge correctly ordered the deeper
attempt in 14 of 20 qualifying paired breaths. The sideways half correction
ordered 12 of 20 correctly. The highest overall r among the transferred models
came from current-level ridge, with r = 0.788 in Pilot 1 and 0.742 in Pilot 2.
The same-wearer calibration diagnostic used earlier Vernier from the wearer
being tracked. It raised history ridge to r = 0.798 and PLV = 0.938, with
height RMSE of 0.253 spans, 26 of 85 matched cycles and excursions of
0.725/0.741. It needs a belt during model fitting for each wearer.

The low quiet check starts each selector on the first exposed sample of the
four-second slice. All methods passed zero of 12 windows under 0.10-span
limits for mean absolute height error and 5th–95th percentile width.
The movement-limited tree lowered median quiet width from 0.351 to 0.260
spans and increased median height error from 0.350 to 0.409 spans.

The generated comparison uses one high and low hold, two 0.06-span level
adjustments, and a later sequence of changing periods and depths. When
the five synthetic readouts have different mixtures of disturbance, the
movement-limited tree reached varying-pace r above 0.9999 with last-second
hold movement below 0.004 spans and adjustment gains of 0.998 and 1.004.
Adding a common error to all five readouts raised the worst last-second
MAE to 0.107 spans and the adjustment gains to 3.70 and 2.22, despite
varying-pace r of 0.907. The simulation applies the disturbance directly
to the generated readouts. The pilot data measure agreement while
participants viewed Vernier, so the planned recording with Polar-driven
feedback and synchronized Vernier, airflow, and posture still supplies the
test of voluntary control.

### Bound attainable Polar levels and steps together

Run `uv run analysis/benchmark_polar_step_bounds.py` on the same 24 reserved
trials and 12 later four-second quiet slices. Use the same 28 readouts as the
fixed mixture benchmark, aligned to the original 10 Hz replay clock. Constrain
the output to the pointwise minimum and maximum of their levels. Constrain
each change in output to the minimum and maximum of their adjacent changes.
An identical movement across all readouts passes at its measured size,
including outside the setup guides. When all inputs stay steady the estimate
must preserve its previous level.

Compare the unrestricted closest height, the closest available height using
current Vernier and the last output, and the least-squared-error projection
using the entire belt trace. Solve the last projection with a sparse
quadratic program. For the best positive signed r, project the centered
reference onto all positive affine images of feasible traces. For feasible
heights `x` and linear inequalities `M x ≤ u`, solve in the transformed
coordinates `z = a x + b`, with `a ≥ 0` and
`M z − a u − b M 1 ≤ 0`. Shifting and positive rescaling preserve Pearson
correlation. Recover the original-scale witness inside both Polar ranges.
Cross-check its correlation against the upper bound from the dual objective
and check the witness against the original inequalities. These projections
use Vernier to select a trajectory in hindsight.

| Polar height choice | Vernier r | PLV | Height RMSE, spans | Peak / trough MAE, spans | Rise / fall gains | Complete cycles matched within 1 s |
|---|---:|---:|---:|---:|---:|---:|
| Sideways half correction | 0.7850 | 0.932 | 0.381 | 0.353 / 0.307 | 0.989 / 1.000 | 12 / 85 |
| Closest to current Vernier, unrestricted steps | 0.9088 | 0.972 | 0.179 | 0.084 / 0.142 | 0.968 / 0.954 | 53 / 85 |
| Closest to current Vernier, limited steps | 0.9035 | 0.970 | 0.187 | 0.104 / 0.148 | 0.941 / 0.933 | 50 / 85 |
| Lowest squared height error, limited steps | 0.9066 | 0.971 | 0.183 | 0.097 / 0.145 | 0.951 / 0.937 | 49 / 85 |
| Highest shape agreement, limited steps | 0.9974 | 1.000 | 0.742 | 0.523 / 0.905 | 0.536 / 0.532 | 61 / 85 |

Use the [turn limits](#bound-the-correction-needed-to-match-vernier-heights)
at each measured Vernier peak, trough and eligible excursion. The joint
check requires absolute turn-height error within 0.10 spans and gains
between 0.8 and 1.2 for each excursion. The best shape reaches r ≥ 0.90
within those turn tolerances on 11 of 24 trials. The count stays 11 when
the change interval is widened by 50% or 100% around the median movement
or removed entirely. The joint check passes 1 of 12 trials for Pilot 1
and 10 of 12 for Pilot 2. All available heights miss the 0.10-span belt
tolerance at 30 of 101 peaks and 37 of 101 troughs. At the original step
limits, ten trials need extra room above and below the measured levels
to pass the turn tolerances. Among those ten, the minimum additional
margin per trial ranges from 0.010 to 0.973 spans with a median of 0.394.
Three Pilot 1 trials also require a change outside the permitted steps,
even with unrestricted absolute height. This margin diagnostic scores
height and excursion without requiring a particular r.

In the later low quiet windows, use a 0.10-span tolerance for both mean
absolute height error and linear 5th–95th percentile width. Of 12 windows,
three are ruled out by the minimum height error with the step limits.
Eight are feasible even
with the stricter all-sample width. For the other window, constrain the
four order statistics bracketing the two percentiles through integer
exception counts and test the linearly interpolated width. That window
fails the joint check, so the exact count stays eight. In the generated
high and low holds and changing-paced breaths, the closest trajectory
reached r = 1 and passed all four holds when readout differences exposed
the disturbances. With added shared error it reached r = 0.99955 and
passed zero of four holds. These are constraints on possible trajectories
from the tested readouts. The voluntary control test uses a new wearer
session with Polar feedback and synchronized Vernier and airflow.

### Transfer height from the original Polar range setup

Run `uv run analysis/benchmark_polar_range_transfer.py` on the two native
pilot exports. Use the already fixed Polar projection and the pause-trained
history weights to reproject the completed initial range capture. Use the
same coordinates as the sideways half correction, including the original
normal setup gain anchored at first rest. Each fixed output map is applied
after setup and before display gain. Both pilots and their six conditions
contribute equally to the reserved waveform scores.

Take the first, centered and last 15-second blocks defined only by the range
markers. In each block measure Polar P05 and P95. Use the intervals
individually or take the median of each endpoint across the three blocks.
The padded span is `1.4 × (P95 − P05)`. For the full range map, send
`(P05 + P95) / 2` to 0.5 and divide displacement by the padded span. Separate
controls preserve the old first-rest height or map the midpoint of P10 and
P90 in the later completed 20-second normal setup to 0.5. The midpoint
shift alone leaves every measured increment intact. The gain floor limits
shrinkage to a factor of 0.8. One version applies that shrinkage between
the normal setup percentiles and joins linearly with slope one below and
above. The output follows a held input at its current height for as long
as it is held and keeps responding beyond both setup anchors.

| Polar height map | Vernier r | Height RMSE, spans | Peak / trough MAE, spans | Rise / fall gains | Trials where all 28 mapped readouts permit the strict joint fit, Pilot 1 / 2 |
|---|---:|---:|---:|---:|---:|
| Sideways half correction | 0.7850 | 0.381 | 0.353 / 0.307 | 0.989 / 1.000 | 1 / 10 |
| First range block | 0.7850 | 0.431 | 0.310 / 0.486 | 0.511 / 0.517 | 0 / 10 |
| Middle range block | 0.7850 | 0.619 | 0.518 / 0.663 | 0.736 / 0.741 | 0 / 3 |
| Last range block | 0.7850 | 0.747 | 0.702 / 0.770 | 0.506 / 0.510 | 0 / 4 |
| Median range height and gain | 0.7850 | 0.479 | 0.365 / 0.547 | 0.502 / 0.507 | 0 / 8 |
| Median range gain with rest anchor | 0.7850 | 0.241 | 0.187 / 0.321 | 0.502 / 0.507 | 0 / 2 |
| Median range gain with normal center | 0.7850 | 0.233 | 0.234 / 0.268 | 0.502 / 0.507 | 0 / 9 |
| Normal center shift | 0.7850 | 0.337 | 0.320 / 0.302 | 0.989 / 1.000 | 1 / 12 |
| Normal center with gain floor | 0.7850 | 0.282 | 0.267 / 0.267 | 0.791 / 0.800 | 1 / 12 |
| Normal center with unit outer gain | 0.7835 | 0.315 | 0.308 / 0.294 | 0.914 / 0.919 | 1 / 12 |
| Same times as accepted Vernier calibration, diagnostic | 0.7850 | 0.750 | 0.759 / 0.661 | 1.017 / 1.022 | 0 / 9 |

The last column uses the previous constrained waveform test. Apply the
same fixed map to all 28 input tracks, recompute their level and change
ranges, and require r ≥ 0.90 with every peak and trough error at most
0.10 spans and gains of 0.8–1.2 for each excursion. The chosen heights
in that feasibility test use the measured belt. The causal scores use
the mapped baseline alone. All affine maps had phase locking 0.932.
Zero of 12 later low quiet windows passed both height and movement
tests for each causal map. The midpoint shift reduced median quiet
height error from 0.350 to 0.215 spans, with quiet width still 0.351
spans. The gain floor reduced that width to 0.281 spans.

The accepted Vernier calibration is used separately to test the timing
of the range capture. Its padded width was 7.841 N in Pilot 1 and 5.487 N
in Pilot 2. The corresponding Polar P05–P95 widths were 0.468 and 1.105
in the existing Polar setup units. Applying the full range map from those
same times gave RMSE of 1.261 spans in Pilot 1 and 0.238 in Pilot 2.
For the gain-only map centered on normal setup, RMSE was 0.281 and 0.184,
with smaller measured excursions. The archived participants viewed
Vernier feedback during tracking.

In the generated comparison, one of three calibration blocks carries
a large height shift. Median endpoints recover an imposed fixed sensor
offset and gain through four-second high and low stops and an uncued
sequence of changing periods. Levels still reach −2.0 and 3.0 spans,
with both 0.06-span adjustments intact and zero drift. A later sensor
offset adds 0.071 spans of height error while leaving both depth changes
and waveform correlation intact.

### Compare movement within and between completed Polar packets

Run `uv run analysis/benchmark_polar_packet_continuity.py` using the
original native acceleration exports and replay. Resolve each 100 Hz
sample into the frozen Polar breathing and sideways axes, plus acceleration
magnitude. Divide each coordinate by the 5th–95th percentile spread of
packet means from the completed 20-second normal gain setup, with a
0.001 floor in unit-direction or g units. At the final sample of each
36-sample packet, fit one slope to its group of three and five means on
their original timestamps. Fit the within-packet trends separately and
average them over each group. A missing interval over 0.75 seconds resets
both cadence histories. Preserve the signed slopes for diagnostics and
classify from movement magnitudes, slope compatibility, unexplained
inter-packet steps and within-packet residuals in the trailing two seconds.

Use the first uncued break as the donor development block, with 75 highly
overlapping windows per wearer and 10/22 examples of quiet. Fit a
standardized, class-weighted logistic model and freeze its threshold to
protect at least 90% of small donor movements. Transfer from the other
wearer to the later non-overlapping windows. In a separate diagnostic
set the same error allowance directly from the reserved labels. These
labels also define a same-wearer transfer diagnostic trained on that
wearer's earlier break.

| Classifier input | Quiet recognized / 9 | Small movements treated as quiet / 51 | Quiet recognized at matched error allowance |
|---|---:|---:|---:|
| Packet means | 6 | 10 | 4 |
| Means and native magnitudes | 4 | 15 | 4 |
| Means and packet continuity | 8 | 19 | 4 |
| Means, native magnitudes and packet continuity | 6 | 14 | 4 |

The continuity detector's AUCs were 0.793 and 0.900 in Pilots 1 and 2,
compared with 0.845 and 0.891 for packet means. Using each wearer's own
earlier Vernier fit gave continuity AUCs of 0.948 and 0.755. It still
recognized four quiet windows at the matched error allowance. The
same-wearer diagnosis is separate from the Polar-only wearer setup.

For feedback, attenuate up to 80% of the difference from static tilt
according to the frozen quiet classifier. Keep both versions on the
midpoint-shifted sideways correction's scale. Bound each step by both
input estimates' observed changes. Compare the direct static reading
and fixed blends before adapting by classifier. The paced scores use
24 reserved trials on the same recorded clock. Quiet height error is
the median of the 12 four-second low quiet windows.

| Feedback | Vernier r | PLV | Height RMSE, spans | Correct small changes / 51 | Matched pace changes / 65 |
|---|---:|---:|---:|---:|---:|
| Midpoint-shifted sideways half correction | 0.785 | 0.932 | 0.337 | 19 | 1 |
| Same correction with static tilt | 0.576 | 0.911 | 0.353 | 33 | 1 |
| One-quarter static tilt | 0.775 | 0.933 | 0.325 | 22 | 0 |
| Half static tilt | 0.750 | 0.932 | 0.323 | 29 | 0 |
| Packet means gate | 0.781 | 0.931 | 0.336 | 19 | 1 |
| Means and native magnitudes gate | 0.764 | 0.928 | 0.331 | 18 | 1 |
| Means and continuity gate | 0.778 | 0.930 | 0.336 | 20 | 1 |
| Means, native magnitudes and continuity gate | 0.764 | 0.928 | 0.332 | 19 | 1 |

Among the 51 small uncued changes, 18 were signed correctly by both
sources, one by timed tilt alone and 15 by static tilt alone. Seventeen
were missed by both. All feedback options passed zero joint quiet
checks. Even with hindsight and arbitrary tick-to-tick mixing of the
two sources, at most one quiet window could simultaneously meet the
height and steadiness thresholds. The synthetic packet series separated
smooth motion from discontinuous offsets with identical packet means.
A breath and a smooth same-direction perturbation with identical native
samples gave identical features.

### Use recent sideways tilt to correct a delayed shift

Run the same `uv run analysis/benchmark_off_path_control.py` command.
Keep the straight and five-bin paths with linear extensions, the original
time and gain settings, and each path's instantaneous correction at
penalty 0.03. At each 10 Hz tick, subtract an additional fixed coefficient
times the difference between the past and present sideways residuals.
Compare lags of 0.2, 0.4, 0.8 and 1.2 s. After a gap, use the first fresh
residual in place of unavailable history.

Fit the additional coefficient from the part of measured height left
after the instantaneous correction. Use changes within each complete
10 s relaxation segment, differences between the two setup breaths at
matched elapsed times, or both. Exclude the first lag interval in each
segment or breath. Center each group and give it equal weight. Add 0.03
of the combined variance of the residual and its lag difference to the
regression denominator. Use the same sensitivity bound as the immediate
correction, applied to the sum of the absolute current and lagged
weights. At a constant measured position the lag difference becomes zero
after the specified lag. The settled output keeps the same Polar height
scale and continues responding beyond the setup range.

The selection rule used the same 20 earlier trials and chose the five-bin
path with 0.8 s of history fit from relaxation. Score the 24 reserved
trials at zero additional lag against Vernier. A quiet window passes if
the Polar 5th–95th percentile width and mean absolute height error are
each at most 0.10 setup spans.

| Readout | Vernier r | Phase locking | Peak / trough MAE | Median quiet width / MAE | Joint quiet passes |
|---|---:|---:|---:|---:|---:|
| Vibration-corrected tilt | 0.778 | 0.933 | 0.367 / 0.323 | 0.351 / 0.470 | 0 of 12 |
| Selected five-bin instantaneous correction | 0.774 | 0.932 | 0.322 / 0.326 | 0.319 / 0.396 | 0 of 12 |
| Selected five-bin correction with history | 0.772 | 0.932 | 0.320 / 0.326 | 0.315 / 0.383 | 0 of 12 |

The selected history followed two of 65 pace changes and 18 of 51 small
level changes. All 24 history settings passed zero joint quiet windows.
The highest observed reserved correlation was 0.785 for the straight
path with 0.2 s of history and relaxation, compared with 0.786 for the
strongest instantaneous setting observed on those same trials. As a
hindsight diagnostic, fit independent weights for the original waveform,
the current sideways residual and all four lag differences to each
trial's own Vernier. The best mean r was 0.829, compared with 0.812 for
the immediate family. These bounds cover only the stated linear fits.

In simulation, a disturbance appeared in the sideways residual 0.4 s
before it shifted measured height by half the residual. With the settled
weight fixed at 0.5, the peak error during the changes fell from 0.350
spans for the immediate correction to 0.014 with the matching lag. Both
held the last level at 1.400 spans. This simulation supplies a known delay.
The pilots did not measure strap movement independently or test holds
while the wearer saw Polar feedback.

### Use within-packet movement to weight the vibration correction

`uv run analysis/benchmark_vibration_motion.py` compares the existing
live and vibration-corrected readouts with the latest packet tilt, 12
attenuation settings and six refits. It holds the wearer’s setup, anchors
and gain fixed and changes only the timing terms. Each arrival supplies
three median XYZ estimates of the packet’s first, middle and last 120 ms.
Use twice the smaller signed tilt step only when both steps agree in
direction. Also test requiring agreement with the change between released
packet tilts. Weight a correction by `motion / (motion + half_weight)`.
Refits apply the weight during the regression and at tracking time, with
the input features and training target taken from the frozen vibration
recipe. The corrected estimate and raw motion are aligned on the original
10 Hz inference clock.

Selection using earlier trials and quiet windows retained live rest + gain.
On the 24 reserved trials, restricting only vibration reached at most
r = 0.761 and zero of 12 steady low windows. Restricting all timing at the
0.03-span setting with both movement checks gave r = 0.620, two steady
windows and zero within 0.10 spans mean absolute height error. Its
simulated low, high, intermediate and small-rise holds settled to the
commanded tilt, with zero variation in the final second under imposed
timing error. The two recordings provide a check against actual Vernier
motion and stillness during uncued rest. Testing wearer-directed holds
and depth changes requires new recordings with Polar feedback.
[Reserved comparison](../docs/polar-tracking/control/index.md#can-measured-movement-keep-the-vibration-correction-out-of-holds)

### Beat-linked motion as a timing correction

Run `uv run analysis/benchmark_volitional_beats.py`. The available Polar
ECG lets us check whether a fast-motion detector finds heartbeats and
whether better beat timing would improve the breathing estimate.
Prior work used the strength and timing of beat-linked chest motion
to estimate breathing. [Pandia et al.](https://pubmed.ncbi.nlm.nih.gov/22986375/)

The accelerometer-only candidate band-passes 7–30 Hz in packet order,
measures trailing motion energy, and confirms a local maximum after
140 ms of samples. It releases the beat's features when the packet
containing the confirmation sample arrives. Each axis contributes log
power from three 100 ms windows around the maximum. Relative power
subtracts each axis's mean log power across the three windows to describe
the distribution within the beat. Both use a one-second trailing mean
and feed differences into the same fixed-center cross-wearer transfer
screen. Measured chest tilt still supplies the steady feedback level.

For comparison, extract ECG marks offline and estimate one time offset
per wearer from the 20 s setup segment. Within 160 ms on reserved trials,
394 of 428 ECG marks matched the accelerometer detector for Pilot 1
(92% recall, 88% precision). Pilot 2 matched 562 of 564 (99.6% recall,
99.5% precision). The ECG-timed diagnostic uses those shifted ECG marks
to choose the acceleration windows. It uses ECG and is ineligible as
an acceleration-only feedback method. These are matches to an automated
ECG detector on reconstructed timestamps.

| Joint selection | Vernier r, pilots 1 / 2 | PLV, pilots 1 / 2 | Rise gain, pilots 1 / 2 | Fall gain, pilots 1 / 2 | Level RMSE, pilots 1 / 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tilt alone | 0.338 / 0.595 | 0.817 / 0.884 | 0.59 / 1.26 | 0.58 / 1.20 | 0.513 / 0.350 |
| Accelerometer-timed power | 0.502 / 0.504 | 0.836 / 0.908 | 0.47 / 0.62 | 0.46 / 0.59 | 0.423 / 0.485 |
| Accelerometer-timed relative power | 0.519 / 0.565 | 0.861 / 0.911 | 0.94 / 0.72 | 0.93 / 0.68 | 0.689 / 0.487 |
| ECG-timed power, diagnostic | 0.530 / 0.528 | 0.857 / 0.909 | 0.46 / 0.62 | 0.46 / 0.61 | 0.417 / 0.483 |

Using ECG timing still left correlation near 0.53. Relative power
improved both wearers' rise and fall gains compared with accelerometer-timed
power. Its estimate of the absolute chest level was still inaccurate.
In the fixed-angle simulation, relative power reduced the largest
false movement during the synthetic burst from 0.111 and 0.180 to
0.010 and 0.005 of the setup scale. This is sensitivity to the specified
synthetic vibration and supplies no direct evidence about human holds.

### Does heartbeat shape add independent level information?

Run `uv run analysis/benchmark_volitional_morphology.py`. Heartbeat
vibrations can change with lung volume even during a hold. Published
multisensor work compared heartbeat shapes to respiratory timing.
This screen tests whether signed vibration shape from a single Polar adds
information about contemporaneous Vernier level.
[Lung volume and heartbeat shape](https://www.nature.com/articles/s41598-024-68590-6)
· [Multisensor heartbeat similarity](https://doi.org/10.1007/s13246-025-01657-4)

Use the same Polar-only beat detector as the power comparison. Keep the
signed acceleration on all three axes for 160 ms before and 140 ms after
the estimated beat, then divide the combined vector by its length. The
20-second setup uses observed tilt to identify high and low beats and
fit a fixed contrast between their mean shapes. It yielded 17 completed
beats in Pilot 1 and 24 in Pilot 2. At runtime, project the latest fully
received beat onto that contrast and average the past second. The fusion
uses fixed heartbeat weights of 0.15, 0.30 or 0.45. When the latest beat
is over 1.8 s old or missing after a packet dropout, use tilt alone.
Both pilots had a recent beat feature for over 99.8% of the post-setup
tracking time. The morphology-only diagnostic uses 0.5 when unavailable.

The two pilots provide 46 development and 24 reserved trials. The table
shows results for settings chosen on the development trials. The fusion
uses no cue, ECG or Vernier during tracking. Its direct tilt keeps a
positive weight and can move the combined output past the setup range.

| Fixed-center estimate | Vernier r | PLV | Level RMSE | Rise gain | Fall gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tilt alone, selected for level RMSE | 0.662 | 0.913 | 0.468 | 0.39 | 0.40 |
| Heartbeat shape alone | 0.232 | 0.527 | 0.475 | 0.43 | 0.44 |
| Tilt and heartbeat shape, selected for correlation | 0.654 | 0.871 | 0.659 | 0.64 | 0.66 |
| Tilt and heartbeat shape, selected for level RMSE | 0.488 | 0.754 | 0.351 | 0.41 | 0.40 |

To isolate the contribution of the beat feature, keep the same tilt
settings and replace beat shape with the setup midpoint. For the
level-error selection this gave RMSE 0.346, r = 0.671, PLV = 0.898 and
rise/fall gains of 0.21/0.22. Including morphology recovered more
excursion (0.41/0.40) and increased the error slightly while reducing
correlation to 0.488. For the correlation selection, adding shape
changed r from 0.662 to 0.654 and moved rise/fall gains from 0.59/0.61 to
0.64/0.66. The two comparisons show the trade-off at the same direct
tilt weight.

In the controlled hold simulation, a 0.45 heartbeat weight reduced a
posture bias of 0.50 normalized units to 0.275 when beat shape represented
the true held level. A separate disturbance that changed only heartbeat
shape by 0.50 produced 0.225 of false display movement during a steady
hold. The simulation tests this trade-off given ideal beat labels and
a specified disturbance. The recorded pilots do not establish that
cardiac vibration can distinguish voluntary holding from posture change.

### Native packet timing and four-second level holds

Run `uv run analysis/benchmark_volitional_packet_trend.py`. Add
`--external-holds <path-to-Breath_dataset_and_apps.zip>` to score
the public comparison recordings. [Download the original archive](https://doi.org/10.34808/ray2-4g53)

The tracking estimate uses the last Polar packet's measured level and
a slope fitted to distinct past packets at their recorded times. It can
project forward by the age of the latest packet and a fixed additional
interval. The guarded version reduces the slope when the newest two
packets disagree with the longer trend or the measured change falls.
If two successive measurements agree, its timing correction is zero.
An alternative blends the newest level with a trailing median as the
measured speed increases. Both levels are in the same fixed setup
scale. The median variants preserve a constant input after one window
and allow input above and below the setup levels.

The Polar screen compares 204 settings using the same 46 development
and 24 reserved pilot trials. It sets breath direction, offset and
scale during Polar-only setup. The development-selected correlation
leader reached r = 0.514 and PLV = 0.895. For matched comparisons
with fixed gain 1.2, packet sample hold reached r = 0.479, the 0.70 s
projection reached 0.511, the guarded projection reached 0.498, and
the adaptive median reached 0.452. The same guarded projection produced
rise/fall gains of 0.68/0.70 and had worse absolute level error than
the earlier posture tracker. The clean simulation recovered the exact
user-chosen high, low and intermediate levels within 0.8 s with the
guard. The unguarded projection still showed up to 0.345 absolute
error after that point.

For the independent stress test, read the archive's raw scalar signals
from the iNode Nav and WitMotion accelerometers with the corresponding
strain gauge. Use each stream's own first 20 s for its fixed scale
(5th-to-95th percentile span). Select nonoverlapping four-second windows
after setup where the gauge's 5th-to-95th percentile range is at most
10% of its setup span. The archive's supplied phase labels include
segments with substantial gauge motion. Window selection uses measured
gauge stability. These are quiet chest-level windows during hold tasks.
The files contain scalar data from different hardware and no airflow
verification. [Study methods](https://www.nature.com/articles/s41597-025-04625-5)

| Median four-second motion, as share of each stream's setup span | iNode Nav, 47 windows | WitMotion, 28 windows |
| --- | ---: | ---: |
| Strain gauge | 0.086 | 0.082 |
| Latest sample | 0.225 | 0.247 |
| Slope projection | 0.281 | 0.378 |
| Guarded slope projection | 0.267 | 0.357 |
| Trailing median | 0.072 | 0.325 |
| Adaptive median | 0.073 | 0.288 |

Both projections amplified typical movement relative to using the
latest sample. The median reduced it on iNode Nav and increased it on
WitMotion. These within-sensor comparisons show how clean simulated
plateaus can hide movement during measured human holds. Validation of
voluntary control, including fixed-level agreement, still requires
synchronized Polar and Vernier recordings during wearer-directed tasks.

### Compare separate timing offsets for rising and falling tilt

Run `uv run analysis/benchmark_volitional_asymmetric.py`. Fit a line or
quadratic through the newest observed level and recent samples. Use the
original packet timestamps for direct tilt and the causal 10 Hz output
clock for the existing fixed-center timing estimate. The local fit can
apply a short delay or forecast while the newest measured change agrees
with the fitted direction. Bound the adjustment by the size of that
newest change over the prediction interval. Two identical successive
readings remove the adjustment. The measured level keeps its fixed
gain and can move past either setup anchor.
[Local polynomial fitting on irregular samples](https://doi.org/10.1021/ac00005a031)

Compare 140 shared-offset settings and direct controls with 384
settings using separate rise and fall offsets. Both branches use the
same set of allowed offsets, from −0.35 to +0.70 s. Select settings on
46 development trials and score 24 reserved trials against the same
Vernier samples. These are exploratory repetitions from two wearers,
reused across benchmarks. The estimator takes its orientation from
Polar and the setup cue, then uses measured movement during tracking.

| Selection and matched control | Vernier r | PLV | Level RMSE | Rise gain | Fall gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Separate offsets, best development correlation | 0.654 | 0.844 | 0.426 | 0.327 | 0.340 |
| Same tilt, gain and zero added offset | 0.662 | 0.855 | 0.433 | 0.317 | 0.330 |
| Separate offsets, lowest development level RMSE | 0.617 | 0.905 | 0.386 | 0.318 | 0.330 |
| Same tilt, gain and zero added offset | 0.662 | 0.913 | 0.409 | 0.310 | 0.318 |
| Separate offsets, balanced shape, phase and extrema | 0.661 | 0.919 | 0.555 | 0.495 | 0.504 |
| Same tilt, gain and zero added offset | 0.662 | 0.913 | 0.565 | 0.504 | 0.516 |

In the engineering check, delay the rising movements by 0.70 s and
falling movements by 0.35 s. Separate forecasts reduced movement MAE
from 0.080 to 0.040 against a common forecast in the clean simulation.
With packet noise of 0.01 setup units, the high-hold MAE after one second
was 0.006 from holding the newest packet, 0.022 with the common forecast,
and 0.027 with separate forecasts. The clean simulation recovered the
same settled levels of 1.6 and −0.5 with all three settings. The
recorded trials show that the small gains in phase locking or level
error trade off against shape or amplitude. This remains a benchmark
option pending evidence from independently paced and held movements.

### Test how much timing can repair with fixed Polar heights

```powershell
uv run analysis/benchmark_retime_levels.py
```

Reconstruct vibration-corrected tilt on the original 10 Hz output
clock with its existing Polar setup and rest heights. Use the same
interior ticks, trimming a second off both ends of each scoring
window. This leaves an equal comparison for every timing allowance.
For a causal comparison, select a single delay from 0 to 0.5 s
using only the other wearer's earlier trials. Maximize signed
correlation among delays that increase their level RMSE by at most
0.01 setup spans. Both donors select zero delay.

For hindsight, allow each tick to reuse a Polar height within 0.2,
0.5 or 1 s of its own time. Compare using past heights only or heights
on both sides of that tick. An ordered fit minimizes absolute-scale
squared error to Vernier with the source index advancing by zero, one,
or two ticks per display step. It can hold or skip a sample while
keeping time in order. It retains the original measured heights.
A more permissive check allows any height between the lowest and
highest eligible measurements at each tick. The interval projection
gives the greatest correlation with that freedom and no continuity
requirement. Both checks use the complete measured Vernier reference
and apply to this input waveform and these timing allowances.

| Timing allowance | Mean r from ordered height matching | Maximum mean r in the unrestricted range | Minimum fixed-scale MAE in the range |
|---|---:|---:|---:|
| Recorded timing | 0.789 | 0.789 | 0.348 |
| Past 0.2 s | 0.793 | 0.822 | 0.320 |
| Past 0.5 s | 0.785 | 0.853 | 0.286 |
| Past 1 s | 0.760 | 0.878 | 0.245 |
| Within ±0.2 s | 0.810 | 0.861 | 0.295 |
| Within ±0.5 s | 0.825 | 0.917 | 0.236 |
| Within ±1 s | 0.844 | 0.959 | 0.166 |

With ±1 s, the ordered path reached r ≥ 0.90 in 10 of 24 trials,
with phase locking of 0.956 and mean upper/lower errors of
0.313/0.280 setup spans. The relaxed range permitted r ≥ 0.90 on
22 trials. With past heights only for one second, 12 trials could
individually reach r ≥ 0.90 in the relaxed range. The mean remained
below 0.90.

On the 12 later low, quiet windows, the closest ordered fit from the
past second passed both the mean height error and steadiness criteria
in one window. The bidirectional one-second fit passed zero. Test the
minimum possible mean level error and the smallest possible 5th–95th
percentile range individually with arbitrary selection inside the
bidirectional range. At most three windows could meet both thresholds.
With a pointwise height tolerance of 0.10 spans and a 5th–95th range
of at most 0.10 spans, only two were feasible. The median level error
fell from 0.470 to 0.295 spans with the best ordered fit in either
direction. These archived quiet periods establish a limit on retiming
this readout before testing actual wearer-directed holds.

### Compare the timing of breathing and sideways tilt

Run `uv run analysis/benchmark_relative_timing.py` on the two
original H10 and Vernier recordings. Split the fitted linear timing part
of vibration-corrected tilt along the breath-height direction and its
perpendicular. The first branch includes measured height. The second
adds a correction from sideways changes, with zero gain at a constant
tilt. Each branch uses the present tilt and five taps spaced 0.4 s apart.
The original fit used Polar data and the setup breathing cue. All
comparisons retain the vibration term, fixed scale and rest marks.

The breath-height filter's outermost zero had radius 0.539 and 0.789 in
the two pilots. Each sideways filter had its constant-rejection zero at
1 and all other zeros inside the unit circle. The linear branches are
already at minimum delay for their own magnitude responses. This result
concerns the linear filters, independently of packet delivery, the vibration
term and the mechanical response of the strap.
[MIT notes on minimum-phase and all-pass systems](https://ocw.mit.edu/courses/6-341-discrete-time-signal-processing-fall-2005/resources/lec03/)

Compare causal relative delays. Delay the breath-height branch by 0, 0.1,
0.2 or 0.4 s and sideways timing by 0, 0.1, 0.2, 0.4 or 0.8 s. Start past
history again after missing data. Select among these 20 settings on the 20
earlier trials. Two follow-up comparisons place the sideways zeros at
their conjugate reciprocal locations, preserving the response magnitude.
Choose the filter with the smallest delay at 0.1 Hz after reflecting one
real root or conjugate pair, or reflect all nonunit roots. Preserve the
constant-rejection zero and the sign of the low-frequency derivative. Both
calculations retain finite memory and a constant measured position settles
to the original height.

In the 24 reserved trials and later uncued rests, the selected 0.4 s
sideways delay improved phase locking and small-change direction. Quiet
motion was the interval between the 5th and 95th percentiles within each
four-second window. A pass requires both that interval and mean absolute
Vernier height error to be at most 0.10 setup spans.

| Readout | Vernier r | Phase locking | Peak / trough MAE | Median quiet width | Small changes / pace changes followed |
|---|---:|---:|---:|---:|---:|
| Vibration-corrected tilt | 0.778 | 0.933 | 0.367 / 0.323 | 0.351 | 19/51 · 2/65 |
| Selected 0.4 s sideways delay | 0.769 | 0.942 | 0.356 / 0.320 | 0.462 | 23/51 · 1/65 |
| One sideways root group reflected | 0.774 | 0.934 | 0.359 / 0.327 | 0.371 | 21/51 · 3/65 |
| All sideways nonunit roots reflected | 0.739 | 0.937 | 0.334 / 0.306 | 0.473 | 30/51 · 0/65 |

All settings passed zero of 12 quiet windows. With one reflected root
group, the sideways delay at 0.1 Hz went from 0.330 to 0.365 s and from
0.636 to 0.863 s. The unchanged readout had the highest waveform r. The
largest reserved r after adding an integer delay was 0.776 for adding only
0.1 s to the sideways branch.

In a simulation where the sideways correction led a disturbance of
measured height by 0.4 s, the matching delay removed the 0.260-span peak
error during the simulated holds. This tests that specific timing relation.
The pilot quiet windows came from uncued rests during Vernier-driven
feedback. The wearable phase comparison does not establish voluntary
hold or pace fidelity while the wearer sees Polar feedback.

### Use acceleration magnitude to correct directional interference

Run `uv run analysis/benchmark_volitional_gravity.py`. When motion is
mainly rotation, the accelerometer's direction changes and its magnitude
stays close to gravity. The new estimate tests whether deviations in
magnitude identify an added acceleration along an approximately fixed
direction in the sensor frame. [Accelerometer inclination model](https://www.analog.com/en/resources/app-notes/2020/07/22/16/49/an-1057.html)

Use the first 20 s of Polar setup to estimate the typical gravity
magnitude and learn an interference direction. The two fits use either
differences between successive 60 ms block means within each completed
packet or differences between successive packet means. Each fits the direction
that covaries with signed changes along the setup gravity vector.
For each later packet, remove its component along that direction.
Restore the component that puts the remaining vector on the learned
gravity sphere, on the same side as the setup orientation. Reduce
the correction near the tangent to the sphere, where a small error
can imply a large change in angle. Blend 25%, 60% or 100% of the
correction into the existing fixed-center tilt estimator. The estimate
uses the current completed packet and prior setup, with no tracking
input from Vernier or the target. [Benchmark](benchmark_volitional_gravity.py)

Select on 46 development trials and compare on the same 24 reserved
trials from the two pilots. Each row for the correction has a matched
control with the same gain, timing filter and smoothing. The two
directions learned from the same setup differed by 45° and 35° across
the two wearers.

| Selection and matched control | Vernier r | PLV | Level RMSE | Rise / fall gain |
| --- | ---: | ---: | ---: | ---: |
| Between-packet direction, balanced shape/phase/extrema | 0.691 | 0.883 | 0.492 | 0.430 / 0.448 |
| Same filter and gain without correction | 0.662 | 0.855 | 0.499 | 0.396 / 0.412 |
| Within-packet direction, lowest development level RMSE | 0.662 | 0.913 | 0.463 | 0.381 / 0.390 |
| Same filter and gain without correction | 0.662 | 0.913 | 0.468 | 0.388 / 0.397 |

The between-packet correction raised Pilot 1's correlation from 0.706
to 0.709 and Pilot 2's from 0.619 to 0.674. It improved directional
agreement on falls from 98.1% to 99.2%. The gain of the feedback
remained below half the Vernier movement between measured turns at the
selected setting. Increasing its fixed display gain from 0.8 to 1.4
raised rise/fall gains to 0.752/0.784 and increased level RMSE from
0.492 to 0.764.

In the simulation, supplying the correct interference direction
reduced mean absolute level error from 0.350 to numerical zero and
preserved the prolonged levels of 1.6 and −0.6. Supplying an oblique
direction caused residual error of 0.163. For acceleration tangential
to the gravity vector, the correction increased error from 0.587
to 0.597. The method retains steady, over-range tilt when the input
matches the calibrated gravity magnitude. Separating linear
acceleration from tilt still depends on the assumed direction, and the
two paced pilots do not establish its validity during voluntary holds.

### Compare fixed and movement-dependent smoothing

Run `uv run analysis/benchmark_volitional_smoothing.py`. Add
`--foster <directory-with-original-FOSTER-CSVs>` for the external
recorded plateau check. [FOSTER data and protocol](https://pmc.ncbi.nlm.nih.gov/articles/PMC12328590/)

Compare 207 settings and the published magnitude correction. Use the same
between-packet magnitude correction, breathing plane, setup scale and
pretrial posture weights for every setting. At 10 Hz, apply a fixed
exponential smoother, a trailing three-frame median followed by smoothing,
or an exponential smoother that reacts more quickly when Polar measures
faster motion. The two adaptive versions smooth the speed directly or
smooth signed motion before taking its magnitude. The latter responds less
to alternating changes. The smoother's time constant ranges from 0.06 s
to its configured maximum. The cutoff changes how quickly the output
approaches a measurement. The estimate can still settle at any input level.
[Speed-based adaptive filtering](https://gery.casiez.net/publications/CHI2012-casiez.pdf)

For each smoother, test gain 0.8, 1.1 and 1.4 with timing correction off or
with penalties 0.03 and 0.15. Fit the timing coefficients using the first
20 seconds of Polar setup and its cue. No cue or belt enters the tracking
estimate. Score the same 24 reserved trials after selecting on 46
development trials. The 0.12 s comparison uses the published filter's
penalty and gain. These pilots have been reused across method screens.

| Comparison | Vernier r | PLV | Level RMSE | Rise / fall gain |
| --- | ---: | ---: | ---: | ---: |
| Published 0.65 s smoothing, penalty 0.03 | 0.691 | 0.883 | 0.492 | 0.430 / 0.448 |
| Shorter 0.12 s smoothing, penalty 0.03 | 0.700 | 0.905 | 0.488 | 0.417 / 0.436 |
| Lowest development level error, 0.08 s and penalty 0.15 | 0.692 | 0.919 | 0.488 | 0.411 / 0.422 |
| Best development correlation among adaptive filters, signed motion with 1.1 s maximum and sensitivity 1.5 | 0.669 | 0.871 | 0.497 | 0.420 / 0.440 |

With simulated packets every 0.36 s, irregular ramps and noisy holds,
adapting to absolute speed with a 0.65 s maximum and sensitivity 1.5
reduced full-trace RMSE from 0.253 to 0.147 and hold RMSE from 0.058
to 0.053 versus fixed 0.65 s. Fixed 0.12 s reached full-trace RMSE
0.132 and hold RMSE 0.075. This simulation isolates smoothing before
the learned timing correction. The plateaus last 4.3 to 10.8 seconds.
The hold score excludes the first second of each plateau.

In the six FOSTER evaluation recordings, three had qualifying pairs of
four-second belt plateaus. The accelerometer polarity comes from the
first two recordings as in the original plateau check. Fixed 0.65 s,
fixed 0.12 s and the development-selected adaptive smoother gave median high-to-low gains of
1.83, 1.84 and 1.82. Median absolute plateau drift was 0.137, 0.136
and 0.133 setup spans. The median absolute lower-level errors all exceeded
2.55 setup spans. These are measurements from a different accelerometer
and belt. The modest timing gains in the Polar pilots and the simulated
hold improvements support carrying only the fixed comparison into the
next screening protocol. The existing live mode still needs a paired
wearer experiment to qualify peaks, troughs, holds and self-chosen pace.
[External plateau selection](#compare-fixed-readouts-on-independent-human-plateaus)

### Does Polar follow differences between two attempts at the same cue?

Pair reserved repetitions 5 and 6 within each wearer and each of the six
conditions. At each elapsed time, subtract the second belt reading from the
first and do the same for Polar. **Difference r** asks whether Polar captured
the changes specific to that attempt. **Difference gain** is the slope of
the Polar differences against the belt differences. A gain of 1 means a
one-unit increase in the belt difference corresponds to a one-unit increase
in Polar, on average. Neither measure adjusts the live output.
[Replay scores](https://georgefejer91.github.io/breathing-polar/?plot=control#control-benchmark-title)

Run `uv run analysis/benchmark_paired_deviations.py`. Match 4,787 shared
10 Hz ticks across the 12 pairs by trial elapsed time (largest mismatch
49 ms). Use the original zero-lag signals and fixed setup scales. Calculate
each correlation and slope within a pair, then average the 12 pair scores.
The smallest correlation between paired cues was 0.99946. Their mean
within-pair RMS difference was 0.0035 setup units, compared with 0.1148
for the measured belt. The cue row below is a scoring control.

Run `uv run analysis/plot_paired_deviations.py` to draw the fast Polar
estimate and belt differences for each of the 12 pairs. All panels use
the same vertical scale and show repetition 5 minus repetition 6.
[Matched-attempt plots](https://georgefejer91.github.io/breathing-polar/?plot=control#repeat-difference-plot)

| Estimate | Whole waveform r on matched ticks | Difference r | Difference gain |
| --- | ---: | ---: | ---: |
| Magnitude correction, 0.65 s | 0.692 | 0.196 | 0.214 |
| Same correction, gain 1.4 | 0.692 | 0.196 | 0.374 |
| Magnitude correction, 0.12 s | 0.700 | 0.182 | 0.195 |
| Guarded harmonic tracker | 0.860 | 0.035 | 0.019 |
| Recorded pacing cue alone | 0.938 | 0.008 | 0.006 |

For the 0.65 s correction, removing the small linear contribution of the
cue difference from both series gave difference r = 0.189. Pairing Polar
with its own belt attempt gave r = 0.692. Swapping the belt attempts within
each pair gave r = 0.669. Of 48 nominal breathing cycles, 20 showed a belt
depth difference of at least 0.05 setup units under both percentile-range
definitions (10th–90th and 5th–95th). All 20 came from Pilot 1. Polar ranked
the deeper attempt correctly in 12 of them. Across 64 two-second windows
where each one-second mean belt difference was at least 0.05 in the same
direction, Polar ranked the higher attempt correctly in 35. The median
gain was 0.092. Sixty of these windows came from Pilot 1. These comparisons measure repeat-to-repeat variation with
Vernier-driven feedback. Posture changes, sensor noise and responses to
feedback can all contribute. Neither pilot received marked instructions to
vary depth independently in these trials.

We also tested whether learning from the differences could improve feedback
for the other wearer. Run `uv run analysis/benchmark_deviation_transfer.py`.
The wearer supplying training data provided both Polar and Vernier. The
receiving wearer used a 30-second Polar range capture and the known phase of
a 20-second pacing cue to set the signed breathing direction. After setup
the estimator read only the receiving wearer’s Polar acceleration. A regression
learned how much to adjust direct tilt from the last 0.3, 0.8 and 1.5 s of
motion. The adjustment was limited to a quarter of the setup span and
settled to zero on steady input. The direct level retained its full range.
Fit on donor repetitions 1–3, choose gain and penalty on repetition 4 using
its level error and its differences from 1–3, then refit on 1–4. Score
repetitions 5 and 6 in the other wearer. The absolute-level and shuffled
controls use the settings chosen for the paired model. Training on paired
differences improved whole-waveform r from 0.389 for direct tilt at the
same gain to 0.466. Difference r reached 0.087, compared with 0.070 for
direct tilt, 0.041 for training on absolute levels and 0.078 for symmetric
shuffling of belt assignments. This transfer model remains experimental.

### Three-minute relaxation baselines

The original H10 and Vernier recordings each include two three-minute
periods marked as baselines, one after range setup and one after all 36
paced trials. The target stream has zero samples in all four periods.
The recordings preserve the sensor readings and markers. The exact
on-screen instruction and the wearers’ intended breath depths during
these periods are unknown.
[Full traces for both pilots](https://georgefejer91.github.io/breathing-polar/?plot=control#relaxation-baselines)

Run `uv run analysis/benchmark_pilot_baselines.py` for the scores and
`uv run analysis/plot_pilot_baselines.py` for the figure. Use the same
packet-available inference clock as the paced replay. Independently scale
each device using its original setup, interpolate the measured belt between
valid force samples, and carry the last paced trial’s posture weights
through the final baseline. Both final records had complete overlapping
sensor coverage, with 1,801 and 1,800 paired ticks. No baseline-specific
lag, polarity, offset or gain was fitted for the published fast readout.

| Final baseline | Vernier r | Phase locking | Rise gain | Fall gain | Mean Polar minus belt, setup units |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pilot 1, published fast readout | 0.570 | 0.968 | 0.869 | 0.852 | +0.927 |
| Pilot 2, published fast readout | 0.630 | 0.795 | 0.363 | 0.361 | +0.105 |

The detected belt peaks were a median of 6.3 s apart in Pilot 1 and 9.45 s
apart in Pilot 2. In Pilot 1 the fast estimate followed most of the belt’s
upward and downward excursion while sitting nearly a full setup span high.
In Pilot 2 it recovered about a third of the excursion. Switching off the
timing correction raised r to 0.700 in Pilot 1 and reduced it to 0.317 in
Pilot 2. A fixed principal-component direction derived from the earlier
Polar range setup gave final r = 0.679 and 0.436. Fitting the direction to the first minute
of baseline breathing instead gave 0.667 and 0.436 for the band-limited
direction and 0.572 and 0.430 after penalizing out-of-band motion. These
two pilots provide no consistent advantage for either timing choice or a
rest-trained breathing axis. Four-second holds and deliberate changes of
depth still require an independently marked wearer-directed session.

The figure generators use Matplotlib. The fixed-axis, redundant line-style
and narrow-screen checks followed the scientific visualization workflow in
[Kassis et al. (2026)](https://doi.org/10.48550/arXiv.2609.00065).

### Fixed Polar axes, acceleration magnitude and held levels

The [comparative report](../docs/polar-tracking/control/index.md) gives
the setup, settings and results of the alternative readouts on the same Polar
recordings. The [replay plot](https://georgefejer91.github.io/breathing-polar/?plot=control#axis-comparison)
overlays the fixed-scale estimates with Vernier on both final baselines.

- Run `uv run analysis/benchmark_blind_axes.py` to fit a fixed breathing
  direction from the first minute of rest. Compare second-order blind
  identification with setup-band principal components at gains 1 and 1.4.
- Run `uv run analysis/benchmark_translation.py` to add short-term motion
  inferred from acceleration magnitude to the fast readout. The report
  includes the tilt-only control at each setting, simulated four- and
  nine-second holds, and a fixed-orientation translation challenge.
- Run `uv run analysis/benchmark_repeat_setup.py` to compare an ordinary
  setup axis with sideways weights learned from two cued breaths. The report
  shows both pilots, the final uncued baselines, the static-only controls,
  and the effects of fitting the display gain and center to the setup
  cue. [View the calibrated-gain trial trace](https://georgefejer91.github.io/breathing-polar/?plot=control&readout=control_repeat_setup_gain#waveform-comparison)
- Run `uv run analysis/benchmark_paired_deviations.py --timing` to test
  same-cue difference agreement at 31 time shifts on identical ticks.
  The earlier-trial selection uses repetitions 2 and 3. Test-trial optima
  show how much a choice informed by the evaluation belts would gain.
- Add `--projection-matched` to the two-breath benchmark to fit the timing
  correction to the combined forward and sideways tilt used during feedback.
  Run `uv run analysis/benchmark_cue_control.py` to score the recorded cue on
  the same 24 trials and compare phase shifts between matched breath cycles.
- Run `uv run analysis/benchmark_repeat_setup.py --motion-alternatives` to
  compare the published timing readout with a local motion correction or
  a history reconstructed from completed native packets. Both use the same
  two setup breaths. The three-way comparison covers phase, rise and fall
  gains, repeat differences, and the final uncued baselines.
- Run `uv run analysis/benchmark_turn_sources.py` to compare offline
  peak marking, waveform smoothing and packet timing on both final rests.
  `uv run analysis/plot_turn_sources.py` draws the first 30 seconds of Pilot 2
  and the full three minutes of peak times. [Peak comparison](https://georgefejer91.github.io/breathing-polar/?plot=control#rest-peak-markers)
- Run `uv run analysis/benchmark_reference_belts.py "Dataset updated.zip"`
  on the original Alsagri et al. release to compare mid-chest PZT and upper-chest
  RIP with the lower Vernier belt in 104 people. Results use the published
  row alignment and recorded signs. [Original archive](https://doi.org/10.5281/zenodo.22101287)
- Run `uv run analysis/benchmark_reference_belt_fusion.py "Dataset updated.zip"`
  to test uncapped fixed combinations of those same upper- and mid-chest
  signals. Within each recruitment cohort, reserve two of every three people
  in numeric participant order. Select the relative weight and optional
  causal delays of up to one second on the other 34. On the 70 reserved
  people, the 25/75 mix without delays gave natural r = 0.717 and PLV = 0.909.
  The selected delayed mix gave paced r = 0.546 and PLV = 0.812. No tested
  combination passed both steadiness and height in any of the 56 quiet low
  windows. There were zero eligible high windows. JSON output includes
  peak/trough error, signed rise/fall gain, and separate steadiness and height
  counts. Physical tape travel and rotor angle are absent from this archive.
  [Two-belt results and calculation](../docs/polar-tracking/control/index.md#does-combining-two-chest-belts-improve-agreement-with-vernier)
- Run `uv run analysis/benchmark_uncued_breaths.py` to compare independently
  detected peaks and troughs with depth measured at Vernier turn times in
  both final baselines. `uv run analysis/plot_axis_comparison.py --breath-depth`
  regenerates the [44-breath figure and CSV](https://georgefejer91.github.io/breathing-polar/?plot=control#uncued-breath-depth).
- Run `uv run analysis/benchmark_axis_information.py` to measure the
  predictive information in raw XYZ, tilt, magnitude and six causal taps
  through 2 s. The same-wearer Vernier fits and in-window maxima are
  retrospective diagnostics. In both pilots the first reserved trial
  occurred at trial 20 and another condition’s fourth repetition came as
  late as trial 34. Use the explicitly chronological results when asking
  what could have been learned before the first reserved trial.
- Run `uv run analysis/plot_axis_comparison.py` to regenerate the two
  replay figures. They retain all 3,601 shared baseline ticks and their
  original time and level offsets.
- Run `uv run analysis/benchmark_signed_plateaus.py Breath_dataset_and_apps.zip --details`
  on the original public archive to inspect every labeled hold. The
  strain gauge supplies the labels and stability screen. Both inertial
  devices supplied scalar signals. The archive scripts offset raw class
  IDs by one for the published classification. Raw IDs 0 and 2 mark
  retention after exhalation and inhalation, respectively.
  [Original recordings](https://doi.org/10.34808/ray2-4g53) · [Study](https://www.nature.com/articles/s41597-025-04625-5)

### Compare whole waveforms and holds in the parallel breathing archive

Run `uv run analysis/benchmark_parallel_waveforms.py Breath_dataset_and_apps.zip`
on the [original download](https://doi.org/10.34808/ray2-4g53). This
comparison uses 14 paired scalar inertial and strain recordings and the
same independent 20-second setup scales as the labeled-hold analysis.
Compare the latest available sample and causal exponential smoothing
at 0.20 and 0.50 seconds. Freeze polarity as recorded and use the original
elapsed clocks. Measure signed r, independent respiratory cycle phase,
peak and trough error, and joint steadiness and height accuracy at high
and low strain levels. Select four-second windows using only the strain
trace. This permits testing actual steady sub-windows later in a hold,
including windows outside the first four seconds of a phase label.

The 0.20-second smoother reached r = 0.909 on the iNode inhale-and-stop
recording, with four of six high windows both steady and within 0.10
spans mean absolute error. On WitMotion exhale-and-stop it reached
r = 0.945, with nine of 13 low windows steady and none within the height
tolerance. The mixed recordings reached r = 0.326 and 0.416. The separate
offline half-second clock sweep reached 0.352 and 0.429. Two further
iNode wearers reached r = 0.462 and −0.218. This comparison checks the
transfer of fixed scalar processing across tasks. Testing H10 XYZ and
airflow-confirmed holds requires other recordings.
[Waveform and hold results](../docs/polar-tracking/control/index.md#does-strong-waveform-agreement-transfer-when-the-breathing-pattern-changes)

### Run the two-breath setup as live Polar feedback

Configure Polar Stream Mini to send raw H10 acceleration notifications to
the local OSC receiver. Use the actual OSC address, configured sample rate
and a new session filename. The two archived pilots used 100 Hz. Start the
tracker, then open the participant display in a second terminal.

```powershell
uv run analysis/polar_voluntary_tracker.py --two-breath-setup --osc-acc-address /H10_ACC --osc-acc-rate 100 --csv .for-ai-local/session-polar.csv --feedback-mapping polar_repeat_setup_gain
uv run analysis/polar_control_display.py --source-id session-polar --csv .for-ai-local/session-display.csv
```

The operator first marks comfortable low, middle and high levels for the
offline Vernier scale. After fitting, the tracker also reports what each
frozen mapping would show for the Polar readings at those marks. Check
their order when interpreting the run. Following the setup cue in the
opposite direction can reverse the readout. The Polar fit uses a separate 30 s comfortable
range capture followed by two ten-second breaths. The console announces
when to inhale and exhale during those two breaths. Tracking starts after
the settings are frozen. Select `polar_repeat_setup` for the fixed-gain
mapping or `polar_repeat_setup_gain` for the stronger sideways adjustment
with its midpoint and gain fixed from the two breaths. Both are emitted
on the comparison stream. The participant sees the selected one.

To compare the calibrated-gain and matched-timing readouts in the same session,
run the same acquisition command with `--projection-matched-timing` in place
of `--two-breath-setup`. Set `--feedback-mapping polar_projection_matched` to
show matched timing, or `--feedback-mapping polar_repeat_setup_gain` to show
the earlier calibrated-gain readout. Both emissions share each timestamp.
A synthetic H10 packet run held high, middle and low outputs at 1.263,
0.507 and −0.249 in their final seconds and the display blanked during a
dropout. [Archived wearer results and timing calculation](https://georgefejer91.github.io/breathing-polar/polar-tracking/control/#matched-timing)

For rest-adjusted tilt, collect the same 30 s range, then 180 s of quiet
breathing, followed by two ten-second paced breaths. Both readouts use the
same frozen tilt direction, gain and timing correction. Select the range
midpoint (default) or `polar_stage_cue` for the midpoint of the two setup
breaths. The comparison stream records both readouts in that order.

```powershell
uv run analysis/polar_voluntary_tracker.py --rest-adjusted-setup --osc-acc-address /H10_ACC --osc-acc-rate 100 --csv .for-ai-local/rest-polar.csv --feedback-mapping polar_stage_range
uv run analysis/polar_control_display.py --source-id rest-polar --csv .for-ai-local/rest-display.csv
```

Changing the midpoint moves the whole trace vertically. In both cases the
participant can move the signal past the setup range or maintain a steady
tilt. In a real-time test with simulated H10 packets, the range-midpoint
display showed 1.263, −0.271 and 0.496 near the ends of the high, low and
middle plateaus. It blanked when packets stopped and returned to 0.496
when the middle tilt resumed. The software output and the worn strap
answer different questions. Wearer-directed box breathing with this
display awaits a recording.
[Archived performance, setup calculation and replay](https://georgefejer91.github.io/breathing-polar/polar-tracking/control/#does-resting-posture-help-during-setup)

To show the pause-trained estimate, use the same physical setup. The tracker adds four-second pauses to a copy of the two setup breaths in memory, then fits the timing adjustment using both versions. During tracking it calculates the level from incoming Polar packets. The comparison stream records the original paced-midpoint estimate first and the pause-trained estimate second. The latter is the default display mapping for this option.

```powershell
uv run analysis/polar_voluntary_tracker.py --pause-augmented-setup --osc-acc-address /H10_ACC --osc-acc-rate 100 --csv .for-ai-local/pause-polar.csv
uv run analysis/polar_control_display.py --source-id pause-polar --csv .for-ai-local/pause-display.csv
```

Run `uv run analysis/benchmark_setup_tempo.py` to reproduce the reserved trial table and known-angle four-second holds at three simulated rates. In a separate wall-clock test, synthetic OSC packets drove the participant display to 1.255 during the high hold and −0.280 during the low hold. The display blanked during packet loss and recovered at the middle level (0.488). Both live readouts matched their archived calculations within 10⁻¹⁴ across 62,421 post-setup ticks from the two pilots. Signed r against Vernier reached 0.757 with a PLV of 0.925. The wearer recordings still showed movement during all 18 low, quiet belt intervals. [Setup comparison and plotted readout](https://georgefejer91.github.io/breathing-polar/polar-tracking/control/#does-adding-pauses-to-the-setup-help)

To set the height offset from two designated normal-depth breaths, use the normal-midpoint option. If the original two paced breaths were at normal depth, enter `same` at the prompt. Otherwise, settle into the tracking posture, press Enter, then follow the two normal-depth cues after six seconds of sensor warm-up. This fixes one additive adjustment to the original estimate. The two LSL comparison channels are `polar_stage_pause` and `polar_stage_normal_center`. Selecting either one preserves the other's recording, and the setup sidecar stores the designated interval and the actual shift.

```powershell
uv run analysis/polar_voluntary_tracker.py --normal-midpoint-setup --osc-acc-address /H10_ACC --osc-acc-rate 100 --csv .for-ai-local/normal-polar.csv
uv run analysis/polar_control_display.py --source-id normal-polar --csv .for-ai-local/normal-display.csv
```

To compare the normal-midpoint readout with feedback designed for a four-second hold, use the same setup with `--hold-stable-setup`. The usual normal-midpoint feedback is shown by default. This command selects the alternative for the display.

```powershell
uv run analysis/polar_voluntary_tracker.py --hold-stable-setup --osc-acc-address /H10_ACC --osc-acc-rate 100 --feedback-mapping polar_hold_stable --csv .for-ai-local/hold-polar.csv
uv run analysis/polar_control_display.py --source-id hold-polar --csv .for-ai-local/hold-display.csv
```

Both `polar_stage_normal_center` and `polar_hold_stable` are recorded together on the same ticks. For each fresh packet, the alternative computes the height that this three-axis reading would produce if held steady. Feedback may move at most 0.05 setup spans to either side of that height. With identical packet readings it therefore stays within 0.10 spans of the first emitted level. A new measured tilt can move the steady height above or below the setup guides. Stale input blanks both readings. Real four-second breath holds under this feedback still need wearer testing.

On the 24 archived reserved trials the offset adjustment reduced overall level RMSE from 0.785 to 0.618 setup spans. One wearer supplied the entire improvement. Run `uv run analysis/benchmark_normal_setup.py` for the common post-setup comparisons, `uv run analysis/benchmark_turn_levels.py` for the original peak and trough error breakdown and `uv run analysis/benchmark_setup_tempo.py --compare-level-scale` for the strictly increasing three-anchor scales. [Normal-breath setup, amplitude and quiet-window results](https://georgefejer91.github.io/breathing-polar/polar-tracking/control/#can-a-second-normal-breath-setup-correct-the-height)

### Try the live gain and marked-rest adjustment

For a development session, start the tracker and the participant display in
separate terminals. Use the actual OSC address and sample rate configured in
Polar Stream Mini. The example uses a fresh session name and selects the
adjusted Polar readout for the participant.

```powershell
uv run analysis/polar_voluntary_tracker.py --rest-gain-setup --osc-acc-address /H10_ACC --osc-acc-rate 100 --feedback-mapping polar_rest_gain --csv .for-ai-local/rest-gain-polar.csv
uv run analysis/polar_control_display.py --source-id rest-gain-polar --mapping compressed --csv .for-ai-local/rest-gain-display.csv
```

1. Follow the normal-midpoint setup above, including the low, middle and high reference marks, 30 s range, 180 s quiet rest, paced setup and normal-depth designation. The three reference marks let the offline scorer put Vernier on its own scale. The tracker needs only Polar.
2. At the prompt, mark ten seconds of comfortable rest. The median Polar height becomes the fixed reference. Then follow two further ten-second normal breaths. The ratio of the setup cue's height range to the measured Polar range sets one positive gain for the session. These two captures each have six seconds of warm-up.
3. During tracking, the adjustment multiplies the change from the most recent marked rest by that gain and adds the first rest height. A fresh session starts with the same height for both rests. An operator can type `rest` and press Enter **between scored blocks** to mark a new ten-second reference. During the mark the adjusted channel goes blank. A complete capture restores it. A rejected capture requires another explicit mark. Ordinary tracking never initiates a mark.

The comparison stream contains `polar_stage_normal_center` and
`polar_rest_gain` in that order. Omitting `--feedback-mapping` shows the
original normal-midpoint readout. Both outputs continue to use a fixed
scale between marks. The adjusted number can pass either setup guide. The
participant display shows exact linear displacement in its central range
and compresses further movement into the outer margins. It records the
displayed displacement separately from the emitted number.

Keep the `.rests.jsonl` file with the Polar `.setup.json` sidecar, including
when the operator makes no further marks. The [XDF exporter](#prepare-a-wearer-control-xdf-for-scoring)
checks each adjusted emission against the parent channel, frozen gain and
rest log. It checks the median against the original observations when the
whole capture is in the XDF. Its CSV includes `polar_rest_gain_epoch` at each
change of calibration. Zero means the adjusted channel is disarmed. The
wearer-control scorer reports a block crossing a mark as unscored. Review
the recorded block boundaries to compare rises, falls and holds within one
armed calibration.

Run `uv run analysis/verify_rest_gain_live.py` to reproduce the **9,579**
reserved paced and **8,203** uncued pilot samples using the incremental
tracker. Add `--box-check` to simulate four-second rises, high holds, falls and low holds at half, once and twice each wearer's measured normal tilt range, keeping the original calibration and packet cadence. Run `uv run analysis/plot_rest_gain_box.py` to regenerate the two replay figures at normal range. Use `uv run analysis/benchmark_marked_rest_offset.py --write-replay` to regenerate the trial anchors, frozen gains and belt scores for the selectable live readout. The browser applies each wearer's adjustment to their published normal-midpoint samples before averaging. [Play measured Polar and Vernier](https://georgefejer91.github.io/breathing-polar/?plot=control&readout=polar_rest_gain&pilot=1&condition=normal&repeat=5#waveform-comparison) · [Simulated box breath](https://georgefejer91.github.io/breathing-polar/?plot=control#rest-gain-box) · [Method and pilot results](https://georgefejer91.github.io/breathing-polar/polar-tracking/control/#can-i-try-the-rest-adjustment-as-live-polar-feedback)

Rebuild the direct-tilt overlay for the same 18 low, steady Vernier intervals with `uv run analysis/benchmark_quiet_components.py --write-direct`. It rechecks the published interval clocks and full feedback levels before exporting direct tilt at the original 40 samples per interval. Run `uv run analysis/benchmark_pause_memory.py` to compare shorter lag histories, `uv run analysis/benchmark_normal_setup.py --two-normal-pairs` for repeated normal-depth setup, `uv run analysis/benchmark_setup_arc.py` for closest-path projection and `uv run analysis/benchmark_paired_angular_depth.py` for measured 3D angular excursion at paired breaths. [View tilt with and without timing correction](https://georgefejer91.github.io/breathing-polar/?plot=control&quiet=control_stage_normal_center&direct=1&quietZoom=1&quietWindow=2-final-108#quiet-window-replay)

To reproduce the correlation and control comparisons, run these scripts from the repository root.

| Command | Result |
|---|---|
| `uv run analysis/benchmark_feedback_span.py` | Compare the best per-trial linear fits to Vernier using the original 16 Polar traces (mean r = 0.899266) and the 17th readout with limited timing adjustment added (0.90154). With the 17 waveforms, using repeat-5 weights on repeat 6 gave 0.73290. Includes the original bank’s checks on rounding, shared rhythm and same-cue differences. |
| `uv run analysis/benchmark_turn_stops.py` | Simulate four seconds of fresh, identical H10 readings after 142 measured peaks and troughs. Compare the normal midpoint, direct tilt and limited timing adjustment on maximum departure from entry, settling time and quiet-window counts. |
| `uv run analysis/benchmark_stop_training.py` | Refit the ten timing coefficients using the first two Polar setup breaths. Give equal weight to preserving the setup waveform and limiting four-second drift, with a ridge penalty of 0.03 times the trace of the setup history’s second-moment matrix on the change in coefficients. Compare 24 paced trials, 142 simulated stops, measured quiet intervals and uncued movements. |
| `uv run analysis/benchmark_stop_training.py --hard-entry-limit` | Fit the same ten timing coefficients with a 0.10-span limit at all 40 updates after each of 180 setup stops per wearer. Reports the smallest achievable bound in setup and tests how the fitted coefficients perform at later stops and on the recorded Vernier waveform. |
| `uv run analysis/benchmark_adaptive_feedback.py` | Compare fixed and speed-adaptive smoothing of the marked-rest feedback or latest packet tilt. Select by repetition number and score reserved paced trials and uncued blocks. Add `--chronological` to restrict development to trials completed before the first reserved trial. Includes four forward-and-backward filters as a delay-free offline diagnostic. [Methods and measured results](../docs/polar-tracking/control/index.md#can-speed-adaptive-smoothing-preserve-breath-depth-and-holds) |
| `uv run analysis/benchmark_native_correction.py --vernier-diagnostic` | Compare packet-average differences with slope and curvature from the last 12 or all 36 native readings. Select strictly before the first reserved trial. The optional diagnostic fits earlier Vernier to all native deviations and scores the reserved paced trials. [Native packet comparison](../docs/polar-tracking/control/index.md#does-motion-within-a-polar-packet-improve-feedback) |
| `uv run analysis/benchmark_contextual_timing.py` | Compare direction-dependent timing weights and corrections updated only when the settled strap height changes. Report paced agreement, real quiet intervals and four-second constant-packet stops. Test approach from above and below to the same angle. [Timing and hold repeatability](../docs/polar-tracking/control/index.md#can-a-still-strap-keep-the-feedback-at-the-same-height) |
| `uv run analysis/benchmark_packet_latency.py` | Reuse the same 100 Hz H10 samples with shorter modeled bundles and compare a timing correction weighted by actual packet motion. Add `--spread-overlaps` to check a different reconstruction of overlapping native timestamps. [Packet delivery comparison](../docs/polar-tracking/control/index.md#would-faster-delivery-from-the-polar-strap-improve-feedback) |
| `uv run analysis/export_control_replay.py` | Rebuild the selectable `control_hold_stable` waveform and leaderboard alongside the other Polar readouts. Its ±0.05-span limit follows the settled height of the latest fresh packet. [Methods and measured results](../docs/polar-tracking/control/index.md#can-polar-limit-movement-after-a-stop) |
| `uv run analysis/plot_turn_stops.py` | Rebuild [the simulated-stop figure](https://georgefejer91.github.io/breathing-polar/?plot=control#turn-stop-simulation) from the two original recordings. |
| `uv run analysis/benchmark_timing_strength.py` | Compare the strength learned from normal/color setup breaths with the best retrospective timing weight on each reserved trial. |
| `uv run analysis/benchmark_feedback_mix.py` | Fit weights on the other wearer’s repetitions 1–4, repeat using only trials before that wearer’s first reserved trial, and score the receiving wearer on the public paced and quiet replays. |
| `uv run analysis/plot_feedback_span.py` | Rebuild the desktop and phone figures, `docs/replay/pilot-feedback-span.svg` and `pilot-feedback-span-mobile.svg`, from the full-precision benchmark. |

The span, timing and figure commands use the original `data/xdf-csv` exports. The donor comparison uses the released `docs/replay` assets. The per-trial projection uses Vernier from the same trial to calculate a retrospective upper bound. [Trial figure](https://georgefejer91.github.io/breathing-polar/?plot=control#feedback-span) · [Methods and measured control outcomes](https://georgefejer91.github.io/breathing-polar/polar-tracking/control/#can-combining-the-polar-waveforms-reach-090)

The packet log records device endpoints, host receipts and input quality.
The host receipt serves as the latest-sample availability proxy. The
display records its own redraws and clipping. For a wearer run, record the
Polar and comparison outputs, display, Vernier, independent airflow and
opportunity markers in the same XDF. Follow the [shared-clock export](#prepare-a-wearer-control-xdf-for-scoring)
and [wearer-control scoring](#score-a-wearer-directed-recording) procedures.

### Score a wearer-directed recording

Run the [wearer-control scorer](score_wearer_control.py) on one recording at
a time. The thresholds in this command are examples for development.
Freeze the output age, the minimum meaningful belt movement and settling
time before collecting confirmation data.

```powershell
uv run analysis/score_wearer_control.py session-samples.csv events.json --export-audit session-export.json --settle-s 0.8 --max-age-s 0.25 --min-excursion 0.10
```

`samples.csv` has the header `time_s,source,level,clipped`. Each row is
one observation. Use `vernier` at the measured sample time, `polar` at
actual output emission, and `display` at the logged display time. Use the
qualified shared clock from acquisition. Timestamps must increase within
each source. Store levels on the independently fixed setup scales where
0 and 1 mark the low and high anchors. Keep actual values outside that
range. Use the same level units for the visible feedback. Record a
clipping flag of 0 or 1 for each available display frame. Leave the flag
blank on the other sources. Record intentional unavailable observations
with a blank level and blank clipping flag. The scorer compares each
Vernier sample to the most recently available estimate and leaves expired
or explicitly missing output unscored as a waveform value. Coverage
includes those times. It applies no lag optimization or fitted rescaling.

`events.json` contains block windows and independently determined event
times. Use one block per posture, refit or pace segment you intend to
compare. The reviewer determines hold and transition bounds from the
reference streams while blinded to Polar. The cue can locate a block.

```json
{
  "blocks": [
    {
      "name": "box-1",
      "condition": "seated",
      "start_s": 120,
      "end_s": 136,
      "events": [
        {"kind": "transition", "label": "large", "start_s": 120, "end_s": 124},
        {"kind": "hold", "label": "high", "start_s": 124, "end_s": 128, "airflow_verified": true},
        {"kind": "transition", "label": "large", "start_s": 128, "end_s": 132, "after_hold": true},
        {"kind": "hold", "label": "low", "start_s": 132, "end_s": 136, "airflow_verified": true}
      ]
    },
    {
      "name": "free-pace-1",
      "condition": "seated",
      "start_s": 146,
      "end_s": 196,
      "score_cycles": true
    }
  ]
}
```

For each Polar or display output, the report includes signed correlation,
Lin's concordance (`ccc`), mean signed height error (`level_bias`),
root-mean-square level error, sample coverage, observed levels beyond the
setup range, and display clipping. Transitions record the same-time gain, a failure
status and the delay to reaching 25% of the measured Vernier movement.
The 25% cutoff defines a missed change for the development report.
Report the full gains and prespecify acceptable gain before
confirmation. Depth ordering counts whether larger measured moves
produced larger output in each direction.
Holds report error against the belt, signed drift, variability and
coverage after the chosen settling time. Treat a hold as physiologically
confirmed only when the independent airflow review verified it.

For any reviewed hold lasting at least four seconds,
`four_second_windows` scores the first and fourth seconds independently
of the settling-time setting. It reports the median level, median signed
height error and 95th-percentile absolute height error against Vernier
for the emitted signal and display. Each error requires continuous
coverage across that second.
Blank display frames between two Vernier samples still break
coverage. The error stays undefined in that case, and the report keeps
paired sample coverage and the number of clipped frames. The upper
boundary of each one-second interval belongs to the following interval.

The `--export-audit` option compares the original XDF fingerprints
from the waveform export and blinded review, and checks the samples
CSV against the saved export. Reports retain the Polar and display
source IDs. Manually annotated development files can still use the
scorer without the audit.

The per-block `signed_plateau_contrast` compares how far apart the user
held the display after inhaling and after exhaling. Mark hold events
`high` and `low`, optionally numbered as `high-1` and `low-2`. For each
airflow-verified hold lasting at least four seconds, use the median level
from the chosen settling time until just before the four-second mark.
Each bout counts once toward its state’s median. Subtract the low median
from the high median, then divide each output’s separation by the
concurrent Vernier separation. Inspect each state’s 5th–95th percentile
motion range and coverage alongside that gain. An absent state,
incomplete continuous coverage, overlapping windows or inadequate
positive belt separation leaves the gain undefined with a reason. The
report scores the actual display separately from the emitted Polar level
so clipping stays visible.

Set `score_cycles` for free or otherwise cyclic segments. The scorer
interpolates phase from trough to peak to trough independently in each
stream, on the recorded clock, skipping explicit gaps and gaps longer
than 0.25 s at the nominal 10 Hz reference rate. It reports phase
locking and mean phase difference together, phase support, peak and
trough error, cycle count and median pace. Compare successive
wearer-chosen pace blocks directly. This scoring needs no metronome
template. [Respiratory phase from waveform landmarks](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1014672)

`cycle_depth` scores how much each output moved between the Vernier
troughs and peak. It reports complete-cycle count, signed depth
association, depth error, direction counts and median gain for rises
and falls. `peak_levels` and `trough_levels` report the number of unique
reference turns, signed bias, and mean absolute height error on the same
complete cycles. A shared trough between two consecutive breaths counts
once. A blank or stale native output breaks phase and depth
coverage even if it falls entirely between two Vernier ticks. In a
six-cycle test with identical input waveforms, a single blank display
frame reduced complete depth coverage to five cycles. The sampled
waveform correlation stayed at r = 1.000.

#### Compare waveform agreement and height on the reserved pilots

```powershell
uv run analysis/benchmark_reserved_level_agreement.py
```

Score 46 published readouts before trial gain against the same Vernier
samples as the 24-reserved-trial leaderboard. Use recorded 10 Hz ticks
and the existing matched trial windows. Detect complete
trough–peak–trough cycles with a minimum excursion of 0.10 setup spans.
All 24 windows contributed at least one of the 85 complete reference
cycles. Summarize each method by taking the median across repeats 5 and
6 within each pilot and condition, then the equal-weight mean across all
12 cells. The table shows selected rows from this exploratory diagnostic.

| Readout | Signed r | Lin's CCC | Peak / trough bias (setup spans) | Rise / fall gain |
| --- | ---: | ---: | ---: | ---: |
| Paced harmonic · Unguarded | 0.864 | 0.671 | −0.245 / +0.237 | 0.453 / 0.471 |
| Detected sideways step · half correction | 0.785 | 0.522 | +0.240 / +0.231 | 0.951 / 0.984 |
| Multiple Polar setups · median gain | 0.778 | 0.551 | +0.121 / +0.261 | 0.774 / 0.799 |
| Posture correction · full | 0.764 | 0.541 | +0.183 / +0.149 | 0.987 / 1.006 |

The unguarded harmonic readout ranked highest by both signed correlation
and concordance. Its peaks were too low and its troughs too high, with
roughly half of the Vernier excursion. Full posture correction preserved
approximately the measured excursion in both directions. Its mean height
was 0.193 setup spans above Vernier. The pilots viewed Vernier feedback.
Use the paired waveform and depth measures again in the separate
Polar-feedback wearer recording.

#### Check fixed height corrections on later trials

```powershell
uv run analysis/benchmark_pilot_height_transfer.py
```

Use the 46 published readouts and the same 24 reserved test windows,
before trial gain. Fit three diagnostic adjustments on earlier paired
Polar and Vernier samples. The offset alone matches the mean level.
The least-squares fit minimizes squared waveform error with a positive
slope. The variance-matching fit uses the ratio of Vernier to Polar
standard deviation and matches the mean level. Keep each adjustment
fixed through the reserved trials. Repeat the test using coefficients
from the other pilot's earlier recordings.

The fits use only the common finite waveform samples before each pilot's
first reserved trial, omitting setup. They include 11 earlier trials for
Pilot 1 and 17 for Pilot 2. Pilot 1's earlier common set excludes deep
breathing with feedback. Use the same equal-weight pilot-and-condition
aggregation as the reserved height screen. These paired fits are diagnostic
and require Vernier on the training recordings.

| Readout and adjustment | Lin's CCC | Level RMSE (spans) | Rise / fall gain |
| --- | ---: | ---: | ---: |
| Paced harmonic · Unguarded | 0.671 | 0.190 | 0.453 / 0.471 |
| Unguarded harmonic with earlier same-pilot variance match | 0.794 | 0.178 | 0.900 / 0.937 |
| Posture correction · full | 0.541 | 0.374 | 0.987 / 1.006 |
| Full posture correction with earlier same-pilot least squares | 0.425 | 0.232 | 0.267 / 0.274 |
| Detected sideways step · half correction | 0.522 | 0.381 | 0.951 / 0.984 |
| Sideways half correction with the other pilot's earlier offset | 0.604 | 0.315 | 0.951 / 0.984 |

All three adjustments leave signed correlation unchanged for every
readout. Least squares reduced height error for full posture correction
while shrinking the user's observed excursion to about 27% of the belt's.
The transferred offset retained the sideways correction's excursion, but
changed peak/trough bias from +0.240/+0.231 to −0.099/−0.107 spans. This
diagnostic separates level calibration from waveform timing and shape.
The fitted parameters are outside the Polar-only tracking comparison.

#### Align independently detected Polar and Vernier turns

```powershell
uv run analysis/benchmark_pilot_turn_alignment.py
```

Use the 46 published traces before trial gain and the same 24 reserved
windows. Detect complete trough–peak–trough cycles separately in each
trace. Require at least 0.10 setup spans of movement on each leg and
continuous coverage on the original clock. Match peaks and troughs in
order within 0.5, 1 or 2 seconds, maximizing the number of matches and
then minimizing total absolute timing differences. Accept a paired breath
when its three matches are the three turns of a single Polar breath.

For each paired breath, map the reference inhale and exhale intervals
linearly to the corresponding Polar intervals. The operation retains
the measured Polar heights at its turns. Compare signed Pearson r on
the exact same pooled reference ticks before and after alignment. Shared
trough ticks count once in the waveform calculation. The reported
rise and fall gains use the paired turn heights for each breath. Each
method has its own matched subset and the report gives its coverage.

| Readout | Detected Polar breaths | Matched of 85 Vernier breaths within 1 s | Original r on matched ticks | Aligned r on those ticks |
| --- | ---: | ---: | ---: | ---: |
| Paced harmonic · Unguarded | 68 | 41 | 0.900 | 0.911 |
| Multiple Polar setups · median gain | 139 | 17 | 0.795 | 0.771 |
| Posture correction · full | 168 | 13 | 0.787 | 0.784 |
| Detected sideways step · half correction | 169 | 12 | 0.820 | 0.815 |

With a two-second tolerance, unguarded harmonic matched 60 of 85 breaths.
Its r went from 0.866 to 0.910 on those ticks, and its matched rise and
fall gains were 0.449 and 0.481. The stricter one-second subset was
already at r = 0.900 before alignment. On that subset, the median signed
lag of the Polar peak was +0.10 s and the median absolute lag was 0.40 s.
Median rise and fall durations differed by +0.30 s and −0.30 s from
Vernier's. The three fixed-scale readouts
in the table had more detected cycles than the belt and far fewer fully
matched breaths. These are exploratory waveform diagnostics using the
later recorded turns. The whole-window leaderboard uses original timing,
and the wearer study still needs to test holds and voluntary pace.

#### Test causal filters for extra Polar turns

Run `uv run analysis/benchmark_polar_turn_filters.py`. The command reconstructs
the fixed-scale sideways half correction from the two pilot exports and prints
aggregate scores for 28 trailing filters on the 10 Hz emission clock. The
correction uses Polar-only setup and tracking. The filters read only its emitted
levels. They keep each missing tick and start fresh at the next finite value.

- Median lengths are 3, 5, 7, 9, 13 and 17 ticks.
- The extrema filters average two paths. One takes a trailing minimum and then
  a trailing maximum. The other reverses the order. The windows are 2, 3, 4, 5,
  7 and 9 ticks in both paths. Each path works on the previous stage's outputs.
- The bilateral average uses 5, 9, 13 or 17 ticks. Its age weight is
  `2**(-2*age/(ticks-1))` with age in ticks. Multiply by a Gaussian weight based
  on distance from the median of the last three ticks, then normalize the
  weights to sum to one. The width is 0.04, 0.08, 0.16 or 0.32 setup spans.

At the start of a finite run, fill the preceding history with the first observed
level. The filters have no absolute ceiling and return a constant input after
the previous levels leave the window. A sustained step from one held level to
another eventually has unit gain.

Choose each family's setting using the number of complete trough–peak–trough
breaths matched within 1 s on 20 trials before the first reserved repetition.
Both legs must span at least 0.10 setup spans on each trace. Break selection ties
with higher signed Vernier correlation and then lower combined peak and trough
MAE. Summarize the median trial score within each observed condition for each
pilot, then average the observed conditions and weight the two pilots equally.
The earlier split has eight trials for Pilot 1 and twelve for Pilot 2. Pilot 1
has no deep color-target trial after the fixed setup and before the first
reserved trial. A second selection checked for no loss in earlier correlation,
PLV, peak or trough MAE, or either gain's distance from one. It selected the
unfiltered trace.

| Earlier-selected readout | Polar breaths, reserved | Matched of 85 | Vernier r | PLV | Peak / trough MAE, spans | Rise / fall gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unfiltered sideways half correction | 169 | 12 | 0.785 | 0.932 | 0.357 / 0.297 | 0.951 / 0.984 |
| Median, 9 ticks | 83 | 28 | 0.735 | 0.934 | 0.312 / 0.324 | 0.881 / 0.870 |
| Extrema, 5 ticks per stage | 100 | 20 | 0.733 | 0.933 | 0.312 / 0.327 | 0.888 / 0.869 |
| Bilateral, 13 ticks, width 0.32 spans | 80 | 30 | 0.750 | 0.939 | 0.319 / 0.317 | 0.874 / 0.860 |

The 24 reserved trials cover all six conditions for both pilots. Compute PLV
with the replay leaderboard's band-pass and Hilbert calculation. Measure level
and gain at the recorded Vernier turns and correlation on the shared original
score span. Every tested filter lowered full-window r relative to the unfiltered
trace. In later uncued blocks the same four settings recovered 1, 2, 2 and 0 of
65 measured pace changes, respectively. All four failed the joint limit in all
12 low quiet windows. That check requires both the Polar 5th–95th range and the
mean absolute error against Vernier to be at most 0.10 spans over four seconds.
These are belt-quiet intervals recognized after recording. The pilots used
Vernier feedback.

To test the timing cost, try fixed offsets from −0.8 to +0.8 s in 0.1 s steps
on the earlier trials. Positive shifts read a later Polar value at each Vernier
tick. Compare shifts on the same reference ticks with eight ticks removed from
each end, then freeze the winning offset for the 24 reserved trials. The selected
bilateral filter reached the upper test bound of +0.8 s. Its reserved r rose
from 0.760 to 0.805, compared with unfiltered r of 0.795 on the same shortened
unshifted windows. The earlier-selected +0.5 s shift lowered the unfiltered
trace to 0.784. The positive shifts use future samples. Even with that access,
the result remained below the 0.90 goal.

In a generated waveform, all selected filters retained four-second holds above
and below setup and fully recovered the 0.06-span level adjustments by the
fourth second with clean 10 Hz input. A second simulation samples 0.36 s packets
with 0.02 to 0.16 s delivery delays and alternating ±0.18-span spikes every
11 packets. The unfiltered and bilateral traces gave worst first-second hold
MAEs of 0.143 and 0.300 spans. During the variable-pace segment their waveform r
was 0.875 and 0.724. The bilateral filter reduced worst fourth-second movement
from 0.180 to 0.075 spans but exaggerated the low-level adjustment to 1.54 times
its true size. Retain the existing replay and live comparators for prospective
testing.

#### Score response timing after a hold

Use `after_hold` for a transition marked as a release. The `hold_release`
result identifies the previous reviewed hold in the same block, its
airflow verification, and the time between the end of the hold and
the start of the transition. It flags overlap and any rejected
opportunity between them. Keep these cases separate from releases
after a verified hold when reviewing response delays.

Use the first and last Vernier samples in the reviewed transition to
set the direction and size of the reference movement. Find the first
Vernier sample that reaches 25% of that change. Find the first native
Polar emission or display frame that travels the same amount from its
own value at the first Vernier sample. Subtract the recorded Vernier
timestamp from the recorded output timestamp. This retains the sampling
resolution of each stream. A blank or stale output inside the comparison
window leaves the delay undefined, even if the endpoints and waveform
pairs are available. `arrival_status` explains the missing timing. An
available `reference_arrival_s` remains in the report when output fails.

In a generated, audited XDF with 50 Hz output and 10 Hz Vernier, the
emitted signal reached the threshold **25 ms** after Vernier. The
clipped display reached it **342 ms** after Vernier and the compressed
display **82 ms** after Vernier. Both display logs used the same
generated **17 ms** delay from Polar emission to screen swap. The
generated ramp started at 2.2, with a linear meter bound of 2 and a
1.5-span compression margin. The additional delay at the clipped edge
reflects how much the dot can move during the release.

#### Score movement beyond the setup anchors

Mark a rise or fall that starts with the wearer already past a setup
anchor as its own transition. The `beyond_setup` result requires
continuous Vernier coverage. It considers runs of at least three
observations at or above the high anchor (1) or at or below the low
anchor (0), with a net change of at least `--min-excursion`. For each
run it reports signed gain from first to last observation, output level
at the more extreme endpoint, and the number of clipped display frames.
Missing or stale native output leaves the gain undefined. The scorer
reports emitted Polar level and screen position separately on the same clock.

In a known-input test using the live meter mapping with bounds of
−0.2 and 1.2 setup spans, the clipped display reached r = 0.987 for the
whole trace. It showed zero gain for each additional 0.40-span change
starting at the bounds. With a 1.5-span compression margin, the same
changes had **79% displayed gain** in both directions. The input to
both meters followed the simulated Vernier exactly.

#### Score changes in uncued pace

For `cycles` blocks, `cycle_scoring.pace_changes` also reports changes
within a block. Compare two consecutive complete Vernier breaths. When
their periods differ by at least one second, keep that change in the
denominator. Match both peaks and all three troughs to consecutive
output cycles using their original logged times. Match turns one-to-one
within one second and check coverage across both breaths. A recovered
change has the same direction and at least a one-second difference in
output period. The report retains the two periods, the direction and
the delay of the middle trough, and distinguishes missing output from
unmatched or incorrect turns. It also reports how often an otherwise
matched output changed pace while Vernier's change was below threshold.

A synthetic signal with three pace changes recovered all three. A
constant-rate signal with the same median 10 breaths per minute recovered
none. On the archived pilots, six later uncued blocks contained 65
qualifying changes with the prospective scorer's 0.10-span minimum
excursion and the reconstructed 10 Hz clock. Live rest + gain recovered
1, and vibration-corrected tilt recovered 2. They supplied complete
matched turns for only 1 and 3 of the 65 changes. The rest were unmatched
despite continuous output across the two reference breaths. The vibration-corrected
estimate's signed waveform r was 0.778 on the 24 reserved paced trials,
with phase locking of 0.933 and rise/fall gains of 0.991/1.006. Testing
voluntary control requires a new recording with measured screen times
and a record of the wearer's intended changes.

```powershell
uv run analysis/benchmark_packet_coupling.py --wearer-pace
```

The CLI has been exercised on an existing paced replay export and on
synthetic logs with known clipping, half-gain, reversals, pace changes
and missing output. An actual wearer-directed recording with display
timestamps and airflow annotations is still needed for the development
block. [Wearer-directed protocol](../preregistration/respyra-h10-validation.md#wearer-directed-bio-responsiveness-development-block)

### Test short spike filters without flattening held levels

Compare a delayed spike switch and a robust line fit on the same recorded
Polar feedback. The switch emits the preceding 10 Hz tick. It substitutes
the average of the two neighboring readings if the middle point is at
least 0.10 setup spans outside both neighbors and the neighbors differ by
at most 0.05 spans. A delay-only control emits the same tick without the
substitution. The robust fit takes the median of pairwise slopes over the
latest five, seven or nine ticks. After taking the median of the levels
projected to the current tick, it bounds the estimate by the input range
in that window. Both use measured Polar levels only and restart at a gap.
The fit preserves the slope of a clean ramp and all sustained input
levels, including heights beyond setup. [Sen's slope estimator](https://doi.org/10.1080/01621459.1968.10480934)

Compare both filters with a five-reading trailing median and the original
versions of live rest + gain and vibration-corrected tilt. Use the same
earlier development trials and 24 reserved paced trials, plus the six later
uncued blocks. The switch replaced 19 of 6,602 uncued reads on the
vibration-corrected signal. Both the switch and its delay-only control
reached r = 0.768 when paced and recovered 0 of 65 uncued pace changes.
The nine-reading line recovered 2 of 65, equal to vibration correction
alone. Its paced r was 0.770 and phase locking 0.929, compared with
0.778 and 0.933 before filtering. The robust lines and spike switch
passed zero of the 12 later low, quiet Vernier windows, as did their
unfiltered inputs.

In a clean simulated drum movement, all filters preserved both 0.48 mm
adjustments after settling near the high and low ends of travel. With
0.25-span disturbances added during holds, the switch and robust lines
removed each one-tick spike. For disturbances lasting three ticks, only
the nine-reading line reduced the maximum error, to 0.109 spans. Every
variant passed the full error at least once with a six-tick disturbance.
Retain the existing live readouts for paired wearer testing.

```powershell
uv run analysis/benchmark_causal_despike.py
```

The same command works with `python` in place of `uv run` when the declared
dependencies and local pilot exports are available.

### Fit trailing trends without changing the Polar setup scale

```powershell
uv run analysis/benchmark_causal_trend_filter.py
```

Keep the vibration-corrected Polar input, its marked rest adjustments,
frozen scale, and 10 Hz inference times. On the latest five or nine
ticks, fit heights by penalizing squared differences between adjacent
levels or adjacent slopes. Use the newest fitted value. Compare penalty
weights of 2 and 16 and include a five-tick median. The slope penalty
vanishes on a clean ramp. For the robust slope fit, use three Huber
reweighting passes with a 0.05-span residual threshold. All fits use
current and earlier readings and reset on missing data. They preserve
constant levels both inside and outside the setup range.
[Penalized least-squares smoothing](https://doi.org/10.1021/ac034173t) · [Huber loss](https://doi.org/10.1214/aoms/1177703732)

For the packet comparisons, take the first available output after each
completed Polar packet and fit the last three or five such observations.
Apply the fitted endpoint's correction to the original output until the
next fresh packet. This prevents a repeated value from acting as several
separate measurements in the fit. Use the same penalty weights. Compare
the 24 fits with the median and the original readout.

Select by quiet-window width on the 20 chronological development trials
and initial uncued break using the existing limits on agreement, gain,
height error and small movement recovery. A robust five-packet slope fit
with weight 2 was selected. Evaluate it on the 24 reserved trials and
the later uncued rests. The 12 repeat-difference pairs compare breathing
segments from the same wearer under the same cue.

| Reserved metric | Vibration-corrected tilt | Selected five-packet robust fit |
|---|---:|---:|
| Signed Vernier r | 0.778 | 0.775 |
| Phase locking | 0.933 | 0.929 |
| Rise / fall gain | 0.991 / 1.006 | 1.030 / 1.039 |
| Peak / trough MAE in setup spans | 0.367 / 0.323 | 0.375 / 0.330 |
| Median quiet-window width | 0.351 | 0.324 |
| Low quiet windows meeting the height and width thresholds | 0 of 12 | 0 of 12 |
| Small uncued movements, matched direction | 19 of 51 | 23 of 51 |
| Changes in uncued pace | 2 of 65 | 2 of 65 |
| Correlation of waveform differences under the same cue | 0.246 | 0.240 |

The fit reduced paced r in both wearers and worsened peak and trough
height error. In clean simulated four-second holds, it preserved the
settled heights and both 0.06-span adjustments. Its worst first-second
MAE was 0.115 spans. With periodic variation and single-tick spikes
added to the input, its widest final second covered 0.200 spans versus
0.169 on the original. The lower quiet-window width in the pilots did
not restore correct held heights. The pilots used Vernier-driven
feedback. Deliberate holds with Polar-driven feedback remain to be tested.

### Learn packet jitter from earlier Polar rest

Run `uv run analysis/benchmark_packet_noise_fit.py` on the native pilot
exports. Take the last 60 seconds of the three-minute uncued baseline
before the first trial. Project completed packet means with the frozen
Polar tilt geometry after setup. From each packet sequence, subtract a
centered 13-packet quadratic fit and discard the six edge residuals on
both sides. This filter uses both sides only within the completed setup
record. Estimate lag covariance from the remaining residuals, using the
same denominator at every lag. Keep 80% of that covariance and mix in
20% independent noise at the same variance. The two setups contributed
157 residuals each and had estimated raw standard deviations of 0.042
and 0.108 spans. [Noise-weighted polynomial filters](https://arxiv.org/abs/1912.08341)

On each 10 Hz inference tick, use the latest sequence of four, six, or
eight distinct completed packets. Fit a line or quadratic using their
actual reconstructed timestamps. Read the fitted value at the latest
packet time. Compare independent and correlated noise weighting. Both
weightings reproduce constant levels and clean ramps on the original
scale. The quadratic also reproduces a clean quadratic input. For six
and eight packets, test limiting the new correction to 1.5 or 3 estimated
standard deviations of the difference from the latest read. Use the same
empirical covariance and the original gain to compute that spread. The
bound applies only to the correction. Hold the correction across repeated
ticks within each packet. A gap restarts the fit and emits the baseline
while the packet history fills. No target rhythm or reference enters the
correction during wearer setup or tracking.

Use the existing chronological 20-trial development and 24-trial reserved
split, with Vernier for scoring. The development rule selected the independent
six-packet line. The correlation-maximizing choice on the reserved set among
all four-, six- and eight-packet fits also scored below the baseline.

| Reserved readout | Vernier r | PLV | Peak / trough MAE (spans) | Quiet width (spans) | Small movements in correct direction | Uncued pace changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vibration-corrected tilt | 0.778 | 0.933 | 0.367 / 0.323 | 0.351 | 19/51 | 2/65 |
| Six-packet line, independent weights | 0.772 | 0.928 | 0.383 / 0.336 | 0.342 | 24/51 | 1/65 |
| Six-packet line, rest covariance | 0.773 | 0.931 | 0.379 / 0.334 | 0.342 | 24/51 | 1/65 |
| Six-packet line, rest covariance and 1.5 SD correction limit | 0.775 | 0.932 | 0.375 / 0.328 | 0.376 | 21/51 | 1/65 |

All readouts passed zero of 12 later low, quiet Vernier windows under the
joint height and steadiness criterion. The limited six-packet fit had rise
and fall gains of 1.051 and 1.040 at Vernier turns. In simulation with
periodic jitter at 0.93 Hz and Gaussian noise, that fit narrowed the worst
last-second hold width from 0.111 to 0.029 setup spans and increased the
worst first-second hold error from 0.057 to 0.080 spans. When the tracking
jitter moved to 0.64 Hz after setup, the widths were 0.104 and 0.055 spans.
Clean holds at 3 and −2 setup units and both 0.06-span adjustments
settled at their commanded heights. The pilots used live Vernier feedback.
Keep the vibration-corrected readout as the single-H10 comparator.
[Source and simulation](benchmark_packet_noise_fit.py)

### Can nonlinear corrections transfer across wearers?

Run `uv run analysis/benchmark_volitional_nonlinear.py`. The output is
a fixed level from measured tilt plus a correction for recent movement.
The level mapping combines a positive linear component with a curved
term. Both tested curves increase over the entire input range and can
produce levels beyond the setup anchors. The timing correction uses
past-minus-current differences over up to two seconds. Its nonlinear
features include squared and paired products of bounded differences.
Every motion feature becomes zero when the input is steady for the
full history. The held value then comes directly from the fixed level
mapping. [Finite-history nonlinear system identification](https://www.sciencedirect.com/science/article/abs/pii/S0005109821002065)

Freeze the orientation, center, posture weights and level scale from
Polar-only setup. One variant also scales each motion feature by its
90th percentile magnitude during Polar-only setup. Search 3,072
settings per training pilot across six model families. Fit repetitions
1–3, choose a winner on repetition 4, refit on 1–4, then measure on
repetitions 5–6. Compare other-wearer transfer with a diagnostic fit
using earlier Vernier data from the same wearer. The diagnostic is
ineligible for use where setup must be Polar-only. These are exploratory
splits on the same two paced pilots used in earlier screens.

| Other-wearer transfer, joint selection | Vernier r, pilots 1 / 2 | PLV, pilots 1 / 2 | Rise gain, pilots 1 / 2 | Fall gain, pilots 1 / 2 | Level RMSE, pilots 1 / 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear | 0.552 / 0.542 | 0.878 / 0.899 | 1.27 / 1.21 | 1.27 / 1.15 | 0.587 / 0.484 |
| Curved level | 0.533 / 0.565 | 0.868 / 0.893 | 1.00 / 1.24 | 1.00 / 1.18 | 0.475 / 0.441 |
| Nonlinear timing | 0.394 / 0.452 | 0.799 / 0.915 | 0.79 / 0.58 | 0.76 / 0.56 | 0.444 / 0.415 |
| Curved level and nonlinear timing | 0.350 / 0.493 | 0.788 / 0.911 | 0.63 / 0.56 | 0.61 / 0.54 | 0.400 / 0.361 |
| Linear with wearer-specific motion scale | 0.568 / 0.441 | 0.883 / 0.924 | 1.24 / 0.60 | 1.25 / 0.58 | 0.576 / 0.405 |
| Nonlinear timing with wearer-specific motion scale | 0.408 / 0.379 | 0.796 / 0.927 | 0.76 / 0.41 | 0.72 / 0.41 | 0.437 / 0.419 |

Pilot 1's curved level reproduced a nearly one-for-one excursion at the
Vernier turns, with substantial overall error. The mean level offset
within each trial accounted for 31% of this model's mean squared error.
Even removing those offsets retrospectively would leave the remaining
within-trial error. Scaling from the receiving wearer's setup improved
transfer correlation for Pilot 1 and worsened it for Pilot 2. Across
both selections, the highest correlation with other-wearer training
was 0.596. With earlier belt data from the same wearer, the highest were
0.788 for Pilot 1 and 0.686 for Pilot 2. All selected models retained
exact stationary levels once their finite memory settled in simulation.
Actual high, middle and low holds and voluntary pace changes still need
the [wearer-directed recordings](#score-a-wearer-directed-recording).

### Fixed gain curves and breath-depth ordering

Run `uv run analysis/benchmark_volitional_gain.py`. The output is a fixed
mapping of current breathing-axis tilt plus a correction for recent movement.
The same fixed scale and center apply throughout tracking. The fixed mapping
has a positive slope everywhere, with linear extrapolation beyond the outer
knots. A larger steady tilt therefore always produces a larger level without
a digital ceiling or floor. In the motion-gated variant, the correction
fades as the measured tilt change over the latest 0.4 seconds approaches
zero. The measured level itself does not decay.

Fit single-slope and piecewise-linear curves, with slopes constrained to
0.2–3.0. In half the ungated variants, give errors in rise and fall size
at Vernier turning points equal weight to errors in the whole waveform.
The gated variant uses the piecewise curve and turn weighting. Each variant
tries 32 configurations per training wearer. Fit on repetitions 1–3, choose
on 4, refit on 1–4, and score on 12 reserved trials (repetitions 5–6) per
receiving wearer. The table shows configurations selected by Vernier
correlation in the donor. The receiving wearer's setup uses Polar and the
archived setup cue. Their ongoing signal uses Polar alone.

Depth ordering measures how often the estimate moves in the correct
direction on both excursions and gives the larger excursion a larger display
change. Compare pairs of rises and pairs of falls separately within each
recipient, using Vernier changes that differ by at least 0.1 normalized
units. These pairs reuse breaths and describe performance in these paced
recordings. The target gain for rise and fall size is 1.0.

| Other-wearer fit | Vernier r, pilots 1 / 2 | PLV, pilots 1 / 2 | Rise gain, pilots 1 / 2 | Fall gain, pilots 1 / 2 | Rise ordering, pilots 1 / 2 | Fall ordering, pilots 1 / 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single slope, sample fit | 0.154 / 0.607 | 0.827 / 0.880 | 0.40 / 1.64 | 0.39 / 1.54 | 33% / 76% | 34% / 80% |
| Piecewise slope, sample fit | 0.152 / 0.607 | 0.827 / 0.880 | 0.40 / 1.64 | 0.39 / 1.54 | 33% / 76% | 34% / 80% |
| Single slope, turn weighting | 0.110 / 0.612 | 0.800 / 0.884 | 0.39 / 3.01 | 0.37 / 2.88 | 32% / 76% | 31% / 76% |
| Piecewise slope, turn weighting | 0.110 / 0.612 | 0.800 / 0.884 | 0.39 / 3.01 | 0.37 / 2.88 | 32% / 76% | 31% / 76% |
| Piecewise slope, turn weighting and motion gate | 0.128 / 0.583 | 0.781 / 0.851 | 0.28 / 3.20 | 0.28 / 3.15 | 31% / 72% | 34% / 72% |

The curved mapping gave nearly identical depth ordering to a single slope.
Emphasizing turn sizes left the two wearers with very different gains. In
simulated four-second holds, all variants eventually stayed steady and
allowed excursions past the setup range. The gated variants settled onto
their fixed levels within 0.4 seconds of steady input. The
correlation-selected gated variants still showed an initial transient
of up to 1.09 normalized units. A diagnostic fit with earlier Vernier data
from the same wearer reached r = 0.783 and 0.771 across the two wearers.
That diagnostic uses the receiving wearer's Vernier labels for training.
These results measure a property of the estimator and its behavior on two
paced pilots. Testing a wearer's ability to choose and hold display levels
requires [wearer-directed recordings](#score-a-wearer-directed-recording).

### Bound what an increasing Polar height curve can recover

```powershell
uv run analysis/benchmark_monotone_control.py
```

Use the native pilot exports and the published vibration-corrected tilt,
with its original clock, rest marks and gain. For a Polar-only remap, take
the 10th, 30th, 50th, 70th and 90th percentiles during the two completed
normal setup breaths. Map those five knots to evenly spaced heights between
the original lowest and highest knot. Compare blending 25%, 50% or 100%
of this change into the original height. Each curve is increasing and
continues at unit slope beyond the outer knots. Skip the adjustment when
setup knots coincide. Apply the fixed curve before the recorded rest
offset, keeping the old marked-rest procedure and score windows. The new
curve uses only Polar level during setup and tracking.

The hindsight diagnostic fits an increasing function of current Polar
height using the full Vernier trace in each of the 24 reserved trials.
It can adjust the curve separately in every trial and can flatten a
range of input levels. Equal Polar values must produce the same output.
Least-squares isotonic regression projects the centered Vernier observations
onto the cone of increasing outputs. The centered projection's standard
deviation divided by Vernier's gives the upper bound on signed r for that
cone. When the projection varies, the fitted curve attains the bound.
For a second bound, allow a different increasing function for rises,
falls and steady readings. Choose the branch using the current Polar level
minus its value four 10 Hz ticks earlier, with a threshold of ±0.03 spans.
Use the steady branch for the first four scored samples. [Isotonic regression](https://doi.org/10.1080/01621459.1972.10481216) · [Projection property](https://doi.org/10.1214/20-EJS1677)

| Hindsight fit on the 24 reserved trials | Mean upper bound on r | Trials with upper bound ≥ 0.90 |
|---|---:|---:|
| One increasing curve for each trial | 0.838 | 5 |
| Separate increasing curves by recent movement, for each trial | 0.869 | 10 |

The static fit's widest flat input interval had a trial median of 0.275
setup spans. The bounds apply to remapping this particular Polar readout.
The Polar-only full remap scored r = 0.7772 versus 0.7777 for the original,
and both had phase locking of 0.9328. Their peak/trough errors were
0.366/0.321 versus 0.367/0.323. Both passed zero of 12 low, quiet windows
and reproduced 19 of 51 small uncued changes in the correct direction.

To check the height-versus-responsiveness trade-off, let a separate fit
per wearer minimize squared height error on all reserved paced samples
and low quiet windows together. Fit the remaining increasing part after
subtracting 0, 0.25 or 0.50 times the original Polar height. This imposes
the corresponding minimum slope on the combined function. The three
fits passed 1, 1 and 0 of 12 quiet windows for both height and steadiness.
The paced size of the residual error was 0.216, 0.219 and 0.230 spans RMS.
Those outcomes describe the fitted least-squares maps. In a separate
simulation the Polar-only curve kept all four constant levels steady and
kept the high and low levels beyond its setup knots. A 0.06-span movement
within the setup range appeared as 0.0375 spans under the example curve.
The two pilots used Vernier-driven feedback during the paced trials.

#### Test increasing height curves after correcting sideways movement

```powershell
uv run analysis/benchmark_monotone_control.py --after-pose-correction
```

Apply the same Polar-only five-knot curve after the half correction for
a detected sideways step. Freeze it from two normal setup breaths.
Keep the original height at the marked rest anchor by subtracting the
curve's change at that height from the entire remapped signal. The
correction is instantaneous and the curve has unit slope outside its
outer setup knots. Compare 25%, 50% and 100% of the remap. The selection
on the 20 earlier trials chose the full curve.

| Polar readout | Vernier r | PLV | Rise / fall gain | Peak / trough MAE | Later quiet MAE | Pace changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vibration-corrected comparator | 0.7777 | 0.9328 | 0.991 / 1.006 | 0.367 / 0.323 | 0.470 | 2/65 |
| Endpoint check, half correction | 0.7850 | 0.9320 | 0.989 / 1.000 | 0.353 / 0.307 | 0.350 | 1/65 |
| Timing check, half correction | 0.7813 | 0.9318 | 0.991 / 1.003 | 0.363 / 0.330 | 0.470 | 2/65 |
| Endpoint half + 25% curve | 0.7850 | 0.9320 | 0.986 / 0.997 | 0.352 / 0.306 | 0.350 | 1/65 |
| Endpoint half + 50% curve | 0.7849 | 0.9321 | 0.983 / 0.995 | 0.351 / 0.305 | 0.349 | 1/65 |
| Endpoint half + full curve | 0.7843 | 0.9320 | 0.977 / 0.989 | 0.348 / 0.303 | 0.349 | 1/65 |

Across 24 reserved trials the full curve reduced peak and trough error
slightly. None of the three curves passed a later quiet window for both
height and steadiness. In a clean simulation the full curve kept all
six levels flat, preserved a 0.06-span rise beyond either setup anchor
and showed a 0.040-span rise for a 0.06-span input step near the middle.

For hindsight bounds, use the same isotonic fits as above on each
unmapped parent. A separate feasibility calculation allows a different
curve in each trial and in each four-second quiet window. Use one output
variable for each distinct Polar height and constrain adjacent outputs
in sorted input order. For minimum slope `g`, a rise of `dx` in Polar
must produce an output rise of at least `g × dx`. At Vernier turns
require absolute height error at most 0.10 spans and gains from 0.80 to
1.20 on significant excursions. In a quiet window, the 5th and 95th
percentiles of the increasing output are the weighted adjacent ranks
of the input-sorted output. Constrain their difference and the mean
absolute height error to 0.10 spans. Each feasibility problem is linear.

| Unmapped readout | Static mean r bound | Direction-branch mean r bound | Turns feasible at slope 0 / 0.25 / 0.50 | Quiet feasible at slope 0 / 0.25 / 0.50 |
| --- | ---: | ---: | ---: | ---: |
| Vibration-corrected comparator | 0.838 | 0.869 | 17 / 15 / 8 of 24 | 12 / 7 / 0 of 12 |
| Endpoint check, half correction | 0.842 | 0.871 | 16 / 14 / 7 of 24 | 12 / 8 / 0 of 12 |
| Timing check, half correction | 0.841 | 0.871 | 17 / 15 / 8 of 24 | 12 / 7 / 0 of 12 |

The local feasibility counts allow access to Vernier and new curves in
each interval. Counts from different columns need not share a curve.
Allowing a flat curve makes every quiet window feasible. Requiring at
least half the measured Polar movement to reach the output makes all
12 infeasible for each readout. A fixed monotonic remap of these inputs
cannot reach mean r = 0.90 even with hindsight. This leaves room for
readouts that extract different motion information before the remap.

### Can a learned timing correction retain a held level?

Run `uv run analysis/benchmark_volitional_neural.py`. The output starts
from the existing fixed-center Polar-only tilt scale. An eight-unit neural
network uses the signed changes in the previous two seconds and the current
tilt. Subtract the network's output for zero movement at the same tilt.
This makes the added correction exactly zero after two seconds of constant
input, at any level. The direct level keeps its positive gain. Inside
those two seconds the correction can still move a recently held level.

The pilot screen evaluates 24 configurations per training wearer. It
varies smoothing, inclusion of acceleration magnitude, fixed level gain
and weight penalty. Fit on repetitions 1–3, choose on 4, refit on 1–4, and
score 12 reserved trials per receiving wearer at repetitions 5–6. The
receiving wearer's setup uses Polar and the setup cue. It uses no
Vernier labels for the cross-wearer transfer. The paced trial cue remains
outside the estimate. The idea is motivated by learned respiratory effort
estimation during sleep, where published performance varied by movement
and state. [Schipper and colleagues' waveform study](https://doi.org/10.1016/j.bspc.2023.104726)

| Other-wearer fit selected on development trials | Vernier r, pilots 1 / 2 | PLV, pilots 1 / 2 | Rise gain, pilots 1 / 2 | Fall gain, pilots 1 / 2 | Level RMSE, pilots 1 / 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vernier correlation | 0.146 / 0.559 | 0.754 / 0.809 | 0.40 / 1.17 | 0.45 / 1.13 | 0.595 / 0.384 |
| Shape, phase and control | 0.200 / 0.525 | 0.786 / 0.808 | 0.43 / 0.89 | 0.39 / 0.90 | 0.492 / 0.366 |

Across the two selection rules, earlier Vernier labels from the same
wearer gave up to r = 0.654 and 0.603. That diagnostic uses belt labels
from the receiving wearer. In the synthetic level changes each fitted
model stayed at the commanded fixed-scale level once the two-second
history had cleared. The simulated plateaus extended below 0 and
above 1. During the first two seconds of the holds, the cross-wearer
fits still deviated by up to 2.79 level units on the 0–1 setup scale.
That transient and the transfer scores rule out these fits for feedback.

A separate timing audit used the released fixed-center tilt and harmonic
traces. Keep the same interior samples at every shift, from −1.5 s to
+1.5 s in 0.1 s steps. Select a single shift on the 46 development
trials. Using present and past measurements, the best delay was zero
for both methods. On the 24 reserved trials, a fixed look-ahead raised
direct tilt correlation from 0.653 to 0.656. Choosing the best shift
separately with each reserved trial's Vernier curve raised it to 0.756.
These look-ahead comparisons are retrospective. The difference from
the full-window replay scores reflects the common trimmed scoring window.

### Does the reference preserve a held level?

Run `audit_auricle_reference.py` on local copies of the Auricle 1.0.1
WFDB headers `NCC_2_1.hea` through `NCC_7_1.hea` and their companion
`.dat` files. These are the first six numbered non-clinical session-one
records with the activity annotation channel. Verify the files against
the release's SHA-256 manifest. The records use BIOPAC chest
accelerometry and a BIOPAC TSD201 respiratory force transducer. Keep their
waveforms with the external dataset. [Auricle 1.0.1](https://doi.org/10.13026/pmet-th75)

For each labeled breath-hold bout with at least 20 seconds of finite
belt data, compare the median belt level in seconds 2–3 with the
median in seconds 6–7. Measure the retained change relative to the
bout's late level, from six to two seconds before its end. Also fit
an exponential with a free baseline and time constant from seconds
2–20, capped one second before the end. On all 21 annotated bouts,
the median retained fraction after four seconds was 0.330 and the
middle half ranged from 0.295 to 0.357. The median fitted decay
time constant was 3.48 s and the median fit R² was 0.992.

The consistent decay is compatible with high-pass filtering in the
reference chain. The release does not establish the amplifier's DC
setting or a constant chest load during each bout. BIOPAC describes
this return toward zero during holds when high-pass filtering is active.
These records do not supply a qualified absolute hold reference for
testing the Polar candidates. [BIOPAC guidance on respiration holds](https://www.biopac.com/wp-content/uploads/Respiration-QA.pdf#page=5)

#### Test whether reversing the belt decay recovers a known height

Run the inverse-filter diagnostic with separate development and reserved
participants. Use the same hash-verified Auricle 1.0.1 files.

```powershell
python analysis/audit_auricle_reference.py NCC_4_1.hea NCC_5_1.hea NCC_6_1.hea NCC_7_1.hea --inverse-development NCC_2_1.hea NCC_3_1.hea
```

Fit the assumed first-order high pass from the five annotated development
holds, taking the median fitted time constant of **3.479 seconds**.
For each reserved wearer, use 30 seconds of preceding marked rest
for an independent 5th–95th percentile belt span. Use the late median
of that wearer's first complete hold as the fixed offset of the
filtered voltage. Score only the later holds. Three reserved wearers
had the necessary earlier rest capture and contributed nine evaluated
holds. The fourth had four annotated holds and lacked the required
earlier rest segment.

At 10 Hz the assumed filter has step response `exp(-n / (10 × tau))`.
Undo the filter by accumulating each centered sample minus the
preceding centered sample times `exp(-1 / (10 × tau))`. The output is
a change from an unknown starting level. The calculation uses neither
later observations nor an assumed held height.

| Belt calculation | Median absolute change over four seconds | Holds with change at most 0.10 spans |
| --- | ---: | ---: |
| Released measurement | 0.405 spans | 3/9 |
| Inverse-filter diagnostic | 0.006 spans | 8/9 |

These are changes between the medians in seconds 2–3 and 6–7, in
each wearer's earlier resting span. A truly constant load passing
through this filter produces the same data as a genuinely falling
load recorded by a device that preserves DC. The diagnostic makes both
cases flat. Its apparent improvement cannot qualify the archive for
absolute height or provide evidence of wearer control. Use the
[known-load Vernier check](#check-the-vernier-force-reference-before-scoring-holds)
and simultaneous airflow in the paired Polar recording.
[Published inverse-filter comparison](../docs/polar-tracking/control/index.md#can-correcting-belt-decay-verify-a-held-height)

### Does setting up on one hold help the chest signal follow later breaths?

Run `python analysis/benchmark_auricle_chest_holds.py <WFDB headers>`
on the same six Auricle 1.0.1 records after verifying the 12 file hashes.
The recorded X, Y and Z voltages are averaged in completed 100 ms
blocks. The two projections then use a trailing three-block average.
Both use the first eligible 30 seconds of annotated rest after a
10-second settling period for a fixed center and 5th–95th percentile
span. The rest projection uses the main direction of variation there.
The hold projection uses the direction from the 1.5–0.5 s before the
first eligible annotated hold to seconds 2–3 of that hold. The same
movement sets polarity for the rest projection. Require a setup movement
of at least 0.10 spans along the hold direction. Setup uses the chest
accelerometer and activity marks. The belt is scaled independently on
the corresponding rest and used for scoring on the original clock.

| Fixed projection | Rest signed r | Rest PLV | Matched depth r | Detectable hold entries | Detectable entries that stayed steady |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rest direction | 0.075 | 0.395 | 0.193 | 7/14 | 1/7 |
| First hold direction | −0.018 | 0.334 | 0.373 | 11/14 | 1/11 |

The 39 eligible rest segments are summarized by participant median,
then by the median across six participants. Match
depth from trough to peak at the belt's timestamps and use 0.10 spans as
the minimum prominence for cycle landmarks. Median peak and trough
absolute errors were 1.000 and 1.235 setup spans for the rest direction
and 1.320 and 1.888 for the hold direction. Even a retrospective linear
fit of all three smoothed channels to the belt separately within each
rest segment gave median r = 0.481. The diagnostic only bounds
same-time linear projections of these inputs in these windows.

Across the 14 later holds, a detectable entry changed the chest output
by at least 0.10 setup spans. To count it as steady, both the change
between seconds 2–3 and 6–7 and the 5th–95th percentile range in the
intervening four seconds had to stay within 0.10 spans. On the 11
detectable entries using the hold direction, the median absolute change
between those windows was 0.49 chest spans and 0.82 belt spans. On the
nine entries where both signals had a detectable change, eight agreed
on direction. The hold marks identify the instructed activity. Absolute
chest level and airflow are unverified, and the belt itself drifts during
these holds. The investigators used BIOPAC sensors without live
Polar feedback. [Auricle 1.0.1](https://doi.org/10.13026/pmet-th75)

### Check whether filtering erases the measured chest level

Use the [CEBSDB 1.0.0 records](https://physionet.org/content/cebsdb/1.0.0/).
Download `SHA256SUMS.txt`, the baseline `.hea` and `.dat` files `b001`
through `b020`, the post-music `.dat` files `p001` through `p020`, and
the long-recording `.hea` and `.dat` files `m006` through `m020`.

```powershell
uv run analysis/benchmark_cebs_coupling.py <cebsdb-directory>
```

Check SHA-256 on every input used. The archive describes separate
baseline and post-music measurements, but 19 of the 20 corresponding
`.dat` pairs are byte-for-byte identical in version 1.0.0. The headers
specify different voltage conversions. Treating the converted copies as
independent would count the same recorded samples twice. Use the final
five minutes of the separate `m` recordings for later evaluation.
[Published checksum manifest](https://physionet.org/files/cebsdb/1.0.0/SHA256SUMS.txt)

The recorded chest acceleration channel was filtered at 0.5–100 Hz and
the piezoresistive belt at 0.05–10 Hz. Compare ordinary low-pass
tracking, compensation from a modeled first-order 0.5 Hz high-pass to
0.05 Hz, restoration to DC with and without subtracting the mean of
the baseline setup, and log energy in the 5–25 Hz band. Use the same
clock and resolve each output only at the end of its completed 100 ms
block. Apply 0.20 s exponential smoothing to level outputs and 0.35 s
to the energy output. The compensation uses a first-order model of the
stated cutoffs. The actual acquisition filter order is unspecified.

Set the polarity of each method from five development participants.
Only the accelerometer sets the per-person readout center, scale and
optional bias in seconds 5–35 of the baseline. Apply them to later
baseline data and to the final five minutes of the long recordings
without recalibration. Start the filter at each recording's beginning
and let its state run through that recording. Score signed correlation,
phase and its coverage, and rise and fall at the measured belt turns
for the other 15 participants. The hindsight check searches a single
shift of up to 1.5 s in either direction and allows either polarity.

| Readout | Later baseline signed r | Late music signed r | Late music rise / fall gain |
|---|---:|---:|---:|
| Ordinary smoothing | −0.086 | −0.097 | −0.071 / −0.101 |
| Match the belt cutoff | −0.161 | −0.166 | 0.000 / −0.031 |
| Restore slow levels | 0.000 | 0.000 | 0.005 / −0.007 |
| Restore after removing the setup bias | −0.015 | 0.001 | 0.041 / 0.205 |
| Vibration energy | 0.083 | 0.066 | 0.091 / 0.063 |

No reserved person reached signed r ≥ 0.90 with any readout. The highest
median absolute r with hindsight polarity and timing was 0.447 at
baseline and 0.430 late in the music recording, both from matching the
nominal belt cutoff. Restoring to DC without subtracting the early mean
left median phase coverage at zero. These results concern one recorded
AC-coupled acceleration channel against an AC-coupled reference. They
support qualifying the input's response to a physical held level before
using filter compensation for feedback.

In a simulation using the exact first-order model, DC restoration
preserved held levels of +1.50 and −0.50. Adding a constant offset of
0.005 spans to the measured input moved the final-second estimates to
+1.644 and −0.282. Leaving a 0.05 Hz high-pass let the upper hold decay
to +0.492. The archived trials were supine and did not ask for
deliberate holds. Assess hold fidelity with independent airflow and a
Vernier force channel whose steady level has been qualified.

### Compare raw chest depth with belt height during recorded holds

Run `python analysis/benchmark_optical_hold_levels.py <dataset-directory>` on
the 12 ToF distance CSVs, paired raw belt recordings, and two metadata CSVs
from the [RODBUK v1.0 release](https://doi.org/10.58032/AGH/EGVPXQ). Use the camera
Unix time and the belt session start in Europe/Warsaw to set a nominal
offset. Refine it within ±2 seconds in 0.05-second steps using only the
early setup window, 10–40 seconds after the camera starts. Maximize signed
correlation after removing linear drift in the setup. Use the reference
only for scoring and time alignment. The camera estimate follows the last
available frame and uses the physical convention that moving toward the
camera increases height. Freeze each channel's scale independently from
the middle 90% of its setup signal.

Compare raw position, causal 0.20-second exponential smoothing, and the same
smoother with a trailing five-second mean subtracted. Median pre-hold
waveform r was 0.187, 0.217, and 0.373, respectively. Test fixed
four-second windows at seconds 3–7 and 15–19 of the annotated hold.
Use those with a raw belt middle-90% range of at most 0.10 setup spans
and a median at least 0.15 spans from its setup midpoint. Seven early and
eight late windows qualified, all low. At the early window, smoothing alone
matched height and steadiness within 0.10 spans in one of seven. All
three versions passed zero of eight late windows. In six late windows,
smoothed depth was above its own setup midpoint at every tested offset
despite the low belt. These are annotated holds with level measured by
the belt. The annotations depend on the released belt rate, and the archive
has neither airflow nor Polar acceleration.
[Published comparison](../docs/polar-tracking/control/index.md#can-a-depth-camera-preserve-the-height-of-a-breath-hold)

### Compare quiet airflow with held aeration

Use the 20 `ProcessedData_Subject01_PEEP_BH.csv` through
`ProcessedData_Subject20_PEEP_BH.csv` files from `Processed_Dataset/` and
the release's `SHA256SUMS.txt` in one local directory. Leave the waveforms
with the external archive. The script verifies every file before scoring.
[Guy et al. aeration dataset, PhysioNet v1.0.0](https://doi.org/10.13026/e4dt-f689)

```powershell
uv run analysis/audit_aeration_holds.py <archive-directory>
```

Use seconds 2–60 of the trial with instructed holds, before the first
scheduled pressure increase. Drop zero-padded samples and count each
airflow timestamp once. Find contiguous 6–16 s runs where each half-second
block has at least 40 unique samples and median unsigned flow at or below
the chosen threshold. Require a measured faster-flow block on both sides.
The archive provides no separate time marks for the instructed holds.
The thresholds are an exploratory sensitivity check for this mask signal.

On the archive's published alignment, score global electrical impedance
tomography (EIT) aeration over the middle four seconds of each run.
Require at least 195 observations and no gap larger than 50 ms, with
47 observations in each of the first and last seconds. Divide both the
window's 5th–95th percentile range and the last-minus-first second median
by the wearer's aeration 5th–95th percentile span from at least 10 s of
aeration observations in faster-flow blocks. Repeat after shifting the
four-second window by ±0.5 s. These shifts test sensitivity to residual
alignment error. They do not measure sensor latency.

| Median flow limit (L/s) | Scored windows / wearers | Median aeration range | Range above 0.10 spans at all three offsets |
| --- | ---: | ---: | ---: |
| 0.20 | 13 / 9 | 0.035 | 2 / 13 |
| 0.25 | 26 / 15 | 0.041 | 5 / 26 |
| 0.30 | 27 / 16 | 0.041 | 5 / 27 |

At 0.25 L/s, the five windows with consistent movement came from
three wearers. In one wearer, both windows fell by more than 0.20 spans
from the first to the last second. EIT can reflect redistribution of
aeration or movement as well as lung volume. The measurements show that
the quiet-flow criterion can coincide with a changing level signal. Keep
the independently reviewed airflow hold label and the Vernier level,
drift and gain measurements as separate observations in the Polar study.
The archive has neither H10 nor Vernier waveforms.
[Study and mask protocol](https://doi.org/10.1016/j.dib.2024.110386)

To check the [wearer review's airflow coverage rule](#record-and-review-wearer-control-events),
use the middle four seconds of the 26 windows at 0.25 L/s. On each
window's original finite, unique airflow timestamps, include both
window edges when finding the longest gap. At a 50 ms test limit,
all 26 passed and the largest gap was 35 ms. Removing samples within
0.25 s of each midpoint caused all 26 to fail. This checks coverage on
recorded timestamps and synthetic dropouts.

### Compare fixed readouts on independent human plateaus

Run `uv run analysis/audit_foster_holds.py <directory-with-FOSTER-CSVs>`.
The FOSTER dataset records one dorsoventral chest acceleration axis and
an abdominal electro-resistive belt on the same 10 kHz clock. The
published protocol starts with spontaneous breathing and then alternates
an inspiratory hold, more breathing, and an expiratory hold. Use files
`sub001.csv` through `sub008.csv` from the official CSV archive. This is
an exploratory test of one sensor axis with a separate level reference.
The sensor is not a Polar H10 and the reference is not Vernier.
[Study and protocol](https://www.nature.com/articles/s41597-025-05694-2)
· [Original FOSTER archive](https://osf.io/3u6yb/)

Average completed 100 ms acquisition blocks and date each output at
the end of its block. Fix one accelerometer polarity from the first two
people's setup segments, then use that sign for all six recipients.
In each recipient, give each stream its own scale and center from
seconds 5–65. Score spontaneous waveform agreement from 65–275 s.
Reference interpeak times in that segment varied from 2.3 to 9.8 s
across the six records' 10th and 90th percentiles.

The archive's CSVs provide signals and their acquisition clock. To locate
candidate holds, look only at the reference after 295 s. Require two
ordered four-second windows whose reference 5th–95th percentile ranges
are each at most 0.25 of the setup span. The upper window must sit at
least 0.80 setup units above the late quiet median. Require the lower
window to start at least 12 s later and lie at least 0.80 units below
the upper window. When several pairs qualify, choose the largest reference
separation. Three of the six recipient records qualify. These are
belt-defined plateaus consistent with the task order. The segment
selection has no airflow labels or independent recorded onset markers.
Level errors and drift are measured in units of each stream's setup span.

| Fixed readout | Median spontaneous r, six recipients | Median high-to-low gain, three pairs | Median absolute upper error | Median absolute lower error |
| --- | ---: | ---: | ---: | ---: |
| Latest completed 100 ms block | 0.063 | 1.84 | 0.88 | 2.59 |
| Exponential smoothing, 0.2 s | 0.050 | 1.84 | 0.88 | 2.56 |
| Trailing median, 0.9 s | −0.020 | 1.84 | 0.88 | 2.53 |
| Exponential smoothing with a gated timing correction | 0.080 | 1.84 | 0.87 | 2.56 |

The gated timing readout gave high-to-low gains of 2.01, 0.58, and 1.84.
On the three pairs, the median absolute first-to-last-second change in
the reference was 0.095 at the upper plateau and 0.010 at the lower
plateau. For the gated readout these changes were 0.461 and 0.206. An
offline diagnostic centered each stream within separate 30 s windows
and still yielded median spontaneous r = 0.101. This tests whether offset
variation alone accounts for the low correlation. It uses future data
within each window and erases offsets between windows, so it is ineligible for
feedback. These data show the sensitivity of the fixed readings to the
sensor/reference arrangement. The paired Polar/Vernier wearer-directed
study remains necessary for validating user control.

### Compare acceleration and contact force at the same chest location

Use the FOSTER CSV archive from [OSF](https://osf.io/3u6yb/). The
benchmark verifies the version-1 ZIP against its published SHA-256.
The [source study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12328590/)
stacked an accelerometer on the two chest contact-force sensors. It
recorded those signals and a separate abdominal electro-resistive
belt on the same acquisition clock. This setup compares measurement
types without changing the chest location.

```powershell
uv run analysis/benchmark_foster_force.py <FOSTER_dataset_CSV.zip>
```

Use recordings 1–8 to fix the sign of each sensor and choose the
acceleration correction. Reserve recordings 9–40. Normalize each
channel on its own first 5–65 s and use that scale for all later
measurements. The readouts average only completed 100 ms blocks
and timestamp them at the end of the block. The contact-force
comparators use 0.20 s exponential smoothing with the same scale.

To test vibration, average completed 10 ms acceleration blocks.
Run a causal 5–30 Hz bandpass on that 100 Hz series and compute
energy in each completed 100 ms block. Subtract the slow estimate
of log energy from the fast one, with time constants of 1.2 and
0.3 s. Gate the result by acceleration level change over 0.4 s.
Keep the correction within ±0.25 setup spans. The main level stays
uncapped and an exactly steady measured level gets zero correction.
Compare weights of −1, −0.5, −0.25, 0, 0.25, 0.5 and 1. Select the
highest development correlation among weights that increase none of
the four median plateau errors or drift measures by more than 0.02
spans. The plain gated lead is the fixed comparison.

Score signed r and phase locking from 65–275 s of spontaneous
breathing, with no change to the recorded timestamps. Compare
changes in depth at the abdominal belt's trough–peak–trough
triples. Positive gain at the corresponding turns and the rank
correlation of per-breath depths are separate measures. Use the
same reference-only plateau selection as above for high and low
levels. For a retrospective timing diagnostic, choose the best
signed correlation over a single shift within ±1.5 s using the
same overlap for each shift. Keep that diagnostic outside the
causal readout.

| Readout across 32 reserved recordings | Signed waveform r | Phase locking | Per-breath depth rank r | High-to-low gain |
|---|---:|---:|---:|---:|
| Acceleration alone | 0.518 | 0.825 | 0.396 | 0.683 |
| Acceleration with gated timing | 0.539 | 0.824 | 0.440 | 0.690 |
| Gated timing plus selected vibration term | 0.540 | 0.829 | 0.431 | 0.688 |
| PVDF contact force | −0.085 | 0.752 | −0.221 | 0.088 |
| PZT contact force | 0.402 | 0.851 | 0.137 | 0.726 |

Development selected weight +1 for the vibration term. On the reserved
recordings the term increased median turn-matched rise/fall gains
from 0.662/0.647 to 0.683/0.675, while per-breath depth ranking declined.
The best retrospective shift still gave median r = 0.550 for that
readout and 0.554 for PZT. The latter had 0.851 phase locking with a
median absolute phase offset of 34°. These results retain the distinction
between phase consistency and following the belt on its recorded clock.

Seventeen of the 32 recordings had qualifying high and low belt
plateaus. The median absolute high/low errors were 1.926/1.241 setup
spans for gated acceleration, 1.996/1.240 after adding the vibration
term, and 1.494/1.209 for PZT contact force. No readout was within 0.10
spans for level and drift on both plateaus of any pair. No readout
reached unshifted r ≥ 0.90 on any reserved recording. The external
measurements separate sensor type at a chest location and compare
against an abdominal resistive belt. The Polar–Vernier experiment
still needs paired recordings with independently timed holds.

### Check the Vernier force reference before scoring holds

Record a benchtop XDF using the same raw Vernier `Respiration`/`Force`
stream used for wearer validation. Independently document the constant
tensile loads applied to the same strap-and-sensor setup. Include an
increase and a decrease, both four-second and longer plateaus, and
forces within the operating range. Record a separate fixed-extension
trial if you need to measure relaxation of the strap itself. The
Vernier Force channel is factory calibrated. [Vernier GDX-RB manual](https://www.vernier.com/manuals/gdx-rb/)

Supply a JSON file with a `plateaus` array. Each entry contains
`start_s`, `end_s`, and the independently applied `force_n`. Timestamp
the boundaries on the corrected LabRecorder clock. Choose the settling
time and clock tolerance before scoring the run. The figures in this
command illustrate the input format.

```powershell
uv run analysis/check_vernier_static_load.py fixture.xdf fixture-loads.json --settle-s 0.25 --clock-tolerance-s 0.005
```

The report compares the first half-second after settling with the last
half-second before release. It shows absolute force error, drift,
step gain, retained fraction of the early step, missing samples, and
the longest gap. This check is separate from the live Polar setup.
The qualification still needs a physical fixture recording.

### Compare sixteen recorded chest placements

Run `uv run analysis/benchmark_chest_array.py <Munck-v2-folder> --pilots`.
Use the 13 original MAT files from [Munck et al.](https://doi.org/10.17632/scn464x7xd.2).
The recordings pair a 4×4 array of triaxial accelerometers with an
abdominal respiration belt during quiet supine breathing. Site 3,2
is at the xiphoid and site 4,2 is approximately 4 cm below it on the
same midline. This analysis uses the per-file sampling rate stored
in the MAT files. The rates of 500 Hz for eleven recordings and 1,000 Hz
for two agree with the durations in the supplied index.
[Acquisition and array layout](https://link.springer.com/article/10.1007/s13246-025-01657-4)

Compare frozen vertical and principal-axis tilt estimates. Use seconds 5–35
to set the gravity center, direction and fixed percentile span from each
accelerometer alone. Learn the polarity for each site and select a site
using four development participants. Their belt data enter those population
choices. The other participants' belts supply only the independent
evaluation waveform and its own scale. Compare the same five reserved
participants after applying the published quality exclusions. Reinclude
the four excluded recordings as a sensitivity check. All comparisons
use a common 10 Hz clock with no fitted time shift. Use the smaller half
of each reference's qualifying rises and falls to check lower-effort
response. These are smaller changes observed during quiet breathing.

At source precision use completed 100 ms means. To separate delivery
from rounding, reduce the data to 100 Hz, optionally round to 1 mg,
and release the latest 120 ms average every 100 ms or 360 ms.
Apply the same 0.12 s exponential smoother to each stream. The timing
variant fits a slope to three or five completed packets and reduces it
when the latest change slows or reverses. Add the supported slope times
the latest packet age and an optional lead of 0.1 s or 0.2 s. The limited
variant bounds the added timing adjustment in setup units. The measured
level can still extend beyond setup in either direction.

| Vertical tilt, median across five reserved recordings | Belt r | PLV | Level RMSE | Gain on smaller rises / falls | r ≥ 0.90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Xiphoid, 100 ms source means | 0.465 | 0.893 | 0.472 | 0.99 / 1.05 | 1 of 5 |
| Below xiphoid, 100 ms source means | 0.921 | 0.996 | 0.345 | 1.04 / 0.98 | 3 of 5 |
| Below xiphoid, 360 ms delivery, 1 mg | 0.833 | 0.993 | 0.371 | 0.82 / 0.85 | 1 of 5 |
| Below xiphoid, 360 ms with 0.2 s lead, correction limited to 0.25 | 0.918 | 0.994 | 0.359 | 1.12 / 1.14 | 3 of 5 |

Rounding had little effect on correlation at either delivery cadence
at the lower site. Source-precision tilt there spanned 2.09° during
setup, versus 0.52° at the xiphoid. An imposed 0.5° rotation about the left–right axis
therefore produced an estimated shift of 0.24 setup spans at the lower
site and 0.95 at the xiphoid. With the four quality-excluded recordings
restored, median correlation across nine reserved recordings fell to
0.908 at the lower site with source means and 0.834 with the limited timing
correction. The lower site is a candidate for controlled H10 placement
testing in a seated wearer.

In a simulated fast rise and fall followed by over-range holds, limiting
the 0.2 s timing correction to 0.25 setup spans reduced the worst
first-second hold error from 1.084 to 0.237. The uncorrected readout
reached 0.457 error in that interval. All settled within 0.001 setup
spans after one second in this simulation. The same limited correction
on the archived Polar placement gave Vernier r = 0.510 versus 0.511
with the matched short smoother alone and 0.691 for the published
magnitude correction. The external recordings use a different sensor
and belt with no wearer-directed hold or pace changes. Test the new site
and its hold transitions with paired H10, Vernier and airflow data.

### Faster packet delivery and voluntary breathing

The H10 supports 200 Hz acceleration. A bench study observed 36 XYZ samples
per notification at that setting. We tested whether receiving new chest motion
about every 180 ms could improve feedback while keeping the same 120 ms trailing
average, 0.12 s exponential smoother, 10 Hz display and fixed output scale.
The timing adjustment uses the last three packets and adds at most 0.25 setup
spans in either direction. A steady input makes the adjustment zero. These
benchmarks use recorded movement with modeled notification times.
[Polar H10 specifications](https://github.com/polarofficial/polar-ble-sdk/blob/master/documentation/products/PolarH10.md)
· [Measured H10 packet configuration](https://arxiv.org/abs/2611.30774)

**Quiet supine breathing.** In the [16-site chest array](#compare-sixteen-recorded-chest-placements),
the same site 4 cm below the xiphoid and the same direction were selected on the
four development wearers at both rates. Each rate uses the latest available
native observation, rounded to 1 mg, and its own earlier sensor-only setup scale.
The results below are medians across the same five reserved wearers. Small gains
describe the smaller half of reference rises and falls. One is the ideal gain.

| Modeled rate and timing | Belt r | PLV | Level RMSE | Small rise / fall gain | Wearers at r ≥ 0.90 |
|---|---:|---:|---:|---:|---:|
| 100 Hz, direct | 0.833 | 0.993 | 0.371 | 0.82 / 0.85 | 1 of 5 |
| 100 Hz, limited timing adjustment | 0.918 | 0.994 | 0.359 | 1.12 / 1.14 | 3 of 5 |
| 200 Hz, direct | 0.897 | 0.995 | 0.355 | 1.04 / 0.90 | 2 of 5 |
| 200 Hz, limited timing adjustment | 0.931 | 0.996 | 0.346 | 1.07 / 1.10 | 3 of 5 |

With the four source quality exclusions restored, 5 of 9 reached 0.90 at
200 Hz with limited timing. Median r was 0.924 and level RMSE was 0.527.
Two of the original five reserved wearers still had r close to 0.62.
[Reproduce the cadence and placement comparisons](benchmark_chest_array.py)

#### Compare packet averages below the xiphoid

Run `uv run analysis/benchmark_chest_array.py <Munck-v2-folder> --lower-site-averages --pilots`.
Keep the previously selected lower midline site, 4 cm below the xiphoid.
At 200 Hz, average the last 30, 60, 120 or 180 ms of each completed
36-sample packet. All windows use the same release times and 1 mg rounding.
Each average uses seconds 5–35 to set its own accelerometer-only
center and scale. Use a 0.12 s smoother and either direct tilt or the
fixed three-packet prediction limited to 0.25 setup spans. The limit
applies only to the prediction. Keep the four
development wearers for polarity and choice of window, and compare the
same five reserved wearers and the nine-wearer sensitivity set.

| Packet average with bounded lead | Development belt r | Reserved belt r | PLV | Peak / trough MAE | Breath-depth r at belt rises / falls |
| --- | ---: | ---: | ---: | ---: | ---: |
| 30 ms | 0.863 | 0.833 | 0.991 | 0.323 / 0.301 | 0.691 / 0.476 |
| 60 ms | 0.873 | 0.897 | 0.993 | 0.311 / 0.284 | 0.683 / 0.662 |
| 120 ms | 0.888 | 0.931 | 0.996 | 0.261 / 0.295 | 0.701 / 0.664 |
| 180 ms | 0.885 | 0.930 | 0.996 | 0.271 / 0.292 | 0.705 / 0.723 |

Depth correlation compares the size of each rise and fall at the belt's
turns, then summarizes across wearers. The 120 ms bounded model reached
r ≥ 0.90 in 3 of 5 reserved wearers and 5 of 9 with the source quality
exclusions restored. Its median gains for smaller rises and falls were
1.07 and 1.10. Direct 60 ms gave somewhat higher breath-depth agreement
(0.759 / 0.791) and lower waveform agreement (r = 0.898).

On programmed four-second high and low levels, 60 ms with bounded lead
reduced the worst first-second error from 0.153 to 0.126 spans compared
with 120 ms. Both reached late-hold error below 0.014 spans and retained
at least 95% of the two 0.12-span adjustments. The recorded array supplies
quiet supine motion. The holds and H10 delivery schedule are simulated.
The native H10 pilot comparison runs separately with its original
mounting and Vernier. Use 120 ms with bounded lead as the lower-site
waveform candidate and record the 60 ms readouts for held and small-depth
comparisons on the prospective wearer clock.
[Published results](../docs/polar-tracking/control/index.md#can-a-shorter-packet-average-help-below-the-xiphoid)

#### Confirm the lower-site timing advance with the newest packet motion

Run `uv run analysis/benchmark_lower_site_lead_support.py <Munck-v2-folder>`.
Use the same lower-midline site, 120 ms average, 0.12 s smoother and frozen
Polar-only setup for all four readouts. At each tick compare the projected
levels of the two 60 ms halves of the latest completed packet. Require their
difference to have the same sign as the original three-packet prediction.
In the speed-limited variant, multiply that difference by the prediction
horizon divided by 0.06 s and limit the existing correction to that size.
The horizon is the packet age plus 0.20 s and the original correction is
limited to 0.25 setup spans. The base height keeps its existing range.

| 120 ms readout | Reserved array belt r | PLV | Level RMSE | Breath-depth r at rises / falls | Original-pilot Vernier r | Generated first- / fourth-second error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 0.897 | 0.995 | 0.355 | 0.750 / 0.784 | 0.473 | 0.241 / 0.004 |
| Existing lead | 0.931 | 0.996 | 0.346 | 0.701 / 0.664 | 0.485 | 0.119 / 0.004 |
| Direction confirmed | 0.920 | 0.994 | 0.347 | 0.731 / 0.747 | 0.470 | 0.119 / 0.004 |
| Speed limited | 0.918 | 0.995 | 0.349 | 0.733 / 0.749 | 0.472 | 0.116 / 0.004 |

The array medians use five reserved supine wearers, with polarity selected
on four separate wearers. All three timing variants reached r ≥ 0.90 in
three of five. With the four source exclusions restored, waveform r for
the three timing variants was 0.924, 0.920 and 0.916. The depth improvement
seen in the five reserved wearers was mixed in that sensitivity set.
On 24 reserved trials from the original two H10 pilots, the vibration
comparator reached r = 0.778. Each of the four 120 ms approaches passed
0 of 12 low windows for both height and steadiness. Confirmation recovered
1 of 48 uncued pace changes versus 2 for the existing lead and 5 for
the vibration comparator. The wearers saw Vernier feedback.

Generated holds use a two-degree setup range, whole-mg rounding and
four offsets of the breath transitions relative to packet delivery.
Error is the largest across offsets of the pooled 95th-percentile
absolute error at each set of hold seconds. After settling, all four
readouts retained at least 96% of both 0.12-span adjustments,
with held levels at approximately 1.33 and −0.33 before those adjustments.
Keep the existing timing readout for the first physical lower-site comparison.
[Published comparison](../docs/polar-tracking/control/index.md#does-checking-the-newest-part-of-a-packet-help-at-breath-holds)

#### Run the lower-site packet comparison live

Set Polar Stream Mini to raw H10 acceleration at 200 Hz. Mount the H10
about 4 cm below the xiphoid in the intended feedback posture, with the
specified sensor axis running head to foot. Use the actual OSC address
and a new session name.

```powershell
python analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 200 --lower-site-packet-comparison --lower-site-axis x --record-raw-osc --csv .for-ai-local/lower-polar.csv
python analysis/polar_control_display.py --source-id lower-polar --csv .for-ai-local/lower-display.csv
```

Mark comfortable low, middle and high levels when prompted. The high
and low Polar readings set the sign on the selected axis. Then breathe
comfortably at a freely chosen pace for 35 seconds in the same posture.
Both packet averages warm up during the first five seconds. Each sets
its own angular center and fixed 5th–95th percentile span from the
remaining 30 seconds. Add 0.5 to center the displayed setup scale.
Vernier and airflow stay independent of the fit.

The default feedback is `polar_lower_120ms_lead`. For a counterbalanced
take select `--feedback-mapping polar_lower_60ms_lead`. Each take also
records `polar_lower_60ms_direct` and `polar_lower_120ms_direct`. All
four share the same 10 Hz emission times. A gap blanks the comparison
and it resumes after the packet timing qualifies again. The fixed scale
follows further tilt above and below the setup interval. The ±0.25-span
limit applies to the recent-motion prediction, which falls to zero
when two successive packet levels agree.

Record the raw and comparison streams, actual display, Vernier and
airflow in LabRecorder. The [wearer XDF export](#prepare-a-wearer-control-xdf-for-scoring)
checks exact feedback replay from the consumed packets and exports all
four signals for scoring. Use independent airflow and posture when
scoring [four-second holds and posture return](#score-holds-after-returning-to-the-starting-posture).
The software OSC-to-LSL rehearsal fitted 299 setup ticks. It preserved
generated held values near 1.93 and −0.67, blanked 15 output ticks during
loss and requalification, and replayed all four estimates with zero
difference across 183 recorded inference ticks. The XDF paired these
outputs with generated reference and screen streams. The two held levels
were separated by 1.10 times the independently scaled reference range
between those same holds.
[Live comparison summary](../docs/polar-tracking/control/index.md#can-i-try-the-lower-site-readout-live)

#### Replay the live calculation on the original H10 pilots

Run `uv run analysis/benchmark_lower_site_pilot_replay.py` on the two
expanded pilot recordings and the published trial metadata. Use the
original 100 Hz H10 packets in their recorded order, the inferred
delivery times and the original 10 Hz inference grid. Run the same
60 ms and 120 ms direct and bounded-lead code as the live tracker
with six and twelve measured samples per window, respectively. These
recordings used the original sensor placement and Vernier feedback.

Compare first marking the range with using the opening quiet block.
In each, allow five seconds of smoothing warm-up and fit the next
30 seconds. Use the first two guided setup breaths as proxies for
the new live low and high marks. Compare using the device's X axis
with learning the direction between those two Polar readings.
Freeze the fit before scoring. The candidate waveforms use the same
fixed scales throughout later trials and rests. Vernier supplies
only evaluation samples.

| Setup and tracker | Vernier r | PLV | Height RMSE | Offline RMSE after a constant shift per trial |
| --- | ---: | ---: | ---: | ---: |
| Vibration-corrected tilt | 0.778 | 0.933 | 0.398 | 0.231 |
| Marked range, fixed X, 120 ms lead | 0.474 | 0.896 | 1.379 | 0.358 |
| Marked range, learned direction, 120 ms lead | 0.485 | 0.899 | 1.293 | 0.350 |
| Opening quiet, learned direction, 120 ms direct | 0.473 | 0.916 | 1.917 | 0.437 |

The constant shift is the mean error against Vernier within each trial.
It is a hindsight diagnostic and stays outside the tracker. Across the
24 reserved trials, none of the new settings reached r ≥ 0.90 on an
individual trial. The best waveform setting reproduced 86% of both
rises and falls, and its peak and trough errors were 1.14 and 1.22
setup spans. The quiet setup with its 120 ms direct calculation
reproduced 98% and 100% of the rise and fall, while absolute height
was farther from Vernier.

The learned direction with the marked range and 120 ms lead passed
0 of 12 steady-and-accurate quiet checks and followed 2 of 48 eligible
pace changes. Its cue-adjusted same-cue difference correlation across
12 trial pairs was 0.130, compared with 0.231 for vibration-corrected
tilt. Keep the latter as the original-placement comparator. Test the
lower placement with actual 200 Hz packets and independent airflow
and Vernier to establish hold and depth control there.
[Published comparison](../docs/polar-tracking/control/index.md#does-the-lower-site-calculation-transfer-to-the-original-pilots)

#### Measure the lower-site tolerance to posture motion

Run `uv run analysis/benchmark_lower_site_posture_budget.py <Munck-v2-folder>`.
Use the already selected 120 ms average with bounded lead, the lower
midline array site, and the same setup and held-out split. Freeze the
angular scale from the earlier chest recording. The development
wearers set one polarity before evaluating the held-out wearers.

On the later recorded breathing, impose repeated positive and negative
tilts on the modeled packet averages. Each tilt ramps for a second,
stays displaced for five seconds and returns over one second. Apply the
rotations in the breathing direction, at 45° to it and perpendicular to it
without changing the original belt reference. Take the worse of the
two signs per wearer, then take the median across wearers.
The zero-tilt result reproduces the previous waveform comparison.

Use the same fitted scales for generated high and low levels of 1.35
and −0.35 with an imposed input change of ±0.12 after the first hold.
Apply the modeled lean to the native acceleration before 1 mg rounding
and packet averaging. Score separate four-second holds before and after
the small adjustment, both during the displaced posture. A joint pass
requires both holds within 0.10 spans for height error and movement
width, plus signed adjustment gain between 0.80 and 1.20.

| Modeled tilt | Reserved belt r | PLV | Median worst hold error | Holds and adjustment both pass |
| --- | ---: | ---: | ---: | ---: |
| None | 0.931 | 0.996 | 0.009 | 10/10 |
| 0.10° along breathing tilt | 0.918 | 0.995 | 0.050 | 13/20 |
| 0.25° along breathing tilt | 0.852 | 0.990 | 0.128 | 8/20 |
| 0.50° along breathing tilt | 0.700 | 0.971 | 0.248 | 0/20 |
| 0.50° at 45° | 0.790 | 0.984 | 0.162 | 4/20 |
| 0.50° perpendicular to breathing tilt | 0.931 | 0.996 | 0.009 | 18/20 |

At 0.50° along the breathing direction, the generated adjustment still
passed in 16 of 20 cases. The tilt shifted both held heights. For an
ideal tilt in the same plane, rotating through one tenth of the setup
angle range shifts output by 0.10 setup spans. That angle was
0.082°–0.420° for the five reserved calibrations, with a median of
0.211°. These are modeled geometry and quantization results. Use the
measured H10 setup range to choose the independent posture reference's
resolution and score actual false height during a lean and on return.
[Published comparison](../docs/polar-tracking/control/index.md#how-much-tilt-can-the-lower-site-readout-tolerate)

#### Compare nearby placements under the same modeled lean

Run `uv run analysis/benchmark_chest_array_posture_placement.py <Munck-v2-folder>`.
Use one site at a time from the 4-by-4 sensor array. Freeze each site's
angular scale from its early setup and take its sign from the four
development wearers. Apply the same positive and negative 0.25°
rotations about each of the array's X and Y axes across all 16 sites,
using the same packet timing, waveform scoring and generated
four-second hold checks as the lower-site test. Rotation axes stay
fixed across sensor locations. [Array layout and recordings](https://link.springer.com/article/10.1007/s13246-025-01657-4)

Select one fixed placement in development by the weaker of its two
axis-specific waveform results. Require at least the lower midline's
combined hold-and-adjustment pass count and the same number of
qualifying development wearers. This again selected the lower midline
at row 4, column 2. Compare that fixed placement with selecting among
the xiphoid, lower midline and its immediate neighbors using only the
wearer's Polar setup. The personal rule selects the location with the
smallest modeled height error at the two test angles, applied to
generated high and low levels using its frozen scale.

| Placement, five reserved wearers | No-tilt belt r | X rotation belt r | X holds and adjustment both pass | Y holds and adjustment both pass |
| --- | ---: | ---: | ---: | ---: |
| Xiphoid | 0.415 | 0.291 | 0/20 | 8/20 |
| Lower row, column 1 | 0.816 | 0.750 | 2/20 | 12/20 |
| Lower midline | 0.931 | 0.852 | 8/20 | 19/20 |
| Lower row, column 3 | 0.885 | 0.799 | 0/20 | 15/20 |
| Polar-only placement choice | 0.931 | 0.852 | 8/20 | 17/20 |

The personal rule selected column 3 for one of five held-out wearers
and the lower midline for the rest. Including the four source quality
exclusions reduced median X-rotation height RMSE from 0.540 to 0.458
spans for the personal rule, with the same waveform r and 18 of 36
joint X-rotation passes. The source recordings capture quiet breathing
while lying down. The imposed rotations and hold changes are simulated.
Use the lower midline as the first placement in the paired H10, Vernier
and airflow recording.
[Published placement comparison](../docs/polar-tracking/control/index.md#does-moving-the-sensor-sideways-help-during-a-lean)

#### Choose a strap placement from setup motion alone

Run `uv run analysis/benchmark_chest_array_setup_placement.py <Munck-v2-folder>`.
Use the four nearby sites from the posture comparison. Fit a separate
Polar-like calibration to seconds 5–35 at each site. Give each estimate
the same modeled 200 Hz delivery, 120 ms average, fixed timing lead and
development-set polarity. One setup rule picks the largest 5th–95th
percentile angle span. The other splits the same setup into two
15-second halves and uses the weaker of the two ratios of motion
in the breath direction to other motion. The numerator is Hann-windowed
power from 0.10 to 0.65 Hz. The denominator is all remaining power in
that direction plus all sideways power and a noise floor of
`(0.001 rad)²`. The choice is fixed for the later recording.

| Placement rule, five reserved wearers | Belt r | Phase locking | Rise / fall depth r | Peak / trough MAE | r ≥ 0.90 | Generated holds and adjustments |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed lower midline | 0.931 | 0.996 | 0.701 / 0.664 | 0.261 / 0.295 | 3/5 | 27/40 |
| Widest setup range | 0.931 | 0.996 | 0.726 / 0.714 | 0.261 / 0.284 | 3/5 | 25/40 |
| Clearest movement in both setup halves | 0.917 | 0.994 | 0.510 / 0.458 | 0.282 / 0.406 | 3/5 | 20/40 |
| Best nearby site using the later belt | 0.931 | 0.996 | 0.740 / 0.714 | 0.261 / 0.284 | 3/5 | 21/40 |
| Best of up to 16 sites using the later belt | 0.931 | 0.989 | 0.641 / 0.574 | 0.261 / 0.295 | 3/5 | 20/40 |

Depth correlation compares the magnitude of individual rises and falls
at the belt's turns. The widest-range rule switched one reserved
wearer to the adjacent position, raising their r from 0.617 to 0.885.
For the other wearer below 0.90, looking across the positions with
valid setup fits improved r from 0.622 to 0.864. Two wearers had
15 valid sites and the other three had 16. With four source
quality exclusions restored, all methods reached 0.90 in five of nine
wearers. The widest range reduced median height RMSE from 0.527 to
0.412 spans in that sensitivity set. Selecting by r using the later
belt is a retrospective limit for these readouts and positions.

The hold challenge uses both signs of a modeled 0.25° rotation about
each of two axes. At each high and low level, require accuracy,
steadiness and a visible 0.12-span adjustment. These are generated
tests on the fitted angle scales. The human recordings are quiet
supine breathing from the chest array and its own abdominal belt.
Keep the lower midline for the first H10–Vernier test. Setup range
can identify a candidate location to compare in a separate take.
[Published calibration placement comparison](../docs/polar-tracking/control/index.md#can-setup-pick-a-better-strap-position)

#### Compare how the 30-second range sets height and gain

Run `uv run analysis/benchmark_lower_site_setup_range.py <Munck-v2-folder> --pilots`.
Use the same recorded setup interval, direction and timestamps for all
three fits. The lower-site readout averages the last 120 ms of each
completed packet and uses the existing capped timing advance. Compare
the current fit, which maps the time median to 0.5 and uses the pooled
5th–95th percentile width, with these alternatives:

- Set 0.5 halfway between the pooled 5th and 95th percentiles and use
  their width.
- Split setup into three consecutive ten-second intervals. Take the
  median of their percentile midpoints and the median of their widths
  separately. Require a clear range in at least two intervals.

The three fits keep a fixed, linear scale beyond the setup range. The
timing advance vanishes on steady input. The array uses modeled 200 Hz
delivery from the lower-midline accelerometer and the sign fixed on
the development wearers. Its abdominal belt keeps its own original
setup median and range for all alternatives. The two H10 pilots use
the original 100 Hz packets at the original placement, with the early
marked direction and the same measured Vernier reference across fits.
The evaluation scores height at the belt's turn times with no fitted
lag. Belt data from evaluated wearers enter only the scoring.

| Polar setup | Lower-site belt r | Lower-site peak / trough MAE | Pilot Vernier r | Pilot peak / trough MAE | Pilot pace changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pooled time median | 0.931 | 0.261 / 0.295 | 0.485 | 1.135 / 1.219 | 2/48 |
| Pooled endpoint midpoint | 0.931 | 0.496 / 0.515 | 0.485 | 1.153 / 1.239 | 2/48 |
| Three repeated ranges | 0.931 | 0.354 / 0.568 | 0.488 | 2.029 / 1.743 | 6/48 |

Report the median across five reserved array wearers and the equally
weighted pilot means across 24 reserved trials. The height units are
the corresponding dataset's reference setup spans. Lower-site phase
locking was 0.996 with all three fits. The repeated fit amplified the
pilots' rise and fall gains from 0.861/0.860 to 1.273/1.279. All three
failed the joint height and steadiness check on all 12 later quiet
Vernier windows.

Replay generated high and low plateaus at 1.35 and −0.35 with an
additional 0.12-span adjustment away from the setup range at each end.
Judge the four settled four-second windows using mean absolute height
error and 5th–95th width, both at most 0.10 spans. A deliberately
three-times-deeper final setup interval reduced adjustment gain to
0.38 with either pooled fit. The repeated fit recovered 1.06 and
passed four of four holds. When a posture offset affected the final
two setup intervals and was absent during evaluation, the repeated
fit preserved the adjustment gain but passed zero of four absolute
hold checks. These are generated inputs. Keep the pooled fit for the
first paired lower-site H10 recording and use visibly inconsistent
practice breaths as a reason to check posture and repeat setup.
[Published calibration comparison](../docs/polar-tracking/control/index.md#does-repeating-the-breathing-range-improve-calibration)

#### Compare breathing axes from stable setup marks

Run `uv run analysis/benchmark_lower_site_stable_axis.py <Munck-v2-folder>`.
Compare the device's nominal axis, the direction joining the high and
low Polar marks, and the same direction with a correction for movement
within the marks. Normalize XYZ samples as gravity directions. In the
plane perpendicular to the median setup direction, subtract each mark's
componentwise median and pool the residuals. Use the existing
`posture_weight` fit with a ridge of 0.25 times the covariance trace.
The fit keeps a positive low-to-high response while reducing movement
along the side of the breathing axis that covaries with height.
Normalize the resulting direction and use the same fixed 30-second
range fit, 120 ms packet average, smoother and timing prediction.

The chest array substitutes the lowest and highest tenths of the nominal
gravity coordinate within the initial 30-second recording for explicit
marks. Use the polarity assigned on the four development participants
and score the next segment against the array's own belt. At the original
H10 placement, the recorded cue identifies candidate high and low
windows of two early breaths. Neither archived setup contains deliberate
posture leans at fixed verified depth. Vernier scores the same 24 reserved
trials and later quiet windows for all arms.

| Calibration direction | Reserved array belt r | Array PLV | Array rise / fall depth r | Pilot Vernier r | Pilot peak / trough MAE | Pilot pace changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal device axis | 0.9312 | 0.9960 | 0.701 / 0.664 | 0.474 | 1.224 / 1.294 | 3/48 |
| Direction between the marks | 0.9302 | 0.9962 | 0.716 / 0.695 | 0.485 | 1.136 / 1.220 | 2/48 |
| Noise weighted | 0.9325 | 0.9955 | 0.704 / 0.669 | 0.505 | 0.983 / 1.098 | 2/48 |

All three met r ≥ 0.90 in 3 of 5 reserved array wearers. Restoring the
four source exclusions gave 5 of 9 and median r of about 0.924 in all
three. Noise weighting reduced pilot rise and fall gains from
0.861 / 0.860 to 0.838 / 0.830 relative to the marked direction.
All three passed 0 of 12 low Vernier windows for both height and
steadiness. The original-placement vibration comparator reached
r = 0.778 on those same 24 trials. Keep the existing fixed axis for the
first lower-site wearer comparison.

Generated tests put fixed-direction variation into the low and high
marks. They then add drift during four-second held levels beyond the
calibration range and two 0.12-span departures from those levels. When
the drift kept the setup direction, noise weighting reduced worst mean
absolute height error from 0.113 to 0.053 spans and passed 4 of 4 joint
height and steadiness checks instead of 2. When the drift direction
changed, worst error rose to 0.171 spans and only 1 of 4 passed. When
the drift was aligned with breathing, every setup missed all four holds.
The noise-weighted fit retained approximately 104% of both deliberate
steps in all three simulations. The alignment error persisted as a
wrong held height even when the small adjustment was accurately visible.
[Published calibration-axis comparison](../docs/polar-tracking/control/index.md#can-calibration-learn-which-strap-motion-to-discount)

#### Separate lower-chest height error from timing

Run `python analysis/benchmark_lower_site_height_error.py <Munck-v2-folder> --pilots`.
Start with the same signed lower-midline signal, 30-second setup,
modeled 200 Hz delivery and 120 ms average with bounded lead. Use
the abdominal belt only as a comparison on the evaluated wearers.
On the four development recordings, fit the following maps to the
belt using equally weighted least squares per wearer. Freeze them
before applying to any reserved recording.

- Fit one shared center and positive gain.
- Add the sideways angle to that fit. Compute it from the same
  smoothed packet and express it in the wearer's Polar setup spans.
  Let its signed coefficient range from −1 to +1.
- Keep each wearer's Polar center. Fit the shared gain from signals
  centered separately within the development recordings, then limit
  that gain to 0.90–1.10. This limits the height change due to the
  gain adjustment to 0.10 spans within one span of center.

The three maps use only completed Polar packets in evaluation.
They keep their slopes beyond the setup range. The full shared
fit assigned a gain of 0.614. The center-preserving fit selected
0.90, and the sideways fit used a sideways coefficient of 0.574.

| Mapping, five reserved lower-chest recordings | Belt r | Peak / trough MAE | Rise / fall gain | Generated holds and adjustments without lean | With ±0.25° in-plane lean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current Polar-only setup | 0.931 | 0.261 / 0.295 | 1.100 / 1.086 | 10/10 | 8/20 |
| Shared center and gain | 0.931 | 0.183 / 0.353 | 0.675 / 0.666 | 0/10 | 0/20 |
| Shared scale and sideways tilt | 0.891 | 0.401 / 0.305 | 0.767 / 0.770 | 0/10 | 0/20 |
| Fixed center and limited gain | 0.931 | 0.331 / 0.265 | 0.990 / 0.977 | 7/10 | 6/20 |

Score peaks and troughs at the independent belt's turn times with
no lag adjustment. In the generated cases, a pass requires both
accurate, steady hold height and 80%–120% recovery of the subsequent
0.12-span adjustment. With the four quality-excluded wearers restored,
median waveform r was 0.924 for the current scale and the two fits
that changed only center or gain, and 0.891 with the sideways feature.

Separately, diagnose the current readout with reference-assisted
fits. Remove six ticks from each edge so all shifts compare the
same reference samples. Partition the original squared error into
the squared mean-height difference, squared standard-deviation
difference, and the remaining shape and timing component. Average
those energies across wearers before computing proportions. The
five reserved lower-chest recordings gave **74.1%** mean height,
**8.4%** swing size and **17.4%** shape and timing. Fitting one
offset and nonnegative gain to the full evaluation from each
wearer lowered median RMSE from **0.346 to 0.118**. Searching one
fixed shift within ±0.6 s per recording left median r and RMSE
at **0.931** and **0.118**, respectively. The diagnostic uses
the evaluation belt and can use later Polar samples.

On the original H10 pilots, run the same diagnostic within each
of the 24 reserved trials using measured Vernier and actual 100 Hz
Polar packets. On the common trimmed ticks, the 120 ms lead with
marked direction reached median r of 0.568 and RMSE of 1.306.
The hindsight gain, offset and shift gave r of 0.728 and RMSE of
0.183. Vibration-corrected tilt reached 0.806 originally and 0.841
with hindsight. These are medians after edge trimming. The shared
lower-chest maps were evaluated only on the chest-array recordings.
Keep the current lower-site candidate for the paired physical
recording, with an independent check of actual starting and held
height.
[Published calibration and timing comparison](../docs/polar-tracking/control/index.md#where-does-the-lower-chest-height-error-come-from)

#### Check a low breathing height before the next block

Run `python analysis/benchmark_lower_site_zero_check.py <Munck-v2-folder> --pilots`.
Keep the signed setup, 120 ms average, lead and gain. Compare each
completed Polar capture with the matching statistic from the earlier
setup. Add the difference as a constant to the following tracking
block. This changes absolute height and preserves the size and timing
of each movement within the block. The comparison uses the rest
median, the most recent low, or the average of the two most recent
lows if they agree within 0.10 setup spans. If a method lacks a
valid setup or fresh capture, keep the original scale for that block.

The archive uses smoothed local troughs detected from the completed
capture as proxies for marked exhalations. Require 0.08 setup spans
of prominence, at least two seconds between troughs, and two
neighboring samples on each side. The proxy height is the median
of the five samples centered on the trough. Smooth only the copied
capture when locating troughs. On the array, use the original 30
setup seconds for the initial levels and compare 15 seconds of
recorded breathing followed by 25 scored seconds in disjoint
intervals. On the native 100 Hz H10 pilots, use the first eligible
pretrial marks completed by the end of the earlier setup trial to
set the initial levels. Use each later scheduled pretrial rest
and the first ten seconds of an uncued break as the corresponding
captures. The belts enter only when scoring.

| Polar height check | Lower chest RMSE | Lower chest peak / trough MAE | Lower chest wearers improved | Original H10 RMSE | Original H10 joint quiet passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current scale | 0.356 | 0.263 / 0.306 | — | 1.293 | 0/12 |
| Rest median | 0.361 | 0.229 / 0.312 | 2/5 | 0.632 | 1/12 |
| One low | 0.277 | 0.201 / 0.225 | 3/5 | 0.923 | 0/12 |
| Two agreeing lows | 0.326 | 0.251 / 0.276 | 2/5 | 1.242 | 0/12 |

Use the median across five reserved array wearers, with blocks
weighted equally within wearer, and the equally weighted pilot means
across 24 reserved trials. All four variants have the same r within
each block. On this 19-block lower-chest subset the median wearer
mean r was 0.960. The single low changed all 19 blocks and the repeat
rule changed 7. Restoring the four source exclusions, a single low
reduced RMSE for 7 of 9 wearers and the median from 0.536 to 0.426
spans. The rest median had a smaller group median of 0.377 and
improved RMSE for 4 of 9 wearers.

In the generated cases, all three offsets recovered known held
heights after a 0.25-span reading shift with unchanged low levels.
With a single 0.18-span change in the wearer's last low and no
sensor shift, the single-low method introduced 0.18 spans of
height error. The repeat rule kept the original height. When both
later lows were actually 0.18 spans higher during the check, the
repeat rule accepted them and left 0.18 spans of height error.
All methods kept the 0.12-span adjustments after the check.
Use explicitly marked comfortable low exhalations, independent
airflow and posture, and subsequent held levels to test the
alternative prospectively. Retain the current scale for the
first live wearer comparison.
[Published zero-check comparison](../docs/polar-tracking/control/index.md#can-a-low-breathing-point-recover-the-traces-height)

#### Compare a whole breath before resetting height

The same [height check](#check-a-low-breathing-height-before-the-next-block)
also tests two variants using the last two qualifying lows and the
single intervening high from one complete Polar cycle. Find highs
with the same smoothing, prominence and minimum separation as lows.
Use nonoverlapping five-sample medians at all three landmarks.
Compare the capture with the first eligible earlier cycle in the
pilot or the final qualifying cycle in the array setup. The first
variant matches their midpoints, weighting the high and the average
of the two lows equally. The second applies that same offset only
if the three proposed height corrections differ from one another
by at most 0.10 setup spans. When the check cannot apply, retain the
original scale for the block. The correction stays fixed and can
translate levels above and below the original setup range.

| Polar height check | Lower chest RMSE | Lower chest peak / trough MAE | Lower chest wearers improved | Lower chest blocks shifted | Original H10 RMSE | Original H10 trials shifted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current scale | 0.356 | 0.263 / 0.306 | — | 0/19 | 1.293 | 0/24 |
| Rest median | 0.361 | 0.229 / 0.312 | 2/5 | 19/19 | 0.632 | 24/24 |
| One low | 0.277 | 0.201 / 0.225 | 3/5 | 19/19 | 0.923 | 24/24 |
| Whole-cycle midpoint | 0.271 | 0.187 / 0.217 | 4/5 | 15/19 | 1.093 | 8/24 |
| Agreeing cycle landmarks | 0.323 | 0.248 / 0.271 | 1/5 | 2/19 | 1.293 | 0/24 |

These are paired comparisons on the same recorded ticks. All five
variants retain the same within-block correlation. Neither whole
cycle variant passed any of the 12 later quiet H10 checks for both
height and steadiness. When the four excluded array wearers were
included, the whole-cycle midpoint improved 6 of 9 individual RMSEs.
The group median stayed at 0.536 setup spans.

Both whole-cycle checks recovered the held heights after a generated
0.25-span mount shift with unchanged breathing. When the simulated
wearer inhaled deeper during the check and exhaled to the same low,
with no mount shift, the unguarded midpoint introduced 0.225 spans
of height error. The agreement check kept the original height.
Raising all three calibration landmarks by the same amount still
passed agreement and produced 0.18 spans of subsequent error in a
separate generated case. All offsets preserved the 0.12-span
adjustment and the four-second hold widths. Retain the current
live scale. When recording the deliberate low checks, also record
the intervening high and the next low so that both options can be
compared against independent airflow, posture and Vernier.
[Published whole-breath comparison](../docs/polar-tracking/control/index.md#does-a-full-breath-give-a-better-height-check)

#### Test a second complete breath before resetting height

Use the [same marked-rest replay](#check-a-low-breathing-height-before-the-next-block)
and keep the score windows fixed. In the completed setup and check
captures, look for the last two consecutive low–high–low cycles, each
with exactly one high. They share the middle low in these archives.
The first comparison averages the two proposed midpoint offsets. The
stricter comparison uses that mean only when the six corresponding
landmark changes lie within a 0.10-span band. A missing cycle or a
failed agreement check leaves the original scale in place. The
accepted shift is constant and applies above and below the setup
range. Neither candidate changes gain or timing. In the recorded
pilots the paired setup cycles come from the same early rest capture.

Run `python analysis/benchmark_lower_site_zero_check.py <Munck-v2-folder> --pilots`.
On five reserved lower-chest array wearers, **8 of 19** blocks had
two cycles in both captures. On the two original H10 pilots, **4 of
24** reserved check captures had two cycles, and **0 of 24** had
two cycles in both captures. The score includes all blocks.

| Polar height check | Lower chest RMSE | Lower chest blocks shifted | Original H10 RMSE | Original H10 trials shifted |
| --- | ---: | ---: | ---: | ---: |
| Current scale | 0.356 | 0/19 | 1.293 | 0/24 |
| One-cycle midpoint | 0.271 | 15/19 | 1.093 | 8/24 |
| One cycle with agreement | 0.323 | 2/19 | 1.293 | 0/24 |
| Two-cycle mean midpoint | 0.347 | 8/19 | 1.293 | 0/24 |
| Two cycles with agreement | 0.356 | 0/19 | 1.293 | 0/24 |

Within-block waveform correlation stayed the same for all five methods.
With the previously excluded lower-chest wearers restored, the
two-cycle mean improved 5 of 9 individual height RMSEs and the group
median stayed at 0.536 setup spans.

The generated comparison distinguishes a **0.18-span shift confined
to the final setup breath** from one reproduced on both breaths.
For the transient case the one-cycle agreement, two-cycle mean and
two-cycle agreement gave later hold errors of 0.180, 0.113 and
0.000 spans. When the wearer breathed 0.18 spans higher for both
check cycles, the repeated methods treated it as a sensor shift
and left the later holds 0.18 spans off. All three recovered
imposed four-second holds after a true
0.25-span sensor shift with repeated levels and preserved 100% of
a subsequent 0.12-span adjustment. Keep the existing one-cycle
comparison for the physical wearer recording. Include both Vernier
and airflow to check whether the wearer repeated their earlier
breath levels. [Published second-breath comparison](../docs/polar-tracking/control/index.md#would-a-second-breath-improve-the-height-check)

**Recorded Polar and Vernier.** The two paced pilots recorded only 100 Hz
acceleration in inferred 36-sample packets. As an optimistic sensitivity
check, release the first 18 samples of each packet at their backdated endpoint,
then release the second half at the usual endpoint. Skip the six midpoints
that did not advance beyond the previous endpoint. This changes timing only
in the replay. The actual first half arrived with the full packet. Each arm
uses the original magnitude correction, setup geometry, trial posture weights
and gain. The timing cap here applies to the final display units. Across the
24 reserved trials direct r moved from 0.511 to 0.519. With the timing
adjustment it moved from 0.508 to 0.500. A faster delivery schedule alone
did little at the original pilot placement.

**Standing breath depth.** Extract each participant archive into its own `SpiroN` folder, preserving the `Full Marker Set` and `Spirometer Files` subfolders. Run `uv run analysis/benchmark_standing_chest_depth.py --data PATH_TO_PARENT`. This compares changes in local skin angle and full chest shape on the same spirometer-defined expirations after a marker-only orientation setup. The output includes coverage, within-person correlations and sensitivity to offline clock alignment. [Versioned source recordings](https://doi.org/10.17866/rd.salford.32587968.v3) · [Results and scoring](https://georgefejer91.github.io/breathing-polar/polar-tracking/control/#how-much-breath-depth-does-local-chest-tilt-capture-in-standing-people)

**Standing breath depth with measured torso rotation removed.** Add
`--back-frame` to the standing comparison. At each optical sample, define
the vertical axis from the midpoint of the two lower back landmarks to
the midpoint of two marks behind the clavicles. Cross the mean anatomical
left vector from these two pairs with that axis to obtain anterior. Score
the local chest angle in this moving frame and halfway from the fixed
setup angle to the moving-frame angle, along the shortest angular change.
Repeat for the central and right chest segments. Also project the optical
front-to-back thickness onto the moving anterior axis. All tilt signs are
set using optical thickness in the first recording. Subsequent reference
data enter only alignment and scoring. The rigid-body simulation keeps the
prescribed pitch through rotations on all three axes and translation.

Use the common sample masks and 321 complete expirations across 62 later
trials from 21 people. The central tilt's median waveform r was 0.575 with
the fixed frame, 0.527 halfway to the moving frame and 0.461 with the full
correction. Median correlation with expiratory depth was 0.325, 0.175 and
0.017 in the same order. Centering depth within trials gave 0.330, 0.362
and 0.309. Whole-chest shape gave waveform r = 0.941 and depth r = 0.895.
The 57 trials where both clock estimates agreed within 0.5 s gave depth
r = 0.332, 0.380 and 0.233 for the three angles. These comparisons use
spirometry in standing people. Their moving optical frame is a diagnostic
for testing the effect of posture compensation on local tilt.
[Published comparison](../docs/polar-tracking/control/index.md#does-removing-torso-rotation-help-chest-tilt-track-breath-depth)

**Standing expansion from a short strap path.** Run
`python analysis/benchmark_standing_strap.py --data PATH_TO_PARENT` on the
same original standing recordings. Compare straight-segment lengths
between physical surface markers. The xiphoid-height front path is
`L11_4 → L9_4 → L13_4`. The back path is `L4_3 → L1_3 → L7_3`.
The chest loop joins the front and back paths in opposite traversal order.
The lower loop joins the lowest abdominal marker and pelvis landmarks to
the lower back row. Its shape differs from a continuously measured waist
tape. Compare the loops alone and with fixed weights of 25% chest and 75%
lower loop. Evaluate on matched samples and 321 complete expirations
across 62 later trials from 21 people. The back path reached waveform
r = 0.902 and depth r = 0.768. The close-to-xiphoid loop gave 0.888 and
0.537. Whole-chest optical shape gave 0.941 and 0.895.

Model the back path as a drive to a 15 mm rotor with 0.10 mm of mechanical
play and whole-mg rounding. Freeze the path midpoint and signal scales
from the first 20 seconds of the first recording. Read the rotor at 180 ms
packet arrivals using the latest completed angle or the completed
packet's mean. A short timing correction adds the most recent
packet-to-packet change to that mean, limited to a quarter of the earlier
setup span. A second forecast uses agreeing changes across thirds of the
same packet. Both terms vanish on steady input. Use the measured back
frame to test support roll about an anterior axle as an additive angular
error. This optical simulation uses archived camera sampling and clock
registration from the common sync breath. The modeled rotor reads only
completed packets.

At 2:1 reduction, the largest required displacement was 15.49 mm from
neutral, including the later sync breath. All 21 wearers cleared the 5°
setup-readability check and fitted the ±20 mm travel limit. Direct 1:1
transmission covered 10 of 21 and 2:1 amplification covered none. The
reduced latest-sample estimate reached r = 0.872. Averaging the reduced
packet gave r = 0.864, depth r = 0.737, PLV = 0.942 and fall gain 0.948.
Peak and trough level errors were 0.425 and 0.335 setup spans. Adding the
one-packet lead raised r to 0.886, with depth r = 0.635 and PLV = 0.697.
The known-level simulation retains high and low levels once the filter
has settled. The original recordings lack deliberate holds and a physical
H10 strap. [Published comparison](../docs/polar-tracking/control/index.md#can-a-strap-across-the-back-drive-the-polar)

**Straight span versus a guided back path.** Run
`python analysis/benchmark_back_path_geometry.py --data PATH_TO_PARENT`.
Compare eleven marker paths across the same 321 expirations in 62 later
standing trials from 21 people. All paths use the shared clock registration.
The three-point path reached waveform r = 0.902 and breath-depth r = 0.768
against spirometry. The straight distance between the outside markers
reached 0.893 and 0.758. A model that only contacts an outward-projecting
middle marker reached 0.902 and 0.785. Isolating the extra length of the
bend gave waveform r = −0.442. Moving the guide 20 mm sideways in either
direction left waveform r near 0.90.

With the same 2:1, 180 ms H10 simulation and five-packet, 90 ms trend,
the straight and three-point paths gave waveform r of 0.880 and 0.877,
depth r of 0.728 and 0.719, and PLV of 0.946 and 0.932. Peak and trough
errors were 0.362 and 0.370 setup spans for the straight path, and
0.405 and 0.377 for the guided path. The normalized fall gain was
0.950 and 0.979, respectively. Fixed 2:1 covered 20 of 21 straight-path
setups. Switching to 1:1 only when the first 20 seconds of simulated rotor
motion fell below 5° covered all 21 within ±20 mm. Keep the chosen ratio
fixed for the later trials. The 2 mm guide-only displacement test produced
0.115 mm of false travel with the nominal guide and 0.490 mm with a guide
set 10 mm farther out. A real 0.12-setup-span width change was 0.671 mm.
These are geometric and transport simulations with no new paired
H10–Vernier recording. [Published comparison](../docs/polar-tracking/control/index.md#would-a-straight-span-between-two-back-anchors-work)

**Straight back drive reduction.** Run
`python analysis/benchmark_straight_back_drive.py --data PATH_TO_PARENT`.
Test four fixed ratios and six progressive drives on the same straight
marker path. Use the first 20 camera seconds to set the neutral, apply the
fixed drive and inverse, and check 5° of readable setup motion from
completed 180 ms packet means. Test full recorded travel against ±20 mm
with a further 0.5 mm allowance for centering error. The earlier straight
path comparison checked setup with the latest completed angle. Using the
packet mean here gave 19 of 21 readable 2:1 setups.

The selection on eight participants favored 5:4 among fixed drives. It
covered only eight of 13 held-out participants. The 3:2 drive fit all 21,
leaving at least 2.13 mm before the centering allowance. The best
development progressive drive was direct within 3 mm of neutral and
2:1 outside it. With 0.10 mm of simulated play, the worst retained fraction
of a 0.48 mm reversal across three levels and both directions was
0.691 at 3:2, 0.558 at 2:1, and 0.588 for that progressive drive. At
0.05 mm play, the 3:2 worst fraction was 0.820. All three kept
a constant signal during the final second of each simulated hold.

Across 237 matched expirations in 39 trials from 13 held-out participants,
3:2 and 2:1 each reached waveform r = 0.880 against spirometry. Their PLVs
were 0.946 and 0.949. The 3:2 peak and trough errors were 0.420 and
0.425 setup spans. This is a geometry and transport simulation. The
[physical bench program](../experiment/polar-linkage-bench/README.md#run-the-single-input-back-strap-check)
supports `--ratio 1.5` and expects 0.32 mm of drum travel from the
0.48 mm input. [Published comparison](../docs/polar-tracking/control/index.md#can-a-32-drive-preserve-smaller-changes-with-room-for-deep-breaths)

**Straight back support orientation.** Run
`python analysis/benchmark_straight_back_support.py --data PATH_TO_PARENT`.
Use the shoulder and lower-back marker pairs to estimate a local torso
frame. Treat each wearer's first 20 seconds of standing orientation as
upright. Project that fixed vertical into the plane perpendicular to the
drum axle, subtract its setup angle and add the resulting angle to the
3:2 rotor. Screen eight horizontal axle bearings on eight participants
using the across-wearer median of the 90th percentile of four-second
absolute angle errors. The test selects a front-to-back axle.

On the other 13 participants, replay 223 non-overlapping four-second
standing motion blocks before the sync breath at each of two imposed
fixed strap lengths. Each level keeps the width fixed at 4 mm from
neutral, above or below. Require mean absolute height error and the
middle-90% signal range both to stay within 0.10 setup spans. At full
coupling, the front-to-back axle passed 402 of 446 replays and a
left-to-right axle passed 182. At one quarter of the modeled support
angle, the counts were 446 and 441. At full coupling, the front-to-back
axle passed every replay for ten people and failed every replay for one.
The left-to-right axle passed every replay for two people. The participant
counts come from running the same hold scorer on each wearer individually.

Replay the actual changing marker width on 237 matched expirations.
Against spirometry, waveform r, depth r, and PLV were 0.873, 0.721,
and 0.959 with full front-to-back coupling. At one-quarter coupling
they were 0.879, 0.730, and 0.949. The fixed-support control reached
0.880, 0.733, and 0.946. The mirrored front-to-back mounting reached
waveform r = 0.882 while increasing the peak and trough errors.
Measure tilt transfer and hold bias on the assembled support.
[Published comparison](../docs/polar-tracking/control/index.md#can-support-tilt-move-the-display-during-a-hold)

**Small reversals during support motion.** Run
`python analysis/benchmark_straight_back_reversals.py --data PATH_TO_PARENT`.
Use the front-to-back axle selected on the development cohort. Apply
74 non-overlapping eight-second torso motion blocks from 13 held-out
participants. For each block, model the same 0.48 mm reversal in both
directions at three positions, yielding 444 paired checks. Approach the
position opposite to the intended change to load the play in the
linkage. Keep the strap at that position for four seconds, then ramp
through the reversal over 0.5 seconds. Replay the same approach and
support motion with zero reversal. The setup and five-packet readout
remain fixed through both replays.

Compare the final second before with the final second after the movement.
Count a reversal when the displayed change in the intended direction
reaches 0.24 mm. Label a control as a false step if its absolute change
reaches the same threshold. At 3:2 and 0.10 mm play, full support tilt
transfer detected 401 of 444 and produced 18 false steps. One-quarter
transfer detected all 444 with zero false steps. At that transfer, the
median retained fraction was 0.689 with 0.10 mm play and 0.844 with
0.05 mm play. With 0.15 mm play it fell to 0.534 and only 351 reversals
crossed the threshold. At 2:1, 0.10 mm play and one-quarter transfer,
421 crossed. The strap movements are programmed test inputs. The motion
blocks come from optical recordings of standing people.
[Published comparison](../docs/polar-tracking/control/index.md#will-a-small-breath-adjustment-survive-support-motion)

**Combined tolerance for axle alignment, play and support tilt.** Run
`python analysis/benchmark_straight_back_alignment.py --data PATH_TO_PARENT`.
Recompute the optical tilt projection at 0°, ±7.5°, ±15° and ±30° from the
front-to-back axle. Use the same 74 eight-second standing motion blocks
from 13 reserved participants at every tested angle. Replay the six
reversal and posture-only pairs from each block at each of the three packet
phases, yielding 1,332 pairs per bearing, play and tilt transfer. Use the
3:2 drive and 0.05, 0.10 or 0.15 mm of play. Test tilt transfer in 6.25 point
increments through 50%, then in 12.5 point increments to full transfer.
Use the 200 Hz variable-delay case and its last-30-ms readout at 10 Hz.

Count detection and false steps at 0.24 mm as above. In the matched control,
also require mean absolute height error and the 5th-to-95th percentile
width no greater than 10% of the setup span in the full final four seconds.
Report the largest transfer that passes every scored pair at that bearing
and at all lower tested transfers. For each stated alignment tolerance,
require both tested directions and every smaller tested bearing.

With 0.05 mm play, the model passed at 25% transfer with exact front-to-back
alignment and at 18.75% across the full ±30° grid. With 0.10 mm play the
corresponding limits were 18.75% and 12.5%. At exact alignment and 25%
transfer, 0.10 mm play detected all 1,332 reversals without a false step, yet
only 1,296 holds were both steady and accurate. With 0.15 mm play every
tested positive transfer failed at least one pair. Repeated packet phases
share the same motion records and do not increase the participant count.
[Published comparison](../docs/polar-tracking/control/index.md#how-much-support-tilt-can-the-back-strap-tolerate)

**Straight and guided routes through the live packet tracker.** Run
`python analysis/benchmark_back_guide_packets.py --data PATH_TO_PARENT`.
Use the straight distance between the outside markers, the sum of the
two distances through the middle guide, and their fixed 50:50 average.
All three use the same front-to-back axle, 3:2 reduction, 0.05 mm of play
and 18.75% support tilt transfer. Freeze angular anchors from the first
20 seconds of the first recording and scale spirometry separately.
Compare four live readouts with regular and varying delays at 200 Hz,
36 samples per packet and 10 Hz inference. Match optical trials,
waveform samples and expirations across every route and delivery mode.
Report mechanical travel before applying rotor play or support rotation.

For simulated guide-induced errors during holds, use measured marker
positions nearest the 5th, 50th and 95th percentiles of setup width.
Hold the outer markers and support fixed. Move the guide by 2 mm
toward or away from the back and replay at three packet phases. With
the last-30-ms readout, count a false step at 0.24 mm or more from the
medians of the last seconds before and after the movement. This checks
how guide movement alone can change the displayed height. Among routes
with zero false steps on development participants, select the route and
readout based on the weaker of their two delivery scores. Each score
weights waveform r, depth r, phase locking, fall gain and the peak and
trough levels equally. Report the same outcomes on the 13 reserved people.

The development rule selected the straight route and the smoothed readout
without prediction. On 236 complete expirations across 39 reserved trials,
the 30 ms readout under variable delay gave waveform r of 0.822, 0.821 and
0.818 for straight, half-guided and guided routes. The simulated guide-only
motions crossed the false-step threshold 0, 39 and 108 times among 234
tests per route. Maximum modeled travel was 17.87, 19.26 and 20.65 mm.
The guided route exceeded ±20 mm for one of the 13 people. No waveform
saturation was applied to the numerical comparison.
[Published comparison](../docs/polar-tracking/control/index.md#does-adding-a-middle-guide-improve-the-live-readout)

**Straight back strap with delayed and missing packets.** Run
`python analysis/benchmark_straight_back_packets.py --data PATH_TO_PARENT`.
Reuse the 74 optical motion blocks and 444 paired reversals above at 3:2
reduction, 0.10 mm play and one-quarter support tilt transfer. Mark fixed
setup heights at −4, 0 and +4 mm and round the modeled XYZ accelerations to
whole mg. Group 36 samples at each rate, rotate through three sample phases
across blocks and run the live `PacketReadout` at 10 Hz. Compare regular
arrival with 20, 70, 160, 60 and 30 ms delays repeated in order. With loss,
omit complete packets whose endpoints fall from 0.10 s before the reversal
through 0.85 s after it, excluding the upper endpoint.

For onset response use the third consecutive update at least 0.24 mm from
baseline in the correct direction. Apply the same rule in both directions
to the posture-only control. Under variable delay without loss, the final
30 ms readout responded within one second in all 444 cases at both rates
with zero false responses. With loss, its median response rose to 1.7 s
at 100 Hz and 1.5 s at 200 Hz. At 200 Hz the short forecast produced four
false responses within one second under loss. Across all readouts, all 444
reversals settled beyond the threshold and no control did. The separate
fixed-support four-second box test uses ±12 mm plateaus. After recovery,
both plateaus stayed flat within 0.09 mm over the final two seconds.
The delay and loss schedules are synthetic. Record actual notification
times and transport interruptions with the physical paired validation.
[Published comparison](../docs/polar-tracking/control/index.md#how-do-late-or-missing-packets-affect-the-back-strap-signal)

**Standing waveforms through live packet readouts.** Run
`python analysis/benchmark_straight_back_packets.py --standing-waveforms --data PATH_TO_PARENT`.
Reuse the 3:2 straight back drive, front-to-back axle, 0.10 mm play and
one-quarter support tilt transfer. Use the 5th, 50th and 95th percentiles
of modeled rotor travel during the first 20 seconds of the first recording
as fixed setup anchors. Independently define spirometer center and range
from its initial recording. Generate 36-sample packets at 100 or 200 Hz.
Use regular delivery and the same repeating 20, 70, 160, 60 and 30 ms delays
as the prior comparison. Leave packets with missing optical samples out of
the replay. Rotate through the three packet phases across each wearer's trials.

Run the four live readouts with 10 Hz inference. Compare the direct and
full lead values with blends using 25%, 50% or 75% of their instantaneous
difference. Align the recorded spirometer to the camera with the shared
synchronization breath. Match samples across all readouts and the optical
back width, and calculate signed r without an additional shift. Use the
same complete expirations for each readout. At 200 Hz, rank the readouts
by the lower of their two delivery scores on eight development wearers.
Each score equally weights waveform r, depth r, phase locking, fall gain
agreement, peak height and trough height. For height errors the agreement
term is `max(0, 1 − error)` and for gain it is `max(0, 1 − abs(gain − 1))`.

The development rule selected the direct smoothed readout. On 235 matched
expirations across 39 trials from 13 reserved participants, its r was 0.782
with regular delivery and 0.717 with variable delay. Its phase locking was
0.972 and 0.970, respectively. Adding 25% of the lead improved r to 0.822 and
0.764, with phase locking of 0.942 and 0.909. The last 30 ms readout gave r
of 0.869 and 0.820, with phase locking of 0.864 and 0.873. Full lead reached
0.881 and 0.855, with phase locking of 0.623 and 0.580. These figures compare
the modeled Polar feedback with measured standing spirometry. The
physical bench and wearer tests use independent gauges and Vernier.
[Published comparison](../docs/polar-tracking/control/index.md#which-live-readout-best-follows-standing-breathing)

**Fixed advance from confirmed motion.** Run
`python analysis/benchmark_confirmed_packet_lead.py --optics PATH_TO_PARENT`
with the two existing pilot CSV exports in `data/xdf-csv`. Within each
packet, compare the last 30 ms with the first 30 ms of the final 90 ms.
Also compare the last 30 ms with the end of the preceding contiguous
packet, using device-clock spacing. If the two directions agree, use
the smaller speed. Hold the resulting correction until the next packet,
with a fixed advance of 60, 100 or 150 ms and a correction limit of
0.125 setup spans. This preserves the extrapolating static scale.
The live 30 ms readout supplies the base level and the valid ticks.
A missing packet never makes a stored correction grow.

Use the same standing setup and 200 Hz schedules as in the preceding
comparison. Score the same 0.48 mm reversals, their matched posture-only
controls, and fixed-support four-second holds. For the two original H10
pilots, use their 100 Hz packets, reconstructed receipts, nominal device
spacing and the same Polar-only calibration and 10 Hz output as the
packet update benchmark. Across 24 reserved paced trials the strongest
confirmed-advance candidate reached Vernier r = 0.4804 and PLV = 0.8324.
The last-30-ms control reached r = 0.4939 and PLV = 0.8412. The
vibration-corrected comparator reached r = 0.7777 and PLV = 0.9328.

With variable delay, all three fixed advances recognized all 444 simulated
small reversals within one second, with a median of 0.7 s versus 0.8 s
for the last 30 ms readout. With packet loss they all settled correctly
and gave zero false responses in matched controls. The short forecast
gave four false responses in those controls. Both four-second hold levels
recovered within 0.09 mm in the final two seconds. On 236 complete standing
expirations, the 60 ms model gave variable-delay waveform r = 0.829, depth
r = 0.690 and PLV = 0.780. Last 30 ms gave 0.820, 0.705 and 0.873.
The paired sample set uses the 200 Hz outputs, so it differs slightly from
the earlier comparison that matched both rates.
[Published comparison](../docs/polar-tracking/control/index.md#does-a-fixed-prediction-avoid-false-movement-during-packet-loss)

**Torso span placement and mixtures.** Run
`python analysis/benchmark_torso_span_placement.py --data PATH_TO_PARENT`.
Compare eight distances between physical front and back markers and nine
fixed positive mixtures. Use the same 2:1, 180 ms H10 transport model
and five-packet, 90 ms timing adjustment for each route. Freeze each
route's level and scale using the first 20 seconds of that participant's
first trial. Spirometry supplies clock registration and evaluation. Rank
the routes on the first eight participants using equal weights for
waveform r, depth r, PLV, fall gain agreement, and peak and trough
agreement. For normalized errors, score agreement as `max(0, 1 − error)`.
Evaluate the frozen routes on 236 matched expirations in 39 trials from
the other 13 participants. Take the median trial waveform r and correlate
all matched breath depths within each person. Then take the median across
people for both outcomes. The torso shape reconstruction serves as an
optical comparison and is excluded from selection.

The selection used 75% mid-back width and 25% upper-back width. The held-out
group medians were waveform r = 0.866, depth r = 0.767, and PLV = 0.960.
Peak and trough errors were 0.632 and 0.599 setup spans, compared with
0.419 and 0.435 for mid-back width alone. A separate within-person
comparison showed waveform r improved in ten of 13 participants, with
a median improvement of 0.007. The worse peak and trough errors outweighed
that improvement. The fixed 75% mid-back plus 25% mean flank distance
reached waveform r = 0.889 and PLV = 0.944. It improved waveform r for
eight participants and depth r for seven. Mid-back alone cleared setup
readability and travel for 12 of 13 participants. Both mixtures cleared
these checks for 11 of 13. Whole-torso optical shape reached r = 0.940
and depth r = 0.879. The standing archive pairs optics with spirometry
and has no dedicated hold trial or strapped H10. [Published comparison](../docs/polar-tracking/control/index.md#does-a-second-strap-location-help-track-breath-depth)

#### Compare chest width and depth with fixed geometric weights

Run
`python analysis/benchmark_torso_span_placement.py --data PATH_TO_PARENT --cross-section`.
Use the mid-back span `L4_3–L7_3` as the width proxy and the distance
`L1_3–L9_4` as the front-to-back depth proxy. Take their paired medians
over the first 20 seconds to set the nominal dimensions. Approximate a
cross-section by an ellipse and use its area or Ramanujan perimeter.
Compare each nonlinear geometry with fixed lever weights proportional
to its two derivatives at setup. For area, the width weight is the
nominal depth divided by the sum of the two nominal dimensions. The
other weight is its complement. Normalize all drives to the same
equivalent travel for equal small expansions near setup. The subject's
setup uses optical distances. Spirometry supplies clock registration and
evaluation. [Standing chest motion and spirometry study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13611248/)

Use the same 2:1, 180 ms rotor replay and the same 90 ms bounded timing
adjustment as the span placement screen. Score on common coverage for
236 expirations from 39 trials across 13 held-out participants. The exact
ellipse and whole-torso shape are optical comparisons. Select among
simple lever drives and single spans using the earlier eight participants.

| Modeled drive or optical comparison | Waveform r | Depth r | PLV | Peak / trough MAE | Setup and travel |
|---|---:|---:|---:|---:|---:|
| Mid-back width | 0.879 | 0.734 | 0.949 | 0.419 / 0.435 | 12 / 13 |
| Chest depth | 0.785 | 0.390 | 0.570 | 0.513 / 0.366 | 13 / 13 |
| Equal width and depth | 0.855 | 0.705 | 0.921 | 0.543 / 0.455 | 13 / 13 |
| Area lever | 0.855 | 0.704 | 0.928 | 0.550 / 0.453 | 13 / 13 |
| Perimeter lever, selected | 0.855 | 0.702 | 0.921 | 0.530 / 0.455 | 13 / 13 |
| Nonlinear ellipse area | 0.856 | 0.706 | 0.928 | 0.549 / 0.453 | 13 / 13 |
| Nonlinear ellipse perimeter | 0.855 | 0.703 | 0.921 | 0.531 / 0.456 | 13 / 13 |
| Full optical torso shape | 0.940 | 0.879 | 0.983 | 0.351 / 0.412 | — |

The selected lever performed better in waveform r for seven of 13 people
and in depth r for four. It increased peak error by 0.111 setup spans at
the group median. A constant width and depth settle to a constant output
in the model. These standing recordings contain no deliberate holds,
Polar accelerometry or Vernier reference. Keep mid-back width as the
first physical comparison.

#### Timing from several completed back-path packets

Run
`python analysis/benchmark_packet_trends.py --standing PATH_TO_PARENT`.
Compare 78 forecasts using 3–11 completed packet means. Test first- and
second-degree fits, median pairwise slopes, and linear filters fitted to
wide passbands with unit steady gain. Tested lookahead is 90, 180 or
270 ms. When the latest change is below 1% of the setup span, leave the
latest packet mean alone. A finite history makes the timing correction
settle to zero on static data. Limit only the correction to ±0.25 setup
spans. The measured level can go beyond the setup range.

Rank the settings on the first eight participants in archive identifier
order. Compare signed waveform r alone and an equal average of waveform r,
depth r, PLV and fall-gain agreement `max(0, 1 − |gain − 1|)`. The later 13
participants contributed 236 matched expirations. The waveform-selected
three-packet median slope reached r = 0.900, depth r = 0.681 and PLV = 0.788.
The seven-packet frequency fit chosen by the combined score reached r =
0.739, depth r = 0.777 and PLV = 0.970. The five-packet median slope with
90 ms lookahead gave r = 0.877, depth r = 0.749 and PLV = 0.946. Its fall
gain was 0.964, compared with 0.904 for the plain packet mean. The largest
reserved waveform r across settings was 0.902 with a three-packet linear
fit. This is a description of the screen and its phase locking was 0.782.
The original archive also informed the back-path choice, so use this
split as an exploratory transport comparison.

Apply the same forecast settings to the released native H10 comparator
using equal elapsed history and lookahead at 10 Hz. The unmodified
readout gave r = 0.778 against Vernier on 24 reserved trials. The
five-packet equivalent gave r = 0.775 and PLV = 0.929 versus 0.933 for
the comparator. All settings passed zero of 12 later quiet intervals
for both width and height error. Preserve the published H10 comparator.

In the simulated four-second holds, the five-packet trend lowered the
worst first-second error from 0.133 to 0.085 setup spans. The largest
final-second error was 0.027 spans and the level was constant within that second.
The 0.12-span reversal is 0.48 mm at the back path and 0.24 mm at the rotor.
With 2:1 reduction, the settled step was 0.120, 0.105, 0.097, 0.067 and 0.022
spans at 0, 0.025, 0.05, 0.10 and 0.20 mm of rotor play. All forecasts
shared the same settled loss. [Published comparison](../docs/polar-tracking/control/index.md#can-a-longer-packet-history-improve-the-back-strap-signal)

**Irregular breathing and holds.** Run
`uv run analysis/benchmark_optical_packet_lead.py "Breath Hold.zip" "Irregular Breathing.zip"`.
We modeled gravity from four optical markers at each of two midline regions
in the measured supine posture. The grid has no exact xiphoid coordinate.
Both methods used the 360 ms schedule. Two separate wearers supplied the
population polarity, then we compared the frozen estimates with the strain
belt during irregular breathing. Across five wearers, limited timing gave
median signed r of −0.136 at the lower-center patch and 0.379 at the
middle-center patch. Even choosing the lower-patch sign after inspecting each
recording would bring its median correlation magnitude only to 0.136.
[Optical data](https://doi.org/10.6084/m9.figshare.c.3258022)
· [Marker layout and recording protocol](https://doi.org/10.1038/sdata.2017.52)

During likely holds we scored against vertical movement of two separate belt
markers. The hand switch and quieter nasal signal identified the hold windows.
When an earlier marked high hold set each stream's direction and scale
independently, the lower patch reproduced 46% of entry and 71% of release
on 15 later holds in six wearers. Median level error during a settled
four-second window was 0.455 earlier hold excursions, compared with 0.459
for direct tilt. All qualifying later entries were elevated. Low holds,
mouth airflow and the exact behavior at the H10 placement remain unmeasured.
[Hold definitions and calculations](benchmark_optical_packet_lead.py)

**Seated guided breathing.** Run
`uv run analysis/benchmark_wesad_breathing.py <extracted-WESAD-folder>`.
The 700 Hz RespiBAN chest accelerometer and respiratory belt share a sample
counter. Use the original text files and the conservative overlap of the
scheduled intervals. Four development wearers set a common housing axis
and polarity. Each test wearer supplied 30 seconds of accelerometer setup
during the first seated meditation. Both later guided blocks retained that
scale and the belt's independently set scale. The simulation again used
360 ms packets. Scores give both sessions equal weight within a wearer and
then take the median across 11 reserved wearers.
[Original WESAD study](https://doi.org/10.1145/3242969.3242985)
· [Dataset](https://doi.org/10.24432/C57K5T)

On the tilt toward the selected housing axis, direct r was 0.232 and
limited-timing r was 0.267 across 22 sessions. The timing variant reached
PLV 0.630 and level RMSE 0.789, with rise and fall gains of 0.147 and 0.143.
All 84,980 guided inference ticks were covered and no wearer reached 0.90.
Median r rose to 0.399 on 40-second windows. An alternative measuring signed
rotation about a fixed housing axis reached whole-session r = 0.266. Using
the earlier baseline setup throughout the guided blocks gave r = 0.276 and
level RMSE = 0.980. The archive has a different device and gives no confirmed
four-second high and low hold labels.
[Seated transfer calculations](benchmark_wesad_breathing.py)

### Test a frozen chest axis across repeated standstill and walking

Run `uv run analysis/benchmark_stillness_transfer.py Stillness2025.zip`
on the [University of Oslo Stillness 2025 archive, version 1.0.4](https://doi.org/10.5281/zenodo.21964815).
The ZIP listed in that deposit has MD5
`22ee0acb023a057aa57eda010da99d8f`. The Equivital vest recorded
256 Hz chest acceleration and a 25.6 Hz chest expansion belt on the
same clock. The database supplies approximate standstill and walking
boundaries recovered from group motion. Use the first ten standstill
bouts and their intervening transitions. Ignore the first and last
15 seconds of each analyzed bout.

On the common 10 Hz clock, average only the preceding 120 ms of
acceleration. Use the first available 60 seconds of the first standstill
bout as setup. Four development wearers choose the shared housing axis
and polarity against their belts. For the 12 reserved wearers, fit the
projection and its scale from acceleration alone. Compare the shared
axis, setup band PCA, independent component separation with SOBI, and
the axis with the largest ratio of 0.06–0.55 Hz power to other
nonzero-frequency power. The last fit adds a ridge of 5% of the total
covariance trace to the nuisance covariance. All axes, centers and
scales stay fixed after setup. A steady input gives a steady level
through and beyond the initial range.

The belt gets its own median and 5th-to-95th percentile scale from
setup, used only for scoring. Mask sensor rails, missing times and
invalid belt, lead or confidence flags. Score signed correlation and
phase locking over complete 60-second windows, then take medians first
within each wearer and then across wearers. Check rise/fall gains and
absolute height at the belt's breath turns without shifting either
trace. In separate complete four-second windows, check steadiness and
height error when the belt's 5th-to-95th percentile range is at most
0.10 setup spans. Those intervals identify a quiet belt waveform.
The performance did not include instructed holds or airflow recording.

In the later standstill bouts, 619 of 624 minute windows had complete
paired data. The shared vest axis gave median signed r = −0.083 and
phase locking of 0.524 across the 12 reserved wearers. Allowing a
hindsight sign choice for each minute gave median absolute r = 0.376.
No minute reached ±0.90 with any method, even allowing that sign
choice. The ratio-based direction gave signed r = −0.275 and
absolute r = 0.325. Three of 140 quiet later windows met both height
and steadiness tolerances with the shared axis, three with band PCA,
and one with the ratio-based axis. Only one window was low and none
was high on the fixed reference scale.

The same ratio-based direction is available in
`uv run analysis/benchmark_blind_axes.py` for direct comparison with
the two original H10 pilots. Its balanced Vernier correlation was
0.461 over 24 reserved trials, with phase locking of 0.916 and rise/fall
gains of 0.422/0.430. Band PCA with the same H10 range setup scored
0.463. The ratio-based fit recovered slightly more of the difference
between repeat attempts at the same cue, r = 0.154 versus 0.144.

### Test whether past acceleration improves the standing breathing waveform

```powershell
uv run analysis/benchmark_stillness_history.py Stillness2025.zip
```

Use the [Stillness 2025 archive, version 1.0.4](https://doi.org/10.5281/zenodo.21964815)
and the same bout boundaries, 120 ms trailing acceleration means,
10 Hz comparison clock, and validity rules as the frozen-axis test.
Normalize acceleration to a direction and read the three axes of
that direction plus the magnitude of the original averaged vector.
Set each channel's zero to its own median and its scale to its
5th–95th percentile width during the first 60 seconds of standstill.
Keep the positive lateral axis from the earlier study as the first
coordinate and baseline. Scale the reference belt separately.

Fit signed weights to 60-second windows in later standstill bouts
from the four development participants. Give each participant equal
weight, add a 0.01 ridge penalty, and require a minimum gain of 0.35
on the lateral coordinate. Compare the four current channel values
and expansions with past-minus-current values at 0.3, 0.8, and 1.5 s,
with a fourth tap at 3.0 s in the longest model. No term reads across
a missing acceleration interval. Select by signed waveform r with
one development wearer left out of each fit. Refit on all four and
freeze the weights before comparing the 12 reserved wearers. Their
own setup and tracking use only acceleration. Score the same 619
later standstill minutes out of 624 planned, taking medians first
within wearer and then across wearers.

| Held-out readout | Signed r | PLV | Rise / fall gain | Quiet windows steady at the right height |
| --- | ---: | ---: | ---: | ---: |
| Shared vest axis | −0.083 | 0.524 | −0.101 / −0.111 | 3 / 140 |
| Current XYZ and magnitude | −0.182 | 0.444 | −0.113 / −0.121 | 3 / 140 |
| Past 1.5 s | 0.165 | 0.396 | 0.071 / 0.079 | 0 / 140 |
| Past 3 s, selected on development wearers | 0.142 | 0.370 | 0.054 / 0.049 | 0 / 140 |

The selected model moved less than 6% as far as the belt at the
median rise and fall. Its mean absolute errors at the belt's breath
turns, summarized within and across wearers, were 0.788 spans at the
peak and 0.294 at the trough. On the 216 complete walking minutes,
it reached signed r = −0.015 and phase locking of 0.161. No frozen
readout reached 0.90 in any scored minute.

Fit independent hindsight weights to the reference belt within each
minute to test what these inputs can represent. Current levels alone
gave median r = 0.505 in later standstill and 0/619 at or above 0.90.
Current and past levels gave 0.746 and 55/619. Also allowing readings
up to 3 s ahead gave 0.812 and 138/619. These are in-window fits and
the weights can change every minute. They measure the best waveform
shape in each linear feature set. They do not measure performance
after a frozen wearer setup or show correct absolute breathing heights.
In a separate timing check, fit the current and past coordinates to
the first 30 seconds of a minute, leave a 3 s gap for the longest lag,
and test the last 27 seconds. Even with this belt-assisted fit on the
same wearer, signed r was 0.559 with 7/619 reaching 0.90.

On simulated high and low levels beyond the setup range, every
fitted readout passed 35% of a small lateral movement with the other
channels fixed. The held outputs had zero drift after the last lag
elapsed and returned to their previous heights when the same inputs
recurred. The selected model was up to 0.279 spans from its eventual
held height in the first second and exactly at that height in the
fourth second. In this archive the 140 quiet windows are selected from a
measured Equivital belt during spontaneous breathing. They do not show
controlled breath holds with Polar-driven feedback or an independent
airflow measurement.

### Check standing shoulder acceleration against the same-session belt

Extract `HpSp.zip` from the [Headphones–Speakers 2.1.4 archive](https://doi.org/10.5281/zenodo.22040643).
Use the deposited `accelerometer_data`, `breathing_data`, and `mocap_data`
folders at the same path. The checker reads only the first 1,024 bytes from
each needed Qualisys file for its start timestamp. Those files can also
be supplied as header excerpts under `mocap_headers`.

```powershell
uv run analysis/benchmark_oslo_shoulder_timing.py <archive-root>
```

Check the source SHA-256 manifest for the acceleration, belt, and timing
metadata. The full audit verified 70 acceleration exports, 91 belt
recordings and the matching metadata. Require one nonempty belt file per
condition with a timestamped match in the deposit's condition map. This
leaves 50 eligible sessions before the overlap and opposite-session
checks. CH1 and CH2 are the shoulder accelerometers. The SweetZpot chest
belt is a separate instrument at 10 Hz. The archive documents one start
time per recording and supplies no paired high-resolution timebase.

At each 10 Hz tick, average the preceding 120 ms of each shoulder's XYZ
with at least 80% of the expected samples per sensor. Do this on the
deposited accelerometer clock. Fit both shoulders to the belt in seconds
20–100 with a ridge penalty of 0.03 after centering and scaling the axes.
Use the belt median and 10th–90th percentile width from the same
calibration interval as the level scale. Start from the signed
Qualisys-minus-belt time offset and compare shifts within two seconds of
that offset in 0.2 s steps. Select the shift by the earlier correlation.
Freeze the weights, gain and offset for seconds 120–240 and 260–380.
Repeat the fit and timing selection with the same wearer's belt from the
other condition as a control. In each later window compare the two fits
on the longest common contiguous run of at least 60 seconds. Take medians
within wearer and then across wearers.

There were 57 later windows from 32 sessions and 21 wearers. The
same-session score was higher in 36 windows. Two same-session fits
selected a shift at the edge of the search.

| Belt used in early fit and later score | Early r | Later r | Later PLV | Rise / fall gain | Peak / trough MAE | Later level RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Same session | 0.337 | 0.061 | 0.157 | 0.024 / 0.029 | 0.495 / 0.521 | 0.516 |
| The same wearer's other session | 0.291 | 0.019 | 0.148 | −0.002 / 0.003 | 0.503 / 0.538 | 0.464 |

No window reached signed r = 0.90. Refitting unrestricted linear
weights directly on each later window, with the early clock shift held
fixed, gave median r = 0.193 for the same-session belt and 0.199 for
the other-session belt. No four-second belt window met the quiet
criterion away from the calibration midpoint. The comparison diagnoses
this archive and this six-axis readout together. Sensor placement and
residual clock error remain possible contributors. Use simultaneous H10,
Vernier and airflow on the original acquisition clock for the wearer-directed test.

### Screen strap placement with optical chest motion

Run `uv run analysis/benchmark_optical_placement.py "Breath Hold.zip"`
on the [Shafiq and Veluvolu archive](https://doi.org/10.6084/m9.figshare.c.3258022).
The recordings contain 100 Hz optical trajectories from a 4×4 grid
of torso markers, two markers on the breathing belt, and a synchronized
nasal thermal sensor and hand switch. The source protocol was supine.
[Recording and marker layout](https://doi.org/10.1038/sdata.2017.52)

The archive lacks the separate hold indices described in the paper. Pair
consecutive hand-switch presses at least seven seconds apart. Remove
1.5 s at each edge and keep intervals whose median nasal variation is no
more than 75% of each adjacent six-second comparison window. These are
likely holds. A nasal thermal sensor does not measure oral airflow.

Model the orientation of a device bridging each of nine four-marker
patches. Project gravity into its axes, once in the recorded supine
orientation and once with the gravity direction rotated along the torso
to approximate upright. This second case preserves the measured supine
chest mechanics. It models gravity projection only. Report errors caused
by imposing separate forward and sideways rotations of ±2° during the
holds. Map the first candidate hold to 1 and the preceding neutral
interval to 0 for each signal independently. The optical reference is the mean
vertical displacement of two separate belt markers with its own setup
scale. Neither estimate uses the other's levels during setup or tracking.

One calibration uses the observed virtual tilt from neutral to the first
hold. Two variants subtract half or all of its component along forward
lean. That direction is estimated from separately simulated ±5° leans
during setup. The methods then freeze orientation and gain. Compare each
variant on the same supported holds at that site. Nine recordings from
eight wearers contributed 22 later candidate holds to the best-supported
placements. One trial had a nonstandard marker count and another had
only one eligible interval. Weak setup contrasts can reduce coverage
further. Reduce to a median per wearer before taking the group median.

| Virtual upright site and calibration | Matched holds | Optical r | Entry / release gain | Hold MAE | Max forward / side lean error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Upper right, direct | 18 | 0.840 | 0.73 / 0.60 | 0.334 | 2.910 / 3.247 |
| Upper right, half forward subtraction | 18 | 0.844 | 0.79 / 0.63 | 0.287 | 2.055 / 4.505 |
| Upper right, full forward subtraction | 18 | 0.892 | 0.87 / 0.98 | 0.170 | 0.039 / 10.275 |
| Lower left, direct | 18 | 0.550 | 0.55 / 0.83 | 0.202 | 0.683 / 0.248 |

Level errors are in units of the change measured in setup. The reported
lean errors are the maximum within each hold, then aggregated by wearer.
Full forward subtraction left the upper-right estimate highly sensitive
to a small sideways lean. Maximal shape agreement selected a different
location from reducing sensitivity to simulated posture. This is a
placement and calibration screen using measured surface motion from
supine participants. It supplies neither a Polar H10–Vernier score nor
seated wearer-directed feedback evidence.

### Convert chest expansion into Polar tilt

Model a passive mount that turns the H10 as the chest lengthens or
shortens. A guided strip spanning four torso markers drives a drum with
a 15 or 30 mm radius. Simulate both forward pitch and a turn in the plane
of the chest, with the pod centered on the same middle patch in both
cases. Compare four strips across the chest, four along the torso, and
three equal averages of adjacent longitudinal strips. Use only one
virtual accelerometer readout per design. The direct-tilt controls use
local chest angle without a linkage. [Benchmark](benchmark_optical_linkage.py)

At a fixed posture, an extension of `d` millimeters rotates the ideal
mount by `d / radius` radians. Within the operating angle range, the
gravity readout preserves that change in both directions. A fixed
two-anchor scale can report levels beyond the setup anchors and maintain
a steady output as long as the strip stays at the same length. The
simulation omits slack, friction, strap slippage and inertia. It uses
recorded supine chest mechanics with a virtual upright gravity vector.
It also tests the effect of imposed forward and sideways rotations of ±2°.

```powershell
uv run analysis/benchmark_optical_linkage.py "Breath Hold.zip" --irregular "Irregular Breathing.zip"
```

Use the [source archives](https://doi.org/10.6084/m9.figshare.c.3258022).
The hold comparison uses separately scaled optical belt-marker movement.
Set each signal's scale from the first marked candidate hold and the
preceding neutral period, then freeze it for later holds. The marked
intervals were screened offline with the hand switch and nasal trace.
Compute trailing block means and a 0.25 s exponential smoother, with no
phase or pace input to the tracking estimate. Take medians within wearer
and then across wearers. The table shows exploratory comparisons on the
same 22 later candidate holds from eight wearers.

| Virtual mount | Optical r | Entry / release gain | Hold MAE | Forward / side lean error |
| --- | ---: | ---: | ---: | ---: |
| Direct center tilt | 0.448 | 0.53 / 1.00 | 0.506 | 1.407 / 0.113 |
| Direct upper-right tilt | 0.768 | 0.72 / 0.87 | 0.533 | 3.463 / 3.664 |
| Outer longitudinal strip, in-plane, 15 mm | 0.952 | 0.95 / 0.97 | 0.105 | 0.008 / 0.129 |
| Next longitudinal strip, in-plane, 15 mm | 0.903 | 0.85 / 1.28 | 0.103 | 0.006 / 0.141 |
| Average of those two strips, in-plane, 15 mm | 0.935 | 0.87 / 1.11 | 0.073 | 0.007 / 0.135 |

Level and lean errors use each signal's setup span as one unit. The outer
strip followed the measured direction on 20 of 22 entries and 20 of 22
releases. The median wearer correlation was 0.952, with individual
wearer medians from −0.48 to 0.99. The largest wearer-median hold error
was 41.87 spans after an almost flat setup. Requiring at least 5° of
setup travel would retain 15 of the 22 holds from five of eight wearers.
On that subset the outer strip reached optical r = 0.976 and hold
MAE = 0.049. Matched center-tilt scores were 0.454 and 0.616. Setup
acceptance belongs alongside performance on accepted holds.

The five irregular-breathing recordings use the simultaneously recorded
BIOPAC strain belt. Each signal uses its own 10th and 90th percentiles
from the first 30 s as the frozen scale. Some wearers also contributed
hold recordings. The best median signed correlation among the virtual
mounts was 0.681 for the next longitudinal strip, with phase locking of
0.645 and level RMSE of 0.890 across five trials.
The outer strip scored 0.471 and 0.623 for correlation and phase locking.
The optical hold results justify testing this geometry with an actual H10.
Agreement across irregular breaths and physical Polar–Vernier validation
are still outstanding. [Recording and marker layout](https://doi.org/10.1038/sdata.2017.52)

### Compare rotation axes and packet delivery

```powershell
uv run analysis/benchmark_linkage_axis.py "Breath Hold.zip" "Irregular Breathing.zip"
uv run analysis/benchmark_linkage_axis.py "Breath Hold.zip" "Irregular Breathing.zip" --packet-ms 100
uv run analysis/benchmark_linkage_axis.py "Breath Hold.zip" "Irregular Breathing.zip" --unrounded
```

Use the [optical chest archives](https://doi.org/10.6084/m9.figshare.c.3258022).
A virtual 15 mm drum rotates the accelerometer as a longitudinal strip
changes length. On each of two strips (`along_1` and `along_2`), rotate
the axle by 0°, 30°, 60° and 90° from chest lateral toward the inward
normal. Change the gravity vector to represent 0°, 30°, 60° and 90°
of body elevation while retaining the recorded supine chest mechanics.
Release the trailing 120 ms mean on each completed packet and read it
on a common 10 Hz clock. Round each virtual acceleration sample to
whole mg by default. The direct length controls use the same fitted
scale rule and smoothing at the display ticks, with and without packet
timing. The virtual accelerometer uses a fixed affine scale and 0.25 s
exponential smoothing. It takes no timing cue during tracking.

For setup, require at least 5° of angular excursion and a fifth
percentile of at least 0.20 g projected onto the rotation plane
during the baseline. Fit offset and gain to the first high hold and
the preceding baseline using the offline hold markers for setup timing.
For irregular breathing use fixed 10th and 90th percentiles from the
first 30 s. Score the remainder against independent optical belt
markers for holds and synchronous BIOPAC strain for irregular breathing.
Use medians within and across wearers. The reported lean error is the
largest unsmoothed change in held level caused by any of four imposed
±2° tilts around the lateral or side-lean direction, aggregated by the
same median rule. The travel summary is the maximum absolute distance
from the median setup length anywhere in the record. It records demand
outside the bench range without clipping the virtual strip.

On the adjacent inward strip (`along_2`), the 30° axle passed setup for
five of eight wearers at all four modeled elevations. Across 15 later
holds per elevation, median r around holds was 0.970–0.976 and held
level error was 0.081–0.086 setup spans. In five irregular recordings,
the best median r among rotors scored in all five rose from 0.587 to
0.643 with faster modeled delivery. The same strip’s direct length
reached r = 0.592 with 360 ms timing, 0.649 with 100 ms timing and 0.683
when read at each display update. All five irregular records exceeded
the ±7.5 mm design range on both strips. This comparison supports
testing more travel and different placements alongside packet timing.
See the [published methods and results](../docs/polar-tracking/control/index.md#can-a-rotating-mount-preserve-held-levels-across-recline-angles).

### Combine chest expansion across and along the torso

```powershell
uv run analysis/benchmark_combined_linkage.py "Irregular Breathing.zip" "Breath Hold.zip" --free "Free Breathing.zip" --post "Post Exercise.zip" --packet-ms 100 --tail-ms 10
```

Use the [four optical chest archives](https://doi.org/10.6084/m9.figshare.c.3258022).
Compare eight single strips, 16 equally weighted across-and-along pairs,
and four wider path averages. Each length is a sum of distances between
adjacent 3D torso markers along that strip. A two-strip linkage would
combine half the travel from each strip at the same rotor. At a 30°
axle angle and 15 mm radius, compare direct optical length with the
gravity angle of one quantized virtual accelerometer in supine posture.
Release only completed packets and apply the same 0.25 s exponential
smoother to all traces. The default 360 ms/120 ms simulation uses the
latest 120 ms of acceleration. `--packet-ms 100` tests more frequent
delivery. Add `--tail-ms 10` to use the newest sample only.

Select geometry by median signed correlation of direct length with the
strain belt during irregular recordings. Check that choice by leaving
each irregular wearer out of selection, then freeze the full-set geometry
for ordinary breathing and separate post-exercise and hold recordings.
Ordinary breathing uses only wearers absent from the irregular group.
Post-exercise uses a separate task with the same wearer group. Use the
paper's strain-belt exclusions for ordinary and post-exercise trials.
Freeze each channel's scale at its first 30 s quantiles or at the first
marked high hold and its preceding baseline. Screen hold labels with
the nasal trace and scale each candidate using only its own readings.
The benchmark reports medians by
wearer as well as a comparison restricted to shared setup success.

The pair `cross_3+along_2` achieved irregular r = 0.731 for direct
length. The direct-length selection tested on one unseen irregular wearer
at a time gave r = 0.706. With the newest sample at 100 ms delivery the
same five folds yielded rotor r = 0.681 across four accepted wearers.
The fixed pair's shorter history reached r = 0.814 in ordinary breathing
across 16 accepted recordings from five new wearers and r = 0.909 after
exercise across four separate recordings. On matched high holds it
increased drift error and overshot release despite a small improvement
in held level error. See the [matched tables and reference roles](../docs/polar-tracking/control/index.md#does-combining-two-strips-capture-more-of-each-breath).

### Check upper and lower expansion paths during recorded holds

Run the regional comparison on the [Shafiq and Veluvolu archives](https://doi.org/10.6084/m9.figshare.c.3258022).

```powershell
python analysis/benchmark_regional_hold_linkage.py "Breath Hold.zip" "Irregular Breathing.zip"
```

Use the four crosswise paths from the measured 4 × 4 front torso marker
grid. Average the two upper rows and the two lower rows separately.
Compare each region and blends with 25%, 50%, or 75% on the upper region.
The 25% weighting comes from the earlier chest-and-waist tape comparison.
Here both inputs are partial surface lengths from the front-facing marker
grid. The original tape comparison used full chest and waist circumference.

Use the same 15 mm modeled rotor, 30° axle and measured torso orientation
as in the [previous strip comparison](#combine-chest-expansion-across-and-along-the-torso).
Quantize acceleration to whole mg and release the final 30 ms average at
each complete 180 ms packet. Use its latest value on the 10 Hz grid with
the existing 0.25 s causal smoothing. Use the first practice hold and its
preceding breathing to set the level of each signal independently. For
the irregular recordings, freeze the scale from the first 30 s. The
model uses no belt values to set its own height. References are the
two optical markers on a belt during holds and the BIOPAC strain belt
during irregular breathing. Setup failure removes a recording from the
matched comparison. The report keeps coverage for each candidate.

For subsequent marked holds, check seconds 1.5–5.5 and a separate four
seconds ending 1.5 s before release when the full hold lasts at least
11 s. Require a reference range of at most 0.10 setup spans and a median
at or above 0.65 or at or below 0.35. Passing requires both mean absolute
level error and output range of at most 0.10 spans. Judge agreement
during the hold as well as over the waveform around it.

| Matched readout on 12 later holds from four wearers | Waveform r around holds | Early hold error (spans) | Late high passes | Late low passes |
| --- | ---: | ---: | ---: | ---: |
| Single lengthwise strip | 0.966 | 0.102 | 3 / 6 | 2 / 3 |
| 25% upper and 75% lower | 0.873 | 0.321 | 0 / 6 | 2 / 3 |
| Equal blend | 0.939 | 0.283 | 2 / 6 | 0 / 3 |

The 75% upper blend reached r = 0.982 on its smaller matched sample of
eight holds from three wearers. It passed none of the three late low
windows. Across the 15 holds with a readable single-strip setup, the
single lengthwise strip passed 6/9 late high and 2/3 late low windows.
In five matched irregular recordings, the single strip and 25% upper
blend reached r = 0.601 and 0.593, with phase locking of 0.634 and 0.555.
These are real recorded movements through a modeled rotor. The dataset
contains no live Polar feedback or Vernier reference. Keep the single
lengthwise strip as a hold comparator on the bench and retain independent
testing of wide chest and waist tapes. [Primary study](https://doi.org/10.1038/sdata.2017.52)

### Check what limits the lengthwise strip during irregular breathing

Run the diagnostic on [Shafiq and Veluvolu's five irregular recordings](https://doi.org/10.1038/sdata.2017.52).

```powershell
python analysis/benchmark_irregular_linkage_limits.py "Irregular Breathing.zip"
```

Use the same lengthwise strip from the hold comparison. The first 30 s
set each channel's scale from its 10th to 90th percentiles. Score later
samples on the source's corrected shared clock. Compare the immediate
recorded strip length, the 180 ms modeled Polar readout that follows the
measured support orientation, and the same rotor with support orientation
frozen at its setup mean. The last two use a trailing 30 ms packet
average, whole-mg quantization and 0.25 s causal display smoothing. Compare
one stabilized readout before display smoothing. All estimate scales
come from the estimator's own setup values and measure above and below
the setup range without forcing a rhythm or a return to the center.

Keep the electrical BIOPAC strain and the mean of the two optical belt
markers as separate references. Smooth each reference causally with a
0.25 s time constant for scoring. The markers measure the belt's vertical
motion. The electrical belt measures strain. Their median signed r was
0.465. Their difference does not identify which reference better reflects
breathing volume. The archive includes mixed breathing maneuvers and coughs.

| Lengthwise readout | Electrical strain r | Electrical phase locking | Optical belt r | Electrical pace changes recovered |
| --- | ---: | ---: | ---: | ---: |
| Immediate strip length | 0.678 | 0.547 | 0.828 | 11 / 61 |
| Modeled rotor on the moving support | 0.601 | 0.634 | 0.864 | 11 / 61 |
| Modeled rotor on a stabilized support | 0.657 | 0.628 | 0.873 | 12 / 61 |
| Stabilized rotor before display smoothing | 0.688 | 0.574 | 0.844 | 9 / 61 |

Detect the turns independently in the electrical reference. Score 152
breaths with at least 0.20 setup spans on the rise and fall. Divide rise and
fall by the reference spans at the reference's turn times. With the
stabilized smoothed model, median gains were 1.077 and 1.197 in 34 shallow
cycles below half a setup span, and 0.535 and 0.545 in 118 deeper cycles.
Median within-cycle r was 0.813 in 74 cycles shorter than three seconds
and 0.863 in the 78 longer cycles. These groups describe measured breaths.
Their depth and period can vary together. Score a pace change when two
adjacent cycles share a trough and the reference period changes by at
least one second. Recovery requires matched turns and a period change of
the same sign and at least one second in the output.

For diagnosis, let each trial choose an arbitrary nondecreasing
level mapping with hindsight. Compare on identical trimmed samples at
constant offsets of up to ±0.6 s in 0.1 s steps. The immediate strip
length had a median best-case electrical strain r of 0.735 and zero of five
trials at 0.90. This bound applies to static level mapping with one shift.
The tracking estimate and primary scores use the recorded clock and the
frozen setup. Prioritize a wider mechanical input and independently
qualified references before tuning more timing or display gain.

### Combine chest and waist circumference against airflow

Download the three `processed-data/0cmH2O_*` CSV directories and
`SHA256SUMS.txt` from [PhysioNet 1.0.0](https://doi.org/10.13026/25q9-y416).
Keep the original directory layout. The command checks all 90 CSVs
against the release manifest. Subjects breathed through a mask at zero
set pressure, with separate normal, deep and panting recordings. Two
rotary encoder tapes measured circumference at the armpits and waist.
Airflow came from a separate calibrated venturi device.

```powershell
python analysis/benchmark_circumference_linkage.py <PhysioNet-root>
```

Compare chest alone, waist alone, and chest weights of 25%, 50%, or 75%
with the remaining weight on the waist. The coefficients act on tape
displacement in millimeters. Choose a combined ratio on the ten subjects
whose IDs are divisible by three, maximizing the lowest median correlation
across the three breathing styles. Score the frozen ratio on the other
twenty. Use the first 20 s of normal breathing as setup, with the 5th–95th
percentile span from each output and the airflow-derived volume calculated
independently. The output needs only the tapes in setup. Keep each span
fixed through later normal, deep and fast breaths.

For scoring, integrate the recorded airflow between the archive's onset
indices, starting each complete breath at zero. Skip cycles shorter than
0.25 s or with a rise or fall below 5% of the reference setup span. Hold
the reference peak time fixed when comparing rise and fall gains. Find
the output maximum within that reference interval to score peak delay
and peak phase locking. Report the median of per-breath signed correlations
within each recording, then the median across recordings. A flat output
has undefined correlation. The report counts those breaths in the gain
denominator and gives separate counts for correlation and peak timing.
These measures assess shape, excursion and timing within breaths.
The data do not have independently marked high or low holds.

The selected ratio was 25% chest and 75% waist. On held-out subjects,
median r was 0.954, 0.966 and 0.904 for normal, deep and fast breathing.
Chest alone reached 0.896, 0.951 and 0.807. When deep breaths had a larger
airflow-derived rise than held-out normal breaths, the combined output
rose more in 18 of 18 comparisons. Its median gain for that depth change
was 0.944, compared with 1.556 for chest alone and 0.782 for waist alone.

With a 15 mm rotor and a 15 mm total carriage range, a 4:1 reduction
kept the widest central 90% of all three recordings inside the travel
budget for 19/20 subjects and also gave at least 5° of modeled normal
setup motion for 15/20. A 2:1 reduction met both checks in 12/20. These are
within-trial span checks. Aligning the physical neutral and measuring
extreme travel still require the fixture.

On the matched 15-subject subset at 4:1, model gravity perpendicular to
the axle of a stationary mount. At the end of each 10- or 36-sample
packet, round the last sample's gravity components to whole milligravity
units and convert back to angle. Hold that result until the next complete
packet. Also test 0.25 s causal smoothing at 360 ms. Compare with the
instantaneous displacement using the same breath windows after 0.36 s.
The virtual rotor assumes ideal transmission without friction, motion
noise or a travel stop and does not model display latency. No Polar or
Vernier was recorded in this archive.

[Reproduce the comparison](benchmark_circumference_linkage.py) · [PhysioNet recordings and protocol](https://doi.org/10.13026/25q9-y416)

### Transfer the chest-and-waist drive to a separate respiratory archive

Use the 80 raw `PQ_rawData/SubjectN.csv` files, the corresponding 80
`Processed_Dataset/ProcessedData_SubjectNN.csv` files and the
`SHA256SUMS.txt` from the v1.0.0 release. Put the CSVs and manifest in
one local directory. The script verifies both input files for each
subject against the manifest. The second release used a separate
acquisition protocol from the original 30-person tape archive. The
public files do not establish whether any individuals enrolled twice.
[PhysioNet expiratory occlusion archive](https://doi.org/10.13026/d767-e709)

```powershell
uv run analysis/benchmark_circumference_transfer.py <archive-directory>
```

Use the original acquisition clock before the scheduled start of CPAP.
The acquisition used a mask and a rapid expiratory shutter even in
this first, unpressurized block. Use seconds 2–20 for the scales and
seconds 20–55 for scoring, with complete breaths only. The tape output
at each 100 Hz tick uses the latest available measurement. Exclude a
recording with inadequate coverage. The airflow analysis also excludes
recordings with too few complete breaths.

Reconstruct signed flow with the release's Venturi equation and
pressure offsets. Integrate the measured flow. Use minima of the
volume minus an 8.01 s centered mean, with 0.05 L prominence and at
least 1 s between minima, to identify completed breaths. Keep the
original within-breath integrated volume for scoring. Require both
rise and fall of at least 0.10 L, two qualifying setup breaths and
three qualifying later breaths. The centered mean is an offline
reference-label step. It never feeds the tape or rotor estimate.

Freeze the chest weight at 0.25 for the transfer test. Compare fixed
chest weights 0, 0.5, 0.75 and 1 on the same recordings. Give each
method its own range from setup and compare each signed rise and fall
against the separately scaled airflow reference. Report medians across
wearers of within-breath correlation, turn gains, peak delay and peak
phase locking. A secondary comparison uses the full later waveform
against electrical impedance tomography (EIT) aeration. Verify a
unique 100-sample match of pressure and both tapes at the processed
file's origin to recover the raw clock origin. Retain the release's
airflow-to-EIT alignment and compare it with fixed ±0.25 s offsets.
Score EIT whenever its samples and the tape qualify, including when
too few breaths qualify under the flow criteria.

Carry over the 40 mm drum, neutral at −2.5 mm, gear choices 2:1, 3:1
and 4:1, and 5° minimum setup span. Simulate 100 ms packet delivery
with 0.10 mm lost motion and use only the early tape segment for
choosing a ratio and estimating gain. In the model the same setup
motion is replayed with the selected gear. A physical implementation
would collect a fresh Polar setup after setting that gear.

All 80 had usable tape coverage. The complete-breath requirement left
46 people and 297 qualifying breaths for the 25% chest calculation.
Agreement reached median r = 0.919 and peak phase locking of 0.993.
The same weights beat waist alone in 39 of 45 recordings with both
single-tape comparisons available. The median matched gain in r was
0.017. In the 74 matched EIT recordings, r was 0.899 at the release
alignment and 0.872 and 0.833 at the shifted times. Equal weighting
returned median r = 0.919 against airflow-derived volume and 0.911
against EIT at the release alignment.

The modeled 40 mm rotor could achieve the setup span and fit the
observed travel in 66 of 80 cases. In the 36 cases with both rotor
coverage and eligible airflow, it reached r = 0.907 and phase locking
of 0.991, compared with r = 0.919 from the same raw weighted tape
motion. The median paired change was −0.008 in r. Median peak delay
was 0.178 s, while rise and fall gain were 0.689 and 1.263. The
correlation result does not establish accurate gains or physical
H10 performance. The source has no Vernier recordings or
wearer-directed holds.

### Check the level between breaths as pressure changes

Run `uv run analysis/benchmark_circumference_baselines.py <transfer-archive>`
on the full checksummed CSVs from the [PhysioNet expiratory occlusion archive](https://doi.org/10.13026/d767-e709).
Unlike the first-minute transfer comparison, this command reads beyond the
initial unpressurized block. Use the original first acquisition segment and
the release's alignment for electrical impedance tomography (EIT) aeration.
Verify the offset with the same unique 100-sample pressure and tape signature.
Form a 20 Hz comparison clock. Use past tape measurements at most 40 ms old
and require an EIT bracket of at most 70 ms. EIT supplies the scoring waveform
and turning points. No reference enters the tape or virtual Polar setup.

Freeze each channel's median and 5th–95th percentile scale in seconds 2–20.
Compare chest fractions from zero to one in 0.25 steps, an area estimate
that gives equal segment lengths to the chest and abdomen, and its linear
approximation. The area estimate sums squared circumferences after subtracting
their initial squares. The linear approximation weights each tape by its
initial circumference divided by the combined initial circumference. Both
use only completed tape measurements. The area estimate assumes a fixed
cross-section shape for each region. It is a proxy for expansion.

Use seconds 24–54 as the later unpressurized baseline. From second 90 onward,
check nonoverlapping 20-second windows, starting a new one every 25 seconds.
Require the four five-second median pressures to span at most 0.65 cmH₂O.
Retain elevated windows at least 1.0 cmH₂O above baseline. A return window
after the last elevated interval must sit within 0.75 cmH₂O of baseline.
These are scoring conditions, independent of the estimate. Subjects
continued breathing in these windows. Keep at least three complete EIT
breaths per window and at least three elevated windows per wearer. Compare
within-breath waveform and turn gain, absolute turn heights, and the change
in the median EIT-defined trough height from baseline. Report the latter
gain on reference changes of at least 0.25 setup spans in either direction.

Thirty-seven of 80 recordings supported the comparison. Five lacked usable
EIT or alignment, four lacked adequate setup, and 34 lacked the required
shared scoring windows. Among the 13 usable development cases with IDs
divisible by three, select lowest settled change error while allowing a
decline of up to 0.02 in waveform r relative to 25% chest. Chest alone was
selected. On the other 24 wearers (383 windows, 1,499 breaths), it reached
r = 0.933 and settled change error of 0.299 setup spans. The 25% chest blend
reached r = 0.952 and 0.390 spans. Equal weighting reached r = 0.960 and
0.320 spans. The chest-only settled change gain was 0.976, compared with
1.577 at 25% chest. The 12 wearers with comparable return windows had median
return errors of 0.723 for chest alone and 0.445 for the equal blend.

In the virtual H10 comparison, set gain and offset from the early motion.
Use the latest tape observation on a 100 Hz grid, a 40 mm drum,
0.10 mm of modeled play, whole-mg rotor samples and 180 ms packets.
Select the largest of 2:1, 3:1 and 4:1 with at least 5° of observed setup
motion. Use the matched 216 windows and 813 breaths from 13 reserved wearers
with coverage across all modeled readouts. Blank readings outside the drum's
physical travel. The estimates use the same fixed setup scale throughout.

| Virtual input | Within-breath EIT r | Peak phase locking | Rise / fall gain | Settled change MAE (spans) |
| --- | ---: | ---: | ---: | ---: |
| 25% chest | 0.892 | 0.981 | 0.645 / 0.613 | 0.333 |
| 50% chest | 0.902 | 0.978 | 0.665 / 0.664 | 0.155 |
| Chest alone | 0.878 | 0.976 | 0.629 / 0.654 | 0.304 |
| Equal segment contributions by area | 0.904 | 0.977 | 0.673 / 0.657 | 0.170 |
| Fixed slopes from setup circumference | 0.903 | 0.978 | 0.676 / 0.655 | 0.172 |

Equal weighting recovered much of the sustained level signal in this
matched subset. The nonlinear area term had little effect relative to the
fixed slopes. On those same 216 windows, fix the equal-weight mount at 2:1.
Within-breath r rose from 0.902 to 0.914 and peak phase locking from 0.978
to 0.981. Settled change error was 0.157 spans, compared with 0.155 at the
setup-selected ratio. The 2:1 rise and fall gains were 0.671 and 0.665,
and the gain on sustained level changes was 1.324. Bringing both breath
gains within 10% of one would require a fixed multiplier from about 1.35
to 1.64. Bringing sustained change gain within the same tolerance would
require a multiplier from 0.68 to 0.83. One fixed scale cannot reconcile
these median gains. In a separate noiseless four-second step simulation with
100 ms packets, both 2:1 and 4:1 gears had zero settled drift at the high
and low positions. With 0.10 mm of play, the smaller recovered outer
reversal was 58% of a 0.48 mm input at 2:1 and 12% at 4:1. With zero play,
both recovered at least 95%. The recording measures pressure-related
shifts while breathing. The modeled result motivates a direct comparison
with synchronized Polar, Vernier, and airflow during wearer-selected
holds. [Reproduce the comparison](benchmark_circumference_baselines.py)

### Amplify small mount movements while preserving held levels

```powershell
uv run analysis/benchmark_circumference_motion_gain.py <transfer-archive>
```

Use the equal-weight chest and waist drive, 2:1 reduction, 0.10 mm
of modeled play and whole-mg rotor samples. Compare fixed gains
and maps with higher gain near a center and lower gain farther out.
For level `x`, let `d` be the measured deviation from the center,
limited to the chosen radius. The output is
`outer × x + (inner − outer) × d`. In the fixed-center map,
set the center at the normal setup zero. In the moving-center map,
carry the previous center forward and move it only as much as
needed to place it within the radius of the newly observed level.
Both slopes are positive, the output continues above and below the
setup range, and a steady input causes no decay. Missing readings
leave gaps and keep the last center. After setup, keep each map's
own early median zero fixed and apply the chosen gains without
reference data.

Compare four fixed gains and 54 two-slope maps. The two-slope
grid crosses three inner gains (1.25, 1.50 and 1.75), three
outer gains (0.60, 0.80 and 1.00), and radii of 0.25, 0.50 and
1.00 setup spans for each center rule. Choose on seven earlier
wearers with IDs divisible by three. Require within-breath r,
whole-window r, and phase locking within 0.02 of the original
readout. Minimize the largest proportional error among median
rise, fall, and sustained level-change gains, then favor the
smaller sustained and endpoint errors. Score the frozen choices
on the same 13 reserved wearers, 216 pressure windows and 813
breaths as the previous matched 2:1 comparison. For whole-window
r, pool the qualifying baseline, elevated and recovery windows
separately for each wearer. The windows contain 97,000 samples
across the 13 wearers. Take the median r across wearers. Use each
original clock and fixed scale without recentering individual
windows or breaths.

| Readout at 180 ms | Within-breath r | Whole-window r | Rise / fall gain | Sustained change gain | Sustained change MAE, spans |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original gain | 0.914 | 0.841 | 0.671 / 0.665 | 1.324 | 0.157 |
| Fixed gain 1.50 | 0.914 | 0.841 | 1.007 / 0.997 | 1.986 | 0.373 |
| Fixed center, 1.75 / 1.00, radius 0.50 | 0.910 | 0.833 | 0.975 / 0.971 | 1.831 | 0.476 |
| Moving center, 1.75 / 1.00, radius 0.25 | 0.942 | 0.871 | 1.125 / 1.104 | 1.324 | 0.324 |

Phase locking was 0.981 for all four readouts. Every selected map
kept simulated four-second high and low levels steady. The moving
center passed a 0.06-span reversal with gain 1.75 at both levels.
The same input held after opposing approaches nevertheless
differed by 0.375 output spans. The greatest difference permitted by
this map is twice the radius times the difference between the two
gains. The fixed-center map gave an identical output on both
approaches. The best observed whole-window r among the 58 maps was
0.878. The results favor retaining the original map for the physical
held-level comparison.

Separately, keep the original gain and the same recorded tape
motion, gear, mechanical play, and 100 Hz rotor quantization.
Simulate release at the end of 180, 100, 30 and 10 ms packets.
The shorter intervals are hypothetical. Compare only the shared
windows, which retained all 13 wearers and 813 breaths.

| Simulated packet interval | Within-breath r | Whole-window r | Rise / fall gain | Sustained change MAE, spans |
| --- | ---: | ---: | ---: | ---: |
| 180 ms | 0.914 | 0.841 | 0.671 / 0.665 | 0.157 |
| 100 ms | 0.940 | 0.853 | 0.694 / 0.693 | 0.163 |
| 30 ms | 0.951 | 0.858 | 0.699 / 0.692 | 0.153 |
| 10 ms | 0.954 | 0.860 | 0.699 / 0.692 | 0.152 |

For a hindsight bound, fit one unrestricted nondecreasing curve
to each wearer's aeration data on the same whole-window samples.
Give identical input readings the same output. At 10 ms the best
such maps had median r of 0.870, and five of the 13 wearers had
a bound of at least 0.90. These curves can use later aeration
data and may have zero gain in parts of their range. The bound
applies to a static map of the modeled scalar input.

On the same samples, the two raw tapes before the mount gave
whole-window r = 0.878 with equal physical weighting. Fitting a
separate nonnegative chest and waist coefficient to each reserved
wearer's observed aeration raised median r to 0.892, with six
of 13 reaching 0.90. This hindsight calculation removes the
common gain and packet constraints. It still assumes that a
linear combination of those two measured circumferences supplies
the desired respiratory level.

The archive measures aeration during continued breathing through
pressure changes. These comparisons use a virtual Polar mount and
provide no evidence of deliberately selected high and low holds
while viewing actual Polar feedback.

### Keep chest and waist motion separate through the feedback calculation

```powershell
uv run analysis/benchmark_circumference_separate_gain.py <transfer-archive>
```

Use the [pressure, tape, and aeration archive](https://doi.org/10.13026/d767-e709)
and the same pressure windows as the equal-weight 2:1 test. Score the
recorded tapes directly and then model each tape driving its own 2:1
Polar rotor. The rotors have 0.10 mm of modeled play, whole-mg samples
at 100 Hz, and synchronous 180 ms packets. Compare both rotors with the
single equal-weight virtual mount on matching samples. In the raw tape
test, the comparator blends equal millimeters before setup scaling. In
both tests, scale the input channels separately from seconds 2–20 and
hold their setup scales fixed. Aeration has its own early scoring scale.

Compare a single curve for the already-combined signal, separate
linear gains, separate piecewise-linear curves, and curves that also
use the smaller and larger of the two setup-scaled tape readings.
For nonlinear maps, add nondecreasing ramps at −1, −0.5, 0, 0.5, 1,
and 2 setup spans to the linear terms. Subtract each feature's early
median. Both independent inputs retain a minimum gain of 0.10, and
the scalar model retains a minimum gain of 0.20. The mapping has no
memory or output ceiling while its inputs are in the readable range.

Fit nonnegative coefficients using least squares with a 0.01 ridge
penalty. Compare fits using whole-window levels alone and fits giving
equal weight to those levels, rise/fall changes, and later shifts in
mean trough height. Give wearers equal weight. Choose the model with
leave-one-wearer-out scoring on seven development wearers for raw tapes
and six for virtual rotors. The selection maximizes whole-window r
among candidates within 0.02 of the comparator's within-breath r and
phase locking, within 0.10 setup spans of its absolute level errors,
and within 0.10 of its worst log gain error. Freeze all coefficients
for the 13 reserved wearers. Their scores cover the same 216 elevated
pressure windows, 813 breaths, and 97,000 whole-window samples in both
tests. Compute signed whole-window r on the pooled accepted windows
for each wearer and take the median across wearers. Between-breath
scoring uses the change in median trough height from baseline.

| Input and map | Whole-window r | Within-breath r | Peak PLV | Rise / fall gain | Sustained change gain | Sustained change MAE, spans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw tapes, equal-weight blend | 0.878 | 0.968 | 0.987 | 0.714 / 0.724 | 1.243 | 0.163 |
| Raw tapes, separate linear, level and changes | 0.864 | 0.961 | 0.987 | 0.626 / 0.597 | 1.032 | 0.211 |
| Virtual single rotor, equal-weight blend | 0.841 | 0.914 | 0.981 | 0.671 / 0.665 | 1.324 | 0.157 |
| Virtual pair, separate linear, level and changes | 0.863 | 0.913 | 0.982 | 0.491 / 0.491 | 0.990 | 0.187 |

Development selection retained the equal-weight comparator in both
tests. The frozen two-rotor linear map fit to levels and changes had
the highest whole-window r among the tested virtual maps. Its peak and
trough errors were 0.248 and 0.275 spans, versus 0.263 and 0.273 for the
single rotor. A hindsight multiplier of about 1.35 for that two-rotor
map balances the smallest and largest median gains around 1, but
still leaves about 34% error in each. Across all virtual maps, even
the smallest achievable worst median gain error was 21.4% after
rescaling. Fitting a separate curve with
chest, waist, minimum, and maximum terms to each reserved wearer's own
reference produced median whole-window r of 0.898 on raw tapes and
0.893 on virtual rotors. Only six of 13 reached 0.90 in each test, even
with this per-wearer hindsight fit and with the gain floor removed.

For the two-rotor linear map, identical simulated high or low inputs
produced the same output over four seconds and after approaching from
either direction. A 0.06-span input rise at either height produced
0.033 output spans for chest alone and 0.013 for waist alone. Swapping
0.12 spans from waist to chest raised the output by 0.041 spans even
though the sum of their setup-scaled readings stayed fixed. These tests
isolate the software response. Actual hold stability also depends on
tape travel, rotor play, delivery, and the wearer's breathing mechanics.
The recorded reference here is aeration during continued breathing,
and the protocol did not test volitional control with Polar feedback.
Keep the simpler single-mount blend for the physical comparison.

### Set chest and waist weights from setup motion alone

```powershell
uv run analysis/benchmark_circumference_setup_weights.py <depth-archive> <transfer-archive>
```

Use the two checksummed PhysioNet releases described above. Preserve the
original 20 reserved wearers in the depth and pace archive. Use the first
20 s of normal breathing there and seconds 2–20 of the 80-person transfer
archive. Freeze the weight after setup. Score later normal, deep and fast
breathing in the first archive and complete breaths in seconds 20–55 in
the second. Evaluate airflow-derived volume and electrical impedance
tomography (EIT) aeration with their own breath eligibility and setup
scales. Keep recordings with usable aeration even if too few airflow
breaths qualify. Comparisons among weights within each readout and
reference use the same recordings.

Compare chest fractions of 0.25 and 0.50 with a fraction calculated from
each person's two setup tape signals. For full balance, divide the waist
5th–95th percentile span by the sum of the chest and waist spans. For
halfway balance, average that fraction with 0.25. For the short
variability rule, find trough–peak–trough cycles on the equally weighted
tapes with an 11-sample centered setup-only smoother and prominence of
0.10 setup spans. Keep setup breaths whose summed rise falls within one
sample standard deviation of its mean. Use the waist standard deviation
divided by the sum of the two deviations. Revert to 0.25 if fewer than
three breaths qualify or either deviation is at most 0.05 mm. This short
trial adapts one idea from qualitative diagnostic calibration, which
used five minutes of natural breathing. [Natural-breathing calibration](https://doi.org/10.1152/jappl.1989.66.1.410) · [Analysis of the variability rule](https://doi.org/10.1152/jappl.2001.90.3.1025)

Each sample is a fixed positive sum of chest and waist motion. A static
input stays at its current level and movement can extend past the setup
range. The experiment uses both measured tapes for setup. A corresponding
Polar-only setup would require measuring both motions and setting their
relative contribution. The 40 mm rotor model uses the setup-only ratio
selection of 2:1, 3:1 or 4:1, 0.10 mm lost motion and the latest sample in
each 180 ms packet. Qualify travel over the later recording before
including it in the modeled scores. This post hoc coverage check is
distinct from the setup-only weight and gear selection.

| Weighting | Fast tape r, 20 people | Depth-increase gain, tape | Fast modeled r, 18 matched people | Depth-increase gain, model |
|---|---:|---:|---:|---:|
| 25% chest | 0.904 | 0.944 | 0.663 | 0.916 |
| 50% chest | 0.929 | 1.182 | 0.599 | 1.062 |
| Balance the ranges | 0.938 | 1.313 | 0.551 | 1.140 |
| Halfway toward balance | 0.930 | 1.120 | 0.622 | 1.013 |
| Short variability with fallback | 0.918 | 0.992 | 0.663 | 0.957 |

Here r is signed Pearson correlation within breaths, summarized across
breaths and people. A depth-increase gain of 1 matches the change from
normal to deep breathing after scaling on the normal setup. The median
full-balance chest fraction was 0.615 and changed by 0.033 between the
first and second 20 s windows. Only 2 of 20 and 17 of 80 setup records
supported the short variability rule. Modeled readability and travel
qualified in 20 of 20 at 25% chest, 19 halfway toward balance and 18 at
full balance.

On the same 18 wearers, remove the modeled 0.10 mm of lost motion while
keeping 180 ms delivery, or keep the play and deliver every sample at
10 ms. With 25% chest, fast-breath r rose from 0.663 to 0.730 with zero
play and to 0.912 with faster delivery. With halfway balance, it rose
from 0.622 to 0.701 and 0.931, respectively. At 10 ms, fast rise/fall
gains were 0.528/0.530 with fixed weights and 0.446/0.451 with halfway
balance. Faster delivery in this model recovered more waveform agreement
than removing play. Gain errors remained even when r exceeded 0.90.

In the transfer archive, the fixed, halfway and full-balance 180 ms
readouts gave r = 0.900, 0.900 and 0.886 against airflow in 32 matched
recordings. Their rise/fall gains were 0.684/1.283, 0.691/1.257 and
0.680/1.232. Against aeration in 47 matched recordings, r was 0.932,
0.931 and 0.924, with peak phase locking of 0.989, 0.989 and 0.986.
Aeration rise/fall gains were 0.787/0.766, 0.770/0.768 and 0.749/0.745.
Keep the fixed 25% chest setting as the first bench comparator for fast
breathing and coverage. Halfway balance is a setup-only alternative for
testing depth fidelity. Both archives measure tapes and independent
references. A paired Polar–Vernier recording during active feedback is
still needed to measure wearer-directed amplitude, timing and holds.
[Depth and pace recordings](https://doi.org/10.13026/25q9-y416) · [Transfer recordings](https://doi.org/10.13026/d767-e709)

### Locate fast-breath amplitude loss before feedback

```powershell
uv run analysis/benchmark_circumference_scale.py <depth-archive>
```

Keep the fixed 25% chest and 75% waist weights and 40 mm modeled drum.
Choose the gear from the completed normal setup as before. Compare the
raw tape, tape motion after 0.10 mm drum play, whole-mg rotor decoding
every 10 ms and latest-sample delivery every 180 ms. At 180 ms also
predict forward using the slope of the last 12 samples of a completed
packet. Test a half and a full correction, covering 45 ms and 90 ms
respectively, held until the next complete packet. A flat received packet
gives zero correction. Synthetic high and low levels stayed steady after
the first two packet intervals. The model still limits physical travel.

Use the same reference breath intervals from integrated airflow across
readouts. Begin scoring normal at 20 s and deep and fast breathing at
0.36 s to give the rotor time to initialize. All 20 reserved wearers fit
the fixed fixture model and had eligible fast cycles. Normal and deep
each had 19 wearers with eligible cycles and 18 had all three styles.
This fixed-weight cohort includes two wearers who did not qualify with
full setup balancing in the previous matched comparison.

| Fast-breath input | Signed r | Peak phase locking | Rise / fall at airflow turns | Largest possible rise / fall within breath |
|---|---:|---:|---:|---:|
| Raw weighted tapes | 0.903 | 0.979 | 0.477 / 0.442 | 0.608 / 0.635 |
| After drum play, before quantization | 0.880 | 0.977 | 0.480 / 0.423 | 0.579 / 0.598 |
| Decoded every 10 ms | 0.877 | 0.985 | 0.480 / 0.424 | 0.581 / 0.598 |
| Latest sample every 180 ms | 0.635 | 0.910 | 0.312 / 0.281 | 0.512 / 0.513 |
| 180 ms with 45 ms prediction | 0.737 | 0.861 | 0.455 / 0.475 | 0.668 / 0.681 |
| 180 ms with 90 ms prediction | 0.787 | 0.852 | 0.685 / 0.630 | 0.760 / 0.817 |

For the last column, use the entire measured range within each reference
breath. Divide by the reference rise and fall separately after scaling
both signals on their early normal data. This optimistic comparison
disregards the order and timing of turns and applies to the range present
in the existing trace. It puts the raw tape's typical fast excursion at
no more than 61–64% using the original normal-breath scale. The full
prediction can add excursion, with less consistent peak timing.

Test a setup scale that takes the 5th–95th percentile span after centering
each of the output's own completed setup breaths at its own trough.
Detect cycles with prominence of 0.15 of the full setup span and gaps of
at most 15 ms at the archive sampling rate. Use the existing full span
if fewer than three cycles qualify. Eleven wearers qualified at each
stage. Use the same latest-sample scale for both 180 ms predictions and
never change it after setup. The alternate scale gave raw fast rise/fall
gains of 0.463/0.427 and ordinary 180 ms gains of 0.304/0.271.

Separately, check in hindsight whether multiplying the six median gains
for each wearer by a single positive number could put them all in
0.80–1.20. The allowed gain intervals overlapped in 4 of 18 for the raw
tapes and 2 of 18 for the latest-sample 180 ms readout. A fixed scale
can support steady feedback, but scale alone cannot match amplitude
across these pace and depth changes. The test addresses airflow-derived
volume with measured tapes and a simulated rotor. Vernier amplitude and
deliberate wearer-controlled holds need the paired H10 recording.
[PhysioNet depth and pace dataset](https://doi.org/10.13026/25q9-y416) · [Study's measurement protocol](https://doi.org/10.1038/s41597-023-02326-5)

### Separate linkage amplitude from reference disagreement

Run `uv run analysis/benchmark_circumference_timing.py <archive-directory>`
on the same SHA-256-verified release. Retain the 25% chest and 75% waist
weighting, modeled 40 mm travel, 0.10 mm play and setup-only gear choice.
Decode the rounded acceleration at native 100 Hz. Compare the latest
sample and two causal half-packet predictions at 100 and 360 ms delivery.
The linear prediction fits the latest 12 samples, or all ten in a
100 ms packet. The consistent-movement prediction uses the lesser of
two same-direction shifts between medians in the last three blocks.
Use three samples per block at 100 ms and five at 360 ms. Both
predictions use complete packets and have zero correction on a
constant measured level. Use the same setup scale as the matching
latest-sample readout.

Keep the original airflow-defined cycles. Use a separate setup scale
and independently find aeration troughs at least 1 s apart, with
prominence of 0.10 of the aeration setup span. Score full cycles in
seconds 20–55 on the published alignment and with fixed ±0.25 s
reference offsets. Among 29 recordings usable throughout those
comparisons, 164 airflow and aeration cycles overlapped by at least
65% of their interval union. A fall-to-rise ratio of 0.8–1.2 occurred
in 3 of 164 for airflow and 159 of 164 for aeration. Their medians
were 0.503 and 1.000 respectively. The comparison does not locate
the source of the disagreement.

On the 29 matched recordings at the published alignment, the 100 ms
latest-sample readout reached r = 0.927 against aeration, with
rise/fall gains 0.783/0.759 and phase locking 0.991. The same
readout gave r = 0.910 and gains 0.693/1.228 against airflow.
At 360 ms, linear prediction raised aeration r from 0.835 to 0.899
and airflow r from 0.862 to 0.885. Aeration phase locking fell
from 0.982 to 0.925. At 100 ms linear prediction changed aeration
r from 0.927 to 0.930 and phase locking from 0.991 to 0.971.

On simulated holds with 0.01 setup spans of independent sample noise,
the largest final-second 95th-percentile error at 360 ms was 0.019
spans for the latest sample and 0.034 for linear prediction. The
simulation includes a small move between two high holds and a fall
below the setup range. The timing result leaves hold fidelity to be
tested on the physical linkage.

The constant-gain diagnostic estimates one multiplier from the median
of the 100 ms readout's aeration rise and fall gains in the seven
matched wearers whose subject numbers are divisible by three. Apply
it to the remaining 22 wearers without changing their setup units.
The fitted 1.632 multiplier raised their aeration gains from
0.787/0.787 to 1.284/1.285, and raised their airflow fall gain from
1.227 to 2.003. Both this gain check and the timing predictions are
exploratory. The gain result motivates validating against the intended
Vernier waveform, using the airflow signal separately for hold labels.

### Keep one neutral through the full chest-and-waist travel

```powershell
python analysis/benchmark_linkage_headroom.py <PhysioNet-root>
```

Use the same checksummed chest and waist archive and the same 25% chest
weight. Set the mechanical neutral once from the first 20 s of normal
breathing, using the median tape position as the setup midpoint. Keep
the recorded positions of all three files relative to that midpoint.
Check both the minimum and maximum, including extremes outside the
central 90%, and require at least 5° of normal setup motion. Also report
whether the same design would still fit with a 0.5 mm error on either
side of the carriage neutral. File-to-file tape placement and recording
zero are assumed comparable. The archive provides no independent
measurement of tape placement between trials.

Compare the current centered 4:1 drive with constant 2:1 to 6:1
transmissions and carriage neutrals at zero or ±2.5 mm. A progressive
drive uses a smaller reduction over its first 2, 3, 4, 6 or 8 mm and a
larger positive reduction beyond that. Its fixed inverse restores the
input scale. For each family, favor full range and setup coverage on
the ten development participants, then central-range coverage, then
the strongest outer movement per millimeter of tape motion. Remaining
ties favor less neutral bias, smaller inner reductions and a shorter
inner section. Score the frozen designs on the other twenty.

Also model two preset arrangements. First observe setup at 2:1 with
whole-mg rounding and 100 ms delivery. Choose the largest offered
reduction that still projects at least 5° from that observed setup:
2:1 or 3:1 for a centered 30 mm range, or 2:1, 3:1 or 4:1 for a
40 mm range with the neutral biased 2.5 mm toward the low end. Use that
fixed ratio throughout the subsequent recordings. The two configurations
qualified 18/20 and 20/20 for modeled range and setup. A 0.5 mm error
in neutral reduced the counts to 17/20 and 20/20.

Stress-test movement with a fixed play model, no relaxation, and
100 ms packets. In the simulated four-second high and low plateaus at
±12 mm tape travel, compare the response to a 0.5 mm reversal after
entering each level. At 0.10 mm carriage play, the selected 30 mm
constant 2:1 drive retained at least 59% of the movement at the two
levels. The 15 mm progressive drive kept 82% at the middle and at least
22% at the outer levels. Judge drift and level accuracy independently.
All modeled levels settled in the first second, including those with
position error from play. This is a simulation of the mechanism and
readout, with no measured slack, strap relaxation, or wearer trial.

[Reproduce the fixed-neutral and reversal checks](benchmark_linkage_headroom.py) · [PhysioNet recordings](https://doi.org/10.13026/25q9-y416)

### Budget play across both tape feeds and the carriage

Run `python analysis/benchmark_linkage_input_play.py <PhysioNet-root>` with
the same checked inputs as the [chest and waist comparison](#combine-chest-and-waist-circumference-against-airflow).
Model play separately in the two raw tape paths, combine their displacements
at the fixed 25% chest and 75% waist weights, then apply the reduction and
the carriage play. Use the same backlash model at each stage. The model
allows a fixed error between input and output and holds its last position
until a large enough reversal moves it. It has no relaxation term.

The tape-equivalent bound on reversal loss before sensor quantization is
`0.25 × chest play + 0.75 × waist play + reduction × carriage play`.
Each play term is total reversal clearance in millimeters, twice the
maximum position error of that stage in this model. A bound of at most
0.24 mm guarantees that at least half of a 0.48 mm reversal reaches the
carriage in tape-equivalent units before quantization.
At 4:1, 0.10 mm of carriage play already uses 0.40 mm of that motion,
even with ideal feeds. The bound assumes linear drive within its supported
travel. Measure the actual losses at the three stages separately.

Model 180 ms packets, with the most recent quantized sample held until the
next packet. Test both reversal directions at the middle and at ±18.5 mm
of carriage travel, with three packet phases. Test chest and waist movement
together, each alone, and opposite movements with zero intended net travel.
Each true test commands 0.48 mm of weighted tape motion over 0.4 s and holds
the new level for four seconds. The detection threshold is half the
command sustained for 0.20 s. The table shows both tapes moving together.

| Play at chest / waist / carriage (mm) | Minimum readout change at 2:1 | At 3:1 | At 4:1 | 4:1 detections by one second |
| --- | ---: | ---: | ---: | ---: |
| 0 / 0 / 0 | 0.474 mm | 0.459 mm | 0.436 mm | 18 / 18 |
| 0 / 0 / 0.10 | 0.276 mm | 0.178 mm | 0.057 mm | 0 / 18 |
| 0.10 / 0.10 / 0.05 | 0.276 mm | 0.185 mm | 0.178 mm | 0 / 18 |
| 0.05 / 0.05 / 0.04 | 0.351 mm | 0.285 mm | 0.246 mm | 18 / 18 |
| 0.05 / 0.05 / 0.03 | 0.351 mm | 0.325 mm | 0.306 mm | 18 / 18 |

At 4:1 in the 0.03 mm carriage case, the median response for both tapes
was 0.60 s. Chest-only and waist-only reversals also passed 18/18 each.
The largest false settled shift in the zero-net-motion tests was 0.059 mm.
At the same 0.05 mm carriage play, give the waist 0.25 mm of feed play
and the chest 0.10 mm. The smallest true joint reversal at 4:1 was 0.057 mm.
Swapping the feed clearances preserved 0.113 mm. The more heavily weighted
waist path warrants tighter measurement.

On the 20 participants reserved from fitting the tape weights, freeze the
setup-derived gear from the original tape input for all play conditions.
There were one, four and fifteen participants at 2:1, 3:1 and 4:1. Recompute
each modeled output's fixed scale from its normal setup, then score later
breaths against independent integrated airflow. At 0.05 mm for each feed
and 0.03 mm at the carriage, normal, deep and fast within-breath r were
0.917, 0.935 and 0.686 (19, 19 and 20 participants). Peak phase locking
was 0.995, 0.991 and 0.915, and the fast rise/fall gains were 0.333/0.306.
With 0.10 mm of play at all three stages, deep r was still 0.926, despite
missing every small joint reversal at 4:1. The recordings contain measured
tape and airflow signals. The play, rotor and packet delivery are modeled.
[PhysioNet recordings](https://physionet.org/content/pressure-flow-circum-cpap/1.0.0/)

### Replay the weighted mount through the live packet tracker

```powershell
uv run analysis/benchmark_linkage_packets.py <circumference-flow-root> --independent-archive <circumference-transfer-root>
```

Use the two [checksummed tape archives](#transfer-the-chest-and-waist-drive-to-a-separate-respiratory-archive)
and the 40 mm drive with the same 25% chest and 75% waist weights,
2:1, 3:1 or 4:1 setup-only ratio selection, and 0.10 mm carriage play.
Set the three angular anchors from the 5th, 50th and 95th percentiles
of modeled setup travel. Use the same anchors for each readout and
delivery rate. Scale each reference independently. The 100 Hz tape
measurements supply the last available position at each simulated
native accelerometer sample. Round the simulated XYZ values to whole mg.

Compare 36-sample packets at 100 Hz and 200 Hz, plus an optimistic
10-sample control at 100 Hz. The packets arrive as soon as the last
sample is available. Actual wireless latency and jitter need a
hardware measurement. Test packet start offsets of zero, one third,
and two thirds of a packet in whole native samples. Update the display
at 10 Hz. The direct and timing-adjusted branches run the same
Python `PacketReadout` used for live feedback. The shorter branches
use the last 30 ms of each packet, with or without a prediction. That
prediction compares the means of the final three 30 ms blocks. When
both successive changes point the same way, it uses the smaller
slope times packet age plus 15 ms, with a limit of 0.25 setup spans on
the correction. All four branches retain the extrapolating level scale.
[Polar H10 sample rates](https://github.com/polarofficial/polar-ble-sdk/blob/master/documentation/products/PolarH10.md)
· [Measured 200 Hz packet size](https://arxiv.org/html/2611.30774v1#S2.SS1)

Score only complete post-setup breaths in the normal breathing
recordings. Start deep breathing and panting scores after the first
second so all packet schedules have stabilized. In the independent
seated archive, score separately against integrated airflow and EIT
aeration after matching shared pressure and tape samples across releases.
For each condition, take the median over packet offsets per person and then
the median across people. Report the number reaching r ≥ 0.90 at
every offset. The synthetic bench section follows the
4:1 motion program's eight four-second box holds with 0.10 mm play and
seeded 1 mg SD XYZ noise. It compares each held height with the commanded
carriage position during the first and final seconds, and measures drift
between the median from 1–1.5 s and the final-second median.

| Reference at 180 ms modeled delivery | People scored | Live direct r | Live timing adjustment r | Shorter prediction r |
|---|---:|---:|---:|---:|
| Normal breathing, airflow | 19 | 0.823 | 0.927 | 0.8997 |
| Deep breathing, airflow | 19 | 0.848 | 0.948 | 0.936 |
| Panting, airflow | 20 | −0.092 | −0.097 | 0.467 |
| Independent seated airflow | 36 | 0.827 | 0.895 | 0.890 |
| Independent seated aeration | 29 | 0.791 | 0.919 | 0.8998 |

With the live timing adjustment at 180 ms, 12/19 normal, 13/19 deep,
and 16/29 aeration comparisons reached r ≥ 0.90 at all three packet
offsets. Median phase locking was 0.987, 0.994, and 0.982 respectively.
Rise/fall gains were 0.879/1.070, 0.917/0.954, and 0.812/0.778.
The same estimate gave 0.737/1.358 against independent airflow.
At 360 ms, its normal, deep, and aeration correlations were
0.910, 0.903, and 0.854. In the synthetic box program, the shorter
prediction reduced worst first-second error at 180 ms from 0.395 to
0.139 mm and increased worst final-second error from 0.064 to 0.089 mm.
Worst measured drift in those simulated holds was 0.010 and 0.013 mm
respectively. These results use modeled hardware and packet delivery.

### Compare local packet forecasts at two output rates

```powershell
uv run analysis/benchmark_linkage_forecast.py <circumference-flow-root> <circumference-transfer-root>
```

Keep the same rotor, tape weights, 0.10 mm carriage play, setup scale,
36-sample packets and modeled 200 Hz device rate. Compare 10 and 50
output updates per second without changing when new packets arrive.
For each completed packet, fit a line or quadratic to its final 40,
60, 90, 120 or 180 ms of measured level. Predict at the output tick or
halfway to the next tick to account for the held display value. Limit
the difference from the last 30 ms level to 0.25 or 0.50 setup spans.
That limit applies to the timing correction. A constant level gives a
constant output at any supported height, including beyond the setup
range. The forecast receives no target, reference or breathing period.

Use the ten development wearers to select a forecast at each output
rate. Require normal and deep correlations within 0.01 of the live
10 Hz timing readout and absolute rise/fall gain errors within 0.15 of
that readout. Select the eligible configuration with the highest
development panting correlation. Score each frozen candidate on the
other twenty wearers and on the independent seated archive. As before,
score three packet start offsets and aggregate first within each
person. An immediate-reading control uses the present modeled rotor
angle at every output tick as if each update could receive a new
measurement. Read the box hold entry error separately from final
height and drift.

| Readout and modeled output rate | Normal r | Deep r | Panting r | Seated airflow r | Seated aeration r |
|---|---:|---:|---:|---:|---:|
| Current timing adjustment at 10 Hz | 0.927 | 0.948 | −0.097 | 0.895 | 0.919 |
| Selected 90 ms line at 10 Hz | 0.930 | 0.956 | 0.641 | 0.895 | 0.912 |
| Existing short prediction at 50 Hz | 0.921 | 0.951 | 0.707 | 0.898 | 0.923 |
| Selected 180 ms quadratic at 50 Hz | 0.927 | 0.955 | 0.720 | 0.871 | 0.892 |
| Immediate-reading control at 50 Hz | 0.936 | 0.961 | 0.886 | 0.913 | 0.935 |

Development selected a 90 ms line with midpoint timing at 10 Hz and a
180 ms quadratic at the tick at 50 Hz. Both limited the added correction
to 0.50 setup spans. The scored counts were 19 normal, 19 deep,
20 panting, 36 seated airflow and 29 seated aeration. At 50 Hz, the
existing short prediction reached r ≥ 0.90 for panting at every packet
offset in 5/20, with median rise/fall gains of 0.443/0.396. The
quadratic reached that threshold in 4/20 and had gains of 0.650/0.582.
Its phase locking was 0.769 versus 0.864 for the shorter prediction.

The 50 Hz short prediction reduced worst first-second box error from
0.395 to 0.204 mm relative to the 10 Hz timing adjustment. Its final-second
error was 0.097 versus 0.064 mm, and its drift was 0.014 versus 0.010 mm.
The selected quadratic's final-second error was 0.163 mm. Faster
output and both local fits were evaluated with a simulated packet
clock. This comparison still needs physical timing and wearer data.

### Replay measured H10 packet delays

Download `20261008_010249_chamber_2.zip` from the
[Zenodo chamber deposit](https://doi.org/10.5281/zenodo.23750299). The
published file MD5 is `437819e5b13eeabe22007fe41432d38d`. Use the same
[two circumference archives](#transfer-the-chest-and-waist-drive-to-a-separate-respiratory-archive)
as in the ideal-packet comparison.

```powershell
uv run analysis/benchmark_linkage_ble.py <chamber-2-zip> <circumference-flow-root> <circumference-transfer-root>
```

Use both repeats of the forced-channel no-load condition and both repeats
at nominal 75% Wi-Fi duty. Read actual Polar ACC notifications from Linux
monitor btsnoop. Reassemble the ATT notification, timestamp its last HCI
fragment, and keep only 36-sample 16-bit XYZ frames on the PMD data handle.
The four complete captures yielded 1,680, 1,515, 1,486 and 1,549
notifications. The archive's separate ROS bag counts were within zero to
seven frames of these counts. Its distributed CSV counted 28 and 39 fewer
packets in the loaded runs. The replay uses the complete HCI captures.

The device-clock cadence was 203.81–203.95 Hz. For each run, subtract device
elapsed time from host elapsed time and place zero at the smallest observed
difference. The quiet captures' lower delay envelopes drifted by less than
7 ppm, so use the same time scale on both clocks and preserve slow delay
growth in the loaded runs. Infer missing packet slots by rounding device
endpoint gaps to the median packet cadence. There were 25 missing slots
in the first loaded capture and zero in the other three. This gives
relative added delay at HCI receipt. The unknown minimum radio and host
delay and the subsequent path to the screen are outside this calculation.

Map the extra delays and missing slots to the existing nominal 200 Hz
weighted-rotor model. Use three starting packet offsets of 0, 12 and 24
samples, paired with trace starts at approximately 0, 60 and 120 seconds.
Preserve availability order for bursts after mapping to 180 ms packets.
Compare the final 30 ms average and short lead at 10 and 50 Hz against
immediate packet receipt. Count breaths with any missing output separately
from correlation, phase locking and gain on complete breaths. Also compare
the estimated age of the newest packet against the 750 ms display timeout,
including on ticks that still show a level.

| Receipt pattern and readout | Normal r | Deep r | Panting r | Seated airflow r | Aeration r | Complete aeration breaths |
|---|---:|---:|---:|---:|---:|---:|
| Immediate receipt, 50 Hz short lead | 0.921 | 0.951 | 0.707 | 0.898 | 0.923 | 100% |
| Quiet, 10 Hz short lead | 0.891 | 0.923 | 0.249 | 0.880 | 0.888 | 100% |
| Quiet, 50 Hz final 30 ms | 0.882 | 0.903 | 0.262 | 0.880 | 0.886 | 100% |
| Quiet, 50 Hz short lead | 0.906 | 0.940 | 0.536 | 0.892 | 0.904 | 100% |
| Forced overlap, 50 Hz short lead | 0.820 | 0.853 | 0.002 | 0.840 | 0.764 | 11.7% |

With quiet timing, the 50 Hz short lead's normal, deep and aeration peak
phase locking was 0.970, 0.969 and 0.936. Its corresponding rise/fall
gains relative to the setup spans were 0.813/1.021, 0.912/0.940 and
0.762/0.754. The 50 Hz final-30-ms average had higher aeration peak phase
locking at 0.987 and lower waveform agreement at r = 0.886. Under forced
overlap the short lead lost complete feedback on 88.3% of seated aeration
breaths, and 22.3% of the ticks that did show a level used a newest
available packet more than 750 ms old on the simulated clock.

At 50 Hz, the quiet short lead completed all 48 imposed box holds with
recent samples. Its worst first- and final-second errors were 0.237 and
0.101 mm, with 0.015 mm drift between the early settled and final windows.
The 30 ms average had 0.375 and 0.070 mm errors, with 0.013 mm drift.
With forced overlap, each readout had complete output on 9 of 48 holds.
Only 8 stayed recent throughout, and the short lead showed final-second
errors as large as 7.85 mm among the final seconds with complete output.
Increasing display updates cannot supply measurements during a radio backlog.
For a physical comparison, measure source-to-screen delay independently and
retain coverage alongside the Vernier and airflow scores.

### Test a forecast that accounts for packet delay

```powershell
uv run analysis/benchmark_linkage_delay_forecast.py <chamber-2-zip> <circumference-flow-root> <circumference-transfer-root>
uv run analysis/benchmark_pilot_packet_updates.py --aligned --arrival-forecast
```

Keep the same modeled mount and measured receipt schedules. At 50 Hz,
fit either a line or a quadratic to the last 60, 90 or 120 ms of Polar
levels from the latest complete packet. A quadratic that slows to zero
velocity stops predicting at that turning point until there is new motion
evidence. Only add the correction when both changes between the last
three 15 ms averages agree with the fitted direction. Compare elapsed time
since receipt alone with elapsed time plus the existing tracker’s causal
estimate of added transport delay. The estimate uses prior receipt intervals
and cannot measure a delay already present at the start of the capture.
Limit extrapolation to 240 ms and the correction to ±0.25 setup spans.
The underlying level remains uncapped and stationary inputs stay level.
Preserve the live short readout’s existing availability and expiry decisions.

On the ten development wearers, keep fits within 0.01 correlation and
0.03 peak phase locking of the existing short lead for normal and deep
breaths, with no more than 0.08 additional rise or fall gain error.
Require at least the baseline's quiet box coverage and no increase in
final-second error or drift. Select the eligible fit with the strongest
development panting correlation, once with delay and once without it.
Both selected fits used a 120 ms line. The 60 ms braking fit had
about 1.06 mm final-second box error and was rejected.

| Quiet 50 Hz readout | Normal r | Deep r | Panting r | Seated airflow r | Aeration r | Aeration peak phase locking |
|---|---:|---:|---:|---:|---:|---:|
| Existing short lead | 0.906 | 0.940 | 0.536 | 0.892 | 0.904 | 0.936 |
| Guarded line from receipt | 0.907 | 0.945 | 0.551 | 0.888 | 0.910 | 0.919 |
| Guarded line with estimated delay | 0.914 | 0.952 | 0.579 | 0.889 | 0.914 | 0.925 |

With delay compensation, the rise and fall gains were 0.814/1.001
for normal breaths, 0.924/0.956 for deep breaths, 0.323/0.312 for
panting and 0.769/0.764 for seated aeration. All three readouts had
complete feedback on every eligible quiet breath and all 48 quiet
box holds. The delay-compensated line's worst first- and final-second
hold errors were 0.250 and 0.089 mm, compared with 0.237 and 0.101 mm
for the short lead. Worst drift was 0.013 and 0.015 mm, respectively.
During forced overlap, the delay-compensated line still had full output
on only 11.7% of aeration breaths and recent feedback throughout only
8 of 48 box holds. This comparison evaluates a shorter forecast,
with physical sensor-to-screen freshness and wearer validation still open.

On the 24 reserved native pilot trials, freeze both 120 ms lines and
use the original Polar setup and synchronized 50 Hz display grid. The
pilot records have 100 Hz acceleration and a reconstructed receipt
clock. Their delay estimate therefore uses a receipt proxy and nominal
device cadence. The direction check averages three two-sample groups
at this rate. The two lines reached Vernier r = 0.460 without
the delay estimate and 0.458 with it, with phase locking of 0.805 and
0.802. The delay-compensated line's rise and fall gains were 0.582 and
0.583. Both lines passed zero of 12 quiet windows and recovered zero
of 48 uncued pace changes. Vibration-corrected tilt reached r = 0.778
and phase locking of 0.933 on the same trials.

Add a quarter of the difference between the delay-compensated line
and its final-30-ms baseline to the vibration-corrected signal. This
gave Vernier r = 0.776, phase locking of 0.933 and rise/fall gains of
1.007/1.002. It recovered 7 of 48 uncued pace changes versus 5 for
vibration-corrected tilt alone, with 19 of 51 small adjustments in the
right direction for each. Both passed zero of 12 quiet windows. The
published replay retains the vibration-corrected tilt comparator.

### Test a marked setup movement for packet freshness

```powershell
uv run analysis/benchmark_linkage_freshness.py <chamber-2-zip> <circumference-flow-root> <circumference-transfer-root>
```

In the checksummed chamber captures, identify the HCI transmit host time
of the acceleration start request on the same connection as the incoming
data. The first complete notification arrived 0.451 and 29.926 seconds
later in the two quiet runs and 30.106 and 29.927 seconds later in the
two forced-overlap runs. This interval includes startup and transport.
Using the request as the earliest possible sample time would leave an
age bound of about 30 seconds in three runs. Polar documents device
timestamps for acceleration and explicitly excludes H10 clock readback.
[Polar time system](https://github.com/polarofficial/polar-ble-sdk/blob/c1b1036868a0b5a762b2c0711dd55710a7b236ce/documentation/TimeSystemExplained.md) · [H10 API](https://github.com/polarofficial/polar-ble-sdk/blob/c1b1036868a0b5a762b2c0711dd55710a7b236ce/sources/Android/android-communications/library/src/sdk/java/com/polar/sdk/api/PolarBleApi.kt)

For a setup motion identified at a specific device timestamp, supply a
host time that the motion could only have occurred at or after. Advance
this lower bound by the interval between device timestamps, discounted
by 500 parts per million to allow bounded clock drift. The difference
between the output tick and this lower bound is an upper bound on the
age of the newest Polar endpoint. Start checking only after the marked
packet arrives. Show the existing short lead only when it is available
and the bound is at most 750 ms. Require a new mark after a disconnect
or clock reset in physical testing. This replay assumes a single
continuous device clock within the chosen drift bound.

For the timing replay, treat the first delivered endpoint in each modeled
segment as correctly identified, then give its lower bound 50, 150 or
300 ms of uncertainty. Check 39,900 output ticks per condition on constant
input, after a two-second initialization allowance. The simulator knows
which sample times are fresh. Its packet delays are the chamber's measured
relative added delays, with zero at the fastest observed receipt in each
capture. Absolute Bluetooth delay and screen presentation remain unmeasured.

| Timing mark under forced overlap | Fresh updates shown out of 11,994 available | Stale updates shown | Fully recent four-second holds |
|---|---:|---:|---:|
| Current cadence check | 11,984 | 4,956 | 8 of 48 |
| 50 ms bound | 10,569 | 0 | 7 of 48 |
| 150 ms bound | 8,937 | 0 | 3 of 48 |
| 300 ms bound | 6,462 | 0 | 0 of 48 |

With quiet timing, all three bounds retained all 39,900 ticks and all 48
box holds. The worst final-second error was 0.101 mm, identical to the
short lead. Quiet waveform correlation and gains were identical for all
three bounds. Under forced overlap, the 50 ms bound yielded aeration
r = 0.760 at 8.2% complete-breath coverage. The 150 ms bound gave
r = 0.797 at 3.6% coverage. With the 300 ms bound, a single recording
contributed a correlation score and complete-breath coverage was 0.09%.

Add a constant 900 ms backlog to the quiet receipt schedule from startup.
Cadence alone still produced all 39,900 stale updates. All three bounds
blanked them. The cadence-only trace still appeared to settle within
0.109 mm in the final second of every hold. That final-second error would
have scored a consistently delayed trace as a successful hold.

For the physical check, record a timed setup motion on the host's clock,
identify it in the native H10 packets, and verify the lower bound against
an independent bench motion gauge. Check for an ambiguous or missing
marker before scoring. Include both short and delayed receipts and record
the display light edge to measure the remaining presentation delay.
The timing mark changes neither the measured level nor the setup scale.

### Identify a setup timing mark in raw Polar packets

```powershell
uv run analysis/benchmark_polar_timing_marker.py <chamber-2-zip>
uv run analysis/check_polar_timing_marker.py timing.xdf timing-polar.setup.json --clock-tolerance-s 0.005
```

In the bench take, record four contacts at approximately 0, 0.19, 0.60
and 0.86 seconds relative to the first. Use an independently sampled
binary switch that closes at or before movement begins. Record exact
OSC datagrams through the same XDF. Decode their native endpoints and
derive sample offsets from the rate in the Polar setup sidecar. Detect
the start of a 20 ms acceleration change of at least 150 mg.
Require an unbroken train with matching intervals within 25 ms and
consistent impulse direction. The result requires four contact edges
with sample brackets of at most 10 ms and rejects duplicate pattern
matches. A missing Polar packet within the train breaks the match.

Use the contact low-to-high brackets as the earliest possible motion
times. Use the actual packet receipts, minus elapsed sensor time between
the marked sample and its packet endpoint, to bound the latest possible
times. Carry earlier contacts and receipts forward to the last pulse
with a 500 ppm clock-drift allowance and take the intersection. Apply
the measured XDF clock tolerance and any serial contact sampling
allowance. Report the resulting device timestamp, host interval and
packet receipt. Keep both streams running past the three-second matching
window after the last contact before accepting a unique match. A bracket
wider than 50 ms or an inconsistent interval fails qualification. This
depends on the switch closing before the detected acceleration and on the
recorded clocks staying within the specified tolerance.

The original unmarked pilots contributed 7,407 seconds of H10 motion.
They had 151 isolated acceleration changes above threshold and zero
matches to the full pattern. The screen also rejected all 96 added
two-contact or wrong-interval patterns. For positive trials, inject
same-direction triangular pulses 20 ms wide into separate excerpts
from both pilots. Keep original sample order at 100 Hz and repeat
samples for the 200 Hz background model. Apply the actual chamber
receipt variations plus 20 ms of modeled baseline transport delay.

| Simulated profile | Quiet patterns identified | Quiet marks within 50 ms | Forced-overlap marks within 50 ms |
|---|---:|---:|---:|
| 100 Hz and 260 mg | 40/48 | 10/48 | 2/48 |
| 100 Hz and 400 mg | 48/48 | 12/48 | 2/48 |
| 200 Hz and 180 mg | 26/48 | 26/48 | 3/48 |
| 200 Hz and 260 mg | 48/48 | 46/48 | 4/48 |
| 200 Hz and 400 mg | 48/48 | 46/48 | 4/48 |

Generated XDFs verified that the decoded interval contains the known
sample time and that gaps, ambiguous matches and slow receipts fail.
A software serial-to-LSL loopback recorded 396 contact samples at
226 Hz and bounded all four edges within 7.6 ms including the serial
allowance. The pulse recognition results use simulated movement and
do not establish the rate or strength of a physical fixture movement.

### Replay native pilot packets at 10 and 50 output updates per second

```powershell
uv run analysis/benchmark_pilot_packet_updates.py
uv run analysis/benchmark_pilot_packet_updates.py --aligned
```

Keep the recorded 100 Hz H10 acceleration, 36-sample packets and
reconstructed packet end times. Use a nominal 360 ms device-clock
step because the archive does not contain the native PMD endpoint
clock. Replay the four live packet readouts using the same fixed
Polar setup projection and gain as the archive's normal-midpoint
comparison. The archived setup used paced instructions before
tracking. The packet readouts receive only Polar measurements
during tracking. The analysis applies the existing marked-rest
offset before each scored interval.

The local forecasts fit a line over 60, 90, 180 or 360 ms, or a
quadratic over 180 or 360 ms, using samples from the most recent
complete packet. Predict at the output tick and constrain the
added correction to ±0.25 setup spans around its final 30 ms
average. Also add 25% or 50% of the live short prediction's correction
to the existing 10 Hz vibration-corrected trace. Each score uses the
last available output on the shared
10 Hz comparison clock and the same calibrated Vernier reference.
The default sets each output grid half a tick away from the scoring
grid. The aligned run starts both output grids on the scoring grid.
A phase sensitivity check matters because the two clocks can select
different packets on otherwise identical trials.

Score 20 chronologically earlier trials for selection and retain all
24 repeats 5–6 for evaluation. Report paired differences across the
two attempts at each cue, plus quiet-window motion, level error and
pace changes from the later uncued rests. The 120 ms average with
prediction gave r = 0.562 and 0.566 at 10 and 50 Hz, or 0.567 and
0.566 when aligned. Vibration-corrected tilt retained r = 0.7777 and
reached r ≥ 0.90 in 3/24. Adding one quarter of the 50 Hz short
prediction's adjustment gave r = 0.7727 and 3/48 uncued pace changes,
compared with 5/48 for vibration-corrected tilt. Neither passed a
quiet-window motion check.

This is a replay of ordinary
chest-mounted H10 data with a modeled output clock. It does not record
new wearer-directed feedback or label the archived quiet intervals as
breath holds.

### Show each complete packet on the next display frame

Run `python analysis/benchmark_packet_frame_timing.py --optics <standing-archive>`
with the verified standing archive and native pilot CSVs. The same causal
30 ms readout feeds a 60 Hz display in three ways. One runs inference on
an independent 10 Hz timer, one on a 50 Hz timer, and one uses the
latest completed packet at each frame. Start each timer half a period
after the display start. Use only packets available when inference runs,
and show only results available by that frame. Keep the native cadence
and stale-reading rules. No method predicts future height or changes the
fixed setup scale. With uniformly spaced clock phases within one second,
the median scheduling delays after receipt were 50.0, 16.7 and 8.3 ms.
The 95th percentiles were 94.9, 29.1 and 15.8 ms. These values model
scheduling time and assume negligible processing and display scanout.

| Inference clock | Standing r, regular delivery | Standing r, variable delay | Standing depth r, variable delay | Pilot r vs Vernier |
| --- | ---: | ---: | ---: | ---: |
| 10 Hz | 0.854 | 0.802 | 0.691 | 0.494 |
| 50 Hz | 0.874 | 0.833 | 0.723 | 0.499 |
| Next frame | 0.876 | 0.840 | 0.720 | 0.500 |

Standing results use recorded spirometry, 236 matched expirations from
13 reserved participants, and a 200 Hz model of the straight back strap.
Phase locking under variable delay was 0.870, 0.866 and 0.870. Fall gain
was 0.823, 0.851 and 0.829. Peak and trough errors were approximately
0.41 and 0.49 setup spans for all three.

The reversal simulation uses paired 0.48 mm inputs and fixed-length
controls, with the same support motion in both. Require at least 0.24 mm
of correctly signed output for 200 ms. All three methods detected all
444 reversals within one second with regular or variable delivery and
reported zero false responses. Median latency with regular delivery
was 0.750, 0.733 and 0.717 s. With variable delivery it was 0.750 s for
all three. During modeled loss, no method detected any reversals within
one second and next-frame median latency was 1.417 s. All three kept
the last two seconds of the simulated high and low box holds within
0.082 mm of the imposed level, with zero variation in those two seconds.

Pilot inference uses reconstructed receipt times and the original
100 Hz samples. On the 24 reserved trials the existing vibration
correction reached r = 0.778 and PLV = 0.933. Next-frame last-30-ms
tilt reached PLV = 0.843, with rise and fall gains of 0.604 and 0.569.
All three timing variants failed the steadiness check on all 12
recorded quiet Vernier windows. Use measured packet logs and a
photodiode to qualify actual latency. The pilots used live Vernier
feedback, and standing spirometry used an optical simulation of the mount.

### Learn a packet forecast from earlier Polar motion

Run `uv run analysis/benchmark_setup_packet_forecast.py` for the two native
pilot recordings. Use the existing frozen Polar level mapping and the
reconstructed clock. For each calibration example keep two complete packets
of history, the current packet and the next completed packet. Require all
four packets to be inside the initial uncued rest and the three reconstructed
packet intervals to be within 40 ms of 360 ms. This leaves 131 and 108
training examples. Fit the change from the newest 12 mapped samples to
six-sample means ending at offsets of 0, 120, 240 and 360 ms in native
sample order. Use ridge regularization on differences within the current
packet and between recent packets, with no intercept. For the stop-trained
version add one copy of each example with its last 12 samples flattened
at their mean and a zero future change. This fixes the output for any
constant input once it fills the history.

On the original 10 Hz grid, interpolate the learned correction at the
latest packet's age and stop advancing after 360 ms. Limit the added
term to ±0.25 spans while keeping the underlying level uncapped. Compare
both forecast versions, the direct packet level, and the original
vibration correction with and without a quarter of the stop forecast's
adjustment. Use the same preceding-rest offsets and scoring windows as
the earlier pilot comparison. The forecast alone reached r = 0.551 with
stops, while the combined readout reached 0.77768 versus 0.77769 for the
vibration correction. Both passed zero of 12 later low, quiet windows for
steadiness and height. The combined readout followed 20/51 small changes,
compared with 19/51 for the original vibration correction.

With the same fixed level mapping, a separate check fits prediction weights
on the first 120 s of each rest and evaluates the final minute. One-packet
ahead Polar RMSE with the stop-trained forecast changed from 0.062 to 0.063
spans in Pilot 1 and from 0.159 to 0.147 in Pilot 2. Simulation separately
checks noisy entries at different speeds, high and low four-second holds, a
0.12-span level change and release. [Published pilot and simulated-hold results](../docs/polar-tracking/control/index.md#can-polar-learn-to-predict-between-packets)

### Compare relative outward chest movement with strip extension

```powershell
uv run analysis/benchmark_chest_bridge.py "Irregular Breathing.zip" "Breath Hold.zip" --free "Free Breathing.zip" --post "Post Exercise.zip"
```

In the [optical recordings](https://doi.org/10.6084/m9.figshare.c.3258022),
measure the signed distance from the interior marker or marker average to
the plane of the surrounding supports. The raw distance rejects rigid
translation and rotation of the entire footprint. The virtual accelerometer
also sees the orientation of the support plane relative to gravity. Feed
the measured distance through the same 15 mm drum, 30° axle, 1 mg rounding,
120 ms averaging and 0.25 s smoother as the comparison strips. The default
simulated packet interval is 360 ms. The 100 ms sensitivity check averages
the latest 100 ms, using the samples in that packet.

Compare 100 layouts across five footprints, five support geometries, two
lever ratios and both mechanical directions. Prioritize setup coverage
across irregular and hold tasks. Then give equal weight to irregular
correlation and a hold score averaging hold correlation with one minus
the hold MAE, with error capped at two spans in the selection score only.
For each held-out irregular wearer, leave both their irregular and hold
recordings out of selection. Separately freeze one layout across the
development recordings for comparison on the other ordinary breath files.

At 360 ms, the jointly selected bridge gave r = 0.519 on four matched
held-out irregular recordings and r = 0.713 on ten ordinary recordings
from four other wearers. The combined strip scored 0.626 and 0.642 on the
same comparisons. Across 12 matched hold windows the bridge had 0.214
spans plateau MAE and release gain 3.006, compared with 0.096 and 1.271
for the combined strip. The bridge's modeled displacement also exceeded
the current bench travel range. These results test unrestrained optical
chest mechanics coupled to a simulated rotor.
[Matched geometry and hold results](../docs/polar-tracking/control/index.md#can-a-mount-read-outward-chest-movement-relative-to-nearby-points)

### Check the optical archive's strain reference

```powershell
uv run analysis/audit_optical_strain_reference.py "Post Exercise.zip" "Irregular Breathing.zip" "Free Breathing.zip"
```

Use the [optical chest archives](https://doi.org/10.6084/m9.figshare.c.3258022).
Review all 61 trials, including the original paper's marked exclusions.
From 30 s onward, use nonoverlapping four-second windows on the 100 Hz
clock. Flag a window if the full strain range is at most 0.002 V and
both vertical marker M2 and the two-strip length have at least 1 mm of
5th–95th percentile travel. This screen compares concurrent measurements
of motion. It flags disagreement for review and leaves the original
scores and sample inclusion in place. It cannot certify reference
quality when few or no windows are flagged.

The low-scoring post-exercise trial 2 had 27 of 38 windows with flat
strain and optical motion. About 79% of adjacent strain samples had the
same value. The three other post-exercise trials used in the linkage
comparison each had under 3% unchanged adjacent strain and zero such
windows. With the setup and 100 ms newest-sample readout from the
two-strip screen, the simulated rotor correlated 0.128 with strain and
0.944 with optical marker M2 on the original scoring clock. The optical
marker and strain correlated 0.114. On a common trimmed sample interval,
allowing retrospective shifts of ±1 s yielded a maximum rotor–strain
r = 0.128. The lowest irregular result from the same wearer also showed
poor marker–strain agreement, despite no flagged four-second windows.

In ordinary breathing, the screen flagged 20 windows in two trials
already excluded by the source authors. A negative flag result leaves
other reference problems possible. Keep the strain scores visible and
use the [known-load Vernier procedure](#check-the-vernier-force-reference-before-scoring-holds)
and independent airflow review in the prospective wearer comparison.

### Test how mount play and relaxation affect wearer control

```powershell
uv run analysis/benchmark_optical_linkage.py "Breath Hold.zip" --irregular "Irregular Breathing.zip" --mechanical-stress
```

Keep the two longitudinal strip positions and the 15 mm in-plane drum
from the placement screen. Simulate 0.25, 0.5 or 1.0 mm of mechanical
play. At a reversal, the drum stays still until the strip takes up that
travel. Also test a separate relaxation model in which 20% of a step in
transmitted travel fades toward a new steady level with a two-second
time constant. These are engineering test inputs. Their values still
need physical measurement. [Backlash model](https://www.mathworks.com/help/simulink/slref/backlash.html) · [Relaxation model](https://ocw.mit.edu/courses/3-11-mechanics-of-materials-fall-1999/d173f95347f59d59dd9b7387ab4303e7_MIT3_11F99_visco.pdf)

The optional correction reconstructs travel from the present measured
angle and its own earlier state. It uses a supplied relaxation fraction
and time constant. The exact-parameter condition gives the correction
the same values used to simulate the mount. A partial correction assumes
10% relaxation. A separate sensitivity check applies a 20% correction
where the mount has no relaxation. Each condition freezes its own
Polar-only scale after setup. Hold comparisons use the same later
intervals with at least 5° of travel in the ideal setup and data across
all modeled conditions.

| Virtual outer strip | Optical r | Entry / release gain | Hold drift error | Irregular strain-belt r / PLV |
| --- | ---: | ---: | ---: | ---: |
| Ideal linkage | 0.976 | 0.93 / 0.89 | 0.031 | 0.471 / 0.623 |
| 0.5 mm play | 0.976 | 1.00 / 0.92 | 0.040 | 0.369 / 0.532 |
| 20% relaxation | 0.950 | 0.82 / 1.05 | 0.046 | 0.545 / 0.661 |
| 20% relaxation with exact correction | 0.976 | 0.93 / 0.89 | 0.031 | 0.469 / 0.623 |
| Both effects with exact relaxation correction | 0.976 | 0.99 / 0.92 | 0.040 | 0.369 / 0.530 |

Hold metrics cover 15 later holds from five wearers. Drift error is
the absolute difference in first-to-last half-second level change, in
setup-span units. The irregular comparison covers five recordings.
On the next strip, modeled relaxation raised irregular correlation
from 0.681 to 0.730 and lowered hold correlation from 0.908 to 0.844
across 17 matched holds. Exact correction restored hold r to 0.908.
Applying the correction to an ideal linkage created motion during
controlled steady inputs.

The small-step simulation compares each reversal with an identical
history whose final level stays fixed. At 0.5 mm of play, a 0.5 mm
reversal produced zero response, a 1 mm reversal preserved 50% of the
movement, and a 2 mm reversal preserved 75%. Those results held with
perfect relaxation correction. The ideal play model preserves a
fraction of `max(0, 1 - play / reversal_size)`. For example, an
engineering check targeting 80% response to a 0.5 mm reversal would
require no more than 0.1 mm of play. A physical gauge can check that
requirement. The small-reversal size and acceptable gain for actual
wearers still need to be established. [Benchmark](benchmark_optical_linkage.py)

### Check a physical expansion-to-tilt mount

Clamp the mount to a fixture so a linear slide can pull its strip. The
[printable bench fixture](../experiment/polar-linkage-bench/README.md)
provides a 15 mm cord drum, a return line and a carrier for the H10.
Use an independent displacement gauge to set and record strip position.
Run the existing [live three-level setup](#live-three-level-polar-calibration)
at three known positions, from short to long. The tracker sees only the
Polar axes. For a first bench run, `--min-anchor-gap-deg 2.5` requires
each adjacent Polar setup gap to reach 2.5°. This is an exploratory minimum
based on the virtual mount's 5° total-span screen. It affects setup only.
Record setup rejections separately from successful trials.

Record raw `Accelerometer` and the generated `PolarControl` stream in
LabRecorder, then preserve the tracker CSV's `.setup.json` beside the
recording. Measure smaller and larger steps in both directions, including
positions below the setup low and above the setup high. Approach the same
mid-position from each direction without overshooting. Include reversals
near the smallest movement the fixture and gauge can reproduce so a
large-step calibration cannot hide lost motion at the start of a reversal.
Allow the chosen settling time plus at least four seconds at each
position. Repeat the sequence after rotating or refitting the fixture,
using the same running tracker and a new condition label. Choose
tolerances using the gauge resolution and clock qualification before
measuring outcomes.

Provide JSON with `drum_radius_mm`, `setup_mm` in low/middle/high order,
and `plateaus`. Each plateau has `start_s` and `end_s` on the corrected
LabRecorder clock, its independently read `position_mm`, and a `condition`
such as `upright`, `side_lean`, or `refit_1`. Keep all test plateaus after
setup. The numerical settings below illustrate the command.

```powershell
uv run analysis/check_polar_linkage.py bench.xdf bench-polar.setup.json positions.json --settle-s 0.75 --clock-tolerance-s 0.005 --repeat-tolerance-mm 0.05
```

The report compares the recorded, unclipped Polar level with the frozen
gauge scale. It gives step gains, final angle versus the ideal drum angle,
level error in millimeters, drift during settled holds, and error on
repeat visits from opposite directions. A gap longer than the configured
`--max-gap-s` prevents scoring that plateau. Compare same-position levels
across conditions to measure sensitivity to mounting and orientation.
This static check qualifies mechanical travel and level retention. Use
concurrent Vernier and airflow in the wearer block to verify waveform
agreement, voluntary movement and breath timing. [Bench scorer](check_polar_linkage.py)

### Score the single-input back strap

Run the [single-input bench program](../experiment/polar-linkage-bench/README.md#run-the-single-input-back-strap-check).
The plan emits a raw strap-side target from a single stage at fixed
reduction. At 2:1, the programmed 0.48 mm reversal corresponds to 0.24 mm
at the carriage before any loss. The 3:2 program expects 0.32 mm and
the 1:1 program expects the full 0.48 mm. Test that reversal going both ways at
the middle and at carriage targets of ±4 mm relative to the middle.
Score both the varied-pace drive and two four-second box cycles.
The generated program has 568 points and 20 marked windows.

`analysis/check_back_strap_bench.py` reads the existing `PolarControl` and
`PolarLinkageTravel` XDF streams. Use the recorded clocks and physical
middle to compute `expected carriage = middle + raw input / reduction`.
The gauge comparison uses `input_a_mm` and `carriage_mm`. `input_b_mm`
may be missing. Convert the Polar level to millimeters using the measured
setup positions for scoring only, then use the last fresh emission at
each gauge sample. Compare nominal, expected, carriage and Polar
reversal magnitudes in that order. Check that the input really reversed
and settled before reporting branch gains. If the H10 misses the hold,
keep the measured upstream result and report the tracking coverage.

For a take with `--short-packet-comparison`, include the comparison stream
in the XDF. The scorer identifies the active mapping from the setup JSON
and checks that its values and original emission ticks match `PolarControl`.
All four readouts must agree on which ticks are missing. The usual report
scores the active mapping. `packet_comparison.alternatives` gives the
same reversal, hold, and waveform measurements for the other three
readouts against the same gauges and frozen setup. In a generated 3:2
recording, an alternate with 75% of the displayed movement scored 75% of
its reversal and held height, with identical carriage measurements.
In a Windows software loopback, the live tracker emitted `polar_packet_short`
as the selected feedback on 208 shared ticks, 16 of them blank. An XDF assembled from
those output streams and a simulated gauge trace scored both four-second
holds for all four readouts. Final-second error stayed below 0.005 mm
and the 1.21-second gap in paired coverage stayed visible in the report.

For the [exact packet comparison](#record-the-exact-osc-acceleration-packets-in-the-xdf),
also record `--record-raw-osc` and retain the matching `.packets.csv`
beside the setup JSON. The same scoring command checks that the original
four readouts, their availability, and receipt times can be reproduced
from the batches actually used at each inference tick. It then scores
the 60 ms, 120 ms, and whole-packet averages when they were absent
from the live comparison. Average XYZ from each confirmed packet,
use the frozen tilt map, and retain the result until another packet
is processed or the last one becomes stale. For a fixed-duration
average, a packet with too few samples leaves that output missing.
The whole-packet average uses the actual number of received samples.
`packet_comparison.exact_replay` gives the audit, packet sizes, and
the finite tick count for each reconstructed average.
`packet_comparison.matched_average_scores` compares the 30 ms, 60 ms,
120 ms, and whole-packet methods on the ticks where all four can
produce a reading. The report still scores the displayed feedback
and each individual alternative on its own coverage. The same
comparison is available in the paired reversal and support tilt scorers.

On a generated 200 Hz, 3:2 loopback fixture the audit reproduced all
1,010 ticks with zero difference. All four averages were finite at
the same 931 ticks. Full packets held 34, 36, or 38 samples, equivalent
to 170–190 ms at 200 Hz. All four matched the simulated high and low
levels within 0.001 mm in the last second of each hold and preserved
the same 1.23 s gap in gauge comparison coverage. The synthetic
rehearsal shows the delay cost of longer averaging when entering a
hold. Use a physical fixed-length control to measure its benefit when
vibration and mechanical play are present.

| Direct readout | Moving waveform RMSE | First-second high hold error, p95 | First-second low hold error, p95 |
| --- | ---: | ---: | ---: |
| 30 ms | 0.038 mm | 0.024 mm | 0.039 mm |
| 60 ms | 0.042 mm | 0.032 mm | 0.047 mm |
| 120 ms | 0.051 mm | 0.048 mm | 0.065 mm |
| Whole packet | 0.059 mm | 0.066 mm | 0.082 mm |

The synthetic XDF loopback reported 0.24 mm expected travel, 0.14 mm
carriage travel and 0.12 mm Polar-equivalent travel for all six reversals.
It separated the injected 0.10 mm mechanical loss from the 0.02 mm
readout loss and qualified all four recorded input and carriage holds.
At 1:1, the same simulated 0.10 mm mechanical loss left 0.38 mm at the
carriage. Both results come from generated XDFs.

For the [center-guide hold check](../experiment/polar-linkage-bench/README.md#test-center-guide-movement-during-a-hold),
generate the plan with `--guide-holds`. This adds ten six-second
plateaus and four perturbations of ±2 mm at two fixed anchor separations.
The scorer requires continuous `input_a_mm` coverage through each
perturbation, including the transitions between marked plateaus. It rejects
anchor motion above the quiet tolerance in carriage-equivalent units.
`input_b_mm` confirms the signed guide stroke and return. With the anchor
variation accounted for, the report gives the false carriage and H10
steps, hold ranges, and remaining offsets after return. It keeps an upstream
measurement when H10 coverage is missing.

A generated XDF recovered 0.24 mm of injected false carriage movement and
0.20 mm of H10-equivalent movement for each 2 mm stroke, with the expected
signs and no remaining offset. A second generated XDF rejected a 0.50 mm
anchor slip that occurred between plateaus and recovered before scoring.
The other three guide checks remained usable in that replay.

### Check a strap-play correction on held-out bench movements

Add `--check-strap-play` to the [single-input back strap scorer](#score-the-single-input-back-strap).
The opt-in check uses the two middle-position reversals to estimate
mechanical transmission. It compares the independently measured strap
travel, divided by the installed reduction, with the drum carriage on
the same gauge clock. It fits the play radius from 0.005 to 0.500 mm at
0.005 mm intervals and fits the direct fraction from 0.25 to 1.00 by
least squares. The first large approach initializes the remembered
height. The unchanged and fitted carriage errors are reported in
`strap_play.fit` along with the time range used.

A fit requires complete gauge coverage through the transitions and a
decrease in carriage RMSE greater than the measured repeat tolerance.
Cases at the highest radius, at the lowest direct fraction, or within
repeatability return a fit status without an applied correction. When the
loss is resolved, freeze the parameters. Replay the inverse on the
selected Polar readout alone, restarting its memory after a dropout.
The `strap_play.held_out` report scores the high and low reversals, varying
depth and pace, and box holds against the measured upstream strap
position. Compare `overall_gain`, `polar_mm`, `polar_range_mm`, and the
`overall` waveform scores with the original rows. This bench check uses
the gauges for equipment calibration and scoring. The causal correction
uses Polar alone.

In a generated 3:2 XDF with 0.10 mm play radius and 55% direct motion,
the fit recovered both settings. The held-out 0.32 mm carriage-equivalent
reversals went from 0.230 to 0.320 mm in both directions. All four box
holds kept a fixed level and their 0.045 mm height errors dropped below
0.001 mm. Changing the reserved carriage readings left the fit and the
corrected Polar steps identical. A direct linkage with noisy Polar
readings stayed within repeatability, and a calibration gauge dropout
made the fit unavailable. The measurements in these checks are generated.

### Compare two Polars at the same sample time

Run `python analysis/benchmark_paired_support.py --optics <standing-archive>`.
Model one H10 on the sensing drum and one on its support, with parallel
axles. The support rotates both units together and the strap rotates only
the drum unit. Use the same 3:2 drive with 0.10 mm of modeled play.
Quantize each simulated acceleration axis to whole mg. Use 200 Hz,
36-sample packets with three relative capture phases and independent
arrival delay patterns.
The recorded support motion comes from optical torso markers. The two
H10 streams, including their delivery and relative clock errors, are
simulations. [Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3)

Compare a single sensor with full or quarter support tilt transfer,
subtraction of the two latest 30 ms angle windows, and subtraction of
the newest 30 ms window captured at the same time and received on both
channels. The short forecast uses the latest two support values 60 ms
apart to advance the support angle by at most 100 ms. When the newer
drum window is further ahead or the prior support value is missing,
it uses the latest matched result. Test an uncorrected 30 ms clock
offset and a 1% residual sample-clock mismatch separately. Keep the
50 Hz display clock and stop using stale measurements 0.75 s after
capture. There is no automatic switch to single-sensor feedback on loss.

| Readout under uneven packet delivery | Accurate and steady four-second holds | 0.48 mm reversals within one second | Standing waveform r | Standing phase locking |
| --- | ---: | ---: | ---: | ---: |
| One sensor, full tilt transfer | 401 / 446 | 400 / 444 | 0.842 | 0.872 |
| One sensor, quarter tilt transfer | 446 / 446 | 444 / 444 | 0.842 | 0.872 |
| Two sensors, subtract latest | 446 / 446 | 438 / 444 | 0.843 | 0.860 |
| Two sensors, same capture time | 446 / 446 | 444 / 444 | 0.809 | 0.826 |
| Two sensors, match or short forecast | 444 / 446 | 434 / 444 | 0.811 | 0.825 |
| Two sensors, 30 ms clock offset | 446 / 446 | 443 / 444 | 0.798 | 0.871 |
| Two sensors, 1% clock mismatch | 446 / 446 | 416 / 444 | 0.671 | 0.859 |

Score 235 matched expirations from 13 participants reserved from axle
selection. A matched two-sensor reading gave peak and trough errors of
0.444 and 0.459 setup spans versus 0.411 and 0.494 for the single
quarter-transfer design. With regular delivery, their correlation was
0.874 and 0.878. The hold test required complete display coverage, mean
absolute height error and 5th–95th percentile width within 0.10 setup
spans. Matching sample times reduced median width from 0.025 to 0.003
spans, versus 0.006 for one sensor with quarter tilt transfer. There
were 11 false settled steps at full tilt transfer, versus zero for all
other readouts in the matched fixed-length controls. Under uneven
delivery the matched readout took a median 0.80 s to respond, versus
0.76 s for the single sensor with quarter tilt transfer. When only
support packets were lost, none of the matched reversals appeared
within a second. Median response was 1.38 s, and the output was
available for 70% of the first two seconds. Both box hold levels
settled within 0.069 mm in the last two seconds once delivery resumed.

Matching requires a shared time mapping established before use and
checked throughout the take. Polar describes device-local sample
timestamps. The nominal sample rate and a common epoch alone give no
measured bound on synchronization between two straps. A bench recording
should first lock the drum, move both sensors together and compare
residual angle with an independent support-angle gauge. Then unlock the
drum and run the paired reversal and hold program with carriage travel
recorded independently. [Polar timestamp documentation](https://github.com/polarofficial/polar-ble-sdk/blob/master/documentation/TimeSystemExplained.md)

### Align two Polar accelerometers using locked poses

Run `python analysis/benchmark_paired_rotor_geometry.py --optics <standing-archive>`.
Keep the drum at the middle mark and record both accelerometers at three
static orientations. Estimate the proper rotation from support to drum
coordinates with the Kabsch fit. Reject poses with too little change in
gravity direction or a residual over 2°. A separate three-mark drum setup at
−4, 0 and +4 mm gives the rotation plane and the fixed signed scales. Neither
setup uses the Vernier belt. [Rotation fit](https://doi.org/10.1107/S0567739476001873)

Take the relative angle between the two acceleration vectors projected into
the drum plane. Use the newest shared 30 ms window with both packets received.
The relative reading removes acceleration shared by the two sensors in this
model. A reading requires at least 200 mg in the plane on both sensors. The
last valid reading can appear until 0.75 s after capture. The fixed slopes
continue past the setup marks without amplitude clipping or a decay term,
within the physical range and the signed angle's half-turn limit.

The wide-travel bench model uses four-second holds at ±20 mm, 0.48 mm
reversals, tilt in two directions and shared acceleration up to 65 mg along
one axis. The support sensor has a 20° mounting difference that is invisible
in the neutral pose. Simulate 200 Hz, whole-mg samples and uneven delivery of
36-sample packets. Hold error is the 95th percentile of absolute drum travel
error across both settled endpoints. The reversal figure is the smallest
directional change recovered across the test.

| Readout under shared motion | Hold error (mm) | Minimum reversal (mm) |
| --- | ---: | ---: |
| One sensor, full tilt transfer | 3.357 | −1.383 |
| One sensor, quarter tilt transfer | 0.857 | 0.008 |
| Pair, nominal axes | 6.082 | −4.703 |
| Pair, registered axes | 0.035 | 0.481 |
| Pair, registered axes with 30 ms clock offset | 0.122 | 0.352 |

For the registered pair, adding 30 mg to the rotor alone increased hold error
from 0.035 mm to 0.242 mm. Pointing almost along the shaft blanked the signal
after the last valid window expired. A support-only packet gap led to 26 blank
display ticks at 50 Hz. The drum profiles are imposed motion. They do not
measure a wearer responding to feedback.

Score 39 reserved standing trials from 13 participants with optical
back-marker geometry and recorded spirometry. Use the axle chosen on eight
earlier participants. Both simulated devices are driven by the same measured
support orientation, with a 3:2 drive and 0.10 mm of modeled play. Score 236
expirations; there is no device-to-device clock measurement in this archive.
[Standing recordings](https://doi.org/10.17866/rd.salford.32587968.v3)

| Uneven packet delivery | Waveform r | PLV | Depth r | Peak and trough error (setup spans) |
| --- | ---: | ---: | ---: | ---: |
| One sensor, quarter tilt transfer | 0.842 | 0.872 | 0.720 | 0.418 / 0.504 |
| Pair, nominal axes | 0.806 | 0.801 | 0.710 | 0.454 / 0.413 |
| Pair, registered axes | 0.804 | 0.797 | 0.716 | 0.447 / 0.459 |
| Pair, registered axes with 30 ms clock offset | 0.798 | 0.871 | 0.715 | 0.445 / 0.465 |

Under regular delivery, waveform r was 0.878 for the single sensor with
quarter tilt transfer and 0.874 for the registered pair. Check mechanical
isolation on the single-sensor fixture first. A paired bench comparison would
need independent drum travel and a measured clock mapping between the H10s.
Live Vernier agreement and voluntary control still require paired wearer data.

### Check fixed accelerometer offsets in the paired setup

```powershell
python analysis/benchmark_paired_sensor_bias.py --optics <standing-archive> --chamber <chamber-2-zip>
```

A fixed XYZ offset is an additive sensor error that stays in the sensor's
own axes as the mount turns. Simulate offsets of `[15, -10, 8]` mg on the
drum and `[-9, 9, -11]` mg on the support. These are imposed values. Use
rounded milligravity readings for the setup and the 200 Hz packets.
Compare the three-pose rotation fit with six widely spread locked poses.
On the same six poses, compare subtracting the mean with fitting each
sensor's XYZ offset as the center of the stationary gravity sphere.
Fit the signed drum scale and the support rotation after subtracting the
chosen offsets. Preserve the same offsets throughout each replay.

Evaluate twelve separate locked poses and six packet replays that each
contain an imposed high and low four-second hold. Use the same aligned
packet boundaries and quiet-radio traces for every calibration. The
standing comparison uses the same 236 expirations from 39 reserved
trials with recorded spirometry.

| Setup | Maximum locked error (mm) | Settled hold error p95 (mm) | Standing waveform r | Phase locking | Depth r |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three poses | 0.593 | 0.216 | 0.865 | 0.868 | 0.768 |
| Six poses | 0.640 | 0.449 | 0.865 | 0.868 | 0.768 |
| Six poses with mean offsets | 0.014 | 0.119 | 0.865 | 0.868 | 0.767 |
| Six poses with fitted offsets | 0.016 | 0.062 | 0.865 | 0.868 | 0.767 |

With doubled offsets, the three-pose fit accepted the setup and produced
1.203 mm of false movement at a reserved locked pose. The six-pose
rotation fit rejected that case. The fitted offset method preserved the
hold levels in the original stress test and still showed 0.544 mm of
locked error after an imposed 2° change in the support mount. The fitted
and mean offsets both passed the separate locked poses, yet the fitted
offsets better preserved high and low hold heights. Check a physical
fixture at independently measured nonzero positions as well as neutral.
[Stationary IMU calibration study](https://albertopretto.altervista.org/papers/tpm_icra2014.pdf) · [Standing camera and spirometer study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13611248/) · [Published comparison](../docs/polar-tracking/control/index.md#can-sensor-offsets-move-the-polar-trace-during-a-hold)

### Run the sensor offset correction on a paired bench fixture

Use the [paired tracker workflow](#show-clock-aligned-feedback-from-two-polars)
and record a fresh `--rotor-axis-setup` capture with the drum at the low,
middle and high marks. The rotor setup sidecar saves the original XYZ
rows from all three windows. With the drum locked at the middle mark,
use at least six stationary orientations of the assembled fixture that
spread gravity across all three axes. Put the paired XYZ medians in
`rotor_locked_mg` and `support_locked_mg` in `locked-poses.json`, using
the same order and the same settled windows for both sensors.

```powershell
python analysis/run_paired_polar.py rotor.setup.json support.setup.json clock.json locked-poses.json --csv paired-offset.csv --fit-sensor-offsets --start-on-enter
python analysis/polar_control_display.py --source-id paired-offset --csv paired-offset-display.csv
```

The optional mode estimates each device's fixed XYZ offset from the
locked poses. It applies the offsets to the rotor marks and the locked
poses before fitting the level scale and support rotation. Live packets
use the frozen offsets before time-matched averaging. The paired setup
saves the original inputs and fitted offsets. Preserve the setup, XDF
and two packet inference logs with the private session files. The
[paired XDF audit](#audit-paired-polar-feedback-against-vernier) refits
the offsets and verifies the scale, rotation and emitted ticks. Use a
new run and compare the ordinary paired setup on the same gauge profile.

In Windows OSC-to-LSL loopbacks, the three marked captures preserved
their original XYZ medians. Injected offsets were recovered. The live
output stayed within 0.001 setup spans of both imposed heights, 1.8 and
−0.7, for four seconds each. It blanked during support loss and recovered
when matched packets resumed. The generated XDF reproduced all 688
emitted ticks exactly. Use a displacement gauge and separate reserved
orientations to qualify the assembled fixture and recheck a remount.
[Published live check](../docs/polar-tracking/control/index.md#can-the-live-paired-tracker-correct-sensor-offsets)

### Check the live paired tracker against a displacement gauge

Run the [paired back strap bench workflow](../experiment/polar-linkage-bench/README.md#score-the-paired-back-strap-using-the-same-gauge-program).
Record `PolarLinkageTravel`, the selected `PolarControl`, both raw
Polar acceleration outlets and the study markers in one XDF. Preserve
the paired sidecar and its two packet inference logs. Use the same
independent gauge setup, measured marks and bench plan before and after
a planned refit. Convert Polar levels to millimeters only during scoring.

```powershell
python analysis/check_back_strap_bench.py paired-bench.xdf paired-offset.setup.json back-windows.json --travel-source-id back-gauges --settle-s 0.5 --clock-tolerance-s 0.005 --repeat-tolerance-mm 0.01 --quiet-tolerance-mm 0.05
```

The paired audit reproduces the selected feedback from the two raw streams
on the original inference ticks before returning gauge scores. The result
separates expected travel from actual carriage motion and the Polar
reading. `paired_comparison.alternatives` scores both rotor-only readouts.
If the recorded mode used offsets, replay the same packets with an
ordinary paired fit based on the same poses and rotor marks.
`paired_comparison.matched_offset_scores` compares the two paired methods
on ticks where both were available. If the ordinary fit rejects those
poses, the audit records the reason and keeps the measured scores for
the corrected live signal.

Two Windows OSC-to-LSL rehearsals with simulated gauges reproduced 1,128
and 1,129 live updates. The gauge recorded a 0.480 mm input reversal and
0.320 mm of drum travel. The live Polar estimate moved by 0.319 mm. On the shared
ticks, final-second 95th-percentile hold errors were about 0.002 mm
with the offset correction and 0.167–0.231 mm with the ordinary fit.
A separate generated XDF replay matched every emitted tick and still
found an imposed 0.800 mm error against the independent upper hold gauge.
The physical bench and prospective wearer recordings supply the actual
test of voluntary control and Vernier agreement.
[Published gauge comparison](../docs/polar-tracking/control/index.md#can-a-displacement-gauge-check-paired-polar-feedback)

### Qualify the relative clocks of two Polar sensors

Lock the drum to the support so both H10s move together. Send each sensor's
native 100 or 200 Hz ACC OSC to a different UDP port. Run a tracker with
`--record-raw-osc` for each port and use distinct output CSV stems to give
the raw streams distinct source IDs. Record both raw streams and one
`PolarSetupContact` switch in the same XDF. Save both tracker setup JSONs.

Record three sets of four short, same-direction impulses. Use the
[timed contact pattern](#identify-a-setup-timing-mark-in-raw-polar-packets)
at approximately 0, 0.19, 0.60 and 0.86 seconds within each set. Leave at
least four seconds from the last contact of one set to the first of the
next. Use a longer quiet interval between the first two sets to estimate
relative clock rate, and put the third near the end of the intended test
duration. Keep all streams recording for more than three seconds after
the last contact.

```powershell
python analysis/check_paired_polar_clock.py paired-timing.xdf rotor-polar.setup.json support-polar.setup.json --clock-tolerance-s 0.005 --max-skew-s 0.010
```

Choose the recorder clock tolerance and maximum acceptable relative
residual before examining the third set. Contact timing and packet receipt
identify the same four impulses on each device. The native sample times
from the first eight matched impulses fit the offset and relative rate.
The output maps a support sample to seconds from the rotor reference:
`rotor_offset_s + rotor_seconds_per_support_second * (support_ns -
support_reference_ns) / 1e9`. The report gives all four signed residuals
on the third set and checks the maximum absolute residual in each split.
Missing or duplicate matches leave the run unqualified.

In a generated 200 Hz XDF with 375 ppm relative clock drift and a 45 ms
difference in delivery lag, the largest reserved residual was 0.04 ms
after rounding. A 30 ms clock jump before the third set left the fit
unchanged and failed the 10 ms limit. The synthetic events shared a sample
grid, so the small residual measures fit recovery. On hardware, the sample
period alone is 5 ms at 200 Hz, and the two sensors can detect the rising
edge on different samples. Use the result as an observed relative mismatch
at the test events. Absolute transport and screen delay require their own
measurement. Repeat across startup or reconnect when testing clock stability.
[Polar device timestamps](https://github.com/polarofficial/polar-ble-sdk/blob/master/documentation/TimeSystemExplained.md)

### Show clock-aligned feedback from two Polars

Use the development display to compare a drum-mounted Polar with a second
Polar attached to its support. The support measures shared tipping of the
mount. The readout measures how far the drum turned relative to that support,
and converts the angle using the rotor's fixed three-mark scale. The scale
continues beyond the setup marks.

1. Run separate raw OSC trackers and use `--rotor-axis-setup` on the drum
   tracker. Capture the three scale marks with the support held still. Leave
   both raw tracker streams running through clock qualification and feedback.
   Record on the same PC and use the same boot session for both steps.
   [Raw packet tracker](#live-three-level-polar-calibration) · [LSL clock behavior](https://labstreaminglayer.readthedocs.io/info/time_synchronization.html)
2. Record the [three-shared-motion clock check](#qualify-the-relative-clocks-of-two-polar-sensors)
   and save its qualified JSON output as `clock.json`. With the drum locked
   at its middle mark, record three substantially different still poses.
   Use the median XYZ in mg from each device in the same three settled
   windows. Put the three rows per sensor, in pose order, into
   `locked-poses.json` under `rotor_locked_mg` and `support_locked_mg`.
   The [native packet export](#record-the-exact-osc-acceleration-packets-in-the-xdf)
   provides both recorder receipt timestamps and XYZ values.
3. Use a new output stem. Select its LSL source ID explicitly in the display
   and recorder. Save the original raw streams and setup sidecars alongside
   the paired output for the hardware comparison.

```powershell
python analysis/run_paired_polar.py rotor.setup.json support.setup.json clock.json locked-poses.json --csv paired.csv --start-on-enter
python analysis/polar_control_display.py --source-id paired --csv paired-display.csv
python analysis/benchmark_live_paired_motion.py
```

For a wearer take, start LabRecorder with both raw streams and the paired
feedback before pressing Enter in the paired tracker terminal. Keep its
`.rotor.packets.csv` and `.support.packets.csv` files for the
[raw replay and Vernier comparison](#audit-paired-polar-feedback-against-vernier).

Convert the support's native timestamps to the rotor clock. At each 50 Hz
tick, take the newest 30 ms window covered by both streams. Interpolate the
support onto the rotor's sample times inside that window and use only packets
already received. Average each sensor's XYZ over the same times, then use
the signed relative angle after rotating the support axes into the rotor's
coordinates. The conservative capture time uses the first contact's lower
bound, 500 ppm of rotor rate uncertainty, and the specified relative skew
allowance. A reading older than
750 ms or an angle with inadequate in-plane acceleration produces a blank.
A clock reversal ends the run and requires a fresh setup. A clock report
from an earlier raw stream instance is rejected.

In the Windows UDP-to-LSL loopback, the output stayed within **0.001 setup
spans** of both imposed heights, 1.8 and −0.7, over four seconds each while
the modeled support moved. The feedback output blanked during support loss
and recovered after continuous packets resumed.

The separate 52-second model varies the intended depth and pace under
common support motion. The signed correlation and phase scores use the
unshifted output ticks and imposed drum position. Hold RMSE uses the
settled portion of the high and low plateaus.

| Live readout under modeled support motion | Waveform r | Phase locking | Hold RMSE (setup spans) |
| --- | ---: | ---: | ---: |
| Same drum sensor alone | 0.807 | 0.103 | 0.4835 |
| Aligned two-Polar readout | 0.990 | 0.976 | 0.0008 |

Both covered 99.2% of the waveform ticks. Phase coverage was 94.3% for the
pair. The model fixes the clock map from known timing and applies motion
shared by the two devices. The hardware comparison needs the same
independently measured drum travel for both readouts. Use new paired
wearer recordings to assess Vernier agreement and voluntary control.

### Compare paired averaging windows and short timing corrections

```powershell
python analysis/benchmark_paired_live_windows.py --optics <standing-archive>
```

Feed the live matcher quantized 200 Hz packets of 36 samples with staggered
rotor and support boundaries. Use the same registered mount, 3:2 drive
and 0.10 mm of modeled play for every paired setting. Compare 5, 15, 30,
60 and 120 ms of co-timed samples. Also test a fixed 60 or 120 ms lead
added to the 30 ms readout when the two most recent measured changes agree
in direction. The lead uses the smaller absolute velocity and stays fixed
until another shared observation. Choose the paired setting on eight
development participants using the existing six-measure control score
under both delivery schedules. [Standing camera and spirometer dataset](https://salford-repository.worktribe.com/output/5333692/accuracy-of-depth-camera-estimations-of-tidal-volumes)

The table uses uneven delivery on 39 reserved standing trials from 13
participants. Waveform correlation uses common samples, and depth
correlation compares 236 common expirations. The independently aligned
spirometer supplies the standing reference. The hold columns summarize
three imposed profiles at ±20 mm with shared support motion and independent
2 mg RMS noise on each axis. They report the 95th percentile of
settled height error and the smallest recovered 0.48 mm reversal.

| Readout | Waveform r | PLV | Depth r | Hold error (mm) | Minimum reversal (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| One sensor, quarter tilt transfer | 0.844 | 0.866 | 0.727 | 0.897 | 0.081 |
| Pair, 5 ms | 0.814 | 0.752 | 0.710 | 0.102 | 0.480 |
| Pair, 15 ms | 0.811 | 0.752 | 0.718 | 0.077 | 0.476 |
| Pair, 30 ms | 0.807 | 0.797 | 0.716 | 0.061 | 0.475 |
| Pair, 60 ms | 0.796 | 0.891 | 0.709 | 0.050 | 0.476 |
| Pair, 120 ms | 0.766 | 0.904 | 0.718 | 0.040 | 0.484 |
| Pair, 30 ms with 60 ms lead | 0.825 | 0.665 | 0.695 | 0.067 | 0.472 |
| Pair, 30 ms with 120 ms lead | 0.840 | 0.616 | 0.690 | 0.072 | 0.471 |

The development score selected 120 ms. With regular delivery on the
reserved trials, the 60 ms pair reached waveform r = 0.864, depth r =
0.786 and PLV = 0.846. With uneven delivery, its fall gain was 0.839 on the
independently set scale and its peak and trough errors were 0.454 and
0.464 setup spans. Adding 30 mg to the rotor alone increased the 60 ms hold
error to 0.250 mm. That acceleration remains in the relative reading.

For the [live physical comparison](#show-clock-aligned-feedback-from-two-polars),
add `--window-ms 60` to the paired tracker command. The setup JSON records
the effective window in seconds after conversion to whole native samples.
The [paired raw replay](#audit-paired-polar-feedback-against-vernier) uses
that window to verify the recorded feedback. A Windows 60 ms loopback
replayed all 688 feedback ticks exactly, including missing output during
support loss. Compare 30 ms and 60 ms on the same hardware with an
independent displacement gauge, then score against Vernier in a wearer take.

### Compare the paired readout with the same drum Polar alone

The [paired wearer export](#audit-paired-polar-feedback-against-vernier)
reconstructs two drum-only traces during the packet audit. Both use the
same rotor calibration, window duration and original emission ticks:

| Exported source | Samples used |
| --- | --- |
| `rotor_at_shared_time` | Exact rotor samples used for each visible paired value |
| `rotor_latest` | Newest fresh, contiguous rotor window available at the same tick |

The first comparison isolates the angle correction. The second includes
the timing and availability a single drum sensor would have under the
same rigid mounting. The `polar` and `display` traces contain the recorded
pair and its displayed values. The drum-only traces are reconstructed
for evaluation.

The [wearer scorer](#score-a-wearer-directed-recording) reports each trace's
own coverage and scores the three readouts on common Vernier ticks in
`common_rotor_waveforms`. Set `score_cycles` with a `cycles` block for phase
and depth scoring. `cycle_depth` uses each complete Vernier
trough–peak–trough cycle covered by all three values. A gain of 1 matches
the size of the Vernier change, 0.5 reproduces half of it, and negative
gain indicates movement in the opposite direction. Rise and fall gains
are reported separately. The valid cycle count shows how much evidence
survived dropout. Four-second holds and paired box depths remain
available for each trace on the same recorded scale.

```powershell
python analysis/benchmark_live_paired_motion.py
```

In the 52-second imposed-motion scenario, the pair recovered a median
rise gain of **0.873** versus **0.407** for the same rotor samples alone.
Fall gains were **0.830** and **0.859**, respectively. The two readouts
reached signed waveform correlations of **0.990** and **0.805**.
The newest drum-only estimate reached **0.807**. The ground truth was
imposed drum motion. A separate generated waveform reproduced half of
each breath's depth while retaining **r = 1.00**. The depth score
reported 0.50 gain and excluded a cycle with missing output.

Run `python analysis/benchmark_paired_live_windows.py --optics <standing-archive>`
for the recorded-motion comparison. The table uses 39 reserved standing
trials from 13 participants with simulated 200 Hz Polar packets, uneven
delivery and a 30 ms window. The standing reference is recorded
spirometry. The hold column comes from the separate imposed-motion
simulation with shared tipping and 2 mg of sensor noise.

| Readout | Standing waveform r | Phase locking | Depth r | Simulated hold error (mm, p95) |
| --- | ---: | ---: | ---: | ---: |
| Pair | 0.807 | 0.797 | 0.716 | 0.061 |
| Drum alone, same sample times | 0.812 | 0.806 | 0.705 | 3.487 |
| Drum alone, newest samples | 0.842 | 0.872 | 0.719 | 3.487 |

With regular delivery, waveform r was 0.874 for the pair and 0.873
for the newest drum-only estimate. The simulated tipping comparison
recovered a 0.475 mm adjustment with the pair and reversed the smallest
adjustment in the drum-only readouts. Use the same-trial export to compare
these effects on a wearer with Vernier and independent airflow.
[Standing camera and spirometer dataset](https://salford-repository.worktribe.com/output/5333692/accuracy-of-depth-camera-estimations-of-tidal-volumes)

### Test predictions for a late support packet

```powershell
python analysis/benchmark_paired_support_prediction.py --optics <standing-archive>
```

The paired readout normally waits for a 30 ms window covered by both
devices. To test a shorter wait, take the newest received rotor window
and estimate the support only for the part of that window whose support
samples have yet to arrive. Compare holding the last 10 ms mean with a
linear fit to the last 60 ms of support data. Test maximum gaps of 50
and 100 ms. A checked version picks the forecast with smaller error on
the latest available support samples using data from 60 ms earlier.
It advances the readout when that error is within 0.05 setup spans.
An additional check requires the advanced height to be within 0.05
spans of the measured pair. Each version falls back to the co-timed
readout when its forecast is unavailable. The rotor measurement and
three-mark scale are the same in all cases.

The bench includes imposed ±20 mm holds while the support tips. For a
stress case, tip the rotor and support together by 10° over 80 ms at
three points in the high hold. Cross those times with three packet phases.
Take the largest held-height error across all nine replays. The matched
readout's maximum error was **0.086 mm**. The unchecked 100 ms linear
forecast reached **2.493 mm**. The recent-error check reduced it to
**0.267 mm**. The additional height check gave the same maximum in
this test. During a separate interruption of the support stream,
all paired variants blanked when the retained measurements expired.

On 39 reserved standing trials from 13 participants with simulated
uneven delivery, the 100 ms linear option moved waveform agreement
from **r = 0.804 to 0.811** against recorded spirometry. The depth
correlation went from 0.716 to 0.704. The recent-error check reached
r = 0.810 and phase locking of 0.828. Adding the height check increased
phase locking to 0.859 and gave r = 0.804. The matched readout's phase
locking was 0.797. With regular delivery, checked prediction and
matching both reached r = 0.874. Use the measured-pair readout for
the physical hold comparison and score it against Vernier on a new
wearer take. [Standing camera and spirometer dataset](https://salford-repository.worktribe.com/output/5333692/accuracy-of-depth-camera-estimations-of-tidal-volumes)

Synchronous acquisition is also used in published differential
accelerometer hardware for respiratory measurements.
[Differential accelerometer study](https://www.mdpi.com/1424-8220/22/24/9953)

### Compare aligned and staggered Polar packet boundaries

```powershell
python analysis/benchmark_paired_packet_phase.py --optics <standing-archive> --chamber <chamber-2-zip>
```

Keep the 200 Hz, 36-sample model and the live 30 ms shared window. Shift
the support packet boundaries by 0, 45, 90 or 135 ms in the same aligned
sample clock. Use both orderings of the two quiet H10 traces and both
orderings of the two forced Wi-Fi overlap traces. Replay the measured
additional delays and missing slots through the live packet tracker. The
chamber recordings are separate runs. Sample age uses the simulated
capture clock and the measured added delay above each capture's fastest
receipt. The minimum radio delay and screen delay require their own
measurement. [Chamber data and extraction](#replay-measured-h10-packet-delays)

| Offset | Quiet median / p95 sample age (ms) | Standing waveform r | Phase locking | Depth r |
| --- | ---: | ---: | ---: | ---: |
| 0 ms | 135 / 216 | 0.865 | 0.868 | 0.767 |
| 45 ms | 169 / 223 | 0.851 | 0.810 | 0.753 |
| 90 ms | 169 / 224 | 0.843 | 0.752 | 0.745 |
| 135 ms | 168 / 220 | 0.846 | 0.827 | 0.726 |

Age is pooled over simulated four-second holds. Standing scores compare
the simulated Polar readouts with recorded spirometry across 39
reserved trials from 13 participants and 235 expirations. Every quiet
offset gave 12 of 12 complete imposed holds, with settled p95 error
between 0.061 and 0.062 mm. Under forced overlap, no offset completed
a hold and only about 39–40% of hold ticks carried feedback.
[Standing camera and spirometer dataset](https://salford-repository.worktribe.com/output/5333692/accuracy-of-depth-camera-estimations-of-tidal-volumes)

The [paired clock-check report](#qualify-the-relative-clocks-of-two-polar-sensors)
now gives each stream's median packet period and the median and p95
distance to the nearest support packet boundary on the calibrated clock.
It also reports the first and last quarter separately. This diagnoses the
packet schedules after timestamp alignment. As a sensitivity calculation,
using the smallest and largest device-time cadences from the archive as
fixed physical cadences would separate two initially aligned packet
streams by 45 ms after about 65 seconds. Measure phase over the intended
session length on the two physical sensors.
[Polar device timestamps](https://github.com/polarofficial/polar-ble-sdk/blob/master/documentation/TimeSystemExplained.md)

### Check a short lead from paired samples that already arrived

```powershell
python analysis/benchmark_paired_local_trend.py --optics <standing-archive> --chamber <chamber-2-zip>
```

Keep the live 30 ms paired estimate as the base. Divide the most recent
90 ms of continuous, co-timed samples into three 30 ms windows and
compute one measured level per window. If both changes have the same
sign, subtract 0.008 setup spans from the smaller change magnitude,
floor the remaining magnitude at zero and divide by 30 ms. Apply a
fixed lead of 40, 80 or 120 ms using that slope. Also test 80 ms with
a margin of 0.002 setup spans. The lead repeats the measured level when
either earlier window is missing or the slope is zero. It stays fixed
between paired observations and inherits the measured trace's dropouts.
The fixed setup map still extrapolates beyond its high and low marks.

Keep the straight 3:2 path, shared orientation and quiet chamber traces
the same for every method. Compare aligned packet boundaries and 90 ms
separation. Rank the methods on eight development participants using
the existing six-metric summary across both packet offsets. It selected
the measured trace. Score on common samples from 39 reserved standing
trials and 236 expirations from 13 participants with recorded spirometry.

| Method | Aligned waveform r | Aligned phase locking | Aligned depth r | Aligned fall gain | Staggered waveform r | Staggered phase locking |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Measured | 0.865 | 0.868 | 0.767 | 0.896 | 0.842 | 0.752 |
| 40 ms lead | 0.872 | 0.812 | 0.752 | 0.896 | 0.849 | 0.727 |
| 80 ms lead | 0.872 | 0.744 | 0.728 | 0.896 | 0.852 | 0.615 |
| 120 ms lead | 0.864 | 0.690 | 0.726 | 0.896 | 0.837 | 0.486 |
| 80 ms lead, lower margin | 0.865 | 0.744 | 0.724 | 0.886 | 0.842 | 0.467 |

With aligned packets, the 40 ms lead increased median trough error from
0.484 to 0.503 setup spans. The 80 ms lead with the lower margin raised
it to 0.535. All methods use independent initial scaling of spirometry
and simulated travel for the level and gain comparisons.

All methods kept all twelve simulated four-second holds in each quiet
motion scenario, including when a 10° shared tip occurred during the
upper hold. The worst level error during the settled portion was about
0.079 mm for the measured trace and the original margin. The lower
margin increased it to 0.093 mm. For an imposed 0.48 mm reversal over
half a second, all methods first detected 0.24 mm after a median of
430 ms from the command onset. This includes the ramp, measurement and
packet timing. Use the measured trace for the next physical comparison.
[Standing camera and spirometer study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13611248/) · [Published comparison](../docs/polar-tracking/control/index.md#does-a-short-lead-from-paired-samples-improve-feedback)

### Compare back strap paths with paired Polar timing

```powershell
python analysis/benchmark_paired_back_routes.py --optics <standing-archive> --chamber <chamber-2-zip>
```

Compare a straight two-anchor span, a strap that follows a middle guide,
a path that contacts the middle marker only when it projects outward,
and a guide raised 10 mm. Use the same 3:2 drive, 0.10 mm of modeled play,
20° support-axis offset, and live 30 ms paired readout. Use the quiet H10
packet captures with aligned endpoints or a 90 ms separation. Use the
development participants to choose the axle and each route's first
20 seconds to set its own modeled scale. Spirometry supplies an
independent scoring scale and reference. Score zero-shift agreement on
the same finite samples and 236 complete expirations across 39 reserved
trials from 13 people.

| Back path | Aligned waveform r | Aligned phase locking | Aligned depth r | Aligned fall gain | Aligned peak / trough error (setup spans) | Staggered waveform r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Straight | 0.865 | 0.868 | 0.767 | 0.896 | 0.404 / 0.484 | 0.842 |
| Middle guide | 0.857 | 0.852 | 0.782 | 0.884 | 0.456 / 0.490 | 0.840 |
| Outward contact | 0.865 | 0.868 | 0.767 | 0.890 | 0.404 / 0.484 | 0.842 |
| Raised guide | 0.869 | 0.857 | 0.789 | 0.866 | 0.400 / 0.469 | 0.848 |

Each aligned route reached waveform r ≥ 0.90 in three of 13 wearers.
Fall gain compares the expiratory drop with spirometry on their
independent setup scales. The four unprocessed optical lengths reached
waveform r from 0.883 to 0.886 on this matched set.

For the guide-movement challenge, take a 211 mm span and 2 mm guide gap
from the rounded medians in the earlier back-path comparison. Impose
four-second holds at +30 and −30 mm of anchor travel around neutral with
shared support motion. Move the guide alone 2 mm outward halfway through
each hold. Compare the final second with an identical replay with no
guide movement. The straight path showed zero false step. The ordinary
guide and contact path showed 0.108 mm on the upper hold and zero on
the lower hold. The raised guide showed 0.432 and 0.420 mm, respectively.
All routes kept feedback throughout both holds and registered the next
0.72 mm command as a 0.577–0.714 mm movement toward neutral. These
figures describe imposed motion with modeled play and one ordering of the
quiet radio traces. The raised guide's small gain in waveform correlation
came with lower normalized fall gain and more false movement during the
holds. Use the straight span as the first physical comparison.
[Standing camera and spirometer study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13611248/) · [Dataset version 3 file manifest](https://api.figshare.com/v2/articles/32587968/versions/3) · [Earlier back-path comparison](../docs/polar-tracking/control/index.md#would-a-straight-span-between-two-back-anchors-work) · [Published comparison](../docs/polar-tracking/control/index.md#does-a-middle-guide-help-the-paired-back-strap)

### Check a gravity-weighted support under cord load

Run `python analysis/benchmark_weighted_support.py --optics <standing-archive>`.
Put the sensing drum on a separate pivot around the front-to-back axis.
The model uses a 75 g assembly, a center of mass 25 mm below the pivot
and a 37 mm radius of gyration. Gravity supplies the restoring torque.
Model the spring attached to the chassis as 8% of the total restoring
stiffness, with damping ratios of 0.20, 0.50 and 0.85. The spring and
damper react to chassis-relative displacement and speed. For lateral
acceleration, shift the apparent vertical for both pendulum and H10.
Initialize each recorded segment at its modeled equilibrium. Include
0.10 mm of drum play and the 3:2 drive. Read 200 Hz, whole-mg samples
in 36-sample packets and show their final 30 ms at 50 Hz. The equations
assume small pivot angles and ideal cord geometry. Actual friction,
wearable mounting, torque, and translational acceleration still require
measurement. [Pendulum dynamics](https://openstax.org/books/university-physics-volume-1/pages/15-4-pendulums) · [Pendulum translation and tilt](https://dcc.ligo-wa.caltech.edu/public/0072/P050030/000/P050030-00.pdf#page=83)

Without added load the three pivot models passed all 446 four-second
holds and all 444 small reversals within one second. The rigid support
passed 401 holds and 400 reversals within one second. With the lightest
damping, waveform r and phase locking were 0.842 and 0.872 with uneven
delivery. The scores were 0.842 and 0.872 for the single-sensor reference
model with quarter tilt transfer. Score 236 matched expirations across
13 reserved participants against recorded spirometry. The pivot,
accelerometer signals and packet delivery are modeled.

Add an opposing torque during each 0.48 mm reversal and apply the same
torque during its matched fixed-length control. The lightest damping
model gave these results under the same recorded tilt and uneven delivery.

| Opposing torque | Correct settled steps | Correct responses within one second | False settled steps |
| --- | ---: | ---: | ---: |
| 0.025 mN·m | 444 / 444 | 444 / 444 | 0 / 444 |
| 0.050 mN·m | 443 / 444 | 440 / 444 | 0 / 444 |
| 0.100 mN·m | 14 / 444 | 12 / 444 | 0 / 444 |

A static calculation alone would allow about 0.213 mN·m before the
apparent level shifts by 0.24 mm. The small reversal test is more
sensitive. For example, with fixed chassis angle a 0.10 mN·m load
opposing a reversal left a minimum step of 0.225 mm. The same load on
the fixed-length control produced at most 0.1125 mm. A lateral acceleration
of 0.015 g at 0.8 Hz caused up to 0.167 mm of transient error with light
damping. These loads are test inputs, with no measured equivalent in the
pilots. The [bench load check](../experiment/polar-linkage-bench/README.md#check-cord-load-on-a-weighted-pivot)
specifies how to apply the modeled torque with the drum position measured
independently.

### Replay measured sideways motion through the weighted pivot

Run `python analysis/benchmark_weighted_translation.py --optics <standing-archive>`.
Keep the front-to-back axle selected in the earlier eight-person development
screen. Estimate the translation of the midpoint between the two strap anchors
on a 50 Hz grid. Differentiate its three coordinates twice with a centered
cubic Savitzky–Golay filter, then project onto the sideways direction of the
measured back frame. Use 25 samples and repeat with 41. The two estimates have
95th-percentile absolute sideways accelerations of 0.00217 g and 0.00121 g.
The smoothing is offline because it reconstructs the motion imposed on the
simulation. The simulated readout still uses only completed Polar packets.
[Standing movement and spirometry](https://doi.org/10.17866/rd.salford.32587968.v3)

Apply the estimated acceleration to apparent gravity at both the pivot and
the H10. The simulation treats the sensor and pivot as close together and
neglects the sensor's acceleration around the pivot. Use the same positions,
timestamps, and eligible intervals for roll-only and translation cases. Test
the same 0.48 mm reversal and the fixed-length control in each motion block.
A hold passes when the mean absolute position error and the 5th–95th
percentile movement are each at most 0.10 setup spans. Translation was
estimated from ordinary standing recordings. The archived participants did
not perform the imposed holds or reversals. The model omits changing cord load.

| Support and motion | Four-second holds | Reversals within 1 s | False steps within 1 s | Waveform r |
| --- | ---: | ---: | ---: | ---: |
| Rigid, roll only | 401 / 446 | 400 / 444 | 2 / 444 | 0.842 |
| Rigid, with translation | 398 / 446 | 400 / 444 | 14 / 444 | 0.842 |
| Light pivot, roll only | 446 / 446 | 444 / 444 | 0 / 444 | 0.842 |
| Light pivot, with translation | 445 / 446 | 441 / 444 | 0 / 444 | 0.842 |
| Light pivot, longer smoothing | 446 / 446 | 444 / 444 | 0 / 444 | 0.842 |
| Medium pivot, with translation | 444 / 446 | 436 / 444 | 0 / 444 | 0.842 |
| Strong pivot, with translation | 445 / 446 | 426 / 444 | 0 / 444 | 0.842 |

Compare 39 later recordings and 235 matched expirations from 13 reserved
participants against spirometry. With the lightly damped pivot and shorter
derivative window, depth r was 0.719, fall gain was 0.817, phase locking was
0.872, and peak and trough mean absolute errors were 0.408 and 0.490 setup
spans. The translation changed waveform r by less than 0.001. The 14 early
false steps with rigid support still matter because the wearer could see a
movement during a fixed-level hold. Qualify the light damping on a real
fixture with an independent translation measurement before any wearer claim.
[Moving-base bench check](../experiment/polar-linkage-bench/README.md#check-sideways-translation-with-fixed-strap-length)

### Combine sideways motion and opposing cord pull

Run `python analysis/benchmark_weighted_translation.py --optics <standing-archive> --cord-load`.
Apply the measured roll and estimated acceleration from the preceding test
to the free carrier. Ramp an opposing cord torque over the same 0.5 s as the
0.48 mm reversal and maintain the torque for the rest of the hold. Apply
the exact same pull in its paired fixed-length control. The torque is imposed
in the model. The recordings contain no cord-force measurements.

Compare a center of mass 25 mm and 50 mm below the pivot at the same 75 g
total moving mass and damping ratio of 0.20. Keep the chassis spring stiffness
fixed. Increase the restoring torque from gravity with the center-of-mass
distance and increase the pivot inertia using the parallel-axis theorem,
with fixed inertia about the center of mass. This models alternative
assemblies. A real weight placement can also change intrinsic inertia and
damping. [Physical pendulum calculation](https://openstax.org/books/university-physics-volume-1/pages/15-4-pendulums)

A pair requires continuous coverage on both readouts from one second before
the command through the four-second hold. The reversal must show at least
0.24 mm in the correct direction for 0.20 s by one second and retain at least
0.24 mm in the median of the final second. The control must show zero false
steps by the same duration threshold throughout the hold, and its final
median must remain below 0.24 mm in either direction. Score six pairs per
block at low, middle, and high positions with both movement directions.
The 74 blocks come from 13 reserved participants in the standing archive.

| Opposing torque | 25 mm, 25 samples | 50 mm, 25 samples | 25 mm, 41 samples | 50 mm, 41 samples |
| --- | ---: | ---: | ---: | ---: |
| 0 mN·m | 435 / 444 | 431 / 444 | 444 / 444 | 444 / 444 |
| 0.025 mN·m | 400 / 444 | 419 / 444 | 444 / 444 | 444 / 444 |
| 0.050 mN·m | 317 / 444 | 390 / 444 | 429 / 444 | 444 / 444 |
| 0.075 mN·m | 150 / 444 | 340 / 444 | 200 / 444 | 437 / 444 |
| 0.100 mN·m | 17 / 444 | 277 / 444 | 0 / 444 | 410 / 444 |

With the shorter derivative and 0.050 mN·m, the minimum retained step
increased from 0.192 to 0.242 mm. Six controls showed a false step later
in the hold at both distances, even though no control showed one in the
first second. The longer optical derivative yielded fewer false steps,
so qualify both hold and reversal response with independent motion and force
measurements on the fixture. The longer offset left the unloaded standing
waveform at r = 0.842 and phase locking 0.872 against spirometry. The waveform
comparison used the shorter derivative and the same 39 standing trials.
[Bench procedure](../experiment/polar-linkage-bench/README.md#check-sideways-translation-with-fixed-strap-length)

With the 50 mm geometry, screen damping ratios 0.10, 0.20, 0.35, and 0.50
on eight development participants. Choose the ratio with the most passing
pairs in its weakest condition across both derivative windows and the 0 and
0.050 mN·m loads. The weakest-condition counts were 185, 202, 209, and 211
of 228, respectively. On the reserved participants, the selected 0.50 ratio
raised the shorter-window loaded score from 390 to 403 of 444 and reduced
false controls from six to one. The unloaded score went from 431 to 426.
With the longer window, the loaded score went from 444 to 437 and the
unloaded score stayed at 444. Use both damping levels in the moving-base
bench comparison because the benefit depends on the motion profile. Without
added load, the selected damping still gave r = 0.842 and phase locking 0.872
against standing spirometry, with peak and trough errors of 0.408 and 0.491
setup spans.

### Test how bearing friction affects a weighted Polar mount

```powershell
python analysis/benchmark_weighted_translation.py --optics <standing-archive> --bearing-friction
```

Keep the front-to-back axle, 50 mm center-of-mass offset, 75 g moving
mass and 0.50 damping ratio from the earlier mount model. Sweep six
assumed starting torques from zero to 0.80 mN·m. The earlier linear
model remains the source of the spring, gravity and damping terms.
Within each 20 ms optical interval, interpolate the imposed chassis and
loads and integrate in four implicit steps. At each step the bearing
supplies the torque needed to hold the carrier fixed relative to the
chassis, up to the prescribed limit. Beyond that limit it applies the
same magnitude opposing slip. Initialize at the nominal settled angle.
This models dry friction with equal starting and sliding torque.
[Implicit friction formulation](https://digital.library.unt.edu/ark:/67531/metadc708291/)

Use the same shorter and longer optical derivatives, the 0 and
0.050 mN·m opposing loads, and the same early and late response and
false-control criteria as above. Repeat selected cases at 2.5 ms
integration steps to check discretization. In the standing waveform
test, the archived spirometry is observed, while the tape travel to the
drum and the Polar packets are modeled.

| Starting torque (mN·m) | Pairs passed, 25 samples, unloaded / loaded | Pairs passed, 41 samples, unloaded / loaded | False controls during the loaded 25-sample hold | Smallest retained loaded step (mm), 25 samples |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 435 / 412 | 444 / 439 | 0 | 0.247 |
| 0.05 | 429 / 405 | 443 / 430 | 0 | 0.232 |
| 0.10 | 423 / 399 | 441 / 423 | 0 | 0.219 |
| 0.20 | 417 / 388 | 424 / 406 | 0 | 0.179 |
| 0.40 | 387 / 356 | 397 / 376 | 8 | 0.148 |
| 0.80 | 355 / 327 | 370 / 347 | 33 | 0.027 |

Each condition uses 444 matched pairs based on 74 standing motion
blocks from 13 reserved people. The imposed load is 0.050 mN·m.
Halving the integration step changed the three checked loaded
25-sample counts by one to two pairs. The zero-friction case in this
table uses the same solver and interpolation as the friction cases.
It yielded 412 loaded passes compared with 403 in the earlier filter
model. Across 39 unloaded waveform trials, median correlation against
spirometry ranged from 0.842 to 0.839 and phase locking from 0.872
to 0.884. A high waveform score can coexist with lost control of
small held changes.

The friction settings are sensitivity cases. Measure starting torque
at the working preload and repeat the [full bench hold comparison](../experiment/polar-linkage-bench/README.md#measure-the-torque-needed-to-start-the-weighted-carrier)
before choosing a damping setting or drawing a conclusion about a
wearer. The model omits different starting and sliding torque and
uncertainty in the carrier's angle before each motion.

### Select a weighted mount setting with bearing friction

```powershell
python analysis/benchmark_weighted_translation.py --optics <standing-archive> --choose-mount
```

In the bearing-friction model, cross 25 and 50 mm center-of-mass
offsets with damping ratios 0.20, 0.50 and 0.80 and two assumed
stiffnesses coupling the chassis to the carrier. At the 25 mm offset,
the lower and original stiffnesses transmit 2% and 8% of a static
chassis tilt to the carrier in the friction-free model. These shares
specify the hardware spring term. The longer offset increases gravity
restoring torque, which reduces chassis transfer for the same spring.
The reduced stiffness is a sensitivity case for a less constrained
cord housing. The study has no measurements of the spring term on an
assembled pivot.

On the eight development wearers, replay the 25-sample translation
profile with starting torque of 0.10 or 0.40 mN·m and opposing load
of zero or 0.050 mN·m. Choose the configuration with the most passes
in its worst condition. A tie favors the existing 50 mm, 0.50 damping
setting before the remaining grid order. Test the chosen and existing
settings on the same recorded motion from 13 reserved wearers, both
translation profiles, and a zero-friction comparison. In the waveform
test, run both settings at 0.40 mN·m of starting torque and without an
additional cord load on common standing spirometry trials.

All six 50 mm configurations outscored all six 25 mm configurations
in the weakest development condition. At 50 mm, a damping ratio of
0.80 and the original stiffness won with 174 of 228 passes in that
condition. The earlier 0.50 setting passed 168. The best setting with
the reduced stiffness passed 171.

| Starting torque (mN·m) | Earlier damping, 25 samples, unloaded / loaded | Selected damping, 25 samples, unloaded / loaded | Earlier damping, 41 samples, unloaded / loaded | Selected damping, 41 samples, unloaded / loaded |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 435 / 412 | 429 / 407 | 444 / 439 | 443 / 431 |
| 0.10 | 423 / 399 | 416 / 404 | 441 / 423 | 432 / 418 |
| 0.40 | 387 / 356 | 383 / 354 | 397 / 376 | 392 / 376 |

Each reserved condition has 444 pairs. For the shorter, loaded motion
with 0.40 mN·m of starting torque, false steps during fixed-length
holds increased from 8 to 13 with the selected damping. Its smallest
retained movement was 0.141 mm versus 0.148 mm for the earlier
damping. Repeating this case with 2.5 ms integration steps gave 355
and 352 passes for the earlier and selected settings, respectively,
with the same counts of false steps. Unloaded waveform agreement on the 39 standing trials stayed
near r = 0.840, with phase locking of 0.872. Keep both damping levels
for direct fixture comparison and use the earlier setting as the main
comparator. Measure the starting torque and effective chassis coupling
at the working preload before interpreting the simulated settings.

### Score a loaded reversal and its fixed-length control

Use `analysis/check_pivot_load.py` with the same XDF, Polar setup and
marked pair as the [support-tilt reversal scorer](#score-a-reversal-during-matched-support-tilt).
Add the independent carrier-angle and signed-force stream and supply the
measured perpendicular lever arm. Multiply recorded newtons by the arm
in millimeters to obtain mN·m. Specify the target and matching tolerance
once for the recording. The scorer checks continuous force coverage,
the signed load against the reversal direction, the timing and size of
the applied load and the maximum difference between paired load traces.
The interpolation is for scoring recorded trajectories. The Polar never
uses the load gauge in its live calculation.

For each qualified pair, save the visible Polar step, control peak,
independently measured drum step and matched difference. Report a hidden
reversal when the input moved and the displayed step fell short of
0.24 mm, while the control showed no false crossing. The matched
difference remains a diagnostic. Report the first four seconds of the
marked hold, including Polar range, drift and its change after accounting
for both independent angles. A force or angle gap leaves the pair
unqualified. With `--fixed-support`, a brief chassis movement invalidates
the pair even when the final chassis angle returns to its starting value.

A generated XDF with equal and opposing 0.025 mN·m loads recovered a
0.48 mm input, a 0.18 mm displayed reversal and a −0.08 mm control
step for one direction. Subtracting the control would give 0.26 mm.
The scorer correctly flagged the actual displayed reversal as hidden.
It also rejected late, mismatched and overshooting loads and missing
force and carrier samples. The generated XDF verifies the measurement
path. It supplies no measurements from an assembled mount.

### Score matched sideways motion and the full hold

Pass the recorded `PolarBenchSlide` source and all three slide tolerances to
`check_pivot_load.py`. With the original XDF clock fits, independently check
the slide position from one second before each marked reversal to the end of
its four-second hold. Reject gaps above `--slide-max-gap-s` and a hold whose
5th–95th percentile encoder span is below `--min-slide-excursion-mm`. Compare
observed position histories on the common time grid relative to the marked
reversal. Reject disagreement above `--slide-match-mm` or a difference in
hold-start timing greater than `--slide-max-gap-s`. The comparison uses the
recorded zero and the fixed marker alignment.

Keep the existing independent strap, carrier angle, drum, chassis, and load
checks. A zero target torque checks for a stable measured preload throughout
the pair. A pair passes the full-hold score if the Polar trace reaches 0.24 mm in
the commanded direction for at least 0.20 s by one second, and its median
in the last second retains at least 0.24 mm. The matched fixed-length control
must have zero sustained 0.24 mm excursions in either direction and a final
median change below 0.24 mm. The report includes the first confirmation time,
the signed final levels, and the original peak and settled movement scores.
It also counts sustained false movements that first qualify after one second.

Generated XDF tests distinguish matching slides from shifted phase, changed
position zero, mismatched motion before the reversal, missing encoder samples,
and stationary controls. They distinguish a sustained late false step from
a single-sample spike and identify both late and fading reversals. A local
serial-to-LSL loopback matched the values and timestamps of 36 published
positions to the audit CSV and recorded 12 missing readings as gaps. A
physical measurement still requires the assembled fixture and independently
calibrated gauges.
[Recording and scoring commands](../experiment/polar-linkage-bench/README.md#record-and-score-the-slide-encoder)

### Measure support tilt separately from drum travel

Follow the [fixed-strap tilt procedure](../experiment/polar-linkage-bench/README.md#check-support-tilt-with-fixed-strap-length).
`analysis/check_support_tilt.py` reads projected degrees from
`PolarSupportTilt`, independent anchor and carriage travel from
`PolarLinkageTravel`, the three ordered dwells from `WearerMarkers`, and
the Polar outputs from the same XDF. The existing serial bridge can
record an independent signed angle using `--support-angle`. Set the
radius, ratio and gauge tolerances from the assembled fixture.

Recover rotor angle from the recorded Polar-only calibration and the
observed level, including values beyond the setup anchors. Compute the
settled steps from the `before` to the `tilted` dwell using final
half-second medians. To obtain `residual_transfer`, subtract the
independent drum angle from the Polar angle change and divide by the
measured support angle change. `total_transfer` uses the full displayed
Polar change. A positive ratio means the displayed tilt moved in the
direction of the support. Report drift, the return error and the largest
apparent strap change during the entire anchor-stable block when available.
The scorer checks anchor length even in the intervals between holds,
and withholds the transfer if the support fails to settle or return,
or if required hold samples are missing. Recordings with four packet
readouts get the same scoring for each verified branch.

Generated XDFs recovered a signed residual transfer of 0.20 through a
5° support rotation in both directions, with 0.30 mm of injected drum
motion. They rejected an anchor slip between marks, missing support or
Polar samples during a dwell, and a support that failed to return. A
separate fixture recovered a larger transient apparent movement between
dwells even when the settled residual was unchanged. In a separate serial
and LSL loopback, the bridge recorded all 72 valid signed angle samples
and omitted seven missing replies.

### Score a reversal during matched support tilt

Follow the [paired motion procedure](../experiment/polar-linkage-bench/README.md#test-a-shallow-reversal-while-the-support-tilts).
The checker matches one marked reversal to one fixed-length control and
verifies their independently measured starting positions and approach
directions. It checks the input's measured step against 0.48 mm and
checks anchor stability throughout the control. Each pair uses the same
frozen Polar-only scale. Compare the measured support traces from the
marked onset on their common time interval, using linear interpolation
between covered gauge samples. A temporary mismatch invalidates the pair
even when the two settled support readings agree.

Report the unadjusted Polar step and the maximum apparent change in the
control. The matched step subtracts the settled control change from the
settled Polar step during the reversal. Divide by the measured input step
to obtain the matched gain. Keep the unadjusted results visible alongside
it. Report timing between the third successive reading at or above the
0.24 mm threshold in each stream, using the original gauge and Polar
timestamps. The control flag uses any observed excursion at that threshold
while the independent anchor measurement stays fixed.

Generated XDFs recovered a 0.34 mm matched step on a 0.48 mm input in
both directions and found a transient control excursion that settled to
0.08 mm. They also rejected a temporary support mismatch, a slipping
control anchor, a short input stroke, and missing Polar output. A
four-readout recording uses the same XDF timing and independent gauges
for each verified branch.

### Score the combined-strip bench

Follow the [two-input pulley layout](../experiment/polar-linkage-bench/README.md#test-the-combined-expansion-strips).
Use the same Polar three-position setup as in the single-input bench
check. In LabRecorder, record its `PolarControl` output and a continuous
stream of independent gauge measurements. Use LSL stream type
`PolarLinkageTravel` and channel labels `input_a_mm`, `input_b_mm` and
`carriage_mm`, in that order. Timestamp each triplet when the gauges
are sampled. Enter the actual setup carriage positions in the protocol.
Zero the two input measurements at the middle setup position.
The [serial gauge bridge](../experiment/polar-linkage-bench/README.md#record-the-three-displacement-gauges)
provides this stream for a reader that samples all three gauges on
request. Its audit CSV records both ends of each request's timing
window, the emitted timestamp and any rejected reply. If using the
example source name, pass `--travel-source-id bench-gauges` to the
scorer. Keep the audit with the physical recording to check whether
gauge timing and coverage support the intended comparison.

The protocol requires `setup_mm`, `plateaus` and `redistributions`.
Add `waveforms` and `min_cycle_excursion_mm` to score continuous movement.
Each interval has `condition`, `start_s` and `end_s` on the same
synchronized recording clock. Repeat a plateau's condition name for
related steps to report each input's gain. Use the actual observed times.
The abbreviated protocol below records three A-only plateaus, one
exchange and one waveform window. The complete fixture run repeats
the test for B and includes high and low plateaus and exchanges.

```json
{
  "setup_mm": [-3, 0, 3],
  "plateaus": [
    {"condition": "A only", "start_s": 30, "end_s": 36},
    {"condition": "A only", "start_s": 38, "end_s": 44},
    {"condition": "A only", "start_s": 46, "end_s": 52}
  ],
  "redistributions": [
    {"condition": "middle exchange", "start_s": 60, "end_s": 66}
  ],
  "min_cycle_excursion_mm": 0.5,
  "waveforms": [
    {"condition": "mixed depth and pace", "start_s": 70, "end_s": 130}
  ]
}
```

```powershell
python analysis/check_polar_combiner.py bench.xdf bench-polar.setup.json windows.json --settle-s 0.75 --max-gap-s 0.25 --clock-tolerance-s 0.005 --repeat-tolerance-mm 0.05 --redistribution-tolerance-mm 0.05
```

Provide `--travel-source-id` if more than one gauge stream is present.
The scorer corrects clock offsets for both streams and checks coverage
on their original sample clocks. Choose tolerances supported by the
independently measured gauge resolution and noise.

The plateau report separates carriage error from H10 tracking error
and reports drift in millimeters using the frozen setup scale, including
beyond setup. A gain of 0.5 means one input moves the carriage or H10
equivalent travel by half its own movement. An exchange qualifies only
when the recorded inputs moved in opposite directions and their mean
stayed inside the tolerance throughout the exchange. The report gives
the observed peak-to-peak ranges of that mean, the carriage and the
Polar readout, and it records missing coverage separately.

Each waveform window compares the two-input mean with the carriage,
the carriage with the H10, and the two-input mean with the H10. For
each gauge sample, use the latest H10 value already emitted on the
shared clock, up to `--max-gap-s` old. The comparison uses the frozen
scale and the original clock without fitted shifts. Report signed
correlation, phase locking and offset, level RMSE, errors at reference
peaks and troughs, matched coverage and the longest gap.

Set `min_cycle_excursion_mm` above the gauge noise and below the smallest
excursion the run is meant to verify. The report lists each complete
reference trough–peak–trough cycle, the reference rise and fall, and
the corresponding signed gains at the same timestamps. Gain of one
means the output moved by the measured reference distance. The report
also gives the output's own cycle duration and peak delay when both
peaks fall within each other's cycles and both cycles have observations
throughout. Compare successive rows for depth and pace changes. A gap
can leave a cycle or its gain unscored. Read the continuous scores
together with the high and low hold results from the plateau test.

The [repeatable bench program](../experiment/polar-linkage-bench/README.md#run-the-same-motion-program-at-each-ratio)
can compile measured XDF markers into the scoring protocol above.
Its `reversals` entries link three adjacent plateaus. The scorer checks
that the gauges show the expected input moving toward the middle
plateau and then reversing. The measured mean step must match the
commanded size within `--repeat-tolerance-mm`. It reports signed gains
from input mean to carriage, from input mean to Polar, and from
carriage to Polar when carriage motion exceeds the measurement
tolerance. At 4:1, the nominal reversal is 0.125 mm at the carriage.

The `box_holds` windows come from separately marked high and low
holds within the waveform block. They qualify as verified input
holds with at least four seconds of recorded coverage and a measured
input mean range within `--redistribution-tolerance-mm`. For each
hold the report keeps measured level, level error, drift and
peak-to-peak output movement on the frozen setup scale. Box hold
scores use the whole marked hold, including any settling after it begins.

For a [five-gauge capstan recording](../experiment/polar-linkage-bench/README.md#record-the-raw-tape-inputs-with-the-three-displacement-gauges),
add `--capstan-ratio 4` to the scorer command, using the installed
ratio of 2, 3 or 4. With outward tape motion positive, the expected
downward movements of stages A and B are `−chest/(2R)` and
`−3 × waist/(2R)`. The expected carriage position is their average
plus the middle setup position. The `capstans` report compares each
prediction with its independent gauge. It compares the combined
prediction with the measured stage mean and with the measured
carriage. The original report still covers stage-to-carriage and
carriage-to-Polar transfer.

The capstan reversal report uses the observed approach, turn and
return plateaus. A signed gain is the measured return step divided by
the expected return step. It is reported when the predicted motion
reverses in the marked direction and both legs exceed the repeat
tolerance. Use the main reversal report to check the commanded
target size. On a marked hold, compare the predicted level range
against the quiet tolerance and read `error_drift_mm` as measured
drift minus predicted drift. Each comparison requires paired gauge
coverage. If the waist gauge drops out, the chest capstan comparison
can still be scored.

For recordings made with [all four packet readouts](#compare-shorter-packet-readouts-in-a-live-recording),
record the comparison outlet with the gauge stream. The scorer names the
displayed branch and scores the other three against the same independently
measured carriage and input windows. A qualified box hold reports the
95th percentile of absolute Polar-to-carriage error separately in its
first and last seconds. This uses the latest already-emitted Polar level
at each paired gauge timestamp and the same maximum gap as the waveform
scores. Missing coverage leaves the affected second unscored.

[Bench scorer](check_polar_combiner.py) · [LSL clock synchronization](https://labstreaminglayer.readthedocs.io/info/time_synchronization.html)

#### Check 0.48 mm reversals from the raw tape inputs

Generate a five-gauge plan with `--feed-play-positions LOW HIGH`. Use
positions relative to the measured middle, within the verified travel of
both actuators and the carriage. The plan holds near both ends and tests
both directions on the chest tape, waist tape and both tapes together. All
18 reversals move the weighted tape sum by 0.48 mm over 0.4 s, followed
by six seconds at the new level. Six controls move the two tapes in opposite
directions at a fixed weighted sum. The compiled XDF markers carry the
installed capstan ratio. The scorer uses it to select the five-gauge stream
format and rejects a conflicting `--capstan-ratio` argument.

Read `capstans.raw_reversals` for qualification against the measured raw
tape inputs. A stage can lose motion while the measured raw input still
qualifies. The report keeps the movement reaching the stage mean, carriage
and Polar in weighted tape millimeters. The two feed shortfalls use raw
tape millimeters. The carriage shortfall uses carriage millimeters. Positive
shortfall means motion was lost in the commanded direction. These are
observed end-to-end step differences under the test load. More tests are
needed to attribute a measured shortfall to mechanical clearance alone.

Timing starts at the first gauge sample reaching 10% of the measured raw
reversal. Detection completes once Polar has reached half the raw step for
at least 0.20 s across at least three observed output ticks. The reported
delay includes that confirmation time. A crossing that began before the
measured raw onset fails the one-second check. Unusable coverage leaves the
score blank. `retained_at_least_half` uses the final settled height and is
scored separately from response time. Compare raw fixed-sum controls in
`capstans.raw_redistributions` with the separate stage-based controls.
When all four packet readouts are recorded, use the same raw reversals and
fixed-sum controls to compare timing and final retained movement for each.

For example commands and required independent gauge measurements, see the
[fixture instructions](../experiment/polar-linkage-bench/README.md#check-play-from-the-raw-tape-inputs).

#### Check the equal-weight 2:1 capstans on the same gauges

Use the [equal-weight fixture layout](../experiment/polar-linkage-bench/README.md#set-up-equal-chest-and-waist-input-at-21).
Generate a two-tape feed plan with `--ratio 2 --chest-fraction 0.5` and
`--feed-play-positions` set to the measured outer positions. The two raw
command columns are the negative of twice their corresponding stage
columns. The plan tests 18 0.48 mm weighted-input reversals, six
opposite-motion controls and eight four-second holds at the chosen endpoints.
The compiled markers retain `capstan_ratio` and `chest_fraction`. The scorer
derives the two expected stage travels from the two measured tapes and
reports those settings alongside the step and hold results. A conflicting
scorer argument is rejected. Older feed plans without `chest_fraction`
use 0.25. For a manually marked five-gauge recording, pass
`--capstan-ratio 2 --chest-fraction 0.5`.

An XDF rehearsal with 0.05 mm lost at each simulated raw feed and 0.03 mm
lost at the carriage measured 0.370 mm of weighted-input-equivalent Polar
travel when both feeds reversed, and 0.395 mm when one feed reversed. All
18 reversals passed the one-second response check and all eight outer
holds qualified on the independent gauges. The synthetic held Polar
levels were within 0.04 mm of the target positions. This exercises the
full marker and scoring path with imposed movement. A wrong-pair rehearsal
installed simulated 25% chest capstans under the 50% chest plan. The raw
coordinates passed the fixed-sum check while all six measured Polar
exchanges moved. Measure the physical assembly before using it on a wearer.

### Test frozen chest tilt against radar across postures

The public Movesense study recorded 110 people lying and sitting, at
rest and after exercise. It contains chest-mounted three-axis
acceleration, 10 Hz radar range spectra and one marked hold in each
rest recording. Its authors sometimes adjusted the hold boundaries
using the acceleration signal. The radar phase supplies an independent
motion comparison, while the hold marks support a descriptive test.
The source used different radar hardware for the two postures and
reported residual timing uncertainty. [Study](https://doi.org/10.1038/s41597-026-07172-9)

```powershell
uv run analysis/benchmark_movesense_radar.py path/to/db_records.zip
```

Use the [version 1.1 archive](https://doi.org/10.5281/zenodo.18599983)
with MD5 `408c5b347c751c553abe6d0f640a6f98`. At each radar timestamp,
average the preceding 120 ms of acceleration and use a 0.25 s
exponential smoother. Take the unwrapped radar phase from the mean
over virtual channels at the first stored range bin, following the
source example. Define the acceleration axis, center and 10th-to-90th
percentile scale using the first 12 s of rest in that posture. The
estimate uses no radar input. Compare a fixed sensor Y axis, an axis
selected by respiratory-band motion during setup and a version
penalizing out-of-band setup motion. Freeze all mappings after setup.
Post-exercise estimates reuse the rest calibration. For one transfer test,
use the seated calibration while the participant is lying down.

The movement comparison uses post-setup breathing samples outside the
marked holds. Center each continuous breathing region separately for
correlation. Report absolute correlation because anatomical polarity
was unavailable. The fixed scale still applies to the reported excursion
ratio and baseline displacement. The timing diagnostic retrospectively
selects the best shift within ±0.5 s per recording. It uses identical
trimmed samples at every shift to isolate the effect of shifting.

| Evaluation with the respiratory-band axis | Recordings | Median absolute r | Trimmed r with no shift / best shift |
| --- | ---: | ---: | ---: |
| Lying at rest | 108 | 0.514 | 0.526 / 0.660 |
| Sitting at rest | 105 | 0.246 | 0.241 / 0.327 |
| Lying after exercise | 109 | 0.228 | 0.225 / 0.374 |
| Sitting after exercise | 106 | 0.174 | 0.168 / 0.230 |

Across 105 matched lying-at-rest recordings, reusing the seated
calibration changed median absolute correlation from 0.511 to 0.507.
The median excursion ratio dropped from 0.693 to 0.141, and the median
absolute center shift relative to setup rose from 0.25 to 34.02 setup
spans. Shape correlation alone hid the loss of usable display range.

In the first four seconds after a 0.75 s settling interval, 65 lying
and 56 sitting rest recordings met the radar flatness criterion of a
5th-to-95th percentile motion range of at most 0.25 setup spans. Their
median radar ranges were 0.089 and 0.073 spans, and the corresponding
acceleration output ranges were 0.203 and 0.259 spans on their own
scales. The two sensors measure different aspects of chest motion.
These results support testing posture, holds and usable range with
independently marked Polar–Vernier recordings. [Benchmark](benchmark_movesense_radar.py)

### Compare radar distance channels on matched recordings

```powershell
uv run analysis/benchmark_movesense_radar.py path/to/db_records.zip --compare-chest-ranges
```

The [source study](https://doi.org/10.1038/s41597-026-07172-9) placed its
radars approximately 0.5 m from the thorax. Its released helper averages
the complex virtual channels at index zero. Check the stored range
coordinates in the [same archive version](https://doi.org/10.5281/zenodo.18599983).
Compare the helper’s index with the bin nearest 0.5 m and with the bin
whose median channel-averaged power is greatest within 0.20–0.85 m in
the first 12 s. Freeze that bin and process all three phases with the
same unwrapping, smoothing, clock and scoring rules as above. The
closest bin is labeled 0.634 m. Radar choices use no acceleration input.

Hold the accelerometer calculation fixed. Restrict results to trials
with the same-posture rest setup, the respiratory-band axis and a
defined correlation under all three radar choices. The closest bin
raised median absolute r from 0.514 to 0.552 lying at rest, from 0.246
to 0.301 sitting at rest, from 0.228 to 0.314 lying after exercise and
from 0.174 to 0.206 sitting after exercise. One of 428 matched recordings
reached absolute r ≥ 0.90 at the closest bin. Among 55 lying and 49
seated holds that all three radar choices rated steady, the estimated
level moved by a median 0.186 and 0.258 setup spans, respectively.
See the [published matched comparison](../docs/polar-tracking/control/index.md#does-looking-at-the-chest-improve-the-radar-comparison).

### Minimize the worst effect of posture in both directions

The calibration fits a fixed set of acceleration weights. It minimizes
the largest absolute response to the setup posture changes, while making
the response to the setup breath equal to one. The Euclidean weight norm
is limited to 1.5 or 3 times the direct projection's norm to limit noise
amplification. The constraint applies to the calibration weights. The
signal itself retains its fixed scale through a hold and can extend
beyond the setup levels. [Projection implementation](polar_lean_projection.py)

Run `uv run analysis/benchmark_optical_placement.py "Breath Hold.zip"`
to reproduce the virtual placement test. Estimate weights at each site
from forward/backward and sideways ±5° setup rotations. Challenge the
weights on the later candidate holds with ±2° rotations, and score the
waveforms without added lean on the same holds. Each row below uses 22
later holds from eight wearers and the virtual upright gravity direction.

| Site | Optical r, direct / minimax | Worst two-direction lean error, direct / minimax |
| --- | ---: | ---: |
| Upper right | 0.768 / 0.775 | 4.662 / 4.092 |
| Middle right | 0.359 / 0.562 | 1.720 / 1.570 |
| Lower left | 0.541 / 0.454 | 1.080 / 0.963 |

Error is in units of the change measured in setup. Compute the maximum
error over both tested orientations within each hold, then take medians
within wearer and across wearers. The table uses the 1.5 weight bound.
The best virtual upright result by the worst lean criterion still
showed almost a full setup span of error during a 2° modeled lean.

Run `uv run analysis/benchmark_volitional_posture.py --minimax` for the
existing Polar and Vernier recordings. Those recordings lack isolated
forward and sideways maneuvers. Use the six five-second median positions
in the existing 30-second Polar setup as a proxy for position variation
and freeze the weights after setup. This compares 54 fixed-scale
configurations with the established finite-history timing variants.
Select on 46 development trials and measure 24 reserved trials. The
best reserved agreement among the development-selected variants was
r = 0.591 and PLV = 0.908, with rise and fall gains of 0.43 and 0.46.
The preceding fixed-center level-error leader reached r = 0.662.
The setup blocks may contain respiratory movement and do not establish
what would happen with independently marked posture calibration.

When a posture change and the setup breath produce identical input
vectors, the projection gives them the same level. Exact unit response
to the breath then also means exact unit response to that posture
change. A physical comparison can reveal which strap placements or
seating conditions provide a sufficiently distinct motion.

### Compare rotation and linear corrections for a single lean axis

Run `uv run analysis/benchmark_rotation_posture.py` on the two original Polar
and Vernier recordings. Estimate the lean from the dominant spread of 18
ten-second gravity medians in the initial relaxation. This rest was ordinary
breathing, with no marked pose or stable breath level. Freeze the lean axis
per wearer. In the exact model the observed gravity is the neutral gravity
rotated first by the lean and then by the breath. Invert the breath rotation
until the component of gravity along the modeled lean axis is back to its
neutral value. Compare with direct tilt and the small-angle projection along
the lean axis. Fall back to direct tilt if the axis has weak mathematical
separation from breathing or no real angle gives a solution.

Fit each scale from the two normal setup breaths. Compare the signed
within-breath slope of the proposed and original tilt, and limit how much
correction is applied to retain 75% of that variation before final scaling.
The unblended inverse retained 0.148 and 0.948 in the two setups. The applied
weights were 0.293 and 1.0. Keep the new readouts fixed between trials and use
the existing recentering procedure for the two published comparators. For
timing, fit the same five trailing differences with four extra setup pauses
and a fixed positive scale. The fitter uses Polar data from setup only.
The 75% floor was added for this exploratory screen after the unblended
calibration suppressed one wearer's setup motion. The later comparisons use
the existing reserved trial and quiet-window clock. The JSON also reports
direction of uncued changes, phase, height error at Vernier turn times and
pace-change recovery.

In the noise-free rotation simulation with a 4° setup span, the modeled
rotations included four-second high and low holds and lean changes within each
hold. With the correct lean axis, the inverse hold error was zero to numerical
precision, compared with 0.028 spans for the linear projection. The inverse
mean hold error rose to about 0.095 spans at ±2° axis error, 0.142 at ±3° and
0.236 at ±5°. These sensitivities are specific to the modeled rotations and
the ratio of lean to breath excursion. On the recorded H10 trials, the
inverse with timing reached r = 0.500 and tracked zero of 48 eligible pace
changes, with zero of 12 later quiet low windows both steady and within 0.10
spans of Vernier. [Published comparison](../docs/polar-tracking/control/index.md#can-polar-separate-a-lean-from-a-breath-using-rotations)

### Transfer a frozen breathing axis across postures

Run `uv run analysis/benchmark_tilt_axis.py`. Add
`--wow path/to/DataSet_RR.zip` for the public three-axis patch recordings.
The WoW dataset includes separate seated, standing, reclining and
movement recordings with simultaneous strain signals. Patch orientation
between recordings is undocumented. [Source dataset](https://doi.org/10.17632/9h2y3z8x5r.1)

Use the completed setup to find the direction of greatest motion in the
0.06–0.55 Hz band in the plane perpendicular to gravity. The
motion-penalized variant favors directions with high in-band variance
relative to motion outside that band. Freeze the direction, center and
scale. During tracking, project causally smoothed gravity estimates in
that direction. The band selects the axis during setup. Tracking follows
measured tilt at the wearer's pace and keeps the fixed baseline. The Polar pilot cue supplies
polarity during setup. It supplies no waveform during tracking.

| Polar setting selected for level error | Vernier r | PLV | Level RMSE | Rise gain | Fall gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing fixed-center posture and timing correction | 0.662 | 0.913 | 0.468 | 0.39 | 0.40 |
| Cue direction without timing correction | 0.476 | 0.916 | 0.696 | 0.34 | 0.35 |
| Breathing-band direction | 0.468 | 0.915 | 0.741 | 0.35 | 0.36 |
| Motion-penalized direction | 0.458 | 0.913 | 0.761 | 0.35 | 0.36 |

Select on 46 development trials and score 24 reserved trials. In the
simulated high hold, the motion penalty reduced the displacement from
an oblique lean from 0.320 to 0.136 fixed display units. Both methods
preserved stable levels past the original setup range. Polar waveform
agreement declined with motion penalization in the paced pilots.

For WoW, use the longest continuous acceleration segment in each first
minute for setup and score later samples on the recorded clock within
0.75 s of both sensors. The first minute independently scales the
reference in each recording. Of 30 recordings, 29 provide the primary
strain channel. For standing, the table uses the same 11 recordings with
matching seated setups in both columns. The archive has no known signed
setup cue, so the table reports median absolute r against the primary
gauge as a shape diagnostic.

| Context | Recordings | Breathing-band own setup / seated setup | Motion-penalized own setup / seated setup |
| --- | ---: | ---: | ---: |
| Sitting | 11 | 0.211 / — | 0.239 / — |
| Standing | 11 | 0.245 / 0.111 | 0.163 / 0.157 |
| Reclining | 4 | 0.534 / 0.244 | 0.315 / 0.414 |
| Movement | 2 | 0.803 / 0.801 | 0.725 / 0.764 |

Transferring the seated axis into standing displaced the typical output
center by 1.95 units for the breathing-band direction and 3.15 for the
motion-penalized direction. The movement recordings' 0.801 absolute r
fell to 0.216 after an offline diagnostic removed offset differences
between successive 30 s windows from both signals. Assigning polarity
from each seated strain channel independently gave correlations of
−0.786 and +0.710 in one movement recording for the same breathing-band
estimate. The gauges themselves agreed at r = 0.691 during that
recording, and their relationships to the estimate in seated setup
had opposite signs. The high absolute correlation therefore does not
establish consistent control direction or breath-by-breath agreement.
This is an external posture test with a different patch and reference.
It supplies no Polar/Vernier hold or wearer-directed validation.

### Test frozen accelerometer levels against two shirt respiration channels

Use the [Vollmer et al. PhysioNet release v1.0.2](https://physionet.org/content/simultaneous-measurements/1.0.2/).
Keep `SHA256SUMS.txt` and the 13 sets of `x001` through `x013`
`.dat`, `.hea` and `.aux` files in their release paths under
`generated_data/`. Leave the waveforms with the archive.

```powershell
uv run analysis/benchmark_sensor_shirt.py <release-directory>
```

The script checks the hashes of all 39 inputs. It uses the two archived
three-axis signals, eMotion Faros and Hexoskin, and the shirt's thoracic
and abdominal respiration channels. The archive's authors aligned the
devices on ECG and resampled to 256 Hz. The comparison uses that released
clock. It applies no respiration-based time shift.

Simulate 36-sample notifications at 100 Hz and 200 Hz, taking the latest
available archive sample at each native boundary and averaging the last
120 ms of acceleration at each notification. Round the Faros acceleration
to 1 mg. Keep Hexoskin in its released units. Apply a causal 0.12 s smoother
on the 10 Hz display clock. Use seconds 15–75 after the rest marker to set
the gravity center, direction when fitted, median and 5th–95th percentile
span. Each shirt reference defines its own scale from the same clock
window. The tracker receives acceleration alone at setup and playback.
Select one axis rule and polarity for each device using the thoracic
correlations of participants 1–4 at 200 Hz. Both selected a tilt toward
positive X. Keep that selection at both rates.

For participants 5–13, use seconds 90–210 after each task marker. Use the
manually reviewed walking and incline starts. Score signed correlation,
peak and trough errors, phase locking and coverage, and median rise and
fall gains at the reference cycle landmarks. Angles retain a fixed
center and scale after setup. A synthetic test checks that over-range
tilt settles at a level held above setup and that later samples cannot
change earlier output.

Across nine reserved participants, Faros at 200 Hz reached median
thoracic / abdominal `r = 0.381 / 0.462` at rest,
`0.201 / 0.281` walking, `0.202 / 0.213` at the later stationary
2-back task, and `0.166 / 0.219` uphill. The best Hexoskin task reached
0.222 thoracic and 0.112 abdominal. Faros thoracic rise / fall gains
were 0.582 / 0.623 at rest and 0.317 / 0.318 at 2-back. The shirt
references correlated 0.798 at rest and 0.893 at 2-back on the same nine
recordings. No reserved estimate reached 0.90 in any scored block.
The benchmark uses two other accelerometers and shirt references,
with a simulated packet schedule and no verified hold intervals.

### Subtract motion shared by two body-worn accelerometers

Run the paired comparison on the same hashed PhysioNet release.

```powershell
uv run analysis/benchmark_sensor_shirt.py <release-directory> --paired
```

Use the matched Faros and Hexoskin XYZ signals with 36 samples per modeled
notification at 100 and 200 Hz, the final 120 ms packet average and the same
0.12 s smoothing on the 10 Hz clock. From seconds 15–75 of standing rest,
find each sensor's gravity center and form a tangent plane. Faros's positive
X projection defines the signed tilt direction. Rotate Hexoskin's tangent
coordinates within its plane to best match the changes between successive
Faros readings during setup. Project each sensor onto the aligned direction
and convert the projection and gravity components to signed angles. Use
the archive clock with no breathing-based shift. No respiration reference
or cue enters the wearer's setup or tracking.

Compare the aligned mean and subtracting one quarter, one half, three
quarters or all of the Hexoskin angle from the Faros angle. Center each
readout at its setup median. Use either the original Faros 5th–95th
percentile span or the combined readout's own setup span. The first
comparison shows attenuation on a common scale. The second tests whether
a fixed scale can recover usable excursion. A collapsed setup span gives
no feedback and a missing input blanks the combined output.

Standing rest at 200 Hz in the first four wearers selected quarter
subtraction by median thoracic correlation on the Faros scale. Replaying
the other nine wearers gives the medians below. Use seconds 90–210 of each
task and the signed difference from the preceding trough to each reference
peak for breath depth. Scale the shirt references independently as in
the single-sensor comparison.

| Task | Faros chest r | Quarter subtraction chest r | Chest depth r, Faros / quarter subtraction |
|---|---:|---:|---:|
| Standing rest | 0.381 | 0.448 | −0.036 / −0.009 |
| Level walk | 0.201 | 0.172 | 0.110 / 0.112 |
| Later standing task | 0.202 | 0.113 | 0.000 / −0.100 |
| Uphill walk | 0.166 | 0.097 | 0.105 / 0.109 |

At rest, quarter subtraction raised phase locking from 0.638 to 0.647,
reduced rise/fall gain from 0.582/0.623 to 0.511/0.510, and changed chest
peak/trough error from 0.453/0.625 to 0.387/0.654 setup spans. Own-scale
normalization brought the gains to 0.543/0.583. Resting abdominal r went
from 0.462 to 0.408 with quarter subtraction.

A follow-up on the same archive fit the relative rotation from seconds
15–75 of the earlier level walk and kept the gravity centers and scales
from initial standing. Score this sensitivity only during the two tasks
after that walk. During later standing, quarter subtraction gave chest
r = 0.093. Full subtraction reached r = 0.264 and phase locking of 0.374,
with chest peak/trough errors of 4.071/4.001 setup spans. Faros alone
gave r = 0.202 and errors of 1.066/1.103 on those same samples. No scored
wearer, task, reference or method in the paired comparison reached r = 0.90.

In simulation, the second sensor rotated with the same sway in a different
device frame. Full subtraction recovered the entire high-to-low excursion
across two four-second holds when that sensor measured sway alone. It
recovered half when the second sensor also measured half the breath motion,
and the contrast collapsed when both sensors measured all of it. The
physical geometry and relative sensitivity of the second site therefore
matter for a held-level readout. The archive used other accelerometers
and shirt references and included no independently verified holds.
[PhysioNet recordings](https://physionet.org/content/simultaneous-measurements/1.0.2/)
· [Differential sensing with two purpose-placed accelerometers](https://doi.org/10.1126/sciadv.abg3092)

### Check whether a breathing calibration transfers across postures

Run `uv run analysis/benchmark_aspen_posture.py <ASPEN-folder>` on the
original 100 Hz WFDB files from the [ASPEN archive](https://doi.org/10.6084/m9.figshare.33399838.v1).
Match each header with the data file of the same released name and verify its
sample count, initial ADC readings and signed checksums. The released
`G-ID005.dat` is byte-identical to `G-ID007.dat` and disagrees with its own
header. Exclude 005. The remaining six released pairs pass the header checks.
The public deposit contains garment acceleration and two elastic displacement
channels. It omits the contemporaneous lab polysomnograms and event labels.
[Recording study](https://www.mdpi.com/2413-4155/8/9/233)

Average the preceding 12 samples at each 10 Hz tick on the native common
clock. Apply the header gains and offsets. The recorded quiet acceleration
magnitudes read around 58–63 in the header units, so use normalized direction
and compare magnitude to the recording's own first five minutes. Screen
nonoverlapping 60-second windows after those five minutes for stable posture
using acceleration alone. A window requires 95% of orientations within 5° of
its median direction, a 95th-percentile step below about 1°, and median
magnitude within 10% of the earlier value. Take the first qualifying setup
minute and new ones separated by at least 25° in the first half. Find the
dominant 0.08–0.45 Hz tangent direction in each completed minute. Choose
output polarity once from the first minute of releases 001 and 002. Their
initial signed correlations before choosing polarity were 0.299 and −0.816.
The four reserved recordings supply only acceleration for their own setup.
These earlier minutes stand in for deliberate setup poses in this archive.

Compare a fixed projection, a signed angle around the first setup's hinge,
and a signed angle around the common axis perpendicular to the fitted
tangents in the least-squares sense. A fourth method subtracts the angular
offset of the closest saved pose. A fifth selects that pose's fixed projection
and its own saved scale. Select the pose from current acceleration. Gain and
center stay fixed within each pose. Changing the selected pose can move the
trace. Both the first band and each estimator set their own 10th–90th
percentile scale. Except for the fifth method, the estimator uses its first
setup scale throughout. The bands never enter the reserved estimates.

Score 60-second windows only in the second half, with complete matched
candidate and reference readings. The original, other setup and unseen pose
groups had respectively 8 of 8, 354 of 607 and 367 of 496 initially quiet
windows retained. The first band was complete in 8, 596 and 493 of those
eligible windows. A common match requires the hinge outputs to remain
observable throughout. Use a 12° distance from a setup center to assign
recurring poses for scoring. Report medians across windows within a wearer
and then across wearers. `|r|` gives a hindsight diagnostic that can restore
the sign independently in every minute. Count positive `r` at or above 0.90
separately. Read rise and fall gains and absolute peak and trough error at
the first band's turn times. The other band's median whole-waveform r against
the first was 0.921 in recurring secondary poses and 0.718 in unseen poses
on available matched windows.

| Recurring secondary poses, 354 minutes from 3 wearers | Signed r | PLV | Hindsight \|r\| | Height MAE (setup spans) | Rise / fall gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed projection | −0.283 | 0.736 | 0.343 | 16.099 | −0.17 / −0.15 |
| Fixed hinge | 0.590 | 0.896 | 0.590 | 33.502 | 1.53 / 1.48 |
| Multi-pose hinge | 0.218 | 0.971 | 0.781 | 26.564 | 1.98 / 2.02 |
| Saved pose offsets | 0.218 | 0.971 | 0.781 | 5.057 | 1.98 / 2.02 |
| Saved pose projections and scales | 0.195 | 0.981 | 0.817 | 3.942 | 1.32 / 1.34 |

In unseen poses across 367 matched windows from four wearers, saved
projections gave signed r = −0.001, phase locking of 0.810 and rise and fall
gains of 0.14 and 0.18. Six windows reached signed r ≥ 0.90 in each of the
two posture groups with saved projections. Neither group's wearer-balanced
score approached 0.90. In the ideal hinge simulation, saved pose offsets
reached the imposed four-second levels of 1.427 and −1.127 setup spans within
0.001 spans. Both traces stayed flat and removing later motion left the
earlier outputs identical. The archived participants used a different
device during sleep and never viewed Polar feedback. Signed direction and
turn heights remain necessary in the wearer-directed test.
[Source calculations](benchmark_aspen_posture.py)

### Check steady height in recurring and unfamiliar postures

The same ASPEN command reports `reserved_steady_levels` from the quiet
minutes in the second half. Split each minute into nonoverlapping
four-second windows. Both elastic bands must be complete and each band's
5th–95th percentile width must be at most 0.10 of its own first-setup span.
Each band uses its own fixed scale, centered at zero with setup percentiles
at −0.5 and 0.5. Call a window low when both medians are at or below −0.4,
and high when both are at or above 0.4. The candidates remain the five
accelerometer-only mappings. A pass requires complete output, width at
most 0.10, and mean absolute height error at most 0.10 against the first
band. The JSON counts missing candidate outputs separately and summarizes
errors by wearer before taking the median across wearers.

All five mappings passed **0 of 1,934** low windows from three
wearers. There were 3 in the original pose, 1,129 in recurring secondary
poses and 802 in unfamiliar poses. Two other windows qualified for
steadiness and none qualified as high. Restricting the low windows to
those with band-to-band height error at most 0.10 left 137 in recurring
secondary poses and 201 in unfamiliar poses, all from one wearer. None
passed. The saved projections were steady in 131 of the 201 unfamiliar-pose
windows while failing the height criterion. Time windows within a wearer
are repeated observations. The channels measure garment expansion during
sleep, and the archive lacks airflow and marked holds. For the H10
wearer comparison, keep posture return, settled display width and absolute
Vernier height as separate checks.
[Published comparison](../docs/polar-tracking/control/index.md#can-posture-calibration-hold-the-right-height)

### Check a fixed sternum axis during quiet breathing and speech

One example recording from Saygin et al. contains simultaneous upper-sternum
acceleration, chest and abdomen inductance belts, and thoracic impedance.
The archive uses 1,000 Hz for acceleration, 256 Hz for the exported belt
columns, and 250 Hz for the exported impedance. The authors report 128 Hz
at belt acquisition. The archive's sample counts and task label indices
agree with the 256 Hz rate in the released belt notebook. The task markers
give a fixed 0.47 s accelerometer offset relative to the belt export. Use
that offset and also score the unshifted acceleration as a sensitivity check.
The authors used impedance to help synchronize the devices. Measuring
device-to-screen latency requires a separate bench recording. [Study methods](https://doi.org/10.1111/psyp.70021)

Fit one signed tangent axis from the first minute of rest and freeze its
scale. The sign follows the dominant sensor axis. The belt sets only its
own reference scale. Compare keeping the supine setup across postures with
repeating the accelerometer setup during the first minute of rest in each
posture. Model 36-sample packets at 100 and 200 Hz, average the last 120 ms
available in each packet, then use the same fixed setup-axis readout as in
the [shirt comparison](#test-frozen-accelerometer-levels-against-two-shirt-respiration-channels).
Summarize four later rest windows and three windows per reading task for
each posture. Task order follows the study and speech labels were checked
against the authors' features. [Released code and recordings](https://github.com/melisasaygin/SpeechDetection/tree/8bdcb602e7b74aee1cc0069bb69394efb23e1e3b)

| Condition | Supine r | Seated r | Standing r |
| --- | ---: | ---: | ---: |
| Rest | 0.978 | 0.914 | 0.749 |
| Silent reading | 0.964 | 0.895 | 0.501 |
| Reading aloud | 0.411 | 0.774 | 0.281 |

These are median signed correlations against the chest belt with modeled
200 Hz delivery and same-posture setup. Supine rest phase locking was
0.977, with rise and fall gains of 0.851 and 0.857. Seated rest gains
were 1.583 and 1.592. On standing speech the two belts themselves agreed
at r = 0.934. Reusing the supine setup shifted the seated rest level,
raising trough error from about 0.08 to 30.63 setup spans despite similar
waveform correlation. With the acceleration clock offset omitted, supine
and seated rest r fell to 0.829 and 0.733. The measurements describe a
single external recording without Polar-driven feedback or labeled holds.

A trailing median over five 10 Hz readings improved seated speech r from
0.774 to 0.812, while standing speech fell from 0.281 to 0.195. It passed
synthetic over-range holds and reversals with 0.2 s of step delay. On the
24 reserved H10–Vernier trials, adding it to live rest + gain reduced r
from 0.757 to 0.734. Phase locking stayed near 0.926, and rise and fall
gains dropped from 0.929 and 0.932 to 0.891 and 0.894. It recovered 2 of 48
uncued pace changes versus 4 of 48 before smoothing, and neither version
passed any of the 12 later low, quiet Vernier windows. Keep the existing live
readout for the paired comparison.

Download the five source ZIPs from that pinned release. Save the `acc_x`,
`acc_y`, and `acc_z` ZIPs from `Feature Extraction/Accelerometer` as
`x.zip`, `y.zip`, and `z.zip`, and the `Raw Data.zip` files from `RIP` and
`Impedance` as `rip.zip` and `impedance.zip`. The script reads numeric
columns from the original archives and checks their SHA-256 digests.

```powershell
uv run analysis/benchmark_sternum_speech.py path/to/archive-directory
```

Use `python` in place of `uv run` when the declared dependencies are already
installed, including `h5py`. Both pilot exports and the replay setup data
are needed for the comparison with Vernier.

### Live three-level Polar calibration

The [live Polar tracker](polar_voluntary_tracker.py) accepts the H10's
three acceleration channels. Capture quiet low, middle, and high chest
levels in order. The middle sample defines the neutral direction, and
the difference between the other two supplies the signed tilt direction.
Map the three angles to 0, 0.5, and 1, using two positive straight-line
slopes. The same slopes continue past the anchors. Setup rejects
overlapping tilt distributions and keeps the accepted mapping fixed
until an explicit new session. During tracking, a short average of the
most recently received XYZ rows and 0.12 s exponential smoothing reduce
sample noise. The estimator can settle to any measured level. A stale
input produces a missing value and clears the smoothing state while
keeping the calibration.

On the Respyra acquisition computer, start the existing Polar
Lab Streaming Layer (LSL) source. Use its exact acceleration stream
name and a new filename in the private session folder. For example:

```powershell
uv run analysis/polar_voluntary_tracker.py --stream "Polar H10 example Acceleration" --csv ".for-ai-local/session-polar.csv"
```

The bridge advertises `respyra_polar_control` before calibration so
LabRecorder can select it alongside the independent Vernier and
airflow sources. At each prompt, pressing Enter starts a 1.5 s sample
window. A successful setup saves the sampling windows and frozen mapping
to a `.setup.json` sidecar. From then on the bridge publishes the level,
last source-sample time, local inlet receipt time and inference time.
The LSL sample timestamp and the CSV's `time_s` record local emission.
A blank CSV level corresponds to NaN on LSL. The receipt time is when
the bridge drained the inlet, which is later than any upstream
Bluetooth transfer. Qualify the common clock and record actual
display timing under the study protocol.
[LSL timestamp and clock correction documentation](https://labstreaminglayer.readthedocs.io/info/time_synchronization.html)

The CSV already uses the Polar rows of the
[wearer-control scorer format](#score-a-wearer-directed-recording).
Use the Polar stream as the input for the participant-facing renderer.
Capture all streams in the same XDF and use the
[synchronized export](#prepare-a-wearer-control-xdf-for-scoring) after
clock qualification.

A local LSL loopback exercised the same executable with synthetic XYZ.
It emitted 60 records in six seconds, reached −0.560 and 1.648 on the
setup scale, made a simulated dropout explicit, and returned to 0.5
when the input resumed at the middle anchor. Unit checks also include
four-second plateaus at different levels. The real paced pilots have
no independently captured setup holds. In the
[paced proxy screen](benchmark_voluntary_anchors.py), all six variants
of using clock-defined segments from the existing setup failed the
anchor-separation checks on those recordings. They yield no eligible
three-level Vernier comparison. Intended human setup and feedback remain
to be tested in the [wearer-directed block](../preregistration/respyra-h10-validation.md#wearer-directed-bio-responsiveness-development-block).

### Run the 30 and 60 ms averages as live feedback

The packet-average mode records both direct readouts using one three-level
Polar-only setup. Choose which drives the wearer display before starting
the take. The 30 ms readout is selected by default. To show the 60 ms
average with a 200 Hz Polar Stream Mini input, run:

```powershell
python analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 200 --packet-average-comparison --feedback-mapping polar_packet_mean_60ms --record-raw-osc --output-hz 50 --csv ".for-ai-local/session-polar.csv"
```

Use the exact OSC acceleration address advertised by the acquisition
computer. To display the 30 ms average in another take, select
`polar_packet_short`. Start the [wearer display](#live-wearer-control-display)
with `--source-id session-polar`. Record `respyra_polar_control`,
`respyra_polar_comparison`, `respyra_polar_raw_acc` and the display,
Vernier, airflow and markers in the same XDF. Preserve the Polar setup
JSON and its packet journal for [export and scoring](#prepare-a-wearer-control-xdf-for-scoring).

Both estimates average XYZ over the end of each confirmed packet, then
use the frozen signed tilt map. The packet sample counts are rounded
from the configured native rate. A fixed input gives a fixed height,
including outside the setup marks. Both outlets report a missing value
when either readout lacks a usable packet. Export reconstructs and
verifies both estimates from the batches consumed at the original ticks.
The scorer reports both waveforms and, on usable holds,
`packet_60ms_minus_30ms_mae` on the same Vernier samples.

A software loopback using generated 200 Hz packets verified the selected
60 ms estimate on 1,014 output ticks with zero replay error. The two
readouts both sustained generated levels of 1.90, 0.50 and −0.50, blanked
the output during deliberate packet loss and recovered at 0.50. The
export and scorer processed two generated four-second holds. In a
second run the native display followed the selected 60 ms output on
637 distinct updates over a 13-second interval and blanked during
packet loss. Both runs used a generated reference.

### Run the 120 ms average in a live hold comparison

```powershell
python analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 200 --packet-hold-comparison --feedback-mapping polar_packet_mean_120ms --record-raw-osc --output-hz 50 --csv ".for-ai-local/session-polar.csv"
```

This mode records 30, 60 and 120 ms on the same ticks with one Polar-only
setup. At 200 Hz the longest average uses the final 24 XYZ samples from
each confirmed packet. The selected estimate stays at the measured level
while input is steady, including beyond the setup marks. All three are
blank when any readout lacks enough fresh samples. To compare which signal
drives the wearer display, choose the mapping before each take. Use the
same [recording and export procedure](#run-the-30-and-60-ms-averages-as-live-feedback)
and record synchronized Vernier and airflow.

The software loopback reproduced 1,013 ticks exactly and sustained generated
levels of 1.90, 0.50 and −0.50. The native display followed 637 distinct
tracker updates over a 13-second interval and blanked during packet loss.
The export scored two generated four-second holds, including
`packet_120ms_minus_60ms_mae` on the same reference samples after the
settling interval. The [pilot replay](https://georgefejer91.github.io/breathing-polar/?plot=control&readout=control_packet_mean_30ms&readout=control_packet_mean_60ms&readout=control_packet_mean_120ms&pilot=1&condition=normal&repeat=5#waveform-comparison)
offers all three traces and their Vernier scores. The paired wearer
recording is needed to measure hold height, chosen depth and pace against
Vernier.

### Live setup with marked posture changes

Add `--posture-setup` to the [live Polar tracker command](#live-three-level-polar-calibration)
to compare two fixed mappings during development. After the upright
low, middle and high captures, the tracker prompts for four small seated
leans. Return upright before each lean and maintain the same comfortable
middle chest level. Capture forward, backward, left and right separately.
The tracker uses the three Polar accelerometer channels throughout.

The fit seeks a direction that reduces the largest projected lean
while preserving the response to the upright breathing anchors. The
projection's norm is bounded at 1.5 times the direct projection's norm
for the same breathing response. The corrected mapping still passes
through the three levels and must pass the same anchor-separation check.
Choose it only when it reduces the worst absolute quartile error across
the four lean captures. If the geometry is ambiguous, the tracker can
select the direct mapping and record the large remaining setup error.
The sidecar stores both mappings, the capture windows and the level
quartiles by lean under `posture_check`. Tracking freezes the selected
mapping, so the lean captures cannot change the baseline during a hold.

Run `uv run analysis/benchmark_voluntary_anchors.py --simulate-posture-setup`
for a replay of the paced pilot setup proxies and an engineering test
with known respiratory levels, varied timing and two leans during holds.
The pipeline uses the same packet-average and causal smoothing path
as live tracking.

| Simulated calibration geometry | Direct false movement during the high hold | Selected mapping false movement |
| --- | ---: | ---: |
| Lean distinct from breathing, one nuisance direction | 0.382 | <0.001 |
| Two different lean directions | 0.644 | 0.442 |
| Lean in the same direction as breathing | 0.596 | 0.596 |

With two different lean directions, the absolute error of the low hold
increased from 0.064 to 0.296. Even the direct readout reached r above
0.98 in all three simulations. The hold errors expose a failure that
the waveform summary misses. On a synthetic LSL loopback, the option
logged all seven setup intervals and delivered 60 LSL emissions matching
the CSV in six seconds. It kept an elevated hold near 1.599 through an
oblique lean, emitted gaps
during dropout, and recovered at −0.499. The paced Polar/Vernier pilots
lack the marked lean and chest-level captures. All 12 wearer/settings
setup proxies still failed anchor separation. Compare the direct and
corrected mappings on new paired, independently reviewed wearer trials
before using this option for experimental feedback.

### Compare the two posture mappings on one recording

With `--posture-setup`, LabRecorder can capture
`respyra_polar_comparison` alongside `respyra_polar_control`, the display,
and the independent Vernier and airflow sources. The comparison stream
records `polar_direct` and `polar_posture_corrected` from the exact
same smoothed acceleration and emission tick. Both channels are absent
during dropout. When setup cannot fit a corrected mapping, its comparison
channel remains absent. The display continues to read the selected
mapping from `respyra_polar_control`.

The usual setup choice is the default. For development runs that assign
the displayed mapping in advance, add `--feedback-mapping polar_direct`
or `--feedback-mapping polar_posture_corrected`. The latter requires a
valid corrected mapping. The setup sidecar records the displayed choice
and the comparison stream ID for the exporter.

Run the normal synchronized XDF export and score both outputs using the
same independently reviewed events. The exporter checks that every
comparison tick matches the active Polar tick on the qualified recording
clock and that the displayed mapping agrees with its logged variant.
The scorer reports both waveforms and the corrected-minus-direct
absolute level error for each eligible hold on shared samples. Negative
values indicate less error with the correction. Use the same hold and
pace windows to judge gains, timing, phase locking, and coverage.
[Synchronized XDF export](#prepare-a-wearer-control-xdf-for-scoring)
· [Wearer-control scoring](#score-a-wearer-directed-recording)

The paired traces measure how each mapping would read the wearer's
recorded movements. To test how seeing each trace affects voluntary
control, collect sessions with both display assignments. A synthetic
LSL loopback received 70 matching ticks. During one lean, the direct
level went from 1.599 to 2.077 while the corrected level stayed at
1.599. An XDF scoring fixture recovered a 0.20 improvement at a high
hold and a 0.30 worsening at a low hold.

### Check posture correction at low and high levels

Add `--posture-depth-check` alongside `--posture-setup` to capture a
forward and a left lean at each of the low and high setup levels. The
development option uses those four extra captures alongside the
original three upright levels and four middle-level leans. It favors the
projection with the lowest worst capture error, then the lowest average
error. A correction must improve at least one capture. For each capture,
the worse quartile must stay within the direct estimate's error plus
half the interquartile range observed at the corresponding upright
level. This allows for the measured variation in that setup. The tilt
projection retains the 1.5 weight bound, the three upright anchors,
and their positive slopes. If the measured leans conflict, the tracker
can keep the direct mapping. The sidecar includes each target level
and its allowed variation.

Run `uv run analysis/benchmark_voluntary_anchors.py --simulate-posture-setup`
to compare settings on deliberate, over-range holds and leans of unseen
size. The tests use the same causal packet readout as live tracking.

| Simulated case | Direct high / low absolute error | Middle-only setup | Setup at all three levels |
| --- | ---: | ---: | ---: |
| Two different lean directions | 0.644 / 0.064 | 0.442 / 0.296 | 0.574 / 0.060 |
| Lean effect changes with chest depth | 0.665 / 0.033 | 0.397 / 0.132 | 0.487 / 0.076 |
| Opposing correction needed at low and high | 1.022 / 0.086 | 0.643 / 0.214 | 1.022 / 0.086 |

In the last case the new procedure kept the direct mapping. In the
depth-dependent case, the held-out low error still exceeded the direct
error. The protection applies to the captured setup combinations.
A synthetic live loopback verified 11 capture windows and 60 paired
emissions. The corrected level settled at 1.858 and −0.699 with no
added lean, showing room past both setup limits.

The optical check uses measured chest motion with simulated sensor
orientation and leans. Run
`uv run analysis/benchmark_optical_placement.py "Breath Hold.zip" --depth-setup`.
The first candidate hold supplies the virtual high capture. Use the
low 30% and central 28th–72nd percentile of virtual tilt from the
preceding quiet interval as the low and middle setup proxies. The
separate belt markers use their own scale and must separate the three
setup levels. Setup uses ±5° rotations at the middle level and +5°
rotations about the two lean axes at low and high. The later holds
use ±2° rotations about both axes to measure errors after calibration.
The three-level fit was usable for 34 trial/site pairs and selected
a correction in 13. At the middle-center site, across 12 matched holds,
median absolute level error moved from 0.197 to 0.194 and modeled lean
error from 1.022 to 1.026 display units. This supplied little improvement
with measured optical motion. The recordings were supine and the
upright sensor and leans were simulated. Actual Polar/Vernier wearer
validation remains open. [Optical archive and acquisition](https://www.nature.com/articles/sdata201752)

### Let posture shift the low and high anchors independently

This benchmark candidate gives each of the low, middle and high anchors
its own adjustment for measured sideways tilt. At a fixed sideways
tilt the anchors stay ordered and the two positive slopes continue beyond
the setup levels. The fit bounds both anchor spacings across the
calibrated sideways range and holds the anchor adjustments at the edges
of that range. The breathing level itself can continue to rise or fall.
The map uses the current smoothed Polar vector and stays fixed during
tracking. The fit uses labeled Polar setup captures only.

The fit minimizes the largest normalized tilt error at the marked lean
captures. It respects each capture median's direct feedback error plus
the variation already measured at its upright setup level. Identical
breathing and lean directions offer too little independent sideways
tilt for this fit. The benchmark uses the direct map in that case.

Run `uv run analysis/benchmark_voluntary_anchors.py --simulate-posture-setup`.
The tests pass the models through the same causal packet readout used
by the live tracker. The simulated hold depths and some lean sizes
extend beyond the setup captures.

| Simulated scenario | Direct high / low absolute error | One projection fitted at all depths | Posture-dependent anchors |
| --- | ---: | ---: | ---: |
| Distinct breathing and lean directions | 0.382 / 0.128 | 0.005 / 0.002 | 0.063 / <0.001 |
| Two different lean directions | 0.644 / 0.064 | 0.574 / 0.060 | 0.575 / 0.064 |
| Lean effect changes with chest depth | 0.665 / 0.033 | 0.487 / 0.076 | 0.015 / 0.067 |
| Opposing correction needed at low and high | 1.022 / 0.086 | 1.022 / 0.086 | 0.290 / 0.001 |

With `--depth-setup`, the optical benchmark compares the same models
on measured chest motion with virtual posture changes. The model fit in
all 34 eligible trial/site pairs. At the middle-center site, the worst
modeled lean error moved from 1.022 to 1.019 across 12 matched holds.
At the lower-left site it increased from 0.666 to 0.701 across 11
matched holds. The optical recordings supply measured chest motion
with simulated leans and a virtual sensor. Together with the synthetic
tests, they justify keeping this option in the benchmark for now.
The marked low/high lean setup remains unavailable in the paced Polar
pilots, so there is no new Polar-to-Vernier correlation estimate.
[Optical recording protocol](https://www.nature.com/articles/sdata201752)

### Record a balanced posture-and-depth setup

The experimental `--balanced-posture-setup` mode works with the native
Polar OSC stream or an existing three-axis H10 LSL stream. With this mode
the default mapping comes from the repeated setup checks. An example
for Polar Stream Mini sending 100 Hz raw acceleration follows.

```powershell
uv run analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 100 --record-raw-osc --balanced-posture-setup --csv .for-ai-local/session-polar.csv
uv run analysis/polar_control_display.py --source-id session-polar --mapping compressed --csv .for-ai-local/session-display.csv
```

For LSL input, replace the OSC arguments with `--stream` and the actual
accelerometer outlet name. Fit the strap for the intended sitting
position. Capture comfortable upright low, middle and high chest levels.
The tracker then asks for four signed leans at each level, with time to
return upright and breathe normally before each mark. The repeat starts
with fresh upright anchors and repeats the four directions at each
level. The 30 marks take 45 seconds of sampling at the default 1.5
seconds per mark, plus time to breathe normally and change positions.

The depth-dependent map shifts its three anchors according to current
sideways tilt. Internally it keeps the anchor spacings positive in the
calibrated range of sideways movement. Its output continues upward and
downward past the breathing anchors. It needs independent evidence of
sideways movement. The repeat check evaluates the median-region error
against the instructed level, requires disjoint ordered upright repeat
quartiles and compares each held lean to the direct map plus the
repeat upright noise allowance. It also checks depth within each named
lean. The upper quartile of the lower chest level must be below the
lower quartile of the next one. Improvements in the worst lean select
between the two corrected maps. Direct tilt remains the fallback.

The comparison stream contains `polar_direct`, `polar_posture_corrected`,
and `polar_depth_posture_corrected`. You can explicitly set
`--feedback-mapping` to an available readout for a matched research
comparison. The sidecar stores which mapping passed the repeat, the fixed
parameters, and the original time windows. If a fit is unavailable, its
channel stays blank. Both OSC and LSL paths emit available estimates
together. The synchronized exporter checks the selected channel and
the comparison's original ticks and dropout masks. The raw OSC capture,
if selected, also ties emitted feedback back to recorded packet receipts.

For the engineering benchmark run
`uv run analysis/benchmark_voluntary_anchors.py --simulate-posture-setup`.
The generated repeat uses leans at 80% of the fitting sweep's magnitude.
The tracker then follows a separate sequence of levels with irregular
timing and leans of 120% and 80% of setup during the later holds.

| Generated posture geometry | Chosen by the repeat | Direct high / low error | Selected high / low error |
|---|---|---:|---:|
| One distinct lean direction | Depth-specific map | 0.382 / 0.128 | 0.062 / <0.001 |
| Two different lean directions | Single correction | 0.644 / 0.064 | 0.574 / 0.060 |
| Lean effect changes with chest depth | Depth-specific map | 0.665 / 0.033 | 0.067 / 0.041 |
| Opposing correction needed at low and high | Depth-specific map | 1.022 / 0.086 | 0.326 / 0.023 |
| Lean in the same direction as breathing | Direct tilt | 0.596 / 0.191 | 0.596 / 0.191 |

Errors are absolute level differences in setup spans. Even the direct
waveforms gave r from 0.969 to 0.993 in these generated sequences.
The hold errors and results when leaning in the breathing direction
show the differences that waveform correlation misses. In a separate
generated repeat, the depth-specific correction reduced the worst
held-level error from 0.452 to 0.324 spans and put the middle forward-lean
level at 0.700 and the high level at 0.680. The order check retains direct
tilt in this case. The setup sidecar stores both adjacent quartile gaps for
each named lean. Both original pilot archives lack the independent marked
calibration sweeps. The pace-defined proxy captures fail setup separation
in all six configurations
for both pilots. [Score recorded holds, changes in depth, and pace against Vernier](#score-a-wearer-directed-recording).

#### Compare a wider posture setup with extrapolation

Run the same `--simulate-posture-setup` benchmark and read
`simulated_balanced_posture_range`. Four generated sensor responses agree
inside the standard setup range of ±0.030 radians. Beyond it, posture
effects either stop growing, continue together at all depths, continue
differently by depth, or grow more on one side. Each case replays the
same four-second holds, including breaths past both calibration levels.
The large leans are +0.058 and −0.064 radians. For the wider setup use the
same three levels and four named directions, with the largest lean at
±0.066 radians and repeat leans reaching ±0.055 radians. The repeats pick
the depth-specific map in each case.

The alternatives extend the midpoint alone, extend the three anchors
while preserving the fitted spacing bounds, or apply half of that
bounded extension. The midpoint shifts all anchors equally after the
relative adjustment reaches its bound. The original mapping stops
adjusting for posture at the edge of setup. All retain positive breathing
gain at fixed measured lateral tilt and extend beyond the breathing anchors.

| Generated response past setup | Standard setup | Half extension | Wider setup |
|---|---:|---:|---:|
| Stops growing | 0.016 | 0.255 | 0.108 |
| Grows equally at every depth | 0.499 | 0.260 | 0.077 |
| Growth depends on depth | 0.487 | 0.247 | 0.263 |
| Growth differs by side | 0.235 | 0.093 | 0.133 |

Entries are the largest absolute held-level errors in setup spans across
eight leaned holds, scored from one to four seconds into each hold. The
wider setup performed best of these three on average across the four
generated responses. When growth depended on depth, the wider setup
still reproduced only 34% of one depth change despite a
waveform r of 0.959. The half-extension scores are for an experimental
comparator. For a wearer test, compare setup leans that cover the
comfortable postures used during feedback and record independent
Vernier levels and airflow throughout the later holds.

#### Record both small and larger setup leans

Use the optional `--two-lean-sizes-setup` to fit separately measured
low, middle and high chest levels across two comfortable lean magnitudes.
It uses the same Polar-only transport and display commands as the balanced
setup. For example, with Polar Stream Mini sending 100 Hz raw acceleration,
run the following.

```powershell
uv run analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 100 --record-raw-osc --two-lean-sizes-setup --csv .for-ai-local/session-polar.csv
uv run analysis/polar_control_display.py --source-id session-polar --mapping compressed --csv .for-ai-local/session-display.csv
```

Start with the three comfortable upright chest levels. For each small or
larger lean, stay in that position for the low, middle and high marks and
breathe normally between them. Return upright before the next lean. The
second sweep starts from fresh positions. This mode takes 54 marks and
81 seconds of sampling at the default 1.5 seconds per mark, plus time to
change posture and breathe normally. The fit interpolates each breathing anchor
across the common range of sideways tilt. It rejects conflicting anchors
at the same tilt and overlapping depth quartiles. The independent repeats
must keep levels ordered and separated before the table can be selected.
The mapping extends linearly beyond the breathing anchors at a fixed
posture and uses the nearest supported anchor set past the posture range.

The comparison stream adds `polar_posture_table` alongside the three
balanced-posture channels on the same emission ticks. The sidecar stores
the measured anchors and validation results. An unavailable table stays
blank. The tracker prints the reason and uses an eligible alternative or
direct tilt. Score each simultaneous trace against separately recorded
Vernier and use airflow to verify actual breath holds.

The fit represented the four piecewise-linear simulated responses to within
0.001 setup spans. In a separate curved response with 0.001 radian RMS
forward-axis sample noise and 0.0005 radian RMS sideways noise, worst
held-level error fell from 0.152 to 0.015 setup spans and the smallest gain
rose from 0.805 to 0.970. These results came from a separate generated
test sequence. With 0.009 radian RMS forward-axis noise, the depth bands
overlapped and the fit was unavailable. The human pilots contain no
two-size calibration sweeps.

#### Check how well each setup lean was repeated

The setup sidecar stores `side_tilt_span_rad_by_lean`. Each entry is the
range of the three median Polar sideways angles, one median for each
breath level in a named lean. It helps identify groups with more sensor
movement across the low, middle and high marks. The Polar angle can also
change with chest movement. Record independent orientation during the
wearer evaluation to distinguish those effects.

Run `uv run analysis/benchmark_voluntary_anchors.py --simulate-lean-repeatability`
and read `simulated_lean_repeatability` to reproduce the capture-order
comparison. It uses 24 paired generated setups per condition. For each
setup the fitted mappings are selected by a fresh simulated repeat, then
scored on the same separate test holds. The simulated repositioning error
has the same standard deviation per mark in each case. The three capture
orders differ in whether the posture errors across the breath levels are
independent, fully shared, or correlated at 0.75 to represent some drift.

| Generated capture order | Median worst hold error | Median minimum depth gain |
|---|---:|---:|
| Recreate each lean for each breath level | 0.286 | 0.647 |
| Stay in the lean with some drift | 0.156 | 0.764 |
| Stay in the lean with fixed posture | 0.170 | 0.781 |

The table uses 0.006 radians of sideways and 0.001 radians of forward
repositioning standard deviation. Hold errors are in calibrated breath
spans, and depth gain is the ratio of the Polar change to the imposed
change. With 0.0025 radians of forward repositioning standard deviation,
all three orders had median worst hold error of 0.413 spans and median
minimum gain of 0.553. These are modeled error levels. The sidecar helps
compare measured setup consistency during the independent wearer test.

#### Stop the repeat early when all corrections fail

Add `--stop-failed-repeat` to `--two-lean-sizes-setup` when leaving the
feedback choice automatic. The recorder checks the larger leans first.
It omits the smaller repeat only if every fitted correction has already
failed an upright or larger-lean constraint. Those failures persist when
more repeats are added because they depend on the level separation and
the per-mark error allowance of the captures already checked. A correction
that simply ties direct tilt on the larger leans still gets the smaller
repeat. If the recorder stops early, it selects direct tilt, logs
`near_repeat_completed: false`, and keeps all fitted comparison channels.
This saves 12 marks or 18 seconds of sampling at the default duration.
Use the full repeat when collecting observations of smaller leans even
after a larger-lean failure.

Run `uv run analysis/benchmark_voluntary_anchors.py --simulate-short-repeat`.
The paired simulation compared selection from the same fitted models
with full repeats, larger leans only, larger leans plus two smaller
directions, and the early-stop rule. Across 120 generated setups, the
early-stop rule saved 12 marks on 48 setups and always selected the same
mapping as the full repeat. Always omitting the smaller leans selected a
mapping that worsened the worst four-second hold error by over 0.04
spans versus direct tilt in 48 setups. Some forward shifts were local to
one small lean, so retaining only left/right or only forward/back missed
different failures. These results use the same generated poses for both
capture orders. A paired wearer test can measure whether the order itself
changes how people repeat the leans.

#### Check how short a calibration mark can be

Run `uv run analysis/benchmark_setup_packet_coverage.py` to check packet
coverage. It uses both original 100 Hz Polar exports, which group samples
in packets of 36. It treats the archived packet ends as receipt-time
proxies and supplies nominal device intervals because the archive lacks
native device endpoints. Eight candidate mark starts per interval give
166,967 tested starts. It counts only rows timestamped in the mark from
confirmed packets available by the mark deadline.

The native OSC recorder now keeps packet timing context between marks
while discarding the old samples. This lets the first new packet count
when it follows the previous packet at the expected device cadence. A gap
still requires the recorder to confirm the new cadence. On the archived
timing, the minimum for fitting an anchor is 12 rows, and the two-packet
column shows how often those marks received samples from more than one
packet.

| Mark duration | At least 12 rows, first packet discarded | At least 12 rows, cadence retained | At least two packets, cadence retained |
|---|---:|---:|---:|
| 0.50 s | 40.9% | 98.8% | 40.9% |
| 0.60 s | 67.8% | 99.997% | 67.8% |
| 0.75 s | 99.6% | 100% | 99.6% |
| 1.00 s | 100% | 100% | 100% |
| 1.50 s | 100% | 100% | 100% |

With cadence retained, each one-second mark had at least 48 rows in the
timing replay. `--anchor-s 1.0` saves 27 seconds of sampling over 54 marks
compared with the 1.5-second default. The packet audit measures coverage.
Check breathing and posture stability separately before qualifying a
shorter setup in a wearer session.

#### Fit from the quieter part of a calibration mark

Run `uv run analysis/benchmark_calibration_mark_duration.py` for the
paired accuracy comparison. It fits the two-lean-size mapping to the same
simulated 54 marks using the first second, last second, or whole 1.5-second
mark. It also compares the first and last seconds and chooses the one with
less angular movement. All candidates use the archived Polar packet timing,
fresh repeat marks for selection, and the same separate test holds. The
comparison uses 24 generated setups per condition.

| Simulated movement within each mark | First 1 s | Last 1 s | Full 1.5 s | Quieter 1 s |
|---|---:|---:|---:|---:|
| Settled when the mark starts | 0.017 | 0.019 | 0.016 | 0.018 |
| Movement settling at the beginning | 0.398 | 0.069 | 0.387 | 0.069 |
| Movement beginning late in the mark | 0.020 | 0.378 | 0.397 | 0.018 |

Entries are median worst four-second hold errors in calibrated breath
spans. The quieter second changed the median minimum depth gain from
0.581 to 0.902 with early movement and from 0.575 to 0.978 with late
movement. In a separate check on the archived pilots, the first second
and the full window differed in their median Polar tilt direction by a
median of 0.127° across the 88 rest windows with the smallest concurrent
Vernier excursions. The 90th percentile was 0.490°. These were ordinary
rests, and the direction difference includes movement outside respiration.

For a wearer test, add `--quieter-anchor-window` to `--two-lean-sizes-setup`.
Keep the 1.5-second capture to compare both parts. The recorder compares
the 90th percentile of each normalized XYZ sample's distance from its
window median. Windows must contain at least 12 finite samples that
arrived by their ends. If neither candidate is usable, it keeps the full
mark. The setup file records the selected windows and sample counts in
`quiet_anchor_windows_lsl_s` alongside the original mark intervals. Setup
still uses Polar alone. The fixed mapping is then evaluated against
independent Vernier and airflow during the wearer recording.

#### Repeat a calibration mark after a detected tilt shift

Add `--repeat-shifted-anchors` alongside `--quieter-anchor-window` and
`--two-lean-sizes-setup`. A quiet window can contain a stable chest angle
after the sensor has shifted. The recorder compares the sensor's middle
direction on both sides of 21 possible split points within the mark.
It uses rows from packets available by the mark deadline. Each side
must have at least 12 samples, and the difference must exceed both the
setup angle resolution and twice the combined within-segment spread.

A flagged mark gets one fresh prompt at the same intended position and
chest level. The second capture supplies the calibration rows. The setup
JSON keeps the first attempt and both shift checks. If the second capture
also shows a shift, the console reports it for review. A steady wrong
position throughout the whole mark can give one consistent Polar signal.
Use the independent posture and airflow recordings to evaluate those
cases during wearer validation.

Run `uv run analysis/benchmark_calibration_mark_duration.py --rechecks`
for the paired check. Shift onset is randomized within each full mark,
and the simulated replacement uses fresh packet timing and sample noise
at the intended position. The result describes what a settled second
attempt can recover. In a real session, review repeated shifts in the
recorded setup before interpreting the fitted mapping.

| Simulated shift timing | Detected / inserted | Median worst hold error before → after recheck |
|---|---:|---:|
| Shift into a wrong position during the mark | 792 / 864 | 0.498 → 0.029 spans |
| Start at a wrong position and then settle into the intended one | 806 / 864 | 0.598 → 0.398 spans |
| Same wrong position throughout the mark | 0 / 864 | 0.749 → 0.749 spans |

Each case uses 24 simulated setups. The detector also flagged one of
1,296 marks with gradual late drift and zero marks in the settled and
finishing-movement cases. It flagged zero of the 88 archived rest
windows selected by quiet Vernier readings. Those windows were ordinary
rests without independent posture labels.

#### Compare repeating just the upright calibration marks

The upright low, middle and high captures set the feedback's zero, signed
direction and gain. Test them with short, comfortable marks while the
wearer sits as they will during feedback. A new attempt should start
after returning to the same supported position and taking a fresh breath.
A later lean sweep can help when sideways tilt gives the Polar a distinct
posture signal. If breathing and posture produce the same sensor angle,
the H10 alone cannot tell which changed during feedback.

For the [live two-lean-size comparison](#record-both-small-and-larger-setup-leans),
add `--repeat-upright-anchors`. This example also chooses the quieter part
of each mark and records the raw Polar stream.

```powershell
python analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 100 --two-lean-sizes-setup --repeat-upright-anchors --quieter-anchor-window --record-raw-osc --csv .for-ai-local/session-polar.csv
```

Use the address and native rate from Polar Stream Mini. The setup prompts
for three attempts at each upright level in the fitting sweep and again
in the independent qualification sweep. The lean groups keep one capture
per mark. The setup JSON's `upright_repeat_selection` identifies the six
chosen attempts. `windows_lsl_s` logs all 18 upright attempt intervals
and points each original upright mark name to its selected interval. The
recorder also retains each attempt's sampling details when the quieter
window is enabled. Record the raw stream in LabRecorder if you want to
inspect the accelerometer samples from individual attempts.

A software loopback drove all 66 setup marks through the native OSC
receiver. It selected the expected capture at all six upright marks
after an angle offset was injected into one attempt per mark. The
selected readout sustained generated four-second plateaus at 1.380 and
−0.340 on the setup scale, with 40 output ticks and less than 0.0005
span of variation per plateau.

Run `python analysis/benchmark_repeated_calibration.py` with the analysis
dependencies and both archived pilot exports. The script compares a
single capture per mark with three captures of just the upright marks or
of all marks. When a mark has three captures, use the whole capture
whose median direction is closest overall to the other two. The fitting
and qualification sweeps select their captures independently.

The simulated marks use the two pilots' packet clocks and the existing
curved tilt model. Where offsets are independent, each affected pose has
a 25% chance per capture of a steady ±0.011 radian forward offset. The
persistent case keeps the same offset for every capture of an upright
level. The tracker used for scoring is causal and frozen after setup.
The scoring takes place over separate four-second plateaus at different
depths and lean angles. The larger highs and smaller lows extend beyond
the calibration points on positive slopes.

| Simulated setup | Common usable setups | Single capture, 54 marks | Repeat upright, 66 marks | Repeat all, 162 marks |
|---|---:|---:|---:|---:|
| Settled | 48 | 0.042 | 0.035 | 0.033 |
| Occasional upright offsets | 48 | 0.383 | 0.144 | 0.042 |
| Occasional offsets at all poses | 48 | 0.799 | 0.454 | 0.436 |
| Same upright offset across attempts | 47 | 0.574 | 1.463 | 1.521 |

Entries are the 90th percentile of each setup's worst held-level error,
in units of the calibrated low-to-high range, on setups usable by every
method. All methods yielded 48 usable setups in the first three cases.
With persistent offsets the single capture yielded 47 and both repetition
methods yielded 48. With occasional upright offsets the median worst
error stayed near 0.020 spans for all three. With occasional offsets at
every pose it fell from 0.421 to 0.411 and 0.396. Median signed waveform
correlation in that case reached 0.827, 0.829 and 0.840 against the simulated
level, while the minimum depth gain was 0.528, 0.548 and 0.554.

The upright-only repeat adds 12 marks or 18 seconds of sample time, plus
time to reposition. For a wearer comparison, use the same mounting and
supported seated posture in both setup versions. Score a separate box
sequence, chosen breath depths and freely chosen pace against synchronized
Vernier. Use [separate Vernier reference marks](#prepare-a-wearer-control-xdf-for-scoring)
with `--reference-marker-id` to fix its scale independently of the Polar
attempt selection. Airflow verifies the holds. Record the setup conditions
so an offset repeated across attempts can be distinguished from isolated
shifts.

#### Compare first-attempt and repeated setups in one wearer take

Use `--compare-upright-anchors` with `--two-lean-sizes-setup`. It runs
the same three attempts per upright mark and uses the same lean captures
for both fits. One fit uses the first attempt at each upright level. The
other uses the most consistent attempt. Each qualifies its own mapping
with its matching upright attempts from the independent repeat sweep.
The [quieter-window](#fit-from-the-quieter-part-of-a-calibration-mark) and
[tilt-shift recheck](#repeat-a-calibration-mark-after-a-detected-tilt-shift)
options, when enabled, apply to both fits.

```powershell
python analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 100 --two-lean-sizes-setup --compare-upright-anchors --quieter-anchor-window --record-raw-osc --csv .for-ai-local/session-polar.csv
```

By default the display uses `polar_posture_repeated_upright`.
Use `--feedback-mapping polar_posture_first_upright` in a take assigned
to the first-attempt setup. If that fit fails, its comparison channel is
blank and the setup JSON records the error. A take assigned to display
that mapping requires a usable fit.

Record `respyra_polar_comparison` and preserve the setup JSON. The
exporter verifies both estimates on the original feedback ticks. Use
[separate Vernier reference marks](#prepare-a-wearer-control-xdf-for-scoring)
so both estimates are scored against the same fixed belt scale. The
wearer scorer reports waveform agreement, depth changes and holds for
both. On holds with enough shared samples, a negative
`repeated_minus_first_upright_hold_mae` means the repeated setup stayed
closer to the belt. The same-take comparison measures how the two
readouts respond to the same breathing. To compare how the wearer
controls each display, preassign the displayed mapping across takes and
counterbalance the order.

A native OSC loopback sent 66 simulated setup marks with a known angle
offset in the first upright fitting attempts. Both fits selected the
posture table. Over 40 shared ticks per four-second hold, the first
setup reported medians of 1.060 and −0.660 and the repeated setup
reported 1.380 and −0.340, the imposed high and low levels. A generated
XDF separately exercised synchronized export and the signed hold-error
comparison.

#### Score two takes with different displayed calibrations

Record one take with each calibration driving the display. Preassign
the order and keep the same wearer, belt position and tension, Polar
mount, display scale, and block instructions. Use the same names for
corresponding blocks. Export each XDF with its own independent Vernier
reference marks, and finish the blinded airflow review for each take.

```powershell
python analysis/compare_upright_wearer_takes.py --earlier earlier-samples.csv earlier-events.json earlier-export.json --later later-samples.csv later-events.json later-export.json --settle-s 0.25 --max-age-s 0.3 --min-excursion 0.1
```

Pass the files in recording order and use the thresholds chosen before
scoring. The comparison checks the XDF and CSV fingerprints and the
audited display assignment. It uses the earlier take's independent
Vernier marks as the common ruler. The later export's normalized
Vernier levels are converted back to belt force using its saved marks
and then expressed on the earlier ruler. Polar values, display values,
and observation times retain their recorded values. Removing or
adjusting the belt between takes breaks this force-scale comparison.

The report keeps both full take scores and pairs blocks by condition
and name. It shows repeated-minus-first differences in waveform,
peak and trough, breath-depth, four-second hold, and pace measures,
and includes coverage and the measured Vernier hold levels. Missing
metrics and unmatched blocks stay visible. In a generated XDF pair,
the repeated setup improved the tracker high-hold error by **0.20**
setup spans. Both high holds clipped on the display and the displayed
error stayed the same. Check the wearer-visible result before attributing
an improvement in voluntary control to a better tracker output.

The same command accepts two takes recorded with `--order-balanced-setup`.
Use the middle-checked mapping for one take and the qualified
endpoint-checked mapping for the other. The score is `endpoint_minus_middle`
regardless of recording order. An unqualified endpoint is retained in
the audit of a middle-checked take, where its comparison trace is blank.
The endpoint-checked display assignment itself requires qualification.
In generated nine-mark XDF pairs the tracker high-hold error fell by
0.20 spans. It fell by 0.092 spans on the compressed display and stayed
the same when both displayed heights hit the hard ceiling. These are
checks of the comparison pipeline on generated data.

#### Try a robust fit when some calibration leans disagree

The existing table uses the measured height at each marked lean. It
can reject the entire table if the three height ranges overlap. The
robust comparison fits three connected straight segments per breath
level to all the marked leans, with bends set by the smaller leans.
It minimizes total absolute tilt error, keeps each measured upright
anchor fixed, and limits the spacing between fitted breath levels
across the common sideways range. At a fixed posture the frozen map
keeps increasing with measured breath tilt, including beyond the
low and high anchors. It produces the same result for a steady input.

```powershell
python analysis/benchmark_robust_posture_setup.py
```

In 48 setups per condition, the benchmark uses the two archived pilot
packet clocks and generates the tilt movements. Each affected sweep
has one wrong, settled angle out of four lean directions at each
depth and lean size. The error is ±0.018 radians, about one degree.
The separate check sweep applies the same acceptance tests used for the
existing maps. Waveforms and held levels are scored on a third sequence
of imposed motion with four-second plateaus and new lean angles.

| Simulated setup | Median worst hold error, existing → robust fallback | Median minimum depth gain, existing → robust fallback | Setups with waveform r ≥ 0.90, existing → robust fallback |
|---|---:|---:|---:|
| Settled | 0.018 → 0.018 | 0.983 → 0.983 | 48 → 48 |
| Wrong angles in the fitting sweep | 0.378 → 0.261 | 0.556 → 0.740 | 16 → 37 |
| Wrong angles in both sweeps | 0.411 → 0.411 | 0.552 → 0.552 | 0 → 1 |

With errors in the fit only, the original table could be constructed in
7 of 48 setups and the robust table in all 48. The independent check
selected the robust table in 26 setups. On those held sequences, all
26 improved in worst hold error. The overall median signed r rose from
0.862 to 0.958 against the simulated level. With errors in both sweeps
the robust map passed in only one setup.

In the unrestricted comparison, the robust map took over from a
qualified original table once in the settled case, increasing the
worst hold error by 0.096 spans. The fallback shown above keeps the
original table whenever that table wins the existing qualification.
This rule was checked retrospectively on the same simulations. Treat
both variants as benchmark candidates. The original wearer recordings
provide packet timing, and validation against new Vernier and
airflow recordings is still needed.

For a live comparison, add `--robust-lean-fallback` to
`--two-lean-sizes-setup`. The same Polar capture windows fit the
ordinary table and the fallback. The fallback can replace the
`polar_posture_table` readout when the ordinary table loses the
setup check and the robust fit wins on the distinct repeat marks.
The tracker freezes its setup choice before feedback begins.

```powershell
python analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 100 --two-lean-sizes-setup --robust-lean-fallback --quieter-anchor-window --record-raw-osc --csv .for-ai-local/session-polar.csv
```

In the setup sidecar, `robust_lean_fallback` records the ordinary
winner and the fallback outcome. If the robust table takes over, the
sidecar also retains the original table's fit and check. The XDF
export reports which version was used. Keep the comparison outlet
with Vernier and airflow so the direct estimate can be scored on
the same original ticks.

A software loopback with one bad fitting mark selected the robust
table and sustained four generated four-second holds, all beyond the
setup limits. Over 40 shared ticks per hold, the two high holds at
1.38 spans had absolute errors of 0.018 and 0.033 spans, versus
0.048 in both directions for direct tilt. The two low holds at
−0.34 spans had errors of 0.062 and 0.011 spans with the robust table,
versus less than 0.001 for direct tilt. The setup check uses the marked
levels. Independently test high and low excursions in both directions.

#### Check breath gain beyond the setup marks

Fit the usual posture table first. Capture six additional settled marks
just beyond the comfortable low and high guides, once while upright and
once in each lean direction. Repeat all six in a separate sweep. For each
end of the range, estimate how much the response in each lean must change
to match its upright reach. Accept the correction for that end if it
reduces the largest lean error on the fresh repeat and neither lean gets
worse beyond the estimated upright noise. Within the guides, the output
equals the original table. Beyond them, the extra displacement is
multiplied by a fixed positive gain for the measured lean. This preserves
continuous movement past the extra marks and a steady output at steady
tilt. All setup captures use Polar alone.

```powershell
python analysis/benchmark_overrange_posture_setup.py
```

Each condition uses 48 simulated setups with the two pilot packet clocks,
bad lean angles in the original fitting sweep, and clean original repeat
marks. Thirty qualify for an ordinary or robust posture table. Other
setups keep the selected simpler readout and still count in the medians.
The scored sequence has ten new four-second holds, five breath heights at
each of two leans, streamed at 10 Hz from 100 Hz packets. An error of 0.1
spans means a tenth of the distance from the comfortable low to the high
mark. Minimum gain compares the smallest measured depth change beyond
either guide with the imposed change. A gain of 1 reproduces the change.

| Simulated setup | Accepted low / high | Median low-hold error, existing → checked | Median high-hold error, existing → checked | Median minimum gain, existing → checked | Median waveform r, existing → checked |
|---|---:|---:|---:|---:|---:|
| Ordinary response beyond the marks | 28 / 27 | 0.055 → 0.030 | 0.068 → 0.022 | 0.601 → 0.840 | 0.987 → 0.994 |
| Lean changes response beyond the marks | 19 / 29 | 0.147 → 0.115 | 0.085 → 0.045 | 0.465 → 0.532 | 0.974 → 0.985 |
| Same change with one bad low repeat mark | 0 / 29 | 0.147 → 0.147 | 0.085 → 0.045 | 0.465 → 0.512 | 0.974 → 0.980 |
| Ordinary response, repeated posture-linked difference in breath depth | 22 / 26 | 0.055 → 0.129 | 0.068 → 0.125 | 0.601 → 0.647 | 0.987 → 0.980 |

The two ends are checked separately, so a marked angle that disagrees at
the low end can leave a useful correction at the high end. In the last
condition, true depth shifts by ±0.125 spans in opposing leans in both
sweeps. Every accepted correction in that condition increases the error
for its end. Agreement between repeat marks can reflect a repeatable
difference in how the wearer breathes as they lean.

Scores are against imposed simulated movements. The existing pilot
recordings lack the new setup marks. Keep this as a benchmark candidate.
A wearer comparison can use the belt and airflow to check whether the
leaned marks actually reached equivalent depths while keeping the fit
and its repeat check Polar-only.

#### Compare a lean with the upright readings in the same breath hold

Capture one four-second hold per lean direction, starting upright,
leaning gently to one side and returning upright. Repeat both directions
at the other end of the range, then repeat all four holds in a separate
check sweep. Use three 0.8-second windows clear of the two transitions.
For each lean, use the median sample times to interpolate the upright
height at that moment from the two upright windows. Divide the leaned
extension by that interpolated upright extension. Each maneuver supplies
its own upright comparison, so the two holds can start at different
heights.

Each window needs at least 12 finite Polar samples received before its
deadline. A move has to stay at least 0.10 spans beyond its setup guide.
Reject a return that differs from the start by more than 0.08 spans in
height or 0.006 radians sideways. Fit the same positive, fixed gain and
retain the same independent repeat check as in the separate-mark method.

```powershell
python analysis/benchmark_bracketed_lean_setup.py
```

Score 48 paired simulated setups per condition using the two archived
packet clocks. The same fitted posture model, 10 reserved four-second
holds, and streaming readout are used for all methods. Add slow linear
drift during each bracketed maneuver. In the two depth-mismatch
conditions the same 0.125-span difference in opposing lean directions
either persists throughout each hold or occurs only while leaning. In
the failed-return condition, add a 0.14-span shift that persists into one
low return in the check sweep.

| Simulated calibration | Accepted low / high, separate → same breath | Median low-hold error, existing / separate / same breath | Median high-hold error, existing / separate / same breath |
|---|---:|---:|---:|
| Actual change in gain with lean | 15 / 21 → 12 / 21 | 0.151 / 0.111 / 0.116 | 0.083 / 0.065 / 0.065 |
| Depth differs between holds | 20 / 19 → 18 / 18 | 0.055 / 0.135 / 0.050 | 0.072 / 0.120 / 0.071 |
| Depth changes temporarily during the lean | 20 / 19 → 21 / 19 | 0.055 / 0.135 / 0.135 | 0.072 / 0.120 / 0.125 |
| Actual change in gain with one failed low return in the same-breath check | 15 / 21 → 0 / 21 | 0.151 / 0.111 / 0.151 | 0.083 / 0.065 / 0.065 |

Twenty-two setups qualify for a posture table. All 48 count in each
median, including those that retain the simpler mapping. The independent
return check catches the persistent shift. It passes a temporary depth
change that reverses on return. In that condition every accepted
same-breath correction makes hold error worse at its end, while median
waveform r still rounds to 0.974 before and after the correction. Keep
the method experimental and check the whole maneuver with synchronized
Vernier and independent airflow during wearer validation.

#### Check upright calibration marks in reverse order

Capture low, middle, high, high, middle, low, then one final middle mark
in the intended feedback posture. The two captures at each depth are
separated by different amounts of time. Estimate one common drift vector
by regressing each paired change in the Polar gravity direction on its
elapsed time. Accept the correction only when all three pair residuals
are within 6.5% of the measured low-to-high displacement and the drift
predicts the fresh middle direction within the same tolerance. Move the
other marks to the final mark time before fitting the standard static
three-level calibration. The display scale is frozen after setup.

If the checks disagree, use a single pass only when its middle reading
matches the final middle and is closer than the other pass by more than
the tolerance. Otherwise keep the pooled fit. This needs just the Polar
accelerometer and no lean maneuver. The two passes deliberately vary
depth and keep the posture as steady as possible.

```powershell
python analysis/benchmark_order_balanced_calibration.py
```

The paired simulation uses 48 setups per condition, the two original
pilot packet clocks, and 1.5-second marks starting three seconds apart.
It compares two increasing passes with an increasing and a decreasing
pass. Both use the same seven marks and final middle anchor. Test
conditions include slow linear tilt drift in two directions, a
0.23-span upward shift of every second-pass mark, and a 45% wider
second-pass breathing range around the same middle. Score ten later
four-second holds at a fixed known posture, including levels outside
the marked range. One setup span is the comfortable low-to-high range.

| Simulated calibration | Reversed order, pooled low / high error | Reversed order with both checks, low / high error | Drift accepted / single pass, of 48 |
|---|---:|---:|---:|
| Settled | 0.001 / 0.001 | 0.003 / 0.002 | 48 / 0 |
| Linear drift | 0.484 / 0.263 | 0.002 / 0.003 | 48 / 0 |
| Second pass shifted upward | 0.244 / 0.153 | 0.002 / 0.001 | 0 / 48 |
| Second pass used a wider range | 0.151 / 0.151 | 0.151 / 0.151 | 0 / 0 |

With the upward shift, checking paired changes alone accepted the wrong
drift for 24 of 48 same-order setups and zero reverse-order setups. The
final middle check selected the original pass in all 48 with either order.
It could not identify which ends were more accurate when only the range
changed and both middle readings agreed. Median minimum beyond-guide
gain in that condition was 0.815 with the reversed setup, even though
median waveform r was 0.998. Both figures use the simulated truth.
The original pilots do not contain matching seven-mark captures. To test
transfer to a wearer, use independent Vernier and airflow and inspect
both later peak and trough heights and four-second holds.

#### Check both ends of the upright calibration range

After the two passes, add fresh low and high captures before the final
middle mark. Candidate scales come from the drift fit, the pooled fit,
and each eligible single pass on the original captures.
The drift fit needs the previous pair and final middle checks. The
other fits need their earlier middle readings to agree with the final
one. Translate the two fresh captures to the final mark time only for
the drift fit, using its frozen drift vector.

A scale qualifies if it reads both fresh marks within 0.065 spans of
their intended 0 and 1 levels. Choose the qualifying scale with the
smallest error at its worse end. If none qualifies, label the setup
unqualified and retain the original estimate for scoring when available.
The extra marks select a mapping fitted on the previous captures. That
mapping keeps its slopes and extends beyond the feedback guides.

```powershell
python analysis/benchmark_order_balanced_calibration.py --check-endpoints
```

Test the same 48 generated setups with archived packet timing and
match all readouts on ten later four-second holds. Compare the version
using the final middle only with the one that also uses the fresh low
and high. Both use the same final middle at the same time. To check a
failure of the new method, repeat the second pass's 45% wider range
in the fresh marks, or give the fresh low and high readings different
degrees of widening.

| Reverse-order simulation | Median low / high error with middle check | Median low / high error with fresh endpoints | Choices by the endpoint check, out of 48 |
|---|---:|---:|---|
| Settled | 0.003 / 0.003 | 0.002 / 0.001 | All qualified |
| Linear drift | 0.002 / 0.003 | 0.002 / 0.003 | 48 drift fits |
| Second pass shifted upward | 0.002 / 0.002 | 0.002 / 0.002 | 48 first passes |
| Second pass wider, original range repeated | 0.151 / 0.151 | 0.002 / 0.002 | 48 first passes |
| Second pass wider, wider range repeated | 0.151 / 0.151 | 0.255 / 0.254 | 48 second passes |
| Second pass wider, mixed range in the fresh marks | 0.151 / 0.151 | 0.151 / 0.151 | 48 unqualified |

Both comparisons in the table provide an estimate in every setup. The
unadjusted pooled fit is unavailable in 13 of the 48 reverse-order
drift setups because its marked levels overlap. The drift fit qualifies
in all 48. In the repeated-wider case, the minimum gain beyond the
guide fell from 0.814 to 0.688, while waveform r stayed at 0.998.
These are simulated levels. Use Vernier and independent airflow during
every setup mark and later held level in the wearer comparison. The fit
and its qualification can remain Polar-only.

#### Give repeated upright marks equal weight

Each low or high mark now contributes its own median gravity direction.
The paired directions are averaged with equal weight. The calibration
still checks the central half of every mark for overlap between adjacent
levels. Use `--pool-samples` with either benchmark command to reproduce
the original method of pooling all the samples before taking a median.

A controlled two-pass example used 24 samples per mark. Moving one extra
identical sample per mark from the first pass to the second changed the
original high-hold estimate from 1.380 to 1.107 spans and the low-hold
estimate from −0.340 to −0.079. With equal mark weights both versions read
1.218 and −0.186. When the second pass used a wider range in the
48 nine-mark simulations, equal weights lowered the middle-only errors
from 0.197 and 0.235 to 0.151 spans each. The endpoint fit still chose
the wider scale when both fresh marks repeated the same error.

#### Check for a posture step between calibration marks

When the usual nine-mark setup leaves the endpoint fit unqualified,
compare a calibration that allows one lasting shift between the first
six marks. For each possible boundary, estimate the common change in
unit gravity direction from repeated marks taken on different sides.
Require at least two levels to span the boundary. The estimated shift
must be larger than 6.5% of the observed low-to-high displacement, and
the repeated mark differences must agree with the step within that
same tolerance. Move the earlier marks into the final orientation
and fit a static scale with equal weight per mark. The fresh middle,
low and high all check that fit. During tracking, held tilt keeps the
same height, and the scale extends beyond the setup marks.

```powershell
python analysis/benchmark_setup_posture_step.py
```

Use the two original Polar packet clocks and 48 simulated setups per
condition. The fixed shift is 0.015 radians forward. The simulated
wearer then holds ten new levels for four seconds at the final
posture. One control applies the equivalent 0.30-span change to
later setup depths alone. It produces the same setup acceleration as
the corresponding posture shift, with different held-level ground truth.
A separate check asks for an incorrectly high fresh endpoint.

| Simulated calibration | Usual fit qualified, of 48 | Step fit selected, of 48 | High-hold error, usual → with step | Low-hold error, usual → with step |
|---|---:|---:|---:|---:|
| Settled | 48 | 0 | 0.001 → 0.001 | 0.002 → 0.002 |
| Posture shift before the first high | 48 | 0 | 0.002 → 0.002 | 0.001 → 0.001 |
| Posture shift between the two highs | 48 | 0 | 0.002 → 0.002 | 0.001 → 0.001 |
| Posture shift just after both highs | 0 | 48 | 1.230 → 0.002 | 0.001 → 0.002 |
| Posture shift just before the last low | 0 | 0 | 1.231 → 1.231 | 0.190 → 0.190 |
| Breath depth shifts just after both highs | 0 | 48 | 0.480 → 0.299 | 0.299 → 0.299 |
| Posture shift before the first high, fresh high is too high | 0 | 46 | 0.002 → 0.307 | 0.001 → 0.002 |

Errors are median absolute error over the generated holds in setup
spans across all 48 setups in each condition. The usual score shows
the available middle-checked estimate when the endpoints are
unqualified. With a posture shift after both high marks, all 48 step
fits identified the correct boundary. The last-low shift spans only
one repeated level. In the breath-depth control, median r reached
0.998 while both held levels remained about 0.30 spans off. With an
incorrectly high check, all 46 accepted fits chose the wrong boundary.
Keep this comparison experimental. Use synchronized Vernier and
airflow through all setup and hold marks to test the ambiguity in a
wearer recording.

#### Repeat the endpoint that separates competing setup fits

When the usual nine-mark setup leaves the endpoint fit unqualified,
compare the gravity directions predicted at the low and high marks
by the plausible step fits and the available middle-checked fit.
Request one fresh mark at the end where the predictions differ most.
Request it only when their spread exceeds twice the usual endpoint
tolerance. Keep that mark separate from the captured fitting data.

Check the ordinary fit first, using the new mark in place of the old
one. A step fit requires both readings of the repeated level to agree
with it, along with the other endpoint and middle. Freeze the selected
scale before tracking. An unresolved setup keeps the original unqualified
estimate for comparison in the benchmark.

```powershell
python analysis/benchmark_setup_endpoint_recheck.py
```

Use the two original Polar packet clocks, 48 setups per condition, and
the same ten generated four-second holds as in the posture step test.
Generate the additional mark on a fresh segment of archived packet
timing. Include cases where the original depth error disappears on the
repeat and cases where it happens again. This tests whether the added
mark provides new information about the intended range.

| Simulated calibration | Retakes, of 48 | Rechecked decision | High-hold error, single step test → with retake |
|---|---:|---|---:|
| Settled or posture shift before or between the high fitting marks | 0 per case | 48 original fits per case | 0.001–0.002 → 0.001–0.002 |
| Posture shift after both high marks | 48 | 48 correct step fits | 0.002 → 0.002 |
| Posture shift just before the last low | 0 | 48 unqualified | 1.231 → 1.231 |
| Breath depth changed and the high retake returned to the intended depth | 48 | 48 ordinary fits after the retake | 0.299 → 0.480 |
| Breath depth changed and the retake repeated that change | 48 | 48 false step fits | 0.299 → 0.299 |
| Original high check too high, fresh repeat at intended depth | 48 | 48 ordinary fits after the retake | 0.307 → 0.002 |
| Original high check too high, fresh repeat makes the same error | 48 | 36 wrong step fits, 12 unqualified | 0.307 → 0.307 |

Every retake in these simulations was a high mark. A mirrored unit test
also selected a low mark when the fits disagreed more there. In the clean
repeat of an isolated high error, low-hold error was 0.001 spans and
the smallest beyond-guide gain was 0.997. The retake can restore an
ordinary fit even when the remaining low mark still represents a wrong
depth. That accounts for the 0.480-span high error in the depth-change
condition. The method remains experimental. Independently score both ends
of the setup, four-second holds, chosen depth changes, and uncued pace
in the wearer recording to test that remaining failure mode.

#### Record the upright range check live

Run the nine-mark setup with Polar Stream Mini sending raw acceleration.
The recorder prompts for low, middle, high, high, middle, low, then
fresh low, high, and middle. Remain in the intended feedback posture
and return to comfortable breathing between marks.

```powershell
python analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 100 --order-balanced-setup --record-raw-osc --csv .for-ai-local/session-polar.csv
```

By default the display uses `polar_upright_middle_checked` when that
scale is available. To assign the endpoint-checked feedback in a
counterbalanced take, add
`--feedback-mapping polar_upright_endpoint_checked`. This assignment
requires both fresh endpoints to qualify. The comparison outlet streams
both traces on every emission tick. An unavailable estimate appears as
a missing value. The setup sidecar stores all nine capture windows, the
median sample times used for the fit, the two calibration records, and
the endpoint decision and repeated-mark weighting. A failed repeat check
leaves the endpoint output blank throughout the take. Use the same
weighting for both assignments in a paired comparison. Earlier recordings
without the weighting field are identified as sample-pooled.

Capture the comparison outlet with the raw Polar stream, displayed
feedback, Vernier, and independent airflow. Use the existing
[synchronized export and scoring procedure](#prepare-a-wearer-control-xdf-for-scoring).
The export preserves the endpoint decision, and the scorer compares
held heights on the shared Vernier samples. Assign the other mapping
in a separate take to test how seeing it changes voluntary breathing.
Use the [paired-take scorer](#score-two-takes-with-different-displayed-calibrations)
to compare on one independent Vernier scale. Independent Vernier and
airflow can also evaluate whether each of the nine requested levels was
actually repeated.

A software loopback sent native-rate generated OSC packets and recorded
at least 39 shared ticks on each of two four-second plateaus. The
endpoint-checked readout held 1.380 and −0.340 spans with less than 0.003
spans of movement.
The middle-checked readout held 1.218 and −0.186 when the middle check
alone left the two calibration ranges ambiguous. Both readings went
missing during packet loss and recovered on new packets. An XDF fixture
verified the shared timestamps, held-height score, and the missing output
when endpoint qualification fails. Wearer validation remains pending.

### Compare packet timing during live tracking

Enable the raw accelerometer OSC output in Polar Stream Mini and send it
to the tracker on the same PC. Use the actual OSC address and configured
native sample rate. For example, with a stream named `H10_ACC` at 200 Hz, run

```powershell
uv run analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 200 --csv session-polar.csv --feedback-mapping polar_packet_lead
```

The receiver listens on loopback port 9000 by default. Each OSC message
carries one complete accelerometer notification with the strap's timestamp
and its XYZ samples in mg. In the archived three-axis LSL streams, about 18%
of inferred packet boundaries had exactly normal sample spacing. Inlet pull
sizes and timestamp jumps alone cannot reliably identify the hardware packets.
[Mini's OSC packet format](https://github.com/GeorgeFejer91/Polar-Mini-Stream/blob/7c002cc4005106d5f90cf4dd0f08179b4c64259b/crates/polar-h10-output/src/osc.rs#L64-L88)

Mark comfortable low, middle and high levels using the H10 alone.
Both branches map those three angles to 0, 0.5 and 1, continue past
the outer levels and smooth the latest 120 ms of acceleration with a
0.12 s time constant. The direct branch follows the measured level.
The timing branch uses device-time differences to estimate a slope from up
to three packets. A slowing movement reduces the slope. A reversal cancels
an older opposing trend and equal successive levels clear the adjustment.
The branch adds the slope times the time since local receipt plus 0.2 s,
limited to ±0.25 of the full setup excursion. This limit applies to the
added correction. Both branches retain the full measured range.
[Packet readout](polar_packet_readout.py)

Use `--feedback-mapping polar_direct` for direct feedback (the default).
For either choice, record the raw sensors, `respyra_polar_control`,
`respyra_polar_comparison` and the display stream in LabRecorder.
The comparison contains direct and timing-adjusted values at every shared
10 Hz emission. The setup JSON records the active display mapping and
timing settings. The accompanying `.packets.csv` records each decoded
tracking datagram's original integer device timestamp, local receipt
and sample count. In this mode the primary outlet's sample time is the
local receipt proxy. The clocks have different origins and the absolute
latency of the first packet is unknown. A device clock restart requires
a fresh session. Both estimates suppress output when the expected packet
cadence is unconfirmed or the 0.75 s freshness check fails.
[Shared-clock export](#prepare-a-wearer-control-xdf-for-scoring)

In two independent software loopbacks, one per display assignment, 114
OSC datagrams of varying sizes yielded 208 paired ticks each. The timing
term reached +0.25 on rises and −0.25 on falls. Both branches settled at
1.90, 0.50 and −0.50 during four-second holds, went missing during a
1.6 s dropout and resumed at 0.50. These checks cover known sensor input.
Wearer-directed H10–Vernier validation still requires independent paired
hold, depth and pace observations. [Development protocol](../preregistration/respyra-h10-validation.md#wearer-directed-bio-responsiveness-development-block)

### Compare shorter packet readouts in a live recording

```powershell
uv run analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 200 --short-packet-comparison --output-hz 50 --csv session-polar.csv --feedback-mapping polar_packet_short_lead
```

For the [straight-back delay comparison](../docs/polar-tracking/control/index.md#how-do-late-or-missing-packets-affect-the-back-strap-signal),
use `--feedback-mapping polar_packet_short` and omit `--output-hz 50` to
reproduce the selected 30 ms readout at 10 Hz. The recorded comparison
still includes all four readouts.

Keep the same three Polar-only setup anchors for all four readouts.
Record `respyra_polar_control` and `respyra_polar_comparison` in
LabRecorder, with the independent measurement and marker streams.
The comparison stream contains `polar_direct`, `polar_packet_lead`,
`polar_packet_short`, and `polar_packet_short_lead`, in that order.
The mapping flag selects the displayed value. The setup JSON records the
choice and the requested output rate. All four values share each emission
tick. Omitting `--output-hz 50` uses the 10 Hz default. The opt-in rate
applies to the three-level OSC packet setups. It lets the tracker update
more often between packets. The configured H10 sampling rate and packet
arrival schedule stay the same.

At 200 Hz, the short direct readout averages the last six confirmed
samples. The short prediction also checks the preceding two groups
of six. If both changes point the same way, it uses the smaller
slope times packet age plus 15 ms. The correction stays within a
quarter of the setup excursion. The underlying level extrapolates
past the setup anchors and a stable input clears the trend. The same
implementation runs the [modeled mount replay](#replay-the-weighted-mount-through-the-live-packet-tracker).

A Windows loopback sent synthetic 200 Hz acceleration in packets of
34–38 samples through OSC and LSL. At the 50 Hz setting, the tracker
logged 1,020 emissions at 49.0 Hz and the native feedback window showed
49.1 distinct updates per second over a 13-second interval. All four
readouts sustained the same high, middle and low levels, blanked during
an injected packet gap, and recovered together. These figures describe
software emissions and buffer swaps. H10-to-screen timing and physical
hold tracking still need measurement.

The [bench scorer](#score-the-combined-strip-bench) and
[wearer-recording export](#prepare-a-wearer-control-xdf-for-scoring)
check the original ticks and require the selected output and dropout
masks to match before scoring alternative readouts. A synthetic XDF
check retained all four 50 Hz readouts and the links to the displayed one.

### Calibrate the drum around its measured shaft

For a fixed-axis drum, run the usual three-level packet setup with
`--rotor-axis-setup`. Mark low, middle, and high drum positions while the
fixture is steady. The only recorded input to setup and tracking is Polar
acceleration. The independent strap and drum gauges are inputs to bench
scoring. [Bench setup command](../experiment/polar-linkage-bench/README.md#calibrate-the-wide-drum-at-an-inclined-shaft)

Use the median direction of gravity from each mark. The three directions
define a plane perpendicular to the shaft. Project the middle gravity
direction into that plane and use its orthogonal direction for signed
rotation. The tracker takes `atan2` of each received vector in this basis
and applies the same two anchor slopes beyond setup. The setup rejects a
gravity arc whose middle-to-chord distance is below 0.005 of gravity or
whose projection perpendicular to the shaft is below 0.20 of gravity.
Those checks qualify the setup geometry. The projection preserves an angle
as the component along the shaft varies. Motion that changes the projected
angle still changes the readout.
[Accelerometer inclination geometry](https://www.analog.com/en/resources/app-notes/an-1057.html)

Run `python analysis/benchmark_rotor_axis_setup.py`. Set the three marks
at −4, 0, and +4 mm on the 15 mm radius. Simulate ±20 mm plateaus with
four-second holds and 0.48 mm reversals. All displacements refer to the
drum cord. Rotate the virtual sensor frame
and add 2 mg of Gaussian noise per axis before rounding to 1 mg. Pass the
same generated 200 Hz samples to both calibrations in 36-sample packets,
with uneven delivery and a 50 Hz readout using the last 30 ms of each
completed packet. Summaries are medians over 12 deterministic trials per
condition. The endpoint hold 95th-percentile error uses the final three
seconds of both full-travel holds.

| Shaft inclination | Endpoint hold error, default / fitted axis | Smaller retained reversal, default / fitted axis |
| --- | ---: | ---: |
| Horizontal | 0.049 / 0.048 mm | 0.475 / 0.475 mm |
| 15° fixed | 0.213 / 0.052 mm | 0.466 / 0.475 mm |
| 30° fixed | 0.900 / 0.079 mm | 0.432 / 0.475 mm |
| 45° fixed | 2.135 / 0.115 mm | 0.345 / 0.472 mm |
| 60° fixed | 3.679 / 0.165 mm | 0.222 / 0.471 mm |
| 30° ± 12° | 2.970 / 0.090 mm | 2.597 / 0.494 mm |
| 45° ± 12° | 5.888 / 0.143 mm | 4.236 / 0.460 mm |

At 45° ± 12°, the median movement range within a held endpoint went from
7.177 to 0.172 mm. The larger apparent reversal from the default calibration
in the varying-inclination condition included movement caused by changing
inclination. These are modeled fixture displacements. The hardware test still
needs to measure play, friction, linear acceleration, and movement of the
support in the measuring plane.

A local OSC-to-LSL loopback drove the fitted setup with quantized XYZ at
45° ± 12°. The live last-30-ms readout held at +20.027 and −20.019 mm at
the two endpoints, and the two 0.48 mm movements settled at 0.477 and
0.468 mm. Each settled range was below 0.034 mm. The readout blanked
during a packet gap and recovered at the commanded neutral position.

### Check axis gain and cross-axis errors on the Polar drum

```powershell
uv run analysis/benchmark_sensor_affine.py
uv run analysis/benchmark_sensor_affine.py --captures six-face.json
```

Take the median XYZ reading in each of six stationary orientations. Average
the face medians to estimate the sensor zero, and use half the difference
between each opposite pair to estimate its one-gravity response. Test four
fixed corrections, from leaving the readings as measured to subtracting the
zero and inverting the full three-axis response. Fit the three rotor marks
at −4, 0, and +4 mm after correcting XYZ. Both setup and live tracking use
Polar alone. [Analog Devices six-position calibration](https://www.analog.com/en/resources/app-notes/an-1057.html)

The simulation imposes zero offsets of `[18, -13, 9]` mg and multiplies
ideal gravity row vectors by the following response matrix before adding
2 mg sample noise and rounding to whole mg. These are imposed stress
parameters. Measurements from a physical H10 are still needed.

```text
[[ 1.035,  0.017, -0.022],
 [ 0.024,  0.968,  0.011],
 [-0.015,  0.019,  1.020]]
```

Compare nominal, 1° and 3° errors in placing each training face, with the
error direction drawn independently for each face. Reserve four oblique
gravity directions to check the correction. Use the same drum movements
and delivery clock for all modes, with 36 samples per packet at 200 Hz,
50 Hz display updates and the latest 30 ms of the completed packet. The
table gives median results across eight runs when inclination varies from
18° to 42°. Each run measures the 95th-percentile absolute height error in
the settled portions of the ±20 mm holds and the smaller of the two
observed changes after a commanded 0.48 mm reversal.

| Setup face error | Raw hold error | Offset and gains hold error | Full correction hold error | Full correction retained reversal |
| --- | ---: | ---: | ---: | ---: |
| 0° | 0.889 mm | 0.418 mm | 0.100 mm | 0.478 mm |
| 1° | 0.889 mm | 0.406 mm | 0.212 mm | 0.438 mm |
| 3° | 0.889 mm | 0.416 mm | 0.526 mm | 0.354 mm |

Waveform correlation was about 0.999 across corrections. At 1°, full
correction reduced the range within the held endpoints from 0.345 to
0.097 mm and increased the smaller measured reversal from 0.401 to
0.438 mm. Choosing the correction with the smallest worst direction error
in the reserved poses selected full correction in 7 of 8 runs at 1° and
the simpler offset and gains in 7 of 8 runs at 3°. That choice yielded
median hold errors of 0.260 and 0.416 mm, respectively.

In a second simulation, 24 held-out recorded Vernier traces drove the
virtual drum as known displacement at 8 mm per displayed span. Full
correction raised the simulated sensor's signed Vernier correlation from
0.9871 to 0.9887 and PLV from 0.9989 to 0.9995. Peak and trough errors on
Vernier turns fell from 0.024 and 0.019 spans to 0.022 and 0.014 spans. This
isolates errors introduced by the virtual rotor and accelerometer. It leaves
the transfer from breathing to physical drum motion and the wearer's
control with Polar feedback to be measured.
[Physical capture procedure](../experiment/polar-linkage-bench/README.md#audit-the-sensor-in-six-stationary-orientations)

### Fit drum sensor calibration without measured pose angles

```powershell
uv run analysis/benchmark_sensor_affine.py
uv run analysis/benchmark_sensor_affine.py --stationary stationary-poses.json
```

A stationary accelerometer should read the same gravity magnitude in any
orientation. Fit a surface to the median XYZ readings from 18 stationary
poses. The simulation uses six face directions and 12 edge directions,
with independent placement errors on all 18. The fitter receives only the
readings. The six labeled poses also feed the earlier full correction,
which expects the stated directions to be exact.

In units of gravity, solve `xᵀQx + lᵀx = 1` for the six entries of the
symmetric quadratic matrix `Q` and three entries of `l`. The center is
`b = −Q⁻¹l/2`. Subtract it and multiply by the positive square root of
`Q / (1 + bᵀQb)` to convert the fitted ellipsoid into a sphere. Reject
rank-deficient layouts, a singular value ratio above 100 in the pose
design, or a nonpositive quadratic form. The fit identifies the calibrated
magnitudes and angles between readings up to a common rotation. The three
rotor marks define the readout in the corrected axes, so a common rotation
of all three marks and later readings leaves the reported drum angle
unchanged. [Ellipsoid calibration method](https://www.st.com/resource/en/design_tip/dt0059-ellipsoid-or-sphere-fitting-for-sensor-calibration-stmicroelectronics.pdf)

Use the same imposed sensor response, eight runs, 200 Hz packets, latest
30 ms readout, four-second holds, 0.48 mm reversals and changing shaft
inclination as the six-face test. The reserve set has four oblique poses
omitted from fitting. The six-face comparator and magnitude fit use six
and 18 training poses respectively.

| Pose placement error | Raw hold error | Six-face full correction hold error | Magnitude fit hold error | Magnitude fit retained reversal |
| --- | ---: | ---: | ---: | ---: |
| 0° | 0.889 mm | 0.100 mm | 0.103 mm | 0.478 mm |
| 1° | 0.889 mm | 0.212 mm | 0.100 mm | 0.477 mm |
| 3° | 0.889 mm | 0.526 mm | 0.099 mm | 0.478 mm |
| 8° | 0.889 mm | 1.333 mm | 0.100 mm | 0.477 mm |

Across those settings, the median worst gravity-magnitude error in the
four reserved poses was 0.53 to 0.74 mg. In the 24-trial Vernier-driven
simulation at 1° setup-pose error, the magnitude fit reached signed r of
0.9888 and PLV of 0.9996, with rise and fall gains of 0.958 and 0.955. Peak
and trough errors were 0.022 and 0.014 spans. These are virtual drum
results. The bench audit can report fit quality on stationary readings
from an actual H10. Gauge-measured holds and the Polar-feedback wearer
test still need to be recorded.
[Stationary capture format and check](../experiment/polar-linkage-bench/README.md#calibrate-using-stationary-poses-without-measured-angles)

### Capture calibration poses directly from Polar OSC

Run `capture_polar_calibration.py` with Polar Stream Mini's raw ACC
address and native rate. Set the unmounted H10 to the prompted six face
orientations, 12 edge orientations, and then four corner orientations.
The command records 1.5 seconds per pose by default, using the same
receipt-time window and packet-cadence checks as the tracker's marked
setup. It checks whether the 95th percentile of each sample's XYZ distance
from the window's median vector exceeds 15 mg. That test detects changes
in orientation as well as changes in gravity magnitude. Lost transport or
an unstable window prompts another attempt at the same pose.

The command saves the raw XYZ windows and their measured spread, with
four check windows reserved outside the fit. Run the existing stationary
audit on that JSON and use its calibration with the same unit in the
live tracker. A local OSC loopback sent 200 Hz packets with an imposed
sensor error. The capture requested another attempt for a moving pose,
saved all 22 stationary windows, and passed them to the audit. On the
four reserved windows, the worst gravity magnitude error went from 31.87
to 0.68 mg. Loading that fit into the live tracker for a separate
simulated drum run reproduced all 1,519 captured updates exactly after
XDF export. On the same packets, settled hold error at the 95th percentile
went from 1.58 to 0.080 mm. [Capture and fitting commands](../experiment/polar-linkage-bench/README.md#calibrate-using-stationary-poses-without-measured-angles)

### Run the rotor sensor correction on live packets

Send the stationary calibration audit output to `--rotor-sensor-calibration`
with `--rotor-axis-setup` on the single-H10 OSC tracker. The tracker
subtracts the frozen XYZ bias and applies the response matrix to each
setup capture and to each received packet. Averaging, freshness checks and
the three-mark angular mapping then use the corrected rows. The setup
JSON preserves the frozen coefficients, the original three marked
captures and the angular scale. The raw LSL outlet preserves the OSC bytes
before correction, with the original packet receipt times and device
timestamps.

The bench scorer and wearer export rebuild the corrected angular scale
from the three raw setup captures. A mismatch with the recorded scale
invalidates exact replay. The audit applies the same correction to each
packet at the recorded inference tick and verifies the selected level,
comparison levels, availability and receipt times. This makes the live
correction directly testable against a synchronized physical gauge and,
in a wearer session, against Vernier and independent airflow.

A local OSC-to-LSL rehearsal supplied 200 Hz packets with imposed axis
errors and ±12° shaft motion. On the same packets and measured tracker
ticks, settled hold error at the 95th percentile fell from 1.56 to 0.085 mm.
The two commanded 0.48 mm reversals were read as 0.490 and 0.498 mm. The
XDF audit reproduced all 1,519 captured tracker ticks exactly, including
missing values during the simulated packet gap. The drum travel was
generated in software.
[Live setup and capture command](../experiment/polar-linkage-bench/README.md#calibrate-using-stationary-poses-without-measured-angles)

### Compare the correction with uncorrected Polar on the same recorded ticks

One calibrated rotor take is enough to compare the two signal estimates.
Rebuild a second rotor scale from the original, uncorrected captures at
the same three marked positions. Run the same packet readout that supplied
feedback, including the selected averaging window and timing method, on
the recorded packets before the XYZ correction. Both outputs use the
original inference and emission times. The recorded minimum setup angle
also applies to the uncorrected fit. If its marks fail qualification, the
audit reports the reason and keeps the calibrated result.

For `check_back_strap_bench.py`, use `matched_sensor_calibration_scores`
in the packet comparison. Both scores use the same usable Polar ticks and
the same independent displacement gauge. For `export_wearer_control.py`,
the replayed trace is `rotor_without_sensor_calibration`. Use
`common_rotor_waveforms` from `score_wearer_control.py` to compare each trace
on shared Vernier ticks. With cycle scoring enabled, the shared comparison
also scores phase locking and rise and fall depth on complete observed
breaths. The wearer sees the calibrated signal during this recording. The
reconstructed trace tests measurement differences on the recorded motion.

Reusing the software OSC rehearsal and a simulated gauge stream gave
1,446 shared finite Polar ticks out of 1,519 audited ticks. In the last
second of the four-second high hold, the 95th-percentile absolute height
error fell from 0.601 to 0.089 mm. At the low hold it fell from 0.990 to
0.081 mm. Physical measurement and a wearer-directed recording remain
pending.
[Bench scoring procedure](../experiment/polar-linkage-bench/README.md#calibrate-using-stationary-poses-without-measured-angles)

### Separate drum quantization, packet variation, and linkage play

```powershell
uv run analysis/benchmark_rotor_quantization.py
```

Use the 15 mm drum over ±20 mm of travel. Compare shafts inclined
0°, 30°, and 60° from horizontal, with the shaft aligned to one Polar
axis or equally inclined to all three axes. For each of three static
sensor zero offsets, solve for every drum angle where any gravity
component crosses a half-milligravity boundary. The intervals between
crossings produce identical rounded XYZ codes. Across all intervals
sharing a code, the midpoint between their extreme angles minimizes
the worst position error if only that code is known.

| Shaft inclination | Largest indistinguishable drum change | Worst ordinary angle error | Worst code-midpoint error |
| --- | ---: | ---: | ---: |
| 0° | 0.021 mm | 0.011 mm | 0.011 mm |
| 30° | 0.024 mm | 0.013 mm | 0.012 mm |
| 60° | 0.042 mm | 0.022 mm | 0.021 mm |

These are worst cases across both sensor orientations and the three
static offsets. At 60° the same code hid a 0.020 mm move at up to 29%
of uniformly spaced start positions. Aligning the shaft diagonally
made little difference to the worst ambiguous width. The clean model
knows the shaft geometry and sensor zero. Code-midpoint decoding is
a bound on this clean model rather than a tested solution to noise
or physical dead travel.

Extract native XYZ from the marked early rest in each original Polar
pilot. Remove a quadratic trend over 151 samples (1.51 s) within
continuous runs, then reuse contiguous sequences of 24 completed
36-sample packets. This preserves variation in the packet means.
The recorded residual RMS was 2.2–3.6 mg across axes for Pilot 1 and
4.8–10.4 mg for Pilot 2. After averaging whole packets it was
0.36–0.99 and 0.79–1.66 mg. These residuals include real chest
motion. They are added to the modeled gravity vector before rounding
and do not measure analog sensor noise on a fixed shaft.

At 100 Hz, average the final 30, 120, or 360 ms of each complete
packet and read the angle in the known shaft plane. Simulate 0.15 s
reversals in both directions near −19.5, 0, and +19.5 mm, with a
matched fixed-length control using the same residual sequence.
Each setting has 72 pairs per pilot. Command lengths are expressed
as ideal drum travel before play. Begin on the loaded flank so that
reversing consumes the full play before moving the drum. Check
movement and control medians in the fourth second, requiring gain
from 0.80 to 1.20 and absolute control movement ≤20% of the command.
For a timely pass, half the requested movement must also appear on
two consecutive packet outputs by one second, with no corresponding
false step in the control. Release occurs at packet completion in
this model, before any additional BLE or screen delay.

| Modeled reversal play | 0.240 mm command, 30 ms average | 0.240 mm command, 120 ms average | 0.240 mm command, 360 ms average |
| --- | ---: | ---: | ---: |
| 0.000 mm | 109 / 144 | 132 / 144 | 141 / 144 |
| 0.025 mm | 91 / 144 | 122 / 144 | 135 / 144 |
| 0.050 mm | 52 / 144 | 56 / 144 | 46 / 144 |
| 0.100 mm | 1 / 144 | 0 / 144 | 0 / 144 |

The table gives timely passes for the cardinal shaft at 30°. With
0.050 mm play and whole-packet averaging, the 0.320 mm command
passed 131/144, compared with 46/144 for 0.240 mm. These commands
are the ideal drum displacements of the same 0.48 mm tape step
through 3:2 and 2:1 reduction, respectively. With 0.100 mm play,
the 2:1 option retained about 58% of that step and the 3:2 option
about 69%. Retaining 80% in the ideal play model allows at most
0.048 mm at 2:1 or 0.064 mm at 3:2 before allowing for sampling
and support motion. Measure actual play with independent gauges on
the tape and drum, then compare the packet averages from the same
raw recording. This does not establish a Polar–Vernier waveform
score or an actual wearer hold.

### Correct drum height from the tilt along its shaft

```powershell
uv run analysis/benchmark_rotor_support_correction.py --data <standing-archive>
```

Use the straight back path, the front-to-back shaft, 3:2 reduction, 15 mm
drum radius and 0.10 mm drum play. Calibrate the three marked drum positions
from Polar XYZ. In the fitted frame let `x` and `y` span the plane of drum
motion and let `z` lie along the shaft. `atan2(y, x)` gives drum angle and
`atan2(z, hypot(x, y))` gives the inclination of the shaft. Turning the drum
changes the first angle and leaves the second angle unchanged at fixed support
orientation. A support rotation about the shaft can change the drum angle
with the same inclination. The accelerometer alone cannot distinguish that
motion from turning the drum.

Fit the apparent drum angle versus inclination relative to the neutral
middle mark while the drum is locked. Use an angular ridge of 0.5° in the
denominator and limit the slope to ±3. With under 0.5° of observed
inclination change in the setup, use zero correction. Multiply the slope
by the current inclination change and subtract the result from the drum
angle. Compare half and full correction to the same uncorrected readout.
Apply the adjustment to each completed packet's XYZ readings before the
last-30-ms estimate. The slopes between the three anchors continue past their
setup levels. No reference waveform or future Polar sample enters tracking.

In the virtual mount, use the initial standing support trajectory as the
motion during a locked calibration. Use held-out people for the later
tests. Transfer either one quarter or all of measured support changes in
both angles to the modeled shaft. Add 2 mg of Gaussian noise during the
locked capture and replay and quantize simulated XYZ to whole mg. Model
200 Hz, 36 samples per notification, variable packet delay and 10 Hz output.
Use the same quantized samples, fit scale and delivery for all three
readouts. Spirometry supplies the standing waveform and depth comparisons.
A second test imposes the same measured support movement on a 0.48 mm
reversal and a fixed-length control. Passing requires a displayed step of
at least 0.24 mm in the correct direction sustained for 0.20 s by one
second, at least 0.24 mm settled, and zero sustained false crossings of
the same threshold in the four-second control.

| Support motion transfer | Successful pairs, no / half / full correction | False control steps, no / half / full correction | Spirometry r, no / half / full correction |
|---|---:|---:|---:|
| Quarter | 441 / 442 / 442 of 444 | 0 / 0 / 0 | 0.820 / 0.820 / 0.820 |
| Full | 356 / 354 / 352 of 444 | 29 / 36 / 34 | 0.819 / 0.819 / 0.819 |

The waveform scores summarize 39 standing trials from 13 reserved people.
At quarter transfer, all three readouts reached phase locking of 0.873
and per-breath depth r of about 0.705. With full transfer, applying the full
correction changed peak/trough error from 0.431/0.459 to 0.432/0.462 setup
spans. These results favor insulating the support mechanically in the
physical comparison.

An imposed oblique lean that matched the locked setup reduced the worst
last-two-second error of the ±12 mm strap holds from 2.447 to 0.570 mm
with full correction. When the imposed lean paired the same change in
inclination with the opposite apparent drum rotation, full correction
increased the error from 2.463 to 4.372 mm. These examples describe the
specified simulated motion. A physical comparison requires locking the
actual drum and measuring shaft angle, strap length and body motion
independently.
[Standing camera and spirometer recordings](https://salford-repository.worktribe.com/output/5333692/accuracy-of-depth-camera-estimations-of-tidal-volumes)
· [Accelerometer inclination geometry](https://www.analog.com/en/resources/app-notes/an-1057.html)

### Check acceleration from an H10 mounted away from the axle

```powershell
uv run analysis/benchmark_rotor_sensor_offset.py --data <circumference-flow-root>
```

A rotating sensor mounted away from its axle feels both an inward
acceleration proportional to the square of angular speed and a sideways
acceleration proportional to angular acceleration. In a horizontal-shaft
model, let `θ` be the increasing angle measured by the live readout, `r`
the signed sensor offset in the drum plane in mm, and `Jr` the same offset
rotated 90° in the sensing plane. Add `−(θ′² r + θ″ Jr) / 9.80665` in mg to
the gravity trace. The sign of `θ` is opposite physical drum rotation in
this sensor frame. Compare an on-axis sensor with 20 mm offsets above,
below and to the side of the axle at neutral travel. These are imposed
locations of the sensing element. [Fixed-axis rotational acceleration](https://openstax.org/books/university-physics-volume-1/pages/10-3-relating-angular-and-translational-quantities)

Model 200 Hz samples, 2 mg of Gaussian noise in each axis, rounding to
whole mg and 36-sample packets with variable receipt delay. Score the
last-30-ms estimate and its short prediction at 10 Hz. Use the same
two-axis setup, scale, packet phases and noise for every offset. Use
−4, 0 and +4 mm drum anchors in the synthetic bench. Both
corrections know the imposed offset and use only samples in a completed
packet. One estimates speed and acceleration by fitting a quadratic to
the measured angle. The other fits a quadratic angle trajectory directly
to the observed acceleration with three Gauss–Newton updates. Both
subtract the estimated rotational acceleration before the usual readout.
With steady noiseless input both corrections are zero.

For the bench simulation, use a 15 mm drum with 3:2 reduction, ±12 mm
strap holds and 0.48 mm reversals lasting 0.15 or 0.50 s. Use a quintic
transition with analytically known angular velocity and acceleration.
For the live last-30-ms readout, a 20 mm offset above the axle changed
the worst large-hold entry reading by 0.268 mm of strap travel relative
to the same on-axis reading. The direct motion fit lowered that difference
to 0.132 mm. During the fast 0.48 mm reversal, the corresponding differences
were 0.198 mm for uncorrected tilt, 0.437 mm for the angle-derivative
correction, and 0.355 mm for the motion fit. The slower uncorrected
reversal differed from the on-axis reading by at most 0.020 mm. The
uncorrected offset contributed no settled difference in this model.
With the short prediction, the uncorrected above-axle case differed from
the corresponding on-axis readout by as much as 0.945 mm during the fast
0.48 mm reversal. The smaller of the two settled reversals was 0.454 mm
with the last-30-ms estimate, on the axle or 20 mm above it. This separates
effects during motion from the eventual held height.
[Physical bench comparison](../experiment/polar-linkage-bench/README.md#check-the-h10-position-relative-to-the-axle)

For the recorded-rate check, use the [checksummed tape archive](#replay-the-weighted-mount-through-the-live-packet-tracker)
and the same 25% chest and 75% waist weights, setup-only reduction choice
and 0.10 mm drum play. Create a differentiable virtual rotor trajectory
from recorded tape travel with an 11-sample cubic filter at 100 Hz.
That step constructs the engineering input. The modeled Polar readout
still uses only samples in completed packets. Score against integrated
airflow at the recorded timestamps and summarize each person's complete
breaths across three packet phases.
[Circumference and airflow recordings](https://physionet.org/content/pressure-flow-circum-cpap/1.0.0/)

| Virtual sensor and readout | Normal r | Deep r | Fast r | Deep rise / fall gain |
|---|---:|---:|---:|---:|
| On axle, last 30 ms | 0.853 | 0.878 | −0.099 | 0.876 / 0.860 |
| On axle, short prediction | 0.869 | 0.910 | 0.086 | 0.884 / 0.906 |
| 20 mm above, short prediction | 0.857 | 0.892 | 0.058 | 0.877 / 0.867 |
| 20 mm above, motion fit and short prediction | 0.849 | 0.890 | 0.096 | 0.876 / 0.865 |
| 20 mm sideways, short prediction | 0.872 | 0.907 | 0.098 | 0.885 / 0.895 |

There were 19 reserved normal and deep records with scorable breaths and
20 at the fast rate. With the short prediction, 12 of 19 on-axle deep
records reached r ≥ 0.90 at every packet phase. The above-axle cases with
and without motion fit each did so in 8 of 19. Deep phase locking was
0.960 on the axle and 0.939 above it, falling to 0.936 with motion fit.
The tape and airflow came from people. The device placement, mechanical
response and displayed heights were modeled.

### Limit prediction when the rotor measurements disagree

```powershell
python analysis/benchmark_guard_rotor_prediction.py --data <circumference-flow-root>
```

Use the same 15 mm drum, 3:2 bench reduction, sensor positions and packet
timing as the [sensor placement comparison](#check-acceleration-from-an-h10-mounted-away-from-the-axle).
Keep the last-30-ms estimate from uncorrected Polar acceleration as the
measured height. The short prediction adds the difference between the
forecast and that height. Compare the full addition with a half-strength
addition and two rules that use the corrected packets to check it. For
direction agreement, require the same sign and use the smallest magnitude
among the uncorrected prediction and one or both corrected predictions.
For height agreement, taper the uncorrected addition linearly to zero as
the largest height difference between the uncorrected and corrected
estimates reaches 1%, 2.5% or 5% of the fixed setup span. A zero addition
leaves the measured height. Each check uses completed packets at a 10 Hz
update rate.

Simulate 0.48 mm reversals in 0.15 or 0.50 s near high and low levels,
and run matching four-second windows with the drum held still. Test all
three packet phases with the correct sensor position, an assumed
position 3 mm higher, or one 3 mm in the opposite sideways direction.
A detected step requires three consecutive updates at least 0.24 mm
from the preceding median in the expected direction during the first
second. Count a false step in the still control when three updates in
four seconds exceed the same absolute threshold. Measure overshoot beyond
0.48 mm during the first second, and report the last-second median step
and range separately.

| Readout, sensor 20 mm above the axle | Worst fast overshoot (mm) | Largest late hold range (mm) | Normal r | Deep r | Deep PLV | Deep rise / fall gain |
|---|---:|---:|---:|---:|---:|---:|
| Last 30 ms | 0.147 | 0.054 | 0.846 | 0.877 | 0.965 | 0.875 / 0.858 |
| Full short prediction | 1.633 | 0.275 | 0.857 | 0.892 | 0.939 | 0.877 / 0.867 |
| Half-strength prediction | 0.870 | 0.161 | 0.844 | 0.885 | 0.961 | 0.877 / 0.858 |
| Direction agreement with both corrections | 1.633 | 0.274 | 0.857 | 0.892 | 0.939 | 0.877 / 0.867 |
| Height agreement, 1% | 0.147 | 0.240 | 0.847 | 0.879 | 0.962 | 0.877 / 0.858 |
| Height agreement, 2.5% | 0.348 | 0.261 | 0.846 | 0.881 | 0.957 | 0.877 / 0.858 |
| Height agreement, 5% | 0.966 | 0.268 | 0.851 | 0.887 | 0.960 | 0.877 / 0.858 |

The table gives engineering errors with the true virtual sensor position.
At 20 mm above the axle, the 1% rule kept worst fast overshoot at 0.147 mm
under both 3 mm position errors. The last-30-ms readout's worst fast
discrepancy relative to the same centered readout was 0.198 mm, versus
0.581 mm for the 1% rule at the known position. Each method detected all
144 simulated steps by one second, with zero false detections in the
matching controls. These cases reuse simulated motion and noise across
methods and settings. The smallest settled step 20 mm above the axle
was 0.454 mm with the direct readout and 0.455 mm with the 1% rule.

The waveform scores use the same held-out chest and waist tape trials
to drive the virtual rotor. They summarize person-level medians against
integrated airflow, with 19 scorable normal and deep records each and 20
fast-rate records. Eight of 19 deep records reached r ≥ 0.90 at every
packet phase above the axle with the full prediction or the 1% rule.
At the fast rate those two median correlations were 0.058 and −0.114.
The centered full prediction reached deep r = 0.910 and PLV = 0.960.
The off-axis tests favor carrying the direct estimate into the physical
bench comparison for small adjustments and steady holds. The modeled
readouts require synchronized H10, Vernier and wearer-driven feedback
recordings to assess waveform agreement and actual control.
[Circumference and airflow recordings](https://physionet.org/content/pressure-flow-circum-cpap/1.0.0/)

### Measure height at the end of each completed packet

```powershell
python analysis/benchmark_packet_endpoint.py --tapes <circumference-flow-root>
```

Compare direct XYZ averaging over the last 10, 20, 30 and 60 ms of each
complete packet. Test 30 and 60 ms windows again with linearly rising
weights `1, 2, …, n` from oldest to newest, or a straight line fit to
each axis evaluated at the last sample. The line can overshoot a sudden
step because some coefficients are negative. All estimates return the
measured XYZ for constant input and use the same fixed signed tilt map.
Keep the existing cadence checks and excess-delay guard. Hold the last
confirmed estimate at each 10 Hz output tick until a new packet arrives
or the current one becomes stale.
[Endpoint fit coefficients](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.savgol_coeffs.html)

The pilot replay uses the original 100 Hz, 36-sample H10 packets with
reconstructed receipt times. Reuse the fixed Polar-only setup and score
24 reserved trials on their original Vernier timestamps. Count the low
Vernier windows with Polar percentile spread at most 0.10 setup spans.
This checks steadiness. Absolute height error and direction of small
changes are measured separately. The participants saw Vernier feedback.

| Readout | Pilot r | Pilot PLV | Pilot steady windows | Worst fast overshoot 20 mm above axle (mm) | Virtual deep r against airflow |
|---|---:|---:|---:|---:|---:|
| 10 ms mean | 0.484 | 0.820 | 0/12 | 0.188 | 0.882 |
| 20 ms mean | 0.491 | 0.834 | 0/12 | 0.158 | 0.880 |
| 30 ms mean | 0.500 | 0.843 | 0/12 | 0.147 | 0.877 |
| 60 ms mean | 0.537 | 0.885 | 1/12 | 0.081 | 0.870 |
| 30 ms rising weights | 0.497 | 0.841 | 0/12 | 0.148 | 0.880 |
| 60 ms rising weights | 0.523 | 0.867 | 1/12 | 0.110 | 0.875 |
| 30 ms endpoint line | 0.481 | 0.819 | 0/12 | 0.204 | 0.884 |
| 60 ms endpoint line | 0.476 | 0.811 | 0/12 | 0.254 | 0.883 |

The 30 and 60 ms means both followed 33/51 small uncued Vernier changes
in the correct direction. Their respective rise and fall gains at the
Vernier turns were 0.604/0.569 and 0.626/0.583. Upper and lower mean
absolute errors at the same turns fell from 0.306/0.439 to 0.296/0.426
setup spans. The existing vibration correction still gave higher pilot
r = 0.778 and PLV = 0.933, with 0/12 steady windows.

For the [matched hold tests](#limit-prediction-when-the-rotor-measurements-disagree),
use the previous 200 Hz model, four rotor positions, three packet phases,
and two reversal speeds. Each readout confirmed all 48 simulated
0.48 mm reversals and zero matching still controls. Above the axle,
the 30 and 60 ms means both confirmed the fast adjustments in a median
0.50 s, including the three consecutive updates required for confirmation.
The range in the last hold second was 0.054 and 0.051 mm, with minimum
settled changes of 0.454 and 0.468 mm. The 30 ms endpoint line reduced
confirmation to 0.45 s and increased overshoot to 0.204 mm. The final
column shows the median of 19 held-out deep records and the same three
phase alignments with recorded tapes driving the virtual mount. Retain
both plain averages for the physical comparison and compare the
recorded Polar feedback with synchronized Vernier in prospective wearers.
[Circumference and airflow recordings](https://physionet.org/content/pressure-flow-circum-cpap/1.0.0/)

### Compare fixed and adaptive packet averages

```powershell
python analysis/benchmark_adaptive_packet_means.py --tapes <circumference-flow-root>
```

Compare fixed 30, 60 and 120 ms XYZ means with estimates that blend the
30 ms mean with either longer mean. Compute calibrated height for each
of the three most recent disjoint 30 ms blocks. If the two steps between
them have the same sign, use the smaller absolute change as motion
`m`. Otherwise use zero. Give the 30 ms height a weight `m / (m + k)`.
The fixed values of `k` are 0.005 and 0.02 setup spans. For the noise rule,
estimate the noise in the difference between adjacent means from the
median absolute second difference of the recent 120 ms of height
samples. Use twice that estimated standard deviation, with a minimum
of 0.005 setup spans, as `k`. For the previous-packet rule, also require
agreement with the change in 60 ms height between contiguous packets,
use the smaller motion magnitude and set `k` to 0.005 spans.

The estimate always lies between the two packet heights. A constant
input retains its height, including beyond the setup marks. Each
estimate is published only after receipt on the original output clock
and stays fixed until a new confirmed packet or a gap. The comparison
uses the idea of adapting smoothing to movement within completed
packets. [Speed-adaptive filtering](https://gery.casiez.net/publications/CHI2012-casiez.pdf)

| Readout | Pilot Vernier r | Pilot PLV | Pilot steady windows | Pilot pace changes | Simulated fast overshoot (mm) | Virtual deep airflow r |
|---|---:|---:|---:|---:|---:|---:|
| 30 ms mean | 0.500 | 0.843 | 0/12 | 2/48 | 0.147 | 0.877 |
| 60 ms mean | 0.537 | 0.885 | 1/12 | 4/48 | 0.081 | 0.870 |
| 120 ms mean | 0.568 | 0.912 | 2/12 | 1/48 | 0.051 | 0.856 |
| Adaptive 60 ms, 0.005 spans | 0.522 | 0.864 | 1/12 | 2/48 | 0.120 | 0.875 |
| Adaptive 60 ms, 0.02 spans | 0.527 | 0.871 | 1/12 | 2/48 | 0.092 | 0.874 |
| Adaptive 60 ms, noise | 0.532 | 0.877 | 1/12 | 3/48 | 0.119 | 0.874 |
| Adaptive 60 ms, previous packet | 0.526 | 0.871 | 1/12 | 2/48 | 0.120 | 0.876 |
| Adaptive 120 ms, 0.005 spans | 0.536 | 0.885 | 1/12 | 0/48 | 0.054 | 0.871 |
| Adaptive 120 ms, 0.02 spans | 0.548 | 0.894 | 1/12 | 0/48 | 0.051 | 0.867 |
| Adaptive 120 ms, noise | 0.559 | 0.903 | 1/12 | 0/48 | 0.051 | 0.868 |
| Adaptive 120 ms, previous packet | 0.542 | 0.890 | 1/12 | 0/48 | 0.054 | 0.871 |

Use the [terminal packet comparison](#measure-height-at-the-end-of-each-completed-packet)
to match the 24 reserved pilot trials at native 100 Hz, 12 later low
quiet windows and 48 uncued pace-change opportunities. The 60 and 120 ms
means moved in the Vernier direction for 33 and 32 of 51 small changes.
Their rise and fall gains were 0.626/0.583 and 0.617/0.595. Mean
absolute errors at the belt's upper and lower turns were 0.296/0.426
and 0.294/0.425 setup spans. The two steady 120 ms windows had Vernier
height MAEs of 0.443 and 0.679 setup spans, above the 0.10-span height
criterion. The
vibration-corrected comparator reached Vernier r = 0.778, PLV = 0.933,
zero steady windows and five pace changes. Feedback in both pilots was
driven by Vernier during acquisition.

The engineering columns use the 200 Hz model with the sensor 20 mm
above the axle. All readouts detected 48/48 matched small reversals
across the four placement conditions, two speeds and three packet phases,
with zero false steps in the still controls. In the 0.15 s reversals
above the axle, the 60 and 120 ms means confirmed motion in a median
0.50 s. The last-second ranges were 0.051 and 0.040 mm, and the minimum
settled steps were 0.468 and 0.475 mm for an imposed 0.48 mm. The median
virtual deep-breath r uses recorded chest and waist movement from 19
people and three packet phases, with integrated airflow as reference.
The fixed 60 ms average recovered more pilot pace changes and followed
virtual airflow more closely. The fixed 120 ms average reduced simulated
overshoot and settled variation.
[Circumference and airflow recordings](https://physionet.org/content/pressure-flow-circum-cpap/1.0.0/)

### Estimate the H10 offset from a drum gauge

Run the [bench recording procedure](../experiment/polar-linkage-bench/README.md#check-the-h10-position-relative-to-the-axle)
with a fixed rotor, a measured drum radius and an independent rotary or
travel gauge at the drum. Use the existing `PolarLinkageTravel` stream's
third column for the drum's equivalent cord travel in mm. Keep the four
independent contact marks before the two sweep windows. The scorer loads
the exact OSC packets, the Polar rotor-axis setup and the XDF clock fits.
It uses the device clock for native samples and the contact clock to
bracket their relation to the drum gauge. [Independent timing-mark check](#identify-a-setup-timing-mark-in-raw-polar-packets)

Resample the independent drum gauge at 100 Hz and use an 11-sample cubic
fit for angle, speed and acceleration. Within each sweep the maximum
gauge gap is 25 ms. Require continuous Polar coverage at the configured
native rate. Project the Polar readings into the two calibrated drum
axes. Let `θ` be drum travel divided by radius and `z` the projected pair
written as a complex number. Fit `z = c exp(iθ) + b − (θ′² + iθ″) r/g`.
Here `c` captures the magnitude and phase of the gravity response, `b`
captures constant bias, and the real and imaginary parts of `r` are the
offset in millimeters toward the setup up and turning directions.
[Fixed-axis acceleration model](https://mechanicsmap.psu.edu/websites/12_rigid_body_kinematics/12-2_fixed_axis_rotation_vector/fixed_axis_rotation_vector.html)

Sweep 33 placements across the independently measured timing bracket
and five drift values across ±500 ppm. Choose the lowest fitting
residual on the first sweep. Keep its clock and motion fit frozen on the
second sweep, and also refit the offset there as a repeatability check.
Report offset sensitivity across the full clock bracket and across clock
models within the declared fitting residual limit. Qualify against that
limit on both sweeps, the clock sensitivity among fitted models, and the
offset difference on the validation sweep. The reported clock sensitivity
comes from the sampled clock settings.

In a generated 200 Hz XDF, Polar and the 100 Hz drum gauge used separate
clocks. The 15 mm drum carried a virtual offset of 12 mm by −8 mm.
Using the first sweep, the scorer recovered 11.96 mm by −7.95 mm. The
faster check sweep gave 1.19 mg residual with the fitted offset and
11.20 mg with the centered model. The check refit differed by 0.17 mm.
Across the 28 fitting clock models the largest offset difference was
1.26 mm, compared with 3.41 mm across the full clock sweep. A second
generated XDF changed the offset between sweeps. The two fitted offsets
differed by 13.56 mm and failed the repeatability check. Measuring the
actual H10 position requires a recording from the assembled fixture.

### Record the exact OSC acceleration packets in the XDF

When using OSC input, add `--record-raw-osc` to the live tracker
command. Before the first setup mark, include `respyra_polar_raw_acc`
in LabRecorder with the Polar output, display, Vernier, airflow and
marker streams. The setup JSON records the packet stream's source ID.

The raw stream records one irregular LSL sample per valid received
notification. It preserves the original datagram bytes and timestamps
the packet on the tracker host at receipt. It includes packets received
during setup and packets later rejected by the cadence check. The
receive sequence makes recorder losses visible after recording starts.
Keep the separate `.packets.csv` alongside the XDF for the packets
presented to the live tracker. With raw recording enabled in the two- or
four-readout three-level mode, the log also records which inference tick
took each packet. A gap on the device clock can still occur between
successive recorded notifications.

The [wearer-recording export](#prepare-a-wearer-control-xdf-for-scoring)
checks sequence continuity and confirms that every finite feedback
value in an opted-in recording points to a recorded receipt available
at inference. For a three-level take with an inference log, keep the
matching `.packets.csv` next to the setup JSON. The export reruns every
readout from its frozen setup and recorded batches on the original
tracker clock. A mismatch in levels, missing ticks or source times stops
the export. The `raw_osc_capture.feedback_replay` audit reports how many
ticks were checked, the maximum absolute level error and the log hash.
Captures without an inference log have the receipt check. To extract
the acceleration rows, use the same setup file and qualified clock tolerance.

```powershell
uv run analysis/export_polar_acc_capture.py session.xdf session-polar.setup.json session-raw-acc.csv --clock-tolerance-s 0.005
```

The acceleration rows retain their packet sequence, position in the
packet, XYZ in mg, local receipt and synchronized recorder time.
The device endpoint stays an exact nanosecond integer. All rows in
a packet share its receipt times, which determine when they became
available to the live estimator.

In the Windows software loopback, the raw outlet retained 133
datagrams containing 4,788 samples. The received bytes matched the
synthetic sender. From the generated XDF and the 105 packets logged in
the tested interval, the audit reproduced all four readouts on all
1,010 feedback ticks with zero numerical error. It matched 931 finite
ticks and 79 missing ones. The same export linked 1,172 frames from the
software display and scored the two simulated holds. Physical H10 capture
and wearer-directed testing still need a recorded session.

### Compare magnitude correction during live tracking

```powershell
uv run analysis/polar_voluntary_tracker.py --stream "Polar H10 Accelerometer" --csv session-polar.csv --magnitude-setup --feedback-mapping polar_magnitude_corrected
```

Use the exact name of the H10's three-axis LSL stream. The tracker captures
20 seconds of freely paced Polar acceleration before the marked low, middle
and high chest levels. It fits one interference direction from successive
0.36 s sample groups and freezes it. The two readouts map the same three
setup levels to 0, 0.5 and 1. Both use a trailing 0.12 s mean and 0.65 s
exponential smoothing. The corrected readout uses acceleration magnitude
to remove estimated interference along the fitted direction before smoothing.
The tracker keeps either estimate beyond the setup anchors and uses the
latest measured tilt during a steady hold. The live setup uses the wearer's
marked levels. The archived replay uses the pilot setup cue and a different
mapping, so its pilot scores describe the replay configuration.

Select `respyra_polar_comparison` in LabRecorder to keep `polar_direct` and
`polar_magnitude_corrected` on the same ticks as `respyra_polar_control`.
Use `--feedback-mapping polar_direct` for sessions assigned to see the
uncorrected readout. The setup sidecar records the display assignment,
acceleration radius, fitted direction, and both calibrations.
Vernier enters during synchronized export and scoring. The scorer reports
both waveforms and the magnitude-corrected minus direct absolute error
over shared hold samples. Score changes in breathing depth, separate
rise and fall gains, and held levels before judging bio-responsiveness.
[XDF export](#prepare-a-wearer-control-xdf-for-scoring)
· [Wearer-control scoring](#score-a-wearer-directed-recording)

The correction assumes one dominant direction of interference. A software
loopback logged 146 shared emissions, including eight missing values during
a dropout. With motion along the fitted direction, the final second of each
four-second hold had corrected medians of 1.699, 0.506 and −0.396 for
imposed levels of 1.7, 0.5 and −0.4. Independent wearer-directed recordings
are needed to measure voluntary control.

### Live wearer-control display

The [development display](polar_control_display.py) follows the live
Polar level. It gives the wearer a stationary set of setup guides,
room above and below them, and a dot they can move at their own pace.
Choose the linear interval before a recording and keep it fixed for
the whole session. It defaults to −1 to 2. The default `--mapping compressed`
extends the dot’s travel in two margins beyond that interval. Beyond
an edge the dot moves an additional `m × d / (m + d)`, where `d` is the
distance past the edge and `m` is the width of each margin. It defaults
to half the width of the linear interval. Set `--outer-margin-spans` to
set the margin separately from the point where compression begins.
The numeric readout continues to show the raw level. The adjacent Polar
ruler has six raw setup spans over the height of the meter. Read the
value where the dot meets the ruler. Tick spacing stays fixed, and the
graduations move through the outer range so small level changes remain
visible there. The low, middle and high guides stay in place.
Use `--mapping clip`
to reproduce the old meter, whose dot stops at the interval’s edges.
Run `uv run analysis/benchmark_display_range.py` for the two meter
mappings on the recorded matched-timing pilot signals. Regenerate the
[replay figure](../docs/replay/pilot-display-range.svg) with
`uv run analysis/plot_display_range.py`.

After the tracker advertises its stream, start the display in another
terminal on the acquisition computer. Match `--source-id` to the stem
of the tracker CSV filename. Press Escape to stop the display.

```powershell
uv run analysis/polar_control_display.py --source-id session-polar --csv ".for-ai-local/session-display.csv"
```

In LabRecorder select both `respyra_polar_control` and
`respyra_polar_display` alongside the independent Vernier and
airflow sources. The display writes its own CSV rows with displayed
level and clipping, ready for the [wearer-control scorer](#score-a-wearer-directed-recording).
Its sidecar records the mapping, ruler span, fixed bounds, linear interval,
any explicit outer margin, and input stream ID. Older sidecars without a
mapping use the original clipped meter. On each Qt buffer swap the outlet
stamps the dot level, the clipping flag, and the Polar emission time used
for that frame. Stale or missing levels remove the dot and produce blank
display observations. The buffer swap timestamp measures
software presentation. Use the protocol's physical timing check for
claims about when pixels appeared.
[Qt buffer swap timing](https://doc.qt.io/qtforpython-6.11/PySide6/QtOpenGL/QOpenGLWindow.html)

In the extended view, live Qt loopbacks with synthetic input exercised
four-second low, middle and high holds and a dropout. Increasing 5.0
to 5.1 and decreasing −4.0 to −4.1 shifted the ruler relative to the dot
by eight device pixels at the default window size and five at the minimum
size, on a Windows desktop at 125% scaling.
[Native window at 5.10](../docs/replay/polar-live-meter.png)

In a Windows loopback using the original clipped view, from synthetic XYZ through both executables,
the display logged 344 swaps with a 16 ms median frame interval. It
plotted levels on both sides of the setup range, flagged a deliberately
oversized signal, removed the dot on data loss, and returned to the
fixed middle when input resumed. Both display and Polar CSVs were
recorded. Physical screen timing and wearer-directed comparison with
Vernier still need to be verified in the lab.

#### Choose fixed display headroom from Polar practice

Record a short unscored practice block with the intended Polar tracker
and mounting. Include comfortable depth changes in both directions
and steady high and low levels. For a comparison of two calibrations,
include both Polar outputs in the practice inputs and use one resulting
display scale for both scored takes.

```powershell
python analysis/benchmark_practice_display.py --practice practice-first.csv practice-repeated.csv
```

The command reads only the `polar` rows. It takes the 0.5th and 99.5th
percentiles, allows another 0.10 spans on each side, and rounds outward
to quarter spans. The linear interval includes at least −1 to 2. Use
the reported bounds as `--lower` and `--upper` in the compressed
display, with the reported 1.5-span outer margin. These settings are
fixed before scoring, including during holds. The transform acts on
the current level and does not change the Polar estimator.

Run the same script without `--practice` for the archived comparison.
The benchmark fits both ranges using Polar from trials before trial 19
and the first uncued break. It separately scores reserved repetitions
5 and 6, the two later breaks, and the final rest. For changes of at
least 0.10 spans that stay above the high or below the low setup guide,
it measures the displayed-to-raw gain and movement below one logical
pixel at the minimum 400-pixel window height.

| Pilot | Practice linear bounds | Reserved ticks in the outer margins, default → practice | Later uncued median displayed gain, default → practice | Later uncued steps below one logical pixel, default → practice |
|---|---|---:|---:|---:|
| 1 | −1.50 to 2.25 | 456 → 57 of 4,791 | 0.65 → 0.90 | 22 → 20 of 324 |
| 2 | −1.00 to 3.50 | 29 → 0 of 4,788 | 1.00 → 1.00 | 7 → 0 of 424 |

Wider bounds reduced the minimum-window distance between the low and
high setup guides from 38.7 logical pixels to 34.4 and 30.9. A margin
of one span increased Pilot 1's subpixel steps to 38. A three-span
margin lowered that count to five and reduced the distance between
setup guides further. The practice command keeps the default
compressed display's 1.5-span margin.

In the native Qt software render at 420 × 400, an imposed change from
2.35 to 2.55 moved the dot by zero pixels with clipping, five with
default compression, and five and six with the practice settings.
A change from −1.15 to −1.35 moved the dots by zero, six, seven and four
pixels respectively. These are rendered logical pixels, and wearer
visibility still needs checking during setup. In the archived later
uncued data, the practice-selected display increased error relative
to Vernier on both pilots, from 1.376 to 1.428 spans and from 0.741 to
0.809. It preserved more of the Polar signal, including its errors.
No new wearer or box-hold data enter this benchmark.

#### Keep the full drum travel linear on the display

For the wide drum with −4, 0 and +4 mm setup marks, the ±20 mm physical
range maps to −2 through 3 setup spans. This display command keeps the dot
proportional over that entire range, with 2 mm of headroom at each end.

```powershell
uv run analysis/polar_control_display.py --source-id rotor-polar --csv rotor-display.csv --lower=-2.25 --upper=3.25 --outer-margin-spans 0.25
```

The viewport remains −2.5 to 3.5, so the guides and the dot’s movement
within the setup marks keep their original scale. Compression begins at
±22 mm. `uv run analysis/benchmark_rotor_display.py` renders the median
Polar estimate from the last second of each full and adjusted hold in 12
simulations. A modeled 0.48 mm reversal near ±20 mm moved the dot a median
4 logical pixels at 760 × 680 in each direction, compared with 1 and 1.5
pixels on the default compressed display. At 420 × 400 the median went
from 1 to 2 pixels in both directions. The adjusted scale showed at least
1 pixel of movement in all 24 cases at both sizes. These software renders
measure dot movement. Wearer perception and control need a paired recording.
With the script's declared dependencies installed, `python analysis/benchmark_rotor_display.py`
runs the same benchmark.

A separate live software loopback fed synthetic 200 Hz Polar OSC into
the 50 Hz tracker and logged 1,931 Qt swaps. The displayed hold heights
matched their linked Polar emissions, retaining 0.476 and 0.469 mm of
the two commanded adjustments. The display recorded the selected margin,
blanked during packet loss, and returned to the middle after input resumed.

### Check display timing with a photodiode

Use the native meter with the same monitor, refresh rate, and window mode
planned for collection. Enable a patch for this separate bench recording.

```powershell
uv run analysis/polar_control_display.py --source-id bench-polar --csv ".for-ai-local/bench-display.csv" --photodiode-patch
```

Attach the photodiode at the center of the 40-logical-pixel square near
the meter's right edge. Its center is at the height of the middle setup
guide. The square is black while the displayed level is below 0.5 or
the dot is absent. It is white at or above 0.5. The square and dot are
painted in the same frame.

Record `PolarControl`, `PolarDisplay`, and the separately sampled optical
signal in one XDF. Publish the photodiode samples with type
`PolarDisplayLight` and one channel labeled `light`, oriented so larger
values mean more light. Use the acquisition timestamps of the samples.
Start recording the photodiode before opening the display. Start and end
with the patch dark, and keep recording light until after closing the
display. Move across the middle guide in both directions several times.
Space the crossings far enough apart that the fixed matching windows
do not overlap.

Set dark and light thresholds from the monitor and detector's measured
plateaus. The command illustrates thresholds, clock tolerance, maximum
sample gap, and a signed edge-matching window in seconds. Use values
appropriate to the measured bench setup.

```powershell
uv run analysis/check_display_light.py bench.xdf bench-display.display.json --dark-max 0.4 --light-min 2.0 --clock-tolerance-s 0.005 --max-sample-gap-s 0.005 --earliest-s -0.02 --latest-s 0.08
```

The checker verifies which transmitted Polar level each visible frame used.
It reports the two photodiode sample times that bracket each light edge,
the corresponding delay bounds from the software swap and Polar emission,
and any missing, extra or ambiguous transitions. A blank caused by stale
data has a software-to-light interval and no linked emission time.
The signed matching window allows for the light to change before the
software callback runs. The XDF clock fit residuals are reported
separately. For full sensor-to-light timing, also record the shared
mechanical event described in the [equipment timing protocol](../preregistration/respyra-h10-validation.md#equipment-timing-and-recording).
[Qt buffer-swap documentation](https://doc.qt.io/qt-6/qopenglwindow.html#frameSwapped)

With synthetic Polar input over LSL, a live Windows check observed the
patch and the matching display stream at two low levels, two high levels,
and a dropout. The separate XDF test used a simulated 500 Hz detector
and recovered the imposed 23 ms delay within a 22–24 ms sample bracket.
A bench measurement requires a physical photodiode recording.

### Check the live outlets before a wearer-control block

For an OSC acquisition, start the usual tracker with raw packet capture,
the native display, reference sensors and marker logger. Start LabRecorder
before marking the three Polar setup levels. After setup and before the
first scored block, run the preflight on the acquisition PC. Use the actual
sidecar and marker filenames, airflow source ID and channel label. Supply
the airflow gap limit already qualified for the session if available.

```powershell
uv run analysis/wearer_control_preflight.py session-polar.setup.json session-display.display.json session-markers --airflow-source-id session-airflow --airflow-channel Flow --max-airflow-gap-s 0.050
```

For six seconds the command checks that the expected Vernier and airflow
outlets deliver data, the raw OSC stream contains decodable Polar packets,
and the selected Polar and display streams deliver finite levels. It checks
comparison outputs when the setup names them. The marker outlet may be
idle. The report lists each outlet's name and source ID for LabRecorder,
native sample gaps, level ranges and any clipped frames. A blank display
with continued buffer swaps is reported as a problem. The command keeps
only a summary. [LSL stream discovery and collection](https://labstreaminglayer.readthedocs.io/info/intro.html)

On Windows, the preflight recognized all seven roles from synthetic LSL
outlets. It identified a blank display with the other outlets active and
reported all seven missing when the outlets were absent. Verify LabRecorder
selection and the resulting short XDF separately. Use the physical clock,
Vernier loading and display checks in the study protocol to qualify the
actual devices and observed feedback. [LabRecorder guidance](https://github.com/labstreaminglayer/App-LabRecorder) · [Equipment timing and recording](../preregistration/respyra-h10-validation.md#equipment-timing-and-recording)

### Check both Polar inputs before a paired wearer take

Run the same preflight on the acquisition PC once the paired tracker and
the display are running. Include both raw Polar streams, the emitted
feedback, display swaps, Vernier force, independent airflow and block
markers in LabRecorder. If recording separate Vernier setup marks, start
that operator logger and include its source in the preflight and recorder.

```powershell
python analysis/wearer_control_preflight.py paired.setup.json paired-display.display.json session-markers --reference-marker-id vernier-reference --airflow-source-id session-airflow --airflow-channel Flow --duration-s 6 --max-airflow-gap-s 0.050 --max-display-gap-s 0.100 --min-unclipped-s 4
```

Use the gap limits qualified for your acquisition. The receipt check uses
the original two stream instances and the raw packet addresses in the
paired setup. It flags a reused source ID with a different stream UID,
an invalid packet sequence, and a device clock that resets or fails to
advance. The emitted feedback carries the conservative capture-time
bound, packet receipt, and inference time. The preflight checks their
ordering and reports median and p95 upper bounds on capture age at
emission. This age ends at software emission.

The optional four-second check measures the longest span of consecutive
visible, unclipped display swaps within the specified gap limit. A blank
or clipped frame, or a gap above that limit, splits the span. Check a
short XDF as well to verify that LabRecorder captured all selected streams.
Use the photodiode and independent references for physical display timing
and actual hold validation. [Live paired tracker](#show-clock-aligned-feedback-from-two-polars) · [Photodiode check](#check-display-timing-with-a-photodiode)

A Windows OSC-to-LSL rehearsal with the live 60 ms paired tracker and
simulated display and references found all eight outlets. It observed
about 5.9 seconds of uninterrupted visible feedback. It rejected a
display that blanked repeatedly and a support outlet whose instance
differed from the qualified capture. The generated XDF replay matched
all 686 emitted ticks exactly. The preflight checks readiness for a
rehearsal. Use the actual instruments and references for wearer validation.

### Prepare a wearer-control XDF for scoring

Start LabRecorder before marking the first setup level. Select the Vernier
`Respiration` stream with its `Force` channel, the session's Polar and
display outlets, raw acceleration, airflow and study markers. For OSC
input, include the [live tracker's raw packet outlet](#record-the-exact-osc-acceleration-packets-in-the-xdf).
Keep the two JSON sidecars next to the XDF under their original names.
The filenames identify the recorded sources for this session.

```powershell
uv run analysis/export_wearer_control.py session.xdf session-polar.setup.json session-display.display.json session-samples.csv --clock-tolerance-s 0.005 > session-export.json
```

In the example, 5 ms is an illustrative clock tolerance. Use the
tolerance qualified for the session. The exporter maps the original
timestamps onto the recorder clock using the XDF clock-offset measurements.
It preserves the native sample times and does not shift any signal to
maximize the match. The same three setup windows identify when to measure
Vernier force. The Vernier medians alone define its 0, 0.5 and 1 levels,
with linear extrapolation beyond them. The tracker and display use the
recorded Polar values throughout. [LSL clock synchronization](https://labstreaminglayer.readthedocs.io/info/time_synchronization.html)

The export preserves the display's explicitly missing frames and clipping
flags. Each visible frame must identify one recorded Polar emission and
agree with the dot position under the session's declared mapping. Keep the
audit JSON with the private session files. It records the fingerprints
of the XDF and samples CSV, the output source IDs, reference anchors,
timing fit residuals, linked frame count, and longest recorded
emission-to-swap interval. Set all annotation times on the same corrected
recorder clock and pass the CSV and annotations to the
[wearer-control scorer](#score-a-wearer-directed-recording). Keep airflow
and marker channels in the XDF for independent annotation. A buffer swap
is a software timing observation.

An XDF fixture with different clocks tested setup and synchronization,
separate logged clipping and dropout, and a four-second plateau. The
original paced pilots predate the live Polar and display streams.

### Audit paired Polar feedback against Vernier

Record a new wearer take with the paired feedback, its display, both raw
Polar streams, Vernier force, independent airflow, and the study markers.
Keep the two paired packet logs beside the paired setup JSON. Each log
identifies the raw packets used at the original inference tick.

If the Polar scale marks were captured in a separate take, record Vernier's
reference marks within the wearer XDF. Open a dedicated operator logger
`python analysis/wearer_control_markers.py record vernier-reference.csv`
and select that source before recording. Use `block reference Vernier scale`.
Mark `hold low`, `hold middle`, and `hold high` in order, entering `end`
after each stable level. Close the block with `end` and finish with `quit`.
Capture the reference marks before any scored block and use a separate
marker source for the wearer-directed trials. The live Polar estimator uses
its own frozen scale throughout.

```powershell
python analysis/export_wearer_control.py wearer.xdf paired.setup.json paired-display.display.json wearer-samples.csv --clock-tolerance-s 0.005 --reference-marker-id vernier-reference > wearer-export.json
```

The exporter checks the two recorded outlets against their qualified
identities and verifies the packet logs against each original recorded
inference time. It reruns the frozen tracker and compares every recorded
level, absence, lower capture-time bound, and receipt time. The audit JSON
counts replayed ticks and consumed packets and records the log hashes.
Use it with the independently reviewed airflow and study markers in
[the wearer-control scorer](#score-a-wearer-directed-recording). The
audited scorer requires the explicit Vernier marks to finish before the
evaluated blocks.

A Windows software loopback reproduced **686** emitted ticks exactly
after packaging its synthetic ACC data and feedback in an XDF. A separate
generated XDF recovered a **0.400 setup-span** error on an imposed
four-second hold despite exact replay of the emitted signal. It rejected
a changed Polar level that agreed with the display log, an early packet
assignment, and a mismatched support outlet. A wearer take is still
needed for the prospective Vernier and voluntary-control comparison.

### Record and review wearer-control events

Start the operator logger before LabRecorder, then select
`respyra_wearer_markers` with the raw sensors and feedback streams. Keep
the terminal with the experimenter. The wearer sees the independent
Polar display and can change pace or choose when to move or hold.
The logger records instructions and approximate observation times.

```powershell
uv run analysis/wearer_control_markers.py record session-markers.csv
```

In the terminal, enter `block seated Box breathing` for an ordinary
block or `cycles seated Free pace` to score respiratory phase and pace.
Use `cue` followed by the instruction text when it is given. Use
`hold high-1` or `transition release-1` to open an approximate
observation window. `end` closes the active window or block. Close
all blocks and enter `quit` before stopping LabRecorder so it captures
the final marker. The separate marker CSV stays with the private session.

Generate a review directory from the same XDF. Supply the actual airflow
stream source ID and channel label. The example uses a stream called
`session-airflow` with a channel labeled `Flow`. Use the session's
qualified clock tolerance.

```powershell
uv run analysis/wearer_control_markers.py draft session.xdf session-markers session-review --clock-tolerance-s 0.005 --airflow-source-id session-airflow --airflow-channel Flow
```

Give reviewers `session-review/reference.csv` and `review.json`. The
CSV contains native, synchronized Vernier force and, when available,
airflow. Polar, display, and paced target values stay outside the review.
The JSON retains the operator times, including cues. For each
opportunity, replace `"review": null` with an explicit decision. For an
observed hold, enter the reviewed times on the recorder clock and set
`airflow_verified` to true only after independent verification. Use
`false` for a belt plateau with unverified airflow. The draft can be
made without airflow, in which case airflow verification is unavailable.
For a transition omit `airflow_verified` and optionally record
`"after_hold": true`. For an unobserved opportunity, enter
`{"status":"rejected"}`.

```json
{"status":"accepted","start_s":124.3,"end_s":128.5,"airflow_verified":true}
```

Keep the independent reviews and the adjudicated review according to
the protocol. The following command builds the scorer's `events.json`
from the adjudicated decisions and reviewed intervals. For verified holds,
freeze a maximum allowable gap from the qualified airflow acquisition
before scoring. The example uses 50 ms. The command uses finite samples
on the original synchronized clock and checks gaps at the start, inside,
and at the end of each reviewed hold. It records the sample count, largest
gap, and allowed maximum in the event and scorer output. Reviewers
still decide whether the airflow showed a hold.

```powershell
uv run analysis/wearer_control_markers.py finalize session-review events.json --max-airflow-gap-s 0.05
```

Unresolved opportunities, incomplete marker streams, and insufficient
airflow coverage are reported explicitly. The finalized annotations
retain rejected opportunities without treating them as observed moves
or holds. They also carry the XDF and blinded reference CSV fingerprints.
Finalizing checks that the reviewed CSV agrees with the blinded export.
A belt plateau with unverified airflow can still be scored descriptively.

Pass `events.json` and the separate `samples.csv` for the same recording
to the [wearer-control scorer](#score-a-wearer-directed-recording).

#### Compare a smaller and larger box breath

Record one box sequence per block using four seconds each for inhale,
high hold, exhale, and low hold. Keep the hardware fit, posture, Polar
setup, and feedback scale fixed for both attempts. Use the same condition
label and pair ID. Counterbalance which depth is requested first. At the
first phase cue enter `box-start pair-a smaller` or
`box-start pair-a larger` in the operator terminal. Keep the block open
through the full cycle and until the last measured hold ends. Mark and
independently review one high and one low hold in each block. The marker
reaches the analysis through the XDF and stays outside the Polar tracker.

#### Show and record the paired box cues on the live display

```powershell
uv run analysis/polar_control_display.py --source-id session-polar --csv session-display.csv --box-order smaller-first
```

Use `larger-first` for the other order. This mode supplies its own
`respyra_wearer_markers` outlet. Select it in LabRecorder with source ID
`session-display-markers` and keep its CSV alongside the display CSV
and sidecar. Start the recording before the Polar setup and use that marker
source ID for the live preflight and blinded review. Once the meter is
live and the recording streams are subscribed, press **Space** to start
the first attempt. Let the wearer rest at their own pace, then press
**Space** for the second attempt. Wait for **Pair recorded** before closing.

The requested depth appears with the inhale cue. Each phase stays visible
for at least four seconds from its first software swap. After the cue to
return to normal breathing, the recording leaves at least one extra
second to observe the low hold ending.
The phase and depth markers use the same local LSL timestamp as the
corresponding software swap. They are instructions and approximate review
windows for both transitions and both holds. A reviewer marks what
actually happened and verifies holds from independent airflow. The
exhale opportunity marks a possible release after the high hold. The
scorer checks whether the reviewed preceding hold qualifies. The dot
uses the live Polar reading on its fixed scale throughout. For a
free-pace block, use the display and the
[manual marker procedure](#record-and-review-wearer-control-events).

In a Windows loopback, all 13 phase, block and completion markers matched
their software swaps. All eight timed phases lasted 4.014–4.018 seconds.
An imposed signal gap blanked the dot while the cue continued. A separate
synthetic XDF exercised review and paired-depth scoring with the displayed
phase markers. Physical display timing and wearer behavior remain to be
measured.

#### Read the paired depth scores

The scorer's `paired_box_depth` output compares the larger-request trace
minus the smaller-request trace. For automatic boxes, match the same
amount of time after the corresponding recorded phase cue. Compare only
the duration shared by both attempts in each phase. Report `cue_alignment`
and `common_phase_seconds`. Use the native Vernier ticks of the smaller
attempt and the latest allowed observation at the corresponding recorded
time in the larger attempt. Retain dropouts and track coverage. The cue
times define the pairing, and the measured Vernier difference remains
the reference. The comparison uses no time stretching, lag search or
signal-based alignment.
The difference trace reports signed correlation and level error separately
for emitted Polar and the dot.

When neither attempt supplies recorded phase cues, use elapsed time
from the first cue over the nominal 16 seconds. If only one attempt
supplies the phase cues, the paired comparison is unavailable. The
ordinary per-block waveform scores always use the original shared clock.

In a synthetic check, the larger attempt’s high cue lasted one second
longer and its exhale cue appeared one second later. The displayed depth
was identical in both attempts. Matching by the first cue alone created an
apparent difference with **r = 0.418** against Vernier’s difference. Matching
by the recorded phases showed zero display difference, leaving its
correlation undefined. A generated XDF also carried the automatic exhale
marks through review to the airflow-verified hold-release timing score.

The paired hold result uses the independently verified high and low
four-second holds. It reports how much higher and lower each output went
and how much extra height range it captured compared with Vernier. A
gain of 1 matches the Vernier change. If the belt recorded too little
extra movement, or the reviewed holds are missing, the gain is unavailable
and the report gives the reason. The same applies to missing output during
a hold and to comparisons across different logged calibration revisions.

A synthetic XDF with five clocks tested this path from operator marks
through blinded review and export. The displayed difference waveform had
signed r = 0.945 against the Vernier difference, while clipping retained
0.60 of the 1.40 extra setup spans. It retained 37.5% of the higher peak
and 50% of the lower trough movement. The emitted level retained the full
measured difference. Run the synthetic check with the existing dependencies
installed using `python -m unittest discover -s analysis -p "test_export_wearer_control.py"`.

### Bio-responsiveness view in the replay

The [replay’s bio-responsiveness view](https://georgefejer91.github.io/breathing-polar/?plot=control#screen-box)
opens with Vernier, magnitude-corrected tilt, its fast-smoothing variant,
and the matched trace without magnitude correction. The original pair uses 0.65 s exponential
smoothing, posture shrinkage 0.03, timing penalty 0.03 and gain 0.8.
The corrected trace uses the between-packet interference direction.
Select **Correction · higher gain** to see it at gain 1.4. The two
earlier direct-tilt traces remain selectable at gains 0.8 and 1.4 with
0.12 s smoothing, timing penalty 0.03 and no lateral reweighting. All
six traces use the same replay clock and start after each pilot’s
setup trial.

The two-breath methods also start after that trial. Select
[Completed-packet history](https://georgefejer91.github.io/breathing-polar/?plot=control&readout=control_packet_history#waveform-comparison)
to compare native-rate tilt history with Vernier, or
[Localized motion correction](https://georgefejer91.github.io/breathing-polar/?plot=control&readout=control_local_motion#waveform-comparison)
to see the timing correction based on movements learned during setup.
Both have rows in the paced and between-attempt score tables.

Select [both packet averages](https://georgefejer91.github.io/breathing-polar/?plot=control&readout=control_packet_mean_30ms&readout=control_packet_mean_60ms&pilot=1&condition=normal&repeat=5#waveform-comparison)
to see the 30 and 60 ms traces and Vernier on the archived pilot clock.
Both use the same Polar gain and marked rest offsets as their
[packet benchmark](#measure-height-at-the-end-of-each-completed-packet).
The replay leaves these readouts blank until that setup and marked rest
are available.
In the 24 reserved trials the two mean correlations were 0.500 and
0.537. Over all 18 four-second low, quiet Vernier windows, zero and one
Polar windows met the steadiness criterion. Both traces are selectable
in the quiet-window plot as well.

The display uses one fixed vertical range across all matched trials with
guides at 0 and 1. The traces can pass beyond those levels. The
replay’s participant gain and paced target are omitted in this view.
The benchmark panel reports Vernier correlation, phase locking, rise
and fall gains, and absolute level RMSE on the 24 reserved paced trials.
It also counts how many individual trials reached signed Vernier r ≥ 0.90.
The `trial_scores` rows in `pilot-control-scores.json` identify each wearer,
original trial number, condition and repetition. They store the five
metrics before display rounding. The [two qualifying matched-timing
trials](../docs/polar-tracking/control/index.md#which-trials-reached-090-against-vernier)
can be opened directly in the waveform comparison.
At matched gain, magnitude correction raises r from 0.662 to 0.691.
Increasing its gain raises rise and fall gains from 0.430 and 0.448
to 0.752 and 0.784. Level RMSE increases from 0.492 to 0.764 setup
spans while the horizontal alignment stays the same. At gain 0.8 the
[fast-smoothing variant](#compare-fixed-and-movement-dependent-smoothing)
uses a 0.12 s tracking smoother with the original 0.65 s setup geometry.
It reaches r = 0.700, PLV = 0.905 and rise/fall gains of 0.417/0.436.
The [repeat comparison](#does-polar-follow-differences-between-two-attempts-at-the-same-cue)
also reports how closely Polar followed the belt when the same cue was
repeated. The [three-minute baselines](#three-minute-relaxation-baselines)
show both complete final recordings at a fixed scale. Deliberate H10–Vernier
hold and free-pace performance remain pending.

Regenerate the scores, paced traces and quiet-window traces with
`uv run analysis/export_control_replay.py`. The browser loads the
summary first and requests each set of traces when its view opens.
[Aggregate scores](../docs/replay/pilot-control-scores.json)

To check dependence on the choice of setup breaths, run
`uv run analysis/benchmark_setup_repeatability.py`. It fits the first
and last two breaths of the first trial separately. Add `--cycle-axis` to fit
the direction of tilt shared by the sine and cosine components of both
breaths. The replay shows its first-two-breath output alongside two
[rest-adjusted readouts](../docs/polar-tracking/control/index.md#does-resting-posture-help-during-setup)
that use the range or paced midpoint and also require the preceding
180 seconds of quiet rest. To compare depth
and timing changes identified from each sensor's own peaks and troughs,
run `uv run analysis/benchmark_paired_breaths.py` against the released
replay. `uv run analysis/benchmark_rest_breaks.py` scores the six
marked inter-block rests from the original CSV exports, and
`uv run analysis/plot_rest_breaks.py` rebuilds the published traces.
[Setup and rest results](../docs/polar-tracking/control/index.md#does-it-matter-which-breaths-polar-learns-from)

Run `uv run analysis/benchmark_quiet_levels.py` for the four-second
low and high Vernier windows, coverage and sensitivity to the quietness
threshold. `uv run analysis/plot_quiet_levels.py` regenerates one
Vernier-selected example per wearer. `uv run analysis/benchmark_cue_transitions.py`
compares changes in level at the original cue stream boundaries.
[Steady belt levels](../docs/polar-tracking/control/index.md#when-vernier-was-steady-for-four-seconds)

The control replay export also computes steadiness and absolute level error
across these same windows for each plotted Polar method. It writes the
18 intervals to `docs/replay/pilot-quiet-windows.json`. The quiet-window
viewer loads these traces when opened. To compare causal
changes to the matched-timing readout against later, reserved measurements,
run `uv run analysis/benchmark_motion_agreement.py` for directional timing
correction and `uv run analysis/benchmark_quiet_medians.py` for trailing
medians on incoming packets or displayed samples.
[Filter settings, selection and later results](../docs/polar-tracking/control/index.md#can-smoothing-steady-the-trace-and-preserve-voluntary-changes)

Run `uv run analysis/benchmark_tilt_neighbors.py` to match histories of H10
direction within each pilot and to examine differences in Vernier height
and movement afterward. `uv run analysis/plot_tilt_neighbors.py` regenerates
both closest-pair plots from the native pilot recordings. The control replay
export also scores the direction and gain of small and larger Vernier changes
across the later breaks and final rests for each plotted Polar method.
[Recorded examples](../docs/polar-tracking/control/index.md#when-two-h10-tilt-histories-look-alike)

For the three additional rest-adjusted comparisons, run
`uv run analysis/benchmark_curved_setup.py`,
`uv run analysis/benchmark_timing_repeatability.py` and
`uv run analysis/benchmark_tilt_hysteresis.py`. Each command reports the
settings, fit or selection, then the reserved waveform and quiet-window
outcomes. The curved setup report also breaks down four-second changes by
wearer, size and direction and identifies the original intervals.
[Candidate results](../docs/polar-tracking/control/index.md#can-a-different-tilt-calculation-recover-control)

For the deep, normal and shallow trials, run
`uv run analysis/benchmark_depth_conditions.py` on the released replay.
Run `uv run analysis/plot_depth_conditions.py` to regenerate the eight
deep-minus-shallow comparisons, and `uv run analysis/benchmark_depth_sensor_range.py`
to check the original packet angles and force in newtons. The native
benchmark also tests signed inclination along 180 fixed axes.
`uv run analysis/benchmark_depth_axis.py` uses the first gray deep
and shallow examples to test a different Polar-only calibration.
[Depth conditions and calibrated axis](../docs/polar-tracking/control/index.md#did-the-strap-move-farther-on-deep-trials)

`uv run analysis/benchmark_streaming_turns.py` scores the detected
turn and its later confirmation separately. `uv run analysis/benchmark_polar_quality.py`
tests whether motion outside the wearer's setup range identifies high
absolute error during the reserved trials and inter-block breaks.
[Event timing and error detection](../docs/polar-tracking/control/index.md#can-a-live-detector-confirm-a-turn)

### Test whether correcting strap play restores small adjustments

```powershell
python analysis/benchmark_inverse_play.py
```

Model partial transmission as `y = a*x + (1-a)*play(x,r)`, where `x` is
true height, `y` is measured height and `r` is the radius of motion the
linkage can absorb. Track the remembered level `q` within `a*r` of `y`
and calculate `x_hat = y + (1/a - 1)*(y - q)`. Each update uses the latest
confirmed level. It holds its output while the input is steady, with
instantaneous gain from `1` to `1/a`. The correction is at most
`(1-a)*r` in either direction and the output can pass the setup marks.
Start the memory at the first new height after a gap. Unknown movement
during the gap can leave an error within the correction range.
[Play operators and hysteresis inversion](https://dml.cz/handle/10338.dmlcz/151937)

For each Polar-only source, screen `r` of 0.05, 0.10 and 0.20 setup spans
and direct fractions `a` of 0.50, 0.75 and 0.90. Use the 20 earlier trials
and first uncued breaks for selection. Limit losses in correlation, phase,
rise/fall gain and turn height before ranking on quiet height. Both
sources selected `r = 0.10` and `a = 0.75`. Runtime uses fixed constants
and no Vernier measurements. Evaluate the 24 reserved trials on their
original clock. The quiet test requires both height MAE and the 5th–95th
percentile interval to be at most 0.10 spans in a later low window.

| Readout | Vernier r | PLV | Rise / fall gain | Peak / trough MAE | Joint quiet passes | Uncued pace changes |
|---|---:|---:|---:|---:|---:|---:|
| Vibration-corrected tilt | 0.778 | 0.933 | 0.991 / 1.006 | 0.367 / 0.323 | 0/12 | 5/48 |
| Same tilt with inverse | 0.780 | 0.929 | 1.016 / 1.038 | 0.374 / 0.319 | 0/12 | 5/48 |
| 120 ms packet mean | 0.568 | 0.912 | 0.617 / 0.595 | 0.294 / 0.425 | 0/12 | 1/48 |
| Same mean with inverse | 0.588 | 0.908 | 0.658 / 0.633 | 0.299 / 0.413 | 0/12 | 1/48 |

The largest reserved correlations in this screen were 0.785 and 0.601.
The selected corrections widened median quiet movement from 0.351 to
0.368 spans for vibration-corrected tilt and 0.349 to 0.395 for the
120 ms mean. The pilot feedback came from Vernier during acquisition.

In a synthetic linkage that transmits half of each small reversal, the
matching inverse fully restored both 0.06-span steps and held the commanded
levels at 1.60 and −0.30. Adding 0.02-span sinusoidal noise widened the
held output from 0.040 to 0.080 spans. With the same noise and a direct
linkage, the inverse raised whole-record MAE from 0.013 to 0.031 spans.
Measure reversal gain and quiet noise with independent displacement
gauges before fitting an inverse to the physical linkage.

### Can the latest packet support a quiet hold or 0.90 correlation?

Run `uv run analysis/benchmark_packet_band.py` to fit the highest attainable
positive signed correlation inside the limited-timing tracker's ±0.05-span
range on each of the 24 reserved trials. The retrospective fit uses the whole
Vernier waveform. The script checks that each optimum lies in the band and
verifies the residual against the optimality conditions. It also reports
the smallest common half-width at which the balanced mean can reach 0.90.

Run `uv run analysis/benchmark_quiet_packet_band.py` for the minimum possible
percentile spread, full range and largest departure from the actual entry
height in each of 18 low, steady intervals. Add `--write-replay` to regenerate
the shaded band from the native H10 packets on the published replay clock.
[Results and examples](../docs/polar-tracking/control/index.md#what-could-any-trace-inside-the-shaded-band-recover)

Run `uv run analysis/benchmark_quiet_discrimination.py` to fit stillness
detectors on each wearer's first uncued break and transfer them to the
other wearer's later breaks. The script also computes the smallest
attainable percentile spread over every pointwise mixture of direct tilt
and timing-adjusted feedback.
[Cross-wearer results](../docs/polar-tracking/control/index.md#can-polar-tell-a-steady-hold-from-a-small-movement)

Run `uv run analysis/benchmark_native_stillness.py` to add native travel and
vibration to the two-second linear stillness classifier on the same splits.
Read completed 36-sample packets. Project the medians of their three 12-row
groups onto the local breathing, sideways and gravity directions. If both
successive changes have the same sign, use twice the smaller absolute change
and transform it with `log1p` in mg. In the same local frame, summarize
5–30 Hz vibration with log power and regularized cross-axis coupling.
Subtract each feature's median during two normal setup breaths and take
trailing two-second medians from the latest completed packets. Fit each
logistic classifier with the other wearer's earlier Vernier labels, and
freeze the thresholds before testing. No Vernier sample enters the receiver's
setup or inference.

With native motion, quiet detection improved from 6/9 to 8/9, with false
stillness on 17/51 small movements versus 10/51 with means alone. Mean AUC
fell from 0.868 to 0.841. At an equal 10% false-stillness limit per receiver,
both rankings detected 4/9 quiet windows. With native vibration the hindsight
threshold detected 5/9. This operating-point adjustment is diagnostic and
uses the test labels. Reducing the timing adjustment with the native movement
classifier gave r = 0.773, PLV = 0.931 and 0/12 low windows both steady and
close to Vernier. The original vibration correction gave r = 0.778 and also
passed 0/12. [Published native-feature comparison](../docs/polar-tracking/control/index.md#does-motion-inside-a-polar-packet-help-identify-stillness)

Run `uv run analysis/benchmark_packet_motion_fit.py` to compare ordinary
and robust linear fits within completed Polar packets. Each estimates
XYZ at the midpoint of the latest 12 samples and uses the original
packet release and fixed rest + gain tracker. The report also measures
errors on known linear motion, transient pulses, and sustained steps.
[Packet-fit results](../docs/polar-tracking/control/index.md#can-more-samples-make-each-polar-packet-less-noisy)

Run `uv run analysis/benchmark_cardiac_subtraction.py` to test subtraction
of a frozen beat-linked XYZ template before the original 12-sample packet
average. Compare causal acceleration-only detection with and without
per-packet amplitude fitting, native low-pass filtering, and offline
acceleration- and ECG-triggered controls. The simulation includes beats
whose confirmation arrives after the affected packet is released.
[Heartbeat subtraction results](../docs/polar-tracking/control/index.md#does-removing-heartbeat-motion-help-the-breathing-estimate)

Run `uv run analysis/benchmark_packet_kalman.py` to compare packet-timed
position and velocity estimates with the live readout. The benchmark
uses the native packet clock, optionally weights by within-packet noise,
and reports held levels, direction of small movements, and changes in
uncued pace alongside waveform and depth agreement.
[Packet state results](../docs/polar-tracking/control/index.md#can-tracking-position-and-speed-recover-uncued-changes)

Run `uv run analysis/benchmark_state_blend.py` to fit linear and tree
blends on the other wearer's earlier waveform and evaluate them on the
reserved trials. The retrospective comparison verifies the largest
attainable signed correlation, the smallest peak and trough errors,
and whether steady traces can also match the measured reference height
inside the range of available outputs at each tick.
[Transferred blend results](../docs/polar-tracking/control/index.md#can-polar-choose-which-readout-to-trust)

Run `uv run analysis/benchmark_turn_displacement.py` to integrate acceleration
between presumed zero-velocity turns. The script compares a causal
Polar-only correction, a matched control with zero contribution from
integrated acceleration, and a timing diagnostic using recorded Vernier
turns. Add `--spread-packet-times` to check the inferred native sample
clock. The simulation tests 5 mm movements at fixed sensor orientations.
[Turn integration results](../docs/polar-tracking/control/index.md#can-acceleration-measure-travel-between-breath-levels)

### Can gain and rest position recover measured peak and trough heights?

Run `uv run analysis/benchmark_feedback_gain_curve.py` for fixed, uncapped
gain settings learned from two normal setup breaths. It also reports the
best per-trial order-preserving height adjustment using the whole Vernier
recording, calculated by weighted isotonic projection with tied Polar levels.
Run `uv run analysis/benchmark_marked_rest_offset.py` for a single height
shift from each preceding rest, on its own and combined with the frozen gain.
Offsets use only earlier Polar data. The archive supplies scheduled rest
markers as proxies for a deliberate recentering action. Run
`uv run analysis/plot_feedback_height_adjustments.py` to regenerate the two
wearers’ normal-depth, fifth-repeat examples.
[Peak, trough and uncued results](../docs/polar-tracking/control/index.md#does-changing-the-display-gain-recover-breath-depth)

### Adjust the Polar packet window using earlier jitter

Run `uv run analysis/benchmark_adaptive_packet_windows.py` on the two
native pilot exports. Start with the existing vibration-corrected XYZ
tilt. Preserve the Polar-only sign, range gain, and marked-rest offsets.
Use the last 60 seconds of the initial Polar rest to estimate covariance
from high-frequency residuals of the direct tilt. In feedback units, the
estimated noise standard deviations were 0.042 and 0.148 spans. No Vernier
or target samples enter the new adjustment at setup or tracking.

At each newly available packet on the 10 Hz inference clock, fit a
constant or a line to the 3, 5, and 8 latest consecutive packet levels
at their actual timestamps. These histories span about 0.72, 1.44 and
2.52 seconds at the nominal 0.36 s packet interval. Use generalized
least squares with the setup covariance. For each nested fit, read the
endpoint at the latest packet time. For a pair of fits, compute the
standard deviation of the endpoint difference as
`sqrt(variance * (w_long − w_short)ᵀ C (w_long − w_short))`, with shorter
weights zero-padded and `C` the setup lag-correlation matrix. Choose the
longest endpoint that agrees with all shorter endpoints within the
chosen multiple of this spread. Compare 1, 2, and 3 standard deviations.
This project adapts the method of comparing estimates across window
lengths. [Pointwise adaptive estimation](https://doi.org/10.1214/aos/1030741083)

For two additional variants, take the adaptive constant and adaptive
line at 2 standard deviations. Measure evidence for a slope using the
largest standardized constant-to-line endpoint difference on either
the 3- or 5-packet history. Increase the line weight from zero at no
evidence to one at evidence of 1 or 2 standard deviations. Compare
all eight adaptive or mixed variants with the six fixed fits and
the original. Each new packet supplies one adjustment. A missing
packet clears the fit history. The calculation keeps the established
scale and uses no ceiling or preset rhythm.

The existing multi-metric selection rule on 20 earlier trials selected
the adaptive line at 3 standard deviations. Compare with the recorded
Vernier waveform on 24 reserved trials and with 12 later low, quiet
Vernier windows. A window passes if both 5th–95th percentile width and
mean absolute error are at most 0.10 setup spans.

| Readout | Vernier r | PLV | Peak / trough MAE, spans | Rise / fall gain | Quiet width, spans | Joint quiet passes | Pace changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vibration-corrected tilt | 0.778 | 0.933 | 0.367 / 0.323 | 0.991 / 1.006 | 0.351 | 0/12 | 2/65 |
| Fixed 3-packet line | 0.777 | 0.931 | 0.367 / 0.325 | 0.995 / 1.011 | 0.340 | 0/12 | 3/65 |
| Adaptive line, 3 SD | 0.771 | 0.936 | 0.369 / 0.328 | 1.057 / 1.037 | 0.385 | 0/12 | 0/65 |
| Adaptive constant, 3 SD | 0.643 | 0.946 | 0.317 / 0.362 | 0.792 / 0.741 | 0.353 | 1/12 | 0/65 |
| Mixed constant and line, 1 SD | 0.753 | 0.932 | 0.364 / 0.315 | 0.991 / 0.970 | 0.366 | 0/12 | 1/65 |

The selected line moved in the Vernier direction for 21 of 51 small
uncued changes, versus 19 of 51 for the original. It recovered zero
complete pace changes. In a separate hindsight diagnostic, replace each
quiet segment with its own median and score absolute height against
Vernier. The original, selected line, and adaptive constant remained
within 0.10 spans in 2, 1, and 2 of 12 windows. The median baseline
height error with motion removed was 0.404 spans.

On the clean simulated profile, all fits preserved holds at 3.0 and
−2.0 spans in the last second, including both 0.06-span adjustments.
With simulated jitter matching setup, the selected line reduced the
worst final-second width from 0.111 to 0.011 spans. First-second MAE
increased from 0.057 to 0.105 spans. When the added jitter changed
from 0.93 to 0.64 Hz after setup, the width changed from 0.104 to
0.093 spans. In three simulated faster cycles of 3.8–4.5 seconds,
correlation changed from 0.921 to 0.884 with matching jitter. The
simulation measures response to known input. The wearer-directed
validation still needs actual Polar-driven feedback with Vernier and
airflow recorded concurrently.

### Replay recorded strap tension through a Polar rotor

The Go Direct belt measures the force pulling on its short strap. Test a
separate arrangement where strap tension turns the H10 against a return
spring. Run `uv run analysis/benchmark_tension_rotor.py` on the two native
pilot exports. Use the actual 10 Hz Vernier force only as the known
load applied to the virtual fixture and as the scoring reference. Across
the 24 reserved waveforms, recorded forces ranged from **0.628 to
14.405 N**. The median trial's 5th–95th percentile range was 6.014 N.
The force replay is an engineering transfer test driven by its own
reference. It gives no evidence about the agreement between two worn
straps. [Go Direct force measurement](https://www.vernier.com/manuals/gdx-rb/)

With torque arms of equal 15 mm radius, a spring of stiffness `k` N/mm
turns the drum as a force `F` N changes. Model travel as
`x = (F − 10 N) / k`. Compare stiffnesses of 0.4, 0.6 and 0.8 N/mm
with ±20 mm of available drum travel. Mark force outside that mechanical
range as unavailable. Interpolate the recorded force to a 100 Hz
fixture drive, apply a 40 ms first-order settling model with unity
steady-state gain, and model 0.10 mm of play. Project the angle to
gravity, add 2 mg standard deviation of independent axis noise and
quantize to whole mg. Set the Polar calibration from three known static
loads at −4, 0 and +4 mm. Freeze the resulting piecewise linear
conversion to newtons. Its slopes extend beyond the setup points.

Release 36-sample packets with 20, 70, 160, 60 and 30 ms repeated
simulated delivery delays. Run the existing 30 ms packet readout at
50 Hz with three start phases, then score the original 10 Hz Vernier
rows. At 0.6 N/mm, all 24 loads were in range and reached r ≥0.90 at
each phase. Median r and phase locking were 0.970 and 0.9991 at 100 Hz
and 0.984 and 0.9996 at 200 Hz. At 200 Hz the peak and trough MAE were
0.209 and 0.143 N, and rise and fall gains were 0.938 and 0.933.
With a 10 N neutral, the 0.4 N/mm spring fully covered only 9 of 24
loads. The same spring centered at 8 N would span 0–16 N. That
interval covers all 28,814 native force samples across the full
tracking trials, which ranged from 0.39 to 15.25 N, with 0.75 N
of headroom above the largest recorded value. The 0.6 N/mm spring
retains more headroom for the separate 1–19 N bench test. The 0.8
N/mm spring covered all 24 reserved trials and had larger height
errors.

Apply known four-second holds at 19 and 1 N. Reverse by 0.20 N
at each level with no change to calibration. The 0.6 N/mm example
uses setup masses equivalent to 7.6, 10.0 and 12.4 N. Across three
packet start phases, the worst first-second and final-second errors
at 0.03 mm play were 0.192 and 0.026 N. The final-second width stayed
within 0.028 N. The high-to-lower and low-to-higher reversal gains were
0.927 and 0.933. At 0.10 mm play they fell to 0.716 and 0.717.
A two-degree support tilt biases the estimate by about 0.314 N.
Applying it late in the original high and low holds and returning
the support during the next steps produced −0.856 gain on the low
reversal. Polar saw a change of angle and had no way to identify its
source in this setup.

Run the same fixed scale through synthetic cycle lengths of 10, 4,
7.5 and 3.5 seconds at depths of 2, 5, 3 and 6 N. At 200 Hz the
individual cycle correlations were 0.985, 0.937, 0.978 and 0.920,
with depth gains from 0.983 to 0.991. The fastest cycle reached
r = 0.874 at 100 Hz. The simulation imposes these loads externally.
No expected cycle rate enters the Polar readout.

Use the [known-load bench procedure](../experiment/polar-linkage-bench/README.md#bench-test-strap-tension-with-a-return-spring)
to check those transfer errors against installed hardware. The scorer
passed both signed 0.20 N reversals and all four holds in a generated
Polar XDF. A separate generated low hold at the wrong level was rejected
even though the signal stayed steady. Wearer validation still requires
concurrent independent Vernier and airflow on the common acquisition
clock.

### Check tension reversals during recorded torso motion

Run `uv run analysis/benchmark_tension_pivot.py --optics <standing-archive>`
on the [Handley et al. marker archive](https://doi.org/10.17866/rd.salford.32587968.v3).
Use the front-to-back shaft selected in the earlier eight-person
placement comparison. Read the back-frame roll and the estimate of
lateral acceleration from the 25-frame derivative window. Use
223 complete four-second motion blocks from 13 reserved people.
Impose known forces of 1 and 19 N as separate engineering inputs.
After a 1.5 s warmup, pair each fixed-load control with a 0.20 N
change over 0.5 s in the same recorded motion. Increase from 1 N
and decrease from 19 N. The participants supplied torso motion.
The force changes in this test were imposed by the simulation.

Keep the 0.6 N/mm spring, 15 mm rotor and independent three-load
calibration. Model 0.03 mm of play and 40 ms of settling. Compare a
stationary stand, a rigid support moving with the torso, and the
existing 75 g weighted support with its center of mass 25 or 50 mm
below the pivot. Use the existing small-angle gravity and lateral
acceleration model. At 25 mm, chassis stiffness is 8% of the total
restoring stiffness. Keep the same chassis stiffness when moving
the center of mass to 50 mm.

The residual moment arm represents unbalanced torque at the cable
guide after calibration. It is an effective value inferred from
torque divided by force. Compare zero, 2.5, 5 and 10 μm where listed.
Ramp the arm over the same half-second on the control and reversal
takes. Use its sign to oppose the change. Multiply by the current
force to obtain the extra torque. A 5 μm residual at 19 N gives
0.095 mN·m. The same residual at 1 N gives 0.005 mN·m.
Neither the optical posture nor the fixture's actual applied load
enters the H10 inference code. [Measured cable friction](https://doi.org/10.1109/ICRA.2014.6907732)

Cycle among three packet start phases. Model 36-sample packets at
200 Hz with repeated delivery jitter, using the last 30 ms and
50 Hz display updates. Use the same packet phase for each pair.
For a pass, the control must have mean height error and 5th–95th
percentile width at most 0.10 N and show no false 0.16 N step.
The motion must reach at least 0.16 N in the commanded direction
for 0.20 s within the first second, settle with gain from 0.8 to
1.2, and be within 0.10 N of the true final level on average.

| Support and residual arm | Paired passes at 1 N | Paired passes at 19 N | Fixed 19 N controls passed | Median high reversal gain |
|---|---:|---:|---:|---:|
| Fixed stand | 223 | 223 | 223 | 0.954 |
| Rigid body support | 90 | 101 | 138 | 0.980 |
| 25 mm pivot, balanced | 211 | 214 | 220 | 0.966 |
| 25 mm pivot, 2.5 μm | 208 | 145 | 220 | 0.860 |
| 50 mm pivot, balanced | 212 | 213 | 218 | 0.966 |
| 50 mm pivot, 2.5 μm | 210 | 193 | 218 | 0.911 |
| 50 mm pivot, 5 μm | 210 | 139 | 218 | 0.858 |
| 50 mm pivot, 10 μm | 206 | 36 | 217 | 0.749 |
| 50 mm pivot, 2.5 μm, selected damping | 214 | 198 | 220 | 0.916 |

Each cell is out of 223 pairs or controls, except the gain column.
Only the three packet start phases vary for the fixed stand. Its
repeated counts use the same matched denominator as the moving
supports.
The main comparison uses damping ratio 0.20. On 119 separate
motion blocks from eight development participants, compare damping
0.05, 0.10, 0.20 and 0.35 at 19 N with the 50 mm pivot and 2.5 μm
residual. They pass 73, 97, 101 and 103 pairs. Freeze 0.35 for the
last row. The pivot case at 10 μm misses many small changes even as
217 fixed loads look steady and accurate. The rigid support also
produces controls that look quiet at the wrong absolute height.

A separate static budget starts with 0.04 N allowable loss
for a 0.20 N reversal. Subtract the 0.018 N due to 0.03 mm of
play. The remaining force error corresponds to 0.140° at the
drum. The modeled pendulum admits 0.049 mN·m at 25 mm ballast
offset and 0.094 mN·m at 50 mm. At 19 N these equal residual
arms of 2.57 and 4.94 μm. This budget assumes all remaining
error is static torque. The packet replay includes dynamic
errors and missed early responses. Qualify the actual cable
path and damping under load. A fixed stand is the laboratory
comparison for the spring rotor. The model fixes its support
and applies known force directly, so a separate test still
needs to measure what a moving wearer's strap transmits.
[Cable-routing bench check](../experiment/polar-linkage-bench/README.md#check-cable-routing-under-low-and-high-tension)

### Measure force on both sides of the Polar cable

Run `uv run analysis/benchmark_tension_route.py` on the native pilot
exports. Start with the spring rotor on a fixed support. Let `b`
denote the product of friction coefficient and total sheath bend in
radians. For every prescribed input force `F`, the idealized static
capstan band is `[F exp(−b), F exp(b)]`. The output stays at its last
value while that force is inside the band, and follows the nearest bound
otherwise. This is a stress model for movement and reversal in the cable.
No measured friction coefficient or bend profile was available for
the proposed fixture. [Wire and sheath force model](https://doi.org/10.1155/2022/5552166)

Apply the same four-second high and low holds and 0.20 N reversals
as in the [fixed-stand model](#replay-recorded-strap-tension-through-a-polar-rotor).
Use the tighter 0.03 mm play case, 0.6 N/mm spring, existing 200 Hz
packet clock and independently defined force anchors. The cable uses
past and current force in the model. The real-time readout receives
only the resulting virtual Polar packets. Drive a separate waveform
test with the 24 archived Vernier force recordings and compare
against the same known input at the original score times.

| Friction × bend | High cable gain | High Polar gain | Low Polar gain | Median force r at 200 Hz |
|---|---:|---:|---:|---:|
| 0 | 1.000 | 0.927 | 0.933 | 0.986 |
| 0.0005 | 0.906 | 0.822 | 0.927 | 0.985 |
| 0.001 | 0.811 | 0.737 | 0.927 | 0.985 |
| 0.002 | 0.622 | 0.550 | 0.915 | 0.985 |
| 0.005 | 0.055 | 0.022 | 0.894 | 0.984 |
| 0.01 | 0.000 | 0.013 | 0.821 | 0.982 |

Every model reached r ≥0.90 in all 24 waveforms across the three
packet phases. At 19 N, allowing the cable to use the entire 20%
loss budget for a 0.20 N downward step gives a maximum modeled
`b` of 0.001058. Reserve 0.018 N for the modeled rotor play and the
remaining budget gives `b` = 0.000582. This calculation assumes a
preceding rise, so the cable starts the reversal at its lower bound.
When the load stays fixed and the modeled bend product decreases
from 0.01 to 0.001, the force at the drum changes by 0.009 N at
1 N and 0.170 N at 19 N. The upstream force stays the same.

The [two-gauge bench procedure](../experiment/polar-linkage-bench/README.md#record-both-ends-of-the-tension-cable)
records input tension, drum tension and emitted Polar force on
the common XDF clock. Pair gauge values to each Polar emission
using the latest observed sample within the declared age. Use
the native gauge readings to qualify the applied loads and the
matched late medians to measure the cable error, local readout error,
and their sum. Report range and drift for all three stages. A
signed change is scored only when the measured input is within
80–120% of the commanded step. Subtract the measured input change
from the drum change, then subtract the drum change from the
Polar change. With a recorded change marker, also report each
stage's first sustained crossing of 80% of the real input step
for 0.20 s within the first second. Timing requires coverage of
that complete second.

A live serial-to-LSL rehearsal with generated gauge replies
recorded 31 frames. The outlet and the audit CSV agreed on all
timestamps and preserved one missing drum reading. A generated
XDF separated a cable that passed only a quarter of the high
reversal from a Polar readout that passed only a quarter of the
low reversal after the drum received it in full. An injected
first-second gauge gap left the early timing unqualified while
preserving the measurable late step. The bench tests still need
actual calibrated force sensors on the assembled fixture.

### Audit paired radar and Vernier force recordings

From the [version 2 file manifest](https://api.figshare.com/v2/articles/33286755/versions/2),
download the ten `P*_S1_Raw Data FMCW Radar.bin` files and all twenty
`P*_Vernier.csv` files to an ignored local directory. Verify their published
MD5 sums. The two radar files within each pair contain the same capture
according to the manifest. The study also releases heart-rate summaries
from the H10. This comparison uses radar and raw Vernier force.

```powershell
uv run analysis/benchmark_vernier_radar.py .for-ai-local/vernier-chest-motion-33286755 --out .for-ai-local/vernier-chest-motion-33286755/benchmark.json
```

In the 10 Hz force files, `P1_S1_Vernier.csv` and `P2_S1_Vernier.csv` are
byte-for-byte identical through all 2,610 samples. Exclude both labels.
Three within-pair references also share an identical prefix before the
final 180-second crop, after which the two force traces differ. The
source's comparison script resets each clock at the start of its cropped
window. The raw radar files carry no corresponding shared sensor event.
Three of the ten radar captures end with an incomplete frame, which the
benchmark drops.

Read the four receive channels from the first transmit chirp. Apply a
Blackman window and a 1,024-point range transform. During the first 30
seconds, find the largest 0.08–0.55 Hz complex motion energy between
0.4 and 2.5 m for each sector from 20° to 60° off center. Freeze both
range bins and steering angles. The three readouts are unwrapped phase,
phase after subtracting a circle center fitted during radar setup, and
accumulated phase increments from consecutive complex samples. Each uses
past and current radar frames. No rhythm is imposed on the readout.
The two selected range bins are within 0.04 m in nine pairs, so the two
beams may pick up the same person's movement or a shared reflection.

Compare both the assigned and opposite-side belt files. On the nominal
file-end clock, report absolute correlation as a timing check. For a
separate diagnostic, use the 40–84 s interval to choose sign and a shift
from −8 to +8 s in 0.1 s steps. Maximize absolute correlation in the
0.08–0.55 Hz band and freeze the choice. Score signed Pearson correlation
and 0.04–0.45 Hz Hilbert phase locking on 94–170 s. Neither score feeds
back into the readout. The clock correction can confuse respiratory
phase with clock error.

Scale the radar and Vernier independently with their 5th and 95th
percentiles from the early alignment interval. Leave the values unclipped.
Find Vernier turns with 0.2-span prominence, 0.12 s Gaussian smoothing
and 0.7 s minimum separation. Use the same times on both signals to
score absolute peak and trough error and signed excursion gain. Require
both median errors ≤0.15 spans and both median gains within 0.8–1.2.

| Readout | Absolute r on nominal clock | Later signed r | Later PLV | Peak / trough error, spans | Rise / fall gain | Opposite-side signed r |
|---|---:|---:|---:|---:|---:|---:|
| Phase | 0.105 | 0.100 | 0.276 | 0.909 / 1.096 | 0.194 / 0.125 | 0.089 |
| Phase with setup center | 0.092 | 0.092 | 0.239 | 0.936 / 1.076 | 0.161 / 0.139 | 0.110 |
| Phase increments | 0.128 | 0.110 | 0.256 | 0.755 / 0.998 | 0.163 / 0.173 | 0.117 |

Entries are medians across the 18 available comparisons per readout and
pairing. Each assigned-side readout passed 0 of 18 correlation and 0 of 18
combined amplitude checks. Median absolute fitted shifts ranged from 3.9
to 4.35 s. This result leaves the underlying sensor disagreement
unresolved because the pair assignments and clock alignment are inferred.

Independently scan all four-second force windows on the 10 Hz grid after
the first 30 s of the final crop. The peak-to-peak force range must stay
within 0.10 early spans, with a median at or below 0.25 for a low plateau
or at or above 0.75 for a high plateau. Three distinct traces had a low
plateau and zero had a high plateau. The paired later interval also had
zero qualifying windows on its assigned-side four-second grid. The
archive supplies no independent airflow or confirmed voluntary holds.
Keep the physical test on a verified shared clock with independent airflow
and recorded H10 motion. [Study recording protocol](../preregistration/respyra-h10-validation.md#wearer-directed-bio-responsiveness-development-block)

### Replay recorded fast breathing and holds through the H10 tracker

Get the 24 `RR_Belt_*.csv` files and `03_protocol-phases.csv` from the
[AGH contactless respiration archive](https://doi.org/10.58032/AGH/EGVPXQ).
Use the raw resistance column on its 15.625 Hz clock. The study inferred
fast-breathing and apnea intervals from the belt’s derived respiratory
rate. One session had no qualifying fast bout and contributes only to
the hold comparison. The archive has no accelerometer or independent
airflow recording and cannot establish the physiological onset of a hold.

```powershell
uv run --script analysis/benchmark_archived_belt_holds.py <archive-folder>
```

Fix each input's scale with the 5th and 95th percentiles of resistance
in the first 30 seconds. Drive an ideal 15 mm radius rotor so one setup
span represents 2 mm of travel. Interpolate the known mechanical input
onto the simulation clock and quantize gravity to 1 mg. Run the existing
Polar tracker at 10 Hz with 36 samples per packet at modeled 100 and 200 Hz
and three packet starting offsets. Impose repeatable receipt delays of
20, 70, 160, 60 and 30 ms. Use only packets available when the tracker
emits a level. Score at the original belt times with no shift. This tests
packet timing and processing with exact mechanical transfer. It leaves
out mount error, electronic noise and user interaction. The resistance
normalization defines the simulated movement and does not change how a
physical H10 is calibrated.

For fast breathing report signed Pearson r, phase locking and absolute
phase lag, depth agreement, rise and fall gain, and peak and trough error.
For holds report the 95th-percentile absolute height error in the first
and fourth annotated seconds and seconds 10–14. Take the median within
each wearer across packet starting offsets and sessions, then across wearers.
One of 12 wearers had no complete eligible cycles in the fast segment,
so 11 contribute to cycle metrics. All 12 contribute to correlation and
hold height. Later hold levels were outside the setup range in 8 of 24
sessions. Their raw belt signal had a median 5th–95th range of 0.014 setup
spans in seconds 10–14.

| Virtual 200 Hz readout | Fast breathing r | Phase locking | Rise / fall gain | Fourth-second error, spans | Seconds 10–14 error, spans |
| --- | ---: | ---: | ---: | ---: | ---: |
| Last 30 ms mean | 0.580 | 0.958 | 0.432 / 0.430 | 0.009 | 0.009 |
| Short lead | 0.698 | 0.913 | 0.650 / 0.642 | 0.009 | 0.010 |
| Confirmed 150 ms lead | 0.697 | 0.941 | 0.708 / 0.750 | 0.009 | 0.011 |
| Causal 0.05–1.5 Hz band-pass of 60 ms mean | −0.089 | 0.921 | −0.041 / −0.066 | 0.594 | 0.520 |

The fast reference median was 37.7 breaths/min. In the 30 ms average,
fixed 20 ms delivery delay with the same 36-sample packets raised r from
0.580 to 0.712. With the delay held at 20 ms, shortening the packet to
20 samples raised r to 0.798. These are transport controls. They do not
establish that physical H10 firmware can shorten its packets. With the
original delay variation, the short lead reduced the median absolute
phase offset from 44.6° to 33.8°, while the confirmed 150 ms lead reduced
it to 24.5°.

In the original two Polar–Vernier pilots, the confirmed 150 ms lead reached
r = 0.462 on the 24 reserved trials. The 60 ms average scored 0.537 and
vibration-corrected tilt 0.778. The external replay uses an ideal virtual
rotor at a higher sample rate and the raw belt as input. Keep the primary
comparison on a shared Polar–Vernier clock with the wearer seeing Polar
feedback and airflow recorded separately.

### Separate packet timing from Polar waveform error against Vernier

```powershell
uv run analysis/benchmark_vernier_delay.py
```

Use the two original Polar and Vernier recordings with the existing
calibration and clock reconstruction. Keep the 24 reserved trials and
the final uncued interval in each recording. Test the following readouts
against the same recorded Vernier levels. Use the longest common
contiguous span of at least 30 seconds in each window. Exclude samples
within 1.5 seconds of the tracking boundaries so shifts stay within
the same interval. There are 8,886 common trial ticks and 1,671
and 1,670 final uncued ticks from the two pilots after the ten-second
rest mark. Balance the paced results by pilot and condition, and
average the two uncued results equally.

- **Fixed delay of the measured reference.** Read the original
  Vernier waveform with delay from 0 to 1.5 seconds in 0.1-second
  steps. This measures timing sensitivity with exact chest height as the input.
- **Ideal transducer on the recorded packet schedule.** At the
  native Polar sample times, give a virtual transducer the
  calibration-scaled Vernier level interpolated between recorded
  force samples within 300 ms. Use the last sample or the final
  120 ms average of each 36-sample packet. Make a packet eligible
  at its inferred completion plus the modeled delivery delay.
  At each 10 Hz tick, use the latest eligible packet, with a
  750 ms maximum sample age. The original acquisition lacks an
  independent host receipt or photodiode trace.
- **Timing sensitivity of the recorded Polar readout.** Reconstruct
  the confirmed sideways half correction with the original
  Polar-only setup and marked rest offsets. Compare a single
  advance or delay up to 1.5 seconds in 0.1-second steps.
  Also let each trial choose its best shift after scoring.
  Positive advances use later samples and serve as retrospective diagnostics.

On the paced trials, a 500 ms fixed delay gave **r = 0.935** and
peak/trough errors of **0.097/0.051** setup spans. At 600 ms,
r was **0.912** while peak error rose to **0.108** spans. Correlation
fell below 0.90 at 700 ms. In the two final uncued intervals,
correlation fell below 0.90 at 500 ms. These are tested sensitivities
to a total fixed delay, with no amplitude or sensor error introduced.

| Readout | Paced signed r | Uncued signed r |
| --- | ---: | ---: |
| Ideal final 120 ms packet mean, zero additional delay | 0.980 | 0.970 |
| Ideal final 120 ms packet mean, 200 ms additional delay | 0.947 | 0.915 |
| Ideal final 120 ms packet mean, 250 ms additional delay | 0.937 | 0.896 |
| Ideal last packet sample, 250 ms additional delay | 0.948 | 0.916 |
| Recorded Polar, original timestamps | 0.799 | 0.572 |
| Recorded Polar, hindsight shift per trial or uncued recording | 0.828 | 0.741 |

The best single hindsight shift in the paced trials advanced Polar by
200 ms and moved r from 0.799 to 0.807. Six of 24 trials reached r = 0.90
with their own favorable shift. With the ideal 120 ms average and
250 ms extra delivery delay, uncued phase locking was **0.993** while
rise/fall gains were **0.777/0.775**. Using the last ideal sample at
the same delay gave uncued gains of **0.809/0.805**.

In the separate synthetic sequence, include four-second high and low
holds, both outside setup, and an additional **0.06-span** adjustment
from the low level. A 500 ms delay caused worst first-second mean
absolute height error of **0.378 spans** across holds. By the fourth
second the estimate had no height error and retained the entire
small adjustment. The simulation tests the effects of delay on a known
input. Qualify actual timing and held height together in the
[shared-clock wearer protocol](../preregistration/respyra-h10-validation.md#equipment-timing-and-recording).

### Test a timing advance that preserves held height

```powershell
uv run --script analysis/benchmark_bounded_timing_filter.py
```

On each 10 Hz tick, add a weighted sum of differences between the
newest level and levels 0.1, 0.2, 0.4, 0.8 and 1.2 seconds earlier.
Choose the weights in advance by least squares over 0–0.65 Hz with
a penalty for corrections in 1.2–4.8 Hz. Fit target advances of
120 and 240 ms while keeping weights nonnegative and their sum at
or below 0.10 or 0.25. For an isolated input step, the weight sum
limits temporary overshoot to the same fraction of the step size.
The output can continue past the setup range. A steady input gives
zero correction after the finite history fills. Restart with the
next available level after a blank. The achieved low-frequency
advances were 40–73 ms. No subject data enter the filter design.
[Finite-history predictor design](https://eurasip.org/Proceedings/Eusipco/2002/articles/paper118.pdf)

The predictor test used the original Polar-only setup and applied
the new correction to either vibration-corrected tilt or a 60 ms
terminal average. Score against Vernier at recorded times. The 20
chronologically earlier trials selected the unmodified vibration
readout under the existing development criteria. Across the 24
reserved trials, the timing variants gave the following results.

| Readout | Signed r | PLV | Peak / trough MAE, spans | Recovered uncued pace changes |
| --- | ---: | ---: | ---: | ---: |
| Vibration-corrected tilt | 0.7777 | 0.9328 | 0.367 / 0.323 | 2 of 65 |
| Vibration-corrected tilt with 10% step allowance | 0.7768 | 0.9314 | 0.371 / 0.321 | 2 of 65 |
| Vibration-corrected tilt with 25% allowance, 240 ms design | 0.7753 | 0.9305 | 0.375 / 0.320 | 2 of 65 |
| 60 ms terminal average | 0.5371 | 0.8847 | 0.296 / 0.426 | 2 of 65 |
| 60 ms terminal average with 25% allowance, 240 ms design | 0.5271 | 0.8802 | 0.303 / 0.419 | 0 of 65 |

No variant passed both height and motion limits in the 12 low,
quiet Vernier windows. In a separate known-input simulation of 360 ms
packets with variable receipt delay, the 240 ms design with 25% allowed
overshoot raised fast-breathing r from 0.619 to 0.714. PLV changed from
0.977 to 0.922. Every design retained the full simulated high and low
levels and both 0.06-span adjustments by the fourth second in the clean
case. With 0.02-span Gaussian noise, the worst fourth-second absolute
error rose from 0.034 to 0.040 spans with this design. Preserve the
uncorrected readout for the physical wearer comparison.

### Test a trailing fit with absolute slope penalties

```powershell
uv run --script analysis/benchmark_trailing_trend_filter.py
```

At each 10 Hz output tick, fit to the last 7 or 13 available consecutive
vibration-corrected levels by minimizing squared error plus an absolute
difference penalty. Use first differences for total variation or second
differences for L1 trend filtering. Try penalty weights of 0.02 and 0.08
setup spans. The fit emits its newest value and restarts after missing
data. The first six or twelve ticks after a gap use the measured level
while the window fills. Filter strength and setup stay fixed within each
run. Vernier enters only when comparing performance.
[Total variation](https://lcondat.github.io/publis/Condat-fast_TV-SPL-2013.pdf) · [L1 trend filtering](https://web.stanford.edu/~boyd/papers/pdf/l1_trend_filter.pdf)

The second-difference penalty is zero for a constant slope. Both
penalties are zero on constant holds. In the bounded dual, the last
coefficient gives the change from the newest measured level. The change
is at most the penalty weight at any height. Unit tests exercised high
and low levels outside setup, clean rising inputs and interrupted feedback.
A 13-tick slope fit took 0.48 ms median and 1.02 ms at the 99th percentile
across 3,001 synthetic updates on the analysis PC. These are solver times.

Earlier trials selected the seven-tick total-variation fit with weight
0.02. On 24 reserved trials it changed signed r from 0.7777 to 0.7766 and
phase locking from 0.9328 to 0.9334. Typical motion in low, quiet
windows fell from 0.351 to 0.335 setup spans. Both readings passed zero
of 12 windows for height and steadiness. The original followed two of
65 uncued pace changes and the selected fit followed zero. None of the
eight variants improved signed r. In the clean simulation, all variants
held their original levels and retained both 0.06-span adjustments by
the fourth second. With injected spikes and noise, the seven-tick slope
fit with weight 0.02 increased the worst fourth-second absolute error
from 0.184 to 0.202 spans.

Run with `--bounds-only` to allow every tick an independent correction
of up to the same penalty weight and use Vernier in hindsight to choose
the best possible waveform. At 0.02 spans the mean correlation ceiling
was 0.811. At 0.08 spans it was **0.885**. A correction range of at least
**±0.0983 setup spans** was required before the 0.90 mean was even
feasible in this relaxed calculation. At ±0.08 spans, eleven of twelve
quiet windows were ruled out by the height or steadiness bound alone.
These are bounds for a correction applied to the archived vibration
readout. The calculation does not establish a causal rule that achieves
them. Keep the existing comparator for the wearer-directed test.

### Separate breathing height, swing size, and timing errors

```powershell
uv run --script analysis/benchmark_breath_error_components.py
```

Rebuild the vibration-corrected Polar readout using the existing completed
packet history, two cued Polar setup breaths and rest marks. On the common
10 Hz clock, find Vernier trough-to-trough intervals with one prominent peak.
Use a 0.10-setup-span prominence threshold and a maximum reference gap of
0.25 s. Require paired Polar coverage including both troughs. Score the
opening trough through the last tick before the closing trough. This kept
7,459 of 9,579 paired ticks in 85 cycles across the 24 reserved paced trials
and 5,844 of 6,602 ticks in 98 cycles from the six later uncued blocks.

For each breath, write recorded mean squared error as
`(mean(Polar) - mean(Vernier))² + (SD(Polar) - SD(Vernier))² +
2 × (SD(Polar) × SD(Vernier) - covariance(Polar, Vernier))` using population
statistics. Weight these contributions by ticks within each block, give
blocks equal weight within a wearer, and average the two wearers. The paced
error shares are 77.4% center, 10.6% swing size, and 12.0% shape and timing.
For uncued breaths they are 63.4%, 27.1% and 9.6%.

Use Vernier to match just the breath mean, fit an offset and nonnegative
least-squares gain, or additionally choose one integer shift from the
specified range at 0.1 s intervals. Each fit minimizes squared error on
the same Vernier ticks. The shifted source must be fully observed on the
original clock. The retained paced samples gave r = 0.784 as recorded and
0.853 with offset and gain (mean block RMSE fell from 0.402 to 0.136 setup
spans). An earlier-only shift of up to 1.0 s gave r = 0.866. Allowing later
samples also gave 0.897 at ±0.5 s and 0.907 at ±1.0 s. The last fit used later
Polar for 56 of 85 breaths, earlier Polar for 26, and the original time for
three. Its uncued correlation was 0.848. These fits use Vernier throughout
each reserved breath and serve only to diagnose error.

Separately, subtract the median Polar-minus-Vernier error from each of the
12 later low quiet windows. This gives the best constant offset for mean
absolute height error and leaves the Polar percentile spread unchanged.
Median height error fell from 0.470 to 0.103 setup spans. Six windows then
met the 0.10-span height tolerance, and zero passed both the height and
spread tolerances. The wearer validation still requires concurrent Vernier,
airflow and actual on-screen Polar feedback to test held levels and timing.

### Weight forecasts by recent Polar packet errors

```powershell
uv run --script analysis/benchmark_packet_forecast_adaptation.py
```

Use the signed breathing tilt from the existing three-axis Polar setup,
the fixed gain from two cued breaths, and the same marked-rest adjustment.
For each completed 36-sample H10 packet, evaluate a zero slope and ordinary
least-squares slopes ending at the packet tail over 12, 24 and 36 samples.
Keep the newest 12-sample mean as the base height. Restrict each slope to
the direction of the 12-sample slope and cap its magnitude at twice that
short slope's magnitude. A level 12-sample tail produces zero correction at
every height. Multiply the blended slope by measurement age up to 0.36 s
and limit the correction to ±0.25 setup spans. Blank after 0.75 s.

Each new packet supplies three 12-sample means to assess the forecasts from
the preceding packet at the three block end times. Use complete pairs with
end timestamps within 40 ms of the nominal 0.36 s cadence. Reset forecast
weights and use the measured height at the first packet after a gap. Test
equal weights or weights proportional to `exp(-L / 0.05²)`, where `L` is
exponentially discounted mean squared error in setup spans squared. Use
loss half-lives of 0.72, 2.16 and 7.2 s. The replay uses sample-based packet
release times from the archive. Tests check that later packets and their
delivery cannot affect any earlier output.
[Discounted forecasting losses](https://discovery.ucl.ac.uk/id/eprint/10191316/)

In the final rests, compare 292 and 305 complete packet pairs. Keeping the
last measured level gave next-packet RMSE of 0.182 and 0.048 setup spans.
The best weighting rule for each wearer gave 0.184 and 0.058. Allowing an
independent weight for every forecast target in hindsight gave lower bounds
of 0.163 and 0.040. A better selection rule could improve Polar's own
short forecasts within this range, while the independent belt comparison
constrains how much that would help breathing feedback.

Compare the four weightings as standalone forecasts and add one-quarter
or one-half of each forecast correction to the vibration-corrected tilt.
The 20 earlier trials and first breaks selected the half-strength equal
blend. On 24 reserved trials, r changed from 0.77769 to 0.77300. The best
reserved adaptive blend was 0.77768. All measured blends passed zero of 12
low quiet windows for both motion and height. For an upper bound, let
Vernier in hindsight choose any value between the original vibration level
and the level with the strongest available forecast correction at each
tick. The best mean paced r was **0.81445**. At most five of 24 trials could
reach r ≥ 0.90, and every quiet window failed at least one separate
feasibility limit for height or motion. This calculation covers the
tested forecast family and its convex blends.

In the native-packet simulation with varying release delays, all four
forecasts matched the clean settled heights and retained both 0.06-span
adjustments. With quantization, noise and an injected movement unrelated
to the command, the 0.72 s weighting raised fast-breathing r from 0.468 to
0.792 while the worst fourth-second height error increased from 0.025 to
0.068 setup spans. Retain the vibration-corrected comparison for wearer
testing and evaluate whether better measured tilt and shorter actual packet
delivery improve held levels and timing.

### Repair brief XYZ impulses before tilt and vibration

```powershell
uv run --script analysis/benchmark_native_impulse_repair.py
```

For each completed 36-sample packet at native 100 Hz, inspect one-sample
runs or runs of up to two samples. Interpolate the three axes between the
samples immediately outside a run. Require every candidate sample to
deviate from that line by at least 10, 20 or 40 mg in Euclidean distance.
The jump between the two neighbors and the single step outward on each
side must all be at most half the cutoff. Check longer runs first and
leave the first and last two samples alone. Every repair uses only the
current completed packet. Receive times and the original 10 Hz score
clock stay the same.

After the existing two-breath gain setup, apply the repair in three
ways. Add the calibrated tilt difference between the repaired and original
120 ms means to the reference readout. Or recompute only the 5–30 Hz
vibration features from the repaired samples before averaging the last
five packet matrices. Or combine both adjustments. Keep the original
orientation, setup gain, marked-rest offsets and vibration fit. These 18
comparisons separate the direct tilt effect from the spectral effect.
[Related transient detection research](https://ascelibrary.org/doi/10.1061/%28ASCE%290733-9429%282002%29128%3A1%28117%29)

Select settings from 20 earlier trials and the first breaks, then score
24 reserved trials and six later uncued blocks. The selected 10 mg rule
with runs up to two samples and both adjustments repaired 149/255,636
and 62/310,032 native readings after setup in the two pilots. Against
Vernier, reserved r was 0.77759 versus 0.77769 for vibration-corrected
tilt. Phase locking was 0.933, rise and fall gains were 0.992 and 1.006,
and the typical low quiet-window width and level MAE were 0.351 and
0.470 spans. The highest r among all reserved variants was 0.77828, from
one-sample 40 mg repair applied only to vibration. Only one quiet window
changed under any setting, by at most 0.014 spans at a single tick. Every
setting passed zero of 12 quiet windows for both height and steadiness
and recovered two of 65 uncued pace changes.

At 20 mg, the two-sample rule found all 135 injected interior samples in
the virtual native H10 packets. Compared with the corrupted signals, the
worst absolute direct-tilt error in the fourth hold second fell from
0.551 to 0.021 spans, and the relative vibration-matrix error fell from
14.683 to 0.008 in Frobenius norm. No samples changed in the clean case.
A sustained offset across entire packets during a high hold left the
worst fourth-second error at 0.455 spans. These are imposed motion cases.
The archived quiet windows do not identify the source of the mismatch or
establish that a wearer can hold the feedback at a chosen level.

### Match apparent Polar steps against Vernier

```powershell
uv run --script analysis/benchmark_matched_polar_steps.py
```

Use the frozen Polar setup and the original 10 Hz output clock. Take
disjoint four-second windows in the two later breaks and final rest of
each pilot. Begin scoring after the marked rest adjustment and require
complete native-source coverage. Subtract the mean of the first five
ticks from the mean of the last five. The same constant rest offset
cancels in all three Polar steps. Subtract the direct step from live
rest + gain to obtain its timing contribution. Subtract live rest +
gain from vibration-corrected tilt to obtain the vibration contribution.

Include apparent steps of at least 0.10 setup spans on vibration-corrected
tilt. Call Vernier quiet when its 5th–95th percentile spread is at most
0.10 spans and its absolute endpoint step is below 0.05. A comparison
window must have at least 0.10 spans of Vernier movement in the same
direction as Polar. Match within a wearer but across different blocks.
Require the two Polar steps to share a sign and differ by at most 0.15
spans. Maximize the number of unique pairs before minimizing the total
absolute difference in steps. Repeat with cutoffs of 0.075 and 0.25 spans.

Each wearer had 80 covered windows. Three and four quiet-belt windows,
respectively, contained a qualifying apparent Polar step. For the first
wearer, direct tilt alone was already farther than 0.05 spans from the
Vernier step in all three. No convex blend of the three Polar readouts
could meet that tolerance there. For the second wearer, direct tilt
passed two, and a blend fitted separately for each window could pass
three. For all five unique pairs, which persisted at all three matching
cutoffs, the median absolute step difference was 0.033 spans on Polar
and 0.278 spans on Vernier.

For each pair, check with linear programming whether a shared blend can
keep the quiet endpoint step within 0.05 spans of Vernier and keep 80–120%
of the same-direction Vernier step in the other window. Compare direct
to vibration-corrected blending or include live rest + gain in the blend.
Both passed one of five pairs. When allowed separate weights for the
two windows in hindsight, the full three-way blend could still meet
both requirements in only one of five pairs. These bounds apply to a
constant weighting within each observed episode and to these readouts.

The synthetic case rotates the measurement by the same angle in two
scenarios. One changes the breath-level reference by 0.18 spans, while
the other shifts posture at a fixed reference level. Their whole-mg XYZ
samples are identical. A common endpoint prediction must have at least
0.09 spans of error in one scenario. The control simulation with a false
change in the timing term alone passes with direct tilt. The pilot windows
provide descriptive evidence because they have no independent posture
record or verified airflow holds. The [paired wearer comparison](../preregistration/respyra-h10-validation.md#matched-posture-and-depth-check)
specifies how to record and review the two types separately.

### Record and score a matched posture and depth pair

Record an independent torso or strap orientation outlet in the same XDF
as Vernier, airflow, Polar, and the actual display. The outlet has LSL
type `WearerPostureReference` and two numeric channels in this order:
`posture_forward_deg`, `posture_lateral_deg`. Use signed angles in degrees
in a fixed frame without angle wraps during the take. Qualify the
measurement timing and posture thresholds for the actual reference device.
The reference outlet connects to the recorder and review tools. The
feedback tracker continues to use its original Polar inputs.

In the [live outlet check](#check-the-live-outlets-before-a-wearer-control-block),
add `--posture-source-id session-torso --max-posture-gap-s 0.060` using the
actual source ID and the qualified limit. Confirm both angle channels
report finite measurements and include this outlet in LabRecorder. The
example uses a 60 ms posture gap limit. The Windows loopback recognized
eight synthetic outlets and flagged a blank lateral-angle channel while
the other outlets continued streaming.

Use the existing marker logger. Begin the isolated blocks with
`match-start P01 depth` and `match-start P01 posture` in the scheduled order.
For a combined attempt, use `match-start P01 mixed`. Start from the same
chest level and posture and ask the wearer to repeat the depth change
while leaning in the same direction and by the same amount as in the
posture control.
Use `end` once to close each block and its review opportunity, then `quit`
when the session is finished. Include a steady half-second on either side
of the movement. Use the same Polar setup and display assignment for both
isolated attempts and the combined attempt. A new rest-gain revision
invalidates comparisons across that revision.

Add the posture ID to the existing blinded XDF review command:

```powershell
uv run analysis/wearer_control_markers.py draft session.xdf session-markers review --clock-tolerance-s 0.005 --airflow-source-id session-airflow --airflow-channel Flow --posture-source-id session-torso
```

In `review/review.json`, record an explicit acceptance or rejection for
each opportunity. For an accepted one, enter its observed `start_s` and
`end_s` including the two half-second endpoints. Set `airflow_verified` to
`true` for a depth or combined attempt only when airflow confirms a
respiratory change, and for a posture attempt only when airflow confirms
the held breath during the observed event. The review CSV contains airflow,
Vernier force and orientation. Finalize it with the qualified `--max-airflow-gap-s` and
export the scored samples and audit with the [existing XDF export](#prepare-a-wearer-control-xdf-for-scoring).

```powershell
uv run --script analysis/score_matched_posture.py samples.csv events.json export-audit.json review/reference.csv --max-output-age-s 0.15 --max-posture-gap-s 0.060 --stable-posture-deg 0.5 --min-posture-change-deg 2 --min-depth-change 0.10
```

Specify the qualified limits for the session. The example uses a maximum
0.5° of observed motion for the stable-posture depth attempt and a 2°
minimum settled angle change for the posture control. The scorer compares
the means of the first and last half-seconds on their recorded clocks.
For depth it requires the minimum signed-change magnitude on Vernier and
checks posture throughout the episode, including movements that return to
the starting angle. For the posture control it requires the minimum
settled orientation change, at most 0.05 spans of settled Vernier movement,
and at most 0.10 spans of Vernier movement from the initial level at any
sample. The scorer checks hashes for the recording, exported samples and
blinded reference CSV. It keeps missing, mixed, rejected and recalibrated
attempts in the report. Gain, direction and signed settled height error
are separate for the emitted signal and the screen. The posture control
gives the signed error in the settled step and the largest false movement
on each native output clock. An intersample blank invalidates continuous
scoring, and clipped frames are counted.

The optional mixed comparison requires the starting posture and Vernier
level to agree across the three attempts within the stable posture
tolerance and 0.05 Vernier setup spans, respectively. It uses the same
tolerances to match the signed two-axis lean to the posture-only control
and the signed Vernier step to the depth-only attempt. For each
continuously logged output, compare the gain the wearer would see in the
combined attempt with the gain after subtracting the posture-only step
from both the output and Vernier measurements. The interaction error is
the remaining signed step error after that subtraction minus the signed
step error in the depth-only attempt. An interaction error of zero means
the isolated errors account for the combined error at these endpoints.

The generated XDF round trip recovered a 4° posture-only step and measured
0.12 spans of false settled movement on the display. The depth-only and
combined attempts both had displayed gain 1.0. Subtracting the posture-only
step reduced the combined gain to 0.50 and exposed an interaction error of
−0.12 spans. Tests rejected an opposite lean of the same size, changed
starting levels, mismatched depth, display dropout and a new calibration.
Physical wearer evidence remains pending.

### Score holds after returning to the starting posture

Use the same [synchronized posture and depth workflow](#record-and-score-a-matched-posture-and-depth-pair).
Keep the independent torso orientation, Vernier force, airflow, emitted
Polar and actual display in one XDF. With the setup frozen and the wearer
in the intended feedback posture, start the marker block with
`block posture-return R01`. Use `hold high-before` and `hold low-before`,
closing each opportunity with `end`. Let the wearer breathe normally
while shifting position and settling back. Mark two further opportunities
with `hold high-after` and `hold low-after`. The two levels can occur in
either order within each stage. End the last opportunity and then the block.
Use a unique block name for each planned attempt.

Review the four holds separately with the blinded reference export and
finalize the observations with qualified native airflow gap coverage.
Run the same [matched posture scorer](#record-and-score-a-matched-posture-and-depth-pair)
on the reviewed XDF export and read `posture_return_blocks`. Each hold
contributes its first four complete seconds. The scorer requires continuous
posture coverage across both stages, an orientation change held for at
least half a second between them, and all four hold windows within the
stable-angle limit of the first hold's median orientation. Each high and
low level must return within 0.05 Vernier setup spans, and the two levels
must meet the configured minimum separation in both stages. A gain
revision during this sequence disqualifies the block.

Report actual held height error, native output width and clipped frames
for every eligible hold. The joint criterion is 0.10 spans for both width
and mean absolute height error. The signed return error subtracts the
measured Vernier change from the change in output for that same level.
Report high-minus-low gain separately before and after the shift. Both
Polar calibration channels can be compared on the same recorded clock
when the nine-mark setup is used. Retain the actual displayed result and
repeat the block with the other display assignment to test wearer control.
Missing or rejected observations stay in the report.

A generated XDF returned to its original orientation after a 4° lean.
The scorer recovered a 0.18-span residual height above the reference,
even though the high-to-low separation was preserved exactly. A separate
generated display logged clipping and recovered about 86% of that
separation. The physical comparison awaits synchronized wearer recordings.
[Replay documentation](../docs/polar-tracking/control/index.md#does-polar-return-to-the-same-height-after-a-lean)

### Score a marked height check before later holds

Use the [lower-chest comparison mode](#run-the-lower-site-packet-comparison-live)
with the current `polar_lower_120ms_lead` feedback. Record all its
comparison channels, the displayed signal, Vernier, independent
airflow and the [qualified posture stream](#qualify-the-independent-angle-reference-for-lower-chest-holds).
Keep the setup and display assignment fixed during each block.

Start a block with `block height-check B01`. Use a separate `hold`
and `end` for each of the following landmarks, with ordinary
breaths between comfortable holds:

1. `low-first-setup`, `high-setup`, `low-last-setup`
2. `low-first-check`, `high-check`, `low-last-check`
3. `high-test` and `low-test`, in either order, each allowing
   four complete seconds for review

Close the block after the last hold and use a unique name for the
next block. The correction always uses the last second of native
Polar emissions before each of the first six operator end marks.
Operator marks specify the comparison window before blinded review.
The offset for a new block is available once the last check closes.
Start test holds after that mark.

Use the synchronized [export and blinded review](#prepare-a-wearer-control-xdf-for-scoring).
Finalize the observed hold intervals using independent airflow and
its qualified gap limit. For each calibration mark, the reviewed
hold must cover the original one-second capture. For each test
hold, the first four seconds of the reviewed interval are scored.
The scorer checks the operator times again against the original
XDF and keeps missing or rejected holds in the results. The
correction uses Polar alone. Vernier and posture measure whether
the setup and check actually repeated the same chest levels and
remained within the qualified posture allowance.

```powershell
python analysis/score_height_check.py session.xdf samples.csv reviewed.json export-audit.json review/reference.csv --marker-source-id session-markers --clock-tolerance-s 0.005 --max-output-age-s 0.15 --max-posture-gap-s 0.06 --stable-posture-deg 0.07 --min-depth-change 0.10
```

The limits in the command are for a software example. Use the posture
allowance and timing coverage qualified for the actual session.
Score the recorded output and screen separately from the replay
with a last-low, whole-cycle or agreeing-cycle offset. Compare
absolute height, steadiness, clipping on the actual display, and
high-to-low gain. Report both matched and altered calibration
breaths, including cases where the agreement rule offers a shift
despite independently measured height differences.

A generated XDF with a **0.23-span** Polar offset reproduced the
marked correction and the later held heights. The display showed
clipping at the high hold. A separate generated check with a
deeper high point caused **0.09 spans** of error with the
whole-cycle correction and the agreement rule declined it.
Editing a capture time in the reviewed annotations failed the XDF
check. Replay scores show what the correction would have emitted
on that recording. They do not measure how the wearer would
respond to seeing the corrected feedback.
[Published scoring procedure](../docs/polar-tracking/control/index.md#how-will-the-marked-height-check-be-tested)

### Show the marked height correction during live feedback

For an experimental take, start the marker outlet on the
same PC as the lower-chest tracker. Wait for the tracker and display
to be ready and start LabRecorder before entering the marked block.
Use three terminals and new filenames.

```powershell
python analysis/wearer_control_markers.py record .for-ai-local/height-study-markers.csv
python analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 200 --lower-site-packet-comparison --record-raw-osc --height-check-marker-id height-study-markers --height-check-method agreeing-cycle --csv .for-ai-local/height-study-polar.csv
python analysis/polar_control_display.py --source-id height-study-polar --mapping compressed --csv .for-ai-local/height-study-display.csv
```

Record `height-study-polar-height-check` with the original Polar
comparison, raw OSC, emitted feedback, actual display, and operator
marker outlets. Acquire Vernier, airflow and independent posture in
the same recording for scoring. If using separate Vernier reference
marks, use their dedicated reference source ID when exporting.
Use the [same marked block](#score-a-marked-height-check-before-later-holds)
and complete all six calibration holds in order. The original
120 ms lead remains the base. The last second of native emissions
at each closed mark needs a continuous stream. The offset is available
after the tracker receives the final check end mark. It stays fixed
until the block closes, including through a temporarily unavailable
reading. A missing capture or disagreement leaves the feedback at
its original scale for that block. `--height-check-method whole-cycle`
uses the same midpoint without the agreement check. Omitting both
height-check options gives the original comparison take.

The export verifies the base waveform from the raw packets. It
then reconstructs each emitted correction from the recorded
sequence of received operator marks. Keep the unadjusted comparison
channel, actual corrected emission, and displayed signal distinct.
The scorer's `recorded_feedback` is the signal actually sent to
the screen and `emitted` is the original 120 ms base comparison.
Use the synchronized wearer takes to compare hold height, voluntary
changes in depth and pace under both display assignments.

In a software OSC-to-LSL rehearsal the agreeing-cycle mode held a
constant **−0.253-span** offset across the test block. The trace
reached **1.89 and −0.92**, and a planned loss gave 14 blank
emissions followed by recovery. The XDF export reconstructed all
**369** emissions and the base packet replay had zero level error.
The rehearsal supplied generated inputs and display observations.
[Published live height-check summary](../docs/polar-tracking/control/index.md#can-the-wearer-see-the-height-correction-live)

### Check the corrected feedback path before recording a wearer

Once the lower-chest tracker and display are running, check their
actual setup files, operator outlet, airflow and posture streams.
Use the limits qualified for the session. The following limits
illustrate a software rehearsal.

```powershell
python analysis/wearer_control_preflight.py .for-ai-local/height-study-polar.setup.json .for-ai-local/height-study-display.display.json height-study-markers --airflow-source-id session-airflow --airflow-channel Flow --posture-source-id session-posture --max-airflow-gap-s 0.050 --max-posture-gap-s 0.060 --max-display-gap-s 0.100 --min-unclipped-s 4
```

In the opt-in correction mode the preflight automatically requires
the offset trace named by the tracker. It checks the marker source
and verifies that the tracker emitted the base plus the logged
offset at every overlapping tick. It links the displayed values
and clipping flags to those emissions on the acquisition clock,
using the configured display mapping and freshness limit. An idle
operator outlet is valid. The check reports the marker sequence
and counts corrected emissions if an offset is already active. For
the original-feedback take use its own setup and display files.

The generated rehearsal verified nine live outlets, **56 corrected
emissions** and **221 linked display frames**. It rejected a display
showing the original base while the correction was active, a trace
with missing offset ticks, and live feedback that logged an offset
without applying it. After preflight, confirm the required outlets
are in a short LabRecorder XDF. Apply the separate export audit to
verify that the actual session's offsets follow the operator marks.
[Published preflight summary](../docs/polar-tracking/control/index.md#how-do-we-check-the-corrected-display-before-recording)

### Compare the original and corrected live feedback takes

Use the [marked height-check sequence](#score-a-marked-height-check-before-later-holds)
for each feedback assignment. The methods below use the same wearer,
placement, and display settings.

After both test holds, keep the same `height-check` block open. Mark
`cue free-start`, let the wearer choose the depth and pace without
any continuing cues, then mark `cue free-end`. Close the block
afterward. The two markers are operator timestamps. A new block
would clear the live height correction. The scorer reads this
interval from the original XDF. It flags a changed offset, any
intervening logged cue, or overlap with a marked hold. It can score
the free interval even when a separate hold fails blinded review.

For separate takes, plan the order before recording and use matching
block names across takes. Enable the live correction in the assigned
take. Run the [height-check scorer](#score-a-marked-height-check-before-later-holds)
with the same limits for both and save the reports as JSON. Give the
comparison command the original-feedback report first, regardless of
capture order.

```powershell
python analysis/score_height_take_pair.py original-height-check.json corrected-height-check.json > paired-height-check.json
```

The report pairs blocks from distinct verified XDFs. It keeps missing
or unmatched blocks and cases where a correction was assigned but
the recorded feedback stayed at the original height. It flags
different display settings. Each waveform is scored against its own
simultaneous Vernier recording. The free segment reports signed r,
height error, phase locking and coverage, peak and trough error,
cycle depth, pace changes, and display clipping. The holds report
the actual displayed height and steadiness for four reviewed seconds.
The comparison uses actual display frames and also retains the
emitted Polar and unadjusted lower-chest readouts in each individual
report.

For each covered high and low hold, the individual report also scores
the first and fourth seconds separately in `four_second_windows`.
Each interval reports the median displayed or emitted level, median
signed error and 95th-percentile absolute error against Vernier at
the same timestamps. Each paired report carries these fields for
the display that the wearer saw. Between the high and low holds,
`displayed_hold_depth_gain_by_second` divides the displayed
separation by the measured Vernier separation in each second.
Incomplete data or an insufficient reference separation leave the
gain unavailable. A missing display frame between reference ticks
invalidates that window even if every Vernier tick has a matched
output. Display clipping remains visible in the report.

In generated checks, a slow high-hold entry and an equally large
late drop produced the same error averaged over four seconds.
The first- and fourth-second errors distinguished them. A separate
generated display kept the full high-to-low separation in the first
second and retained **60%** in the fourth. The paired scorer
reported both gains. [Published hold scoring](../docs/polar-tracking/control/index.md#does-the-usable-range-shrink-during-a-hold)

The free-waveform flag requires signed r ≥ 0.90, continuous Vernier
coverage, at least 90% matched sample and continuous interval
coverage, and at least two complete paired breaths. Report the
height, phase and control measures separately from this per-block
waveform check. In generated data both displays reached r = 1.00
with absolute height RMSEs of 0.18 and 0.00 setup spans. The reference
had five pace changes. The matching readout recovered all five and
the fixed-rhythm simulation recovered zero. A missing-output case
kept r = 1.00 on 74% of samples and failed the coverage check.
[Published comparison procedure](../docs/polar-tracking/control/index.md#how-will-the-two-live-feedback-modes-be-compared)

### Compare both height-check feedback modes in one recording

Use the same H10 placement, one Polar-only setup and one display scale
for both assignments. Before recording, save the planned block order to a
JSON file. Use unique block names that do not disclose the assignment to
the wearer. Each pair ID needs one original and one corrected block.
Plan the opposing order for a second pair or alternate the starting
assignment across wearers. Allow normal breathing between blocks.

```json
{
  "blocks": [
    {"name": "B1", "pair_id": "P1", "feedback": "corrected"},
    {"name": "B2", "pair_id": "P1", "feedback": "original"},
    {"name": "B3", "pair_id": "P2", "feedback": "original"},
    {"name": "B4", "pair_id": "P2", "feedback": "corrected"}
  ]
}
```

Add `--height-check-plan .for-ai-local/height-plan.json` to the
[live tracker command](#show-the-marked-height-correction-during-live-feedback).
Run the [preflight](#check-the-corrected-feedback-path-before-recording-a-wearer)
with the planned tracker running before sending the first study block.
Record the same streams and use the same six capture marks, two test
holds and uncued interval in each block. Open the blocks in order with
`block height-check B1` and the subsequent names from the plan. The
tracker requires the planned order and clears any offset when a block
closes. A declined correction stays at zero for that block and remains
in the comparison. If a rehearsal uses test markers, start a fresh
tracker, marker log and XDF for the study.

Export and review the synchronized XDF, then run the
[height-check scorer](#score-a-marked-height-check-before-later-holds).
Pass its single report to the paired scorer.

```powershell
python analysis/score_height_take_pair.py height-check.json > paired-height-check.json
```

The report pairs blocks by their planned IDs, records capture order and
keeps planned blocks that were never reached. Both assignments share
one Vernier scaling and clock. Each is compared with the Vernier
samples, holds and voluntary breaths observed during its own block.

An OSC-to-LSL rehearsal with generated inputs applied a fixed
**−0.252-span** correction in the first block and zero in the second.
The XDF audit verified **1,214 emissions**, including 25 blank emissions
from introduced packet loss. Scoring that XDF gave free-breathing height
RMSE of 0.266 for the original display trace and 0.087 for the corrected
trace, with both correlations near 0.98. Neither corrected hold met the
0.10-span absolute height limit. The display and reference observations
were generated for this software check.
[Published procedure](../docs/polar-tracking/control/index.md#can-one-recording-compare-both-feedback-modes)

### Qualify the independent angle reference for lower-chest holds

Before scoring a return to the setup posture, attach the independent
angle sensor to a rigid fixture with separately measured angles. Use
the posture reference's actual acquisition settings, axis orientation
and stream source ID. Record the two native degree channels under
`WearerPostureReference` in LabRecorder. Capture at least four seconds
at each settled angle, starting and ending at neutral. Check both
directions on each axis at least as far as the allowed true angle
change. Include the larger angles and combined directions planned for
the wearer block. Keep the fixture readings and limits independent of
the measured output.

Use the lower-site `calibrations["120"]` entry in the Polar setup JSON.
Subtract `low_angle` from `high_angle` and convert radians to degrees
for the setup tilt span. A rotation in the breathing plane equal to
one tenth of that span would move the ideal lower-site output by
0.10 setup spans even if breathing height stayed constant. Use that
modeled angular allowance as the starting budget.

Create a JSON object with a `dwells` list. For each pose give
`start_s`, `end_s`, `forward_deg` and `lateral_deg`. Times are
on the corrected LabRecorder clock, and angles are expressed relative
to the fixture's initial neutral orientation. The first and last
fixture angles are both `[0, 0]`. Supply the independently established
maximum two-axis fixture angle error per pose in degrees. The values in
this command illustrate a generated recording.

```powershell
python analysis/check_posture_reference.py fixture.xdf fixture-dwells.json --posture-source-id angle --setup-tilt-span-deg 1.0 --fixture-angle-error-deg 0.005 --max-gap-s 0.06 --clock-tolerance-s 0.005
```

For each covered dwell subtract the fixture angle from each native
reading. Take each axis's range across all residuals and use the
diagonal of that bounding rectangle. This covers the observed error
between any two angles and cancels a fixed origin offset. Add twice
the fixture's per-pose uncertainty. The resulting bound consumes part
of the posture budget. Use the reported `max_measured_stable_posture_deg`
or a stricter value as `--stable-posture-deg` for the lower-site return
block. Record the actual fixture report with the session. For an
excursion claim, verify the planned movement is within the fixture's
tested angles and exceeds the minimum true movement by that error
bound. The check concerns steady angles on a rigid fixture and leaves
attachment motion and timing during a real excursion to separate
wearer evidence.

The generated XDF with 0.02° of observed relative error and 0.005°
fixture uncertainty per pose left a measured allowance of **0.07°**
from a **0.10°** budget. The check rejected 1° rounding on ±0.25° poses
and dwells with gaps at the start, inside or at the end. No physical
angle instrument was qualified by these generated recordings.
[Published verification summary](../docs/polar-tracking/control/index.md#how-precisely-must-the-test-measure-a-return-to-posture)

### Separate fast and sustained Polar errors

```powershell
uv run --script analysis/benchmark_polar_error_timescales.py
```

Rebuild vibration-corrected tilt on the original 10 Hz clock using the
frozen Polar-only and marked-rest setup. Reserve 24 paced trials and the
later uncued breaks and rests. Partition the scored ticks into disjoint
four-second blocks from each trial's first scored tick. Exclude incomplete
blocks and gaps. The primary paced comparison kept 8,800 of 9,579 paired
ticks, with recorded signed r = 0.78451 on the same samples. Repeat with
block starts delayed by one, two or three seconds to check phase alignment.

Let `P_w` replace every tick by its own `w`-second block mean. On each
four-second block, the nested means at 0.1, 0.2, 1, 2 and 4 s give an
orthogonal decomposition of the error `e = Polar - Vernier`. Add the
mean square of `P_4 e` and of the differences between adjacent scales.
Average within trial, then within wearer, and weight the two wearers
equally. Four-second block means account for 85.6% of paced squared error,
or 84.5–85.7% across the four tested choices of start. Only 3.0% of paced
squared error disappears at the primary alignment when averaging over
one second.

For a signed Pearson bound, center both waveforms. Let `p` be the centered
component of Polar held fixed, `v` the corresponding component of Vernier,
and `u` the part of Vernier in the component allowed to change. With the
block means fixed, `p = P_w Polar`, `v = P_w Vernier`, and `u = Vernier - v`,
all after centering. With only block offsets allowed, swap the fixed and
free components. Pearson normalization maps feasible changes into the sum
of a nonnegative ray through `p` and the orthogonal free subspace. The
square of the maximum positive r is bounded by the energy of `u` plus
`max(0, p·v)^2 / (p·p)`, divided by the centered Vernier energy. This is
attained when the fitted weight on `p` is positive. Separately test a
fixed-scale correction that adds Vernier's mean minus Polar's mean to
every sample in the block. The correction retains all within-block
movement. It may change the level at a boundary.

With one-second Polar means fixed, mean r could reach only 0.814–0.820
across the tested alignments. Matching one-second means to Vernier with
the fixed scales gave 0.961 on the primary alignment. At two seconds the
corresponding results were 0.848 and 0.926, and at four seconds they were
0.912 and 0.872. These fitted comparisons use Vernier throughout the
scored trials. The four-second fast-only case permits changes at the
one-second scale.

In the 12 later low, quiet windows, four-second means account for 70.9% of
squared error. The smallest possible MAE with the one-second means fixed
is the average absolute one-second error mean. Its median was 0.445 spans,
and at most two windows could meet the 0.10-span height tolerance. The
number stays two even when only the mean over the full four seconds is
fixed. This bound concerns height. Steadiness needs a separate check.
A synthetic constant reference with a +0.20-span error, a ±0.10-span slow
change and a ±0.04-span ripple illustrates why removing the ripple leaves
the fixed one-second and four-second MAE floors at 0.20. The pilots leave
the cause of the slow error unresolved. The [matched wearer comparison](#record-and-score-a-matched-posture-and-depth-pair)
can test posture independently while measuring actual depth and holds.

### Correct height using sideways tilt and acceleration magnitude

```powershell
uv run --script analysis/benchmark_polar_height_correction.py
```

Use the existing vibration-corrected readout and its setup scale. Fit a
straight-line expectation for sideways tilt and acceleration magnitude as
functions of measured breathing height over the two Polar setup breaths.
Normalize the auxiliary measurements by their Polar setup ranges and
extrapolate each line beyond the setup heights. At each tick, compute the
differences from those expected values. Test the latest differences and
their trailing one-second means. Restart the average after a packet gap.

Estimate how much the differences predict variations in direct Polar height
using one-second means from earlier relaxation, differences between the
two setup breaths, or both. Center each group and fit a ridge regression.
Compare sideways only, magnitude only and both signals together. Test two
penalties and test using the same correction on the operator's marked-rest
anchor, for 72 settings. Freeze the coefficients from Polar data before
tracking. The correction is zero for a steady input along the learned setup
path. At fixed auxiliary inputs, the correction keeps the settled height slope
between 0.25 and 1.75. The output retains the original scale and can
continue past the setup heights. The archived cue only defines the setup.

Select with the existing waveform and quiet-window rule on the 20 earlier
chronological trials. Score on 24 reserved trials and later uncued rests.
Compute one-second level RMSE from the signed means on complete four-second
blocks. Keep the original clock and average within wearer, then across the
two wearers. Rise and fall gains are relative to Vernier at its turning
points. A low quiet window passes when height MAE and the 5th–95th
percentile movement both stay within 0.10 spans.

| Variant | Vernier r | PLV | One-second RMSE | Rise / fall gain | Peak / trough MAE | Median quiet MAE | Quiet passes | Pace changes recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vibration-corrected comparator | 0.778 | 0.933 | 0.441 | 0.99 / 1.01 | 0.367 / 0.323 | 0.470 | 0/12 | 2/65 |
| Magnitude, selected on earlier data | 0.777 | 0.927 | 0.441 | 1.00 / 1.00 | 0.384 / 0.305 | 0.489 | 0/12 | 0/65 |
| Magnitude, best reserved one-second error | 0.768 | 0.927 | 0.426 | 0.97 / 1.00 | 0.349 / 0.315 | 0.429 | 0/12 | 0/65 |
| Sideways tilt, best reserved r | 0.786 | 0.932 | 0.485 | 0.93 / 0.93 | 0.386 / 0.387 | 0.616 | 0/12 | 0/65 |
| Both measurements, selected on earlier data | 0.754 | 0.924 | 0.445 | 0.91 / 0.92 | 0.362 / 0.342 | 0.522 | 0/12 | 0/65 |
| Both measurements, best reserved r | 0.771 | 0.925 | 0.500 | 0.96 / 0.97 | 0.427 / 0.430 | 0.487 | 0/12 | 0/65 |
| Both measurements, best reserved one-second error | 0.759 | 0.921 | 0.436 | 0.96 / 0.96 | 0.383 / 0.312 | 0.473 | 0/12 | 0/65 |

The smallest one-second error used only magnitude averaged over one second,
a coefficient fit to differences between setup breaths and the original
rest anchor. Allowing a different set of linear weights for each reserved
trial, even with access to that trial's Vernier and both instant and averaged
off-path measurements, gave mean r of 0.825. This describes the tested
feature space. The best observed quiet height and the earlier selection are
separate results.

In a synthetic linear mixture with two known disturbances, the joint model
recovered four-second plateaus at −0.40 and 1.40 spans, with 0.06-span
adjustments at both ends. After the one-second window settled, the output
agreed with the programmed levels and stayed flat to numerical precision.
The simulation tests the method under its assumed signal model. Held-level
control under live Polar feedback still requires the matched wearer recording.

### Measure the sensitivity needed to match Vernier from Polar history

```powershell
uv run --script analysis/benchmark_polar_history_tolerance.py
```

Use the 24 reserved trials and both wearers' later uncued rests. Partition
each scored interval into disjoint eight-second windows on the original
10 Hz clock. Keep coverage for both sensors and use only completed Polar
packets with age at most 0.50 seconds. This leaves 81 windows for Pilot 1
and 76 for Pilot 2, including 40 and 36 paced windows. Score breath height
as the mean Vernier reading over the final half second. Separately score
movement as the final mean minus the first half-second mean of the last
two seconds. Keep the same windows across all representations.

Compare recent 120 ms XYZ packet means at corresponding times. For the
eight-second native comparison, use all 36 measured samples per packet
at corresponding positions. Repeat the latest completed packet at each
10 Hz tick until a new one arrives. Measure the RMS Euclidean difference
`D` in mg and keep the original device axes. Permit the estimator to use
the available marked-rest anchor, allowing one span of output difference
per span of anchor difference `A`. This allowance is zero for pairs within
the same marked block. Also report the case with no anchor allowance.

For any deterministic estimate whose output difference is bounded by
`K × D + A`, a pair with Vernier difference `Y` requires at least one error
of `max(0, Y − K × D − A) / 2`. The greatest such lower bound is attainable
on the tested inputs. For each input take the midpoint of the lower
envelope `max_j(y_j − K × D_ij − A_ij)` and upper envelope
`min_j(y_j + K × D_ij + A_ij)`. The budget obeys the triangle inequality,
so both envelopes and their midpoint satisfy the limit. The benchmark
verifies both the attained error and all output differences. A separate
count uses a maximum matching of incompatible pairs across the median
reference level. Every disjoint pair requires a different endpoint to miss
the 0.10-span tolerance. The attaining fit uses all scored Vernier outcomes.

Use 0.20 spans per 10 mg RMS as an illustrative sensitivity, with 0.10
and 0.40 as additional levels. After observing the largest mismatches,
repeat the analysis with paced windows only and with the final two seconds
restricted to Vernier heights between −0.5 and 1.5 spans. The latter leaves
79 and 76 windows, excluding two windows from Pilot 1. These are exploratory
checks. The worst pair in the unrestricted eight-second native comparison
for Pilot 1 has a Vernier gap of 3.83 spans and an XYZ distance of 34.3 mg.
It comes from the same break. No independent measurement establishes the
source of the unusually large Vernier difference.

| History, including the rest anchor | Worst height error floor, range-restricted Pilot 1 / 2 | Worst floor, paced only Pilot 1 / 2 | Sensitivity needed per 10 mg, range-restricted Pilot 1 / 2 |
| --- | ---: | ---: | ---: |
| 0.5 s packet means | 0.426 / 0.271 | 0.325 / 0.195 | 1.190 / 0.832 |
| 2 s packet means | 0.407 / 0.245 | 0.329 / 0.207 | 0.854 / 0.446 |
| 4 s packet means | 0.415 / 0.273 | 0.180 / 0.075 | 0.701 / 0.580 |
| 8 s packet means | 0.330 / 0.182 | 0.084 / 0.063 | 0.402 / 0.298 |
| 8 s native XYZ | 0.327 / 0.162 | 0.059 / 0.012 | 0.397 / 0.267 |

Even with all eight seconds of native data, in the range-restricted check
at least seven and three endpoints miss the tolerance at the illustrated
sensitivity. The floor is lower for eight seconds of history than for
two. It is also lower for native data than for means, although comparing
noisier samples can increase distances and relax the constraints.
Applying the same sensitivity limit directly to the two-second movement
summary, using eight seconds of native data in place of two seconds of packet means
reduces the number of conflicting pairs from 14 to 5 and from 4 to 2.
These are bounds for fixed-length representations and declared sensitivity.
They leave open the effect of longer retained state or a different sensor
mount and do not determine the attainable whole-waveform correlation.

### Learn a causal correction using recent Polar history

```powershell
uv run --script analysis/benchmark_polar_history_forecast.py
```

At each 10 Hz tick, use the latest completed H10 packet. Compute the
breathing-axis height, sideways tilt and acceleration magnitude on the
wearer's Polar setup scale. Keep the current measures and average the
older values relative to the current ones in progressively wider time
bins. Compare two, four and eight seconds of context. After a gap, keep
the underlying height signal and wait for complete history before adding
the correction.

Limit the correction to 0.45 spans and to 75% of the movement observed in
the last six ticks, whichever is smaller. Compare the full spread across
those ticks with the absolute difference between the two three-tick
averages. Six equal primary measurements set either bound to zero, even
if the other axes continue moving. The fixed steady height mapping
responds beyond setup. The limit applies only to the correction.

| Fit | Training and selection |
| --- | --- |
| Polar forecast | Predict the change in direct tilt 0.3 or 0.6 seconds ahead during initial relaxation. Select on the two completed setup breaths and refit on both periods. Add the prediction to direct packet height. Training, selection and tracking all use Polar alone. |
| Polar lead on vibration | Add one quarter of that same forecast correction to the vibration-corrected comparator. The quarter strength is fixed across all fits. |
| Donor Vernier | Fit concurrent Vernier minus the vibration-corrected comparator from the other pilot's earlier chronological trials. Reserve the donor's last three earlier trials to select settings, then refit. The receiver uses only Polar for setup and tracking. |

For each history length, compare linear ridge and a ridge model that adds
96 fixed random features approximating a Gaussian kernel. Compare two
penalties and optionally give one-second residual averages equal weight
with the individual ticks. Select on both pointwise and one-second error
relative to a zero correction on that selection set. All fitted settings
are frozen before the test trials. Vernier scores use the original clock,
24 reserved trials and later uncued periods. One-second RMSE uses complete
seconds starting at each trial's first scored tick.

| Variant | Vernier r | PLV | One-second RMSE | Peak / trough MAE | Low quiet median MAE | Quiet passes | Pace changes recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vibration-corrected comparator | 0.77769 | 0.933 | 0.438 | 0.367 / 0.323 | 0.470 | 0/12 | 2/65 |
| Latest packet tilt | 0.56844 | 0.912 | 0.453 | 0.294 / 0.425 | 0.490 | 0/12 | 1/65 |
| Polar forecast, 2 s | 0.55029 | 0.901 | 0.440 | 0.288 / 0.406 | 0.465 | 0/12 | 0/65 |
| Polar forecast, 8 s | 0.53078 | 0.894 | 0.455 | 0.295 / 0.411 | 0.464 | 0/12 | 0/65 |
| Polar lead on vibration, 2 s | 0.77745 | 0.934 | 0.433 | 0.364 / 0.317 | 0.449 | 0/12 | 2/65 |
| Polar lead on vibration, 4 s | 0.77704 | 0.934 | 0.435 | 0.365 / 0.318 | 0.452 | 0/12 | 2/65 |
| Polar lead on vibration, 8 s | 0.77716 | 0.934 | 0.435 | 0.365 / 0.318 | 0.451 | 0/12 | 2/65 |
| Donor Vernier, 2 s | 0.77233 | 0.931 | 0.410 | 0.368 / 0.284 | 0.359 | 0/12 | 0/65 |
| Donor Vernier, 8 s | 0.77221 | 0.931 | 0.411 | 0.369 / 0.291 | 0.350 | 0/12 | 0/65 |

The two-second Polar lead on the vibration readout followed the correct
direction in 21 of 51 small uncued changes, versus 19 with the vibration
readout alone. Both gave the correct direction in 63 of 80 larger changes.
The two-second Polar lead gave rise and fall gains of 0.990 and 1.006 at
Vernier turns, versus 0.991 and 1.006 for the comparator. All methods
used the same 9,579 reserved paced ticks. The two-second lead gave the
highest r and lowest height error of the three Polar leads on vibration.

Allowing Vernier to choose a separate correction at every scored tick,
within the same movement-dependent bounds, gave exact mean signed r
ceilings of 0.708 for the direct forecast, 0.798 for the quarter-strength
lead on vibration and 0.856 for the full-strength donor correction. This
uses the positive correlation projection already checked by the packet
band benchmark. The bounds apply to these base signals and permitted
adjustments, with alternative measurements and steady mappings left open.

The simulation feeds known heights to the correction, with four-second
plateaus at −0.40 and 1.40 spans, 0.06-span steps at both extremes, and
continued motion on the other axes. Every correction reaches exactly the
measured height five ticks after the first steady sample. The worst entry
adjustment for the quarter-strength Polar lead was 0.113 spans. Human
control with this feedback remains unverified.

### Transfer a rest calibration to treadmill breathing

Use the [Molina Arias et al. treadmill archive, version 1.0](https://doi.org/10.58032/AGH/D5WLM0).
Download `trials.csv`, the 56 `_respiration.csv` files for resting,
free breathing, 3:2 and 4:1, and the 42 matching walking
`_locomotion.csv` files. Keep the published filenames in one directory.
Check the source Dataverse file hashes before analysis.

Run `uv run analysis/benchmark_stride_breathing.py <download-directory>`.
The RespiBAN records the acceleration and separate belt signal on the
same nominal 400 Hz sample clock. Decimate to every second accelerometer
sample, round to whole mg and release each 36-sample group at its
endpoint. This models packet delivery because the original host
timestamps were omitted. Fit the principal tangent to gravity from
seconds 5–35 of rest and freeze its median and 5th–95th percentile range.
Orient the tangent using the fixed signed device axis with the largest
median r on the first four subjects' later rest. Apply that sign rule
to the ten reserved people. Score rest from second 40 until 15 seconds
before the end. Score the longest logged walking interval with 15 seconds
trimmed at each end. Use the published hardware clock origins to align
the walking flags. Set the belt scale independently from the same
initial rest interval. No cue or reference channel enters the readout.

Use a 120 ms terminal XYZ mean with 0.12 s exponential smoothing
and compare direct tilt, the existing bounded lead and a 0.60 s
smoother. The stride estimates use radial acceleration from six
seconds of arrived samples, averaged to 40 Hz, with lag from 0.65 to
1.50 seconds. Require at least 8 mg of variation and a normalized
autocorrelation of 0.5. Refit every six packets. Average XYZ over
that duration or subtract the mean repeat pattern of the last four
strides from the terminal samples. Subtract each cycle's own mean
when building the pattern so the subtraction does not remove a
steady level. When no stride is detected, both use the terminal mean.
As a separate check, comparison with twice the inverse of the logged
step frequency gave a typical stride error of 0.009–0.010 seconds.

| Readout | Later rest r | Free walking r | 3:2 r | 4:1 r | Free walking rise / fall gain | Free walking RMSE after removing mean offset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 120 ms direct | -0.017 | -0.207 | -0.241 | -0.254 | -0.324 / -0.342 | 1.218 |
| 120 ms lead | -0.012 | -0.161 | -0.233 | -0.219 | -0.370 / -0.408 | 1.341 |
| 0.60 s smoother | -0.002 | -0.183 | -0.206 | -0.250 | -0.074 / -0.055 | 0.766 |
| Stride mean | -0.017 | -0.147 | -0.066 | -0.259 | 0.031 / 0.032 | 0.676 |
| Stride mean with lead | -0.012 | -0.176 | -0.085 | -0.330 | -0.004 / 0.035 | 0.686 |
| Stride template with lead | -0.012 | -0.215 | -0.181 | -0.286 | 0.028 / 0.034 | 0.980 |

These are medians across the ten reserved participants. Phase locking
could be high with the wrong sign. At rest the 120 ms lead reached
PLV 0.929 and a group median r of −0.012. As a diagnostic, using only
the early belt period to orient the same axis increased its later rest
r to 0.482. The highest free-walking result after this sign correction
was 0.397 with template subtraction. With the accelerometer-only
wearer setup, no walking trial reached 0.90. Mean height correction
for the rightmost column is retrospective and does not change r.
For free walking, the median absolute values of the participants'
rise and fall gains were 0.062 / 0.055 for the stride mean and
0.541 / 0.588 for template subtraction. These magnitude measures
ignore sign, which can make a large but reversed display movement
look close in size to the belt's movement.

The archive contains no experiment testing a high or low held height.
The separate generated test stops a periodic acceleration at 12 seconds
while holding an imposed level above or below the setup range. The
template can keep subtracting a gait pattern after the input becomes
steady. Its worst fourth-second absolute error was 0.550 setup spans.
The existing 120 ms lead and both stride averages had fourth-second
error below 0.001 spans. Each arm recovered about 105% of both
0.12-span adjustments after settling. The human treadmill results
and the generated stop test favor retaining the existing readout for
the first lower-chest H10 and Vernier comparison.
[Published walking and stop comparison](../docs/polar-tracking/control/index.md#does-removing-footsteps-preserve-the-breathing-waveform)

### Transfer frozen accelerometer readouts to EmoWear

Use the [EmoWear 1.0.0 CSV package and meta.csv](https://doi.org/10.5281/zenodo.10407279)
described by [Rahmani et al.](https://doi.org/10.1038/s41597-024-03429-3).
The BioHarness 3 records triaxial chest acceleration at 100 Hz and a
capacitive respiratory waveform at 25 Hz. The archive has 49 participants.
The CSV package includes all four required files for 48 participants.
Read `signals-bh3-acc.csv`, `signals-bh3-rsp.csv`, `markers-unique.csv` and
`markers-phase2.csv` below each participant folder, with `meta.csv` beside
the folders. The analysis used range retrieval of those 192 members and
checked every member against the published ZIP CRC and size. The archive
MD5 listed by Zenodo is `8157ec5e81c1c979d4cd2614bd4c3f89`. The downloaded
metadata matched MD5 `d5dfd9a877b13fda3f3e1a24e1fe3fdf`.

```powershell
uv run --script analysis/benchmark_emowear_transfer.py <csv-directory>
```

Use the released timestamps, excluding clips flagged as missing BioHarness
data. Put both signals on the same 10 Hz clock. Only the reference uses
interpolation between nearby samples. Average the most recent 120 ms of
acceleration, apply causal smoothing, and normalize to a unit vector.
The first 60 seconds of the initial seated baseline fix each participant's
accelerometer axis and scale. The full direction and sign of the fixed
housing projection come from 12 development wearers. The setup-based
projections learn a direction separately on each wearer and use the
development direction for polarity. The respiratory channel receives its
own median and 5th-to-95th percentile scale for scoring. Axes, scales and
centers stay fixed after setup.

Simulate H10 delivery by releasing complete groups of 36 of the 100 Hz
samples. Use the same frozen PCA direction for the released packets, and
compare that readout with the two-second, movement-limited forecast.
Train the forecast on the first 40 seconds of setup, select on the last
20 seconds and refit on the full setup using acceleration alone. The
offline comparison uses a forward–backward 0.15–0.35 Hz filter on the
same tilt projection, following the frequency range of the [EmoWear
respiration study](https://arxiv.org/html/2412.00411). The offline filter
can discard a held level when tilt stays constant.

Score 36 reserved wearers. Compare the rest of the baseline, the timed
seated clips and the marked walks. Trim two seconds from the edges of
scored periods and require at least 12 paired seconds. Compute signed
correlation and phase locking on the same clock. Measure peak and trough
height and rise and fall gain at complete reference breaths. Take the
median across periods for each wearer and then across wearers.

| Readout | Later baseline r | Seated r / PLV | Seated peak / trough MAE | Seated rise / fall gain | Walking r |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed housing projection | 0.325 | 0.296 / 0.545 | 2.480 / 2.181 | 0.274 / 0.274 | 0.127 |
| Setup tilt PCA | 0.391 | 0.401 / 0.671 | 2.332 / 2.060 | 0.349 / 0.333 | 0.151 |
| Motion-penalized tilt | 0.133 | 0.051 / 0.578 | 2.746 / 2.264 | 0.085 / 0.093 | 0.009 |
| Simulated H10 packets | 0.341 | 0.294 / 0.560 | 2.330 / 1.929 | 0.254 / 0.274 | 0.015 |
| Polar-only packet lead | 0.349 | 0.267 / 0.522 | 2.310 / 1.891 | 0.243 / 0.233 | 0.016 |
| Offline narrow band | 0.549 | 0.432 / 0.620 | 1.594 / 1.573 | 0.366 / 0.399 | 0.049 |

All 36 later baselines, 1,339 seated clips and 1,339 walk intervals met
the common scoring coverage. The native tilt PCA gave r ≥ 0.90 in two
seated clips. None of the readouts passed both the 0.10-span height and
steadiness tolerances in the 348 quiet reference windows, including 332
seated windows. For native tilt PCA on seated clips, the fixed-scale RMSE
was 2.210 spans. Removing the mean error within each clip in hindsight
reduced this to 0.285 spans. The median absolute mean discrepancy was
2.092 spans. Relative to their own setup centers, the median shifts in
mean level were 1.327 spans for the belt and 0.800 for tilt PCA. This
comparison cannot attribute the discrepancy to either device. The
recordings provide no independent posture and airflow confirmation for
deliberately held levels. The packet replay models sample grouping and
omits Bluetooth transport delays.

In a known-angle simulation, both the native and packetized tilt readouts
held levels beyond setup and retained a 0.069-span adjustment at each end.
The maximum height error from one second into a four-second hold was
0.001 spans for the native readout and 0.003 spans for packetized tilt.

### Train on EmoWear and transfer the fitted correction to Polar

```powershell
uv run --script analysis/benchmark_emowear_to_polar.py <EmoWear-csv-directory>
```

Use the same [EmoWear v1.0.0 records](https://doi.org/10.5281/zenodo.10407279)
and participant split as the [within-archive comparison](#transfer-frozen-accelerometer-readouts-to-emowear).
Train on eight development wearers, choose the history length and penalty
on four others, and refit on all 12. Within that group, use each wearer's
later seated baseline and seated clips. Test the frozen weights on the 36
reserved EmoWear wearers and on the 24 reserved trials and later uncued
periods from the two Polar H10 pilots. Neither H10 wearer contributes
Vernier data to training, setting selection or setup.

For a separate H10 transfer test, refit the coefficients on all 48
EmoWear wearers with the same direction, history choices and penalties.
Report these expanded fits on H10 only, since they use the reserved
EmoWear wearers for training.

Use the packetized tilt readout as the starting waveform in EmoWear. In
the H10 pilots, test both the usual vibration-corrected readout and the
latest packet tilt. Preserve the existing Polar setup and marked-rest
adjustments. Express each receiver's auxiliary axes in its learned
breathing frame and scale them using its own accelerometer setup. Take
two or eight seconds of causal history, summarized in short recent and
longer past bins. Multiply the history terms by a bound from the spread
in the latest six readings. Limit the history correction to 0.45 spans
and at most 75% of that spread. Identical recent primary readings remove
the history correction while a fixed sideways adjustment can remain.

The steady part is an offset, a bounded sideways adjustment, and separate
linear slopes below and above the setup center. Compare fixing both
slopes at 1 with learning them over 0.50–1.75. The two segments meet at
the setup center and continue outside the setup range. The loss on changes
compares each clip after subtracting its individual mean, and compares
the exact two-second changes. The loss on both height and changes also
includes uncentered error. A third loss gives 60% of the weight to signed
gains at reference rises and falls and constrains steady slopes to
0.80–1.40. With no usable turn pair, that interval uses the loss on
changes. Average intervals within wearer and then across wearers.

Compare a fixed half-gain rescaling and a version of the transferred
change fit with its two slopes restored to one. The second comparison keeps
the fitted sideways and history terms. These comparisons show what the
learned correction contributes beyond reducing output movement.

| H10 readout | Vernier r | PLV | One-second RMSE | Rise / fall gain | Peak / trough MAE | Low quiet median MAE | Pace changes recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vibration-corrected comparator | 0.778 | 0.933 | 0.438 | 0.99 / 1.01 | 0.367 / 0.323 | 0.470 | 2/65 |
| Changes, unit gain | 0.716 | 0.913 | 0.485 | 0.71 / 0.73 | 0.352 / 0.468 | 0.576 | 0/65 |
| Changes, fitted gain | 0.757 | 0.938 | 0.303 | 0.42 / 0.42 | 0.194 / 0.416 | 0.557 | 0/65 |
| Height and changes, unit gain | 0.754 | 0.928 | 0.606 | 1.06 / 1.11 | 0.502 / 0.426 | 0.412 | 0/65 |
| Height and changes, fitted gain | 0.750 | 0.921 | 0.449 | 0.51 / 0.54 | 0.213 / 0.556 | 0.621 | 0/65 |
| Reference rises and falls, guarded gain | 0.724 | 0.925 | 0.535 | 0.71 / 0.73 | 0.350 / 0.528 | 0.619 | 0/65 |
| Comparator with half gain | 0.778 | 0.933 | 0.278 | 0.50 / 0.50 | 0.190 / 0.350 | 0.465 | 3/65 |
| Changes, unit gain restored after fitting | 0.775 | 0.937 | 0.450 | 0.91 / 0.92 | 0.358 / 0.357 | 0.450 | 0/65 |

With latest packet tilt as the starting readout, the changes fit with
monotone gain raised r from 0.568 to 0.597 while reducing rise and fall
gains from 0.62 and 0.59 to 0.24 and 0.24. Across both H10 starting
readouts every method passed zero of 12 low quiet windows.

On the 1,375 later seated periods of the 36 reserved EmoWear wearers,
the changes fit with learned gain reduced median level RMSE from 2.109
to 1.785 spans. The half-gain comparison gave 1.861 spans. The fitted gain
dropped the median rise and fall gains to 0.095 each and median r from
0.306 to 0.291. Giving more weight to reference turns selected the 0.80
lower slope limit and produced gains of 0.155 and 0.144 on EmoWear.

In simulation every fitted map stayed flat after half a second of constant
tilt. A 0.06-span input change above or below the setup range produced a
0.06-span display change with unit gain, 0.048 with the guarded gain, and
0.030 with the fitted half gain. These controlled steps demonstrate how a
lower height RMSE can accompany a weaker response to voluntary movement.

Using all 48 donors still selected 0.50 for both slopes in the flexible
fits. The changes fit with learned gain gave r = 0.774, one-second RMSE
0.279 spans and rise and fall gains of 0.49 each. Restoring unit gain
gave r = 0.77705, RMSE 0.436 spans and gains of 0.98 and 0.99. It recovered
zero of 65 uncued pace changes and passed zero of 12 low quiet windows.
The guarded depth fit on latest packet tilt passed one low quiet window
with r = 0.539 on reserved paced trials.

### Bound the correction needed to match Vernier heights

```powershell
uv run --script analysis/benchmark_joint_correction.py
```

Start with vibration-corrected tilt on the original 10 Hz clock, with the
existing Polar-only setup and marked rests. Use repeats 5–6 from both H10
pilots, for 24 reserved paced trials. Average trial scores within each pilot
and give the two pilot means equal weight. Keep the existing fixed scale and
the same Vernier time samples throughout. Corrections here can see the full
Vernier waveform. These estimates bound the changes needed in this Polar
readout and provide numerical checks for future causal estimators.

First find the minimum shared correction radius for a mean signed r of 0.90
using the [per-tick band projection](#can-the-latest-packet-support-a-quiet-hold-or-090-correlation).
Then use the original Vernier turning-point detector, with prominence of 10%
of the within-trial 5th–95th percentile span. Use the same threshold for the
eligible paired rise and fall sizes. Require corrected height within 0.10
setup spans at all 101 peaks and 101 troughs, and require each eligible
excursion to retain 80–120% of the actual signed Vernier excursion. These
tolerances define this retrospective stress test.

Solve a linear program in each trial for the smallest maximum absolute
correction that can satisfy the turn constraints. The larger of the
correlation-only radius and the worst trial's turn radius is a lower bound
for the joint target. At that common budget, minimize absolute error to
Vernier under the turn constraints and measure the resulting correlation.
Repeat with a bound on the absolute change in correction between adjacent
ticks. The largest of the per-trial minimum changes gives a speed lower
bound. Scoring a feasible waveform at that limit checks whether it can also
meet the mean correlation target.

| Paced readout | Vernier r | PLV | Peak / trough MAE | Rise / fall gain |
| --- | ---: | ---: | ---: | ---: |
| Vibration-corrected tilt | 0.778 | 0.933 | 0.367 / 0.323 | 0.99 / 1.01 |
| Correlation-only, radius 0.098 | 0.900 | 0.976 | 0.390 / 0.280 | 1.15 / 1.15 |
| Joint constraints, radius 1.505 and speed limit 0.905 | 0.998 | 0.9999 | 0.008 / 0.0004 | 1.00 / 1.00 |

No trial can meet the turn constraints at the correlation-only radius. The
median turn radius is 0.526 spans, the same as the median for height alone.
The shared joint radius is 1.505197 spans. At that radius the shared joint
speed limit is 0.905069 spans per second. The lower and feasible upper bounds
for these two values agree within the displayed precision. Twelve trials
require a correction speed above 0.10 spans per second even at the common
radius. The all-trial bounds are governed by the hardest trials.

For the 12 four-second low windows in the later uncued periods, require
mean absolute error and the 5th–95th percentile width both to be at most
0.10 spans. Lower-bound the correction radius by solving independently
for the height and motion limits and taking the larger minimum. For a
feasible upper bound, minimize the radius subject to the same height limit
and a stronger 0.10-span limit on the full output range. The median bounds
are 0.398 and 0.485 spans. The largest bounds across windows are 1.218 and
1.918 spans. These are periods of measured low Vernier movement. The pilot
protocol did not record independent airflow or confirm deliberate holds.

### Separate breathing sources during Polar setup

```powershell
uv run --script analysis/benchmark_setup_source_separation.py
```

Use the fixed Polar setup frame and the usual vibration-corrected
comparator. Try the main breathing tilt and perpendicular tilt, with and
without the magnitude of the acceleration vector. Standardize the two
auxiliary channels using their Polar setup spans. Use the first 180 seconds
of relaxation, split into six 30-second blocks, and the two 10-second normal
setup breaths. Center each block separately. Fit once before scoring.

Compare FastICA on the concatenated blocks with an orthogonal joint
diagonalization of the blocks' whitened same-time covariance matrices.
FastICA uses non-Gaussianity to find independent sources. The covariance
version uses differences in how strongly the sources vary from block to
block. This test extends the earlier SOBI comparison, which separated by
lagged covariance in a single rest segment and chose the component by
its fraction of breathing-band power. [FastICA](https://doi.org/10.1016/S0893-6080(00)00026-5) · [Covariance separation](https://doi.org/10.1109/78.942614) · [Respiratory-rate pilot using ICA](https://pmc.ncbi.nlm.nih.gov/articles/PMC7445613/)

Choose the component with the greatest minimum signed correlation across
the two setup breaths after aligning its polarity to the measured setup
path. Require correlation of at least 0.10 on each breath and enough
sensitivity to scale it. Blend toward direct tilt if necessary to keep
fixed-auxiliary gain within 0.25–1.75 and the norm of the auxiliary weights
at most 1.5. At steady input, a unit movement along the measured setup path
still yields a unit change. Apply the difference from the original
projection to the vibration-corrected estimate. This adds no clipping.
Evaluate the latest difference and a trailing one-second mean that resets
at a packet gap. Keep the original marked-rest level in one set of variants
and apply the same correction to that mark in the other set. No cue or belt
samples enter the estimates after setup.

Use the earlier chronological trials and the first uncued break for the
existing selection rule. Score signed correlation, phase locking, height
at Vernier's turns, rise and fall gain, and error of one-second mean heights
on the original samples in 24 reserved trials. Test the later uncued
periods for accurate quiet levels and pace changes.

| Readout | Vernier r | PLV | One-second RMSE | Peak / trough MAE | Rise / fall gain | Pace changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vibration comparator | 0.778 | 0.933 | 0.441 | 0.367 / 0.323 | 0.99 / 1.01 | 2/65 |
| FastICA, 3 channels, trailing 1 s | 0.738 | 0.930 | 0.450 | 0.374 / 0.375 | 0.99 / 1.01 | 2/65 |
| Changing variance, 2 channels, current sample | 0.740 | 0.931 | 0.393 | 0.338 / 0.328 | 0.94 / 0.98 | 2/65 |
| Changing variance, 2 channels, trailing 1 s | 0.749 | 0.930 | 0.398 | 0.328 / 0.332 | 1.00 / 1.03 | 3/65 |

Earlier data selected three-channel FastICA with the trailing correction.
In the changing-variance family, earlier data kept the vibration comparator.
The two changing-variance rows were picked retrospectively for height error
and correlation, respectively. All 16 variants and the comparator passed
zero of 12 low windows for both height and steadiness and zero of 24 trials
for all of the joint turn tolerances. The changing-variance method with two
channels and the current sample reduced later quiet-window median height
error from 0.470 to 0.349 spans.

In a simulated fixed linear mixture of breathing, sideways movement and
radial disturbance, mean plateau error was 0.161 spans using direct tilt,
0.0045 with FastICA and 0.0028 with changing variance. The test used held
levels and movement beyond the setup range, from −0.40 to 1.46 spans, with
separately commanded 0.06-span changes near both ends. Both projections
preserved the small changes and stayed flat at every programmed plateau.
The simulation supplied a consistent mixture for setup and tracking. The
archived recordings measured Vernier and H10 without independent labels for
posture, airflow or intended breath holds.

### Transfer nonlinear height and motion corrections to Polar

```powershell
uv run --script analysis/benchmark_emowear_nonlinear_transfer.py <EmoWear-csv-directory>
```

Reuse the [same EmoWear data and subject split](#train-on-emowear-and-transfer-the-fitted-correction-to-polar).
Select regularization on four development wearers after fitting eight.
Freeze coefficients from all 12 and score the other 36 EmoWear wearers and
both H10 pilots. Separately refit with the 48 EmoWear wearers and score that
fit on H10 only. Neither Polar wearer's Vernier labels enter a fit or
setting choice. Fit the wearer-specific path on their own raw Polar setup
breaths. Use the recentered replay output as the base display height and
the continuous Polar tilt to calculate path residuals. Use no paced cue
during tracking.

Define the setup path as the expected sideways and gravity-direction
components of the normalized acceleration at each measured breathing-axis
level after a linear fit to the setup data. The
height correction combines smooth nonlinear functions of the distances from
this path in eight directions, with three fixed basis functions per
direction. Subtract the value each basis function takes on the path. This
keeps the settled gain at one on the learned path. Normalize each basis
function in setup so its maximum derivative with respect to the primary
reading, at fixed auxiliary readings, is at most one. Bound the sum of
absolute height coefficients by 0.75 during training, which guarantees
a settled gain of at least 0.25. Keep the same bound at evaluation to
handle numerical tolerance. No output height clipping is applied.

The separate motion correction uses the latest two seconds of trailing
Polar history. Its nonlinear terms are products of recent change,
current tilt relative to the setup center, and sideways path deviation.
Limit the motion correction by the existing measured-spread rule over the
last six samples. It falls to zero after half a second at constant measured
tilt. The height term remains at the measured posture, so a held output
settles to a fixed level.

Compare height only, motion only and both terms together. The loss combines
absolute and centered height error, normalized excursion errors at reference
turns, and mean error over one- and four-second windows. Balance periods
within wearer and weigh wearers equally. Also test applying the steady
correction to the existing marked-rest anchor, using the same Polar samples
and no new setup or ongoing baseline change. Use the original reference samples
and score signed correlation, phase locking, peak and trough error, signed
gains and joint turn tolerances. Apply the same four-second low-window and
uncued pace checks as the previous transfer analysis.

| H10 readout | Vernier r | PLV | One-second RMSE | Rise / fall gain | Low quiet median MAE | Pace changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vibration comparator | 0.778 | 0.933 | 0.438 | 0.99 / 1.01 | 0.470 | 2/65 |
| Height only | 0.766 | 0.932 | 1.370 | 1.15 / 1.14 | 1.429 | 0/65 |
| Motion only | 0.737 | 0.937 | 0.442 | 0.87 / 0.86 | 0.459 | 0/65 |
| Joint | 0.744 | 0.931 | 1.358 | 1.06 / 1.03 | 1.424 | 0/65 |
| Height only at the rest mark | 0.766 | 0.932 | 0.497 | 1.15 / 1.14 | 0.424 | 0/65 |
| Joint with corrected rest mark | 0.744 | 0.931 | 0.483 | 1.06 / 1.03 | 0.374 | 0/65 |
| Joint, 48 donors and corrected rest mark | 0.722 | 0.910 | 0.531 | 1.16 / 1.18 | 0.388 | 0/65 |

The 12-wearer joint fit with a corrected rest mark traded lower quiet
height error for more movement while Vernier was quiet. Its median
5th–95th percentile width was 0.410 spans versus 0.351 for the comparator.
None of the ten variants passed a low quiet window jointly for height and
movement or matched every prescribed turn in any reserved trial.

The 36 independent EmoWear wearers provided 1,375 later seated periods.
Across wearer medians, the simulated packet baseline gave r = 0.306 and
RMSE = 2.109 spans. Height only gave r = 0.225 and RMSE = 2.400. The joint
fit gave r = 0.210 and RMSE = 2.402. The movement-only version gave
r = 0.264 and RMSE = 2.100.

In simulation, all six fitted corrections held their level after half a
second of each four-second hold. They reproduced a 0.06-span step at both
ends beyond the setup range, while a fixed off-path input retained a
steady height adjustment. The simulations keep the relationship between
the acceleration components fixed during tracking.

### Test a measured back-motion reference and chest-only transfer

```powershell
uv run --script analysis/benchmark_emowear_back_reference.py <EmoWear-csv-directory>
```

Use the [EmoWear v1.0.0 CSV recordings](https://zenodo.org/records/10407279).
Add `signals-back-acc.csv` and `signals-back-gyro.csv` to each selected
wearer's extracted BioHarness and marker files. Use wearers 01–12 with
both usable streams for development and the first 12 available paired
wearers after 12 for independent scoring. Compare the simulated H10
packetized BioHarness tilt with a second-device back correction and a
correction that uses chest accelerometry during tracking. The back IMU
is mounted separately from the BioHarness. It provides motion information
and can also sense breathing-related movement. [EmoWear instrumentation and synchronization](https://doi.org/10.1038/s41597-024-03429-3)

Take the mean of observed LSM6DSOX accelerometer and gyro rows within
each preceding 100 ms. Convert mg to g and millidegrees per second to
degrees per second. Advance the previous gravity direction by the measured
gyro rotation and blend toward the current measured gravity with a 0.50 s
time constant. Reset after missing data. At each wearer's first minute of
setup, fit a regularized projection from back tilt to apparent chest height
using the largest quartile of usable half-second back changes. Center the
back projection at the median setup orientation. Keep at least 75% of the
original signed chest gain over the setup samples by scaling the correction
once before tracking. Compare subtracting this full or half back projection,
a trailing four-second mean of the full projection, and the projected back
signal by itself as a diagnostic.

Fit the chest-only correction to the back projection over four-second
means from the eight development wearers. Use the same fixed setup path
method as earlier to evaluate sideways and gravity-direction deviations
from the chest's own breathing-axis level. Balance training windows within
wearer and give each wearer equal weight. The settled map keeps unit gain
along the learned setup path and at least 0.25 gain at fixed auxiliary
readings. Scale remains fixed through a hold and has no output height cap.
Only the donor corpus's usual Polar-like polarity convention uses donor
belt data. The back mapping and teaching target use the accelerometer and
gyroscope. The H10 pilots' own Vernier waveforms are used for scoring.

Compare later seated periods, walking, and seated periods whose median
measured back orientation differed from setup by at least 2°. Score only
periods with common data coverage across methods. Report the 0.10-span
height and movement criteria on four-second BioHarness quiet windows.
Replay the original H10 trials with the full and half chest-only correction
and a full-strength version that applies the same offset to the Polar rest mark.

| Readout | Seated r | Seated height RMSE | Walking r | Walking height RMSE | Seated quiet passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chest accelerometer | 0.311 | 1.259 | 0.072 | 2.806 | 0/297 |
| Full back tilt removal | 0.314 | 0.978 | 0.065 | 1.897 | 0/297 |
| Half back tilt removal | 0.313 | 0.970 | 0.082 | 2.373 | 0/297 |
| Slow back tilt removal | 0.304 | 1.002 | 0.081 | 2.413 | 0/297 |
| Back signal only | −0.037 | 1.211 | 0.091 | 1.243 | 4/297 |
| Chest-only correction | 0.334 | 1.288 | 0.085 | 2.671 | 0/297 |

The common coverage included 438 of 453 eligible seated intervals and
431 of 441 walking intervals. Half back tilt removal changed typical seated
center error from 1.24 to 0.95 spans and centered RMSE from 0.21 to 0.20.
In the 387 seated intervals with measured
back orientation at least 2° from setup, the full two-sensor correction
reduced height RMSE from 1.261 to 1.024 spans. Correlation changed from
0.294 to 0.290. On four-second seated intervals, chest-only recovery of
the measured back adjustment gave RMSE 0.999 spans versus 1.014 with zero
adjustment. The back-only signal passed a few quiet windows and reproduced
less than 1% of the belt's typical seated rise and fall.

| H10 readout | Vernier r | PLV | One-second RMSE | Rise / fall gain | Low quiet median MAE | Pace changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vibration comparator | 0.778 | 0.933 | 0.438 | 0.99 / 1.01 | 0.470 | 2/65 |
| Half chest-only correction | 0.773 | 0.934 | 0.421 | 1.01 / 1.02 | 0.427 | 2/65 |
| Full chest-only correction | 0.764 | 0.932 | 0.411 | 1.03 / 1.03 | 0.384 | 2/65 |
| Full correction at the rest mark | 0.764 | 0.932 | 0.444 | 1.03 / 1.03 | 0.456 | 2/65 |

The full correction reduced r from 0.771 to 0.747 in Pilot 1 and from
0.785 to 0.781 in Pilot 2. No H10 readout passed any of the 12 four-second
low windows for both height and steadiness. In a synthetic case with
independent control of back tilt and chest level, removing the measured
shared tilt reduced held-level error from 0.180 to 0.019 spans. A second
simulation retained 0.06-span steady changes beyond setup with a fixed
auxiliary input. The archived quiet intervals cannot identify deliberate
holds or responses to Polar feedback.

The [public replay](https://georgefejer91.github.io/breathing-polar/?plot=control&readout=control_packet_coupling&readout=control_posture_half&readout=control_posture_full&pilot=1&condition=normal&repeat=5#waveform-comparison)
uses the frozen eight-wearer coefficients in `benchmark_emowear_back_reference.py`.
It shows both correction strengths on the original Polar clock with the
marked rest baseline used by the vibration comparator. The control score
table averages the median trial-level height RMSE from each pilot-condition cell.
The one-second RMSE reported above instead averages samples within seconds
before taking the root of the aggregated square error. The quiet-window
replay includes all 18 eligible low windows, including the first rest.
The later-window benchmark above reserves that first rest and scores 12.

### Compare packet weighting with ordinary body movement

```powershell
uv run analysis/benchmark_gravity_weighted_packets.py <HOPE-R-folder> --pilots
```

Compare the ordinary XYZ mean with a median taken separately on each axis
and two weighted means. They use the full completed packet. For each reading,
the soft weight is `1 / (1 + (d / 0.025 g)^2)`. The first mean uses the
difference between the reading's magnitude and the median magnitude during
setup. The second uses its three-dimensional distance from the packet's
axis-wise median. Neither weight depends on the belt, the breathing rhythm,
or the feedback height. They alter the estimate of the packet vector.

Use the existing Polar-only setup and inferred packet receipts in both H10
pilots. For each alternative, subtract the ordinary packet's projected height
from the alternative packet's projected height. Remove the median difference
measured during the two setup breaths. Smooth that difference with a 0.22 s
exponential time constant on the original 10 Hz clock and add it to the
vibration comparator with its original rest marks. Evaluate all three
predefined alternatives on the same 24 reserved trials and subsequent uncued
blocks. The belt is read only after the estimate for scoring.

| H10 packet calculation | Signed Vernier r | Phase locking | Peak / trough MAE | Low quiet width / MAE |
| --- | ---: | ---: | ---: | ---: |
| Ordinary mean comparator | 0.7777 | 0.9328 | 0.367 / 0.323 | 0.351 / 0.470 |
| Axis-wise median | 0.7754 | 0.9312 | 0.366 / 0.321 | 0.373 / 0.469 |
| Weight by gravity magnitude | 0.7775 | 0.9327 | 0.367 / 0.323 | 0.351 / 0.470 |
| Weight by distance from the median | 0.7769 | 0.9324 | 0.366 / 0.323 | 0.351 / 0.471 |

Height and width are in setup spans. Every row passed zero of 12 quiet-window
checks and reproduced two of 65 eligible Vernier pace changes.

For the simulated holds, set one span to the output change from rest to a 2°
rotation. Use one-second ramps to high and low levels beyond that excursion.
On clean input the four readouts
converged to the chosen levels without decay. Add a mixed tangential and
radial jolt to four samples per packet. The fourth-second high hold error
was 0.606 spans for the ordinary mean, below 0.001 for the median, 0.019
for gravity-magnitude weighting and 0.008 for distance weighting. In a
separate check, rotate the entire sensor by two degrees at unchanged
breathing level. That keeps the acceleration magnitude unchanged and
moves every estimate by about one setup span.

For the independent movement check, use the [HOPE-R archive](https://doi.org/10.5281/zenodo.17565754)
and only its ordinary seated, standing, lying and walking segments. The
abdomen-mounted Shimmer3 supplies XYZ at 512 Hz. Chest impedance from separate
electrodes on the same acquisition clock supplies the respiratory comparison.
See the [source instrumentation and activity timing](https://doi.org/10.1038/s41597-026-06703-8).
Consume the latest 51 native samples at each 10 Hz tick, smooth vectors with
the same 0.22 s time constant and project their unit direction. Estimate the
axis and scale from the first 12 s after a four-second margin in the first
eligible seated clip. Orient it toward the documented anterior axis. Hold
the setup fixed through the rest of the session and after exercise. Evaluate
five seconds or more per clip after excluding its first and last four
seconds and any setup samples. The impedance trace is scaled independently
from the same setup interval for scoring. Reject degenerate scales and
comparisons without measurable reference excursion. A separate Shimmer-only
diagnostic propagates tilt using gyroscope angular velocity less its setup
median and blends it back toward mean acceleration with a 0.65 s time
constant. That channel is absent from the H10 calculation.

For a matched posture control, fit the acceleration mapping from the
earlier standing or lying clip and apply it to the later clip in the same
posture after exercise. Compare both mappings on exactly the same samples,
with the same impedance normalization from seated setup. The movement report
uses median absolute within-clip Pearson correlation because the sign between
measured impedance and projected belt tilt can vary. The swing ratio is the
ratio of the 5th-to-95th percentile widths of the two setup-scaled signals.
The center shift is the absolute median difference from the acceleration
setup center. Aggregate within participant before taking the across-participant
median. The matched test keeps the same device site while changing setup pose.

For the reported screen, use the first-session files for participants 4–7,
9–11 and 13–15. These ten files passed the archive member CRC check before
the analysis snapshot. Nine
participants qualified for the matched after-exercise comparison. The table
uses the ordinary packet mean in both setups.

| After-exercise activity | Earlier setup | Median absolute r | Median swing ratio | Median center shift (setup spans) |
| --- | --- | ---: | ---: | ---: |
| Lying | Seated | 0.222 | 0.033 | 9.092 |
| Lying | Lying | 0.538 | 0.135 | 0.801 |
| Standing | Seated | 0.350 | 0.312 | 1.389 |
| Standing | Standing | 0.358 | 0.696 | 0.746 |

On the nine lying clips, the robust variants scored median absolute r of
0.221 from seated setup and 0.537–0.542 from lying setup. The gyro
diagnostic reached 0.219 and 0.498, respectively. Across the same lying
clips, one positive signed r of 0.914 from seated setup had a swing ratio of
only 0.044 and a center shift of 9.092 setup spans. This is a case where
the signal followed the shape closely while barely moving through its
available display range. This screen uses abdominal Shimmer motion,
impedance, and ordinary activity segments. The prospective Polar test
still needs independently verified, wearer-directed four-second holds.

### Compare paired chest tilt against the recorded strain belt

```powershell
uv run analysis/benchmark_optical_paired_tilt.py "Breath Hold.zip"
```

Use the [Shafiq and Veluvolu archive](https://doi.org/10.6084/m9.figshare.c.3258022).
The recorded BIOPAC strain belt is the primary reference. Independently
score the mean height of the two optical belt markers. Exclude trial 4 as
the source study did because of unreliable belt tension. The benchmark
also requires the standard marker layout and a setup hold plus a later
candidate. Detect candidate intervals from the hand switch and the nasal
temperature trace. The original paper describes these measurements and
the already synchronized file format. [Recording study](https://doi.org/10.1038/sdata.2017.52)

For each four-marker patch, read the gravity direction in the patch frame.
Use the recorded supine direction and separately model upright gravity
with the same chest motion. Align pairs at least 60 mm apart using the
neutral setup posture and modeled ±5° leans about two axes while the patch
shape is fixed. For the Polar model, round to 1 mg at 100 Hz, use the
last 12 samples of a completed 36-sample packet, then smooth the available
vector on the 10 Hz clock with a 0.22 s exponential time constant. Use
the same smoothing and completed 100 ms blocks for the separate scoring
channels. Scale every signal independently from the first hold and the
preceding neutral interval.

Compare direct tilt, subtracting half or all of the aligned second
vector, and the signed relative angle after projecting both unit vectors
onto the plane of the setup breathing motion. Fit the breathing direction
and plane from the marked setup only. Each mapping uses fixed center and
scale. It can hold either level indefinitely if its inputs stay steady.
The angle reports no measurement when a vector's in-plane component is
below 0.2 g. Impose separate ±2° leans around each axis after setup, and
measure the maximum false height change within each hold. A separate
challenge varies lean on both axes with simultaneous packets or an added
120 ms delay on one stream. Compare combining the newest received values
with waiting until both readings from the same acquisition time have arrived.
These model shared rotation and packet timing.

Across the seven compatible wearers, withhold one wearer at a time for
site selection. Require support from all but one training wearer and
maximize training median signed correlation plus phase locking minus
half the sum of hold MAE and imposed lean error. Score all methods on
the same held-out hold intervals. Each result aggregates within wearer,
then across wearers. The fixed middle and lower center pair gives a
separate check without changing the sites across people.

| Held-out sites, upright gravity model | Recorded belt r | PLV | Hold MAE | Entry / release gain | Imposed lean error | Late passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single patch | 0.659 | 0.841 | 0.722 | 0.39 / 0.55 | 0.755 | 1/5 |
| Subtract half | 0.709 | 0.872 | 0.593 | 0.43 / 0.27 | 0.825 | 2/5 |
| Vector difference | 0.755 | 0.879 | 0.738 | 0.28 / 0.62 | 0.084 | 3/5 |
| Signed relative angle | 0.755 | 0.880 | 0.739 | 0.28 / 0.62 | 0.082 | 3/5 |

The table uses 19 holds and setup spans as the unit of height. In the
recorded supine orientation, the held-out comparison retained 17 holds
from six people and the signed angle reached r = 0.676 versus 0.631
for one patch. The fixed middle/lower pair under upright gravity reached
r = 0.726 versus 0.597 on 19 matched holds. Its modeled lean error was
0.044 versus 0.813 spans. For the held-out upright angle, mean absolute
hold error under time-varying lean rose from 0.023 to 0.143 spans when
120 ms of delay on the second device went uncorrected. Using values from
the same acquisition time restored mean error from lean to 0.023 spans
relative to the equally delayed no-lean trace. This delayed, moving
condition reached r = 0.693 against the real-time belt waveform. The same late-qualification
threshold applies to all methods. No early strain-belt window qualified,
while 12 of the 19 optical midpoint windows did. The later four seconds,
ending 1.5 s before the release mark, gave two high and three low
qualifying belt windows. Require a 5th-to-95th percentile range ≤0.10 spans
and a median at least 0.15 spans from the setup midpoint. A pass requires
output range and level MAE ≤0.10 spans. Early MAE in the table covers all
candidate windows, including ones whose reference level was still moving.

On 12 matched holds from four people, separately drive an ideal paired
15 mm drum with each outer longitudinal strip, the adjacent strip, and
their equal average, using the previously modeled 0.10 mm of play.
The first strip reached r = 0.978 versus optical marker height and r =
0.232 versus the recorded strain belt. The two references themselves had
median r = 0.312 there. With upright gravity the paired skin angle gave
recorded belt r = 0.791 on the same 12 holds. This is a virtual-accelerometer
screen on a different physical belt. It measures the effect of posture,
reference choice and timing before the live Polar and Vernier comparison.

### Test a motion-weighted height estimate

```powershell
uv run analysis/benchmark_polar_level_filter.py <PPG-DaLiA-folder> --pilots
```

At 10 Hz, update a two-state Kalman estimate of current level and speed.
Between ticks, speed decreases with a 0.35 s time constant and its integral
advances the level. Correct both states from the measured height. Use process
acceleration standard deviation of 4 or 8 setup spans per second squared.
The fixed-noise comparison uses a measurement standard deviation of 0.08
setup spans. For the motion-weighted versions, compute root mean square XYZ
scatter after removing a straight trend in the last 12 samples of a completed
100 Hz packet. Divide by the median jitter during Polar setup, with a 1 mg
denominator floor. Multiply observation variance by half of one plus the
squared ratio and limit this multiplier to 16. The limit applies to the
observation weight. The level remains free to rise and fall, and converges to
any constant measured height. Compare with direct measurement and a 0.22 s
exponential smoother. This follows the idea of tracking respiratory position
and speed with a local motion model. [Related respiratory estimator](https://doi.org/10.3390/rs8090773)

In both H10 pilots, filter the existing vibration-corrected trace with its
original Polar-only gain setup and marked rest offsets. Infer jitter only
from received native packets. Use the setup median jitter when the current
jitter measurement is unavailable. Freeze settings before scoring the
24 reserved trials and later uncued blocks. The belt enters only the scores.

| H10 estimate | Signed Vernier r | Phase locking | Peak / trough MAE | Quiet height MAE | Pace changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vibration comparator | 0.7777 | 0.9328 | 0.367 / 0.323 | 0.470 | 2/65 |
| Exponential smoother | 0.7678 | 0.9360 | 0.348 / 0.333 | 0.448 | 1/65 |
| Fixed-weight Kalman estimate | 0.7750 | 0.9319 | 0.364 / 0.326 | 0.467 | 0/65 |
| Motion-weighted Kalman estimate | 0.7737 | 0.9313 | 0.363 / 0.327 | 0.449 | 0/65 |
| Faster motion-weighted estimate | 0.7754 | 0.9319 | 0.366 / 0.325 | 0.460 | 0/65 |

Height errors are in setup spans. All rows passed zero of 12 quiet-window
checks. In a separate simulation, the motion-weighted estimate reduced
steady error during a noisy hold from 0.171 to 0.105 spans. A sustained
bias of 0.11 spans remained in the noisy measurement. The fourth-second
height error after a real 0.35-span adjustment made during that noise
was 0.109 spans. After interference ended, the clean high and low levels
settled without drifting back toward the setup midpoint. These are imposed
inputs at fixed scale and demonstrate the response to known level changes.

For the independent [PPG-DaLiA recordings](https://doi.org/10.24432/C53890),
use the original `SX_RespiBAN.h5` and `SX_activity.csv` pairs. Each chest
device supplies XYZ and inductive belt readings on the common 700 Hz clock.
Match HDF5 channels 5–7 (XYZ) and 8 (belt) against the published synchronized
export. The raw unsigned sample counter saturates after 93.6 s. Use the
recorded common row clock with the published activity starts. [Acquisition and labeling](https://doi.org/10.3390/s19143079)

Model 100 Hz Polar delivery by averaging each completed block of seven native
rows, rounding acceleration to 1 mg, and releasing 36-sample packets. Smooth
the available 120 ms means at 10 Hz with a 0.12 s time constant before
projecting gravity. Compare negative X from the independent WESAD screen
with the dominant 0.06–0.55 Hz movement axis learned from setup, oriented
toward negative X. Use seconds 5–35 of the initial seated period to fix
each accelerometer readout's scale. Use the belt's own scale from the
same period for scoring. Score the next 90 s at baseline and seconds 5–95
of later activities. Use 5th–95th percentile width ≤0.10 spans and a
median at least 0.15 spans from setup to qualify a four-second steady belt
window. These are observed low-motion intervals without hold instructions.

Across all 15 wearers the faster motion-weighted housing projection gave
median signed r = 0.448 during the later seated activity, 0.016 during desk
work and 0.059 during walking. The corresponding unfiltered projection
gave 0.442, 0.015 and 0.078. Across the activities, 39 four-second belt
windows qualified and zero passed both height and steadiness with any filter.

Also compare two setup timings on the same later seated samples. Score
seconds 35–95 and use either the original accelerometer setup or seconds
5–35 of the later seated activity. Keep the scoring belt scale from the
original setup in both cases. This separates a change in the accelerometer's
setup from changes in the reference or evaluation interval.

| Faster motion-weighted estimate | Wearers | Original setup r | Later setup r | Original rise / fall gain | Later rise / fall gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed housing axis | 13 | 0.643 | 0.643 | 0.468 / 0.368 | 0.663 / 0.730 |
| Setup respiratory axis | 15 | 0.266 | 0.535 | 0.067 / 0.049 | 0.616 / 0.592 |

One matched fixed-axis recording reached r = 0.941 with the original
setup and r = 0.938 with the later setup. Rise/fall gains changed from
0.279/0.291 to 0.824/0.863. This comparison uses real chest acceleration
and inductive belt data on the same clock, with accelerometer-only setup.
It shows why breath-depth agreement should be reported alongside signed
correlation in the Polar–Vernier test. The acquisition used a RespiBAN
and provides ordinary activity segments and no wearer-directed hold labels.

### Repeat Polar setup at marked rests

```powershell
uv run analysis/benchmark_polar_pose_recalibration.py
uv run analysis/export_control_replay.py
```

Test whether the ability to transfer setup near a new rest in PPG-DaLiA
also holds for the H10 pilots. Use the existing vibration-corrected level
and Polar-only gain. Before the first reserved trial, save earlier normal
and normal-without-feedback setups starting at the original gain setup.
Five qualify in each pilot. Use only profiles completed by the end of the
next marked rest. At 10 Hz, normalize XYZ after 0.12 s exponential smoothing
of fresh packet readings. Use the normalized median of the completed
10 s rest as the setup orientation. Fit the signed breathing direction
from the shared sine and cosine motion across the first two 10 s nominally
paced breaths. Average the two breaths' 10th and 90th percentiles and take
their difference. Require a projected unit-vector span of at least 0.0015
and a vibration-corrected span of at least 0.075 setup spans.

Pick the latest profile or the profile closest to the marked rest by cosine
similarity. For gain-only variants, multiply the displacement from the fixed
rest level by the first setup's vibration-corrected span divided by the
selected span or the median of all completed spans. For direction variants,
rotate each saved axis into the current rest plane by the shortest rotation.
Divide by that profile's tilt span and add the change from the original
projection, subtracting its rest median and multiplying by the first setup's
vibration-corrected span. Test the latest axis and gain at full and half
strength, the nearest axis and gain, and rotation of the original direction.
For the shared direction, choose the rotated unit axis with the smallest
sum of Euclidean distances to the others, preserving the original tilt
span. Test both full and half corrections with this direction. As a
sensitivity test, select the representative after multiplying each axis
by its own vibration-to-tilt span ratio. The applied gain and projection
stay fixed until the next marked rest. There is no timing cue during
tracking. Vernier enters only when scoring.

| Polar readout | Signed Vernier r | Phase locking | Rise / fall gain | Peak / trough MAE | Later quiet MAE | Pace recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vibration comparator | 0.7777 | 0.9328 | 0.991 / 1.006 | 0.367 / 0.323 | 0.470 | 2/65 |
| Latest span | 0.7777 | 0.9328 | 0.651 / 0.661 | 0.266 / 0.287 | 0.381 | 3/65 |
| Nearest span | 0.7777 | 0.9328 | 0.760 / 0.774 | 0.270 / 0.306 | 0.392 | 2/65 |
| Median span | 0.7777 | 0.9328 | 0.805 / 0.817 | 0.272 / 0.306 | 0.392 | 2/65 |
| Rotate original projection | 0.7775 | 0.9327 | 0.992 / 1.007 | 0.367 / 0.323 | 0.470 | 2/65 |
| Latest projection | 0.5486 | 0.8988 | 0.487 / 0.475 | 0.401 / 0.572 | 0.657 | 0/65 |
| Nearest projection | 0.6946 | 0.9292 | 0.694 / 0.688 | 0.276 / 0.384 | 0.523 | 2/65 |
| Half latest projection | 0.7423 | 0.9269 | 0.733 / 0.734 | 0.331 / 0.425 | 0.641 | 0/65 |
| Shared direction | 0.7535 | 0.9314 | 1.067 / 1.078 | 0.363 / 0.373 | 0.296 | 2/65 |
| Half shared direction | 0.7696 | 0.9322 | 1.028 / 1.041 | 0.361 / 0.331 | 0.385 | 2/65 |
| Shared vibration-to-tilt projection | 0.7588 | 0.9328 | 0.840 / 0.850 | 0.310 / 0.318 | 0.515 | 2/65 |

Report the equally weighted pilot means across 24 reserved trials. Height
errors are in setup spans. No readout was within 0.10 spans of Vernier while
also staying within a 0.10-span width on any of the 12 later quiet windows.
The browser leaderboard also includes six earlier quiet windows and reports
0.474, 0.482 and 0.430 median quiet height error for the original, median gain
and shared direction, respectively, with zero combined passes for all three.
Direction agreement in later uncued blocks changed from 19 to 20 of 51 small
changes and from 63 to 64 of 80 large changes with the shared direction.
The half shared correction is an exploratory comparison.

Across reserved trials, choosing by rest orientation instead of time reduced
the typical angle mismatch from 1.19° to 0.64° in Pilot 1 and from 0.94° to
0.46° in Pilot 2. In Pilot 1's last setup, the two measured spans were
0.20 and 1.99 times their values at the first setup. Rest orientation
alone could not resolve the difference in measured depth.

The simulation imposes four four-second levels at 1.40, −0.80, 1.52 and −0.92
on unit gravity vectors. The shortest rotation with horizontal rotation
vector components 22° and −15° preserves all levels after the axis is rotated
with it. Rotating the sensor and breathing axis 50° around gravity leaves
neutral XYZ unchanged. The fixed projection recovers only 64% of each
level. Providing the true remounted axis recovers the full level without
drift during any hold. The simulation demonstrates the projection geometry.
Actual body movement and strap remounting can change the input measurement.

### Restore the accelerometer frame after a remount

```powershell
uv run analysis/benchmark_polar_remount.py <HOPE-R-folder> --pilots
```

Save two normalized median acceleration vectors from marked poses with the
original sensor. Repeat both poses after refitting the sensor at the same
site. Let `g0` be the primary vector and `g1` the second. Form an
orthogonal frame with columns `g0`, the normalized perpendicular component
of `g1`, and their cross product. Reject pose pairs with separation below
15° or above 165° in either setup. Multiply the original frame by the
transpose of the new frame to rotate each later sample into the setup
coordinates. Compare shortest rotation from the primary pose alone,
equal-weight least-squares rotation from both poses, and the frame calculation
that preserves the primary pose exactly. Use the existing earlier Polar
gain and breathing axis. Vernier enters only when scoring the H10 waveforms.
[Rotation fit](https://doi.org/10.1107/S0567739476001873)

In the H10 replay, take the normalized median Polar orientation from the
marked rest before the first reserved trial in each pilot. Use it as the
primary pose in the model. The second pose is an imposed 30° lean. Inject
a 50° sensor rotation about primary gravity beginning after the rest and
round XYZ to whole mg. Rotate the received native samples before packet
reduction and rerun vibration-corrected tilt on the original timing.
Compare two perfectly matched poses with errors in the repeated second
pose. The lean is either 3° to the side or 3° short in the original plane.
The pose samples are modeled setup inputs. The later samples are the
recorded Polar XYZ transformed by the imposed rotation. Verify that every
output before the modeled remount is identical to the original replay.

| Polar replay on 24 reserved trials | Signed Vernier r | Phase locking | Rise / fall gain | Peak / trough MAE | Later quiet MAE | Pace recovered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original frame | 0.7777 | 0.9328 | 0.991 / 1.006 | 0.367 / 0.323 | 0.470 | 2/65 |
| Imposed twist, no correction | 0.0399 | 0.8891 | 0.357 / 0.325 | 1.135 / 0.715 | 0.400 | 0/65 |
| One pose | 0.0399 | 0.8891 | 0.357 / 0.325 | 1.135 / 0.715 | 0.400 | 0/65 |
| Both poses equally, lean to the side | 0.7762 | 0.9306 | 0.968 / 0.967 | 0.358 / 0.340 | 0.393 | 2/65 |
| Primary pose exact, lean to the side | 0.7762 | 0.9306 | 0.969 / 0.967 | 0.355 / 0.336 | 0.393 | 2/65 |
| Both poses equally, short lean | 0.7776 | 0.9325 | 1.000 / 1.010 | 0.385 / 0.329 | 0.470 | 2/65 |
| Primary pose exact, short lean | 0.7773 | 0.9323 | 0.993 / 1.004 | 0.367 / 0.324 | 0.473 | 2/65 |
| Both model poses match | 0.7773 | 0.9323 | 0.993 / 1.004 | 0.367 / 0.324 | 0.473 | 2/65 |

Height errors are in setup spans. All rows passed zero of 12 later quiet
windows for both height and steadiness. Applying the rotation to the native
coordinates can recover most of the original response to breathing and
motion after an imposed twist. The original waveform also contains errors
in depth, posture and hold height relative to Vernier.

In the simulation, present four-second held levels of 1.40, 1.52, −0.80 and
−0.92 spans. Repeat the 50° remount with poses 10°, 15°, 30° and 60° apart.
Test a second pose with 0°, 1° or 3° of error, including left and right errors
and short and long leans. At 30° separation and 3° mismatch the primary-exact
mapping limits the worst hold error to 0.0062 spans, compared with 0.5234
using equal weighting. It retains at least 0.9959 of both 0.12-span changes.
The equal-weight result is sensitive to absolute height even when the change
from one level to the next is almost exact. All accepted fits are flat over
each constant hold.

For an independent check, use the same ten CRC-checked [HOPE-R files](https://doi.org/10.5281/zenodo.17565754)
used in the packet-weighting comparison. Build coordinate frames with
standing and lying acceleration before and after exercise. Round the
modeled Shimmer samples to whole mg, average the latest 51 native samples
at each 10 Hz output tick, and smooth with 0.22 s time constant. Use the
first eight seconds after the four-second activity margin for pose matching.
The later of the two pose clips supplies the primary pose. Learn one
projection from the first 12 s after the four-second margin in the earlier
matching clip, orient it toward positive anterior Z and freeze the initial
scale. Score the remainder of the later primary clip after matching both
poses, excluding its final four seconds and requiring five seconds of
overlap and complete rising and falling impedance excursions. The impedance
scale is fixed from the earlier matching clip for scoring. Six of ten files
qualified across all rotations, two in standing and four lying. The typical
angle between poses in the earlier clips was 69.9°. That angle changed by
6.9° in the real repeated poses.

| After-exercise Shimmer readout with imposed +50° remount | Median rotation error | RMSE versus original frame | Signed r versus impedance | Rise / fall gain |
| --- | ---: | ---: | ---: | ---: |
| Original frame | 0° | 0.000 | −0.053 | −0.252 / −0.292 |
| No correction | 50° | 1.163 | −0.365 | −0.367 / −0.983 |
| One pose | 50.34° | 0.538 | −0.428 | −0.367 / −0.996 |
| Both poses equally | 5.43° | 0.767 | −0.473 | −0.398 / −0.483 |
| Primary pose exact | 6.87° | 0.384 | −0.472 | −0.400 / −0.485 |

The −50° check gives 0.386 spans against 0.825 without registration.
Fitting the observed poses with zero imposed remount moves the
primary-exact waveform by 0.412 spans relative to the original trace.
The external clips test real differences in how a pose was repeated.
The remount itself is modeled. The data contain no prescribed high and low
holds or deliberate sensor remounts for validating wearer control.
[Sensors and labeled activities](https://doi.org/10.1038/s41597-026-06703-8)

### Qualify a recorded Polar remount

Start the [live vibration comparison](#record-the-vibration-corrected-comparison-live)
with `--record-raw-osc` and keep its original setup JSON. In the same XDF,
record the marker guide, raw H10 packets, Vernier force and independent
airflow. Include the original low, middle and high reference marks used
by the tracker. Leave the Vernier belt in place during the Polar refit.

```powershell
uv run analysis/wearer_control_markers.py record .for-ai-local/remount-marks.csv --guide-remount
uv run analysis/wearer_control_markers.py draft session.xdf remount-marks .for-ai-local/remount-review --clock-tolerance-s 0.005 --airflow-source-id measured-flow --airflow-channel Flow
uv run analysis/wearer_control_markers.py finalize .for-ai-local/remount-review .for-ai-local/remount-events.json --max-airflow-gap-s 0.05
uv run analysis/qualify_polar_remount.py session.xdf session-polar.setup.json remount-marks .for-ai-local/remount-events.json --clock-tolerance-s 0.005
```

In the recording, follow the guide for both the original and refitted
mount. Record neutral, forward and sideways poses, then comfortable high
and low holds. The neutral and forward poses fit the correction. The
sideways pose checks the fit. Use four or more settled seconds for each
setup pose while breathing comfortably. Mark a stable pose instead of
including the movement into it. Repeat the same orientations and refit at
the same marked site. Keep feedback hidden during this diagnostic so a
misaligned display cannot influence the paired holds. Review the high and
low holds in the [blinded review](#record-and-review-wearer-control-events)
before finalizing. Use the
qualified clock tolerance and airflow gap for the actual instruments in
place of the example values.

The scorer reads native packet receipts and checks the XDF fingerprint of
the review. At 10 Hz it uses the final 120 ms of the latest completed,
cadence-confirmed packet. A pose is the median gravity direction over its
final four seconds. The pose criterion requires a 95th-percentile spread
within 3°, setup directions separated by 15° to 165°, and a verification
pose at least 10° outside the setup plane. The primary-anchored correction
must bring the reserved sideways directions within 2°. The angles are
engineering gates for the recorded pose check.

For each independently verified four-second hold, evaluate the settled
normal-midpoint projection in the original coordinates and apply the gain
and first rest from the original setup. Keep the Vernier scaling fixed
from the original marks. Report first- and fourth-second height errors,
fourth-second width and drift, and the fraction of Vernier's settled
high-to-low difference reproduced. A fourth-second height-and-steadiness
pass requires mean absolute error and 5th-to-95th percentile width each
within 0.10 setup spans. Score after-remount holds only after the pose check
qualifies. The [display scorer](#score-a-wearer-directed-recording) evaluates
the emitted and displayed waveforms during actual wearer feedback.

A generated XDF with a 50° sensor twist recovered the imposed 1.40 and
−0.40 levels on the original scale. A lean rotated out of its intended
plane failed the third-pose check even though the angle between the first
two poses stayed the same. A separate generated take passed the pose check
while reproducing only 60% of Vernier's high-to-low difference. Both held
heights failed the height criterion despite zero drift. The integration
tests also reject missing packets and unverified holds.

### Correct height after a detected sideways step

```powershell
uv run analysis/benchmark_polar_pose_steps.py --dalia <PPG-DaLiA-folder>
uv run analysis/export_control_replay.py
```

Keep the vibration-corrected H10 level and its fixed scale. Normalize
sideways tilt by its 5th–95th percentile span from the two Polar gain
setup breaths. Estimate the coupling from sideways motion to primary
height with one-second means from the 180 s pre-task Polar rest, centering
each 30 s group. Use ridge penalty 0.1 and limit the absolute coupling to
3 height spans per sideways span. The fitted couplings were +0.447 and
−0.078 in the two pilots. Use the same preceding ten-second rest as the
level comparator to set a lateral anchor in each trial or rest block.

At 10 Hz, compare two completed 0.8 s windows with a 0.3 s gap. Require
their sideways median difference to exceed the selected threshold and the
full sideways range of each window to be no more than 45% of that
difference. Leave at least 1.6 s between updates. The verified variants
also require the recorded height step to have the predicted sign and
50–150% of the predicted height magnitude. After detection, subtract
the estimated bias from the output using the most recent accepted side
position relative to the marked rest. A constant accepted position holds
the correction fixed. The next detected step or marked rest can update
it. A packet gap cannot supply evidence of a shift. Compare three step
thresholds, a continuous one-second trailing lateral correction, and
half and quarter strengths at the middle confirmed threshold. All setup
and tracking calculations use Polar alone.

| Polar readout | Vernier r | PLV | One-second RMSE | Rise / fall gain | Peak / trough MAE | Later quiet MAE | Pace changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vibration-corrected comparator | 0.7777 | 0.9328 | 0.441 | 0.991 / 1.006 | 0.367 / 0.323 | 0.470 | 2/65 |
| Continuous lateral correction | 0.6383 | 0.8959 | 0.411 | 0.602 / 0.607 | 0.389 / 0.367 | 0.563 | 0/65 |
| Sideways step, 0.45 | 0.7111 | 0.8754 | 0.410 | 0.828 / 0.901 | 0.381 / 0.299 | 0.485 | 0/65 |
| Sideways step, 0.90 | 0.7559 | 0.9017 | 0.401 | 0.928 / 0.995 | 0.372 / 0.282 | 0.485 | 0/65 |
| Sideways step, 1.50 | 0.7530 | 0.9216 | 0.432 | 0.944 / 0.999 | 0.352 / 0.320 | 0.513 | 2/65 |
| Confirmed step, 0.45 | 0.7563 | 0.9177 | 0.417 | 0.937 / 0.992 | 0.358 / 0.301 | 0.363 | 0/65 |
| Confirmed step, 0.90 | 0.7808 | 0.9275 | 0.404 | 0.989 / 1.002 | 0.352 / 0.293 | 0.484 | 0/65 |
| Confirmed step, 1.50 | 0.7790 | 0.9328 | 0.433 | 0.991 / 1.009 | 0.363 / 0.319 | 0.476 | 1/65 |
| Confirmed step, 0.90, half correction | 0.7850 | 0.9320 | 0.415 | 0.989 / 1.000 | 0.353 / 0.307 | 0.350 | 1/65 |
| Confirmed step, 0.90, quarter correction | 0.7824 | 0.9327 | 0.426 | 0.989 / 1.002 | 0.359 / 0.315 | 0.367 | 1/65 |

Use the first 20 chronological trials for the development selection,
which chose the unconfirmed 0.90 step. The half correction is an exploratory
comparison among the reserved outcomes. Report the two pilot means with
equal weight across 24 reserved trials on the same Vernier clock. All
rows passed zero of 12 later low, quiet windows for both height and
steadiness and zero of 24 trials for joint height and excursion tolerances.
Across the 18 quiet windows in the leaderboard, the median level error
was 0.474 for the original and 0.460 for the half correction.
The [half correction replay](https://georgefejer91.github.io/breathing-polar/?plot=control&readout=control_packet_coupling&readout=control_pose_step_half&pilot=1&condition=deep_no_feedback&repeat=5#waveform-comparison)
uses the original trial scale and displays the comparator and Vernier
alongside the new estimate.

The simulation imposes high and low four-second levels with 0.12-span
adjustments. A sideways change of 1.20 spans produces a spurious 0.96-span
height step. The full confirmed correction detects it after 0.7 s in the
specified clean input, restores the held levels, and preserves both small
voluntary adjustments. The half correction retains an error of 0.48
spans during the altered posture. The confirmation protects against a
sideways change with zero height bias. It cannot resolve the simulated
case where a genuine 0.96-span change has the same sideways motion and
predicted height increment. The full and half corrections remove all
and half of that intended change. Both preserve an ordinary step along
the primary axis in the absence of sideways evidence.

For the [independent PPG-DaLiA archive](https://doi.org/10.24432/C53890), use the
same packet model and native chest accelerometer and inductive belt on
their common clock. Use seconds 5–35 of the initial seated period to set
the Polar axis and the independent reference scale. Fit the lateral
coupling on seconds 35–95 of that initial segment. Use seconds 5–15 of
the later seated period as a surrogate marked rest and its seconds
15–75 for scoring. All 15 people qualified. The unconfirmed thresholds
0.45, 0.90 and 1.50 detected eight, one and zero changes. All confirmed
thresholds detected zero changes. The fixed-axis and confirmed variants
shared median signed r = 0.261 and rise and fall gains of 0.122 and 0.076.
One steady belt window qualified at least 0.15 spans from setup. All
step versions and the fixed projection passed that single window.
The archive records ordinary seated movement and has no labels for
deliberate sideways shifts during a breath hold.

### Compare separate gains for shifts to either side

```powershell
uv run analysis/benchmark_asymmetric_pose.py
```

Keep the existing 10 Hz Polar tilt and sideways coordinates, gain,
and completed rest marks. From the first uncued Polar baseline,
form complete one-second means in successive 30-second groups.
Split sideways displacement at the median position of that rest.
Fit observed breathing-axis tilt on the two signed parts of the
sideways displacement, removing each group's means before fitting.
Shrink both slopes toward the original symmetric estimate with a
ridge penalty of 0.05, and compare penalties of 0.03 and 0.30 on
their difference. Scale both penalties by the design trace. Limit each fitted
coefficient to ±3 height spans per sideways span. The curve is
continuous at the resting position and its outer segments stay linear.

Use the existing two stable 0.8-second windows, the 0.3-second
separation, and the 0.90-sideways-span step threshold. Compare keeping
the original detector with predicting the height change between the
two sideways medians using the new curve. Both retain the rule that
the observed height step must be 50–150% of the prediction. Apply
half or all of the predicted height difference between the last
confirmed pose and the completed rest mark. Keep that correction
until the next accepted step. At a fixed sideways position the
output responds one-for-one to a change in measured breath height.
The output uses no belt values, rhythm model, or display bounds.

Apply the existing selection criteria to 20 chronologically earlier
trials. Score the 24 reserved trials on their original Vernier
timestamps. The two slopes from the lower-penalty fit were
0.391/0.542 for one pilot and −0.077/−0.095 for the other.

| Polar readout | Signed r | PLV | Peak / trough MAE | Median quiet MAE | Recovered uncued pace changes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vibration-corrected tilt | 0.7777 | 0.933 | 0.367 / 0.323 | 0.470 | 2 / 65 |
| Existing symmetric half correction | 0.7850 | 0.932 | 0.353 / 0.307 | 0.350 | 1 / 65 |
| Direction-specific detector and full correction, selected earlier | 0.7806 | 0.925 | 0.372 / 0.309 | 0.563 | 2 / 65 |
| Direction-specific detector and half correction, highest reserved r | 0.7863 | 0.932 | 0.354 / 0.303 | 0.350 | 2 / 65 |

Across all eight variants, zero of 12 later low, quiet windows passed
both the height and steadiness checks. No paced trial passed the
combined height-at-turn and excursion checks. The best reserved
correlation was exploratory. Retain the current symmetric half
correction for the paired wearer test.

In the known-input simulation, a sideways shift added 0.8 height spans
per positive sideways span and 0.3 per negative span. The
development-selected version detected both shifts and reduced the
settled mean absolute height error from 0.595 to 0.123 spans.
It preserved separate +0.06 and −0.06 changes at fixed posture, with
zero movement during the scored settled seconds. Assigning the same
observed heights entirely to a deliberate breath instead would make
that correction remove 0.766 spans on average in those same seconds.
The [paired posture and depth check](../preregistration/respyra-h10-validation.md#matched-posture-and-depth-check)
uses independent evidence to distinguish these two cases.

### Check the single-tick sideways correction against the replay

```powershell
python analysis/benchmark_polar_pose_steps.py --audit-streaming
```

The incremental detector consumes one timestamp, normalized sideways
tilt and vibration-corrected height per 10 Hz inference tick. A completed
Polar rest supplies the initial sideways median. The tracker keeps only
the latest 19 paired ticks and the most recently accepted sideways
position. It keeps half the fitted change between accepted steps.
An observation gap longer than 0.15 s or a missing measurement clears
the evidence window. The accepted correction stays fixed and the next
step needs a fresh, complete window. The rest fitter ignores incomplete
one-second bins and centers each completed 30-second group before
estimating the signed coupling. Neither calculation uses Vernier or
the paced target as an input.

Feed the original normalized Polar heights and times from each archived
episode one tick at a time. Compare both values and blank intervals
against the batch calculation. All 15,311 scored and unscored finite
ticks in 32 episodes of Pilot 1 and 17,709 in 38 episodes of Pilot 2
matched exactly. Software tests also exercised rest resets, packet
gaps and a sustained 0.12-span voluntary adjustment. This validates the
calculation on archived input.

### Record the detected sideways half correction live

Configure Polar Stream Mini for raw H10 acceleration at 100 Hz and
substitute its OSC address below. Use a new session name for each
recording. Start LabRecorder before marking the setup levels so the
recording includes the first tracking tick. Start the tracker and display
in separate terminals.

```powershell
uv run analysis/polar_voluntary_tracker.py --pose-step-setup --osc-acc-address /H10_ACC --osc-acc-rate 100 --record-raw-osc --feedback-mapping polar_pose_step_half --csv .for-ai-local/session-polar.csv
uv run analysis/polar_control_display.py --source-id session-polar --csv .for-ai-local/session-display.csv
```

For blocks comparing height calibration, use the same setup and capture
both variants on every inferred tick. The extra trace adds the fixed
Polar midpoint shift calculated from the completed gain setup.

```powershell
uv run analysis/polar_voluntary_tracker.py --pose-midpoint-setup --osc-acc-address /H10_ACC --osc-acc-rate 100 --record-raw-osc --feedback-mapping polar_pose_step_midpoint --csv .for-ai-local/session-polar.csv
uv run analysis/polar_control_display.py --mapping compressed --source-id session-polar --csv .for-ai-local/session-display.csv
```

In the matched original-height session, use the same `--pose-midpoint-setup`
and select `--feedback-mapping polar_pose_step_half`. The two options emit
and record both signals. The setup JSON saves the two setup percentiles
and the shift. Synchronized export verifies the original sideways correction
from the motion and rest logs, then verifies the fixed relation between both
signals and the displayed selection. The display's compressed mode keeps
responding when the raw signal moves beyond the inner display interval.

Follow the [rest and gain setup](#try-the-live-gain-and-marked-rest-adjustment).
The tracker fits the sideways coupling from the completed three-minute
uncued Polar rest. Two normal-depth gain breaths set the sideways scale,
and the first marked rest sets the initial sideways position. The
correction stays fixed until a confirmed step or a completed operator
rest. A later `rest` mark blanks the adjusted readouts for ten seconds
and updates both the resting height and sideways position once both are
measured. An incomplete mark leaves the adjusted output blank until a
valid retry.

Use `--feedback-mapping polar_vibration_corrected` to show the comparator
with the same setup and capture. The primary Polar outlet carries the
selected level. The comparison outlet records normal-midpoint tilt,
rest-gain tilt, vibration-corrected tilt, the sideways half correction,
and the sideways samples used to verify it. Use the
[live preflight](#check-the-live-outlets-before-a-wearer-control-block)
with the actual instruments before scored attempts.

Keep the Polar setup JSON and rest-action log with the XDF. The
[synchronized export](#prepare-a-wearer-control-xdf-for-scoring) checks
the selected level and recomputes every recorded half-correction tick
from the original inference times, vibration-corrected levels, sideways
samples, and recorded rest changes. It also checks each later sideways
rest median against its recorded samples. A Windows OSC and LSL
rehearsal verified 148 finite levels, including a simulated rise of
0.12 spans held above the two-breath setup range. For validation, record the
[matched wearer attempts](#record-and-score-a-matched-posture-and-depth-pair)
with concurrent Vernier, independent airflow and posture measurements
while the wearer sees the assigned Polar feedback.

### Check the timing of both axes before correcting a sideways step

Use the same command, setup, 0.90 sideways threshold and before/after
height confirmation as in the preceding benchmark. The additional check
uses the entire 19-tick history, including the three ticks between the
two steady windows. Scale the sideways change to match the measured
height change between the window medians. At every tick, compare that
scaled sideways path with the measured height path, both relative to
their earlier medians. Allow an error of the larger of 0.06 height spans
and 10%, 25%, or 50% of the measured height step. After acceptance,
subtract the same correction learned during Polar rest. Also try half
strength with the 25% timing check. These checks use only completed
samples and keep the correction fixed between accepted changes.

| Polar readout | Vernier r | PLV | One-second RMSE | Rise / fall gain | Peak / trough MAE | Later quiet MAE | Pace changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vibration-corrected comparator | 0.7777 | 0.9328 | 0.441 | 0.991 / 1.006 | 0.367 / 0.323 | 0.470 | 2/65 |
| Endpoint check, half correction | 0.7850 | 0.9320 | 0.415 | 0.989 / 1.000 | 0.353 / 0.307 | 0.350 | 1/65 |
| Timing check, 10% | 0.7777 | 0.9328 | 0.441 | 0.991 / 1.006 | 0.367 / 0.323 | 0.470 | 2/65 |
| Timing check, 25% | 0.7770 | 0.9288 | 0.446 | 0.991 / 1.003 | 0.366 / 0.337 | 0.504 | 2/65 |
| Timing check, 50% | 0.7788 | 0.9274 | 0.413 | 0.989 / 0.998 | 0.355 / 0.297 | 0.481 | 0/65 |
| Timing check, 25%, half correction | 0.7813 | 0.9318 | 0.442 | 0.991 / 1.003 | 0.363 / 0.330 | 0.470 | 2/65 |

On the 24 reserved trials, every new version passed zero joint
peak/trough/gain trials and zero of 12 later quiet windows. The development
selection stayed with the original 0.90 step using sideways tilt alone.
No variant with a height check detected changes in the 15 later seated
PPG-DaLiA recordings. Their fixed-axis results therefore stayed the same.

In the simulation, a deliberate 0.96-span rise started 0.20 s before a
sideways movement that added no height error. The endpoint-only full
correction erased the rise. All timing checks preserved it. When a
separate 0.384-span voluntary rise accompanied an actual 0.96-span
posture error, the 10% and 25% checks rejected the correction and left
the posture error. The endpoint and 50% checks recovered that breath
change. When the observed paths were identical for voluntary and postural
movement, no timing threshold could distinguish the two. Retain the
existing replay and record independently measured posture and airflow
during the three [matched wearer attempts](#record-and-score-a-matched-posture-and-depth-pair).

### Compare baseline updates after breaths and reversals

```powershell
uv run analysis/benchmark_polar_cycle_offsets.py
```

Start with vibration-corrected tilt on the original Polar clock. Use
the same marked rests and sideways coupling fitted during earlier
Polar-only rest as the existing step detector. At 10 Hz, confirm an
extremum after the measured level has reversed by 0.15 setup spans.
Compare two ways to construct a high and low pair. The first uses the
peak and the average of both troughs in a confirmed full breath. The
second uses the latest two opposite confirmed extrema. A complete
pair starts the baseline. A missed measurement or gap longer than
0.15 s clears turn history and requires a fresh pair, while the
previous correction stays fixed.

Compare each new pair with the last accepted pair. Require a sideways
midpoint change at least as large as the selected threshold, a
predicted height change of at least 0.05 spans, and a measured height
midpoint change of 50–150% of the prediction, with the same sign. The
matched-swing versions also require the high and low changes to differ
by at most the larger of 0.08 height spans or 35% of the height midpoint
change. For sideways changes the corresponding allowances are 0.20
spans or 40%. The midpoint-only variants use just the first three
requirements. Subtract a quarter, half or all of each accepted
predicted offset at the confirmation tick. Leave the scale and the
offset fixed between acceptances. The wearer sets the pace through the
measured changes. Neither live inference nor wearer setup uses Vernier
or a prescribed rhythm.

Use the existing multimetric selection rule on 20 trials recorded
before the reserved repetitions. Score the same 24 reserved trials
against Vernier, on the original timestamps. Check four-second quiet
windows and changes in uncued pace separately.

| Polar readout | Vernier r | PLV | One-second RMSE | Peak / trough MAE | Quiet passes | Pace changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vibration-corrected comparator | 0.7777 | 0.9328 | 0.441 | 0.367 / 0.323 | 0/12 | 2/65 |
| Existing sideways half correction | 0.7850 | 0.9320 | 0.415 | 0.353 / 0.307 | 0/12 | 1/65 |
| Full breath, matched swing, 0.25 / quarter | 0.7777 | 0.9328 | 0.441 | 0.367 / 0.323 | 0/12 | 2/65 |
| Latest turn pair, matched swing, 0.25 / half, earlier selection | 0.7795 | 0.9334 | 0.450 | 0.367 / 0.330 | 0/12 | 2/65 |
| Latest turn pair, midpoint only, 0.25 / half, highest reserved r | 0.7807 | 0.9331 | 0.447 | 0.361 / 0.338 | 0/12 | 2/65 |

Rise and fall gains for the selected readout were 0.994 and 1.006.
Matched-swing full breaths never changed a scored reserved trace. The
selected turn-pair rule changed two, and its looser midpoint-only
counterpart changed 14. In simulation, a gradual lean added 0.96
height spans. The full-breath rule at 0.45 with full correction
removed that error on later high and low holds and passed a further
0.12-span voluntary rise in full. An intentionally raised breathing
level producing the exact same Polar readings lost its entire
0.96-span change. A deliberate shift without sideways movement passed
through unchanged.

For a separate hindsight bound, allow an arbitrary constant offset at
every eligible update time, including turns the actual rule rejects.
After global centering, split each trace into its within-interval
deviations and its interval means. The possible normalized outputs
span arbitrary centered interval means and a nonnegative ray through
the within-interval Polar deviations. Divide the squared projection
of Vernier onto those parts by its centered energy and take the square
root. This gives bounds of **0.839** for complete-breath updates,
**0.891** for updates after the first high and low pair, and **0.906**
when any confirmed turn can change the offset. The corresponding
counts of trials with a bound of at least 0.90 are 8, 13 and 15 of 24.
These bounds give Vernier access to every scored sample and place no
constraint on the size of the offsets. They describe the original
vibration-corrected waveform and these update times. They cannot
establish that a Polar-only estimator can infer the required changes.

### Estimate a correction at the first confirmed Polar turn

```powershell
uv run analysis/benchmark_polar_first_turn.py
```

Use the existing static Polar tilt height and compare the sideways
tilt, acceleration magnitude, and both together. During the two
normal setup breaths, fit an affine expectation for each auxiliary
measurement as a function of height. Use its linear extension
outside the setup range. Fit the height correction to deviations from
that path using either the earlier uncued rest or differences between
the two setup breaths. Use the existing regularized fit with penalty
0.10. It limits the coefficient norm and keeps the settled continuous
height gain from 0.25 to 1.75 when the auxiliary readings are fixed.
At each marked rest, subtract the median correction for that rest
from later correction estimates. The fit and the mark use Polar only.

Compare the latest deviation and its trailing one-second mean. Take
half or all of each proposed correction. Test three schedules. Update
with every available estimate, or wait until a reversal of 0.15
setup spans confirms a turn. In the latter case use the estimate from
the extremum or from the confirmation tick, and apply it at the
confirmation tick in both cases. Hold that correction until the next
eligible update. Missing measurements cannot revise it. A gap longer
than 0.15 s clears the evidence for a turn. The schedules impose no
rhythm or clipping on the emitted feedback.

Compare the 72 recipes using 20 earlier trials and score the chosen
recipe on 24 reserved trials on the same recorded clock as Vernier.
Report the highest reserved score for each schedule as a separate
exploratory comparison. Count first-turn corrections of at least
0.01 setup spans.

| Polar readout | Vernier r | PLV | Peak / trough MAE | Median quiet MAE | Quiet passes | Pace changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vibration-corrected comparator | 0.7777 | 0.9328 | 0.367 / 0.323 | 0.470 | 0/12 | 2/65 |
| Existing sideways half correction | 0.7850 | 0.9320 | 0.353 / 0.307 | 0.350 | 0/12 | 1/65 |
| Selected earlier, joint extremum estimate | 0.7644 | 0.9231 | 0.397 / 0.357 | 0.426 | 0/12 | 2/65 |
| Highest reserved r, continuous sideways estimate | 0.7868 | 0.9328 | 0.374 / 0.356 | 0.539 | 0/12 | 0/65 |
| Highest reserved r, sideways estimate from extremum | 0.7795 | 0.9316 | 0.386 / 0.337 | 0.488 | 0/12 | 2/65 |
| Highest reserved r, sideways estimate from confirmation | 0.7804 | 0.9320 | 0.385 / 0.340 | 0.492 | 0/12 | 2/65 |

The earlier selection took half of the joint one-second correction
learned from setup repeat differences and applied it on the first
confirmed turn in 22 of 24 trials. Its rise and fall gains were both
0.975. None of the 72 recipes passed a quiet window. The lowest
median quiet error was 0.316 spans, with r = 0.754.

For a hindsight check, fit an unrestricted linear combination of
the original waveform and both raw and trailing one-second deviations
from the expected path. Use the same mark and update times and allow
a separate fit to every reserved Vernier trial. The best mean signed
r for this feature space was 0.825 with continuous updates, 0.833
using extremum measurements and 0.847 using confirmation measurements.
Those are bounds for these linear combinations with the scored
Vernier available. The [0.906 timing bound](#compare-baseline-updates-after-breaths-and-reversals)
allowed arbitrary offsets, without estimating them from these inputs.

In the matched synthetic model, a lean present at the start created
0.646 spans of height error. The full correction removed it on the
first confirmed turn at 3.6 seconds and preserved a further 0.12-span
rise during the high hold. If the same lean began midway through the
hold, the turn schedules kept the pre-lean correction and the error
persisted until an actual reversal. In a separate case with exactly
the same sensor readings and a true deliberate height change, the
correction removed 0.646 spans of that intended change. Keep measuring
actual posture and airflow alongside Vernier in the wearer comparison.

### Measure a Polar rotation angle around a fixed breathing axis

```powershell
uv run analysis/benchmark_polar_rotation_angle.py
```

Use the two original Polar and Vernier pilot recordings on the
reconstructed 10 Hz clock. From each completed Polar packet use the
existing 120 ms trailing XYZ mean. Expire it after 0.75 s, apply the
same directional correction and smoothing as the live tilt tracker,
and normalize the acceleration vector. Use the existing signed
breathing tangent and mean-gravity basis to define a plane containing
candidate rotation axes. At zero inclination the rotation axis is
perpendicular to both the breathing tangent and setup gravity.

Fit the rotation axis on the two 10-second normal setup breaths or
the previous 30-second range capture. Search in 1° steps within ±20°,
±45°, or ±60° and minimize the variance of gravity projected along
the candidate axis. This describes a circular path on the gravity
sphere. The fixed zero-inclination comparator skips the fit. Project
setup gravity perpendicular to the chosen axis to get the radial
direction. Read `atan2(gravity · breathing_tangent, gravity · radial)`
and unwrap the angle using contiguous valid frames only. Changes in
the projection's length leave the angle unchanged when its direction
stays fixed.

Match each angle's 5th-to-95th percentile width to the original tilt
projection on the normal setup breaths. Add only the difference
between these two height estimates, after subtracting their median
difference at the preceding completed Polar rest mark. Compare each
angle on the vibration-corrected readout and its sideways half
correction. Keep all original time and vibration terms. The setup and
tracking calculations use no Vernier measurements. Use the earlier
20 trials for selection and 24 reserved trials for scoring, with
equal weight per pilot. Vernier determines waveform and turn scores,
the 12 low quiet windows, and 65 uncued pace-change opportunities.

| Readout | Signed r | PLV | Rise / fall gain | Level RMSE | Steady and accurate quiet windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing sideways half correction | 0.78503 | 0.9320 | 0.989 / 1.000 | 0.3810 | 0 / 12 |
| Half correction plus normal fit, ±60° (selected earlier) | 0.77417 | 0.9327 | 1.047 / 1.058 | 0.3972 | 0 / 12 |
| Half correction plus range fit, ±45° (highest reserved r) | 0.78543 | 0.9310 | 0.978 / 0.985 | 0.3858 | 0 / 12 |

All three readouts recovered one of 65 uncued pace changes. The
range-fit readout with the highest reserved r increased peak and
trough errors from 0.353 / 0.307 to 0.354 / 0.314 setup spans.
Allowing a freely fitted linear combination of all seven angular
differences and the sideways half correction for each reserved
Vernier trial reached mean r = 0.869 in hindsight. The existing
half correction remains the better comparison for height.

Every nonzero inclination limit was reached during both pilots'
fits. In both pilots, fitting each half of the 30-second range
capture produced opposite inclination signs. For zero inclination,
normal-breath angular spans were 0.841° and 0.522°. A clean arc of
that span departs from its chord by only 0.027 and 0.010 mg on a
unit-gravity scale. The RMS difference in the radial component
between the two setup breaths was 0.799 and 0.074 mg. Those
differences include real posture or breathing changes and sensor
variation. They are over seven times the corresponding ideal
curvature, so estimating the shaft from the setup alone has little
support in these recordings.

With a known axis in simulation, changing the axial gravity angle
by 24° while holding the same rotation angle caused a 3.52° apparent
height shift in the chord-based tilt. The angular readout showed
zero hold drift, returned to the same high and low levels, and
preserved 2° deliberate changes at both extremes. This simulation
isolates the geometry. A rigid fixture with a measured shaft can
test that model directly. Human hold and depth control still require
same-clock Polar, Vernier and airflow recording.

### Test a Polar rotor driven by measured chest depth

The [AGH depth and respiratory-belt archive](https://doi.org/10.58032/AGH/EGVPXQ)
contains separate optical-depth and piezoresistive belt streams from 12
participants. They breathed at rest, increased their breathing rate,
recovered and attempted a breath hold. Use the original distance and
resistance columns. The benchmark downloads and verifies the 26 required
version-1 CSVs. The archive has no Polar recordings or independent airflow.

```powershell
uv run analysis/benchmark_optical_depth_packet.py .for-ai-local/agh-tof-depth --download
```

Treat decreasing distance to the camera as positive expansion and keep
the recorded sign of belt resistance. Use only the latest measurement
at each 10 Hz scoring tick, expiring measurements after 0.25 s. For the
virtual H10, drive a 15 mm radius rotor through an ideal 4:1 reduction
from the optical distance. Sample that drive at 100 Hz, round the two
gravity components to 1 mg and decode the angle at the last sample of
each complete 10- or 36-sample packet. No new camera observation reaches
the model early. This assumes a rigid stand and a perfect transfer of
the measured displacement. Freeze each sensor's own level scale using
its 5th–95th percentiles during camera seconds 15–55. Preserve values
outside that range and accept every available held level.

The optical timestamps are Unix seconds. The nominal belt clock uses
the archived local session start interpreted in Europe/Warsaw. This
metadata does not establish hardware synchronization. For an offline
alignment diagnostic, test constant shifts from −4 to +4 seconds in
0.1 s steps. Choose the shift that maximizes signed correlation in the
0.10–0.75 Hz band using seconds 15–55 only. Freeze it and check seconds
55–85 separately. Score all trackers after second 85 over the same
18,809 samples. Choose four-second windows inside the archive's
belt-derived apnea interval, starting at least two seconds after its
beginning. A candidate window needs a belt median at or below 0.35 or
at or above 0.65 and a 5th–95th percentile width of at most 0.10 spans.
Require both the output's width and its MAE against belt to be at most
0.10 spans. A gap counts against coverage.

| Readout | Later signed belt r | PLV | Peak / trough MAE, spans | Rise / fall gain | Low windows steady and close |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct chest depth | −0.079 | 0.100 | 0.581 / 0.508 | 0.233 / 0.298 | 0/50 |
| Virtual Polar, 100 ms packets | −0.068 | 0.100 | 0.569 / 0.507 | 0.280 / 0.322 | 0/50 |
| Virtual Polar, 360 ms packets | −0.056 | 0.208 | 0.575 / 0.529 | 0.218 / 0.222 | 0/50 |

Waveform, phase and gain entries are medians across the 12 sessions
after the earlier alignment. The earlier alignment gave median band-limited
r of 0.789 at fit, 0.780 on seconds 55–85 and 0.492 after second 85.
Raw depth on the nominal clock gave median r of −0.303. Even allowing
the later raw data to choose each session's most favorable constant
shift in the same ±4 second range gave median r of 0.063 and a maximum
of 0.319. There were no qualifying high windows. These clock checks
cannot separate sensor disagreement from unmeasured clock variation
or validate the inferred hold labels. They give no support for replacing
the circumference-driven mount with this single measure of forward depth.
