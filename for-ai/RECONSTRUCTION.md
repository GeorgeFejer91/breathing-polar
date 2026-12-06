# Respyra data reconstruction protocol

## Scope and outputs

The unified waveform reference is **data/waveform-reference.csv**. Run
`git lfs pull` to fetch the full CSV. The [dataset index](../data/README.md)
links to the original XDFs, source CSVs and stream exports with clock offsets
and metadata.

The unified CSV uses these row types.

| Row type | Purpose |
| --- | --- |
| plot | One row per measured Vernier sample during tracking. Includes measured force, its calibration-scaled value, Polar estimates, source ages, validity, and Phan detector output. |
| trial | Recording, original trial and block, condition and repeat, condition order, feedback gain, color cue, and tracking boundaries. |
| polar_acc, polar_ecg, vernier, target, marker | Native values, source sample indices, and original LSL timestamps. Polar acceleration rows also carry native Phan state and events. |
| clock_offset, metadata | Original clock offsets and metadata. Join metadata_json_chunk values in source sample index order for each recording. |

For a one-to-one plot, filter to plot rows. Use trial_time_s on the x axis
and plot vernier_calibrated alongside columns beginning with wave_ or the
scaled adr_ columns. Use recording_id, condition, and condition_repeat
to select a matched trial. The native belt measurement is vernier_force_n.

## Rebuild from the pilot recordings

1. Preserve the source files and previous receipts. Record source SHA-256
   hashes and the exact reconstruction and Polar Stream Mini Git revisions.
   Assign stable pseudonyms locally and map each incoming file to its protocol
   version, sensor configuration, and recorded conditions. Maintain the
   original recording order alongside the matched condition/repeat order.
2. Run the existing **analysis/convert_xdf_to_csv.py** through uv with the
   XDF inputs in `data/source/`. Use a fresh output directory when replacing
   or checking an existing export. Reconcile native stream and marker counts
   with the XDF footers and check timestamp and clock-offset coverage.
3. Identify tracking, rest, and accepted calibration markers using the recorded
   protocol. Verify packet sizes, nominal ACC sample rate, within-packet spacing,
   and monotonically increasing corrected packet ends against the new capture.
   The original pilot reconstruction infers 36-sample packets at 100 Hz and
   applies one linear LSL clock correction per stream. Update and verify those
   assumptions if the new capture differs.
4. Run the following in the repository after placing verified exports
   in **data/xdf-csv/**. Use the reviewed Polar Stream Mini checkout with its
   checked-in Cargo.lock. The scripts declare their Python dependencies.

   ```powershell
   uv run analysis/reconstruct_pilot_feedback.py
   uv run analysis/build_breathing_benchmark.py --polar-repo PATH_TO_POLAR_STREAM_MINI
   uv run analysis/export_condition_ordered.py
   uv run analysis/export_waveform_reference.py
   ```

   Run **python analysis/export_trial_replay.py** there when rebuilding the
   participant-view replay as well. This writes the replay candidates under
   **data/replay/**.
5. Use the [pilot feedback replay contract](PROJECT.md#pilot-feedback-replay-goal)
   to qualify participant-display candidates. Set scale, sign, and any fitted
   coefficients from the initial calibration or independent training completed
   before tracking. During tracking, feed each candidate only accelerometer
   packets available by the inference time. Run filters and Phan's H10-only
   detector in acquisition order across calibration and gaps, then select and
   reorder matched trials. Keep the last available estimate at or before each
   exact Vernier observation. Preserve missingness, warm-up, and estimate age.
   Use the original trial gain and clipping in the display reconstruction.
   Record any timing or calibration deviations.
6. Reconcile every native row with the converted source. Check one plot row
   per in-window Vernier observation, unique source indices, complete and
   correctly annotated trial slots, correct waveform units, and no future
   sample use. Check Phan event counts against native ACC event flags. The
   original baseline comprises 1,975,441 native observations and markers,
   8,892 clock offsets, 72 trials and 28,814 paired Vernier observations.

The existing scripts check a two-pilot design with six conditions, six
repeats and 40-second playback. For an added cohort or changed protocol,
update the recording manifest and the explicit schedule, packet,
calibration, and alignment checks before it enters the unified CSV. Keep
the original pilot release reproducible. A changed public slot layout or
column set needs a versioned projection and corresponding browser tests.

## Publish the reviewed replay projection

Run the [projection generator](../analysis/export_waveform_replay.py) against the
unified CSV from a checkout containing this generator.

> python analysis/export_waveform_replay.py data/waveform-reference.csv docs/replay/pilot-waveform-replay.json

The playback projection exposes only fixed matched slots, numbered tracks,
millisecond time within 40 seconds, the calibration-scaled belt and waveform
values, and Phan's derived motion, threshold, axis differences, rate, and
event counts. The current projection retains 28,801 of the 28,814 plot
observations inside the 40-second window. Blank outputs are JSON null. Review
the release scope for any additional recordings or browser fields.

Run the [feedback eligibility check](VERIFICATION.md#gate-2-focused-change)
and the projection tests. Independently compare the JSON to the source plot
rows and validate its exact schema before staging it. In a local browser, turn
on Gain and Original Vernier feedback and compare multiple Polar overlays
against the original trace. Exercise both pilots and their average, condition
and repeat changes, seeking, keyboard controls, and a narrow layout. On
publication, verify the Pages workflow for the exact release commit, then
check the live page, projection bytes, and those same replay interactions.

Run `uv run analysis/export_control_replay.py` to regenerate the versioned
`respyra-control-traces-v2` projection and its score and quiet-window assets.
The two posture traces use the frozen eight-wearer fit in
`analysis/benchmark_emowear_back_reference.py`. Verify that their availability
matches vibration-corrected tilt and that the half correction is the pointwise
midpoint between the comparator and the full correction. Check the original
pilot samples, the two overlay toggles and both entries in the quiet replay.

## Rebuild the feedback benchmark

Run the [agreement benchmark](../analysis/benchmark_feedback_agreement.py) after
the pilot reconstruction and the Polar Stream Mini paired export are current.

> uv run analysis/benchmark_feedback_agreement.py --output docs/replay/pilot-feedback-agreement.json

The benchmark covers the calibration-only waveform bank, signed Polar Stream
Mini outputs, and independent adaptations of fixed PCA, adaptive range, and
rolling displacement projection. Review new families for live input
eligibility before adding them. Track waveforms on the 10 Hz inference grid
using the latest available inferred packet. Score the same longest contiguous
span for all candidates in each trial and require at least 30 seconds. Use
the recorded target and belt only as references during tracking. Keep the
aggregate statistics separate from the approved waveform projection.

Score calibration levels and trial-gain display levels separately. Correlate
the signed waveforms at their original alignment. For phase scoring, bandpass
at 0.04–0.45 Hz, reflect-pad, apply the Hilbert transform, and trim four
seconds at both ends. Compute PLV as the magnitude of the average unit phase
difference and estimate rate from the slope of unwrapped phase. Compare
against the configured target rate and the belt's estimated rate. These
trial-level operations score already-generated outputs. Combine the six
condition medians with equal weight. Rank on each outcome separately, and
average the six outcome ranks for the joint ranking. Prioritize trial
coverage and keep tied outcomes at the same rank. The browser benchmark uses
aggregate scores and counts. Keep simulated 6, 10, and 14 breaths/min trials
separate from both pilots.

Each public score row stores the index into the method list, scored trial
count, target correlation, target PLV, target rate error, Vernier correlation,
Vernier PLV, Vernier rate error, and joint rank. Each group records the total
trial windows and windows meeting the common coverage rule.

### Build the standard leaderboard on reserved trials

After generating the winner catalog, fixed-scale traces and live rest and
gain metadata, run `uv run analysis/export_reserved_leaderboard.py`. The
default group uses repetitions 5 and 6 for each pilot and condition,
the [paced study's shared sample windows](../docs/polar-tracking/correlation/index.md),
and the existing six measures. Score the 16 catalog trackers, the three
harmonic variants, all 27 fixed-scale estimates, and Vernier on the same
samples. Verify correlations before gain against the published reports.
If gain flattens a waveform, publish its valid count with null aggregate
metrics and joint rank. The same command exports
`pilot-winners-harmonic.json` from the same three causal estimates. The
projection contains only the existing matched slots, two numbered tracks,
within-trial milliseconds and derived levels. Keep gaps and each pilot's
first trial null. The browser applies gain and averaging as for other tracks.

## Rebuild the winner waveforms

> uv run analysis/export_replay_winners.py

The exporter uses the original benchmark to identify the previous 16
waveforms. It replays them with nine Polar-only waveforms on the same
Polar-clock inference grid, and scores the same 35 later trials in each pilot.
Reserve each first trial for the paced setup proxy. Give both pilots and all
six conditions equal weight. Add the comparison as the default scope in the
aggregate file, with preparation and smoothing metadata for the tracker tabs.
The original pilot scopes and synthetic rate screen remain available under
Trials.

The 16 markers include the overall measure leaders and leading joint families
on both scales, the tracker-mode joint leaders, and the paced correlation
runner-up. Fill the remaining places by display-scale joint score. Load
ranks 1–6 and ranks 7–16 in separate groups when selected. The replay starts
with Vernier and the paced harmonic variants at the first matched trial
after both pilots' setup trials. Tracker tabs filter the marker list and leaderboard
together. Joint rank within a tracker mode uses all tested methods in that mode.

The [catalog](../docs/replay/pilot-winners.json) binds each plotted method to an
approved archived column or to its column in one of the two lazy-loaded trace
files. New traces use the original 10 Hz inference times within the matched
40-second trial. Emit null when the inferred packet or candidate is
unavailable. The browser applies trial gain and clipping, then averages paired
display values for the Average view. Candidate generation uses the same causal
outputs for scoring and plotting. Direct-sample trackers take the newest native
sample in each available packet and subtract a trailing six-second baseline.
