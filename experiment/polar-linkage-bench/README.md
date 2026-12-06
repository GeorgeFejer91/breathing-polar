# Polar H10 displacement bench fixture

The fixture turns a Polar H10 by pulling a measured length of cord. A
second cord keeps the drum engaged on reversal. With a 15 mm effective
radius, 1 mm of cord travel should turn the H10 by 3.82°. The fixture
tests the motion transfer before the linkage goes on a wearer.

## Print and build

Print one copy of each part at 100% in millimeters, with its flat bottom
on the build plate.

| Part | Download | Purpose |
| --- | --- | --- |
| Backplate | [backplate.stl](backplate.stl) | Holds the stationary axle on an upright board |
| Drum | [drum.stl](drum.stl) | Guides the drive and return cords in separate grooves |
| Carrier | [carrier.stl](carrier.stl) | Holds the H10 against the rotating face |
| Inner spacer | [inner_spacer.stl](inner_spacer.stl) | Keeps axle clamping force between bearing inner races |

Use two 625 bearings (5 × 16 × 5 mm), an axle with a 5 mm smooth section
through both bearings, and narrow axle shims or spacers that contact
only the inner races. The axle length depends on the backer and nut
stack. Use two M3 × 35 mm flat-head screws, two M3 nuts, two 4 mm M3
spacers, and narrow hook-and-loop ties for the carrier. Use 1 mm
low-stretch cord and a small hanging return load. The carrier has room
for the H10's 65 × 34 mm footprint. [Polar dimensions](https://www.polar.com/en/sensors/h10-heart-rate-sensor/) · [625 bearing dimensions](https://www.emarketplace.in.skf.com/industrial/bearings?search=625)

1. Mount the backplate upright so the axle runs horizontally. Leave
   12 mm between the front of the backplate and the rear drum face.
   The rear screw ends and cord knot need that space.
2. Seat a bearing from each face of the drum with the 8 mm spacer
   between their inner races. Measure the fit on the printed parts.
   Adjust the bearing pocket or shim the spacer if tightening the axle
   causes drag. Secure the outer races in their pockets so the drum
   rotates with them. Check for rub, side play and loose fasteners
   before measuring reversals.
3. Before attaching the carrier, thread the two cords into their
   respective 2 mm anchor holes near the top of the drum and secure
   the ends with stopper knots. The rear cord runs around the right
   side in the rear groove and goes down to a linear stage. The front
   cord runs around the left side in the front groove and goes down
   to the return load. Adjust the starting wrap so both legs stay taut
   throughout the sweep. The weight should return the drum without
   pulling the stage or moving the fixture.
4. Attach the carrier to the drum with the two M3 fasteners and the
   4 mm spacers. The flat heads sit flush on the carrier face. Secure
   the H10 with two ties through the slots. Verify that the Polar
   accelerometer stream stays active in the actual bench arrangement.

## Measure

Attach a displacement indicator to the stationary board and read the
stage position independently of the H10. Keep the drive leg tangent
to the drum and parallel to the stage's line of travel. Use the same
cord and preload throughout a run. At the middle position, set the
anchors near the top of the drum. Use about ±7.5 mm around the middle
to keep both cords wrapped. This covers roughly ±28.6° at the nominal
radius.

An illustrative setup uses −3, 0 and +3 mm. After setup, record larger
excursions above and below these points. From a larger step, reverse by
0.1, 0.25, 0.5 and 1 mm where the gauge can resolve it. Repeat each
reversal from the opposite direction and include at least four seconds
of settled data at each position. The measured gain and lost motion
depend on the printed fit, the cord and the preload. Enter the actual
travel and timing in the [Polar displacement and hold scorer](../../analysis/README.md#check-a-physical-expansion-to-tilt-mount).

## CAD

The [OpenSCAD source](fixture.scad) defaults to a 15 mm pitch radius
with 1 mm cord. The printed groove radius is 14.5 mm so the centerline
of nominal cord lies at 15 mm. Check the cord under load and use its
effective radius in the scoring protocol. The `assembly` view accepts
`travel_mm` to preview a position. To regenerate a part, select it
with `part` and export as STL, or run the following command.

```powershell
openscad.com --export-format binstl -o drum.stl -D 'part="drum"' fixture.scad
```

The supplied meshes are a bench prototype. Electrical connection,
printed fit, friction and measured travel still need a physical check.

## Print the 40 mm travel drum

Replace the drum with [wide-drum.stl](wide-drum.stl). Use the same
backplate, carrier, spacer and bearings. The wide drum retains the 15 mm
pitch radius and moves the two cord exits so that each starts with
135° of wrap. At the ±20 mm design endpoints the shorter wrap is
58.6°. The two cord leads stay in separate grooves.

View the fixture from the carrier side. With the carrier level, the
rear-cord exit is at about 10:30 and the front-cord exit at 1:30.
Thread 1 mm cord through the 2.2 mm exits. Route the rear cord around
the top toward the right-hand tangent and the front cord around the
top toward the left-hand tangent. Both leads descend vertically. The
rear cord drives the stage and the front cord takes the return load.
Use a compact stopper knot on each face. Check that the front knot
protrudes less than 3 mm into the 4 mm carrier gap, and that the rear
knot and fasteners clear the backplate throughout the sweep.

Start with a short stroke, then measure reach at ±10 and ±20 mm with
the independent stage gauge and the selected preload. Check for changes
in effective radius, rubbing and lost motion at both ends. The
clearance check samples five CAD poses using a slightly undersized
cord envelope so intended groove contact does not count as overlap.
The OpenSCAD `wide_routing` view shows the two grooves without the
carrier, and `wide_assembly` shows the assembled fixture. Select either
view and vary `travel_mm` from −20 to +20.

```powershell
python check_wide_fixture.py --openscad 'C:\Program Files\OpenSCAD\openscad.com'
```

### Calibrate the wide drum at an inclined shaft

With the fixture steady, mark drum positions at −4, 0, and +4 mm around
neutral. Hold each mark while the tracker samples Polar acceleration.
The optional rotor-axis setup estimates the drum’s rotation plane from
those readings. Keep recording the independent drum and strap gauges for
scoring. Test signed travel through the outer range and repeat the small
0.48 mm adjustment during both the high and low four-second holds.

```powershell
uv run analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 200 --short-packet-comparison --rotor-axis-setup --feedback-mapping polar_packet_short --output-hz 50 --record-raw-osc --csv rotor-polar.csv
```

When checking the feedback dot, run the display in another terminal with
this fixed scale. With these setup marks the dot moves in proportion to
drum travel through ±20 mm, with another 2 mm before compression starts.

```powershell
uv run analysis/polar_control_display.py --source-id rotor-polar --csv rotor-display.csv --lower=-2.25 --upper=3.25 --outer-margin-spans 0.25
```

Preserve the setup JSON with the recording. It stores the fitted angular
basis and the `rotor_axis` calibration choice. For a side-by-side bench
comparison, repeat the same marked setup and measured moves with the
standard three-level command, omitting `--rotor-axis-setup`.
[Inclined-shaft simulation](../../analysis/README.md#calibrate-the-drum-around-its-measured-shaft)

### Audit the sensor in six stationary orientations

Use a fixture with known orientations and record the marked H10's raw
XYZ readings in milligravity while it is stationary. Label opposite
orientations by the signed acceleration expected on their own axis. For
example, `x+` points the stationary acceleration along positive sensor X.
Also record stationary oblique orientations with independently measured
directions that were kept out of the six-face fit.

Save `six-face.json` with a `faces` object keyed by `x+`, `x-`, `y+`,
`y-`, `z+`, and `z-`. Each entry is an array of at least 12 finite XYZ
rows in milligravity. Add a `validation` array of oblique poses with
`direction_g` for the expected unit XYZ vector and `samples_mg` for the
recorded rows. Run the audit from the repository root.

```powershell
uv run analysis/benchmark_sensor_affine.py --captures six-face.json
```

Save the output with the raw captures. Compare the worst angular and
gravity magnitude errors across the reserved poses. The audit reports
which correction matched the reserved directions most closely. Verify its
effect on physical holds and small reversals with the independent drum
gauge before using it for feedback.
[Simulation and scoring](../../analysis/README.md#check-axis-gain-and-cross-axis-errors-on-the-polar-drum)

### Calibrate using stationary poses without measured angles

Place the unmounted H10 so gravity points roughly toward each of the six
signed axes and along the 12 directions halfway between them. The 12 poses
cover all four sign combinations for each of the XY, XZ, and YZ pairs.
Run the capture command before starting the tracker. Use the same raw OSC
address, sample rate, and port configured in Polar Stream Mini. The command
prompts for the 18 calibration orientations followed by four additional
oblique orientations. Keep the sensor still after each Enter press until
the command reports a captured window. Approximate angles are sufficient.

```powershell
uv run analysis/capture_polar_calibration.py --osc-acc-address /H10_ACC --osc-acc-rate 200 --output stationary-poses.json
uv run analysis/benchmark_sensor_affine.py --stationary stationary-poses.json > stationary-calibration.json
```

The capture uses 1.5 seconds per pose by default and prompts for another
attempt if the within-pose variation exceeds 15 mg or the stream drops
out. If bench conditions require a different window or tolerance, set
`--pose-s` or `--max-motion-mg` and keep those settings with the capture.
The saved `poses` and `validation` arrays contain raw XYZ rows in
milligravity. The `measurements` field records the capture interval and the
95th-percentile spread for each accepted pose. The same audit also accepts
manually assembled `poses` and `validation` arrays with at least 12 finite
XYZ rows per pose.

Save the fit and the raw captures together. Compare the worst gravity error
before and after correction on the reserved poses. Review drift and movement
within each stationary window. If the geometry check rejects the capture,
repeat with poses spread across all three axes and include the edge directions.
Apply the frozen audit result to the same H10. Record the three drum marks
at −4, 0, and +4 mm and run the independent displacement gauge alongside
the tracker. In LabRecorder, include the primary Polar, comparison and raw
OSC outlets with the gauge. Keep the `.setup.json` and `.packets.csv`
beside the XDF for exact replay.

```powershell
uv run analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 200 --rotor-axis-setup --rotor-sensor-calibration stationary-calibration.json --packet-hold-comparison --feedback-mapping polar_packet_short --output-hz 50 --record-raw-osc --csv rotor-calibrated.csv
```

Use the independent displacement gauge to compare drum height through
holds and reversals. Run the [single-input bench scorer](#run-the-single-input-back-strap-check)
on the calibrated take with the gauge's source ID and the marked test
windows. In `packet_comparison.matched_sensor_calibration_scores`, both
scores use the same packets, the same readout and the same gauge times.
The audit reports whether the uncorrected marks meet the setup criteria.
The gravity audit measures magnitude. The three drum marks give each
readout its direction and scale.
[Simulation and scoring](../../analysis/README.md#fit-drum-sensor-calibration-without-measured-pose-angles)

### Measure small reversals before changing the readout

Use the existing reversal and fixed-length programs with independent
travel measurements on the tape and the drum. At each low, middle,
and high position, approach from the opposite direction first to load
the linkage, make the reversal, and hold the new position. Run the
matching fixed-length control with the same support motion. Save the
raw Polar packets with both gauges so the 30, 120 and 360 ms averages
can be compared on the same recorded inputs at 100 Hz. At another
native rate, use the same time spans up to the completed packet length.

A 0.48 mm tape reversal gives an ideal 0.24 mm drum movement at 2:1
or 0.32 mm at 3:2. An 80% retained movement corresponds to 0.192 mm
or 0.256 mm at the drum. In the simple reversal play model, the
corresponding maximum losses are 0.048 and 0.064 mm. Check both the
actual retained travel and the difference between Polar and drum
height. A loss already visible on the drum occurs before the Polar
readout. Use the fixed-length controls
to detect apparent movement added by mounting motion or the readout.
These benchmarks use a 0.15 s change followed by a four-second hold.
[Resolution and reversal simulation](../../analysis/README.md#separate-drum-quantization-packet-variation-and-linkage-play)

### Check the H10 position relative to the axle

Start with the sensor housing centered on the shaft. Use the same
independent displacement gauge and three marked positions for each run.
Compare a large movement into a held level and short reversals in both
directions during high and low holds. Record the raw Polar samples and
gauge through the first and fourth seconds of each hold. Then repeat
with the housing translated by a measured distance in the carrier plane
while keeping its orientation the same. The bench simulation compares
20 mm translations and a 0.48 mm strap reversal taking either 0.15 or
0.50 s. Record the actual trajectory the stage can reproduce.

Use the direct last-30-ms readout for feedback and save the timing
alternatives from the same packets with the
[four-readout recording](#run-the-single-input-back-strap-check). Run matching
four-second windows at the same levels with the actuator still. Score
first-second overshoot and last-second height variation against the
independent gauge. The direct readout was steadier during small simulated
holds. [Prediction comparison](../../analysis/README.md#limit-prediction-when-the-rotor-measurements-disagree)

Keep the exact raw packets and inference times from that run to compare
the 30 ms and 60 ms averages against the same gauge on the same ticks.
Both use the same fixed setup scale.
[Terminal packet comparison](../../analysis/README.md#measure-height-at-the-end-of-each-completed-packet)

The chip's position may differ from the center of the housing. To estimate
the effective offset, use an independent encoder to match sweeps at the
same drum angle and angular speed magnitude with opposite angular
accelerations. At those matched times, subtracting the two Polar XYZ
readings cancels gravity and the inward acceleration from steady rotation.
The remaining change should scale with angular acceleration and the
distance from the axle. Score the waveform and small adjustments at the
selected position before trying software compensation.
[Off-axis model and comparison](../../analysis/README.md#check-acceleration-from-an-h10-mounted-away-from-the-axle)

The [offset scorer](../../analysis/README.md#estimate-the-h10-offset-from-a-drum-gauge)
uses a three-mark `--rotor-axis-setup` with `--record-raw-osc`, one
independent four-contact timing mark, and two disjoint sweeps on the same
fixed shaft. Record actual drum rotation in the third `PolarLinkageTravel`
column as equivalent cord travel in millimeters, with positive rotation
matching the Polar high mark. For a rotary encoder, multiply shaft
angle in radians by the measured drum radius. Use an encoder or gauge
that observes drum rotation downstream of any play in the cord or linkage.
Keep the drum and Polar data running before, during and after both sweeps.

Fit across repeated sweeps at more than one speed. Keep a second sequence
at different speeds for checking, without remounting the sensor. Specify
window times in seconds after the last timing contact and choose the
displacement and residual tolerances before scoring. The example uses the
same windows and tolerances as the generated recording.

```powershell
uv run analysis/check_rotor_sensor_offset.py bench.xdf bench-polar.setup.json --travel-source-id drum --radius-mm 15 --fit-window 4 10 --check-window 13 20 --clock-tolerance-s 0.002 --max-offset-uncertainty-mm 3 --max-residual-mg 3
```

Review the recovered offset in the drum's plane, the spread due to clock
alignment and the independent sweep residual before using the numbers to
reposition the sensor. Rerun the same comparison after moving the carrier.

## Test the combined expansion strips

Use two independently positioned stages in place of the two chest
strips, with a cord joining their attachment points around one moving
pulley. Put both attachments above the pulley. At each side, align the
attachment path with the cord leg tangent to the pulley. Guide the
pulley axle on a linear carriage parallel to those two cord legs. Attach
the H10 drum's drive tether to this carriage. The original drum and
return cord can stay on the bench board. Adjust the carriage preload so
both legs of the averaging cord and the drum cords stay taut in both
directions. Check return under load over the intended range and measure
the travel from the moving carriage itself.

With all three positions increasing down the board, cord length is
`(p − a) + (p − b) + constant`. The two straight legs and the wrap
around a fixed-radius pulley give carriage displacement
`Δp = (Δa + Δb) / 2` when the cord length stays fixed. Moving one input
by 1 mm should move the carriage by 0.5 mm and turn the 15 mm H10
drum by about 1.91°. [Moving-pulley constraint](https://www.ce.jhu.edu/dalrymple/classes/202/Pulley_Lab.pdf)

### Build the moving carriage

Print the [carriage](combiner-carriage.stl) and [sheave](combiner-sheave.stl)
flat at full size. The carriage fits the four M3 holes on a 20 × 20 mm
pattern on an MGN12H block. Use a vertical rail at least 100 mm long.
A centered 100 mm rail leaves a nominal 7.1 mm of block travel reserve
at each ±20 mm endpoint. Set stops on the test stand before reaching
the rail ends. [MGN12H drawings](https://www.hiwin.com/wp-content/uploads/HIWIN-Linear-Guideway-Catalog.pdf#page=91)

1. Insert an M4 nut in the pocket under the printed carriage before
   mounting it. Attach the carriage to the block with four M3 pan-head
   screws. The plate leaves 2.5 mm below the head. Pick the screw length
   so its engagement fits the block's 3.5 mm thread depth. Check that
   all heads sit flush or below the printed face.
2. Seat a 625 bearing in the sheave with its open bearing pocket
   facing the plate. Use a smooth 5 mm outer, 4 mm inner sleeve about
   8 mm long around the M4 axle screw. Between screw head and plate,
   clamp the bearing's inner ring between two 2 mm spacers with 5 mm
   bores. Check that the screw engages the captive nut without
   protruding toward the steel block. The sheave should rotate freely
   after tightening, with the spacers touching only the inner ring.
   Measure the bearing seat and adjust `bearing_pocket_mm` for your
   print if the outer ring can shift in the sheave.
   [625 bearing dimensions](https://www.skf.com/dk/products/rolling-bearings/ball-bearings/deep-groove-ball-bearings/productid-625)
3. Run a single 1 mm cord under the sheave. Put the stage attachments
   directly above its tangents, 11 mm to either side of the guide
   centerline. Match their depth to the cord plane. Mount the rail on
   the same board as the H10 fixture, directly below its right-hand
   tangent. The modeled cord plane is 25 mm in front of the board,
   matching the wide drum's rear groove. Verify that alignment after
   assembly. The upper carriage eye takes the H10 drive cord. Hang the
   carriage preload from the lower eye and confirm that all leads stay
   taut through reversal.

Place the carriage gauge against a flat edge of the printed plate, clear
of the cord eyes. [OpenSCAD source](combiner.scad) and the CAD check below
test both travel endpoints, unequal input travel and exchanges at a
fixed mean. The CAD model omits printed tolerances, knots and preload.

```powershell
python check_combiner_fixture.py --openscad 'C:\Program Files\OpenSCAD\openscad.com'
```

### Set the stages and measure control

Use three calibrated displacement measurements on the fixed board, one
for each input and one for the carriage. At the middle Polar setup
position, use each input reading as its zero. Use the same positive
direction for inputs and carriage. Record the **measured** carriage
positions at the low, middle and high Polar anchors. Stages set to
−3, 0 and +3 mm together give nominal setup positions for a first run.

| Test | Example input positions A and B in mm | Ideal carriage response |
|---|---|---|
| A only, including reversal | (0, 0) → (4, 0) → (0, 0) | 2 mm out and back |
| B only, including reversal | (0, 0) → (0, 4) → (0, 0) | 2 mm out and back |
| High and low holds outside setup | (4, 4), then (−4, −4) | Hold at +4 and −4 mm |
| Exchange at fixed low, middle and high mean | (−6, −2) ↔ (−2, −6), (4, −4) ↔ (−4, 4), (2, 6) ↔ (6, 2) | Stay at −4, 0 and +4 mm during each exchange |

Hold each plateau for at least four seconds after settling. Repeat
the single-input runs for small displacements and both directions, down
to what the gauges can resolve. During an exchange, move both inputs
together. Begin recording the exchange window before motion and end it
after the inputs settle. The score uses the recorded input mean over the
whole interval, so sequential movements with the same final mean are
visible. Use the [XDF scoring instructions](../../analysis/README.md#score-the-combined-strip-bench)
to separate carriage error, H10 tracking error and unintended H10 motion
during verified constant-mean exchanges.

Record an additional continuous window of movements with changing
depth and pace. Begin and end with an extra cycle so the troughs that
bound the scored movements have observations on both sides. For a first
run, use roughly 3, 7, 5 and 9 mm peak-to-trough excursions, in cycles
of about 6, 10, 7 and 12 seconds. Keep both inputs inside the fixture's
measured travel. Move the inputs together for one run and vary their
relative timing and share of the motion in another. Let the gauges
determine the actual extrema and durations. Enter the window under
`waveforms` in the same protocol and keep the high and low plateaus in
the report to check drift separately.

The [chest-and-waist tape comparison](../../analysis/README.md#combine-chest-and-waist-circumference-against-airflow)
used 25% chest and 75% waist movement. To reproduce it with independently
driven bench stages, divide the chest excursion by `2R` for stage A and
multiply the waist excursion by `3/(2R)` for stage B, where `R` is the
desired overall reduction. The moving pulley then averages those stage
positions. The table gives positive examples for 16 mm of movement at
each original input. Use the same signed factors for negative travel.

| Overall reduction | A for chest only | B for waist only | Carriage from chest only | Carriage from waist only |
|---|---:|---:|---:|---:|
| 2:1 | 4 mm | 12 mm | 2 mm | 6 mm |
| 3:1 | 2.667 mm | 8 mm | 1.333 mm | 4 mm |
| 4:1 | 2 mm | 6 mm | 1 mm | 3 mm |

Record the actual A and B stage positions after conversion. The carriage
parts average these measured positions. The [tape reducers](#convert-raw-tape-motion-before-the-averaging-pulley)
provide a printable transmission for bench testing with unscaled inputs.
With the same stage motion, compare completed 100 and 360 ms packets
when they are available. Keep the ratio fixed and record how much room
the physical neutral leaves for high and low breaths.

For a wider-range prototype, use the
[fixed-neutral travel test](../../analysis/README.md#keep-one-neutral-through-the-full-chest-and-waist-travel).
The 30 and 40 mm ranges require about ±57° and ±76° of usable rotation
at a 15 mm effective radius. Use the [wide drum](#print-the-40-mm-travel-drum)
to test these ranges. Measure its actual ratio and lost motion with an
independent stage before connecting the H10.

At setup, begin with a 2:1 reduction after the weighted chest and waist
inputs are combined. Use normal movement to choose the largest preset
that gives at least 5° of setup span on the H10. For the 40 mm target,
compare 2:1, 3:1 and 4:1 and mark a neutral 2.5 mm toward the low end.
Perform the regular three-position Polar setup after setting the ratio
and neutral. Keep both fixed during the run. At the middle and at the
high and low levels, reverse by 0.5 mm of combined tape motion and hold
each position for four seconds. At 4:1 this reversal corresponds to
0.125 mm nominal carriage movement. Move both stages by 0.125 mm in
the same direction for that combined step, or move only one stage by
0.25 mm to test its contribution to the same carriage step. The
independent gauge and the H10 report how much movement reaches the
carriage and the feedback. Keep the condition name fixed across related
one-input plateaus so `single_input_steps` reports their gains. For a
combined step, divide the change between its two recorded plateau
levels by the change in the measured input mean.

### Convert raw tape motion before the averaging pulley

Each capstan has a 72 mm input pitch radius and a smaller output groove.
Print one chest and one waist part for the same preset. The larger face
lies flat on the print bed. The nominal part is 147 mm across and
25 mm thick. Label the parts with location and ratio after printing.
The [OpenSCAD assembly](tape_reducer.scad) shows the output leads in red
and raw input leads in blue.

![CAD view of the chest capstan above the waist capstan, with the two red output leads aligned at the center](tape-reducer-routing.png)

| Combined reduction | Chest capstan | Waist capstan | Output pitch radii, chest / waist |
|---|---|---|---:|
| 2:1 | [STL](capstan-chest-2-to-1.stl) | [STL](capstan-waist-2-to-1.stl) | 18 / 54 mm |
| 3:1 | [STL](capstan-chest-3-to-1.stl) | [STL](capstan-waist-3-to-1.stl) | 12 / 36 mm |
| 4:1 | [STL](capstan-chest-4-to-1.stl) | [STL](capstan-waist-4-to-1.stl) | 9 / 27 mm |

1. Use two 685ZZ bearings per capstan and a smooth 5 mm axle. Measure the
   11.15 mm modeled seats on the print. Fit one bearing from each face
   with a 15 mm metal spacer between the inner rings. Clamp through
   narrow spacers that contact only the inner rings. Leave 10 mm between
   the mounting board and the capstan's rear face for the cord and knot.
   Verify that the hub spins freely after tightening and that neither
   cord rubs the board, fasteners, or bearing.
   [NSK 685ZZ dimensions](https://www.nsk.com/content/dam/nsk/am/en_us/documents/bearings-americas/Bearing-and-Linear-Replacement-Guide.pdf#page=29)
2. With the averaging sheave at its neutral center, mount the chest
   axle 318.5 mm above it. Measure the chest output radius plus 11 mm
   to the left of the rail centerline. Mount the waist axle 158.5 mm
   above the sheave center and the waist output radius plus 11 mm to
   the right of the rail centerline. The radii are in the table.
   The vertical stagger lets the chest output pass in front of the
   waist input rim. The output leads land 11 mm to either side of the rail
   and 25 mm in front of the board, aligned with the two sheave legs.
3. Use 1 mm low-stretch cord. Thread the input cord into the rear face
   and the output cord into the front face. Park each exit opposite
   its downward tangent so both have a half-turn of wrap at neutral.
   The raw ends point outward, the chest lead on the left and the waist
   lead on the right. The small-groove output ends point toward the rail.
   Attach each to its corresponding end of the averaging cord and apply
   enough carriage preload to keep all legs taut through reversal.
   Equal tension on the two stage leads puts three times as much
   tension on the waist input as on the chest input. Measure tension
   and friction on the bench before using any arrangement on a wearer.

An outward raw pull unwinds the large groove and takes up cord in
the smaller groove. With chest and waist pulls `C` and `W` positive
outward, stage positions measured positive down are `A = -C/(2R)`
and `B = -3W/(2R)`. Carriage travel is `p = (A+B)/2 = -(C+3W)/(4R)`.
The sign can be set by the Polar-only
low-to-high setup when the H10 is added. Neither Vernier force nor
airflow is used to set the capstan ratio. At 4:1, an outward 16 mm
pull on the chest alone should move the carriage up 1 mm. The same
pull on the waist alone should move it up 3 mm.

Check each capstan with a raw-position gauge and a separate output
gauge through both directions and small reversals. Then check the
combined carriage against measured A and B and run a cancellation
move of +12 mm chest with −4 mm waist. Add the H10 drive only
after qualifying the carriage. Keep the H10 drum and tethers clear of
the two stage leads. A separate board layout can put the H10 drum
below the guide with its drive lead turned upward to the lower eye;
its added return routing requires a separate clearance and reversal
check.

Report the reversal lost at each stage as well as at the H10 drum.
If both capstan outputs lose motion in the same direction, half of each
stage's lost travel contributes to the carriage error. Any lost travel
in the carriage-to-H10 drive adds to that error. Compare the complete
path with the 0.10 mm lost-motion assumption used in the simulations.

The reducer envelope is ±110 mm on each input, with about 92.5°
minimum wrap. Respect the separate ±20 mm carriage limit as well.
The former includes the largest individual tape excursion, 107.9 mm,
across the recorded normal, deep, and panting conditions after
centering each tape on its first 20 s of normal breathing. The
seated archive had a maximum of 29.7 mm using the 2–20 s center.
These are tape recordings and CAD limits. Verify the printed path
and its usable travel at the intended preload.

All six meshes reproduced from source. The clearance check covers
21 capstan pair poses and the two longest tested carriage lead cases.
It checks cord length and the ratio at each pose, and identifies a
deliberately displaced probe that touches a flange.

```powershell
python check_tape_reducer.py --openscad 'C:\Program Files\OpenSCAD\openscad.com'
```

### Set up equal chest and waist input at 2:1

Use two copies of the [36 mm output-pitch capstan](capstan-waist-3-to-1.stl),
one at each input. Both large grooves have a 72 mm pitch radius. For this
setting the old part label identifies the shared print file. Mount the chest
axle 47 mm left of the rail and 318.5 mm above the neutral sheave. Mount the
waist axle 47 mm right of the rail and 158.5 mm above the sheave. Use the
same mirrored routing and bearing assembly as the other capstans. The two
output leads enter the existing averaging pulley 22 mm apart, 25 mm in front
of the board. Set `ratio=2` and `chest_fraction=0.5` in `tape_reducer.scad`
to inspect this arrangement.

The OpenSCAD check rebuilt both equal capstans to the existing mesh and
checked cord clearance in 12 equal-weight poses, including the ±20 mm
carriage endpoints. The check also exercises four asymmetric lead positions
on the averaging pulley and preserves the 21 original capstan checks.

A positive outward raw pull produces upward travel. In the stage gauge's
downward coordinates, `A = −C/2`, `B = −W/2`, and carriage travel is
`−(C+W)/4`. Pulling one raw tape 0.96 mm or both tapes 0.48 mm each
produces the same nominal 0.24 mm carriage change. Pulling one tape 12 mm
while feeding the other 12 mm keeps the carriage at its current height.
Check each feed and the balanced motion with the independent gauges.

```powershell
python analysis/plan_combiner_bench.py plan bench-equal-2 --ratio 2 --chest-fraction 0.5 --feed-play-positions -16 16.5
```

Replace the example endpoints with positions inside the measured range and
leave room for the approach and reversal. `stage-targets.csv` contains the
two output-stage coordinates. `raw-tape-targets.csv` contains the equivalent
outward-positive input commands. Check the fixture's clearances and actuator
speeds before sending either profile. The equal-weight plan puts the box
holds at those same high and low positions. Use the [five-gauge workflow](#check-play-from-the-raw-tape-inputs)
to record actual movements and compile the live marks. The plan passes
both the installed ratio and the equal weighting to the scorer.

### Record the three displacement gauges

Use an existing acquisition system that publishes the three gauge
channels together, or use the [serial bridge](../../analysis/stream_combiner_gauges.py)
with a gauge reader that implements the following request and reply.
Each request asks the reader to take a fresh measurement of the three
gauges together. Return the request ID, followed by calibrated positions
in millimeters for stage A, stage B and the carriage. Use the actual
positions under the gauge tips. The two stage channels use their middle
setup locations as zero. The carriage gauge uses the fixed bench datum
used for the three setup positions.

```text
READ,718421006
718421006,-3.2000,1.4000,0.0600
```

Send each frame on its own ASCII line. The bridge chooses the initial
request ID and increments it after every attempt. Reply with `NA` in
the corresponding field if one gauge fails, for example
`718421006,-3.2000,1.4000,NA`. A reader that already publishes LSL
can emit `PolarLinkageTravel` directly, with `input_a_mm`, `input_b_mm`
and `carriage_mm` as channel labels. [LSL outlet timestamps](https://labstreaminglayer.readthedocs.io/projects/liblsl/ref/outlet.html)

From the repository root, replace `COM5` with the reader's port.

```powershell
uv run analysis/stream_combiner_gauges.py COM5 travel-audit.csv --source-id bench-gauges --hz 100 --max-roundtrip-ms 10
```

With Python directly, install `pylsl==1.18.2` and `pyserial==3.5` in the
bench's virtual environment and use `python` in place of `uv run`.

Subscribe to `PolarLinkageTravel` in LabRecorder before starting the
motion program. The bridge waits for a subscriber. For each accepted
reply it places the LSL timestamp halfway between the start of the
request and receipt of the complete frame. If the reader measures
inside that interval, a 10 ms round-trip limit bounds the timestamp
error to at most 5 ms on the bridge clock. That bound assumes the
reader acquires on request. Check the physical reader's behavior and
the LabRecorder clock synchronization separately. The audit CSV
keeps the actual round-trip windows and the reasons samples were
skipped. Check accepted cadence and gaps before using timing scores.
The serial request reads the gauges and leaves stage control to its
own program. [Serial framing and timeouts](https://pyserial.readthedocs.io/en/latest/pyserial_api.html#serial.Serial.read_until)

### Record the raw tape inputs with the three displacement gauges

For a run through the capstans, place two independent gauges on the raw
chest and waist tape pulls, before the capstans. Set each tape gauge to
zero at the middle setup position. Outward tape movement is positive.
Stage and carriage readings are positive downward. Use the same
carriage datum and stage zeros as in the three-gauge setup.

Use the same fresh measurement request for all five gauges. Append
`raw_chest_mm` and `raw_waist_mm` to the three displacement channels,
in that order. Here is a reply with the waist tape measurement missing.

```text
READ,718421006
718421006,-3.2000,1.4000,0.0600,25.6000,NA
```

```powershell
uv run analysis/stream_combiner_gauges.py COM5 travel-audit.csv --source-id bench-gauges --hz 100 --max-roundtrip-ms 10 --raw-tapes
```

Keep all five readings in one `PolarLinkageTravel` stream so the
capstan inputs and outputs share a sample timestamp. Use
`--capstan-ratio 4` on the scorer for a 4:1 run, or provide the
installed ratio of 2 or 3. Check how closely the independent tape
gauges, stage gauges, carriage and Polar readout follow each reversal
and retain each held position. The sensor reader still needs to
demonstrate fresh acquisition of all five gauges within the
request window. [Scoring instructions](../../analysis/README.md#score-the-combined-strip-bench)

### Run the same motion program at each ratio

For the small raw tape test at the edges of the usable range, use the
[five-gauge feed program](#check-play-from-the-raw-tape-inputs).

For the chest-and-waist linkage, check the clearance of each tape feed and
the carriage separately at each tested height. At 4:1 reduction, the modeled
0.48 mm weighted-tape reversal passed in both directions near the travel
limits with 0.05 mm play at each feed and 0.03 mm at the carriage. At
0.10 mm carriage play it could fall below 0.06 mm at the readout even with
ideal feeds. Use gauges that can resolve the clearances being measured.
Apply the 0.48 mm weighted-tape change with both feeds together, then on one
feed at a time. Include a control with opposite feed motion and a fixed
weighted sum. [Play comparison and tolerance calculation](../../analysis/README.md#budget-play-across-both-tape-feeds-and-the-carriage)

For the back-strap candidate, the modeled shallow reversal corresponds to
0.48 mm at the strap input and 0.24 mm at the drum with 2:1 reduction.
Include that stroke in both directions near the high and low held levels.
Use the independent displacement gauges to measure how much travel reaches
the drum after reversal. Hold the new level for four seconds. The modeling
comparison recovered 0.067 of the 0.12 setup spans at 0.10 mm of play and
0.097 spans at 0.05 mm. Measure the physical response before applying a
timing correction. [Back-strap reversal benchmark](../../docs/polar-tracking/control/index.md#can-a-longer-packet-history-improve-the-back-strap-signal)

From the repository root, generate a fresh plan for each reduction.

```powershell
python analysis/plan_combiner_bench.py plan bench-4-to-1 --ratio 4
```

The output contains `stage-targets.csv` and `plan.json`. The CSV has
elapsed seconds and the two stage positions in millimeters from the
measured middle setup. Interpolate linearly between successive points.
Check that the stage controller can follow the listed speeds and reach
the required positions before loading the profile. The program itself
does not drive the stages. It runs for about nine minutes and includes
18 reversals in both directions at three levels, three constant-average
exchanges, a changing-depth and pace block, and four box cycles.
In each box cycle, increasing movement, the high hold, decreasing
movement and the low hold each take four seconds. The high and low
carriage targets are ±4 mm at every ratio. The small reversal sizes
are 0.5 mm of combined tape motion divided by the selected reduction.
If the actuators drive the raw tapes, convert the commanded stage
positions `A` and `B` using chest `−2 R A` and waist `−2 R B / 3`,
where `R` is the installed ratio. Confirm actuator stroke and speed
against those converted commands. Record the actual tape movement
with the gauges before the capstans.

Start the guided marker process and add its `WearerMarkers` outlet to
LabRecorder, along with `PolarControl` and `PolarLinkageTravel`. Use the
Polar-only three-level setup before starting the profile. The marker
prompts begin once a recorder subscribes to the marker stream. Press Enter
at the actual start and end of each prompted window, including the box
holds. The displayed clock times are positions in the command file.
After the final window, confirm completion before stopping LabRecorder.

To score all four packet readouts from one physical run, enable
`--short-packet-comparison` in the
[live tracker](../../analysis/README.md#compare-shorter-packet-readouts-in-a-live-recording)
and include its `PolarControlComparison` stream in LabRecorder.
Use `--output-hz 50` to qualify the faster tracker output on the same
motion program. The default is 10 Hz.
The scorer compares their entry and final height against the same
independently measured carriage position.

```powershell
python analysis/plan_combiner_bench.py mark bench-4-to-1/plan.json bench-markers.csv
python analysis/plan_combiner_bench.py windows bench-4-to-1/plan.json bench.xdf bench-windows.json --marker-source-id bench-markers --setup-mm -3 0 3 --clock-tolerance-s 0.005 --min-cycle-excursion-mm 0.5
```

Provide the measured setup positions and tolerances in the second
command. The example uses −3, 0, and +3 mm. Compiling windows checks
the sequence of recorded marks and recovers their synchronized XDF
timestamps. Compare the commanded stage positions with the actual
gauge streams using the [combined bench scorer](../../analysis/README.md#score-the-combined-strip-bench).
The reversal report distinguishes shortfalls in the stage movement,
the carriage, and the Polar readout. A box hold qualifies as a four-second
input hold when its measured duration and input steadiness meet the
report's criteria. Read its final height error alongside drift.

### Check play from the raw tape inputs

Use the tape-side actuators with all five gauges and choose the installed
2:1, 3:1 or 4:1 reduction. Enter the low and high carriage positions in
millimeters relative to the measured middle. For example, when the middle
is at −2.5 mm on the 40 mm drum, `-16 21` puts the two outer holds at
−18.5 and +18.5 mm. Check every stage target, including the approach and
the small reversal, against the independently measured limits and speeds
of the assembled linkage and actuators before running it. The generator
writes a CSV and leaves actuation to the stage controller.

```powershell
python analysis/plan_combiner_bench.py plan bench-feed-4 --ratio 4 --feed-play-positions -16 21
```

Use the same stage-to-tape conversion, marker recording, and window
compilation as in the main program. Give the usual `mark` and `windows`
commands `bench-feed-4/plan.json`. Recording on five gauges lets the scorer
qualify a 0.48 mm reversal even when the capstan output falls short. The
plan includes 18 reversals and six fixed-sum controls. The scorer uses the
measured tape movement to time the response.

```powershell
python analysis/check_polar_combiner.py bench.xdf bench-polar.setup.json bench-windows.json --travel-source-id bench-gauges --settle-s 0.75 --max-gap-s 0.15 --clock-tolerance-s 0.005 --repeat-tolerance-mm 0.01 --redistribution-tolerance-mm 0.02
```

The example tolerances are in carriage units. Use them only when the gauge
noise and timing support them. The capstan ratio comes from the compiled
plan. The output shows how much motion reached each stage and the Polar,
how long it took to register half the input change, and whether that much
motion was still present at the settled level. [Report fields](../../analysis/README.md#check-048-mm-reversals-from-the-raw-tape-inputs)

### Run the single-input back strap check

Generate the 2:1 program from the repository root.

```powershell
python analysis/plan_combiner_bench.py plan bench-back-2-to-1 --back-strap --ratio 2
```

For a fixture connected directly to the drum, use `--ratio 1` and a new
output directory. For a 3:2 reduction, use `--ratio 1.5`. Each program
commands a 0.48 mm input reversal. Before any loss, expect 0.24 mm of drum
travel at 2:1, 0.32 mm at 3:2, or 0.48 mm with direct drive.

The 3-minute 38-second program has six 0.48 mm input reversals, a block
of changing depths and paces, and two box cycles. `target_a_mm` commands
the raw strap-side stage in millimeters, with zero at the middle setup.
Only this stage moves. Use the same physical orientation throughout the
run, with a positive input increasing the expected drum travel. Check the
installed reduction and the stage motion against the generated profile
before use. The program generates positions for the controller.

Use the existing gauge bridge with `input_a_mm` independently measured
before the reduction and `carriage_mm` independently measured after the
reduction. Report `NA` for the unused `input_b_mm` gauge. Add
`PolarLinkageTravel`, `PolarControl` and `WearerMarkers` to LabRecorder.
Complete the three-level Polar setup, then mark the actual onsets and ends
of the programmed windows. Keep the same setup through the entire profile.

To compare four live readouts on one physical run, configure Polar Stream
Mini to send raw acceleration at 200 Hz, then start the tracker with the
matching OSC address and rate. This example displays the last 30 ms of
confirmed samples, the readout used in the
[packet delay benchmark](../../docs/polar-tracking/control/index.md#how-do-late-or-missing-packets-affect-the-back-strap-signal).

```powershell
uv run analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 200 --short-packet-comparison --feedback-mapping polar_packet_short --record-raw-osc --csv back-polar.csv
```

Add `respyra_polar_comparison` and `respyra_polar_raw_acc` to LabRecorder
and keep `back-polar.setup.json` and `back-polar.packets.csv` with the XDF.
The scorer uses identical output ticks and carriage measurements for
the four live readouts and the 60 ms, 120 ms, and whole-packet averages
reconstructed from the recorded batches.

```powershell
python analysis/plan_combiner_bench.py mark bench-back-2-to-1/plan.json back-markers.csv
python analysis/plan_combiner_bench.py windows bench-back-2-to-1/plan.json back.xdf back-windows.json --marker-source-id back-markers --setup-mm -3 0 3 --clock-tolerance-s 0.005 --min-cycle-excursion-mm 0.5
python analysis/check_back_strap_bench.py back.xdf back-polar.setup.json back-windows.json --travel-source-id back-gauges --settle-s 0.5 --clock-tolerance-s 0.005 --repeat-tolerance-mm 0.01 --quiet-tolerance-mm 0.05
```

Substitute the measured carriage positions at the Polar setup anchors,
the recorded source IDs, and the measured gauge tolerances. The report
compares the commanded reversal with the observed input, divides the
observed input by the reduction, and compares that expected drum travel
with the carriage and Polar readings. A missing H10 reading leaves the
independent gauge result available. The box report checks the actual
four-second input and carriage holds and reports first- and last-second
height errors. The waveforms report amplitude, phase and timing at each
stage on the same recorded clock. Find the live and reconstructed
alternatives under `packet_comparison.alternatives`.
For a run with exact raw packets and inference times, the
`packet_comparison.exact_replay` audit verifies the recorded feedback
before the extra averages are scored. Use `packet_comparison.matched_average_scores`
to compare all four direct averages on their shared valid ticks. The
audit reports actual packet sizes. At 200 Hz, a 36-sample packet spans
180 ms. At 100 Hz, the same number of samples spans 360 ms.
[Scoring details](../../analysis/README.md#score-the-single-input-back-strap)

### Score the paired back strap using the same gauge program

Use the same stage, independent strap and carriage gauges, and marked
windows as the [single-input bench program](#run-the-single-input-back-strap-check).
For a 3:2 drive, generate the program with `--ratio 1.5`. Start the
[clock-aligned paired tracker](../../analysis/README.md#show-clock-aligned-feedback-from-two-polars)
and select its `PolarControl` source for recording. For an offset check,
use the [six-orientation setup](../../analysis/README.md#run-the-sensor-offset-correction-on-a-paired-bench-fixture).
Record both raw Polar outlets with the gauge and markers in LabRecorder
and save both packet inference logs alongside the paired setup JSON.

Compile the windows and run the same scorer using the paired XDF and
sidecar. Use measured carriage positions for `--setup-mm` and use the
qualified timing and repeatability tolerances. The report verifies the
live readout, scores the independent gauge, and compares the paired
methods on the same ticks when the XDF used offset correction. Repeat
the gauge profile after the planned refit and record the conditions for
each take. [Paired scoring command and rehearsal results](../../analysis/README.md#check-the-live-paired-tracker-against-a-displacement-gauge)

### Check whether a measured reversal loss can be corrected

Use the same XDF and append `--check-strap-play` to the scorer command
above. The first two middle-position reversals fit the model from the
strap and carriage gauges. Record valid gauge samples through the ramps as
well as the plateaus. The other four reversals, the varied pace block and
the box holds test the result after the model is fixed. Look for an
improvement in reversal gain and check held height and range on the same
take. `strap_play.fit` reports when the measured loss is within gauge
repeatability or the input is insufficient for a fit.
[Bench fit and generated checks](../../analysis/README.md#check-a-strap-play-correction-on-held-out-bench-movements)

### Record a setup timing mark

Use the 200 Hz raw OSC recording setup above. Add one independent binary
contact channel to LabRecorder as `PolarSetupContact` with label
`contact`. Record the inactive state before and after the train. Make
four brief fixture movements in the same direction at 0, 190, 600 and
860 ms relative to the first contact. The switch must close at or
before the corresponding acceleration movement. Record one complete
train per take, with four trailing seconds on both streams to capture
late packets through the three-second matching window.

A serial contact reader can use the existing gauge request format. Reply
to `READ,<request-id>` with `<request-id>,0` or `<request-id>,1` and a
newline. Configure the serial bridge for the contact type and record the
same raw Polar and contact streams in the timing XDF.

```powershell
uv run analysis/stream_combiner_gauges.py COM5 timing-contact.csv --setup-contact --source-id fixture-contact --hz 250 --max-roundtrip-ms 3
uv run analysis/check_polar_timing_marker.py timing.xdf timing-polar.setup.json --clock-tolerance-s 0.005
```

Use the measured gauge clock tolerance. The checker adds half the
configured round-trip budget to the midpoint timestamps. It reports
the identified native Polar timestamp, the host time interval, when
the matching packet arrived, and when the matching window closed.
Confirm the marker interval is at most 50 ms, then use the photodiode
procedure to measure screen timing.
[Timing marker and bench comparisons](../../analysis/README.md#identify-a-setup-timing-mark-in-raw-polar-packets)

### Test center-guide movement during a hold

For the first paired comparison, the straight route is the candidate from
the live-readout simulation. Adding a center guide gave similar standing
waveforms and produced 108 false height changes in 234 simulated guide-only
perturbations. Use this extra bench block to quantify that effect if testing
a guided variant. [Live route comparison](../../docs/polar-tracking/control/index.md#does-adding-a-middle-guide-improve-the-live-readout)

Append the guide test to the same back strap program. Use the ratio installed
on the bench.

```powershell
python analysis/plan_combiner_bench.py plan bench-back-guide-2-to-1 --back-strap --guide-holds --ratio 2
```

In the final block, stage A sets the separation of the two outer anchors.
Stage B moves only the center guide, 2 mm inward and 2 mm outward with a
return to its initial position after each stroke. The program does this at
both the high and low strap positions. Put the A gauge on the moving
anchor before any guide contact, the B gauge on the guide, and the carriage
gauge on the drum drive. For the straight-span comparison, move the same
stage B clear of the straight span. Check guide clearance through both
strokes before running the program.

Use the marker, window compiler, and scoring commands above with the new
plan directory and that run's measured setup positions and source IDs.
Report all three gauge readings through the existing bridge. The scorer
checks that anchor separation stayed steady through each guide stroke and
return, then reports the false movement and any remaining offset at the
carriage and in the Polar waveform. Run both geometries with the same
ratio to compare how much each one moves during the same guide stroke.

### Check support tilt with fixed strap length

On the bench, hold the anchor separation and drum travel fixed. Apply
known angles to the support about its front-to-back axis and then its
left-to-right axis. Keep the Polar setup fixed. Record the support angle
with an independent angle gauge and compare the Polar height before the
rotation, during a four-second dwell, and after returning to neutral.
Repeat at high and low strap positions. Measure drum travel relative to
the support so that a rigid rotation of the entire assembly does not
count as strap movement.

At 3:2 with a 15 mm rotor, one degree transferred directly into the
sensed angle is about 0.39 mm of apparent strap motion. The standing
simulation favored a front-to-back axle and passed all fixed-height
replays when that support angle reached the rotor at one quarter
strength. The bench should measure that transfer independently from
play or drift. [Orientation comparison](../../docs/polar-tracking/control/index.md#can-support-tilt-move-the-display-during-a-hold)

For the combined reversal and hold check, measure play and tilt transfer
on the same assembly. With 0.05 mm play the model passed at 25% transfer
at exact front-to-back alignment and 18.75% at every tested bearing up to
30° in either direction. With 0.10 mm play, the corresponding targets were
18.75% and 12.5%. At this reduction, 18.75% transfer corresponds to about
0.074 mm of apparent strap motion per degree of projected support tilt.
Check both signs of tilt at high, middle and low positions, and compare
the reported height with the independently held strap length throughout
each dwell. [Combined tolerance comparison](../../docs/polar-tracking/control/index.md#how-much-support-tilt-can-the-back-strap-tolerate)

Record an independent angle gauge aimed at the rotor's sensing plane.
It should measure projected support tilt in degrees, with positive rotation
in the direction that increases the Polar level. Keep the gauge attached
to the support and measure the drum's separate arc length with the
travel gauge. A serial angle controller that answers `READ,<id>` with
`<id>,<signed degrees>` can use the existing bridge in angle mode.

```powershell
uv run analysis/stream_combiner_gauges.py COM6 tilt-audit.csv --source-id bench-angle --support-angle
uv run analysis/wearer_control_markers.py record tilt-markers.csv
```

Select both gauge streams, the Polar output and `WearerMarkers` in
LabRecorder. Also select the Polar comparison stream if running the
four-readout mode. Start recording before Polar setup. Once setup is
finished, mark each orientation test with a unique label and a `before`,
`tilted` and `after` dwell in that order. Mark each dwell as the support
stops moving and give it at least four seconds. For example, enter these
commands at the corresponding events.

```text
block tilt middle-positive
hold before
end
hold tilted
end
hold after
end
end
```

Repeat at three strap heights and in both directions. Enter `quit` in the
marker terminal before stopping LabRecorder. Use the actual source IDs,
drum radius, installed ratio and measured tolerances when scoring.

```powershell
uv run analysis/check_support_tilt.py tilt.xdf back-polar.setup.json --travel-source-id back-gauges --angle-source-id bench-angle --marker-source-id tilt-markers --radius-mm 15 --ratio 1.5 --clock-tolerance-s 0.005 --quiet-input-mm 0.02 --quiet-angle-deg 0.05 --min-tilt-deg 0.5
```

`total_transfer` is the change in displayed rotor angle divided by the
measured support rotation. `residual_transfer` removes the independently
measured drum rotation from that displayed angle before dividing. Read
both values together to see how much apparent breathing movement is due
to drum motion and how much remains. The report also includes the largest
apparent strap movement across the entire block when Polar coverage is
complete. [Scoring details](../../analysis/README.md#measure-support-tilt-separately-from-drum-travel)

### Test a shallow reversal while the support tilts

Use the same gauges and frozen setup as the checks above. At a fixed
strap level, approach from the direction opposite to the intended
reversal. After a four-second dwell, move the strap by 0.48 mm over
0.5 seconds while the support rotates. Hold the new strap position
for the rest of the next four seconds. Repeat with the same approach
and support rotation while holding the strap still. Compare the
independently measured strap travel, drum travel and displayed height
over the last second of each dwell. Repeat for both directions at
high, middle and low strap positions. Record the support angle in both
runs to verify that the perturbation was comparable.

Record one movement block and one fixed-length control with the same
pair name. For example, start with `block rise low-up` and repeat with
`block still low-up`. Use `fall` for the other movement direction. Mark
these events in each block, closing each event with `end` before starting
the next, then end the block. The `approach` dwell records the original
position before approaching the reversal start from the opposite direction.

```text
hold approach
hold before
transition change
hold after
```

Mark `change` at the onset of the support rotation, even in the control.
Keep the marked `before` and `after` dwells at least four seconds long.
Record the same gauge and Polar streams as in the fixed-strap tilt check.
Save completion with `quit` in the marker terminal. The scorer uses the
original clock and independent gauge trace to check the match.

```powershell
uv run analysis/check_tilt_reversals.py reversal.xdf back-polar.setup.json --travel-source-id back-gauges --angle-source-id bench-angle --marker-source-id tilt-markers --radius-mm 15 --ratio 1.5 --clock-tolerance-s 0.005 --quiet-input-mm 0.02 --quiet-angle-deg 0.05 --min-tilt-deg 0.5 --step-tolerance-mm 0.05 --support-match-deg 0.15
```

Set the tolerances from the gauge resolution and the measured repeatability
of the rig. The report gives the raw Polar step, control step, matched
gain, true drum motion and largest apparent movement in the control.
It also measures the delay between the confirmation of the input movement
and confirmation on the Polar output. [Scoring details](../../analysis/README.md#score-a-reversal-during-matched-support-tilt)

The simulation used half the programmed stroke, 0.24 mm at the strap,
as its detection threshold. A change at that threshold in the
fixed-strap control is false movement. Report the retained fraction
as well. The simulation passed the half-stroke threshold with either
0.05 mm or 0.10 mm of play at one-quarter tilt transfer, with better
amplitude retention at 0.05 mm.
[Combined replay results](../../docs/polar-tracking/control/index.md#will-a-small-breath-adjustment-survive-support-motion)

### Assemble the adjustable weighted pivot

Use the [weighted yoke](weighted-yoke.stl) and the [weighted bridge](weighted-bridge.stl)
with the existing [backplate](backplate.stl), [wide drum](wide-drum.stl), and
[Polar carrier](carrier.stl). The new rear bearing pair lets the yoke and bridge
swing together. The existing drum bearings let the H10 rotate on a separate
shaft on the same axis. The bridge holds both cord housings, so the exposed
cords pull the drum relative to the hanging support.

![CAD view showing the fixed backplate, slotted green yoke with ballast, moving cord-guide bridge, and separate drum and Polar carrier. The fixture lies flat for the drawing.](weighted-pivot-assembly.png)

1. Mount the backplate upright with both shafts horizontal and at least 150 mm
   of clear space below them. Seat two additional 625 bearings in the 14 mm
   yoke hub. Separate their inner races with a 4 mm spacer and install a 7 mm
   inner-race spacer between the backplate and yoke. Select a 5 mm axle with a
   smooth bearing surface. Allow at most 8 mm of axle hardware ahead of the
   yoke and check that the outer races stay seated without drag. [Bearing dimensions](https://www.skf.com/dk/products/rolling-bearings/ball-bearings/deep-groove-ball-bearings/productid-625)
2. Fasten the bridge to the yoke with two 16 mm M4 standoffs. Install a separate
   smooth 5 mm drum axle through the bridge from the rear and limit its head
   protrusion to 4 mm. The specified hardware envelopes leave 4 mm between the
   rear axle stack and the drum axle head. Leave 12 mm between the bridge and
   the rear drum face. Fit the wide drum, rotor bearings, and Polar using the
   existing carrier and spacer procedure.
3. Seat the drive cord housing in the right guide and the return housing in the
   left guide. The ports are 15 mm to either side of the axis at their matching
   groove depths. Each has a 5.3 mm housing pocket 5 mm deep and a 2.4 mm passage
   for the cord. Keep the upstream housing loops free to flex and measure the
   cord travel at the moving guide. Gauge readings from the stationary stage can
   include changes in housing compression or position.
4. Secure the same ballast at two positions along the M4 slot. The CAD shows
   a nominal ballast envelope 24 mm wide and 12 mm thick. Record the full moving
   mass and center-of-mass offset. Rotate the fixed base so the arm is horizontal
   while close to its neutral position. With the drum at neutral and the cords
   slack, support the arm on a force gauge at a measured distance from the axis.
   The measured force times that distance gives the gravity torque. Divide it
   by the moving assembly’s measured weight force to find the offset. Record
   how close the assembled offsets come to 25 and 50 mm. The slot gives the
   ballast screw 98 mm of travel. To shift the assembly’s center of mass by
   25 mm using the slot alone, the ballast and its moving fastener need to be
   at least about 26% of the moving mass.
5. Test the same stages with the yoke free and then secured to the fixed base.
   Use separate chassis, yoke, and drum angle readings. Check physical clearance,
   preload, breakaway torque, and damping before recording the paired reversal
   and four-second hold tests below.

The OpenSCAD check rebuilds both meshes, checks the independent rotation and
guide planes, and checks for interference in sampled configurations through
±20 mm of cord travel and ±12° of support swing. The fixture awaits printing,
assembly, and measured fit and friction checks.

```powershell
python check_weighted_pivot.py --openscad 'C:\Program Files\OpenSCAD\openscad.com'
```

### Measure the torque needed to start the weighted carrier

With the assembled fixture on the bench, lock the chassis. Keep the
drum fixed relative to the carrier and keep the cord routing and preload
the same as for the moving-base comparison. Record the carrier angle
and apply a slow, tangential pull through a measured lever arm. Record
the signed force at the first measurable rotation. Start from the same
horizontal chassis position and carrier angle for each direction.
Subtract the two signed torque readings and divide by two to estimate
the starting-friction half-width when the gravity and preload torques
are the same on both attempts. Repeat at low and high drum positions.
Retain the two signed thresholds and the carrier angle records when
the reads differ between repeats.

A 50 mm arm turns a 2 mN force into 0.10 mN·m of torque. Verify zero,
resolution and repeatability near the measured force. Record the
threshold alongside each free-carrier trial and keep the same hardware
for the fixed-length controls. The measurements belong to the bench
validation. [Bearing starting torque](https://vehicleaftermarket.skf.com/binaries/pub12/Images/0901d196802809de-Rolling-bearings---17000_1-EN_tcm_12-121486.pdf#page=135) · [Friction sensitivity in the mount model](../../analysis/README.md#test-how-bearing-friction-affects-a-weighted-polar-mount)

To estimate how much the assembled cord housings pull the carrier
around, repeat the two signed pulls at two measured chassis angles.
Keep the carrier at the same starting angle relative to gravity for
both tests, with the drum position and cord preload fixed. At each
chassis angle, average the two signed starting torques. Take the
magnitude of the change in that average per radian of chassis angle to
estimate the effective stiffness linking chassis and carrier. Record
both the midpoint and the starting-friction half-width. Repeat with
the other housing route at the same preload before changing the
damper. [Mount settings comparison](../../analysis/README.md#select-a-weighted-mount-setting-with-bearing-friction)

### Check cord load on a weighted pivot

Use this check if the back-strap fixture's drum carrier has its own
gravity-weighted pivot. Lock the strap input at a known level and leave
the weighted pivot free. Measure the chassis angle, the weighted carrier
angle and drum travel separately. Measure the radial distance from the
pivot to the perpendicular line of a small test force. At a 50 mm lever
arm, incremental masses of about 0.051 g, 0.102 g and 0.204 g apply
0.025, 0.050 and 0.100 mN·m. Use the actual force and lever-arm
measurements to calculate torque. Apply the load to the carrier, with
no change to the strap input or drum travel.

Repeat the 0.48 mm reversal in both directions at low, middle and high
levels. Ramp the test load over the same half-second as the reversal
with the torque directed against the indicated change. Apply the same
torque during the matched fixed-length control. Record the force or
test weight and lever arm for each pair. A fixed-length control can
look steady while the same torque hides a real reversal.
Report the settled movement and response time for both takes and
retain the four-second hold checks. In the model, all 444 reversals
remained visible with 0.025 mN·m of opposing torque. Test larger loads
to locate the assembled fixture's limit. [Weighted-pivot simulation](../../analysis/README.md#check-a-gravity-weighted-support-under-cord-load)

For automatic scoring, add a `PolarPivotLoad` LSL stream with
`carrier_projected_deg` and `applied_force_n`. The carrier angle is
measured in the same sensing plane as `support_projected_deg`. Set force
polarity so positive torque would raise the reported Polar angle.
The serial bridge's `--pivot-load` mode expects a fresh reply containing
`request_id,carrier_projected_deg,applied_force_n` within the request
window. Use `NA` if a channel is unavailable. Record this stream in the
same XDF as the support angle, drum and strap gauges, markers and Polar.

```powershell
uv run analysis/stream_combiner_gauges.py COM7 pivot-load-audit.csv --source-id pivot-load --pivot-load --hz 100 --max-roundtrip-ms 10
uv run analysis/check_pivot_load.py reversal.xdf back-polar.setup.json --travel-source-id back-gauges --angle-source-id bench-angle --load-source-id pivot-load --marker-source-id tilt-markers --radius-mm 15 --ratio 1.5 --clock-tolerance-s 0.005 --quiet-input-mm 0.02 --quiet-angle-deg 0.05 --min-tilt-deg 0.5 --step-tolerance-mm 0.05 --support-match-deg 0.15 --lever-arm-mm 50 --target-mnm 0.025 --load-tolerance-mnm 0.004 --fixed-support
```

Choose the port, lever arm and tolerances from the actual hardware.
The load tolerance applies to measured torque and to the difference
between the two load histories. Record one target load per scored XDF.
Use the paired `rise` or `fall` and `still` markers from the shallow
reversal check. Keep `--fixed-support` for a stationary chassis. Remove
it when repeating a measured tilt on both takes. Review qualified pairs,
hidden reversals and false controls, including measurements during each
four-second hold. [Load scoring details](../../analysis/README.md#score-a-loaded-reversal-and-its-fixed-length-control)

### Check sideways translation with fixed strap length

Place the whole assembled fixture on a horizontal slide that moves sideways
across the front-to-back axle. Drive the slide at 0.8 Hz with a sinusoidal
position profile. Start with about ±0.85 mm of travel from center, equivalent
to a peak acceleration of 0.0022 g, near the 95th percentile of the shorter
optical derivative estimate. Use ±5.8 mm for a separate 0.015 g stress test.
Measure the slide position with an external encoder and calculate the actual
translation amplitude and acceleration. Measure chassis and carrier angles
independently to check for unintended rotation of the slide.

Repeat the paired four-second holds and 0.48 mm reversals in both directions
at low, middle, and high strap positions. Start the adjustment and its
fixed-length control at the same measured slide phase. Record the encoder,
strap and drum gauges, angles, markers, and original Polar emission times on
the acquisition clock. Compare the raw Polar levels against the strap gauge.
Review false steps during the first second, the minimum retained step, and
the mean position error and 5th–95th percentile movement across each hold.
For the comparison with the simulation, a step must exceed or equal 0.24 mm
for at least 0.20 s and count as early only when confirmed within one second.
Inspect the rigid and free carrier configurations with the same slide profile.
[Translation replay](../../analysis/README.md#replay-measured-sideways-motion-through-the-weighted-pivot)

Repeat the sideways-motion test with a 0.025 and 0.050 mN·m cord-load ramp
using the [weighted pivot load check](#check-cord-load-on-a-weighted-pivot).
Match both the measured load and slide history between the reversal and its
control. Watch for false movement throughout all four seconds of the hold.
If the fixture accommodates different carrier geometries, compare actual
centers of mass near 25 and 50 mm below the pivot at equal moving mass.
Measure the assembled center of mass and confirm clearance through the full
stroke. Record the free oscillation after a small release to characterize
the damping in each mounting. Compare damping ratios near 0.20 and 0.50
at the longer offset if they can be obtained reproducibly. More damping
helped under the modeled load with the shorter optical window and reduced
timely responses under other motion conditions.
[Combined-motion simulation](../../analysis/README.md#combine-sideways-motion-and-opposing-cord-pull)

#### Record and score the slide encoder

Record an independent position encoder on the same LabRecorder clock as the
Polar feedback, strap travel, angles, and load. Use millimeters relative to
one fixed slide datum for both takes. The serial bridge expects replies of
the form `request_id,slide_mm` or `request_id,NA`. It publishes the
`PolarBenchSlide` stream with the single channel `slide_mm`.

```powershell
uv run analysis/stream_combiner_gauges.py COM8 slide-audit.csv --source-id bench-slide --slide-encoder --hz 100 --max-roundtrip-ms 10
uv run analysis/check_pivot_load.py reversal.xdf back-polar.setup.json --travel-source-id back-gauges --angle-source-id bench-angle --load-source-id pivot-load --marker-source-id tilt-markers --radius-mm 15 --ratio 1.5 --clock-tolerance-s 0.005 --quiet-input-mm 0.02 --quiet-angle-deg 0.05 --min-tilt-deg 0.5 --step-tolerance-mm 0.05 --support-match-deg 0.15 --lever-arm-mm 50 --target-mnm 0.050 --load-tolerance-mnm 0.004 --fixed-support --slide-source-id bench-slide --min-slide-excursion-mm 1.5 --slide-match-mm 0.15 --slide-max-gap-s 0.05
```

The example excursion is for the ±0.85 mm slide profile. Set the required
sweep, maximum sample gap, and matching tolerance using the stage and encoder
measurements. The report checks both trajectories around the marked change
and throughout the four-second hold. It reports late false movements and
small adjustments that arrive on time but fall below threshold by the end.
For the run with steady cord preload, set `--target-mnm 0`. Keep recording
the force so a change beyond the load tolerance can invalidate the pair.
[Scoring and generated examples](../../analysis/README.md#score-matched-sideways-motion-and-the-full-hold)

## Bench-test strap tension with a return spring

Use the [40 mm travel drum](#print-the-40-mm-travel-drum) on its fixed
horizontal shaft. The two opposing cord legs have the same 15 mm
pitch radius. Apply known tensile loads to the drive leg and attach a
return spring to the opposite leg so pulling the drive leg stretches
the spring. Keep both legs tangent and measure their actual pitch
radii under load. A simple force balance makes the angle follow
tension when the shaft stays fixed. Use an independent angle gauge
on the support and a displacement gauge on the moving leg.

The model's 0.6 N/mm spring at a 10 N middle load covers the 1–19 N
bench sequence within ±15 mm of neutral. Set the spring anchor with
the middle load installed and the drum near its center marks.
Before running the full load sequence, measure the installed spring's
motion and verify that the board, cord attachments and axle remain
rigid at the applied loads. Increase load on the stationary fixture
in stages while checking wrap and bearing drag. In the model a
two-degree support tilt alone changes the reading by 0.314 N.

Mark low, middle, and high in the existing Polar rotor-axis setup at
three independently applied loads. The modeled example uses 7.6,
10.0 and 12.4 N. Use the actual force from the test masses or
calibrated fixture gauge. Keep the Vernier separate from Polar's
setup. Use one scale through the hold and reversal sequence.

```powershell
uv run analysis/polar_voluntary_tracker.py --osc-acc-address /H10_ACC --osc-acc-rate 200 --short-packet-comparison --rotor-axis-setup --feedback-mapping polar_packet_short --output-hz 50 --record-raw-osc --csv tension-polar.csv
uv run analysis/check_polar_tension.py tension.xdf tension-polar.setup.json tension-loads.json --settle-s 0.5 --height-tolerance-n 0.10 --max-gap-s 0.10 --clock-tolerance-s 0.005
```

In the load file, `setup_loads_n` contains the three known setup
loads. Each `plateaus` entry contains `start_s`, `end_s`, and
`force_n` on the corrected LabRecorder clock. Set `check_reversal`
on the step destinations. Use at least four seconds for each hold
at 19, 18.8, 1, and 1.2 N. Then repeat at fixed load while applying
a measured two-degree rotation to the support. Use the rotation to
separate apparent force from real load change. Score the actual
applied loads and timing, including the control windows.

The scorer tests late height error, early-to-late drift, late movement,
and data gaps. A marked reversal additionally needs a signed settled
gain between 0.8 and 1.2 with both holds passing. Report nominal and
measured spring slope, dead travel in both directions, and actual
support motion before reusing the design. These are bench loads.
The wearer configuration and its independent Vernier reference
require their own instrumented recording.
[Modeled loads and transfer results](../../analysis/README.md#replay-recorded-strap-tension-through-a-polar-rotor)

### Check cable routing under low and high tension

Use the spring tension fixture on a fixed stand as the laboratory
comparison. If the support must move, compare it with the
[weighted pivot](#assemble-the-adjustable-weighted-pivot). Keep the
same spring, drum and known loads. Record the chassis angle,
carrier angle and applied load independently of the Polar.

At each of the 1 and 19 N levels, hold the drive load steady while
moving the cable housing between two marked routes. Repeat the same
housing motion while increasing the low load by 0.20 N or decreasing
the high load by 0.20 N. Follow each change with a four-second hold.
Use a common change marker and match the housing motion and support
tilt in both takes of each pair. The fixed-load take shows apparent
force. The change take shows whether a small real adjustment remains
visible.

Measure steady carrier-angle change at constant chassis angle to estimate
residual torque. Use the assembly's measured restoring stiffness, or
measure torque directly with a known lever arm. The modeled 50 mm
pivot has a 0.094 mN·m static budget at 19 N after reserving 0.018 N
for play. Measure the installed torque and report it alongside observed
delay, gain and held height. The equivalent 4.94 μm moment arm expresses
net torque from the cable path. Use the measured torque or carrier
angle to qualify the assembled routing. A cable that holds a steady
display can still hide a small load change at high tension.

Record both pairs in one XDF after a single calibration. Include a
baseline plateau immediately before each small change and mark its
destination as a reversal in the load file. Run the same
`check_polar_tension.py` command with those plateau timestamps.
Review the first second against the change marker using the raw
emissions. The known loads provide the calibration and bench
reference. The separately worn Vernier and airflow channels provide
references for the later wearer test.
[Recorded-motion stress test](../../analysis/README.md#check-tension-reversals-during-recorded-torso-motion)

### Record both ends of the tension cable

Put one calibrated tension gauge on the input side of the cable
and one on the drum side. Sample both in newtons during each
fresh serial request. The reader replies with
`request_id,input_force_n,drum_force_n`, using `NA` when a measurement
is missing. Start LabRecorder and select the new
`PolarBenchTension` outlet along with the emitted Polar stream.
The host timestamps the pair at the request-to-reply midpoint
and saves the round-trip audit.

```powershell
uv run analysis/stream_combiner_gauges.py COM7 tension-gauges.csv --source-id tension-gauges --tension-forces --hz 100 --max-roundtrip-ms 8
uv run analysis/check_polar_tension.py tension.xdf tension-polar.setup.json tension-loads.json --settle-s 0.5 --height-tolerance-n 0.10 --max-gap-s 0.10 --clock-tolerance-s 0.005 --gauge-source-id tension-gauges --gauge-max-gap-s 0.035
```

Set the port and polling limits to the actual fixture. Record
the straightest usable path as the first comparison, then repeat
the low and high reversals with the cable in the chosen curved path.
Apply matched route motion at a fixed upstream load to check for
false changes at the drum. The gauges are bench references.
The Polar readout keeps its fixed calibration from the known
setup loads.

In the existing load JSON, add `change_start_s` to a marked
reversal if the change onset was recorded on the common clock.
Place that marker between the prior hold's end and the destination
hold's start. Review the signed step and confirmation time at the
input, drum and Polar output. A change that reaches the drum and
is lost afterward calls for a different correction from one
already missing at the drum.
[Cable model and recording rehearsal](../../analysis/README.md#measure-force-on-both-sides-of-the-polar-cable)
