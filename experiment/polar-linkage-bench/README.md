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
also gives a candidate for the two-input rig. For a 25% chest and 75%
waist mixture with a fourfold overall reduction, feed the equal-average
pulley with one-eighth of the measured chest excursion at stage A and
three-eighths of the waist excursion at stage B. A 16 mm chest-only or
waist-only excursion would give 1 mm or 3 mm at the carriage. Measure A
and B after those reductions and check both rises and falls. With the
same motion, compare the effects of completed 100 and 360 ms packets
when they are available. Record the full travel, including whether the
physical neutral leaves room for high and low breaths.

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
0.125 mm nominal carriage movement. The independent gauge and the H10
report how much of that movement actually reaches the feedback.
