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
