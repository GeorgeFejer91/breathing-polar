// Two capstans convert raw tape travel before the existing averaging pulley.
// The mount, bearings, cord preload and stage travel are measured on the bench.
part = "assembly";
ratio = 3;
chest_fraction = 0.25;
tape = "chest";
chest_mm = 0;
waist_mm = 0;
probe_z_offset_mm = 0;
bearing_pocket_mm = 11.15;

$fn = 120;
input_radius = 72;
input_root = input_radius - 0.5;
rim = input_root + 2;
height = 25;
board_gap = 10;
input_z = 5;
output_z = 15;
flange = 2;
stagger = 160;
input_limit = 110;
left_x = -11;
right_x = 11;
eps = 0.02;
chest_weight = 4 * chest_fraction;
waist_weight = 4 * (1 - chest_fraction);

function output_radius(weight) = input_radius * weight / (2 * ratio);
function output_tip(raw, weight) = -raw * weight / (2 * ratio);
function twist(raw) = raw * 180 / (PI * input_radius);
function minimum_wrap(raw) = 180 - abs(twist(raw));
function input_lead(raw) = 125 + raw;
function output_lead(raw, weight, vertical_offset) =
    vertical_offset + rim + 15 + output_tip(raw, weight);

assert(ratio == 2 || ratio == 3 || ratio == 4, "Choose preset 2, 3 or 4.");
assert(chest_fraction == 0.25 || chest_fraction == 0.5, "Choose quarter or equal chest weighting.");
assert(tape == "chest" || tape == "waist", "Choose chest or waist.");
assert(abs(chest_mm) <= input_limit && abs(waist_mm) <= input_limit,
       "The reducers are modeled for 220 mm of input travel.");
assert(abs((output_tip(chest_mm, chest_weight) + output_tip(waist_mm, waist_weight)) / 2) <= 20,
       "Keep the averaging carriage within its existing 40 mm travel.");
assert(stagger > 2 * rim, "Separate the large input rims by their full diameter.");
assert(output_radius(min(chest_weight, waist_weight)) - 0.5 - 1.1 > bearing_pocket_mm / 2 + 1,
       "Leave at least 1 mm of material between the output exit and bearing pocket.");

module reducer(weight) {
    root = output_radius(weight) - 0.5;
    difference() {
        rotate_extrude()
            polygon([
                [0, 0], [rim, 0], [rim, 1], [input_root, 3],
                [input_root, 7], [rim, 9], [rim, 10],
                [root + flange, 10], [root + flange, 11], [root, 13],
                [root, 17], [root + flange, 19], [root + flange, height],
                [0, height]
            ]);
        translate([0, 0, -eps]) cylinder(d = 7.2, h = height + 2 * eps);
        for (z = [-eps, height - 5])
            translate([0, 0, z]) cylinder(d = bearing_pocket_mm, h = 5 + eps);
        for (angle = [30:60:330])
            rotate([0, 0, angle]) translate([64, 0, -eps])
                cylinder(d = 10, h = height + 2 * eps, $fn = 36);
        // Feed the input knot from the back and the output knot from the front.
        translate([input_root, 0, -eps]) cylinder(d = 2.2, h = input_z + 0.8 + eps, $fn = 32);
        translate([-root, 0, output_z - 0.8]) cylinder(d = 2.2, h = height - output_z + 0.8 + eps, $fn = 32);
    }
}

module arc(radius, z, degrees, from_angle, probe) {
    rotate([0, 0, from_angle])
        rotate_extrude(angle = degrees, $fn = 180)
            translate([radius, z]) circle(r = probe, $fn = 10);
}

module downward(x, z, length, probe) {
    translate([x, eps, z]) rotate([90, 0, 0])
        cylinder(r = probe, h = length + eps, $fn = 10);
}

module cords(weight, raw, output_length, probe, z_offset = 0) {
    out = output_radius(weight);
    angle = twist(raw);
    color("royalblue") {
        arc(input_radius, input_z + z_offset, 180 - angle, angle, probe);
        downward(-input_radius, input_z + z_offset, input_lead(raw), probe);
    }
    color("firebrick") {
        arc(out, output_z + z_offset, 180 + angle, 0, probe);
        downward(out, output_z + z_offset, output_length, probe);
    }
}

module chest_pose() {
    translate([left_x - output_radius(chest_weight), stagger + rim + 85, board_gap])
        children();
}

module waist_pose() {
    translate([right_x + output_radius(waist_weight), rim + 85, board_gap])
        mirror([1, 0, 0]) children();
}

module reducer_assembly() {
    color("teal") chest_pose() rotate([0, 0, twist(chest_mm)]) reducer(chest_weight);
    color("goldenrod") waist_pose() rotate([0, 0, twist(waist_mm)]) reducer(waist_weight);
}

module cord_assembly(probe, z_offset = 0) {
    chest_pose() cords(chest_weight, chest_mm, output_lead(chest_mm, chest_weight, stagger), probe, z_offset);
    waist_pose() cords(waist_weight, waist_mm, output_lead(waist_mm, waist_weight, 0), probe, z_offset);
}

if (part == "drum") reducer(tape == "chest" ? chest_weight : waist_weight);
else if (part == "assembly") {
    reducer_assembly();
    cord_assembly(0.5);
}
else if (part == "clearance") {
    intersection() {
        reducer_assembly();
        // The small probe avoids counting intended groove-root contact.
        cord_assembly(0.44, probe_z_offset_mm);
    }
    // Keep an empty-intersection STL export valid.
    translate([1000, 0, 0]) cube(1);
}
else if (part == "report")
    echo(chest_output_pitch_mm = output_radius(chest_weight),
         waist_output_pitch_mm = output_radius(waist_weight),
         chest_axle_x_mm = left_x - output_radius(chest_weight),
         waist_axle_x_mm = right_x + output_radius(waist_weight),
         stage_a_mm = output_tip(chest_mm, chest_weight),
         stage_b_mm = output_tip(waist_mm, waist_weight),
         carriage_mm = (output_tip(chest_mm, chest_weight) + output_tip(waist_mm, waist_weight)) / 2,
         minimum_wrap_deg = min(minimum_wrap(chest_mm), minimum_wrap(waist_mm)),
         output_plane_mm = board_gap + output_z,
         output_spacing_mm = right_x - left_x,
         rim_gap_mm = stagger - 2 * rim,
         input_z_mm = board_gap + input_z,
         chest_input_length_mm = input_lead(chest_mm) + input_radius * (180 - twist(chest_mm)) * PI / 180,
         waist_input_length_mm = input_lead(waist_mm) + input_radius * (180 - twist(waist_mm)) * PI / 180,
         chest_output_length_mm = output_lead(chest_mm, chest_weight, stagger) + output_radius(chest_weight) * (180 + twist(chest_mm)) * PI / 180,
         waist_output_length_mm = output_lead(waist_mm, waist_weight, 0) + output_radius(waist_weight) * (180 + twist(waist_mm)) * PI / 180);
else assert(false, "Unknown reducer part.");
