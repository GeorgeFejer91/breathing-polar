// Moving pulley for the two-input Polar H10 bench. Dimensions in millimeters.
part = "assembly";
input_a_mm = 0;
input_b_mm = 0;
probe_z_offset_mm = 0;
bearing_pocket_mm = 16.15;

$fn = 72;
overlap = 0.02;
rail_length = 100;
rail_height = 8;
block_top = 13;
block_length = 45.8;
base_height = 5;
boss_height = 7;
sheave_height = 6;
sheave_bottom = block_top + boss_height + 2;
cord_z = sheave_bottom + sheave_height / 2;
eye_z = cord_z - block_top;
pitch_radius = 11;
root_radius = 10.5;
flange_radius = 12.5;
stage_gap = 70;
position_mm = (input_a_mm + input_b_mm) / 2;

assert(abs(position_mm) <= 20, "The carriage is specified for 40 mm of motion.");
assert(abs(position_mm) + block_length / 2 < rail_length / 2,
       "The guide block must remain on the rail.");
assert(stage_gap - max(input_a_mm, input_b_mm) + position_mm > 0,
       "Keep both input ends above their pulley tangencies.");

module axial_bore(diameter, height) {
    translate([0, 0, -overlap]) cylinder(d = diameter, h = height + 2 * overlap);
}

module vertical_bore(diameter, length) {
    rotate([90, 0, 0]) cylinder(d = diameter, h = length, center = true, $fn = 24);
}

module carriage() {
    difference() {
        union() {
            translate([-17, -27, 0]) cube([34, 54, base_height]);
            cylinder(d = 13, h = boss_height);
            for (end = [-1, 1])
                translate([-4.5, end * 23.5 - 3.5, 0]) cube([9, 7, eye_z + 3]);
        }
        axial_bore(4.4, boss_height);
        // M4 nut captive under the axle. Its back face sits inside the carriage.
        translate([0, 0, -overlap]) rotate([0, 0, 30])
            cylinder(d = 7.2 / cos(30), h = 3.4 + overlap, $fn = 6);
        for (x = [-10, 10], y = [-10, 10]) {
            translate([x, y, 0]) axial_bore(3.4, base_height);
            translate([x, y, base_height - 2.5]) cylinder(d = 6.4, h = 2.5 + overlap);
        }
        for (end = [-1, 1])
            translate([0, end * 23.5, eye_z]) vertical_bore(2.4, 7 + 2 * overlap);
    }
}

module sheave() {
    difference() {
        union() {
            cylinder(r = root_radius, h = sheave_height);
            cylinder(r = flange_radius, h = 0.6);
            translate([0, 0, 0.6]) cylinder(r1 = flange_radius, r2 = root_radius, h = 1.4);
            translate([0, 0, 4]) cylinder(r1 = root_radius, r2 = flange_radius, h = 1.4);
            translate([0, 0, 5.4]) cylinder(r = flange_radius, h = 0.6);
        }
        axial_bore(9.4, sheave_height);
        translate([0, 0, -overlap]) cylinder(d = bearing_pocket_mm, h = 5 + overlap);
    }
}

module guide() {
    color("dimgray") translate([-6, -rail_length / 2, 0]) cube([12, rail_length, rail_height]);
    color("silver") translate([-13.5, -position_mm - block_length / 2, rail_height])
        cube([27, block_length, block_top - rail_height]);
}

module printed_parts() {
    color("teal") translate([0, -position_mm, block_top]) carriage();
    color("goldenrod") translate([0, -position_mm, sheave_bottom]) sheave();
}

module straight_input(x, length, radius, z_offset) {
    translate([x, -position_mm - overlap, cord_z + z_offset]) rotate([-90, 0, 0])
        cylinder(r = radius, h = length + overlap, $fn = 12);
}

module input_cord(radius, z_offset = 0) {
    color("royalblue") {
        translate([0, -position_mm, 0]) rotate([0, 0, 180])
            rotate_extrude(angle = 180, $fn = 120)
                translate([pitch_radius, cord_z + z_offset]) circle(r = radius, $fn = 12);
        straight_input(-pitch_radius, stage_gap - input_a_mm + position_mm, radius, z_offset);
        straight_input(pitch_radius, stage_gap - input_b_mm + position_mm, radius, z_offset);
    }
}

module output_cord(radius, z_offset = 0) {
    for (end = [-1, 1])
        color("firebrick") translate([0, -position_mm + end * 51, cord_z + z_offset])
            rotate([90, 0, 0]) cylinder(r = radius, h = 60, center = true, $fn = 12);
}

module clearance() {
    intersection() {
        union() {
            // Avoid counting the designed contact between groove root and cord.
            input_cord(0.45, probe_z_offset_mm);
            output_cord(0.45, probe_z_offset_mm);
        }
        union() {
            guide();
            printed_parts();
        }
    }
    translate([1000, 0, 0]) cube(1);
}

if (part == "carriage") carriage();
else if (part == "sheave") sheave();
else if (part == "assembly") {
    guide();
    printed_parts();
    input_cord(0.5);
    output_cord(0.5);
}
else if (part == "clearance") clearance();
else if (part == "report")
    echo(position_mm = position_mm,
         left_straight_mm = stage_gap - input_a_mm + position_mm,
         right_straight_mm = stage_gap - input_b_mm + position_mm,
         lead_spacing_mm = 2 * pitch_radius,
         plane_mm = cord_z,
         rail_reserve_mm = rail_length / 2 - block_length / 2 - abs(position_mm));
else assert(false, "Unknown combiner part.");
