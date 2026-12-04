// Bench fixture. All dimensions in millimeters.
// Generate one printable part at a time with -D 'part="backplate"' (etc.).
part = "assembly";
travel_mm = 0;
pitch_radius_mm = 15;
cord_diameter_mm = 1;
bearing_pocket_mm = 16.15;

$fn = 96;
overlap = 0.02;
backer_thickness = 8;
rear_clearance = 12;
drum_width = 18;
bearing_width = 5;
carrier_gap = 4;
carrier_thickness = 5;
carrier_bolt_x = 12;
root_radius = pitch_radius_mm - cord_diameter_mm / 2;
flange_radius = root_radius + 3;
anchor_x = 2.4;
anchor_y = sqrt(root_radius * root_radius - anchor_x * anchor_x);
drum_z = backer_thickness + rear_clearance;
carrier_z = drum_z + drum_width + carrier_gap;
rotation_degrees = -travel_mm * 180 / (PI * pitch_radius_mm);

assert(root_radius > carrier_bolt_x + 2, "Allow wall thickness outside the M3 holes.");
assert(flange_radius < 38, "Keep the drum inside the backplate hardware.");
assert(90 - asin(anchor_x / root_radius) - abs(rotation_degrees) >= 45,
       "Keep both cords wrapped while testing.");

module rounded_plate(width, height, thickness, radius) {
    linear_extrude(thickness)
        offset(r = radius)
            square([width - 2 * radius, height - 2 * radius], center = true);
}

module bore(diameter, thickness) {
    translate([0, 0, -overlap])
        cylinder(d = diameter, h = thickness + 2 * overlap);
}

module backplate() {
    difference() {
        rounded_plate(112, 96, backer_thickness, 4);
        bore(5.4, backer_thickness);
        for (x = [-47, 47], y = [-40, 40])
            translate([x, y, 0]) bore(4.5, backer_thickness);
    }
}

module drum() {
    difference() {
        union() {
            cylinder(r = root_radius, h = drum_width);
            cylinder(r = flange_radius, h = 1);
            translate([0, 0, 1]) cylinder(r1 = flange_radius, r2 = root_radius, h = 3);
            // Taper the flanges so horizontal shelves do not overhang either groove.
            for (start = [6, 14])
                translate([0, 0, start]) cylinder(r1 = root_radius, r2 = flange_radius, h = 3);
            translate([0, 0, 9]) cylinder(r1 = flange_radius, r2 = root_radius, h = 3);
            translate([0, 0, 17]) cylinder(r = flange_radius, h = 1);
        }
        bore(10, drum_width);
        translate([0, 0, -overlap])
            cylinder(d = bearing_pocket_mm, h = bearing_width + overlap);
        translate([0, 0, bearing_width - overlap])
            cylinder(r1 = 6.8, r2 = 5, h = 1.8 + overlap);
        translate([0, 0, drum_width - bearing_width])
            cylinder(d = bearing_pocket_mm, h = bearing_width + overlap);
        for (x = [-carrier_bolt_x, carrier_bolt_x])
            translate([x, 0, 0]) bore(3.4, drum_width);
        // The two cord ends enter from opposite faces and reach separate grooves.
        translate([anchor_x, anchor_y, -overlap])
            cylinder(d = 2, h = 5.4 + overlap);
        translate([-anchor_x, anchor_y, 12.5])
            cylinder(d = 2, h = 5.5 + overlap);
    }
}

module carrier() {
    difference() {
        rounded_plate(84, 55, carrier_thickness, 4);
        bore(14, carrier_thickness);
        for (x = [-carrier_bolt_x, carrier_bolt_x]) {
            translate([x, 0, 0]) bore(3.4, carrier_thickness);
            translate([x, 0, carrier_thickness - 1.65])
                cylinder(d1 = 3.4, d2 = 6.8, h = 1.65 + overlap);
        }
        for (x = [-24, 24], y = [-22, 22])
            translate([x - 6, y - 2.5, -overlap])
                cube([12, 5, carrier_thickness + 2 * overlap]);
    }
}

module inner_spacer() {
    length = drum_width - 2 * bearing_width;
    difference() {
        cylinder(d = 7.2, h = length);
        bore(5.3, length);
    }
}

module moving_parts() {
    rotate([0, 0, rotation_degrees]) {
        color("goldenrod") translate([0, 0, drum_z]) drum();
        color("teal") translate([0, 0, carrier_z]) carrier();
    }
}

module assembly() {
    color("slategray") backplate();
    moving_parts();
    color("lightgray") translate([0, 0, -5])
        cylinder(d = 5, h = carrier_z + 9);
}

if (part == "backplate") backplate();
else if (part == "drum") drum();
else if (part == "carrier") carrier();
else if (part == "inner_spacer") inner_spacer();
else if (part == "assembly") assembly();
else assert(false, "Unknown part.");
