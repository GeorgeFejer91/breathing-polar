// Bench fixture. All dimensions in millimeters.
// Generate one printable part at a time with -D 'part="backplate"' (etc.).
part = "assembly";
travel_mm = 0;
pitch_radius_mm = 15;
cord_diameter_mm = 1;
bearing_pocket_mm = 16.15;
probe_z_offset_mm = 0;
support_deg = 0;
ballast_y_mm = -95;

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
wide_anchor_angle = 135;
minimum_wrap = 45;
wide_travel_limit_mm = 20;
rear_groove_z = 5;
front_groove_z = 13;
drum_z = backer_thickness + rear_clearance;
carrier_z = drum_z + drum_width + carrier_gap;
rotation_degrees = -travel_mm * 180 / (PI * pitch_radius_mm);
weighted = part == "weighted_yoke" || part == "weighted_bridge" || part == "weighted_assembly" ||
           part == "weighted_cord_clearance" || part == "weighted_parts_clearance" || part == "weighted_report";
wide = weighted || part == "wide_drum" || part == "wide_assembly" ||
       part == "wide_routing" || part == "wide_clearance" || part == "wide_report";
neutral_wrap = wide ? wide_anchor_angle : 90 - asin(anchor_x / root_radius);

assert(root_radius > carrier_bolt_x + 2, "Allow wall thickness outside the M3 holes.");
assert(flange_radius < 38, "Keep the drum inside the backplate hardware.");
assert(neutral_wrap - abs(rotation_degrees) >= minimum_wrap,
       "Keep both cords wrapped while testing.");
assert(!wide || abs(travel_mm) <= wide_travel_limit_mm,
       "The wide assembly is specified for 40 mm total travel.");
assert(!wide || (cord_diameter_mm > 0 && cord_diameter_mm <= 1),
       "The wide cord exits have been sized for 1 mm cord.");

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

module wide_anchor_holes() {
    point = root_radius * [cos(wide_anchor_angle), sin(wide_anchor_angle)];
    translate([point[0], point[1], -overlap])
        cylinder(d = 2.2, h = rear_groove_z + 0.8 + overlap);
    translate([-point[0], point[1], front_groove_z - 0.8])
        cylinder(d = 2.2, h = drum_width - front_groove_z + 0.8 + overlap);
}

module drum(wide_anchors = false) {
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
        if (wide_anchors) wide_anchor_holes();
        else {
            translate([anchor_x, anchor_y, -overlap])
                cylinder(d = 2, h = 5.4 + overlap);
            translate([-anchor_x, anchor_y, 12.5])
                cylinder(d = 2, h = 5.5 + overlap);
        }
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

module moving_parts(wide_anchors = false) {
    rotate([0, 0, rotation_degrees]) {
        color("goldenrod") translate([0, 0, drum_z]) drum(wide_anchors);
        color("teal") translate([0, 0, carrier_z]) carrier();
    }
}

module cord(wrap, z, radius, lead_mm = 65) {
    rotate_extrude(angle = wrap, $fn = 120)
        translate([pitch_radius_mm, z]) circle(r = radius, $fn = 12);
    translate([pitch_radius_mm, 0.02, z]) rotate([90, 0, 0])
        cylinder(r = radius, h = lead_mm, $fn = 12);
}

module wide_cords(radius, z_offset = 0, lead_mm = 65) {
    color("royalblue") cord(wide_anchor_angle + rotation_degrees,
                            drum_z + rear_groove_z + z_offset, radius, lead_mm);
    color("firebrick") mirror([1, 0, 0])
        cord(wide_anchor_angle - rotation_degrees,
             drum_z + front_groove_z + z_offset, radius, lead_mm);
}

module axle() {
    color("lightgray") translate([0, 0, -5])
        cylinder(d = 5, h = carrier_z + 9);
}

module assembly(wide_anchors = false) {
    color("slategray") backplate();
    moving_parts(wide_anchors);
    axle();
    if (wide_anchors) wide_cords(cord_diameter_mm / 2);
}

module wide_clearance() {
    // Undersize the probe by 0.05 mm radially so designed contact is not reported as rub.
    intersection() {
        wide_cords(cord_diameter_mm * 0.45, probe_z_offset_mm);
        union() {
            backplate();
            moving_parts(true);
            axle();
            rotate([0, 0, rotation_degrees])
                for (x = [-carrier_bolt_x, carrier_bolt_x])
                    translate([x, 0, drum_z - 5]) cylinder(d = 7, h = 5);
        }
    }
    // An isolated cube makes zero-intersection exports valid STL files.
    translate([1000, 0, 0]) cube(1);
}

pivot_gap = 7;
pivot_hub_height = 14;
pivot_bridge_gap = 16;
pivot_bridge_thickness = 6;
pivot_fastener_x = 24;
ballast_slot = [-132, -34];
guide_y = -58;
guide_depth = 12;
guide_back = guide_y - guide_depth / 2;
guide_lead_mm = -guide_back;
yoke_z = backer_thickness + pivot_gap;
bridge_z = yoke_z + pivot_hub_height + pivot_bridge_gap;
rotor_offset_z = bridge_z + pivot_bridge_thickness + rear_clearance - drum_z;

assert(!weighted || abs(support_deg) <= 12, "Use the checked support swing of +/-12 degrees.");
assert(!weighted || (ballast_y_mm >= ballast_slot[0] && ballast_y_mm <= ballast_slot[1]),
       "Keep the ballast screw within the yoke slot.");
assert(!weighted || abs(pitch_radius_mm - 15) < overlap,
       "The weighted bridge is checked with the 15 mm winding radius.");

module weighted_yoke() {
    difference() {
        union() {
            cylinder(d = 25, h = pivot_hub_height);
            for (x = [-pivot_fastener_x, pivot_fastener_x]) {
                hull() {
                    cylinder(d = 17, h = 8);
                    translate([x, 0, 0]) cylinder(d = 12, h = 8);
                }
                translate([x, 0, 0]) cylinder(d = 12, h = pivot_hub_height);
            }
            hull() {
                cylinder(d = 22, h = 8);
                translate([0, ballast_slot[0], 0]) cylinder(d = 18, h = 8);
            }
        }
        bore(9, pivot_hub_height);
        bore(bearing_pocket_mm, bearing_width);
        translate([0, 0, pivot_hub_height - bearing_width])
            bore(bearing_pocket_mm, bearing_width);
        for (x = [-pivot_fastener_x, pivot_fastener_x])
            translate([x, 0, 0]) bore(4.4, pivot_hub_height);
        hull()
            for (y = ballast_slot) translate([0, y, 0]) bore(4.5, 8);
    }
}

function guide_z(groove) = pivot_bridge_thickness + rear_clearance + groove;

module weighted_guide(x, z) {
    difference() {
        translate([x - 5, guide_back, 0]) cube([10, guide_depth, z + 5]);
        translate([x, guide_back - overlap, z]) rotate([-90, 0, 0])
            cylinder(d = 2.4, h = guide_depth + 2 * overlap);
        translate([x, guide_back - overlap, z]) rotate([-90, 0, 0])
            cylinder(d = 5.3, h = 5 + overlap);
    }
}

module weighted_bridge() {
    difference() {
        union() {
            translate([-pivot_fastener_x - 6, -8, 0]) cube([60, 16, pivot_bridge_thickness]);
            for (x = [-pivot_fastener_x, pivot_fastener_x])
                translate([x - 5, guide_back, 0]) cube([10, -guide_back, pivot_bridge_thickness]);
            translate([-pivot_fastener_x, guide_back, 0])
                cube([2 * pivot_fastener_x, guide_depth, pivot_bridge_thickness]);
            weighted_guide(pitch_radius_mm, guide_z(rear_groove_z));
            weighted_guide(-pitch_radius_mm, guide_z(front_groove_z));
        }
        bore(5.4, pivot_bridge_thickness);
        for (x = [-pivot_fastener_x, pivot_fastener_x])
            translate([x, 0, 0]) bore(4.4, pivot_bridge_thickness);
    }
}

module weighted_support() {
    color("mediumseagreen") translate([0, 0, yoke_z]) weighted_yoke();
    color("seagreen") translate([0, 0, bridge_z]) weighted_bridge();
    color("silver") for (x = [-pivot_fastener_x, pivot_fastener_x])
        translate([x, 0, yoke_z + pivot_hub_height]) cylinder(d = 7, h = pivot_bridge_gap);
    color("gray") translate([0, ballast_y_mm, yoke_z + 8]) cylinder(d = 24, h = 12);
}

module weighted_rotor() {
    translate([0, 0, rotor_offset_z]) {
        moving_parts(true);
        rotate([0, 0, rotation_degrees])
            for (x = [-carrier_bolt_x, carrier_bolt_x])
                translate([x, 0, drum_z - 5]) cylinder(d = 7, h = 5);
    }
}

module weighted_cables(radius, z_offset = 0) {
    translate([0, 0, rotor_offset_z]) wide_cords(radius, z_offset, guide_lead_mm);
}

module weighted_assembly() {
    color("slategray") backplate();
    translate([0, 0, -4]) cylinder(d = 5, h = yoke_z + pivot_hub_height + 12);
    rotate([0, 0, support_deg]) {
        weighted_support();
        weighted_rotor();
        weighted_cables(cord_diameter_mm / 2);
        color("silver") translate([0, 0, bridge_z - 4])
            cylinder(d = 5, h = rotor_offset_z + carrier_z + 9 - bridge_z + 4);
    }
}

module weighted_clearance(check_cord) {
    if (check_cord) {
        intersection() {
            weighted_cables(cord_diameter_mm * 0.45, probe_z_offset_mm);
            union() { weighted_support(); weighted_rotor(); }
        }
    } else {
        intersection() { weighted_support(); weighted_rotor(); }
        intersection() { backplate(); rotate([0, 0, support_deg]) weighted_support(); }
    }
    translate([1000, 0, 0]) cube(1);
}

if (part == "backplate") backplate();
else if (part == "drum") drum();
else if (part == "carrier") carrier();
else if (part == "inner_spacer") inner_spacer();
else if (part == "assembly") assembly();
else if (part == "wide_drum") drum(true);
else if (part == "wide_assembly") assembly(true);
else if (part == "wide_routing") {
    color("goldenrod") translate([0, 0, drum_z])
        rotate([0, 0, rotation_degrees]) drum(true);
    wide_cords(cord_diameter_mm / 2);
}
else if (part == "wide_clearance") wide_clearance();
else if (part == "weighted_yoke") weighted_yoke();
else if (part == "weighted_bridge") weighted_bridge();
else if (part == "weighted_assembly") weighted_assembly();
else if (part == "weighted_cord_clearance") weighted_clearance(true);
else if (part == "weighted_parts_clearance") weighted_clearance(false);
else if (part == "weighted_report")
    echo(support_deg = support_deg,
         rotor_world_deg = support_deg + rotation_degrees,
         rear_guide_z_mm = bridge_z + guide_z(rear_groove_z),
         front_guide_z_mm = bridge_z + guide_z(front_groove_z),
         yoke_hub_height_mm = pivot_hub_height,
         pivot_inner_spacer_mm = pivot_hub_height - 2 * bearing_width,
         axle_fastener_gap_mm = bridge_z - 4 - (yoke_z + pivot_hub_height + 8),
         ballast_y_mm = ballast_y_mm);
else if (part == "wide_report")
    echo(travel_mm = travel_mm,
         rear_wrap_degrees = wide_anchor_angle + rotation_degrees,
         front_wrap_degrees = wide_anchor_angle - rotation_degrees,
         minimum_wrap_degrees = minimum_wrap,
         drive_tangent_x_mm = pitch_radius_mm,
         drive_plane_mm = drum_z + rear_groove_z);
else assert(false, "Unknown part.");
