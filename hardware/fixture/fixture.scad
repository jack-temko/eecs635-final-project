// EECS 635 Wi-Fi CSI gesture rig fixture
// Two Seeed XIAO ESP32-S3 boards with flexible FPC antennas facing each other.
//
// Coordinates: X runs along the tx-rx line. The RX antenna face is at x = 0 and
// the TX antenna face at x = spacing. Y is across the rail (+y is the side the
// U.FL leads wrap around). Z is up from the table.
//
// Parts (set `part`, or use -D part="\"rx_half\"" on the command line):
//   assembly : both halves + pin in place (preview only)
//   rx_half  : receiver tower + rail up to the joint, with the dovetail tongue
//   tx_half  : transmitter tower + rail from the joint, with the dovetail groove
//   pin      : locking pin for the joint
// All parts print in the orientation they are modelled in (no supports).
// No metal anywhere: everything is printed, press-fit or adhesive.

part = "assembly"; // [assembly, rx_half, tx_half, pin, fit_test]

/* [Geometry] */
spacing    = 340;   // antenna face to antenna face (mm)
antenna_h  = 100;   // antenna centre height above the table (mm)

tower_t    = 6;     // tower plate thickness
tower_w    = 60;    // tower width (across the rail)
tower_h    = 118;   // tower height

foot_back  = 22;    // foot extends this far behind the antenna face
foot_w     = tower_w; // foot width (the rail carries the front)
foot_t     = 6;     // foot plate thickness

rail_w     = 30;    // rail width
rail_t     = 10;    // rail thickness

rib_t      = 3;     // gusset thickness
rib_top    = 100;   // gusset height on the tower

/* [Antenna (estimated; measure yours)] */
ant_l      = 50;    // FPC antenna length (horizontal on the plate)
ant_w      = 18;    // FPC antenna width (vertical on the plate)
ant_recess = 0.6;   // depth of the locating recess

/* [XIAO ESP32-S3 board] */
board_l     = 21.0;  // along the USB axis (USB-C points down)
board_w     = 17.8;  // Seeed: 21 x 17.8 mm (STEP model: 20.95 x 17.78)
board_pcb   = 1.2;  // PCB thickness (measure; the slot adds slot_clear)
board_top_z = 116;  // board's top (U.FL) edge, just under the tower top so the
                    // antenna lead can wrap over the top
// Vertical slide-in slot: two rails with lips over the PCB's long edges; the
// board slides down from the open top and rests on a ledge at the USB end.
slot_clear  = 0.4;  // added to slot width (per side) and depth (0.3 too tight, 0.45 a bit loose)
snug_clear  = 0.1;  // side clearance at the very bottom: the walls ramp in over
snug_h      = 6;    // the bottom snug_h mm so the board wedges into place
lip_w       = 0.8;  // how far the lips overlap the PCB edge
lip_t       = 1.2;  // lip thickness
rail_wall   = 2;    // rail side wall thickness
ledge_t     = 2;    // bottom ledge the board rests on
lip_skip    = 5;    // no lips over the bottom 5 mm (BOOT/RESET buttons)
usb_cut_w   = 13;   // opening in the ledge for the USB-C plug
side_gap    = 5;    // rails stop this far below the board top (U.FL lead exit;
                    // the U.FL is on -y on the RX tower and +y on the TX tower,
                    // i.e. on the left of each antenna seen from the gesture zone)

/* [USB cable] */
usb_cable_d = 6.0;  // cable diameter at the clip (5.0 too small, 6.5 a bit big)
usb_clip_z  = 40;   // bottom of the clip ring (50 was too high for chunky USB plugs)
usb_clip_h  = 8;
usb_morph_h = 8;    // ring blends into two parallel bars over this height

/* [Joint] */
joint_x     = spacing / 2;
tongue_len  = 10;
tongue_neck = 12;
tongue_end  = 18;
flank_clear = 0.5;  // slanted dovetail faces, per side (0.4 still tight)
face_clear  = 0.3;  // flat tongue tip vs groove back (0.4 left a visible gap)
corner_r    = 0.8;  // tongue corner rounding (printed corners bulge)
mouth_cham  = 0.6;  // chamfer on the groove's two mouth corners
foot_relief = 0.4;  // elephant-foot relief on the bottom of tongue and groove
pin_d       = 5;    // 4 was too weak
pin_clear   = 0.6;  // hole = pin_d + pin_clear (5 mm pin at 0.4 didn't fit); teardrop hole

/* [Markings] */
zone_w     = 150;   // gesture zone length, centred between the antennas so
zone_start = (spacing - zone_w) / 2;   // either end can be the receiver
zone_end   = (spacing + zone_w) / 2;   // (95-245 mm from A)
engrave    = 0.6;   // engraving depth
font       = "Liberation Sans:style=Bold";

/* [Feet] */
tape_tab_l   = 15;   // thin tabs either side of the rail, near the middle of the
tape_tab_t   = 1.6;  // bridge, for a strip of painter's tape across the rail
tape_tab_w   = 20;

/* [Rail truss] */
bar_w    = 6;       // the rail is two parallel bars this wide...
strut_w  = 3.5;     // ...braced by a zigzag of diagonal struts
truss_r  = 1.5;     // window corner rounding

$fn = 48;
eps = 0.01;

// ---------------------------------------------------------------- derived
slot_y    = board_w / 2 + slot_clear;             // half-width of the slot
slot_d    = board_pcb + slot_clear;               // slot depth under the lips
board_z0  = board_top_z - board_l;                // board bottom (on the ledge)
frame_h   = slot_d + lip_t;                       // rails' height off tower back
rail_y    = slot_y + rail_wall;                   // half-width over the rails
cable_x   = -tower_t - board_pcb - 1.6;           // USB-C centre line (approx)

// ============================================================ tower (local)
// Built for the RX end: antenna face at x = 0 facing +x, tower behind it.
// The TX tower is this mirrored about x = spacing / 2.

module rib() {
    rotate([90, 0, 0])
        linear_extrude(rib_t, center = true)
            polygon([[-tower_t + eps, foot_t - eps], [-foot_back, foot_t - eps],
                     [-tower_t + eps, rib_top]]);
}

// Vertical slide-in slot on the back of the tower. Constant cross-section up
// the tower (prints cleanly upright); a 45-degree ramp under the ledge so it
// doesn't start in mid-air. Board: component side out, USB-C down.
module board_slot() {
    zb = board_z0 - ledge_t;  // bottom of the ledge
    difference() {
        union() {
            translate([-tower_t - frame_h, -rail_y, zb])
                cube([frame_h + eps, 2 * rail_y, board_top_z - zb]);
            rotate([90, 0, 0])
                linear_extrude(2 * rail_y, center = true)
                    polygon([[-tower_t + eps, zb - frame_h], [-tower_t + eps, zb + eps],
                             [-tower_t - frame_h, zb + eps]]);
        }
        // the slot itself (PCB slides here, under the lips)
        translate([-tower_t - slot_d, -slot_y, board_z0])
            cube([slot_d + eps, 2 * slot_y, board_l + 1]);
        // open front between the lips
        translate([-tower_t - frame_h - 1, -(board_w / 2 - lip_w), board_z0])
            cube([frame_h + 1 - slot_d + eps, board_w - 2 * lip_w, board_l + 1]);
        // no lips over the bottom lip_skip mm (BOOT/RESET buttons)
        translate([-tower_t - frame_h - 1, -slot_y, board_z0])
            cube([frame_h + 1 - slot_d + eps, 2 * slot_y, lip_skip]);
        // USB-C opening through the ledge and ramp
        translate([-tower_t - frame_h - 1, -usb_cut_w / 2, zb - frame_h - 1])
            cube([frame_h + 1 + eps, usb_cut_w, frame_h + ledge_t + 1 + eps]);
        // both rails stop below the board top so the U.FL lead can leave sideways
        for (s = [-1, 1])
            translate([-tower_t - frame_h - 1,
                       s > 0 ? board_w / 2 - lip_w - eps : -rail_y - 1,
                       board_top_z - side_gap])
                cube([frame_h + 1 + eps, rail_y - board_w / 2 + lip_w + 1, side_gap + 1]);
    }
    // side walls ramp in over the bottom snug_h mm so the board wedges into
    // place (the slope widens downward, so it prints without overhang)
    for (s = [-1, 1])
        translate([-tower_t - slot_d - eps, 0, 0])
            rotate([90, 0, 90])
                linear_extrude(slot_d + 2 * eps)
                    polygon([[s * slot_y, board_z0 - eps],
                             [s * (board_w / 2 + snug_clear), board_z0 - eps],
                             [s * slot_y, board_z0 + snug_h]]);
}

// Cable clip high on the tower back: a snap-in ring that blends down into two
// parallel bars standing on the foot, so the cable can curve out backwards
// between the bars with a gentle bend. Nothing overhangs more than ~35 deg.
module usb_clip(cz = usb_clip_z) {
    ri = usb_cable_d / 2 + 0.2;
    ro = ri + 1.6;
    bt = ro - ri;                       // bar thickness
    z0 = foot_t - eps;
    zm = cz - usb_morph_h;              // top of the plain bars
    xb = cable_x - ro;                  // back end of the bars
    difference() {
        union() {
            // ring + stem to the tower back
            translate([cable_x, 0, cz]) cylinder(r = ro, h = usb_clip_h);
            translate([cable_x, -ro + 0.5, cz])
                cube([-tower_t - cable_x + eps, 2 * ro - 1, usb_clip_h]);
            for (s = [-1, 1]) {
                // plain bar from the foot up
                translate([xb, s > 0 ? ri : -ro, z0])
                    cube([-tower_t - xb + eps, bt, zm - z0 + eps]);
                // morph: bar -> this side's half of the ring and stem
                hull() {
                    translate([xb, s > 0 ? ri : -ro, zm])
                        cube([-tower_t - xb + eps, bt, eps]);
                    intersection() {
                        translate([cable_x, 0, cz - eps]) cylinder(r = ro, h = eps);
                        translate([xb - 1, s > 0 ? 0 : -ro - 1, cz - 1])
                            cube([-tower_t - xb + 2, ro + 1, 2]);
                    }
                    translate([cable_x, s > 0 ? 0 : -ro + 0.5, cz - eps])
                        cube([-tower_t - cable_x + eps, ro - 0.5, eps]);
                }
            }
        }
        // cable bore through the ring and the morph, and the gap between the bars
        translate([cable_x, 0, zm - eps]) cylinder(r = ri, h = cz + usb_clip_h - zm + 1);
        translate([xb - 1, -ri, z0 - 1]) cube([cable_x - xb + 1, 2 * ri, zm - z0 + 1]);
        // snap-in opening facing away from the tower
        translate([cable_x - ro - 1, -0.375 * usb_cable_d, z0 - 1])
            cube([ro + 1, 0.75 * usb_cable_d, cz + usb_clip_h + 2]);
    }
}

module tower_solid() {
    translate([-tower_t, -tower_w / 2, 0]) cube([tower_t, tower_w, tower_h]);
    translate([-foot_back, -foot_w / 2, 0]) cube([foot_back, foot_w, foot_t]);
    for (s = [-1, 1]) translate([0, s * (tower_w / 2 - rib_t / 2), 0]) rib();
    board_slot();
    usb_clip();
}

module tower_cuts() {
    // antenna locating recess on the front face
    translate([-ant_recess, -ant_l / 2 - 0.5, antenna_h - ant_w / 2 - 0.5])
        cube([ant_recess + 1, ant_l + 1, ant_w + 1]);
    // crosshair marks for the antenna centre (stop short of the edges)
    translate([-engrave, -0.4, antenna_h + ant_w / 2]) cube([engrave + 1, 0.8, tower_h]);
    for (s = [-1, 1])
        translate([-engrave, s > 0 ? ant_l / 2 + 0.5 : -tower_w / 2 + 3, antenna_h - 0.4])
            cube([engrave + 1, tower_w / 2 - 3 - ant_l / 2 - 0.5, 0.8]);
    // cable groove across the foot behind the tower
    translate([-foot_back - 1, -(usb_cable_d + 0.5) / 2, foot_t - 2.5])
        cube([foot_back - tower_t + 1 + eps, usb_cable_d + 0.5, 3]);
}

module tower_rx() { difference() { tower_solid(); tower_cuts(); } }
module tower_tx() { translate([spacing, 0, 0]) mirror([1, 0, 0]) tower_rx(); }

// ================================================================== joint
// Printed corners bulge (seam blobs, overshoot) and the first layers squish out
// (elephant foot), so: the tongue's corners are rounded, the groove's mouth
// corners are chamfered, and both have a relief over the bottom foot_relief mm.
module tongue_3d() {
    translate([0, 0, foot_relief])
        linear_extrude(rail_t - foot_relief) tongue_round_2d();
    linear_extrude(foot_relief + eps) offset(delta = -foot_relief) tongue_round_2d();
}

module tongue_round_2d() {
    offset(r = corner_r) offset(delta = -corner_r) tongue_2d();
}

module groove_cut_3d() {
    translate([0, 0, -1]) linear_extrude(rail_t + 2) groove_2d(0);
    translate([0, 0, -1]) linear_extrude(1 + foot_relief) groove_2d(foot_relief);
}

// Groove = tongue grown by flank_clear on the slanted faces but only
// face_clear at the flat tip, plus small chamfers at the two mouth corners.
module groove_2d(extra) {
    intersection() {
        tongue_2d(flank_clear + extra);
        translate([joint_x - 50, -50]) square([50 + tongue_len + face_clear + extra, 100]);
    }
    hw = function(x) tongue_neck / 2
                     + (tongue_end - tongue_neck) / 2 * (x - joint_x + 1) / (tongue_len + 1);
    for (s = [-1, 1])
        polygon([[joint_x - 1, 0],
                 [joint_x - 1, s * (hw(joint_x) + flank_clear + extra + mouth_cham)],
                 [joint_x + mouth_cham, s * (hw(joint_x + mouth_cham) + flank_clear + extra)],
                 [joint_x + mouth_cham, 0]]);
}

module tongue_2d(grow = 0) {
    offset(delta = grow)
        polygon([[joint_x - 1, -tongue_neck / 2], [joint_x + tongue_len, -tongue_end / 2],
                 [joint_x + tongue_len, tongue_end / 2], [joint_x - 1, tongue_neck / 2]]);
}

// Teardrop profile: round with a 45-degree pointed roof, so the horizontal hole
// prints without a sagging bridge that would make it undersized.
module teardrop_2d(d) {
    hull() {
        circle(d = d);
        rotate(45) square(d / 2);
    }
}

module pin_hole() {
    translate([joint_x + tongue_len / 2, 0, rail_t / 2])
        rotate([90, 0, 0])
            linear_extrude(rail_w + 2, center = true) teardrop_2d(pin_d + pin_clear);
}

// ================================================================ markings
module markings() {
    // three full-width lines, no numbers: the two limits of the gesture zone
    // and its centre
    for (x = [zone_start, (zone_start + zone_end) / 2, zone_end])
        translate([x - 0.6, -rail_w / 2 - 1, rail_t - engrave])
            cube([1.2, rail_w + 2, engrave + 1]);
    // end labels on the rail, in front of each tower (either board can be RX or TX)
    for (e = [[label_x, "A"], [spacing - label_x, "B"]])
        translate([e[0], 0, rail_t - engrave])
            linear_extrude(engrave + 1)
                text(e[1], size = 8, font = font, halign = "center", valign = "center");
    // open the rail into a truss between the solid sections
    translate([0, 0, -1]) linear_extrude(rail_t + 2) truss_windows_2d();
}

// ==================================================================== truss
// The rail is solid at the A/B labels, the zone lines, and around the joint;
// in between it is two parallel bars braced by a zigzag (Warren truss) of
// diagonal struts. Walls are vertical, so it prints without support.
label_x     = 18;
// symmetric about the centre; solid at the labels, zone lines and joint
truss_spans = [[label_x + 12, zone_start - 10],
               [zone_start + 10, joint_x - 20],
               [joint_x + 20, zone_end - 10],
               [zone_end + 10, spacing - label_x - 12]];

module truss_windows_2d() {
    yi = rail_w / 2 - bar_w;            // inner edge of the bars
    for (sp = truss_spans) {
        a = sp[0];
        b = sp[1];
        n = max(2, round((b - a) / (2 * yi + 2)));
        offset(r = truss_r) offset(delta = -truss_r)
            difference() {
                translate([a, -yi]) square([b - a, 2 * yi]);
                for (i = [0 : n - 1])
                    hull() {
                        translate([a + i * (b - a) / n, (i % 2 ? 1 : -1) * yi])
                            circle(d = strut_w);
                        translate([a + (i + 1) * (b - a) / n, (i % 2 ? -1 : 1) * yi])
                            circle(d = strut_w);
                    }
            }
    }
}

// Pair of thin tape tabs either side of the rail, starting at x0.
module tape_tabs(x0) {
    for (s = [-1, 1])
        mirror([0, s > 0 ? 0 : 1, 0])
            linear_extrude(tape_tab_t)
                hull() {
                    translate([x0, rail_w / 2 - 1]) square([tape_tab_w, 1]);
                    for (x = [x0 + 4, x0 + tape_tab_w - 4])
                        translate([x, rail_w / 2 + tape_tab_l - 4]) circle(r = 4);
                }
}

// =================================================================== halves
module rx_half() {
    difference() {
        union() {
            tower_rx();
            translate([0, -rail_w / 2, 0]) cube([joint_x, rail_w, rail_t]);
            tongue_3d();
            tape_tabs(joint_x - 4 - tape_tab_w);
        }
        markings();
        pin_hole();
    }
}

module tx_half() {
    difference() {
        union() {
            tower_tx();
            translate([joint_x, -rail_w / 2, 0]) cube([spacing - joint_x, rail_w, rail_t]);
            tape_tabs(joint_x + tongue_len + 2);
        }
        groove_cut_3d();
        markings();
        pin_hole();
    }
}

module pin() {
    // plain headless dowel, printed standing up, flush with both rail sides;
    // chamfered both ends so it starts into the hole from either side
    c = 0.8;
    cylinder(d1 = pin_d - 2 * c, d2 = pin_d, h = c);
    translate([0, 0, c - eps]) cylinder(d = pin_d, h = rail_w - 2 * c + 2 * eps);
    translate([0, 0, rail_w - c]) cylinder(d1 = pin_d, d2 = pin_d - 2 * c, h = c);
}

// ================================================================== output
// ================================================================ fit test
// Only the parts that have to fit, using the same parameters and print
// orientation as the real halves (~10 g instead of ~150 g):
//   - a short tower section with the USB cable clip
//   - a rail stub with the dovetail tongue (RX side) and one with the groove
//     (TX side), both with the pin hole
//   - the pin
module fit_coupon() {
    // board slot already fits, so only the cable clip (shortened: 6 mm of bars)
    cz = foot_t + usb_morph_h + 6;
    hw = usb_cable_d / 2 + 5;
    translate([-tower_t, -hw, 0]) cube([tower_t, 2 * hw, cz + usb_clip_h + 2]);
    translate([-16, -hw, 0]) cube([22, 2 * hw, foot_t]);
    usb_clip(cz);
}

module tongue_stub(len = 15) {
    difference() {
        union() {
            translate([joint_x - len, -rail_w / 2, 0]) cube([len, rail_w, rail_t]);
            tongue_3d();
        }
        pin_hole();
    }
}

module groove_stub(len = 20) {
    difference() {
        translate([joint_x, -rail_w / 2, 0]) cube([len, rail_w, rail_t]);
        groove_cut_3d();
        pin_hole();
    }
}

module fit_test() {
    fit_coupon();
    translate([-joint_x, 30, 0]) tongue_stub();
    translate([-joint_x - 5, 65, 0]) groove_stub();
    translate([0, 93, 0]) pin();
}

// ================================================================== output
if (part == "rx_half") rx_half();
else if (part == "tx_half") tx_half();
else if (part == "pin") pin();
else if (part == "fit_test") fit_test();
else {
    color("SteelBlue") rx_half();
    color("Orange") tx_half();
    // pin inserted from the +y side (preview only, round)
    color("Gray")
        translate([joint_x + tongue_len / 2, rail_w / 2, rail_t / 2])
            rotate([90, 0, 0]) pin();
}
