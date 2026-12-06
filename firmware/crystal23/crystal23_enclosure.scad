
// =============================================================================
// CRYSTAL-23 APEX BENCH ENCLOSURE (Parametric OpenSCAD)
// Fits: M5Stack CoreS3 (54x54 mm) + 50x50 mm 4-Layer Crystal-23 VNA PCB Base
// Features: 0.6 mm Copper-Foil EMI Channels, Recessed ZIF DUT Pocket,
//           Magnetic Faraday DUT Lid (6x2 mm N52), M3 Heat-Set Insert Bosses
// =============================================================================

$fn = 48;

// -------- Render Selector: "all", "base", "dut_cover" --------
render_part = "all";

// -------- Core Dimensions (mm) --------
pcb_w          = 50.4;   // 50.0 mm PCB + 0.4 mm printer clearance
pcb_l          = 50.4;
core_w         = 54.6;   // M5Stack CoreS3 body + 0.6 mm clearance
core_l         = 54.6;
wall           = 2.4;    // Thermal-baffle wall thickness
floor_h        = 2.4;
pcb_standoff_h = 5.0;    // Clearance for bottom L4 components & LDO
cavity_h       = 22.0;   // Houses Crystal-23 PCB + CoreS3 seating lip

// -------- DUT Crystal Pocket Extension (Front RF Deck) --------
dut_ext_l      = 24.0;   // Front RF deck holding J1 Mill-Max ZIF & shield can
dut_pocket_w   = 26.0;
dut_pocket_l   = 18.0;
dut_pocket_d   = 11.0;

// -------- Copper EMI Foil Channel & Hardware --------
foil_ch_w      = 13.0;   // Fits 12.7 mm (1/2 in) 3M 1181 conductive copper tape
foil_ch_d      = 0.65;   // Recessed channel depth so foil sits flush
m3_insert_d    = 4.6;    // Standard M3x4 mm heat-set brass insert hole
m3_insert_dpt  = 5.5;
mag_d          = 6.2;    // 6.0 mm magnet + 0.2 mm press-fit tolerance
mag_h          = 2.2;    // 2.0 mm magnet depth

outer_w        = core_w + 2 * wall;
outer_l        = core_l + dut_ext_l + 2 * wall;
outer_h        = floor_h + cavity_h;
corner_r       = 3.5;

module rounded_box(w, l, h, r) {
    hull() {
        for (x = [r, w - r], y = [r, l - r]) {
            translate([x, y, 0]) cylinder(r = r, h = h);
        }
    }
}

module main_base() {
    difference() {
        // Outer monolithic shell
        rounded_box(outer_w, outer_l, outer_h, corner_r);

        // 1. M5Stack CoreS3 + PCB Main Bay (Rear Section)
        translate([wall, wall + dut_ext_l, floor_h + pcb_standoff_h])
            cube([core_w, core_l, cavity_h]);

        // 2. Recessed 50x50 mm Crystal-23 PCB Pocket
        translate([(outer_w - pcb_w) / 2, wall + dut_ext_l + (core_l - pcb_l) / 2, floor_h])
            cube([pcb_w, pcb_l, pcb_standoff_h + 1.0]);

        // 3. Front Shielded DUT Crystal Pocket (J1 ZIF & AD8302 Deck)
        translate([(outer_w - dut_pocket_w) / 2, wall + (dut_ext_l - dut_pocket_l) / 2, outer_h - dut_pocket_d])
            cube([dut_pocket_w, dut_pocket_l, dut_pocket_d + 1.0]);

        // 4. RF Feedthrough Tunnel (PCB Bay -> DUT Pocket)
        translate([(outer_w - 14.0) / 2, wall + dut_ext_l - 6.0, floor_h + pcb_standoff_h - 1.0])
            cube([14.0, 10.0, 7.0]);

        // 5. Internal Copper-Foil EMI Tape Channels (Floor + Perimeter Walls)
        // Floor EMI strip running from DUT pocket to PCB ground tab bridge
        translate([(outer_w - foil_ch_w) / 2, wall + 2.0, floor_h - foil_ch_d])
            cube([foil_ch_w, outer_l - 2 * wall - 4.0, foil_ch_d + 0.1]);
        // Left & right inner side-wall EMI channels in RF bay
        translate([wall - foil_ch_d, wall + 2.0, floor_h + 2.0])
            cube([foil_ch_d + 0.1, dut_ext_l + 18.0, foil_ch_w]);
        translate([outer_w - wall - 0.1, wall + 2.0, floor_h + 2.0])
            cube([foil_ch_d + 0.1, dut_ext_l + 18.0, foil_ch_w]);

        // 6. CoreS3 USB-C Cutout (Rear Wall, centered)
        translate([outer_w / 2 - 6.5, outer_l - wall - 1.0, floor_h + pcb_standoff_h + 4.0])
            cube([13.0, wall + 2.0, 8.0]);

        // 7. Grove Port A & Port B Side Cutouts (Right Wall)
        translate([outer_w - wall - 1.0, wall + dut_ext_l + 10.0, floor_h + pcb_standoff_h + 3.0])
            cube([wall + 2.0, 14.0, 9.0]); // Port A
        translate([outer_w - wall - 1.0, wall + dut_ext_l + 30.0, floor_h + pcb_standoff_h + 3.0])
            cube([wall + 2.0, 14.0, 9.0]); // Port B

        // 8. Left-Side SMA / RG-174 Coax & Sync Test-Port Grommet Slot
        translate([-1.0, wall + dut_ext_l / 2 - 4.0, floor_h + 6.0])
            cube([wall + 2.0, 8.0, 8.0]);

        // 9. Four 6x2 mm N52 Magnet Pockets on Front Deck Top Rim
        for (mx = [wall + 4.5, outer_w - wall - 4.5],
             my = [wall + 4.5, wall + dut_ext_l - 4.5]) {
            translate([mx, my, outer_h - mag_h])
                cylinder(d = mag_d, h = mag_h + 0.5);
        }
    }

    // 10. Four PCB Mounting Standoffs with M3 Heat-Set Insert Bosses
    pcb_x0 = (outer_w - pcb_w) / 2;
    pcb_y0 = wall + dut_ext_l + (core_l - pcb_l) / 2;
    for (bx = [pcb_x0 + 3.5, pcb_x0 + pcb_w - 3.5],
         by = [pcb_y0 + 3.5, pcb_y0 + pcb_l - 3.5]) {
        difference() {
            translate([bx, by, floor_h])
                cylinder(d = 7.6, h = pcb_standoff_h);
            translate([bx, by, floor_h + pcb_standoff_h - m3_insert_dpt])
                cylinder(d = m3_insert_d, h = m3_insert_dpt + 0.5);
        }
    }
}

module magnetic_dut_faraday_cover() {
    cover_w = outer_w;
    cover_l = dut_ext_l + wall;
    cover_h = 5.0;

    difference() {
        union() {
            rounded_box(cover_w, cover_l, cover_h, corner_r);
            // Finger grip ridge on top
            translate([cover_w / 2 - 10.0, cover_l / 2 - 2.0, cover_h])
                cube([20.0, 4.0, 1.8]);
        }
        // Underside Copper-Foil Faraday Liner Recess (bonds to rim foil)
        translate([wall + 7.5, wall + 1.5, -0.1])
            cube([cover_w - 2 * (wall + 7.5), cover_l - 2 * wall - 1.0, foil_ch_d + 0.2]);

        // Matching 4x 6x2 mm N52 Magnet Pockets on Underside
        for (mx = [wall + 4.5, cover_w - wall - 4.5],
             my = [wall + 4.5, wall + dut_ext_l - 4.5]) {
            translate([mx, my, -0.1])
                cylinder(d = mag_d, h = mag_h + 0.2);
        }
    }
}

if (render_part == "base") {
    main_base();
} else if (render_part == "dut_cover") {
    magnetic_dut_faraday_cover();
} else {
    main_base();
    translate([outer_w + 10.0, 0, 0])
        magnetic_dut_faraday_cover();
}

