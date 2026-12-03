# CSI rig fixture

3D-printed fixture that holds the two XIAO ESP32-S3 boards and their FPC antennas in the same geometry every session. It has no metal parts.

- Antennas face each other, **340 mm** face to face, centered **100 mm** above the table.
- Two L-shaped halves (`rx_half` = end **A**, `tx_half` = end **B**; either end can hold the receiver). Each is a tower with a foot plus half the rail. A dovetail and a printed pin join the halves into one rigid piece.
- Each board slides down into a vertical slot on the **back** of its tower, so the board and its cables stay behind the antenna plane and out of the link. The slot has rails with lips over the PCB's long edges and a ledge at the bottom.
- The rail top has three plain full-width lines: the hand-stop limits **25 mm in front of each antenna face**, and the **centre** at 170 mm (on the joint). Sweeps go between the two outer lines; the palm target is the centre line. It's symmetric, so either end can hold the receiver.
- Between the solid sections, the rail is two parallel bars braced by a zigzag of diagonal struts (a Warren truss). It's stiff but uses much less plastic. The rail stays solid at the A/B labels, at the zone lines and around the joint.
- Each foot is a plain plate behind its tower, as wide as the tower; the rail carries the front. Two thin tabs either side of the rail, next to the joint, take a strip of painter's tape to hold the rig to the table.

| File | What |
|---|---|
| `fixture.scad` | Parametric OpenSCAD source (spacing, antenna height, board/antenna size, tolerances) |
| `stl/rx_half.stl` | Receiver tower + rail 0–180 mm with dovetail tongue (202 × 110 × 118 mm) |
| `stl/tx_half.stl` | Transmitter tower + rail 170–340 mm with dovetail groove (192 × 110 × 118 mm) |
| `stl/pin.stl` | Joint locking pin (plain headless dowel) |
| `stl/fit_test.stl` | Fit test: USB cable clip on a short tower section, dovetail tongue and groove stubs, pin. Same parameters and orientation as the real parts (the board slot is already proven) |

## Print settings

Tuned for an Ender 3-class printer (220 × 220 mm bed). Each half fits the bed lying straight.

- PLA, 0.4 mm nozzle, 0.2 mm layers
- 3 walls, 4 top/bottom layers, 20–25 % infill
- **No supports.** Print every part as exported: the halves stand on their foot with the tower vertical, and the pin stands on one end.
- Use a 5 mm brim on the halves. The towers are tall and thin, and the brim stops the corners lifting.
- After changing any clearance, print `fit_test.stl` first, which takes a few minutes. Check that the USB cable snaps into the clip, the tongue slides down into the groove without wobble, and the pin pushes through both stubs. Then adjust the values in Tuning and re-export.
- For faster drafts on an Ender-3 V2, use 0.32 mm layers, 3 walls, 20 % cubic infill and 1500 mm/s² acceleration (500 mm/s² on outer walls). This is noticeably faster than 0.20 mm Standard, and the fit features are unaffected. Lightning infill was tried and the parts came out too weak.

### Creality Print 7.3 presets (Ender-3 V2)

`creality_print/` holds the user presets these parts were printed with:

| Preset | Where it goes | What it is |
|---|---|---|
| `0.32mm Draft @Creality Ender-3 V2 0.4 nozzle` | `process/` | The fast draft settings above, plus 0.2 mm elephant-foot compensation, seam at the back (away from the dovetail corners), precise outer wall, avoid crossing walls, reduce infill retraction, and slow down for curled perimeters |
| `Creality Ender-3 V2 0.4 nozzle - Fast` | `machine/` | Stock V2 with acceleration limits raised to 1500 mm/s² (sent in the G-code, so no firmware change) and a 0.2 mm slope-lift Z-hop |
| `eSUN PLA-Basic - Fast` | `filament/` | 225 °C first layer, 220 °C after, 10 mm³/s max flow |
| `eSUN PLA-Basic` | `filament/` | 0.20 mm Standard-quality PLA preset (215 °C, flow 0.98) |

To install, close Creality Print. Copy each file into `%APPDATA%\Creality\Creality Print\7.3\user\default\<process|machine|filament>\`, then restart Creality Print. Its "Import Configs" option also works.

Before printing at 1500 mm/s², check that the belts are tight and the roller nuts leave no wobble.

## Assembly

1. **Join the halves.** Lower the `tx_half` groove straight down onto the `rx_half` tongue. Push the pin through from either side until it's flush with both rail sides. It's a press fit and stays in.
2. **Boards.** Slide each bare XIAO down into the slot on the back of its tower from the open top. The component side faces out and the USB-C points down. It rests on the bottom ledge, and the USB-C plug goes in through the gap in the ledge. The BOOT/RESET buttons stay reachable because the lips stop 5 mm short of the bottom. Either board can go in either tower. Note in the session notes which end (A or B) held the receiver.
3. **Antennas.** Peel the backing and stick each FPC antenna into the shallow rectangle on the front (inner) face of its tower, centered on the engraved crosshair.
   - Both antennas must face each other in the same orientation every time. Don't re-stick them once placed.
4. **U.FL leads.** Run each lead straight up the front face and over the top of the tower to the board's U.FL connector, which sits at the board's top corner, just under the tower top.
   - Tape any slack flat to the **back** of the tower. Nothing should sit in front of the antenna face.
5. **USB cables.** Plug the USB-C in from below, snap the cable into the clip on the tower back, and let it curve out backwards between the two bars under the clip.
   - The receiver goes to the laptop. The transmitter goes to any USB charger or laptop port.
6. **Tape it down.** Put a strip of painter's tape across the rail over the tape tabs next to the joint and onto the table, so the rig can't slide between sessions.

## Using it

- **Hand height:** the link runs between the two antenna centers, 100 mm above the rail top, at the crosshair on each tower.
- **Gesture zone:** sweeps go nearly tower to tower but stop at the outer rail lines, 25 mm from each antenna (closer than ~1 cm detunes the flat antenna). The palm target is the centre line, which is also the most sensitive spot (widest part of the first Fresnel zone, ~10 cm radius). Keep the hand at antenna height.
  - Swipe crosses the line once.
  - Push moves along the line toward/away from one antenna. Use the same direction every session.
  - Circle is centered on the line.
- **Same placement every session.** Before the first session at a location, put tape marks on the table at the outer corners of the two feet, and note the location in the session notes.
- **Keep metal away.** Laptops, phones, power bricks and metal desk parts stay at least ~30 cm from the link. Keep them behind the towers, not beside the gesture zone.

## Tuning

Edit the parameters at the top of `fixture.scad`, then re-export the STLs:

```powershell
& "C:\Program Files\OpenSCAD\openscad.com" -o stl/rx_half.stl -D 'part=\"rx_half\"' fixture.scad
```

(Repeat for `tx_half` and `pin`. `part="assembly"` previews the whole rig.)

| Parameter | Default | Change if |
|---|---|---|
| `slot_clear` | 0.4 mm | Board binds in the slot → 0.5; rattles → 0.35. The board is 17.8 mm wide per Seeed's spec. On the Ender-3 V2, 0.3 was just too tight, 0.45 a bit loose, 0.4 with the snug ramp fits well |
| `snug_clear`, `snug_h` | 0.1, 6 mm | The side walls ramp in over the bottom 6 mm so the board wedges into place. Too hard to seat → 0.2 |
| `board_pcb` | 1.2 mm | Measure your board's PCB thickness (calipers) |
| `lip_w` | 0.8 mm | Board can fall out of the front → 1.0; lips hit parts on the board → 0.6 |
| `pin_d` | 5 mm | 4 mm was too weak. Plain dowel: a head kept snapping off and wasn't needed |
| `pin_clear` | 0.6 mm | Pin too tight/loose. With the 5 mm pin, 0.4 didn't fit at all. The hole is a teardrop so it doesn't sag |
| `flank_clear` | 0.5 mm | Gap on the slanted dovetail faces, which set the fit. 0.15 didn't fit; 0.3 and 0.4 fit but tight |
| `face_clear` | 0.3 mm | Gap at the flat tongue tip. 0.4 left a visible gap |
| `corner_r`, `mouth_cham`, `foot_relief` | 0.8, 0.6, 0.4 mm | Printed corners bulge and the first layers squish out, so the tongue's corners are rounded, the groove's mouth corners chamfered, and the bottom 0.4 mm of both relieved. Still binding at the corners → raise |
| `ant_l`, `ant_w` | 50 × 18 mm | **Estimated.** Measure your FPC antenna and set these |
| `board_top_z` | 116 mm | Board top edge; 2 mm under the tower top so the U.FL lead wraps over the top |
| `usb_cable_d` | 6.0 mm | Your cable is thicker/thinner at the clip (measure it). 5.0 too small, 6.5 a bit big |
| `usb_clip_z` | 40 mm | Height of the clip. 50 was too high for chunky USB plugs; higher gives the cable a gentler bend |
| `bar_w`, `strut_w` | 6, 3.5 mm | Rail truss bar and strut widths. Wider → stiffer, heavier |
| `spacing`, `antenna_h` | 340, 100 mm | Changing the rig geometry. Halves get longer past ~350 mm spacing, so check your bed |

Changing `spacing` or `antenna_h` changes the CSI, so recordings from different settings aren't directly comparable. Note the values in the session notes.
