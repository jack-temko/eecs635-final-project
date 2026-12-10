# Wi-Fi CSI Gesture Recognition — Project Log

Running record of problems, solutions, design decisions and results, for the final report.
Newest entries go at the bottom of each section. Dates are when the work was done.

## System overview

| Part | What it is |
|---|---|
| Hardware | Seeed XIAO ESP32-S3 + external flexible PCB antenna (U.FL); phone hotspot as the Wi-Fi access point |
| Firmware | `firmware/` — ESP-IDF 5.3 via PlatformIO. Joins the hotspot, pings the gateway at 100 Hz, captures CSI of every reply from the AP, streams it over native USB |
| CSI format | L-LTF only: 64 subcarriers × (imag, real) int8 = 128 bytes/packet; 52 data subcarriers after dropping DC/guard nulls |
| Host tools | `tools/csi_live.py` (live view), `tools/record_session.py` (guided labeled recording), `tools/analyze_session.py` (feasibility analysis), `tools/experiments/augment.py` (augmentation experiment) |

**Why a single board works:** CSI is measured on frames the ESP *receives*. Pinging the gateway makes the phone send ~100 replies/s, so the ESP gets a steady stream of frames from a fixed transmitter without a second device. CSI is filtered to the AP's MAC so other networks' traffic is ignored.

## Problems and solutions

| # | Date | Problem | Cause | Solution | Outcome |
|---|---|---|---|---|---|
| 1 | 2026-11-24 | First PlatformIO build hung ~15 min | Package download stalled (`tool-mconf`, connections stuck in CLOSE_WAIT) | Killed and restarted the build | Toolchain installed normally on retry |
| 2 | 2026-11-24 | Build error: "whitespace character in project paths" | ESP-IDF's CMake build doesn't support spaces in paths (`EECS 635 - Embedded Machine Learning`) | Temporary `subst P:` drive, then renamed folder to `EECS635-Embedded-Machine-Learning` | Builds from normal path |
| 3 | 2026-11-24 | `MACSTR` undefined | Moved to `esp_mac.h` in ESP-IDF 5.x | Added include | — |
| 4 | 2026-11-24 | Upload failed: "No serial data received" after esptool's stub started | XIAO uses the S3's native USB-Serial/JTAG; on Windows it drops out when the flasher stub reconfigures the link | `upload_speed = 115200` and `upload_flags = --no-stub` in `platformio.ini` | Reliable uploads (~10 s for 780 KB) |
| 5 | 2026-11-24 | Only ~40 of 100 CSI frames/s reached the PC; firmware reported drops | Default console writes to USB-Serial/JTAG by polling a 64-byte FIFO, too slow for ~30 KB/s of text | Installed the USB-Serial/JTAG driver with a 16 KB TX buffer and routed stdout through it; CSI callback only copies to a queue, a separate task formats/prints | Full 100 pkt/s, no drops |
| 6 | 2026-11-24 | Board silently kept reconnecting | Hotspot was off; disconnect reason wasn't logged | Firmware logs the disconnect reason (201 = network not found, 15/204 = wrong password) | Problem obvious from the log |
| 7 | 2026-11-24 | Live plot window wouldn't open | This Python install has no Tk, so matplotlib fell back to a non-GUI backend | Installed PyQt6, forced `QtAgg` backend | Works |
| 8 | 2026-11-24 | Couldn't rename the project folder ("access denied") | A leftover `tail -f` log watcher held `build.log` open | Killed the stale process | Lesson: stop log watchers before moving folders |
| 9 | 2026-11-24 | ~0.16% of recorded rows corrupted (54 / 34.6k) | Occasional garbled/merged lines on the serial link | Parsers validate field count and exact payload length (256 hex chars) and skip bad rows | Negligible data loss |
| 10 | 2026-11-24 | Recording prompts used beeps the user couldn't hear; reaction times after the cue ranged 0.16–2.15 s | Audio-only cue, user watching a terminal | Rewrote the recorder as a full-screen color-coded GUI (yellow = get ready, green = go, gray = rest) with live data-rate/RSSI health, per-trial motion check, redo (R) and pause (P) | Classroom session: median reaction 0.41 s, 0 redos needed |
| 11 | 2026-11-24 | Gesture windows misaligned with the actual gesture | Windows cut at the cue, not at the movement | Per-trial onset detection: threshold = trial's own quiet median + 4·MAD (≥1.4× median), first run above it ≥0.15 s. No model needed | 3-gesture accuracy 75% → 88% in classroom session |
| 12 | 2026-11-24 | A fixed motion threshold doesn't hold across a session | Baseline motion level drifts (0.04–0.08 within one session), busy rooms raise it | Label-free stream detector with adaptive floor (rolling 20th percentile over 10 s, trigger at 1.6×) | 88–100% of gestures caught; ~27% of events are non-gesture motion (arm resets, people nearby) |
| 13 | 2026-11-24 | Overall amplitude jumps between packets | Receiver automatic gain control | Normalize each packet by its mean amplitude across subcarriers | Keeps spectral shape, removes gain jumps |
| 14 | 2026-11-24 | Models trained on one session drop to ~50–58% (3 gestures) on another | Different room, distance (unrecorded vs 34 cm), timing quality, hand placement. Changes the static multipath pattern the features see | **Open.** Tried physics-motivated augmentation (see Experiments) — did not help with this little data. Next: fixed rig + more sessions, baseline-relative inputs, calibration | Open |
| 15 | 2026-11-24 | Background-motion augmentation hurt accuracy by 15–20 points | Background pool included "rest" periods, which contain the arm returning from the last gesture, so gesture-like motion was pasted into every class | Restricted pool to empty-room periods, reduced scale to 0.3–1.0× | Still hurt (−5 to −14 points); left out of the default |
| 17 | 2026-11-24 | Every tool hard-coded the 128-byte, 52-subcarrier L-LTF layout, so 40 MHz or HT-LTF packets would be dropped or misread | Packet layout was duplicated in four scripts | One shared decoder, `tools/csi_format.py`, keyed on payload length (128 / 256 / 384 bytes) using the 802.11 subcarrier layout; it returns subcarriers in frequency order. Sessions that mix packet types keep the most common one. L-LTF layout verified on recorded data: all 12 dropped slots are exactly 0 | Re-analysis of both sessions matches within noise (classroom still 88% / 94%). The HT-LTF layouts are still untested on hardware |
| 18 | 2026-11-24 | Both 40 MHz firmware builds failed with "internal compiler error: Segmentation fault" in an ESP-IDF LCD driver file | The compiler crashed (not our code), most likely from memory pressure while an analysis ran at the same time | Retried each build on its own with nothing else running | Both built cleanly: a one-off crash, not a code problem |
| 19 | 2026-11-24 | Apartment session (music-v1, phone hotspot): detection failed (AUC 0.33), still trials flagged as motion 10/16, and only 50 pkt/s instead of 100 | Motion in rests (0.07–0.10) was as high as during gestures and ~2× the empty-room baseline (0.05) for the whole gesture part, so something other than the gestures kept moving the link. RSSI was −17 dBm at a check just before recording and −53 dBm during it, so the phone's position likely changed. The halved rate suggests phone power saving | Phone was fixed on the table, and quiet-period motion showed no correlation with the phone's packet rate or timing gaps (r ≈ 0). The noise was high exactly while gesturing (60–400 s) and quiet in the baseline and at the end, with an RSSI step at ~410 s: body/hand position. The recorder itself told the user to hold the hand at the swipe's start point, which is on the line, during every rest, so a hovering hand disturbed the link between reps. Fix (gesture set `music-v2`): every gesture starts and ends with the hands in the lap (animation includes reach-in and drop-back, windows +1 s), rests are always hands-in-lap, and the recorder warns after 3 rests in a row that are >2× the empty-room baseline (`rest_ratio` logged per trial). Still to verify with a new session; the halved packet rate is unexplained | Fix in, untested |
| 20 | 2026-11-24 | Packet rate with the Samsung hotspot slid from ~90 to ~50 and then 13–30 pkt/s over a few minutes, even with power saving off and the phone plugged in | **Our firmware, not just the phone:** ESP-IDF's `esp_ping` sends one ping, *waits for the reply*, then waits out the interval, so the rate is capped at 1 / reply time. When the phone's replies slow to 20–70 ms, the rate collapses. Board-side sequence numbers showed 0% loss between board and laptop, which ruled out the USB link | Replaced `esp_ping` with a fire-and-forget raw ICMP sender on a fixed 100 Hz clock (replies drained and discarded; CSI is measured on each reply as it arrives) | Rate held at 75–80 pkt/s for 90 s+ instead of collapsing. The rest is replies the phone drops. A wave test also confirmed the hand registers at 4–10× the still level |
| 22 | 2026-11-24 | Motion level spiked with nobody moving | A desk fan was running near the setup | Fan off. Recording checklist: no fans, AC or heater vents near the rig | Fixed |
| 21 | 2026-11-24 | USB output caps at ~100 CSI lines/s (~30 KB/s of hex text) | Found via sequence numbers: in the classroom session the board received ~320 matching frames/s from the hotspot but only 100/s reached the laptop. The extra frames are the hotspot's other traffic, which the CSI engine sees before MAC filtering | Fine at 100 Hz L-LTF, but 40 MHz lines are 3× longer and would cap at ~35/s. Fix: compact binary framing (or base64) instead of hex text, and/or forward only the transmitter's packets | Open; needed before 40 MHz tests |
| 16 | 2026-11-24 | Held-hand (static presence) signal weaker in busy classroom | Rest-period drift is almost as large as the held-hand change (6.5× vs 6.0× baseline noise); hand placement differed between holds | Open — needs marked hand position on a rig | Open |
| 23 | 2026-11-24 | Recorder crashed mid-session ("ClearCommError failed") when the USB link dropped; the session was lost | Serial exceptions killed the reader thread; the UI kept running with no data | Reader re-opens the port every second until the board is back; recorder auto-pauses after 2 s with no data; status bar shows "USB DISCONNECTED"; trials.csv now logs packet rate per trial | Tested with a simulated drop: reconnects and keeps counting |
| 24 | 2026-11-24 | Only 27 of 80 pkt/s reached the laptop with HT-LTF packets (lines ~560 chars), plus ~5% garbled "CSCSI" lines | Not the phone or the board: sequence numbers showed the board received 80/s. pyserial's `readline()` makes one OS call per byte, so the reader (sharing the GIL with the Qt animation) fell behind and the board's USB buffer overflowed | Chunked reads (`read(in_waiting)` + split on newlines) in the recorder and live view | 84 pkt/s delivered. Likely also behind part of #20's slide and #21's ~100 lines/s ceiling |
| 25 | 2026-11-24 | RSSI jumped from −45…−53 to −29 dBm and gestures barely registered (1.0–1.5× still) | Turning off the Samsung hotspot's "power saving" also raised its transmit power; the strong direct path drowns the hand's reflections | Hotspot power saving back on (rate now holds thanks to #24); target RSSI −40…−55 dBm, shown as a band in the live view | RSSI −44, rate 84 pkt/s |
| 26 | 2026-11-24 | HT-LTF firmware: gesture contrast 1.2× vs 4.8× from the L-LTF of the same packets | On the ESP32-S3 the 20 MHz HT-LTF is reported at about half the magnitude (int8 ~7 vs ~14), so quantization noise dominates the normalized amplitude | `csi_format.amplitudes()` uses the L-LTF of 256-byte packets by default (`field="ht"` for the HT-LTF); firmware still records both | Short check session: gesture/still 5.4×, detection AUC 1.0 |

## Design decisions

| Decision | Why |
|---|---|
| ESP-IDF instead of Arduino framework | Direct control of the CSI config and Wi-Fi driver (`CONFIG_ESP_WIFI_CSI_ENABLED`), USB driver, power-save off |
| L-LTF only (not HT-LTF) by default | Present on every frame type; 128 bytes/packet keeps the serial link well within budget; matches all recordings so far |
| Optional 40 MHz / HT-LTF capture (`tx_40mhz` + `rx_40mhz`, `rx_hotspot_htltf`; 2026-11-24) | 40 MHz doubles the bandwidth (path-delay resolution ~15 m → ~7.5 m, more frequency diversity) and gives 114 usable subcarriers vs 52. Kept as separate PlatformIO environments so 20 vs 40 MHz is a clean comparison. Secondary channel chosen automatically to stay in-band (ch 11 → below). Costs: overlaps more neighboring networks, 3× the serial data (~80 KB/s). Phone hotspots almost always use 20 MHz on 2.4 GHz, so the phone can only test HT-LTF at 20 MHz (56 subcarriers) |
| Wi-Fi power save disabled | Power save makes the radio sleep and drop frames, breaking the 100 Hz sample rate |
| Text lines with hex payload over serial | Easy to parse and debug, robust to resync after corruption; ~30 KB/s is fine for USB |
| Amplitude only (no phase) | ESP32 phase has per-packet random offsets (CFO/timing); amplitude is usable as-is. Phase sanitization is a possible later improvement |
| Phone–antenna distance ~34 cm | Classroom session at 34 cm gave 3.3× gesture/still motion vs 1.8× in the first session; stronger hand effect relative to the room |
| Recordings kept in the git repo (`data/<person>/<session>/`) | Easiest way for the team to share data; ~10 MB per session (~4 MB compressed in git). Move to Git LFS or a shared drive past ~30 sessions. `data/** -diff` in `.gitattributes` avoids huge text diffs |
| Switch from phone hotspot to a second ESP32-S3 as transmitter (2026-11-24) | Phone changes data rate, TX power and antenna selection on its own, and its ping replies have OS timing jitter; each of those shifts CSI between sessions (suspected contributor to the cross-session drop, #14). An ESP32 transmitter gives a fixed rate, power, channel and PHY mode, no network to join or drop, and a self-contained rig for demo day. Phone mode kept as `rx_hotspot` for comparison |
| ESP-NOW broadcast, 100 Hz, channel 11, HT20 MCS0, 13 dBm | Connectionless (no pairing), any number of receivers can listen. 100 Hz keeps recordings comparable with the phone sessions and the tools' window sizes. MCS0 is the most robust rate and is an 802.11n frame, so HT-LTF CSI is available later |
| Transmitter puts a sequence number in every packet | Receiver logs the transmitter's counter as `seq`: gaps measure packet loss exactly, and recordings from several receivers can later be aligned packet-by-packet without synchronized clocks |
| Receiver locks onto the first transmitter carrying our magic marker | No MAC addresses to configure per board; another team's rig on the same channel is ignored once locked. The locked MAC is printed |
| One firmware codebase, three PlatformIO environments (`tx`, `rx`, `rx_hotspot`) | Shared USB/CSI code stays in one place; teammates pick the role from VS Code's environment selector |
| Single rig with two boards first (not 2 rigs or 1 tx + 3 rx) | Get a clean single-link baseline before adding receivers; the rig isn't built yet |
| Gesture set `music-v1` (2026-11-24): swipe = next, swipe + back = previous, palm hold = pause/resume, still, free movement | Picked a real use case (touch-free music control). Left vs right swipe was rejected: with one link the geometry is mirror-symmetric (about the line and about its midpoint), so the two directions give near-identical CSI. Swipe vs swipe-and-back differ in *structure* (one motion hump vs two with a dip at the turnaround), which doesn't depend on direction. Palm uses the strong static-hand signal. Swipe direction alternates and is logged, so the symmetry claim can be tested on real data. Old sessions are tagged `v0` and analyzed with their own gestures |
| Each trial recorded at one of three paces (fast/normal/slow; palm short/medium/long hold), shown on screen | A model that only sees one speed fails on other people's speeds; varying pace in the data covers it |
| Free-movement block (`other`, default 45 s) in every session | Gives real non-gesture motion (walking, reaching, sitting down) so the model can learn to ignore it. Previously ~27% of detector events were non-gestures |
| Blocked recording order (all reps of one gesture, then the next), with gesture and pace order shuffled every session | Much faster: one instruction screen per gesture instead of per trial. Risk: signal drift over a session lines up with gesture order, inflating within-session accuracy. Shuffling the order per session plus judging the model by cross-session tests counters that |
| Recorder shows an animated top-view diagram, timed exactly to the recording window | The user mirrors a moving hand instead of reading text. During rest, the next path and the hand's start point are shown with a countdown, so there's no separate "get ready" step. Built after two text-only layouts were hard to follow |
| Recorder chains sessions (SPACE after "Session saved") and `--quick` reuses the last setup | Data collection speed; each session still gets its own folder and metadata |
| Gestures defined relative to the phone–antenna line | Swipe crosses it once, push stays in it, circle crosses it repeatedly → distinct temporal signatures |
| 3D-printed rig fixture (`hardware/fixture/`, 2026-11-24) | Inconsistent placement of the transmitter, antennas and hand is a suspected cause of the cross-session accuracy drop (#14), so the fixture fixes the geometry: antennas face each other 340 mm apart at 100 mm height, stuck into locating recesses. It is one rigid printed rail in two halves (dovetail + printed pin) because 34 cm exceeds a 220 mm bed. Boards slide into vertical slots on the back of each tower so boards and cables sit behind the antenna plane. Lines on the rail mark the hand-stop limits 25 mm in front of each antenna (sweeps go nearly tower to tower, matching the recorded sessions) and the centre palm target; it's symmetric, so either end can hold the receiver. The fixture has no metal at all (no screws or inserts), so it adds nothing that reflects near the link. Parametric OpenSCAD so a second identical rig is a reprint |

## Experiments

### Sessions

| Session | Where | Distance | Trials (ok) | RSSI | Notes |
|---|---|---|---|---|---|
| `data/jack/20261124_091828_home-desk` | Home, desk | not recorded | 8 × swipe/push/circle/none, 3 holds | −53 dBm | Old terminal recorder; beeps inaudible → poor timing |
| `data/jack/20261124_094437_eecs-635-classroom-half-capacity` | EECS 635 classroom, ~half full | 34 cm | 8 × each, 3 holds, 0 redos | −45 dBm | Visual recorder |
| `data/jack/20261124_180510_apartment-alone` | Apartment, alone | 34 cm | 16 × swipe/swipe_back/palm/none, 45 s other | −53 dBm | First `music-v1` session (phone hotspot). Ran at only **50 pkt/s** (half rate). Detection AUC 0.33: "still" trials moved as much as gestures (×0.9). 3 gestures onset-aligned: 58% logreg / **62% kNN** / 54% forest; + none + other: 40–49% |
| `data/jack/20261124_180510_apartment-alone` | Apartment, alone | 34 cm (entered) | music-v1: 16 × swipe / swipe+back / palm / still, 45 s free movement, 0 redos | −53 dBm | Animated recorder, phone hotspot. Only 50 pkt/s; link disturbed throughout (problem #19). Within-session: 3 gestures 54–62%, palm 13/16 correct; swipe direction (L→R vs R→L) at chance, 50% |
| `data/jack/20261124_223720_apartment-alone` | Apartment, alone | 34 cm | music-v2: 16 × swipe / swipe+back / palm / still, 45 s free movement, 0 redos | −44 dBm | First good music-v2 session, after fixes #23–26: phone hotspot (power saving on), `rx_hotspot_htltf` firmware decoded as L-LTF, 87 pkt/s. Hands rest in lap. Per-trial motion ratio swipe 3.6×, swipe+back 4.0×, palm 2.7×, still 1.0×; rests 0.94–1.01× the empty room |

### Within-session results (leave-one-trial-out)

| Metric | Home | Classroom |
|---|---|---|
| Detection AUC (gesture vs still) | 0.95 | 0.99 |
| Gesture / still motion ratio | 1.8× | 3.3× |
| Held hand vs baseline noise | 18× | 6.5× |
| 3 gestures, beep-aligned (chance 33%) | 71% | 75% |
| 3 gestures, onset-aligned | 71% | **88%** (random forest) |
| 4 classes incl. none, onset-aligned (chance 25%) | 81% | **94%** (random forest) |

**music-v2, apartment 2026-11-24 22:37** (16 trials per class): detection AUC 1.00 (gesture/still 3.1×); onsets found in 48/48 gestures, 0/16 false alarms; stream detector caught 100% of gestures, 74/78 events real, 0 still trials triggered.

| Task (logreg / kNN-3 / forest) | Beep-aligned | Onset-aligned |
|---|---|---|
| 3 gestures (chance 33%) | 98 / 92 / 98% | 94 / 85 / 88% |
| + still (chance 25%) | 97 / 94 / 98% | 94 / 91 / 91% |
| + still + free movement (chance 20%) | 93 / 88 / 95% | 88 / 89 / 84% |

Caveat: gestures are recorded in blocks, so slow drift within the session can help separate them. A second music-v2 session is needed for a cross-session check before trusting these numbers.

Features: 10-bin motion profile, 10-bin deviation-from-start profile, motion std in 8 subcarrier bands, max/mean motion, zero-crossings of first principal component (36 total). Classifiers: logistic regression, 3-NN, random forest (300 trees).

### Cross-session results (train on one, test on the other)

| Train → Test | 3 gestures | 4 classes |
|---|---|---|
| Home → Classroom | 54% | 68% |
| Classroom → Home | 58% | 68% |
| Pooled, leave-one-out over both | 65–71% | — |

Per-session feature standardization (a stand-in for calibration) did not help (46–58%).

### Augmentation experiment (`tools/experiments/augment.py`)

Each augmentation imitates a real source of variation: smooth random gain across subcarriers (new room's multipath), real empty-room background motion (busy room), dynamic-part scaling (distance / hand size), time warp 0.8–1.25× (speed), ±0.25 s shift (reaction time), Gaussian noise. 15 augmented copies per training trial.

| Train → Test, 3 gestures | None | Room gain | Background | Strength | Time warp | Time shift | Noise | All |
|---|---|---|---|---|---|---|---|---|
| Home → Classroom | 54% | 56% | 40%* | 38% | 46% | 42% | 51% | 51% |
| Classroom → Home | 58% | 56% | 51%* | 54% | 58% | 58% | 57% | 57% |

\*after fix #15. **Conclusion:** no augmentation helped with 2 sessions × 24 trials and handcrafted features. Each test trial is ~4 points, so differences under ~10 points are noise. The gap between these two sessions is mostly setup/timing differences the augmentations don't model. Revisit once there are ≥4 sessions on a fixed rig and a model trained on raw windows (1D CNN), which is where augmentation usually pays off.

### Phase experiment (`tools/experiments/phase_compare.py`, 2026-11-24)

The recordings already store complex CSI; only amplitude was used. Raw ESP32 phase is dominated by per-packet hardware offsets (CFO = constant phase, timing/sampling offset = slope across subcarriers), so each packet's phase is unwrapped across subcarriers and its least-squares line removed (linear sanitization). Same 31 features computed from amplitude, sanitized phase, or both. Empty-room packet-to-packet phase jitter: raw ~90° (random) → sanitized 2–4° (44° in the home-desk session).

| Session / test, 3 gestures (logreg / kNN-3 / forest) | Amp | Phase | Both |
|---|---|---|---|
| Home desk (v0) | 75/54/54% | 54/38/67% | 67/50/50% |
| Classroom (v0) | 88/58/83% | 46/33/38% | 75/58/79% |
| Apartment (music-v1, noisy rests, 50 pkt/s) | 58/62/54% | 60/54/67% | 69/56/75% |
| Home → Classroom (cross) | 46/38/54% | 42/50/29% | 54/50/58% |
| Classroom → Home (cross) | 58/58/50% | 42/42/54% | 67/50/54% |

**Conclusion:** phase alone is weaker than amplitude; amplitude + phase is about even within-session, better on the noisy apartment session (+10–20 points) and a few points better cross-session, all within the ~10-point noise of 24–32 trial sessions. Not "double the information": after sanitization only the non-linear residual survives. Worth keeping as an extra input channel for the CNN (52 amplitude + 52 phase), not a fix for cross-session on its own. With one antenna per board, cross-antenna phase difference (which cancels CFO exactly) isn't available; the ESP32-S3 has a single RF chain, so a second antenna on the same board can't be sampled simultaneously.

### Doppler and denoising experiment (`tools/experiments/doppler_compare.py`, 2026-11-24)

Windows resampled to a uniform 50 Hz. "Clean" = Hampel outlier filter + 10 Hz low-pass. "Doppler" = 1 s moving-average high-pass, top 3 principal components, STFT (0.64 s, hop 0.16 s), energy in 6 speed bands × 4 time segments + speed-centroid and energy envelopes (38 features).

| 3 gestures (logreg / kNN-3 / forest) | Amp | Amp+clean | Doppler | Amp+Doppler | Clean+Doppler |
|---|---|---|---|---|---|
| Home desk | 62/58/54% | 67/58/58% | 50/54/46% | 79/58/62% | 71/46/54% |
| Classroom | 71/62/79% | 67/58/71% | 71/54/54% | 79/71/75% | 88/71/83% |
| Apartment (music-v1, noisy) | 58/54/60% | 54/56/60% | 29/35/48% | 52/48/56% | 52/52/50% |
| Home → Classroom | 54/46/42% | 54/38/54% | 38/42/42% | 38/42/42% | 33/50/42% |
| Classroom → Home | 50/67/46% | 50/62/46% | 38/50/42% | 50/67/42% | 46/54/42% |

**Conclusion:** cleaning alone changes nothing. Doppler features add 8–17 points within the two clean sessions but nothing on the noisy session or cross-session, all within the ~10-point noise of 24–32 trials. Not worth adding to the handcrafted pipeline; revisit as an input representation for the CNN once there is more data. (Amp numbers differ slightly from analyze_session.py because windows are resampled to 50 Hz.)

### Live detector (`tools/gesture_live.py`, 2026-11-24)

`train` / `replay` / `live` subcommands; `live --media-keys` presses Windows next / previous / play-pause.

1. **Fixed 3 s window at the motion trigger** (cut from the trigger, classified at once): fired "next" for swipe+back (the window held only the first sweep plus empty lead-in) and missed palms. Startup bug: a zero motion score at startup set the threshold to 0. Live printing of ⏭ crashed the reader thread on the Windows console (cp1252).
2. **Sliding 3 s window every 0.25 s**, trained on windows at offsets −1.0…+0.5 s from GO: 96–98% per-window recall within session, but fired early on swipe+back and only 3/12 correct on two unseen short sessions.
3. **Segment, then classify** (current): a movement segment ends after 0.6 s of quiet; the whole segment is classified as swipe / swipe_back / palm_in / palm_out / other. Palm is two bursts (reach in, hold ~2.2 s still, pull out), so palm_in fires pause and palm_out is ignored. Training session replay: 38/48 correct, 0 false actions (was 8).

**Cross-session (the real test), sessions 22:37 (A) and 23:26 (B):** segment pipeline fires 6/48 (B→A) and 3/48 (A→B) correct. With ideal cue-aligned trial windows and per-session feature standardization, 3 gestures transfer at 56–69%, 5 classes at 59–73%; without standardization 27–62%. Session B ran at −34 dBm (vs −44) with a 3× higher still level (0.078 vs 0.026; a washer/dryer was likely running, 88–95/min rhythm seen in the still-only session 23:20). Conclusion: features shift with the room's noise level and signal strength; next step is floor-relative (calibrated) motion features and training on several sessions.

### Two-board rig (2026-12-02)

Printed fixture (`hardware/fixture/`): antennas face to face, 340 mm apart, 100 mm above the table; `tx` on one board (100 pkt/s, 0 send errors), `rx` on the other (~100 pkt/s, ~1% loss, −20 dBm, L-LTF magnitude ~13). Recorder: distance field removed; rig sessions store the geometry in meta.json.

- **First rig check: gestures barely registered** (palm 1.1×, swipe 1.7×). Not transmit power: raw CSI wasn't clipping and the receiver's gain control cancels power changes. Two causes: the laptop sat ~20 cm behind the line (reflections, and typing hands inside the zone), and gestures didn't enter the first Fresnel zone (~10 cm radius at the midpoint, centered at antenna height). Moved the rig away from the laptop; instructions now say "between the towers at antenna height". After: swipe+back 5.9–6.6×, rests 1.0×.
- **RSSI on the rig drops sharply in the line**: swipe −28 dB, palm −17 dB, still 0 (phone sessions: −3…−5 dB). Signal strength alone classifies at ~60–75%, but amplitude + RSSI ≈ amplitude (`tools/experiments/rssi_compare.py`): the amplitude shape already carries it. Keep RSSI as an input for the CNN and for triggering on still palms (the label-free stream detector caught only 65% of gestures, likely missing palms).

| Rig sessions, gestures + still (4 classes, chance 25%; logreg / kNN-3 / forest) | Result |
|---|---|
| 22:59 within session (leave-one-trial-out) | 83 / 78 / 89% |
| 23:08 within session | 77 / 66 / 80% |
| **22:59 → 23:08** (rig nudged between sessions) | **73 / 72 / 80%** |
| **23:08 → 22:59** | **75 / 67 / 73%** |
| Phone sessions for comparison (22:37 ↔ 23:26) | 56–70% |

**The rig mostly closes the cross-session gap**: transfer is within ~5–10 points of within-session accuracy (phone: 25–35 points lower).

### 40 MHz, two-way, binary USB, 200 Hz (2026-12-02/03)

- **40 MHz works on the rig** (`tx_40mhz` + `rx_40mhz`): 114 subcarriers, 98 pkt/s, ~3% loss. Unlike the 20 MHz HT-LTF (#26), the 40 MHz HT-LTF comes out large (int8 mean ~52, 0.001% clipped). Gesture contrast roughly doubled: per-trial peak motion vs still, 20 → 40 MHz: swipe 3.3 → 7.3×, swipe+back 4.2 → 7.3×, palm 1.6 → 5.2×. Session 23:51 (100 Hz): detection AUC 1.00, stream detector caught 100% of gestures (65% at 20 MHz), 3 gestures 83–88% within session.
- **Two-way (`trx`, both boards send and record)**: recorder `--port2` saves the second board's view as `csi_b.csv`. Booted together, the boards sent on the same 10 ms grid and one missed ~60% of the other's frames (it was still switching back from its own transmission); a random 0–3 ms delay per packet fixed most of it. One direction stays lossier (~160 vs ~200 frames/s at 200 Hz) with an unexplained ~8 dB RSSI asymmetry.
- **Binary USB frames** (default; `CSI_TEXT_OUTPUT=1` for hex): sync + header + payload + checksum; `tools/csi_stream.py` turns frames back into the same `CSI,...` lines, so recordings and tools are unchanged. First attempt failed checksums on most frames: ESP-IDF's console turned every 0x0A byte into `
`; fixed with `usb_serial_jtag_vfs_set_tx_line_endings(ESP_LINE_ENDINGS_LF)`. 40 MHz at 100 Hz: 39 KB/s instead of ~83 KB/s as hex, 0 bad frames.
- **200 Hz** (`trx_40mhz_200hz`): 199 and ~160 frames/s on the two boards, 78 KB/s USB. Motion window is now 0.2 s of time (`analyze_session.roll_for`) rather than 20 packets, so 100 Hz sessions are unchanged.

| Session 00:27 (40 MHz, 200 Hz, two-way; logreg / kNN-3 / forest) | A only | B only | A + B |
|---|---|---|---|
| 3 gestures (chance 33%) | 88 / 71 / 90% | 92 / 73 / 90% | 88 / 75 / 92% |
| + still (25%) | 84 / 77 / 92% | 86 / 66 / 94% | 88 / 77 / 92% |
| + still + free movement (20%) | 80 / 74 / 85% | 72 / 68 / 88% | 81 / 72 / 89% |

Both directions see the gestures equally (peak motion swipe ~8.9×, palm ~6×) and combining them adds nothing beyond noise, as reciprocity predicts. **40 MHz cross-session** (23:51 at 100 Hz ↔ 00:27 at 200 Hz, gestures + still, standardized): 72/64/67% and 69/66/64%, no better than 20 MHz on the rig (73–80%), with the packet rate also differing between the two sessions.

- Recorder: the "Sit back down" wait after free movement was labeled "other" (one session logged 10 min of it); now "idle". Closing the window with X now saves like ESC.
- **Session size**: 40 MHz × 200 Hz × two boards ≈ 590 MB for one session, mostly idle screens. `tools/compact_session.py` drops idle stretches (>5 s from activity) and gzips: 590 → 44 MB; every tool reads `.csv.gz`.

### Collection setup frozen for bulk data (2026-12-03)

- **Radio**: one-way `tx_40mhz_200hz` + `rx_40mhz_200hz`, channel 11 with secondary below (7), binary USB. Channel survey from the rig (`SCAN` command, 1.5 s per channel, own packets skipped): channels 1–5 busy (240–540 KB, neighbors up to −36 dBm), 8–10 and 12 quiet (−63…−72 dBm); 11-below sits in the quietest part of the band, so it stays.
- **Firmware**: `INFO` command (role, bandwidth, channel, rate, output format, build time) saved by the recorder as `meta.json["firmware"]`; `SCAN` channel survey; per-packet **noise floor** added to binary frames (10th CSV column, `noise_floor`). Everything else the S3 exposes per packet (RSSI, MCS, bandwidth, timestamp) was already saved; AGC gain is not in the public API.
- **Pace vs accuracy** (4 rig sessions, random forest, leave-one-trial-out): palm 88–100% at every hold; swipe fast/normal/slow 71/65/78%; swipe+back 73/86/90%. Slow swipes classify best (n≈20 per cell, so suggestive); recorder now gives half the swipe reps to the slow pace, quarter each to normal and fast.
- **Protocol music-v3** (`record_session.py`): all gesture trials in one shuffled order (blocked order confounded slow drift with the label); cued "stay still" trials replaced by 3 + 1 still blocks of 12 s (still windows are cut from them); guided near-miss block (8 everyday movements near the rig, 6 s each, labeled "other"); free movement; self-paced real-use block at the end (press 1/2/3 right after each gesture → `events.csv`) for end-to-end tests of the live detector. Setup form adds gesturing hand, posture and "this session's variation"; default 8 reps per gesture (more sessions, more variety). Sessions are compacted (idle trimmed, gzipped) automatically when saved.

### First music-v3 sets: leave-one-session-out (2026-12-03)

Four sessions, 40 MHz / 200 Hz one-way, fixture moved slightly before sets 1–3 (set 4: same position, body closer and arm behind the right tower, gestures crossed the line less: gesture RSSI −32 vs −36…−40 dBm, peak motion 2.9× vs 6.6–8.9× the still level). `tools/experiments/loso.py`; `--background` mode added for false-trigger data.

| Held out (logreg / forest) | 3 gestures | + still | + still + other |
|---|---|---|---|
| Raw features, mean | 65 / 54% | 71 / 59% | 59 / 56% |
| **Per-session standardized, mean** | **74 / 69%** | **81 / 76%** | **69 / 66%** |
| (worst: set 4 raw) | 42 / 38% | 53 / 50% | 47 / 55% |

Pooled confusion (standardized logreg, 3 gestures + still): still 24/24; palm 32/40; swipe ↔ swipe+back is the main error (7 + 6 of 80). Per-session standardization (a calibration from the session's own windows) is worth +9–19 points and rescues the shifted-posture set (42 → 67%). 7 trials flagged as possibly the wrong gesture (held-out model ≥ 80% sure of another label) for review. The user confirmed making several gesture mistakes but couldn't say which, so the 7 were marked `suspect` in trials.csv (skipped by default, not deleted). Without them: 3 gestures 84 / 74%, + still 89 / 78%, + still + other 76 / 66% (standardized, logreg / forest). That is an upper bound, since the model itself chose which trials to drop; the honest range is 74–84% (3 gestures) and 81–89% (+ still).

### Live detector retrained and compared (2026-12-03)

`gesture_live.py evaluate`: each music-v3 set held out in turn (older 40 MHz sessions always in training), scored the way the detector runs live: per gesture trial (first action fired = correct / wrong / missed), false actions per minute of still + near-miss + free-movement time, and the real-use block (each 1/2/3 key press matched to a fire in the 8 s before it). Changes: segment duration in seconds (was packets, wrong at 200 Hz), motion features relative to the room's quiet floor (online calibration), cached segmentation.

| Model, fire at p ≥ 0.4 (whole-movement segments) | Correct | Wrong | Missed | Swipe | Swipe+back | Palm | False / min | Real-use |
|---|---|---|---|---|---|---|---|---|
| logreg | 63% | 27% | 10% | 42% | 62% | 84% | 0.31 | 50% |
| svm | 65% | 30% | 5% | 55% | 59% | 79% | 0.37 | 43% |
| random forest | 58% | 30% | 12% | 53% | 46% | 74% | 0.12 | 51% |
| **gradient boosting (chosen)** | **65%** | 29% | 6% | 50% | 59% | 84% | 0.37 | **58%** |

Higher thresholds trade misses for fewer false actions (logreg at 0.6: 58% correct, 0.12/min). A fixed 5 s window from motion onset (what scored best offline) tied on gestures (66–70%) and, because it has to wait for the full window, merged quick back-to-back real-use gestures (real-use ~35%); dropped. **Model type and window choice are not the bottleneck** (all ~60–70%); per-session rescaling, worth +9–19 points offline, is what the live detector lacks. Next: a ~20 s calibration at start-up (one rep per gesture + still) to rescale features, and more sessions.

### CNN and hybrid models (2026-12-03, overnight)

So far the live detector used **handcrafted features** (≈50 numbers per movement designed by us: motion shape over time, drift from the window start, motion per subcarrier band, peak / mean / zero-crossings, duration, RSSI drop) + classic ML (logistic regression, SVM, random forest, gradient boosting). `tools/experiments/cnn.py` adds a small 1D CNN on the raw window and a **hybrid** (conv branch on the window + dense branch on the handcrafted features, joined before the classifier).

- First CNN (114 subcarriers, ~29k weights, 40 epochs): training loss 0.02 but held-out gestures 43–61% (memorized). Smaller (16 subcarrier bands, ~8k weights, 15 epochs, dropout 0.5, time masking + background mixing): no better (mean 43%; set 4 10%) although no longer memorizing (loss 0.33) → the input representation, not overfitting, was the limit.
- Within-session sanity check (every 3rd trial held out): 81–85% for all versions, so the networks do learn the gestures; the problem is carrying over to a new session.

| Cue-aligned 5 s windows, held out by session (5 music-v3 sets) | Sanity | Held-out gestures | Non-gestures fired |
|---|---|---|---|
| base: change-from-quiet input | 81% | 41% | 2.3% |
| norm: per-packet-normalized amplitude, change from window start, **rescaled per session** | 81% | 55% | 3.6% |
| **hybrid**: norm + handcrafted-feature branch | **85%** | **62%** | 4.6% |

Per-session rescaling (+14) and the feature branch (+7) both help; the hybrid fixes most swipe confusions (swipe 17 → 32 of 46).

### Models on live-detector movements; the swipe ceiling (2026-12-03, overnight)

`tools/experiments/seg_models.py` scores every model on exactly the movements the live detector found in each held-out session (first movement of each gesture trial = the action; "other" movements must not fire). 136 test gestures, 40 test non-gesture movements (5 music-v3 sets held out in turn; 2 older 40 MHz sessions always in training).

| Model (whole-session rescaling, a few points optimistic) | Gestures right | Non-gestures fired |
|---|---|---|
| **gradient boosting, live handcrafted features** | **74%** | 30% |
| average of hybrid + gradient boosting | 72% | 22% |
| hybrid (CNN + feature branch), variable window + phase | 61% | 25% |
| ↳ feature branch alone / CNN branch alone (deep-supervised heads) | 57% / 43% | 12% / 18% |
| CNN, variable window (start − 0.5 s … end + 0.5 s → 160 steps) + phase | 49% | 15% |
| CNN, variable window | 43% | 15% |
| CNN, fixed 5 s window | 32% | 12% |

Variable windows (+11) and phase-motion channels (+6) help the CNN, the hybrid adds +12, but no network or combination beats gradient boosting at this data size.

- **Rescaling done causally** (`tools/experiments/causal_norm.py`, statistics of movements seen so far + training prior): 68% vs 67% with none and 73% with whole-session statistics. The offline per-session gain mostly needs future data; honest live baseline ≈ 67–68%.
- **Extra handcrafted groups** (`tools/experiments/feature_ablation.py`: phase-motion profile, variable-window shape, burst count, longest gap): every combination 65–68%. Phase alone 38%, shape alone 56% → informative but redundant with the live features.
- **Why it plateaus:** swipe vs swipe+back are nearly the same signal on one link: median duration 3.2 vs 3.5 s (IQR 2.4–3.6 vs 2.7–4.2), ~4 motion bursts each, longest internal pause 0.36 vs 0.24 s, phase peak mid-window for both; duration alone separates them 57%. Palm and "other" are well separated. Options: more data (other people / days), or make swipe+back distinct (e.g. a ~0.5 s stop at the far tower before returning → two bursts with a gap).
- **Background (sleeping, fan on):** first 30 min chunk: 3 movements detected, **0 false actions** with the current live model (`tools/false_rate.py`).
- **Learning curve** (gradient boosting on live features, held-out sessions; training on k of the other sessions, 4 random draws each): 1 session 16%, 2 → 43%, 4 → 60%, 6 → 67%. Still rising, so more sessions (other people, days, rig positions) are the main lever; the networks need it even more.

### Pass counting, quick calibration, elbow-pivot technique (2026-12-03)

- **RSSI-dip (pass-counting) features** (user's idea: count passes instead of learning "swipe+back" as a shape). The hand blocks the line most near the towers, so each pass leaves a signal-strength dip: swipe mostly 1 dip, swipe+back mostly 2–3 (dip count alone separates them 70% vs 57% for duration). Added to the live features (`gesture_live.dip_features`: counts at 4 sensitivities, spacing, relative depth, position): live-movement accuracy 67 → **76%**, swipe vs swipe+back 60 → **74%** (held out, no rescaling).
- **Quick calibration before a demo** (`gesture_live.py live --calibrate N`): prompts N reps of each gesture (+1 extra swipe+back), adds them to the saved training data and retrains gradient boosting in seconds; C recalibrates, S skips. Offline (`tools/experiments/calib_test.py`, same later movements scored): 80% → 84% with 1–2 reps on the apartment sessions; on a new rig / room / technique 79% → 93% (14 test gestures).
- **Technique (music-v4):** live use showed swipe+backs often read as swipes with a flat hand slicing edge-on. Pivoting at the elbow and turning the **thick part of the palm into the beam**, moving slower, works much better (deeper dips → cleaner pass counts). Recorder text updated ("rotate up into the gap … rotate up and out"; rest = forearm down out of the gap) and swipe paces weighted toward slow (½ slow, ⅓ normal, ⅙ fast). New reprinted rig, Eaton classroom.
- **Two music-v4 sessions** held out in turn (trained on the other + all older sessions): **89%** of gestures right with no calibration (swipe vs swipe+back 94%), 93% with 1–3 calibration reps (28 test gestures).
- Overnight background: a Windows update rebooted the laptop after ~1 h of recording; first 30 min: 0 false actions.

- **Third elbow-pivot session** (20261203_100811, 6 reps each, 18/18 OK, 2 redos). Before it, a live run with calibration fired 6/6 actions correctly (pause was the least confident, ~70%). Holding out each of the three v4 sessions in turn: **91%** (32/35) with no calibration, **94%** (33/35) with 1-3 calibration reps (any weight); swipe vs swipe+back 86% -> 91%. Live model retrained on 10 sessions (349 segments).

- **CNN revisited on elbow-pivot data** (tools/experiments/seg_models.py, each v4 session held out, trained on the other 9; 62 test gestures, 9 near-miss "other"). Gestures right / other fired: hgb 90% / 3; CNN fixed window 53% / 1; CNN variable window 68% / 3; CNN variable + phase 63% / 3; hybrid (CNN + handcrafted features) 89% / 3, its CNN branch alone 61%, its feature branch alone 81%; hgb + hybrid average 92% / 2. The raw-CSI CNN still can't separate swipe from swipe+back (fixed window: 10 of 21 swipe+backs called swipe); hgb gets 20/21 thanks to the dip features. The best ensemble is +1 gesture over hgb, within noise, so hgb stays the live model (also the demo shown to the professor on 2026-12-03, which worked).

- **CNN sweep round 1** (tools/experiments/seg_models.py, pure CNN on the variable window, same 3 held-out v4 sessions, 62 gestures; hgb = 90%). Baseline 68%. One change at a time: GRU pooling (bidirectional GRU over the conv sequence, keeps event order) **79%**; 2 extra dilated layers 76%; no masking augmentation 74% (masking can erase one pass of a swipe+back, i.e. corrupt the label); 3-seed average / 2x width / mixup / avg+max pooling 69%; sampling the v4 sessions 3x 68%; 40 epochs / stronger time warp 66%; lower lr 65%; label smoothing 60% (less confident, fewer clear the 0.5 bar).
- **Reading and hand-editing the CNN's weights** (tools/experiments/cnn_inspect.py, cnn_weights.py, cnn_handwired.py; GRU net retrained once per held-out session, 76% as saved). The net hardly uses RSSI: zeroing that input costs 2/62 gestures, first-layer weight energy is spread evenly over the 18 inputs (like at initialization), and the most RSSI-heavy filters aren't dip shaped. Yet the pass count is in that input: counting RSSI dips with gradient boosting's rule (prominence >= 0.2 x window range, >= 0.3 s apart) gives palm ~1, swipe 2, swipe+back 3. So a dip counter was written by hand out of fixed standard layers (Savitzky-Golay smoothing as a 9-tap conv; max-pool local-max finder; prominence from a stack of max/min pools, one per reach; threshold; sum), matching scipy's count on 69/71 test windows, and wired into the trained net with no retraining: a lookup layer adds log P(count | gesture), estimated from training windows only, to the three gesture logits (gesture-vs-other probability kept). Result: **76% -> 85%** (53/62); swipe+back 17 -> 20/21. Remaining error: swipes the net calls palm with 0.7-0.95 confidence (5/19), which the count only partly overrides.

- **CNN sweep round 2**: GRU + 2 extra dilated layers **87%** (54/62, other fired 4/9) in the sweep and 85% when retrained for inspection (run-to-run spread is ~3-5 points); GRU + no masking 79%; GRU + no masking + deeper 77%. With the deeper net the hand-wired dip counter adds nothing (85% -> 84-85%): this net learned to use RSSI on its own (zeroing RSSI now costs 9/62 gestures vs 2/62 for the shallow GRU net). The dilated layers widen the receptive field enough to see the whole multi-dip pattern. Best CNN 85-87% vs hgb 90%; remaining CNN error is still swipe called palm (5/19).

- **Making the CNN live-compatible** (a live CNN window, since replaced by the offline event viewer tools/event_viewer.py because redrawing every panel live was too slow). Replaying held-out sessions packet by packet through the live segmenter gave windows whose shape matched training (correlation 0.99-1.00) but only 73% right vs 85% offline: training rescaled every input channel by whole-session statistics, which depend on gestures that haven't happened yet and vary a lot between sessions (RSSI spread 4.6-9.8 dB); running statistics can't reproduce them. Causal alternatives, held-out test as before: fixed global constants 65%; **per-window rescaling (each channel to zero mean / unit spread within the movement window) 84%**, the same as whole-session rescaling and exactly reproducible live. The live CNN demo uses GRU + dilated layers + per-window rescaling.

- **Live CNN path verified**: replaying the 3 held-out classroom sessions packet by packet through the live segmenter + per-window CNN (each trained without that session) gives exactly the offline result, 53/62 (85%), other fired 3/9.
- **Phase revisited with the elbow-pivot data** (same held-out test). Gradient boosting (tools/experiments/feature_ablation.py): live features 87% (no rescaling) / 90% (causal rescaling); + phase-motion features 92% / 90%; + shape features 92% / 90%; all three 89% / 90%; phase alone 35%. Adding either group gives the same +3 gestures without rescaling and nothing with causal rescaling, so it's noise, not a phase signal. CNN (GRU + dilated + per-window) with 16 phase-motion channels 79% vs 84% without. Phase still adds nothing reliable; amplitude + RSSI stay the inputs.

### What the CNN learned that the features don't (2026-12-03, tools/experiments/cnn_patterns.py)

All on held-out data: the event viewer's leave-one-session-out CNNs (GRU + dilated, per-window rescaling) vs gradient boosting trained the same way on the live features, 349 movements from 10 sessions (CNN 74%, GB 79%).
- **The CNN wins where dip counting misleads.** Palms with 2+ RSSI dips: CNN 95% vs GB 71%. Swipes with 3+ dips: 82% vs 55%. Swipe+backs shorter than 3 s (passes merge into 2 dips): 74% vs 61%. GB wins on the typical cases (swipe+back with 3+ dips: 89% vs 74%). One of the two is right on 90% of movements.
- **It reads amplitude shape across frequency, not dip count.** Blanking all amplitude drops it to 39%; blanking RSSI only to 62%. Swipe+back depends on amplitude bands 4-7 and 12-15 (true-class probability -0.28 / -0.26 when blanked) and on the 4th fifth of the movement (the return pass, -0.16); swipe on bands 8-11 and RSSI; blanking amplitude *raises* palm, i.e. palm is recognized partly by the absence of a moving amplitude pattern; "not a gesture" leans on motion. Linear probes find dip count only weakly in its final state (R2 0.19), so it does not count passes explicitly.
- **The handcrafted features explain little of its decision**: 26% of its swipe-vs-swipe+back score, 44% of palm-vs-swipe, 61% of gesture-vs-not (cross-validated across sessions).
- **It ignores the 0.5 s before / after the movement** (blanking costs nothing; pre-roll alone 34%, about chance), so no label leak from the prompt timing.
- **It is speed-invariant** (pace slow / normal / fast decodable at 48% vs 45% majority, vs 79% from the handcrafted features): stretching every movement to 160 steps removes speed apart from the duration input.
- **It encodes the room** (apartment vs classroom from its final state 95% vs 80% majority; 85% from the features). Band-by-time amplitude features added to gradient boosting don't help (77% vs 79%) and alone score 39% on the classroom sessions: the frequency patterns are partly a room fingerprint, one reason cross-session accuracy drops.
- Checked and rejected: "the hand is still in the beam when the segment ends" (RSSI recovery at segment end is the same for palm and swipe, p = 0.3).
- **Consequence: the two models are complementary.** Averaging their probabilities: **83.1%** vs GB 78.5% over all 349 held-out movements (29 vs 13 discordant, McNemar p = 0.02), better in 7/10 sessions and all 3 classroom sessions (classroom 91.5% vs 83.1%), non-gestures firing 3% vs 5%. A rule "GB unless the dip count contradicts it, then CNN" gives only 79.4%. Both models are live-compatible (GB without rescaling, CNN with per-window rescaling).

### Self-paced labels and endless mode (2026-12-03, tools/experiments/selfpaced_quality.py)

Self-paced gestures (do it whenever, then press 1/2/3) from the real-use blocks of 7 sessions, 127 presses:
- **Labels are clean enough**: 104 presses (82%) have exactly one movement from the live segmenter in the 6 s before, 17 have two (the latest is used), 6 none (dropped). The press comes a median 0.5 s after the movement ends.
- **Self-paced gestures are about twice as fast as prompted ones**: swipe 1.6 vs 3.1 s, swipe+back 2.5 vs 3.6 s, palm 1.4 vs 2.6 s, with the same typical dip counts (2 / 3 / 1). The prompted paces are slower than natural use.
- **They are the better training data for real use.** Gradient boosting on live features, tested on held-out sessions' self-paced gestures: trained on prompted only (~300) 59.5%, self-paced only (~110) 71.1%, both 78.5%. On held-out prompted gestures: prompted only 72.7%, both 79.3%. Self-paced alone transfers poorly to the slow prompted style (38-52% at equal N), so keep both.
- **Endless mode** (`record_session.py --endless [MIN]`): gestures at your own pace for as long as you like, each labeled right after with 1 / 2 / 3 (0 = that movement was not a gesture, BACKSPACE = undo). A live segmenter in the recorder matches each label to the movement it belongs to and says so on screen (or warns when it saw none, which isn't counted). Big running counts, elapsed time, rate, and the gesture with the fewest reps. Saved in MIN-minute chunks (default 10). gesture_live.training_set now includes every labeled self-paced / endless movement (selfpaced_labeled), "undo" honored; the live model was retrained with them.

### CNN beats gradient boosting (2026-12-03, tools/experiments/cnn_transfer.py)

Same test as seg_models.py (live-detector movements, first movement of each gesture trial = the action, right = correct class at p >= 0.5), on three held-out sets instead of one: each session held out in turn, trained on the other 9 sessions of the 40 MHz rig. v4 = the 3 elbow-pivot classroom sessions (62 gestures), v3 = the 5 music-v3 apartment sessions (136), v2 = the 2 music-v2 40 MHz apartment sessions (96). Seeds 3-5 were trained after the recipe was fixed (unbiased).

| Gestures right | v4 / 62 | v3 / 136 | v2 / 96 | Total / 294 | Other fired / 55 |
|---|---|---|---|---|---|
| Gradient boosting, live features | 55 (56 in seg_models) | 111 | 71 | 237 (80.6%) | 12 |
| Old CNN (GRU + dilated), 3 seeds | 45-55 (mean 50.3) | 80-86 | | | |
| **New CNN, single net (mean of seeds 3-5)** | 57.7 | 108.3 | 72.7 | 238.7 (81.2%) | |
| **New CNN, ensemble of 3 nets** | **59** | **113** | **78** | **250 (85.0%)** | 12 |

- **Reality check first.** Retraining the "87%" GRU + dilated CNN with 3 seeds gave 45, 55, 51 of 62 (mean 81%): run-to-run spread is about ±7 gestures, so earlier single-seed sweep results were mostly noise. Every number above uses 3+ seeds, and v3 / v2 were added because 62 gestures can't separate the models. The first recipe that tied on v4 (time reversal + older sessions) scored only ~89/136 on v3 vs 111, so v4 alone was misleading.
- **Same network** (seg_models.make_net, 31.7k weights). What changed:
  - **Per-subcarrier change channels (biggest single fix):** 9 channels of mean |amplitude change from the window start| taken per subcarrier before averaging (8 subcarrier groups + all), rescaled per session. Averaging subcarriers first (the 16 bands) cancels opposite-sign changes inside a band. Gradient boosting's strongest features (analyze_session.features: drift and per-group spread) are computed per subcarrier: those 31 features alone score 107/136 on v3. +3 on v3.
  - **Fewer amplitude bands + band dropout:** the 16 raw bands are a room fingerprint (as found above with cnn_patterns.py) that the net memorizes: v3 95/136 with them, 108 with none. With none, held palms are missed on v2 (61/96; the two-way 200 Hz session calls 12 of 16 palms swipe). 4 coarse bands fix v2 (70) but give back v3 (105). 4 bands with all bands zeroed in half the training windows: 108 and 71, the best of both.
  - **RSSI and motion rescaled to the window's own min..max** (dip depth relative to the movement, the way the dip features measure it) + **gesture-strength augmentation** (deviation from the window start x0.4-2.5): v3 89 -> 93.
  - **Time reversal** (p = 0.5): a reversed swipe is a swipe the other way, a reversed swipe+back is still out-and-back. About +2-3 on v4.
  - **Older sessions as extra training data:** the 12 older labeled sessions (20 MHz rig, phone hotspot; ~290 gestures) mixed in at half sampling weight. +3 for the CNN; gradient boosting gains nothing from them (55 -> 54-56 on v4).
- **Tried, no gain:** EMA weights, more epochs, width / depth changes, attention pooling, a separate motion + RSSI stream, regressing the dip features or all handcrafted features as auxiliary targets, a learned dip-counting layer, reversed frequency order, band mixing, magnitude warping, per-session duration, test-time BatchNorm adaptation, test-time jitter averaging (ensemble 248 with it vs 250 without), native-time windows.
- **Verdict:** a single net now ties gradient boosting (238.7 vs 237). 3 nets (~95 KB int8, inside the 200 KB flash budget) beat it on every held-out set, by 13 gestures in total, with the same non-gesture firing. Paired on the same 294 gestures: 36 right only for the CNN, 23 only for gradient boosting, McNemar p = 0.12. So it's ahead everywhere but not yet significant. Caveat: the input and band-dropout choices were made looking at v3 and then checked on v4 and v2.
- `python tools/experiments/cnn_transfer.py --hold v4|v3|v2 --seeds 3 4 5` reproduces the table: verified identical to the experiment harness, max probability difference 0.0. Still offline: the inputs use whole-session rescaling like the other offline tests. The live demo would need causal versions of the per-session statistics.

### Teammates' first recordings, and a 40 MHz-only recorder (2026-12-07)

Aqila (15 sessions, Dec 6) and Samantha (14, Dec 6-7) pushed 29 sessions recorded with the **old setup**: 20 MHz L-LTF CSI at 85-100 packets/s, the music-v2 recorder from GitHub (the 40 MHz / music-v4 work wasn't pushed yet), and firmware without the INFO command. One of Samantha's sessions is empty. 12-20% of their swipes barely changed the signal (motion ratio < 1.5; Samantha's first sessions 15-16 of 18) but were kept as OK even though the recorder showed "little motion - press R". For comparison, swipes on the 40 MHz rig reach a median 2.8-4.8x and fall under 1.5x only 0-9% of the time; palms sit near 1.6x by nature.

Changes so this can't happen again:
- **Firmware is 40 MHz only**: two PlatformIO environments, `tx` and `rx`, both fixed to 40 MHz HT-LTF, 200 packets/s, channel 11. Removed the 20 MHz default, the phone-hotspot role (`rx_hotspot`, `secrets.example.h`) and the two-way `trx` role and variants.
- **The recorder checks the rig continuously** and shows a red bar: wrong firmware (packet format not 40 MHz HT-LTF, or the board's INFO reports another bandwidth or rate), packet rate under 150/s, no data, USB lost. The session won't start (SPACE is refused) and pauses itself mid-session while the data isn't the rig's 40 MHz format.
- **Per-trial warnings**: a swipe / swipe+back under 1.5x motion, or any trial under 150 packets/s, gets a yellow warning with "press R to redo". The reason is saved in trials.csv (`warning`), and trials kept despite a warning are counted at the end of the session. Palms are exempt from the motion check.
- **Simpler setup form**: mode (Endless by default, or Guided), name, location, hand, posture, reps and real-use block (guided only), notes. Removed: transmitter (phone), receiver side, separate variation field, free-movement time (off; the near-miss block covers it), `--port2`. The rig geometry is filled in automatically.
- **Simpler screen**: "N of M gestures done" at the top, a shorter gesture line (name, pace, direction), and a status bar with packets/s, "40 MHz ✓" and RSSI.

### On-chip inference: the whole recognizer on the receiver (2026-12-09/10)

The deployed model (`models/gesture_cnn.pt`: 3 CNN + bidirectional GRU nets, self-paced weight 3,
cutoff 0.6) now runs on the receiver itself (firmware env `rxchip`). The laptop only displays.

- **What runs on the chip** (`firmware/src/chip_infer.c`, plain C, no TFLite / ESP-DL): per packet the
  114 HT-LTF amplitudes, the live detector (motion score over 0.2 s, threshold re-measured every 0.5 s,
  RSSI dips, 0.9 s quiet end, 0.25-8 s movements), then per movement the 160-step window (16 bands,
  motion, RSSI, 9 |change| channels with the session's running statistics) and the 3 nets. Weights
  int8 with one scale per output channel (BatchNorm folded in), activations float32 (the S3 has a
  single-precision FPU). 91,824 weights, 103 KB of flash. The GRU was worth porting: ~60 more lines of
  C than average pooling, +1.7 points held-out (mean of person-days).
- **Board setup:** core 1 runs the recognizer (`chip_task.c`), Wi-Fi stays on core 0; 240 MHz; the
  last 30 s of packets (~3.5 MB) sit in the XIAO's 8 MB octal PSRAM. The app is 0.96 MB (1.5 MB
  partition), 75 KB static RAM. The LED blinks on accepted gestures without the laptop.
- **Same answers as the PC:** `tools/chip_parity.py` builds the same C file for the PC
  (`tools/chip_sim`) and runs it and the Python live tool (`gesture_live.Detector` + `LiveCNN`) on
  recordings with the receiver's clock. The detector reproduces numpy's float32 arithmetic, including
  its pairwise summation order, so it finds the same movements to the packet. The window math is
  single precision. On 5 sessions (4 people, 4 rooms): all 350 movements match, to the packet, with the
  same label and action; the confidence differs by at most 0.012 (int8 weights). The nets alone, on the
  embedded test windows: 6e-8 from the exported int8 reference, 8e-4 from PyTorch float.
- **Found on the way:** the receiver's 32-bit packet timestamp sometimes jumps (single packets ~1000 s
  off; one of Samantha's sessions has 3). The firmware rejects steps that are negative or over 2 s and
  takes that step from the CPU timer instead.
- **Self-test:** the header carries 4 test windows with PyTorch's outputs. The board runs them at boot
  and on `SELFTEST`, and `tools/chip_demo.py` shows the result.
- **Not measured yet** (no board connected when this was written): on-chip time per window and CPU
  load. The board reports them (`GESTURE` / `CHIP` lines) and the demo shows them.

## Proposal (2026-11-24)

Short blog-style proposal page at `docs/proposal/index.html`; figures regenerated by `python tools/proposal_figures.py <recorder screenshot folder>` (screenshots from `record_session.py --autopilot --demo --screenshots <dir>`). Uses the classroom session for the CSI example, the apartment session for per-gesture heatmaps, and the numbers above for the results chart.

Revised the same day to center the embedded side: a "today vs goal" pipeline diagram (CSI callback → ring buffer → motion gate → int8 1D CNN → Bluetooth media key, all on the receiver) and target budgets of ≤150 KB RAM for buffer + tensor arena, ≤200 KB int8 model in flash, ≤50 ms per inference on the second core (Wi-Fi on the other). These budgets are our targets, not measurements. Note the receiver currently runs at 160 MHz with PSRAM disabled (`sdkconfig.rx`); 240 MHz and the 8 MB PSRAM are headroom if needed.

Added the model design to the proposal (same day): input is a 52 × 200 window (2 s at 100 Hz) of gain-normalized amplitude, opened 0.2 s before the motion gate fires, minus the mean of its first 10 packets (removes each room's static multipath pattern; the main bet for cross-session accuracy), int8 = 10.4 KB. Network: subcarriers as channels, 1D convs over time: conv k5/s2 →32, conv k5/s2 →32, conv k3/s2 →64, conv k3 →64, global average pool, dense → 4 (swipe, swipe_back, palm, other). ~32.3k weights (~32 KB int8), ~1.5 M MACs/window, peak activations ~14 KB. Window figure from `fig_window()` in `tools/proposal_figures.py`.

## Open questions / next steps

1. Fixed rig (phone + antenna at a set 34 cm, marked hand zone) and 3–4 sessions across times and teammates → fair leave-one-session-out test.
2. Baseline-relative inputs (subtract a quiet-period profile per session) and a short calibration step at startup.
3. Add a "non-gesture motion" class (people walking by, arm resets) so the live detector's false events get rejected.
4. Small 1D CNN on raw onset-aligned windows (52 subcarriers × 200 samples) with augmentation; check size/latency for on-device inference on the ESP32-S3.
