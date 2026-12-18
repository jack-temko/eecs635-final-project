# Wi-Fi Gesture Recognition with an ESP32-S3

EECS 635 (Embedded Machine Learning) final project. We detect hand gestures from how they disturb
Wi-Fi signals. One ESP32-S3 (**tx**) broadcasts 200 small packets per second on a 40 MHz channel; a second
ESP32-S3 (**rx**) measures the **Channel State Information (CSI)** of each one: how strongly each of 114
subcarriers arrived. A hand moving between the two changes that pattern, and each gesture changes it
differently.

```
 tx board ── USB power      34 cm       rx board ── USB ── laptop
   [▭] ════════════════════════════════════ [▭]
                    ↑ gestures here
```

No Wi-Fi network is involved: the boards talk directly (ESP-NOW) on channel 11.

## Quick start

### 1. One-time setup

Install:
- [VS Code](https://code.visualstudio.com/) + the **PlatformIO IDE** extension
- [Python 3.10+](https://www.python.org/downloads/)

Then, in a terminal in this folder:

```powershell
python -m pip install -r tools/requirements.txt
```

> ⚠️ **Windows:** keep this repo in a folder path **with no spaces**. The ESP32 build tools fail otherwise.

### 2. Flash both boards (again after every `git pull` that changes `firmware/`)

Open the **`firmware`** folder in VS Code (File → Open Folder). In PlatformIO's bottom bar, click the
environment selector and pick the role, then click **Upload** (→):

| Board | Environment | Notes |
|---|---|---|
| Transmitter | `env:tx` | After flashing it only needs USB **power** (laptop, phone charger or power bank). The LED blinks once per second while it's sending |
| Receiver | `env:rx` | Stays plugged into the laptop; this is the board the tools read from |

Flash one board at a time with only that board plugged in, so the upload can't go to the wrong board.
The first build downloads the ESP32 toolchain and takes ~5 min; later builds take ~30 s.

Both environments are fixed to **40 MHz, 200 packets/s, channel 11** (`firmware/src/config.h`). There is no
other mode. Boards with older firmware (20 MHz, ~100 packets/s) record unusable data, and the recorder
refuses to start with them.

### 3. Set up the rig

Put both boards in the printed fixture (`hardware/fixture/`): antennas face each other, 34 cm apart. Put it on
a **non-metal** table, a few cm away from the laptop and cables, and don't move it during a session.
Sit facing the long side, with one board on each side of you.

### 4. Check it works

```powershell
python tools/csi_live.py COM11
```

Use the **receiver's** COM port (`record_session.py` finds it on its own). The title should show
**~200 pkt/s** and **40 MHz**. Wave your hand between the antennas: the motion line should spike.

## Recording data (everyone, please!)

```powershell
python tools/record_session.py
```

Close `csi_live.py` first (only one program can use the board). The setup form asks for:

| Field | |
|---|---|
| **Mode** | **Endless** (default): do the gestures whenever you like and press a key after each one. **Guided**: timed trials that follow an animated hand |
| Name, location | Where you're recording, e.g. `apartment desk` |
| Hand, posture | Gesturing hand; sitting or standing |
| Reps, real-use block | Guided mode only |
| Notes | Anything different this time |

`--quick` skips the form and reuses your last answers.

**The recorder checks the rig the whole time.** A red bar appears, and the session won't start or will pause,
if the boards aren't on the current firmware, the packet rate drops below 150/s, or the USB link is lost.
A swipe that barely changed the signal gets a yellow warning right after it: press **R** to redo it.

### Gestures

Pivot at the elbow, thick part of the palm facing the beam. Rest with your forearm down, out of the gap.

| Gesture | Movement | Controls |
|---|---|---|
| **Swipe** | Rotate up into the gap, sweep from one board to the other, rotate up and out | next track |
| **Swipe + back** | Same, sweep to the other board and back, then out | previous track |
| **Palm** | Rotate up into the middle of the gap, hold still, out | pause / resume |

### Endless mode (the fastest way to collect data)

Do a gesture, then press **1** swipe · **2** swipe + back · **3** palm. **0** marks the last movement as
*not* a gesture, and **BACKSPACE** undoes a label. The screen confirms which movement each key matched, and
warns (without counting it) if it saw no movement. Big counters show how many of each you've done and which
one you're short on. It saves every 10 minutes, so stop with **ESC** whenever you like.

### Guided mode

| Screen | What to do |
|---|---|
| 🟩 Green: **GO** | Follow the white hand. It moves at the speed being recorded |
| ⬛ Gray: **Rest** | Forearm down. It shows the next gesture and a countdown, plus ✓ / ⚠ for the last one |
| 🟦 Blue | Instructions: watch the hand, press SPACE when ready |

**Keys:** `SPACE` continue · `R` redo last trial · `P` pause · `ESC` save and quit.

Sessions save to `data/<your-name>/<date>_<location>/`. **Commit and push your session folders** so everyone
can use them. To practice without the boards: `python tools/record_session.py --demo`.

## Analyzing data

```powershell
python tools/analyze_session.py data/jack/20261203_100811_eaton-classroom
python tools/gesture_live.py live COM11          # live gesture demo (calibrates first)
python tools/event_viewer.py                     # models/event_viewer.html: what the CNN sees, per movement
```

## On-chip gesture recognition (the final demo)

The receiver can recognize the gestures itself: the movement detector, the 160-step input window and
the 3-net CNN + BiGRU ensemble (int8 weights, 103 KB) all run on the XIAO ESP32-S3 (second core,
240 MHz, packet history in its 8 MB PSRAM). It blinks its own LED: swipe 1 short, swipe back 2 short,
palm 1 long. The laptop only displays what the board reports.

1. Flash the **receiver** with `env:rxchip` (instead of `env:rx`); the transmitter keeps `env:tx`. In VS
   Code pick `env:rxchip` in PlatformIO's bottom bar and Upload, or from a terminal, with only the
   receiver plugged in:

   ```powershell
   cd firmware
   & "$env:USERPROFILE\.platformio\penv\Scripts\pio.exe" run -e rxchip -t upload --upload-port COM12
   ```

2. Run the demo window (no model, no PyTorch on the laptop):

   ```powershell
   python tools/chip_demo.py COM12
   ```

   It shows **SELF-TEST PASS** (the board ran the nets on built-in test windows and matched PyTorch),
   then "measuring the room": stay still ~3 s. Then gesture. It switches the raw CSI stream off, so
   the USB link carries ~3 KB/s of results instead of ~80 KB/s of CSI (`w` toggles it to show the
   difference). Keys: `r` re-measure the room (new place or person), `t` self-test, `l` board LED,
   `m` media keys, `q` quit. `--media-keys` presses next / previous / play-pause. Gestures are saved
   to `data/live/chip_<time>/gestures.csv`.

`env:rxchip` still streams CSI like `env:rx` (until `chip_demo.py` turns it off), so the recorder and
`gesture_live.py` keep working with it. Without a board: `python tools/chip_demo.py --replay
data/meg/20261209_203438_leep-study-room` runs the board's C code on the laptop over a recording
(needs gcc, or WSL Ubuntu with gcc on Windows), and `python tools/chip_parity.py` checks that code
against the Python live tool. After retraining, run `python tools/export_chip_model.py`, then rebuild.

Serial protocol (text lines between the CSI frames): `GESTURE,<n>,<label>,<conf>,<accepted>,<4 probs>,
<dur_ms>,<pkts>,<lost>,<window_us>,<infer_us>,<queue_max>` per movement; `CHIP,<state>,<motion>,<thr>,
<rssi>,<rssi_base>,<pps>,<lost_pps>,<qdrops>,<cpu_pct>,<16 bands>` 20 times a second; commands
`SELFTEST`, `CHIPRESET`, `RAW 0|1`, `LED 0|1` (details in `firmware/src/chip_task.c`).

## What's where

```
firmware/              ESP32-S3 code (PlatformIO + ESP-IDF): env tx, env rx and env rxchip
  src/config.h         channel, 40 MHz, 200 packets/s, transmit power (shared by tx and rx)
  src/role_espnow.c    tx: broadcasts numbered packets / rx: measures their CSI
  src/csi_common.c     USB output, CSI capture, INFO / SCAN / RAW serial commands
  src/chip_infer.c     rxchip: the gesture pipeline (detector, window, CNN + BiGRU) in plain C
  src/chip_task.c      rxchip: runs it on core 1, prints GESTURE / CHIP lines, blinks the LED
  src/chip_model.h     rxchip: the exported int8 model + test windows (tools/export_chip_model.py)
hardware/fixture/      3D-printable two-board rig
tools/
  record_session.py    labeled recording: endless or guided (+ --background for idle recordings)
  csi_live.py          live heatmap + motion score
  csi_format.py        decodes CSI packets (also the 20 MHz format of old recordings)
  csi_stream.py        reads the boards' binary USB frames
  compact_session.py   trims idle stretches and gzips a session (run automatically)
  analyze_session.py   detection / segmentation / classification report
  gesture_live.py      live gesture detector: train / evaluate / live demo with quick calibration
  gesture_cnn.py       trains the deployed CNN + BiGRU ensemble (models/gesture_cnn.pt)
  chip_demo.py         demo window for the on-chip build (or --replay a recording)
  export_chip_model.py models/gesture_cnn.pt -> firmware/src/chip_model.h
  chip_parity.py       the board's C pipeline vs the Python live tool on recordings (tools/chip_sim)
  false_rate.py        false actions per hour on background recordings
  event_viewer.py      every movement of every session and what the held-out CNN made of it
  proposal_figures.py  figures for docs/proposal
  experiments/         one-off studies behind the results in docs/project_log.md
data/<person>/<session>/
  csi.csv(.gz)         every CSI packet + label + trial id
  trials.csv           guided trials: ok / redo / aborted, motion, packet rate, warnings
  events.csv           endless / self-paced key presses
  meta.json            who, where, rig, firmware, notes
docs/project_log.md    problems, fixes, decisions and results, for the final report
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Red "WRONG FIRMWARE" bar | Flash **both** boards with the current `env:tx` / `env:rx`, then restart the recorder |
| Red "LOW PACKET RATE" bar | Transmitter unpowered (LED not blinking) or far away; move away from routers / microwaves, or try another room |
| Build error about whitespace in path | Move the repo to a folder with no spaces in its path |
| Upload fails "No serial data received" | Already handled by `--no-stub` in `platformio.ini`. If it still fails, hold **BOOT**, tap **RESET**, release **BOOT**, then upload |
| Receiver locked onto the wrong transmitter (another team's rig) | Its log prints the transmitter MAC it locked to; power-cycle it with only your tx nearby |
| Upload went to the wrong board | Flash one board at a time with only that board plugged in |
| "Port busy" / can't open COM port | Close `csi_live.py`, the VS Code serial monitor, or another recorder |
| Plot window doesn't open | `python -m pip install PyQt6` |
