# Wi-Fi Gesture Recognition with an ESP32-S3

EECS 635 (Embedded Machine Learning) final project. We detect hand gestures from how they disturb
Wi-Fi signals. One ESP32-S3 (**tx**) broadcasts 100 small packets per second; a second ESP32-S3 (**rx**)
measures the **Channel State Information (CSI)** of each one, i.e. how strongly each of 64 frequency
subcarriers arrived. A hand moving between the two changes that pattern, and each gesture changes it
differently.

```
 tx board ── USB power      ~34 cm      rx board ── USB ── laptop
   [▭] ════════════════════════════════════ [▭]
                    ↑ gestures here
```

No Wi-Fi network is involved: the boards talk directly (ESP-NOW) on a fixed channel.
The original single-board setup with a phone hotspot as the transmitter still works (`rx_hotspot`).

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

### 2. Flash the two boards

Open the **`firmware`** folder in VS Code (File → Open Folder). In PlatformIO's bottom bar, click the
environment selector (it shows `env:rx` by default) and pick the role, then click **Upload** (→):

| Board | Environment | Notes |
|---|---|---|
| Transmitter | `env:tx` | Flash once, then it only needs USB **power** (laptop, phone charger or power bank). The orange LED blinks once per second while it's sending |
| Receiver | `env:rx` | Stays plugged into the laptop; this is the board the tools read from |

Flash one board at a time and unplug the other, so the upload can't go to the wrong board.
The first build downloads the ESP32 toolchain and takes ~5 min per environment; later builds take ~30 s.

Both boards use **channel 11** (`firmware/src/config.h`). If you change it, reflash **both**.

**40 MHz experiment:** flash `env:tx_40mhz` and `env:rx_40mhz` instead. You get 114 subcarriers instead of 52,
over twice the bandwidth. Both boards must match. The tools detect the mode automatically, and it shows in
the live view's title and the recorder's status bar.

<details><summary>Using a phone hotspot instead of a second board (<code>env:rx_hotspot</code>)</summary>

Copy `firmware/src/secrets.example.h` to `firmware/src/secrets.h` and fill in your hotspot's name and
password. `secrets.h` is git-ignored. Set the hotspot to **2.4 GHz**:
- **iPhone:** Personal Hotspot → turn on **Maximize Compatibility**, and keep that screen open until the board connects.
- **Android:** Hotspot → AP band → **2.4 GHz**.

School Wi-Fi (eduroam) won't work. Flash the single board with `env:rx_hotspot`, or `env:rx_hotspot_htltf`
to also capture the 802.11n training field (56 subcarriers instead of 52). Phone hotspots on 2.4 GHz almost
always use 20 MHz, so 40 MHz needs the two-board rig.
</details>

### 3. Set up the rig

- Click each antenna's small round connector onto its board (press straight down until it snaps).
- Tape both antennas to a **non-metal** surface, facing each other, **~34 cm** apart, a few cm away from
  the laptop and cables. Don't move anything during a session.
- Sit to the **side** of the tx-rx line so only your arm reaches in.

### 4. Check it works

```powershell
python tools/csi_live.py COM11
```

Use the **receiver's** COM port. The title should show **~100 pkt/s**. Wave your hand between the two
antennas: the heatmap should streak and the motion line should spike.

Not sure which port? `record_session.py` finds it automatically, or look in PlatformIO → Devices.

## Recording data (everyone, please!)

```powershell
python tools/record_session.py
```

1. Close `csi_live.py` first, since only one program can use the board at a time.
2. Fill in your name, the location, which transmitter you're using, and the tx-rx distance. Next time,
   `python tools/record_session.py --quick` skips this form and reuses your answers.
3. Sit facing the long side of the setup, so the tx-rx line runs left to right in front of you.
4. **Follow the hand on screen.** It shows a top view of the setup with your arm:

| Screen | What to do |
|---|---|
| 🟩 Green: **GO** | Move your hand exactly like the white hand. It moves at the speed being recorded |
| ⬛ Gray: **Rest** | Hands in your lap, sit back. The faint path shows the next movement, the countdown when it starts; ✓ / ⚠ shows how the last one went |
| 🟦 Blue: instructions | A new gesture: watch the hand loop, press SPACE when ready |
| 🟪 Purple: **Move around** | Free movement: walk, stretch, reach, anything except the gestures |

**Gestures** (music control). Each is recorded at three speeds, and the screen shows which one:

| Gesture | Movement | Controls |
|---|---|---|
| **Swipe** | From your lap: reach to one end, sweep along the line, drop back (direction alternates) | next track |
| **Swipe + back** | From your lap: sweep along the line and straight back, then back to your lap | previous track |
| **Palm** | From your lap: open palm into the middle of the line, hold still, back to your lap | pause / resume |

Every gesture starts and ends with your hands in your lap. If your rests are much busier than the empty room,
the screen warns you to sit back.
| **Stay still** | Hands in lap | control |
| *Free movement* | Walking, stretching, reaching (one ~45 s block per session) | should be ignored |

Each gesture's reps are done in one block, and the order of gestures and speeds is shuffled every session.

**Keys:** `SPACE` continue · `R` redo last trial · `P` pause · `ESC` save and quit.

A session takes about 6 minutes (6 reps per gesture) and saves to `data/<your-name>/<date>_<location>/`.
On the "Session saved" screen, **SPACE starts another session right away**, which is the fastest way to collect
a lot of data. **Commit and push your session folders** so everyone can use them.

Want to practice without the board? Run `python tools/record_session.py --demo`.

## Analyzing data

```powershell
python tools/analyze_session.py data/jack/20261124_094437_eecs-635-classroom-half-capacity
```

This reports how well gestures are detected and classified, and saves `analysis.png` in the session folder.
Pass several session folders to also test **training on one session and testing on another**:

```powershell
python tools/analyze_session.py data/jack/20261124_091828_home-desk data/jack/20261124_094437_eecs-635-classroom-half-capacity
```

`tools/experiments/augment.py` (same arguments) tests whether synthetic data augmentation improves cross-session accuracy.

## What's where

```
firmware/              ESP32-S3 code (PlatformIO + ESP-IDF), one codebase, three roles
  src/config.h         channel, packet rate, transmit power (shared by tx and rx)
  src/role_espnow.c    tx: broadcasts numbered packets / rx: measures their CSI
  src/role_rx_hotspot.c  single-board mode with a phone hotspot
  src/csi_common.c     USB output + CSI capture shared by all roles
  src/secrets.h        hotspot name/password, rx_hotspot only (from secrets.example.h, not committed)
tools/
  csi_format.py        decodes CSI packets for every mode (20/40 MHz, L-LTF/HT-LTF)
  csi_stream.py        reads the boards' binary USB frames
  csi_live.py          live heatmap + motion score
  record_session.py    guided, labeled recording sessions (+ --background for idle recordings)
  compact_session.py   trims idle stretches and gzips a session (run automatically)
  analyze_session.py   detection / segmentation / classification report
  gesture_live.py      live gesture detector: train / evaluate / live demo with quick calibration
  false_rate.py        false actions per hour on background recordings
  event_viewer.py      builds models/event_viewer.html: every movement of every session, what the
                       held-out CNN saw / looked at / "thought", explained in generated text
  proposal_figures.py  figures for docs/proposal
  experiments/         one-off studies behind the results in docs/project_log.md
                       (augmentation, Doppler, RSSI, phase, two-way, CNN sweeps, hand-written weights, ...)
data/<person>/<session>/
  csi.csv(.gz)         every CSI packet + label + trial id
  trials.csv           trial list with ok / redo / aborted status
  meta.json            who, where, distance, notes
docs/project_log.md    problems, fixes, decisions and results, for the final report
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Build error about whitespace in path | Move the repo to a folder with no spaces in its path |
| Upload fails "No serial data received" | Already handled by `--no-stub` in `platformio.ini`. If it still fails, hold **BOOT**, tap **RESET**, release **BOOT**, then upload |
| 0 pkt/s, receiver log says "no packets from a transmitter" | Transmitter unpowered (LED not blinking), flashed with the wrong env, or the two boards are on different channels |
| Receiver locked onto the wrong transmitter (another team's rig) | Its log prints the transmitter MAC it locked to; power-cycle it with only your tx nearby |
| Both boards' LEDs act the same / upload went to the wrong board | Flash one board at a time with only that board plugged in |
| `rx_hotspot`: 0 pkt/s, log shows `reason 201` | Board can't see the hotspot: turn it on, set to 2.4 GHz |
| `rx_hotspot`: log shows `reason 15` or `204` | Wrong Wi-Fi password in `secrets.h` |
| "Port busy" / can't open COM port | Close `csi_live.py`, the VS Code serial monitor, or another recorder |
| Plot window doesn't open | `python -m pip install PyQt6` |

## Data size

Each session is about 10 MB. Keeping data in the repo is fine up to a few hundred MB. If we get past ~30
sessions, move `data/` to Git LFS or a shared drive.
