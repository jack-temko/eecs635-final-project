"""Guided CSI recording for the music-control gestures on the two-board rig.

    python tools/record_session.py              # auto-finds the receiver board
    python tools/record_session.py COM11
    python tools/record_session.py --quick      # skip the setup form, reuse last answers
    python tools/record_session.py --endless    # gestures at your own pace, label each with 1/2/3
    python tools/record_session.py --demo       # practice run with fake data, no board
    python tools/record_session.py --cnn        # the gesture CNN checks every gesture as you go

The rig must run the current firmware (40 MHz, 200 packets/s): the recorder won't start
otherwise and shows what's wrong in red. Close csi_live.py first (one program per COM port).

GREEN screen: follow the white hand. GRAY: rest, forearm down and out of the gap; it shows
the next gesture. A swipe that barely moved the signal, or a trial with a low packet rate,
is flagged right away: press R to redo it.

CNN check (--cnn, or the box in the setup form; needs models/gesture_cnn.pt): the live movement
detector and the gesture CNN run on the stream while you record. After each gesture the screen
says whether the detector picked up the movement and what the CNN read it as ("CNN ✓ swipe 93%"
or "CNN read it as swipe + back"). A gesture the detector missed (or merged with a movement
before GO) gives no training example: redo it. A gesture the CNN misread may still be fine; redo
it if you know it was off. trials.csv gets cnn_label / cnn_conf, meta.json the agreement, and in
endless mode each label shows what the CNN thought.

Gestures (music-v4, elbow pivot):
    swipe       one pass along the line between the boards  -> next track
    swipe_back  along the line and straight back              -> previous track
    palm        palm into the middle of the gap, hold, out    -> pause / resume

Keys:  SPACE continue   R redo last trial   P pause / resume   ESC save & quit
After a session, SPACE starts the next one right away with the same setup.

Output per session: data/<person>/<YYYYmmdd_HHMMSS>_<location>/
    csi.csv     every CSI packet with the label + trial id active when it arrived
    trials.csv  one row per trial: label, pace, direction, timing, status, motion, warning
    meta.json   who / where / rig / firmware, gesture definitions, timing
"""

import argparse
import collections
import csv
import json
import math
import os
import queue
import random
import re
import sys
import threading
import time

import numpy as np
import serial
import serial.tools.list_ports
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
                             QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QSpinBox,
                             QVBoxLayout, QWidget)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csi_format  # noqa: E402
import csi_stream  # noqa: E402
import compact_session  # noqa: E402

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))

GESTURE_SET = "music-v4"   # v4: elbow-pivot technique, thick part of the palm facing the beam (v3: lap start/end)
# label: (on-screen name, how to do it, what it controls)
GESTURES = {
    "swipe": ("SWIPE", "Pivot at the elbow: rotate your forearm up into the gap, thick part of the palm facing "
              "the beam, sweep from one tower to the other, rotate up and out", "next track"),
    "swipe_back": ("SWIPE + BACK", "Pivot at the elbow: rotate up into the gap, palm facing the beam, sweep to the "
                   "other tower and back, then rotate up and out", "previous track"),
    "palm": ("PALM", "Pivot at the elbow: rotate up into the middle of the gap, palm facing the beam, hold still, "
             "rotate up and out", "pause / resume"),
}
GESTURE_KEYS = list(GESTURES)
# Each gesture's reps are split across these paces: (name, seconds for the whole movement, extra tip).
# Swipe times include ~0.6 s to reach in and ~0.6 s to drop back to the lap.
PACES = {
    "swipe": [("fast", 2.5, ""), ("normal", 3.5, ""), ("slow", 4.5, "")],
    "swipe_back": [("fast", 3.0, ""), ("normal", 4.0, ""), ("slow", 5.0, "")],
    "palm": [("short", 2.5, "hold ~1 s"), ("medium", 3.5, "hold ~2 s"), ("long", 4.5, "hold ~3 s")],
}
# Share of reps per pace. Slow swipes classified best on the rig (swipe 78% vs 65-71%,
# swipe+back 90% vs 73-86%; docs/project_log.md), so half the swipe reps are slow.
PACE_WEIGHTS = {"swipe": {"slow": 3, "normal": 2}, "swipe_back": {"slow": 3, "normal": 2}}   # slower works better live (2026-12-03)
STILL_BLOCKS, STILL_S = 3, 12.0   # still windows come from these blocks (+1 at the end), not cued trials
NEARMISS_S = 6.0                   # each everyday movement near the rig ("other", not a gesture)
NEARMISS = [
    "Reach past the rig to the laptop and back",
    "Pick up your phone, look at it, put it down",
    "Type on the laptop for a moment",
    "Take a sip of a drink (or pretend)",
    "Wave hello above the rig",
    "Stretch your arms, then rest them on the desk",
    "Lean forward and back in your chair",
    "Slide an object across the desk near the rig",
]
READY_S = 0            # no separate get-ready step: the rest screen previews what's next
REST_S, BASELINE_S = 2.0, 10
# Fixed geometry of the printed rig (hardware/fixture/fixture.scad); saved in every session's meta.json.
RIG = dict(name="fixture v1", spacing_mm=340, antenna_height_mm=100)
COLORS = {"idle": "#264653", "go": "#1b7f5b", "rest": "#3d4451", "still": "#5a5f6b", "other": "#6a4c93",
          "pause": "#8b1e1e"}
MOVING_LABELS = ("swipe", "swipe_back", "palm", "other", "selfpaced")
# The rig must run the current firmware: 40 MHz HT-LTF (384-byte CSI) at 200 packets/s.
RIG_MODE = "HT-LTF 40 MHz"
RIG_RATE = 200
MIN_RATE = 150                # below this the session is flagged (and a trial gets a warning)
MIN_SWIPE_MOTION = 1.5        # swipes on the rig reach 2.8-4.8x the rest; under 1.5x the hand likely missed the gap
NAME_OF = {"swipe": "swipe", "swipe_back": "swipe + back", "palm": "palm", "other": "not a gesture"}
CNN_NAME = {"swipe": "swipe", "swipe_back": "swipe + back", "palm_in": "palm", "other": "not a gesture"}
CNN_EXPECT = {"swipe": "swipe", "swipe_back": "swipe_back", "palm": "palm_in", "other": "other"}
CNN_MODEL = os.path.normpath(os.path.join(ROOT, "..", "models", "gesture_cnn.pt"))


# ----------------------------------------------------------------- data source
class Source:
    """Reads CSI from serial (or fakes it) on a thread and tags rows with the current label."""

    def __init__(self, port, baud, fake, follow=None):
        self.follow = follow      # second board: take label/trial from the main source
        self.fake = fake
        self.label, self.trial = "setup", -1
        self.out = None
        self.amp = collections.deque(maxlen=40)
        self.motion = collections.deque(maxlen=3000)  # (host_time, motion)
        self.count, self.rssi = 0, 0
        self.rssi_hist = collections.deque(maxlen=2000)   # last ~10 s of RSSI (resting-level check)
        self.type_counts = collections.Counter()
        self.info = {}            # firmware settings from the board's INFO reply
        self.mode = "waiting for data"
        self.det = None           # endless mode / CNN check: live movement segmenter (gesture_live.Detector)
        self.moves = collections.deque(maxlen=50)   # (start, end, CNN label, CNN confidence) of movements it found
        self.det_q = queue.SimpleQueue()            # packets for the detector thread
        self.det_t = 0.0          # time of the last packet the detector has processed
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.port, self.baud = port, baud
        self.connected = True
        self.reconnects = 0
        self.ser = None if fake else serial.Serial(port, baud, timeout=1)
        threading.Thread(target=self._run, daemon=True).start()

    def _serial_lines(self):
        """Lines from the board; survives the USB link dropping (re-opens the port until it's back)."""
        # Read in chunks: pyserial's readline() reads one byte per OS call, which can't
        # keep up with ~45 KB/s of HT-LTF lines (the board's USB buffer then overflows).
        reader = csi_stream.LineReader()     # binary frames or text lines
        while not self.stop.is_set():
            try:
                if self.ser is None:
                    self.ser = serial.Serial(self.port, self.baud, timeout=1)
                    self.connected = True
                    self.reconnects += 1
                    reader = csi_stream.LineReader()
                    print(f"USB reconnected ({self.port})")
                for ln in reader.feed(self.ser.read(self.ser.in_waiting or 1)):
                    yield ln
            except (serial.SerialException, OSError) as e:
                if self.connected:
                    print(f"USB link lost ({e}); reconnecting...")
                self.connected = False
                try:
                    if self.ser:
                        self.ser.close()
                except Exception:
                    pass
                self.ser = None
                self.stop.wait(1.0)

    def _fake_lines(self):
        k, seq, t0 = np.arange(192), 0, time.time()
        base = 35 + 15 * np.sin(k / 5)
        while not self.stop.is_set():
            time.sleep(max(0.0, t0 + seq / RIG_RATE - time.time()))  # same rate and format as the rig
            seq += 1
            a = base + np.random.randn(192) * 0.6
            if self.label in MOVING_LABELS:
                a += 12 * np.sin(k / 3 + time.time() * 9)
            ph = np.random.uniform(0, 2 * np.pi, 192)
            buf = np.empty(384, np.int8)
            buf[0::2] = np.clip(a * np.sin(ph), -127, 127)
            buf[1::2] = np.clip(a * np.cos(ph), -127, 127)
            yield f"CSI,{seq},{int((time.time() - t0) * 1e6)},-50,11,1,0,384,{buf.tobytes().hex()}\n"

    def _run(self):
        for line in (self._fake_lines() if self.fake else self._serial_lines()):
            line = line.strip()
            if line.startswith("INFO,"):      # reply to the INFO command: this firmware build's settings
                self.info = dict(kv.split("=", 1) for kv in line[5:].split(",") if "=" in kv)
                continue
            if not line.startswith("CSI,"):
                continue
            parts = line.split(",")
            raw = csi_format.decode_hex(parts[8]) if len(parts) in (9, 10) else None
            if raw is None:
                continue  # truncated / corrupted line
            try:
                rssi = int(parts[3])
            except ValueError:
                continue
            now = time.time()
            # Every packet is saved; the live motion meter follows the most common packet type.
            n = len(raw)
            self.type_counts[n] += 1
            if n == self.type_counts.most_common(1)[0][0]:
                a = csi_format.amplitudes(raw)
                if self.amp and len(self.amp[-1]) != len(a):
                    self.amp.clear()
                self.amp.append(a / (a.mean() + 1e-6))
                if len(self.amp) >= 20:
                    w = np.array(self.amp)[-20:]
                    self.motion.append((now, float((w.std(0) / (w.mean(0) + 1e-6)).mean())))
                self.mode = csi_format.mode_name(n)
                if self.det is not None:         # segmenter (+ CNN) on its own thread: never delay this one
                    self.det_q.put((now, a, rssi))
            self.count += 1
            self.rssi = rssi
            self.rssi_hist.append(rssi)
            with self.lock:
                if self.out:
                    lab = self.follow or self
                    self.out.write(f"{now:.6f},{lab.label},{lab.trial},{line[4:]}\n")
        if self.ser:
            self.ser.close()

    def start_detector(self, det):
        """Run the live movement segmenter (gesture_live.Detector, with the CNN if it has one) on its
        own thread. Packet times are taken on the reading thread, so a slow step here (closing a
        movement and classifying it takes up to ~1 s on a busy laptop) can't skew the recording."""
        self.det = det
        threading.Thread(target=self._detect, daemon=True).start()

    def _detect(self):
        while not self.stop.is_set():
            try:
                now, a, rssi = self.det_q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                d = self.det.push(now, a, rssi)
                if d:
                    self.moves.append((d["start"], d["end"], d.get("label"), d.get("conf")))
            except Exception as e:           # never let the segmenter stop recording
                print("segmenter:", e)
            self.det_t = now

    def set_output(self, path):
        """Switch to a new csi.csv (None = stop writing)."""
        with self.lock:
            if self.out:
                self.out.close()
            self.out = None
            if path:
                self.out = open(path, "w", buffering=1)
                self.out.write("host_time,label,trial,seq,esp_us,rssi,rate,sig_mode,first_word_invalid,len,data,noise_floor\n")

    def motion_between(self, t0, t1):
        return np.array([m for t, m in list(self.motion) if t0 <= t < t1])


def find_port():
    for p in serial.tools.list_ports.comports():
        if p.vid == 0x303A:
            return p.device
    return None


# ----------------------------------------------------------------- setup dialog
class SetupDialog(QDialog):
    """Only what can change between sessions. The rig itself (two ESP32 boards, 34 cm apart,
    40 MHz) is fixed and saved in every meta.json automatically."""

    def __init__(self, last):
        super().__init__()
        self.setWindowTitle("New recording")
        self.setMinimumWidth(460)
        f = QFormLayout(self)
        self.mode = QComboBox()
        self.mode.addItems(["Endless - your own pace, label each with 1/2/3", "Guided - timed trials"])
        self.mode.setCurrentIndex(0 if last.get("mode", "endless") == "endless" else 1)
        self.name = QLineEdit(last.get("person", ""))
        self.location = QLineEdit(last.get("location", ""))
        self.location.setPlaceholderText("e.g. apartment desk, EECS lab")
        self.hand = QComboBox()
        self.hand.addItems(["right", "left"])
        self.hand.setCurrentText(last.get("hand", "right"))
        self.posture = QComboBox()
        self.posture.addItems(["sitting", "standing"])
        self.posture.setCurrentText(last.get("posture", "sitting"))
        self.reps = QSpinBox()
        self.reps.setRange(1, 30)
        self.reps.setValue(last.get("reps", 8))
        self.reps.setSuffix(" per gesture")
        self.selfpaced_s = QSpinBox()
        self.selfpaced_s.setRange(0, 600)
        self.selfpaced_s.setSingleStep(30)
        self.selfpaced_s.setSuffix(" s  (0 = skip)")
        self.selfpaced_s.setValue(last.get("selfpaced_s", 90))
        self.notes = QLineEdit("")
        self.notes.setPlaceholderText("anything different this time: rig moved, someone else in the room, ...")
        self.cnn = QCheckBox("check each gesture with the gesture CNN as you go")
        self.cnn.setChecked(bool(last.get("cnn")) and os.path.exists(CNN_MODEL))
        self.cnn.setEnabled(os.path.exists(CNN_MODEL))
        if not os.path.exists(CNN_MODEL):
            self.cnn.setToolTip("no models/gesture_cnn.pt - train it with tools/gesture_cnn.py train")
        f.addRow("Mode", self.mode)
        f.addRow("Your name", self.name)
        f.addRow("Location", self.location)
        f.addRow("Gesturing hand", self.hand)
        f.addRow("Posture", self.posture)
        f.addRow("Reps", self.reps)
        f.addRow("Real-use block", self.selfpaced_s)
        f.addRow("Notes", self.notes)
        f.addRow("CNN check", self.cnn)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self._mode_changed()
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setDefault(True)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _mode_changed(self):
        guided = self.mode.currentIndex() == 1       # reps and the real-use block only apply to guided
        self.reps.setEnabled(guided)
        self.selfpaced_s.setEnabled(guided)

    def _ok(self):
        if not self.name.text().strip() or not self.location.text().strip():
            QMessageBox.warning(self, "Missing info", "Please fill in your name and the location.")
            return
        self.accept()

    def values(self):
        return dict(mode="endless" if self.mode.currentIndex() == 0 else "guided",
                    person=self.name.text().strip(), location=self.location.text().strip(),
                    hand=self.hand.currentText(), posture=self.posture.currentText(),
                    reps=self.reps.value(), selfpaced_s=self.selfpaced_s.value(),
                    notes=self.notes.text().strip(), cnn=self.cnn.isChecked())


def slug(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "x"


# ----------------------------------------------------------------- session plan
# Every step has a `view` telling the diagram what to draw:
#   rig      just the setup            still   hand resting, "stay still"
#   demo     gesture looping (instructions)
#   go       gesture played once over exactly the recording window
#   preview  next gesture's path faint, hand waiting at its start (during rest)
#   free     free-movement phase
def wait_group(title, sub, view="rig", label="idle", color="idle", kind="wait", **extra):
    return dict(kind=kind, steps=[dict(wait=True, label=label, color=color, title=title, sub=sub, view=view,
                                       **extra)])


def describe(step):
    """Fixed-format one-line description of a gesture step."""
    name = GESTURES[step["g"]][0]
    parts = [name, step["pace"][2] or step["pace"][0]]
    if step["g"] in ("swipe", "swipe_back"):
        parts.append("left → right" if step["dir"] > 0 else "right → left")
    if not step.get("rep"):
        parts.append("redo")
    return "   ·   ".join(parts)


def build_plan(cfg, first):
    """List of groups; each group is a list of steps. A group is redone as a unit.

    music-v3 (2026-12-03): all gesture trials in one SHUFFLED order (blocked order let
    slow drift line up with a gesture), still windows come from a few STILL blocks
    instead of cued "stay still" trials, a guided NEAR-MISS block of everyday movements
    near the rig, free movement, and a self-paced REAL-USE block at the end.
    """
    groups = []
    if first:
        groups.append(wait_group(
            "Welcome",
            "Sit like the picture, one board on each side of you.\n"
            "GREEN: follow the white hand.   GRAY: rest, forearm down and out of the gap.\n"
            "Mistake? Press R.     Press SPACE to start.", view="rig", kind="intro"))
        for g in GESTURE_KEYS:      # one slow demo per gesture, first session only
            name, how, action = GESTURES[g]
            groups.append(wait_group(f"Gesture: {name}", f"{how}  ({action})\nWatch the hand, then press SPACE.",
                                     view="demo", kind="gesture_intro", g=g, demo_pace=PACES[g][1], dir=1))
    groups.append(dict(kind="empty", steps=[
        dict(label="rest", color="rest", dur=3, title="Get comfortable", sub="Room recording is next",
             view="still"),
        dict(label="empty", color="still", dur=BASELINE_S, title="STAY STILL",
             sub=f"Recording the empty room for {BASELINE_S} s - forearm down, out of the gap", view="still")]))

    # every gesture rep, paces spread evenly, then the whole list shuffled
    trials = []
    for g in GESTURE_KEYS:
        paces = [p for p in PACES[g] for _ in range(PACE_WEIGHTS.get(g, {}).get(p[0], 1))]
        random.shuffle(paces)
        for i in range(cfg["reps"]):
            trials.append((g, paces[i % len(paces)]))
    random.shuffle(trials)
    seen = collections.Counter()
    n = len(trials)
    breaks = {round(n * k / (STILL_BLOCKS + 1)): "still" for k in range(1, STILL_BLOCKS + 1)}
    breaks[n // 2] = "nearmiss+other"
    lead = True
    for i, (g, pace) in enumerate(trials):
        for kind in breaks.get(i, "").split("+"):
            if kind == "still":
                groups.append(still_group())
            elif kind == "nearmiss" and cfg.get("nearmiss", True):
                groups += nearmiss_groups()
            elif kind == "other" and cfg["other_s"] > 0:
                groups += other_groups(cfg["other_s"])
            if kind:
                lead = True
        if lead:
            groups.append(dict(kind="lead", steps=[dict(label="rest", color="rest", dur=REST_S + 0.5,
                                                        title="Get ready", sub="", view="preview")]))
            lead = False
        seen[g] += 1
        groups.append(gesture_group(g, pace, rep=(seen[g], cfg["reps"]), direction=1 if seen[g] % 2 else -1))
    groups.append(still_group())
    if cfg.get("selfpaced_s", 0) > 0:
        groups += selfpaced_groups(cfg["selfpaced_s"])
    groups.append(dict(kind="done", steps=[dict(wait=True, label="idle", color="go", title="Session saved",
                                                sub="SPACE = record another session right away     ESC = quit",
                                                view="rig")]))
    return groups


def background_plan(cfg, first):
    """--background: no gestures, just hours of ordinary life near the rig, for measuring
    false triggers per hour. Saved in chunks of cfg["background_min"] minutes (each its own
    session folder, so files stay small); chunks follow each other until ESC."""
    minutes = cfg["background_min"]
    groups = []
    if first:
        groups.append(wait_group(
            "Background recording",
            "Leave this running while you do normal things near the rig: work, type, eat, walk around,\n"
            "have people over. Do NOT do the gestures. If you do one by accident (or anything you\n"
            "think might look like one), press M right after.\n"
            f"Saved every {minutes} min. ESC stops.   Press SPACE to start.", view="free", kind="intro"))
    groups.append(dict(kind="background", steps=[dict(
        label="background", color="other", dur=minutes * 60, title="BACKGROUND RECORDING",
        sub="Live normally near the rig - no gestures.   M = I just did something gesture-like   ESC = stop",
        view="free", background=True)]))
    groups.append(dict(kind="done", steps=[dict(label="idle", color="rest", dur=0.5, title="Saving chunk...",
                                                sub="", view="rig")]))
    return groups


def endless_plan(cfg, first):
    """--endless: gestures at your own pace for as long as you like, each labeled with a key
    right after. Saved in chunks of cfg["endless_min"] minutes; counts carry across chunks."""
    minutes = cfg["endless_min"]
    groups = []
    if first:
        groups.append(wait_group(
            "Endless mode",
            "Do the gestures whenever you like, in any order, at your natural speed. Right after each one\n"
            "press  1 = swipe   2 = swipe + back   3 = palm.   0 = that movement was NOT a gesture.\n"
            "BACKSPACE undoes the last label. Rest your forearm out of the gap between gestures.\n"
            f"Saved every {minutes} min. ESC stops.   Press SPACE to start.", view="rig", kind="intro"))
    groups.append(dict(kind="endless", steps=[dict(
        label="selfpaced", color="go", dur=minutes * 60, title="ENDLESS", sub="", view="rig",
        selfpaced=True, endless=True)]))
    groups.append(dict(kind="done", steps=[dict(label="idle", color="rest", dur=0.5, title="Saving chunk...",
                                                sub="", view="rig")]))
    return groups


ENDLESS_KEYS = {"1": "swipe", "2": "swipe_back", "3": "palm", "0": "other"}
ENDLESS_LOOKBACK_S = 6.0      # a label belongs to the latest movement that ended in the last 6 s


def still_group():
    return dict(kind="still", steps=[
        dict(label="rest", color="rest", dur=2, title="Stay still next", sub="Forearm down, out of the gap", view="still"),
        dict(label="still", color="still", dur=STILL_S, title="STAY STILL",
             sub=f"Forearm down, out of the gap, sit normally for {STILL_S:g} s", view="still")])


def nearmiss_groups():
    prompts = list(NEARMISS)
    random.shuffle(prompts)
    groups = [wait_group("Everyday movements",
                         "Next: everyday movements NEAR the rig that should NOT count as gestures.\n"
                         f"Do each one naturally for {NEARMISS_S:g} s. Press SPACE to start.", view="free",
                         label="rest")]
    for p in prompts:
        groups.append(dict(kind="nearmiss", steps=[
            dict(label="rest", color="rest", dur=1.5, title="Next: " + p, sub="", view="free"),
            dict(label="other", color="other", dur=NEARMISS_S, title=p.upper(), sub="Not a gesture - just do it naturally",
                 view="free", nearmiss=p)]))
    return groups


def selfpaced_groups(seconds):
    return [
        wait_group("Use it for real",
                   f"For {seconds} s, do gestures WHENEVER you like, in any order, with pauses - like you would\n"
                   "with music playing. Right after each one press 1 = swipe, 2 = swipe + back, 3 = palm.\n"
                   "Move naturally in between. Press SPACE to start.", view="rig", label="rest"),
        dict(kind="selfpaced", steps=[dict(label="selfpaced", color="go", dur=seconds, title="USE IT FOR REAL",
                                           sub="Gesture any time, then press  1 swipe   2 swipe + back   3 palm",
                                           view="rig", selfpaced=True)]),
    ]


def other_groups(seconds):
    return [
        wait_group("Free movement",
                   f"Get up and move around for {seconds} s: walk, stretch, reach for things, pick something\n"
                   "up, sit back down. Anything except the gestures. The screen turns gray when time is up.\n\n"
                   "Press SPACE to start.", view="free", label="rest"),
        dict(kind="other", steps=[dict(label="other", color="other", dur=seconds, title="MOVE AROUND",
                                       sub="Walk, stretch, reach, fidget - anything but the gestures",
                                       view="free")]),
        wait_group("Sit back down", "Get back in position, then press SPACE to continue.",
                   view="rig", label="idle", color="rest"),   # waiting to sit back down: not free movement
    ]


def gesture_group(g, pace, rep=None, direction=1):
    common = dict(g=g, pace=pace, rep=rep, dir=direction)
    return dict(kind="gesture", label=g, pace=pace, dir=direction, steps=[
        dict(label=g, color="go", dur=pace[1], title="GO - follow the hand", go=True, view="go", **common),
        dict(label="rest", color="rest", dur=REST_S, title="Rest", feedback=True, view="preview", **common),
    ])


# ----------------------------------------------------------------- diagram
def ease(p):
    p = min(1.0, max(0.0, p))
    return p * p * (3 - 2 * p)


# Top view in unit coordinates: x 0..1 left to right, y 0..1 top to bottom.
TX, RX = (0.14, 0.38), (0.86, 0.38)
LINE_Y = 0.38
REST_POS = (0.5, 0.80)
SHOULDER = (0.5, 0.97)


def _lerp(p0, p1, q):
    return (p0[0] + (p1[0] - p0[0]) * q, p0[1] + (p1[1] - p0[1]) * q)


def hand_at(g, p, dur, direction):
    """Hand position for gesture g at progress p (0..1) of a window lasting dur seconds.

    Every gesture starts and ends in the lap (REST_POS): ~0.6 s to reach in,
    the movement itself, ~0.6 s to drop back.
    """
    left, right = 0.24, 0.76
    a, b = ((left, LINE_Y), (right, LINE_Y)) if direction > 0 else ((right, LINE_Y), (left, LINE_Y))
    if g in ("swipe", "swipe_back"):
        reach = min(0.3, 0.6 / max(dur, 0.1))
        if p < reach:
            return _lerp(REST_POS, a, ease(p / reach))
        if p > 1 - reach:
            end = b if g == "swipe" else a
            return _lerp(end, REST_POS, ease((p - (1 - reach)) / reach))
        q = (p - reach) / (1 - 2 * reach)               # 0..1 over the sweep itself
        if g == "swipe":
            return _lerp(a, b, ease(q))
        return _lerp(a, b, ease(q * 2) if q < 0.5 else 1 - ease(q * 2 - 1))
    if g == "palm":
        move = min(0.35, 0.6 / max(dur, 0.1))      # ~0.6 s in, ~0.6 s out
        if p < move:
            q = ease(p / move)
        elif p > 1 - move:
            q = 1 - ease((p - (1 - move)) / move)
        else:
            q = 1.0
        target = (0.5, LINE_Y + 0.02)
        return (REST_POS[0] + (target[0] - REST_POS[0]) * q, REST_POS[1] + (target[1] - REST_POS[1]) * q)
    return REST_POS


def start_pos(g, direction):
    return REST_POS      # every gesture starts from the lap


class Diagram(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(280)
        self.view, self.g, self.dur, self.dir, self.t0 = "rig", None, 1.0, 1, time.time()
        self.tx_label = "transmitter"
        self.rx_left = False      # receiver drawn on the left (as seen from your seat)

    def show_view(self, view, g=None, dur=1.0, direction=1):
        self.view, self.g, self.dur, self.dir, self.t0 = view, g, dur, direction, time.time()
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        # Keep a fixed 2:1 drawing area, centered, whatever the window size.
        W = min(self.width(), self.height() * 2.0)
        H = W / 2.0
        ox, oy = (self.width() - W) / 2, (self.height() - H) / 2

        def pt(xy):
            return QPointF(ox + xy[0] * W, oy + xy[1] * H)

        white = QColor(255, 255, 255)
        faint = QColor(255, 255, 255, 70)
        mid = QColor(255, 255, 255, 150)
        font = QFont("Segoe UI", max(10, int(H * 0.035)))
        p.setFont(font)

        # the link
        p.setPen(QPen(faint, max(2, H * 0.006), Qt.PenStyle.DashLine))
        p.drawLine(pt(TX), pt(RX))
        left_name, right_name = ("receiver", self.tx_label) if self.rx_left else (self.tx_label, "receiver")
        for xy, name in ((TX, left_name), (RX, right_name)):
            r = QRectF(pt(xy).x() - W * 0.035, pt(xy).y() - H * 0.07, W * 0.07, H * 0.14)
            p.setPen(QPen(white, 2))
            p.setBrush(QColor(255, 255, 255, 40))
            p.drawRoundedRect(r, 6, 6)
            p.setPen(mid)
            p.drawText(QRectF(r.center().x() - W * 0.1, r.bottom() + 4, W * 0.2, H * 0.06),
                       Qt.AlignmentFlag.AlignHCenter, name)
        # you
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 45))
        p.drawEllipse(pt((0.5, 1.08)), W * 0.09, H * 0.16)
        p.setPen(mid)
        p.drawText(QRectF(pt((0.62, 0.9)), pt((0.8, 0.99))), Qt.AlignmentFlag.AlignLeft, "you")

        g, now = self.g, time.time()
        if self.view in ("go", "preview", "demo") and g:
            if g != "none":
                # the path, faint, with an arrow at the end
                path = QPainterPath(pt(hand_at(g, 0, self.dur, self.dir)))
                for i in range(1, 61):
                    path.lineTo(pt(hand_at(g, i / 60, self.dur, self.dir)))
                p.setPen(QPen(faint, max(3, H * 0.012), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(path)
                if g in ("swipe", "swipe_back"):
                    # arrow at the far end of the sweep, pointing in the sweep direction
                    tip_x = 0.76 if self.dir > 0 else 0.24
                    self._arrow(p, pt((tip_x - 0.05 * self.dir, LINE_Y)), pt((tip_x, LINE_Y)), faint, H)
            if self.view == "go":
                prog = min(1.0, (now - self.t0) / max(self.dur, 0.1))
                self._hand(p, pt(hand_at(g, prog, self.dur, self.dir)), white, H, pt)
            elif self.view == "demo":
                period = self.dur + 1.0
                prog = min(1.0, ((now - self.t0) % period) / self.dur)
                self._hand(p, pt(hand_at(g, prog, self.dur, self.dir)), white, H, pt)
            else:  # preview: ghost hand waiting at the start, pulsing
                pulse = 0.5 + 0.5 * math.sin(now * 6)
                ghost = QColor(255, 255, 255, int(90 + 80 * pulse))
                self._hand(p, pt(start_pos(g, self.dir)), ghost, H, pt)
        elif self.view == "free":
            p.setPen(white)
            p.setFont(QFont("Segoe UI", max(12, int(H * 0.06)), QFont.Weight.Bold))
            p.drawText(QRectF(ox, oy + H * 0.5, W, H * 0.2), Qt.AlignmentFlag.AlignCenter,
                       "walk · stretch · reach · fidget")
        else:  # rig / still
            self._hand(p, pt(REST_POS), QColor(255, 255, 255, 120 if self.view == "rig" else 200), H, pt)
        p.end()

    def _hand(self, p, at, color, H, pt):
        p.setPen(QPen(QColor(color.red(), color.green(), color.blue(), int(color.alpha() * 0.6)),
                      max(6, H * 0.035), Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(pt(SHOULDER), at)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawEllipse(at, H * 0.05, H * 0.05)

    @staticmethod
    def _arrow(p, a, b, color, H):
        dx, dy = b.x() - a.x(), b.y() - a.y()
        n = math.hypot(dx, dy) or 1
        ux, uy = dx / n, dy / n
        s = H * 0.04
        tip = QPointF(b.x() + ux * s * 0.6, b.y() + uy * s * 0.6)
        left = QPointF(tip.x() - ux * s - uy * s * 0.6, tip.y() - uy * s + ux * s * 0.6)
        right = QPointF(tip.x() - ux * s + uy * s * 0.6, tip.y() - uy * s - ux * s * 0.6)
        path = QPainterPath(tip)
        path.lineTo(left)
        path.lineTo(right)
        path.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawPath(path)


# ----------------------------------------------------------------- main window
class Recorder(QWidget):
    def __init__(self, src, cfg, autopilot=False, src2=None):
        super().__init__()
        self.src, self.cfg, self.autopilot = src, cfg, autopilot
        self.src2 = src2
        self.session_no = 0
        self.rate, self._last_count, self._last_rate_t = 0.0, 0, time.time()
        self._dead_s = 0
        self.cnn = None
        if cfg.get("cnn"):
            import gesture_cnn
            self.cnn = gesture_cnn.LiveCNN(cfg["cnn"])
            print(f"CNN check on: {len(self.cnn.nets)} nets from {cfg['cnn']}")
        if cfg.get("endless_min") or self.cnn:
            import gesture_live
            self.gl = gesture_live
            src.start_detector(gesture_live.Detector(None, self.cnn))
        if cfg.get("endless_min"):
            self.endless = dict(t0=None, counts=collections.Counter(), log=[], last_press=0.0, msg="", pending=[])

        self.setWindowTitle("CSI recording")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(40, 24, 40, 16)
        lay.setSpacing(6)

        def label(size, bold=False, height=None, align=Qt.AlignmentFlag.AlignCenter):
            w = QLabel()
            w.setFont(QFont("Segoe UI", size, QFont.Weight.Bold if bold else QFont.Weight.Normal))
            w.setAlignment(align)
            if height:
                w.setFixedHeight(height)
            return w

        # Fixed slots, top to bottom. Only their text changes.
        self.top = label(14, height=30, align=Qt.AlignmentFlag.AlignLeft)
        self.diagram = Diagram()
        self.diagram.rx_left = cfg.get("rx_side", "left") == "left"
        self.state = label(40, bold=True, height=66)
        self.detail = QLabel()
        self.detail.setFont(QFont("Consolas", 20, QFont.Weight.Bold))
        self.detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail.setFixedHeight(40)
        self.sub = label(16, height=110)
        self.sub.setWordWrap(True)
        self.fb = label(18, bold=True, height=56)
        self.fb.setWordWrap(True)
        self.alert = label(15, bold=True)        # rig problems: wrong firmware, low packet rate, USB lost
        self.alert.setWordWrap(True)
        self.alert.setStyleSheet("background: #c0392b; color: white; padding: 8px; border-radius: 6px;")
        self.alert.setVisible(False)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(14)
        self.status = QLabel()
        self.status.setFont(QFont("Consolas", 11))
        self.meter = QProgressBar()
        self.meter.setRange(0, 100)
        self.meter.setTextVisible(False)
        self.meter.setFixedWidth(160)
        self.meter.setFixedHeight(12)
        bottom = QHBoxLayout()
        bottom.addWidget(self.status, 1)
        bottom.addWidget(QLabel("motion"))
        bottom.addWidget(self.meter)

        lay.addWidget(self.top)
        lay.addWidget(self.diagram, 1)
        lay.addWidget(self.state)
        lay.addWidget(self.detail)
        lay.addWidget(self.sub)
        lay.addWidget(self.fb)
        lay.addWidget(self.alert)
        lay.addWidget(self.bar)
        lay.addLayout(bottom)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)
        self.start_session()

    # -- sessions
    def request_info(self):
        for src in (self.src, self.src2):
            if src and src.ser is not None:
                try:
                    src.ser.write(b"INFO\n")
                except Exception:
                    pass

    def rig_problem(self):
        """What's wrong with the rig right now (None if it's fine). Checked continuously."""
        if not self.src.connected:
            return "USB disconnected - reconnecting... (check the cable to the receiver board)"
        if self.src.count < 50:
            return None if time.time() - self._t_start < 3 else "No data from the receiver board - is it plugged in and flashed?"
        bw = self.src.info.get("bandwidth_mhz")
        if self.src.mode != RIG_MODE or (bw and bw != "40"):
            what = f"{bw} MHz" if bw and bw != "40" else self.src.mode
            return (f"WRONG FIRMWARE: the boards are sending {what}, not 40 MHz. Flash BOTH boards with the "
                    "current firmware (PlatformIO env tx on the transmitter, rx on the receiver), then restart.")
        hz = self.src.info.get("tx_rate_hz")
        if hz and hz != str(RIG_RATE):
            return f"WRONG FIRMWARE: {hz} packets/s instead of {RIG_RATE}. Flash both boards with the current firmware."
        if self.rate < MIN_RATE and time.time() - self._t_start > 4:
            return (f"LOW PACKET RATE: {self.rate:.0f}/s (should be ~{RIG_RATE}). Is the transmitter powered and "
                    "flashed? Move the boards away from other Wi-Fi gear, or try another room.")
        return None

    def rest_rssi(self):
        """The rig's resting RSSI (saved in meta.json): 75th percentile of the last ~10 s (a hand in
        the beam only lowers it). Jack's Dec 3 rig: -22 to -25 dBm; the Dec 7-8 rigs: -30 to -33."""
        h = self.src.rssi_hist
        return float(np.percentile(h, 75)) if len(h) >= 1000 else None

    def start_session(self):
        self.session_no += 1
        self._t_start = getattr(self, "_t_start", time.time())
        self.request_info()
        self.outdir = os.path.join(ROOT, "demo" if self.src.fake else slug(self.cfg["person"]),
                                   time.strftime("%Y%m%d_%H%M%S_") + slug(self.cfg["location"]))
        os.makedirs(self.outdir, exist_ok=True)
        json.dump(dict(self.cfg, demo=self.src.fake,
                       start_time=time.strftime("%Y-%m-%d %H:%M:%S"),
                       gesture_set="background" if self.cfg.get("background_min") else GESTURE_SET,
                       mode="endless" if self.cfg.get("endless_min") else
                       "background" if self.cfg.get("background_min") else "prompted",
                       gestures={k: dict(name=v[0], how=v[1], action=v[2]) for k, v in GESTURES.items()},
                       paces={k: [dict(name=p[0], go_s=p[1], tip=p[2]) for p in v] for k, v in PACES.items()},
                       timing=dict(ready_s=READY_S, rest_s=REST_S, baseline_s=BASELINE_S),
                       order="blocked by gesture, gesture and pace order shuffled per session"),
                  open(os.path.join(self.outdir, "meta.json"), "w"), indent=2)
        self.packets_at_start = self.src.count
        self.src.set_output(os.path.join(self.outdir, "csi.csv"))
        if self.src2:   # trx rig: the other board's view of the same link
            self.src2.set_output(os.path.join(self.outdir, "csi_b.csv"))
        plan = (background_plan if self.cfg.get("background_min") else
                endless_plan if self.cfg.get("endless_min") else build_plan)
        self.groups = plan(self.cfg, first=self.session_no == 1)
        self.n_gesture = sum(g["kind"] == "gesture" for g in self.groups)
        self.gi, self.si = 0, 0
        self.paused = False
        self.trial_id = -1
        self.trials = []
        self.low_trials = 0
        self.cur = None
        self.feedback = ""
        self._saved = False
        self.baseline, self.noisy, self.noise_msg = None, 0, ""
        self.enter_step()

    def end_session(self):
        """Close out the current session's files. Safe to call twice."""
        if self._saved:
            return
        self._saved = True
        if self.cur and self.cur["status"] == "in_progress":
            self.cur["status"] = "aborted"
            self.cur["end"] = time.time()
        self.src.label, self.src.trial = "idle", -1
        self.save_trials(force=True)
        packets = self.src.count - self.packets_at_start
        self.src.set_output(None)
        if self.src2:
            self.src2.set_output(None)
        meta_path = os.path.join(self.outdir, "meta.json")
        meta = json.load(open(meta_path))
        counts = collections.Counter(t["label"] for t in self.trials if t["status"] == "ok")
        if self.src.info:
            meta["firmware"] = self.src.info
        if self.src2 and self.src2.info:
            meta["firmware_b"] = self.src2.info
        if self.cnn is not None:
            ok = [t for t in self.trials if t["status"] == "ok" and "cnn_label" in t]
            agree = collections.Counter(t["label"] for t in ok if t["cnn_label"] == CNN_EXPECT[t["label"]]
                                        and t.get("cnn_conf", 0) >= self.cnn.min_conf)
            seen = collections.Counter(t["label"] for t in ok if t["cnn_label"])
            allg = collections.Counter(t["label"] for t in ok)
            meta["cnn_check"] = {g: dict(trials=allg[g], detected=seen[g], cnn_right=agree[g]) for g in allg}
            if ok:
                print(f"  CNN check: detector found {sum(seen.values())}/{len(ok)} gestures, CNN right on "
                      f"{sum(agree.values())}/{len(ok)}  ("
                      + ", ".join(f"{NAME_OF[g]} {agree[g]}/{allg[g]}" for g in allg) + ")")
            if self.cfg.get("endless_min") and self.endless.get("cnn"):
                e = self.endless["cnn"]
                meta["cnn_check"] = dict(labeled_so_far=e["n"], cnn_agreed_so_far=e["agree"])
                print(f"  CNN check: agreed with {e['agree']}/{e['n']} of your labels")
        if self.rest_rssi() is not None:
            meta["rest_rssi_dbm"] = round(self.rest_rssi())
        meta.update(end_time=time.strftime("%Y-%m-%d %H:%M:%S"), packets=packets, csi_mode=self.src.mode,
                    packet_types={csi_format.mode_name(n): c for n, c in self.src.type_counts.items()},
                    ok_trials=dict(counts), redo_or_aborted=sum(t["status"] != "ok" for t in self.trials))
        json.dump(meta, open(meta_path, "w"), indent=2)
        print(f"Session {self.session_no}: saved {packets} packets to {self.outdir}")
        print("  OK trials:", dict(counts))
        bad = [t for t in self.trials if t["status"] == "ok" and t.get("warning")]
        if bad:
            print(f"  WARNING: {len(bad)} trials kept despite a warning (low motion / packet rate) - check them")
        # drop long idle stretches and gzip (a 40 MHz / 200 Hz session is ~10x the 20 MHz size);
        # a non-daemon thread so quitting waits for it to finish
        threading.Thread(target=self._compact, args=(self.outdir,)).start()

    @staticmethod
    def _compact(path):
        try:
            compact_session.compact(path)
        except Exception as e:
            print(f"  couldn't compact {path}: {e} (run tools/compact_session.py on it later)")

    # -- plan navigation
    @property
    def group(self):
        return self.groups[self.gi]

    @property
    def step(self):
        return self.group["steps"][self.si]

    def next_go_step(self):
        """The next step that records a gesture (for the rest-screen preview)."""
        for g in self.groups[self.gi + 1:]:
            if g["kind"] == "gesture":
                return g["steps"][0]
            if g["kind"] not in ("lead",):
                return None
        return None

    def enter_step(self):
        s = self.step
        if self.si == 0 and self.group["kind"] == "gesture":
            self.trial_id += 1
            pace = self.group["pace"]
            self.cur = dict(trial=self.trial_id, label=self.group["label"], pace=pace[0], go_s=pace[1],
                            direction=self.group["dir"] if self.group["label"] in ("swipe", "swipe_back") else "",
                            start=time.time(), go_start=None, go_end=None, end=None, status="in_progress",
                            motion_ratio="")
            self.trials.append(self.cur)
            self.feedback = ""
        if self.group["kind"] != "gesture":
            self.cur = None
        self.src.label = s["label"]
        self.src.trial = self.trial_id if self.cur else -1
        if s.get("go") and self.cur:
            self.cur["go_start"] = time.time()
        self.step_t0 = time.time()
        self.fb.setText(self.feedback_text() if s.get("feedback") or s["view"] == "preview" else self.noise_msg)
        self.render()
        self.save_trials()
        if self.group["kind"] == "done":
            self.end_session()
            if (self.cfg.get("background_min") or self.cfg.get("endless_min")) and not getattr(self, "_quitting", False):
                QTimer.singleShot(200, self.start_session)     # next background / endless chunk

    def next_step(self):
        s = self.step
        now = time.time()
        if s.get("go") and self.cur:
            self.cur["go_end"] = now
        if s["label"] == "empty" and not s.get("wait"):
            m = self.src.motion_between(now - BASELINE_S + 1, now)
            self.baseline = float(np.median(m)) if m.size > 20 else None
        if s["label"] == "rest" and not s.get("wait") and self.baseline:
            self.check_rest(self.src.motion_between(self.step_t0 + 0.5, now))
        if s.get("feedback"):
            self.check_cnn(final=True)
        self.si += 1
        if self.si >= len(self.group["steps"]):
            if self.cur and self.cur["status"] == "in_progress":
                self.cur["status"] = "ok"
                self.cur["end"] = time.time()
            self.gi += 1
            self.si = 0
        self.enter_step()

    # -- setup check: rests should look like the empty room
    def check_rest(self, m):
        """Warn after 3 rests in a row that are much busier than the empty-room baseline."""
        if m.size < 20:
            return
        ratio = float(np.median(m)) / (self.baseline + 1e-6)
        if self.cur is not None:
            self.cur["rest_ratio"] = round(ratio, 2)
        self.noisy = self.noisy + 1 if ratio > 2.0 else 0
        self.noise_msg = (f"⚠ Rests are {ratio:.1f}× busier than the empty room - sit back, hands in lap, "
                          "nothing moving near the setup" if self.noisy >= 3 else "")

    def feedback_text(self):
        return "   ".join(x for x in (self.feedback, self.noise_msg) if x)

    # -- feedback: did the trial contain motion?
    def check_trial(self):
        c = self.cur
        if not c or c.get("checked") or not c["go_start"]:
            return
        c["checked"] = True
        before = self.src.motion_between(c["go_start"] - 1.5, c["go_start"])   # the rest before GO
        during = self.src.motion_between(c["go_start"], (c["go_end"] or time.time()) + 0.5)
        c["pkt_rate"] = round(self.rate)
        if before.size < 20 or during.size < 20:
            self.feedback = "⚠ Missing data for this trial - press R to redo"
            self.fb.setText(self.feedback)
            return
        ratio = np.percentile(during, 90) / (np.median(before) + 1e-6)
        c["motion_ratio"] = round(float(ratio), 2)
        problems = []
        if c["pkt_rate"] < MIN_RATE:
            problems.append(f"only {c['pkt_rate']} packets/s")
        if c["label"] in ("swipe", "swipe_back") and ratio < MIN_SWIPE_MOTION:
            problems.append("barely any motion - did your hand go through the gap between the boards?")
        c["warning"] = "; ".join(problems)
        if problems:
            self.low_trials += 1
            self.feedback = "⚠ " + "; ".join(problems) + "  -  press R to redo"
        else:
            self.feedback = "✓"
        self.fb.setText(self.feedback_text())
        self.fb.setStyleSheet("color: #ffd166;" if problems else "")

    # -- CNN check: did the live detector pick up the gesture, and what does the CNN read it as?
    def check_cnn(self, final=False):
        """Runs during the rest after a trial. The trial's movement is the first one the detector
        found starting in [GO - 1 s, GO end + 1.5 s] (gesture_live.owner: how training data is
        labeled); the detector reports it QUIET_END s after the motion stops."""
        c = self.cur
        if self.cnn is None or not c or not c.get("checked") or c.get("cnn_done") or not c["go_end"]:
            return
        lo, hi = c["go_start"] - 1.0, c["go_end"] + 1.5
        mine = [m for m in list(self.src.moves) if lo <= m[0] <= hi]
        if not mine:
            # The detector posts a movement QUIET_END s after it ends. Judge on the detector's own
            # clock (it may lag the packets a little): idle, and past the point where anything
            # moving until 0.3 s after GO ended would have been posted.
            det = self.src.det
            waiting = det.state == "event" or self.src.det_t < c["go_end"] + 0.3 + self.gl.QUIET_END
            if waiting and not final:
                return                                   # still moving, or not reported yet
            c["cnn_done"] = True
            c["cnn_label"] = ""
            if waiting:                                  # rest over and still moving: no verdict
                print(f"  trial {c['trial']} {c['label']}: still moving when the rest ended - no CNN verdict", flush=True)
                return
            c["warning"] = "; ".join(x for x in (c.get("warning"), "detector missed it") if x)
            self.low_trials += 1
            self._show_cnn("⚠ the detector didn't pick up this movement (or merged it with one before GO)"
                           "  -  press R to redo", True)
            return
        c["cnn_done"] = True
        start, end, label, conf = mine[0]
        c["cnn_label"], c["cnn_conf"] = label, round(float(conf), 2)
        if label == CNN_EXPECT[c["label"]] and conf >= self.cnn.min_conf:
            self._show_cnn(f"CNN ✓ {CNN_NAME[label]} {conf:.0%}", False)
        else:
            self._show_cnn(f"CNN read it as {CNN_NAME.get(label, label)} ({conf:.0%})  -  "
                           "press R if the gesture was off", True)

    def _show_cnn(self, msg, warn):
        if not msg:
            return
        self.feedback = "   ".join(x for x in (self.feedback, msg) if x)
        if self.step.get("feedback"):                    # still this trial's rest: show it
            self.fb.setText(self.feedback_text())
            if warn:
                self.fb.setStyleSheet("color: #ffd166;")
        text = msg.replace("⚠ ", "").replace("✓", "ok")     # the console may not take these symbols
        print(f"  trial {self.cur['trial']} {self.cur['label']}: {text}".encode("ascii", "replace").decode(), flush=True)

    # -- keys
    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key.Key_Escape:
            self.quit()
        elif k == Qt.Key.Key_Space and self.step.get("wait") and not self.paused:
            if self.group["kind"] == "done":
                self.start_session()
            elif self.group["kind"] == "intro" and self.rig_problem():
                self.fb.setText("Fix the problem in red first")
            else:
                self.next_step()
        elif k == Qt.Key.Key_P:
            self.toggle_pause()
        elif k == Qt.Key.Key_R:
            self.redo_last()
        elif self.step.get("background") and not self.paused and e.text().lower() == "m":
            with open(os.path.join(self.outdir, "events.csv"), "a", newline="") as f:
                if f.tell() == 0:
                    f.write("host_time,gesture\n")
                f.write(f"{time.time():.3f},mark\n")
            self.fb.setText(f"✓ marked at {time.strftime('%H:%M:%S')}")
        elif self.step.get("endless") and not self.paused and (e.text() in ENDLESS_KEYS or k == Qt.Key.Key_Backspace):
            self.endless_key("undo" if k == Qt.Key.Key_Backspace else ENDLESS_KEYS[e.text()])
        elif self.step.get("selfpaced") and not self.paused and e.text() in ("1", "2", "3"):
            g = {"1": "swipe", "2": "swipe_back", "3": "palm"}[e.text()]
            with open(os.path.join(self.outdir, "events.csv"), "a", newline="") as f:
                if f.tell() == 0:
                    f.write("host_time,gesture\n")
                f.write(f"{time.time():.3f},{g}\n")
            self.n_events = getattr(self, "n_events", 0) + 1
            self.fb.setText(f"✓ logged {GESTURES[g][0]}  ({self.n_events} so far)")

    # -- endless mode
    def endless_key(self, g):
        """Label the latest movement (or undo the last label). The label goes to events.csv either
        way; on screen it only counts if the segmenter saw a movement for it. The segmenter closes a
        movement QUIET_END s after it stops (plus the CNN's time), often after the key press, so the
        label is matched once the segmenter has caught up with the press (_resolve_labels)."""
        E, now = self.endless, time.time()
        with open(os.path.join(self.outdir, "events.csv"), "a", newline="") as f:
            if f.tell() == 0:
                f.write("host_time,gesture\n")
            f.write(f"{now:.3f},{g}\n")
        if g == "undo":
            if E["pending"]:
                last = E["pending"].pop()
                E["msg"] = f"↺ removed the last label ({NAME_OF.get(last[0], last[0])})"
            elif E["log"]:
                last = E["log"].pop()
                if last[1]:
                    E["counts"][last[0]] -= 1
                E["msg"] = f"↺ removed the last label ({NAME_OF.get(last[0], last[0])})"
            else:
                E["msg"] = "nothing to undo"
            return
        E["pending"].append((g, now, E["last_press"]))
        E["last_press"] = now
        E["msg"] = f"… {NAME_OF[g]}"
        self._resolve_labels()

    def _resolve_labels(self):
        """Match waiting labels to movements (oldest first) once the segmenter has processed packets
        up to press + 0.3 s + QUIET_END: by then every movement that ended by press + 0.3 s is closed
        (the rule gesture_live.selfpaced_labeled uses offline). Gives up waiting after 5 s."""
        E = self.endless
        while E["pending"]:
            g, now, prev = E["pending"][0]
            if self.src.det_t < now + 0.3 + self.gl.QUIET_END and time.time() - now < 5:
                return
            E["pending"].pop(0)
            self._label_movement(g, now, prev)

    def _label_movement(self, g, now, prev):
        E = self.endless
        cands = [m for m in list(self.src.moves) if m[1] > prev and now - ENDLESS_LOOKBACK_S <= m[1] <= now + 0.3]
        used = bool(cands)
        if used:
            E["counts"][g] += 1
        E["log"].append((g, used))
        name = NAME_OF[g]
        if not cands:
            E["msg"] = f"⚠ {name}: no movement seen in the last {ENDLESS_LOOKBACK_S:g} s - not counted (do it again)"
        elif len(cands) > 1:
            E["msg"] = f"✓ {name} ({cands[-1][1] - cands[-1][0]:.1f} s)  -  {len(cands)} movements since the last label, used the latest"
        else:
            E["msg"] = f"✓ {name}  ({cands[-1][1] - cands[-1][0]:.1f} s movement, {now - cands[-1][1]:.1f} s ago)"
        if cands and self.cnn is not None and cands[-1][2]:
            lab, conf = cands[-1][2], cands[-1][3]
            agree = lab == CNN_EXPECT[g] and (g == "other" or conf >= self.cnn.min_conf)
            E["cnn"] = E.get("cnn", collections.Counter()) + collections.Counter(n=1, agree=int(agree))
            E["msg"] += (f"    CNN ✓ {conf:.0%}" if agree else f"    CNN read it as {CNN_NAME.get(lab, lab)} ({conf:.0%})")

    def render_endless(self):
        self._resolve_labels()
        E, now = self.endless, time.time()
        if E["t0"] is None:
            E["t0"] = now
        el = int(now - E["t0"])
        c = E["counts"]
        n = sum(c[g] for g in ("swipe", "swipe_back", "palm"))
        self.state.setText(f"SWIPE {c['swipe']}     SWIPE+BACK {c['swipe_back']}     PALM {c['palm']}")
        low = min(("swipe", "swipe_back", "palm"), key=lambda g: c[g])
        self.detail.setText(f"{el // 3600:d}:{el % 3600 // 60:02d}:{el % 60:02d}    {n} gestures"
                            f"    {60 * n / max(el, 1):.1f} / min    not-gesture {c['other']}")
        self.sub.setText("1 swipe   2 swipe + back   3 palm   0 not a gesture   BACKSPACE undo   ESC stop\n"
                         + (f"fewest so far: {NAME_OF[low]}" if n >= 3 else "do them in any order, at your natural speed"))
        self.fb.setText(E["msg"])
        self.bar.setVisible(False)

    def toggle_pause(self):
        if self.group["kind"] in ("done", "intro"):
            return
        self.paused = not self.paused
        if self.paused:
            self.src.label = "pause"
            if self.cur and self.cur["status"] == "in_progress":
                self.cur["status"] = "aborted"
                self.cur["end"] = time.time()
                grp = self.group
                self.groups.insert(self.gi + 1, gesture_group(grp["label"], grp["pace"], grp["steps"][0]["rep"],
                                                              grp["dir"]))
                self.gi += 1
                self.si = 0
                self.cur = None
            self.render()
        else:
            self.si = 0
            self.enter_step()

    def redo_last(self):
        done = [t for t in self.trials if t["status"] == "ok"]
        cur_ok = self.cur and self.cur["go_end"]
        target = self.cur if cur_ok else (done[-1] if done else None)
        if target is None or target["status"] == "redo" or self.group["kind"] == "done":
            return
        target["status"] = "redo"
        target["end"] = target["end"] or time.time()
        pace = next(p for p in PACES[target["label"]] if p[0] == target["pace"])
        self.groups.insert(self.gi + 1, gesture_group(target["label"], pace, None, target["direction"] or 1))
        self.n_gesture += 1
        self.feedback = f"↺ That {GESTURES[target['label']][0]} will be redone next"
        self.fb.setText(self.feedback)
        self.save_trials()
        self.render()

    # -- loop
    def tick(self):
        now = time.time()
        if now - self._last_rate_t >= 1:
            self.rate = (self.src.count - self._last_count) / (now - self._last_rate_t)
            self._last_count, self._last_rate_t = self.src.count, now
            if now - getattr(self, "_info_t", now - 10) >= 10:     # the lock / other-rig numbers change
                self._info_t = now
                self.request_info()
            # Data stopped or isn't the rig's 40 MHz format mid-session: pause so no trial is wasted.
            self._dead_s = self._dead_s + 1 if (self.rate < 5 or self.src.mode not in (RIG_MODE, "waiting for data")) else 0
            if self._dead_s >= 2 and not self.paused and self.group["kind"] not in ("intro", "done"):
                self.toggle_pause()
                self.sub.setText("Paused: no usable data from the boards (see the red message). Fix it, then press P")
        s = self.step
        if not self.paused and not s.get("wait"):
            el = now - self.step_t0
            self.bar.setValue(int(1000 * min(1, el / s["dur"])))
            if s.get("feedback") and el > 0.6:
                self.check_trial()
                self.check_cnn()
            if s["view"] == "preview" and self.next_go_step():
                self.state.setText(f"Next in {max(0.0, s['dur'] - el):.1f} s")
            if el >= s["dur"]:
                self.next_step()
                return
        elif self.autopilot and s.get("wait") and now - self.step_t0 > 1.0:
            if self.group["kind"] == "done":
                self.quit()
                return
            self.next_step()
            return
        if self.step.get("endless") and not self.paused:
            self.render_endless()
        self.diagram.update()
        self.render_status()

    def render(self):
        s = self.step
        color = COLORS["pause"] if self.paused else COLORS[s["color"]]
        self.setStyleSheet(f"QWidget {{ background: {color}; color: white; }}"
                           "QProgressBar { background: rgba(255,255,255,40); border: none; }"
                           "QProgressBar::chunk { background: white; }")
        self.bar.setRange(0, 1000)
        self.bar.setValue(0)
        self.bar.setVisible(not s.get("wait"))

        nxt = self.next_go_step()
        if self.paused:
            self.diagram.show_view("rig")
            self.state.setText("PAUSED")
            self.detail.setText("")
            self.sub.setText("Press P to resume - the current trial will restart")
        elif s["view"] == "go":
            self.diagram.show_view("go", s["g"], s["pace"][1], s["dir"])
            self.state.setText(s["title"])
            self.detail.setText(describe(s))
            self.sub.setText("")
        elif s["view"] == "preview":
            if nxt:
                self.diagram.show_view("preview", nxt["g"], nxt["pace"][1], nxt["dir"])
                self.detail.setText("Next:  " + describe(nxt))
            else:
                self.diagram.show_view("rig")
                self.detail.setText("")
            self.state.setText(s["title"])
            self.sub.setText("Forearm down, out of the gap" if nxt else s.get("sub", ""))
        elif s["view"] == "demo":
            self.diagram.show_view("demo", s["g"], s["demo_pace"][1], s["dir"])
            self.state.setText(s["title"])
            self.detail.setText("")
            self.sub.setText(s["sub"])
        else:
            self.diagram.show_view(s["view"])
            self.state.setText(s["title"])
            self.detail.setText("")
            self.sub.setText(s.get("sub", ""))

        if self.cfg.get("endless_min"):
            self.top.setText(f"{self.cfg['person']}  ·  {self.cfg['location']}  ·  endless  ·  chunk {self.session_no}")
            return
        done = sum(t["status"] == "ok" for t in self.trials)
        self.top.setText(f"{done} of {self.n_gesture} gestures done    ·    {self.cfg['person']}, {self.cfg['location']}"
                         + (f"    ·    session {self.session_no}" if self.session_no > 1 else ""))

    def render_status(self):
        problem = self.rig_problem()
        m = self.src.motion[-1][1] if self.src.motion else 0
        self.meter.setValue(int(min(100, m / 0.3 * 100)))
        self.alert.setText("⚠ " + problem if problem else "")
        self.alert.setVisible(bool(problem))
        rig = "✗ wrong firmware" if problem and problem.startswith("WRONG") else             "40 MHz ✓" if self.src.mode == RIG_MODE else self.src.mode
        info = self.src.info          # receiver firmware 2026-12-09+: other rigs on the channel (ignored)
        other = (f"   another rig nearby ({info.get('other_rssi_now')} dBm, ignored)"
                 if float(info.get("other_pps", 0) or 0) > 20 else "")
        self.status.setText(f"{'●' if not problem else '○'} {self.rate:3.0f} packets/s   {rig}   RSSI {self.src.rssi} dBm"
                            f"{other}        R redo   P pause   ESC save & quit")

    # -- saving
    def save_trials(self, force=False):
        if self._saved and not force:
            return
        with open(os.path.join(self.outdir, "trials.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, ["trial", "label", "pace", "go_s", "direction", "status", "start", "go_start",
                                   "go_end", "end", "motion_ratio", "rest_ratio", "pkt_rate", "warning",
                                   "cnn_label", "cnn_conf"],
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(self.trials)

    def closeEvent(self, e):
        """Closing the window (X) saves the session just like ESC."""
        self.quit()
        e.accept()

    def quit(self):
        if getattr(self, "_quitting", False):
            return
        self._quitting = True
        self.timer.stop()
        self.end_session()
        self.src.stop.set()
        if self.src2:
            self.src2.stop.set()
        QApplication.instance().quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?", help="serial port (default: auto-detect ESP32-S3)")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--quick", action="store_true", help="skip the setup form and reuse the last answers")
    ap.add_argument("--demo", action="store_true", help="fake data, 2 reps - practice without a board")
    ap.add_argument("--background", type=int, nargs="?", const=30, metavar="MIN",
                    help="no gestures: record everyday life near the rig (false-trigger data), "
                         "saved in MIN-minute chunks (default 30) until ESC")
    ap.add_argument("--endless", type=int, nargs="?", const=10, metavar="MIN",
                    help="do gestures at your own pace for as long as you like and label each one with "
                         "1/2/3 (0 = not a gesture); saved in MIN-minute chunks (default 10) until ESC")
    ap.add_argument("--reps", type=int, help="override reps per gesture (e.g. 2 for a quick check)")
    ap.add_argument("--cnn", nargs="?", const=CNN_MODEL, metavar="MODEL",
                    help="check every gesture with the gesture CNN as you record (default models/gesture_cnn.pt)")
    ap.add_argument("--other-s", type=int, help="override the free-movement block length (s)")
    ap.add_argument("--autopilot", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--screenshots", help=argparse.SUPPRESS)
    args = ap.parse_args()

    app = QApplication(sys.argv)
    last_path = os.path.join(ROOT, ".last_setup.json")
    try:
        last = json.load(open(last_path))
    except (OSError, ValueError):
        last = {}

    if args.autopilot:
        cfg = dict(person="demo", location="test", notes="", reps=2, selfpaced_s=4)
    elif args.quick and last.get("person"):
        cfg = dict(last)
    else:
        dlg = SetupDialog(last)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        cfg = dlg.values()
    saved_cfg = dict(cfg)   # remembered for --quick without the one-off overrides below
    if args.reps:
        cfg["reps"] = args.reps
    if args.other_s is not None:
        cfg["other_s"] = args.other_s
    if args.background:
        cfg["background_min"] = args.background
    if args.cnn:
        if not os.path.exists(args.cnn):
            QMessageBox.critical(None, "No CNN", f"{args.cnn} not found.\n\nTrain it: python tools/gesture_cnn.py train")
            return
        cfg["cnn"] = args.cnn
    elif cfg.get("cnn"):                     # the setup form's box
        cfg["cnn"] = CNN_MODEL if os.path.exists(CNN_MODEL) else False
    if args.endless:
        cfg["endless_min"] = args.endless
    elif cfg.get("mode") == "endless" and not args.background:
        cfg["endless_min"] = 10          # chosen in the setup form; saved in 10-minute chunks
    if args.demo:
        cfg["reps"] = min(cfg["reps"], 2)
        cfg["other_s"] = min(cfg.get("other_s", 0), 10)
        cfg["selfpaced_s"] = min(cfg.get("selfpaced_s", 90), 20)

    port = args.port or (None if args.demo else find_port())
    if not args.demo and not port:
        QMessageBox.critical(None, "No board", "Couldn't find the ESP32-S3. Is it plugged in?\n"
                                               "You can also pass the port, e.g. record_session.py COM11")
        return
    try:
        src = Source(port, args.baud, fake=args.demo)
    except serial.SerialException as e:
        QMessageBox.critical(None, "Port busy", f"Can't open {port}: {e}\n\nClose csi_live.py / the VS Code "
                                                "serial monitor and try again.")
        return
    cfg["port"] = port
    cfg.setdefault("selfpaced_s", 90)
    cfg.setdefault("other_s", 0)           # free-movement block: off (the near-miss block covers it)
    # the printed two-board rig is the only setup
    cfg.update(transmitter="ESP32 board (two-board rig)", rx_side="left", distance_cm=RIG["spacing_mm"] / 10, rig=RIG)

    os.makedirs(ROOT, exist_ok=True)
    if not args.autopilot and not args.demo:
        json.dump({k: saved_cfg.get(k) for k in ("mode", "person", "location", "reps", "hand", "posture", "selfpaced_s",
                                                  "cnn")},
                  open(last_path, "w"))

    win = Recorder(src, cfg, autopilot=args.autopilot)
    if args.screenshots:
        os.makedirs(args.screenshots, exist_ok=True)
        win.resize(1280, 760)
        win.show()
        shots = iter(range(10000))

        def snap():
            if not getattr(win, "_quitting", False):
                win.grab().save(os.path.join(args.screenshots, f"{next(shots):04d}_{win.step['label']}.png"))
        t = QTimer(win)
        t.timeout.connect(snap)
        t.start(400)
    else:
        win.showMaximized()
    app.exec()


if __name__ == "__main__":
    main()
