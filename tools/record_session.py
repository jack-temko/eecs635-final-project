"""Guided CSI recording for the music-control gestures.

    python tools/record_session.py              # auto-finds the ESP32-S3 port
    python tools/record_session.py COM11
    python tools/record_session.py --quick      # skip the setup form, reuse last answers
    python tools/record_session.py --demo       # practice run with fake data, no board

Close csi_live.py first (only one program can use the COM port).

The screen shows a top view of the setup with an animated hand. When the screen
turns green, the hand does the gesture at exactly the speed being recorded:
just follow it. While resting (gray), the next movement is shown faintly with the
hand at its starting point, and a countdown.

Gestures (music-v1):
    swipe       one pass along the tx-rx line (direction alternates)  -> next track
    swipe_back  along the line and straight back                        -> previous track
    palm        open palm into the zone, hold still, take it away       -> pause / resume
    none        hands in lap, still                                     (control)
    other       free movement phase: walk around, stretch, reach        (non-gesture motion)

Keys:  SPACE continue   R redo last trial   P pause / resume   ESC save & quit
After a session, SPACE starts the next one right away with the same setup.

Output per session: data/<person>/<YYYYmmdd_HHMMSS>_<location>/
    csi.csv     every CSI packet with the label + trial id active when it arrived
    trials.csv  one row per trial: label, pace, direction, timing, status, motion ratio
    meta.json   who / where / setup, gesture definitions, timing
"""

import argparse
import collections
import csv
import json
import math
import os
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
from PyQt6.QtWidgets import (QApplication, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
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
MOVING_LABELS = ("swipe", "swipe_back", "palm", "other")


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
        self.type_counts = collections.Counter()
        self.info = {}            # firmware settings from the board's INFO reply
        self.mode = "waiting for data"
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
        k, seq, t0 = np.arange(64), 0, time.time()
        base = 35 + 15 * np.sin(k / 5)
        while not self.stop.is_set():
            time.sleep(max(0.0, t0 + seq * 0.01 - time.time()))  # hold ~100 pkt/s on average
            seq += 1
            a = base + np.random.randn(64) * 0.6
            if self.label in MOVING_LABELS:
                a += 12 * np.sin(k / 3 + time.time() * 9)
            ph = np.random.uniform(0, 2 * np.pi, 64)
            buf = np.empty(128, np.int8)
            buf[0::2] = np.clip(a * np.sin(ph), -127, 127)
            buf[1::2] = np.clip(a * np.cos(ph), -127, 127)
            yield f"CSI,{seq},{int((time.time() - t0) * 1e6)},-50,11,1,0,128,{buf.tobytes().hex()}\n"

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
            # Every packet is saved; the live motion meter follows the most common
            # packet type (a phone hotspot mixes beacons in with ping replies).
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
            self.count += 1
            self.rssi = rssi
            with self.lock:
                if self.out:
                    lab = self.follow or self
                    self.out.write(f"{now:.6f},{lab.label},{lab.trial},{line[4:]}\n")
        if self.ser:
            self.ser.close()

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
    def __init__(self, last):
        super().__init__()
        self.setWindowTitle("CSI recording - session setup")
        f = QFormLayout(self)
        self.name = QLineEdit(last.get("person", ""))
        self.location = QLineEdit(last.get("location", ""))
        self.location.setPlaceholderText("e.g. apartment living room")
        self.transmitter = QComboBox()
        self.transmitter.addItems(["Phone hotspot", "ESP32 board (two-board rig)"])
        self.transmitter.setCurrentText(last.get("transmitter", "ESP32 board (two-board rig)"))
        self.rx_side = QComboBox()
        self.rx_side.addItems(["right", "left"])
        self.rx_side.setCurrentText(last.get("rx_side", "right"))
        self.notes = QLineEdit(last.get("notes", ""))
        self.notes.setPlaceholderText("anything unusual: someone else home, TV on, rig moved, ...")
        self.reps = QSpinBox()
        self.reps.setRange(1, 30)
        self.reps.setValue(last.get("reps", 8))
        self.hand = QComboBox()
        self.hand.addItems(["right", "left"])
        self.hand.setCurrentText(last.get("hand", "right"))
        self.posture = QComboBox()
        self.posture.addItems(["sitting", "standing", "leaning back", "leaning in"])
        self.posture.setCurrentText(last.get("posture", "sitting"))
        self.variation = QLineEdit("")
        self.variation.setPlaceholderText("what's different this session? e.g. rig moved left, sleeves, evening")
        self.selfpaced_s = QSpinBox()
        self.selfpaced_s.setRange(0, 600)
        self.selfpaced_s.setSingleStep(30)
        self.selfpaced_s.setSuffix(" s  (0 = skip)")
        self.selfpaced_s.setValue(last.get("selfpaced_s", 90))
        self.reps.setSuffix(" per gesture")
        self.other_s = QSpinBox()
        self.other_s.setRange(0, 600)
        self.other_s.setSingleStep(15)
        self.other_s.setSuffix(" s  (0 = skip)")
        self.other_s.setValue(last.get("other_s", 45))
        f.addRow("Your name", self.name)
        f.addRow("Location", self.location)
        f.addRow("Transmitter", self.transmitter)
        f.addRow("Receiver board is on your", self.rx_side)
        f.addRow("Gesturing hand", self.hand)
        f.addRow("Posture", self.posture)
        f.addRow("This session's variation", self.variation)
        f.addRow("Notes", self.notes)
        f.addRow("Gesture reps", self.reps)
        f.addRow("Free-movement time", self.other_s)
        f.addRow("Real-use block", self.selfpaced_s)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setDefault(True)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _ok(self):
        if not self.name.text().strip() or not self.location.text().strip():
            QMessageBox.warning(self, "Missing info", "Please fill in your name and the location.")
            return
        self.accept()

    def values(self):
        return dict(person=self.name.text().strip(), location=self.location.text().strip(),
                    transmitter=self.transmitter.currentText(), rx_side=self.rx_side.currentText(),
                    notes=self.notes.text().strip(), reps=self.reps.value(), other_s=self.other_s.value(),
                    hand=self.hand.currentText(), posture=self.posture.currentText(),
                    variation=self.variation.text().strip(), selfpaced_s=self.selfpaced_s.value())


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
    parts = [name, f"{step['pace'][0]} {step['pace'][1]:g} s"]
    if step["g"] in ("swipe", "swipe_back"):
        parts.append("left → right" if step["dir"] > 0 else "right → left")
    if step["pace"][2]:
        parts.append(step["pace"][2])
    parts.append(f"rep {step['rep'][0]} of {step['rep'][1]}" if step.get("rep") else "redo")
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
            "Sit like the picture: the line runs left to right in front of you.\n"
            "GREEN = move exactly like the white hand.  GRAY = rest with your forearm down, out of the gap.\n"
            "Gestures come in random order - the gray screen shows the next one.\n"
            "Mistake? Press R.   Press SPACE to start.", view="rig", kind="intro"))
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
        self.diagram.tx_label = "phone" if cfg["transmitter"].startswith("Phone") else "transmitter"
        self.diagram.rx_left = cfg.get("rx_side", "right") == "left"
        self.state = label(40, bold=True, height=66)
        self.detail = QLabel()
        self.detail.setFont(QFont("Consolas", 20, QFont.Weight.Bold))
        self.detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail.setFixedHeight(40)
        self.sub = label(17, height=96)
        self.sub.setWordWrap(True)
        self.fb = label(20, bold=True, height=36)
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

    def start_session(self):
        self.session_no += 1
        self.request_info()
        self.outdir = os.path.join(ROOT, "demo" if self.src.fake else slug(self.cfg["person"]),
                                   time.strftime("%Y%m%d_%H%M%S_") + slug(self.cfg["location"]))
        os.makedirs(self.outdir, exist_ok=True)
        json.dump(dict(self.cfg, demo=self.src.fake,
                       start_time=time.strftime("%Y-%m-%d %H:%M:%S"),
                       gesture_set="background" if self.cfg.get("background_min") else GESTURE_SET,
                       gestures={k: dict(name=v[0], how=v[1], action=v[2]) for k, v in GESTURES.items()},
                       paces={k: [dict(name=p[0], go_s=p[1], tip=p[2]) for p in v] for k, v in PACES.items()},
                       timing=dict(ready_s=READY_S, rest_s=REST_S, baseline_s=BASELINE_S),
                       order="blocked by gesture, gesture and pace order shuffled per session"),
                  open(os.path.join(self.outdir, "meta.json"), "w"), indent=2)
        self.packets_at_start = self.src.count
        self.src.set_output(os.path.join(self.outdir, "csi.csv"))
        if self.src2:   # trx rig: the other board's view of the same link
            self.src2.set_output(os.path.join(self.outdir, "csi_b.csv"))
        plan = background_plan if self.cfg.get("background_min") else build_plan
        self.groups = plan(self.cfg, first=self.session_no == 1)
        self.n_gesture = sum(g["kind"] == "gesture" for g in self.groups)
        self.gi, self.si = 0, 0
        self.paused = False
        self.trial_id = -1
        self.trials = []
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
        meta.update(end_time=time.strftime("%Y-%m-%d %H:%M:%S"), packets=packets, csi_mode=self.src.mode,
                    packet_types={csi_format.mode_name(n): c for n, c in self.src.type_counts.items()},
                    ok_trials=dict(counts), redo_or_aborted=sum(t["status"] != "ok" for t in self.trials))
        json.dump(meta, open(meta_path, "w"), indent=2)
        print(f"Session {self.session_no}: saved {packets} packets to {self.outdir}")
        print("  OK trials:", dict(counts))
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
            if self.cfg.get("background_min") and not getattr(self, "_quitting", False):
                QTimer.singleShot(200, self.start_session)     # next background chunk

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
        moving = ratio > 1.5
        if c["label"] == "none":
            self.feedback = ("✓ Nice and still" if not moving
                             else f"⚠ Movement detected ({ratio:.1f}×) - press R to redo")
        else:
            self.feedback = (f"✓ Motion captured ({ratio:.1f}×)" if moving
                             else f"⚠ Little motion detected ({ratio:.1f}×) - press R to redo")
        self.fb.setText(self.feedback_text())

    # -- keys
    def keyPressEvent(self, e):
        k = e.key()
        if k == Qt.Key.Key_Escape:
            self.quit()
        elif k == Qt.Key.Key_Space and self.step.get("wait") and not self.paused:
            if self.group["kind"] == "done":
                self.start_session()
            elif self.group["kind"] == "intro" and self.rate < 30 and not self.src.fake:
                self.fb.setText("⚠ Not receiving data - check the hotspot and USB before starting")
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
        elif self.step.get("selfpaced") and not self.paused and e.text() in ("1", "2", "3"):
            g = {"1": "swipe", "2": "swipe_back", "3": "palm"}[e.text()]
            with open(os.path.join(self.outdir, "events.csv"), "a", newline="") as f:
                if f.tell() == 0:
                    f.write("host_time,gesture\n")
                f.write(f"{time.time():.3f},{g}\n")
            self.n_events = getattr(self, "n_events", 0) + 1
            self.fb.setText(f"✓ logged {GESTURES[g][0]}  ({self.n_events} so far)")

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
            # Data stopped (USB dropped / hotspot gone) mid-session: pause so no trial is wasted.
            self._dead_s = self._dead_s + 1 if self.rate < 5 and not self.src.fake else 0
            if self._dead_s >= 2 and not self.paused and self.group["kind"] not in ("intro", "done"):
                self.toggle_pause()
                self.sub.setText("No data from the board - paused. Check the USB cable / hotspot, "
                                 "then press P to resume")
        s = self.step
        if not self.paused and not s.get("wait"):
            el = now - self.step_t0
            self.bar.setValue(int(1000 * min(1, el / s["dur"])))
            if s.get("feedback") and el > 0.6:
                self.check_trial()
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

        done = sum(t["status"] == "ok" for t in self.trials)
        n_blocks = sum(1 for g in self.groups if g["kind"] == "gesture_intro")
        block = sum(1 for g in self.groups[:self.gi + 1] if g["kind"] == "gesture_intro")
        self.top.setText(f"{self.cfg['person']}  ·  {self.cfg['location']}  ·  session {self.session_no}  ·  "
                         f"gesture {block} of {n_blocks}  ·  {done} of {self.n_gesture} trials done")

    def render_status(self):
        ok = self.rate >= 50 and self.src.connected
        m = self.src.motion[-1][1] if self.src.motion else 0
        self.meter.setValue(int(min(100, m / 0.3 * 100)))
        warn = ("" if ok else "   ⚠ USB DISCONNECTED - reconnecting..." if not self.src.connected
                else "   ⚠ LOW DATA RATE - check hotspot / USB")
        self.status.setText(f"{'●' if ok else '○'} {self.rate:3.0f} pkt/s   RSSI {self.src.rssi} dBm   "
                            f"{self.src.mode}{warn}"
                            f"      [SPACE] continue  [R] redo  [P] pause  [ESC] save & quit")
        self.status.setStyleSheet("color: white;" if ok else "color: #ffd166; font-weight: bold;")

    # -- saving
    def save_trials(self, force=False):
        if self._saved and not force:
            return
        with open(os.path.join(self.outdir, "trials.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, ["trial", "label", "pace", "go_s", "direction", "status", "start", "go_start",
                                   "go_end", "end", "motion_ratio", "rest_ratio", "pkt_rate"],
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
    ap.add_argument("--port2", help="second board's port (trx firmware): also saves its CSI to csi_b.csv")
    ap.add_argument("--reps", type=int, help="override reps per gesture (e.g. 2 for a quick check)")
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
        cfg = dict(person="demo", location="test", transmitter="Phone hotspot", distance_cm=34, notes="",
                   reps=2, other_s=4, selfpaced_s=4)
    elif args.quick and last.get("person") and "other_s" in last:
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
    if args.demo:
        cfg["reps"] = min(cfg["reps"], 2)
        cfg["other_s"] = min(cfg["other_s"], 10)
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
    cfg.setdefault("selfpaced_s", 90)      # setups saved before music-v3
    if cfg.get("transmitter", "").startswith("ESP32"):    # the printed rig fixes the geometry
        cfg.update(distance_cm=RIG["spacing_mm"] / 10, rig=RIG)
    else:
        cfg.pop("rig", None)

    os.makedirs(ROOT, exist_ok=True)
    if not args.autopilot and not args.demo:
        json.dump({k: saved_cfg.get(k) for k in ("person", "location", "transmitter", "rx_side", "distance_cm", "notes", "reps", "hand", "posture",
                                       "selfpaced_s",
                                       "other_s")}, open(last_path, "w"))

    src2 = None
    if args.port2:
        try:
            src2 = Source(args.port2, args.baud, fake=False, follow=src)
        except serial.SerialException as e:
            QMessageBox.critical(None, "Port busy", f"Can't open {args.port2}: {e}")
            return
        cfg["port2"] = args.port2
    win = Recorder(src, cfg, autopilot=args.autopilot, src2=src2)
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
