"""Demo window for the on-chip gesture recognition. The XIAO ESP32-S3 receiver (firmware env
rxchip) runs the detector and the CNN + BiGRU ensemble itself and blinks its LED; this window only
shows what the board reports over USB. It loads no model and no PyTorch, and it switches the
board's raw CSI stream off, so the laptop gets about 3 KB/s of results instead of 80 KB/s of CSI.

    python tools/chip_demo.py COM12                  # the receiver board
    python tools/chip_demo.py COM12 --media-keys     # also press next / previous / play-pause
    python tools/chip_demo.py --replay data/meg/20261209_203438_leep-study-room
        no board: the board's C code (tools/chip_sim) runs on this PC over a recording; the window
        says REPLAY
    python tools/chip_demo.py --replay <session> --snapshot demo.png --at 3   # picture after gesture 3

Keys: r re-measure the room (new place / person)   t run the chip's self-test
      w raw CSI to the laptop on/off                l board LED on/off
      m media keys on/off                           q quit
"""
import argparse
import collections
import csv
import json
import os
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

CLASSES = ["swipe", "swipe_back", "palm_in", "other"]
NAMES = {"swipe": "Swipe", "swipe_back": "Swipe back", "palm_in": "Palm", "other": "Other"}
ACTION = {"swipe": "next track", "swipe_back": "previous track", "palm_in": "play / pause", "other": ""}
VK = {"swipe": 0xB0, "swipe_back": 0xB1, "palm_in": 0xB3}       # Windows media keys

# one palette: greys for text, cyan for the live signal, one colour per gesture, green/red for pass/fail
BG, EDGE = "#0b0f17", "#1e2633"
TEXT, DIM, FAINT = "#e6e8eb", "#8b93a1", "#4a5260"
ACCENT, GOOD, BAD = "#22d3ee", "#34d399", "#f87171"
COLOR = {"swipe": "#818cf8", "swipe_back": "#fbbf24", "palm_in": "#f472b6", "other": DIM}
# one type scale
HERO, TITLE, BODY, SMALL = 52, 20, 12, 9.5
SPAN_S = 12.0                     # seconds of history on screen
L, R, RW = 0.03, 0.44, 0.53       # left column, right column start and width (figure fractions)
FRAME_BYTES = 2 + 15 + 384 + 1    # one binary CSI frame (firmware/src/csi_common.c)


class State:
    """What the board has said so far (filled by the reader thread, drawn by the UI)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.info, self.selftest, self.error = {}, None, None
        self.status = collections.deque(maxlen=int(SPAN_S * 20) + 40)   # (t, fields)
        self.gestures = collections.deque(maxlen=40)
        self.rx = collections.deque(maxlen=5000)   # (t, total bytes, frame bytes) for the link rate
        self.raw, self.led, self.media = None, True, False
        self.notes = collections.deque(maxlen=4)  # (t, text)
        self.t_first = None

    def note(self, t, text):
        self.notes.append((t, text))

    def handle(self, t, line):
        """One text line from the board (or the replay)."""
        p = line.strip().split(",")
        tag = p[0]
        if self.t_first is None:
            self.t_first = t
        if tag == "CHIP" and len(p) >= 26:
            try:
                f = dict(state=p[1], motion=float(p[2]), thr=float(p[3]), rssi=int(p[4]), rssi_base=float(p[5]),
                         pps=float(p[6]), lost=float(p[7]), qdrops=int(p[8]), cpu=float(p[9]),
                         bands=np.array([float(v) for v in p[10:26]]))
            except ValueError:
                return
            self.status.append((t, f))
        elif tag == "GESTURE" and len(p) >= 15:
            try:
                g = dict(t=t, n=int(p[1]), label=p[2], conf=float(p[3]), accepted=p[4] == "1",
                         probs=[float(v) for v in p[5:9]], dur=int(p[9]) / 1000, pkts=int(p[10]), lost=int(p[11]),
                         window_ms=int(p[12]) / 1000, infer_ms=int(p[13]) / 1000)
            except ValueError:
                return
            self.gestures.append(g)
            return g
        elif tag == "SELFTEST" and len(p) >= 5:
            self.selftest = dict(ok=p[1] == "pass", err=float(p[2]), err_torch=float(p[3]), ms=int(p[4]) / 1000)
        elif tag == "INFO":
            self.info.update(kv.split("=", 1) for kv in line.strip()[5:].split(",") if "=" in kv)
            if "raw" in self.info:
                self.raw = self.info["raw"] == "1"
        elif tag == "RAW_OK":
            self.raw = p[1] == "1"
            self.note(t, "raw CSI to the laptop " + ("ON" if self.raw else "OFF"))
        elif tag == "LED_OK":
            self.led = p[1] == "1"
            self.note(t, "board LED " + ("on" if self.led else "off"))
        elif tag == "CHIP_RESET_OK":
            self.note(t, "board re-measuring the room")
        elif tag == "CHIP_ERROR":
            self.error = ",".join(p[1:])


# ------------------------------------------------------------------ sources
class BoardSource:
    def __init__(self, port, state, log_dir):
        import serial
        import csi_stream
        self.state, self.port = state, port
        self.ser = serial.serial_for_url(port, 921600, timeout=0.2)   # also "loop://" for tests
        self.reader = csi_stream.LineReader()
        self.stop = threading.Event()
        self.log = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.log_path = os.path.join(log_dir, "gestures.csv")
            self.log = open(self.log_path, "w", newline="")
            self.logw = csv.writer(self.log)
            self.logw.writerow(["host_time", "n", "label", "conf", "accepted", "p_swipe", "p_swipe_back", "p_palm",
                                "p_other", "dur_ms", "pkts", "lost", "window_us", "infer_us", "queue_max"])
        self.on_gesture = None

    def now(self):
        return time.time()

    def send(self, cmd):
        try:
            self.ser.write((cmd + "\n").encode())
        except Exception as e:                   # noqa: BLE001
            self.state.note(time.time(), f"serial write failed: {e}")

    def start(self):
        self.ser.reset_input_buffer()
        threading.Thread(target=self._run, daemon=True).start()
        for cmd, delay in (("RAW 0", 0.2), ("INFO", 0.6), ("SELFTEST", 1.0)):
            threading.Timer(delay, self.send, (cmd,)).start()

    def _run(self):
        total, frames0 = 0, 0
        while not self.stop.is_set():
            try:
                data = self.ser.read(self.ser.in_waiting or 1)
            except Exception as e:               # noqa: BLE001
                self.state.error = f"serial: {e}"
                return
            if not data:
                continue
            now = time.time()
            total += len(data)
            lines = self.reader.feed(data)
            with self.state.lock:
                self.state.rx.append((now, total, (self.reader.frames - frames0) * FRAME_BYTES))
                for ln in lines:
                    if ln.startswith("CSI,"):
                        continue
                    g = self.state.handle(now, ln)
                    if g:
                        if self.log:
                            self.logw.writerow([f"{now:.3f}"] + ln.strip().split(",")[1:])
                            self.log.flush()
                        if self.on_gesture:
                            self.on_gesture(g)

    def close(self):
        self.send("RAW 1")                       # leave the board streaming for the other tools
        time.sleep(0.1)
        self.stop.set()
        self.ser.close()
        if self.log:
            self.log.close()


class ReplaySource:
    """The board's C code on this PC over a recording (tools/chip_sim --demo), paced in real time."""

    def __init__(self, session, state, speed=1.0):
        import chip_parity as P
        self.state, self.speed = state, speed
        exe, wsl = P.build()
        sim = P.run([exe, "--selftest"], wsl).stdout.splitlines()
        pk = P.packets(session)
        with tempfile.TemporaryDirectory() as tmp:
            fn = os.path.join(tmp, "packets.bin")
            import struct
            with open(fn, "wb") as f:
                for us, seq, rssi, raw in pk:
                    f.write(struct.pack("<qIi", us, seq & 0xFFFFFFFF, rssi))
                    f.write(raw[128:384].tobytes())
            out = P.run([exe, "--demo", fn], wsl).stdout.splitlines()
        self.lines = []
        for ln in out:
            if " " in ln:
                t, rest = ln.split(" ", 1)
                self.lines.append((int(t) / 1e6, rest))
        self.t0 = self.lines[0][0] if self.lines else 0.0
        self.session = os.path.relpath(session, ROOT)
        for ln in sim:
            if ln.startswith("SELFTEST"):
                state.handle(self.t0, ln)
            elif ln.startswith("chip="):
                state.handle(self.t0, "INFO," + ln)
        state.raw = False
        self.i, self.wall0, self.fixed = 0, None, None
        self.on_gesture = None
        self.ser = None

    def now(self):
        if self.fixed is not None:
            return self.fixed
        return self.t0 + (time.time() - self.wall0) * self.speed if self.wall0 else self.t0

    def send(self, cmd):
        self.state.note(self.now(), f"(replay: '{cmd}' has no board to go to)")

    def start(self):
        self.wall0 = time.time()
        threading.Thread(target=self._run, daemon=True).start()

    def feed_until(self, t):
        with self.state.lock:
            while self.i < len(self.lines) and self.lines[self.i][0] <= t:
                ts, ln = self.lines[self.i]
                self.state.rx.append((ts, 64 * self.i, 0))
                g = self.state.handle(ts, ln)
                if g and self.on_gesture:
                    self.on_gesture(g)
                self.i += 1

    def _run(self):
        while self.i < len(self.lines):
            self.feed_until(self.now())
            time.sleep(0.02)

    def close(self):
        pass


# ------------------------------------------------------------------ the window
class Demo:
    def __init__(self, src, state, media_keys, title_extra=""):
        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        self.plt = plt
        self.src, self.st = src, state
        self.st.media = media_keys
        self.replay = isinstance(src, ReplaySource)
        matplotlib.rcParams.update({
            "font.family": ["Segoe UI", "DejaVu Sans"], "text.color": TEXT, "axes.edgecolor": EDGE,
            "axes.facecolor": BG, "figure.facecolor": BG, "savefig.facecolor": BG, "xtick.color": FAINT,
            "ytick.color": FAINT, "xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "toolbar": "None"})
        self.fig = plt.figure(figsize=(15, 8.6), dpi=100)
        try:
            self.fig.canvas.manager.set_window_title("On-chip gesture recognition")
        except Exception:                        # noqa: BLE001
            pass
        f = self.fig
        self.cmap = LinearSegmentedColormap.from_list("csi", [BG, "#0e4f5c", ACCENT, "#e0fbff"])
        # all text lives on one full-figure layer; the three plots sit on top of it
        self.ui = f.add_axes([0, 0, 1, 1])
        self.prob_box = (0.115, 0.2, 0.235, 0.28)
        self.ax_prob = f.add_axes(self.prob_box)
        self.ax_trace = f.add_axes([R, 0.575, RW, 0.225])
        self.ax_wf = f.add_axes([R, 0.305, RW, 0.19])
        self.title_extra = title_extra
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.anim = None

    # -------------------------------------------------------------- drawing helpers
    def text(self, x, y, s, size=BODY, color=TEXT, bold=False, **kw):
        kw.setdefault("va", "baseline")
        self.ui.text(x, y, s, fontsize=size, color=color, fontweight="bold" if bold else "normal", **kw)

    def label(self, x, y, s, **kw):
        """Section and stat labels: small, bold, upper case, grey."""
        self.text(x, y, s.upper(), size=SMALL, color=DIM, bold=True, **kw)

    def last(self, key):
        return self.st.status[-1][1][key] if self.st.status else None

    def min_conf(self):
        try:
            return float(self.st.info.get("chip_min_conf", 0.6))
        except ValueError:
            return 0.6

    @staticmethod
    def plain(ax):
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)

    # -------------------------------------------------------------- the parts
    def draw_header(self, now):
        info = self.st.info
        self.text(L, 0.935, "On-chip gesture recognition", size=TITLE, bold=True)
        sub = ("Replay on this PC (the board's C code)  ·  " + os.path.basename(self.src.session)) if self.replay \
            else "Runs on the XIAO ESP32-S3 receiver  ·  this laptop only displays it"
        self.text(L, 0.895, sub, color=DIM)

        kind = "CNN + BiGRU" if info.get("chip_net", "cnn+bigru") == "cnn+bigru" else "CNN"
        w, kb = info.get("chip_weights", "91824"), info.get("chip_kb", "103")
        try:
            w = f"{int(w):,}"
        except ValueError:
            pass
        self.label(R, 0.94, "Model on the chip")
        self.text(R, 0.9, f"{info.get('chip_nets', '3')} × {kind}  ·  {w} int8 weights  ·  {kb} KB")

        st = self.st.selftest
        where = "self-test (this PC)" if self.replay else "self-test on the chip"
        self.label(0.725, 0.94, where)
        if st is None:
            self.text(0.725, 0.9, "running…", color=DIM)
        elif st["ok"]:
            self.text(0.725, 0.9, f"Pass  ·  3 nets in {st['ms']:.0f} ms", color=GOOD)
        else:
            self.text(0.725, 0.9, f"Fail  ·  error {st['err']:.1e}", color=BAD)

        if not self.replay:
            rx = [r for r in self.st.rx if r[0] >= now - 1.5]
            tot = (rx[-1][1] - rx[0][1]) / (rx[-1][0] - rx[0][0]) if len(rx) >= 2 and rx[-1][0] > rx[0][0] else 0.0
            raw = self.st.raw
            self.label(0.86, 0.94, "USB link to laptop")
            self.text(0.86, 0.9, f"{tot / 1024:.1f} KB/s  ·  " + ("no raw CSI" if raw is False else "raw CSI on"))

    def draw_card(self, now):
        g = self.st.gestures[-1] if self.st.gestures else None
        self.label(L, 0.82, "Last gesture  ·  " + ("replayed" if self.replay else "decided on the chip"))
        if g is None:
            msg = {"wait": "Measuring the room…", "armed": "Ready", "move": "Movement…"}.get(
                self.last("state"), "Waiting for the board…")
            self.text(L, 0.7, msg, size=HERO * 0.6, bold=True, color=DIM)
            hint = {"wait": "stay still for about 3 s", "armed": "make a gesture"}.get(self.last("state"), "")
            self.text(L, 0.645, hint, color=DIM)
            return
        if g["accepted"]:
            self.text(L, 0.7, NAMES[g["label"]], size=HERO, bold=True, color=COLOR[g["label"]])
            line = f"{g['conf'] * 100:.0f}% sure"
            if ACTION[g["label"]] and self.st.media:
                line += f"  ·  {ACTION[g['label']]}"
        else:
            best = CLASSES[int(np.argmax(g["probs"]))]
            self.text(L, 0.7, "No action", size=HERO, bold=True, color=DIM)
            line = "not a gesture" if best == "other" else \
                f"{NAMES[best].lower()}, only {g['conf'] * 100:.0f}% sure (needs {self.min_conf() * 100:.0f}%)"
        self.text(L, 0.645, line)
        lost = f", {g['lost']} lost" if g["lost"] else ""
        where = "C code on this PC" if self.replay else "on the chip"
        self.text(L, 0.61, f"#{g['n']}  ·  {g['dur']:.2f} s, {g['pkts']} packets{lost}  ·  {where}: "
                  f"{g['window_ms']:.0f} ms window + {g['infer_ms']:.0f} ms nets", size=SMALL, color=DIM)

    def draw_probs(self):
        ax = self.ax_prob
        ax.clear()
        self.label(L, 0.515, "Probabilities")
        g = self.st.gestures[-1] if self.st.gestures else None
        p = g["probs"] if g else [0, 0, 0, 0]
        y = np.arange(4)[::-1]
        ax.barh(y, [1] * 4, color=EDGE, height=0.5)
        ax.barh(y, p, color=[COLOR[c] for c in CLASSES], height=0.5)
        mc = self.min_conf()
        ax.axvline(mc, ymax=(3.4 + 0.5) / 4.5, color=DIM, lw=1, ls=(0, (3, 3)))
        ax.text(mc, 3.5, f"cutoff {mc * 100:.0f}%", fontsize=SMALL, color=DIM, ha="center", va="bottom")
        name_x = (L - self.prob_box[0]) / self.prob_box[2]
        for yi, c, v in zip(y, CLASSES, p):
            ax.text(name_x, yi, NAMES[c], ha="left", va="center", fontsize=BODY, color=TEXT)
            ax.text(1.03, yi, f"{v * 100:.0f}%", ha="left", va="center", fontsize=BODY, color=DIM)
        ax.set_xlim(0, 1), ax.set_ylim(-0.5, 4.0)
        ax.axis("off")

    def draw_trace(self, now):
        ax = self.ax_trace
        ax.clear()
        self.plain(ax)
        self.label(R, 0.82, "Motion score on the chip vs. its threshold")
        S = [(t, f) for t, f in self.st.status if t >= now - SPAN_S]
        ax.set_xlim(-SPAN_S, 0)
        ax.set_xticks([]), ax.set_yticks([])
        if not S:
            return
        f = S[-1][1]
        state = {"wait": "measuring the room", "armed": "armed", "move": "movement"}.get(f["state"], f["state"])
        cpu = f"  ·  CPU {f['cpu']:.0f}%" if f["cpu"] >= 0 else ""
        self.text(R + RW, 0.82, f"{state}  ·  {f['pps']:.0f} packets/s  ·  {f['lost']:.0f} lost/s  ·  "
                  f"RSSI {f['rssi']} dBm{cpu}", size=SMALL, color=ACCENT if f["state"] == "move" else DIM, ha="right")
        t = np.array([s[0] for s in S]) - now
        m = np.array([s[1]["motion"] for s in S])
        thr = np.array([s[1]["thr"] for s in S])
        thr = np.where(thr > 0, thr, np.nan)       # no threshold yet while measuring the room
        mv = np.array([s[1]["state"] == "move" for s in S])
        top = max(np.nanmax(np.r_[m, 0]) * 1.2, np.nanmax(np.r_[thr, 0]) * 2.5, 1e-3)
        ax.axhline(0, color=EDGE, lw=1)
        ax.fill_between(t, 0, top, where=mv, color=ACCENT, alpha=0.08, step="post", lw=0)
        ax.plot(t, thr, color=DIM, lw=1, ls=(0, (4, 3)))
        ax.plot(t, m, color=ACCENT, lw=1.6)
        ok = np.flatnonzero(np.isfinite(thr))
        if ok.size:
            ax.text(max(t[ok[0]], -SPAN_S) + 0.1, thr[ok[0]] + top * 0.03, "threshold", fontsize=SMALL, color=DIM, ha="left", va="bottom")
        for g in self.st.gestures:
            if g["t"] >= now - SPAN_S + 0.8:
                x = g["t"] - now
                c = COLOR[g["label"]] if g["accepted"] else FAINT
                ax.axvline(x, color=c, lw=1)
                ax.text(x - 0.08, top * 0.97, NAMES[g["label"]].lower() if g["accepted"] else "no action",
                        color=c if g["accepted"] else DIM, fontsize=SMALL, ha="right", va="top")
        ax.set_ylim(0, top)

    def draw_waterfall(self, now):
        ax = self.ax_wf
        ax.clear()
        self.plain(ax)
        self.label(R, 0.515, "Wi-Fi CSI amplitude, 16 bands  ·  display only, the board decides")
        S = [(t, f) for t, f in self.st.status if t >= now - SPAN_S]
        n = int(SPAN_S * 20)
        img = np.full((16, n), np.nan)
        if S:
            B = np.array([s[1]["bands"] for s in S])
            dev = np.abs(B - np.median(B, 0))
            cols = np.clip(((np.array([s[0] for s in S]) - now + SPAN_S) * 20).astype(int), 0, n - 1)
            img[:, cols] = dev.T
            for k in range(1, n):                # hold between status lines
                if np.isnan(img[0, k]) and not np.isnan(img[0, k - 1]):
                    img[:, k] = img[:, k - 1]
        ax.imshow(img, aspect="auto", cmap=self.cmap, vmin=0, vmax=0.16, origin="lower",
                  extent=(-SPAN_S, 0, 0, 16), interpolation="nearest")
        ax.set_yticks([])
        ax.set_xticks(np.arange(-12, 1, 2), [f"{v} s" if v else "now" for v in range(-12, 1, 2)])

    def draw_history(self):
        G = list(self.st.gestures)[-6:]
        acc = sum(g["accepted"] for g in self.st.gestures)
        self.label(R, 0.205, f"History  ·  {len(self.st.gestures)} movements, {acc} actions")
        w = RW / 6
        for i, g in enumerate(G):
            x = R + i * w
            ok = g["accepted"]
            self.text(x, 0.16, NAMES[g["label"]] if ok else "no action", color=COLOR[g["label"]] if ok else DIM,
                      bold=ok)
            self.text(x, 0.128, f"{g['conf'] * 100:.0f}%  ·  {g['window_ms'] + g['infer_ms']:.0f} ms", size=SMALL,
                      color=DIM)

    def draw_footer(self, now):
        keys = "r  room reset     t  self-test     w  raw CSI     l  LED     m  media keys" + \
            (" (on)" if self.st.media else "") + "     q  quit"
        self.text(L, 0.035, keys, size=SMALL, color=FAINT)
        notes = [n for t, n in self.st.notes if now - t < 4]
        msg, col = None, ACCENT
        if self.st.error:
            msg, col = "Board: " + self.st.error, BAD
        elif not self.replay and self.st.t_first is None:
            msg, col = f"waiting for {self.src.port}…", DIM
        elif not self.replay and not self.st.status and self.st.t_first and now - self.st.t_first > 4:
            msg, col = "no CHIP lines: is the receiver flashed with env rxchip?", BAD
        elif notes:
            msg = notes[-1]
        if msg:
            self.text(L, 0.075, msg, color=col)

    def frame(self, _=None):
        now = self.src.now()
        with self.st.lock:
            self.ui.clear()
            self.ui.set_xlim(0, 1), self.ui.set_ylim(0, 1)
            self.ui.axis("off")
            self.draw_header(now)
            self.draw_card(now)
            self.draw_probs()
            self.draw_trace(now)
            self.draw_waterfall(now)
            self.draw_history()
            self.draw_footer(now)

    # -------------------------------------------------------------- input
    def on_gesture(self, g):
        if self.st.media and g["accepted"] and g["label"] in VK and os.name == "nt":
            import ctypes
            u = ctypes.windll.user32
            u.keybd_event(VK[g["label"]], 0, 1, 0)
            u.keybd_event(VK[g["label"]], 0, 3, 0)

    def on_key(self, e):
        k = (e.key or "").lower()
        if k == "r":
            self.src.send("CHIPRESET")
        elif k == "t":
            self.st.selftest = None
            self.src.send("SELFTEST")
        elif k == "w":
            self.src.send(f"RAW {0 if self.st.raw else 1}")
        elif k == "l":
            self.src.send(f"LED {0 if self.st.led else 1}")
        elif k == "m":
            self.st.media = not self.st.media
            self.st.note(self.src.now(), "media keys " + ("ON" if self.st.media else "off"))
        elif k == "q":
            self.plt.close(self.fig)

    def run(self):
        from matplotlib.animation import FuncAnimation
        self.src.on_gesture = self.on_gesture
        self.src.start()
        self.anim = FuncAnimation(self.fig, self.frame, interval=60, cache_frame_data=False)
        self.plt.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port", nargs="?", help="the receiver's serial port, e.g. COM12")
    ap.add_argument("--replay", help="a recorded session folder instead of a board")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed")
    ap.add_argument("--media-keys", action="store_true", help="press Windows media keys on gestures")
    ap.add_argument("--no-log", action="store_true", help="don't save the gestures to data/live/chip_<time>/")
    ap.add_argument("--snapshot", help="replay only: save a picture instead of opening the window")
    ap.add_argument("--at", type=int, default=3, help="snapshot: just after this gesture (1-based)")
    a = ap.parse_args()
    if not a.port and not a.replay:
        ap.error("give the board's port (e.g. COM12) or --replay <session folder>")
    state = State()
    if a.replay:
        src = ReplaySource(a.replay, state, a.speed)
    else:
        log = None if a.no_log else os.path.join(ROOT, "data", "live", "chip_" + time.strftime("%Y%m%d_%H%M%S"))
        src = BoardSource(a.port, state, log)
        if log:
            with open(os.path.join(log, "meta.json"), "w") as f:
                json.dump(dict(port=a.port, started=time.strftime("%Y-%m-%d %H:%M:%S")), f)
    if a.snapshot:
        if not a.replay:
            ap.error("--snapshot needs --replay")
        import matplotlib
        matplotlib.use("Agg")
        G = [t for t, ln in src.lines if ln.startswith("GESTURE")]
        acc = [t for t, ln in src.lines if ln.startswith("GESTURE") and ln.split(",")[4] == "1"]
        t = (acc or G)[min(a.at, len(acc or G)) - 1] + 0.4
        src.fixed = t
        src.feed_until(t)
        d = Demo(src, state, a.media_keys)
        d.frame()
        d.fig.savefig(a.snapshot, dpi=110)
        print(f"wrote {a.snapshot} ({len(state.gestures)} movements so far)")
        return
    d = Demo(src, state, a.media_keys)
    try:
        d.run()
    finally:
        src.close()
        if isinstance(src, BoardSource) and src.log:
            print(f"gestures saved to {src.log_path}")


if __name__ == "__main__":
    main()
