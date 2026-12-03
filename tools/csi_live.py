"""Live CSI viewer + recorder for the ESP32-S3 CSI firmware (any capture mode).

    python tools/csi_live.py COM5                         # just watch
    python tools/csi_live.py COM5 --record data/wave.csv  # watch and save
    python tools/csi_live.py COM5 --window 300            # 5 minutes of history

Panels (the bottom three share a time axis, seconds before now):
  1. Amplitude heatmap of the last few seconds (time x subcarrier). A hand wave
     shows up as vertical streaks across many subcarriers.
  2. Motion score on a FIXED scale (--motion-max), so long-term behavior is
     comparable. The dashed line is the quiet level (median of the window);
     the readout says how many times above it the last second was.
  3. Packets per second (the analysis wants a steady ~80-100).
  4. Signal strength (RSSI). Hand blocking the line shows as dips.

Close the window to stop. Requires: pip install pyserial numpy matplotlib PyQt6
"""

import argparse
import collections
import threading
import time

import os
import re
import sys

import numpy as np
import serial
import matplotlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csi_format  # noqa: E402
import csi_stream  # noqa: E402

matplotlib.use("QtAgg")  # this Python has no Tk; needs PyQt6
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

HEATMAP_S = 5       # seconds shown in the heatmap
MOTION_WIN_S = 0.2  # seconds in the rolling-std window (20 packets at 100 Hz, 40 at 200 Hz)
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse_line(line: str):
    """Return (seq, esp_us, rssi, n_bytes, amplitudes) or None.

    amplitudes = signal-carrying subcarriers only, low to high frequency
    (52 / 56 / 114 of them depending on the capture mode, see csi_format.py).
    """
    if not line.startswith("CSI,"):
        return None
    parts = line.strip().split(",")
    if len(parts) not in (9, 10):          # 10th field: noise floor (binary firmware)
        return None
    raw = csi_format.decode_hex(parts[8])
    if raw is None:
        return None
    try:
        return int(parts[1]), int(parts[2]), int(parts[3]), len(raw), csi_format.amplitudes(raw)
    except ValueError:
        return None


class Live:
    """Everything the reader thread produces; the plot only reads it."""

    def __init__(self, window_s):
        self.lock = threading.Lock()
        self.heat = collections.deque(maxlen=HEATMAP_S * 250)       # (t, normalized amps)
        self.motion = collections.deque(maxlen=window_s * 250)      # (t, motion score)
        self.seconds = collections.deque(maxlen=window_s + 2)       # (t, pkt count, median rssi)
        self.recent = collections.deque(maxlen=400)                 # (t, amps)
        self.types = collections.Counter()
        self.mode, self.n_sub, self.rssi = "waiting for data", 0, 0
        self.total = 0
        self._sec_t, self._sec_n, self._sec_rssi = int(time.time()), 0, []

    def add(self, now, rssi, n_bytes, amp):
        self.total += 1
        sec = int(now)
        if sec != self._sec_t:
            with self.lock:
                self.seconds.append((self._sec_t + 1.0, self._sec_n,
                                     float(np.median(self._sec_rssi)) if self._sec_rssi else np.nan))
                for missing in range(self._sec_t + 1, sec):          # seconds with no data at all
                    self.seconds.append((missing + 1.0, 0, np.nan))
            self._sec_t, self._sec_n, self._sec_rssi = sec, 0, []
        self._sec_n += 1
        self._sec_rssi.append(rssi)
        self.rssi = rssi
        # Motion and heatmap follow the most common packet type (a phone hotspot mixes in beacons).
        self.types[n_bytes] += 1
        if n_bytes != self.types.most_common(1)[0][0]:
            return
        a = amp / (amp.mean() + 1e-6)                                  # remove per-packet gain (AGC)
        if self.recent and len(self.recent[-1][1]) != len(a):
            self.recent.clear()
        self.recent.append((now, a))
        with self.lock:
            if self.heat and len(self.heat[-1][1]) != len(a):
                self.heat.clear()
            self.heat.append((now, a))
            if now - self.recent[0][0] >= MOTION_WIN_S:
                w = np.array([x for tt, x in self.recent if tt >= now - MOTION_WIN_S])
                self.motion.append((now, float((w.std(0) / (w.mean(0) + 1e-6)).mean())))
        self.mode, self.n_sub = csi_format.mode_name(n_bytes), len(a)


def reader(port, baud, live, record_path, stop):
    out = open(record_path, "w", buffering=1) if record_path else None
    if out:
        out.write("host_time,seq,esp_us,rssi,rate,sig_mode,first_word_invalid,len,data,noise_floor\n")
    with serial.Serial(port, baud, timeout=1) as ser:
        ser.reset_input_buffer()
        reader = csi_stream.LineReader()     # binary frames or text lines
        while not stop.is_set():
            # chunked reads: readline() makes one OS call per byte and falls behind at high rates
            for line in reader.feed(ser.read(ser.in_waiting or 1)):
                handle(line, live, out)
    if out:
        out.close()


def handle(line, live, out):
    parsed = parse_line(line)
    if parsed is None:
        text = ANSI.sub("", line).strip()
        # Skip the half line we join mid-stream on startup.
        if text and not re.fullmatch(r"[0-9a-f,]+", text):
            print("[esp]", text)
        return
    now = time.time()
    if out:
        out.write(f"{now:.6f},{line[4:].strip()}\n")
    _, _, rssi, n_bytes, amp = parsed
    live.add(now, rssi, n_bytes, amp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", help="serial port, e.g. COM5")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--record", help="CSV file to save raw CSI lines to")
    ap.add_argument("--window", type=int, default=120, help="seconds of history in the lower plots (default 120)")
    ap.add_argument("--motion-max", type=float, default=0.25, help="fixed top of the motion plot (default 0.25)")
    args = ap.parse_args()

    live = Live(args.window)
    stop = threading.Event()
    t = threading.Thread(target=reader, args=(args.port, args.baud, live, args.record, stop), daemon=True)
    t.start()

    fig = plt.figure(figsize=(11, 9))
    gs = fig.add_gridspec(4, 1, height_ratios=[2, 1.6, 0.8, 0.8], hspace=0.35)
    ax_hm = fig.add_subplot(gs[0])
    ax_m = fig.add_subplot(gs[1])
    ax_r = fig.add_subplot(gs[2], sharex=ax_m)
    ax_s = fig.add_subplot(gs[3], sharex=ax_m)

    hm = ax_hm.imshow(np.zeros((52, 10)), aspect="auto", origin="lower", cmap="viridis",
                      interpolation="nearest", extent=(-HEATMAP_S, 0, -0.5, 51.5))
    ax_hm.set_ylabel("subcarrier\n(low → high freq.)")
    ax_hm.set_xlabel("seconds ago", labelpad=1)

    (motion_line,) = ax_m.plot([], [], lw=0.8, color="#2a9d8f")
    quiet_line = ax_m.axhline(np.nan, ls="--", lw=1, color="#555")
    ax_m.set_ylim(0, args.motion_max)
    ax_m.set_ylabel("motion score")
    motion_txt = ax_m.text(0.01, 0.95, "", transform=ax_m.transAxes, va="top", fontsize=10,
                           bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
    clip_txt = ax_m.text(0.99, 0.95, "", transform=ax_m.transAxes, va="top", ha="right", color="#c1121f")

    (rate_line,) = ax_r.plot([], [], drawstyle="steps-post", color="#264653")
    ax_r.axhspan(0, 50, color="#e76f51", alpha=0.12, lw=0)               # too slow for good analysis
    ax_r.set_ylim(0, 130)
    ax_r.set_ylabel("pkt/s")

    (rssi_line,) = ax_s.plot([], [], color="#6a4c93")
    ax_s.axhspan(-60, -40, color="#2a9d8f", alpha=0.10, lw=0)             # range of our good sessions
    ax_s.set_ylim(-90, -20)
    ax_s.set_ylabel("RSSI (dBm)")
    ax_s.set_xlabel("seconds ago")
    ax_m.set_xlim(-args.window, 0)
    for ax in (ax_m, ax_r, ax_s):
        ax.grid(alpha=0.25)
    plt.setp(ax_m.get_xticklabels(), visible=False)
    plt.setp(ax_r.get_xticklabels(), visible=False)

    def update(_):
        now = time.time()
        with live.lock:
            heat = list(live.heat)
            motion = np.array(live.motion) if live.motion else np.zeros((0, 2))
            secs = np.array(live.seconds) if live.seconds else np.zeros((0, 3))
        if heat:
            ht = np.array([h[0] for h in heat])
            amp = np.stack([h[1] for h in heat])
            keep = ht >= now - HEATMAP_S
            if keep.sum() > 2:
                img = amp[keep].T
                hm.set_data(img)
                hm.set_extent((ht[keep][0] - now, 0, -0.5, img.shape[0] - 0.5))
                ax_hm.set_xlim(-HEATMAP_S, 0)
                hm.set_clim(np.percentile(img, 2), np.percentile(img, 98))
        if len(motion):
            mt = motion[:, 0] - now
            mv = motion[:, 1]
            motion_line.set_data(mt, np.minimum(mv, args.motion_max * 0.995))
            quiet = float(np.percentile(mv, 25))   # robust to a lot of activity in the window
            quiet_line.set_ydata([quiet, quiet])
            last = mv[mt >= -1]
            peak = np.percentile(last, 90) if last.size else np.nan
            motion_txt.set_text(f"quiet level {quiet:.3f}   last second ×{peak / (quiet + 1e-9):.1f}")
            n_clip = int((mv[mt >= -args.window] > args.motion_max).sum())
            clip_txt.set_text(f"{n_clip} points above the scale (--motion-max)" if n_clip else "")
        if len(secs):
            st = secs[:, 0] - now
            rate_line.set_data(np.r_[st, 0], np.r_[secs[:, 1], secs[-1, 1]])
            rssi_line.set_data(st, secs[:, 2])
            rate_now = secs[-1, 1]
            ax_r.set_ylim(0, max(130, secs[:, 1].max() * 1.1))
        else:
            rate_now = 0
        ax_hm.set_title(f"{rate_now:.0f} pkt/s   RSSI {live.rssi} dBm   {live.mode}, {live.n_sub} subcarriers"
                        + (f"   recording → {args.record}" if args.record else ""))
        return ()

    _anim = FuncAnimation(fig, update, interval=100, cache_frame_data=False)
    plt.show()
    stop.set()
    t.join(timeout=2)


if __name__ == "__main__":
    main()
