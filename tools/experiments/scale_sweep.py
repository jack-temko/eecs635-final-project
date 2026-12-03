"""Sweep the ESP32 CSI scaling settings live and score each one.

    python tools/experiments/scale_sweep.py COM11 [--secs 8]

Needs the rx_hotspot_htltf firmware (256-byte packets: L-LTF + HT-LTF), which
accepts "CFG <merge> <shift>" over serial (shift -1 = automatic scaling).

Two passes over the same settings: first keep still / leave the area, then
wave a hand near the board the whole time. For each setting and each field
(L-LTF, HT-LTF) it reports mean magnitude, fraction of int8 values at the rails,
the DC-slot magnitude, motion score still vs wave, and their ratio (contrast).
Raw lines are saved to data/scale_sweep_<time>.csv for later re-analysis.
"""

import argparse
import os
import sys
import time

import numpy as np
import serial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import csi_format  # noqa: E402

CONFIGS = [(1, -1), (0, -1)] + [(0, s) for s in (0, 2, 4, 6, 8, 10, 12, 15)]
ROLL = 20


def name(cfg):
    m, s = cfg
    return f"merge={m} " + ("auto" if s < 0 else f"shift={s:<2d}")


def motion(amps):
    """Mean rolling std/mean of per-packet-normalized amplitude."""
    if len(amps) < ROLL + 5:
        return np.nan
    a = np.stack(amps)
    a = a / (a.mean(1, keepdims=True) + 1e-6)
    w = np.lib.stride_tricks.sliding_window_view(a, ROLL, axis=0)
    return float((w.std(-1) / (w.mean(-1) + 1e-6)).mean())


def stats(raws):
    out = {}
    for field, half in (("lltf", slice(0, 128)), ("ht", slice(128, 256))):
        amps = [csi_format.amplitudes(r, field) for r in raws]
        seg = np.stack([r[half] for r in raws]).astype(int) if raws else np.zeros((0, 128))
        dc = np.hypot(seg[:, 0], seg[:, 1]).mean() if len(seg) else np.nan
        out[field] = dict(mag=float(np.mean([a.mean() for a in amps])) if amps else np.nan,
                          clip=float((np.abs(seg) >= 127).mean()) if len(seg) else np.nan,
                          dc=float(dc), motion=motion(amps))
    return out


class Board:
    def __init__(self, port, log):
        self.ser = serial.Serial(port, 921600, timeout=0.2)
        self.buf = b""
        self.log = log

    def lines(self):
        self.buf += self.ser.read(self.ser.in_waiting or 1)
        *ls, self.buf = self.buf.split(b"\n")
        return [x.decode("ascii", "ignore").strip() for x in ls]

    def set(self, cfg):
        self.ser.write(f"CFG {cfg[0]} {cfg[1]}\n".encode())
        t_end = time.time() + 3
        while time.time() < t_end:
            for ln in self.lines():
                if ln.startswith("CFG_OK"):
                    self.log.write(f"# {time.time():.6f} {ln}\n")
                    return True
        return False

    def collect(self, secs, tag):
        raws, t_end = [], time.time() + secs
        while time.time() < t_end:
            for ln in self.lines():
                if not ln.startswith("CSI,"):
                    continue
                p = ln.split(",")
                if len(p) != 9:
                    continue
                raw = csi_format.decode_hex(p[8])
                if raw is not None and len(raw) == 256:
                    raws.append(raw)
                    self.log.write(f"{time.time():.6f},{tag},{ln[4:]}\n")
        return raws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("--secs", type=float, default=8, help="seconds recorded per setting per pass")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    os.makedirs(os.path.join(root, "data"), exist_ok=True)
    path = os.path.join(root, "data", time.strftime("scale_sweep_%Y%m%d_%H%M%S.csv"))
    log = open(path, "w", buffering=1)
    log.write("host_time,tag,seq,esp_us,rssi,rate,sig_mode,first_word_invalid,len,data\n")
    b = Board(args.port, log)

    results = {}
    for phase, prompt in (("still", "Keep still / step away from the board."),
                          ("wave", "Wave a hand ~30 cm from the board the WHOLE time.")):
        input(f"\n{prompt}  Press Enter to start the {phase} pass "
              f"({len(CONFIGS)} settings x {args.secs:.0f} s)...")
        for cfg in CONFIGS:
            if not b.set(cfg):
                print(f"  {name(cfg)}: no CFG_OK reply (old firmware?)")
                continue
            b.collect(0.7, "settle")                      # let the new setting take effect
            raws = b.collect(args.secs, f"{phase}|{cfg[0]}|{cfg[1]}")
            results[(phase, cfg)] = (len(raws) / args.secs, stats(raws))
            st = results[(phase, cfg)][1]
            print(f"  {name(cfg)}  {len(raws) / args.secs:5.1f} pkt/s   "
                  f"L mag {st['lltf']['mag']:5.1f}   HT mag {st['ht']['mag']:5.1f}   "
                  f"HT clip {st['ht']['clip']:.1%}")
    b.set((1, -1))                                         # back to the default
    log.close()

    print(f"\nsaved {path}\n")
    hdr = (f"{'setting':16s}{'pkt/s':>6s} | {'field':6s}{'mag':>6s}{'dc':>6s}{'clip':>7s}"
           f"{'still':>8s}{'wave':>8s}{'contrast':>9s}")
    print(hdr)
    print("-" * len(hdr))
    for cfg in CONFIGS:
        if ("still", cfg) not in results or ("wave", cfg) not in results:
            continue
        rate = (results[("still", cfg)][0] + results[("wave", cfg)][0]) / 2
        for i, field in enumerate(("lltf", "ht")):
            s, w = results[("still", cfg)][1][field], results[("wave", cfg)][1][field]
            print(f"{name(cfg) if i == 0 else '':16s}{f'{rate:.0f}' if i == 0 else '':>6s} | "
                  f"{'L-LTF' if field == 'lltf' else 'HT-LTF':6s}{s['mag']:6.1f}{s['dc']:6.1f}"
                  f"{max(s['clip'], w['clip']):7.1%}{s['motion']:8.3f}{w['motion']:8.3f}"
                  f"{w['motion'] / (s['motion'] + 1e-9):8.1f}x")
    print("\ncontrast = wave motion / still motion (higher is better). "
          "Watch clip: >1% means the shift is too big.")


if __name__ == "__main__":
    main()
