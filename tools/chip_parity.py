"""Check the receiver's C pipeline (firmware/src/chip_infer.c) against the PC live tool on recordings.

Both get the same packets with the receiver's own clock (esp_us): the C code built for the PC
(tools/chip_sim, gcc or WSL gcc) and gesture_live.Detector + gesture_cnn.LiveCNN. Compares the
movements each one finds and what it says about them.

    python tools/chip_parity.py                      # a few sessions of different people / rooms
    python tools/chip_parity.py data/meg/20261209_203438_leep-study-room
"""
import argparse
import csv
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import csi_format  # noqa: E402

SIM_DIR = os.path.join(HERE, "chip_sim")
SRC = [os.path.join(SIM_DIR, "chip_sim.c"), os.path.join(ROOT, "firmware", "src", "chip_infer.c")]
DEFAULT = ["jack/20261209_145821_anshutz-library-study-room", "meg/20261209_203438_leep-study-room",
           "samantha/20261209_151218_anshutz-library-study-room", "aqila/20261207_174316_home40",
           "jack/20261208_212748_leep2-classroom"]


def wsl_path(p):
    p = os.path.abspath(p).replace("\\", "/")
    return f"/mnt/{p[0].lower()}{p[2:]}" if p[1] == ":" else p


def run(args, use_wsl):
    if use_wsl:
        cmd = " ".join("'" + (wsl_path(a) if os.path.exists(a) or a.startswith(HERE) or a.startswith(ROOT) else a)
                       + "'" for a in args)
        return subprocess.run(["wsl.exe", "-d", "Ubuntu", "--", "bash", "-lc", cmd], capture_output=True, text=True)
    return subprocess.run(args, capture_output=True, text=True)


def build():
    """Compile tools/chip_sim/chip_sim; returns (binary, use_wsl)."""
    use_wsl = shutil.which("gcc") is None and os.name == "nt"
    exe = os.path.join(SIM_DIR, "chip_sim")
    args = ["gcc", "-O2", "-Wall", "-Wextra", "-Wno-unused-parameter", "-I" + os.path.join(ROOT, "firmware", "src"),
            *SRC, "-lm", "-o", exe]
    if use_wsl:
        args[5] = "-I" + wsl_path(os.path.join(ROOT, "firmware", "src"))
    r = run(args, use_wsl)
    if r.returncode != 0:
        sys.exit("gcc failed:\n" + r.stdout + r.stderr)
    if r.stderr.strip():
        print(r.stderr.strip())
    return exe, use_wsl


def packets(path):
    """[(t_us, seq, rssi, raw int8[384])] of the session's 40 MHz HT-LTF packets on the receiver's
    clock, as the firmware builds it (chip_task.c chip_feed): the 32-bit packet timestamp's steps,
    except a step that is negative or over 2 s (a corrupt timestamp, seen in recordings) takes the
    time between the two packets from the other clock (the board's CPU timer; here the laptop's)."""
    out, t, prev = [], None, None
    with csi_format.open_csv(os.path.join(path, "csi.csv")) as f:
        for r in csv.DictReader(f):
            raw = csi_format.decode_hex(r["data"])
            if raw is None or len(raw) != 384:
                continue
            try:
                us, seq, rssi = int(r["esp_us"]) & 0xFFFFFFFF, int(r["seq"]), int(float(r["rssi"]))
                host = float(r["host_time"])
            except ValueError:
                continue
            if t is None:
                t = us
            else:
                dt = (us - prev[0]) & 0xFFFFFFFF
                dt = dt - (1 << 32) if dt >= 1 << 31 else dt
                if dt <= 0 or dt > 2_000_000:
                    dt = max(1, int(round((host - prev[1]) * 1e6)))
                t += dt
            prev = (us, host)
            out.append((t, seq, rssi, raw))
    return out


def chip_run(exe, use_wsl, pk, tmp):
    fn = os.path.join(tmp, "packets.bin")
    with open(fn, "wb") as f:
        for us, seq, rssi, raw in pk:
            f.write(struct.pack("<qIi", us, seq & 0xFFFFFFFF, rssi))
            f.write(raw[128:384].tobytes())
    r = run([exe, fn], use_wsl)
    if r.returncode != 0:
        sys.exit("chip_sim failed:\n" + r.stdout + r.stderr)
    segs, end = [], None
    for ln in r.stdout.splitlines():
        p = ln.split(",")
        if p[0] == "G":
            segs.append(dict(start=int(p[1]) / 1e6, end=int(p[2]) / 1e6, label=p[3], conf=float(p[4]),
                             accepted=p[5] == "1", p=np.array([float(v) for v in p[6:10]]), pkts=int(p[10])))
        elif p[0] == "END":
            end = dict(n=int(p[1]), drops=int(p[2]), win_us=int(p[3]), inf_us=int(p[4]))
    return segs, end


def python_run(pk):
    import gesture_cnn as C
    import gesture_live as G
    cnn = C.LiveCNN()
    det = G.Detector(cnn=cnn)
    order = [C.LIVE_LABEL[c] for c in C.CLASSES]
    segs = []
    for us, seq, rssi, raw in pk:
        d = det.push(us / 1e6, csi_format.amplitudes(raw), float(rssi))
        if d:
            segs.append(dict(start=d["start"], end=d["end"], label=d["label"], conf=d["conf"],
                             accepted=bool(d["accepted"]), p=np.array([d["probs"][k] for k in order])))
    return segs, len(det.drops)


def compare(name, chip, py):
    used, rows = set(), []
    for c in chip:
        j = min(range(len(py)), key=lambda k: abs(py[k]["start"] - c["start"]) + abs(py[k]["end"] - c["end"]),
                default=None)
        if j is None or j in used or abs(py[j]["start"] - c["start"]) + abs(py[j]["end"] - c["end"]) > 0.05:
            rows.append((c, None))
            continue
        used.add(j)
        rows.append((c, py[j]))
    both = [(c, p) for c, p in rows if p is not None]
    same_t = sum(abs(c["start"] - p["start"]) < 1e-5 and abs(c["end"] - p["end"]) < 1e-5 for c, p in both)
    same_lab = sum(c["label"] == p["label"] for c, p in both)
    same_acc = sum(c["accepted"] == p["accepted"] for c, p in both)
    dp = max((abs(c["conf"] - p["conf"]) for c, p in both if c["label"] == p["label"]), default=0.0)
    print(f"{name}: chip {len(chip)} movements, PC {len(py)}; matched {len(both)} ({same_t} to the packet); "
          f"same label {same_label_pct(same_lab, both)}, same action {same_label_pct(same_acc, both)}, "
          f"max |confidence diff| {dp:.4f}")
    for c, p in rows:
        if p is None:
            print(f"   chip only: {c['start']:.2f}-{c['end']:.2f} {c['label']} {c['conf']:.2f}")
        elif c["label"] != p["label"] or c["accepted"] != p["accepted"]:
            print(f"   differs at {c['start']:.2f}: chip {c['label']} {c['conf']:.2f}, PC {p['label']} {p['conf']:.2f}")
    chip_starts = [c["start"] for c, p in both]
    for p in py:
        if not any(abs(p["start"] - s) < 1e-9 for s in chip_starts) and \
                not any(q is p for _, q in both):
            print(f"   PC only: {p['start']:.2f}-{p['end']:.2f} {p['label']} {p['conf']:.2f}")
    return len(chip), len(py), len(both), same_lab, same_acc


def same_label_pct(k, both):
    return f"{k}/{len(both)}" if both else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*")
    a = ap.parse_args()
    paths = a.sessions or [os.path.join(ROOT, "data", s) for s in DEFAULT]
    exe, use_wsl = build()
    st = run([exe, "--selftest"], use_wsl)
    print(st.stdout.strip().splitlines()[0])
    tot = np.zeros(5, int)
    with tempfile.TemporaryDirectory() as tmp:
        for path in paths:
            if not os.path.isdir(path):
                print(f"{path}: not on this computer, skipped")
                continue
            pk = packets(path)
            if len(pk) < 2000:
                print(f"{os.path.basename(path)}: only {len(pk)} 40 MHz packets, skipped")
                continue
            chip, end = chip_run(exe, use_wsl, pk, tmp)
            py, _ = python_run(pk)
            tot += compare(os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path), chip, py)
            if end and chip:
                print(f"   (PC build: window {end['win_us'] / len(chip) / 1e3:.1f} ms, nets {end['inf_us'] / len(chip) / 1e3:.1f} ms"
                      " per movement)")
    print(f"total: chip {tot[0]}, PC {tot[1]}, matched {tot[2]}, same label {tot[3]}, same action {tot[4]}")


if __name__ == "__main__":
    main()
