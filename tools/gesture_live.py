"""Train a gesture model and run it live (or on a recording).

    python tools/gesture_live.py train data/jack/20261124_223720_apartment-alone [more sessions]
    python tools/gesture_live.py replay data/jack/<session>  # run the live detector over a recording
    python tools/gesture_live.py live COM11                  # big on-screen readout
    python tools/gesture_live.py live COM11 --media-keys     # also press next/prev/play-pause

Pipeline (the same one the on-device version will use):
  1. Per-packet amplitude, normalized by its mean (removes automatic gain changes).
  2. Motion score = rolling std/mean over 20 packets. Quiet floor = median of the calmer
     part of the last 10 s; "active" = motion above max(floor + 4*MAD, 1.4*floor).
  3. Segmentation: a movement segment runs from the first active packet until the motion
     has been quiet for QUIET_END s (shorter gaps are bridged).
  4. When a segment ends, the whole segment (plus 0.3 s each side) is classified:
     swipe / swipe_back / palm_in / palm_out / other.
       swipe, swipe_back  one continuous burst (~3.2 s / ~3.7 s); deciding after the burst
                          ends means swipe+back isn't mistaken for a swipe halfway through
       palm_in            the reach-in burst of a palm (the hold is still, so a palm is two
                          bursts): fires pause/resume right away
       palm_out           the pull-back burst after a palm hold: ignored
       other              anything else (rests, fidgeting, walking)
  5. swipe / swipe_back / palm_in fire an action if p >= MIN_CONF.
Training segments come from running the same segmenter over a recording and labeling
each segment by the trial it overlaps.
"""

import argparse
import collections
import csv
import os
import pickle
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_session as A  # noqa: E402
import csi_format  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(ROOT, "models", "gesture_logreg.pkl")
ACTIONS = {"swipe": ">>  Next track", "swipe_back": "<<  Previous track", "palm_in": "||  Pause / resume"}
TRIAL_TO_FIRST = {"swipe": "swipe", "swipe_back": "swipe_back", "palm": "palm_in"}
VK = {"swipe": 0xB0, "swipe_back": 0xB1, "palm_in": 0xB3}   # Windows media keys
QUIET_END, PAD, MIN_SEG, MAX_SEG, MIN_CONF = 0.6, 0.3, 0.25, 8.0, 0.6


def make_model():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))


def session_name(path):
    return os.path.basename(os.path.normpath(path))


def seg_features(amp, mot, active):
    """Shape features of a whole movement segment (duration-independent) + duration and gaps."""
    base = A.features(amp, mot)
    on = np.flatnonzero(active)
    gaps = np.diff(on) if on.size > 1 else np.array([0])
    return np.r_[base, len(amp), active.mean(), gaps.max() / max(len(amp), 1)]


# ------------------------------------------------------------------ segmenter / detector
class Detector:
    """Feed packets; returns a dict when a movement segment ends (classified if a model is set)."""

    def __init__(self, bundle=None):
        self.model = (bundle or {}).get("model")
        self.t = collections.deque(maxlen=8000)
        self.amp = collections.deque(maxlen=8000)
        self.motion = collections.deque(maxlen=8000)
        self.floor, self.thr = None, None
        self.state = "armed"               # armed (quiet) / event (inside a movement)
        self.last_probs = {}
        self._floor_t = 0.0
        self._seg_start = None
        self._last_active = None
        self._rate = 80.0

    def _update_floor(self, now):
        if now - self._floor_t < 0.5 or self.state != "armed":
            return
        self._floor_t = now
        t = np.fromiter(self.t, float)
        m = np.fromiter(self.motion, float)
        ok = np.isfinite(m)
        if ok.sum() < 50 or t[ok][0] > now - 3:
            return
        q = m[ok & (t >= now - 10)]
        q = q[q <= np.percentile(q, 30) * 3]          # ignore the busy part of the last 10 s
        fl = float(np.median(q))
        if fl > 0:
            self.floor, self.thr = fl, max(fl + 4 * float(np.median(np.abs(q - fl))), 1.4 * fl)
            self._rate = ok.sum() / max(t[-1] - t[ok][0], 1e-3)

    def push(self, now, amp):
        a = amp / (amp.mean() + 1e-6)
        self.t.append(now)
        self.amp.append(a)
        if len(self.amp) < A.ROLL:
            self.motion.append(np.nan)
            return None
        w = np.array(list(self.amp)[-A.ROLL:])
        m = float((w.std(0) / (w.mean(0) + 1e-6)).mean())
        self.motion.append(m)
        self._update_floor(now)
        if self.thr is None:
            return None
        if m > self.thr:
            if self._seg_start is None:
                self._seg_start = now
                self.state = "event"
            self._last_active = now
            if now - self._seg_start > MAX_SEG:            # someone walking around: drop it
                self._seg_start, self.state = None, "armed"
            return None
        if self._seg_start is not None and now - self._last_active >= QUIET_END:
            start, end = self._seg_start, self._last_active
            self._seg_start, self.state = None, "armed"
            if end - start >= MIN_SEG:
                return self._segment(start, end, now)
        return None

    def _segment(self, start, end, now):
        t = np.fromiter(self.t, float)
        i = np.flatnonzero((t >= start - PAD) & (t <= end + PAD))
        mot = np.nan_to_num(np.fromiter(self.motion, float)[i])
        x = seg_features(np.array(self.amp)[i], mot, mot > self.thr)
        d = dict(start=start, end=end, fired=now, x=x)
        if self.model is not None:
            p = self.model.predict_proba(x[None])[0]
            self.last_probs = dict(zip(self.model.classes_, p.round(2)))
            k = int(np.argmax(p))
            d.update(label=self.model.classes_[k], conf=float(p[k]), probs=self.last_probs)
            d["accepted"] = d["label"] in ACTIONS and p[k] >= MIN_CONF
        return d


def load_bundle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ------------------------------------------------------------------ data
def read_stream(path):
    """(host_time, label, raw) for the session's dominant packet type."""
    rows = []
    with open(os.path.join(path, "csi.csv")) as f:
        for r in csv.DictReader(f):
            raw = csi_format.decode_hex(r["data"])
            if raw is None:
                continue
            try:
                rows.append((float(r["host_time"]), r["label"], raw))
            except ValueError:
                continue
    n = collections.Counter(len(x[2]) for x in rows).most_common(1)[0][0]
    return [x for x in rows if len(x[2]) == n]


def gesture_trials(path):
    """Every gesture trial with a GO period, ok or not (a redone gesture still happened)."""
    return [x for x in csv.DictReader(open(os.path.join(path, "trials.csv")))
            if x["label"] in TRIAL_TO_FIRST and x["go_start"] and x["go_end"]]


def owner(seg, trials):
    """The gesture trial a segment belongs to: its start lies in [GO - 1 s, GO end + 1.5 s]."""
    for tr in trials:
        if float(tr["go_start"]) - 1.0 <= seg["start"] <= float(tr["go_end"]) + 1.5:
            return tr
    return None


def labeled_segments(path):
    """Run the live segmenter over a recording and label each segment."""
    det = Detector()
    trials = gesture_trials(path)
    segs = []
    for t, lab, raw in read_stream(path):
        d = det.push(t, csi_format.amplitudes(raw))
        if d:
            d["rec_label"] = lab
            segs.append(d)
    seen = collections.Counter()
    for d in segs:
        tr = owner(d, trials)
        d["trial"] = tr
        if tr is None:
            d["y"] = "other"
            continue
        key = id(tr)
        seen[key] += 1
        if tr["label"] == "palm":
            d["y"] = "palm_in" if seen[key] == 1 else "palm_out"
        else:
            d["y"] = TRIAL_TO_FIRST[tr["label"]] if seen[key] == 1 else "other"
        if tr["status"] != "ok":
            d["y"] = None                        # aborted / redone: don't train on it
    return segs


# ------------------------------------------------------------------ training
def train(paths, out):
    from sklearn.model_selection import LeaveOneOut, cross_val_predict
    X, y, names = [], [], []
    for p in paths:
        segs = [d for d in labeled_segments(p) if d["y"]]
        X += [d["x"] for d in segs]
        y += [d["y"] for d in segs]
        names.append(session_name(p))
        print(f"{names[-1]}: {dict(collections.Counter(d['y'] for d in segs))} segments")
    X, y = np.array(X), np.array(y)
    pred = cross_val_predict(make_model(), X, y, cv=LeaveOneOut())
    print(f"leave-one-segment-out accuracy: {(pred == y).mean():.0%}")
    for c in sorted(set(y)):
        m = y == c
        print(f"   {c:11s} {(pred[m] == c).mean():4.0%}   confused with {dict(collections.Counter(pred[m][pred[m] != c].tolist()))}")
    model = make_model().fit(X, y)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(dict(model=model, classes=list(model.classes_), sessions=names), f)
    print(f"saved {out}")


# ------------------------------------------------------------------ replay
def replay(path, model_path):
    bundle = load_bundle(model_path)
    model = bundle["model"]
    segs = labeled_segments(path)
    trials = [x for x in gesture_trials(path) if x["status"] == "ok"]
    fired = []
    for d in segs:
        p = model.predict_proba(d["x"][None])[0]
        k = int(np.argmax(p))
        d["label"] = model.classes_[k]
        if d["label"] in ACTIONS and p[k] >= MIN_CONF:
            fired.append(d)
    trained_on = session_name(path) in bundle["sessions"]
    print(f"\n{session_name(path)}  ({'TRAINING session - optimistic' if trained_on else 'held out'})")
    hits = collections.Counter()
    for tr in trials:
        got = [d["label"] for d in fired if d["trial"] and d["trial"]["trial"] == tr["trial"]]
        hits[(tr["label"], got[0] if got else "-")] += 1
    cols = ["swipe", "swipe_back", "palm_in", "-"]
    print("   true \\ fired    " + "".join(f"{c:>11s}" for c in cols))
    for lab in ["swipe", "swipe_back", "palm"]:
        print(f"   {lab:14s}  " + "".join(f"{hits[(lab, c)]:11d}" for c in cols))
    correct = sum(hits[(lab, TRIAL_TO_FIRST[lab])] for lab in TRIAL_TO_FIRST)
    extra = sum(max(0, sum(bool(d["trial"]) and d["trial"]["trial"] == tr["trial"] for d in fired) - 1) for tr in trials)
    stray = [d for d in fired if d["trial"] is None]
    print(f"   gestures fired correctly: {correct}/{len(trials)}   extra actions inside a gesture: {extra}   "
          f"stray actions: {len(stray)} {dict(collections.Counter(d['rec_label'] for d in stray))}")


# ------------------------------------------------------------------ live
def live(port, model_path, media_keys, baud):
    import serial
    import matplotlib
    matplotlib.use("QtAgg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    bundle = load_bundle(model_path)
    det = Detector(bundle)
    lock = threading.Lock()
    events = collections.deque(maxlen=8)          # all classified segments
    stats = dict(count=0, rssi=0)
    stop = threading.Event()
    types = collections.Counter()

    def press(label):
        if media_keys and label in VK:
            import ctypes
            u = ctypes.windll.user32
            u.keybd_event(VK[label], 0, 1, 0)
            u.keybd_event(VK[label], 0, 3, 0)

    def reader():
        with serial.Serial(port, baud, timeout=1) as ser:
            ser.reset_input_buffer()
            pending = b""
            while not stop.is_set():
                pending += ser.read(ser.in_waiting or 1)
                *lines, pending = pending.split(b"\n")
                for ln in lines:
                    parts = ln.decode("ascii", errors="ignore").strip().split(",")
                    if len(parts) != 9 or parts[0] != "CSI":
                        continue
                    raw = csi_format.decode_hex(parts[8])
                    if raw is None:
                        continue
                    types[len(raw)] += 1
                    if len(raw) != types.most_common(1)[0][0]:
                        continue
                    stats["count"] += 1
                    stats["rssi"] = parts[3]
                    with lock:
                        d = det.push(time.time(), csi_format.amplitudes(raw))
                    if d:
                        events.appendleft(d)
                        try:
                            if d["accepted"]:
                                press(d["label"])
                            what = ACTIONS[d["label"]] if d["accepted"] else f"(ignored: {d['label']})"
                            print(f"{time.strftime('%H:%M:%S')}  {what}  {d['conf']:.0%}  "
                                  f"{d['end'] - d['start']:.1f} s  { {k: float(v) for k, v in d['probs'].items()} }",
                                  flush=True)
                        except Exception as e:      # never let a side effect stop the reader
                            print("warning:", e)

    threading.Thread(target=reader, daemon=True).start()

    fig = plt.figure(figsize=(10, 7))
    fig.canvas.manager.set_window_title("CSI gesture detector")
    ax_txt = fig.add_axes([0, 0.74, 1, 0.26])
    ax_txt.axis("off")
    big = ax_txt.text(0.5, 0.62, "waiting for a gesture…", ha="center", va="center", fontsize=34, color="#999")
    small = ax_txt.text(0.5, 0.22, "", ha="center", va="center", fontsize=11, color="#555")
    hist = ax_txt.text(0.5, 0.02, "", ha="center", va="center", fontsize=10, color="#777")
    # confidence bars for the last movement
    classes = list(bundle["classes"])
    names = {"swipe": "swipe (next)", "swipe_back": "swipe + back (prev)", "palm_in": "palm in (pause)",
             "palm_out": "palm out (ignored)", "other": "other (ignored)"}
    ax_bar = fig.add_axes([0.25, 0.45, 0.68, 0.25])
    bars = ax_bar.barh(range(len(classes)), np.zeros(len(classes)), color="#bbb")
    ax_bar.set_yticks(range(len(classes)), [names.get(c, c) for c in classes])
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 1)
    ax_bar.axvline(MIN_CONF, ls=":", color="#e76f51", lw=1)
    ax_bar.set_xticks([0, 0.25, 0.5, MIN_CONF, 0.75, 1], ["0", "25%", "50%", "fire", "75%", "100%"])
    bar_txt = [ax_bar.text(0.01, k, "", va="center", fontsize=9) for k in range(len(classes))]
    ax = fig.add_axes([0.08, 0.07, 0.88, 0.30])
    (mline,) = ax.plot([], [], lw=0.8, color="#2a9d8f")
    thr_line = ax.axhline(np.nan, ls="--", color="#e76f51", lw=1, label="activity threshold")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(-30, 0)
    ax.set_ylim(0, 0.3)
    ax.set_xlabel("seconds ago   (bands: movement segments; green = fired an action)")
    ax.set_ylabel("motion score")
    ax.grid(alpha=0.25)
    status = ax.set_title("")
    last = dict(t=time.time(), c=0, rate=0)
    spans = []

    def update(_):
        now = time.time()
        if now - last["t"] >= 1:
            last["rate"] = (stats["count"] - last["c"]) / (now - last["t"])
            last.update(t=now, c=stats["count"])
        with lock:
            t = np.fromiter(det.t, float)
            m = np.fromiter(det.motion, float)
            thr, state = det.thr, det.state
        keep = t >= now - 30
        mline.set_data(t[keep] - now, np.minimum(m[keep], 0.299))
        if thr:
            thr_line.set_ydata([thr, thr])
        for sp in spans:
            sp.remove()
        spans.clear()
        evs = list(events)
        for d in evs:
            if d["end"] >= now - 31:
                spans.append(ax.axvspan(d["start"] - now, d["end"] - now,
                                        color="#2a9d8f" if d["accepted"] else "#999", alpha=0.18, lw=0))
        acts = [d for d in evs if d["accepted"]]
        if acts:
            d = acts[0]
            big.set_text(ACTIONS[d["label"]])
            big.set_color("#1b7f5b" if now - d["fired"] < 3 else "#333")
            hist.set_text("earlier: " + "  ·  ".join(ACTIONS[e["label"]].split("  ")[1] for e in acts[1:6]))
        if evs:
            d = evs[0]
            small.set_text(f"last movement: {d['end'] - d['start']:.1f} s, "
                           f"{now - d['fired']:.0f} s ago")
            for k, c in enumerate(classes):
                v = float(d["probs"].get(c, 0))
                bars[k].set_width(v)
                bars[k].set_color(("#1b7f5b" if d["accepted"] else "#e9c46a") if c == d["label"] else "#bbb")
                bar_txt[k].set_text(f"{v:.0%}")
        gate = {"armed": "ready (quiet)", "event": "movement…"}[state]
        status.set_text(f"{last['rate']:.0f} pkt/s   RSSI {stats['rssi']} dBm   detector: {gate}"
                        + ("   media keys ON" if media_keys else ""))
        return ()

    _anim = FuncAnimation(fig, update, interval=100, cache_frame_data=False)
    plt.show()
    stop.set()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("sessions", nargs="+")
    t.add_argument("-o", "--out", default=DEFAULT_MODEL)
    r = sub.add_parser("replay")
    r.add_argument("sessions", nargs="+")
    r.add_argument("--model", default=DEFAULT_MODEL)
    lv = sub.add_parser("live")
    lv.add_argument("port")
    lv.add_argument("--model", default=DEFAULT_MODEL)
    lv.add_argument("--media-keys", action="store_true", help="press Windows media keys on detections")
    lv.add_argument("--baud", type=int, default=921600)
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.sessions, a.out)
    elif a.cmd == "replay":
        for p in a.sessions:
            replay(p, a.model)
    else:
        live(a.port, a.model, a.media_keys, a.baud)


if __name__ == "__main__":
    main()
