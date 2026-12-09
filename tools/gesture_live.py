"""Train a gesture model and run it live (or on a recording).

    python tools/gesture_live.py train data/jack/20261124_223720_apartment-alone [more sessions]
    python tools/gesture_live.py evaluate S1 S2 S3 S4 [--extra OLDER ...] --train-best
                                       # hold out each session in turn, compare models, keep the best
    python tools/gesture_live.py live COM11                  # big on-screen readout (the CNN)
    python tools/gesture_live.py live COM11 --media-keys     # also press next/prev/play-pause
    python tools/gesture_live.py live COM11 --hgb            # gradient boosting instead (+ calibration)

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
  5. swipe / swipe_back / palm_in fire an action if p >= the model's min_conf.
Training segments come from running the same segmenter over a recording and labeling
each segment by the trial it overlaps.

Live mode classifies with the CNN (models/gesture_cnn.pt, trained by gesture_cnn.py: 3 nets
averaged, inputs computed from the packet stream as it arrives) when that file exists; --hgb
uses the gradient-boosting bundle (models/gesture_logreg.pkl) and its quick calibration.
Each action also blinks the receiver board's LED (one short blink = swipe, two = swipe + back,
one long = palm; firmware BLINK command, --no-blink to turn it off).

Every live run is saved to data/live/<date_time>/ (gitignored; --no-save turns it off) in the
recorder's endless-mode format, so the offline tools replay it like a recording. While it runs,
keys 1 swipe, 2 swipe + back, 3 palm, 0 other label the gesture you just did (events.csv,
Backspace undoes; the same rule as endless mode) and the window says whether the CNN agreed.
detections.csv logs every classified movement with the packets lost during it; a movement that
lost over LOSS_WARN of its packets is flagged on screen (the radio, not the model).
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
import csi_stream  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(ROOT, "models", "gesture_logreg.pkl")
ACTIONS = {"swipe": ">>  Next track", "swipe_back": "<<  Previous track", "palm_in": "||  Pause / resume"}
TRIAL_TO_FIRST = {"swipe": "swipe", "swipe_back": "swipe_back", "palm": "palm_in"}
VK = {"swipe": 0xB0, "swipe_back": 0xB1, "palm_in": 0xB3}   # Windows media keys
# Receiver board LED per gesture ("BLINK <count> <on ms>", firmware csi_common.c): swipe one short
# blink, swipe + back two, palm one long one.
BLINK = {"swipe": b"BLINK 1 150\n", "swipe_back": b"BLINK 2 150\n", "palm_in": b"BLINK 1 1000\n"}
QUIET_END, PAD, MIN_SEG, MAX_SEG, MIN_CONF = 0.9, 0.3, 0.25, 8.0, 0.6
# QUIET_END 0.9 s (was 0.6): a pause in the middle of a gesture (the turn of a swipe+back) no longer
# splits it in two. Held-out CNN results: new people 71% -> 78%, rig sessions 82% -> 87%
# (experiments/segment_fixes.py).
RSSI_DROP_DB = 6      # a hand in the line drops RSSI 16-28 dB on the rig; also counts as "active"
RSSI_REBASE_S = 5.0   # RSSI low this long with no motion: a new room level, not a hand (see Detector.push)
LIVE_DIR = os.path.join(ROOT, "data", "live")     # saved live runs
LABEL_KEYS = {"1": "swipe", "2": "swipe_back", "3": "palm", "0": "other"}    # = the recorder's endless keys
SHOW = {"swipe": "swipe", "swipe_back": "swipe + back", "palm": "palm", "palm_in": "palm", "other": "not a gesture"}
LOSS_WARN = 0.15      # a movement that lost this share of its packets is flagged on screen
WIN_S, LEAD_S = 5.0, 0.2   # "onset" mode: classify a fixed 5 s window from 0.2 s before motion starts


def make_model(kind="logreg"):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    if kind == "forest":
        return RandomForestClassifier(400, min_samples_leaf=2, class_weight="balanced", random_state=0)
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                              class_weight="balanced", random_state=0)
    if kind == "svm":
        return make_pipeline(StandardScaler(), SVC(C=2.0, gamma="scale", probability=True,
                                                   class_weight="balanced", random_state=0))
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))


MODEL_KINDS = ("logreg", "svm", "forest", "hgb")


def session_name(path):
    return os.path.basename(os.path.normpath(path))


def onset_features(amp, mot, rel_rssi, floor, duration_s):
    """Fixed window from just before the motion starts (what classified best offline:
    74-84% across sessions): the window shape doesn't depend on where the segmenter
    decides a movement ended."""
    rel_mot = mot / (floor + 1e-6)
    drop = A.resample(rel_rssi[:, None], 5).ravel()
    return np.r_[A.features(amp, rel_mot), duration_s, drop, rel_rssi.min(),
                 (rel_rssi < -RSSI_DROP_DB).mean()]


def dip_features(t, rssi, rssi_base, start, end, fs=50.0):
    """Pass counting from signal-strength dips: the hand blocks the line most near the
    towers, so each pass along the line leaves a dip (swipe ~1, swipe+back ~2-3). Counts at
    several sensitivities, spacing and relative depth of the dips, where they fall.
    Adding these took live-movement accuracy from 67% to 76% (swipes 60% -> 74%)."""
    from scipy.signal import find_peaks, savgol_filter
    g = np.arange(start - 0.3, end + 0.3, 1 / fs)
    if len(g) < 12 or len(t) < 2:
        return np.zeros(11)
    r = -(np.interp(g, t, rssi) - rssi_base)
    r = savgol_filter(r, 11, 2)
    span = np.ptp(r) + 1e-9
    counts = [len(find_peaks(r, prominence=q * span, distance=int(0.3 * fs))[0]) for q in (0.2, 0.3, 0.4, 0.5)]
    pk, pr = find_peaks(r, prominence=0.3 * span, distance=int(0.3 * fs))
    depths = sorted(pr["prominences"], reverse=True) + [0, 0]
    gaps = np.diff(pk) / fs if len(pk) > 1 else np.array([0.0])
    n = len(r)
    return np.r_[counts, gaps.max(), gaps.mean(), depths[1] / (depths[0] + 1e-9),
                 pk[0] / n if len(pk) else 0.5, pk[-1] / n if len(pk) else 0.5, r.max(), np.ptp(r)]


def steady_features(amp, profile):
    """How far the movement pulls each part of the spectrum away from the room's steady
    state (the quiet reference profile the detector keeps updating on its own): a profile
    over time and per subcarrier band. A still palm in the line shows up here even though
    the motion score barely moves."""
    dev = np.abs(amp / (profile + 1e-6) - 1)                  # relative change per subcarrier
    over_time = A.resample(dev.mean(1)[:, None], 10).ravel()
    bands = np.array([dev[:, g].mean() for g in np.array_split(np.arange(amp.shape[1]), 8)])
    return np.r_[over_time, bands, dev.max()]


def seg_features(amp, mot, active, rel_rssi, floor, duration_s):
    """Features of a whole movement segment.

    Motion is divided by the room's current quiet floor, so the features describe "how
    much above this room's stillness" rather than raw size: an online calibration (rescaling
    each session was worth +9-19 points across sessions). Shape features are resampled to
    fixed bins, so they don't depend on packet rate; duration is in seconds."""
    rel_mot = mot / (floor + 1e-6)
    base = A.features(amp, rel_mot)
    on = np.flatnonzero(active)
    gaps = np.diff(on) if on.size > 1 else np.array([0])
    drop = A.resample(rel_rssi[:, None], 5).ravel()
    return np.r_[base, duration_s, active.mean(), gaps.max() / max(len(amp), 1),
                 drop, rel_rssi.min(), (rel_rssi < -RSSI_DROP_DB).mean()]


# ------------------------------------------------------------------ segmenter / detector
class Detector:
    """Feed packets; returns a dict when a movement segment ends (classified if a model is set)."""

    def __init__(self, bundle=None, cnn=None):
        self.model = (bundle or {}).get("model")
        self.min_conf = (bundle or {}).get("min_conf", MIN_CONF)
        self.cnn = cnn                     # gesture_cnn.LiveCNN: classifies instead of the bundle's model
        self.defer_cnn = False             # True: return the movement unclassified with d["snap"]; the
        if cnn is not None:                # caller runs cnn.classify(start, end, snap) on its own thread
            self.min_conf = cnn.min_conf
        self.mode = (bundle or {}).get("mode", "segment")   # "segment" (whole movement) or "onset" (fixed window)
        self._pending = None
        self.t = collections.deque(maxlen=12000)          # 60 s at 200 Hz
        self.amp = collections.deque(maxlen=12000)
        self.motion = collections.deque(maxlen=12000)
        self.rssi = collections.deque(maxlen=12000)
        self.floor, self.thr = None, None
        self.rssi_base = None
        self.profile = None                # quiet reference: per-subcarrier amplitude when nothing moves
        self.state = "armed"               # armed (quiet) / event (inside a movement)
        self.last_probs = {}
        self._floor_t = 0.0
        self._seg_start = None
        self._last_active = None
        self._rate = 80.0
        self._base_t = 0.0                 # room baseline only uses packets after this time
        self._blocked_s = 0.0              # time in the current movement that only counted because of RSSI
        self.drops = collections.deque(maxlen=20)   # movements dropped for running over MAX_SEG
        self._blocked_since = None         # RSSI low but no motion since this time
        self.rebased = collections.deque(maxlen=20)  # RSSI baseline re-measured after a lasting drop

    def reset_baseline(self, at):
        """Forget the room baseline and re-measure it from packets after time `at`."""
        self.floor = self.thr = self.rssi_base = self.profile = None
        self._base_t, self._floor_t = at, 0.0
        self._pending = self._seg_start = self._last_active = None
        self.state = "armed"

    def _update_floor(self, now):
        if now - self._floor_t < 0.5 or self.state != "armed":
            return
        self._floor_t = now
        t = np.fromiter(self.t, float)
        m = np.fromiter(self.motion, float)
        ok = np.isfinite(m) & (t >= self._base_t)
        if ok.sum() < 50 or t[ok][0] > now - 3:
            return
        q = m[ok & (t >= now - 10)]
        q = q[q <= np.percentile(q, 30) * 3]          # ignore the busy part of the last 10 s
        fl = float(np.median(q))
        if fl > 0:
            self.floor, self.thr = fl, max(fl + 4 * float(np.median(np.abs(q - fl))), 1.4 * fl)
            self._rate = ok.sum() / max(t[-1] - t[ok][0], 1e-3)
        r = np.fromiter(self.rssi, float)[(t >= now - 10) & (t >= self._base_t)]
        self.rssi_base = float(np.median(r))
        # steady state of the room: median amplitude of the quiet packets in the last 5 s
        if self.thr is not None:
            quiet = np.flatnonzero((t >= now - 5) & ok & (m <= self.thr))
            if quiet.size >= 50:
                amps = np.array(self.amp)
                prof = np.median(amps[quiet], 0)
                self.profile = prof if self.profile is None or len(self.profile) != len(prof)                     else 0.7 * self.profile + 0.3 * prof

    def push(self, now, amp, rssi=0.0):
        if self.cnn is not None:
            self.cnn.push(now, amp, rssi)
        a = amp / (amp.mean() + 1e-6)
        self.t.append(now)
        self.amp.append(a)
        self.rssi.append(float(rssi))
        roll = A.roll_for(self._rate) if self._rate > 120 else A.ROLL   # 0.2 s at any packet rate
        if len(self.amp) < roll:
            self.motion.append(np.nan)
            return None
        w = np.array(list(self.amp)[-roll:])
        m = float((w.std(0) / (w.mean(0) + 1e-6)).mean())
        self.motion.append(m)
        self._update_floor(now)
        if self.thr is None:
            return None
        if self._pending and now >= self._pending[0] - LEAD_S + WIN_S:
            start, end = self._pending
            self._pending = None
            return self._segment(start, end, now)
        blocked = self.rssi_base is not None and rssi < self.rssi_base - RSSI_DROP_DB
        # RSSI held low with no motion for RSSI_REBASE_S: the room changed (someone sat closer, an
        # arm resting near the beam, a board nudged), not a gesture (a palm hold is ~3 s). Take the
        # new level as the room's, or the movement never ends and is dropped at MAX_SEG.
        if blocked and m <= self.thr:
            if self._blocked_since is None:
                self._blocked_since = now
            elif now - self._blocked_since > RSSI_REBASE_S:
                t = np.fromiter(self.t, float)
                old = self.rssi_base
                self.rssi_base = float(np.median(np.fromiter(self.rssi, float)[t >= now - 1.0]))
                self.rebased.append(dict(t=now, old=old, new=self.rssi_base))
                self._blocked_since = None
                blocked = False
        else:
            self._blocked_since = None
        if m > self.thr or blocked:
            if self._seg_start is None:
                self._seg_start = now
                self.state = "event"
                self._blocked_s = 0.0
            if blocked and self._last_active is not None:
                self._blocked_s += min(now - self._last_active, 0.1)
            self._last_active = now
            if now - self._seg_start > MAX_SEG:            # someone walking around: drop it
                self.drops.append(dict(t=now, motion=m, thr=self.thr, rssi=rssi, rssi_base=self.rssi_base,
                                       blocked_s=self._blocked_s))
                self._seg_start, self.state = None, "armed"
            return None
        if self._seg_start is not None and now - self._last_active >= QUIET_END:
            start, end = self._seg_start, self._last_active
            self._seg_start, self.state = None, "armed"
            if end - start >= MIN_SEG:
                if self._pending and self.mode == "onset":   # second burst inside the same window: same gesture
                    self._pending = (self._pending[0], end)
                    return None
                if self.mode == "onset" and now < start - LEAD_S + WIN_S:   # wait for the full window
                    self._pending = (start, end)
                    return None
                return self._segment(start, end, now)
        return None

    def _segment(self, start, end, now):
        t = np.fromiter(self.t, float)
        i = np.flatnonzero((t >= start - PAD) & (t <= end + PAD))
        mot = np.nan_to_num(np.fromiter(self.motion, float)[i])
        rel = np.fromiter(self.rssi, float)[i] - (self.rssi_base or 0.0)
        x = seg_features(np.array(self.amp)[i], mot, mot > self.thr, rel, self.floor, end - start)
        j = np.flatnonzero((t >= start - LEAD_S) & (t < start - LEAD_S + WIN_S))
        mj = np.nan_to_num(np.fromiter(self.motion, float)[j])
        rj = np.fromiter(self.rssi, float)[j] - (self.rssi_base or 0.0)
        xo = onset_features(np.array(self.amp)[j], mj, rj, self.floor, end - start)
        prof = self.profile if self.profile is not None else np.median(np.array(self.amp)[i], 0)
        xq = np.r_[x, steady_features(np.array(self.amp)[i], prof),
                   dip_features(t[i], np.fromiter(self.rssi, float)[i], self.rssi_base or 0.0, start, end)]
        d = dict(start=start, end=end, fired=now, x=x, x_onset=xo, x_quiet=xq)
        if self.cnn is not None:
            if self.defer_cnn:
                d["snap"] = self.cnn.snapshot()
            else:
                d.update(self.cnn.classify(start, end))
                self.last_probs = d["probs"]
        elif self.model is not None:
            p = self.model.predict_proba({"onset": xo, "quiet": xq}.get(self.mode, x)[None])[0]
            self.last_probs = dict(zip(self.model.classes_, p.round(2)))
            k = int(np.argmax(p))
            d.update(label=self.model.classes_[k], conf=float(p[k]), probs=self.last_probs)
            d["accepted"] = d["label"] in ACTIONS and p[k] >= self.min_conf
        return d


def load_bundle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ------------------------------------------------------------------ data
def read_stream(path):
    """(host_time, label, raw) for the session's dominant packet type."""
    rows = []
    with csi_format.open_csv(os.path.join(path, "csi.csv")) as f:
        for r in csv.DictReader(f):
            raw = csi_format.decode_hex(r["data"])
            if raw is None:
                continue
            try:
                rows.append((float(r["host_time"]), r["label"], raw, float(r["rssi"])))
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
    for t, lab, raw, rssi in read_stream(path):
        d = det.push(t, csi_format.amplitudes(raw), rssi)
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
CACHE = os.path.join(ROOT, "models", "cache")


def cached_segments(path):
    """labeled_segments, cached per session (segmenting a 200 Hz session takes ~1 min)."""
    key = f"{session_name(path)}_q{QUIET_END}_p{PAD}_r{RSSI_DROP_DB}_w{WIN_S}_v6.pkl"
    cp = os.path.join(CACHE, key)
    if os.path.exists(cp):
        with open(cp, "rb") as f:
            return pickle.load(f)
    segs = labeled_segments(path)
    for d in segs:                       # keep it small and picklable
        d["trial"] = dict(d["trial"]) if d["trial"] else None
    os.makedirs(CACHE, exist_ok=True)
    with open(cp, "wb") as f:
        pickle.dump(segs, f)
    return segs


CAL_CLASSES = ("swipe", "swipe_back", "palm_in")   # one rep of each = the start-up calibration
CAL_DRAWS = 4                                     # random calibration triples per training session


def feat(d, mode):
    if mode.startswith("onset"):
        return d["x_onset"]
    return d["x_quiet"] if mode.startswith("quiet") else d["x"]


def calibration_offset(segs, mode, rng=None):
    """Mean feature vector of one rep per gesture: what the live start-up calibration measures.
    rng=None takes the first rep of each gesture (as live); otherwise a random rep."""
    pick = []
    for c in CAL_CLASSES:
        cands = [d for d in segs if d.get("y") == c and d["rec_label"] != "selfpaced"]
        if not cands:
            return None, []
        pick.append(cands[0] if rng is None else cands[rng.integers(len(cands))])
    return np.mean([feat(d, mode) for d in pick], 0), pick


SELFPACED_Y = {"swipe": "swipe", "swipe_back": "swipe_back", "palm": "palm_in", "other": "other"}


def selfpaced_labeled(path, segs):
    """Self-paced / endless gestures labeled by key presses (events.csv): each press labels the
    latest movement that ended after the previous press and within 6 s before it (the rule the
    recorder shows on screen). "undo" drops the previous label; unmatched presses are skipped.
    Measured on 127 presses: 82% matched exactly one movement, 13% two (latest used), 5% none."""
    ev = os.path.join(path, "events.csv")
    if not os.path.exists(ev):
        return []
    sp = [d for d in segs if d["rec_label"] == "selfpaced"]
    out, prev = [], -np.inf
    for r in csv.DictReader(open(ev)):
        g, t = r["gesture"], float(r["host_time"])
        if g == "undo":
            if out:
                out.pop()
            continue
        if g not in SELFPACED_Y:
            continue
        c = [d for d in sp if prev < d["end"] <= t + 0.3 and d["end"] >= t - 6.0]
        prev = t
        if c:
            out.append(dict(max(c, key=lambda d: d["end"]), y=SELFPACED_Y[g]))
    return out


def training_set(paths, mode="segment", selfpaced=True):
    """mode "segment" / "onset": raw features. "...+cal": each session's features shifted by a
    calibration offset (mean of one rep per gesture), drawn CAL_DRAWS times at random so the
    model learns to tolerate how noisy a 3-gesture calibration is."""
    X, y = [], []
    rng = np.random.default_rng(0)
    for p in paths:
        allsegs = cached_segments(p)
        segs = [d for d in allsegs if d["y"] and d["rec_label"] != "selfpaced"]
        if selfpaced:          # adding them: 59.5% -> 78.5% on held-out self-paced gestures (selfpaced_quality.py)
            segs += selfpaced_labeled(p, allsegs)
        if not mode.endswith("+cal"):
            X += [feat(d, mode) for d in segs]
            y += [d["y"] for d in segs]
            continue
        for _ in range(CAL_DRAWS):
            mu, _ = calibration_offset(segs, mode, rng)
            if mu is None:
                break
            X += [feat(d, mode) - mu for d in segs]
            y += [d["y"] for d in segs]
    return np.array(X), np.array(y)


def train(paths, out, kind="logreg", min_conf=MIN_CONF, mode="segment"):
    X, y = training_set(paths, mode)
    print(f"{len(paths)} sessions, {len(y)} segments: {dict(collections.Counter(y.tolist()))}")
    model = make_model(kind).fit(X, y)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(dict(model=model, classes=list(model.classes_), kind=kind, min_conf=min_conf, mode=mode,
                         X=X, y=y,               # kept so the live demo can retrain with calibration reps
                         quiet_end=QUIET_END, sessions=[session_name(p) for p in paths]), f)
    print(f"saved {out} ({kind}, {mode} windows, fires at p >= {min_conf})")


def score_session(path, model, min_conf, mode="segment"):
    """Score the live detector on one recording, the way it runs live."""
    segs = cached_segments(path)
    trials = [x for x in gesture_trials(path) if x["status"] == "ok"]
    mu = 0.0
    if mode.endswith("+cal"):
        # live calibration = the first rep of each gesture; those trials aren't scored
        mu, pick = calibration_offset(segs, mode)
        used = {d["trial"]["trial"] for d in pick if d["trial"]}
        trials = [x for x in trials if x["trial"] not in used]
        segs = [d for d in segs if not (d["trial"] and d["trial"]["trial"] in used)]
    fires = []
    for d in segs:
        p = model.predict_proba((feat(d, mode) - mu)[None])[0]
        k = int(np.argmax(p))
        lab = model.classes_[k]
        if lab in ACTIONS and p[k] >= min_conf:
            fires.append((d, lab))
    res = collections.Counter()
    for tr in trials:
        got = [lab for d, lab in fires if d["trial"] and d["trial"]["trial"] == tr["trial"]]
        want = TRIAL_TO_FIRST[tr["label"]]
        res["trials"] += 1
        res["correct"] += bool(got) and got[0] == want
        res["wrong"] += bool(got) and got[0] != want
        res["missed"] += not got
        res["duplicates"] += max(0, len(got) - 1)
        res[f"n_{want}"] += 1
        res[f"ok_{want}"] += bool(got) and got[0] == want
    # false actions: fires outside gesture trials and outside the real-use block
    res["false"] = sum(1 for d, lab in fires if d["trial"] is None and d["rec_label"] != "selfpaced")
    # real-use block: each key press (pressed right after a gesture) should have one matching fire
    ev_path = os.path.join(path, "events.csv")
    if os.path.exists(ev_path):
        events = [(float(r["host_time"]), r["gesture"]) for r in csv.DictReader(open(ev_path))
                  if r["gesture"] in TRIAL_TO_FIRST]
        sp = [(d["fired"], lab) for d, lab in fires if d["rec_label"] == "selfpaced"]
        used = set()
        for t, g in events:
            cand = [i for i, (tf, lab) in enumerate(sp) if t - 8 <= tf <= t + 2 and i not in used]
            res["ru_events"] += 1
            if cand:
                i = min(cand, key=lambda i: abs(sp[i][0] - t))
                used.add(i)
                res["ru_correct"] += sp[i][1] == TRIAL_TO_FIRST[g]
        res["ru_extra"] = len(sp) - len(used)
    # minutes of non-gesture time = everything labeled still / other / rest / empty
    rows = read_stream_labels(path)
    res["quiet_min"] = sum(v for k, v in rows.items() if k in ("still", "other", "rest", "empty", "none")) / 60
    return res


def read_stream_labels(path):
    """Seconds per label (from packet counts and the session's packet rate)."""
    lab = collections.Counter()
    t0 = t1 = None
    with csi_format.open_csv(os.path.join(path, "csi.csv")) as f:
        for r in csv.DictReader(f):
            lab[r["label"]] += 1
            try:
                t = float(r["host_time"])
            except ValueError:
                continue
            t0 = t if t0 is None else t0
            t1 = t
    rate = sum(lab.values()) / max(t1 - t0, 1)
    return {k: v / rate for k, v in lab.items()}


def evaluate(eval_paths, extra_paths, kinds=MODEL_KINDS, confs=(0.4, 0.5, 0.6, 0.7, 0.8),
             modes=("segment", "quiet")):
    """Leave-one-session-out over eval_paths (extra_paths are always in training)."""
    print(f"held-out sessions: {', '.join(session_name(p) for p in eval_paths)}"
          + (f"; always training on: {', '.join(session_name(p) for p in extra_paths)}" if extra_paths else ""))
    table = {}
    for mode in modes:
        for kind in kinds:
            for k, p in enumerate(eval_paths):
                X, y = training_set([q for j, q in enumerate(eval_paths) if j != k] + list(extra_paths), mode)
                model = make_model(kind).fit(X, y)
                for c in confs:
                    table.setdefault((mode, kind, c), collections.Counter()).update(
                        score_session(p, model, c, mode))
    print(f"\n{'window':8s} {'model':7s} {'p>=':>4s} {'correct':>8s} {'wrong':>6s} {'missed':>7s} {'swipe':>6s} {'s+back':>7s} "
          f"{'palm':>5s} {'false/min':>10s} {'real-use':>9s} {'extra':>6s}")
    best = None
    for (mode, kind, c), r in table.items():
        acc = r["correct"] / r["trials"]
        fpm = r["false"] / max(r["quiet_min"], 1e-6)
        ru = r["ru_correct"] / max(r["ru_events"], 1)
        print(f"{mode:8s} {kind:7s} {c:4.1f} {acc:8.0%} {r['wrong'] / r['trials']:6.0%} {r['missed'] / r['trials']:7.0%} "
              f"{r['ok_swipe'] / max(r['n_swipe'], 1):6.0%} {r['ok_swipe_back'] / max(r['n_swipe_back'], 1):7.0%} "
              f"{r['ok_palm_in'] / max(r['n_palm_in'], 1):5.0%} {fpm:10.2f} {ru:9.0%} {r['ru_extra']:6d}")
        score = acc + ru - 0.5 * fpm          # reward hits in both tests, penalize false actions
        if best is None or score > best[0]:
            best = (score, mode, kind, c)
    print(f"\nbest by (gesture accuracy + real-use accuracy - 0.5 x false actions per minute): "
          f"{best[1]} windows, {best[2]}, fire at p >= {best[3]}")
    return best[1], best[2], best[3]


# ------------------------------------------------------------------ live
CAL_PROMPTS = {"swipe": "SWIPE  (next)", "swipe_back": "SWIPE + BACK  (previous)", "palm_in": "PALM  (pause)"}


class LiveLog:
    """A live run saved as a session folder that the offline tools read like an endless-mode
    recording: csi.csv (every packet, label "selfpaced"; gzipped at the end), trials.csv (empty),
    events.csv (label key presses), detections.csv (every classified movement) and meta.json."""
    CSI_HEAD = "host_time,label,trial,seq,esp_us,rssi,rate,sig_mode,first_word_invalid,len,data,noise_floor\n"
    TRIALS_HEAD = "trial,label,pace,go_s,direction,status,start,go_start,go_end,end,motion_ratio,rest_ratio,pkt_rate,warning\n"

    def __init__(self, port, classifier):
        self.dir = os.path.join(LIVE_DIR, time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.dir)
        self.lock = threading.Lock()
        self.csi = open(os.path.join(self.dir, "csi.csv"), "w", newline="")
        self.csi.write(self.CSI_HEAD)
        with open(os.path.join(self.dir, "trials.csv"), "w", newline="") as f:
            f.write(self.TRIALS_HEAD)
        self.events = open(os.path.join(self.dir, "events.csv"), "w", newline="", buffering=1)
        self.events.write("host_time,gesture\n")
        self.dets = open(os.path.join(self.dir, "detections.csv"), "w", newline="", buffering=1)
        self.dets.write("start,end,label,conf,accepted,p_swipe,p_swipe_back,p_palm_in,p_other,packets,lost\n")
        self.meta = dict(mode="live", port=port, classifier=classifier,
                         start_time=time.strftime("%Y-%m-%d %H:%M:%S"))
        self.packets = 0

    def packet(self, now, line):
        """line: the board's "CSI,..." line, as the recorder stores it."""
        self.csi.write(f"{now:.6f},selfpaced,,{line[4:]}\n")
        self.packets += 1

    def key(self, now, gesture):
        with self.lock:
            self.events.write(f"{now:.3f},{gesture}\n")

    def detection(self, d):
        p = d.get("probs", {})
        with self.lock:
            self.dets.write(f"{d['start']:.3f},{d['end']:.3f},{d['label']},{d['conf']:.3f},{int(bool(d['accepted']))},"
                            + ",".join(f"{float(p.get(c, 0)):.3f}" for c in ("swipe", "swipe_back", "palm_in", "other"))
                            + f",{d.get('pkts', '')},{d.get('lost', 0):.3f}\n")

    def close(self, **meta):
        import gzip
        import json
        import shutil
        self.csi.close()
        self.events.close()
        self.dets.close()
        self.meta.update(end_time=time.strftime("%Y-%m-%d %H:%M:%S"), packets=self.packets, **meta)
        with open(os.path.join(self.dir, "meta.json"), "w") as f:
            json.dump(self.meta, f, indent=2)
        src = os.path.join(self.dir, "csi.csv")
        with open(src, "rb") as fi, gzip.open(src + ".gz", "wb", compresslevel=6) as fo:
            shutil.copyfileobj(fi, fo, 1 << 20)
        os.remove(src)


def movement_loss(pk, start, end):
    """(packets, share lost) between start and end, from the board's sequence numbers."""
    s = [q for t, q in pk if start <= t <= end]
    if len(s) < 2:
        return len(s), 0.0
    return len(s), max(0.0, 1 - len(s) / (s[-1] - s[0] + 1))


def live(port, model_path, media_keys, baud, calibrate=2, cal_weight=1.0, cnn_path=None, blink=True, save=True):
    import serial
    import matplotlib
    matplotlib.use("QtAgg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    global QUIET_END                    # the HGB path segments the way its training data was segmented
    cnn = None
    if cnn_path:
        import gesture_cnn
        cnn = gesture_cnn.LiveCNN(cnn_path)
        bundle = dict(classes=["swipe", "swipe_back", "palm_in", "other"])
        print(f"CNN: {len(cnn.nets)} nets from {cnn_path}")
        if cnn.quiet_end is not None and cnn.quiet_end != QUIET_END:
            print(f"warning: the CNN was trained on {cnn.quiet_end} s movement gaps, the detector uses {QUIET_END} s")
    else:
        bundle = load_bundle(model_path)
        QUIET_END = bundle.get("quiet_end", 0.6)        # bundles from before 2026-12-07: 0.6 s
        print(f"gradient boosting: {model_path} ({bundle.get('kind')}, movement gap {QUIET_END} s)")
    det = Detector(bundle, cnn)
    lock = threading.Lock()
    # Quick calibration before a demo: `calibrate` reps of each gesture when prompted; they are
    # added to the training data (weight cal_weight) and the model is retrained in a few seconds.
    cal = dict(plan=[], idx=0, X=[], y=[], msg="", busy=False, countdown=0.0)

    def start_calibration():
        if cnn is not None:                   # the CNN isn't retrained live; C only re-measures the room
            cal["plan"] = []
            return
        if calibrate <= 0 or "X" not in bundle:
            cal["plan"] = []
            if "X" not in bundle:
                cal["msg"] = "model file has no training data - retrain it to enable calibration"
            return
        # swipe+back gets one extra rep: it's the gesture most often confused
        plan = [g for _ in range(calibrate) for g in CAL_PROMPTS] + ["swipe_back"]
        cal.update(plan=plan, idx=0, X=[], y=[], msg="", busy=False)

    def finish_calibration():
        cal["busy"] = True
        try:
            Xc, yc = np.array(cal["X"]), np.array(cal["y"])
            X = np.vstack([bundle["X"], Xc])
            y = np.concatenate([bundle["y"], yc])
            w = np.r_[np.ones(len(bundle["y"])), np.full(len(yc), cal_weight)]
            m = make_model(bundle.get("kind", "hgb"))
            if bundle.get("kind", "hgb") in ("hgb", "forest"):
                m.fit(X, y, sample_weight=w)
            else:
                m.fit(X, y, **{f"{m.steps[-1][0]}__sample_weight": w})
            with lock:
                det.model = m
            cal["msg"] = f"calibrated with {len(yc)} reps - go!"
            print(f"calibration done: retrained on {len(y)} examples ({len(yc)} from you, weight {cal_weight:g})",
                  flush=True)
        except Exception as e:
            cal["msg"] = f"calibration failed ({e}) - using the original model"
            print("calibration failed:", e, flush=True)
        cal["plan"], cal["busy"] = [], False

    start_calibration()
    events = collections.deque(maxlen=8)          # all classified segments
    stats = dict(count=0, rssi=0, burst=0, host=0.0)
    stop = threading.Event()
    types = collections.Counter()

    link = {}                                     # the open serial port (the reader thread owns it)
    log = LiveLog(port, cnn_path or model_path) if save else None
    if log:
        print(f"saving this run to {log.dir}", flush=True)
    info = {}                                     # the board's INFO reply (firmware settings)
    ask = dict(t=0.0, n=0)                        # INFO requests sent (a reply can get lost)
    pk = collections.deque(maxlen=4000)           # (host time, board sequence number) of recent packets
    stats.update(seq=None, lost=0)
    moves, mv_lock = [], threading.Lock()         # every classified movement, for the label keys
    labels = dict(pending=[], done=[], prev=-np.inf, msg=("", 0.0), n=0, right=0)

    def press(label):
        if blink and label in BLINK and link.get("ser"):
            link["ser"].write(BLINK[label])       # receiver board's LED (firmware BLINK command)
        if media_keys and label in VK:
            import ctypes
            u = ctypes.windll.user32
            u.keybd_event(VK[label], 0, 1, 0)
            u.keybd_event(VK[label], 0, 3, 0)

    def reader():
        with serial.Serial(port, baud, timeout=1) as ser:
            link["ser"] = ser
            ser.reset_input_buffer()
            reader = csi_stream.LineReader()     # binary frames or text lines
            while not stop.is_set():
                for ln in reader.feed(ser.read(ser.in_waiting or 1)):
                    ln = ln.strip()
                    if ln.startswith("INFO,"):         # reply to INFO (sent below): firmware settings
                        info.update(kv.split("=", 1) for kv in ln[5:].split(",") if "=" in kv)
                        continue
                    parts = ln.split(",")
                    if len(parts) not in (9, 10) or parts[0] != "CSI":
                        continue
                    raw = csi_format.decode_hex(parts[8])
                    if raw is None:
                        continue
                    now = time.time()                  # laptop clock, as in the recordings
                    if log:
                        log.packet(now, ln)
                    if (not info or info.get("tx") == "none") and ask["n"] < 8 and now - ask["t"] > 2:
                        # the board is up (tx=none: still choosing its transmitter): ask its settings
                        ser.write(b"INFO\n")
                        ask.update(t=now, n=ask["n"] + 1)
                    types[len(raw)] += 1
                    if len(raw) != types.most_common(1)[0][0]:
                        continue
                    stats["count"] += 1
                    stats["rssi"] = parts[3]
                    stats["burst"] += now - stats["host"] < 5e-4
                    stats["host"] = now
                    try:
                        seq = int(parts[1])
                        if stats["seq"] is not None and 0 < seq - stats["seq"] - 1 < 2000:
                            stats["lost"] += seq - stats["seq"] - 1
                        stats["seq"] = seq
                        pk.append((now, seq))
                    except ValueError:
                        pass
                    with lock:
                        d = det.push(now, csi_format.amplitudes(raw), float(parts[3]))
                    if d:
                        d["pkts"], d["lost"] = movement_loss(pk, d["start"], d["end"])
                    if d and cal["plan"] and cal["idx"] < len(cal["plan"]):
                        if d["end"] - d["start"] >= 0.5:       # ignore tiny fidgets
                            g = cal["plan"][cal["idx"]]
                            cal["X"].append(feat(d, det.mode))
                            cal["y"].append(g)
                            cal["idx"] += 1
                            print(f"calibration {cal['idx']}/{len(cal['plan'])}: {g}", flush=True)
                            if cal["idx"] == len(cal["plan"]):
                                threading.Thread(target=finish_calibration, daemon=True).start()
                        continue
                    if d and "snap" in d:
                        cnn_pool.submit(classify_and_report, d)
                    elif d:
                        report(d)

    def report(d):
        events.appendleft(d)
        try:
            if d["accepted"]:
                press(d["label"])
            what = ACTIONS[d["label"]] if d["accepted"] else f"(ignored: {d['label']})"
            radio = f"  RADIO: {d['lost']:.0%} of its packets lost" if d.get("lost", 0) >= LOSS_WARN else ""
            print(f"{time.strftime('%H:%M:%S')}  {what}  {d['conf']:.0%}  "
                  f"{d['end'] - d['start']:.1f} s  { {k: float(v) for k, v in d['probs'].items()} }{radio}",
                  flush=True)
            with mv_lock:
                moves.append(d)
            if log:
                log.detection(d)
        except Exception as e:      # never let a side effect stop the reader
            print("warning:", e)

    def classify_and_report(d):
        """CNN worker thread: classifying takes tens of ms, which would stall packet reading."""
        try:
            d.update(cnn.classify(d["start"], d["end"], d.pop("snap")))
            det.last_probs = d["probs"]
        except Exception as e:
            print("CNN failed:", e, flush=True)
            return
        report(d)

    cnn_pool = None
    if cnn is not None:
        from concurrent.futures import ThreadPoolExecutor
        det.defer_cnn = True
        cnn_pool = ThreadPoolExecutor(1)
    reader_thread = threading.Thread(target=reader, daemon=True)
    reader_thread.start()

    def resolve_labels(now):
        """Match each label key press to a movement once the detector has had time to close it
        (the movement must end by press + 0.3 s; it's reported QUIET_END s later plus the CNN)."""
        while labels["pending"] and now >= labels["pending"][0][0] + QUIET_END + 1.0:
            t, g = labels["pending"].pop(0)
            if g == "undo":
                if labels["done"]:
                    g0, ok = labels["done"].pop()
                    labels.update(n=labels["n"] - 1, right=labels["right"] - ok, msg=(f"undid the {SHOW[g0]} label", now))
                continue
            with mv_lock:
                c = [d for d in moves if labels["prev"] < d["end"] <= t + 0.3 and d["end"] >= t - 6.0]
            labels["prev"] = t
            if not c:
                msg = f"{SHOW[g]}: no movement in the 6 s before the key - not counted"
            else:
                d = max(c, key=lambda d: d["end"])
                ok = d["label"] == SELFPACED_Y[g]
                labels["done"].append((g, ok))
                labels.update(n=labels["n"] + 1, right=labels["right"] + ok)
                msg = f"you: {SHOW[g]}  -  CNN: {SHOW[d['label']]} {d['conf']:.0%}  ({'right' if ok else 'WRONG'})"
            labels["msg"] = (msg, now)
            print(f"{time.strftime('%H:%M:%S')}  label  {msg}", flush=True)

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
    ax_bar.axvline(det.min_conf, ls=":", color="#e76f51", lw=1)
    ax_bar.set_xticks([0, 0.25, det.min_conf, 1], ["0", "25%", "fire", "100%"])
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
    log_txt = fig.text(0.01, 0.99, "", fontsize=9, color="#555", va="top")
    last = dict(t=time.time(), c=0, rate=0)
    spans = []

    def update(_):
        now = time.time()
        if now - last["t"] >= 1:
            last["rate"] = (stats["count"] - last["c"]) / (now - last["t"])
            last.update(t=now, c=stats["count"])
            while det.rebased:
                x = det.rebased.popleft()
                print(f"{time.strftime('%H:%M:%S')}  RSSI stayed low with no motion: room level {x['old']:.0f} -> "
                      f"{x['new']:.0f} dBm (keep resting arms out of the gap)", flush=True)
            while det.drops:                              # movements thrown away for running over MAX_SEG
                x = det.drops.popleft()
                why = (f"RSSI {x['rssi']:.0f} dBm, {x['rssi_base'] - x['rssi']:.0f} dB under the room's "
                       f"{x['rssi_base']:.0f} - something in the beam" if x["blocked_s"] > MAX_SEG / 2 else
                       f"motion {x['motion']:.3f} vs threshold {x['thr']:.3f} - the room never got quiet")
                print(f"{time.strftime('%H:%M:%S')}  dropped a movement: active over {MAX_SEG:g} s ({why})", flush=True)
            if now - last.setdefault("diag_t", now) >= 30 and stats["count"]:
                with lock:
                    fl, th, rb = det.floor, det.thr, det.rssi_base
                    st = det.state
                got, lost = stats["count"] - last.get("diag_c", 0), stats["lost"] - last.get("diag_l", 0)
                last.update(diag_c=stats["count"], diag_l=stats["lost"])
                print(f"{time.strftime('%H:%M:%S')}  {last['rate']:.0f} packets/s ({lost / max(got + lost, 1):.0%} lost), "
                      f"{stats['burst'] / stats['count']:.0%} "
                      f"in bursts; detector {st}, motion floor {fl or 0:.3f}, threshold {th or 0:.3f}; "
                      f"RSSI {stats['rssi']} dBm (room {rb or 0:.0f}, counts as movement under {(rb or 0) - RSSI_DROP_DB:.0f})",
                      flush=True)
                if float(info.get("other_pps", 0) or 0) > 0:
                    print(f"{time.strftime('%H:%M:%S')}  another rig is transmitting on this channel: "
                          f"{float(info['other_pps']):.0f} packets/s at {info.get('other_rssi_now')} dBm (ignored, but it "
                          "shares the airtime)", flush=True)
                if link.get("ser"):
                    try:
                        link["ser"].write(b"INFO\n")      # refresh the lock / other-rig numbers
                    except Exception:
                        pass
                last["diag_t"] = now
            tx = info.get("tx")
            if tx and tx != "none" and (tx, info.get("relocks")) != last.get("tx"):
                # firmware 2026-12-09+: the receiver picks the strongest transmitter (several rigs nearby)
                last["tx"] = (tx, info.get("relocks"))
                others = int(info.get("others", 0) or 0)
                print(f"{time.strftime('%H:%M:%S')}  receiver locked onto transmitter {tx} ({info.get('tx_rssi')} dBm)"
                      + (f"; {others} other rig(s) heard at {info.get('other_rssi')} dBm (ignored)" if others else "")
                      + (f"; chose again {info['relocks']}x (a louder transmitter showed up)"
                         if info.get("relocks", "0") != "0" else ""), flush=True)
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
            radio = d.get("lost", 0) >= LOSS_WARN
            small.set_text(f"last movement: {d['end'] - d['start']:.1f} s, {now - d['fired']:.0f} s ago"
                           + (f"   -   RADIO: {d['lost']:.0%} of its packets lost, don't trust this one" if radio else ""))
            small.set_color("#c1121f" if radio else "#555")
            for k, c in enumerate(classes):
                v = float(d["probs"].get(c, 0))
                bars[k].set_width(v)
                bars[k].set_color(("#1b7f5b" if d["accepted"] else "#e9c46a") if c == d["label"] else "#bbb")
                bar_txt[k].set_text(f"{v:.0%}")
        resolve_labels(now)
        top = (["saving to data/live/" + os.path.basename(log.dir)] if log else []) + \
            ["label your last gesture: 1 swipe  2 swipe + back  3 palm  0 other  (Backspace undo)"]
        if labels["n"]:
            top.append(f"CNN right on {labels['right']} of {labels['n']} labeled")
        msg, mt = labels["msg"]
        log_txt.set_text("   |   ".join(top) + (f"\n{msg}" if msg and now - mt < 6 else ""))
        gate = {"armed": "ready (quiet)", "event": "movement…"}[state]
        status.set_text(f"{last['rate']:.0f} pkt/s   RSSI {stats['rssi']} dBm   detector: {gate}"
                        + ("   CNN" if cnn is not None else "   gradient boosting")
                        + ("   media keys ON" if media_keys else "")
                        + ("      [C] new room" if cnn is not None else "      [C] recalibrate  [S] skip"))
        if cnn is not None and cal["countdown"]:          # [C] new room: countdown, re-measure, ready
            if now < cal["countdown"]:
                big.set_text(f"get still - {int(np.ceil(cal['countdown'] - now))}")
                big.set_color("#6a4c93")
                small.set_text("hands in your lap; the detector re-measures the room next")
            elif thr is None:
                big.set_text("measuring the room…")
                big.set_color("#6a4c93")
                small.set_text("stay still a few seconds")
            else:
                cal["countdown"] = 0.0
                big.set_text("ready - go!")
                big.set_color("#999")
                small.set_text("")
        if cal["plan"]:
            if now < cal["countdown"]:
                big.set_text(f"get still - {int(np.ceil(cal['countdown'] - now))}")
                small.set_text("hands in your lap; the detector re-measures the room next")
            elif cal["busy"] or cal["idx"] >= len(cal["plan"]):
                big.set_text("calibrating…")
                small.set_text("retraining with your reps")
            elif det.thr is None:
                big.set_text("CALIBRATION")
                small.set_text("hold still a few seconds while the detector learns the room")
            else:
                g = cal["plan"][cal["idx"]]
                big.set_text(f"do a {CAL_PROMPTS[g]}")
                small.set_text(f"calibration {cal['idx'] + 1} of {len(cal['plan'])}  -  hands in your lap after each"
                               + ("   (moving…)" if state == "event" else ""))
            big.set_color("#6a4c93")
        elif cal["msg"]:
            small.set_text(cal["msg"])
            if now - last.setdefault("msg_t", now) > 4:
                cal["msg"] = ""
        return ()

    def on_key(e):
        if e.key == "c":
            # 3 s warning, then re-measure the room baseline before the calibration prompts
            cal["countdown"] = time.time() + 3.0
            with lock:
                det.reset_baseline(cal["countdown"])
                if cnn is not None:
                    cnn.reset()
                    events.clear()                    # old detections would cover the new-room messages
            start_calibration()
            last.pop("msg_t", None)
        elif e.key == "s" and cal["plan"]:
            cal.update(plan=[], msg="calibration skipped - using the trained model")
        elif e.key in LABEL_KEYS or e.key == "backspace":
            g, t = LABEL_KEYS.get(e.key, "undo"), time.time()
            labels["pending"].append((t, g))
            labels["msg"] = ("undo…" if g == "undo" else f"{SHOW[g]}…", t)
            if log:
                log.key(t, g)

    fig.canvas.mpl_connect("key_press_event", on_key)
    _anim = FuncAnimation(fig, update, interval=100, cache_frame_data=False)
    try:
        plt.show()
    finally:
        stop.set()
        reader_thread.join(timeout=3)
        if cnn_pool is not None:
            cnn_pool.shutdown(wait=True)
        resolve_labels(np.inf)
        if log:
            n = stats["count"] + stats["lost"]
            log.close(firmware=info, lost_share=round(stats["lost"] / max(n, 1), 4), movements=len(moves),
                      labels=labels["n"], cnn_right=labels["right"])
            print(f"saved {log.dir}: {log.packets} packets, {len(moves)} movements, {labels['n']} labeled"
                  + (f" (CNN right on {labels['right']})" if labels["n"] else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("sessions", nargs="+")
    t.add_argument("-o", "--out", default=DEFAULT_MODEL)
    t.add_argument("--kind", default="logreg", choices=MODEL_KINDS)
    t.add_argument("--min-conf", type=float, default=MIN_CONF)
    t.add_argument("--mode", default="quiet", choices=["segment", "quiet", "onset"])
    e = sub.add_parser("evaluate", help="leave-one-session-out comparison of models and thresholds")
    e.add_argument("sessions", nargs="+", help="sessions to hold out in turn")
    e.add_argument("--extra", nargs="*", default=[], help="sessions always used for training only")
    e.add_argument("--train-best", action="store_true", help="then train the best setting on everything")
    e.add_argument("-o", "--out", default=DEFAULT_MODEL)
    lv = sub.add_parser("live")
    lv.add_argument("port")
    lv.add_argument("--model", default=DEFAULT_MODEL, help="gradient-boosting bundle (with --hgb)")
    lv.add_argument("--cnn", default=None, help="CNN model (default models/gesture_cnn.pt)")
    lv.add_argument("--hgb", action="store_true", help="classify with gradient boosting instead of the CNN")
    lv.add_argument("--media-keys", action="store_true", help="press Windows media keys on detections")
    lv.add_argument("--calibrate", type=int, default=2, help="reps of each gesture to calibrate with (0 = skip)")
    lv.add_argument("--cal-weight", type=float, default=1.0, help="weight of calibration reps vs training data")
    lv.add_argument("--baud", type=int, default=921600)
    lv.add_argument("--no-blink", action="store_true", help="don't blink the receiver board's LED on gestures")
    lv.add_argument("--no-save", action="store_true", help="don't save the run to data/live/")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.sessions, a.out, a.kind, a.min_conf, a.mode)
    elif a.cmd == "evaluate":
        mode, kind, conf = evaluate(a.sessions, a.extra)
        if a.train_best:
            train(a.sessions + a.extra, a.out, kind, conf, mode)
    else:
        cnn_path = None
        if not a.hgb:
            import gesture_cnn
            cnn_path = a.cnn or gesture_cnn.MODEL
            if not os.path.exists(cnn_path):
                print(f"no CNN at {cnn_path} (train it: python tools/gesture_cnn.py train); using gradient boosting")
                cnn_path = None
        live(a.port, a.model, a.media_keys, a.baud, a.calibrate, a.cal_weight, cnn_path, not a.no_blink,
             not a.no_save)


if __name__ == "__main__":
    main()
