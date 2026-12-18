"""The gesture CNN for live use: inputs computed from the packet stream as it arrives.

    python tools/gesture_cnn.py train                  train the 3-net ensemble -> models/gesture_cnn.pt
    python tools/gesture_cnn.py eval --mode groups     held-out test: each new person left out in turn
    python tools/gesture_cnn.py eval --mode jack       held-out test: each rig session left out in turn
    python tools/gesture_cnn.py eval --mode selfpaced  held-out test on gestures done at your own pace
    python tools/gesture_cnn.py parity SESSION         check the live path reproduces the training inputs

Used by gesture_live.py (live mode) and record_session.py (--cnn). Network and training recipe
are experiments/cnn_transfer.py's (3 strided + 2 dilated convs, bidirectional GRU, ~32k weights;
band dropout, time reversal, gain; older sessions at half weight, new people's sessions at full
weight, Aqila's palms left out), on the live detector's movements (QUIET_END 0.9 s). It can also
train on the self-paced gestures (labeled with a key press, as in endless mode; SELFPACED_ONLY /
SP_W), but that didn't help yet: see SP_W.

What changes for live use is the input rescaling. cnn_transfer z-scores every channel with the
WHOLE session's statistics, which a live detector doesn't have yet. Here:
  - amplitude bands, motion and RSSI: fixed constants (seg_models.FIXED_MU / FIXED_SD); motion is
    already relative to the quiet floor (30th percentile of the 10 s before the movement) and
    RSSI to its median over those 10 s;
  - the 9 "|change from the window start|" channels: the statistics of the movements seen SO FAR
    in the session, blended with the training sessions' statistics while there are few
    (PRIOR_K movements' worth), so the first movement uses the training statistics.
The same function builds the inputs offline (from a whole recording) and live (from the last
BUFFER_S seconds of packets), so training and live inputs match (`parity` checks it).
"""

import argparse
import collections
import os
import pickle
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "experiments"))

ROOT = os.path.dirname(HERE)
MODEL = os.path.join(ROOT, "models", "gesture_cnn.pt")
CLASSES = ["swipe", "swipe_back", "palm", "other"]
LIVE_LABEL = {"swipe": "swipe", "swipe_back": "swipe_back", "palm": "palm_in", "other": "other"}
TV, NB, NG = 160, 16, 8          # window steps, amplitude bands, subcarrier groups (as cnn_transfer)
HISTORY_S = 10.0                 # quiet history before a movement: motion floor and RSSI baseline
BUFFER_S = 25.0                  # live packet buffer (history + the longest movement + margin)
PRIOR_K = 10                     # |change| rescaling: weight of the training statistics, in movements
MIN_CONF = 0.6     # fire only at p >= this: 0.5 -> 0.6 cut wrong actions 8.9% -> 5.6% held-out (prechip.py)
SEEDS = [3, 4, 5]
FIXED_MU = np.r_[np.ones(NB), 1.7, -1.7].astype(np.float32)    # = seg_models.FIXED_MU / FIXED_SD
FIXED_SD = np.r_[np.full(NB, 0.13), 1.8, 7.0].astype(np.float32)
# Self-paced gestures (labeled with a key press right after, the way live use looks) are trained on
# alongside the prompted trials, at sampling weight SP_W. Sessions with only self-paced gestures
# (endless mode), by folder under data/ -> group:
SELFPACED_ONLY = {
    "jack/20261208_202753_spar-study-room": "v4",     # 53 labels, all matched a movement
    "jack/20261208_204053_spar-study-room": "v4",     # left hand: 55 labels, 82% matched
    "aqila/20261207_174316_home40": "aqila",          # 129 labels, 78% matched (her palms left out)
    # 2026-12-09, Anshutz library study room, jack's rig (busy 2.4 GHz: ~25% of packets lost mid-gesture)
    "jack/20261209_145821_anshutz-library-study-room": "v4",          # 8 labels, all matched
    "jack/20261209_150517_anshutz-library-study-room": "v4",          # 48, all matched
    "jack/20261209_154233_anshutz-library-study-room": "v4",          # 85, all matched
    "jack/20261209_155350_anshutz-library-study-room": "v4",          # 5, all matched
    "samantha/20261209_151218_anshutz-library-study-room": "samantha",  # 100, 88% matched
    "samantha/20261209_153212_anshutz-library-study-room": "samantha",  # 63, 95% matched
    # 2026-12-09 later, same room: jack alone (the other rig gone), aqila on her own rig
    "jack/20261209_160346_anshutz-library-study-room": "v4",          # 102 labels, 98% matched
    "jack/20261209_161352_anshutz-library-study-room": "v4",          # 61, 98% matched
    "jack/20261209_162138_anshutz-library-study-room": "v4",          # 85, 98% matched
    "jack/20261209_163209_anshutz-library-study-room": "v4",          # 38, 87% matched
    "jack/20261209_164011_anshutz-library-study-room": "v4",          # 89, 99% matched
    "jack/20261209_165015_anshutz-library-study-room": "v4",          # 63, 97% matched
    "aqila/20261209_154248_study-room": "aqila",                      # 102, 94% matched
    # 2026-12-09 evening, LEEP study room, meg on aqila's rig
    "meg/20261209_202427_leep-study-room": "meg",                     # 101 labels, 97% matched
    "meg/20261209_203438_leep-study-room": "meg",                     # 62, 97% matched
}
# Left out: aqila/20261209_155328_study-room (59% of the labels matched a movement: mostly "other"
# presses with no movement found).
# Self-paced sessions whose gesture types all count, despite new_people.DROP_LABELS for the person:
# aqila's palms on 2026-12-09 came out whole (25 of 27 matched, and the model read 25 of 27 as palm).
SP_KEEP_ALL = {"aqila/20261209_154248_study-room"}
# Left out: meg/20261208_160826_leep-atrium (52% of the labels matched a movement; her swipes and
# swipe + backs both came out ~1 s long, i.e. pieces) and jack's 2026-12-07 sessions (rig set up wrong).
# 2026-12-08 (341 self-paced gestures in 10 sessions, eval --mode selfpaced): weight 1 made no
# difference (73% -> 74%). 2026-12-09, with the library sessions (+355 gestures), holding out a whole
# person-day at a time (no same-day data in training), self-paced gestures right:
#                                 prompted only   weight 1   weight 3
#   jack 12-08, study room             84%           88%        89%
#   jack 12-09, library                86%           94%        96%    (swipes read as swipe + back: 17/50 -> 3/50)
#   samantha 12-09, library            69%           78%        88%    (her palms read as "other": 27/48 -> 13/48)
#   aqila 12-07, home                  63%           78%        90%
# Prompted trials weren't re-tested at weight 3.
# 2026-12-09 evening, experiments/prechip.py (64 sessions, 6 person-days held out two at a time,
# 1153 self-paced gestures, 2-seed ensembles), mean over person-days / pooled:
#   weight 3, GRU (this recipe) 83.8% / 85.1%     weight 6           80.9% / 81.3%
#   packet-drop training        81.7% / 84.2%     average pooling    82.1% / 84.0%
#   simulated int8 of this recipe: 83.9% / 85.4% (no loss)
SP_W = 3.0
# Network pooling: "gru" (bidirectional GRU over the conv sequence, keeps the order of events) or
# "avg" (global average: only conv / ReLU / pool / dense on the chip, 1.7 points lower, above).
# DROP_AUG: half of the training copies cut from a stream with 10-40% of the packets dropped in
# bursts (2.1 points lower, above).
POOL = os.environ.get("GCNN_POOL", "gru")     # train --pool sets it (the training workers read it too)
DROP_AUG = False


# ------------------------------------------------------------------ inputs (shared live / offline)
def packet_motion(t, amp):
    """Per-packet motion score: rolling std / mean over the last 0.2 s of packets, averaged over
    subcarriers (the live detector's score). amp: (n, k) per-packet normalized amplitudes."""
    import analyze_session as A
    n = len(amp)
    rate = 1.0 / max(float(np.median(np.diff(t))), 1e-4) if n > 1 else 100.0
    if rate > 400 and t[-1] > t[0]:       # packets timestamped in bursts: median spacing is meaningless
        rate = (n - 1) / (t[-1] - t[0])
    r = A.roll_for(rate) if rate > 120 else A.ROLL      # as gesture_live.Detector.push
    out = np.full(n, np.nan)
    if n < r:
        return out
    a = amp.astype(np.float64)
    c1 = np.vstack([np.zeros(a.shape[1]), np.cumsum(a, 0)])
    c2 = np.vstack([np.zeros(a.shape[1]), np.cumsum(a * a, 0)])
    m = (c1[r:] - c1[:-r]) / r
    sd = np.sqrt(np.maximum((c2[r:] - c2[:-r]) / r - m * m, 0))
    out[r - 1:] = (sd / (m + 1e-6)).mean(1)
    return out


def _interp_rows(t, x, q):
    """Linear interpolation of the rows of x (n, k) at times q."""
    i = np.clip(np.searchsorted(t, q), 1, len(t) - 1)
    w = np.clip((q - t[i - 1]) / np.maximum(t[i] - t[i - 1], 1e-9), 0, 1)[:, None]
    return x[i - 1] * (1 - w) + x[i] * w


def window(t, amp, mot, rssi, start, end):
    """One movement -> (160, 18) bands + motion + RSSI (fixed rescaling) and (160, 9) raw |change|
    channels, over cnn_transfer's span: 0.5 s before the start to 0.5 s after the end (1.5-8 s)."""
    a = start - 0.5
    b = min(max(end + 0.5, a + 1.5), a + 8.0)
    q = np.linspace(a, b, TV)
    sub = _interp_rows(t, amp, q)
    bands = np.stack([sub[:, g].mean(1) for g in np.array_split(np.arange(sub.shape[1]), NB)], 1)
    hist = (t >= start - HISTORY_S) & (t < start) & np.isfinite(mot)
    if hist.sum() < 20:                                  # session just started: whatever is there
        hist = np.isfinite(mot) & (t < max(start, t[0] + 1.0))
    floor = float(np.percentile(mot[hist], 30)) if hist.any() else float(np.nanmedian(mot))
    m = np.interp(q, t, np.nan_to_num(mot, nan=floor)) / (floor + 1e-6)
    r = np.interp(q, t, rssi) - float(np.median(rssi[hist] if hist.any() else rssi))
    X = (np.c_[bands, m, r] - FIXED_MU) / FIXED_SD
    X[:, :NB] -= X[:max(3, TV // 20), :NB].mean(0)     # bands: change from the window start (seg_models.cut)
    rel = np.abs(sub - sub[:max(3, TV // 20)].mean(0))
    e = np.c_[np.stack([rel[:, g].mean(1) for g in np.array_split(np.arange(sub.shape[1]), NG)], 1), rel.mean(1)]
    return X.astype(np.float32), e.astype(np.float32)


class ChangeStats:
    """Causal mean / spread of the |change| channels over the movements seen so far in a session,
    blended with the training statistics (prior) at weight PRIOR_K movements."""

    def __init__(self, mu0, ex2_0, k=PRIOR_K):
        self.mu0, self.ex2_0, self.k = np.asarray(mu0, float), np.asarray(ex2_0, float), k
        self.s1, self.s2, self.n = np.zeros_like(self.mu0), np.zeros_like(self.mu0), 0

    def get(self):
        mu = (self.s1 + self.k * self.mu0) / (self.n + self.k)
        ex2 = (self.s2 + self.k * self.ex2_0) / (self.n + self.k)
        return mu.astype(np.float32), np.sqrt(np.maximum(ex2 - mu * mu, 1e-8)).astype(np.float32)

    def add(self, e):
        self.s1 += e.mean(0)
        self.s2 += (e.astype(float) ** 2).mean(0)
        self.n += 1


def net_input(W):
    import cnn_transfer as T
    return T.net_input(W)


# ------------------------------------------------------------------ live classifier
class LiveCNN:
    """Keeps the last BUFFER_S s of packets; classify(start, end) when the detector ends a movement.
    classify takes ~10-50 ms: off the packet-reading thread, take snapshot() there and pass it to
    classify(start, end, snap) on a worker thread (one worker: the session statistics are updated in
    movement order)."""

    def __init__(self, path=MODEL, threads=1):
        import torch
        import seg_models as S
        torch.set_num_threads(threads)
        b = torch.load(path, map_location="cpu", weights_only=False)
        self.nets = []
        for sd in b["state_dicts"]:
            net = S.make_net(b["c_in"], 1, b["hp"])
            net.load_state_dict(sd)
            net.eval()
            self.nets.append(net)
        self.fmu, self.fsd = (np.asarray(x, np.float32) for x in b["fnorm"])
        self.prior = b["prior"]
        self.stats = ChangeStats(*self.prior)
        self.min_conf = b.get("min_conf", MIN_CONF)
        self.quiet_end = b.get("quiet_end")
        self.t, self.amp, self.rssi = collections.deque(), collections.deque(), collections.deque()

    def reset(self):
        """New room / person: forget the session statistics."""
        self.stats = ChangeStats(*self.prior)

    def push(self, now, amp, rssi):
        a = np.asarray(amp, np.float32)
        if self.amp and len(self.amp[-1]) != len(a):     # packet type changed: start over
            self.t.clear(), self.amp.clear(), self.rssi.clear()
        self.t.append(now)
        self.amp.append(a / (a.mean() + 1e-6))
        self.rssi.append(float(rssi))
        while self.t and self.t[0] < now - BUFFER_S:
            self.t.popleft(), self.amp.popleft(), self.rssi.popleft()

    def snapshot(self):
        """Copy of the packet buffer (t, amp, rssi) for classify on another thread."""
        return np.fromiter(self.t, float), np.array(self.amp), np.fromiter(self.rssi, float)

    def classify(self, start, end, snap=None):
        """{label, conf, probs, accepted}; label in swipe / swipe_back / palm_in / other."""
        import torch
        t, amp, rssi = snap if snap is not None else self.snapshot()
        X, e = window(t, amp, packet_motion(t, amp), rssi, start, end)
        mu, sd = self.stats.get()
        self.stats.add(e)
        W = np.c_[X, (e - mu) / sd][None].astype(np.float32)
        x = torch.tensor(net_input(W).transpose(0, 2, 1).copy())
        f = torch.tensor(((np.array([[end - start]], np.float32) - self.fmu) / self.fsd).astype(np.float32))
        with torch.no_grad():
            p = np.mean([torch.softmax(n(x, f), 1).numpy()[0] for n in self.nets], 0)
        k = int(np.argmax(p))
        label = LIVE_LABEL[CLASSES[k]]
        return dict(label=label, conf=float(p[k]), probs={LIVE_LABEL[c]: round(float(v), 2) for c, v in zip(CLASSES, p)},
                    accepted=label != "other" and p[k] >= self.min_conf)


# ------------------------------------------------------------------ offline: windows per session
def load_packets(path):
    """(t, per-packet normalized amplitudes, rssi) of a recording, as the live reader sees them."""
    import csi_format
    import gesture_live as G
    rows = G.read_stream(path)
    t = np.array([r[0] for r in rows])
    amp = np.array([csi_format.amplitudes(r[2]) for r in rows], np.float32)
    amp /= amp.mean(1, keepdims=True) + 1e-6
    return t, amp, np.array([r[3] for r in rows], float)


def session_raw(path, seed_extra=0):
    """Unnormalized inputs of every movement the live detector finds in a recording.
    order: (mean, mean square) of each movement's |change| channels, all movements in time order
    (what the live statistics see); segs: the labeled movements (sp=True: self-paced, labeled with a
    key press); train / test: (k = index in order, X, e, duration, class, j = index in segs)."""
    raw = _raw_prompted(path, seed_extra)
    if not os.path.exists(os.path.join(path, "events.csv")):
        return raw
    sp = _raw_selfpaced(path, seed_extra)
    off = len(raw["segs"])
    shift = lambda items: [(k, X, e, dur, c, j + off) for k, X, e, dur, c, j in items]  # noqa: E731
    return dict(order=raw["order"], segs=raw["segs"] + sp["segs"], train=raw["train"] + shift(sp["train"]),
                test=raw["test"] + shift(sp["test"]))


def _raw_selfpaced(path, seed_extra=0):
    """The self-paced gestures of a recording (endless mode / the self-paced blocks: each key press
    in events.csv labels the latest movement, gesture_live.selfpaced_labeled), cached on their own.
    Gesture types in new_people.DROP_LABELS for this person are left out (Aqila's palms)."""
    import gesture_live as G
    import new_people as NP
    import seg_models as S
    cp = os.path.join(S.CACHE, f"gcnn_sp_{S.name(path)}_q{G.QUIET_END}_v1.pkl")
    if os.path.exists(cp):
        with open(cp, "rb") as f:
            return pickle.load(f)
    allsegs = G.cached_segments(path)
    where = {(d["start"], d["end"]): k for k, d in enumerate(allsegs)}
    person = os.path.basename(os.path.dirname(os.path.normpath(path)))
    keep_all = f"{person}/{os.path.basename(os.path.normpath(path))}" in SP_KEEP_ALL
    skip = set() if keep_all else NP.DROP_LABELS.get(person, set())
    labeled = [d for d in G.selfpaced_labeled(path, allsegs) if S.YMAP[d["y"]] not in skip]
    t, amp, rssi = load_packets(path)
    mot = packet_motion(t, amp)
    rng = np.random.default_rng(zlib.crc32(("sp" + S.name(path)).encode()) + seed_extra)
    segs, train, test = [], [], []
    for d in labeled:
        k, c, j = where[d["start"], d["end"]], S.CLASSES.index(S.YMAP[d["y"]]), len(segs)
        segs.append(dict(start=d["start"], end=d["end"], y=d["y"], c=c, trial=None, sp=True))
        X, e = window(t, amp, mot, rssi, d["start"], d["end"])
        test.append((k, X, e, d["end"] - d["start"], c, j))
        for js, je in [(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)) for _ in range(5 if c < 3 else 2)]:
            Xj, ej = window(t, amp, mot, rssi, d["start"] + js, d["end"] + je)
            train.append((k, Xj, ej, d["end"] + je - d["start"] - js, c, j))
    out = dict(segs=segs, train=train, test=test)
    os.makedirs(S.CACHE, exist_ok=True)
    with open(cp, "wb") as f:
        pickle.dump(out, f)
    return out


def _raw_prompted(path, seed_extra=0):
    """session_raw without the self-paced gestures: every movement's |change| statistics and the
    windows of the prompted trials (cached)."""
    import gesture_live as G
    import seg_models as S
    cp = os.path.join(S.CACHE, f"gcnn_{S.name(path)}_q{G.QUIET_END}_v1.pkl")
    if os.path.exists(cp):
        with open(cp, "rb") as f:
            return pickle.load(f)
    t, amp, rssi = load_packets(path)
    mot = packet_motion(t, amp)
    allsegs = G.cached_segments(path)
    rng = np.random.default_rng(zlib.crc32(S.name(path).encode()) + seed_extra)
    order, segs, train, test = [], [], [], []
    for k, d in enumerate(allsegs):
        X, e = window(t, amp, mot, rssi, d["start"], d["end"])
        order.append((e.mean(0), (e.astype(float) ** 2).mean(0)))
        if not d["y"] or d.get("rec_label") == "selfpaced":
            continue
        c = S.CLASSES.index(S.YMAP[d["y"]])
        j = len(segs)
        segs.append(dict(start=d["start"], end=d["end"], y=d["y"], c=c, trial=d["trial"]))
        test.append((k, X, e, d["end"] - d["start"], c, j))
        jit = [(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)) for _ in range(5 if c < 3 else 2)]
        for js, je in jit:
            Xj, ej = window(t, amp, mot, rssi, d["start"] + js, d["end"] + je)
            train.append((k, Xj, ej, d["end"] + je - d["start"] - js, c, j))
    out = dict(order=order, segs=segs, train=train, test=test)
    os.makedirs(S.CACHE, exist_ok=True)
    with open(cp, "wb") as f:
        pickle.dump(out, f)
    return out


def burst_keep(n, p, rng, burst=3.0):
    """Keep-mask of n packets losing a share p in bursts (mean length `burst`): alternating
    geometric runs of kept and lost packets."""
    q = p / (burst * (1 - p))                       # good -> lost per packet, for a stationary loss p
    runs, lost, total = [], rng.random() < p, 0
    while total < n:
        k = int(rng.geometric(1 / burst if lost else min(q, 1.0)))
        runs.append((k, lost))
        total += k
        lost = not lost
    keep = np.concatenate([np.full(k, not lo) for k, lo in runs])[:n]
    keep[:2] = True
    return keep


def window_dropped(t, amp, rssi, s, e, rng):
    a, b = np.searchsorted(t, s - HISTORY_S - 1.0), np.searchsorted(t, e + 1.5)
    keep = burst_keep(b - a, rng.uniform(0.1, 0.4), rng)
    ts, As, Rs = t[a:b][keep], amp[a:b][keep], rssi[a:b][keep]
    return window(ts, As, packet_motion(ts, As), Rs, s, e)


def raw_drop(path):
    """session_raw with new training copies (same count per gesture, new jitter), half of them cut
    from a stream with 10-40% of the packets dropped (DROP_AUG). Test windows unchanged."""
    import gesture_live as G
    import seg_models as S
    cp = os.path.join(S.CACHE, f"gcnn_drop_{S.name(path)}_q{G.QUIET_END}_v1.pkl")
    if os.path.exists(cp):
        with open(cp, "rb") as f:
            return pickle.load(f)
    raw = session_raw(path)
    t, amp, rssi = load_packets(path)
    mot = packet_motion(t, amp)
    rng = np.random.default_rng(zlib.crc32(("drop" + S.name(path)).encode()))
    kj = {j: k for k, X, e, dur, c, j in raw["test"]}
    train = []
    for j, sg in enumerate(raw["segs"]):
        if j not in kj:
            continue
        c, s, e = sg["c"], sg["start"], sg["end"]
        for _ in range(5 if c < 3 else 2):
            js, je = rng.uniform(-0.2, 0.2, 2)
            if rng.random() < 0.5:
                X, ee = window_dropped(t, amp, rssi, s + js, e + je, rng)
            else:
                X, ee = window(t, amp, mot, rssi, s + js, e + je)
            train.append((kj[j], X, ee, e + je - s - js, c, j))
    out = dict(raw, train=train)
    with open(cp, "wb") as f:
        pickle.dump(out, f)
    return out


def prior_of(raws):
    """Training statistics of the |change| channels: mean and mean square over all movements."""
    o = [x for r in raws for x in r["order"]]
    return np.mean([a for a, _ in o], 0), np.mean([b for _, b in o], 0)


def normalized(raw, prior, which, drop_trials=()):
    """(W (n, 160, 27), F (n, 1) duration, y, ids, segs) with the causal |change| rescaling."""
    stats = ChangeStats(*prior)
    before = []
    for m1, m2 in raw["order"]:
        before.append(stats.get())
        stats.s1 += m1
        stats.s2 += m2
        stats.n += 1
    W, F, y, ids = [], [], [], []
    for k, X, e, dur, c, j in raw[which]:
        tr = raw["segs"][j]["trial"]
        if tr is not None and int(tr["trial"]) in drop_trials:
            continue
        mu, sd = before[k]
        W.append(np.c_[X, (e - mu) / sd])
        F.append([dur])
        y.append(c)
        ids.append(j)
    return (np.array(W, np.float32).reshape(-1, TV, NB + 2 + NG + 1), np.array(F, np.float32), np.array(y, int),
            np.array(ids, int), raw["segs"])


# ------------------------------------------------------------------ data sets
def sessions():
    """{name: (path, group)}: group = v4 / v3 / v2 / old (jack) or the new person's name."""
    import cnn_transfer as T
    import new_people as NP
    out = {}
    for g, names in list(T.HOLD.items()) + [("old", T.OLD)]:
        out.update({n: (os.path.join(T.D, n), g) for n in names})
    keys = _fixed_keys()
    for p in NP.new_sessions():
        if os.path.basename(p) in keys:
            out[os.path.basename(p)] = (p, os.path.basename(os.path.dirname(p)))
    for rel, g in SELFPACED_ONLY.items():
        out[os.path.basename(rel)] = (os.path.join(ROOT, "data", rel), g)
    return out


def _fixed_keys():
    """The 24 new sessions new_people.py keeps (same sessions as the segment_fixes results)."""
    import seg_models as S
    with open(os.path.join(S.CACHE, "segment_fixes_base_keys.pkl"), "rb") as f:
        return pickle.load(f)


def drop_trials(path, group):
    """Trials left out of a new person's session (packet dropouts, Aqila's palms)."""
    import new_people as NP
    if group not in NP.PEOPLE or os.path.basename(os.path.normpath(path)) in {os.path.basename(r) for r in SELFPACED_ONLY}:
        return set()
    return NP.bad_trials(group, NP.quality(path))


def _raw_job(args):
    name, path = args
    t0 = time.time()
    raw_drop(path) if DROP_AUG else session_raw(path)
    return name, time.time() - t0


def prepare(jobs):
    import new_people as NP
    todo = [(n, p) for n, (p, g) in sessions().items()]
    t0 = time.time()
    with NP.pool(jobs) as ex:
        for n, dt in ex.map(_raw_job, todo):
            if dt > 2:
                print(f"  inputs {n}: {dt:.0f} s (elapsed {time.time() - t0:.0f} s)", flush=True)


def datasets(prior=None):
    """{name: (group, train tuple, test tuple)} and the prior (from jack's sessions if not given)."""
    ss = sessions()
    raws = {n: (raw_drop(p) if DROP_AUG else session_raw(p)) for n, (p, g) in ss.items()}
    if prior is None:
        prior = prior_of([raws[n] for n, (p, g) in ss.items() if g in ("v4", "v3", "v2", "old")])
    out = {}
    for n, (p, g) in ss.items():
        drop = drop_trials(p, g)
        out[n] = (g, normalized(raws[n], prior, "train", drop), normalized(raws[n], prior, "test", drop))
    return out, prior


def weights_for(names, groups):
    import cnn_transfer as T
    import new_people as NP
    return {n: (T.PRE_W if groups[n] == "old" else NP.NEW_W if groups[n] not in ("v4", "v3", "v2") else 1.0)
            for n in names}


def split(part, sp):
    """The prompted (sp=False) or self-paced (sp=True) windows of a (W, F, y, ids, segs) tuple."""
    W, F, y, ids, segs = part
    m = np.array([bool(segs[j].get("sp")) == sp for j in ids], bool).reshape(-1)
    return W[m], F[m], y[m], ids[m], segs


def fit(train_names, data, seed, threads=2, sp_w=None):
    """cnn_transfer.fit on these sessions: jack's prompted rig trials main, the rest as weighted
    extras (other sessions at weights_for, every session's self-paced gestures at sp_w; 0 = none)."""
    import torch
    import cnn_transfer as T
    torch.set_num_threads(threads)
    sp_w = SP_W if sp_w is None else sp_w
    groups = {n: data[n][0] for n in data}
    main = [n for n in train_names if groups[n] in ("v4", "v3", "v2")]
    extra = [n for n in train_names if n not in main]
    w = weights_for(extra, groups)
    M = [split(data[n][1], False) for n in main]
    X = [(split(data[n][1], False), w[n]) for n in extra]
    if sp_w > 0:
        X += [(split(data[n][1], True), sp_w) for n in train_names]
    cat = lambda parts, i: np.concatenate([p[i] for p in parts])  # noqa: E731
    xp = [p for p, _ in X]
    wp = np.concatenate([np.full(len(p[2]), wt) for p, wt in X])
    return T.fit(cat(M, 0), cat(M, 1), cat(M, 2), cat(xp, 0), cat(xp, 1), cat(xp, 2), seed, wp)


# ------------------------------------------------------------------ held-out evaluation
def _eval_job(args):
    train_names, tests, seed, threads, sp_w = (tuple(args) + (None,))[:5]
    data, _ = datasets()
    predict = fit(train_names, data, seed, threads, sp_w)
    return seed, {n: predict(data[n][2][0], data[n][2][1]) for n in tests}


def _is_sp(part):
    W, F, y, ids, segs = part
    return np.array([bool(segs[j].get("sp")) for j in ids], bool).reshape(-1)


def evaluate_selfpaced(jobs, threads, sp_ws=(0.0, 1.0)):
    """Held-out test on the gestures done at your own pace (what live use looks like). Folds: each
    self-paced-only session, and jack's prompted sessions with self-paced blocks together (one fold,
    ~5 min per training run on a CPU). Trained without self-paced gestures (sp_w 0, the old recipe)
    and with the other folds' at each sp_w. Scores argmax accuracy on the left-out self-paced
    gestures (and the left-out prompted trials, to check nothing got worse)."""
    import new_people as NP
    prepare(jobs)
    data, _ = datasets()
    has_sp = [n for n in data if _is_sp(data[n][2]).any()]
    only = {os.path.basename(r) for r in SELFPACED_ONLY}
    folds = [[n] for n in has_sp if n in only] + [[n for n in has_sp if n not in only]]
    todo = [([m for m in data if m not in f], f, s, threads, w) for w in sp_ws for f in folds for s in SEEDS]
    # each finished run is saved at once (keyed by its exact training set), so a stopped run resumes
    part_path = os.path.join(ROOT, "models", "gesture_cnn_eval_selfpaced_runs.pkl")
    runs = pickle.load(open(part_path, "rb")) if os.path.exists(part_path) else {}
    key = lambda job: (job[4], tuple(job[1]), job[2], zlib.crc32(" ".join(sorted(job[0])).encode()))  # noqa: E731
    left = [j for j in todo if key(j) not in runs]
    print(f"{len(todo) - len(left)} of {len(todo)} runs already done", flush=True)
    t0 = time.time()
    with NP.pool(jobs) as ex:
        for i, (s, p) in enumerate(ex.map(_eval_job, left)):
            runs[key(left[i])] = p
            with open(part_path, "wb") as f:
                pickle.dump(runs, f)
            print(f"  sp_w {left[i][4]:g} fold {left[i][1][0]}{'...' if len(left[i][1]) > 1 else ''} seed {s} "
                  f"(elapsed {time.time() - t0:.0f} s)", flush=True)
    P = {(j[4], n, j[2]): runs[key(j)][n] for j in todo for n in j[1]}
    held = has_sp
    print(f"\nheld-out accuracy (ensemble of seeds {SEEDS}); self-paced | prompted; classes {CLASSES}")
    print(f"  {'session':<34}{'n':>4}" + "".join(f"{f'sp_w {w:g}':>18}" for w in sp_ws))
    tot = {w: np.zeros(4) for w in sp_ws}
    conf = {w: np.zeros((4, 4), int) for w in sp_ws}
    for n in held:
        y, sp = data[n][2][2], _is_sp(data[n][2])
        row = f"  {n:<34}{sp.sum():>4}"
        for w in sp_ws:
            k = np.mean([P[w, n, s] for s in SEEDS], 0).argmax(1)
            a, b = (k == y)[sp], (k == y)[~sp]
            tot[w] += [a.sum(), len(a), b.sum(), len(b)]
            np.add.at(conf[w], (y[sp], k[sp]), 1)
            row += f"{a.mean():>9.0%} | " + (f"{b.mean():>4.0%}" if len(b) else "   -")
        print(row)
    print("  total" + " " * 33 + "".join(f"{t[0] / t[1]:>9.0%} | {t[2] / max(t[3], 1):>4.0%}" for t in tot.values()))
    for w in sp_ws:
        print(f"\n  self-paced confusion, sp_w {w:g} (rows = what was done):")
        for c, nm in enumerate(CLASSES):
            print(f"    {nm:<11}" + "".join(f"{conf[w][c, j]:>6}" for j in range(4)))
    with open(os.path.join(ROOT, "models", "gesture_cnn_eval_selfpaced.pkl"), "wb") as f:
        pickle.dump(dict(P=P, held=held, sp_ws=sp_ws), f)


def evaluate(mode, jobs, threads):
    import seg_models as S
    import segment_fixes as SF
    import new_people as NP
    prepare(jobs)
    data, _ = datasets()
    groups = {n: data[n][0] for n in data}
    people = [g for g in NP.PEOPLE if g in groups.values()]
    has_trials = {n for n in data if (~_is_sp(data[n][2])).any()}   # scored on prompted trials only
    if mode == "groups":
        folds = [(g, [n for n in data if groups[n] != g], [n for n in data if groups[n] == g and n in has_trials])
                 for g in people]
    else:
        folds = [(n, [m for m in data if m != n], [n]) for n in data
                 if groups[n] in ("v4", "v3", "v2") and n in has_trials]
    todo = [(tr, te, s, threads) for _, tr, te in folds for s in SEEDS]
    P, t0 = {}, time.time()
    with NP.pool(jobs) as ex:
        for i, (s, p) in enumerate(ex.map(_eval_job, todo)):
            P[folds[i // len(SEEDS)][0], s] = p
            print(f"  fold {folds[i // len(SEEDS)][0]} seed {s} (elapsed {time.time() - t0:.0f} s)", flush=True)
    where = {n: p for n, (p, g) in sessions().items()}
    print(f"\nlive-input CNN, {mode}: right / detected, right / all trials (end to end), fired / other")
    tot = {"mean": np.zeros(5), "ensemble": np.zeros(5)}
    sets = collections.defaultdict(list)
    for name, tr, te in folds:
        sets[groups[te[0]]].append((name, te))
    keep = {n: ~_is_sp(data[n][2]) for n in has_trials}
    tests = {n: split(data[n][2], False) for n in has_trials}
    for g, items in sets.items():
        row = {}
        for kind in ("mean", "ensemble"):
            x = np.zeros(5)
            for name, te in items:
                if kind == "ensemble":
                    pr = {n: np.mean([P[name, s][n] for s in SEEDS], 0)[keep[n]] for n in te}
                    x += SF.score(pr, te, {n: tests[n] for n in te}, where)
                else:
                    x += np.mean([SF.score({n: P[name, s][n][keep[n]] for n in te}, te, {n: tests[n] for n in te},
                                           where) for s in SEEDS], 0)
            row[kind] = x
            tot[kind] += x
        print(f"  {g:9s} " + "   ".join(f"{k} {r[0]:.0f}/{r[1]:.0f}, {r[0]:.0f}/{r[2]:.0f} ({r[0] / r[2]:.0%}), "
                                         f"fired {r[3]:.0f}/{r[4]:.0f}" for k, r in row.items()))
    print("  total     " + "   ".join(f"{k} {r[0]:.0f}/{r[1]:.0f}, {r[0]:.0f}/{r[2]:.0f} ({r[0] / r[2]:.0%}), "
                                       f"fired {r[3]:.0f}/{r[4]:.0f}" for k, r in tot.items()))
    with open(os.path.join(ROOT, "models", f"gesture_cnn_eval_{mode}.pkl"), "wb") as f:
        pickle.dump(dict(P=P, folds=folds), f)


# ------------------------------------------------------------------ deployable model
def net_hp():
    import cnn_transfer as T
    return dict(T.HP, pool=POOL)


def _train_job(args):
    seed, threads = args
    import cnn_transfer as T
    import gesture_live as G
    T.HP = net_hp()
    data, prior = datasets()
    predict = fit(list(data), data, seed, threads)
    return dict(state={k: v.cpu() for k, v in predict.net.state_dict().items()}, fnorm=predict.fnorm, prior=prior,
                quiet_end=G.QUIET_END)


def train(jobs, threads):
    import torch
    import new_people as NP
    prepare(jobs)
    t0 = time.time()
    with NP.pool(min(jobs, len(SEEDS))) as ex:
        outs = list(ex.map(_train_job, [(s, threads) for s in SEEDS]))
    data, prior = datasets()
    bundle = dict(state_dicts=[o["state"] for o in outs], fnorm=outs[0]["fnorm"], prior=prior, hp=net_hp(),
                  c_in=17, classes=CLASSES, min_conf=MIN_CONF, quiet_end=outs[0]["quiet_end"], seeds=SEEDS,
                  sessions=sorted(data), trained=time.strftime("%Y-%m-%d %H:%M"))
    os.makedirs(os.path.dirname(MODEL), exist_ok=True)
    torch.save(bundle, MODEL)
    n = sum(len(d[1][2]) for d in data.values())
    print(f"saved {MODEL}: {len(SEEDS)} nets, {len(data)} sessions, {n} training windows ({time.time() - t0:.0f} s)")


def parity(name):
    """Replay a recording through the live detector + LiveCNN; compare with the training inputs."""
    import csi_format
    import gesture_live as G
    ss = sessions()
    path = ss[name][0] if name in ss else name
    data, prior = datasets()
    raw = session_raw(path)
    live = LiveCNN.__new__(LiveCNN)                     # no trained nets needed: compare the inputs
    live.prior, live.stats = prior, ChangeStats(*prior)
    live.t, live.amp, live.rssi = collections.deque(), collections.deque(), collections.deque()
    det, worst, k = G.Detector(), 0.0, 0
    off = normalized(raw, prior, "test")
    test_by_k = {x[0]: i for i, x in enumerate(raw["test"])}
    for t, lab, rawb, rssi in G.read_stream(path):
        amp = csi_format.amplitudes(rawb)
        live.push(t, amp, rssi)
        d = det.push(t, amp, rssi)
        if d:
            tt, aa, rr = np.fromiter(live.t, float), np.array(live.amp), np.fromiter(live.rssi, float)
            X, e = window(tt, aa, packet_motion(tt, aa), rr, d["start"], d["end"])
            mu, sd = live.stats.get()
            live.stats.add(e)
            if k in test_by_k:
                Wl = np.c_[X, (e - mu) / sd]
                worst = max(worst, float(np.abs(Wl - off[0][test_by_k[k]]).max()))
            k += 1
    print(f"{name}: {k} movements live vs {len(raw['order'])} offline; largest input difference {worst:.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "parity", "prepare"])
    ap.add_argument("session", nargs="?")
    ap.add_argument("--mode", default="groups", choices=["groups", "jack", "selfpaced"])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--pool", choices=["gru", "avg"], help="train: network pooling (default POOL)")
    ap.add_argument("--out", help="train: where to save the model (default models/gesture_cnn.pt)")
    a = ap.parse_args()
    global POOL, MODEL
    if a.pool:
        POOL = os.environ["GCNN_POOL"] = a.pool
    if a.out:
        MODEL = os.path.abspath(a.out)
    if a.cmd == "train":
        train(a.jobs, a.threads)
    elif a.cmd == "eval" and a.mode == "selfpaced":
        evaluate_selfpaced(a.jobs, a.threads)
    elif a.cmd == "eval":
        evaluate(a.mode, a.jobs, a.threads)
    elif a.cmd == "prepare":
        prepare(a.jobs)
    else:
        parity(a.session)


if __name__ == "__main__":
    main()
