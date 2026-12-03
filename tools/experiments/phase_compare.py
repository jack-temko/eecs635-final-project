"""Does CSI phase add information on top of amplitude?

    python tools/experiments/phase_compare.py SESSION [SESSION ...]

Raw ESP32 phase is dominated by per-packet hardware offsets: carrier frequency
offset (CFO, a constant phase on every subcarrier) and timing / sampling offsets
(a phase slope across subcarriers). Both change randomly on every packet. The
standard single-antenna fix is to fit and remove a line across subcarriers on
each packet ("linear sanitization"); the residual phase keeps the
multipath shape, which a moving hand changes.

For each session this compares the same 31 handcrafted features computed from
  amp    - per-packet-normalized amplitude (what analyze_session.py uses)
  phase  - sanitized phase
  both   - the two feature sets side by side
within-session (leave-one-trial-out) and across sessions (train on one, test on another).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import csi_format  # noqa: E402
import analyze_session as A  # noqa: E402


def load(path):
    """Session plus complex CSI for exactly the rows the Session kept."""
    store = []
    orig = csi_format.amplitudes

    def amp_and_keep(raw):
        store.append(csi_format.complex_csi(raw))
        return orig(raw)

    csi_format.amplitudes = amp_and_keep
    try:
        s = A.Session(path)
    finally:
        csi_format.amplitudes = orig
    H = np.stack(store)
    n_slots, idx = csi_format.MODES[s.n_bytes][2], csi_format.MODES[s.n_bytes][3]
    k = np.where(idx < n_slots // 2, idx, idx - n_slots).astype(float)   # true subcarrier index
    s.H, s.k = H, k
    s.phase = sanitize(H, k)
    s.pmotion = phase_motion(s.phase)
    return s


def sanitize(H, k):
    """Unwrap across subcarriers, then remove each packet's least-squares line in k."""
    ph = np.unwrap(np.angle(H), axis=1)
    X = np.c_[k, np.ones_like(k)]
    coef, *_ = np.linalg.lstsq(X, ph.T, rcond=None)
    res = ph - (X @ coef).T
    return np.angle(np.exp(1j * res))      # re-wrap so outliers stay within +-pi


def phase_motion(ph):
    """Rolling circular spread per subcarrier, averaged (phase analogue of the motion score)."""
    z = np.exp(1j * ph)
    w = np.lib.stride_tricks.sliding_window_view(z, A.ROLL, axis=0)
    s = (1 - np.abs(w.mean(-1))).mean(1)
    return np.r_[np.full(A.ROLL - 1, s[0]), s]


def feats(s, kind):
    X, y = [], []
    for tr in s.trials:
        start = tr["go_start"]
        if tr.get("onset") is not None:
            start = tr["onset"] - 0.2
        i = s.idx(start, start + s.win_s)
        parts = []
        if kind in ("amp", "both"):
            parts.append(A.features(s.amp[i], s.motion[i]))
        if kind in ("phase", "both"):
            parts.append(A.features(s.phase[i], s.pmotion[i]))
        X.append(np.concatenate(parts))
        y.append(tr["label"])
    return np.stack(X), np.array(y)


KINDS = ("amp", "phase", "both")


def main(paths):
    sessions = []
    for p in paths:
        s = load(p)
        for tr in s.trials:
            tr["onset"], _ = A.find_onset(s, tr)
        sessions.append(s)
        # how much hardware noise the sanitization removed: phase spread across
        # consecutive still packets, before vs after
        still = np.flatnonzero(s.label == "empty")
        raw = np.angle(s.H[still[1:]] * np.conj(s.H[still[:-1]]))
        clean = np.angle(np.exp(1j * (s.phase[still[1:]] - s.phase[still[:-1]])))
        print(f"\n{s.title()}  [{s.gesture_set}, {s.mode}, {s.rate:.0f} pkt/s, {len(s.trials)} windows]")
        if still.size > 2:
            print(f"   packet-to-packet phase jitter in the empty room: raw {np.degrees(np.abs(raw)).mean():.0f} deg"
                  f" -> sanitized {np.degrees(np.abs(clean)).mean():.0f} deg")
        tasks = [(f"{len(s.gestures)} gestures", s.gestures), ("+ none", s.classes)]
        if any(tr["label"] == "other" for tr in s.trials):
            tasks.append(("+ none + other", s.classes + ["other"]))
        print(f"   {'within-session LOO':28s}" + "".join(f"{k:>20s}" for k in KINDS))
        for task, cls in tasks:
            cells = []
            for kind in KINDS:
                X, y = feats(s, kind)
                m = np.isin(y, cls)
                if len(set(y[m])) < 2:
                    cells.append("n/a")
                    continue
                r = A.loo(X[m], y[m])
                cells.append("/".join(f"{r[mk][0]:.0%}" for mk in A.MODELS))
            print(f"   {task:15s} (chance {1 / len(cls):.0%})  " + "".join(f"{c:>20s}" for c in cells))

    groups = {}
    for s in sessions:
        groups.setdefault(s.gesture_set, []).append(s)
    for gset, ss in groups.items():
        if len(ss) < 2:
            continue
        print(f"\nCROSS-SESSION [{gset}], {len(ss[0].gestures)} gestures, per-session standardized"
              f"{'':6s}" + "".join(f"{k:>20s}" for k in KINDS))
        for a in ss:
            for b in ss:
                if a is b:
                    continue
                cells = []
                for kind in KINDS:
                    Xa, ya = feats(a, kind)
                    Xb, yb = feats(b, kind)
                    Xa = (Xa - Xa.mean(0)) / (Xa.std(0) + 1e-6)
                    Xb = (Xb - Xb.mean(0)) / (Xb.std(0) + 1e-6)
                    ma, mb = np.isin(ya, a.gestures), np.isin(yb, a.gestures)
                    accs = [(mk().fit(Xa[ma], ya[ma]).predict(Xb[mb]) == yb[mb]).mean()
                            for mk in A.MODELS.values()]
                    cells.append("/".join(f"{x:.0%}" for x in accs))
                print(f"   {a.title()[:30]:30s} -> {b.title()[:30]:30s}" + "".join(f"{c:>20s}" for c in cells))
    print("\n(cells: logreg / kNN-3 / forest)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
