"""Does signal strength (RSSI) help classification on top of normalized amplitude?

    python tools/experiments/rssi_compare.py SESSION [SESSION ...]

Per-packet amplitude normalization removes the receiver's gain changes, but it also
removes how much the hand *blocks* the link. A still palm in the line barely changes
the motion score yet drops RSSI by ~14 dB on the rig. Here RSSI is taken relative to
a trailing 10 s baseline (median of 0.5 s bin medians, so a 3 s gesture doesn't drag
it down) and summarized per window: a 10-bin drop profile, the deepest drop, the mean
drop, and the drop's spread.

Compares amp / amp+rssi / rssi-only features within session (leave-one-trial-out) and
across sessions of the same gesture set (per-session standardized).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import analyze_session as A  # noqa: E402


def rssi_relative(t, rssi, base_s=10.0, bin_s=0.5):
    """RSSI minus a trailing baseline: median of the last base_s seconds' 0.5 s bin medians."""
    edges = np.arange(t[0], t[-1] + bin_s, bin_s)
    b = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, len(edges) - 1)
    med = np.array([np.median(rssi[b == k]) if np.any(b == k) else np.nan for k in range(len(edges))])
    n = int(base_s / bin_s)
    base = np.array([np.nanmedian(med[max(0, k - n):k]) if k > 0 else med[0] for k in range(len(edges))])
    base = np.where(np.isnan(base), np.nanmedian(med), base)
    return rssi - base[b]


def rssi_features(rel):
    return np.r_[A.resample(rel[:, None], 10).ravel(), rel.min(), rel.mean(), rel.std()]


def feats(s, kind):
    X, y = [], []
    for tr in s.trials:
        start = tr["go_start"]
        if tr.get("onset") is not None:
            start = tr["onset"] - 0.2
        i = s.idx(start, start + s.win_s)
        parts = []
        if kind in ("amp", "amp+rssi"):
            parts.append(A.features(s.amp[i], s.motion[i]))
        if kind in ("rssi", "amp+rssi"):
            parts.append(rssi_features(s.rssi_rel[i]))
        X.append(np.concatenate(parts))
        y.append(tr["label"])
    return np.stack(X), np.array(y)


KINDS = ("amp", "rssi", "amp+rssi")


def main(paths, win):
    sessions = []
    for p in paths:
        s = A.Session(p)
        s.win_s = win or s.win_s
        s.rssi_rel = rssi_relative(s.t, s.rssi.astype(float))
        for tr in s.trials:
            tr["onset"], _ = A.find_onset(s, tr)
        sessions.append(s)
        drop = {g: np.median([s.rssi_rel[s.idx(tr["go_start"], tr["go_end"])].min() for tr in s.trials
                              if tr["label"] == g]) for g in s.classes if any(tr["label"] == g for tr in s.trials)}
        print(f"\n{s.title()}  [{s.gesture_set}, RSSI {np.median(s.rssi):.0f} dBm, {len(s.trials)} windows, "
              f"window {s.win_s} s]")
        print("   deepest RSSI drop per trial (median, dB): " + "  ".join(f"{g} {v:+.0f}" for g, v in drop.items()))
        tasks = [(f"{len(s.gestures)} gestures", s.gestures), ("+ none", s.classes)]
        if any(tr["label"] == "other" for tr in s.trials):
            tasks.append(("+ none + other", s.classes + ["other"]))
        print(f"   {'within-session LOO':30s}" + "".join(f"{k:>18s}" for k in KINDS))
        for task, cls in tasks:
            row = []
            for k in KINDS:
                X, y = feats(s, k)
                m = np.isin(y, cls)
                if len(set(y[m])) < 2 or m.sum() < 6:
                    row.append("n/a")
                    continue
                r = A.loo(X[m], y[m])
                row.append("/".join(f"{r[mk][0]:.0%}" for mk in A.MODELS))
            print(f"   {task:15s} (chance {1 / len(cls):.0%})    " + "".join(f"{c:>18s}" for c in row))
    groups = {}
    for s in sessions:
        groups.setdefault(s.gesture_set, []).append(s)
    for gset, ss in groups.items():
        if len(ss) < 2:
            continue
        print(f"\nCROSS-SESSION [{gset}], gestures + none, per-session standardized"
              + "".join(f"{k:>18s}" for k in KINDS))
        for a in ss:
            for b in ss:
                if a is b:
                    continue
                row = []
                for k in KINDS:
                    (Xa, ya), (Xb, yb) = feats(a, k), feats(b, k)
                    Xa = (Xa - Xa.mean(0)) / (Xa.std(0) + 1e-6)
                    Xb = (Xb - Xb.mean(0)) / (Xb.std(0) + 1e-6)
                    ma, mb = np.isin(ya, a.classes), np.isin(yb, a.classes)
                    row.append("/".join(f"{(mk().fit(Xa[ma], ya[ma]).predict(Xb[mb]) == yb[mb]).mean():.0%}"
                                        for mk in A.MODELS.values()))
                print(f"   {a.name[:22]:22s} -> {b.name[:22]:22s}         " + "".join(f"{c:>18s}" for c in row))
    print("\n(cells: logreg / kNN-3 / forest)")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--win=")]
    w = [float(a.split("=")[1]) for a in sys.argv[1:] if a.startswith("--win=")]
    if not args:
        sys.exit(__doc__)
    main(args, w[0] if w else None)
