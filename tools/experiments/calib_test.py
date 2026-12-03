"""How much does a quick pre-demo calibration (k reps of each gesture) help?

    python tools/experiments/calib_test.py S1 S2 ... [--extra OLD ...]

For each held-out session: the first k reps of each gesture (the live detector's movements
for those trials) are added to the training data with weight w, gradient boosting is
retrained, and the session's remaining movements are scored the way the live demo runs.
k = 0 is no calibration.
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import gesture_live as G  # noqa: E402
import seg_models as M  # noqa: E402


def calib_split(segs, k):
    """Indices of the first k gesture trials of each class (their segments) vs the rest."""
    first = {}
    for j, d in enumerate(segs):
        if d["c"] < 3 and d["trial"] is not None:
            first.setdefault(d["c"], [])
            t = d["trial"]["trial"]
            if t not in first[d["c"]] and len(first[d["c"]]) < k:
                first[d["c"]].append(t)
    cal_trials = {t for v in first.values() for t in v}
    cal = [j for j, d in enumerate(segs) if d["trial"] is not None and d["trial"]["trial"] in cal_trials]
    rest = [j for j in range(len(segs)) if j not in cal]
    return cal, rest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    allp = list(a.sessions) + list(a.extra)
    segs = {p: M.segments(p) for p in allp}
    X = {p: np.stack([d["x_quiet"] for d in segs[p]]) for p in allp}
    Y = {p: np.array([d["c"] for d in segs[p]]) for p in allp}
    print(f"{'reps':>4s} {'weight':>6s} {'gestures right':>15s} {'swipes':>8s} {'other fired':>12s}")
    for k in (0, 1, 2, 3):
        for w in ((1,) if k == 0 else (1, 5, 20)):
            tot = [0, 0, 0, 0]
            sw = [0, 0]
            for p in a.sessions:
                tr = [q for q in allp if q != p]
                cal, _ = calib_split(segs[p], k)
                _, rest = calib_split(segs[p], 3)     # same test movements for every k
                Xtr = np.concatenate([X[q] for q in tr] + [X[p][cal]])
                ytr = np.concatenate([Y[q] for q in tr] + [Y[p][cal]])
                sw_ = np.r_[np.ones(len(ytr) - len(cal)), np.full(len(cal), float(w))]
                m = G.make_model("hgb").fit(Xtr, ytr, sample_weight=sw_)
                P = np.zeros((len(rest), 4))
                P[:, m.classes_] = m.predict_proba(X[p][rest])
                sub = [segs[p][j] for j in rest]
                c, n, f, no, cm = M.evaluate(P, Y[p][rest], np.arange(len(rest)), sub)
                for i, v in enumerate((c, n, f, no)):
                    tot[i] += v
                sw[0] += cm[0, 0] + cm[1, 1]
                sw[1] += cm[0].sum() + cm[1].sum()
            print(f"{k:4d} {w:6d} {tot[0]:4d}/{tot[1]:<4d} {tot[0] / tot[1]:5.0%} {sw[0] / max(sw[1], 1):8.0%} "
                  f"{tot[2]:4d}/{tot[3]:<4d}", flush=True)


if __name__ == "__main__":
    main()
