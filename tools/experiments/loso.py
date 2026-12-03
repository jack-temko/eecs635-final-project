"""Leave-one-session-out: train on all sessions but one, test on the one left out.

    python tools/experiments/loso.py SESSION SESSION [SESSION ...]   (same gesture set and bandwidth)

Reports per held-out session the accuracy for 3 gestures, + still, + still + other,
with raw and per-session standardized features, then a pooled confusion matrix, and
lists trials whose label the held-out model confidently disagrees with (possible
wrong-gesture trials) for a human to check.
"""

import os
import sys

import numpy as np
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import analyze_session as A  # noqa: E402


def load(p):
    s = A.Session(p)
    for tr in s.trials:
        tr["onset"], _ = A.find_onset(s, tr)
    X, y = A.window_features(s, aligned=True)
    ids = np.array([tr["trial"] for tr in s.trials])
    return s, X, y, ids


def z(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-6)


def main(paths):
    data = [load(p) for p in paths]
    s0 = data[0][0]
    tasks = [("3 gestures", s0.gestures), ("+ still", s0.gestures + ["none"]),
             ("+ still + other", s0.gestures + ["none", "other"])]
    models = {"logreg": A.MODELS["logreg"], "forest": A.MODELS["forest"]}
    print(f"{len(data)} sessions: " + ", ".join(f"{s.name} ({len(y)} windows)" for s, X, y, _ in data))
    for norm in (False, True):
        print(f"\n{'per-session standardized' if norm else 'raw features'}"
              f"{'':12s}" + "".join(f"{t:>22s}" for t, _ in tasks) + "      (logreg / forest)")
        means = {t: [] for t, _ in tasks}
        for k, (s, X, y, _) in enumerate(data):
            row = []
            for t, cls in tasks:
                Xtr = np.vstack([(z(d[1]) if norm else d[1]) for j, d in enumerate(data) if j != k])
                ytr = np.concatenate([d[2] for j, d in enumerate(data) if j != k])
                mtr, mte = np.isin(ytr, cls), np.isin(y, cls)
                Xte = z(X) if norm else X
                accs = [(mk().fit(Xtr[mtr], ytr[mtr]).predict(Xte[mte]) == y[mte]).mean() for mk in models.values()]
                means[t].append(accs)
                row.append("/".join(f"{a:.0%}" for a in accs))
            print(f"   test {s.name[:22]:22s}" + "".join(f"{c:>22s}" for c in row))
        print(f"   {'mean':27s}" + "".join(f"{'/'.join(f'{v:.0%}' for v in np.mean(means[t], 0)):>22s}"
                                         for t, _ in tasks))

    # pooled confusion + suspicious trials (standardized, logreg, 3 gestures + still)
    cls = s0.gestures + ["none"]
    yt, yp, flags = [], [], []
    for k, (s, X, y, ids) in enumerate(data):
        Xtr = np.vstack([z(d[1]) for j, d in enumerate(data) if j != k])
        ytr = np.concatenate([d[2] for j, d in enumerate(data) if j != k])
        m = np.isin(ytr, cls)
        mdl = A.MODELS["logreg"]().fit(Xtr[m], ytr[m])
        mte = np.isin(y, cls)
        P = mdl.predict_proba(z(X)[mte])
        pred = mdl.classes_[P.argmax(1)]
        yt += list(y[mte])
        yp += list(pred)
        for tid, lab, pr, p in zip(ids[mte], y[mte], pred, P.max(1)):
            if pr != lab and p >= 0.8 and lab in s0.gestures:
                flags.append((s.name, int(tid), lab, pr, p))
    cm = confusion_matrix(yt, yp, labels=cls)
    print("\npooled confusion (rows = true, cols = predicted; standardized logreg):")
    print("   " + "".join(f"{c[:10]:>12s}" for c in cls))
    for c, r in zip(cls, cm):
        print(f"   {c[:10]:10s}" + "".join(f"{v:12d}" for v in r))
    print("\npossible wrong-gesture trials (held-out model >= 80% sure of a different gesture):")
    for f in flags:
        print(f"   {f[0]}  trial {f[1]:3d}: labeled {f[2]:10s} looks like {f[3]:10s} ({f[4]:.0%})")
    if not flags:
        print("   none")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1:])
