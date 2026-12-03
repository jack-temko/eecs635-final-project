"""Two-way (trx) sessions: does the second direction add information?

    python tools/experiments/twoway_compare.py TRX_SESSION [OTHER_SESSION_SAME_BANDWIDTH ...]

A trx session has csi.csv (board A's view of B's packets) and csi_b.csv (B's view of
A's packets), recorded with the same labels and host clock. Windows are cut at the same
times in both (onsets found on A). Compares A only / B only / A+B (features side by
side) within session, then cross-session against the other sessions (A direction,
per-session standardized).
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import analyze_session as A  # noqa: E402


def feats(sa, sb, kind):
    X, y = [], []
    for tr in sa.trials:
        start = tr["go_start"]
        if tr.get("onset") is not None:
            start = tr["onset"] - 0.2
        parts = []
        for s, k in ((sa, "A"), (sb, "B")):
            if s is not None and k in kind:
                i = s.idx(start, start + sa.win_s)
                parts.append(A.features(s.amp[i], s.motion[i]))
        X.append(np.concatenate(parts))
        y.append(tr["label"])
    return np.stack(X), np.array(y)


def cell(accs):
    return "/".join(f"{a:.0%}" for a in accs)


def main(path, others):
    sa = A.Session(path)
    sb = A.Session(path, "csi_b.csv")
    for tr in sa.trials:
        tr["onset"], _ = A.find_onset(sa, tr)
    print(f"{sa.name}: {sa.mode}, A {sa.rate:.0f} pkt/s (RSSI {np.median(sa.rssi):.0f}), "
          f"B {sb.rate:.0f} pkt/s (RSSI {np.median(sb.rssi):.0f}), {len(sa.trials)} windows")
    for s, k in ((sa, "A"), (sb, "B")):
        st = np.median(s.motion[s.label == "empty"])
        print(f"   {k}: per-trial peak motion vs still  " + "  ".join(
            f"{g} x{np.median([np.percentile(s.motion[s.idx(t['go_start'], t['go_end'])], 90) for t in sa.trials if t['label'] == g]) / st:.1f}"
            for g in sa.classes))
    kinds = ("A", "B", "AB")
    tasks = [(f"{len(sa.gestures)} gestures", sa.gestures), ("+ none", sa.classes),
             ("+ none + other", sa.classes + ["other"])]
    print(f"\n   {'within-session LOO':30s}" + "".join(f"{k:>16s}" for k in ("A only", "B only", "A+B")))
    F = {k: feats(sa, sb, k) for k in kinds}
    for task, cls in tasks:
        row = []
        for k in kinds:
            X, y = F[k]
            m = np.isin(y, cls)
            r = A.loo(X[m], y[m])
            row.append(cell(r[mk][0] for mk in A.MODELS))
        print(f"   {task:15s} (chance {1 / len(cls):.0%})    " + "".join(f"{c:>16s}" for c in row))

    for op in others:
        so = A.Session(op)
        for tr in so.trials:
            tr["onset"], _ = A.find_onset(so, tr)
        Xo, yo = feats(so, None, "A")
        Xa, ya = F["A"]
        z = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-6)
        print(f"\n   cross-session vs {so.name} ({so.mode}, {so.rate:.0f} pkt/s), gestures + none, standardized:")
        for (Xtr, ytr, ntr), (Xte, yte, nte) in (((Xo, yo, so.name), (Xa, ya, sa.name)),
                                                 ((Xa, ya, sa.name), (Xo, yo, so.name))):
            mtr, mte = np.isin(ytr, sa.classes), np.isin(yte, sa.classes)
            accs = [(mk().fit(z(Xtr)[mtr], ytr[mtr]).predict(z(Xte)[mte]) == yte[mte]).mean()
                    for mk in A.MODELS.values()]
            print(f"   {ntr} -> {nte}: {cell(accs)}")
    print("\n(cells: logreg / kNN-3 / forest)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
