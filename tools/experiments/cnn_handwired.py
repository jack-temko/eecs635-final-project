"""Hand-written weights added to the trained GRU CNN (no retraining).

Reading the trained nets (tools/experiments/cnn_weights.py) showed they barely use the RSSI input:
zeroing it costs 2 of 62 gestures, and no first-layer filter looks like a dip detector. But
the pass count IS in that input: counting RSSI dips the way gradient boosting's dip features
do separates swipe (2 dips) from swipe+back (3+) ~90% on the test windows. So this module
counts dips with fixed, hand-chosen weights made only of standard layers, and uses the count
to re-split the net's swipe-vs-swipe+back probability (palm / other untouched):

  1. smooth   Conv1d(1,1,9) with Savitzky-Golay weights on -RSSI (dip -> bump)
  2. peaks    y == MaxPool1d(2D+1, stride 1)(y): local maxima at least D steps apart
  3. promin.  scipy-exact prominence from a stack of max/min pools, one per reach
  4. keep     peaks with prominence >= Q x (max(y) - min(y)) of the window
  5. count    sum over time -> n
  6. gate     swipe / swipe+back logits shifted by -/+ A (n - 2.5); their total probability
              is kept, so palm and "other" decisions can't change.
Q = 0.2 and D = 0.3 s come from gradient boosting's dip features (fixed before this test).

    python tools/experiments/cnn_handwired.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import cnn_inspect as I  # noqa: E402
import seg_models as M  # noqa: E402


def dip_count(W, q=0.2, d=12, r=None):
    """Fixed-weight dip counter on the RSSI channel; W: (n, 160, 18) -> (n,) counts."""
    import torch
    import torch.nn.functional as F
    from scipy.signal import savgol_coeffs
    x = -torch.tensor(W[:, :, 17])[:, None, :]
    # layer 1 weights: the Savitzky-Golay smoother (window 9, quadratic) is just a 9-tap conv
    k = torch.tensor(savgol_coeffs(9, 2)[None, None], dtype=torch.float32)
    y = F.conv1d(F.pad(x, (4, 4), mode="replicate"), k)
    peak = y == F.max_pool1d(y, 2 * d + 1, 1, d)                               # layer 2
    # a peak must rise on both sides (the window edges are never peaks, as in scipy)
    rise = F.conv1d(y, torch.tensor([[[-1.0, 1.0, 0.0]]]), padding=1) > 0      # y[i] > y[i-1]
    fall = F.conv1d(y, torch.tensor([[[0.0, 1.0, -1.0]]]), padding=1) > 0      # y[i] > y[i+1]
    peak = peak & rise & fall
    peak[:, :, 0] = peak[:, :, -1] = False
    # layer 3, prominence as scipy defines it: on each side, the lowest point before the signal
    # climbs above the peak. One max-pool + min-pool pair per reach R = 1..n: a reach is
    # allowed while nothing in it is higher than the peak; the base is the min of the widest one.
    n = y.shape[2]
    big = 1e9
    base = []
    for side in ("left", "right"):
        b = torch.full_like(y, -big)
        for R in range(1, n if r is None else r + 1):
            pad = (R, 0) if side == "left" else (0, R)
            hi = F.max_pool1d(F.pad(y, pad, value=-big), R + 1, 1)                 # max over the reach
            lo = -F.max_pool1d(F.pad(-y, pad, value=-big), R + 1, 1)               # min over the reach
            b = torch.where(hi <= y, lo, b)                                         # widest allowed reach wins
        base.append(b)
    prom = y - torch.maximum(base[0], base[1])
    span = y.amax(2, keepdim=True) - y.amin(2, keepdim=True) + 1e-6
    keep = peak & (prom >= q * span)                                           # layer 4
    return keep.sum(2)[:, 0].numpy()                                           # layer 5


def gate(P, n, a):
    """Re-split swipe / swipe+back by the dip count (layer 6); P rows sum to 1."""
    P = P.copy()
    m = P[:, 0] + P[:, 1]
    l0 = np.log(P[:, 0] + 1e-9) - a * (n - 2.5)
    l1 = np.log(P[:, 1] + 1e-9) + a * (n - 2.5)
    e0, e1 = np.exp(l0 - np.maximum(l0, l1)), np.exp(l1 - np.maximum(l0, l1))
    P[:, 0], P[:, 1] = m * e0 / (e0 + e1), m * e1 / (e0 + e1)
    return P


def count_table(n, y, smooth=1.0):
    """Layer 7 weights: log P(dip count | gesture) from TRAINING windows (counts 0..5+), one
    row per gesture class (swipe, swipe+back, palm). A fixed lookup (embedding) layer."""
    T = np.zeros((3, 6))
    for c in range(3):
        T[c] = np.bincount(np.minimum(n[y == c], 5), minlength=6) + smooth
        T[c] = np.log(T[c] / T[c].sum())
    return T


def gate3(P, n, T, a):
    """Add a x log P(count | class) to the three gesture logits; their total probability is
    kept, so the gesture-vs-"other" decision can't change."""
    P = P.copy()
    m = P[:, :3].sum(1)
    L = np.log(P[:, :3] + 1e-9) + a * T[:, np.minimum(n, 5)].T
    E = np.exp(L - L.max(1, keepdims=True))
    P[:, :3] = m[:, None] * E / E.sum(1, keepdims=True)
    return P


def report(name, folds, fn):
    tot = np.zeros(4, int)
    cm = np.zeros((4, 4), int)
    for k, (net, d) in enumerate(folds):
        c, n_, f, no, m = M.evaluate(fn(k, net, d), d["yt"], d["idt"], d["segs"])
        tot += (c, n_, f, no)
        cm += m
    print(f"{name:28s} {tot[0]:4d}/{tot[1]:<4d} {tot[0] / tot[1]:5.0%} {tot[2]:4d}/{tot[3]:<4d}     "
          f"{cm[0, 0]}/{cm[0].sum()}  {cm[1, 1]}/{cm[1].sum()}  {cm[2, 2]}/{cm[2].sum()}")


def main():
    from scipy.signal import find_peaks, savgol_filter
    folds = [I.load(k) for k in range(3)]
    # sanity: the layer version vs scipy's prominence on the same channel
    agree = tot = 0
    for net, d in folds:
        n = dip_count(d["Wt"])
        for w, nk in zip(d["Wt"], n):
            r = savgol_filter(-w[:, 17], 9, 2)
            agree += nk == len(find_peaks(r, prominence=0.2 * np.ptp(r), distance=12)[0])
            tot += 1
    print(f"layer dip count matches scipy on {agree}/{tot} test windows")
    s = np.zeros((2, 6), int)
    for net, d in folds:
        n = dip_count(d["Wt"])
        for c in (0, 1):
            s[c] += np.bincount(np.minimum(n[d["yt"] == c], 5), minlength=6)
    print(f"dip counts 0..5+   swipe {s[0]}   swipe+back {s[1]}")
    print(f"\n{'A':>4s} {'gestures right':>15s} {'other fired':>12s}  swipe/back/palm right")
    for a in (0, 0.5, 1, 2, 4, 8):
        tot = np.zeros(4, int)
        cm = np.zeros((4, 4), int)
        for net, d in folds:
            P = gate(I.probs(net, d), dip_count(d["Wt"]), a)
            c, n_, f, no, m = M.evaluate(P, d["yt"], d["idt"], d["segs"])
            tot += (c, n_, f, no)
            cm += m
        print(f"{a:4g} {tot[0]:4d}/{tot[1]:<4d} {tot[0] / tot[1]:5.0%} {tot[2]:4d}/{tot[3]:<4d}     "
              f"{cm[0, 0]}/{cm[0].sum()}  {cm[1, 1]}/{cm[1].sum()}  {cm[2, 2]}/{cm[2].sum()}")
    print("(A = 0 is the trained net unchanged)")

    print("\n3-way count table (weights from training windows only)")
    print(f"{'':28s} {'gestures right':>15s} {'other fired':>12s}  swipe/back/palm right")
    tabs = [count_table(dip_count(d["Wtr"]), d["ytr"]) for _, d in folds]
    np.set_printoptions(precision=1, suppress=True)
    print("fold 0 table, log P(count 0..5+ | class):\n", tabs[0])
    cnt = [dip_count(d["Wt"]) for _, d in folds]
    for a in (0, 0.5, 1, 2):
        report(f"A = {a:g}", folds, lambda k, net, d, a=a: gate3(I.probs(net, d), cnt[k], tabs[k], a))


if __name__ == "__main__":
    main()
