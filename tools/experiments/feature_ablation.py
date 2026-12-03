"""Which handcrafted feature groups help gradient boosting on live-detector movements?

    python tools/experiments/feature_ablation.py S1 S2 ... [--extra OLD ...]

Feature groups per movement (window: 0.5 s before start .. 0.5 s after end):
  live    the live detector's features (x_quiet: segment shape, steady-state change, RSSI drop)
  phase   phase-motion (how fast the sanitized phase turns): profile over 10 time slices,
          8 band means, max, and its timing (time of peak / duration)
  shape   amplitude-change profile in the variable window: 10 slices, 8 bands,
          number of separate motion bursts, longest quiet gap, duration
Each combination is scored leave-one-session-out with no rescaling and with causal rescaling.
"""

import argparse
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import analyze_session as A  # noqa: E402
import causal_norm as C  # noqa: E402
import seg_models as M  # noqa: E402


def window(S, key, g0, start, end):
    a, b = start - 0.5, max(end + 0.5, start + 1.0)
    i, j = int((a - g0) * M.FS), int((b - g0) * M.FS)
    i = max(i, 0)
    return S[key][i:max(j, i + 5)]


def extra_features(S, d):
    g0 = float(S["g0"])
    ph = window(S, "ph", g0, d["start"], d["end"])
    amp = window(S, "amp", g0, d["start"], d["end"])
    mot = window(S, "mot", g0, d["start"], d["end"])
    pm = ph.mean(1)
    phase = np.r_[A.resample(pm[:, None], 10).ravel(), [ph[:, g].mean() for g in np.array_split(np.arange(16), 8)],
                  pm.max(), np.argmax(pm) / max(len(pm), 1)]
    dev = np.abs(amp - amp[:3].mean(0))
    active = mot > 1.6
    edges = np.diff(active.astype(int))
    on = np.flatnonzero(active)
    gaps = np.diff(on) if on.size > 1 else np.array([0])
    shape = np.r_[A.resample(dev.mean(1)[:, None], 10).ravel(), [dev[:, g].mean() for g in np.array_split(np.arange(16), 8)],
                  (edges == 1).sum(), gaps.max() / M.FS, d["end"] - d["start"]]
    return phase, shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    allp = list(a.sessions) + list(a.extra)
    groups = {}
    for p in allp:
        segs = M.segments(p)
        S = M.session_grid(p)
        ex = [extra_features(S, d) for d in segs]
        groups[p] = dict(live=np.stack([d["x_quiet"] for d in segs]), phase=np.stack([e[0] for e in ex]),
                         shape=np.stack([e[1] for e in ex]), y=np.array([d["c"] for d in segs]), segs=segs)
    names = ["live", "phase", "shape"]
    combos = [c for r in (1, 2, 3) for c in itertools.combinations(names, r)]
    print(f"{'features':20s} {'rescale':8s} {'gestures right':>15s} {'other fired':>12s}")
    for combo in combos:
        for mode in ("none", "causal"):
            tot = [0, 0, 0, 0]
            for p in a.sessions:
                X = {q: np.concatenate([groups[q][g] for g in combo], 1) for q in allp}
                tr = [q for q in allp if q != p]
                if mode == "causal":
                    allF = np.concatenate([X[q] for q in tr])
                    mu0, var0 = allF.mean(0), allF.var(0)
                    Xtr = np.concatenate([C.causal(X[q], mu0, var0) for q in tr])
                    Xte = C.causal(X[p], mu0, var0)
                else:
                    Xtr, Xte = np.concatenate([X[q] for q in tr]), X[p]
                ytr = np.concatenate([groups[q]["y"] for q in tr])
                P = M.fit_hgb(Xtr, ytr)(Xte)
                r = M.evaluate(P, groups[p]["y"], np.arange(len(groups[p]["y"])), groups[p]["segs"])
                for i in range(4):
                    tot[i] += r[i]
            c, n, f, no = tot
            print(f"{'+'.join(combo):20s} {mode:8s} {c:4d}/{n:<4d} {c / n:5.0%} {f:4d}/{no:<4d} {f / no:5.0%}", flush=True)


if __name__ == "__main__":
    main()
