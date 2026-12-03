"""Is per-session feature rescaling still worth it when done causally (as it would run live)?

    python tools/experiments/causal_norm.py S1 S2 ... [--extra OLD ...]

Classifies every movement the live detector found in each held-out session with gradient
boosting on the live handcrafted features, rescaled three ways:
  none     raw features
  session  z-scored with the whole held-out session's statistics (needs the future)
  causal   z-scored with the statistics of the movements seen SO FAR in the session, blended
           with the training sessions' statistics while few have been seen (prior weight K)
           - what a live detector can actually do, no calibration step needed
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import gesture_live as G  # noqa: E402
import seg_models as M  # noqa: E402

K = 10


def feats(segs):
    return np.stack([d["x_quiet"] for d in segs]), np.array([d["c"] for d in segs])


def causal(F, mu0, var0, k=K):
    out = np.empty_like(F)
    s1, s2 = np.zeros(F.shape[1]), np.zeros(F.shape[1])
    for i, f in enumerate(F):
        mu = (s1 + k * mu0) / (i + k)
        var = (s2 + k * (var0 + mu0 ** 2)) / (i + k) - mu ** 2
        out[i] = (f - mu) / np.sqrt(np.maximum(var, 1e-9))
        s1 += f
        s2 += f ** 2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    allp = list(a.sessions) + list(a.extra)
    segs = {p: M.segments(p) for p in allp}
    data = {p: feats(segs[p]) for p in allp}
    res = {m: [0, 0, 0, 0] for m in ("none", "session", "causal")}
    for p in a.sessions:
        Ft, yt = data[p]
        tr = [q for q in allp if q != p]
        for mode in res:
            if mode == "none":
                Xtr = np.concatenate([data[q][0] for q in tr])
                Xte = Ft
            elif mode == "session":
                Xtr = np.concatenate([(data[q][0] - data[q][0].mean(0)) / (data[q][0].std(0) + 1e-9) for q in tr])
                Xte = (Ft - Ft.mean(0)) / (Ft.std(0) + 1e-9)
            else:
                allF = np.concatenate([data[q][0] for q in tr])
                mu0, var0 = allF.mean(0), allF.var(0)
                Xtr = np.concatenate([causal(data[q][0], mu0, var0) for q in tr])
                Xte = causal(Ft, mu0, var0)
            ytr = np.concatenate([data[q][1] for q in tr])
            P = M.fit_hgb(Xtr, ytr)(Xte)
            c, n, f, no, _ = M.evaluate(P, yt, np.arange(len(yt)), segs[p])
            r = res[mode]
            r[0] += c; r[1] += n; r[2] += f; r[3] += no
        print(M.name(p), {m: f"{r[0]}/{r[1]}" for m, r in res.items()}, flush=True)
    print(f"\n{'rescaling':10s} {'gestures right':>15s} {'other fired':>12s}")
    for m, (c, n, f, no) in res.items():
        print(f"{m:10s} {c:4d}/{n:<4d} {c / n:5.0%} {f:4d}/{no:<4d} {f / no:5.0%}")


if __name__ == "__main__":
    main()
