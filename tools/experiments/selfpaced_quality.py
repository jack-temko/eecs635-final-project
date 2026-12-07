"""Are self-paced gestures (do it, then press 1/2/3) as good as prompted, timed trials?

    python tools/experiments/selfpaced_quality.py

1. Labels: for each key press, the movements the live segmenter found in the 6 s before it.
2. Signal: length and RSSI dip count of self-paced vs prompted gestures, per class.
3. Training value: gradient boosting on the live features, tested on held-out sessions'
   prompted gestures, trained on N prompted vs N self-paced examples from the other
   sessions (same N, several random draws), and prompted + self-paced vs prompted only.
"""

import collections
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))
import gesture_live as G  # noqa: E402
import seg_models as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
SESS = ["20261203_015328_apartment", "20261203_020558_apartment", "20261203_021419_apartment",
        "20261203_022129_apartment", "20261203_030714_apartment", "20261203_095659_eaton-classroom",
        "20261203_100811_eaton-classroom"]
KEY = {"swipe": 0, "swipe_back": 1, "palm": 2, "palm_in": 2}
LOOK_BACK = 6.0


def selfpaced(path):
    """(press time, class, matched segment or None, number of candidate segments, gap s)."""
    segs = [d for d in G.cached_segments(path) if d["rec_label"] == "selfpaced"]
    out = []
    presses = [(float(r["host_time"]), r["gesture"]) for r in csv.DictReader(open(os.path.join(path, "events.csv")))
               if r["gesture"] in KEY]
    prev = -np.inf
    for t, g in presses:
        c = [d for d in segs if prev < d["end"] <= t + 0.3 and d["end"] >= t - LOOK_BACK]
        best = max(c, key=lambda d: d["end"]) if c else None
        out.append((t, KEY[g], best, len(c), (t - best["end"]) if best else None))
        prev = t
    return out


def main():
    print("=== 1. Labels: movements found in the 6 s before each key press")
    counts = collections.Counter()
    gaps, sp = [], {}
    for s in SESS:
        p = os.path.join(ROOT, "data", "jack", s)
        sp[s] = selfpaced(p)
        for _, _, d, n, gap in sp[s]:
            counts[min(n, 3)] += 1
            if gap is not None:
                gaps.append(gap)
    tot = sum(counts.values())
    print(f"  {tot} key presses: no movement {counts[0]}, exactly one {counts[1]}, two {counts[2]}, three+ {counts[3]}")
    print(f"  press came {np.median(gaps):.1f} s after the movement ended (median; 90% within {np.percentile(gaps, 90):.1f} s)")

    print("\n=== 2. Signal: self-paced vs prompted (median length s / most common dip count, per class)")
    pr = {s: [d for d in M.segments(os.path.join(ROOT, "data", "jack", s)) if d["c"] < 3 and d["trial"]] for s in SESS}
    for c, nm in enumerate(["swipe", "swipe_back", "palm"]):
        a = [d for s in SESS for d in pr[s] if d["c"] == c]
        b = [x[2] for s in SESS for x in sp[s] if x[1] == c and x[2] is not None]
        da = [d["end"] - d["start"] for d in a]
        db = [d["end"] - d["start"] for d in b]
        ka = collections.Counter(int(d["x_quiet"][-11]) for d in a).most_common(2)   # dips at 0.2 prominence
        kb = collections.Counter(int(d["x_quiet"][-11]) for d in b).most_common(2)
        print(f"  {nm:10s} prompted n={len(a):3d} {np.median(da):.1f} s dips {ka}   self-paced n={len(b):3d} "
              f"{np.median(db):.1f} s dips {kb}")

    print("\n=== 3. Training value (gradient boosting on live features; test = held-out session's prompted gestures)")
    allseg = {s: M.segments(os.path.join(ROOT, "data", "jack", s)) for s in SESS}
    spX = {s: [(x[2]["x_quiet"], x[1]) for x in sp[s] if x[2] is not None] for s in SESS}
    res = collections.defaultdict(list)
    rng = np.random.default_rng(0)
    for s in SESS:
        te = [d for d in allseg[s] if d["c"] < 3 and d["trial"]]
        Xt, yt = np.stack([d["x_quiet"] for d in te]), np.array([d["c"] for d in te])
        others = [q for q in SESS if q != s]
        P = [(d["x_quiet"], d["c"]) for q in others for d in allseg[q] if d["c"] < 3 and d["trial"]]
        S = [v for q in others for v in spX[q]]
        neg = [(d["x_quiet"], 3) for q in others for d in allseg[q] if d["c"] == 3]       # same "other" set for all
        n = len(S)

        def fit_score(pos, key):
            X = np.stack([x for x, _ in pos + neg])
            y = np.array([c for _, c in pos + neg])
            m = G.make_model("hgb").fit(X, y)
            res[key].append(np.mean(m.predict(Xt) == yt))

        for draw in range(5):
            fit_score([P[i] for i in rng.choice(len(P), n, replace=False)], f"{n} prompted (random)")
        fit_score(S, f"{n} self-paced")
        fit_score(P, "all prompted")
        fit_score(P + S, "all prompted + self-paced")
    for k, v in res.items():
        print(f"  {k:30s} {np.mean(v):.1%}")

    print("\n=== 4. Same, but tested on the held-out session's SELF-PACED gestures (how you gesture for real)")
    res = collections.defaultdict(lambda: [0, 0])
    for s in SESS:
        if not spX[s]:
            continue
        Xt, yt = np.stack([x for x, _ in spX[s]]), np.array([c for _, c in spX[s]])
        others = [q for q in SESS if q != s]
        P = [(d["x_quiet"], d["c"]) for q in others for d in allseg[q] if d["c"] < 3 and d["trial"]]
        S = [v for q in others for v in spX[q]]
        neg = [(d["x_quiet"], 3) for q in others for d in allseg[q] if d["c"] == 3]
        for key, pos in (("prompted only", P), ("self-paced only", S), ("prompted + self-paced", P + S)):
            X = np.stack([x for x, _ in pos + neg])
            y = np.array([c for _, c in pos + neg])
            m = G.make_model("hgb").fit(X, y)
            res[key][0] += int(np.sum(m.predict(Xt) == yt))
            res[key][1] += len(yt)
    for k, (a, n) in res.items():
        print(f"  {k:30s} {a}/{n} {a / n:.1%}")


def n_label(n):
    return "~110"


if __name__ == "__main__":
    main()
