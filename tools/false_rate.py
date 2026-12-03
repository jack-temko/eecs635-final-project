"""False triggers per hour of the live detector on background recordings (no gestures).

    python tools/false_rate.py data/jack/<background chunk> [...] [--model models/gesture_logreg.pkl]

Replays each recording through the live segmenter + model exactly as `gesture_live.py live`
would run, and counts the actions it would have fired. Moments marked with M during the
recording (events.csv "mark") are listed so accidental gesture-like movements can be excused.
"""

import argparse
import collections
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import csi_format  # noqa: E402
import gesture_live as G  # noqa: E402


def hours(path):
    t0 = t1 = None
    with csi_format.open_csv(os.path.join(path, "csi.csv")) as f:
        for r in csv.DictReader(f):
            try:
                t = float(r["host_time"])
            except ValueError:
                continue
            t0 = t if t0 is None else t0
            t1 = t
    return (t1 - t0) / 3600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--model", default=G.DEFAULT_MODEL)
    a = ap.parse_args()
    b = G.load_bundle(a.model)
    model, conf, mode = b["model"], b.get("min_conf", G.MIN_CONF), b.get("mode", "segment")
    tot_h, tot_f = 0.0, collections.Counter()
    for p in a.sessions:
        segs = G.cached_segments(p)
        h = hours(p)
        fires = []
        for d in segs:
            x = G.feat(d, mode)
            pr = model.predict_proba(x[None])[0]
            k = int(np.argmax(pr))
            lab = model.classes_[k]
            if lab in G.ACTIONS and pr[k] >= conf:
                fires.append((d["start"], lab, pr[k]))
        marks = []
        ev = os.path.join(p, "events.csv")
        if os.path.exists(ev):
            marks = [float(r["host_time"]) for r in csv.DictReader(open(ev)) if r["gesture"] == "mark"]
        c = collections.Counter(l for _, l, _ in fires)
        tot_h += h
        tot_f.update(c)
        print(f"{G.session_name(p)}: {h * 60:.0f} min, {len(segs)} movements, {len(fires)} actions fired "
              f"({len(fires) / h:.1f}/hour) {dict(c)}" + (f", {len(marks)} marked moments" if marks else ""))
    n = sum(tot_f.values())
    print(f"\nTOTAL {tot_h:.2f} h: {n} false actions = {n / max(tot_h, 1e-9):.1f} per hour {dict(tot_f)}")


if __name__ == "__main__":
    main()
