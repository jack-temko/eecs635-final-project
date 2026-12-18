"""Held-out evaluation numbers for the report figures -> report/assets/eval.json

Reads the saved pre-chip training runs (models/prechip_runs_v2.pkl, written by
tools/experiments/prechip.py) and recomputes, for the deployed recipe ("base", seeds 3 + 4,
float): the pooled confusion matrix and a fine sweep of the confidence cutoff. The numbers
match models/prechip_results.txt at the cutoffs listed there.

    python report/prep_eval.py
"""
import json
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "models", "prechip_runs_v2.pkl")
CLASSES = ["swipe", "swipe_back", "palm", "other"]
FOLDS = {   # person-day -> its self-paced sessions, as in tools/experiments/prechip.py
    "jack 12-08": ["20261208_202753_spar-study-room", "20261208_204053_spar-study-room"],
    "jack 12-09": ["20261209_145821_anshutz-library-study-room", "20261209_150517_anshutz-library-study-room",
                   "20261209_154233_anshutz-library-study-room", "20261209_155350_anshutz-library-study-room",
                   "20261209_160346_anshutz-library-study-room", "20261209_161352_anshutz-library-study-room",
                   "20261209_162138_anshutz-library-study-room", "20261209_163209_anshutz-library-study-room",
                   "20261209_164011_anshutz-library-study-room", "20261209_165015_anshutz-library-study-room"],
    "samantha 12-09": ["20261209_151218_anshutz-library-study-room", "20261209_153212_anshutz-library-study-room"],
    "aqila 12-07": ["20261207_174316_home40"],
    "aqila 12-09": ["20261209_154248_study-room"],
    "meg 12-09": ["20261209_202427_leep-study-room", "20261209_203438_leep-study-room"],
}
GROUPS = {"A": ["jack 12-09", "aqila 12-07"], "B": ["samantha 12-09", "jack 12-08"], "C": ["meg 12-09", "aqila 12-09"]}
SEEDS = (3, 4)


def ens(runs, variant, fold, mode):
    g = next(k for k, v in GROUPS.items() if fold in v)
    ys, ps = [], []
    for n in FOLDS[fold]:
        ps.append(np.mean([runs[variant, g, s][n][mode] for s in SEEDS], 0))
        ys.append(runs[variant, g, SEEDS[0]][n]["y"])
    return np.concatenate(ys), np.concatenate(ps)


def main():
    runs = pickle.load(open(RUNS, "rb"))
    out = {"per_day": {}}
    for variant, mode, key in (("base", "float", "float"), ("base", "int8", "int8"), ("avg", "int8", "avg_int8")):
        out["per_day"][key] = {f: float(np.mean(ens(runs, variant, f, mode)[1].argmax(1) == ens(runs, variant, f, mode)[0]))
                               for f in FOLDS}
    Y, P = zip(*[ens(runs, "base", f, "float") for f in FOLDS])
    Y, P = np.concatenate(Y), np.concatenate(P)
    k, conf = P.argmax(1), P.max(1)
    m = np.zeros((4, 4), int)
    np.add.at(m, (Y, k), 1)
    out["classes"] = CLASSES
    out["confusion"] = m.tolist()
    out["n"] = int(len(Y))
    cuts = np.round(np.arange(0.30, 0.991, 0.01), 2)
    sweep = []
    for c in cuts:
        acted = (k != 3) & (conf >= c)
        sweep.append(dict(cutoff=float(c), right=float(np.mean(acted & (k == Y))),
                          wrong=float(np.mean(acted & (k != Y))), none=float(np.mean(~acted))))
    out["cutoff"] = sweep
    for c in (0.5, 0.6):
        r = next(x for x in sweep if abs(x["cutoff"] - c) < 1e-6)
        print(f"cutoff {c}: right {r['right']:.1%} wrong {r['wrong']:.1%} none {r['none']:.1%}")
    print("confusion", m.tolist())
    json.dump(out, open(os.path.join(HERE, "assets", "eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
