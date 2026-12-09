"""The cnn_transfer CNN and gradient boosting on recordings from new people (data/<person>/).

    python tools/experiments/new_people.py prepare               build every cache (parallel; once)
    python tools/experiments/new_people.py base   --seeds 3 4 5  models trained on jack only, tested on the new people
    python tools/experiments/new_people.py groups --seeds 3 4 5  leave one new person out (train: jack + the others)
    python tools/experiments/new_people.py jack   --seeds 3 4 5  each jack rig session held out, new people added
    python tools/experiments/new_people.py report <mode>         print a saved result again

The network trains on the GPU when there is one; augmentation stays on the CPU, so run one job
per CPU core.

Session choice (the new people's sessions are 20 MHz, music-v2, 18 gestures + 6 stay-still each):
  - drop a session if the live detector finds < 90% of its swipes / swipe+backs, or its median
    gesture motion is < 1.3x the quiet level (the gestures barely disturbed the channel);
  - drop single trials whose packet rate fell below 50/s or that have a gap > 0.5 s;
  - drop Aqila's palm trials (DROP_LABELS): her palms barely move the channel (~1.1x quiet), the
    live detector finds 4 of 84, and those few would teach the network a palm that isn't one.
20 MHz is fine: the inputs are built from subcarrier groups, whatever their count (52 vs 114).

Results (2026-12-07; seeds 3-5, ensemble = mean of the 3 nets; f = "other" movements that fired):
  base   (jack only -> new people)  boosting 215/348 (61.8%, f124)  CNN 240.7 (69.2%)  ensemble 245 (70.4%, f39)
  groups (leave one person out)     boosting 196/348 (56.3%, f105)  CNN 242.3 (69.6%)  ensemble 253 (72.7%, f45)
Aqila's palms are almost never detected (4 / 90 trials: palm motion only ~1.1x), so her sessions
add swipes but nearly no palms. (These numbers came from a scratch version whose training jitter was
seeded from Python's randomized string hash; this file seeds it stably, so reruns differ a little.)
"""

import argparse
import csv
import glob
import json
import multiprocessing
import os
import pickle
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import cnn_transfer as T  # noqa: E402
import seg_models as S    # noqa: E402

DATA = os.path.join(S.ROOT, "data")
PEOPLE = ["aqila", "samantha"]
OUT = os.path.join(S.ROOT, "models")                # results (gitignored, like the caches)
NEW_W = 1.0               # sampling weight of the new sessions (jack's rig sessions = 1, old = 0.5)
MIN_FOUND, MIN_MOT, MIN_RATE, MAX_GAP = 0.9, 1.3, 50, 0.5
CACHE = S.CACHE           # where quality() caches; experiments that change the segmenter point it elsewhere
FIXED_KEYS = None         # set of session names: keep exactly these instead of applying the rule
DROP_LABELS = {"aqila": {"palm"}}   # gesture types left out per person (training and scoring)


def pool(jobs):
    """Worker processes; 'spawn' so each one can open the GPU on its own (fork + CUDA breaks)."""
    return ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn"))


# ------------------------------------------------------------------ sessions and their quality
def new_sessions():
    out = []
    for who in PEOPLE:
        for p in sorted(glob.glob(os.path.join(DATA, who, "*"))):
            m = os.path.join(p, "meta.json")
            if not (os.path.exists(m) and os.path.exists(os.path.join(p, "trials.csv"))):
                continue
            meta = json.load(open(m))
            if meta.get("packets") and meta.get("gesture_set") not in (None, "background"):
                out.append(p)
    return out


def quality(path):
    """Per-trial packet rate, longest gap, motion (90th pct, x quiet) and whether the live detector
    found the gesture, plus the session's CNN windows (cnn_transfer.build). Cached per session."""
    cp = os.path.join(CACHE, f"newpeople_{S.name(path)}_q{S.G.QUIET_END}_v1.pkl")
    if os.path.exists(cp):
        with open(cp, "rb") as f:
            return pickle.load(f)
    s = S.A.Session(path)
    ta = s.t + s.t0
    trials = [t for t in csv.DictReader(open(os.path.join(path, "trials.csv"))) if t["status"] == "ok"]
    segs = S.segments(path)
    Sg = S.session_grid(path)
    g = np.arange(len(Sg["mot"])) / S.FS + float(Sg["g0"])
    rows = []
    for tr in trials:
        a, b = float(tr["go_start"]), float(tr["go_end"]) + 0.5
        tt = ta[(ta >= a) & (ta <= b)]
        k = (g >= a) & (g <= b)
        mine = [d for d in segs if d.get("trial") and int(d["trial"]["trial"]) == int(tr["trial"])]
        rows.append(dict(trial=int(tr["trial"]), label=tr["label"], rate=len(tt) / (b - a),
                         maxgap=float(np.max(np.diff(np.r_[a, tt, b]))),
                         mot=float(np.percentile(Sg["mot"][k], 90)) if k.any() else np.nan,
                         hit=any(d["y"] is not None and d["c"] < 3 for d in mine)))
    rng = np.random.default_rng(zlib.crc32(S.name(path).encode()))
    out = dict(trials=rows, nsub=int(s.amp.shape[1]), train=T.build(path, True, rng), test=T.build(path, False, rng))
    os.makedirs(CACHE, exist_ok=True)
    with open(cp, "wb") as f:
        pickle.dump(out, f)
    return out


def bad_trials(who, q):
    """Trial numbers left out of a session: packet dropouts, and DROP_LABELS for this person."""
    return {t["trial"] for t in q["trials"]
            if t["rate"] < MIN_RATE or t["maxgap"] > MAX_GAP or t["label"] in DROP_LABELS.get(who, ())}


def selected(verbose=False):
    """({person: [session keys]}, {key: (train, test)}) after the session and trial rules above."""
    groups, data = {who: [] for who in PEOPLE}, {}
    for p in new_sessions():
        who, key = os.path.basename(os.path.dirname(p)), S.name(p)
        q = quality(p)
        bad = bad_trials(who, q)
        found = np.mean([t["hit"] for t in q["trials"] if t["label"] in ("swipe", "swipe_back")])
        mot = np.median([t["mot"] for t in q["trials"] if t["label"] != "none"])
        keep = found >= MIN_FOUND and mot >= MIN_MOT if FIXED_KEYS is None else key in FIXED_KEYS
        if verbose:
            print(f"  {who:9s} {key:34s} {q['nsub']:3d} subcarriers  swipes found {found:4.0%}  "
                  f"motion {mot:4.2f}x  trials left out {len(bad)}  -> {'keep' if keep else 'drop'}")
        if not keep:
            continue

        def filt(t):
            W, F, y, ids, segs = t
            m = np.array([not (segs[j]["trial"] and int(segs[j]["trial"]["trial"]) in bad) for j in ids], bool)
            return W[m], F[m], y[m], ids[m], segs
        groups[who].append(key)
        data[key] = (filt(q["train"]), filt(q["test"]))
    return groups, data


def _warm(path):
    t0 = time.time()
    if any(os.path.dirname(path) == os.path.join(DATA, who) for who in PEOPLE):
        quality(path)
    else:
        T._session(path)                                # segments + grids for jack's sessions
    return S.name(path), time.time() - t0


def prepare(jobs):
    """Fill models/cache: every session's segments and grids in parallel, then the window sets."""
    paths = [os.path.join(T.D, n) for n in T.ALL + T.OLD] + new_sessions()
    t0 = time.time()
    with pool(jobs) as ex:
        for n, dt in ex.map(_warm, paths):
            print(f"  {n}: {dt:.0f} s (elapsed {time.time() - t0:.0f} s)", flush=True)
    T.current_data()
    T.old_data()
    groups, data = selected(verbose=True)
    print({g: len(v) for g, v in groups.items()}, "new training windows", sum(len(d[0][2]) for d in data.values()))


# ------------------------------------------------------------------ training
def cat(parts):
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(3))


def windows():
    """(training sets, test sets) of every jack rig session and every kept new session."""
    cur, (_, new) = T.current_data(), selected()
    return ({**{k: cur[k][0] for k in cur}, **{k: new[k][0] for k in new}},
            {**{k: cur[k][1] for k in cur}, **{k: new[k][1] for k in new}})


def fit_eval(args):
    """Train one CNN on main_keys (+ the old sessions at PRE_W, + extra_keys at NEW_W) and return
    its probabilities on each test session."""
    main_keys, extra_keys, tests, seed, threads = args
    import torch
    torch.set_num_threads(threads)
    old = T.old_data()
    tr, te = windows()
    W, F, y = cat([tr[k] for k in main_keys])
    Wp, Fp, yp = cat([old[k] for k in T.OLD] + [tr[k] for k in extra_keys])
    wp = np.concatenate([np.full(len(old[k][2]), T.PRE_W) for k in T.OLD] +
                        [np.full(len(tr[k][2]), NEW_W) for k in extra_keys])
    t0 = time.time()
    predict = T.fit(W, F, y, Wp, Fp, yp, seed, wp)
    return seed, {k: predict(te[k][0], te[k][1]) for k in tests}, time.time() - t0, str(T.device())


def hgb(train_keys, tests):
    tr, te = windows()
    F = np.concatenate([tr[k][1] for k in train_keys])
    y = np.concatenate([tr[k][2] for k in train_keys])
    m = S.fit_hgb(F[:, :-1], y)
    return {k: m(te[k][1][:, :-1]) for k in tests}


def folds(mode):
    """[(name, main training keys, extra training keys, test keys)]"""
    groups, _ = selected()
    newkeys = [k for g in groups for k in groups[g]]
    if mode == "base":
        return [("all new", T.ALL, [], newkeys)]
    if mode == "groups":
        return [(g, T.ALL, [k for h in groups if h != g for k in groups[h]], groups[g]) for g in groups]
    return [(h, [k for k in T.ALL if k != h], newkeys, [h]) for h in T.ALL]


def run(mode, seeds, jobs, threads):
    fl = folds(mode)
    todo = [(main, extra, tests, s, threads) for name, main, extra, tests in fl for s in seeds]
    P, t0 = {}, time.time()
    with pool(jobs) as ex:
        for j, (s, p, dt, dev) in enumerate(ex.map(fit_eval, todo)):
            name = fl[j // len(seeds)][0]
            P[name, s] = p
            print(f"  fold {name} seed {s}: {dt:.0f} s on {dev} (elapsed {time.time() - t0:.0f} s)", flush=True)
    out = {"folds": fl, "P": P, "seeds": seeds, "hgb": {name: hgb(main + extra, tests) for name, main, extra, tests in fl}}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"new_people_{mode}.pkl"), "wb") as f:
        pickle.dump(out, f)
    report(mode)


def score(P, keys, te):
    t = np.zeros(4, int)
    for k in keys:
        Wt, Ft, yt, idt, segs = te[k]
        t += np.array(S.evaluate(P[k], yt, idt, segs)[:4])
    return t


def report(mode):
    with open(os.path.join(OUT, f"new_people_{mode}.pkl"), "rb") as f:
        r = pickle.load(f)
    groups, _ = selected()
    _, te = windows()
    seeds, sets = r["seeds"], {}
    for name, main, extra, tests in r["folds"]:
        if mode == "jack":
            sets.setdefault(next(k for k, v in T.HOLD.items() if name in v), []).append((name, tests))
        elif mode == "base":
            for g, keys in groups.items():
                sets.setdefault(g, []).append((name, keys))
        else:
            sets.setdefault(name, []).append((name, tests))
    print(f"\n{mode}: gestures right (p >= 0.5), f = other movements that fired")
    print(f"{'test set':14s} {'boosting':>15s} {'CNN mean':>9s} {'CNN ensemble':>16s}")
    tot = np.zeros((3, 4))
    for g, items in sets.items():
        hb = sum(score(r["hgb"][f], keys, te) for f, keys in items)
        per = [sum(score({k: r["P"][f, s][k] for k in keys}, keys, te) for f, keys in items) for s in seeds]
        en = sum(score({k: np.mean([r["P"][f, s][k] for s in seeds], 0) for k in keys}, keys, te) for f, keys in items)
        mean = np.mean([p[0] for p in per])
        print(f"{g:14s} {hb[0]:5d}/{hb[1]:<4d} f{hb[2]:<4d} {mean:7.1f}  {en[0]:5d}/{en[1]:<4d} f{en[2]:<4d} (other {hb[3]})")
        tot += np.array([hb, [mean, per[0][1], np.mean([p[2] for p in per]), per[0][3]], en])
    print(f"{'total':14s} {tot[0, 0]:5.0f}/{tot[0, 1]:<4.0f} f{tot[0, 2]:<4.0f} {tot[1, 0]:7.1f}  "
          f"{tot[2, 0]:5.0f}/{tot[2, 1]:<4.0f} f{tot[2, 2]:<4.0f} (other {tot[0, 3]:.0f})")
    print(f"{'':14s} {tot[0, 0] / tot[0, 1]:14.1%}  {tot[1, 0] / tot[1, 1]:8.1%}  {tot[2, 0] / tot[2, 1]:15.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "base", "groups", "jack", "report"])
    ap.add_argument("what", nargs="?", help="for report: base | groups | jack")
    ap.add_argument("--seeds", nargs="*", type=int, default=[3, 4, 5])
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    if a.mode == "prepare":
        prepare(a.jobs)
    elif a.mode == "report":
        report(a.what)
    else:
        run(a.mode, a.seeds, a.jobs, a.threads)


if __name__ == "__main__":
    main()
