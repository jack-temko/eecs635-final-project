"""Pipeline fixes for new people: merge split segments, a more sensitive detector, duration scaling.

    python tools/experiments/segment_fixes.py <variant> [--mode groups|jack] [--seeds 3 4 5]
    python tools/experiments/segment_fixes.py table

Variants (everything else = new_people.py / cnn_transfer.py unchanged):
  base       the live detector as is (a movement ends after QUIET_END = 0.6 s of quiet)
  merge09    QUIET_END 0.9 s: pauses up to 0.9 s stay inside one movement (Aqila's swipe+backs
             were cut in two at the turn; 0/22 of those were right)
  merge12    QUIET_END 1.2 s
  thr05      detection threshold's margin above the quiet floor halved (floor + 2 MAD, >= 1.2x
             floor instead of floor + 4 MAD, >= 1.4x): Aqila's palms move the channel ~1.1x
  dur_sess   the network's duration input divided by the session's median movement duration
             (label-free; people gesture at different speeds)
  dur_none   no duration input
The detector is gesture_live.Detector, patched here at run time (gesture_live.py is not changed);
each variant that changes segments gets its own cache folder under models/cache/variants/.
The new people's sessions are fixed to the 24 that new_people.py keeps with the base detector;
Aqila's palm trials are left out of training and scoring (new_people.DROP_LABELS).

Scores: "detected" = the usual score (first movement of each gesture trial right, p >= 0.5;
trials the detector missed are left out); "end to end" counts a missed trial as wrong;
"fired" = movements outside gesture trials (or after the first one) that triggered an action.
"""

import argparse
import csv
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import cnn_transfer as T  # noqa: E402
import gesture_live as G  # noqa: E402
import new_people as NP  # noqa: E402
import seg_models as S  # noqa: E402

BASE = dict(quiet_end=0.6, thr=1.0, dur="raw", keep_palms=False)
VARIANTS = {"base": {}, "merge09": dict(quiet_end=0.9), "merge12": dict(quiet_end=1.2),
            "thr05": dict(thr=0.5), "dur_sess": dict(dur="session"), "dur_none": dict(dur="none"),
            "merge09_dur": dict(quiet_end=0.9, dur="session"), "merge12_dur": dict(quiet_end=1.2, dur="session"),
            "base_palms": dict(keep_palms=True)}                 # control: Aqila's palms not dropped
OUT = os.path.join(S.ROOT, "models", "segment_fixes")
BASE_KEYS = None


class ScaledDetector(G.Detector):
    """The live detector with its threshold's margin above the quiet floor scaled by SCALE."""
    SCALE = 1.0

    def _update_floor(self, now):
        if getattr(self, "_raw_thr", None) is not None and self.floor is not None:
            self.thr = self._raw_thr
        super()._update_floor(now)
        if self.thr is not None and self.floor is not None:
            self._raw_thr = self.thr
            self.thr = self.floor + (self.thr - self.floor) * self.SCALE


def setup(name):
    """Point the detector, the caches and new_people at this variant. Returns its settings."""
    v = {**BASE, **VARIANTS[name]}
    G.QUIET_END = v["quiet_end"]
    if v["thr"] != BASE["thr"]:
        ScaledDetector.SCALE = v["thr"]
        G.Detector = ScaledDetector
    if (v["quiet_end"], v["thr"]) != (BASE["quiet_end"], BASE["thr"]):
        d = os.path.join(S.CACHE, "variants", f"q{v['quiet_end']}_t{v['thr']}")
        G.CACHE = NP.CACHE = d

        def cached(fname, make):
            cp = os.path.join(d, fname)
            if os.path.exists(cp):
                with open(cp, "rb") as f:
                    return pickle.load(f)
            out = make()
            os.makedirs(d, exist_ok=True)
            with open(cp, "wb") as f:
                pickle.dump(out, f)
            return out
        T._cached = cached
    NP.FIXED_KEYS = base_keys()
    if v["keep_palms"]:
        NP.DROP_LABELS = {}
    return v


def base_keys():
    """The new sessions new_people.py keeps with the unchanged detector (cached once)."""
    cp = os.path.join(S.CACHE, "segment_fixes_base_keys.pkl")
    if os.path.exists(cp):
        with open(cp, "rb") as f:
            return pickle.load(f)
    groups, _ = NP.selected()                     # base detector: run before any patching
    keys = {k for g in groups.values() for k in g}
    with open(cp, "wb") as f:
        pickle.dump(keys, f)
    return keys


def paths():
    """{session name: path} for jack's rig + old sessions and the new people's sessions."""
    out = {n: os.path.join(T.D, n) for n in T.ALL + T.OLD}
    out.update({S.name(p): p for p in NP.new_sessions()})
    return out


# ------------------------------------------------------------------ data per variant
def _warm(args):
    name, path = args
    setup(name)
    t0 = time.time()
    if os.path.dirname(path) == T.D:
        T._session(path)
    else:
        NP.quality(path)
    return S.name(path), time.time() - t0


def prepare(name, jobs):
    todo = [(name, p) for p in paths().values()]
    t0 = time.time()
    with NP.pool(jobs) as ex:
        for n, dt in ex.map(_warm, todo):
            if dt > 5:
                print(f"  segmented {n}: {dt:.0f} s (elapsed {time.time() - t0:.0f} s)", flush=True)
    setup(name)
    T.current_data()
    T.old_data()


def scale_duration(t, how):
    """t = (W, F, y, ids, segs): replace the duration column (F[:, -1]) per the variant."""
    W, F, y, ids, segs = t
    F = F.copy()
    if how == "session":
        F[:, -1] /= np.median([d["end"] - d["start"] for d in segs])
    elif how == "none":
        F[:, -1] = 1.0
    return (W, F, y, ids, segs)


def data(v):
    tr, te = NP.windows()
    old = T.old_data()
    tr = {k: scale_duration(t, v["dur"]) for k, t in {**tr, **old}.items()}
    te = {k: scale_duration(t, v["dur"]) for k, t in te.items()}
    return tr, te


def fit_eval(args):
    name, main_keys, extra_keys, tests, seed, threads = args
    import torch
    torch.set_num_threads(threads)
    v = setup(name)
    tr, te = data(v)
    W, F, y = NP.cat([tr[k] for k in main_keys])
    Wp, Fp, yp = NP.cat([tr[k] for k in T.OLD] + [tr[k] for k in extra_keys])
    wp = np.concatenate([np.full(len(tr[k][2]), T.PRE_W) for k in T.OLD] +
                        [np.full(len(tr[k][2]), NP.NEW_W) for k in extra_keys])
    t0 = time.time()
    predict = T.fit(W, F, y, Wp, Fp, yp, seed, wp)
    return seed, {k: predict(te[k][0], te[k][1]) for k in tests}, time.time() - t0


# ------------------------------------------------------------------ scoring
def gesture_trials(key, path):
    """Trial numbers that count: ok gesture trials (new people: minus new_people.bad_trials)."""
    rows = [t for t in csv.DictReader(open(os.path.join(path, "trials.csv")))
            if t["status"] == "ok" and t["label"] in G.TRIAL_TO_FIRST]
    nums = {int(t["trial"]) for t in rows}
    if os.path.dirname(path) != T.D:
        nums -= NP.bad_trials(os.path.basename(os.path.dirname(path)), NP.quality(path))
    return nums


def score(P, keys, te, where):
    """[right, detected, all trials, fired, other movements] summed over the sessions."""
    t = np.zeros(5, int)
    for k in keys:
        Wt, Ft, yt, idt, segs = te[k]
        c, n, f, no, _ = S.evaluate(P[k], yt, idt, segs)
        t += [c, n, len(gesture_trials(k, where[k])), f, no]
    return t


def run(name, mode, seeds, jobs, threads):
    v = setup(name)
    prepare(name, jobs)
    fl = NP.folds(mode)
    todo = [(name, main, extra, tests, s, threads) for _, main, extra, tests in fl for s in seeds]
    P, t0 = {}, time.time()
    with NP.pool(jobs) as ex:
        for j, (s, p, dt) in enumerate(ex.map(fit_eval, todo)):
            P[fl[j // len(seeds)][0], s] = p
            print(f"  {name} fold {fl[j // len(seeds)][0]} seed {s}: {dt:.0f} s (elapsed {time.time() - t0:.0f} s)",
                  flush=True)
    tr, te = data(v)
    where = paths()
    sets = {}
    for fname, main, extra, tests in fl:
        if mode == "jack":
            sets.setdefault(next(g for g, hs in T.HOLD.items() if fname in hs), []).append((fname, main + extra, tests))
        else:
            sets.setdefault(fname, []).append((fname, main + extra, tests))
    res = {}
    for g, items in sets.items():
        hb = cn = en = 0
        for fname, trk, tests in items:
            Ftr = np.concatenate([tr[k][1] for k in trk])
            ytr = np.concatenate([tr[k][2] for k in trk])
            m = S.fit_hgb(Ftr[:, :-1], ytr)
            hb = hb + score({k: m(te[k][1][:, :-1]) for k in tests}, tests, te, where)
            cn = cn + np.mean([score({k: P[fname, s][k] for k in tests}, tests, te, where) for s in seeds], 0)
            en = en + score({k: np.mean([P[fname, s][k] for s in seeds], 0) for k in tests}, tests, te, where)
        res[g] = {"boosting": hb, "CNN mean": cn, "CNN ensemble": en}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{name}_{mode}.pkl"), "wb") as f:
        pickle.dump({"res": res, "P": P, "seeds": seeds}, f)
    table()


def table():
    print(f"\n{'variant':12s} {'mode':6s} {'set':9s} {'model':13s} {'detected':>13s} {'end to end':>14s} {'fired':>10s}")
    for fn in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
        name, mode = fn[:-4].rsplit("_", 1)
        with open(os.path.join(OUT, fn), "rb") as f:
            res = pickle.load(f)["res"]
        tot = {}
        for g, r in list(res.items()) + [("total", None)]:
            for model in ("boosting", "CNN mean", "CNN ensemble"):
                x = r[model] if r else tot[model]
                if r:
                    tot[model] = tot.get(model, 0) + x
                c, n, a, f, no = x
                print(f"{name:12s} {mode:6s} {g:9s} {model:13s} {c:5.0f}/{n:<4.0f}{c / max(n, 1):5.0%}"
                      f" {c:5.0f}/{a:<4.0f}{c / max(a, 1):5.0%} {f:5.0f}/{no:<4.0f}")
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant", choices=list(VARIANTS) + ["table"])
    ap.add_argument("--mode", default="groups", choices=["groups", "jack"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[3, 4, 5])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.variant == "table":
        table()
    else:
        base_keys()
        run(a.variant, a.mode, a.seeds, a.jobs, a.threads)


if __name__ == "__main__":
    main()
