"""Before the CNN moves onto the ESP32-S3: what else raises held-out accuracy, and what int8 costs.

Held-out by person-day: every session of that person on that day is left out of training, and the
model is scored on their self-paced gestures (what live use looks like), as a 3-seed ensemble like
the deployed model. Variants, in the order they run:
  base   the semi-final recipe (GRU pooling, self-paced weight 3); also scored after simulated int8
         quantization, and at several confidence cutoffs
  w6     self-paced weight 6
  drop   half of the training copies cut from a stream with 10-40% of the packets dropped in bursts
  avg    global average pooling instead of the GRU (only conv / ReLU / pool / dense on the chip)
  w10    self-paced weight 10 (only if w6 beat base)
  combo  the best weight with drop (only if both helped)
int8 simulation: BatchNorm folded into the convs, weights int8 per output channel (symmetric),
activations int8 per tensor (asymmetric, ranges from 1500 training windows), GRU hidden state int8
("int8") or int16 ("int8 h16", like TFLite's int8 LSTM); gate math stays float.
Each training run is saved to models/prechip_runs_v2.pkl as it finishes: rerun to continue.

Results, 2026-12-09 (64 sessions; person-days held out two at a time in 3 groups, seeds 3 + 4;
1153 self-paced gestures), self-paced gestures right:
  variant        jack 12-08  jack 12-09  sam 12-09  aqila 12-07  aqila 12-09  meg 12-09   mean  pooled
  base (GRU, w3)     87.8%      86.5%      85.1%       84.1%        74.0%       85.4%   83.8%  85.1%
  base int8          87.8%      87.2%      84.5%       84.1%        74.0%       86.1%   83.9%  85.4%
  w6                 84.7%      81.8%      81.8%       85.4%        70.8%       81.0%   80.9%  81.3%
  drop               83.7%      87.4%      85.1%       80.5%        71.9%       81.6%   81.7%  84.2%
  avg                81.6%      86.2%      83.1%       84.1%        71.9%       85.4%   82.1%  84.0%
  avg int8           82.7%      86.7%      83.1%       84.1%        71.9%       85.4%   82.3%  84.3%
  (int8 h16 = int8 to 0.1%.) Confidence cutoff, base, share of all labeled gestures:
  cutoff 0.5: right action 80.7%, wrong 8.9%, none 10.4%   0.6: 76.1 / 5.6 / 18.3
         0.7: 70.3 / 4.2 / 25.5                            0.8: 62.0 / 2.6 / 35.4
  Main error: swipe <-> swipe + back (45 and 39 of 790). Verdict: keep the recipe (weight 3, GRU, no
  packet-drop); int8 costs nothing; average pooling is 1.7 points lower but needs no GRU on the chip
  (models/gesture_cnn_avg.pt).

    python tools/experiments/prechip.py            # all phases
    python tools/experiments/prechip.py --check    # int8 vs float on the deployed model, quick
"""
import argparse
import os
import pickle
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(1, HERE)
import gesture_cnn as C  # noqa: E402

RUNS = os.path.join(C.ROOT, "models", "prechip_runs_v2.pkl")
RESULTS = os.path.join(C.ROOT, "models", "prechip_results.txt")
JACK = ("v4", "v3", "v2", "old")
FOLDS = {   # person-day -> its self-paced sessions (the test set)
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
VARIANTS = {
    "base": dict(sp_w=3.0),
    "w6": dict(sp_w=6.0),
    "drop": dict(sp_w=3.0, drop=True),
    "avg": dict(sp_w=3.0, pool="avg"),
    "w10": dict(sp_w=10.0),
}
GROUPS = {   # training runs: each leaves out two person-days at once (3 runs per seed, not 6)
    "A": ["jack 12-09", "aqila 12-07"],
    "B": ["samantha 12-09", "jack 12-08"],
    "C": ["meg 12-09", "aqila 12-09"],
}
SEEDS, ALL_SEEDS = (3, 4), (3, 4, 5)
MODES = ("float", "int8", "int8 h16")
CUTS = (0.5, 0.6, 0.7, 0.8, 0.9)


def person_day(name, group):
    return ("jack" if group in JACK else group), name[:8]


# ------------------------------------------------------------------ packet-drop augmentation
def burst_keep(n, p, rng, burst=3.0):
    """Keep-mask of n packets losing a share p in bursts (mean length `burst`): alternating
    geometric runs of kept and lost packets."""
    q = p / (burst * (1 - p))                       # good -> lost per packet, for a stationary loss p
    runs, lost, total = [], rng.random() < p, 0
    while total < n:
        k = int(rng.geometric(1 / burst if lost else min(q, 1.0)))
        runs.append((k, lost))
        total += k
        lost = not lost
    keep = np.concatenate([np.full(k, not lo) for k, lo in runs])[:n]
    keep[:2] = True
    return keep


def window_dropped(t, amp, rssi, s, e, rng):
    a, b = np.searchsorted(t, s - C.HISTORY_S - 1.0), np.searchsorted(t, e + 1.5)
    keep = burst_keep(b - a, rng.uniform(0.1, 0.4), rng)
    ts, As, Rs = t[a:b][keep], amp[a:b][keep], rssi[a:b][keep]
    return C.window(ts, As, C.packet_motion(ts, As), Rs, s, e)


def raw_drop(path):
    """session_raw with new training copies (same count per gesture, new jitter), half of them cut
    from a stream with 10-40% of the packets dropped. Test windows unchanged."""
    import gesture_live as G
    import seg_models as S
    cp = os.path.join(S.CACHE, f"gcnn_drop_{S.name(path)}_q{G.QUIET_END}_v1.pkl")
    if os.path.exists(cp):
        with open(cp, "rb") as f:
            return pickle.load(f)
    raw = C.session_raw(path)
    t, amp, rssi = C.load_packets(path)
    mot = C.packet_motion(t, amp)
    rng = np.random.default_rng(zlib.crc32(("drop" + S.name(path)).encode()))
    kj = {j: k for k, X, e, dur, c, j in raw["test"]}
    train = []
    for j, sg in enumerate(raw["segs"]):
        if j not in kj:
            continue
        c, s, e = sg["c"], sg["start"], sg["end"]
        for _ in range(5 if c < 3 else 2):
            js, je = rng.uniform(-0.2, 0.2, 2)
            if rng.random() < 0.5:
                X, ee = window_dropped(t, amp, rssi, s + js, e + je, rng)
            else:
                X, ee = C.window(t, amp, mot, rssi, s + js, e + je)
            train.append((kj[j], X, ee, e + je - s - js, c, j))
    out = dict(raw, train=train)
    with open(cp, "wb") as f:
        pickle.dump(out, f)
    return out


def _drop_job(args):
    name, path = args
    t0 = time.time()
    raw_drop(path)
    return name, time.time() - t0


def datasets(drop=False):
    if not drop:
        return C.datasets()
    ss = C.sessions()
    raws = {n: raw_drop(p) for n, (p, g) in ss.items()}
    prior = C.prior_of([raws[n] for n, (p, g) in ss.items() if g in JACK])
    out = {}
    for n, (p, g) in ss.items():
        dt = C.drop_trials(p, g)
        out[n] = (g, C.normalized(raws[n], prior, "train", dt), C.normalized(raws[n], prior, "test", dt))
    return out, prior


# ------------------------------------------------------------------ simulated int8
def fq(x, lo, hi):
    """Asymmetric per-tensor int8 fake quantization over [lo, hi] (0 always representable)."""
    import torch
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    s = max((hi - lo) / 255, 1e-8)
    zp = round(-128 - lo / s)
    return (torch.clamp(torch.round(x / s) + zp, -128, 127) - zp) * s


def fqw(w):
    """Symmetric int8 per output channel (first axis)."""
    import torch
    m = w.abs().amax(dim=tuple(range(1, w.dim())), keepdim=True).clamp_min(1e-8) / 127
    return torch.round(w / m).clamp(-127, 127) * m


def _gru_dir(seq, w_ih, w_hh, b_ih, b_hh, hbits):
    import torch
    H = w_hh.shape[1]
    h = torch.zeros(seq.shape[0], H)
    gi_all = seq @ w_ih.T + b_ih
    m = 2 ** (hbits - 1) - 1 if hbits else None
    for t in range(seq.shape[1]):
        gi, gh = gi_all[:, t], h @ w_hh.T + b_hh
        r = torch.sigmoid(gi[:, :H] + gh[:, :H])
        z = torch.sigmoid(gi[:, H:2 * H] + gh[:, H:2 * H])
        n = torch.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        h = (1 - z) * n + z * h
        if m:
            h = torch.round(h * m).clamp(-m, m) / m
    return h


def qforward(net, x, f, mode, R):
    """net's eval forward, rebuilt op by op. mode: float | calib (records activation ranges in R) |
    int8 | int8 h16. Returns logits."""
    import torch
    import torch.nn.functional as F
    q = mode.startswith("int8")
    W = fqw if q else (lambda w: w)

    def act(name, v):
        if mode == "calib":
            lo, hi = R.get(name, (np.inf, -np.inf))
            R[name] = (min(lo, float(v.min())), max(hi, float(v.max())))
        return fq(v, *R[name]) if q else v

    z = act("in", x)
    for i, blk in enumerate(net.conv):
        conv, bn = blk[0], blk[1]
        g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        w, b = conv.weight * g[:, None, None], bn.bias - bn.running_mean * g
        z = act(f"c{i}", F.relu(F.conv1d(z, W(w), b, conv.stride[0], conv.padding[0], conv.dilation[0])))
    if hasattr(net.pool, "rnn"):
        rnn, seq = net.pool.rnn, z.transpose(1, 2)
        hbits = {"int8": 8, "int8 h16": 16}.get(mode)
        hs = [_gru_dir(sq, W(getattr(rnn, "weight_ih_l0" + sfx)), W(getattr(rnn, "weight_hh_l0" + sfx)),
                       getattr(rnn, "bias_ih_l0" + sfx), getattr(rnn, "bias_hh_l0" + sfx), hbits)
              for sfx, sq in (("", seq), ("_reverse", seq.flip(1)))]
        h = act("h", torch.cat(hs, 1))
    else:
        h = act("h", z.mean(2))
    lin = net.feat[0]
    h2 = act("h2", F.relu(F.linear(act("f", f), W(lin.weight), lin.bias)))
    return F.linear(act("cat", torch.cat([h, h2], 1)), W(net.head.weight), net.head.bias)


def tensors(Wn, Fn, fnorm):
    import torch
    x = torch.tensor(C.net_input(Wn).transpose(0, 2, 1).copy())
    f = torch.tensor(((Fn[:, -1:] - fnorm[0]) / fnorm[1]).astype(np.float32))
    return x, f


def calibrate(net, Wc, Fc, fnorm):
    import torch
    R = {}
    with torch.no_grad():
        for i in range(0, len(Wc), 256):
            qforward(net, *tensors(Wc[i:i + 256], Fc[i:i + 256], fnorm), "calib", R)
    return R


def probs_all_modes(net, Wt, Ft, fnorm, R):
    import torch
    x, f = tensors(Wt, Ft, fnorm)
    with torch.no_grad():
        ref = torch.softmax(net(x, f), 1).numpy()
        out = {m: torch.softmax(qforward(net, x, f, m, R), 1).numpy() for m in MODES}
    assert np.allclose(out["float"], ref, atol=1e-4), "rebuilt forward does not match the net"
    return out


# ------------------------------------------------------------------ one training run
def _job(args):
    """Train with every session of the group's person-days left out; score their self-paced
    gestures at full precision and simulated int8."""
    variant, group, seed, threads = args
    import cnn_transfer as T
    v = VARIANTS[variant]
    if v.get("pool"):
        T.HP = dict(T.HP, pool=v["pool"])
    data, _ = datasets(v.get("drop", False))
    ss = C.sessions()
    tests = [n for f in GROUPS[group] for n in FOLDS[f]]
    pds = {person_day(n, ss[n][1]) for n in tests}
    train = [n for n in data if person_day(n, data[n][0]) not in pds]
    predict = C.fit(train, data, seed, threads, v["sp_w"])
    net, fnorm = predict.net.cpu(), predict.fnorm
    rng = np.random.default_rng(seed)
    pool = [(n, i) for n in train for i in range(len(data[n][2][2]))]
    pick = [pool[i] for i in rng.choice(len(pool), min(1500, len(pool)), replace=False)]
    Wc = np.stack([data[n][2][0][i] for n, i in pick])
    Fc = np.stack([data[n][2][1][i] for n, i in pick])
    R = calibrate(net, Wc, Fc, fnorm)
    out = {}
    for n in tests:
        Wt, Ft, y, ids, segs = data[n][2]
        sp = C._is_sp(data[n][2])
        P = probs_all_modes(net, Wt[sp], Ft[sp], fnorm, R)
        out[n] = dict(y=y[sp], **P)
    return (variant, group, seed), out


# ------------------------------------------------------------------ results
def group_of(fold):
    return next(g for g, fs in GROUPS.items() if fold in fs)


def seeds_done(runs, variant):
    return [s for s in ALL_SEEDS if all((variant, g, s) in runs for g in GROUPS)]


def ens(runs, variant, fold, seeds, mode="float"):
    """(y, ensemble probabilities over the seeds) for all sessions of the person-day."""
    g, ys, ps = group_of(fold), [], []
    for n in FOLDS[fold]:
        ps.append(np.mean([runs[variant, g, s][n][mode] for s in seeds], 0))
        ys.append(runs[variant, g, seeds[0]][n]["y"])
    return np.concatenate(ys), np.concatenate(ps)


def score(runs, variant, seeds, mode="float"):
    """(mean over person-days, pooled, {fold: acc})"""
    accs, right, tot = {}, 0, 0
    for f in FOLDS:
        y, p = ens(runs, variant, f, seeds, mode)
        accs[f] = float(np.mean(p.argmax(1) == y))
        right, tot = right + int(np.sum(p.argmax(1) == y)), tot + len(y)
    return float(np.mean(list(accs.values()))), right / tot, accs


def report(runs):
    vs = [v for v in VARIANTS if seeds_done(runs, v)]
    if not vs:
        return
    seeds = sorted(set.intersection(*[set(seeds_done(runs, v)) for v in vs]))
    if not seeds:                                  # no seed every variant has: the ones base has
        vs = [v for v in vs if set(seeds_done(runs, "base")) <= set(seeds_done(runs, v))]
        seeds = seeds_done(runs, "base")
    lines = []
    say = lines.append
    ns = {f: len(ens(runs, vs[0], f, seeds)[0]) for f in FOLDS}
    say(f"held-out self-paced gestures right, ensemble of seeds {seeds}, by person-day (n = {sum(ns.values())})")
    say(f"  {'variant':<15}" + "".join(f"{f'{f} ({ns[f]})':>19}" for f in FOLDS) + f"{'mean':>8}{'pooled':>8}")
    for v in vs:
        for m in (MODES if v in ("base", "avg") else ("float",)):
            mean, pooled, accs = score(runs, v, seeds, m)
            say(f"  {v + ('' if m == 'float' else ' ' + m):<15}" + "".join(f"{accs[f]:>19.1%}" for f in FOLDS)
                + f"{mean:>8.1%}{pooled:>8.1%}")
    if "base" in vs:
        say("\nconfidence cutoff (base, float): a gesture is acted on when the top class isn't 'other' and")
        say("its probability >= cutoff. Shares of all labeled gestures, pooled:")
        say(f"  {'cutoff':>7}{'right action':>14}{'wrong action':>14}{'no action':>11}")
        Y, P = zip(*[ens(runs, "base", f, seeds) for f in FOLDS])
        Y, P = np.concatenate(Y), np.concatenate(P)
        k, conf = P.argmax(1), P.max(1)
        for c in CUTS:
            acted = (k != 3) & (conf >= c)
            say(f"  {c:>7.1f}{np.mean(acted & (k == Y)):>14.1%}{np.mean(acted & (k != Y)):>14.1%}"
                f"{np.mean(~acted):>11.1%}")
        m = np.zeros((4, 4), int)
        np.add.at(m, (Y, k), 1)
        say(f"\nbase, pooled confusion (rows = what was done): {C.CLASSES}")
        for c, nm in enumerate(C.CLASSES):
            say(f"    {nm:<11}" + "".join(f"{m[c, j]:>6}" for j in range(4)))
    txt = "\n".join(lines)
    print(txt, flush=True)
    with open(RESULTS, "w") as f:
        f.write(txt + "\n")


# ------------------------------------------------------------------ main
def check():
    """int8 vs float on the deployed model (sessions it was trained on: only the gap means anything)."""
    import torch
    import seg_models as S
    b = torch.load(C.MODEL, map_location="cpu", weights_only=False)
    data, _ = C.datasets(b["prior"])
    nets = []
    for sd in b["state_dicts"]:
        net = S.make_net(b["c_in"], 1, b["hp"])
        net.load_state_dict(sd)
        nets.append(net.eval())
    names = [n for f in FOLDS.values() for n in f]
    rest = [n for n in data if n not in names]
    rng = np.random.default_rng(0)
    pool = [(n, i) for n in rest for i in range(len(data[n][2][2]))]
    print(f"calibration pool: {len(pool)} windows from {len(rest)} sessions", flush=True)
    pick = [pool[i] for i in rng.choice(len(pool), min(1500, len(pool)), replace=False)]
    Wc, Fc = np.stack([data[n][2][0][i] for n, i in pick]), np.stack([data[n][2][1][i] for n, i in pick])
    Rs = [calibrate(net, Wc, Fc, b["fnorm"]) for net in nets]
    for fold, ns in FOLDS.items():
        parts = [data[n][2] for n in ns]
        W = np.concatenate([p[0][C._is_sp(p)] for p in parts])
        F = np.concatenate([p[1][C._is_sp(p)] for p in parts])
        y = np.concatenate([p[2][C._is_sp(p)] for p in parts])
        P = [probs_all_modes(net, W, F, b["fnorm"], R) for net, R in zip(nets, Rs)]
        row = "".join(f"  {m} {np.mean(np.mean([p[m] for p in P], 0).argmax(1) == y):.1%}" for m in MODES)
        agree = np.mean(np.mean([p['int8'] for p in P], 0).argmax(1) == np.mean([p['float'] for p in P], 0).argmax(1))
        print(f"{fold:<16} n {len(y):>4}{row}   int8 = float on {agree:.1%}", flush=True)


def main(jobs=4, threads=3, seeds=SEEDS, variants=("base", "w6", "drop", "avg")):
    """Training runs ordered seed by seed (every variant gets seed 3, then seed 4, ...), so a
    stopped batch still compares all variants; saved as each one finishes."""
    from concurrent.futures import as_completed
    import new_people as NP
    C.prepare(jobs)
    runs = pickle.load(open(RUNS, "rb")) if os.path.exists(RUNS) else {}
    t0 = time.time()
    if any(VARIANTS[v].get("drop") for v in variants):
        todo = [(n, p) for n, (p, g) in C.sessions().items()]
        with NP.pool(min(8, 2 * jobs)) as ex:
            for n, dt in ex.map(_drop_job, todo):
                if dt > 5:
                    print(f"  drop copies {n}: {dt:.0f} s (elapsed {time.time() - t0:.0f} s)", flush=True)
    todo = [(v, g, s, threads) for s in seeds for v in variants for g in GROUPS if (v, g, s) not in runs]
    print(f"\n{len(todo)} training runs to go ({time.time() - t0:.0f} s)", flush=True)
    shown = None
    report(runs)
    with NP.pool(jobs) as ex:
        futs = [ex.submit(_job, t) for t in todo]
        for fu in as_completed(futs):
            key, out = fu.result()
            runs[key] = out
            pickle.dump(runs, open(RUNS, "wb"))
            print(f"  {key} done ({time.time() - t0:.0f} s)", flush=True)
            now = {(v, tuple(seeds_done(runs, v))) for v in VARIANTS}
            if now != shown:
                shown = now
                report(runs)
    print(f"\nall done ({time.time() - t0:.0f} s); results in {RESULTS}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--variants", nargs="+", default=["base", "w6", "drop", "avg"])
    a = ap.parse_args()
    check() if a.check else main(a.jobs, a.threads, a.seeds, a.variants)
