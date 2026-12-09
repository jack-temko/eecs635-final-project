"""Would a few minutes of gestures in the current setup fix the setup-to-setup swings? (calibration test)

    python tools/experiments/calibration.py [--jobs 4] [--threads 3]

For each recording the deployed model (models/gesture_cnn.pt) never saw, its labeled gestures are
split in time: the first half calibrates, the second half tests. Calibrating = fine-tuning the
deployed 3 nets for STEPS batches, half calibration gestures (jittered + augmented as in training),
half their original training windows (so they don't forget the rest). Scores the second half before
and after, calibrating on the whole first half and on only its first SMALL of each gesture, over
FT_SEEDS fine-tune seeds (the spread).

Control: the same fine-tune on another session's first half (does any fine-tuning help, or only
the same setup's?).

Result (2026-12-09; few test gestures per session, so a few points is noise):
    session                       calibrate on   test   before   3 of each   first half   other setup's
    Jack right hand, study room       9 / 26       27     96%       89%         89%          84%
    Jack left hand, study room        9 / 22       23     78%       78%         78%
    Jack, LEEP2                       8 / 9         9    100%      100%        100%          89%
    Jack, LEEP2, channel 10          10 / 11       12     67%       64%         58%          58%
    Aqila at home (no palms)          6 / 41       41     68%       91%         95%
Calibrating fixes a new person / setup the model is far off on (Aqila: 68% -> 91-95%, mostly the
swipe + backs it called "other"), but not Jack's sessions (same or a few points worse) and not
channel 10.
"""

import argparse
import copy
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(1, HERE)
import gesture_cnn as C  # noqa: E402

TESTS = {
    "jack/20261208_202753_spar-study-room": "Jack right hand, study room",
    "jack/20261208_204053_spar-study-room": "Jack left hand, study room",
    "jack/20261208_210516_leep2-classroom": "Jack, LEEP2",
    "jack/20261208_212748_leep2-classroom": "Jack, LEEP2, channel 10",
    "aqila/20261207_174316_home40": "Aqila at home (no palms)",
}
CONTROL = {      # calibrate on this session instead (another setup), test on the key's second half
    "jack/20261208_202753_spar-study-room": "jack/20261208_210516_leep2-classroom",
    "jack/20261208_210516_leep2-classroom": "jack/20261208_202753_spar-study-room",
    "jack/20261208_212748_leep2-classroom": "jack/20261208_210516_leep2-classroom",
}
STEPS, BS, LR = 300, 64, 5e-4
FT_SEEDS = [0, 1, 2]
SMALL = 3


# ------------------------------------------------------------------ data
def bundle():
    import torch
    return torch.load(C.MODEL, map_location="cpu", weights_only=False)


def session_split(rel, prior):
    """(cal train windows, cal-small train windows, test windows), each (W, F, y), and the number of
    calibration gestures (half, small)."""
    raw = C.session_raw(os.path.join(C.ROOT, "data", rel))
    W, F, y, ids, segs = C.normalized(raw, prior, "train")
    Wt, Ft, yt, idt, _ = C.normalized(raw, prior, "test")
    order = sorted(set(idt.tolist()), key=lambda j: segs[j]["start"])
    cal = set(order[:len(order) // 2])
    small, seen = set(), {}
    for j in order[:len(order) // 2]:
        c = segs[j]["c"]
        if seen.get(c, 0) < SMALL:
            small.add(j)
            seen[c] = seen.get(c, 0) + 1
    pick = lambda s: np.isin(ids, list(s))  # noqa: E731
    test = ~np.isin(idt, list(cal))
    return (W[pick(cal)], F[pick(cal)], y[pick(cal)]), (W[pick(small)], F[pick(small)], y[pick(small)]), \
        (Wt[test], Ft[test], yt[test]), (len(cal), len(small))


_REPLAY = None


def replay():
    """The deployed recipe's training windows (prompted, all sessions) and their sampling weights."""
    global _REPLAY
    if _REPLAY is None:
        data, prior = C.datasets()
        groups = {n: data[n][0] for n in data}
        tests = {os.path.basename(r) for r in TESTS}
        names = [n for n in data if n not in tests]
        w = C.weights_for([n for n in names if groups[n] not in ("v4", "v3", "v2")], groups)
        parts = [(C.split(data[n][1], False), w.get(n, 1.0)) for n in names]
        parts = [(p, wt) for p, wt in parts if len(p[2])]
        W = np.concatenate([p[0] for p, _ in parts])
        F = np.concatenate([p[1] for p, _ in parts])
        y = np.concatenate([p[2] for p, _ in parts])
        wp = np.concatenate([np.full(len(p[2]), wt) for p, wt in parts])
        _REPLAY = (W, F, y, wp / wp.sum(), prior)
    return _REPLAY


# ------------------------------------------------------------------ nets
def nets_of(b):
    import seg_models as S
    out = []
    for sd in b["state_dicts"]:
        net = S.make_net(b["c_in"], 1, b["hp"])
        net.load_state_dict(sd)
        net.eval()
        out.append(net)
    return out


def predict(nets, fnorm, W, F):
    import torch
    x = torch.tensor(C.net_input(W).transpose(0, 2, 1).copy())
    f = torch.tensor(((F[:, -1:] - fnorm[0]) / fnorm[1]).astype(np.float32))
    with torch.no_grad():
        return np.mean([torch.softmax(n(x, f), 1).numpy() for n in nets], 0)


def finetune(net, fnorm, cal, seed):
    import torch
    import cnn_transfer as T
    W2, F2, y2, p2, _ = replay()
    W1, F1, y1 = cal
    bg = W2[y2 == 3]
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = copy.deepcopy(net)
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-3)
    lossf = torch.nn.CrossEntropyLoss()
    eye = np.eye(4, dtype=np.float32)
    for _ in range(STEPS):
        a = rng.choice(len(y1), BS // 2)
        b = rng.choice(len(y2), BS // 2, p=p2)
        xb = np.stack([T.augment(W1[i], rng, bg) for i in a] + [T.augment(W2[i], rng, bg) for i in b])
        fb = np.r_[F1[a], F2[b]][:, -1:]
        tb = torch.tensor(eye[np.r_[y1[a], y2[b]]])
        x = torch.tensor(C.net_input(xb).transpose(0, 2, 1).copy())
        f = torch.tensor(((fb - fnorm[0]) / fnorm[1]).astype(np.float32))
        comb, lc, lf = net(x, f, all_heads=True)
        loss = lossf(comb, tb) + 0.5 * (lossf(lc, tb) + lossf(lf, tb))
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    return net


def _job(args):
    test_rel, cal_rel, size, seed, threads = args
    import torch
    torch.set_num_threads(threads)
    b = bundle()
    _, _, _, _, prior = replay()
    full, small, _, _ = session_split(cal_rel, b["prior"])
    _, _, test, _ = session_split(test_rel, b["prior"])
    cal = full if size == "half" else small
    nets = [finetune(n, b["fnorm"], cal, seed * 10 + i) for i, n in enumerate(nets_of(b))]
    return args[:4], predict(nets, b["fnorm"], test[0], test[1])


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    import new_people as NP
    b = bundle()
    *_, prior = replay()
    print(f"deployed prior matches the training data's: {all(np.allclose(x, y) for x, y in zip(b['prior'], prior))}")
    nets = nets_of(b)
    split = {r: session_split(r, b["prior"]) for r in TESTS}
    base = {r: predict(nets, b["fnorm"], split[r][2][0], split[r][2][1]) for r in TESTS}
    jobs = [(r, r, size, s, a.threads) for r in TESTS for size in ("small", "half") for s in FT_SEEDS]
    jobs += [(r, c, "half", s, a.threads) for r, c in CONTROL.items() for s in FT_SEEDS]
    P = {}
    t0 = time.time()
    with NP.pool(a.jobs) as ex:
        for key, p in ex.map(_job, jobs):
            P[key] = p
            print(f"  {key[0][-30:]} cal {key[1][-30:]} {key[2]} seed {key[3]} ({time.time() - t0:.0f} s)", flush=True)

    acc = lambda p, y: float((p.argmax(1) == y).mean())  # noqa: E731
    print(f"\naccuracy on the second half of each session (fine-tune seeds {FT_SEEDS}: mean, min-max)")
    print(f"  {'session':<30}{'cal':>6}{'test':>6}{'before':>9}{f'{SMALL} each':>17}{'first half':>17}"
          f"{'other setup':>17}")
    conf = {k: np.zeros((4, 4), int) for k in ("before", "small", "half")}
    for r, label in TESTS.items():
        _, _, (_, _, yt), (nc, ns) = split[r]
        row = f"  {label:<30}{f'{ns}/{nc}':>6}{len(yt):>6}"
        row += f"{acc(base[r], yt):>9.0%}"
        np.add.at(conf["before"], (yt, base[r].argmax(1)), 1)
        for size in ("small", "half"):
            v = [acc(P[r, r, size, s], yt) for s in FT_SEEDS]
            row += f"{np.mean(v):>7.0%} ({min(v):.0%}-{max(v):.0%})"
            np.add.at(conf[size], (yt, P[r, r, size, FT_SEEDS[0]].argmax(1)), 1)
        if r in CONTROL:
            v = [acc(P[r, CONTROL[r], "half", s], yt) for s in FT_SEEDS]
            row += f"{np.mean(v):>7.0%} ({min(v):.0%}-{max(v):.0%})"
        print(row)
    for k, m in conf.items():
        print(f"\n  confusion, {k} (rows = what was done; seed {FT_SEEDS[0]}): {C.CLASSES}")
        for c, nm in enumerate(C.CLASSES):
            print(f"    {nm:<11}" + "".join(f"{m[c, j]:>6}" for j in range(4)))


if __name__ == "__main__":
    main()
