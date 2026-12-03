"""Models on the movements the LIVE detector finds (gesture_live segmenter), compared fairly.

    python tools/experiments/seg_models.py S1 S2 ... [--extra OLD ...] [--configs ...]

Every model classifies the same thing: each movement segment the live motion detector
(gesture_live.Detector) found in a held-out session, labeled by the trial it belongs to
(swipe / swipe_back / palm / other; palm_out and stray movements count as "other").
That's exactly what happens live, so training/test windows can't be misaligned (#2).

Configs:
  hgb             gradient boosting on the live handcrafted features (current live model)
  cnn_fixed       CNN, fixed 5 s window from 0.5 s before the movement
  cnn_var         CNN, variable window: 0.5 s before start to 0.5 s after end, stretched
                  to 160 steps, + duration (#7)
  cnn_var_phase   cnn_var + 16 phase-motion channels (how fast the sanitized phase turns)
  hybrid_var_phase  cnn_var_phase + dense branch on the handcrafted features
  ens_*           average of hgb and the named network's probabilities (#5)
All inputs and handcrafted features are rescaled per session (session's own statistics).
"""

import argparse
import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import analyze_session as A  # noqa: E402
import cnn  # noqa: E402
import gesture_live as G  # noqa: E402
import phase_compare  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(ROOT, "models", "cache")
FS, NB = 50.0, 16
TV = 160                       # variable windows are stretched to this many steps
CLASSES = ["swipe", "swipe_back", "palm", "other"]
YMAP = {"swipe": "swipe", "swipe_back": "swipe_back", "palm_in": "palm", "palm_out": "other", "other": "other"}
CONFIGS = {
    "cnn_fixed": dict(win="fixed", phase=False, hybrid=False),
    "cnn_var": dict(win="var", phase=False, hybrid=False),
    "cnn_var_phase": dict(win="var", phase=True, hybrid=False),
    "hybrid_var_phase": dict(win="var", phase=True, hybrid=True),
}
# CNN sweep (pure CNN on the variable window: duration is its only non-CSI input). Every key
# besides win/phase/hybrid goes to make_net / augment / fit_net; rw = sampling weight of the
# newest (music-v4, elbow-pivot) training sessions.
_V = dict(win="var", phase=False, hybrid=False)
SWEEP = {
    "v_nomask": dict(mask=0.0),
    "v_gru": dict(pool="gru"),
    "v_avgmax": dict(pool="avgmax"),
    "v_wide": dict(width=32),
    "v_deep": dict(depth=5),
    "v_ep40": dict(epochs=40),
    "v_mixup": dict(mixup=0.4),
    "v_smooth": dict(smooth=0.1),
    "v_recent3": dict(rw=3.0),
    "v_lowlr": dict(lr=7e-4, epochs=40),
    "v_warp25": dict(warp=0.25, shift=8),
    "v_seeds3": dict(seeds=3),
    "n_fixed": dict(norm="fixed"),         # causal rescaling options (live-compatible)
    "n_window": dict(norm="window"),
    "ph": dict(phase=True),
}
CONFIGS.update({k: {**_V, **v} for k, v in SWEEP.items()})


def name(p):
    return os.path.basename(os.path.normpath(p))


# ------------------------------------------------------------------ per-session arrays
def session_grid(path):
    cp = os.path.join(CACHE, f"seg_{name(path)}_v1.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return {k: z[k] for k in z.files}
    s = phase_compare.load(path)            # Session + sanitized phase per packet
    g = np.arange(s.t[0], s.t[-1], 1 / FS)
    amp = cnn.band_mean(np.stack([np.interp(g, s.t, s.amp[:, k]) for k in range(s.amp.shape[1])], 1))
    dph = np.abs(np.angle(np.exp(1j * np.diff(s.phase, axis=0, prepend=s.phase[:1]))))   # phase turn per packet
    k = 5
    dph = np.apply_along_axis(lambda c: np.convolve(c, np.ones(k) / k, "same"), 0, cnn.band_mean(dph))
    ph = np.stack([np.interp(g, s.t, dph[:, b]) for b in range(NB)], 1)
    mot = np.interp(g, s.t, s.motion)
    n = int(10 * FS)
    floor = np.repeat([np.percentile(mot[max(0, i - n):i + 1], 30) for i in range(0, len(mot), 10)], 10)[:len(mot)]
    rssi = np.interp(g, s.t, s.rssi.astype(float))
    rrel = rssi - cnn.trailing_median(rssi[:, None], n)[:, 0]
    out = dict(amp=amp.astype(np.float32), ph=ph.astype(np.float32), mot=(mot / (floor + 1e-6)).astype(np.float32),
               rrel=rrel.astype(np.float32), g0=np.float64(g[0] + s.t0))
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(cp, **out)
    return out


# Fixed rescaling constants (rough averages over the 10 rig sessions): amplitude bands,
# motion / floor, RSSI relative to its trailing 10 s median. Unlike per-session rescaling
# these need no future data, so the live demo can use them as-is.
FIXED_MU = np.r_[np.ones(NB), 1.7, -1.7].astype(np.float32)
FIXED_SD = np.r_[np.full(NB, 0.13), 1.8, 7.0].astype(np.float32)


def channels(S, phase, norm="session"):
    X = np.c_[S["amp"], S["mot"], S["rrel"]] if not phase else np.c_[S["amp"], S["mot"], S["rrel"], S["ph"]]
    if norm == "session":                  # whole-session statistics (needs the future)
        return ((X - X.mean(0)) / (X.std(0) + 1e-6)).astype(np.float32)
    Xf = (X[:, :NB + 2] - FIXED_MU) / FIXED_SD                              # "fixed" / "window"
    if phase:                              # phase-motion channels: rescaled per window (or not at all)
        Xf = np.c_[Xf, X[:, NB + 2:]]
    return Xf.astype(np.float32)


def window_norm(w):
    """Per-window rescaling: each channel to zero mean / unit spread within the window."""
    return ((w - w.mean(0)) / (w.std(0) + 1e-3)).astype(np.float32)


def cut(X, g0, start, end, win):
    """Window for a movement [start, end] (absolute host times)."""
    if win == "fixed":
        i = int(round((start - 0.5 - g0) * FS))
        if i < 0 or i + cnn.T > len(X):
            return None
        w = X[i:i + cnn.T].copy()
    else:
        a = start - 0.5
        b = min(max(end + 0.5, a + 1.5), a + 8.0)
        ia, ib = (a - g0) * FS, (b - g0) * FS
        if ia < 0 or ib >= len(X) - 1:
            return None
        src = np.linspace(ia, ib, TV)
        w = np.stack([np.interp(src, np.arange(len(X)), X[:, c]) for c in range(X.shape[1])], 1)
    w[:, :NB] -= w[:max(3, len(w) // 20), :NB].mean(0)                     # change from the window start
    return w.astype(np.float32)


def segments(path):
    segs = [d for d in G.cached_segments(path) if d["y"] and d["rec_label"] != "selfpaced"]
    for d in segs:
        d["c"] = CLASSES.index(YMAP[d["y"]])
    return segs


def build(path, cfg, train, rng):
    S = session_grid(path)
    X = channels(S, cfg["phase"], cfg.get("norm", "session"))
    segs = segments(path)
    F_all = np.stack([d["x_quiet"] for d in segs])
    fmu, fsd = F_all.mean(0), F_all.std(0) + 1e-6
    W, F, y, ids = [], [], [], []
    for j, d in enumerate(segs):
        jit = ([(0, 0)] if not train else
               [(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)) for _ in range(5 if d["c"] < 3 else 2)])
        for js, je in jit:
            w = cut(X, float(S["g0"]), d["start"] + js, d["end"] + je, cfg["win"])
            if w is None:
                continue
            W.append(window_norm(w) if cfg.get("norm") == "window" else w)
            F.append(np.r_[(d["x_quiet"] - fmu) / fsd, d["end"] - d["start"]])
            y.append(d["c"])
            ids.append(j)
    return (np.array(W, np.float32), np.array(F, np.float32), np.array(y), np.array(ids), segs)


# ------------------------------------------------------------------ models
def make_net(c_in, n_feat, hp=None):
    """hp: width (first conv channels), depth (conv blocks; past 3 they keep the length and dilate),
    pool: avg | avgmax | gru (bidirectional GRU over the conv sequence: keeps the order of events,
    e.g. how many times the hand crossed), drop (head dropout)."""
    import torch
    import torch.nn as nn
    hp = hp or {}
    width, depth, pool = hp.get("width", 16), hp.get("depth", 3), hp.get("pool", "avg")

    def block(a, b, k, s, d=1):
        return nn.Sequential(nn.Conv1d(a, b, k, s, d * (k // 2), dilation=d, bias=False), nn.BatchNorm1d(b),
                             nn.ReLU())

    chans = [width, int(width * 1.5), width * 2] + [width * 2] * max(0, depth - 3)
    layers, a = [], c_in
    for i, c in enumerate(chans[:depth]):
        layers.append(block(a, c, 7 if i == 0 else 5, 2 if i < 3 else 1, 1 if i < 3 else 2 ** (i - 2)))
        a = c

    class GRUPool(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(a, 32, batch_first=True, bidirectional=True)

        def forward(self, z):
            _, h = self.rnn(z.transpose(1, 2))
            return torch.cat([h[0], h[1]], 1)

    class AvgMax(nn.Module):
        def forward(self, z):
            return torch.cat([z.mean(2), z.amax(2)], 1)

    d_cnn = {"avg": a, "avgmax": 2 * a, "gru": 64}[pool]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(*layers)
            self.pool = {"avg": nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten()), "avgmax": AvgMax(),
                         "gru": GRUPool()}[pool]
            self.feat = nn.Sequential(nn.Linear(n_feat, 32), nn.ReLU(), nn.Dropout(0.3))
            self.drop = nn.Dropout(hp.get("drop", 0.5))
            self.head = nn.Linear(d_cnn + 32, len(CLASSES))    # combined decision
            self.head_cnn = nn.Linear(d_cnn, len(CLASSES))     # CNN branch on its own
            self.head_feat = nn.Linear(32, len(CLASSES))       # feature branch on its own
            self.n_feat = n_feat

        def forward(self, x, f, all_heads=False):
            h = self.pool(self.conv(x))
            h2 = self.feat(f)
            out = self.head(self.drop(torch.cat([h, h2], 1)))
            if all_heads:
                return out, self.head_cnn(self.drop(h)), self.head_feat(self.drop(h2))
            return out

    return Net()


def augment(w, rng, bg, hp=None):
    """hp: warp (time-stretch range), mask (probability of zeroing a stretch: can erase one of a
    swipe+back's two passes, i.e. corrupt the label), bg (probability of adding a background
    movement), noise, shift (circular time shift in steps)."""
    hp = hp or {}
    n = len(w)
    wr = hp.get("warp", 0.1)
    f = rng.uniform(1 - wr, 1 + wr)
    src = np.clip(np.arange(n) * f + rng.uniform(0, max(0, n - n * f)), 0, n - 1)
    w = np.stack([np.interp(src, np.arange(n), w[:, c]) for c in range(w.shape[1])], 1)
    w[:, :NB] *= rng.uniform(0.8, 1.2, NB)
    if len(bg) and rng.random() < hp.get("bg", 0.5):
        b = bg[rng.integers(len(bg))]
        w = w + rng.uniform(0.2, 0.5) * b[:n] if len(b) >= n else w
    if rng.random() < hp.get("mask", 0.5):
        m = int(rng.uniform(0.05, 0.2) * n)
        a = rng.integers(0, n - m)
        w[a:a + m] = 0
    if hp.get("shift", 0):
        w = np.roll(w, rng.integers(-hp["shift"], hp["shift"] + 1), 0)
    return (w + rng.normal(0, hp.get("noise", 0.05), w.shape)).astype(np.float32)


def fit_net(W, F, y, hybrid, epochs=20, seed=0, hp=None, sw=None):
    """hp: network (make_net) + augmentation (augment) settings, plus epochs, lr, wd, mixup
    (Beta alpha; 0 = off), smooth (label smoothing), seeds (average this many nets).
    sw: per-example sampling weight (e.g. more draws from the newest sessions)."""
    hp = dict(hp or {})
    epochs = hp.get("epochs", epochs)
    nseeds = hp.get("seeds", 1)
    if nseeds > 1:
        preds = [fit_net(W, F, y, hybrid, epochs, seed + s, {**hp, "seeds": 1}, sw) for s in range(nseeds)]

        def predict_avg(Wt, Ft, heads=False):
            Ps = [p(Wt, Ft, heads=True) for p in preds]
            P = [np.mean([q[i] for q in Ps], 0) for i in range(3)]
            return P if heads else P[0]
        return predict_avg
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Fx = F if hybrid else F[:, -1:]
    fmu, fsd = Fx.mean(0), Fx.std(0) + 1e-6
    net = make_net(W.shape[2], Fx.shape[1], hp)
    bg = W[y == 3]
    opt = torch.optim.AdamW(net.parameters(), lr=hp.get("lr", 2e-3), weight_decay=hp.get("wd", 1e-3))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    cnt = np.bincount(y, minlength=4).astype(float)
    cw = torch.tensor(len(y) / (4 * np.maximum(cnt, 1)), dtype=torch.float32)
    lossf = torch.nn.CrossEntropyLoss(weight=cw)
    pw = None if sw is None else sw / sw.sum()
    alpha, ls = hp.get("mixup", 0.0), hp.get("smooth", 0.0)
    eye = np.eye(4, dtype=np.float32)
    for ep in range(epochs):
        net.train()
        for k in range(0, len(y), 64):
            b = rng.choice(len(y), 64, p=pw)
            xb = np.stack([augment(W[i], rng, bg, hp) for i in b])
            fb = ((Fx[b] - fmu) / fsd).astype(np.float32)
            tb = eye[y[b]] * (1 - ls) + ls / 4
            if alpha > 0:                       # mixup: blend pairs of examples and their labels
                lam = np.float32(rng.beta(alpha, alpha))
                p = rng.permutation(64)
                xb, fb, tb = lam * xb + (1 - lam) * xb[p], lam * fb + (1 - lam) * fb[p], lam * tb + (1 - lam) * tb[p]
            xb = torch.tensor(xb.transpose(0, 2, 1).copy())
            fb, tb = torch.tensor(fb), torch.tensor(tb)
            comb, lc, lf = net(xb, fb, all_heads=True)
            # deep supervision: each branch also learns to decide alone, so its scores can be
            # read and tuned separately (combined + 0.5 x each branch)
            loss = lossf(comb, tb) + 0.5 * (lossf(lc, tb) + lossf(lf, tb))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    net.eval()

    def predict(Wt, Ft, heads=False):
        Fxt = Ft if hybrid else Ft[:, -1:]
        with torch.no_grad():
            outs = net(torch.tensor(Wt.transpose(0, 2, 1)), torch.tensor(((Fxt - fmu) / fsd).astype(np.float32)),
                       all_heads=True)
            P = [torch.softmax(o, 1).numpy() for o in outs]
        return P if heads else P[0]
    predict.net, predict.fnorm = net, (fmu, fsd)     # for inspecting / editing the trained weights
    return predict


def fit_hgb(F, y):
    m = G.make_model("hgb").fit(F, y)

    def predict(Ft):
        P = np.zeros((len(Ft), 4))
        P[:, m.classes_] = m.predict_proba(Ft)
        return P
    return predict


# ------------------------------------------------------------------ evaluation
def evaluate(P, y, ids, segs, conf=0.5):
    """First segment of each gesture trial = the action live; other segments must not fire."""
    pred, pmax = P.argmax(1), P.max(1)
    first = {}
    for k, j in enumerate(ids):
        tr = segs[j]["trial"]
        if y[k] < 3 and tr is not None and tr["trial"] not in first:
            first[tr["trial"]] = k
    g = list(first.values())
    correct = sum(pred[k] == y[k] and pmax[k] >= conf for k in g)
    other = [k for k in range(len(y)) if y[k] == 3]
    fired = sum(pred[k] < 3 and pmax[k] >= conf for k in other)
    cm = np.zeros((4, 4), int)
    for k in g + other:
        cm[y[k], pred[k]] += 1
    return correct, len(g), fired, len(other), cm


def is_recent(path):
    import json
    try:
        return json.load(open(os.path.join(path, "meta.json"))).get("gesture_set") == "music-v4"
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--set", nargs="*", default=[], help="extra hp for every config, e.g. pool=gru mask=0")
    a = ap.parse_args()
    import ast
    import time
    extra_hp = {k: ast.literal_eval(v) for k, v in (x.split("=", 1) for x in a.set)}
    for c in a.configs:                     # combos on the command line: v_gru+v_nomask
        if c not in CONFIGS:
            CONFIGS[c] = {**_V, **{k: v for part in c.split("+") for k, v in CONFIGS[part].items()}}
    allp = list(a.sessions) + list(a.extra)
    rng = np.random.default_rng(0)
    results = collections.defaultdict(lambda: [0, 0, 0, 0, np.zeros((4, 4), int)])
    recent = {p: is_recent(p) for p in allp}
    for cname in a.configs:
        cfg = {**CONFIGS[cname], **extra_hp}
        t0 = time.time()
        data = {p: (build(p, cfg, True, rng), build(p, cfg, False, rng)) for p in allp}
        for k, p in enumerate(a.sessions):
            tr = [data[q][0] for q in allp if q != p]
            W, F, y = (np.concatenate([t[i] for t in tr]) for i in range(3))
            sw = np.concatenate([np.full(len(data[q][0][2]), cfg.get("rw", 1.0) if recent[q] else 1.0)
                                 for q in allp if q != p])
            Wt, Ft, yt, idt, segs = data[p][1]
            pn, pc, pf = fit_net(W, F, y, cfg["hybrid"], a.epochs, hp=cfg, sw=sw)(Wt, Ft, heads=True)
            ph = fit_hgb(F[:, :-1], y)(Ft[:, :-1])
            outs = [(cname, pn), ("hgb", ph), ("ens_" + cname, (pn + ph) / 2)]
            if cfg["hybrid"]:              # the two branches read out on their own
                outs += [(cname + ".cnn_branch", pc), (cname + ".feat_branch", pf)]
            for key, P in outs:
                if key == "hgb" and cname != a.configs[0]:
                    continue
                r = evaluate(P, yt, idt, segs)
                acc = results[key]
                for i in range(4):
                    acc[i] += r[i]
                acc[4] += r[4]
            print(f"{cname} fold {k + 1}/{len(a.sessions)} ({name(p)}): net {evaluate(pn, yt, idt, segs)[0]}/"
                  f"{evaluate(pn, yt, idt, segs)[1]}, hgb {evaluate(ph, yt, idt, segs)[0]}, "
                  f"ensemble {evaluate((pn + ph) / 2, yt, idt, segs)[0]}  ({time.time() - t0:.0f} s)", flush=True)
        c_, n_, f_, no_, _ = results[cname]
        print(f"== {cname}: {c_}/{n_} {c_ / max(n_, 1):.0%}, other fired {f_}/{no_}", flush=True)
    print(f"\n{'model':24s} {'gestures right':>15s} {'other fired':>12s}")
    for key, (c, n, f, no, cm) in results.items():
        print(f"{key:24s} {c:4d}/{n:<4d} {c / max(n, 1):5.0%} {f:4d}/{no:<4d} {f / max(no, 1):5.0%}")
    for key, (c, n, f, no, cm) in results.items():
        print(f"\n{key} (rows true, cols predicted):\n   " + "".join(f"{x[:10]:>12s}" for x in CLASSES))
        for cl, r in zip(CLASSES, cm):
            print(f"   {cl[:10]:10s}" + "".join(f"{v:12d}" for v in r))


if __name__ == "__main__":
    main()
