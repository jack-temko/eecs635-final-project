"""A CNN that matches / beats gradient boosting on the live-detector movements.

    python tools/experiments/cnn_transfer.py [--hold v4|v3|v2] [--seeds 3 4 5] [--jobs 4] [--threads 2] [--tta]

Same test as seg_models.py: every model classifies the movements the live detector found in a
held-out session (first movement of each gesture trial = the action; "other" movements must not
fire; right = correct class with p >= 0.5). Held-out sets, each session held out in turn and
trained on the other 9 sessions (40 MHz rig):
  v4  the 3 elbow-pivot classroom sessions (62 gestures)
  v3  the 5 music-v3 apartment sessions (136 gestures)
  v2  the 2 music-v2 40 MHz apartment sessions (96 gestures)
Gradient boosting on the live handcrafted features is scored on the same movements.

The network is seg_models.make_net unchanged (3 strided convs + 2 dilated convs + bidirectional
GRU, ~31k weights, variable window stretched to 160 steps, duration as the only scalar input).
What changed from the CNN in seg_models.py, and why:
  1. inputs: 9 channels of mean |amplitude change from the window start| taken per subcarrier
     BEFORE averaging (8 subcarrier groups + all). Averaging subcarriers first (the 16 bands)
     cancels opposite-sign changes inside a band; per subcarrier is what gradient boosting's
     strongest features (analyze_session.features: drift, per-group spread) use. Plus motion,
     RSSI (rescaled per session), the same two rescaled to the window's own min..max (dip depth
     relative to the movement, like the dip-count features measure it), and the amplitude
     bands averaged into 4. The 16 raw bands carry each room's multipath pattern, which the net
     memorizes (16 bands: 95/136 on the held-out apartment sessions; none: 108, but then held
     palms are missed on v2: 61/96; 4 bands: 105 / 70).
  2. augmentation: band dropout (all amplitude bands zeroed in half the training windows: the
     net must classify without them but may use them when they're there; 4 bands + dropout:
     108 / 71, best of both), time reversal (p = 0.5; a reversed swipe is a swipe the other way,
     a reversed swipe+back is still out-and-back), gesture strength x0.4..2.5 (deviation from
     the window start), on top of seg_models.augment (warp, band gain, background, mask, noise).
  3. pretraining data: the 12 older labeled sessions (20 MHz rig, phone hotspot; ~290 gestures)
     mixed into training at half sampling weight. Gradient boosting gains nothing from them.
  4. an ensemble: average the probabilities of nets trained with different seeds.
  --tta also averages 9 test windows with start / end moved by -0.15 / 0 / +0.15 s (no gain).

Results (2026-12-03; seeds 3-5 were trained after the recipe was fixed, so they're unbiased;
gradient boosting = HistGradientBoosting on the 71 live features, as in gesture_live):

  gestures right (p >= 0.5)        v4 / 62   v3 / 136   v2 / 96   total / 294   other fired / 55
  gradient boosting                55 (56*)    111        71       237 (80.6%)        12
  CNN, single net (mean, s3-5)     57.7       108.3      72.7      238.7 (81.2%)
  CNN, ensemble of 3 (s3-5)        59         113        78        250 (85.0%)        12
  CNN, ensemble of 6 (s0-5)        58         116        76        250 (85.0%)        12
  (* 56 in seg_models.py, which jitters its training copies differently)
  Old CNN (seg_models v_gru+v_deep, 3 seeds): v4 45-55 (mean 50.3), v3 80-86.

A single net ties gradient boosting; 3 nets (~95k weights, ~95 KB int8) beat it on every held-out
set. Paired on the same 294 gestures (3-net ensemble vs gradient boosting): 36 right only for the
CNN, 23 only for gradient boosting, McNemar p = 0.12: ahead everywhere, not yet significant.
Caveat: the input / band-dropout choices were made looking at v3 and checked on v4 / v2.
"""

import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import seg_models as S  # noqa: E402

ROOT = S.ROOT
D = os.path.join(ROOT, "data", "jack")
NB = S.NB
V4 = ["20261203_094111_eaton-classroom", "20261203_095659_eaton-classroom", "20261203_100811_eaton-classroom"]
V3 = ["20261203_015328_apartment", "20261203_020558_apartment", "20261203_021419_apartment",
      "20261203_022129_apartment", "20261203_030714_apartment"]
V2 = ["20261202_235130_apartment", "20261203_002702_apartment"]
ALL = V4 + V2 + V3                                  # the 40 MHz rig sessions
HOLD = {"v4": V4, "v3": V3, "v2": V2}
OLD = ["20261202_225958_apartment", "20261202_230823_apartment", "20261202_224804_apartment",
       "20261202_225654_apartment", "20261124_180510_apartment-alone", "20261124_223720_apartment-alone",
       "20261124_232628_apartment-alone", "20261124_190623_apartment-alone", "20261124_221340_apartment-alone",
       "20261124_221826_apartment-alone", "20261124_222119_apartment-alone", "20261124_223141_apartment-alone"]
CFG = dict(win="var", phase=False, hybrid=False, norm="session")
HP = dict(pool="gru", depth=5)                      # seg_models "v_gru+v_deep"
FLIP, GAIN, BDROP, PRE_W, EPOCHS = 0.5, 0.9, 0.5, 0.5, 20
BANDS = 4                                           # the 16 amplitude bands averaged into this many
OFFS = [(a, b) for a in (-0.15, 0.0, 0.15) for b in (-0.15, 0.0, 0.15)]
NG = 8                                              # subcarrier groups for the |change| channels


# ------------------------------------------------------------------ windows
def sub_grid(path):
    """Per-subcarrier amplitude (per-packet normalized) on seg_models' 50 Hz grid."""
    cp = os.path.join(S.CACHE, f"sub_{S.name(path)}_v1.npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return z["sub"], float(z["g0"])
    s = S.A.Session(path)
    g = np.arange(s.t[0], s.t[-1], 1 / S.FS)
    sub = np.stack([np.interp(g, s.t, s.amp[:, k]) for k in range(s.amp.shape[1])], 1).astype(np.float32)
    g0 = float(g[0] + s.t0)
    os.makedirs(S.CACHE, exist_ok=True)
    np.savez_compressed(cp, sub=sub, g0=g0)
    return sub, g0


def absdev(sub, g0, start, end):
    """(160, 9) mean |change from the window start| per subcarrier group (+ all), same span as S.cut."""
    a = start - 0.5
    b = min(max(end + 0.5, a + 1.5), a + 8.0)
    ia, ib = (a - g0) * S.FS, (b - g0) * S.FS
    if ia < 0 or ib >= len(sub) - 1:
        return None
    src = np.linspace(ia, ib, S.TV)
    i0 = np.floor(src).astype(int)
    w = (src - i0)[:, None]
    x = sub[i0] * (1 - w) + sub[i0 + 1] * w
    rel = np.abs(x - x[:max(3, len(x) // 20)].mean(0))
    groups = np.array_split(np.arange(sub.shape[1]), NG)
    return np.c_[np.stack([rel[:, g].mean(1) for g in groups], 1), rel.mean(1)].astype(np.float32)


def _session(path):
    Sg = S.session_grid(path)
    X, g0x = S.channels(Sg, False, "session"), float(Sg["g0"])
    sub, g0s = sub_grid(path)
    segs = S.segments(path)
    ref = np.concatenate([r for r in (absdev(sub, g0s, d["start"], d["end"]) for d in segs) if r is not None])
    return X, g0x, sub, g0s, segs, ref.mean(0), ref.std(0) + 1e-6


def build(path, train, rng):
    """S.build's windows (16 bands + motion + RSSI; same segments and random jitter) + the 9
    |change| channels rescaled by the session's own statistics -> (n, 160, 27)."""
    X, g0x, sub, g0s, segs, mu, sd = _session(path)
    F_all = np.stack([d["x_quiet"] for d in segs])
    fmu, fsd = F_all.mean(0), F_all.std(0) + 1e-6
    W, F, y, ids = [], [], [], []
    for j, d in enumerate(segs):
        jit = ([(0, 0)] if not train else
               [(rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)) for _ in range(5 if d["c"] < 3 else 2)])
        for js, je in jit:
            w = S.cut(X, g0x, d["start"] + js, d["end"] + je, "var")
            if w is None:
                continue
            e = absdev(sub, g0s, d["start"] + js, d["end"] + je)
            if e is None:
                e = np.zeros((S.TV, NG + 1), np.float32) + mu
            W.append(np.c_[w, (e - mu) / sd].astype(np.float32))
            F.append(np.r_[(d["x_quiet"] - fmu) / fsd, d["end"] - d["start"]])
            y.append(d["c"])
            ids.append(j)
    return (np.array(W, np.float32), np.array(F, np.float32), np.array(y), np.array(ids), segs)


def net_input(xb):
    """(B, 160, 27) stored windows -> (B, 160, 17) network input: the 16 amplitude bands averaged
    into 4, motion, RSSI, 9 |change| channels, then RSSI and motion rescaled to the window's own
    min..max."""
    add = []
    for c in (NB + 1, NB):
        r = xb[:, :, c]
        lo, hi = r.min(1, keepdims=True), r.max(1, keepdims=True)
        add.append((r - lo) / (hi - lo + 1e-3) * 2 - 1)
    amp = [xb[:, :, g].mean(2, keepdims=True) for g in np.array_split(np.arange(NB), BANDS)]
    return np.concatenate(amp + [xb[:, :, NB:]] + [a[:, :, None] for a in add], 2).astype(np.float32)


# ------------------------------------------------------------------ data (cached in models/cache)
def _cached(name, make):
    cp = os.path.join(S.CACHE, name)
    if os.path.exists(cp):
        with open(cp, "rb") as f:
            return pickle.load(f)
    out = make()
    os.makedirs(S.CACHE, exist_ok=True)
    with open(cp, "wb") as f:
        pickle.dump(out, f)
    return out


def current_data():
    """{session: (training windows, 5 jittered copies per gesture; test windows)}, 40 MHz sessions."""
    def make():
        rng = np.random.default_rng(0)
        return {n: (build(os.path.join(D, n), True, rng), build(os.path.join(D, n), False, rng)) for n in ALL}
    return _cached(f"cnn_transfer_current_q{S.G.QUIET_END}_v2.pkl", make)


def old_data():
    """Training windows of the older labeled sessions (segmenting them takes ~6 min the first time)."""
    def make():
        rng = np.random.default_rng(1)
        return {n: build(os.path.join(D, n), True, rng) for n in OLD}
    return _cached(f"cnn_transfer_old_q{S.G.QUIET_END}_v2.pkl", make)


def tta_windows(name):
    """(9, N, 160, 27): the held-out session's test windows with start / end shifted by OFFS."""
    def make():
        X, g0x, sub, g0s, segs, mu, sd = _session(os.path.join(D, name))
        out = []
        for js, je in OFFS:
            W = []
            for d in segs:
                w0 = S.cut(X, g0x, d["start"], d["end"], "var")
                if w0 is None:                   # build() skipped it too
                    continue
                w = S.cut(X, g0x, d["start"] + js, d["end"] + je, "var")
                e = absdev(sub, g0s, d["start"] + js, d["end"] + je)
                if w is None or e is None:
                    w, e = w0, absdev(sub, g0s, d["start"], d["end"])
                W.append(np.c_[w, (e - mu) / sd])
            out.append(np.array(W, np.float32))
        return np.stack(out)
    return _cached(f"cnn_transfer_tta_{name}_q{S.G.QUIET_END}_v2.pkl", make)


# ------------------------------------------------------------------ training
def augment(w, rng, bg):
    w = S.augment(w, rng, bg, HP)                       # warp, band gain, background, mask, noise
    n0 = max(3, len(w) // 20)                           # gesture strength
    base = w[:n0].mean(0)
    w = (base + (w - base) * np.exp(rng.uniform(-GAIN, GAIN))).astype(np.float32)
    if rng.random() < BDROP:                            # band dropout: all amplitude bands off
        w = w.copy()
        w[:, :NB] = 0
    if rng.random() < FLIP:                             # time reversal
        w = w[::-1].copy()
    return w


def device():
    """The GPU when PyTorch can use one, else the CPU."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fit(W, F, y, Wp, Fp, yp, seed, wp=None):
    """seg_models.fit_net's loop (deep supervision, class weights, cosine lr, AdamW) with the
    augmentation above and the extra windows (Wp, Fp, yp) mixed in at sampling weight wp (one per
    window; default PRE_W for all, i.e. the older sessions). Trains on the GPU when there is one;
    augmentation stays on the CPU. Returns predict(W, F)."""
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = device()
    Fx = F[:, -1:]                                      # duration (s)
    fmu, fsd = Fx.mean(0), Fx.std(0) + 1e-6
    net = S.make_net(net_input(W[:1]).shape[2], 1, HP).to(dev)
    bg = W[y == 3]
    Wa, Fa, ya = np.concatenate([W, Wp]), np.concatenate([Fx, Fp[:, -1:]]), np.concatenate([y, yp])
    pw = np.r_[np.ones(len(y)), np.full(len(yp), PRE_W) if wp is None else wp]
    pw /= pw.sum()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    cnt = np.bincount(ya, minlength=4).astype(float)
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(len(ya) / (4 * np.maximum(cnt, 1)), dtype=torch.float32,
                                                          device=dev))
    eye = np.eye(4, dtype=np.float32)
    bs, nb = 64, (len(ya) + 63) // 64
    for ep in range(EPOCHS):
        net.train()
        for _ in range(nb):
            b = rng.choice(len(ya), bs, p=pw)
            xb = np.stack([augment(Wa[i], rng, bg) for i in b])
            fb = ((Fa[b] - fmu) / fsd).astype(np.float32)
            xb = torch.tensor(net_input(xb).transpose(0, 2, 1).copy(), device=dev)
            tb = torch.tensor(eye[ya[b]], device=dev)
            comb, lc, lf = net(xb, torch.tensor(fb, device=dev), all_heads=True)
            loss = lossf(comb, tb) + 0.5 * (lossf(lc, tb) + lossf(lf, tb))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    net.eval()

    def predict(Wt, Ft):
        with torch.no_grad():
            out = net(torch.tensor(net_input(Wt).transpose(0, 2, 1).copy(), device=dev),
                      torch.tensor(((Ft[:, -1:] - fmu) / fsd).astype(np.float32), device=dev))
            return torch.softmax(out, 1).cpu().numpy()
    predict.net, predict.fnorm = net, (fmu, fsd)
    return predict


def run_fold(args):
    held, seed, threads, tta = args
    import torch
    torch.set_num_threads(threads)
    cur, old = current_data(), old_data()
    tr = [cur[n][0] for n in ALL if n != held]
    W, F, y = (np.concatenate([t[i] for t in tr]) for i in range(3))
    Wp, Fp, yp = (np.concatenate([old[n][i] for n in OLD]) for i in range(3))
    Wt, Ft = cur[held][1][:2]
    t0 = time.time()
    predict = fit(W, F, y, Wp, Fp, yp, seed)
    P = np.mean([predict(w, Ft) for w in tta_windows(held)], 0) if tta else predict(Wt, Ft)
    return held, seed, P, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", default="v4", choices=list(HOLD))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tta", action="store_true", help="average 9 jittered test windows")
    a = ap.parse_args()
    hold = HOLD[a.hold]
    cur = current_data()
    old_data()
    if a.tta:
        for h in hold:
            tta_windows(h)
    from concurrent.futures import ProcessPoolExecutor
    P = {}
    with ProcessPoolExecutor(a.jobs) as ex:
        for h, s, p, dt in ex.map(run_fold, [(h, s, a.threads, a.tta) for s in a.seeds for h in hold]):
            P[h, s] = p
            Wt, Ft, yt, idt, segs = cur[h][1]
            r = S.evaluate(p, yt, idt, segs)
            print(f"  seed {s} {h}: {r[0]}/{r[1]} gestures, other fired {r[2]}/{r[3]}  ({dt:.0f} s)", flush=True)

    def total(get):
        t = np.zeros(4, int)
        for h in hold:
            Wt, Ft, yt, idt, segs = cur[h][1]
            t += S.evaluate(get(h), yt, idt, segs)[:4]
        return t
    for h in hold:                                      # gradient boosting on the live features
        tr = [cur[n][0] for n in ALL if n != h]
        F, y = np.concatenate([t[1] for t in tr]), np.concatenate([t[2] for t in tr])
        P["hgb", h] = S.fit_hgb(F[:, :-1], y)(cur[h][1][1][:, :-1])
    rows = [("gradient boosting (live features)", total(lambda h: P["hgb", h]))]
    rows += [(f"CNN seed {s}", total(lambda h, s=s: P[h, s])) for s in a.seeds]
    if len(a.seeds) > 1:
        rows.append((f"CNN ensemble of {len(a.seeds)} seeds",
                     total(lambda h: np.mean([P[h, s] for s in a.seeds], 0))))
    print(f"\n{'model':36s} {'gestures right':>16s} {'other fired':>12s}")
    for k, (c, n, f, no) in rows:
        print(f"{k:36s} {c:5d}/{n:<4d} {c / n:5.1%} {f:5d}/{no}")


if __name__ == "__main__":
    main()
