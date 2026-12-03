"""CNN / hybrid gesture models on raw CSI windows (40 MHz rig sessions).

    python tools/experiments/cnn.py compare S1 S2 ... [--extra OLD ...] [--configs base norm hybrid]
    python tools/experiments/cnn.py train   S1 S2 ... [--extra OLD ...] --config hybrid   # -> models/cnn.pt

Window: 5 s from 0.5 s before the movement starts, resampled to 50 Hz (250 steps).
Input representations (CONFIGS[...]["rep"]):
  rel    amplitude change from the room's steady state (trailing 10 s median) in 16 bands
  norm   per-packet-normalized amplitude in 16 bands, minus the window's first 0.5 s
         (what the handcrafted features see)
  both + motion / quiet floor + RSSI change channels.
Per-session rescaling ("sess"): every channel z-scored with the session's own statistics
(live: running statistics over the last minutes). Worth +9-19 points for handcrafted features.
Hybrid ("hybrid"): a conv branch on the window + a dense branch on the handcrafted features
(analyze_session.features on the same window, + RSSI drop), joined before the classifier.
Training windows: each gesture rep at start offsets -0.8..+0.3 s around the onset + "other"
windows from still blocks, near-miss, free movement and rests. Augmentation: time warp,
per-band gain, noise, time masking, background mixing.
"""

import argparse
import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import analyze_session as A  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(ROOT, "models", "cache")
FS, WIN_S, LEAD_S = 50.0, 5.0, 0.5
T = int(FS * WIN_S)
CLASSES = ["swipe", "swipe_back", "palm", "other"]
OFFSETS = np.arange(-0.3, 0.81, 0.1)
OTHER_LABELS = ("still", "other", "none", "empty", "rest")
N_BANDS = 16
CONFIGS = {
    "base":   dict(rep="rel", sess=False, hybrid=False),
    "norm":   dict(rep="norm", sess=True, hybrid=False),
    "hybrid": dict(rep="norm", sess=True, hybrid=True),
    "rel+sess+hybrid": dict(rep="rel", sess=True, hybrid=True),
}


def session_name(p):
    return os.path.basename(os.path.normpath(p))


def band_mean(x):
    groups = np.array_split(np.arange(x.shape[-1]), N_BANDS)
    return np.stack([x[..., g].mean(-1) for g in groups], -1)


def bands(W):
    """(..., 116) full-subcarrier window -> (..., 18) band means + motion + RSSI (live use)."""
    return np.concatenate([band_mean(W[..., :-2]), W[..., -2:]], -1).astype(np.float32)


def trailing_median(x, n):
    out = np.empty_like(x)
    for i in range(0, len(x), 10):
        out[i:i + 10] = np.median(x[max(0, i - n):i + 1], 0)
    return out


# ------------------------------------------------------------------ data
def session_arrays(path):
    """Session on a uniform 50 Hz grid: dict of per-step arrays + trials."""
    cp = os.path.join(CACHE, f"cnn_{session_name(path)}_v2.npz")
    if os.path.exists(cp):
        z = np.load(cp, allow_pickle=True)
        d = {k: z[k] for k in z.files if k != "trials"}
        d["trials"] = list(z["trials"])
        return d
    s = A.Session(path)
    for tr in s.trials:
        tr["onset"], _ = A.find_onset(s, tr)
    g = np.arange(s.t[0], s.t[-1], 1 / FS)
    amp = np.stack([np.interp(g, s.t, s.amp[:, k]) for k in range(s.amp.shape[1])], 1)
    mot = np.interp(g, s.t, s.motion)
    rssi = np.interp(g, s.t, s.rssi.astype(float))
    lab = s.label[np.clip(np.searchsorted(s.t, g), 0, len(s.t) - 1)]
    n = int(10 * FS)
    rel = amp / (trailing_median(amp, n) + 1e-6) - 1
    floor = np.repeat([np.percentile(mot[max(0, i - n):i + 1], 30) for i in range(0, len(mot), 10)], 10)[:len(mot)]
    rrel = rssi - trailing_median(rssi[:, None], n)[:, 0]
    out = dict(rel=band_mean(rel).astype(np.float32), amp=band_mean(amp).astype(np.float32),
               mot=(mot / (floor + 1e-6)).astype(np.float32), mot_raw=mot.astype(np.float32),
               rrel=rrel.astype(np.float32), lab=lab, t0=np.float64(g[0]))
    trials = [dict(label=tr["label"], trial=tr["trial"], go_start=tr["go_start"], go_end=tr["go_end"],
                   onset=tr["onset"]) for tr in s.trials if tr["label"] in ("swipe", "swipe_back", "palm")]
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(cp, trials=np.array(trials, dtype=object), **out)
    out["trials"] = trials
    return out


def make_input(S, rep, sess):
    """(T_total, 18) input channels for the whole session."""
    X = np.c_[S["rel"] if rep == "rel" else S["amp"], S["mot"], S["rrel"]]
    if sess:
        X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return X.astype(np.float32)


def window_features(S, i):
    """Handcrafted features for the window starting at grid index i (analyze_session.features)."""
    r = S["rrel"][i:i + T]
    return np.r_[A.features(S["amp"][i:i + T], S["mot_raw"][i:i + T]), r.min(), r.mean(), (r < -6).mean()]


def windows(path, cfg, train):
    """(X windows (n, T, 18), F features (n, nf), y, kind) for one session."""
    S = session_arrays(path)
    X = make_input(S, cfg["rep"], cfg["sess"])
    lab, trials, t0 = S["lab"], S["trials"], float(S["t0"])
    starts, y, kind = [], [], []
    for tr in trials:
        on = tr["onset"] if tr["onset"] is not None else tr["go_start"]
        for off in (OFFSETS if train else [0.0]):
            i = int(round((on - LEAD_S - off - t0) * FS))
            if 0 <= i and i + T <= len(X):
                starts.append(i)
                y.append(CLASSES.index(tr["label"]))
                kind.append(f"g{tr['trial']}")
    busy = np.zeros(len(lab), bool)
    for tr in trials:
        a, b = int((tr["go_start"] - 1.0 - t0) * FS), int((tr["go_end"] + 1.0 - t0) * FS)
        busy[max(0, a):max(0, b)] = True
    ok = np.isin(lab, OTHER_LABELS) & ~busy
    step, i = int(FS * (1.0 if train else 2.5)), 0
    while i + T <= len(lab):
        if ok[i:i + T].all():
            starts.append(i)
            y.append(CLASSES.index("other"))
            kind.append(str(collections.Counter(lab[i:i + T]).most_common(1)[0][0]))
            i += step
        else:
            i += int(FS * 0.5)
    W = np.stack([X[i:i + T] for i in starts]).astype(np.float32)
    if cfg["rep"] == "norm":                      # change from the window's first 0.5 s
        W[:, :, :N_BANDS] -= W[:, :int(0.5 * FS), :N_BANDS].mean(1, keepdims=True)
    F = np.stack([window_features(S, i) for i in starts]).astype(np.float32)
    if cfg["sess"]:                               # per-session rescaling of the features too
        allF = np.stack([window_features(S, i) for i in range(0, len(X) - T, int(FS * 2))])
        F = (F - allF.mean(0)) / (allF.std(0) + 1e-6)
    return W, F.astype(np.float32), np.array(y), np.array(kind)


# ------------------------------------------------------------------ model
def make_net(c_in=N_BANDS + 2, n_feat=0, n_out=len(CLASSES)):
    import torch
    import torch.nn as nn

    def block(a, b, k, s):
        return nn.Sequential(nn.Conv1d(a, b, k, s, k // 2, bias=False), nn.BatchNorm1d(b), nn.ReLU())

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(block(c_in, 16, 7, 2), block(16, 24, 5, 2), block(24, 32, 5, 2))
            self.pool = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten())
            self.feat = nn.Sequential(nn.Linear(n_feat, 32), nn.ReLU(), nn.Dropout(0.3)) if n_feat else None
            self.drop = nn.Dropout(0.5)
            self.head = nn.Linear(32 + (32 if n_feat else 0), n_out)

        def forward(self, x, f=None):
            h = self.pool(self.conv(x))
            if self.feat is not None:
                h = torch.cat([h, self.feat(f)], 1)
            return self.head(self.drop(h))

    return Net()


def augment(w, rng, background=None):
    f = rng.uniform(0.85, 1.15)
    src = np.clip(np.arange(T) * f + rng.uniform(0, max(0, T - T * f)), 0, T - 1)
    w = np.stack([np.interp(src, np.arange(T), w[:, c]) for c in range(w.shape[1])], 1)
    w[:, :N_BANDS] *= rng.uniform(0.8, 1.2, N_BANDS)
    if background is not None and len(background) and rng.random() < 0.5:
        w = w + rng.uniform(0.3, 0.7) * background[rng.integers(len(background))]
    if rng.random() < 0.5:
        n = int(rng.uniform(0.3, 1.0) * FS)
        a = rng.integers(0, T - n)
        w[a:a + n] = 0.0
    return (w + rng.normal(0, 0.02, w.shape)).astype(np.float32)


def fit(W, F, y, hybrid, epochs=15, seed=0, verbose=""):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mu, sd = W.reshape(-1, W.shape[2]).mean(0), W.reshape(-1, W.shape[2]).std(0) + 1e-6
    fmu, fsd = F.mean(0), F.std(0) + 1e-6
    net = make_net(W.shape[2], F.shape[1] if hybrid else 0)
    background = W[y == CLASSES.index("other")]
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    counts = np.bincount(y, minlength=len(CLASSES)).astype(float)
    lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(len(y) / (len(CLASSES) * np.maximum(counts, 1)),
                                                          dtype=torch.float32))
    for ep in range(epochs):
        net.train()
        order, tot = rng.permutation(len(y)), 0.0
        for k in range(0, len(order), 64):
            b = order[k:k + 64]
            xb = np.stack([augment(W[i], rng, background) for i in b])
            xb = torch.tensor(((xb - mu) / sd).transpose(0, 2, 1).astype(np.float32))
            fb = torch.tensor(((F[b] - fmu) / fsd).astype(np.float32)) if hybrid else None
            loss = lossf(net(xb, fb), torch.tensor(y[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        sched.step()
        if verbose:
            print(f"   {verbose}epoch {ep + 1}/{epochs}: loss {tot / len(y):.3f}", flush=True)
    net.eval()
    return net, dict(mu=mu, sd=sd, fmu=fmu, fsd=fsd, hybrid=hybrid)


def predict(net, norm, W, F):
    import torch
    with torch.no_grad():
        x = torch.tensor(((W - norm["mu"]) / norm["sd"]).transpose(0, 2, 1).astype(np.float32))
        f = torch.tensor(((F - norm["fmu"]) / norm["fsd"]).astype(np.float32)) if norm["hybrid"] else None
        return torch.softmax(net(x, f), 1).numpy()


# ------------------------------------------------------------------ evaluation
def score(P, y):
    pred = P.argmax(1)
    g = y < 3
    fired = (pred < 3) & (P.max(1) >= 0.5) & (y == 3)
    return dict(ok=int((pred[g] == y[g]).sum()), n=int(g.sum()), fp=int(fired.sum()), n_other=int((y == 3).sum()),
                cm=np.bincount(y * 4 + pred, minlength=16).reshape(4, 4))


def sanity_split(data):
    """Within-session check: every 3rd gesture trial and every 3rd other window of every
    session held out, the rest trained on."""
    tr, te = [[], [], []], [[], [], []]
    for (W, F, y, kind), (Wt, Ft, yt, kt) in data.values():
        g_ids = sorted({k for k in kt if k.startswith("g")}, key=lambda s: int(s[1:]))
        test_g = set(g_ids[::3])
        keep = np.array([(k not in test_g) if k.startswith("g") else (i % 3 != 0) for i, k in enumerate(kind)])
        sel = np.array([(k in test_g) if k.startswith("g") else (i % 3 == 0) for i, k in enumerate(kt)])
        for dst, src, m in ((tr, (W, F, y), keep), (te, (Wt, Ft, yt), sel)):
            for j in range(3):
                dst[j].append(src[j][m])
    return [np.concatenate(x) for x in tr], [np.concatenate(x) for x in te]


def compare(paths, extra, names, epochs):
    rows = []
    for name in names:
        cfg = CONFIGS[name]
        data = {p: (windows(p, cfg, True), windows(p, cfg, False)) for p in list(paths) + list(extra)}
        (W, F, y), (Wt, Ft, yt) = sanity_split(data)
        net, norm = fit(W, F, y, cfg["hybrid"], epochs, verbose=f"{name} sanity ")
        s = score(predict(net, norm, Wt, Ft), yt)
        tot, cm, per = collections.Counter(), np.zeros((4, 4), int), []
        for k, p in enumerate(paths):
            W = np.concatenate([data[q][0][0] for q in data if q != p])
            F = np.concatenate([data[q][0][1] for q in data if q != p])
            y = np.concatenate([data[q][0][2] for q in data if q != p])
            net, norm = fit(W, F, y, cfg["hybrid"], epochs, verbose=f"{name} fold {k + 1}/{len(paths)} ")
            Wt, Ft, yt, _ = data[p][1]
            r = score(predict(net, norm, Wt, Ft), yt)
            per.append(r["ok"] / r["n"])
            cm += r["cm"]
            tot.update({k2: v for k2, v in r.items() if k2 != "cm"})
            print(f"{name}: held out {session_name(p)}: gestures {r['ok']}/{r['n']} = {r['ok'] / r['n']:.0%}, "
                  f"other fired {r['fp']}/{r['n_other']}", flush=True)
        rows.append((name, s["ok"] / s["n"], np.mean(per), tot["fp"] / tot["n_other"], cm))
        print(f"== {name}: within-session sanity {s['ok'] / s['n']:.0%}; held-out mean {np.mean(per):.0%}; "
              f"other fired {tot['fp']}/{tot['n_other']}", flush=True)
    print("\nSUMMARY")
    print(f"{'config':18s} {'sanity':>7s} {'held-out':>9s} {'other fired':>12s}")
    for name, s, h, fp, cm in rows:
        print(f"{name:18s} {s:7.0%} {h:9.0%} {fp:12.1%}")
    for name, s, h, fp, cm in rows:
        print(f"\n{name} held-out confusion (rows true, cols predicted):\n   " + "".join(f"{c[:10]:>12s}" for c in CLASSES))
        for c, r in zip(CLASSES, cm):
            print(f"   {c[:10]:10s}" + "".join(f"{v:12d}" for v in r))


def train_final(paths, name, out, epochs):
    import torch
    cfg = CONFIGS[name]
    parts = [windows(p, cfg, True) for p in paths]
    W, F, y = (np.concatenate([q[i] for q in parts]) for i in range(3))
    print(f"training {name} on {len(y)} windows: {dict(collections.Counter(CLASSES[i] for i in y))}")
    net, norm = fit(W, F, y, cfg["hybrid"], epochs, verbose="final ")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(dict(state=net.state_dict(), norm=norm, config=name, cfg=cfg, classes=CLASSES, fs=FS, win_s=WIN_S,
                    lead_s=LEAD_S, c_in=W.shape[2], n_feat=F.shape[1] if cfg["hybrid"] else 0,
                    sessions=[session_name(p) for p in paths]), out)
    print(f"saved {out} ({sum(p.numel() for p in net.parameters())} weights)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["compare", "train"])
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--configs", nargs="*", default=["base", "norm", "hybrid"])
    ap.add_argument("--config", default="hybrid")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("-o", "--out", default=os.path.join(ROOT, "models", "cnn.pt"))
    a = ap.parse_args()
    if a.cmd == "compare":
        compare(a.sessions, a.extra, a.configs, a.epochs)
    else:
        train_final(a.sessions + a.extra, a.config, a.out, a.epochs)


if __name__ == "__main__":
    main()
