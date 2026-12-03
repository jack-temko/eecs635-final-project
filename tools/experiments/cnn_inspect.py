"""Train the best sweep CNN (GRU pooling) once per held-out session and save it for weight
inspection / hand editing.

    python tools/experiments/cnn_inspect.py train S1 S2 S3 --extra OLD ...   -> models/cnn_inspect/fold*.pt
    python tools/experiments/cnn_inspect.py score                          -> score the saved nets

Input channels (variable window, 160 steps over the movement +-0.5 s):
    0-15  amplitude of 16 subcarrier bands (change from the window start)
    16    motion score / room floor
    17    RSSI relative to its trailing 10 s median (the "dip" signal)
"""

import argparse
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import seg_models as M  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "models", "cnn_inspect")
CFG = os.environ.get("CNN_CFG", "v_gru")       # e.g. CNN_CFG=v_gru+v_deep
OUT = os.path.join(OUT, CFG) if CFG != "v_gru" else OUT
CH_NAMES = [f"band{b}" for b in range(M.NB)] + ["motion", "rssi"]


def config():
    if CFG not in M.CONFIGS:
        M.CONFIGS[CFG] = {**M._V, **{k: v for part in CFG.split("+") for k, v in M.CONFIGS[part].items()}}
    return M.CONFIGS[CFG]


def train(sessions, extra):
    os.makedirs(OUT, exist_ok=True)
    import torch
    cfg = config()
    allp = list(sessions) + list(extra)
    rng = np.random.default_rng(0)
    data = {p: (M.build(p, cfg, True, rng), M.build(p, cfg, False, rng)) for p in allp}
    for k, p in enumerate(sessions):
        tr = [data[q][0] for q in allp if q != p]
        W, F, y = (np.concatenate([t[i] for t in tr]) for i in range(3))
        pred = M.fit_net(W, F, y, cfg["hybrid"], hp=cfg)
        Wt, Ft, yt, idt, segs = data[p][1]
        pick = rng.choice(len(W), min(800, len(W)), replace=False)
        torch.save(pred.net.state_dict(), os.path.join(OUT, f"fold{k}.pt"))
        with open(os.path.join(OUT, f"fold{k}.pkl"), "wb") as f:
            pickle.dump(dict(session=M.name(p), fnorm=pred.fnorm, c_in=W.shape[2], n_feat=1,
                             Wt=Wt, Ft=Ft, yt=yt, idt=idt,
                             segs=[{k2: d[k2] for k2 in ("c", "trial", "start", "end")} for d in segs],
                             # a sample of training windows: edits are chosen on these, not the test set
                             Wtr=W[pick], Ftr=F[pick], ytr=y[pick]), f)
        c, n, fi, no, _ = M.evaluate(pred(Wt, Ft), yt, idt, segs)
        print(f"fold {k} ({M.name(p)}): {c}/{n}, other fired {fi}/{no}", flush=True)


def load(k):
    import torch
    with open(os.path.join(OUT, f"fold{k}.pkl"), "rb") as f:
        d = pickle.load(f)
    net = M.make_net(d["c_in"], d["n_feat"], config())
    net.load_state_dict(torch.load(os.path.join(OUT, f"fold{k}.pt")))
    net.eval()
    return net, d


def probs(net, d, W=None):
    import torch
    W = d["Wt"] if W is None else W
    fmu, fsd = d["fnorm"]
    with torch.no_grad():
        o = net(torch.tensor(W.transpose(0, 2, 1)), torch.tensor(((d["Ft"][:, -1:] - fmu) / fsd).astype(np.float32)))
    return torch.softmax(o, 1).numpy()


def score(nets_and_data):
    tot = np.zeros(4, int)
    cm = np.zeros((4, 4), int)
    for net, d in nets_and_data:
        c, n, f, no, m = M.evaluate(probs(net, d), d["yt"], d["idt"], d["segs"])
        tot += (c, n, f, no)
        cm += m
    return tot, cm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "score"])
    ap.add_argument("sessions", nargs="*")
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "train":
        train(a.sessions, a.extra)
    else:
        (c, n, f, no), cm = score([load(k) for k in range(3)])
        print(f"{c}/{n} {c / n:.0%}, other fired {f}/{no}\n{cm}")
