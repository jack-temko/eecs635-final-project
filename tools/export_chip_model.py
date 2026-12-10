"""Export the deployed CNN (models/gesture_cnn.pt) to firmware/src/chip_model.h for the receiver.

What goes on the chip, per net (3 nets, averaged like the PC):
  conv blocks with BatchNorm folded in, the bidirectional GRU (or the average pool of
  gesture_cnn_avg.pt), the duration branch and the decision head.
  Weights: int8, one scale per output channel (symmetric); biases and scales float32.
  Activations stay float32 on the chip (the ESP32-S3 has a single-precision FPU).
Also exported: the input constants (FIXED_MU/SD, the |change| prior, the duration scaling, the
confidence cutoff) and test windows with the expected outputs, which the firmware's SELFTEST
command checks on the chip.

    python tools/export_chip_model.py                       # models/gesture_cnn.pt
    python tools/export_chip_model.py --model models/gesture_cnn_avg.pt
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "experiments"))
import gesture_cnn as C  # noqa: E402

OUT = os.path.join(C.ROOT, "firmware", "src", "chip_model.h")
TEST_SESSION = "20261209_203438_leep-study-room"        # meg: in training; any windows do for SELFTEST


def q8(w):
    """int8 per output row (first axis), symmetric: (int8 array, float32 scales)."""
    w = np.asarray(w, np.float64)
    m = np.abs(w.reshape(len(w), -1)).max(1)
    s = np.where(m > 0, m / 127.0, 1.0)
    q = np.clip(np.round(w / s.reshape((-1,) + (1,) * (w.ndim - 1))), -127, 127).astype(np.int8)
    return q, s.astype(np.float32)


def export_net(sd, hp):
    """state dict -> list of layers {kind, ...} with folded / quantized weights."""
    f = lambda k: sd[k].detach().cpu().numpy().astype(np.float64)  # noqa: E731
    depth = hp.get("depth", 3)
    layers = []
    width = hp.get("width", 16)
    chans = [width, int(width * 1.5), width * 2] + [width * 2] * max(0, depth - 3)
    for i in range(depth):
        w = f(f"conv.{i}.0.weight")
        g = f(f"conv.{i}.1.weight") / np.sqrt(f(f"conv.{i}.1.running_var") + 1e-5)
        b = f(f"conv.{i}.1.bias") - f(f"conv.{i}.1.running_mean") * g
        k = w.shape[2]
        s, d = (2 if i < 3 else 1), (1 if i < 3 else 2 ** (i - 2))
        q, sc = q8(w * g[:, None, None])
        layers.append(dict(kind="conv", q=q, s=sc, b=b.astype(np.float32), cin=w.shape[1], cout=w.shape[0], k=k,
                           stride=s, pad=d * (k // 2), dil=d))
        assert w.shape[0] == chans[i]
    gru = hp.get("pool", "avg") == "gru"
    if gru:
        for sfx in ("", "_reverse"):
            for part in ("ih", "hh"):
                q, sc = q8(f(f"pool.rnn.weight_{part}_l0{sfx}"))
                layers.append(dict(kind="lin", q=q, s=sc, b=f(f"pool.rnn.bias_{part}_l0{sfx}").astype(np.float32)))
    q, sc = q8(f("feat.0.weight"))
    layers.append(dict(kind="lin", q=q, s=sc, b=f("feat.0.bias").astype(np.float32)))
    q, sc = q8(f("head.weight"))
    layers.append(dict(kind="lin", q=q, s=sc, b=f("head.bias").astype(np.float32)))
    return dict(gru=gru, layers=layers)


# ------------------------------------------------------------------ the chip's math, in numpy
def _conv(x, L):
    W = L["q"].astype(np.float64) * L["s"][:, None, None].astype(np.float64)
    cin, n = x.shape
    p, d, k, s = L["pad"], L["dil"], L["k"], L["stride"]
    xp = np.zeros((cin, n + 2 * p))
    xp[:, p:p + n] = x
    lo = (n + 2 * p - d * (k - 1) - 1) // s + 1
    y = np.empty((L["cout"], lo))
    for t in range(lo):
        cols = xp[:, t * s + np.arange(k) * d]                 # (cin, k)
        y[:, t] = np.tensordot(W, cols, axes=([1, 2], [0, 1]))
    return np.maximum(y + L["b"][:, None], 0)


def _lin(L, v):
    return (L["q"].astype(np.float64) * L["s"][:, None]) @ v + L["b"]


def _gru(seq, ih, hh):
    H = hh["q"].shape[1]
    h = np.zeros(H)
    sg = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
    for x in seq:
        gi, gh = _lin(ih, x), _lin(hh, h)
        r, z = sg(gi[:H] + gh[:H]), sg(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        h = (1 - z) * n + z * h
    return h


def ref_forward(net, x, f):
    """Logits of one net, int8 weights / float activations, as the firmware computes them."""
    z = x.astype(np.float64)
    convs = [L for L in net["layers"] if L["kind"] == "conv"]
    lins = [L for L in net["layers"] if L["kind"] == "lin"]
    for L in convs:
        z = _conv(z, L)
    if net["gru"]:
        seq = z.T
        h = np.r_[_gru(seq, lins[0], lins[1]), _gru(seq[::-1], lins[2], lins[3])]
        lins = lins[4:]
    else:
        h = z.mean(1)
    h2 = np.maximum(_lin(lins[0], np.array([f], np.float64)), 0)
    return _lin(lins[1], np.r_[h, h2])


def softmax(v):
    e = np.exp(v - v.max())
    return e / e.sum()


# ------------------------------------------------------------------ header
def carr(name, a, ctype, fmt, per_line=16):
    a = np.asarray(a).ravel()
    body = ",\n    ".join(", ".join(fmt(v) for v in a[i:i + per_line]) for i in range(0, len(a), per_line))
    return f"static const {ctype} {name}[{len(a)}] = {{\n    {body}\n}};\n"


def F32(v):
    t = f"{float(v):.9g}"
    return (t if any(c in t for c in ".eE") else t + ".0") + "f"


F64 = lambda v: f"{float(v):.17g}"  # noqa: E731
I8 = lambda v: str(int(v))  # noqa: E731


def main():
    import torch
    import seg_models as S
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=C.MODEL)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    b = torch.load(a.model, map_location="cpu", weights_only=False)
    hp = b["hp"]
    nets = [export_net(sd, hp) for sd in b["state_dicts"]]
    fmu, fsd = (float(np.asarray(v).ravel()[0]) for v in b["fnorm"])
    mu0, ex2 = (np.asarray(v, np.float64) for v in b["prior"])

    # test windows (training-time inputs of one session) and what the nets should say
    tnets = []
    for sd in b["state_dicts"]:
        net = S.make_net(b["c_in"], 1, hp)
        net.load_state_dict(sd)
        tnets.append(net.eval())
    path = C.sessions()[TEST_SESSION][0]
    W, Fd, y, ids, segs = C.normalized(C.session_raw(path), b["prior"], "test")
    pick = [int(np.flatnonzero(y == c)[0]) for c in range(4) if (y == c).any()][:4]
    X = C.net_input(W[pick]).transpose(0, 2, 1).copy()                 # (n, 17, 160)
    Fn = ((Fd[pick, -1:] - fmu) / fsd).astype(np.float32)[:, 0]
    with torch.no_grad():
        pt = np.mean([torch.softmax(n(torch.tensor(X), torch.tensor(Fn[:, None])), 1).numpy() for n in tnets], 0)
    pq = np.array([np.mean([softmax(ref_forward(n, X[i], Fn[i])) for n in nets], 0) for i in range(len(pick))])
    print(f"test windows {len(pick)}: int8-weight reference vs PyTorch float, max |p diff| {np.abs(pq - pt).max():.2e}, "
          f"same class {np.mean(pq.argmax(1) == pt.argmax(1)):.0%}")

    nparams = sum(L["q"].size for L in nets[0]["layers"])
    nbytes = sum(L["q"].size + 4 * (L["s"].size + L["b"].size) for n in nets for L in n["layers"])
    out = [f"// Generated by tools/export_chip_model.py from {os.path.basename(a.model)} "
           f"(trained {b.get('trained', '?')}) on {time.strftime('%Y-%m-%d %H:%M')}. Do not edit.\n",
           "#pragma once\n#include <stdint.h>\n#include \"chip_infer.h\"\n\n",
           f"#define CHIP_NNETS {len(nets)}\n#define CHIP_GRU {int(nets[0]['gru'])}\n",
           f"#define CHIP_PARAMS_PER_NET {nparams}\n#define CHIP_MODEL_BYTES {nbytes}\n",
           f"#define CHIP_MODEL_NAME \"{os.path.basename(a.model)} {b.get('trained', '')}\"\n",
           f"#define CHIP_MIN_CONF {F32(b.get('min_conf', C.MIN_CONF))}\n",
           f"#define CHIP_FMU {F32(fmu)}\n#define CHIP_FSD {F32(fsd)}\n\n",
           carr("CHIP_FIXED_MU", C.FIXED_MU, "float", F32), carr("CHIP_FIXED_SD", C.FIXED_SD, "float", F32),
           carr("CHIP_PRIOR_MU", mu0, "double", F64), carr("CHIP_PRIOR_EX2", ex2, "double", F64), "\n"]
    for ni, n in enumerate(nets):
        for li, L in enumerate(n["layers"]):
            p = f"N{ni}L{li}"
            out += [carr(p + "_Q", L["q"], "int8_t", I8, 32), carr(p + "_S", L["s"], "float", F32),
                    carr(p + "_B", L["b"], "float", F32)]
    out.append("\nstatic const chip_net_t CHIP_NETS[CHIP_NNETS] = {\n")
    for ni, n in enumerate(nets):
        convs = [(li, L) for li, L in enumerate(n["layers"]) if L["kind"] == "conv"]
        lins = [(li, L) for li, L in enumerate(n["layers"]) if L["kind"] == "lin"]
        cs = ", ".join(f"{{N{ni}L{li}_Q, N{ni}L{li}_S, N{ni}L{li}_B, {L['cin']}, {L['cout']}, {L['k']}, {L['stride']}, "
                       f"{L['pad']}, {L['dil']}}}" for li, L in convs)
        ls = ", ".join(f"{{N{ni}L{li}_Q, N{ni}L{li}_S, N{ni}L{li}_B, {L['q'].shape[0]}, {L['q'].shape[1]}}}"
                       for li, L in lins)
        out.append(f"    {{{int(n['gru'])}, {len(convs)}, {{{cs}}}, {len(lins)}, {{{ls}}}}},\n")
    out.append("};\n\n")
    out += [f"#define CHIP_TEST_N {len(pick)}\n", carr("CHIP_TEST_X", X, "float", F32, 8),
            carr("CHIP_TEST_F", Fn, "float", F32), carr("CHIP_TEST_P", pq, "float", F32),
            carr("CHIP_TEST_PT", pt, "float", F32)]
    with open(a.out, "w", newline="\n") as fh:
        fh.write("".join(out))
    print(f"wrote {a.out}: {len(nets)} nets ({'GRU' if nets[0]['gru'] else 'average pool'}), {nparams} weights "
          f"per net, {nbytes / 1024:.1f} KB in flash")


if __name__ == "__main__":
    main()
