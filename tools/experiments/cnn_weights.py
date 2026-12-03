"""Read the saved GRU CNNs (tools/experiments/cnn_inspect.py train): what inputs and filters they use.

    python tools/experiments/cnn_weights.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import cnn_inspect as I  # noqa: E402
import seg_models as M  # noqa: E402

GROUPS = {"amp bands": list(range(16)), "motion": [16], "rssi": [17]}


def acc(net, d, W):
    c, n, f, no, cm = M.evaluate(I.probs(net, d, W), d["yt"], d["idt"], d["segs"])
    return c, n, f, cm


def main():
    import torch
    np.set_printoptions(precision=2, suppress=True, linewidth=140)
    folds = [I.load(k) for k in range(3)]
    print("=== baseline (saved nets)")
    (c, n, f, no), cm = I.score(folds)
    print(f"{c}/{n} {c / n:.0%}, other fired {f}/{no}\n{cm}")

    print("\n=== input ablation: channel group replaced by 0 (its mean) on the test windows")
    for g, ch in GROUPS.items():
        tot = np.zeros(3, int)
        cms = np.zeros((4, 4), int)
        for net, d in folds:
            W = d["Wt"].copy()
            W[:, :, ch] = 0
            c, n, f, cm = acc(net, d, W)
            tot += (c, n, f)
            cms += cm
        print(f"without {g:9s}: {tot[0]}/{tot[1]} {tot[0] / tot[1]:.0%}  other fired {tot[2]}   "
              f"swipe->swipe {cms[0, 0]}, swipe_back->swipe_back {cms[1, 1]}, palm->palm {cms[2, 2]}")

    print("\n=== first conv layer: weight energy per input channel (sum of squares, % of total), per fold")
    for k, (net, d) in enumerate(folds):
        w1 = net.conv[0][0].weight.detach().numpy()          # (out, in, 7)
        e = (w1 ** 2).sum((0, 2))
        print(f"fold {k}: " + " ".join(f"{n_[:6]}={v:.0%}" for n_, v in zip(I.CH_NAMES, e / e.sum())))

    print("\n=== gradient x input saliency per channel group, by class (training sample, fold 0..2 avg)")
    sal = {c: np.zeros(18) for c in range(4)}
    for net, d in folds:
        x = torch.tensor(d["Wtr"].transpose(0, 2, 1), requires_grad=True)
        fmu, fsd = d["fnorm"]
        f = torch.tensor(((d["Ftr"][:, -1:] - fmu) / fsd).astype(np.float32))
        out = net(x, f)
        sel = out.gather(1, torch.tensor(d["ytr"])[:, None]).sum()
        sel.backward()
        s = (x.grad * x).abs().sum(2).detach().numpy()        # (n, 18)
        for c in range(4):
            sal[c] += s[d["ytr"] == c].mean(0)
    for c in range(4):
        v = sal[c] / sal[c].sum()
        print(f"{M.CLASSES[c]:10s}: amp {v[:16].sum():.0%}  motion {v[16]:.0%}  rssi {v[17]:.0%}")

    print("\n=== first-layer filters that lean hardest on RSSI (fold 0): 7 taps on rssi / motion / mean amp")
    net, d = folds[0]
    w1 = net.conv[0][0].weight.detach().numpy()
    share = (w1[:, 17] ** 2).sum(1) / (w1 ** 2).sum((1, 2))
    for j in np.argsort(-share)[:5]:
        print(f"filter {j:2d} rssi share {share[j]:.0%}: rssi {w1[j, 17]}  motion {w1[j, 16]}  amp {w1[j, :16].mean(0)}")

    print("\n=== duration branch + head (fold 0)")
    lin = net.feat[0]
    print("duration -> 32 units: weight range", lin.weight.detach().numpy().ravel().round(2)[:8], "...")
    hw = net.head.weight.detach().numpy()
    cnn_part, dur_part = np.abs(hw[:, :64]).sum(1), np.abs(hw[:, 64:]).sum(1)
    for c in range(4):
        print(f"{M.CLASSES[c]:10s} head: |w| from CNN {cnn_part[c]:.1f}, from duration branch {dur_part[c]:.1f}, "
              f"bias {net.head.bias[c].item():+.2f}")


if __name__ == "__main__":
    main()
