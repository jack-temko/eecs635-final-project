"""Event viewer: step through every movement of every session and see what the CNN made of it.

    python tools/event_viewer.py                 # all rig sessions -> models/event_viewer.html
    python tools/event_viewer.py S1 S2 ...       # just these (the others still train the nets)

For each session a CNN is trained on all the OTHER sessions (cached in models/viewer/), so
every event is judged by a network that never saw it, the same honest test as the
held-out results in docs/project_log.md. The network is the best from the CNN sweep: 5 conv
layers (3 strided, 2 dilated), a bidirectional GRU, per-window input rescaling
(tools/experiments/seg_models.py, config v_gru+v_deep+n_window).

For each event the page shows four diagrams, and text generated from the numbers walks
through each one relative to the rest of that session:
  1. what it sees      amplitude bands (heatmap), motion and RSSI (lines), RSSI dips marked
  2. where it looked   gradient x input over time per input group
  3. detectors         the 32 channels of the last conv layer over time
  4. thinking          class probabilities as the forward GRU reads left to right
"""

import collections
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.join(HERE, "experiments"))
import seg_models as M  # noqa: E402

ROOT = os.path.dirname(HERE)
CFG = "v_gru+v_deep+n_window"
CACHE = os.path.join(ROOT, "models", "viewer", CFG)
OUT = os.path.join(ROOT, "models", "event_viewer.html")
TEMPLATE = os.path.join(HERE, "event_viewer.html")
SESSIONS = ["20261202_235130_apartment", "20261203_002702_apartment", "20261203_015328_apartment",
            "20261203_020558_apartment", "20261203_021419_apartment", "20261203_022129_apartment",
            "20261203_030714_apartment", "20261203_094111_eaton-classroom", "20261203_095659_eaton-classroom",
            "20261203_100811_eaton-classroom"]
NAME = {"swipe": "swipe", "swipe_back": "swipe + back", "palm": "palm", "other": "not a gesture"}
NOUN = {"swipe": "swipe", "swipe_back": "swipe + back", "palm": "palm", "other": "non-gesture movement"}
ACTION = {"swipe": "next track", "swipe_back": "previous track", "palm": "pause", "other": "nothing"}
T_AMP = 80                      # heatmap time steps sent to the page (the net sees 160)


def config():
    if CFG not in M.CONFIGS:
        M.CONFIGS[CFG] = {**M._V, **{k: v for p in CFG.split("+") for k, v in M.CONFIGS[p].items()}}
    return M.CONFIGS[CFG]


def path_of(s):
    return os.path.join(ROOT, "data", "jack", s)


# ------------------------------------------------------------------ held-out nets
def heldout_net(session, data):
    """Net trained on every session but `session` (cached)."""
    import torch
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, f"{session}.pt")
    cfg = config()
    if os.path.exists(cp):
        b = torch.load(cp, weights_only=False)
    else:
        t0 = time.time()
        tr = [data[q] for q in data if q != session]
        W, F, y = (np.concatenate([t[i] for t in tr]) for i in range(3))
        pred = M.fit_net(W, F, y, cfg["hybrid"], hp=cfg)
        b = dict(state=pred.net.state_dict(), fnorm=pred.fnorm, c_in=W.shape[2])
        torch.save(b, cp)
        print(f"  trained without {session} ({time.time() - t0:.0f} s)", flush=True)
    net = M.make_net(b["c_in"], 1, cfg)
    net.load_state_dict(b["state"])
    net.eval()
    return net, b["fnorm"]


def think(net, fnorm, w, duration):
    import torch
    fmu, fsd = fnorm
    x = torch.tensor(w.T[None].copy(), requires_grad=True)
    f = torch.tensor(((np.array([[duration]]) - fmu) / fsd).astype(np.float32))
    conv = net.conv(x)
    out_seq, h = net.pool.rnn(conv.transpose(1, 2))
    hf = net.feat(f)
    logits = net.head(torch.cat([torch.cat([h[0], h[1]], 1), hf], 1))
    P = torch.softmax(logits, 1)[0].detach().numpy()
    k = int(P.argmax())
    logits[0, k].backward()
    sal = np.abs((x.grad * x).detach().numpy()[0])                  # (18, 160)
    Wh, bias = net.head.weight.detach().numpy(), net.head.bias.detach().numpy()
    const = Wh[:, 32:64] @ h[1].detach().numpy()[0] + Wh[:, 64:] @ hf.detach().numpy()[0] + bias
    L = out_seq.detach().numpy()[0, :, :32] @ Wh[:, :32].T + const
    bel = np.exp(L - L.max(1, keepdims=True))
    bel /= bel.sum(1, keepdims=True)
    return P, k, sal, conv.detach().numpy()[0], bel


def dips(w):
    """RSSI dips the way the gesture features count them (prominence >= 20% of the window's range)."""
    from scipy.signal import find_peaks, savgol_filter
    r = savgol_filter(-w[:, 17], 9, 2)
    pk, pr = find_peaks(r, prominence=0.2 * np.ptp(r), distance=12)
    return pk / (len(r) - 1), pr["prominences"] / (np.ptp(r) + 1e-9)


# ------------------------------------------------------------------ text
def pct(x):
    return f"{100 * x:.0f}%"


def where(f):
    return "at the start" if f < 0.2 else "at the end" if f > 0.8 else f"at {pct(f)} of the way through"


def mode_count(v):
    return collections.Counter(v).most_common(1)[0][0] if len(v) else None


def explain(ev, ctx):
    """Plain-English walk through the four diagrams for one event, relative to its session."""
    truth, pred, conf = ev["truth"], ev["pred"], ev["conf"]
    nd, dur = len(ev["dips"]), ev["dur"]
    out = {}

    # overview
    if ev["trial"]:
        what = f"Trial {ev['trial']}: you were asked for a <b>{NAME[truth]}</b>" + \
               (f" at {ev['pace']} pace" if ev["pace"] else "") + "."
    else:
        what = "A movement outside any gesture prompt (a deliberate near-miss, settling down, or a fidget)."
    fired = pred != "other" and conf >= M_CONF
    verdict = ("<b>Right.</b>" if pred == truth else "<b>Wrong.</b>")
    act = f"would press <i>{ACTION[pred]}</i>" if fired else "would do nothing" + \
        (" (below the 50% bar)" if pred != "other" else "")
    out["overview"] = (f"{what} The detector cut out a {dur:.1f} s movement. The network says "
                       f"<b>{NAME[pred]}</b> ({pct(conf)}) and {act}. {verdict}")

    # 1. what it sees
    typical = {c: ctx["dip_mode"].get(c) for c in ("swipe", "swipe_back", "palm")}
    typ_txt = ", ".join(f"{NAME[c]} {typical[c]}" for c in typical if typical[c] is not None)
    pos = ", ".join(where(p) for p in ev["dips"]) if nd else ""
    s1 = (f"The red line is signal strength (RSSI). It drops whenever your hand blocks the line between "
          f"the antennas, so each dip is one pass. Here there {'is' if nd == 1 else 'are'} <b>{nd} "
          f"dip{'s' if nd != 1 else ''}</b>{' (' + pos + ')' if nd else ''}. In this session the usual "
          f"count is {typ_txt}.")
    if truth in typical and typical[truth] is not None:
        if nd == typical[truth]:
            s1 += f" So the RSSI looks like a typical {NAME[truth]}."
        else:
            match = [NAME[c] for c in typical if typical[c] == nd and c != truth]
            s1 += f" That's unusual for a {NAME[truth]}" + \
                  (f"; it's the usual count for a {' / '.join(match)}." if match else ".")
    med = ctx["dur_med"].get(truth)
    if med:
        rel = "about as long as" if abs(dur - med) < 0.3 else ("longer than" if dur > med else "shorter than")
        s1 += f" At {dur:.1f} s it's {rel} this session's typical {NOUN[truth]} ({med:.1f} s)."
    top = ev["top_bands"]
    s1 += (f" In the heatmap (each row is a slice of the 40 MHz channel, red = stronger than at the window "
           f"start, blue = weaker) the biggest change is in bands {top[0]} and {top[1]}. The overall amount of "
           f"change is in the {ordinal(ev['amp_rank'])} percentile of this session's movements.")
    out["sees"] = s1

    # 2. where it looked
    sh = ev["share"]
    avg = ctx["share_avg"].get(pred)
    big = max(range(3), key=lambda i: sh[i])
    groups = ["amplitude", "motion", "RSSI"]
    s2 = (f"Bright = the moments and inputs that pushed the network toward <b>{NAME[pred]}</b>. Comparing one "
          f"input row with another (an average amplitude band vs the motion line vs the RSSI line), it leaned on "
          f"{groups[big]} most: amplitude {pct(sh[0])}, motion {pct(sh[1])}, RSSI {pct(sh[2])}")
    if avg is not None:
        d = sh[2] - avg[2]
        s2 += (f" (for {NAME[pred]} answers in this session RSSI averages {pct(avg[2])}, so this one leaned "
               f"{'more' if d > 0.05 else 'less' if d < -0.05 else 'about as much'} on RSSI).")
    else:
        s2 += "."
    s2 += f" Its attention peaked {where(ev['peak'])}"
    if nd:
        j = int(np.argmin([abs(ev["peak"] - p) for p in ev["dips"]]))
        if abs(ev["peak"] - ev["dips"][j]) < 0.08:
            s2 += f", right on dip {j + 1}"
    s2 += "."
    out["looked"] = s2

    # 3. detectors
    parts = []
    for ch, peak, at in ev["top_det"]:
        fav = ctx["det_fav"][ch]
        parts.append(f"#{ch} (fires hardest {where(at)}; in this session it fires most for "
                     f"{NOUN[fav[0]]}s, {fav[1]:.1f}x its average)")
    s3 = ("Each row is one of the 32 patterns the last conv layer learned to spot; brightness is how strongly "
          "it matches at that moment (each row scaled to its own peak). The strongest here: " + "; ".join(parts) + ".")
    agree = sum(ctx["det_fav"][ch][0] == pred for ch, _, _ in ev["top_det"])
    s3 += (f" {agree} of these 3 are detectors that favor {NOUN[pred]}s, "
           f"{'which fits' if agree >= 2 else 'so the detectors were mixed on'} its answer.")
    out["detectors"] = s3

    # 4. thinking
    b = np.array(ev["belief"])
    arg = b.argmax(1)
    s4 = (f"The lines show what the network would answer if it stopped reading at each point (the GRU reads "
          f"the detector outputs left to right; the last point is the real answer). At the start it leans "
          f"<b>{NAME[M.CLASSES[arg[0]]]}</b>.")
    changes = [(i, arg[i]) for i in range(1, len(arg)) if arg[i] != arg[i - 1]]
    for i, c in changes[:3]:
        f = i / (len(arg) - 1)
        near = ""
        if nd:
            j = int(np.argmin([abs(f - p) for p in ev["dips"]]))
            if abs(f - ev["dips"][j]) < 0.1:
                near = f", around dip {j + 1}"
        s4 += f" It switches to <b>{NAME[M.CLASSES[c]]}</b> {where(f)}{near}."
    k = M.CLASSES.index(pred)
    over = np.flatnonzero(b[:, k] >= 0.5)
    if len(over):
        s4 += f" Its final answer first passes 50% {where(over[0] / (len(arg) - 1))}"
        s4 += " and stays there." if np.all(b[over[0]:, k] >= 0.5) else " (it wavers after that)."
    if pred != truth and truth in M.CLASSES:
        kt = M.CLASSES.index(truth)
        s4 += f" The right answer, {NAME[truth]}, peaked at {pct(b[:, kt].max())}."
    out["thinking"] = s4

    # why wrong
    if pred != truth:
        why = []
        if typical.get(pred) is not None and nd == typical[pred] and nd != typical.get(truth):
            why.append(f"it has {nd} RSSI dips, the usual count for a {NAME[pred]} here")
        mp = ctx["dur_med"].get(pred)
        if med and mp and abs(dur - mp) < abs(dur - med):
            why.append(f"its length ({dur:.1f} s) is closer to a typical {NOUN[pred]} ({mp:.1f} s) "
                       f"than a typical {NOUN[truth]} ({med:.1f} s)")
        out["why"] = ("Likely reason: " + "; and ".join(why) + ".") if why else \
            "No single obvious cause: dip count and length look normal, so the mix-up is in the amplitude pattern."
    return out


def ordinal(n):
    n = int(round(n))
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


M_CONF = 0.5


# ------------------------------------------------------------------ build
def session_info(s):
    m = json.load(open(os.path.join(path_of(s), "meta.json")))
    return dict(id=s, place=m.get("location", ""), when=m.get("start_time", ""),
                set=m.get("gesture_set", ""), note=m.get("variation") or m.get("notes") or "")


def build(show):
    cfg = config()
    rng = np.random.default_rng(0)
    print("preparing training windows ...", flush=True)
    train = {s: M.build(path_of(s), cfg, True, rng)[:3] for s in SESSIONS}
    out = []
    for s in show:
        print(s, flush=True)
        net, fnorm = heldout_net(s, train)
        Wt, Ft, yt, idt, segs = M.build(path_of(s), cfg, False, rng)
        evs = []
        for w, f, y, j in zip(Wt, Ft, yt, idt):
            d = segs[j]
            P, k, sal, conv, bel = think(net, fnorm, w, float(f[-1]))
            dp, dpr = dips(w)
            amp = w[:, :16]
            grp = np.stack([sal[:16].mean(0), sal[16], sal[17]])         # per input row
            tot = grp.sum() + 1e-9
            peak_t = np.convolve(grp.sum(0), np.ones(9) / 9, "same").argmax() / 159
            cm = conv.max(1)
            top = np.argsort(-cm)[:3]
            tr = d["trial"]
            evs.append(dict(
                start=float(d["start"]), dur=float(d["end"] - d["start"]), truth=M.CLASSES[y], pred=M.CLASSES[k],
                conf=float(P[k]), probs=[round(float(p), 3) for p in P],
                trial=tr["trial"] if tr else None, pace=(tr.get("pace") or "") if tr else "", rec=d["rec_label"],
                dips=[round(float(p), 3) for p in dp], dip_prom=[round(float(p), 2) for p in dpr],
                share=[float(grp[i].sum() / tot) for i in range(3)], peak=float(peak_t),
                top_bands=[int(i) for i in np.argsort(-np.abs(amp).mean(0))[:2]],
                amp_mag=float(np.abs(amp).mean()), conv_max=cm,
                top_det=[(int(c), float(cm[c] / (conv.max() + 1e-9)), float(conv[c].argmax() / (conv.shape[1] - 1)))
                         for c in top],
                # drawing data
                amp=np.round(amp[np.linspace(0, 159, T_AMP).astype(int)].T, 2).tolist(),
                mot=np.round(w[:, 16], 2).tolist(), rssi=np.round(w[:, 17], 2).tolist(),
                sal=np.round(grp[:, np.linspace(0, 159, T_AMP).astype(int)] / (grp.max() + 1e-9), 2).tolist(),
                conv=np.round(conv / (conv.max(1, keepdims=True) + 1e-9), 2).tolist(),
                belief=np.round(bel, 3).tolist()))
        # session context
        by = collections.defaultdict(list)
        for e in evs:
            by[e["truth"]].append(e)
        ctx = dict(
            dip_mode={c: mode_count([len(e["dips"]) for e in v]) for c, v in by.items()},
            dur_med={c: float(np.median([e["dur"] for e in v])) for c, v in by.items()},
            share_avg={c: np.mean([e["share"] for e in evs if e["pred"] == c], 0).tolist()
                       for c in M.CLASSES if any(e["pred"] == c for e in evs)})
        C = np.array([e["conv_max"] for e in evs])
        overall = C.mean(0) + 1e-9
        fav = []
        for ch in range(C.shape[1]):
            means = {c: C[[i for i, e in enumerate(evs) if e["truth"] == c], ch].mean() for c in by}
            best = max(means, key=means.get)
            fav.append((best, float(means[best] / overall[ch])))
        ctx["det_fav"] = fav
        mags = np.array([e["amp_mag"] for e in evs])
        for e in evs:
            e["amp_rank"] = float((mags < e["amp_mag"]).mean() * 100)
            e["text"] = explain(e, ctx)
            for k in ("conv_max", "amp_mag", "top_det", "share", "peak", "top_bands", "amp_rank"):
                e.pop(k, None)
        right = sum(e["truth"] == e["pred"] for e in evs)
        info = session_info(s)
        info.update(events=evs, right=right,
                    summary=f"{len(evs)} movements; the held-out network got {right} right "
                            f"({pct(right / max(len(evs), 1))}). Usual RSSI dip counts here: " +
                            ", ".join(f"{NAME[c]} {ctx['dip_mode'][c]}" for c in ("swipe", "swipe_back", "palm")
                                      if c in ctx["dip_mode"]) + ".")
        out.append(info)
        print(f"  {right}/{len(evs)} right", flush=True)
    html = open(TEMPLATE, encoding="utf-8").read().replace("/*DATA*/null", json.dumps(out, separators=(",", ":")))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB)")


if __name__ == "__main__":
    pick = [os.path.basename(os.path.normpath(a)) for a in sys.argv[1:]] or SESSIONS
    build(pick)
