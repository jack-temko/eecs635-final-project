"""What does the CNN use that the handcrafted features don't? A search on held-out data.

    python tools/experiments/cnn_patterns.py > models/cnn_patterns.txt

Uses the leave-one-session-out CNNs of the event viewer (models/viewer/, each session judged
by a net that never saw it) and gradient boosting trained the same way on the live
features, over the same movements. Sections:
  A  disagreements: movements the CNN gets right and gradient boosting doesn't (and back)
  B  occlusion: which parts of the window each decision depends on (time slices, the
     pre-/post-roll around the movement, amplitude band groups, motion, RSSI); and what the
     net can tell from the pre-roll or post-roll alone
  C  residual: the part of the CNN's decision the handcrafted features can't predict, and
     the signal properties that go with it
  D  probes: what the final GRU state encodes (linear probes, cross-validated)
  E  detectors: inputs that make each last-layer detector fire, and patterns that recur in
     most of the 10 independently trained nets
"""

import collections
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))
import event_viewer as V  # noqa: E402
import gesture_live as G  # noqa: E402
import seg_models as M  # noqa: E402

CL = M.CLASSES
DESC = ["duration_s", "n_dips", "dip_gap_cv", "rssi_min_db", "rssi_end_minus_start_db", "pre_motion",
        "post_motion", "amp_change", "band_tilt", "t_max_change", "first_vs_second_half", "lowband_share",
        "rise_vs_fall_speed", "motion_bursts"]


def descriptors(S, d, w):
    """Signal properties in physical units (from the un-rescaled 50 Hz grid)."""
    g0, fs = float(S["g0"]), M.FS
    a, b = int((d["start"] - g0) * fs), int((d["end"] - g0) * fs)
    pre, post = slice(max(0, a - 25), a), slice(b, b + 25)
    amp, mot, rr = S["amp"], S["mot"], S["rrel"]
    seg = slice(a, max(b, a + 2))
    ch = np.abs(amp[seg] - amp[max(0, a - 10):a + 1].mean(0))             # change from just before
    band_e = ch.mean(0)
    tcurve = ch.mean(1)
    dp, _ = V.dips(w)
    gaps = np.diff(dp) if len(dp) > 2 else np.array([0.0])
    m = mot[seg]
    bursts = int(np.sum(np.diff((m > np.median(mot) * 2).astype(int)) == 1))
    r = rr[seg]
    k = int(np.argmin(r)) if len(r) else 0
    fall = (r[0] - r[k]) / max(k, 1) if len(r) else 0
    rise = (r[-1] - r[k]) / max(len(r) - 1 - k, 1) if len(r) else 0
    half = len(tcurve) // 2
    return np.array([
        d["end"] - d["start"], len(dp), gaps.std() / (gaps.mean() + 1e-9), r.min() if len(r) else 0,
        (rr[post].mean() - rr[pre].mean()) if b + 25 < len(rr) and a > 25 else 0,
        mot[pre].mean() if a > 25 else 0, mot[post].mean() if b + 25 < len(mot) else 0, ch.mean(),
        np.corrcoef(np.arange(16), band_e)[0, 1] if band_e.std() > 0 else 0,
        tcurve.argmax() / max(len(tcurve) - 1, 1),
        tcurve[:half].sum() / (tcurve.sum() + 1e-9), band_e[:8].sum() / (band_e.sum() + 1e-9),
        rise / (fall + 1e-9) if fall > 0 else 0, bursts], float)


def load_all():
    import torch
    cfg = V.config()
    rng = np.random.default_rng(0)
    train = {s: M.build(V.path_of(s), cfg, True, rng)[:3] for s in V.SESSIONS}
    rows = []
    for s in V.SESSIONS:
        net, fnorm = V.heldout_net(s, train)
        Wt, Ft, yt, idt, segs = M.build(V.path_of(s), cfg, False, rng)
        S = M.session_grid(V.path_of(s))
        fmu, fsd = fnorm
        with torch.no_grad():
            x = torch.tensor(Wt.transpose(0, 2, 1))
            f = torch.tensor(((Ft[:, -1:] - fmu) / fsd).astype(np.float32))
            conv = net.conv(x)
            _, h = net.pool.rnn(conv.transpose(1, 2))
            P = torch.softmax(net(x, f), 1).numpy()
        for i, j in enumerate(idt):
            d = segs[j]
            tr = d["trial"]
            rows.append(dict(s=s, w=Wt[i], f=Ft[i], y=int(yt[i]), P=P[i], conv=conv[i].numpy(),
                             h=np.r_[h[0][i].numpy(), h[1][i].numpy()], xq=d["x_quiet"],
                             pace=(tr.get("pace") or "") if tr else "", desc=descriptors(S, d, Wt[i]),
                             net=net, fnorm=fnorm))
        print(f"loaded {s}: {len(idt)} movements", file=sys.stderr, flush=True)
    return rows


def hgb_loso(rows):
    P = np.zeros((len(rows), 4))
    sess = np.array([r["s"] for r in rows])
    X = np.stack([r["xq"] for r in rows])
    y = np.array([r["y"] for r in rows])
    for s in V.SESSIONS:
        te = sess == s
        m = G.make_model("hgb").fit(X[~te], y[~te])
        P[np.ix_(te, m.classes_)] = m.predict_proba(X[te])
    return P


def table(title, names, A, B, la, lb):
    print(f"\n{title}\n{'':26s}{la:>12s}{lb:>12s}   (median)")
    for k, n in enumerate(names):
        print(f"  {n:24s}{np.median(A[:, k]):12.2f}{np.median(B[:, k]):12.2f}")


def main():
    import torch
    rows = load_all()
    y = np.array([r["y"] for r in rows])
    Pc = np.stack([r["P"] for r in rows])
    Ph = hgb_loso(rows)
    D = np.stack([r["desc"] for r in rows])
    pc, ph = Pc.argmax(1), Ph.argmax(1)
    print(f"{len(rows)} held-out movements from {len(V.SESSIONS)} sessions")
    print(f"CNN right {np.mean(pc == y):.0%}, gradient boosting right {np.mean(ph == y):.0%}, "
          f"both {np.mean((pc == y) & (ph == y)):.0%}, neither {np.mean((pc != y) & (ph != y)):.0%}")

    # ---------------------------------------------------------------- A
    print("\n=== A. Disagreements")
    cnn_only, hgb_only = (pc == y) & (ph != y), (ph == y) & (pc != y)
    print(f"CNN right / GB wrong: {cnn_only.sum()}   GB right / CNN wrong: {hgb_only.sum()}")
    for c in range(4):
        a, b = cnn_only & (y == c), hgb_only & (y == c)
        conf_a = collections.Counter(CL[k] for k in ph[a])
        conf_b = collections.Counter(CL[k] for k in pc[b])
        print(f"  {CL[c]:10s}: CNN-only {a.sum():3d} (GB said {dict(conf_a)}),  GB-only {b.sum():3d} (CNN said {dict(conf_b)})")
    both = (pc == y) & (ph == y)
    for c in (0, 1, 2):
        a, b = cnn_only & (y == c), both & (y == c)
        if a.sum() >= 4:
            table(f"{CL[c]}: CNN-only right vs both right", DESC, D[a], D[b], "CNN-only", "both")

    # ---------------------------------------------------------------- B
    print("\n=== B. Occlusion (drop in the true class's probability when a part is blanked; held-out nets)")

    def run(rows_, mask_fn):
        out = []
        for r in rows_:
            w = r["w"].copy()
            mask_fn(w, r)
            fmu, fsd = r["fnorm"]
            with torch.no_grad():
                p = torch.softmax(r["net"](torch.tensor(w.T[None].copy()),
                                           torch.tensor(((r["f"][-1:] - fmu) / fsd)[None].astype(np.float32))), 1)[0].numpy()
            out.append(p)
        return np.array(out)

    base = Pc[np.arange(len(y)), y]

    def drop(mask_fn, name):
        P2 = run(rows, mask_fn)
        dl = base - P2[np.arange(len(y)), y]
        acc = np.mean(P2.argmax(1) == y)
        print(f"  {name:34s} " + "  ".join(f"{CL[c][:10]:>10s} {dl[y == c].mean():+.2f}" for c in range(4))
              + f"   accuracy {acc:.0%}")
        return P2

    def roll(r):          # pre-/post-roll lengths in window steps (window = movement +- 0.5 s)
        dur = float(r["desc"][0])
        span = min(max(dur + 1.0, 1.5), 8.0)
        n = int(round(160 * 0.5 / span))
        return n, 160 - n

    for t in range(5):
        drop(lambda w, r, t=t: w.__setitem__(slice(32 * t, 32 * t + 32), 0), f"time slice {t + 1}/5")
    drop(lambda w, r: w.__setitem__(slice(0, roll(r)[0]), 0), "pre-roll (0.5 s before)")
    drop(lambda w, r: w.__setitem__(slice(roll(r)[1], 160), 0), "post-roll (0.5 s after)")
    for g in range(4):
        drop(lambda w, r, g=g: w.__setitem__((slice(None), slice(4 * g, 4 * g + 4)), 0), f"amplitude bands {4 * g}-{4 * g + 3}")
    drop(lambda w, r: w.__setitem__((slice(None), slice(0, 16)), 0), "all amplitude")
    drop(lambda w, r: w.__setitem__((slice(None), 16), 0), "motion")
    drop(lambda w, r: w.__setitem__((slice(None), 17), 0), "RSSI")
    print("  -- only part of the window kept (rest blanked); chance = 25%, majority-class ~"
          f"{np.bincount(y).max() / len(y):.0%}:")

    def keep(lo_hi):
        def f(w, r):
            lo, hi = lo_hi(r)
            w[:lo] = 0
            w[hi:] = 0
        return f
    drop(keep(lambda r: (0, roll(r)[0])), "ONLY pre-roll")
    drop(keep(lambda r: (roll(r)[1], 160)), "ONLY post-roll")
    drop(keep(lambda r: roll(r)), "ONLY the movement itself")

    # ---------------------------------------------------------------- C
    print("\n=== C. What the handcrafted features can't explain in the CNN's decision")
    from sklearn.ensemble import HistGradientBoostingRegressor
    from scipy.stats import spearmanr
    sess = np.array([r["s"] for r in rows])
    X = np.stack([r["xq"] for r in rows])
    L = np.log(Pc + 1e-4)
    targets = {"swipe+back vs swipe": (L[:, 1] - L[:, 0], (y == 0) | (y == 1)),
               "palm vs swipe": (L[:, 2] - L[:, 0], (y == 0) | (y == 2)),
               "gesture vs not": (np.log(Pc[:, :3].sum(1) + 1e-4) - L[:, 3], np.ones(len(y), bool))}
    for name, (t, sel) in targets.items():
        pred = np.zeros(len(y))
        for s in V.SESSIONS:
            te = (sess == s) & sel
            tr = (sess != s) & sel
            if te.sum() == 0:
                continue
            pred[te] = HistGradientBoostingRegressor(max_iter=200).fit(X[tr], t[tr]).predict(X[te])
        res = t[sel] - pred[sel]
        r2 = 1 - res.var() / t[sel].var()
        cors = [(DESC[k], spearmanr(res, D[sel, k])[0]) for k in range(len(DESC))]
        cors = sorted([c for c in cors if np.isfinite(c[1])], key=lambda c: -abs(c[1]))
        print(f"  {name}: handcrafted features predict {r2:.0%} of the CNN's score; the rest correlates with: "
              + ", ".join(f"{n} {c:+.2f}" for n, c in cors[:5]))
        # within-class version: does the residual relate to properties even inside one true class?
        for c in (0, 1, 2):
            sc = sel & (y == c)
            if sc.sum() > 30:
                rr = t[sc] - pred[sc]
                cc = sorted([(DESC[k], spearmanr(rr, D[sc, k])[0]) for k in range(len(DESC))],
                            key=lambda q: -abs(np.nan_to_num(q[1])))
                print(f"      within true {CL[c]:10s}: " + ", ".join(f"{n} {v:+.2f}" for n, v in cc[:3]))

    # ---------------------------------------------------------------- D
    print("\n=== D. Linear probes on the final GRU state (5-fold CV; held-out nets, so per-session nets differ)")
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.model_selection import cross_val_predict, StratifiedKFold, KFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    H = np.stack([r["h"] for r in rows])
    for k, n in enumerate(DESC):
        t = D[:, k]
        ph_ = cross_val_predict(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12))), H, t,
                                cv=KFold(5, shuffle=True, random_state=0))
        px = cross_val_predict(make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12))), X, t,
                               cv=KFold(5, shuffle=True, random_state=0))
        r2h = 1 - ((t - ph_) ** 2).mean() / t.var()
        r2x = 1 - ((t - px) ** 2).mean() / t.var()
        print(f"  {n:26s} R2 from GRU state {r2h:+.2f}   from handcrafted features {r2x:+.2f}")
    paces = np.array([r["pace"] for r in rows])
    sel = (y < 3) & np.isin(paces, ["slow", "normal", "fast"])
    for nm, Z in (("GRU state", H), ("handcrafted", X)):
        acc = np.mean(cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                                        Z[sel], paces[sel], cv=StratifiedKFold(5, shuffle=True, random_state=0)) == paces[sel])
        print(f"  pace (slow/normal/fast) from {nm}: {acc:.0%} (majority {collections.Counter(paces[sel]).most_common(1)[0][1] / sel.sum():.0%})")
    room = np.array(["classroom" if "eaton" in s else "apartment" for s in sess])
    for nm, Z in (("GRU state", H), ("handcrafted", X)):
        acc = np.mean(cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
                                        Z, room, cv=StratifiedKFold(5, shuffle=True, random_state=0)) == room)
        print(f"  room (apartment vs classroom) from {nm}: {acc:.0%} (majority {collections.Counter(room).most_common(1)[0][1] / len(room):.0%})")

    # ---------------------------------------------------------------- E
    print("\n=== E. Detectors: what makes each of the 32 last-layer detectors fire (per held-out net)")
    W = np.stack([r["w"] for r in rows])
    C = np.stack([r["conv"].max(1) for r in rows])          # (n, 32) peak per detector
    Tpk = np.stack([r["conv"].argmax(1) / 19 for r in rows])
    profiles = []                                            # (net, det, 18*20) input pattern
    for s in V.SESSIONS:
        idx = np.flatnonzero(sess == s)
        for dch in range(32):
            a = C[idx, dch]
            top = idx[np.argsort(-a)[:max(5, len(idx) // 6)]]
            pat = W[top].mean(0) - W[idx].mean(0)            # what top-activating windows add (160, 18)
            pat = pat.reshape(20, 8, 18).mean(1)             # 20 time steps
            corr_cls = [np.corrcoef(a, (y[idx] == c).astype(float))[0, 1] for c in range(4)]
            profiles.append(dict(s=s, d=dch, pat=pat, cls=np.nan_to_num(corr_cls), t=np.median(Tpk[top, dch])))
    Pm = np.stack([p["pat"].ravel() for p in profiles])
    Pm = (Pm - Pm.mean(1, keepdims=True)) / (Pm.std(1, keepdims=True) + 1e-9)
    from sklearn.cluster import AgglomerativeClustering
    lab = AgglomerativeClustering(n_clusters=14, linkage="average", metric="cosine").fit_predict(Pm)
    print("  Detector patterns clustered across the 10 nets (a cluster found in many nets = a robust learned pattern):")
    out = []
    for c in np.unique(lab):
        mem = [p for p, l in zip(profiles, lab) if l == c]
        nets = len({p["s"] for p in mem})
        pat = np.mean([p["pat"] for p in mem], 0)             # (20, 18)
        cls = np.mean([p["cls"] for p in mem], 0)
        out.append((nets, len(mem), c, pat, cls, np.median([p["t"] for p in mem])))
    for nets, n, c, pat, cls, t in sorted(out, key=lambda o: (-o[0], -o[1])):
        amp, mot, rs = pat[:, :16], pat[:, 16], pat[:, 17]
        bands = amp.mean(0)
        tilt = bands[12:].mean() - bands[:4].mean()
        def shape(v):
            k = np.argmin(v) if -v.min() > v.max() else np.argmax(v)
            sign = "dip" if -v.min() > v.max() else "rise"
            return f"{sign} at {k / 19:.0%} ({v[k]:+.2f})"
        n_rdips = len([k for k in range(1, 19) if rs[k] < rs[k - 1] and rs[k] < rs[k + 1] and rs[k] < -0.15])
        best = int(np.argmax(cls))
        print(f"   cluster {c:2d}: in {nets:2d}/10 nets ({n} detectors). favors {CL[best]} (r={cls[best]:+.2f}); "
              f"fires ~{t:.0%} through. RSSI {shape(rs)}, {n_rdips} RSSI minima; motion {shape(mot)}; "
              f"amplitude {shape(amp.mean(1))}; band tilt high-low {tilt:+.2f}")
    np.save(os.path.join(V.ROOT, "models", "cnn_patterns_clusters.npy"),
            np.array([dict(nets=o[0], n=o[1], c=o[2], pat=o[3], cls=o[4], t=o[5]) for o in out], dtype=object))


if __name__ == "__main__":
    main()
