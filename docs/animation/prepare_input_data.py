"""Extract every intermediate step of the CNN's input pipeline for ONE real movement, for
input_pipeline.py (the manim animation) to draw.

    python docs/animation/prepare_input_data.py [--session NAME] [--seg N]
    -> docs/animation/data/input_pipeline.npz

Each step is recomputed here in plain numpy, in the order the code runs it, and the result is
checked against the project's own functions (seg_models.session_grid / channels / cut,
cnn_transfer.sub_grid / absdev / build / net_input). The script stops if anything differs, so
what the animation shows is what the network is fed (tools/experiments/cnn_transfer.py, offline).

The pipeline (packets arrive at ~200 Hz; everything after step 3 is on a 50 Hz grid):
  1  |H_k|                      complex CSI of each of the 114 subcarriers -> amplitude
  2  / mean_k |H_k|             divide each packet by its own mean amplitude (removes the AGC gain)
  3  motion                     per subcarrier rolling std / mean over 0.2 s, averaged over subcarriers
  4  50 Hz grid                 linear interpolation of everything onto a regular 50 Hz time grid
  5  motion / floor             floor = 30th percentile of motion over the trailing 10 s
     RSSI - trailing median     median of RSSI over the trailing 10 s
     16 bands                   114 subcarriers averaged in 16 groups (8,8,7,...,7)
  6  session z-score            the 18 channels (16 bands, motion, RSSI) to zero mean / unit std
                                over the WHOLE session
  7  window                     start - 0.5 s ... end + 0.5 s (1.5 s to 8 s), resampled to 160 steps
  8  bands - window start       the 16 bands minus their mean over the first 8 steps
  9  |change| channels          per SUBCARRIER: |amplitude - its mean over the first 8 steps|,
                                then averaged in 8 groups (15,15,14,...,14) + all 114 -> 9 channels,
                                z-scored by the mean / std over all movement windows of the session
 10  net_input                  16 bands averaged into 4; RSSI and motion copies rescaled to the
                                window's own min..max -> [-1, 1]; 17 channels x 160 steps
 11  duration                   end - start (s), z-scored by the training windows' mean / std
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools", "experiments"))
sys.path.insert(1, os.path.join(ROOT, "tools"))
import analyze_session as A  # noqa: E402
import cnn_transfer as T  # noqa: E402
import phase_compare  # noqa: E402
import seg_models as S  # noqa: E402


def same(name, a, b, tol=1e-4):
    err = float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))
    print(f"  check {name:34s} max |diff| = {err:.2e}")
    if err > tol:
        raise SystemExit(f"MISMATCH in {name}")


def trailing(x, n, f):
    """f over the trailing n steps, evaluated every 10 steps and held (as session_grid does)."""
    return np.repeat([f(x[max(0, i - n):i + 1]) for i in range(0, len(x), 10)], 10)[:len(x)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", default="20261203_095659_eaton-classroom")
    ap.add_argument("--seg", type=int, default=5, help="index into seg_models.segments(session)")
    a = ap.parse_args()
    path = os.path.join(ROOT, "data", "jack", a.session)
    FS, NB, TV = S.FS, S.NB, S.TV

    print("loading", a.session)
    s = phase_compare.load(path)                       # Session + complex CSI per packet (s.H)
    segs = S.segments(path)
    d = segs[a.seg]
    assert d["c"] == 1, f"segment {a.seg} is {d['y']}, not swipe_back"
    start, end = d["start"] - s.t0, d["end"] - s.t0   # seconds from the session start

    # 1-2  amplitude, per-packet gain
    amp_raw = np.abs(s.H)                              # |H_k| = sqrt(re^2 + im^2)
    gain = amp_raw.mean(1)
    amp = amp_raw / (gain[:, None] + 1e-6)
    same("1-2 amplitude / packet mean", amp, s.amp)

    # 3  motion score at the packet rate
    roll = A.roll_for(s.rate)
    w = np.lib.stride_tricks.sliding_window_view(amp, roll, axis=0)
    cv = w.std(-1) / (w.mean(-1) + 1e-6)              # (packets - roll + 1, 114)
    motion = np.r_[np.full(roll - 1, cv.mean(1)[0]), cv.mean(1)]
    same("3 motion score", motion, s.motion)

    # 4-5  50 Hz grid, floors, medians, bands
    g = np.arange(s.t[0], s.t[-1], 1 / FS)
    sub = np.stack([np.interp(g, s.t, amp[:, k]) for k in range(amp.shape[1])], 1)
    mot_g = np.interp(g, s.t, motion)
    n10 = int(10 * FS)
    floor = trailing(mot_g, n10, lambda x: np.percentile(x, 30))
    rssi_g = np.interp(g, s.t, s.rssi.astype(float))
    med = trailing(rssi_g, n10, np.median)
    band_idx = np.array_split(np.arange(sub.shape[1]), NB)
    bands = np.stack([sub[:, i].mean(1) for i in band_idx], 1)
    Sg = S.session_grid(path)
    same("5 16 bands", bands, Sg["amp"])
    same("5 motion / floor", mot_g / (floor + 1e-6), Sg["mot"])
    same("5 RSSI - trailing median", rssi_g - med, Sg["rrel"])

    # 6  session z-score
    Xr = np.c_[bands, mot_g / (floor + 1e-6), rssi_g - med]
    mu, sd = Xr.mean(0), Xr.std(0) + 1e-6
    X = (Xr - mu) / sd
    same("6 session z-score", X, S.channels(Sg, False, "session"))

    # 7  window, 160 steps
    wa = start - 0.5
    wb = min(max(end + 0.5, wa + 1.5), wa + 8.0)
    src = np.linspace((wa - g[0]) * FS, (wb - g[0]) * FS, TV)          # fractional grid indices
    def resample(M):
        return np.stack([np.interp(src, np.arange(len(M)), M[:, c]) for c in range(M.shape[1])], 1)
    Xw = resample(X)
    n0 = max(3, TV // 20)                              # 8 steps = the "window start"
    # 8  bands relative to the window start
    Xw_rel = Xw.copy()
    Xw_rel[:, :NB] -= Xw[:n0, :NB].mean(0)
    same("7-8 window", Xw_rel, S.cut(X.astype(np.float32), Sg["g0"], d["start"], d["end"], "var"), 1e-3)

    # 9  per-subcarrier |change|, 8 groups + all, session stats over all movement windows
    subw = resample(sub)                               # (160, 114)
    dev = subw - subw[:n0].mean(0)                     # signed change from the window start
    rel = np.abs(dev)
    grp_idx = np.array_split(np.arange(sub.shape[1]), T.NG)
    e = np.c_[np.stack([rel[:, i].mean(1) for i in grp_idx], 1), rel.mean(1)]
    _, _, sub_c, g0s, segs_c, emu, esd = T._session(path)
    same("9 |change| channels", e, T.absdev(sub_c, g0s, d["start"], d["end"]), 1e-3)
    ez = (e - emu) / esd
    signed = np.c_[np.stack([dev[:, i].mean(1) for i in grp_idx], 1), dev.mean(1)]   # what averaging first gives

    # 10  net_input
    def mm(r):
        return (r - r.min()) / (r.max() - r.min() + 1e-3) * 2 - 1
    amp4 = np.stack([Xw_rel[:, i].mean(1) for i in np.array_split(np.arange(NB), T.BANDS)], 1)
    final = np.c_[amp4, Xw_rel[:, NB], Xw_rel[:, NB + 1], ez, mm(Xw_rel[:, NB + 1]), mm(Xw_rel[:, NB])]
    W, F, y, ids, _ = T.build(path, False, np.random.default_rng(0))
    j = int(np.where(ids == a.seg)[0][0])
    same("10 network input (17 x 160)", final, T.net_input(W[j:j + 1])[0], 1e-3)

    # 11  duration, z-scored by the training windows when this session is held out
    dur = end - start
    cur = T.current_data()
    Ftr = np.concatenate([cur[n][0][1][:, -1] for n in T.ALL if n != a.session])
    dmu, dsd = float(Ftr.mean()), float(Ftr.std() + 1e-6)
    same("11 duration", dur, F[j, -1], 1e-6)

    # ---------------------------------------------------------------- export (only what is drawn)
    span = (s.t >= wa - 1.5) & (s.t <= wb + 1.5)       # packets around the window
    gspan = (g >= wa - 1.5) & (g <= wb + 1.5)
    quiet_pk = int(np.searchsorted(s.t, wa + 0.05))    # a packet before the hand moves
    ri = np.where(span)[0]
    hand_pk = int(ri[np.argmin(s.rssi[span] + 100 * ((s.t[span] < start) | (s.t[span] > end)))])
    dec = 5                                            # whole-session traces at 10 Hz for the z-score scene
    out = dict(
        session=a.session, seg=a.seg, start=start, end=end, wa=wa, wb=wb, rate=s.rate, roll=roll,
        H_quiet=s.H[quiet_pk], H_hand=s.H[hand_pk], t_quiet=s.t[quiet_pk], t_hand=s.t[hand_pk],
        k=s.k, band_idx_len=np.array([len(i) for i in band_idx]), grp_idx_len=np.array([len(i) for i in grp_idx]),
        # packet rate, around the window
        t_pk=s.t[span], amp_raw_pk=amp_raw[span].astype(np.float32), gain_pk=gain[span],
        amp_pk=amp[span].astype(np.float32), motion_pk=motion[span], rssi_pk=s.rssi[span],
        # 50 Hz grid, around the window
        t_g=g[gspan], mot_g=mot_g[gspan], floor_g=floor[gspan], rssi_g=rssi_g[gspan], med_g=med[gspan],
        bands_g=bands[gspan], X_g=X[gspan],
        # whole session (decimated)
        t_sess=g[::dec], mot_sess=Xr[::dec, NB], rrel_sess=Xr[::dec, NB + 1], band0_sess=Xr[::dec, 0],
        mu=mu, sd=sd,
        # window
        src_t=g[0] + src / FS, Xw=Xw, Xw_rel=Xw_rel, subw=subw, dev=dev, rel=rel, e=e, emu=emu, esd=esd,
        ez=ez, signed=signed, amp4=amp4, final=final, dur=dur, dmu=dmu, dsd=dsd,
        seg_starts=np.array([x["start"] - s.t0 for x in segs]), seg_ends=np.array([x["end"] - s.t0 for x in segs]),
    )
    os.makedirs(os.path.join(HERE, "data"), exist_ok=True)
    op = os.path.join(HERE, "data", "input_pipeline.npz")
    np.savez_compressed(op, **out)
    print(f"wrote {op} ({os.path.getsize(op) / 1e3:.0f} KB); window {wa:.2f}..{wb:.2f} s, "
          f"duration {dur:.2f} s, {span.sum()} packets")


if __name__ == "__main__":
    main()
