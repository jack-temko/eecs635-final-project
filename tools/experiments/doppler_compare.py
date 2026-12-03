"""Do denoising and Doppler (speed) features help classification?

    python tools/experiments/doppler_compare.py SESSION [SESSION ...]

Feature sets, all from per-packet-normalized amplitude, onset-aligned windows:
  amp           the 31 handcrafted features analyze_session.py uses
  amp+clean     same features after a Hampel outlier filter and a 10 Hz low-pass
  doppler       spectrogram features: high-pass the window, project the subcarriers
                onto their top principal components, STFT -> energy per speed band over time
  amp+doppler   both
Each window is first resampled onto a uniform 50 Hz grid (phone-hotspot packets
arrive irregularly). Within-session leave-one-trial-out plus cross-session for
sessions that share a gesture set.
"""

import os
import sys

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # tools/
import analyze_session as A  # noqa: E402

FS = 50.0                                 # uniform resampling rate (Hz)
BANDS = [(0.5, 1.5), (1.5, 3), (3, 5), (5, 8), (8, 12), (12, 25)]   # Hz; ~ hand speed bands
SOS_LP = butter(4, 10, fs=FS, output="sos")


def uniform(s, t0, t1):
    """Window [t0, t1) resampled to FS, shape (T, subcarriers)."""
    i = s.idx(t0 - 0.2, t1 + 0.2)
    t = np.arange(t0, t1, 1 / FS)
    return np.stack([np.interp(t, s.t[i], s.amp[i, k]) for k in range(s.amp.shape[1])], 1)


def hampel(x, half=3, n_sigma=3.0):
    """Replace samples more than n_sigma robust stds from the rolling median (per column)."""
    pad = np.pad(x, ((half, half), (0, 0)), mode="edge")
    w = np.lib.stride_tricks.sliding_window_view(pad, 2 * half + 1, axis=0)
    med = np.median(w, -1)
    mad = 1.4826 * np.median(np.abs(w - med[..., None]), -1)
    out = x.copy()
    bad = np.abs(x - med) > n_sigma * mad + 1e-9
    out[bad] = med[bad]
    return out


def clean(x):
    return sosfiltfilt(SOS_LP, hampel(x), axis=0)


def motion_of(x):
    w = np.lib.stride_tricks.sliding_window_view(x, A.ROLL, axis=0)
    m = (w.std(-1) / (w.mean(-1) + 1e-6)).mean(1)
    return np.r_[np.full(A.ROLL - 1, m[0]), m]


def doppler_features(x, n_pc=3, nfft=32, hop=8):
    """Speed-band energy over time from a (T, subcarriers) window."""
    k = int(FS)                                              # 1 s moving average = high-pass ~0.5 Hz
    ker = np.ones(k) / k
    trend = np.stack([np.convolve(np.pad(c, (k // 2, k - k // 2 - 1), mode="edge"), ker, "valid")
                      for c in x.T], 1)
    h = x - trend
    _, sv, vt = np.linalg.svd(h - h.mean(0), full_matrices=False)
    pcs = h @ vt[:n_pc].T                                    # (T, n_pc)
    win = np.hanning(nfft)
    frames = np.array([pcs[i:i + nfft] * win[:, None] for i in range(0, len(pcs) - nfft + 1, hop)])
    spec = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).sum(-1)   # (frames, freqs), summed over PCs
    f = np.fft.rfftfreq(nfft, 1 / FS)
    band = np.stack([spec[:, (f >= a) & (f < b)].sum(1) for a, b in BANDS], 1)   # (frames, bands)
    total = band.sum() + 1e-9
    segs = np.array_split(np.arange(len(band)), 4)
    grid = np.array([band[g].sum(0) for g in segs]).ravel() / total          # 4 time x 6 bands
    centroid = (band * np.array([np.mean(b) for b in BANDS])).sum(1) / (band.sum(1) + 1e-9)
    cprof = A.resample(centroid[:, None], 6).ravel()                         # speed over time
    energy = band.sum(1)
    eprof = A.resample((energy / (energy.max() + 1e-9))[:, None], 6).ravel()  # energy envelope
    bursts = np.sum(np.diff((energy > 0.5 * energy.max()).astype(int)) == 1)  # separate movement bursts
    return np.r_[grid, cprof, eprof, bursts, np.log(total), sv[0] / (sv.sum() + 1e-9)]


KINDS = ("amp", "amp+clean", "doppler", "amp+doppler", "clean+doppler")


def feats(s, kind):
    X, y = [], []
    for tr in s.trials:
        start = tr["go_start"]
        if tr.get("onset") is not None:
            start = tr["onset"] - 0.2
        x = uniform(s, start, start + s.win_s)
        xc = clean(x)
        parts = []
        if kind in ("amp", "amp+doppler"):
            parts.append(A.features(x, motion_of(x)))
        if kind in ("amp+clean", "clean+doppler"):
            parts.append(A.features(xc, motion_of(xc)))
        if "doppler" in kind:
            parts.append(doppler_features(xc if kind == "clean+doppler" else x))
        X.append(np.concatenate(parts))
        y.append(tr["label"])
    return np.nan_to_num(np.stack(X)), np.array(y)


def cell(accs):
    return "/".join(f"{a:.0%}" for a in accs)


def main(paths):
    sessions = []
    for p in paths:
        s = A.Session(p)
        for tr in s.trials:
            tr["onset"], _ = A.find_onset(s, tr)
        sessions.append(s)
        print(f"\n{s.title()}  [{s.gesture_set}, {s.mode}, {s.rate:.0f} pkt/s, {len(s.trials)} windows]")
        tasks = [(f"{len(s.gestures)} gestures", s.gestures), ("+ none", s.classes)]
        if any(tr["label"] == "other" for tr in s.trials):
            tasks.append(("+ none + other", s.classes + ["other"]))
        print(f"   {'within-session LOO':30s}" + "".join(f"{k:>16s}" for k in KINDS))
        F = {k: feats(s, k) for k in KINDS}
        for task, cls in tasks:
            row = []
            for k in KINDS:
                X, y = F[k]
                m = np.isin(y, cls)
                if len(set(y[m])) < 2:
                    row.append("n/a")
                    continue
                r = A.loo(X[m], y[m])
                row.append(cell(r[mk][0] for mk in A.MODELS))
            print(f"   {task:15s} (chance {1 / len(cls):.0%})    " + "".join(f"{c:>16s}" for c in row))

    groups = {}
    for s in sessions:
        groups.setdefault(s.gesture_set, []).append(s)
    for gset, ss in groups.items():
        if len(ss) < 2:
            continue
        print(f"\nCROSS-SESSION [{gset}], gestures only, per-session standardized"
              + "".join(f"{k:>16s}" for k in KINDS))
        for a in ss:
            for b in ss:
                if a is b:
                    continue
                row = []
                for k in KINDS:
                    (Xa, ya), (Xb, yb) = feats(a, k), feats(b, k)
                    Xa = (Xa - Xa.mean(0)) / (Xa.std(0) + 1e-6)
                    Xb = (Xb - Xb.mean(0)) / (Xb.std(0) + 1e-6)
                    ma, mb = np.isin(ya, a.gestures), np.isin(yb, a.gestures)
                    row.append(cell((mk().fit(Xa[ma], ya[ma]).predict(Xb[mb]) == yb[mb]).mean()
                                    for mk in A.MODELS.values()))
                print(f"   {a.title()[:24]:24s} -> {b.title()[:24]:24s}      " + "".join(f"{c:>16s}" for c in row))
    print("\n(cells: logreg / kNN-3 / forest)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
