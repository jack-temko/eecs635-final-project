"""Every figure of the final report, in one palette, for the PDF and the web page.

    python presentation/prep_data.py   # once: real traces from data/ -> presentation/assets/
    python report/prep_eval.py         # once: held-out results -> report/assets/eval.json
    python report/figures.py

Writes
  report/figures/<name>.pdf          light, for main.tex
  docs/report/fig/<name>.svg         light, for the web page
  docs/report/fig/<name>-dark.svg    the same figure stepped for the dark page
  docs/report/fig/teaser.jpg         the photo figure (one version, on a light plate)

Palette (the same hexes are in main.tex and docs/report/index.html):
  teal   the Wi-Fi signal, our system, "right"          light #008574   dark #1fa898
  amber  the hand, errors, anything over budget          light #c2620e   dark #dc7a26
  ink / muted / rule neutrals for text, axes and context
Teal + amber + gray pass the colorblind checks of the dataviz validator (all pairs, both modes).
Figures are drawn at their printed size (6.5 in wide), so font sizes are points on the page.
"""

import json
import os
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ASSETS = os.path.join(ROOT, "presentation", "assets")
PHOTOS = os.path.join(ROOT, "presentation", "figs")
EVAL = os.path.join(HERE, "assets", "eval.json")
OUT_PDF = os.path.join(HERE, "figures")
OUT_WEB = os.path.join(ROOT, "docs", "report", "fig")
PREVIEW = os.environ.get("FIG_PREVIEW")          # optional folder for PNG previews

W = 6.5                                           # text width of the PDF, inches

LIGHT = SimpleNamespace(
    name="light", fg="#16201e", body="#2b3533", muted="#5f6c69", faint="#8a9592", rule="#d3dcd9",
    grid="#e9efed", plate="#f2f6f5", surface="#ffffff",
    teal="#008574", teal_tint="#dff0ec", teal_mid="#7cc0b4", teal_deep="#0b5c52",
    amber="#c2620e", amber_tint="#f8e9dc", gray="#8a9592", gray_tint="#e9eeed",
    seq=["#ffffff", "#d5ece7", "#7cc0b4", "#1f8f80", "#0b5c52", "#06302b"],
    on_teal="#ffffff", fill_alpha=0.10,
)
DARK = SimpleNamespace(
    name="dark", fg="#e4ecea", body="#cfd9d6", muted="#9aaba7", faint="#75847f", rule="#34423f",
    grid="#24302e", plate="#1b2523", surface="#151d1c",
    teal="#1fa898", teal_tint="#173a35", teal_mid="#2a7d72", teal_deep="#7fe0d2",
    amber="#dc7a26", amber_tint="#3d2a1b", gray="#7f8c89", gray_tint="#232d2b",
    seq=["#151d1c", "#173a35", "#1f6b61", "#1fa898", "#7fe0d2", "#e6fffa"],
    on_teal="#0d1413", fill_alpha=0.18,
)

for f in ("segoeui.ttf", "seguisb.ttf", "segoeuib.ttf"):
    p = os.path.join("C:/Windows/Fonts", f)
    if os.path.exists(p):
        matplotlib.font_manager.fontManager.addfont(p)
plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 7.5, "axes.linewidth": 0.6, "axes.titlesize": 8.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "axes.labelsize": 7.2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "svg.fonttype": "path", "pdf.fonttype": 42, "savefig.dpi": 220,
})
SEMI = dict(fontweight="semibold")


def theme(T):
    plt.rcParams.update({"text.color": T.body, "axes.labelcolor": T.muted, "xtick.color": T.muted,
                         "ytick.color": T.muted, "axes.edgecolor": T.rule, "axes.facecolor": "none",
                         "figure.facecolor": "none"})


def save(fig, name, T):
    os.makedirs(OUT_PDF, exist_ok=True)
    os.makedirs(OUT_WEB, exist_ok=True)
    if T.name == "light":
        fig.savefig(os.path.join(OUT_PDF, name + ".pdf"), transparent=True)
        fig.savefig(os.path.join(OUT_WEB, name + ".svg"), transparent=True)
    else:
        fig.savefig(os.path.join(OUT_WEB, name + "-dark.svg"), transparent=True)
    if PREVIEW:
        os.makedirs(PREVIEW, exist_ok=True)
        fig.savefig(os.path.join(PREVIEW, f"{name}-{T.name}.png"), dpi=170, facecolor=T.surface)
    plt.close(fig)
    print("wrote", name, T.name)


def clean(ax, left=True, bottom=True):
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    ax.tick_params(length=2.5 if left or bottom else 0)


def panel_title(ax, letter, text, T, x=0.0, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8.5, color=T.teal, va="bottom", **SEMI)
    ax.text(x + 0.045 * (6.5 / (ax.get_position().width * W)) * 0.55, y, text, transform=ax.transAxes,
            fontsize=8.5, color=T.fg, va="bottom", **SEMI)


def mix(c1, c2, t):
    a, b = np.array(to_rgb(c1)), np.array(to_rgb(c2))
    return tuple(a + (b - a) * t)


# ------------------------------------------------------------------ 1 teaser (photo + gestures)
def fig_teaser():
    T = LIGHT
    theme(T)
    plate = np.array(to_rgb(T.plate)) * 255
    photo = Image.open(os.path.join(PHOTOS, "team_setup_photo.png")).convert("RGB").crop((186, 150, 1280, 830))
    gest = np.asarray(Image.open(os.path.join(PHOTOS, "team_gestures.png")).convert("RGB")).astype(float)
    bg = gest[:20, :20].reshape(-1, 3).mean(0)
    gest = np.clip(gest * (plate / bg), 0, 255).astype(np.uint8)          # white-balance to the plate
    gest = gest[70:665, :]                                                # trim empty margins
    pw, ph = photo.size
    gh, gw = gest.shape[:2]
    gap, cmd_row = 0.22, 0.27
    H = 1.6
    for _ in range(30):                     # photo height = illustration height + the command row
        pwi = H * pw / ph
        gwi = W - pwi - gap
        ghi = gwi * gh / gw
        H = ghi + cmd_row
    fig = plt.figure(figsize=(W, H))
    a = fig.add_axes([0, 0, pwi / W, 1])
    a.imshow(photo, interpolation="lanczos")
    a.set_axis_off()
    pill = dict(boxstyle="round,pad=0.32,rounding_size=0.55", fc="white", ec="none", alpha=0.92)
    a.text(150, 72, "Transmitter", fontsize=7.6, color=T.fg, ha="left", va="center", bbox=pill, **SEMI)
    a.text(1030, 150, "Receiver: runs the recognizer", fontsize=7.6, color=T.fg, ha="right", va="center",
           bbox=pill, **SEMI)
    a.plot([150, 92], [92, 175], color="white", lw=2.2, solid_capstyle="round")
    a.plot([150, 92], [92, 175], color=T.teal, lw=1.0, solid_capstyle="round")
    a.plot([930, 925], [168, 300], color="white", lw=2.2, solid_capstyle="round")
    a.plot([930, 925], [168, 300], color=T.teal, lw=1.0, solid_capstyle="round")
    # 34 cm, measured along the base of the stand
    x0, y0, x1, y1 = 142, 500, 859, 623
    a.annotate("", xy=(x0, y0), xytext=(x1, y1),
               arrowprops=dict(arrowstyle="<->", color="white", lw=2.6, shrinkA=0, shrinkB=0, mutation_scale=8))
    a.annotate("", xy=(x0, y0), xytext=(x1, y1),
               arrowprops=dict(arrowstyle="<->", color=T.teal, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=7))
    a.text((x0 + x1) / 2 - 8, (y0 + y1) / 2 + 34, "34 cm", fontsize=7.6, color=T.teal_deep, ha="center",
           va="center", rotation=-9.5, bbox=pill, **SEMI)
    a.add_patch(FancyBboxPatch((4, 4), pw - 8, ph - 8, boxstyle="round,pad=0,rounding_size=14",
                               fill=False, ec="white", lw=0))
    b = fig.add_axes([(pwi + gap) / W, (H - ghi) / H, gwi / W, ghi / H])
    b.imshow(gest, interpolation="lanczos")
    b.set_axis_off()
    for xc, cmd in ((0.168, "next track"), (0.502, "previous track"), (0.836, "pause / play")):
        fig.text((pwi + gap + xc * gwi) / W, (cmd_row - 0.07) / H, "→ " + cmd, ha="center", va="top",
                 fontsize=7.8, color=T.teal_deep, **SEMI)
    fig.savefig(os.path.join(OUT_PDF, "teaser.pdf"), dpi=330, facecolor=T.plate)
    fig.savefig(os.path.join(OUT_WEB, "teaser.jpg"), dpi=300, facecolor=T.plate,
                pil_kwargs=dict(quality=88, optimize=True, progressive=True))
    if PREVIEW:
        fig.savefig(os.path.join(PREVIEW, "teaser.png"), dpi=170, facecolor=T.plate)
    plt.close(fig)
    print("wrote teaser")


# ------------------------------------------------------------------ 2 what a gesture looks like
def fig_gestures(T):
    theme(T)
    g = np.load(os.path.join(ASSETS, "gestures.npz"))
    p = np.load(os.path.join(ASSETS, "passes.npz"))
    cmap = LinearSegmentedColormap.from_list("seq", T.seq)
    fig = plt.figure(figsize=(W, 2.85))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.9, 1.1], hspace=0.2, wspace=0.09,
                          left=0.075, right=0.995, top=0.78, bottom=0.13)
    info = [("swipe", "Swipe", "next track", "2 dips"),
            ("swipe_back", "Swipe and back", "previous track", "3 dips"),
            ("palm", "Palm", "pause / play", "1 long dip")]
    xmax = 3.3
    for j, (k, name, cmd, ndip) in enumerate(info):
        ch, dt = g[k + "_change"], g[k + "_dt"]
        ch = np.apply_along_axis(lambda c: np.convolve(c, np.ones(5) / 5, mode="same"), 0, ch)
        ch = np.abs(ch)
        lim = float(np.percentile(ch, 99.2))
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(ch.T, aspect="auto", origin="lower", cmap=cmap, vmin=0, vmax=lim, interpolation="bilinear",
                  extent=[dt[0], dt[-1], 1, ch.shape[1]])
        ax.set_xlim(0, xmax)
        ax.set_yticks([1, 57, 114] if j == 0 else [])
        if j == 0:
            ax.set_ylabel("subcarrier")
        ax.tick_params(labelbottom=False, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(0, 1.16, name, transform=ax.transAxes, fontsize=9, color=T.fg, va="bottom", **SEMI)
        ax.text(0, 1.04, "→ " + cmd, transform=ax.transAxes, fontsize=7.4, color=T.muted, va="bottom")
        r = fig.add_subplot(gs[1, j], sharex=ax)
        gg, rr, pk = p[k + "_g"] + 0.5, p[k + "_r"], p[k + "_pk"]
        r.axhline(0, color=T.rule, lw=0.6)
        r.fill_between(gg, rr, 0, where=rr < 0, color=T.amber, alpha=T.fill_alpha * 1.3, lw=0)
        r.plot(gg, rr, color=T.fg, lw=1.0)
        r.plot(gg[pk], rr[pk], "o", ms=4.6, color=T.amber, mec=T.surface, mew=0.9, zorder=3)
        r.text(0.98, 0.1, ndip, transform=r.transAxes, ha="right", va="bottom", fontsize=7.2, color=T.fg, **SEMI)
        r.set_ylim(-44, 8)
        r.set_yticks([0, -30] if j == 0 else [])
        if j == 0:
            r.set_ylabel("RSSI (dB)")
        else:
            r.spines["left"].set_visible(False)
            r.tick_params(axis="y", length=0)
        r.set_xticks([0, 1, 2, 3])
        if j == 1:
            r.set_xlabel("seconds from the start of the window", labelpad=2)
    # colour key on its own row above the panels: "amplitude change  none [bar] large"
    cax = fig.add_axes([0.85, 0.955, 0.095, 0.022])
    cax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=cmap, extent=[0, 1, 0, 1])
    cax.set_axis_off()
    cax.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec=T.rule, lw=0.5, transform=cax.transAxes))
    fig.text(0.778, 0.966, "amplitude change", ha="right", va="center", fontsize=6.6, color=T.muted)
    fig.text(0.842, 0.966, "none", ha="right", va="center", fontsize=6.2, color=T.muted)
    fig.text(0.953, 0.966, "large", ha="left", va="center", fontsize=6.2, color=T.muted)
    save(fig, "gestures", T)


# ------------------------------------------------------------------ 3 the pipeline on the chip
def _box(ax, x, y, w, h, T, title, lines, kind="step", num=None, fs=6.3):
    if kind == "ext":
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc="none",
                                    ec=T.faint, lw=0.7, ls=(0, (2.5, 1.8))))
    elif kind == "core0":
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=T.surface,
                                    ec=T.rule, lw=0.7))
    elif kind == "hero":
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=T.teal,
                                    ec=T.teal, lw=0.7))
    else:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc=T.teal_tint,
                                    ec=T.teal_mid if T.name == "light" else T.teal_mid, lw=0.7))
    hero = kind == "hero"
    tc = T.on_teal if hero else T.fg
    bc = T.on_teal if hero else T.body
    tx = x + 1.6
    ty = y + h - 1.6
    if num is not None:
        ax.add_patch(Circle((x + 2.55, ty - 0.95), 1.25, fc=T.on_teal if hero else T.teal, ec="none"))
        ax.text(x + 2.55, ty - 0.98, str(num), ha="center", va="center", fontsize=6.0,
                color=T.teal if hero else T.on_teal, **SEMI)
        tx = x + 4.6
    ax.text(tx, ty, title, ha="left", va="top", fontsize=7.1, color=tc, **SEMI)
    for i, ln in enumerate(lines):
        ax.text(x + 1.6, ty - 3.55 - i * 2.55, ln, ha="left", va="top", fontsize=fs, color=bc)


def _arrow(ax, pts, T, color=None, lw=0.8):
    color = color or T.muted
    xs, ys = zip(*pts)
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, solid_capstyle="butt", solid_joinstyle="round")
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=6.5, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


def fig_pipeline(T):
    theme(T)
    H = 2.9
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * H / W)
    ax.set_axis_off()
    # lanes
    ax.add_patch(FancyBboxPatch((21.2, 28.6), 42.4, 15.4, boxstyle="round,pad=0,rounding_size=1.8",
                                fc=T.plate, ec="none"))
    ax.text(22.6, 42.9, "CORE 0 · WI-FI", fontsize=5.8, color=T.muted, va="top", **SEMI)
    ax.add_patch(FancyBboxPatch((0.4, 5.6), 99.2, 19.0, boxstyle="round,pad=0,rounding_size=1.8",
                                fc=T.plate, ec="none"))
    ax.text(13.0, 23.7, "CORE 1 · RECOGNIZER, 240 MHz", fontsize=5.8, color=T.muted, va="top", **SEMI)
    # top row
    yb, hb = 29.8, 10.6
    _box(ax, 0.4, yb, 17.6, hb, T, "Transmitter", ["2nd ESP32-S3, ESP-NOW", "200 packets/s, 40 MHz"], "ext")
    _box(ax, 23.0, yb, 18.4, hb, T, "CSI callback", ["114 amplitudes + RSSI", "copied for every packet"], "core0")
    _box(ax, 44.4, yb, 17.6, hb, T, "Packet queue", ["160 packets = 0.8 s", "44 KB internal RAM"], "core0")
    _box(ax, 80.0, yb, 19.6, hb, T, "Laptop (display only)", ["shows the gesture,", "presses the media key"], "ext")
    ym = yb + hb / 2
    _arrow(ax, [(18.0, ym), (23.0, ym)], T)
    ax.text(20.5, ym + 0.9, "air", ha="center", va="bottom", fontsize=5.6, color=T.muted)
    _arrow(ax, [(41.4, ym), (44.4, ym)], T)
    # bottom row
    yb2, hb2 = 7.6, 13.4
    n, x0, x1, gap = 6, 1.6, 98.4, 1.9
    w = (x1 - x0 - (n - 1) * gap) / n
    steps = [
        ("Clean", ["÷ the packet's mean,", "30 s history in PSRAM"], "step"),
        ("Motion score", ["how much each sub-", "carrier moved in 0.2 s"], "step"),
        ("Detect", ["start: > 1.4× quiet", "or a 6 dB drop; end:", "0.9 s of stillness"], "step"),
        ("Build window", ["±0.5 s around it,", "resampled to 160", "steps × 17 features"], "step"),
        ("Classify", ["3 × CNN + BiGRU,", "int8 · 103 KB flash", "139 ms for all three"], "hero"),
        ("Act", ["if p ≥ 0.6: blink the", "LED, send one line", "over USB"], "step"),
    ]
    xs = [x0 + i * (w + gap) for i in range(n)]
    for i, (title, lines, kind) in enumerate(steps):
        _box(ax, xs[i], yb2, w, hb2, T, title, lines, kind, num=i + 1, fs=6.0)
        if i:
            _arrow(ax, [(xs[i] - gap, yb2 + hb2 / 2), (xs[i], yb2 + hb2 / 2)], T)
    # queue -> step 1 (carriage return), step 6 -> laptop
    qx = 53.2
    _arrow(ax, [(qx, yb), (qx, 26.6), (xs[0] + w / 2, 26.6), (xs[0] + w / 2, yb2 + hb2)], T, color=T.teal, lw=0.9)
    ax.text(qx - 1.0, 27.1, "a task on core 1 drains the queue", ha="right", va="bottom", fontsize=5.6,
            color=T.muted)
    lx = xs[5] + w / 2
    _arrow(ax, [(lx, yb2 + hb2), (lx, yb)], T, color=T.teal, lw=0.9)
    ax.text(lx - 1.0, 27.1, "USB · 2.7 KB/s", ha="right", va="bottom", fontsize=5.6, color=T.muted)
    # what runs how often
    for (a_, b_, label) in ((xs[0], xs[2] + w, "every packet: 200 times a second"),
                            (xs[3], xs[5] + w, "once per movement")):
        ax.plot([a_, a_, b_, b_], [4.6, 3.9, 3.9, 4.6], color=T.faint, lw=0.6)
        ax.text((a_ + b_) / 2, 3.0, label, ha="center", va="top", fontsize=6.2, color=T.body, **SEMI)
    save(fig, "pipeline", T)


# ------------------------------------------------------------------ 4 the detector on a held-out stream
def fig_stream(T):
    theme(T)
    z = np.load(os.path.join(ASSETS, "stream.npz"))
    t, m, rs, segs, labels = z["t"], z["motion"], z["rssi"], z["segs"], list(z["labels"])
    name = {"swipe": ("Swipe", "next track"), "swipe_back": ("Swipe and back", "previous track"),
            "palm_in": ("Palm", "pause / play")}
    cls = {"swipe": 0, "swipe_back": 1, "palm_in": 2}
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 2.25), sharex=True,
                               gridspec_kw=dict(height_ratios=[1.3, 1], hspace=0.28))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.80, bottom=0.16)
    for (s, e, *pr), lab in zip(segs, labels):
        for ax in (a, b):
            ax.axvspan(s, e, color=T.teal_tint, lw=0, zorder=0)
        nm, act = name[lab]
        a.text((s + e) / 2, 1.24, nm, transform=a.get_xaxis_transform(), ha="center", va="bottom",
               fontsize=7.6, color=T.fg, **SEMI)
        a.text((s + e) / 2, 1.05, f"p = {pr[cls[lab]]:.2f}  →  {act}", transform=a.get_xaxis_transform(),
               ha="center", va="bottom", fontsize=6.8, color=T.muted)
    a.plot(t, m, color=T.teal, lw=1.05, zorder=3)
    a.axhline(1.4, color=T.muted, lw=0.7, ls=(0, (3, 2)), zorder=2)
    a.text(7.7, 1.4 + 1.6, "threshold, 1.4×", fontsize=6.0, color=T.muted, va="bottom")
    a.set_ylabel("motion\n(× quiet)", labelpad=4)
    a.set_ylim(0, 19)
    a.set_yticks([0, 10])
    b.plot(t, rs, color=T.fg, lw=0.95, zorder=3)
    b.set_ylabel("RSSI\n(dBm)", labelpad=4)
    b.set_yticks([-30, -55])
    b.set_xlabel("seconds", labelpad=1)
    b.set_xlim(t[0], t[-1])
    for ax in (a, b):
        clean(ax)
    a.tick_params(axis="x", length=0)
    a.spines["bottom"].set_color(T.rule)
    save(fig, "stream", T)


# ------------------------------------------------------------------ 5 the network and where its cost is
LAYERS = [  # name, op line, channels, steps, weights, MACs
    ("input", "17 features", 17, 160, 0, 0),
    ("conv", "k7, stride 2", 16, 80, 1904, 152320),
    ("conv", "k5, stride 2", 24, 40, 1920, 76800),
    ("conv", "k5, stride 2", 32, 20, 3840, 76800),
    ("conv", "k5, dilation 2", 32, 20, 5120, 102400),
    ("conv", "k5, dilation 4", 32, 20, 5120, 102400),
    ("BiGRU", "32 + 32 units", 64, 1, 12288, 245760),
    ("dense", "96 → 4", 4, 1, 416, 416),
]


def fig_arch(T):
    theme(T)
    H = 2.45
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * H / W)
    ax.set_axis_off()
    yc = 24.5
    widths, heights = [], []
    for nm, op, ch, st, wts, macs in LAYERS:
        if nm == "BiGRU":
            widths.append(3.2)
            heights.append(14.0)
        elif nm == "dense":
            widths.append(3.2)
            heights.append(6.5)
        else:
            widths.append(0.78 * np.sqrt(st))
            heights.append(3.0 + 0.36 * ch)
    gaps = 5.0
    x = 11.0
    xs = []
    for w_ in widths:
        xs.append(x)
        x += w_ + gaps
    tot_w = sum(wt for *_, wt, _m in LAYERS)
    tot_m = sum(mc for *_, mc in LAYERS)
    ax.text(0.6, yc + 2.0, "ONE NET", fontsize=5.8, color=T.muted, va="center", **SEMI)
    ax.text(0.6, yc - 0.6, "×3, averaged", fontsize=6.0, color=T.muted, va="center")
    dense_fc = T.teal_deep if T.name == "light" else T.teal_mid
    for i, ((nm, op, ch, st, wts, macs), x_, w_, h_) in enumerate(zip(LAYERS, xs, widths, heights)):
        fc, ec = {"input": (T.surface, T.faint), "BiGRU": (T.teal, T.teal),
                  "dense": (dense_fc, dense_fc)}.get(nm, (T.teal_tint, T.teal_mid))
        ax.add_patch(FancyBboxPatch((x_, yc - h_ / 2), w_, h_, boxstyle="round,pad=0,rounding_size=0.7",
                                    fc=fc, ec=ec, lw=0.7))
        if nm == "input":      # the 17 input channels, as faint rows
            for k in range(1, 6):
                yy = yc - h_ / 2 + k * h_ / 6
                ax.plot([x_ + 0.4, x_ + w_ - 0.4], [yy, yy], color=T.grid if T.name == "light" else T.rule, lw=0.5)
        cx = x_ + w_ / 2
        if nm == "dense":
            ax.text(cx, yc + h_ / 2 + 3.2, nm, ha="center", va="bottom", fontsize=7.0, color=T.fg, **SEMI)
            ax.text(cx, yc + h_ / 2 + 0.8, op, ha="center", va="bottom", fontsize=5.8, color=T.muted)
        else:
            ax.text(cx, yc + h_ / 2 + 1.0, nm, ha="center", va="bottom", fontsize=7.0, color=T.fg, **SEMI)
            ax.text(cx, yc - h_ / 2 - 1.2, op, ha="center", va="top", fontsize=5.8, color=T.muted)
            if st > 1:
                ax.text(cx, yc - h_ / 2 - 4.0, f"{ch} × {st}", ha="center", va="top", fontsize=6.4, color=T.body,
                        **SEMI)
        if i:
            x_prev = xs[i - 1] + widths[i - 1]
            _arrow(ax, [(x_prev + 0.5, yc), (x_ - 0.5, yc)], T, color=T.faint, lw=0.7)
        if wts:                # cost columns: share of one net's weights and MACs
            bw = 1.25
            for k, (val, tot, col) in enumerate(((wts, tot_w, T.teal_mid), (macs, tot_m, T.teal))):
                bx = cx - bw - 0.15 + k * (bw + 0.3)
                ax.add_patch(FancyBboxPatch((bx, 1.6), bw, max(14.0 * val / tot, 0.25),
                                            boxstyle="round,pad=0,rounding_size=0.25", fc=col, ec="none"))
            if macs >= 150000:
                ax.text(cx, 1.6 + 14.0 * max(macs / tot_m, wts / tot_w) + 0.5, f"{macs / tot_m:.0%} of MACs", ha="center",
                        va="bottom", fontsize=5.8, color=T.body, **SEMI)
    # output and the movement-length branch
    dx = xs[-1] + widths[-1]
    gx = xs[-1] + widths[-1] / 2
    _arrow(ax, [(dx + 0.5, yc), (dx + 3.4, yc)], T, color=T.faint, lw=0.7)
    ax.text(dx + 4.0, yc, "4 class\nprobabilities", ha="left", va="center", fontsize=6.2, color=T.body,
            linespacing=1.15, **SEMI)
    ax.add_patch(FancyBboxPatch((gx - 2.4, 13.4), 16.6, 3.8, boxstyle="round,pad=0,rounding_size=0.7",
                                fc=T.surface, ec=T.faint, lw=0.6))
    ax.text(gx - 2.4 + 8.3, 15.3, "movement length → 32", ha="center", va="center", fontsize=5.8, color=T.body)
    _arrow(ax, [(gx, 17.2), (gx, yc - 3.25 - 0.3)], T, color=T.faint, lw=0.7)
    # baseline + legend for the cost columns
    ax.plot([xs[1] - 2, xs[-1] + widths[-1] + 1.5], [1.6, 1.6], color=T.rule, lw=0.6)
    ax.text(0.6, 7.6, "COST", fontsize=5.8, color=T.muted, va="center", **SEMI)
    ax.add_patch(Rectangle((0.6, 4.1), 1.3, 1.3, fc=T.teal_mid, ec="none"))
    ax.text(2.4, 4.75, "weights", fontsize=6.0, color=T.body, va="center")
    ax.add_patch(Rectangle((0.6, 1.6), 1.3, 1.3, fc=T.teal, ec="none"))
    ax.text(2.4, 2.25, "MACs", fontsize=6.0, color=T.body, va="center")
    ax.text(dx + 4.0, 3.2, "share of\none net", fontsize=5.8, color=T.muted, va="center")
    save(fig, "arch", T)


# ------------------------------------------------------------------ 6 on the board: budget + timeline
def fig_hardware(T):
    """What the user waits for after the hand stops. (The resource budgets are in Table 2.)"""
    theme(T)
    fig = plt.figure(figsize=(W, 1.25))
    b = fig.add_axes([0.02, 0.33, 0.76, 0.42])
    wait, net = 0.9, 0.046
    b.barh(0, wait, left=0, height=0.62, color=T.gray_tint, ec=T.rule, lw=0.5)
    b.text(wait / 2, 0, "detector waits for 0.9 s of stillness", ha="center", va="center", fontsize=6.8,
           color=T.body)
    for k in range(3):
        b.barh(0, net - 0.004, left=wait + k * net + 0.002, height=0.62, color=T.teal, lw=0)
    end = wait + 3 * net
    b.plot([end], [0], marker="o", ms=6, color=T.amber, mec=T.surface, mew=0.9, zorder=4)
    b.annotate("3 networks × 46 ms = 139 ms", xy=(wait + 1.5 * net, 0.34), xytext=(wait - 0.03, 1.05),
               ha="right", va="center", fontsize=6.8, color=T.fg,
               arrowprops=dict(arrowstyle="-", color=T.faint, lw=0.6, shrinkA=2, shrinkB=0), **SEMI)
    b.text(end + 0.03, 0, "action at ≈ 1.04 s", ha="left", va="center", fontsize=6.8, color=T.fg, **SEMI)
    b.set_xlim(0, 1.3)
    b.set_ylim(-0.5, 1.3)
    b.set_yticks([])
    b.set_xticks([0, 0.25, 0.5, 0.75, 1.0, 1.25])
    b.set_xticklabels(["0", "0.25", "0.5", "0.75", "1.0", "1.25"])
    b.spines["left"].set_visible(False)
    b.set_xlabel("seconds after the hand stops", labelpad=2)
    fig.text(0.81, 0.56, "Meanwhile about 28 packets\nwait in the queue (17% of it)\ninstead of being dropped.",
             fontsize=6.4, color=T.muted, linespacing=1.3, va="center")
    save(fig, "hardware", T)


# ------------------------------------------------------------------ 7 accuracy: confusion + cutoff
def fig_accuracy(T):
    theme(T)
    ev = json.load(open(EVAL))
    m = np.array(ev["confusion"], float)
    names = ["swipe", "swipe and\nback", "palm", "other"]
    fig = plt.figure(figsize=(W, 2.55))
    a = fig.add_axes([0.105, 0.16, 0.25, 0.66])
    rowp = m / m.sum(1, keepdims=True)
    for i in range(4):
        for j in range(4):
            v = rowp[i, j]
            if i == j:
                col = mix(T.teal_tint, T.teal, min(1, v / 0.9))
                txtc = T.on_teal if v > 0.45 else T.fg
            else:
                col = mix(T.surface if T.name == "light" else T.plate, T.amber, min(1, v / 0.25) * 0.85)
                txtc = T.fg if v < 0.18 else T.on_teal
            a.add_patch(FancyBboxPatch((j + 0.04, 3 - i + 0.04), 0.92, 0.92, boxstyle="round,pad=0,rounding_size=0.08",
                                       fc=col, ec="none"))
            a.text(j + 0.5, 3 - i + 0.57, f"{v:.0%}", ha="center", va="center", fontsize=7.2, color=txtc,
                   **(SEMI if i == j else {}))
            a.text(j + 0.5, 3 - i + 0.28, f"{int(m[i, j])}", ha="center", va="center", fontsize=5.4,
                   color=txtc, alpha=0.85)
    a.set_xlim(0, 4)
    a.set_ylim(0, 4)
    a.set_xticks(np.arange(4) + 0.5)
    a.set_xticklabels(names, fontsize=6.4)
    a.set_yticks(np.arange(4) + 0.5)
    a.set_yticklabels(names[::-1], fontsize=6.4)
    a.tick_params(length=0, pad=2)
    for s in a.spines.values():
        s.set_visible(False)
    a.set_xlabel("predicted", labelpad=2)
    a.set_ylabel("performed", labelpad=2)
    a.xaxis.set_label_position("bottom")
    a.text(-0.36, 1.09, "a", transform=a.transAxes, fontsize=8.5, color=T.teal, va="bottom", **SEMI)
    a.text(-0.27, 1.09, f"Confusion, {ev['n']:,} held-out gestures", transform=a.transAxes, fontsize=8.5,
           color=T.fg, va="bottom", **SEMI)

    b = fig.add_axes([0.52, 0.16, 0.36, 0.66])
    cut = np.array([r["cutoff"] for r in ev["cutoff"]])
    keep = (cut >= 0.34) & (cut <= 0.95)
    series = [("right", "right action", T.teal), ("none", "no action", T.gray), ("wrong", "wrong action", T.amber)]
    for key, lab, col in series:
        y = np.array([r[key] for r in ev["cutoff"]]) * 100
        b.plot(cut[keep], y[keep], color=col, lw=1.6, solid_capstyle="round")
        b.text(0.962, y[keep][-1], lab, color=T.fg, fontsize=6.8, va="center", ha="left", **SEMI)
    b.axvline(0.6, color=T.faint, lw=0.7, zorder=0)
    r6 = next(r for r in ev["cutoff"] if abs(r["cutoff"] - 0.6) < 1e-6)
    for key, lab, col in series:
        b.plot([0.6], [r6[key] * 100], "o", ms=4.8, color=col, mec=T.surface, mew=0.9, zorder=4)
        # placed where no line runs: above-right, above-left, and right of the dot between the lines
        x_, dy, ha, va = {"right": (0.614, 4.0, "left", "bottom"), "none": (0.586, 4.0, "right", "bottom"),
                          "wrong": (0.614, 3.0, "left", "bottom")}[key]
        b.text(x_, r6[key] * 100 + dy, f"{r6[key] * 100:.1f}%", ha=ha, va=va, fontsize=6.3, color=T.fg)
    b.text(0.605, 101, "deployed cutoff 0.6", ha="left", va="bottom", fontsize=6.2, color=T.muted)
    b.set_xlim(0.34, 0.95)
    b.set_ylim(0, 100)
    b.set_yticks([0, 25, 50, 75, 100])
    b.set_yticklabels(["0", "25", "50", "75", "100%"])
    b.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    b.grid(axis="y", color=T.grid, lw=0.6)
    b.set_axisbelow(True)
    b.set_xlabel("confidence needed to act", labelpad=2)
    b.text(-0.13, 1.09, "b", transform=b.transAxes, fontsize=8.5, color=T.teal, va="bottom", **SEMI)
    b.text(-0.08, 1.09, "What the confidence cutoff trades", transform=b.transAxes, fontsize=8.5,
           color=T.fg, va="bottom", **SEMI)
    save(fig, "accuracy", T)


# ------------------------------------------------------------------ 8 what moved accuracy
def fig_levers(T):
    theme(T)
    rows = [  # change, detail, before, after, test set
        ("Count RSSI dips as features", "swipe vs. swipe and back, gradient boosting", 60, 74, "early sessions"),
        ("CNN ensemble instead of boosting", "same features, 3 nets averaged", 80.6, 85.0, "294 gestures"),
        ("Train on natural-pace gestures", "weighted 3× over prompted ones", 76, 91, "4 person-days"),
        ("int8 weights and activations", "simulated, stricter than the board", 83.8, 83.9, "1,153 gestures"),
        ("Fine-tune on 3 examples each", "one weak session; PC only, not on chip", 68, 91, "41 gestures"),
    ]
    fig = plt.figure(figsize=(W, 2.42))
    ax = fig.add_axes([0.385, 0.03, 0.44, 0.79])
    n = len(rows)
    for i, (chg, det, b0, b1, test) in enumerate(rows):
        y = n - 1 - i
        ax.plot([b0, b1], [y, y], color=T.teal_mid if T.name == "light" else T.teal_mid, lw=2.2,
                solid_capstyle="round", zorder=2)
        ax.plot([b0], [y], "o", ms=5.6, mfc=T.surface, mec=T.faint, mew=1.2, zorder=3)
        ax.plot([b1], [y], "o", ms=5.8, color=T.teal, mec=T.surface, mew=0.9, zorder=4)
        lo, hi = min(b0, b1), max(b0, b1)
        if abs(b1 - b0) < 2:
            ax.text(hi + 1.6, y, f"{b0:g} → {b1:g}%  (no loss)", va="center", ha="left", fontsize=6.6, color=T.fg,
                    **SEMI)
        else:
            ax.text(lo - 1.6, y, f"{b0:g}", va="center", ha="right", fontsize=6.6, color=T.muted)
            ax.text(hi + 1.6, y, f"{b1:g}%", va="center", ha="left", fontsize=6.8, color=T.fg, **SEMI)
        yf = 0.03 + 0.79 * (y + 0.6) / (n + 0.2)      # same mapping as the axes: y in [-0.6, n - 0.4]
        fig.text(0.008, yf + 0.026, chg, fontsize=7.2, color=T.fg, va="center", **SEMI)
        fig.text(0.008, yf - 0.030, det, fontsize=6.2, color=T.muted, va="center")
        fig.text(0.995, yf, test, fontsize=6.4, color=T.muted, va="center", ha="right")
    ax.set_xlim(52, 100)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks([])
    ax.set_xticks([60, 70, 80, 90, 100])
    ax.set_xticklabels(["60", "70", "80", "90", "100%"])
    ax.grid(axis="x", color=T.grid, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0, pad=1)
    ax.xaxis.tick_top()
    fig.text(0.008, 0.962, "CHANGE", fontsize=5.8, color=T.muted, va="center", **SEMI)
    fig.text(0.995, 0.962, "TEST SET", fontsize=5.8, color=T.muted, ha="right", va="center", **SEMI)
    # legend, in the header row
    lx = 0.385 + 0.44 / 2
    fig.lines.append(matplotlib.lines.Line2D([lx - 0.075], [0.962], transform=fig.transFigure, marker="o", ms=5.0,
                                             mfc=T.surface, mec=T.faint, mew=1.1, ls=""))
    fig.text(lx - 0.062, 0.962, "before", fontsize=6.4, color=T.body, va="center")
    fig.lines.append(matplotlib.lines.Line2D([lx + 0.02], [0.962], transform=fig.transFigure, marker="o", ms=5.2,
                                             color=T.teal, mec=T.surface, mew=0.9, ls=""))
    fig.text(lx + 0.033, 0.962, "after", fontsize=6.4, color=T.body, va="center")
    save(fig, "levers", T)


def main():
    for d in (OUT_WEB, OUT_PDF, PREVIEW):
        if d:
            os.makedirs(d, exist_ok=True)
    fig_teaser()
    for T in (LIGHT, DARK):
        fig_gestures(T)
        fig_pipeline(T)
        fig_stream(T)
        fig_arch(T)
        fig_hardware(T)
        fig_accuracy(T)
        fig_levers(T)


if __name__ == "__main__":
    main()
