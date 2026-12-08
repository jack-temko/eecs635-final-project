"""How one real movement becomes the CNN's input, as one continuous 3b1b-style morph.

    python docs/animation/prepare_input_data.py          # once: data/input_pipeline.npz (+ checks)
    python docs/animation/input_pipeline.py [-q h|m|l]    # render all parts, join -> out/input_pipeline.mp4
    manim -qm docs/animation/input_pipeline.py P10Change  # one part

Eleven Scenes, P01..P11. Each one starts on exactly the frame the previous one ends on (the
layout is rebuilt by the same builder functions), so the joined video plays as one take while the
parts can be rendered in parallel and fixed one at a time.

Needs Manim Community Edition and LaTeX. Everything drawn is one real swipe + back (classroom
session 20261203_095659, segment 5) as exported by prepare_input_data.py, which checks every
step against the project's own code. The few things recomputed here for drawing (per-subcarrier
flicker, interpolation onto a uniform time axis) repeat that code.
"""

import os
import subprocess
import sys

import numpy as np
from manim import *  # noqa: F401,F403  (manim's documented usage)

HERE = os.path.dirname(os.path.abspath(__file__))
Z = np.load(os.path.join(HERE, "data", "input_pipeline.npz"))

# ================================================================ palette (manim / 3b1b defaults)
NSUB = 114
SUBCOL = color_gradient([BLUE_E, BLUE, TEAL, GREEN, YELLOW], NSUB)   # colour = subcarrier index
MOTC, RSSC, BANDC, CHGC, DURC = YELLOW, GREEN, BLUE, ORANGE, PURPLE
UPC, DOWNC = RED, BLUE                                               # stronger / weaker


def ramp(stops):
    """Colormap from hex stops: f(v in 0..1, any shape) -> uint8 RGB."""
    rgb = np.array([[int(s[i:i + 2], 16) for i in (1, 3, 5)] for s in stops], float)

    def f(v):
        v = np.clip(np.nan_to_num(v), 0, 1) * (len(rgb) - 1)
        i = np.minimum(v.astype(int), len(rgb) - 2)
        fr = (v - i)[..., None]
        return (rgb[i] * (1 - fr) + rgb[i + 1] * fr).astype(np.uint8)
    return f


HEAT = ramp(["#000000", "#12304A", "#236B8E", "#5CD0B3", "#F7D96F"])     # amplitude
DIV = ramp(["#58C4DD", "#1B4A5C", "#000000", "#6B2A2A", "#FC6255"])      # change: weaker / stronger


def hexcol(rgb):
    return "#%02X%02X%02X" % tuple(int(x) for x in rgb)


# ================================================================ data in display units
T0 = float(Z["wa"]) - 1.5                       # display time 0 = 1.5 s before the window
tP = Z["t_pk"] - T0                             # packets
tG = Z["t_g"] - T0                              # 50 Hz grid
TEND = float(tP[-1])
ST, EN = float(Z["start"]) - T0, float(Z["end"]) - T0
WA, WB = float(Z["wa"]) - T0, float(Z["wb"]) - T0
A = Z["amp_pk"]                                 # (packets, 114) gain-normalized amplitudes
TU = np.linspace(0, TEND, 1450)                 # uniform time, only for drawing the packet heatmap
AU = np.stack([np.interp(TU, tP, A[:, k]) for k in range(NSUB)], 0)
RAW_LO, RAW_HI = float(np.percentile(AU, 1)), float(np.percentile(AU, 99))
SUBG = np.stack([np.interp(Z["t_g"], Z["t_pk"], A[:, k]) for k in range(NSUB)], 1)   # (grid, 114)
FLOOR = float(np.median(Z["floor_g"]))
M0 = float(Z["med_g"][0])
XG = Z["X_g"]
Z16_LO, Z16_HI = float(np.percentile(XG[:, :16], 1)), float(np.percentile(XG[:, :16], 99))
REL_HI = 3.0                                    # colour limit for changes (~98th pct of |band change|: 2.97)


def pad(y, f=0.12):
    p = f * float(np.ptp(y))
    return [float(np.min(y)) - p, float(np.max(y)) + p]


MOTS = {   # the motion channel in each state it passes through: x, y, y-range, ticks, label
    "pk": dict(x=tP, y=Z["motion_pk"], yr=[0, 0.2], tk=[(0, "0"), (0.1, "0.1")], sub=r"$\sigma/\mu$"),
    "grid": dict(x=tG, y=Z["mot_g"], yr=[0, 0.2], tk=[(0, "0"), (0.1, "0.1")], sub=r"$\sigma/\mu$"),
    "floor": dict(x=tG, y=Z["mot_g"] / (Z["floor_g"] + 1e-6), yr=[0, 0.2 / FLOOR],
                  tk=[(1, r"1\times"), (4, r"4\times")], sub=r"$\div$ floor"),
    "z": dict(x=tG, y=XG[:, 16], yr=pad(XG[:, 16]), tk=[(0, "0"), (2, "2")], sub=r"$z$"),
}
RSSS = {
    "raw": dict(x=tP, y=Z["rssi_pk"].astype(float), yr=[-48, -20], tk=[(-45, "-45"), (-25, "-25")], sub="dBm"),
    "rel": dict(x=tG, y=Z["rssi_g"] - Z["med_g"], yr=[-48 - M0, -20 - M0], tk=[(-20, "-20"), (0, "0")],
                sub=r"$-$ median"),
    "z": dict(x=tG, y=XG[:, 17], yr=pad(XG[:, 17]), tk=[(-2, "-2"), (0, "0")], sub=r"$z$"),
}

# ================================================================ layout
X0, X1 = -4.6, 6.0
DW, DXC = X1 - X0, (X0 + X1) / 2
LAB_X = X0 - 0.55                               # right edge of the channel labels
HEAT_Y, HEAT_H = 1.8, 2.4
MOT_Y, MOT_H = -0.3, 1.1
RSS_Y, RSS_H = -1.75, 1.1
TICK_Y = -2.55
BAR_C, BAR_W, BAR_H = np.array([0.45, -0.35, 0.0]), 10.4, 3.9
STK = dict(heat=(2.68, 0.9), mot=(1.8, 0.46), rss=(1.2, 0.46))       # the compact stack of parts 10-11
TR_Y0, TR_DY, TR_H = 0.6, 0.36, 0.3                                    # the 9 |change| tracks under it
TITLES = ["One packet", "Automatic gain", "The stream", "Motion", "A regular clock", "Against the recent past",
          "16 bands", "Session statistics", "The window", "Change, per subcarrier", "The package"]


# ================================================================ small builders
def mt(s, size=30, color=WHITE):
    return MathTex(s, font_size=size, color=color)


def tx(s, size=30, color=WHITE):
    return Tex(s, font_size=size, color=color)


def axes(xr, yr, w, h, color=GREY_D):
    return Axes(x_range=[xr[0], xr[1], 1], y_range=[yr[0], yr[1], 1], x_length=w, y_length=h, tips=False,
                axis_config={"color": color, "stroke_width": 2, "include_ticks": False})


def slot_axes(yc, h, yr, xr=None, x0=X0, x1=X1):
    xr = xr or [0, TEND]
    return axes(xr, yr, x1 - x0, h).move_to([(x0 + x1) / 2, yc, 0])


def pts(ax, x, y):
    """Vectorized ax.c2p for whole arrays (c2p one point at a time is slow for 1000s of points)."""
    x0, x1 = ax.x_range[:2]
    y0, y1 = ax.y_range[:2]
    o = ax.c2p(x0, y0)
    px, py = ax.c2p(x1, y0) - o, ax.c2p(x0, y1) - o
    x, y = np.asarray(x, float), np.asarray(y, float)
    return o + ((x - x0) / (x1 - x0))[:, None] * px + ((y - y0) / (y1 - y0))[:, None] * py


def curve(ax, x, y, color, width=3.0, opacity=1.0):
    m = VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity)
    return m.set_points_as_corners(pts(ax, x, y))


def flat_at(c, y, opacity=0.9):
    """c squashed onto the horizontal line y: the start of a 'peel this row out' morph."""
    return c.copy().stretch_to_fit_height(1e-3).move_to([c.get_x(), y, 0]).set_stroke(opacity=opacity)


def hline(ax, y, color, width=2.5, dashed=True):
    a, b = ax.c2p(ax.x_range[0], y), ax.c2p(ax.x_range[1], y)
    return DashedLine(a, b, color=color, stroke_width=width, dash_length=0.08) if dashed else \
        Line(a, b, color=color, stroke_width=width)


def yticks(ax, tk, size=20):
    return VGroup(*[mt(s, size, GREY_B).next_to(ax.c2p(ax.x_range[0], v), LEFT, 0.1) for v, s in tk])


def chan_label(main, sub, color, yc):
    g = VGroup(tx(main, 28, color), tx(sub, 22, GREY_B)).arrange(DOWN, buff=0.06, aligned_edge=RIGHT)
    return g.move_to([LAB_X, yc, 0], aligned_edge=RIGHT)


def heat(M, w, h, cmap=HEAT, lo=None, hi=None, sym=False, smooth=True):
    """M: (rows, cols) -> image, row 0 drawn at the BOTTOM."""
    if sym:
        hi = float(np.percentile(np.abs(M), 98)) if hi is None else hi
        lo = -hi
    lo = float(np.percentile(M, 1)) if lo is None else lo
    hi = float(np.percentile(M, 99)) if hi is None else hi
    img = ImageMobject(cmap((M[::-1] - lo) / (hi - lo + 1e-12)))
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bilinear" if smooth else "nearest"])
    return img.stretch_to_fit_width(w).stretch_to_fit_height(h)


def bar_rects(ax, vals, colors, frac=0.72):
    """One bar per subcarrier on axes whose x range is [0, 114]; negative bars hang down."""
    w = frac * ax.x_length / (ax.x_range[1] - ax.x_range[0])
    g = VGroup()
    for k, v in enumerate(vals):
        b, tp = ax.c2p(k + 0.5, 0), ax.c2p(k + 0.5, v)
        r = Rectangle(width=w, height=max(abs(tp[1] - b[1]), 1e-3), stroke_width=0, fill_opacity=1,
                      fill_color=colors[k] if isinstance(colors, (list, tuple)) else colors)
        g.add(r.move_to(b, aligned_edge=DOWN if v >= 0 else UP))
    return g


def row_y(k, n=NSUB, yc=HEAT_Y, h=HEAT_H):
    return yc - h / 2 + (k + 0.5) * h / n


def tx_of(t):
    return X0 + DW * t / TEND


def make_tag(n):
    return tx(rf"{n}.\ \ {TITLES[n - 1]}", 28, GREY_B).to_corner(UL, buff=0.32)


# ---------------------------------------------------------------- bar chart of one packet (parts 1-3)
def bar_axes(yr):
    return axes([0, NSUB], yr, BAR_W, BAR_H, GREY_B).move_to(BAR_C)


def bar_labels(ax, ylab, tk):
    return VGroup(mt(ylab, 34).next_to(ax, LEFT, 0.75), yticks(ax, tk, 22),
                  VGroup(*[mt(str(k), 22, GREY_B).next_to(ax.c2p(k + 0.5, 0), DOWN, 0.12) for k in (0, 57, 113)]),
                  tx("subcarrier $k$", 26, GREY_B).next_to(ax, DOWN, 0.45))


RAW_TK = [(20, "20"), (40, "40"), (60, "60")]
NORM_TK = [(0.5, "0.5"), (1, "1"), (1.5, "1.5")]


# ---------------------------------------------------------------- the time-aligned dashboard (parts 3-9)
def dash(heat_kind="raw", mot=None, rss=None):
    """heat_kind: raw (114 subcarriers) | band16 | z (16 z-scored bands); mot / rss: a key of MOTS / RSSS."""
    d = {}
    if heat_kind == "raw":
        img = heat(AU, DW, HEAT_H, HEAT, RAW_LO, RAW_HI)
        lab = chan_label(r"$a_k(t)$", "114 subcarriers", BANDC, HEAT_Y)
        x0, x1 = 0.0, TEND
    else:
        M = Z["bands_g"] if heat_kind == "band16" else XG[:, :16]
        lo, hi = (RAW_LO, RAW_HI) if heat_kind == "band16" else (Z16_LO, Z16_HI)
        img = heat(M.T, 1, HEAT_H, HEAT, lo, hi, smooth=False)
        lab = chan_label("bands", "16 rows" if heat_kind == "band16" else r"16 rows, $z$", BANDC, HEAT_Y)
        x0, x1 = float(tG[0]), float(tG[-1])
    img.stretch_to_fit_width(tx_of(x1) - tx_of(x0)).move_to([(tx_of(x0) + tx_of(x1)) / 2, HEAT_Y, 0])
    d["heat"], d["heat_lab"] = img, lab
    d["ticks"] = VGroup(*[mt(str(s), 22, GREY_B).move_to([tx_of(s), TICK_Y, 0]) for s in range(0, 8)],
                        tx("seconds", 22, GREY_B).move_to([tx_of(7) + 0.75, TICK_Y, 0]))
    for key, spec, yc, h, col, name in (("mot", MOTS.get(mot), MOT_Y, MOT_H, MOTC, "motion"),
                                        ("rss", RSSS.get(rss), RSS_Y, RSS_H, RSSC, "RSSI")):
        if spec is None:
            continue
        ax = slot_axes(yc, h, spec["yr"])
        d[key + "_ax"] = ax
        d[key + "_c"] = curve(ax, spec["x"], spec["y"], col, 2.6)
        d[key + "_tk"] = yticks(ax, spec["tk"])
        d[key + "_lab"] = chan_label(name, spec["sub"], col, yc)
    return d


ORDER = ("heat", "heat_lab", "ticks", "mot_ax", "mot_c", "mot_tk", "mot_lab", "rss_ax", "rss_c", "rss_tk", "rss_lab")


def mobs(d):
    return [d[k] for k in ORDER if k in d]


# ---------------------------------------------------------------- the window over 160 steps (parts 9-11)
XW = Z["Xw"]
XWR = Z["Xw_rel"]
STEPS = np.arange(160)


def wdash(heat_kind="xw", layout="dash"):
    """heat_kind: xw (z-scored bands) | rel (bands minus the window start).
    layout 'dash': the dashboard slots; 'stack': the compact stack of parts 10-11."""
    d = {}
    if layout == "dash":
        (hy, hh), (my, mh), (ry, rh) = (HEAT_Y, HEAT_H), (MOT_Y, MOT_H), (RSS_Y, RSS_H)
    else:
        (hy, hh), (my, mh), (ry, rh) = STK["heat"], STK["mot"], STK["rss"]
    if heat_kind == "xw":
        img = heat(XW[:, :16].T, DW, hh, HEAT, Z16_LO, Z16_HI, smooth=False)
    else:
        img = heat(XWR[:, :16].T, DW, hh, DIV, hi=REL_HI, sym=True, smooth=False)
    d["heat"] = img.move_to([DXC, hy, 0])
    small = layout == "stack"
    lab = (lambda m, s, c, y: VGroup(tx(m, 24, c)).move_to([LAB_X, y, 0], aligned_edge=RIGHT)) if small else chan_label
    d["heat_lab"] = lab("bands", r"16 rows, $z$" if heat_kind == "xw" else "change", BANDC, hy)
    for key, c, yc, h, col, name, spec in (("mot", 16, my, mh, MOTC, "motion", MOTS["z"]),
                                           ("rss", 17, ry, rh, RSSC, "RSSI", RSSS["z"])):
        ax = slot_axes(yc, h, spec["yr"], [0, 159])
        d[key + "_ax"] = ax
        d[key + "_c"] = curve(ax, STEPS, XW[:, c], col, 2.2 if small else 2.6)
        d[key + "_lab"] = lab(name, r"$z$", col, yc)
        if not small:
            d[key + "_tk"] = yticks(ax, spec["tk"])
    if not small:
        d["ticks"] = VGroup(*[mt(str(s), 22, GREY_B).move_to([X0 + DW * s / 159, TICK_Y, 0]) for s in (0, 40, 80, 120, 159)],
                            tx("step", 22, GREY_B).move_to([X1 + 0.55, TICK_Y, 0]))
    return d


EZ = Z["ez"]
EZR = [float(EZ.min()) - 0.2, float(EZ.max()) + 0.2]


def tracks(values, yr, x0=X0, x1=X1, y0=TR_Y0, dy=TR_DY, h=TR_H):
    """The 9 |change| channels as stacked small plots: (axes, curves, labels)."""
    axs, cs, labs = VGroup(), VGroup(), VGroup()
    for i in range(9):
        ax = slot_axes(y0 - i * dy, h, yr, [0, 159], x0, x1)
        axs.add(ax)
        cs.add(curve(ax, STEPS, values[:, i], CHGC if i < 8 else RED, 2.0))
        labs.add(tx(f"group {i + 1}" if i < 8 else "all 114", 20, CHGC if i < 8 else RED)
                 .move_to([x0 - 0.55, y0 - i * dy, 0], aligned_edge=RIGHT))
    return axs, cs, labs


# ================================================================ scene skeleton
ONE_LINE = TexTemplate(documentclass=r"\documentclass[preview,varwidth=60cm]{standalone}")   # no line breaks


class Part(Scene):
    N = 0

    def setup(self):
        self.capm = None

    def tag_in(self):
        """The corner step label: morphs from the previous part's label."""
        new = make_tag(self.N)
        if self.N > 1:
            old = make_tag(self.N - 1)
            self.add(old)
            self.play(ReplacementTransform(old, new), run_time=0.8)
        else:
            self.play(FadeIn(new, shift=0.1 * DOWN))

    def cap(self, s, hold=2.5, t2c=None):
        """Bottom caption (replaces the previous one), then wait `hold` seconds."""
        c = Tex(s, font_size=32, tex_to_color_map=t2c or {}, tex_template=ONE_LINE)
        if c.width > 13.4:
            c.scale_to_fit_width(13.4)
        c.to_edge(DOWN, buff=0.3)
        anims = [FadeIn(c, shift=0.1 * UP)]
        if self.capm is not None:
            anims.append(FadeOut(self.capm, shift=0.1 * UP))
        self.play(*anims, run_time=0.6)
        self.capm = c
        if hold:
            self.wait(hold)

    def uncap(self):
        if self.capm is not None:
            self.play(FadeOut(self.capm), run_time=0.5)
            self.capm = None


# ================================================================ 1. one packet
class P01Packet(Part):
    N = 1

    def construct(self):
        title = tx(r"How a hand wave becomes a $17 \times 160$ input", 54)
        sub = tx("one real swipe + back, every step from the radio to the network", 32, GREY_B).next_to(title, DOWN, 0.4)
        self.play(Write(title), run_time=1.6)
        self.play(FadeIn(sub, shift=0.2 * UP))
        self.wait(1.5)
        self.play(FadeOut(title, shift=0.3 * UP), FadeOut(sub, shift=0.3 * UP))
        self.tag_in()

        H = Z["H_quiet"]
        plane = NumberPlane(x_range=[-80, 80, 20], y_range=[-80, 80, 20], x_length=5.2, y_length=5.2,
                            background_line_style={"stroke_color": BLUE_D, "stroke_width": 1.5, "stroke_opacity": 0.45},
                            axis_config={"stroke_color": GREY_A, "stroke_width": 2}, faded_line_ratio=2)
        plane.move_to(LEFT * 3.6 + DOWN * 0.35)
        o = plane.c2p(0, 0)
        re_l = mt(r"\mathrm{Re}", 28).next_to(plane.c2p(80, 0), DOWN, 0.1).shift(LEFT * 0.2)
        im_l = mt(r"\mathrm{Im}", 28).next_to(plane.c2p(0, 80), RIGHT, 0.12).shift(DOWN * 0.15)
        vecs = VGroup(*[Arrow(o, plane.c2p(h.real, h.imag), buff=0, color=SUBCOL[k], stroke_width=2.6,
                              max_tip_length_to_length_ratio=0.07, max_stroke_width_to_length_ratio=8)
                        for k, h in enumerate(H)])
        cbar = VGroup(*[Rectangle(width=0.03, height=0.16, stroke_width=0, fill_opacity=1, fill_color=SUBCOL[k])
                        for k in range(NSUB)]).arrange(RIGHT, buff=0).next_to(plane, UP, 0.2)
        cbl = VGroup(mt("k=0", 22, GREY_B).next_to(cbar, LEFT, 0.12), mt("k=113", 22, GREY_B).next_to(cbar, RIGHT, 0.12))

        self.play(Create(plane, lag_ratio=0.05), FadeIn(re_l, im_l), run_time=1.5)
        self.cap(r"Every packet measures the channel on 114 subcarriers: one complex number $H_k$ each", 0,
                 {"$H_k$": YELLOW})
        self.play(LaggedStart(*[GrowArrow(v) for v in vecs], lag_ratio=0.02), FadeIn(cbar, cbl), run_time=3)
        self.wait(1.5)

        k = 57
        h = H[k]
        others = VGroup(*[v for i, v in enumerate(vecs) if i != k])
        tip = plane.c2p(h.real, h.imag)
        re_leg = Line(o, plane.c2p(h.real, 0), color=MAROON, stroke_width=6)
        im_leg = Line(plane.c2p(h.real, 0), tip, color=TEAL, stroke_width=6)
        re_n = mt(f"{int(h.real)}", 30, MAROON).next_to(re_leg, DOWN, 0.12)
        im_n = mt(f"{int(h.imag)}", 30, TEAL).next_to(im_leg, RIGHT, 0.12)
        eq1 = MathTex(r"H_{57}", "=", f"{int(h.real)}", "+", f"{int(h.imag)}", "i", font_size=48)
        eq2 = MathTex(r"|H_{57}|^2", "=", f"{int(h.real)}^2", "+", f"{int(h.imag)}^2", font_size=48)
        eq3 = MathTex(r"|H_{57}|", "=", f"{abs(h):.1f}", font_size=48)
        for e in (eq1, eq2):
            e[0].set_color(YELLOW)
            e[2].set_color(MAROON)
            e[4].set_color(TEAL)
        eq3[0].set_color(YELLOW)
        VGroup(eq1, eq2, eq3).arrange(DOWN, buff=0.45, aligned_edge=LEFT).move_to(RIGHT * 3.3 + UP * 0.6)
        self.play(others.animate.set_opacity(0.15), vecs[k].animate.set_color(YELLOW).set_stroke(width=4))
        self.cap(r"Subcarrier 57: a real part and an imaginary part, each sent as an 8-bit integer", 0)
        self.play(Create(re_leg), FadeIn(re_n, shift=0.1 * DOWN))
        self.play(Create(im_leg), FadeIn(im_n, shift=0.1 * RIGHT))
        self.play(TransformFromCopy(VGroup(re_n, im_n), VGroup(eq1[2], eq1[4])),
                  Write(VGroup(eq1[0], eq1[1], eq1[3], eq1[5])), run_time=1.5)
        self.wait(1)
        self.cap(r"Its length $|H_k|$ is how strongly that subcarrier arrived", 0, {"$|H_k|$": YELLOW})
        self.play(TransformMatchingShapes(eq1.copy(), eq2), run_time=1.5)
        br = BraceBetweenPoints(o, tip, direction=rotate_vector(normalize(tip - o), PI / 2), color=YELLOW)
        self.play(TransformMatchingShapes(eq2.copy(), eq3), GrowFromCenter(br), run_time=1.5)
        self.wait(2)

        # drop every angle: all vectors swing upright about the origin
        self.cap(r"Keep every length $|H_k|$; throw away every angle", 0, {"$|H_k|$": YELLOW})
        self.play(FadeOut(re_leg, im_leg, re_n, im_n, br, eq1, eq2), others.animate.set_opacity(1),
                  vecs[k].animate.set_color(SUBCOL[k]).set_stroke(width=2.6), eq3.animate.scale(0.75).to_corner(UR, buff=0.4))
        turns = [((PI / 2 - np.angle(x)) + PI) % TAU - PI for x in H]          # shortest way to vertical
        self.play(*[Rotate(v, angle=a, about_point=o) for v, a in zip(vecs, turns)], run_time=2.5)
        self.wait(0.5)

        # ... and line up as bars
        ax = bar_axes([0, 80])
        bars = bar_rects(ax, np.abs(H), SUBCOL)
        labs = bar_labels(ax, r"|H_k|", RAW_TK)
        self.play(FadeOut(plane, re_l, im_l, cbar, cbl), FadeIn(ax),
                  LaggedStart(*[Transform(v, b) for v, b in zip(vecs, bars)], lag_ratio=0.008), run_time=3)
        self.play(FadeIn(labs), run_time=0.8)
        self.cap("One packet is now 114 amplitudes", 2)
        self.play(FadeOut(eq3), run_time=0.5)
        self.uncap()
        self.remove(vecs)
        self.add(bars)


# ================================================================ 2. automatic gain
class P02Gain(Part):
    N = 2

    def construct(self):
        ax = bar_axes([0, 80])
        bars = bar_rects(ax, np.abs(Z["H_quiet"]), SUBCOL)
        labs = bar_labels(ax, r"|H_k|", RAW_TK)
        self.add(ax, bars, labs)
        self.tag_in()

        t, g, R, Nn = tP, Z["gain_pk"], Z["amp_raw_pk"], A
        q = np.where(t < ST - 0.3)[0]                     # quiet packets: find a close pair with very different gain
        _, i, j = min((np.abs(Nn[a] - Nn[b]).mean(), a, b) for a in q for b in q
                      if abs(a - b) < 15 and g[a] < 46 and g[b] > 51)

        ml = hline(ax, np.abs(Z["H_quiet"]).mean(), YELLOW, 3)
        ml_l = mt(r"\overline{|H|}", 32, YELLOW).next_to(ml, RIGHT, 0.12)
        self.play(Create(ml), FadeIn(ml_l))
        self.cap(r"Their average height: the packet's mean amplitude $\overline{|H|}$", 2, {r"$\overline{|H|}$": YELLOW})

        tw0 = min(t[i], t[j]) - 0.45
        sel = (t >= tw0) & (t <= tw0 + 1.1)
        gax = axes([tw0, tw0 + 1.1], pad(g[sel], 0.15), 6.0, 0.95).move_to([-0.3, 2.55, 0])
        gl = curve(gax, t[sel], g[sel], GREY_B, 1.8)
        g_lab = tx(r"$\overline{|H|}$ of each packet", 24, GREY_B).next_to(gax, LEFT, 0.25)
        dot = Dot(gax.c2p(t[i], g[i]), color=YELLOW, radius=0.07)
        self.play(FadeIn(gax, g_lab), Create(gl), run_time=1.2)
        self.cap("The radio's automatic gain control rescales whole packets, at random", 0)

        def flip(idx, axx, vals_of, mline_y):
            return [Transform(bars, bar_rects(axx, vals_of(idx), SUBCOL)),
                    ml.animate.move_to([ml.get_x(), axx.c2p(0, mline_y(idx))[1], 0]),
                    dot.animate.move_to(gax.c2p(t[idx], g[idx]))]
        ml_l.add_updater(lambda m: m.next_to(ml, RIGHT, 0.12))
        self.add(dot)
        for idx in (i, j, i, j, i, j):
            self.play(*flip(idx, ax, lambda n: R[n], lambda n: R[n].mean()), run_time=0.45)
        ms = abs(t[j] - t[i]) * 1000
        raw_diff = 100 * (np.abs(R[i] - R[j]) / R[i]).mean()
        self.cap(f"Two quiet packets {ms:.0f} ms apart: the same room, yet {raw_diff:.0f}" + r"\% apart in level", 2)

        eq = MathTex("a_k", "=", "|H_k|", r"\,/\,", r"\overline{|H|}", font_size=46).move_to([4.9, 2.55, 0])
        eq[0].set_color(BLUE)
        eq[4].set_color(YELLOW)
        self.cap(r"Divide every bar by the mean: the mean line becomes 1", 0)
        self.play(Write(eq))
        ax2 = bar_axes([0, 1.8])
        labs2 = bar_labels(ax2, "a_k", NORM_TK)
        self.play(Transform(bars, bar_rects(ax2, Nn[j], SUBCOL)),
                  ml.animate.move_to([ml.get_x(), ax2.c2p(0, 1)[1], 0]),
                  ReplacementTransform(labs[0], labs2[0]), ReplacementTransform(labs[1], labs2[1]),
                  run_time=2.2)
        self.remove(ax, labs[2], labs[3])                 # identical on screen: swap for the new versions
        self.add(ax2, labs2[2], labs2[3])
        one = mt("=1", 32, YELLOW).next_to(ml_l, RIGHT, 0.08)
        one.add_updater(lambda m: m.next_to(ml_l, RIGHT, 0.08))
        self.play(FadeIn(one))
        self.cap("Now the gain flips do almost nothing", 0)
        for idx in (i, j, i, j, i, j):
            self.play(*flip(idx, ax2, lambda n: Nn[n], lambda n: 1.0), run_time=0.45)
        nd = 100 * np.abs(Nn[i] - Nn[j]).mean()
        self.cap(f"The two packets now agree to within {nd:.0f}" + r"\%", 2)
        eqs = MathTex(r"\textstyle\sum_k a_k", "=", "114", font_size=46).next_to(eq, DOWN, 0.5).align_to(eq, LEFT)
        eqs[0].set_color(BLUE)
        self.play(Write(eqs))
        self.cap(r"A side effect to remember: every packet now sums to exactly 114", 3)
        ml_l.clear_updaters()
        one.clear_updaters()
        self.play(FadeOut(gax, gl, g_lab, dot, ml, ml_l, one, eq, eqs),
                  Transform(bars, bar_rects(ax2, Nn[0], SUBCOL)), run_time=1)
        self.uncap()


# ================================================================ 3. the stream
class P03Stream(Part):
    N = 3

    def construct(self):
        ax2 = bar_axes([0, 1.8])
        bars = bar_rects(ax2, A[0], SUBCOL)
        labs = bar_labels(ax2, "a_k", NORM_TK)
        self.add(ax2, bars, labs)
        self.tag_in()

        self.cap("Turn the packet on its side and colour each bar by its height", 0)
        chart = VGroup(ax2, bars)
        self.play(FadeOut(labs), run_time=0.5)
        self.play(chart.animate.scale(5.8 / chart.width).move_to(LEFT * 1.5 + DOWN * 0.15), run_time=1)
        self.play(Rotate(chart, PI / 2), run_time=1.6)              # subcarrier 0 at the bottom, 113 at the top
        axis_x = ax2.x_axis.get_center()[0]                         # the subcarrier axis, now vertical
        ch = chart.height / NSUB
        cols = [hexcol(HEAT(np.array([(v - RAW_LO) / (RAW_HI - RAW_LO)]))[0]) for v in A[0]]
        cells = VGroup(*[Rectangle(width=0.45, height=ch * 0.98, stroke_width=0, fill_color=cols[k], fill_opacity=1)
                         .move_to([axis_x + 0.3, bars[k].get_y(), 0]) for k in range(NSUB)])
        self.play(LaggedStart(*[Transform(b, c) for b, c in zip(bars, cells)], lag_ratio=0.006), FadeOut(ax2), run_time=2)
        self.wait(0.5)

        d = dash("raw")
        col_w = 0.03
        target = VGroup(*[Rectangle(width=col_w, height=HEAT_H / NSUB, stroke_width=0, fill_color=cols[k], fill_opacity=1)
                          .move_to([X0 + col_w / 2, row_y(k), 0]) for k in range(NSUB)])
        self.play(Transform(bars, target), FadeIn(d["heat_lab"], d["ticks"]), run_time=1.5)

        img = d["heat"]                                               # revealed left to right behind a playhead
        cover = Rectangle(width=DW, height=HEAT_H + 0.1, stroke_width=0, fill_color=BLACK, fill_opacity=1)
        cover.move_to([X0 + col_w + DW / 2, HEAT_Y, 0])
        head = Line(img.get_corner(DL), img.get_corner(UL), color=WHITE, stroke_width=2.5)
        head.add_updater(lambda m: m.move_to([cover.get_left()[0], HEAT_Y, 0]))
        self.add(img, cover, head)
        self.remove(bars)
        self.cap(rf"Packet after packet: {len(tP):,} packets in {TEND:.1f} s, each one a column", 0)
        self.play(cover.animate(rate_func=linear).stretch_to_fit_width(0.001, about_edge=RIGHT), run_time=5)
        head.clear_updaters()
        self.remove(cover)
        self.play(FadeOut(head), run_time=0.4)
        br = BraceBetweenPoints([tx_of(ST), HEAT_Y + HEAT_H / 2, 0], [tx_of(EN), HEAT_Y + HEAT_H / 2, 0], UP, color=WHITE)
        brl = tx("the hand: out, back, and away", 26).next_to(br, UP, 0.08)
        self.play(GrowFromCenter(br), FadeIn(brl))
        self.cap("While the hand moves, groups of subcarriers brighten and dim at different moments", 3)
        self.play(FadeOut(br, brl))
        self.uncap()


# ================================================================ 4. motion
class P04Motion(Part):
    N = 4

    def construct(self):
        d = dash("raw")
        self.add(*mobs(d))
        self.tag_in()
        roll = int(Z["roll"])
        win = np.lib.stride_tricks.sliding_window_view(A, roll, axis=0)
        cv = win.std(-1) / (win.mean(-1) + 1e-6)                    # analyze_session.motion_score, per subcarrier
        cv = np.r_[np.repeat(cv[:1], roll - 1, 0), cv]               # (packets, 114)
        k = int(np.argmax(cv[(tP > ST) & (tP < ST + 1)].mean(0)))
        rh = HEAT_H / NSUB

        hl = Rectangle(width=DW + 0.06, height=rh * 2.2, stroke_color=YELLOW, stroke_width=2.5).move_to([DXC, row_y(k), 0])
        kl = mt(f"k={k}", 26, YELLOW).next_to(hl, RIGHT, 0.1)
        self.cap(rf"Follow one subcarrier, $k={k}$, through time", 0)
        self.play(Create(hl), FadeIn(kl))
        a = A[:, k]
        ax_a = slot_axes(MOT_Y, MOT_H, pad(a, 0.08))
        ca = curve(ax_a, tP, a, SUBCOL[k], 1.6)
        la = chan_label(rf"$a_{{{k}}}(t)$", "one subcarrier", SUBCOL[k], MOT_Y)
        row = flat_at(ca, row_y(k))
        self.add(row)
        self.play(ReplacementTransform(row, ca), FadeIn(ax_a, la), run_time=2)
        self.wait(0.5)

        ck = cv[:, k]
        ax_c = slot_axes(RSS_Y, RSS_H, [0, float(ck.max()) * 1.12])
        lc = chan_label(r"$\sigma/\mu$", "last 0.2 s", ORANGE, RSS_Y)
        tt = ValueTracker(ST - 0.3)

        def win_parts():                                             # the last `roll` packets before tt
            i = int(min(max(np.searchsorted(tP, tt.get_value()), roll), len(tP) - 1))
            seg = a[i - roll + 1:i + 1]
            mu, sd = seg.mean(), seg.std()
            xa, xb = ax_a.c2p(tP[i - roll + 1], 0)[0], ax_a.c2p(tP[i], 0)[0]
            box = Rectangle(width=xb - xa, height=MOT_H + 0.08, stroke_color=ORANGE, stroke_width=2.5,
                            fill_color=ORANGE, fill_opacity=0.1).move_to([(xa + xb) / 2, MOT_Y, 0])
            band = Rectangle(width=xb - xa, height=abs(ax_a.c2p(0, mu + sd)[1] - ax_a.c2p(0, mu - sd)[1]), stroke_width=0,
                             fill_color=ORANGE, fill_opacity=0.35).move_to([(xa + xb) / 2, ax_a.c2p(0, mu)[1], 0])
            mline = Line([xa, ax_a.c2p(0, mu)[1], 0], [xb, ax_a.c2p(0, mu)[1], 0], color=WHITE, stroke_width=2.5)
            ro = VGroup(mt(r"\sigma/\mu=", 24, ORANGE), DecimalNumber(ck[i], num_decimal_places=3, font_size=24, color=ORANGE))
            ro.arrange(RIGHT, buff=0.08).next_to(box, DOWN, 0.04)
            return VGroup(box, band, mline, ro)

        def trace_now():
            m = (tP >= ST - 0.5) & (tP <= tt.get_value())
            return curve(ax_c, tP[m], ck[m], ORANGE, 2.6)

        wp = always_redraw(win_parts)
        trace = always_redraw(trace_now)
        self.play(FadeIn(ax_c, lc), FadeIn(wp))
        self.cap(r"Over the last 0.2 s: spread $\sigma$ divided by level $\mu$. A still channel gives almost 0", 0,
                 {r"$\sigma$": ORANGE, r"$\mu$": WHITE})
        self.add(trace)
        self.play(tt.animate.set_value(EN + 0.6), run_time=8, rate_func=linear)
        wp.clear_updaters()
        trace.clear_updaters()
        self.wait(0.5)

        # every subcarrier: rows peel off the heatmap and become their own flicker curves
        top = max(1.15 * float(np.percentile(cv, 99.5)), 1.3 * float(Z["motion_pk"].max()))
        tall = slot_axes((MOT_Y + MOT_H / 2 + RSS_Y - RSS_H / 2) / 2, MOT_H + RSS_H + 0.35, [0, top])
        dec = slice(None, None, 3)
        curves = VGroup(*[curve(tall, tP[dec], np.minimum(cv[dec, j], top), SUBCOL[j], 1.3, 0.55) for j in range(NSUB)])
        full_k = curve(ax_c, tP, ck, ORANGE, 2.6)
        self.add(full_k)
        self.remove(trace)
        self.play(FadeOut(hl, kl, ca, ax_a, la, wp, lc), ReplacementTransform(ax_c, tall),
                  ReplacementTransform(full_k, curves[k]), run_time=1.2)
        self.cap("Do the same for every subcarrier", 0)
        order = [j for j in range(NSUB) if j != k]
        rows = {j: flat_at(curves[j], row_y(j), 0.0) for j in order}
        self.add(*rows.values())
        self.play(LaggedStart(*[ReplacementTransform(rows[j], curves[j]) for j in order], lag_ratio=0.012), run_time=4)
        self.wait(0.5)

        mot = Z["motion_pk"]
        target = curve(tall, tP[dec], mot[dec], MOTC, 4)
        eq = MathTex(r"\text{motion}(t)", "=", r"\frac{1}{114}\sum_k", r"\frac{\sigma_k}{\mu_k}", font_size=40)
        eq[0].set_color(MOTC)
        eq[3].set_color(ORANGE)
        eq.move_to([3.9, -0.45, 0])
        eqb = BackgroundRectangle(eq, fill_opacity=0.85, buff=0.15)
        self.cap("Average all 114: one motion score per packet", 0)
        self.play(FadeIn(eqb), Write(eq))
        self.play(*[Transform(c, target.copy().set_stroke(opacity=0.5)) for c in curves], run_time=2.5)
        self.add(target)
        self.remove(*curves)
        d2 = dash("raw", mot="pk")
        self.play(ReplacementTransform(tall, d2["mot_ax"]), ReplacementTransform(target, d2["mot_c"]),
                  FadeIn(d2["mot_tk"], d2["mot_lab"]), FadeOut(eq, eqb), run_time=1.5)
        quiet = float(np.median(mot[tP < ST]))
        self.cap(f"Quiet: about {quiet:.2f}. The hand's passes reach {mot.max():.2f}", 2.5)
        self.uncap()


# ================================================================ 5. a regular clock
class P05Grid(Part):
    N = 5

    def construct(self):
        d = dash("raw", mot="pk")
        self.add(*mobs(d))
        self.tag_in()
        mot = Z["motion_pk"]
        r0, r1 = ST + 0.38, ST + 0.64
        ax = d["mot_ax"]
        sel = (tP >= r0) & (tP <= r1)
        ylo, yhi = pad(mot[sel], 0.25)
        (sx0, sy0), (sx1, sy1) = ax.c2p(r0, ylo)[:2], ax.c2p(r1, yhi)[:2]
        small = Rectangle(width=sx1 - sx0, height=sy1 - sy0, stroke_color=WHITE, stroke_width=2)
        small.move_to([(sx0 + sx1) / 2, (sy0 + sy1) / 2, 0])
        zx = axes([r0, r1], [ylo, yhi], DW, 1.3, GREY_D).move_to([DXC, -1.67, 0])
        frame = Rectangle(width=DW + 0.1, height=1.45, stroke_color=WHITE, stroke_width=2).move_to(zx)
        bg = BackgroundRectangle(frame, fill_opacity=1, buff=0.02)
        lines = VGroup(Line(small.get_corner(DL), frame.get_corner(UL)), Line(small.get_corner(DR), frame.get_corner(UR)))
        lines.set_stroke(WHITE, 1.2, 0.6)
        self.cap(r"Zoom into a quarter of a second", 0)
        self.play(Create(small))
        zl = tx(f"magnified: {(r1 - r0) * 1000:.0f} ms", 22, GREY_B).next_to(frame.get_corner(UL), DR, 0.08)
        self.add(bg)
        self.play(TransformFromCopy(small, frame), FadeIn(bg), Create(lines), FadeIn(zl), run_time=1.2)
        line = curve(zx, tP[sel], mot[sel], MOTC, 2.4, 0.8)
        dots = VGroup(*[Dot(p, radius=0.05, color=MOTC) for p in pts(zx, tP[sel], mot[sel])])
        self.play(Create(line), LaggedStart(*[GrowFromCenter(x) for x in dots], lag_ratio=0.04), run_time=2)
        gaps = np.diff(Z["t_pk"]) * 1000
        self.cap(f"Each dot is a packet. They arrive unevenly: gaps from {np.percentile(gaps, 5):.1f} to "
                 f"{np.percentile(gaps, 99):.0f} ms", 2.5)

        gt = tG[(tG >= r0) & (tG <= r1)]
        gy = np.interp(gt, tP, mot)
        glines = VGroup(*[DashedLine(zx.c2p(x, ylo), zx.c2p(x, yhi), color=WHITE, stroke_width=1.5, stroke_opacity=0.6,
                                     dash_length=0.05) for x in gt])
        gdots = VGroup(*[Dot(zx.c2p(x, yhi), radius=0.075, color=WHITE) for x in gt])
        self.cap(r"A fixed clock instead: one value every 20 ms (50 Hz)", 0)
        self.play(LaggedStart(*[Create(x) for x in glines], lag_ratio=0.1), FadeIn(gdots), run_time=1.2)
        self.play(LaggedStart(*[x.animate.move_to(zx.c2p(u, v)) for x, u, v in zip(gdots, gt, gy)], lag_ratio=0.1), run_time=2)
        self.cap(r"Each grid value is a straight-line blend of the two packets around it: "
                 r"$x(t) = x_i + (x_{i+1}-x_i)\,\frac{t-t_i}{t_{i+1}-t_i}$", 3)
        self.play(dots.animate.set_opacity(0.15), line.animate.set_stroke(opacity=0.2))
        self.cap("From here on, all 114 subcarriers, the motion score and RSSI live on this grid", 2.5)
        d2 = dash("raw", mot="grid")
        self.play(FadeOut(VGroup(line, dots, glines, gdots, lines, frame, bg, zl)), ShrinkToCenter(small),
                  Transform(d["mot_c"], d2["mot_c"]), run_time=1.2)
        self.uncap()


# ================================================================ 6. against the recent past
class P06Baselines(Part):
    N = 6

    def construct(self):
        d = dash("raw", mot="grid")
        self.add(*mobs(d))
        self.tag_in()
        ax = d["mot_ax"]
        fl = curve(ax, tG, Z["floor_g"], WHITE, 2.5)
        fl_t = tx("floor: 30th percentile of the last 10 s", 24).next_to(ax, DOWN, 0.08).align_to(ax, RIGHT)
        self.cap("How busy is ``quiet''? It changes with the room, the people in it and the rig", 0)
        self.play(Create(fl), FadeIn(fl_t))
        self.wait(2)
        d2 = dash("raw", mot="floor")
        self.cap(r"Divide by the floor: motion in multiples of this room's quiet level", 0)
        self.play(Transform(d["mot_c"], d2["mot_c"]), Transform(fl, hline(d2["mot_ax"], 1.0, WHITE, 2.5, dashed=False).set_stroke(opacity=0.6)),
                  ReplacementTransform(d["mot_tk"], d2["mot_tk"]), ReplacementTransform(d["mot_lab"], d2["mot_lab"]),
                  FadeOut(fl_t), run_time=2)
        self.wait(1.5)

        d3 = dash("raw", mot="floor", rss="raw")
        self.cap("Every packet also reports RSSI: the total received power, in whole dB", 0)
        self.play(FadeIn(d3["rss_ax"], d3["rss_lab"], d3["rss_tk"]), Create(d3["rss_c"]), FadeOut(fl), run_time=2)
        rax = d3["rss_ax"]
        r = RSSS["raw"]["y"]
        idx, picks = np.where((tP > ST - 0.2) & (tP < EN + 0.2))[0], []
        for _ in range(3):                                           # the three deepest, separated dips
            i = idx[np.argmin(r[idx])]
            picks.append(i)
            idx = idx[np.abs(tP[idx] - tP[i]) > 0.5]
        rings = VGroup(*[Circle(radius=0.16, color=WHITE, stroke_width=3).move_to(rax.c2p(tP[i], r[i])) for i in picks])
        self.play(LaggedStart(*[Create(x) for x in rings], lag_ratio=0.3))
        self.cap("It dips three times as the hand passes", 2)
        self.play(FadeOut(rings))
        md = curve(rax, tG, Z["med_g"], WHITE, 2.5)
        md_t = tx("median of the last 10 s", 24).next_to(rax.c2p(0, Z["med_g"][0]), DOWN, 0.15).align_to(rax, LEFT).shift(RIGHT * 0.15)
        self.play(Create(md), FadeIn(md_t))
        self.cap("Subtract its running median: slow drift goes, the dips stay", 0)
        d4 = dash("raw", mot="floor", rss="rel")
        self.play(Transform(d3["rss_c"], d4["rss_c"]), Transform(d3["rss_ax"], d4["rss_ax"]), Transform(md, hline(d4["rss_ax"], 0, WHITE, 2.5, dashed=False).set_stroke(opacity=0.6)),
                  ReplacementTransform(d3["rss_tk"], d4["rss_tk"]), ReplacementTransform(d3["rss_lab"], d4["rss_lab"]),
                  FadeOut(md_t), run_time=2)
        after = float((Z["rssi_g"] - Z["med_g"])[tG > EN + 0.6].mean())
        self.cap(f"The median lags behind: after the movement it has dropped, so RSSI reads {after:+.0f} dB for a while", 3)
        self.play(FadeOut(md), run_time=0.5)
        self.uncap()


# ================================================================ 7. 16 bands
class P07Bands(Part):
    N = 7

    def construct(self):
        d = dash("raw", mot="floor", rss="rel")
        self.add(*mobs(d))
        self.tag_in()
        edges = np.r_[0, np.cumsum(Z["band_idx_len"])]
        ybot = HEAT_Y - HEAT_H / 2
        seps = VGroup(*[Line([X0, ybot + HEAT_H * e / NSUB, 0], [X1, ybot + HEAT_H * e / NSUB, 0], color=WHITE,
                             stroke_width=1.2, stroke_opacity=0.8) for e in edges[1:-1]])
        self.cap(r"Cut the 114 subcarriers into 16 groups of neighbours: 8, 8, then $14 \times 7$", 0)
        self.play(LaggedStart(*[Create(s) for s in seps], lag_ratio=0.06), run_time=1.5)
        self.wait(1.5)

        b = 9
        y0, y1 = ybot + HEAT_H * edges[b] / NSUB, ybot + HEAT_H * edges[b + 1] / NSUB
        box = Rectangle(width=DW + 0.06, height=y1 - y0, stroke_color=YELLOW, stroke_width=3).move_to([DXC, (y0 + y1) / 2, 0])
        self.play(Create(box))
        panel = Rectangle(width=14.4, height=3.05, stroke_width=0, fill_color=BLACK, fill_opacity=0.94).move_to([0, -1.0, 0])
        rows = SUBG[:, edges[b]:edges[b + 1]]
        pax = slot_axes(-1.1, 2.4, pad(rows, 0.05))
        pl = tx(rf"band {b + 1}: subcarriers {edges[b]}--{edges[b + 1] - 1}", 26, YELLOW).next_to(pax, UP, 0.05).align_to(pax, LEFT)
        cs = VGroup(*[curve(pax, tG, rows[:, j], SUBCOL[edges[b] + j], 1.8) for j in range(rows.shape[1])])
        flats = [flat_at(c, row_y(edges[b] + j)) for j, c in enumerate(cs)]
        self.play(FadeIn(panel), FadeIn(pl), run_time=0.6)
        self.add(*flats)
        self.play(LaggedStart(*[ReplacementTransform(f, c) for f, c in zip(flats, cs)], lag_ratio=0.12), run_time=2.2)
        self.cap("Inside a band, neighbours rise and fall almost together...", 2)
        mean = curve(pax, tG, rows.mean(1), BANDC, 4.5)
        self.play(*[Transform(c, mean.copy()) for c in cs], run_time=2)
        self.add(mean)
        self.remove(*cs)
        self.cap("...so their average keeps the shape and cancels much of the noise", 1.5)
        thick = Rectangle(width=DW, height=y1 - y0, stroke_width=0, fill_color=BANDC, fill_opacity=0.7).move_to(box)
        self.play(ReplacementTransform(mean, thick), FadeOut(panel, pl), run_time=1.5)
        d2 = dash("band16", mot="floor", rss="rel")
        self.play(FadeOut(d["heat"]), FadeIn(d2["heat"]), FadeOut(thick, box, seps),
                  ReplacementTransform(d["heat_lab"], d2["heat_lab"]), run_time=1.8)
        self.cap(r"114 rows $\to$ 16 bands", 2)
        self.uncap()


# ================================================================ 8. session statistics
class P08Session(Part):
    N = 8

    def construct(self):
        d = dash("band16", mot="floor", rss="rel")
        self.add(*mobs(d))
        self.tag_in()
        ts = Z["t_sess"]
        mu, sd = Z["mu"], Z["sd"]
        SX1 = 3.55                                                   # the session plots end here; histograms right of it
        zr = [-5, 12]
        R = []
        for key, y, c, col, yr, tk, yc, h, spec in (
                ("mot", Z["mot_sess"], 16, MOTC, [0, 19.5], (5, 15), MOT_Y, MOT_H, MOTS["floor"]),
                ("rss", Z["rrel_sess"], 17, RSSC, [-40, 18], (-30, 10), RSS_Y, RSS_H, RSSS["rel"])):
            sax = slot_axes(yc, h, yr, [float(ts[0]), float(ts[-1])], X0, SX1)
            R.append(dict(key=key, y=y, c=c, m=float(mu[c]), s=float(sd[c]), col=col, yr=yr, yc=yc, h=h, sax=sax,
                          piece=curve(sax, Z["t_g"], spec["y"], col, 1.4), full=curve(sax, ts, y, col, 1.2),
                          tk=yticks(sax, [(v, f"{v}") for v in tk], 20)))
        self.cap("To set the scale, look at the whole recording", 0)
        self.play(d["heat"].animate.set_opacity(0.2), FadeOut(d["heat_lab"]), FadeOut(d["ticks"]), run_time=0.8)
        self.play(*[AnimationGroup(ReplacementTransform(d[r["key"] + "_ax"], r["sax"]),
                                   ReplacementTransform(d[r["key"] + "_c"], r["piece"]),
                                   ReplacementTransform(d[r["key"] + "_tk"], r["tk"])) for r in R], run_time=2)
        self.play(*[Create(r["full"]) for r in R], run_time=2.5)
        self.remove(*[r["piece"] for r in R])
        sax0 = R[0]["sax"]
        wx0, wx1 = sax0.c2p(Z["t_g"][0], 0)[0], sax0.c2p(Z["t_g"][-1], 0)[0]
        wmark = VGroup(*[Rectangle(width=wx1 - wx0 + 0.03, height=r["h"] + 0.1, stroke_color=WHITE, stroke_width=2)
                         .move_to([(wx0 + wx1) / 2, r["yc"], 0]) for r in R])
        sess_t = tx(f"the whole session: {(ts[-1] - ts[0]) / 60:.0f} minutes", 22, GREY_B).move_to([(X0 + SX1) / 2, TICK_Y, 0])
        self.play(Create(wmark), FadeIn(sess_t))
        self.cap("Our movement is the narrow box. Each channel has its own typical level and spread", 2)

        hx0 = SX1 + 0.35
        for r in R:
            sax = r["sax"]
            cnt, ed = np.histogram(r["y"], bins=40, range=r["yr"])
            r["ed"] = ed
            r["hist"] = VGroup(*[Rectangle(width=max(1e-3, 1.9 * np.sqrt(n / cnt.max())), height=r["h"] / 40 * 0.85,
                                           stroke_width=0, fill_color=r["col"], fill_opacity=0.8)
                                 .move_to([hx0, sax.c2p(0, (ed[i] + ed[i + 1]) / 2)[1], 0], aligned_edge=LEFT)
                                 for i, n in enumerate(cnt)])
            r["ml"] = Line(sax.c2p(ts[0], r["m"]), [hx0 + 2.0, sax.c2p(0, r["m"])[1], 0], color=WHITE, stroke_width=2.5)
            r["sb"] = Rectangle(width=r["ml"].width, height=abs(sax.c2p(0, r["m"] + r["s"])[1] - sax.c2p(0, r["m"] - r["s"])[1]),
                                stroke_width=0, fill_color=WHITE, fill_opacity=0.12).move_to(r["ml"])
            r["st"] = MathTex(rf"\mu={r['m']:.2f}", rf"\ \ \sigma={r['s']:.2f}", font_size=26).next_to(r["hist"], DOWN, 0.04)
        self.play(*[LaggedStart(*[GrowFromEdge(x, LEFT) for x in r["hist"]], lag_ratio=0.01) for r in R], run_time=1.5)
        self.play(*[AnimationGroup(Create(r["ml"]), FadeIn(r["sb"]), FadeIn(r["st"])) for r in R])
        self.cap(r"The session's mean $\mu$ and spread $\sigma$, per channel", 2)
        eq = MathTex("z", "=", r"(x-\mu)", r"\,/\,", r"\sigma", font_size=48).move_to([4.6, 2.6, 0])
        eqb = BackgroundRectangle(eq, fill_opacity=0.9, buff=0.15)
        self.play(FadeIn(eqb), Write(eq))
        self.cap(r"Shift by $\mu$, divide by $\sigma$: both channels now in the same units", 0)
        for r in R:
            zax = slot_axes(r["yc"], r["h"], zr, [float(ts[0]), float(ts[-1])], X0, SX1)
            ed = r["ed"]
            scale = (r["yr"][1] - r["yr"][0]) / (zr[1] - zr[0]) / r["s"]        # one bin's height, in z units
            zh = VGroup(*[b.copy().stretch_to_fit_height(max(1e-3, b.height * scale))
                          .move_to([b.get_left()[0], zax.c2p(0, ((ed[i] + ed[i + 1]) / 2 - r["m"]) / r["s"])[1], 0], aligned_edge=LEFT)
                          for i, b in enumerate(r["hist"])])
            zl = Line(zax.c2p(ts[0], 0), [r["ml"].get_right()[0], zax.c2p(0, 0)[1], 0], color=WHITE, stroke_width=2.5)
            zb = Rectangle(width=zl.width, height=abs(zax.c2p(0, 1)[1] - zax.c2p(0, -1)[1]), stroke_width=0,
                           fill_color=WHITE, fill_opacity=0.12).move_to(zl)
            ztk = yticks(zax, [(0, "0"), (5, "5"), (10, "10")], 20)
            r.update(zax=zax, ztk=ztk)
            self.play(Transform(r["sax"], zax), Transform(r["full"], curve(zax, ts, (r["y"] - r["m"]) / r["s"], r["col"], 1.2)),
                      Transform(r["hist"], zh), Transform(r["ml"], zl), Transform(r["sb"], zb),
                      ReplacementTransform(r["tk"], ztk), r["st"].animate.next_to(zh, DOWN, 0.04), run_time=2)
        self.cap(r"$\pm 1\sigma$ is now the same height in both. The 16 bands get the same treatment", 3)
        self.cap(r"Caveat: $\mu$ and $\sigma$ use the whole session, future included. Fine offline; live would need running estimates",
                 3.5, {"Caveat:": ORANGE})

        # back to our 7 seconds, now in z units
        d2 = dash("z", mot="z", rss="z")
        self.cap("Back to our seven seconds", 0)
        anims = [FadeOut(eq, eqb, wmark, sess_t)]
        for r in R:
            zpiece = curve(r["zax"], Z["t_g"], XG[:, r["c"]], r["col"], 1.4)
            self.add(zpiece)
            anims += [FadeOut(r["full"], r["hist"], r["ml"], r["sb"], r["st"]),
                      ReplacementTransform(r["sax"], d2[r["key"] + "_ax"]), ReplacementTransform(zpiece, d2[r["key"] + "_c"]),
                      ReplacementTransform(r["ztk"], d2[r["key"] + "_tk"]),
                      ReplacementTransform(d[r["key"] + "_lab"], d2[r["key"] + "_lab"])]
        self.play(*anims, FadeOut(d["heat"]), FadeIn(d2["heat"]), FadeIn(d2["heat_lab"], d2["ticks"]), run_time=2.2)
        self.uncap()


# ================================================================ 9. the window
class P09Window(Part):
    N = 9

    def construct(self):
        d = dash("z", mot="z", rss="z")
        self.add(*mobs(d))
        self.tag_in()
        top, bot = HEAT_Y + HEAT_H / 2 + 0.08, RSS_Y - RSS_H / 2

        def vline(t, color, dashed=True):
            p0, p1 = [tx_of(t), bot, 0], [tx_of(t), top, 0]
            return DashedLine(p0, p1, color=color, stroke_width=3, dash_length=0.1) if dashed else Line(p0, p1, color=color, stroke_width=3.5)

        ls, le = vline(ST, PINK), vline(EN, PINK)
        lt = VGroup(tx("start", 24, PINK).next_to(ls, UP, 0.05), tx("end", 24, PINK).next_to(le, UP, 0.05))
        self.cap("The live detector marks where the movement starts and where it ends", 0)
        self.play(Create(ls), Create(le), FadeIn(lt))
        self.wait(2)
        wl, wr = vline(WA, WHITE, False), vline(WB, WHITE, False)
        shade = VGroup(Rectangle(width=wl.get_x() - X0 + 0.05, height=top - bot, stroke_width=0, fill_color=BLACK,
                                 fill_opacity=0.75).move_to([(wl.get_x() + X0 - 0.05) / 2, (top + bot) / 2, 0]),
                       Rectangle(width=X1 + 0.05 - wr.get_x(), height=top - bot, stroke_width=0, fill_color=BLACK,
                                 fill_opacity=0.75).move_to([(wr.get_x() + X1 + 0.05) / 2, (top + bot) / 2, 0]))
        self.cap(rf"Pad half a second on each side (kept between 1.5 s and 8 s): {WB - WA:.2f} s here", 0)
        self.play(TransformFromCopy(ls, wl), TransformFromCopy(le, wr), FadeIn(shade), run_time=1.5)
        self.wait(2)
        src = Z["src_t"] - T0
        tks = VGroup(*[Line([tx_of(x), bot - 0.02, 0], [tx_of(x), bot - 0.16, 0], color=WHITE, stroke_width=1.3) for x in src])
        self.cap("Sample it at 160 evenly spaced points, whatever its length", 0)
        self.play(LaggedStart(*[Create(x) for x in tks], lag_ratio=0.01), FadeOut(d["ticks"]), run_time=1.6)
        self.wait(1)

        w = wdash("xw")
        moving = Group(w["heat"], w["mot_ax"], w["mot_c"], w["rss_ax"], w["rss_c"])
        moving.stretch_to_fit_width(wr.get_x() - wl.get_x()).move_to([(wl.get_x() + wr.get_x()) / 2, moving.get_y(), 0])
        self.play(FadeIn(moving), FadeOut(d["heat"], d["mot_c"], d["rss_c"], shade, tks, ls, le, lt, d["mot_ax"], d["rss_ax"]), run_time=1)
        self.play(moving.animate.stretch_to_fit_width(DW).move_to([DXC, moving.get_y(), 0]),
                  wl.animate.move_to([X0, wl.get_y(), 0]), wr.animate.move_to([X1, wr.get_y(), 0]), run_time=2.2)
        self.play(FadeIn(w["ticks"]), FadeOut(wl, wr), ReplacementTransform(d["heat_lab"], w["heat_lab"]),
                  ReplacementTransform(d["mot_lab"], w["mot_lab"]), ReplacementTransform(d["rss_lab"], w["rss_lab"]),
                  ReplacementTransform(d["mot_tk"], w["mot_tk"]), ReplacementTransform(d["rss_tk"], w["rss_tk"]))
        self.cap(rf"{WB - WA:.2f} s $\to$ 160 steps. A short movement is stretched more; its true length is kept as the duration", 3)

        n0w = DW * 8 / 160
        fb = Rectangle(width=n0w, height=HEAT_H + 0.1, stroke_color=PINK, stroke_width=3, fill_color=PINK, fill_opacity=0.15)
        fb.move_to([X0 + n0w / 2, HEAT_Y, 0])
        fbl = tx("first 8 steps", 24, PINK).next_to(fb, UP, 0.05).align_to(fb, LEFT)
        self.play(Create(fb), FadeIn(fbl))
        self.cap(rf"The hand has not moved yet in the first 8 steps ({8 * (WB - WA) / 159:.2f} s): call that the window's start", 2.5)
        w2 = wdash("rel")
        eq = MathTex(r"b(t)", "-", r"\overline{b}_{\,0..7}", font_size=40).move_to([4.6, 3.45, 0])
        eq[0].set_color(BANDC)
        eq[2].set_color(PINK)
        leg = VGroup(tx("weaker", 22, DOWNC), tx("than at the start", 22, GREY_B), tx("stronger", 22, UPC)).arrange(RIGHT, buff=0.15)
        leg.next_to(eq, LEFT, 0.5)
        self.cap("Bands: subtract their start. Only the change remains, not the room's fixed pattern", 0)
        self.play(Write(eq))
        self.play(FadeOut(w["heat"]), FadeIn(w2["heat"]), ReplacementTransform(w["heat_lab"], w2["heat_lab"]), FadeIn(leg), run_time=1.8)
        self.wait(2.5)
        self.play(FadeOut(fb, fbl, eq, leg))
        self.uncap()


# ================================================================ 10. change, per subcarrier
class P10Change(Part):
    N = 10

    def construct(self):
        w = wdash("rel")
        self.add(*mobs(w))
        self.tag_in()
        dev, rel, e = Z["dev"], Z["rel"], Z["e"]
        s_ = wdash("rel", "stack")
        self.cap("Now the same start-subtraction for every subcarrier on its own", 0)
        self.play(w["heat"].animate.stretch_to_fit_height(STK["heat"][1]).move_to([DXC, STK["heat"][0], 0]),
                  *[Transform(w[k], s_[k]) for k in ("mot_ax", "mot_c", "rss_ax", "rss_c", "mot_lab", "rss_lab", "heat_lab")],
                  FadeOut(w["mot_tk"], w["rss_tk"], w["ticks"]), run_time=1.6)

        vmax = float(np.percentile(np.abs(dev), 98))
        DX0, DX1, DY0, DY1 = -5.3, -1.45, -2.75, 0.62
        dimg = heat(dev.T, DX1 - DX0, DY1 - DY0, DIV, hi=vmax, sym=True).move_to([(DX0 + DX1) / 2, (DY0 + DY1) / 2, 0])
        dlab = tx("114 subcarriers", 22, GREY_B).rotate(PI / 2).next_to(dimg, LEFT, 0.1)
        self.play(FadeTransform(w["heat"].copy(), dimg), FadeIn(dlab), run_time=1.6)
        self.cap("At the same moment, some subcarriers get stronger (red) while others get weaker (blue)", 2.5,
                 {"(red)": UPC, "(blue)": DOWNC})

        s = 70
        cx = DX0 + (DX1 - DX0) * (s + 0.5) / 160
        cur = Line([cx, DY0, 0], [cx, DY1, 0], color=WHITE, stroke_width=2.5)
        cur_l = mt(f"t={s}", 22).next_to(cur, UP, 0.05)
        self.play(Create(cur), FadeIn(cur_l))
        ch = (DY1 - DY0) / NSUB
        col = dev[s]
        cols = [hexcol(DIV(np.array([(v / vmax + 1) / 2]))[0]) for v in col]
        cells = VGroup(*[Rectangle(width=0.1, height=ch, stroke_width=0, fill_color=cols[k], fill_opacity=1)
                         .move_to([cx, DY0 + (k + 0.5) * ch, 0]) for k in range(NSUB)])
        m = float(np.abs(col).max()) * 1.08
        bax = axes([0, NSUB], [-m, m], 6.5, 3.3, GREY_B).move_to([2.75, (DY0 + DY1) / 2, 0])
        sbars = bar_rects(bax, col, [UPC if v >= 0 else DOWNC for v in col])
        blab = VGroup(mt(r"\Delta a_k", 30).next_to(bax, LEFT, 0.15),
                      tx("subcarrier $k$", 22, GREY_B).next_to(bax, DOWN, 0.05).align_to(bax, RIGHT))
        self.add(cells)
        self.play(cells.animate.rotate(-PI / 2).move_to(bax.c2p(NSUB / 2, 0)), FadeIn(bax), run_time=1.5)
        self.play(LaggedStart(*[Transform(c, b) for c, b in zip(cells, sbars)], lag_ratio=0.006), FadeIn(blab), run_time=1.8)
        nu, nd = int((col > 0).sum()), int((col < 0).sum())
        self.cap(f"Step {s}: {nu} subcarriers up, {nd} down", 1.5)

        # route A: average first
        self.play(FadeOut(dimg, dlab, cur, cur_l), run_time=0.6)
        zl = hline(bax, float(col.mean()), YELLOW, 4)
        e1 = MathTex(r"\textstyle\sum_k a_k(t)", "=", "114", font_size=36)
        e2 = MathTex(r"\textstyle\sum_k \overline{a}_k", "=", "114", font_size=36)
        e3 = MathTex(r"\Rightarrow\ \textstyle\sum_k \Delta a_k", "=", "0", font_size=36)
        e4 = MathTex(r"\tfrac{1}{114}\textstyle\sum_k |\Delta a_k|", "=", f"{np.abs(col).mean():.3f}", font_size=36)
        e1[0].set_color(BLUE)
        e2[0].set_color(PINK)
        e3[0].set_color(YELLOW)
        e4[0].set_color(CHGC)
        eqs = VGroup(e1, e2, e3, e4).arrange(DOWN, buff=0.32, aligned_edge=LEFT).move_to([(DX0 + DX1) / 2 + 0.1, (DY0 + DY1) / 2, 0])
        self.cap("Average first? Every packet sums to 114 (part 2), and so does the window's start...", 0)
        self.play(Write(e1))
        self.play(Write(e2))
        self.cap("...so the changes always sum to exactly zero: averaging first leaves nothing", 0)
        self.play(Write(e3), Create(zl))
        self.wait(2)

        # route B: absolute value first
        self.cap(r"Absolute value first: flip every blue bar up", 0)
        self.play(LaggedStart(*[Transform(c, u) for c, u in zip(cells, bar_rects(bax, np.abs(col), CHGC))], lag_ratio=0.004),
                  run_time=2)
        al = hline(bax, float(np.abs(col).mean()), CHGC, 4)
        blab2 = mt(r"|\Delta a_k|", 30, CHGC).move_to(blab[0])
        self.play(Create(al), Write(e4), ReplacementTransform(blab[0], blab2))
        self.cap("Now how much the channel changed survives the average", 2)

        # groups of neighbours
        ge = np.r_[0, np.cumsum(Z["grp_idx_len"])]
        gcol = [CHGC if i % 2 == 0 else GOLD for i in range(8)]
        kcol = [gcol[np.searchsorted(ge, k, side="right") - 1] for k in range(NSUB)]

        def seg_lines(v):
            return VGroup(*[Line(bax.c2p(ge[g], np.abs(v[ge[g]:ge[g + 1]]).mean()), bax.c2p(ge[g + 1], np.abs(v[ge[g]:ge[g + 1]]).mean()),
                                 color=WHITE, stroke_width=4) for g in range(8)])
        self.cap(r"Also average within 8 groups of neighbours (15, 15, then $14 \times 6$)", 0)
        segs = seg_lines(col)
        self.play(*[c.animate.set_fill(kcol[k]) for k, c in enumerate(cells)], run_time=1)
        self.play(LaggedStart(*[Create(x) for x in segs], lag_ratio=0.1), run_time=1.2)
        self.wait(1)

        # sweep through all 160 steps; the 9 channels are drawn as we go
        self.play(FadeOut(eqs, zl), run_time=0.6)
        taxs, tcs, tlabs = tracks(e, [0, float(e.max()) * 1.05], -5.2, -1.35, y0=0.42, dy=0.375, h=0.31)
        self.play(FadeIn(taxs), FadeIn(tlabs), run_time=0.8)
        tt = ValueTracker(0)

        def bars_now():
            return bar_rects(bax, np.abs(dev[int(round(tt.get_value()))]), kcol)

        def segs_now():
            i = int(round(tt.get_value()))
            return VGroup(seg_lines(dev[i]), hline(bax, float(np.abs(dev[i]).mean()), RED, 3.5))

        def traces_now():
            i = int(round(tt.get_value()))
            return VGroup(*[curve(taxs[c], STEPS[:i + 1], e[:i + 1, c], CHGC if c < 8 else RED, 2.0) if i > 0 else VMobject()
                            for c in range(9)])

        def step_lab():
            return mt(f"t={int(round(tt.get_value()))}", 26).next_to(bax, UP, 0.1).align_to(bax, RIGHT)

        s0, sl = segs_now(), step_lab()
        self.cap("Sweep through all 160 steps: each group's average traces one channel, all 114 together a ninth (red)", 0,
                 {"(red)": RED})
        self.play(Transform(cells, bars_now()), Transform(segs, s0[0]), Transform(al, s0[1]), FadeIn(sl), run_time=1)
        live = [always_redraw(bars_now), always_redraw(segs_now), always_redraw(traces_now), always_redraw(step_lab)]
        self.remove(cells, segs, al, sl)                  # same picture, now redrawn every frame from tt
        self.add(*live)
        self.play(tt.animate.set_value(159), run_time=9, rate_func=linear)
        for x in live:
            x.clear_updaters()
        self.wait(0.5)
        ratios = [np.abs(dev[:, ge[i]:ge[i + 1]].mean(1)).mean() / rel[:, ge[i]:ge[i + 1]].mean(1).mean() for i in range(8)]
        self.cap(rf"Inside a group neighbours mostly agree: averaging first would still keep "
                 rf"{min(ratios) * 100:.0f}--{max(ratios) * 100:.0f}\% here. Across all 114 it keeps nothing", 3.5)

        # into the stack, then rescale with the session's movement windows
        faxs, fcs, flabs = tracks(e, [0, float(e.max()) * 1.05])
        self.play(FadeOut(live[0], live[1], live[3], bax, blab[1], blab2),
                  Transform(taxs, faxs), Transform(live[2], fcs), Transform(tlabs, flabs), run_time=1.8)
        zaxs, zcs, zlabs = tracks(EZ, EZR)
        eqz = MathTex(r"(e-\mu_e)\,/\,\sigma_e", font_size=38).move_to([4.4, 3.45, 0])
        self.cap(r"Finally rescale each by the mean and spread over every movement window of this session", 0)
        self.play(Write(eqz))
        self.play(Transform(live[2], zcs), Transform(taxs, zaxs), run_time=1.8)
        self.wait(2)
        self.play(FadeOut(eqz))
        self.uncap()


# ================================================================ 11. the package
FINAL = Z["final"]
GX0, GX1, GTOP, GRH = -2.95, 3.55, 2.6, 0.3
GROUPS = [("4 amplitude bands", [0, 1, 2, 3], BANDC), ("motion", [4], MOTC), ("RSSI", [5], RSSC),
          (r"9 $|$change$|$ channels", list(range(6, 15)), CHGC), ("RSSI, window range", [15], RSSC),
          ("motion, window range", [16], MOTC)]


def grid_row(c):
    r = heat(FINAL[:, c][None, :], GX1 - GX0, GRH * 0.9, DIV, hi=REL_HI, sym=True, smooth=False)
    return r.move_to([(GX0 + GX1) / 2, GTOP - GRH * (c + 0.5), 0])


class P11Package(Part):
    N = 11

    def construct(self):
        s_ = wdash("rel", "stack")
        self.add(*mobs(s_))
        taxs, tcs, tlabs = tracks(EZ, EZR)
        self.add(taxs, tcs, tlabs)
        self.tag_in()

        # 16 bands -> 4
        hy, hh = STK["heat"]
        seps = VGroup(*[Line([X0, hy - hh / 2 + hh * v / 16, 0], [X1, hy - hh / 2 + hh * v / 16, 0], color=WHITE, stroke_width=2)
                        for v in (4, 8, 12)])
        self.cap("16 bands become 4: each new band averages 4 old ones", 0)
        self.play(Create(seps))
        amp4 = Z["amp4"]
        h4 = heat(amp4.T, DW, hh, DIV, hi=REL_HI, sym=True, smooth=False).move_to([DXC, hy, 0])
        l4 = tx("4 bands", 24, BANDC).move_to([LAB_X, hy, 0], aligned_edge=RIGHT)
        self.play(FadeOut(s_["heat"]), FadeIn(h4), ReplacementTransform(s_["heat_lab"], l4), seps.animate.set_stroke(opacity=0.25), run_time=1.6)
        self.cap("The 16 bands carry a fingerprint of the room, and the network memorised it", 2.5)
        self.cap("Four coarse bands, with all bands zeroed in half of the training windows, worked best", 2.5)

        # window-range copies of RSSI and motion
        panel = Rectangle(width=14.4, height=3.6, stroke_width=0, fill_color=BLACK, fill_opacity=0.94).move_to([0, -1.05, 0])
        P = []
        for j, (key, c, col) in enumerate((("rss", 17, RSSC), ("mot", 16, MOTC))):
            y = XWR[:, c]
            lo, hi = float(y.min()), float(y.max())
            p = 0.25 * (hi - lo)
            ax = axes([0, 159], [lo - p, hi + p], 5.6, 2.3).move_to([-3.35 + 6.9 * j, -0.85, 0])
            ax2 = axes([0, 159], [-1.5, 1.5], 5.6, 2.3).move_to(ax)
            mm = (y - lo) / (hi - lo + 1e-3) * 2 - 1
            assert np.allclose(mm, FINAL[:, 15 if c == 17 else 16], atol=1e-4)
            P.append(dict(src=s_[key + "_c"], cv=curve(ax, STEPS, y, col, 3), ncv=curve(ax2, STEPS, mm, col, 3),
                          lo=hline(ax, lo, WHITE), hi=hline(ax, hi, WHITE), nlo=hline(ax2, -1, WHITE), nhi=hline(ax2, 1, WHITE),
                          tlo=mt(r"\min", 26).next_to(ax.c2p(159, lo), RIGHT, 0.08), thi=mt(r"\max", 26).next_to(ax.c2p(159, hi), RIGHT, 0.08),
                          m1=mt("-1", 26).next_to(ax2.c2p(159, -1), RIGHT, 0.08), p1=mt("+1", 26).next_to(ax2.c2p(159, 1), RIGHT, 0.08),
                          name=tx("RSSI" if key == "rss" else "motion", 26, col).next_to(ax, UP, 0.1)))
        self.cap("RSSI and motion also get a second copy, rescaled to this window's own range", 0)
        self.play(FadeIn(panel), run_time=0.5)
        self.play(*[TransformFromCopy(p["src"], p["cv"]) for p in P], *[FadeIn(p["name"]) for p in P], run_time=1.5)
        self.play(*[AnimationGroup(Create(p["lo"]), Create(p["hi"]), FadeIn(p["tlo"], p["thi"])) for p in P])
        eq = MathTex(r"2\,\frac{x-\min}{\max-\min}-1", font_size=40).move_to([0, -2.55, 0])
        self.play(Write(eq))
        self.play(*[AnimationGroup(Transform(p["cv"], p["ncv"]), Transform(p["lo"], p["nlo"]), Transform(p["hi"], p["nhi"]),
                                   ReplacementTransform(p["tlo"], p["m1"]), ReplacementTransform(p["thi"], p["p1"])) for p in P], run_time=2)
        self.cap("How deep each dip is relative to this movement, not to the whole session", 2.5)

        # pack every channel into one row of the grid
        self.cap("Pack every channel into one row", 0)
        rows = [grid_row(c) for c in range(17)]
        h4_rows = [heat(amp4[:, c][None, :], DW, hh / 4, DIV, hi=REL_HI, sym=True, smooth=False)
                   .move_to([DXC, hy - hh / 2 + hh * (c + 0.5) / 4, 0]) for c in range(4)]     # band c, c-th from the bottom
        self.remove(h4)
        self.add(*h4_rows)
        sources = [None] * 4 + [s_["mot_c"], s_["rss_c"]] + list(tcs) + [P[0]["cv"], P[1]["cv"]]
        anims = [h4_rows[c].animate.stretch_to_fit_width(GX1 - GX0).stretch_to_fit_height(GRH * 0.9).move_to(rows[c].get_center())
                 for c in range(4)]
        for c in range(4, 17):
            yc = GTOP - GRH * (c + 0.5)
            anims.append(Transform(sources[c], Line([GX0, yc, 0], [GX1, yc, 0]).set_stroke(sources[c].get_stroke_color(), 3)))
        others = [s_["mot_ax"], s_["rss_ax"], s_["mot_lab"], s_["rss_lab"], l4, seps, taxs, tlabs, panel, eq]
        others += [p[k] for p in P for k in ("lo", "hi", "m1", "p1", "name")]
        self.play(FadeOut(*others), LaggedStart(*anims, lag_ratio=0.06), run_time=4.5)
        self.play(*[FadeIn(rows[c]) for c in range(4, 17)], *[FadeOut(sources[c]) for c in range(4, 17)], run_time=1)
        self.remove(*h4_rows)
        self.add(*rows[:4])

        labels = VGroup()
        for name, idx, colr in GROUPS:
            y0, y1 = GTOP - GRH * idx[0], GTOP - GRH * (idx[-1] + 1)
            br = BraceBetweenPoints([GX0 - 0.1, y0 - 0.02, 0], [GX0 - 0.1, y1 + 0.02, 0], LEFT, color=colr)
            labels.add(VGroup(br, tx(name, 24, colr).next_to(br, LEFT, 0.1)))
        top = BraceBetweenPoints([GX0, GTOP + 0.05, 0], [GX1, GTOP + 0.05, 0], UP, color=WHITE)
        topl = tx("160 steps", 26).next_to(top, UP, 0.05)
        self.play(LaggedStart(*[FadeIn(x, shift=0.1 * RIGHT) for x in labels], lag_ratio=0.15), GrowFromCenter(top), FadeIn(topl), run_time=2)
        self.cap(r"$17 \times 160$: one row per channel", 2)

        dd, dmu, dsd = float(Z["dur"]), float(Z["dmu"]), float(Z["dsd"])
        chip = VGroup(tx("duration", 28, DURC), mt(rf"{dd:.2f}\,\mathrm{{s}}", 36, DURC),
                      mt(rf"\frac{{{dd:.2f}-{dmu:.2f}}}{{{dsd:.2f}}} = {(dd - dmu) / dsd:.2f}", 30, DURC)).arrange(DOWN, buff=0.25)
        box = SurroundingRectangle(chip, color=DURC, buff=0.25, corner_radius=0.12)
        VGroup(chip, box).next_to([GX1, GTOP - GRH * 8.5, 0], RIGHT, 0.45)
        self.play(Create(box), FadeIn(chip[0], chip[1]))
        self.cap(r"Plus one number: how long the movement lasted, end $-$ start", 2)
        self.play(Write(chip[2]))
        self.cap("...rescaled by the mean and spread of the training windows (the other 9 sessions)", 2.5)
        self.cap(r"Everything the network sees for this movement. Checked: identical to what \texttt{cnn\_transfer.py} feeds it", 4)
        self.uncap()
        self.wait(1)


SCENES = ["P01Packet", "P02Gain", "P03Stream", "P04Motion", "P05Grid", "P06Baselines", "P07Bands",
          "P08Session", "P09Window", "P10Change", "P11Package"]

if __name__ == "__main__":
    # Render every part (in parallel), then join them: out/input_pipeline.mp4
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", default="h", choices=list("lmhk"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="render just these parts (then join all)")
    ap.add_argument("--media", default=os.path.join(HERE, "out", "media"))
    ap.add_argument("--out", default=os.path.join(HERE, "out", "input_pipeline.mp4"))
    a = ap.parse_args()
    me = os.path.abspath(__file__)

    def render(name):
        r = subprocess.run(["manim", f"-q{a.q}", "--media_dir", a.media, me, name], capture_output=True, text=True)
        print(name, "ok" if r.returncode == 0 else "FAILED\n" + r.stderr[-3000:], flush=True)
        return r.returncode
    todo = a.only or SCENES
    with ThreadPoolExecutor(a.jobs) as ex:
        codes = list(ex.map(render, todo))
    for name, c in zip(todo, codes):        # parallel jobs can race on manim's LaTeX cache: retry alone
        if c and render(name):
            sys.exit(1)
    res = {"l": "480p15", "m": "720p30", "h": "1080p60", "k": "2160p60"}[a.q]
    vids = [os.path.join(a.media, "videos", "input_pipeline", res, f"{n}.mp4") for n in SCENES]
    lst = os.path.join(a.media, "concat.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{v}'\n" for v in vids)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", a.out], check=True)
    print("wrote", a.out)
