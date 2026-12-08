"""How one real movement becomes the CNN's input: 11 short chapters, one manim Scene each.

    python docs/animation/prepare_input_data.py           # once: data/input_pipeline.npz (+ checks)
    python docs/animation/input_pipeline.py [-q h|m|l]     # render every chapter, join -> out/input_pipeline.mp4
    manim -qm docs/animation/input_pipeline.py C10Change   # one chapter

Needs Manim Community Edition and LaTeX (formulas are MathTex). Everything drawn comes from one
real swipe + back (classroom session 20261203_095659, segment 5) as exported by
prepare_input_data.py, which checks each step against the project's own code; the few things
computed here (per-subcarrier flicker, 50 Hz interpolation for display) repeat that code exactly.
"""

import os
import subprocess
import sys

import numpy as np
from manim import *  # noqa: F401,F403  (manim's documented usage)

HERE = os.path.dirname(os.path.abspath(__file__))
Z = np.load(os.path.join(HERE, "data", "input_pipeline.npz"))

# ---------------------------------------------------------------- style
config.background_color = "#0B0E14"
FONT, MONO = "Inter", "JetBrains Mono"
GRID, AXIS, DIM, SOFT = "#222A38", "#3A4456", "#7D8799", "#D5DCE6"
UPC, DOWNC, ABSC = "#FF6B6B", "#4DABF7", "#FFA94D"            # stronger / weaker / magnitude
MOTC, RSSIC, BANDC, DURC, ACC = "#FFD43B", "#38D9A9", "#74C0FC", "#B197FC", "#F783AC"
NSUB = 114
SUBCOL = color_gradient(["#5C7CFA", "#22B8CF", "#51CF66", "#FCC419"], NSUB)
T0 = float(Z["wa"]) - 1.5                                      # display time 0 = 1.5 s before the window


def ramp(stops):
    rgb = np.array([[int(s[i:i + 2], 16) for i in (1, 3, 5)] for s in stops], float)

    def f(v):
        v = np.clip(v, 0, 1) * (len(rgb) - 1)
        i = np.minimum(v.astype(int), len(rgb) - 2)
        fr = (v - i)[..., None]
        return (rgb[i] * (1 - fr) + rgb[i + 1] * fr).astype(np.uint8)
    return f


VIRIDIS = ramp(["#440154", "#3B528B", "#21918C", "#5EC962", "#FDE725"])
MAGMA = ramp(["#0B0E14", "#3B1E54", "#8C2981", "#DE4968", "#FE9F6D", "#FCFDBF"])
DIVERG = ramp(["#4DABF7", "#1D3A5C", "#141A24", "#5C1F28", "#FF6B6B"])


def T(s, size=26, color=SOFT, font=FONT, weight="NORMAL"):
    return Text(s, font=font, font_size=size, color=color, weight=weight)


def M(s, size=36, color=SOFT):
    return MathTex(s, font_size=size, color=color)


def heat(Mx, w, h, cmap=VIRIDIS, lo=None, hi=None, sym=False, smooth=True):
    """Mx: (rows, cols), row 0 drawn at the BOTTOM. sym: diverging scale centered on 0."""
    if sym:
        hi = float(np.percentile(np.abs(Mx), 98)) if hi is None else hi
        lo = -hi
    lo = float(np.percentile(Mx, 1)) if lo is None else lo
    hi = float(np.percentile(Mx, 99)) if hi is None else hi
    img = ImageMobject(cmap((Mx[::-1] - lo) / (hi - lo + 1e-12)))
    img.set_resampling_algorithm(RESAMPLING_ALGORITHMS["bilinear" if smooth else "nearest"])
    return img.stretch_to_fit_width(w).stretch_to_fit_height(h)


def axes(xr, yr, w, h, color=AXIS):
    return Axes(x_range=xr, y_range=yr, x_length=w, y_length=h, tips=False,
                axis_config={"color": color, "stroke_width": 2, "include_ticks": False})


def pts(ax, x, y):
    """Vectorized coords -> points for a linear Axes."""
    x0, x1 = ax.x_range[:2]
    y0, y1 = ax.y_range[:2]
    o = ax.c2p(x0, y0)
    px, py = ax.c2p(x1, y0) - o, ax.c2p(x0, y1) - o
    x, y = np.asarray(x, float), np.asarray(y, float)
    return o + ((x - x0) / (x1 - x0))[:, None] * px + ((y - y0) / (y1 - y0))[:, None] * py


def curve(ax, x, y, color, width=3, opacity=1.0):
    m = VMobject(stroke_color=color, stroke_width=width, stroke_opacity=opacity)
    return m.set_points_as_corners(pts(ax, x, y))


def hline(ax, y, color, x0=None, x1=None, dashed=True, width=2.5):
    x0 = ax.x_range[0] if x0 is None else x0
    x1 = ax.x_range[1] if x1 is None else x1
    cls = DashedLine if dashed else Line
    kw = dict(dash_length=0.08) if dashed else {}
    return cls(ax.c2p(x0, y), ax.c2p(x1, y), color=color, stroke_width=width, **kw)


def xticks(ax, vals, fmt="{:g}", size=16, color=DIM):
    return VGroup(*[T(fmt.format(v), size, color).next_to(ax.c2p(v, ax.y_range[0]), DOWN, 0.12) for v in vals])


def yticks(ax, vals, fmt="{:g}", size=16, color=DIM):
    return VGroup(*[T(fmt.format(v), size, color).next_to(ax.c2p(ax.x_range[0], v), LEFT, 0.12) for v in vals])


def span_brace(p0, p1, direction, text, color=DIM, size=18, buff=0.08):
    b = Brace(Line(p0, p1), direction, buff=buff, color=color, sharpness=1.2)
    return VGroup(b, T(text, size, color).next_to(b, direction, 0.06))


def bars(ax, vals, colors, width=None, x0=0):
    """Bars from 0 to vals[k] at x = x0 + k + 0.5 (positive or negative)."""
    w = width or 0.78 * ax.x_length / (ax.x_range[1] - ax.x_range[0])
    g = VGroup()
    for k, v in enumerate(vals):
        base, top = ax.c2p(x0 + k + 0.5, 0), ax.c2p(x0 + k + 0.5, v)
        hgt = max(abs(top[1] - base[1]), 1e-3)
        r = Rectangle(width=w, height=hgt, stroke_width=0, fill_opacity=0.95,
                      fill_color=colors[k] if isinstance(colors, (list, tuple)) else colors)
        r.move_to(base, aligned_edge=DOWN if v >= 0 else UP)
        g.add(r)
    return g


# ---------------------------------------------------------------- chapter skeleton
class Chapter(Scene):
    NUM, TITLE, SUB = 0, "", ""

    def construct(self):
        self.cap = None
        self.intro()
        self.body()
        self.play(*[FadeOut(m) for m in self.mobjects], run_time=0.8)

    def intro(self):
        n = T(f"{self.NUM:02d}", 30, DIM, MONO)
        t = T(self.TITLE, 52, WHITE, weight="SEMIBOLD")
        s = T(self.SUB, 26, DIM)
        VGroup(n, t, s).arrange(DOWN, buff=0.3)
        self.play(FadeIn(n, shift=0.2 * DOWN), Write(t), run_time=1.0)
        self.play(FadeIn(s, shift=0.15 * UP), run_time=0.6)
        self.wait(1.0)
        tag = VGroup(T(f"{self.NUM:02d}", 20, DIM, MONO), T(self.TITLE, 22, SOFT, weight="SEMIBOLD"))
        tag.arrange(RIGHT, buff=0.2).to_corner(UL, buff=0.4)
        self.play(ReplacementTransform(n, tag[0]), ReplacementTransform(t, tag[1]), FadeOut(s), run_time=0.8)
        self.tag = tag

    def say(self, s, hold=2.5, color=SOFT):
        c = T(s, 25, color).to_edge(DOWN, buff=0.38)
        if c.width > 13.2:
            c.scale_to_fit_width(13.2)
        anims = [FadeIn(c, shift=0.12 * UP)]
        if self.cap is not None:
            anims.append(FadeOut(self.cap, shift=0.12 * UP))
        self.play(*anims, run_time=0.6)
        self.cap = c
        if hold:
            self.wait(hold)

    def wipe(self, keep=()):
        keep = set(id(m) for m in (self.tag, self.cap, *keep) if m is not None)
        self.play(*[FadeOut(m) for m in self.mobjects if id(m) not in keep], run_time=0.7)


# ---------------------------------------------------------------- 01
class C01Packet(Chapter):
    NUM, TITLE, SUB = 1, "One packet", "114 complex numbers become 114 amplitudes"

    def body(self):
        H = Z["H_quiet"]
        plane = NumberPlane(x_range=[-72, 72, 12], y_range=[-72, 72, 12], x_length=5.0, y_length=5.0,
                            background_line_style={"stroke_color": GRID, "stroke_width": 1},
                            axis_config={"stroke_color": AXIS, "stroke_width": 2}, faded_line_ratio=1)
        plane.move_to(LEFT * 3.7 + UP * 0.2)
        re_l = T("Re", 20, DIM).next_to(plane.c2p(72, 0), UP, 0.1)
        im_l = T("Im", 20, DIM).next_to(plane.c2p(0, 72), RIGHT, 0.1)
        dots = VGroup(*[Dot(plane.c2p(h.real, h.imag), radius=0.05, color=SUBCOL[k]) for k, h in enumerate(H)])
        legend = VGroup(*[Line(ORIGIN, UP * 0.22, stroke_width=3.2, color=SUBCOL[k]) for k in range(NSUB)])
        legend.arrange(RIGHT, buff=0.0115).next_to(plane, DOWN, 0.22)
        leg_t = VGroup(T("subcarrier 0", 16, DIM).next_to(legend, LEFT, 0.12),
                       T("113", 16, DIM).next_to(legend, RIGHT, 0.12))

        self.play(Create(plane), FadeIn(re_l, im_l), run_time=1.2)
        self.say("Every packet, the receiver reports each of 114 subcarriers as a complex number", 0)
        self.play(LaggedStart(*[GrowFromCenter(d) for d in dots], lag_ratio=0.015), FadeIn(legend, leg_t),
                  run_time=2.2)
        self.say("Two int8 values each: real and imaginary. Colour = subcarrier, low to high frequency", 2.5)

        k = 57
        h = H[k]
        o = plane.c2p(0, 0)
        tip = plane.c2p(h.real, h.imag)
        vec = Arrow(o, tip, buff=0, color=WHITE, stroke_width=5, max_tip_length_to_length_ratio=0.08)
        re_ln = Line(o, plane.c2p(h.real, 0), color=ACC, stroke_width=4)
        im_ln = DashedLine(plane.c2p(h.real, 0), tip, color=ACC, stroke_width=4, dash_length=0.08)
        re_t = M(f"{int(h.real)}", 26, ACC).next_to(re_ln, DOWN, 0.08)
        im_t = M(f"{int(h.imag)}", 26, ACC).next_to(im_ln, RIGHT, 0.08)
        eq1 = M(rf"H_{{{k}}} = {int(h.real)} + {int(h.imag)}\,i", 40)
        eq2 = M(rf"|H_{{{k}}}| = \sqrt{{{int(h.real)}^2 + {int(h.imag)}^2}} = {abs(h):.1f}", 40)
        VGroup(eq1, eq2).arrange(DOWN, buff=0.35, aligned_edge=LEFT).move_to(RIGHT * 3.3 + UP * 1.2)
        self.play(VGroup(*[d for i, d in enumerate(dots) if i != k]).animate.set_opacity(0.25), dots[k].animate.scale(1.8))
        self.play(GrowArrow(vec), run_time=0.8)
        self.play(Create(re_ln), Create(im_ln), FadeIn(re_t, im_t), Write(eq1))
        self.say(f"Subcarrier {k}: its length is how strongly it arrived", 0)
        self.play(Write(eq2), run_time=1.2)
        self.wait(2)

        lines = VGroup(*[Line(o, plane.c2p(x.real, x.imag), stroke_width=2.4, color=SUBCOL[i])
                         for i, x in enumerate(H)])
        self.play(FadeOut(vec, re_ln, im_ln, re_t, im_t, eq1), dots.animate.set_opacity(0),
                  eq2.animate.scale(0.75).move_to(RIGHT * 3.3 + UP * 2.6),
                  LaggedStart(*[Create(ln) for ln in lines], lag_ratio=0.01), run_time=1.6)

        ax = axes([0, NSUB, 19], [0, 70, 10], 6.2, 3.4).move_to(RIGHT * 3.4 + DOWN * 0.55)
        ax_l = VGroup(T("subcarrier", 18, DIM).next_to(ax, DOWN, 0.4),
                      yticks(ax, [0, 35, 70], size=16),
                      xticks(ax, [0, 57, 113], size=16))
        targets = VGroup(*[Line(ax.c2p(i + 0.5, 0), ax.c2p(i + 0.5, abs(x)), stroke_width=3.4, color=SUBCOL[i])
                           for i, x in enumerate(H)])
        self.say("Keep every length, drop every angle", 0)
        self.play(Create(ax), FadeIn(ax_l), run_time=0.8)
        self.play(LaggedStart(*[Transform(lines[i], targets[i], path_arc=-0.6) for i in range(NSUB)],
                              lag_ratio=0.012), run_time=3.2)
        self.say("The phase drifts with the two radios' clock offsets, and it added nothing reliable in our tests", 3)

        Hh = Z["H_hand"]
        dt = float(Z["t_hand"] - Z["t_quiet"])
        hand = VGroup(*[Line(ax.c2p(i + 0.5, 0), ax.c2p(i + 0.5, abs(x)), stroke_width=3.4, color=SUBCOL[i])
                        for i, x in enumerate(Hh)])
        ghost = targets.copy().set_stroke(opacity=0.25)
        self.add(ghost)
        self.say(f"{dt:.1f} s later the hand is in the beam: the same 114 amplitudes, a different shape", 0)
        self.play(Transform(lines, hand), FadeOut(plane, re_l, im_l, legend, leg_t), run_time=1.6)
        self.wait(2.5)


# ---------------------------------------------------------------- 02
class C02Gain(Chapter):
    NUM, TITLE, SUB = 2, "Automatic gain", "divide each packet by its own mean"

    def body(self):
        t, g, R, N = Z["t_pk"], Z["gain_pk"], Z["amp_raw_pk"], Z["amp_pk"]
        q = np.where(t < Z["start"] - 0.3)[0]
        _, i, j = min((np.abs(N[a] - N[b]).mean(), a, b) for a in q for b in q
                      if abs(a - b) < 15 and g[a] < 46 and g[b] > 51)
        tw0 = min(t[i], t[j]) - 0.45
        sel = (t >= tw0) & (t <= tw0 + 1.1)
        gax = axes([tw0, tw0 + 1.1, 0.1], [40, 56, 4], 7.6, 1.35).move_to(LEFT * 1.6 + UP * 2.05)
        gl = curve(gax, t[sel], g[sel], DIM, 2)
        g_lab = T("mean amplitude of each packet", 17, DIM).next_to(gax, UP, 0.08).align_to(gax, LEFT)
        g_ticks = yticks(gax, [40, 48, 56], size=14)
        di = Dot(gax.c2p(t[i], g[i]), color=BANDC, radius=0.07)
        dj = Dot(gax.c2p(t[j], g[j]), color=ACC, radius=0.07)
        self.play(Create(gax), Create(gl), FadeIn(g_lab, g_ticks), run_time=1.5)
        self.say("The receiver's automatic gain control rescales whole packets: here it flips between two levels", 3)

        ax = axes([0, NSUB, 19], [0, 80, 20], 10, 3.0).move_to(DOWN * 1.15)
        yl = VGroup(M(r"|H_k|", 28, DIM).next_to(ax, LEFT, 0.5), yticks(ax, [0, 40, 80], size=15))
        xl = T("subcarrier", 17, DIM).next_to(ax, DOWN, 0.15)
        x = np.arange(NSUB) + 0.5
        ca, cb = curve(ax, x, R[i], BANDC, 3.5), curve(ax, x, R[j], ACC, 3.5)
        ms = abs(t[j] - t[i]) * 1000
        raw_diff = 100 * (np.abs(R[i] - R[j]) / R[i]).mean()
        self.play(Create(ax), FadeIn(yl, xl), FadeIn(di, dj, scale=2))
        self.play(TransformFromCopy(di, ca), TransformFromCopy(dj, cb), run_time=1.5)
        self.say(f"Two quiet packets {ms:.0f} ms apart: the same room, the same shape, {raw_diff:.0f}% apart in level", 3)

        mi, mj = R[i].mean(), R[j].mean()
        la, lb = hline(ax, mi, BANDC), hline(ax, mj, ACC)
        ta = M(f"{mi:.1f}", 24, BANDC).next_to(la, RIGHT, 0.1)
        tb = M(f"{mj:.1f}", 24, ACC).next_to(lb, RIGHT, 0.1)
        eq = M(r"a_k = \frac{|H_k|}{\frac{1}{114}\sum_j |H_j|}", 40).move_to(RIGHT * 4.6 + UP * 2.1)
        self.play(Create(la), Create(lb), FadeIn(ta, tb))
        self.play(Write(eq))
        self.say("Divide every amplitude by its packet's mean", 1.5)

        ax2 = axes([0, NSUB, 19], [0, 1.8, 0.5], 10, 3.0).move_to(ax)
        yl2 = VGroup(M(r"a_k", 28, DIM).next_to(ax2, LEFT, 0.5), yticks(ax2, [0, 1, 1.8], size=15))
        na, nb = curve(ax2, x, N[i], BANDC, 3.5), curve(ax2, x, N[j], ACC, 3.5)
        one = hline(ax2, 1.0, MOTC, width=3)
        self.play(Transform(ca, na), Transform(cb, nb), ReplacementTransform(VGroup(la, lb), one),
                  FadeOut(ta, tb), ReplacementTransform(yl, yl2), run_time=2)
        nd = 100 * np.abs(N[i] - N[j]).mean()
        self.say(f"Now they agree to within {nd:.0f}%: most of the gain jump is gone", 2.5)
        one_t = T("mean = 1", 20, MOTC).next_to(one, RIGHT, 0.12)
        self.play(FadeIn(one_t, shift=0.1 * UP), Indicate(one, color=MOTC))
        self.say("A side effect worth remembering: every packet now averages exactly 1 (chapter 10)", 3.5)


# ---------------------------------------------------------------- 03
class C03Stream(Chapter):
    NUM, TITLE, SUB = 3, "The stream", f"about {float(Z['rate']):.0f} packets per second, one column each"

    def body(self):
        t, A = Z["t_pk"] - T0, Z["amp_pk"]
        tu = np.linspace(t[0], t[-1], 1450)                                    # uniform time for drawing
        Au = np.stack([np.interp(tu, t, A[:, k]) for k in range(NSUB)], 0)     # (114, 1450)
        W, Hh = 11.0, 4.2
        img = heat(Au, W, Hh, VIRIDIS).move_to(RIGHT * 0.35 + UP * 0.35)
        ax = axes([tu[0], tu[-1], 1], [0, NSUB, 19], W, Hh).move_to(img)
        tl = VGroup(xticks(ax, range(0, 8), "{} s", 16), T("subcarrier", 18, DIM).rotate(PI / 2).next_to(img, LEFT, 0.35),
                    T("0", 15, DIM).next_to(img.get_corner(DL), LEFT, 0.1),
                    T("113", 15, DIM).next_to(img.get_corner(UL), LEFT, 0.1))

        # one packet's profile turns into the first column
        q = int(np.searchsorted(t, 0.6))
        pax = axes([0, 1.8, 0.5], [0, NSUB, 19], 2.4, Hh).move_to(img.get_left() + RIGHT * 1.6)
        prof = VGroup(*[Line(pax.c2p(0, k + 0.5), pax.c2p(A[q, k], k + 0.5), stroke_width=2.6, color=SUBCOL[k])
                        for k in range(NSUB)])
        self.play(LaggedStart(*[Create(p) for p in prof], lag_ratio=0.01), run_time=1.4)
        self.say("One packet: 114 amplitudes. Turn it on its side and colour it by value", 1.0)
        col = heat(A[q][:, None], 0.08, Hh, VIRIDIS, lo=float(np.percentile(Au, 1)), hi=float(np.percentile(Au, 99)))
        col.move_to(img.get_left() + RIGHT * 0.04)
        self.play(FadeTransform(prof, col), run_time=1.4)

        cover = Rectangle(width=W + 0.05, height=Hh + 0.1, stroke_width=0, fill_color=config.background_color,
                          fill_opacity=1).move_to(img)
        head = Line(img.get_corner(DL), img.get_corner(UL), color=WHITE, stroke_width=2)
        head.add_updater(lambda m: m.move_to([cover.get_left()[0], img.get_center()[1], 0]))
        self.add(img, cover, head, col)
        self.play(FadeIn(tl), FadeOut(col))
        self.say(f"Packet after packet: {len(t):,} packets in {t[-1] - t[0]:.1f} s, each one a column", 0)
        self.play(cover.animate(rate_func=linear).stretch_to_fit_width(0.001, about_edge=RIGHT), run_time=5)
        head.clear_updaters()
        self.remove(cover)
        self.play(FadeOut(head))
        st, en = float(Z["start"]) - T0, float(Z["end"]) - T0
        br = span_brace(ax.c2p(st, NSUB), ax.c2p(en, NSUB), UP, "the hand: to the far board, back, and out", SOFT, 18)
        self.play(FadeIn(br, shift=0.1 * DOWN))
        self.say("While the hand moves, bands of subcarriers brighten and fade at different times", 3.5)


# ---------------------------------------------------------------- 04
class C04Motion(Chapter):
    NUM, TITLE, SUB = 4, "Motion score", "how much the subcarriers flicker"

    def body(self):
        t, A, roll = Z["t_pk"] - T0, Z["amp_pk"], int(Z["roll"])
        win = np.lib.stride_tricks.sliding_window_view(A, roll, axis=0)
        cv = win.std(-1) / (win.mean(-1) + 1e-6)
        cv = np.r_[np.repeat(cv[:1], roll - 1, 0), cv]                     # (n, 114), as motion_score pads
        st = float(Z["start"]) - T0
        r0, r1 = st - 0.4, st + 1.4
        rs = (t >= r0 - 0.25) & (t <= r1)
        k = int(np.argmax(cv[(t > st) & (t < st + 1)].mean(0)))
        a = A[:, k]
        lo, hi = a[rs].min(), a[rs].max()
        pad = 0.15 * (hi - lo)
        top = axes([r0, r1, 0.5], [lo - pad, hi + pad, 0.1], 10.5, 1.9).move_to(UP * 1.2 + RIGHT * 0.3)
        cvmax = float(cv[rs, k].max()) * 1.15
        bot = axes([r0, r1, 0.5], [0, cvmax, 0.1], 10.5, 1.7).move_to(DOWN * 1.35 + RIGHT * 0.3)
        lab_top = T(f"subcarrier {k}", 18, SUBCOL[k]).next_to(top, LEFT, 0.2)
        lab_bot = M(r"\sigma / \mu", 30, ACC).next_to(bot, LEFT, 0.3)
        sel = (t >= r0) & (t <= r1)
        sig = curve(top, t[sel], a[sel], SUBCOL[k], 2.5)
        dots = VGroup(*[Dot(p, radius=0.022, color=SUBCOL[k]) for p in pts(top, t[sel], a[sel])])
        self.play(Create(top), FadeIn(lab_top), Create(sig), FadeIn(dots), run_time=1.5)
        self.say(f"One subcarrier at full packet rate: each dot is a packet", 2)

        tt = ValueTracker(r0 + 0.2)

        def window_parts():
            tc = tt.get_value()
            m = (t > tc - roll / float(Z["rate"])) & (t <= tc)
            mu, sd = a[m].mean(), a[m].std()
            x0, x1 = tc - roll / float(Z["rate"]), tc
            box = Rectangle(width=top.c2p(x1, 0)[0] - top.c2p(x0, 0)[0], height=top.y_length + 0.1,
                            stroke_color=ACC, stroke_width=2, fill_color=ACC, fill_opacity=0.08)
            box.move_to([(top.c2p(x0, 0)[0] + top.c2p(x1, 0)[0]) / 2, top.get_center()[1], 0])
            band = Rectangle(width=box.width, height=abs(top.c2p(0, mu + sd)[1] - top.c2p(0, mu - sd)[1]),
                             stroke_width=0, fill_color=ACC, fill_opacity=0.28).move_to([box.get_x(), top.c2p(0, mu)[1], 0])
            mline = Line(top.c2p(x0, mu), top.c2p(x1, mu), color=WHITE, stroke_width=2.5)
            return VGroup(box, band, mline)

        wpart = always_redraw(window_parts)
        readout = always_redraw(lambda: VGroup(
            M(r"\sigma/\mu =", 28, ACC),
            DecimalNumber(cv[min(np.searchsorted(t, tt.get_value()), len(t) - 1), k], num_decimal_places=3,
                          font_size=28, color=ACC)).arrange(RIGHT, buff=0.12).next_to(top, UP, 0.12).align_to(top, RIGHT))
        trace = always_redraw(lambda: curve(bot, t[(t >= r0) & (t <= tt.get_value())],
                                            cv[(t >= r0) & (t <= tt.get_value()), k], ACC, 3)
                              if tt.get_value() > r0 + 0.01 else VMobject())
        win_t = T(f"last 0.2 s = {roll} packets", 17, ACC).next_to(top, UP, 0.12).align_to(top, LEFT)
        self.play(FadeIn(wpart), FadeIn(readout), FadeIn(win_t), Create(bot), FadeIn(lab_bot))
        self.say("Over the last 0.2 s: spread (σ) divided by level (μ). A still channel gives almost 0", 0)
        self.add(trace)
        self.play(tt.animate.set_value(r1), run_time=7, rate_func=linear)
        self.wait(0.5)

        # all subcarriers, whole span -> their mean is the motion score
        self.remove(trace)
        wpart.clear_updaters()
        readout.clear_updaters()
        final_k = curve(bot, t[sel], cv[sel, k], ACC, 3)
        self.add(final_k)
        self.play(FadeOut(top, lab_top, sig, dots, wpart, readout, win_t), run_time=0.7)
        full = axes([t[0], t[-1], 1], [0, 0.42, 0.1], 11.5, 4.0).move_to(UP * 0.15 + RIGHT * 0.3)
        dec = slice(None, None, 3)
        allc = VGroup(*[curve(full, t[dec], cv[dec, j], SUBCOL[j], 1.4, 0.45) for j in range(NSUB)])
        self.play(FadeOut(lab_bot), ReplacementTransform(bot, full), ReplacementTransform(final_k, allc[k]),
                  run_time=1.2)
        self.say("Do the same for all 114 subcarriers", 0)
        self.play(LaggedStart(*[Create(c) for j, c in enumerate(allc) if j != k], lag_ratio=0.01), run_time=2.5)
        mot = Z["motion_pk"]
        target = curve(full, t[dec], mot[dec], MOTC, 4.5)
        eq = M(r"\text{motion}(t) = \frac{1}{114}\sum_{k} \frac{\sigma_k}{\mu_k}", 38).move_to(RIGHT * 3.6 + UP * 2.75)
        self.say("…and average them: one motion score per packet", 0)
        self.play(*[Transform(c, target.copy().set_stroke(opacity=0.6)) for c in allc], Write(eq), run_time=2.5)
        self.add(target)
        self.remove(*allc)
        tk = VGroup(xticks(full, range(0, 8), "{} s", 15), yticks(full, [0, 0.1, 0.2, 0.3, 0.4], size=15))
        self.play(FadeIn(tk))
        self.say(f"Quiet: about {np.median(mot[t < st]):.2f}. The hand's passes: up to {mot.max():.2f}", 3)


# ---------------------------------------------------------------- 05
class C05Grid(Chapter):
    NUM, TITLE, SUB = 5, "A regular clock", "everything onto a 50 Hz grid"

    def body(self):
        t, A = Z["t_pk"] - T0, Z["amp_pk"]
        tg = Z["t_g"] - T0
        st = float(Z["start"]) - T0
        r0, r1 = st + 0.30, st + 0.56
        k = 40
        sel = (t >= r0 - 0.02) & (t <= r1 + 0.02)
        a = A[sel, k]
        ax = axes([r0, r1, 0.02], [a.min() - 0.03, a.max() + 0.03, 0.05], 11.5, 3.4).move_to(UP * 0.4)
        inside = (t[sel] >= r0) & (t[sel] <= r1)
        tp, ap = t[sel][inside], a[inside]
        line = curve(ax, tp, ap, SUBCOL[k], 2.5, 0.8)
        pk = VGroup(*[Dot(p, radius=0.06, color=SUBCOL[k]) for p in pts(ax, tp, ap)])
        ticks = VGroup(*[Line(ax.c2p(x, ax.y_range[0]), ax.c2p(x, ax.y_range[0]) + DOWN * 0.18, color=SUBCOL[k],
                              stroke_width=2) for x in tp])
        lab = T(f"subcarrier {k}, a quarter of a second", 18, DIM).next_to(ax, UP, 0.15).align_to(ax, LEFT)
        self.play(Create(ax), FadeIn(lab))
        self.play(LaggedStart(*[AnimationGroup(GrowFromCenter(d), Create(tk)) for d, tk in zip(pk, ticks)],
                              lag_ratio=0.05), Create(line), run_time=2.5)
        gaps = np.diff(Z["t_pk"]) * 1000
        self.say(f"Packets arrive unevenly: gaps from {np.percentile(gaps, 5):.1f} ms to {np.percentile(gaps, 99):.0f} ms", 3)

        gsel = (tg >= r0) & (tg <= r1)
        gt = tg[gsel]
        gy = np.interp(gt, t, A[:, k])
        glines = VGroup(*[DashedLine(ax.c2p(x, ax.y_range[0]), ax.c2p(x, ax.y_range[1]), color=WHITE,
                                     stroke_width=1.5, stroke_opacity=0.5, dash_length=0.06) for x in gt])
        gdots = VGroup(*[Dot(ax.c2p(x, ax.y_range[1]), radius=0.075, color=WHITE) for x in gt])
        eq = M(r"x(t) = x_i + (x_{i+1} - x_i)\,\frac{t - t_i}{t_{i+1} - t_i}", 34).move_to(DOWN * 2.35)
        self.play(LaggedStart(*[Create(g) for g in glines], lag_ratio=0.1), run_time=1.2)
        self.say("A fixed clock: one value every 20 ms (50 Hz)", 0)
        self.play(FadeIn(gdots, scale=0.5), run_time=0.5)
        self.play(LaggedStart(*[d.animate.move_to(ax.c2p(x, y)) for d, x, y in zip(gdots, gt, gy)], lag_ratio=0.1), run_time=2)
        self.play(Write(eq))
        self.say("Each grid value is a straight-line blend of the two packets around it", 3)
        self.play(pk.animate.set_opacity(0.15), ticks.animate.set_opacity(0.15), line.animate.set_stroke(opacity=0.2))
        self.say("From here on, all 114 subcarriers, the motion score and RSSI share this grid", 3)


# ---------------------------------------------------------------- 06
class C06Baselines(Chapter):
    NUM, TITLE, SUB = 6, "Against the recent past", "motion ÷ its quiet floor, RSSI − its median"

    def body(self):
        tg = Z["t_g"] - T0
        mot, floor, rssi, med = Z["mot_g"], Z["floor_g"], Z["rssi_g"], Z["med_g"]
        W = 10.6
        ax = axes([tg[0], tg[-1], 1], [0, 0.18, 0.05], W, 1.9).move_to(UP * 1.45 + RIGHT * 0.4)
        name = T("motion", 20, MOTC).next_to(ax, UP, 0.1).align_to(ax, LEFT)
        c = curve(ax, tg, mot, MOTC, 3)
        fl = curve(ax, tg, floor, WHITE, 2.5).set_stroke(opacity=0.9)
        fl_t = T("floor: 30th percentile of the last 10 s", 17, SOFT).next_to(ax.c2p(tg[-1], floor[-1]), UP, 0.22).align_to(ax, RIGHT)
        tk = yticks(ax, [0, 0.1], "{:g}", 14)
        self.play(Create(ax), FadeIn(name, tk), Create(c), run_time=1.5)
        self.play(Create(fl), FadeIn(fl_t))
        self.say("How busy is 'quiet'? It changes with the room, the people in it and the rig", 3)
        ax2 = axes([tg[0], tg[-1], 1], [0, 6, 1], W, 1.9).move_to(ax)
        c2 = curve(ax2, tg, mot / (floor + 1e-6), MOTC, 3)
        one = hline(ax2, 1, WHITE, width=2.5)
        tk2 = yticks(ax2, [1, 3, 5], "{:g}×", 14)
        self.say("Divide by the floor: motion in multiples of this room's quiet level", 0)
        self.play(Transform(c, c2), Transform(fl, one), FadeOut(fl_t), ReplacementTransform(tk, tk2), run_time=2)
        self.wait(2)

        bx = axes([tg[0], tg[-1], 1], [-48, -20, 5], W, 1.9).move_to(DOWN * 1.45 + RIGHT * 0.4)
        bname = T("RSSI", 20, RSSIC).next_to(bx, UP, 0.1).align_to(bx, LEFT)
        tkb = yticks(bx, [-45, -35, -25], "{:g} dBm", 14)
        tp = Z["t_pk"] - T0
        raw = curve(bx, tp, Z["rssi_pk"], RSSIC, 2.2)
        md = curve(bx, tg, med, WHITE, 2.5)
        md_t = T("median of the last 10 s", 17, SOFT).next_to(bx.c2p(tg[0], med[0]), DOWN, 0.15).align_to(bx, LEFT).shift(RIGHT * 0.15)
        self.play(Create(bx), FadeIn(bname, tkb), Create(raw), run_time=1.5)
        self.say("RSSI: total received power, whole dB. Each dip is the hand crossing the line of sight", 3)
        self.play(Create(md), FadeIn(md_t))
        self.say("Subtract its median over the last 10 s: drift goes, the dips stay", 0)
        bx2 = axes([tg[0], tg[-1], 1], [-22, 8, 5], W, 1.9).move_to(bx)
        rr = curve(bx2, tg, rssi - med, RSSIC, 2.4)
        zero = hline(bx2, 0, WHITE, width=2.5)
        tkb2 = yticks(bx2, [-20, -10, 0], "{:+g} dB", 14)
        self.play(Transform(raw, rr), Transform(md, zero), FadeOut(md_t), ReplacementTransform(tkb, tkb2), run_time=2)
        self.wait(1)
        after = float((rssi - med)[tg > float(Z["end"]) - T0 + 0.6].mean())
        self.say(f"The median lags: after the movement it has dropped, so RSSI reads {after:+.0f} dB for a while", 3.5)


# ---------------------------------------------------------------- 07
class C07Bands(Chapter):
    NUM, TITLE, SUB = 7, "16 bands", "neighbouring subcarriers averaged together"

    def body(self):
        tp, A = Z["t_pk"], Z["amp_pk"]
        tg = Z["t_g"]
        sub = np.stack([np.interp(tg, tp, A[:, k]) for k in range(NSUB)], 1)     # (n, 114) on the grid
        bl = Z["band_idx_len"]
        edges = np.r_[0, np.cumsum(bl)]
        assert np.allclose(np.stack([sub[:, edges[b]:edges[b + 1]].mean(1) for b in range(16)], 1), Z["bands_g"], atol=1e-5)
        lo, hi = float(np.percentile(sub, 1)), float(np.percentile(sub, 99))
        W, Hh = 6.8, 4.6
        img = heat(sub.T, W, Hh, VIRIDIS, lo, hi).move_to(LEFT * 2.75 + UP * 0.2)
        lines = VGroup(*[Line(img.get_left() + UP * (Hh * (e / NSUB - 0.5)), img.get_right() + UP * (Hh * (e / NSUB - 0.5)),
                              color=WHITE, stroke_width=1.2, stroke_opacity=0.7) for e in edges[1:-1]])
        lab = VGroup(T("subcarrier", 18, DIM).rotate(PI / 2).next_to(img, LEFT, 0.45),
                     T("time →", 16, DIM).next_to(img, DOWN, 0.12))
        self.play(FadeIn(img), FadeIn(lab))
        self.say("The same stream on the 50 Hz grid: 114 rows", 1.5)
        self.play(LaggedStart(*[Create(ln) for ln in lines], lag_ratio=0.05), run_time=1.5)
        sizes = VGroup(*[T(str(n), 13, SOFT).move_to(img.get_right() + RIGHT * 0.2 +
                                                     UP * (Hh * ((edges[b] + edges[b + 1]) / 2 / NSUB - 0.5)))
                         for b, n in enumerate(bl)])
        self.play(FadeIn(sizes))
        self.say("Cut into 16 groups of neighbours: 8, 8, then 7 × 14", 2.5)

        b = 9
        y0 = Hh * (edges[b] / NSUB - 0.5)
        y1 = Hh * (edges[b + 1] / NSUB - 0.5)
        box = Rectangle(width=W, height=y1 - y0, stroke_color=ACC, stroke_width=3).move_to(img.get_center() + UP * (y0 + y1) / 2)
        st, en = float(Z["start"]), float(Z["end"])
        m = (tg >= st - 0.3) & (tg <= en + 0.3)
        rows = sub[m, edges[b]:edges[b + 1]]
        zax = axes([tg[m][0], tg[m][-1], 1], [rows.min() - 0.02, rows.max() + 0.02, 0.1], 4.3, 3.6).move_to(RIGHT * 4.25 + UP * 0.2)
        tr = VGroup(*[curve(zax, tg[m], rows[:, j], SUBCOL[edges[b] + j], 2.2) for j in range(rows.shape[1])])
        zl = T(f"band {b + 1}: subcarriers {edges[b]}–{edges[b + 1] - 1}", 17, ACC).next_to(zax, UP, 0.15)
        self.play(Create(box), FadeIn(zl), Create(zax))
        self.play(LaggedStart(*[Create(c) for c in tr], lag_ratio=0.1), run_time=1.8)
        self.say("Inside a band, neighbours rise and fall almost together…", 2)
        mean = curve(zax, tg[m], rows.mean(1), BANDC, 5)
        self.play(*[Transform(c, mean.copy()) for c in tr], run_time=2)
        self.say("…so their average keeps the shape and cancels much of the noise", 2.5)

        bands = Z["bands_g"]
        img16 = heat(bands.T, W, Hh, VIRIDIS, lo, hi, smooth=False).move_to(img)
        self.play(FadeOut(img), FadeIn(img16), FadeOut(sizes), lines.animate.set_stroke(opacity=0.25), run_time=1.8)
        self.say("114 rows → 16 bands", 2.5)


# ---------------------------------------------------------------- 08
class C08Session(Chapter):
    NUM, TITLE, SUB = 8, "Session rescaling", "every channel in units of its own spread"

    def body(self):
        ts = Z["t_sess"] - Z["t_sess"][0]
        mot, rr = Z["mot_sess"], Z["rrel_sess"]
        mu, sd = Z["mu"], Z["sd"]
        W, Hh = 8.6, 2.2
        rows = [("motion ÷ floor", mot, float(mu[16]), float(sd[16]), MOTC, [0, 18], "{:g}×"),
                ("RSSI − median", rr, float(mu[17]), float(sd[17]), RSSIC, [-38, 18], "{:+g} dB")]
        zr = [-5, 11]
        groups, after = [], []
        wa, wb = float(Z["wa"]) - Z["t_sess"][0], float(Z["wb"]) - Z["t_sess"][0]
        for r, (nm, y, m, s, col, yr, fmt) in enumerate(rows):
            yc = 1.35 - 2.85 * r
            ax = axes([0, ts[-1], 60], [yr[0], yr[1], 1], W, Hh).move_to(LEFT * 1.55 + UP * yc)
            c = curve(ax, ts, y, col, 1.4)
            cnt, ed = np.histogram(y, bins=48, range=yr)
            hx = axes([0, 1, 1], [yr[0], yr[1], 1], 1.9, Hh, color=BLACK).next_to(ax, RIGHT, 0.35)
            hist = VGroup(*[Rectangle(width=max(1e-3, 1.9 * np.sqrt(n / cnt.max())), height=Hh / 48 * 0.85, stroke_width=0,
                                      fill_color=col, fill_opacity=0.75).move_to(hx.c2p(0, (ed[i] + ed[i + 1]) / 2), aligned_edge=LEFT)
                            for i, n in enumerate(cnt)])
            mline = Line(ax.c2p(0, m), hx.c2p(1, m), color=WHITE, stroke_width=2.5)
            sband = Rectangle(width=mline.width, height=abs(ax.c2p(0, m + s)[1] - ax.c2p(0, m - s)[1]), stroke_width=0,
                              fill_color=WHITE, fill_opacity=0.10).move_to(mline)
            wmark = Rectangle(width=ax.c2p(wb, 0)[0] - ax.c2p(wa, 0)[0] + 0.04, height=Hh, stroke_color=ACC, stroke_width=2)
            wmark.move_to([(ax.c2p(wa, 0)[0] + ax.c2p(wb, 0)[0]) / 2, ax.get_center()[1], 0])
            nm_t = T(nm, 18, col).next_to(ax, UP, 0.1).align_to(ax, LEFT)
            st_t = M(rf"\mu = {m:.2f} \quad \sigma = {s:.2f}", 26, SOFT).next_to(hx, UP, 0.1)
            tk = VGroup(*[T(fmt.format(round(v)), 13, DIM).next_to(ax.c2p(0, round(v)), LEFT, 0.1)
                          for v in [yr[0] + (yr[1] - yr[0]) * f for f in (0.15, 0.5, 0.85)]])
            groups.append(dict(ax=ax, c=c, hist=hist, mline=mline, sband=sband, wmark=wmark, nm=nm_t, st=st_t, tk=tk))
            # the same pictures in z units (common range for both rows)
            az = axes([0, ts[-1], 60], [zr[0], zr[1], 1], W, Hh).move_to(ax)
            hz = axes([0, 1, 1], [zr[0], zr[1], 1], 1.9, Hh, color=BLACK).move_to(hx)
            zc = curve(az, ts, (y - m) / s, col, 1.4)
            zh = VGroup(*[h.copy().stretch_to_fit_height(max(1e-3, h.height / s * (yr[1] - yr[0]) / (zr[1] - zr[0])))
                          .move_to(hz.c2p(0, ((ed[i] + ed[i + 1]) / 2 - m) / s), aligned_edge=LEFT)
                          for i, h in enumerate(hist)])
            zl = Line(az.c2p(0, 0), hz.c2p(1, 0), color=WHITE, stroke_width=2.5)
            zb = Rectangle(width=zl.width, height=abs(az.c2p(0, 1)[1] - az.c2p(0, -1)[1]), stroke_width=0,
                           fill_color=WHITE, fill_opacity=0.10).move_to(zl)
            ztk = VGroup(*[T(f"{v:+d}σ" if v else "0", 13, DIM).next_to(az.c2p(0, v), LEFT, 0.1) for v in (-4, 0, 4, 8)])
            after.append(dict(ax=az, c=zc, hist=zh, mline=zl, sband=zb, tk=ztk))

        x_t = T("whole session, about 6 minutes →", 16, DIM).next_to(groups[1]["ax"], DOWN, 0.12).align_to(groups[1]["ax"], LEFT)
        for gdict in groups:
            self.play(Create(gdict["ax"]), FadeIn(gdict["nm"], gdict["tk"]), Create(gdict["c"]), run_time=1.6)
        self.play(FadeIn(x_t), *[Create(gd["wmark"]) for gd in groups])
        self.say("Each channel over the whole session (our movement is in the pink box)", 2)
        self.play(*[LaggedStart(*[GrowFromEdge(b, LEFT) for b in gd["hist"]], lag_ratio=0.01) for gd in groups], run_time=1.5)
        self.play(*[AnimationGroup(Create(gd["mline"]), FadeIn(gd["sband"]), FadeIn(gd["st"])) for gd in groups])
        self.say("Their spreads differ wildly: motion in multiples of the floor, RSSI in dB", 3)
        eq = M(r"z = \frac{x - \mu}{\sigma}", 40).to_corner(UR, buff=0.3)
        self.play(Write(eq))
        self.say("Subtract the session's mean, divide by its spread", 0)
        anims = []
        for gd, az in zip(groups, after):
            anims += [Transform(gd["ax"], az["ax"]), Transform(gd["c"], az["c"]), Transform(gd["hist"], az["hist"]), Transform(gd["mline"], az["mline"]),
                      Transform(gd["sband"], az["sband"]), ReplacementTransform(gd["tk"], az["tk"])]
        self.play(*anims, run_time=2.5)
        self.say("Now both are in the same units: a band of ±1σ is the same height in every channel", 3)
        self.say("The 16 bands get the same treatment: 18 channels in all", 2.5)
        self.say("Caveat: μ and σ use the whole session, future included. That's fine offline; live needs running estimates",
                 4, ABSC)


# ---------------------------------------------------------------- 09
class C09Window(Chapter):
    NUM, TITLE, SUB = 9, "The window", "cut around the movement, stretched to 160 steps"

    def body(self):
        tg = Z["t_g"] - T0
        X = Z["X_g"]
        st, en = float(Z["start"]) - T0, float(Z["end"]) - T0
        wa, wb = float(Z["wa"]) - T0, float(Z["wb"]) - T0
        W = 11.2
        xc = 0.45
        hb = heat(X[:, :16].T, W, 1.9, VIRIDIS, smooth=False).move_to(RIGHT * xc + UP * 1.75)
        def yr(y):
            p = 0.1 * np.ptp(y)
            return [float(y.min() - p), float(y.max() + p), 1]
        am = axes([tg[0], tg[-1], 1], yr(X[:, 16]), W, 1.25).move_to(RIGHT * xc + UP * 0.05)
        ar = axes([tg[0], tg[-1], 1], yr(X[:, 17]), W, 1.25).move_to(RIGHT * xc + DOWN * 1.45)
        cm = curve(am, tg, X[:, 16], MOTC, 2.6)
        cr = curve(ar, tg, X[:, 17], RSSIC, 2.6)
        names = VGroup(T("16 bands", 17, BANDC).next_to(hb, LEFT, 0.2), T("motion", 17, MOTC).next_to(am, LEFT, 0.2),
                       T("RSSI", 17, RSSIC).next_to(ar, LEFT, 0.2))
        tk = xticks(ar, range(0, 8), "{} s", 15)
        self.play(FadeIn(hb), Create(am), Create(ar), Create(cm), Create(cr), FadeIn(names, tk), run_time=2)
        self.say("The 18 rescaled channels around our movement", 1.5)

        top, bot = hb.get_top()[1] + 0.1, ar.get_bottom()[1]

        def vline(x, color, dashed=True):
            p0, p1 = [am.c2p(x, 0)[0], bot, 0], [am.c2p(x, 0)[0], top, 0]
            return (DashedLine(p0, p1, color=color, stroke_width=2.5, dash_length=0.1) if dashed
                    else Line(p0, p1, color=color, stroke_width=3))

        ls, le = vline(st, ACC), vline(en, ACC)
        lt = VGroup(T("start", 16, ACC).next_to(ls, UP, 0.05), T("end", 16, ACC).next_to(le, UP, 0.05))
        self.play(Create(ls), Create(le), FadeIn(lt))
        self.say("The live detector marks where motion rose above, and fell back below, its threshold", 3)
        wl, wr = vline(wa, WHITE, False), vline(wb, WHITE, False)
        shade = VGroup(
            Rectangle(width=wl.get_x() - (hb.get_left()[0] - 0.05), height=top - bot, stroke_width=0,
                      fill_color=config.background_color, fill_opacity=0.75).move_to([(wl.get_x() + hb.get_left()[0] - 0.05) / 2, (top + bot) / 2, 0]),
            Rectangle(width=hb.get_right()[0] + 0.05 - wr.get_x(), height=top - bot, stroke_width=0,
                      fill_color=config.background_color, fill_opacity=0.75).move_to([(wr.get_x() + hb.get_right()[0] + 0.05) / 2, (top + bot) / 2, 0]))
        rule = M(r"[\,\text{start} - 0.5\,\text{s},\ \text{end} + 0.5\,\text{s}\,]", 30).to_corner(UR, buff=0.4)
        self.play(TransformFromCopy(ls, wl), TransformFromCopy(le, wr), FadeIn(shade), Write(rule), run_time=1.5)
        dur = wb - wa
        self.say(f"Pad 0.5 s on each side (kept between 1.5 s and 8 s): {dur:.2f} s here", 3)

        src = Z["src_t"] - T0
        tks = VGroup(*[Line(ar.c2p(x, ar.y_range[0]), ar.c2p(x, ar.y_range[0]) + DOWN * 0.15, color=WHITE, stroke_width=1.2)
                       for x in src])
        self.play(LaggedStart(*[Create(x) for x in tks], lag_ratio=0.01), FadeOut(tk), run_time=1.6)
        self.say("Resample it at 160 evenly spaced points, whatever its length", 2.5)

        Xw = Z["Xw"]
        x0, x1 = wl.get_x(), wr.get_x()
        nb = heat(Xw[:, :16].T, x1 - x0, 1.9, VIRIDIS, lo=float(np.percentile(X[:, :16], 1)),
                  hi=float(np.percentile(X[:, :16], 99)), smooth=False).move_to([(x0 + x1) / 2, hb.get_y(), 0])
        am2 = axes([0, 159, 40], list(am.y_range), x1 - x0, 1.25).move_to([(x0 + x1) / 2, am.get_y(), 0])
        ar2 = axes([0, 159, 40], list(ar.y_range), x1 - x0, 1.25).move_to([(x0 + x1) / 2, ar.get_y(), 0])
        steps = np.arange(160)
        cm2, cr2 = curve(am2, steps, Xw[:, 16], MOTC, 2.6), curve(ar2, steps, Xw[:, 17], RSSIC, 2.6)
        win = Group(nb, am2, ar2, cm2, cr2)
        self.play(FadeIn(win), FadeOut(hb, am, ar, cm, cr, shade, tks, ls, le, lt), run_time=1)
        self.play(win.animate.stretch_to_fit_width(W).move_to([xc, win.get_y(), 0]),
                  wl.animate.move_to([xc - W / 2, wl.get_y(), 0]), wr.animate.move_to([xc + W / 2, wr.get_y(), 0]),
                  run_time=2)
        stk = VGroup(*[T(str(s), 15, DIM).next_to(ar2.c2p(s, ar2.y_range[0]), DOWN, 0.12) for s in (0, 40, 80, 120, 159)])
        self.play(FadeIn(stk), FadeOut(wl, wr))
        self.say(f"{dur:.2f} s → 160 steps. A short movement is stretched more; its true length is kept as the duration", 3.5)

        n0 = 8
        fb = Rectangle(width=am2.c2p(n0, 0)[0] - am2.c2p(0, 0)[0], height=nb.height + 0.1, stroke_color=ACC, stroke_width=2.5,
                       fill_color=ACC, fill_opacity=0.15).move_to(nb).align_to(nb, LEFT)
        fb_t = T("first 8 steps", 16, ACC).next_to(fb, UP, 0.06).align_to(fb, LEFT)
        self.play(Create(fb), FadeIn(fb_t))
        self.say("The hand hasn't moved yet in the first 8 steps (0.2 s): call that the window's start", 2.5)
        rel = heat(Z["Xw_rel"][:, :16].T, nb.width, nb.height, DIVERG, sym=True, smooth=False).move_to(nb)
        eq = M(r"b(t) - \overline{b(0{:}8)}", 32, BANDC).next_to(rule, LEFT, 0.6)
        self.play(FadeOut(nb), FadeIn(rel), Write(eq), run_time=1.5)
        leg = VGroup(T("weaker", 15, DOWNC), T("than at the start", 15, DIM), T("stronger", 15, UPC)).arrange(RIGHT, buff=0.15)
        leg.next_to(rel, UP, 0.12).align_to(rel, RIGHT)
        self.play(FadeIn(leg))
        self.say("Bands: subtract their start. Only the change remains, not the room's fixed pattern", 3.5)


# ---------------------------------------------------------------- 10
class C10Change(Chapter):
    NUM, TITLE, SUB = 10, "|change|, per subcarrier", "absolute value first, then average"

    def body(self):
        dev, rel, e, signed, ez = Z["dev"], Z["rel"], Z["e"], Z["signed"], Z["ez"]
        vmax = float(np.percentile(np.abs(dev), 98))
        W, Hh = 9.4, 4.3
        img = heat(dev.T, W, Hh, DIVERG, sym=True, hi=vmax).move_to(UP * 0.35)
        lab = VGroup(T("subcarrier", 17, DIM).rotate(PI / 2).next_to(img, LEFT, 0.25),
                     T("step 0 → 159", 16, DIM).next_to(img, DOWN, 0.12))
        leg = VGroup(T("weaker", 16, DOWNC), T("than at the window start", 16, DIM), T("stronger", 16, UPC)).arrange(RIGHT, buff=0.15)
        leg.next_to(img, UP, 0.12).align_to(img, RIGHT)
        self.play(FadeIn(img), FadeIn(lab, leg))
        self.say("The same start-subtraction, now for each of the 114 subcarriers on its own", 2.5)
        self.say("At the same moment, some subcarriers get stronger while others get weaker", 3)

        s = 70
        cx = img.get_left()[0] + W * (s + 0.5) / 160
        cur = Line([cx, img.get_bottom()[1], 0], [cx, img.get_top()[1], 0], color=WHITE, stroke_width=3)
        cur_t = T(f"step {s}", 16, WHITE).next_to(cur, DOWN, 0.1)
        self.play(Create(cur), FadeIn(cur_t))
        im_small = Group(img, cur)
        self.play(im_small.animate.scale(0.42).to_corner(UL, buff=0.4).shift(DOWN * 0.55), FadeOut(lab, leg, cur_t), run_time=1.2)

        col = dev[s]
        m = float(np.abs(col).max()) * 1.1
        ax = axes([0, NSUB, 19], [-m, m, 0.1], 8.2, 4.6).move_to(RIGHT * 2.2 + DOWN * 0.35)
        b = bars(ax, col, [UPC if v >= 0 else DOWNC for v in col])
        xl = T("subcarrier", 16, DIM).next_to(ax, DOWN, 0.1)
        dl = M(r"\Delta a_k", 30, DIM).next_to(ax, LEFT, 0.25)
        self.play(Create(ax), FadeIn(xl, dl))
        self.play(LaggedStart(*[GrowFromPoint(r, ax.c2p(k + 0.5, 0)) for k, r in enumerate(b)], lag_ratio=0.008), run_time=1.6)
        nu, nd = int((col > 0).sum()), int((col < 0).sum())
        self.say(f"Step {s}: {nu} subcarriers up, {nd} down", 2)

        mean_signed = float(col.mean())
        z_line = hline(ax, mean_signed, MOTC, width=4)
        eqA = M(rf"\tfrac{{1}}{{114}}\textstyle\sum_k \Delta a_k = {abs(mean_signed):.3f}", 34, MOTC)
        eqA.next_to(im_small, DOWN, 0.5).align_to(im_small, LEFT)
        self.play(Create(z_line), Write(eqA))
        self.say("Average first: exactly 0. Every packet averages 1 (chapter 2), so rises and falls always cancel", 4)

        flipped = bars(ax, np.abs(col), ABSC)
        self.play(LaggedStart(*[Transform(r, f) for r, f in zip(b, flipped)], lag_ratio=0.005), run_time=2)
        mean_abs = float(np.abs(col).mean())
        a_line = hline(ax, mean_abs, ABSC, width=4)
        eqB = M(rf"\tfrac{{1}}{{114}}\textstyle\sum_k |\Delta a_k| = {mean_abs:.3f}", 34, ABSC).next_to(eqA, DOWN, 0.35).align_to(eqA, LEFT)
        self.play(Create(a_line), Write(eqB))
        self.say("Absolute value first: how much the channel changed survives", 3)

        # whole window: flat zero vs the 'all subcarriers' channel
        tax = axes([0, 159, 40], [-0.05, float(e[:, 8].max()) * 1.15, 0.1], 8.2, 2.0).move_to(RIGHT * 2.2 + DOWN * 1.6)
        self.play(FadeOut(b, z_line, a_line, xl, dl), ReplacementTransform(ax, tax), run_time=1)
        st = np.arange(160)
        cz = curve(tax, st, signed[:, 8], MOTC, 3.5)
        ca = curve(tax, st, e[:, 8], ABSC, 3.5)
        tl = VGroup(T("average, then |·|: nothing", 17, MOTC).next_to(tax, UP, 0.1).align_to(tax, LEFT),
                    T("|·|, then average: the 'all 114' channel", 17, ABSC).next_to(tax, UP, 0.1).align_to(tax, RIGHT))
        self.play(Create(cz), Create(ca), FadeIn(tl), run_time=2)
        self.say("Over all 160 steps", 2.5)
        self.wipe()

        # groups of neighbours
        img2 = heat(rel.T, 6.2, 4.6, MAGMA, lo=0, hi=float(np.percentile(rel, 99))).move_to(LEFT * 3.4 + DOWN * 0.15)
        gl = Z["grp_idx_len"]
        ge = np.r_[0, np.cumsum(gl)]
        seps = VGroup(*[Line(img2.get_left() + UP * (4.6 * (v / NSUB - 0.5)), img2.get_right() + UP * (4.6 * (v / NSUB - 0.5)),
                             color=WHITE, stroke_width=1.5, stroke_opacity=0.8) for v in ge[1:-1]])
        gsz = VGroup(*[T(str(n), 14, SOFT).move_to(img2.get_left() + LEFT * 0.25 + UP * (4.6 * ((ge[i] + ge[i + 1]) / 2 / NSUB - 0.5)))
                       for i, n in enumerate(gl)])
        self.play(FadeIn(img2))
        self.say("|Δa| for every subcarrier and step", 1.5)
        self.play(LaggedStart(*[Create(x) for x in seps], lag_ratio=0.08), FadeIn(gsz))
        self.say("Average in 8 groups of neighbours (15, 15, then 14 × 6), plus one over all 114", 2)

        tracks = VGroup()
        tax_list = []
        top_y, h = 2.45, 0.5
        emax = float(e.max())
        for i in range(9):
            a2 = axes([0, 159, 40], [0, emax, 0.1], 5.4, h * 0.9).move_to(RIGHT * 3.6 + UP * (top_y - i * (h + 0.06)))
            tax_list.append(a2)
            tracks.add(curve(a2, st, e[:, i], ABSC if i < 8 else UPC, 2.4))
        names = VGroup(*[T(f"g{i + 1}" if i < 8 else "all", 15, DIM).next_to(tax_list[i], LEFT, 0.15) for i in range(9)])
        anims = []
        for i in range(9):
            if i < 8:
                y0, y1 = 4.6 * (ge[i] / NSUB - 0.5), 4.6 * (ge[i + 1] / NSUB - 0.5)
                src = Rectangle(width=6.2, height=y1 - y0, stroke_width=0, fill_color=ABSC, fill_opacity=0.35).move_to(img2.get_center() + UP * (y0 + y1) / 2)
            else:
                src = Rectangle(width=6.2, height=4.6, stroke_width=0, fill_color=UPC, fill_opacity=0.25).move_to(img2)
            anims.append(Succession(FadeIn(src, run_time=0.25), AnimationGroup(ReplacementTransform(src, tracks[i]), FadeIn(names[i]), run_time=0.7)))
        self.play(LaggedStart(*anims, lag_ratio=0.45), run_time=6)
        ratios = [np.abs(dev[:, ge[i]:ge[i + 1]].mean(1)).mean() / rel[:, ge[i]:ge[i + 1]].mean(1).mean() for i in range(8)]
        self.say(f"Within a group, neighbours mostly agree: averaging first would still keep {min(ratios) * 100:.0f}–{max(ratios) * 100:.0f}% here", 3.5)
        self.say("Across all 114 it keeps nothing. The |·| matters most for the 'all' channel", 3.5)

        eq = M(r"\frac{e - \mu_e}{\sigma_e}", 34).to_corner(UR, buff=0.3)
        zmin, zmax = float(ez.min()), float(ez.max())
        new = VGroup()
        for i in range(9):
            a3 = axes([0, 159, 40], [zmin, zmax, 1], 5.4, h * 0.9).move_to(tax_list[i])
            new.add(curve(a3, st, ez[:, i], ABSC if i < 8 else UPC, 2.4))
        self.play(Transform(tracks, new), Write(eq), run_time=2)
        self.say("Last, rescale each with the mean and spread of all movement windows in this session: 9 channels", 3.5)


# ---------------------------------------------------------------- 11
class C11Package(Chapter):
    NUM, TITLE, SUB = 11, "The package", "17 channels × 160 steps, plus one number"

    def body(self):
        Xr, final, amp4 = Z["Xw_rel"], Z["final"], Z["amp4"]
        st = np.arange(160)
        W = 8.6
        h16 = heat(Xr[:, :16].T, W, 3.2, DIVERG, sym=True, smooth=False).move_to(UP * 0.4)
        seps = VGroup(*[Line(h16.get_left() + UP * (3.2 * (v / 16 - 0.5)), h16.get_right() + UP * (3.2 * (v / 16 - 0.5)),
                             color=WHITE, stroke_width=2) for v in (4, 8, 12)])
        lab = T("16 bands", 18, BANDC).next_to(h16, LEFT, 0.3)
        self.play(FadeIn(h16, lab))
        self.play(Create(seps))
        self.say("16 bands → 4: each new band averages 4 old ones", 2)
        h4 = heat(amp4.T, W, 3.2, DIVERG, hi=float(np.percentile(np.abs(Xr[:, :16]), 98)), sym=True, smooth=False).move_to(h16)
        lab4 = T("4 bands", 18, BANDC).next_to(h4, LEFT, 0.3)
        self.play(FadeOut(h16), FadeIn(h4), ReplacementTransform(lab, lab4), seps.animate.set_stroke(opacity=0.3), run_time=1.5)
        self.say("The fine band pattern is mostly the room's fingerprint, and the network memorised it", 3)
        self.say("Coarser bands (plus training with them blanked half the time) fixed that", 3)
        self.wipe()

        # min..max copies of RSSI and motion
        panels = []
        for j, (nm, c, col) in enumerate((("RSSI", 17, RSSIC), ("motion", 16, MOTC))):
            y = Xr[:, c]
            lo, hi = float(y.min()), float(y.max())
            pad = 0.25 * (hi - lo)
            ax = axes([0, 159, 40], [lo - pad, hi + pad, 1], 5.6, 2.8).move_to(LEFT * 3.4 * (1 - 2 * j) + UP * 0.3)
            cv = curve(ax, st, y, col, 3)
            lmin, lmax = hline(ax, lo, WHITE), hline(ax, hi, WHITE)
            tmin = M(r"\min", 24).next_to(lmin, RIGHT, 0.08)
            tmax = M(r"\max", 24).next_to(lmax, RIGHT, 0.08)
            ax2 = axes([0, 159, 40], [-1.5, 1.5, 1], 5.6, 2.8).move_to(ax)
            mm = (y - lo) / (hi - lo + 1e-3) * 2 - 1
            assert np.allclose(mm, final[:, 15 if c == 17 else 16], atol=1e-4)
            panels.append(dict(ax=ax, cv=cv, lmin=lmin, lmax=lmax, tmin=tmin, tmax=tmax,
                               nm=T(nm, 19, col).next_to(ax, UP, 0.12), ncv=curve(ax2, st, mm, col, 3),
                               nmin=hline(ax2, -1, WHITE), nmax=hline(ax2, 1, WHITE),
                               tm1=M("-1", 24).next_to(ax2.c2p(159, -1), RIGHT, 0.08),
                               tp1=M("+1", 24).next_to(ax2.c2p(159, 1), RIGHT, 0.08)))
        for p in panels:
            self.play(Create(p["ax"]), Create(p["cv"]), FadeIn(p["nm"]), run_time=1.2)
        self.say("RSSI and motion also get a second copy, rescaled to this window's own range", 0)
        self.play(*[AnimationGroup(Create(p["lmin"]), Create(p["lmax"]), FadeIn(p["tmin"], p["tmax"])) for p in panels])
        eq = M(r"2\,\frac{x - \min}{\max - \min} - 1", 38).move_to(DOWN * 2.35)
        self.play(Write(eq))
        self.play(*[AnimationGroup(Transform(p["cv"], p["ncv"]), Transform(p["lmin"], p["nmin"]), Transform(p["lmax"], p["nmax"]),
                                   ReplacementTransform(p["tmin"], p["tm1"]), ReplacementTransform(p["tmax"], p["tp1"]))
                    for p in panels], run_time=2)
        self.say("How deep each dip is relative to this movement, not to the session", 3)
        self.wipe()

        # assemble the 17 x 160 tensor
        groups = [("4 amplitude bands", [0, 1, 2, 3], BANDC), ("motion", [4], MOTC), ("RSSI", [5], RSSIC),
                  ("9 |change| channels", list(range(6, 15)), ABSC), ("RSSI, window range", [15], RSSIC),
                  ("motion, window range", [16], MOTC)]
        Wt, Ht = 6.4, 5.1
        rh = Ht / 17
        cx, top = -0.55, 2.75
        rows, labels = Group(), VGroup()
        for name, idx, col in groups:
            g = Group()
            for c in idx:
                r = heat(final[:, c][None, :], Wt, rh * 0.88, DIVERG, sym=True, hi=3.0)
                r.move_to([cx, top - rh * (c + 0.5), 0])
                g.add(r)
            rows.add(g)
            y0, y1 = top - rh * idx[0], top - rh * (idx[-1] + 1)
            br = Brace(Line([0, y0 - 0.03, 0], [0, y1 + 0.03, 0]), LEFT, buff=0, color=col, sharpness=1.5)
            br.move_to([cx - Wt / 2 - 0.2, (y0 + y1) / 2, 0])
            labels.add(VGroup(br, T(name, 17, col).next_to(br, LEFT, 0.1)))
        self.say("Stack everything: one row per channel", 0)
        for g, l in zip(rows, labels):
            self.play(LaggedStart(*[FadeIn(r, shift=0.4 * RIGHT) for r in g], lag_ratio=0.1), FadeIn(l), run_time=0.8)
        hb = span_brace([cx - Wt / 2, top, 0], [cx + Wt / 2, top, 0], UP, "160 steps", SOFT, 18)
        self.play(FadeIn(hb))
        self.say("17 channels × 160 steps", 2)

        d, dmu, dsd = float(Z["dur"]), float(Z["dmu"]), float(Z["dsd"])
        chip = VGroup(T("duration", 20, DURC), M(rf"{d:.2f}\,\text{{s}}", 34, DURC),
                      M(rf"\frac{{{d:.2f} - {dmu:.2f}}}{{{dsd:.2f}}} = {(d - dmu) / dsd:.2f}", 28, DURC)).arrange(DOWN, buff=0.25)
        box = SurroundingRectangle(chip, color=DURC, buff=0.25, corner_radius=0.12)
        Group(chip, box).next_to(rows, RIGHT, 0.45)
        self.play(FadeIn(box), FadeIn(chip[0], chip[1]))
        self.say("Plus one number: how long the movement lasted (end − start)", 2)
        self.play(Write(chip[2]))
        self.say("rescaled with the mean and spread of the training windows (the other 9 sessions)", 3)
        ok = T("✓  identical to what cnn_transfer.py feeds the network for this movement", 20, RSSIC).to_edge(DOWN, 0.95)
        self.play(FadeIn(ok, shift=0.1 * UP))
        self.say("This is everything the network sees: next come the convolutions and the GRU", 3.5)


SCENES = ["C01Packet", "C02Gain", "C03Stream", "C04Motion", "C05Grid", "C06Baselines", "C07Bands",
          "C08Session", "C09Window", "C10Change", "C11Package"]

if __name__ == "__main__":
    # Render every chapter (in parallel), then join them: out/input_pipeline.mp4
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", default="h", choices=list("lmhk"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--media", default=os.path.join(HERE, "out", "media"))
    a = ap.parse_args()
    me = os.path.abspath(__file__)

    def render(name):
        r = subprocess.run(["manim", f"-q{a.q}", "--media_dir", a.media, "--disable_caching", me, name],
                           capture_output=True, text=True)
        print(name, "ok" if r.returncode == 0 else "FAILED\n" + r.stderr[-3000:], flush=True)
        return r.returncode
    with ThreadPoolExecutor(a.jobs) as ex:
        codes = list(ex.map(render, SCENES))
    for name, c in zip(SCENES, codes):        # parallel jobs can race on manim's LaTeX cache: retry alone
        if c and render(name):
            sys.exit(1)
    res = {"l": "480p15", "m": "720p30", "h": "1080p60", "k": "2160p60"}[a.q]
    vids = [os.path.join(a.media, "videos", "input_pipeline", res, f"{n}.mp4") for n in SCENES]
    lst = os.path.join(a.media, "concat.txt")
    with open(lst, "w") as f:
        f.writelines(f"file '{v}'\n" for v in vids)
    out = os.path.join(HERE, "out", "input_pipeline.mp4")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out], check=True)
    print("wrote", out)
