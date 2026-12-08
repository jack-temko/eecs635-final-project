"""Overview animation: from Wi-Fi waves in the air to a gesture class.

    manim -qm docs/animation/pipeline_overview.py PipelineOverview     # 720p preview
    manim -qh docs/animation/pipeline_overview.py PipelineOverview     # 1080p

Manim Community Edition (pip install manim), not 3b1b's ManimGL. No LaTeX needed: all text is Text.

The signals shown are SYNTHETIC: shaped like a swipe + back (3 RSSI dips, one per pass of the hand
through the line of sight), not taken from a recording. The model drawn is the current best CNN
(tools/experiments/cnn_transfer.py = seg_models.make_net with pool=gru, depth=5):
  input   160 steps x 17 channels (4 amplitude bands, motion, RSSI, 9 |change| groups,
          RSSI and motion rescaled to the window) + duration (1 scalar)
  conv    k7 s2 -> 16 ch, k5 s2 -> 24, k5 s2 -> 32, k5 dil 2 -> 32, k5 dil 4 -> 32   (160->80->40->20)
  BiGRU   32 hidden per direction over the 20 steps, final states -> 64
  dense   duration -> 32;  concat 96 -> linear -> 4 classes;  3 nets averaged, fire at p >= 0.5
"""

import numpy as np
from manim import (Group, DOWN, LEFT, ORIGIN, RIGHT, UP, UL, BLUE, BLUE_B, BLUE_D, GREEN, GREEN_D, GREY,
                   GREY_B, GREY_D, ORANGE, RED, TEAL, WHITE, YELLOW, PURPLE, BLACK,
                   Arc, Arrow, Axes, Brace, Circle, Create, DashedLine, Dot, Ellipse, FadeIn,
                   FadeOut, GrowArrow, GrowFromEdge, ImageMobject, LaggedStart, Line, MoveAlongPath,
                   Rectangle, RoundedRectangle, Scene, Text, Transform, ReplacementTransform,
                   ValueTracker, VGroup, VMobject, Write, always_redraw, linear, smooth,
                   there_and_back, rate_functions)

FONT = "DejaVu Sans"
RNG = np.random.default_rng(7)

# ---------------------------------------------------------------- synthetic swipe + back
T_END = 6.0                       # seconds shown
DIPS = (2.0, 2.9, 3.8)            # hand crosses the line of sight three times
NSUB = 114


def hand_x(t):
    """Hand position along the beam (-1 = TX side, +1 = RX side) for a swipe + back."""
    return float(np.interp(t, [0, 1.6, 2.0, 2.9, 3.8, 4.2, T_END], [-0.7, -0.7, -0.7, 0.7, -0.7, -0.7, -0.7]))


def hand_in(t):
    """0 = hand down out of the gap, 1 = in the beam."""
    return float(np.interp(t, [0, 1.6, 2.0, 3.8, 4.2, T_END], [0, 0, 1, 1, 0, 0]))


def base_profile():
    k = np.arange(NSUB)
    return 1.0 + 0.35 * np.sin(k / 9.0) + 0.2 * np.cos(k / 4.3 + 1.0)


def profile(t):
    """Amplitude of each subcarrier at time t: the room's multipath pattern, bent by the hand."""
    k = np.arange(NSUB)
    h, x = hand_in(t), hand_x(t)
    bend = 0.45 * np.sin(k / 6.0 + 3.0 * x) * np.exp(-((k - 57 - 40 * x) / 35.0) ** 2)
    return base_profile() * (1 - 0.25 * h) + h * bend


def series(n=600):
    t = np.linspace(0, T_END, n)
    dips = sum(np.exp(-((t - d) / 0.13) ** 2) for d in DIPS)
    rssi = -38 - 11 * dips + RNG.normal(0, 0.5, n)
    motion = np.convolve(sum(np.exp(-((t - d) / 0.25) ** 2) for d in DIPS) + 0.15 * (t > 1.6) * (t < 4.3),
                         np.ones(15) / 15, "same") + np.abs(RNG.normal(0, 0.04, n))
    amp = np.stack([profile(ti) for ti in t], 1) + RNG.normal(0, 0.04, (NSUB, n))
    return t, rssi, motion, amp


def colormap(v):
    """values in 0..1 -> uint8 RGB with a viridis-like ramp (no matplotlib needed)."""
    stops = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], float)
    v = np.clip(v, 0, 1) * (len(stops) - 1)
    i = np.minimum(v.astype(int), len(stops) - 2)
    f = (v - i)[..., None]
    return (stops[i] * (1 - f) + stops[i + 1] * f).astype(np.uint8)


def heat_image(m, width, height):
    m = (m - m.min()) / (m.max() - m.min() + 1e-9)
    img = ImageMobject(colormap(m[::-1]))       # row 0 drawn at the top
    img.stretch_to_fit_width(width).stretch_to_fit_height(height)
    return img


def label(s, size=24, color=WHITE):
    return Text(s, font=FONT, font_size=size, color=color)


# ---------------------------------------------------------------- props
def board(name):
    pcb = RoundedRectangle(corner_radius=0.08, width=0.55, height=1.3, fill_color=GREEN_D, fill_opacity=1,
                           stroke_color=GREEN, stroke_width=2)
    chip = Rectangle(width=0.3, height=0.3, fill_color=GREY_D, fill_opacity=1, stroke_width=0).move_to(pcb)
    txt = label(name, 22).next_to(pcb, DOWN, 0.15)
    return VGroup(pcb, chip, txt)


def hand():
    palm = Ellipse(width=0.55, height=0.75, fill_color=ORANGE, fill_opacity=0.95, stroke_color=WHITE,
                   stroke_width=1.5)
    arm = RoundedRectangle(corner_radius=0.12, width=0.32, height=1.6, fill_color=ORANGE, fill_opacity=0.8,
                           stroke_width=0).next_to(palm, DOWN, -0.1)
    return VGroup(arm, palm)


class PipelineOverview(Scene):
    def construct(self):
        self.title_card()
        rig = self.waves_in_the_air()
        self.csi_per_packet(rig)
        window = self.stream_and_segment()
        tensor = self.window_to_tensor(window)
        last = self.convolutions(tensor)
        self.gru_and_head(last)

    # ---------------------------------------------------------------- 0
    def title_card(self):
        t = label("Wi-Fi gesture recognition", 46)
        s = label("from waves in the air to a gesture, in one pass", 26, GREY_B).next_to(t, DOWN)
        self.play(Write(t), FadeIn(s, shift=UP * 0.2))
        self.wait(1)
        self.play(FadeOut(t), FadeOut(s))

    def caption(self, s, old=None):
        c = label(s, 26).to_edge(DOWN, 0.35)
        if old is None:
            self.play(FadeIn(c, shift=UP * 0.2), run_time=0.6)
        else:
            self.play(ReplacementTransform(old, c), run_time=0.6)
        return c

    def heading(self, s, old=None):
        h = label(s, 32, YELLOW).to_edge(UP, 0.35)
        if old is None:
            self.play(Write(h), run_time=0.7)
        else:
            self.play(ReplacementTransform(old, h), run_time=0.6)
        return h

    # ---------------------------------------------------------------- 1. the rig and the waves
    def waves_in_the_air(self):
        head = self.heading("1. Two ESP32-S3 boards, 34 cm apart")
        tx, rx = board("TX"), board("RX")
        tx.move_to(LEFT * 3.4 + UP * 0.3)
        rx.move_to(RIGHT * 3.4 + UP * 0.3)
        ant_tx, ant_rx = tx[0].get_right(), rx[0].get_left()
        br = Brace(VGroup(Line(ant_tx, ant_rx)), UP, buff=1.0)
        dist = label("34 cm", 22).next_to(br, UP, 0.1)
        self.play(FadeIn(tx, shift=RIGHT), FadeIn(rx, shift=LEFT))
        self.play(Create(br), FadeIn(dist))

        cap = self.caption("TX broadcasts 200 small packets per second · channel 11 · 40 MHz wide")

        def pulse():
            a = Arc(radius=0.25, start_angle=-0.55, angle=1.1, arc_center=ant_tx, color=BLUE_B, stroke_width=4)
            return a.animate(rate_func=linear).scale(27, about_point=ant_tx).set_stroke(opacity=0)

        self.play(LaggedStart(*[pulse() for _ in range(6)], lag_ratio=0.25), run_time=3)

        # multipath: direct line of sight + a reflection off the table / walls
        floor = Line(LEFT * 5, RIGHT * 5, color=GREY).shift(DOWN * 2.2)
        floor_lbl = label("table / walls", 18, GREY).next_to(floor, DOWN, 0.1).to_edge(RIGHT, 1.2)
        bounce = floor.get_center()
        direct = Line(ant_tx, ant_rx, color=BLUE, stroke_width=4)
        refl = VGroup(DashedLine(ant_tx, bounce, color=TEAL), DashedLine(bounce, ant_rx, color=TEAL))
        refl2 = VGroup(DashedLine(ant_tx, UP * 2.6, color=TEAL), DashedLine(UP * 2.6, ant_rx, color=TEAL))
        cap = self.caption("The signal arrives along many paths at once (multipath)", cap)
        self.play(FadeOut(br), FadeOut(dist), Create(floor), FadeIn(floor_lbl), Create(direct))
        self.play(Create(refl), Create(refl2))

        # a hand doing swipe + back: up into the gap, to RX, back to TX, out
        hnd = hand().move_to(DOWN * 6 + LEFT * 1.6)
        tt = ValueTracker(0)
        hand_pos = lambda t: np.array([2.4 * hand_x(t), 0.3 - 6.0 * (1 - hand_in(t)), 0]) + DOWN * 0.15

        hnd.add_updater(lambda m: m.move_to(hand_pos(tt.get_value())))

        def beam_style(m):
            b = hand_in(tt.get_value())
            m.set_stroke(color=RED if b > 0.5 else BLUE, opacity=1 - 0.6 * b)

        direct.add_updater(beam_style)
        cap = self.caption("A hand in the gap blocks and bends those paths", cap)
        self.add(hnd)
        self.play(tt.animate.set_value(T_END - 1.4), run_time=4.5, rate_func=linear)
        hnd.clear_updaters()
        direct.clear_updaters()
        self.remove(hnd)
        self.play(FadeOut(VGroup(refl, refl2, floor, floor_lbl)), FadeOut(cap))
        return VGroup(head, tx, rx, direct)

    # ---------------------------------------------------------------- 2. CSI of one packet
    def csi_per_packet(self, rig):
        head, tx, rx, direct = rig
        head2 = self.heading("2. RX measures Channel State Information (CSI)", head)
        small = VGroup(tx, rx, direct)
        self.play(small.animate.scale(0.55).move_to(UP * 2.0))
        ant_tx, ant_rx = tx[0].get_right(), rx[0].get_left()

        ax = Axes(x_range=[0, NSUB, 19], y_range=[0, 2, 0.5], x_length=9, y_length=2.6, tips=False,
                  axis_config={"color": GREY}).shift(DOWN * 1.0)
        xl = label("subcarrier (114 of them across the 40 MHz channel)", 20, GREY_B).next_to(ax, DOWN, 0.15)
        yl = label("amplitude", 20, GREY_B).rotate(np.pi / 2).next_to(ax, LEFT, 0.15)
        tt = ValueTracker(0.5)

        def bars():
            p = profile(tt.get_value())
            w = ax.x_length / NSUB
            g = VGroup(*[Rectangle(width=w * 0.8, height=max(1e-3, ax.y_length * v / 2), stroke_width=0,
                                   fill_color=BLUE, fill_opacity=0.9)
                         .move_to(ax.c2p(k + 0.5, 0), aligned_edge=DOWN) for k, v in enumerate(p)])
            return g

        b = always_redraw(bars)
        pkt = Dot(ant_tx, color=YELLOW, radius=0.07)
        cap = self.caption("Every packet: how strongly each subcarrier arrived")
        self.play(MoveAlongPath(pkt, Line(ant_tx, ant_rx)), run_time=0.8)
        self.play(FadeOut(pkt), Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(b))

        hnd = hand().scale(0.55)
        mid = (ant_tx + ant_rx) / 2
        span = (ant_rx[0] - ant_tx[0]) / 2
        hnd.add_updater(lambda m: m.move_to(mid + np.array([0.9 * span * hand_x(tt.get_value()),
                                                             -0.2 - 1.6 * (1 - hand_in(tt.get_value())), 0])))
        direct.add_updater(lambda m: m.set_stroke(color=RED if hand_in(tt.get_value()) > 0.5 else BLUE))
        cap = self.caption("The pattern is the room's fingerprint; the hand reshapes it", cap)
        self.add(hnd)
        self.play(tt.animate.set_value(T_END - 1.4), run_time=5, rate_func=linear)
        hnd.clear_updaters()
        direct.clear_updaters()
        self.play(FadeOut(VGroup(hnd, ax, xl, yl, b, cap, small)))
        self.head = head2

    # ---------------------------------------------------------------- 3. stream, motion, segment
    def stream_and_segment(self):
        head = self.heading("3. 200 packets/s become a stream; motion finds the gesture", self.head)
        t, rssi, motion, amp = series()
        W, x0 = 10.0, -4.4
        heat = heat_image(amp, W, 2.0).move_to(RIGHT * (x0 + W / 2) + UP * 1.4)
        hl = label("subcarrier", 18, GREY_B).rotate(np.pi / 2).next_to(heat, LEFT, 0.1)

        def plot(y, yc, color, name):
            ax = Axes(x_range=[0, T_END, 1], y_range=[y.min() - 0.1 * np.ptp(y), y.max() + 0.1 * np.ptp(y), 1],
                      x_length=W, y_length=1.3, tips=False, axis_config={"color": GREY_D, "include_ticks": False})
            ax.move_to(RIGHT * (x0 + W / 2) + UP * yc)
            line = ax.plot_line_graph(t, y, add_vertex_dots=False, line_color=color, stroke_width=3)
            name_m = label(name, 18, color).next_to(ax, LEFT, 0.1)
            return ax, line, name_m

        mot_ax, mot_line, mot_name = plot(motion, -0.7, YELLOW, "motion")
        rs_ax, rs_line, rs_name = plot(rssi, -2.3, TEAL, "RSSI")

        cover = Rectangle(width=W + 0.1, height=6, fill_color=BLACK, fill_opacity=1, stroke_width=0)
        cover.move_to(RIGHT * (x0 + W / 2) + DOWN * 0.45)
        self.add(heat, mot_ax, rs_ax, mot_line, rs_line)
        self.add(cover)
        self.add(hl, mot_name, rs_name)
        cap = self.caption("Each column is one packet's CSI; time runs left to right")
        self.play(cover.animate(rate_func=linear).stretch_to_fit_width(0.001, about_edge=RIGHT), run_time=4)
        self.remove(cover)
        cap = self.caption("Three RSSI dips: the hand crossed the line of sight three times", cap)
        arrows = VGroup(*[Arrow(rs_ax.c2p(d, rssi.max() + 3), rs_ax.c2p(d, rssi.min() + 1), buff=0,
                                color=WHITE, stroke_width=3, max_tip_length_to_length_ratio=0.3)
                          for d in DIPS])
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.3))
        self.wait(0.6)

        thr = 0.35 * motion.max()
        on = np.where(motion > thr)[0]
        s, e = t[on[0]], t[on[-1]]
        thr_line = DashedLine(mot_ax.c2p(0, thr), mot_ax.c2p(T_END, thr), color=RED)
        cap = self.caption("Motion crosses a threshold: a movement starts and ends", cap)
        self.play(FadeOut(arrows), Create(thr_line))
        a, b = s - 0.5, e + 0.5
        top, bot = heat.get_top()[1], rs_ax.get_bottom()[1]
        win = Rectangle(width=mot_ax.c2p(b, 0)[0] - mot_ax.c2p(a, 0)[0], height=top - bot + 0.2,
                        stroke_color=RED, stroke_width=4)
        win.move_to([(mot_ax.c2p(a, 0)[0] + mot_ax.c2p(b, 0)[0]) / 2, (top + bot) / 2, 0])
        wl = label("start − 0.5 s … end + 0.5 s", 20, RED).next_to(win, UP, 0.05)
        self.play(Create(win), FadeIn(wl))
        self.wait(0.8)
        everything = VGroup(hl, mot_name, rs_name, mot_ax, rs_ax, mot_line, rs_line, thr_line, wl, cap)
        self.play(FadeOut(everything), FadeOut(heat))
        self.head = head
        return win

    # ---------------------------------------------------------------- 4. window -> 160 x 17 tensor
    def window_to_tensor(self, win):
        head = self.heading("4. The window becomes the network's input", self.head)
        groups = [("4 amplitude bands", 4, BLUE), ("motion, RSSI", 2, YELLOW),
                  ("9 |change| groups", 9, GREEN), ("motion, RSSI rescaled to the window", 2, TEAL)]
        H, Wd = 3.4, 5.0
        rows, ch = Group(), 0
        braces = VGroup()
        rh = H / 17
        for name, n, color in groups:
            grp = Group()
            for _ in range(n):
                y = np.convolve(RNG.normal(0, 1, 160), np.ones(12) / 12, "same")
                y += 1.6 * sum(np.exp(-((np.arange(160) - c) / 9) ** 2) for c in (45, 80, 115)) * RNG.uniform(.3, 1)
                strip = heat_image(y[None, :], Wd, rh * 0.9)
                strip.move_to(UP * (H / 2 - rh * (ch + 0.5)) + RIGHT * 1.0)
                grp.add(strip)
                ch += 1
            rows.add(grp)
            r = Rectangle(width=Wd, height=rh * n, stroke_width=0).move_to(grp)
            br = Brace(r, LEFT, buff=0.08)
            braces.add(VGroup(br, label(name, 17, color).next_to(br, LEFT, 0.08)))
        rows_all = rows
        steps = Brace(Rectangle(width=Wd, height=H).move_to(RIGHT * 1.0), DOWN, buff=0.1)
        steps_l = label("stretched to 160 time steps (any duration)", 20).next_to(steps, DOWN, 0.08)
        dur = label("+ duration (s)", 20, PURPLE).next_to(rows_all, RIGHT, 0.3)

        self.play(win.animate.stretch_to_fit_width(Wd).stretch_to_fit_height(H).move_to(RIGHT * 1.0))
        self.play(LaggedStart(*[FadeIn(g, shift=RIGHT * 0.2) for g in rows], lag_ratio=0.3), FadeOut(win))
        self.play(LaggedStart(*[FadeIn(b) for b in braces], lag_ratio=0.3), GrowFromEdge(steps, LEFT),
                  FadeIn(steps_l))
        self.play(FadeIn(dur, shift=LEFT * 0.2))
        cap = self.caption("17 channels × 160 steps, each rescaled to the movement itself")
        self.wait(1.2)
        self.play(FadeOut(VGroup(braces, steps, steps_l, cap)))
        self.head = head
        return Group(rows_all, dur)

    # ---------------------------------------------------------------- 5. convolutions
    def convolutions(self, tensor):
        rows, dur = tensor
        head = self.heading("5. 1D convolutions: local shapes, shorter sequence", self.head)
        U = 3.2 / 160                       # x units per time step
        V = 0.075                           # y units per channel
        spec = [(160, 17, "input"), (80, 16, "k7 /2"), (40, 24, "k5 /2"), (20, 32, "k5 /2"),
                (20, 32, "dil 2"), (20, 32, "dil 4")]
        blocks = VGroup()
        for i, (L, C, _) in enumerate(spec):
            color = BLUE if i == 0 else (GREEN if i < 4 else TEAL)
            blocks.add(Rectangle(width=L * U, height=C * V, stroke_color=color, fill_color=color,
                                 fill_opacity=0.35))
        blocks.arrange(RIGHT, buff=0.55).move_to(UP * 0.2)
        labs = VGroup(*[label(f"{L} × {C}", 17).next_to(b, DOWN, 0.12) for b, (L, C, _) in zip(blocks, spec)])
        ops = VGroup(*[label(spec[i + 1][2], 16, GREY_B).move_to((blocks[i].get_right() + blocks[i + 1].get_left()) / 2
                                                                 + UP * 1.5) for i in range(5)])
        arrows = VGroup(*[Arrow(blocks[i].get_right(), blocks[i + 1].get_left(), buff=0.05, stroke_width=3,
                                max_tip_length_to_length_ratio=0.25) for i in range(5)])
        frame = Rectangle(width=rows.width, height=rows.height, stroke_color=BLUE).move_to(rows)
        self.play(FadeOut(rows), ReplacementTransform(frame, blocks[0]), dur.animate.scale(0.9).next_to(blocks[0], UP, 1.0))
        self.play(FadeIn(labs[0]))

        # a kernel sliding over the input, writing the first conv's output
        kern = Rectangle(width=7 * U, height=blocks[0].height, stroke_color=YELLOW, stroke_width=3)
        kern.align_to(blocks[0], LEFT)
        out = blocks[1].copy().set_fill(opacity=0.0)
        self.play(FadeIn(kern), GrowArrow(arrows[0]), FadeIn(ops[0]))
        fill = Rectangle(width=0.001, height=blocks[1].height, stroke_width=0, fill_color=GREEN, fill_opacity=0.6)
        fill.align_to(blocks[1], LEFT).align_to(blocks[1], DOWN)
        self.add(out, fill)
        cap = self.caption("16 filters slide along time, each tuned to a shape (a dip, a bump, a ramp)")
        self.play(kern.animate.align_to(blocks[0], RIGHT),
                  fill.animate.stretch_to_fit_width(blocks[1].width, about_edge=LEFT), run_time=2, rate_func=linear)
        self.remove(fill, out)
        self.play(FadeIn(blocks[1]), FadeIn(labs[1]), FadeOut(kern))
        cap = self.caption("Stride 2 halves the length three times: 160 → 80 → 40 → 20", cap)
        for i in (1, 2):
            self.play(GrowArrow(arrows[i]), FadeIn(ops[i]), FadeIn(blocks[i + 1]), FadeIn(labs[i + 1]), run_time=0.7)
        cap = self.caption("Dilated layers look wider without shrinking: the whole gesture fits in view", cap)
        for i in (3, 4):
            self.play(GrowArrow(arrows[i]), FadeIn(ops[i]), FadeIn(blocks[i + 1]), FadeIn(labs[i + 1]), run_time=0.7)
        self.wait(1)
        keep = blocks[5]
        self.play(FadeOut(VGroup(blocks[:5], labs, ops, arrows, cap)))
        self.head = head
        return VGroup(keep, dur)

    # ---------------------------------------------------------------- 6. GRU + head, 7. classification
    def gru_and_head(self, last):
        block, dur = last
        head = self.heading("6. A bidirectional GRU reads the 20 steps in order", self.head)
        n = 20
        cols = VGroup(*[Rectangle(width=0.32, height=0.9, stroke_color=TEAL, fill_color=TEAL, fill_opacity=0.35)
                        for _ in range(n)]).arrange(RIGHT, buff=0.12).move_to(DOWN * 1.6)
        cols_l = label("20 steps × 32 features", 18).next_to(cols, DOWN, 0.12)
        self.play(ReplacementTransform(block, cols), FadeOut(dur), FadeIn(cols_l))

        fwd = VGroup(*[RoundedRectangle(corner_radius=0.08, width=0.32, height=0.32, stroke_color=BLUE,
                                        fill_color=BLUE_D, fill_opacity=0.8) for _ in range(n)])
        bwd = fwd.copy().set_stroke(PURPLE).set_fill(PURPLE)
        for i in range(n):
            fwd[i].next_to(cols[i], UP, 0.35)
            bwd[i].next_to(fwd[i], UP, 0.3)
        f_l = label("→ forward 32", 18, BLUE).next_to(fwd, LEFT, 0.15)
        b_l = label("← backward 32", 18, PURPLE).next_to(bwd, LEFT, 0.15)
        self.play(FadeIn(fwd), FadeIn(bwd), FadeIn(f_l), FadeIn(b_l))

        cap = self.caption("A memory carried step to step: it can count the three passes")
        fdot = Dot(fwd[0].get_center(), color=YELLOW)
        bdot = Dot(bwd[-1].get_center(), color=YELLOW)
        self.add(fdot, bdot)
        self.play(fdot.animate.move_to(fwd[-1]), bdot.animate.move_to(bwd[0]),
                  LaggedStart(*[c.animate(rate_func=there_and_back).set_fill(YELLOW, 0.8) for c in fwd],
                              lag_ratio=0.15),
                  LaggedStart(*[c.animate(rate_func=there_and_back).set_fill(YELLOW, 0.8) for c in bwd[::-1]],
                              lag_ratio=0.15),
                  run_time=3, rate_func=linear)

        # final states -> 64, plus duration -> 32, -> 96 -> 4 classes
        h64 = Rectangle(width=0.35, height=1.6, stroke_color=BLUE, fill_color=BLUE, fill_opacity=0.4)
        d32 = Rectangle(width=0.35, height=0.8, stroke_color=PURPLE, fill_color=PURPLE, fill_opacity=0.4)
        vec = VGroup(h64, d32).arrange(DOWN, buff=0).move_to(RIGHT * 5.4 + DOWN * 0.3)
        h_l = label("GRU 64", 16, BLUE).next_to(h64, UP, 0.1)
        d_l = label("duration → 32", 16, PURPLE).next_to(d32, DOWN, 0.1)
        self.play(ReplacementTransform(VGroup(fdot, bdot).copy(), h64), FadeIn(d32), FadeIn(h_l), FadeIn(d_l))
        self.wait(0.5)
        self.play(FadeOut(VGroup(cols, cols_l, fwd, bwd, f_l, b_l, fdot, bdot, cap, h_l, d_l)),
                  vec.animate.move_to(LEFT * 5.2 + DOWN * 0.3))

        # 7. classification
        head = self.heading("7. Classification: 3 networks vote", head)
        names = ["swipe", "swipe + back", "palm", "other"]
        probs = np.array([[0.10, 0.82, 0.04, 0.04], [0.05, 0.90, 0.02, 0.03], [0.14, 0.78, 0.05, 0.03]])
        avg = probs.mean(0)
        vlab = label("96", 16).next_to(vec, DOWN, 0.1)
        logits = VGroup(*[Circle(radius=0.17, stroke_color=WHITE, fill_color=GREY_D, fill_opacity=1)
                          for _ in names]).arrange(DOWN, buff=0.35).move_to(LEFT * 3.2 + DOWN * 0.3)
        lines = VGroup(*[Line(vec.get_right(), c.get_left(), stroke_width=1, stroke_opacity=0.5) for c in logits])
        sm = label("linear → softmax", 18, GREY_B).next_to(logits, UP, 0.3)
        self.play(FadeIn(vlab), Create(lines), FadeIn(logits), FadeIn(sm))

        ax = Axes(x_range=[0, 4, 1], y_range=[0, 1, 0.5], x_length=6, y_length=3.6, tips=False,
                  axis_config={"color": GREY, "include_ticks": False}).move_to(RIGHT * 2.6 + DOWN * 0.3)
        bw = 0.9

        def bars(p):
            return VGroup(*[Rectangle(width=bw, height=max(1e-3, 3.6 * v), stroke_width=0,
                                      fill_color=YELLOW if v >= 0.5 else BLUE, fill_opacity=0.9)
                            .move_to(ax.c2p(i + 0.5, 0), aligned_edge=DOWN) for i, v in enumerate(p)])

        xn = VGroup(*[label(s, 17).next_to(ax.c2p(i + 0.5, 0), DOWN, 0.15) for i, s in enumerate(names)])
        thr = DashedLine(ax.c2p(0, 0.5), ax.c2p(4, 0.5), color=RED)
        thr_l = label("fire if p ≥ 0.5", 16, RED).next_to(thr, UP, 0.08).align_to(thr, RIGHT)
        self.play(Create(ax), FadeIn(xn), Create(thr), FadeIn(thr_l))
        cur = bars(np.zeros(4))
        self.add(cur)
        net_l = label("", 18)
        for k, p in enumerate(probs):
            new_l = label(f"net {k + 1}", 20, GREY_B).next_to(ax, UP, 0.15)
            self.play(Transform(cur, bars(p)), ReplacementTransform(net_l, new_l), run_time=0.7)
            net_l = new_l
        avg_l = label("average of 3 nets", 20, YELLOW).next_to(ax, UP, 0.15)
        self.play(Transform(cur, bars(avg)), ReplacementTransform(net_l, avg_l))
        self.play(logits[1].animate.set_fill(YELLOW))

        res = label("swipe + back  →  previous track", 34, YELLOW).to_edge(DOWN, 0.35)
        self.play(Write(res))
        foot = label("3-net ensemble: 250 / 294 held-out gestures right (85%)", 18, GREY_B).next_to(res, UP, 0.15)
        self.play(FadeIn(foot))
        self.wait(2)
