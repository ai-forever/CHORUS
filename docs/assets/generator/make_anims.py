"""Анимации политик для README и поста: python3 -I make_anims.py [--theme dark|light|both] [--only a,b] [--out DIR]

Сцены router и hard_economy — новые. full_colloquium, structured, verifiable, hard — порт сцен коллеги
(manim_policies.py + routes.py, Manim CE) на anim_engine с той же геометрией, таймингом и подписями, что в текущих
docs/assets/anim_*.gif. Тёмная тема пишется в <out>/anim_<name>.gif, светлая — в <out>/light/anim_<name>.gif.
"""
import argparse
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True  # без __pycache__ рядом с ассетами
sys.path.insert(0, str(HERE))
import anim_engine as E  # noqa: E402
from anim_engine import (C, DOWN, LEFT, RIGHT, UP, Animate, Box, Count, Create, FadeIn, FadeOut, Flash,  # noqa: E402
                         GrowFromCenter, Group, Indicate, Lagged, MoveAlong, Node, P, PassingFlash, Poly,
                         ReplacementTransform, Scene, brace_right, check, circle, doc, line, route, surrounding, txt)

# Строки ru. Для старых сцен — как в текущих GIF (anim.py коллеги после замен «автор → писатель»,
# «проверяем → верифицируем»).
import json
T = json.loads((HERE / "labels.json").read_text(encoding="utf-8"))
TAU = 0.5312  # порог роутера по умолчанию (router/README.md)


def model_colors():
    return [C.BLUE, C.GREEN, C.PURPLE, C.MAROON]


def smooth_path(pts, n=48):
    """Гладкая кривая через точки (как set_points_smoothly в Manim): Catmull-Rom."""
    pts = [np.asarray(p, float) for p in pts]
    ext = [2 * pts[0] - pts[1], *pts, 2 * pts[-1] - pts[-2]]
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(pts[-1])
    return np.array(out)


def set_box(b, stroke=None, stroke_w=None, fill=None, fill_op=None):
    if stroke is not None:
        b.stroke = E.rgb(stroke)
    if stroke_w is not None:
        b.stroke_w = stroke_w
    if fill is not None:
        b.fill = E.rgb(fill)
    if fill_op is not None:
        b.fill_op = fill_op
    return b


# ---------------------------------------------------------------- Full colloquium (routes.py коллеги)

class FullColloquium:
    name = "full_colloquium"

    def construct(self, s):
        lb = T["ff_l"]
        s.title(T["ff_t"])
        clf = Node(T["clf"], lb[0], w=2.45, pos=(-5.6, 0))
        judge = Node(T["judge"], w=2.15, pos=(2.55, 0))
        writer = Node(T["writer"], w=2.15, pos=(5.65, 0))
        ys = [1.55, .52, -.52, -1.55]
        models = [Node(f'{T["m"]} {i}', w=2.3, h=.68, pos=(-2.25, y), size=20) for i, y in enumerate(ys, 1)]
        branches = Group(*[txt(k, 21, C.INK2) for k in T["branches"]]).arrange(RIGHT, buff=.7)
        branches.move_to(P(0, 2.65))
        s.add(clf, judge, writer, *models, branches)
        direct = route(clf.top(), P(-5.6, 2.10), P(5.65, 2.10), writer.top())
        feed = [route(clf.right(), P(-3.75, 0), P(-3.75, y), m.left()) for m, y in zip(models, ys)]
        inbox = [Node(str(i + 1), w=.57, h=.47, pos=(.37, y), size=19) for i, y in enumerate(ys)]
        arrivals = [route(m.right(), n.left()) for m, n in zip(models, inbox)]
        reviews = [route(n.right(), judge.left() + UP * ((1.5 - i) * .18)) for i, n in enumerate(inbox)]
        onward = route(judge.right(), writer.left())
        for idx, name in enumerate(T["branches"]):
            s.play(*[Animate(lab, lambda m, c=(C.YELLOW if i == idx else C.MUTED): m.set_color(c))
                     for i, lab in enumerate(branches)], clf.on(C.BLUE), *s.cap(name + "  ·  " + lb[1 + idx]),
                   run_time=.55)
            if idx == 0:
                s.play(Create(direct), run_time=.55)
                s.send([direct], C.TEAL, run_time=.85, extra=[writer.on(C.TEAL)])
                s.wait(1.25)
                s.play(FadeOut(direct), writer.off(), clf.off(), run_time=.4)
                continue
            s.play(*[Create(r) for r in feed], run_time=.4)
            s.send(feed, C.BLUE, extra=[m.on(c) for m, c in zip(models, model_colors())])
            s.play(*[Create(r) for r in arrivals], run_time=.4)
            s.send(arrivals, C.TEAL, extra=[FadeIn(n) for n in inbox])
            s.play(*s.cap(lb[4]), judge.on(C.GOLD), *[Create(r) for r in reviews], run_time=.55)
            for n, r, c in zip(inbox, reviews, model_colors()):
                s.send([r], c, run_time=.34, extra=[n.on(c)])
            s.wait(.85)
            s.play(*s.cap(lb[5]), Create(onward), run_time=.5)
            s.send([onward], C.GOLD, extra=[writer.on(C.TEAL)])
            s.wait(1.2)
            if idx == 1:
                s.play(*[FadeOut(x) for x in [*feed, *arrivals, *reviews, *inbox, onward]],
                       *[m.off() for m in [*models, clf, judge, writer]], run_time=.5)
                for n in inbox:
                    set_box(n.box, C.EDGE, 2.5, C.CARD, 1.0)
        s.outro()


# ---------------------------------------------------------------- Structured

class Structured:
    name = "structured"

    def construct(self, s):
        s.title(T["st_t"])
        req = Node(T["req"], w=1.25, h=0.8, pos=(-6.05, 0))
        panel_selector = Node(T["panel_selector"], T["panel_selector_s"], w=2.3, h=1.15, pos=(-3.75, 0))
        head = txt(T["rank"] + " · " + T["general"], 20, C.INK2, bold=True).move_to(P(0.1, 2.35))
        gen = [0.80, 0.72, 0.64, 0.55]
        math_ = [0.82, 0.38, 0.95, 0.60]
        ys = [1.45, 0.5, -0.45, -1.4]
        rows = []
        for i, n in enumerate("ABCD"):
            node = Node(f'{T["m"]} {n}', w=1.7, h=0.66, pos=(-0.85, ys[i]), size=21)
            bar = Box(1.8 * gen[i], 0.3, 0.0, stroke_w=0, fill=model_colors()[i], fill_op=0.85)
            bar.move_to(P(0.2, ys[i]), aligned_edge=LEFT)
            rows.append(Group(node, bar))
        judge = Node(T["judge"], T["judge_s"], w=1.95, h=1.1, pos=(4.15, 1.0))
        writer = Node(T["writer"], T["writer_s"], w=1.95, h=1.1, pos=(4.15, -1.05))
        ans = Node(T["ans"], w=1.1, h=0.8, pos=(6.35, -1.05))
        r_rr = route(req.right(), panel_selector.left())
        r_rt = route(panel_selector.right(), P(-2.15, 0), P(-2.15, 2.35), P(head.left()[0] - 0.12, 2.35), dashed=True)
        r_jw = route(judge.bottom(), writer.top())
        r_wa = route(writer.right(), ans.left())
        s.play(Lagged(FadeIn(req, scale=0.9), FadeIn(panel_selector, scale=0.9), FadeIn(head),
                      *[FadeIn(r, shift=RIGHT * 0.2) for r in rows], FadeIn(judge, scale=0.9),
                      FadeIn(writer, scale=0.9), FadeIn(ans, scale=0.9), lag_ratio=0.08), run_time=1.6)
        s.play(*[Create(r) for r in (r_rr, r_rt, r_jw, r_wa)], run_time=0.8)

        # 1. маршрутизатор решает только домен
        s.play(*s.cap(T["st_c1"]), req.on(C.BLUE), run_time=0.6)
        s.send([r_rr], C.BLUE, extra=[req.off()])
        s.play(panel_selector.on(C.BLUE), run_time=0.4)
        tl = txt(T["dom"], 18, C.YELLOW, bold=True)
        tb = Box(tl.width + 0.3, 0.42, 0.12, stroke=C.YELLOW, stroke_w=2.5, fill=C.BG, fill_op=1)
        tl.move_to(tb)
        tag = Group(tb, tl).next_to(panel_selector, DOWN, 0.3)
        s.play(GrowFromCenter(tag), run_time=0.6)

        # 2. рейтинг домена, топ-k
        s.play(*s.cap(T["st_c2"]), run_time=0.6)
        s.send([r_rt], C.YELLOW, extra=[panel_selector.off()])
        head2 = txt(T["rank"] + " · " + T["math"], 20, C.YELLOW, bold=True).move_to(head.left(), aligned_edge=LEFT)
        s.play(ReplacementTransform(head, head2), Animate(tag, lambda m: (m.scale_by(0.9), m.set_opacity(0.6))),
               run_time=0.6)
        s.play(*[Animate(r[1], lambda b, w=1.8 * math_[i]: (setattr(b, "w", w), b.move_to(P(0.2, b.pos[1]), LEFT)))
                 for i, r in enumerate(rows)], run_time=1.0)
        order = sorted(range(4), key=lambda i: -math_[i])
        s.play(*[Animate(rows[i], lambda m, y=ys[k]: m.move_to(P(m.center()[0], y))) for k, i in enumerate(order)],
               run_time=1.1)
        top = [rows[i] for i in order[:2]]
        brace = brace_right(Group(*top), buff=0.12, color=C.YELLOW)
        btxt = txt(T["top_k"], 18, C.YELLOW, bold=True).next_to(brace, RIGHT, 0.1)
        s.play(GrowFromCenter(brace), FadeIn(btxt), *[r[0].on(model_colors()[order[k]]) for k, r in enumerate(top)],
               run_time=0.7)

        # 3. остальные не вызываются
        s.play(*s.cap(T["st_c3"]), *[Animate(rows[i], lambda m: m.set_opacity(0.22)) for i in order[2:]],
               run_time=0.9)

        # 4. судья и писатель
        s.play(*s.cap(T["st_c4"]), FadeOut(btxt), FadeOut(brace), run_time=0.6)
        r_tj = [route(P(2.45, r.center()[1]), P(2.75, r.center()[1]), P(2.75, 1.0), judge.left()) for r in top]
        stubs = [line(r[1].right(), P(2.45, r.center()[1])) for r in top]
        s.play(*[Create(x) for x in stubs], *[Create(r) for r in r_tj], run_time=0.5)
        docs = [doc(model_colors()[order[k]]).move_to(P(2.3, r.center()[1] + 0.38)) for k, r in enumerate(top)]
        s.play(*[GrowFromCenter(d) for d in docs], run_time=0.5)
        s.send(r_tj, C.BLUE, extra=[*[Animate(d, lambda m, k=k: m.move_to(judge.top() + UP * 0.4 + RIGHT * (k - 0.5)
                                                                           * 0.45)) for k, d in enumerate(docs)],
                                    *[r[0].off() for r in top], judge.on(C.GOLD)])
        review = doc(C.GOLD, 0.44, 0.56).move_to(judge.top() + UP * 0.4)
        s.play(ReplacementTransform(docs[0], review), FadeOut(docs[1]), run_time=0.6)
        s.send([r_jw], C.GOLD, extra=[Animate(review, lambda m: m.move_to(writer.left() + LEFT * 0.4)), judge.off(),
                                      writer.on(C.TEAL)])
        final = doc(C.YELLOW, 0.44, 0.56).move_to(writer.left() + LEFT * 0.4)
        s.play(ReplacementTransform(review, final), run_time=0.5)
        s.send([r_wa], C.TEAL, extra=[Animate(final, lambda m: m.move_to(ans.top() + UP * 0.45)), writer.off(),
                                      ans.on(C.YELLOW)])
        s.play(Flash(ans.box, color=C.YELLOW, line_length=0.3, num_lines=12, flash_radius=0.75), run_time=0.8)
        s.outro()


# ---------------------------------------------------------------- Verifiable

class Verifiable:
    name = "verifiable"

    def construct(self, s):
        s.title(T["vr_t"])
        req = Node(T["req"], w=1.05, h=0.75, pos=(-6.35, 0), size=20)
        panel_selector = Node(T["vr_panel_selector"], T["vr_panel_selector_s"], w=2.25, h=1.15, pos=(-4.4, 0), size=22, sub_size=15)
        L = [2.15, 0.0, -2.15]
        lane_lbl = [txt(T[k], 17, C.MUTED, bold=True).move_to(P(-2.75, y + 0.5), aligned_edge=LEFT)
                    for k, y in zip(("lane1", "lane2", "lane3"), L)]
        e1 = Node(T["expert"], w=1.6, h=0.7, pos=(-1.25, L[0]), size=21)
        a1 = Node(T["ans"], w=1.1, h=0.7, pos=(6.3, L[0]), size=21)
        e2 = Node(T["expert"], w=1.6, h=0.7, pos=(-1.25, L[1]), size=21)
        cr = Node(T["critic"], T["critic_s"], w=2.3, h=0.95, pos=(3.35, L[1] + 0.95), size=21, sub_size=15)
        a2 = Node(T["ans"], w=1.1, h=0.7, pos=(6.3, L[1]), size=21)
        back = Group(*[Box(1.6, 0.7, 0.14, stroke_w=2).shift(P(0.09 * k, 0.09 * k)) for k in (2, 1)])
        e3n = Node(T["experts"], w=1.6, h=0.7, pos=(0, 0), size=19)
        e3 = Group(back, e3n).move_to(P(-1.25, L[2]))
        jd = Node(T["judge"], w=1.45, h=0.7, pos=(1.55, L[2]), size=21)
        wr = Node(T["writer"], w=1.45, h=0.7, pos=(3.85, L[2]), size=21)
        a3 = Node(T["ans"], w=1.1, h=0.7, pos=(6.3, L[2]), size=21)
        r_rr = route(req.right(), panel_selector.left())
        fork = -2.95
        r_l = [route(panel_selector.right(), P(fork, 0), P(fork, L[0]), e1.left()), route(panel_selector.right(), e2.left()),
               route(panel_selector.right(), P(fork, 0), P(fork, L[2]), e3n.left())]
        r_1 = route(e1.right(), a1.left())
        r_2 = route(e2.right(), a2.left())
        r_2c = route(P(cr.box.center()[0], L[1] + 0.06), cr.bottom(), dashed=True, color=C.GOLD)
        r_3 = [route(e3n.right(), jd.left()), route(jd.right(), wr.left()), route(wr.right(), a3.left())]
        asis = txt(T["asis"], 15, C.TEAL).move_to(P(3.35, L[1] - 0.32))
        allm = [req, panel_selector, *lane_lbl, e1, a1, e2, cr, a2, e3, jd, wr, a3]
        s.play(Lagged(*[FadeIn(m, scale=0.92) for m in allm], lag_ratio=0.05), run_time=1.6)
        s.play(*[Create(r) for r in (r_rr, *r_l, r_1, r_2, *r_3)], run_time=0.9)

        def enter(color):
            s.play(req.on(color), run_time=0.3)
            s.send([r_rr], color, run_time=0.6, extra=[req.off()])
            s.play(panel_selector.on(color), run_time=0.3)

        def flash(node):
            return Flash(node.box, color=C.YELLOW, line_length=0.2, flash_radius=0.6)

        # тривиальный
        s.play(*s.cap(T["vr_c1"]), run_time=0.6)
        enter(C.BLUE)
        s.play(Animate(lane_lbl[0], lambda m: m.set_color(C.YELLOW)), run_time=0.3)
        s.send([r_l[0]], C.BLUE, extra=[panel_selector.off()])
        s.play(e1.on(C.BLUE), run_time=0.4)
        d = doc(C.BLUE).move_to(e1.right() + RIGHT * 0.35)
        s.play(GrowFromCenter(d), run_time=0.4)
        s.send([r_1], C.BLUE, run_time=1.2, extra=[Animate(d, lambda m: m.move_to(a1.top() + UP * 0.35)), e1.off()])
        s.play(a1.on(C.YELLOW), flash(a1), run_time=0.6)
        s.play(a1.off(), Animate(lane_lbl[0], lambda m: m.set_color(C.MUTED)), FadeOut(d), run_time=0.4)

        # верифицируемый
        s.play(*s.cap(T["vr_c2"]), run_time=0.6)
        enter(C.GREEN)
        s.play(Animate(lane_lbl[1], lambda m: m.set_color(C.YELLOW)), run_time=0.3)
        s.send([r_l[1]], C.GREEN, extra=[panel_selector.off()])
        s.play(e2.on(C.GREEN), run_time=0.4)
        d = doc(C.GREEN).move_to(e2.right() + RIGHT * 0.35)
        s.play(GrowFromCenter(d), run_time=0.4)
        s.play(Animate(d, lambda m: m.move_to(P(cr.box.center()[0], L[1]))), e2.off(), run_time=0.9)
        s.play(Create(r_2c), cr.on(C.GOLD), run_time=0.5)
        lens = circle(0.32, C.GOLD, 4).move_to(d)
        s.play(Create(lens), run_time=0.4)
        s.play(Animate(lens, lambda m: m.shift(RIGHT * 0.12), rate=lambda x: math.sin(2 * math.pi * x)),
               run_time=0.6)
        ok = Group(check(C.GREEN, 0.9), txt(T["no_err"], 15, C.GREEN)).arrange(RIGHT, buff=0.1)
        ok.next_to(cr, RIGHT, 0.15)
        s.play(FadeIn(ok, scale=0.6), FadeOut(lens), run_time=0.5)
        s.play(FadeIn(asis), run_time=0.4)
        s.play(Animate(d, lambda m: m.move_to(a2.top() + UP * 0.35)), cr.off(), FadeOut(r_2c), run_time=1.0)
        s.play(a2.on(C.YELLOW), flash(a2), run_time=0.6)
        s.play(a2.off(), Animate(lane_lbl[1], lambda m: m.set_color(C.MUTED)), FadeOut(d), FadeOut(ok), FadeOut(asis),
               run_time=0.4)

        # неверифицируемый
        s.play(*s.cap(T["vr_c3"]), run_time=0.6)
        enter(C.PURPLE)
        s.play(Animate(lane_lbl[2], lambda m: m.set_color(C.YELLOW)), run_time=0.3)
        s.send([r_l[2]], C.PURPLE, extra=[panel_selector.off()])
        s.play(e3n.on(C.PURPLE), *[Animate(b, lambda m: set_box(m, C.PURPLE, 3)) for b in back], run_time=0.4)
        s.send([r_3[0]], C.PURPLE, run_time=0.6, extra=[e3n.off(), *[Animate(b, lambda m: set_box(m, C.EDGE, 2))
                                                                     for b in back], jd.on(C.GOLD)])
        s.send([r_3[1]], C.GOLD, run_time=0.6, extra=[jd.off(), wr.on(C.TEAL)])
        s.send([r_3[2]], C.TEAL, run_time=0.6, extra=[wr.off(), a3.on(C.YELLOW)])
        s.play(flash(a3), run_time=0.6)
        s.play(a3.off(), Animate(lane_lbl[2], lambda m: m.set_color(C.MUTED)), run_time=0.4)
        s.outro()


# ---------------------------------------------------------------- Hard и Hard economy

class HardBase:
    """Общая разметка Hard (геометрия — из manim_policies.py с правками коллеги от 20.11)."""

    def layout(self, s, title):
        s.title(title)
        self.s = s
        self.agent = Node(T["agent"], T["agent_s"], w=2.45, h=1.25, pos=(-5.45, 0.2), size=22, sub_size=15)
        ys = [1.55, 0.2, -1.15]
        self.models = [Node(f'{T["m"]} {"ABC"[i]}', w=1.75, h=0.7, pos=(-2.2, y), size=21) for i, y in enumerate(ys)]
        self.plabel = txt(T["panel"] + " · " + T["panel_s"], 16, C.MUTED, bold=True).next_to(self.models[0], UP, 0.22)
        self.judge = Node(T["hjudge"], T["hjudge_s"], w=2.0, h=1.05, pos=(2.6, -0.5), size=22, sub_size=15)
        self.env = Node(T["env"], T["env_s"], w=2.1, h=1.05, pos=(5.75, 0.2), size=22, sub_size=15)
        agent, env, judge = self.agent, self.env, self.judge
        self.r_am = [route(agent.right(), P(-3.75, 0.2), P(-3.75, y), self.models[i].left()) for i, y in enumerate(ys)]
        self.loop = route(env.bottom(), P(5.75, -2.65), P(-5.45, -2.65), agent.bottom())
        self.r_pj = route(P(0.8, 1.55), P(1.05, 1.55), P(1.05, -0.5), judge.left())
        self.bus = Group(*[line(P(0.8, y), P(1.05, y)) for y in (0.2, -1.15)], line(P(1.05, -0.5), P(1.05, -1.15)))
        self.r_je = route(judge.right(), P(4.3, -0.5), P(4.3, 0.2), env.left())
        ex = env.left()[0] + 0.3
        self.bypass = route(P(1.05, 0.75), P(4.0, 0.75), P(4.0, 0.45), P(ex, 0.45), P(ex, env.top()[1]),
                            dashed=True, color=C.GREEN)
        s.play(Lagged(FadeIn(agent, scale=0.9), *[FadeIn(m, scale=0.9) for m in self.models], FadeIn(self.plabel),
                      FadeIn(judge, scale=0.9), FadeIn(env, scale=0.9), lag_ratio=0.08), run_time=1.4)
        s.play(*[Create(r) for r in (*self.r_am, self.loop, self.r_pj, self.r_je, self.bus)], run_time=0.8)
        self.steps = []

    def tick(self, color=None):
        bar = Box(0.5, 0.14, 0.05, stroke_w=0, fill=color or C.TEAL, fill_op=0.9)
        bar.move_to(self.agent.top() + UP * 0.25 + RIGHT * (-0.6 + 0.6 * len(self.steps)))
        self.steps.append(bar)
        return GrowFromCenter(bar)

    def propose(self, calls, color):
        s = self.s
        s.play(self.agent.on(C.BLUE), run_time=0.3)
        s.send(self.r_am, C.BLUE, extra=[self.agent.off()])
        s.play(*[m.on(model_colors()[i]) for i, m in enumerate(self.models)], run_time=0.4)
        props = [txt(c, 20, color, mono=True).next_to(self.models[i], RIGHT, 0.35) for i, c in enumerate(calls)]
        s.play(Lagged(*[FadeIn(p, shift=RIGHT * 0.2) for p in props], lag_ratio=0.2), *[m.off() for m in self.models],
               run_time=0.8)
        return props

    def run_env(self, call, tick_color=None):
        s, env, agent = self.s, self.env, self.agent
        s.play(env.on(C.TEAL), run_time=0.4)
        res = doc(C.TEAL).move_to(env.bottom() + DOWN * 0.35)
        s.play(ReplacementTransform(call, res), run_time=0.5)
        s.send([self.loop], C.TEAL, run_time=1.4,
               extra=[Animate(res, lambda m: m.move_to(agent.bottom() + DOWN * 0.35)), env.off()])
        s.play(FadeOut(res, scale=0.5), agent.on(C.TEAL), self.tick(tick_color), run_time=0.5)
        s.play(agent.off(), run_time=0.3)

    def agree_step(self, note_text, on_merge=None, merge_y=0.75):
        """Шаг, где все модели предлагают один и тот же вызов: он идёт в среду в обход судьи.
        merge_y — где сливаются три предложения (в Hard коллеги 0.75 — прямо на линии обхода)."""
        s = self.s
        props = self.propose(["write_file()"] * 3, C.BLUE)
        note = txt(note_text, 18, C.GREEN, bold=True).move_to(P(2.6, 1.55))
        merged = txt("write_file()", 20, C.BLUE, mono=True)
        s.play(*[Animate(p, lambda m: m.move_to(P(2.6, merge_y))) for p in props], FadeIn(note), run_time=0.8)
        s.remove(*props)
        merged.move_to(P(2.6, merge_y))
        s.add(merged)
        if on_merge:
            on_merge()
        s.play(Create(self.bypass), run_time=0.5)
        arc = smooth_path([P(2.6, merge_y), P(4.0, merge_y + 0.5), self.env.top() + UP * 0.25])
        s.play(MoveAlong(merged, arc), PassingFlash(self.bypass.path, C.GREEN, 6, 0.6), run_time=0.9)
        self.run_env(merged)
        s.play(FadeOut(note), FadeOut(self.bypass), run_time=0.3)

    def disagree_step(self, tick_color=None):
        s, judge = self.s, self.judge
        props = self.propose(["write_file()", "run_tests()", "answer()"], C.GOLD)
        note = txt(T["disagree"], 18, C.GOLD, bold=True).move_to(P(2.6, 1.55))
        s.play(FadeIn(note), *[Indicate(p, color=C.RED, scale_factor=1.1) for p in props], run_time=0.7)
        slots = [judge.top() + UP * (0.35 + 0.42 * k) for k in (2, 1, 0)]
        s.send([self.r_pj], C.GOLD, extra=[*[Animate(p, lambda m, q=slots[i]: (m.move_to(q), m.scale_by(0.85)))
                                             for i, p in enumerate(props)], judge.on(C.GOLD), FadeOut(note)])
        pick = props[1]
        box = surrounding(pick, C.YELLOW, buff=0.08, r=0.06)
        s.play(Create(box), Animate(props[0], lambda m: m.set_opacity(0.25)),
               Animate(props[2], lambda m: m.set_opacity(0.25)), run_time=0.6)
        s.play(FadeOut(props[0]), FadeOut(props[2]), FadeOut(box), Animate(pick, lambda m: m.set_color(C.YELLOW)),
               run_time=0.4)
        s.send([self.r_je], C.GOLD, extra=[Animate(pick, lambda m: m.move_to(self.env.top() + UP * 0.3)), judge.off()])
        s.play(*s.cap(T["hd_c3"]), run_time=0.5)
        self.run_env(pick, tick_color)


class Hard(HardBase):
    name = "hard"

    def construct(self, s):
        self.layout(s, T["hd_t"])
        s.play(*s.cap(T["hd_c1"]), run_time=0.6)
        self.agree_step(T["agree"])
        s.play(*s.cap(T["hd_c2"]), run_time=0.6)
        self.disagree_step()
        s.outro()


class HardEconomy(HardBase):
    """Как Hard, но на шаге, где модели согласны, судья гаснет и зачёркнут, его выход тоже гаснет.
    Полоски шагов над состоянием агента: бирюзовая — шаг без судьи, золотая — с судьёй."""
    name = "hard_economy"

    def construct(self, s):
        self.layout(s, T["he_t"])
        judge = self.judge
        b = judge.box.bbox()
        strike = Poly([P(b[0] + 0.1, b[1] + 0.1), P(b[2] - 0.1, b[3] - 0.1)], C.INK2, 4)
        skip = txt(T["he_skip"], 17, C.INK2, bold=True).next_to(judge.box, DOWN, 0.2)

        def dim():
            s.play(Animate(judge, lambda m: m.set_opacity(0.35)), Animate(self.r_je, lambda m: m.set_opacity(0.3)),
                   Create(strike), FadeIn(skip, shift=UP * 0.1), run_time=0.7)

        # шаг 1: согласие — судья не нужен, вызов идёт в среду напрямую
        s.play(*s.cap(T["hd_c1"]), run_time=0.6)
        self.agree_step(T["he_agree"], on_merge=dim, merge_y=1.03)
        # шаг 2: расхождение — судья снова в деле
        s.play(*s.cap(T["hd_c2"]), FadeOut(strike), FadeOut(skip), Animate(judge, lambda m: m.set_opacity(1.0)),
               Animate(self.r_je, lambda m: m.set_opacity(1.0)), run_time=0.6)
        self.disagree_step(tick_color=C.GOLD)
        s.play(*s.cap(T["he_c3"]), run_time=0.6)
        s.wait(0.6)
        s.outro()


# ---------------------------------------------------------------- роутер lite / hard

class Router:
    name = "router"

    def construct(self, s):
        s.title(T["rt_t"])
        # карточка задачи: рамка отдельно от текста, чтобы текст можно было сменить
        tb = Box(2.9, 1.6, 0.14, pos=(-5.3, 0))
        task = Group(tb)
        task.box = tb
        head, body = self.task_text(1, T["task1"], tb)
        # роутер со шкалой p и порогом τ
        rb = Box(3.4, 2.5, 0.14, pos=(-1.0, 0))
        rl = txt(T["rt_router"], 22, C.INK, bold=True).move_to(P(-1.0, 0.86))
        plbl = txt(T["p_lbl"], 15, C.INK2).move_to(P(-1.0, 0.43))
        pval = txt("0.00", 26, C.YELLOW, bold=True).move_to(P(-1.0, 0.0))
        x0, L, yg = -2.4, 2.8, -0.5
        track = Box(L, 0.14, 0.05, stroke_w=0, fill=C.EDGE, fill_op=0.45, pos=(x0 + L / 2, yg))
        fill = Box(0.001, 0.14, 0.05, stroke_w=0, fill=C.BLUE, fill_op=1, pos=(x0, yg))
        xt = x0 + TAU * L
        tick = Poly([P(xt, yg - 0.2), P(xt, yg + 0.2)], C.INK2, 3)
        tau = txt(T["tau"], 15, C.MUTED).move_to(P(xt, yg - 0.42))
        router = Group(rb, rl, plbl, pval, track, tick, tau)
        router.box = rb
        # получатели
        lite = Node(T["lite"], T["lite_s"], w=3.0, h=1.1, pos=(4.55, 1.5), size=22, sub_size=16)
        hb = Box(3.0, 1.35, 0.14, pos=(4.55, -1.5))
        h1, h2 = txt(T["hard1"], 21, C.INK, bold=True), txt(T["hard2"], 21, C.INK, bold=True)
        h3 = txt(T["hard_s"], 16, C.INK2)
        Group(h1, h2, h3).arrange(DOWN, buff=0.09).move_to(hb)
        hard = Group(hb, h1, h2, h3)
        hard.box = hb
        fx = 1.45
        r_tr = route(tb.right(), rb.left())
        r_lite = route(rb.right(), P(fx, 0), P(fx, 1.5), lite.left())
        r_hard = route(rb.right(), P(fx, 0), P(fx, -1.5), hb.left())

        s.play(Lagged(FadeIn(Group(tb, head, body), scale=0.9), FadeIn(router, scale=0.9), FadeIn(lite, scale=0.9),
                      FadeIn(hard, scale=0.9), lag_ratio=0.12), run_time=1.4)
        s.play(*[Create(r) for r in (r_tr, r_lite, r_hard)], run_time=0.8)
        s.add(fill)

        def score(p, color, tag_text, tag_y, target):
            s.play(Node.on(task, C.BLUE), run_time=0.4)
            s.send([r_tr], C.BLUE, extra=[Node.off(task)])
            s.play(Node.on(router, C.BLUE), run_time=0.4)
            s.play(Count(pval, 0.0, p), Animate(fill, lambda m: (setattr(m, "w", max(p * L, 0.001)),
                                                                   m.move_to(P(x0 + p * L / 2, yg)))), run_time=1.2)
            tag = txt(tag_text, 18, color, bold=True).move_to(P((fx + target.box.left()[0]) / 2, tag_y))
            s.play(Animate(fill, lambda m: setattr(m, "fill", E.rgb(color))), Indicate(tick, color=color),
                   Animate(pval, lambda m: m.set_color(color)), FadeIn(tag, shift=UP * 0.1), run_time=0.7)
            return tag

        def deliver(color, route_out, out_node):
            s.send([route_out], color, extra=[Node.off(router)])
            s.play(Node.on(out_node, color), run_time=0.4)
            d = doc(color).move_to(out_node.box.right() + RIGHT * 0.38)
            s.play(GrowFromCenter(d), run_time=0.5)
            s.play(Flash(d, color=color, line_length=0.2, num_lines=12, flash_radius=0.45), run_time=0.6)
            return d

        # задача 1: лёгкая → lite
        s.play(*s.cap(T["rt_c1"]), run_time=0.6)
        tag = score(0.91, C.GREEN, T["ok_lite"], 1.82, lite)
        s.play(*s.cap(T["rt_c2"]), run_time=0.6)
        d = deliver(C.GREEN, r_lite, lite)
        s.wait(0.8)
        # смена задачи
        head2, body2 = self.task_text(2, T["task2"], tb)
        s.play(FadeOut(d), FadeOut(tag), Node.off(lite), FadeOut(head, shift=UP * 0.2), FadeOut(body, shift=UP * 0.2),
               FadeIn(head2, shift=UP * 0.2), FadeIn(body2, shift=UP * 0.2),
               Animate(pval, lambda m: m.set_color(C.YELLOW)), Count(pval, 0.91, 0.0),
               Animate(fill, lambda m: (setattr(m, "w", 0.001), setattr(m, "fill", E.rgb(C.BLUE)),
                                        m.move_to(P(x0, yg)))), run_time=0.9)
        # задача 2: трудная → hard
        s.play(*s.cap(T["rt_c3"]), run_time=0.6)
        score(0.22, C.GOLD, T["ok_hard"], -1.85, hard)
        deliver(C.GOLD, r_hard, hard)
        s.play(*s.cap(T["rt_c4"]), run_time=0.6)
        s.outro()

    @staticmethod
    def task_text(k, lines, box):
        head = txt(f'{T["task"]} {k}', 20, C.INK, bold=True)
        body = Group(*[txt(l, 16, C.INK2, max_w=box.w - 0.3) for l in lines]).arrange(DOWN, buff=0.1)
        Group(head, body).arrange(DOWN, buff=0.16).move_to(box)
        return head, body


SCENES = {c.name: c for c in (Router, HardEconomy, FullColloquium, Structured, Verifiable, Hard)}


def render(args):
    name, theme, out = args
    E.use_theme(theme)
    t0 = time.time()
    s = Scene()
    SCENES[name]().construct(s)
    out = Path(out) / ("light" if theme == "light" else "")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"anim_{name}.gif"
    size = E.write_gif(s.frames, path)
    for colors in (48, 32):  # лимит README/поста — 4 МБ
        if size <= 4_000_000:
            break
        size = E.write_gif(s.frames, path, colors)
    return f"{path} {len(s.frames)} frames {len(s.frames) / E.FPS:.1f}s {size / 1e6:.2f} MB {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--theme", default="both", choices=["dark", "light", "both"])
    ap.add_argument("--only", default=None, help="через запятую; по умолчанию все шесть")
    ap.add_argument("--out", default=str(HERE.parent))
    ap.add_argument("-j", type=int, default=2)
    a = ap.parse_args()
    themes = ["dark", "light"] if a.theme == "both" else [a.theme]
    # тёмные версии старых сцен рисуем тоже: в docs/assets репозитория подписи кроссфейдятся, у нас — последовательно
    names = a.only.split(",") if a.only else list(SCENES)
    jobs = [(n, th, a.out) for n in names for th in themes]
    print("fonts:", E.FONT_PATHS, flush=True)
    with Pool(min(a.j, len(jobs))) as pool:
        for line_ in pool.imap_unordered(render, jobs):
            print(line_, flush=True)


if __name__ == "__main__":
    main()
