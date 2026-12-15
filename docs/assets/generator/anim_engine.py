"""Мини-движок анимаций в духе Manim (3Blue1Brown) на PIL + ffmpeg.

Повторяет визуальный язык docs/assets/anim_*.gif: коллега рендерил их в Manim скриптом manim_policies.py
(Manim на этой машине не установлен, поэтому здесь его небольшое подмножество). Всё в единицах Manim:
кадр 14.22 × 8, центр в нуле, y вверх; размеры шрифтов и толщины линий — как аргументы Manim; play()/wait()
считают кадры так же, как Manim (кадры на t = 0, dt, …, run_time − dt). Рендер с суперсэмплингом, 25 кадров/с,
GIF собирается ffmpeg по рецепту коллеги (palettegen 64 цвета, stats_mode=diff, без дизеринга).
"""
import glob
import math
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 25
W, H = 960, 540
SS = int(os.environ.get("ANIM_SS", "3"))  # суперсэмплинг: рисуем в SS раз крупнее, потом уменьшаем
FRAME_W, FRAME_H = 8 * 16 / 9, 8.0
PPU = W * SS / FRAME_W  # пикселей на единицу Manim в холсте суперсэмплинга
STROKE_K = 0.8  # stroke_width Manim → px при ширине 960 (замерено по рамкам в исходных GIF)

UP, DOWN, LEFT, RIGHT = np.array([0.0, 1.0]), np.array([0.0, -1.0]), np.array([-1.0, 0.0]), np.array([1.0, 0.0])
ORIGIN = np.zeros(2)

# Палитры. dark — ровно цвета manim_policies.py; light — под белый фон (Хабр, светлая тема GitHub).
THEMES = {
    "dark": dict(BG="#1C1C1C", CARD="#262626", EDGE="#5f5f5f", INK="#ECECEC", INK2="#B8B8B8", MUTED="#7d7d7d",
                 BLUE="#58C4DD", TEAL="#5CD0B3", GOLD="#F0AC5F", YELLOW="#F7D96F", GREEN="#83C167",
                 RED="#FC6255", PURPLE="#9A72AC", MAROON="#C55F73", ON_OP=0.2, GLOW=0.25),
    "light": dict(BG="#FFFFFF", CARD="#F6F6F3", EDGE="#B3B2AC", INK="#1D1D1B", INK2="#53524D", MUTED="#8C8B86",
                  BLUE="#1D8BB3", TEAL="#14967A", GOLD="#D4761C", YELLOW="#C38E05", GREEN="#4A9628",
                  RED="#DE4136", PURPLE="#7B53A0", MAROON="#B0445B", ON_OP=0.13, GLOW=0.22),
}
C = SimpleNamespace()


def use_theme(name):
    C.__dict__.clear()
    C.__dict__.update(THEMES[name])
    C.name = name


# ---------------------------------------------------------------- шрифты

HERE = Path(__file__).resolve().parent
_FONT_FILES = {
    # (оригинал коллеги, затем замены). Ищется в $ANIM_FONT_DIR, ./fonts, затем в шрифтах gradio из общих env.
    "sans": ["NotoSansSC-Regular.ttf", "NotoSansSC-Regular.otf", "IBMPlexSans-Regular.ttf",
             "IBMPlexSans-Regular.woff2"],
    "bold": ["NotoSansSC-Bold.ttf", "NotoSansSC-Bold.otf", "IBMPlexSans-Bold.ttf", "IBMPlexSans-Bold.woff2"],
    "mono": ["NotoSansSC-Regular.ttf", "SourceCodePro-Regular.ttf", "IBMPlexMono-Regular.ttf", "IBMPlexMono-Regular.woff2"],
}
_FALLBACK = {"sans": "DejaVuSans.ttf", "bold": "DejaVuSans-Bold.ttf", "mono": "DejaVuSansMono.ttf"}


def _font_dirs():
    dirs = []
    if os.environ.get("ANIM_FONT_DIR"):
        dirs.append(Path(os.environ["ANIM_FONT_DIR"]))
    dirs.append(HERE / "fonts")
    return dirs


def _find_font(kind):
    dirs = _font_dirs()
    for name in _FONT_FILES[kind]:
        for d in dirs:
            if (d / name).is_file():
                return str(d / name)
    import matplotlib
    return str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / _FALLBACK[kind])


FONT_PATHS = {k: _find_font(k) for k in _FONT_FILES}
_font_cache = {}


def get_font(kind, px):
    key = (kind, px)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(FONT_PATHS[kind], px)
    return _font_cache[key]


def _calibrate():
    """Коэффициент «font_size Manim → px при ширине 960», подобранный так, чтобы ширины строк совпали
    с исходными GIF (замеры: «Модель B» bold 21 → 93 px, подпись 22 → 654 px, write_file() mono 20 → 131 px)."""
    b = get_font("bold", 100).getlength("Модель B") / 100
    r = get_font("sans", 100).getlength("Шаг 1: модели предлагают один и тот же вызов — судья не нужен") / 100
    m = get_font("mono", 100).getlength("write_file()") / 100
    return {"bold": 93 / b / 21, "sans": 654 / r / 22, "mono": 131 / m / 20}


TEXT_K = _calibrate()


# ---------------------------------------------------------------- утилиты

def rgb(c):
    if isinstance(c, np.ndarray):
        return c.astype(float)
    c = c.lstrip("#")
    return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], float)


def _ci(c):
    return tuple(int(round(v)) for v in np.clip(c, 0, 255))


def X(x):
    return (x + FRAME_W / 2) * PPU


def Y(y):
    return (FRAME_H / 2 - y) * PPU


def P(x, y):
    return np.array([x, y], float)


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def smooth(t, inflection=10.0):
    err = sigmoid(-inflection / 2)
    return min(max((sigmoid(inflection * (t - 0.5)) - err) / (1 - 2 * err), 0.0), 1.0)


def linear(t):
    return t


def there_and_back_with_pause(t, pause_ratio=1 / 3):
    a = 1 / pause_ratio
    if t < 0.5 - pause_ratio / 2:
        return smooth(a * t)
    if t < 0.5 + pause_ratio / 2:
        return 1.0
    return smooth(a - a * t)


def _copy(v):
    return v.copy() if isinstance(v, np.ndarray) else v


def _lerp(a, b, t):
    if isinstance(a, np.ndarray) or isinstance(a, (int, float)):
        return a + (b - a) * t
    return b if t >= 1 else a


def _crit(bb, d):
    x = bb[0] if d[0] < 0 else bb[2] if d[0] > 0 else (bb[0] + bb[2]) / 2
    y = bb[1] if d[1] < 0 else bb[3] if d[1] > 0 else (bb[1] + bb[3]) / 2
    return np.array([x, y])


def _paste(cv, color, mask, x0, y0, opacity=1.0):
    """Наложить сплошной цвет по маске (L) в точку (x0, y0) холста с учётом прозрачности."""
    if opacity <= 0.003 or mask is None:
        return
    if opacity < 0.997:
        mask = mask.point(lambda v, o=opacity: int(v * o + 0.5))
    cv.paste(_ci(color), (int(round(x0)), int(round(y0)), int(round(x0)) + mask.width,
                          int(round(y0)) + mask.height), mask)


# ---------------------------------------------------------------- объекты

class Mob:
    STATE = ("pos", "scale", "opacity")

    def __init__(self, pos=(0, 0)):
        self.pos = np.array(pos, float)
        self.scale = 1.0
        self.opacity = 1.0

    def leaves(self):
        return [self]

    def get_state(self):
        return {k: _copy(getattr(self, k)) for k in self.STATE}

    def set_state(self, st):
        for k, v in st.items():
            setattr(self, k, _copy(v))

    def base_size(self):
        return 0.0, 0.0

    @property
    def width(self):
        return self.base_size()[0] * self.scale

    @property
    def height(self):
        return self.base_size()[1] * self.scale

    def bbox(self):
        w, h = self.width, self.height
        x, y = self.pos
        return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])

    def center(self):
        b = self.bbox()
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])

    def left(self):
        return _crit(self.bbox(), LEFT)

    def right(self):
        return _crit(self.bbox(), RIGHT)

    def top(self):
        return _crit(self.bbox(), UP)

    def bottom(self):
        return _crit(self.bbox(), DOWN)

    def shift(self, d):
        self.pos = self.pos + np.asarray(d, float)
        return self

    def move_to(self, p, aligned_edge=None):
        p = p.center() if isinstance(p, Mob) else np.asarray(p, float)
        if aligned_edge is None:
            return self.shift(p - self.center())
        ref = _crit(self.bbox(), aligned_edge)
        d = p - ref
        if aligned_edge[1] == 0:
            d[1] = p[1] - self.center()[1]
        if aligned_edge[0] == 0:
            d[0] = p[0] - self.center()[0]
        return self.shift(d)

    def next_to(self, other, direction, buff=0.25):
        d = np.asarray(direction, float)
        ob = other.bbox() if isinstance(other, Mob) else np.array([*other, *other], float)
        target = _crit(ob, d) + buff * d
        return self.shift(target - _crit(self.bbox(), -d))

    def scale_by(self, k, about=None):
        c = self.center() if about is None else np.asarray(about, float)
        self.pos = c + (self.pos - c) * k
        self.scale *= k
        return self

    def set_opacity(self, op):
        for leaf in self.leaves():
            leaf.opacity = op
        return self

    def set_color(self, col):
        return self

    def draw(self, cv):
        pass


class Group(Mob):
    def __init__(self, *items):
        self.items = [i for i in items if i is not None]

    def add(self, *items):
        self.items += [i for i in items if i is not None]
        return self

    def __getitem__(self, i):
        return self.items[i]

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    def leaves(self):
        out = []
        for i in self.items:
            out += i.leaves()
        return out

    def bbox(self):
        bbs = [i.bbox() for i in self.items]
        bbs = [b for b in bbs if b is not None]
        if not bbs:
            return np.zeros(4)
        a = np.array(bbs)
        return np.array([a[:, 0].min(), a[:, 1].min(), a[:, 2].max(), a[:, 3].max()])

    @property
    def width(self):
        b = self.bbox()
        return b[2] - b[0]

    @property
    def height(self):
        b = self.bbox()
        return b[3] - b[1]

    def shift(self, d):
        for i in self.items:
            i.shift(d)
        return self

    def scale_by(self, k, about=None):
        c = self.center() if about is None else np.asarray(about, float)
        for i in self.items:
            i.scale_by(k, about=c)
        return self

    def set_color(self, col):
        for i in self.items:
            i.set_color(col)
        return self

    def arrange(self, direction=RIGHT, buff=0.25):
        for prev, cur in zip(self.items, self.items[1:]):
            cur.next_to(prev, direction, buff)
        return self.move_to(ORIGIN)

    def draw(self, cv):
        for i in self.items:
            i.draw(cv)


class Box(Mob):
    """Скруглённый прямоугольник (RoundedRectangle / Rectangle Manim)."""
    STATE = Mob.STATE + ("w", "h", "r", "stroke", "stroke_w", "fill", "fill_op")

    def __init__(self, w, h, r=0.14, stroke=None, stroke_w=2.5, fill=None, fill_op=1.0, pos=(0, 0)):
        super().__init__(pos)
        self.w, self.h, self.r = float(w), float(h), float(r)
        self.stroke = rgb(stroke if stroke is not None else C.EDGE)
        self.stroke_w = float(stroke_w)
        self.fill = rgb(fill if fill is not None else C.CARD)
        self.fill_op = float(fill_op)

    def base_size(self):
        return self.w, self.h

    def set_color(self, col):
        self.stroke = rgb(col)
        self.fill = rgb(col)
        return self

    def stretch_to_fit_width(self, w):
        self.w = w / self.scale
        return self

    def draw(self, cv):
        if self.opacity <= 0.003 or self.scale < 0.02:
            return
        w, h = self.w * self.scale * PPU, self.h * self.scale * PPU
        sw = self.stroke_w * STROKE_K * SS if self.stroke_w > 0 else 0
        swi = int(round(sw))
        cx, cy = X(self.pos[0]), Y(self.pos[1])
        pad = swi + 2
        lw, lh = int(w + 2 * pad), int(h + 2 * pad)
        lay = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
        d = ImageDraw.Draw(lay)
        x0, y0 = pad - sw / 2, pad - sw / 2
        x1, y1 = pad + w + sw / 2, pad + h + sw / 2
        rad = max(0.0, min(self.r * self.scale * PPU + sw / 2, (x1 - x0) / 2, (y1 - y0) / 2))
        fa = int(round(255 * self.fill_op))
        if swi > 0:
            d.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=(*_ci(self.fill), fa) if fa else None,
                                outline=(*_ci(self.stroke), 255), width=swi)
        else:
            d.rounded_rectangle([x0, y0, x1, y1], radius=rad, fill=(*_ci(self.fill), fa))
        alpha = lay.getchannel("A")
        if self.opacity < 0.997:
            alpha = alpha.point(lambda v, o=self.opacity: int(v * o + 0.5))
        cv.paste(lay.convert("RGB"), (int(round(cx - lw / 2)), int(round(cy - lh / 2))), alpha)


_mask_cache = {}


class Text(Mob):
    """Строка текста. Позиция — центр «чернил», как у Text в Manim."""
    STATE = Mob.STATE + ("color", "reveal")

    def __init__(self, s, size=24, color=None, bold=False, mono=False, max_w=None, pos=(0, 0)):
        super().__init__(pos)
        self.s, self.size = s, float(size)
        self.kind = "mono" if mono else "bold" if bold else "sans"
        self.color = rgb(color if color is not None else C.INK)
        self.reveal = 1.0  # для Write: доля проявленного текста слева направо
        self.fit = 1.0
        if max_w:
            w = self.base_size()[0]
            if w > max_w:
                self.fit = max_w / w

    def _px(self, scale):
        return self.size * TEXT_K[self.kind] * SS * self.fit * scale

    def _mask(self, scale):
        px = self._px(scale)
        key = (self.s, self.kind, round(px * 4) / 4)
        m = _mask_cache.get(key)
        if m is None:
            ipx = max(1, int(round(px)))
            f = get_font(self.kind, ipx)
            l, t, r, b = f.getbbox(self.s)
            im = Image.new("L", (int(r - l) + 8, int(b - t) + 8), 0)
            ImageDraw.Draw(im).text((4 - l, 4 - t), self.s, font=f, fill=255)
            if abs(ipx - px) > 0.05:  # дробный кегль — доводим масштабом
                k = px / ipx
                im = im.resize((max(1, int(im.width * k)), max(1, int(im.height * k))), Image.LANCZOS)
            bb = im.getbbox() or (0, 0, 1, 1)
            m = im.crop(bb)
            _mask_cache[key] = m
        return m

    def base_size(self):
        m = self._mask(1.0)
        return m.width / PPU, m.height / PPU

    def set_color(self, col):
        self.color = rgb(col)
        return self

    def set_text(self, s):
        c = self.center()
        self.s = s
        return self.move_to(c)

    def draw(self, cv):
        if self.opacity <= 0.003 or self.scale < 0.05 or self.reveal <= 0:
            return
        m = self._mask(self.scale)
        if self.reveal < 1:
            soft = 0.25
            u = np.linspace(0, 1, m.width)[None, :]
            ramp = np.clip((self.reveal * (1 + soft) - u) / soft, 0, 1)
            m = Image.fromarray((np.asarray(m, float) * ramp).astype(np.uint8))
        cx, cy = X(self.pos[0]), Y(self.pos[1])
        _paste(cv, self.color, m, cx - m.width / 2, cy - m.height / 2, self.opacity)


class Dot(Mob):
    STATE = Mob.STATE + ("color",)

    def __init__(self, radius=0.08, color=None, opacity=1.0, pos=(0, 0)):
        super().__init__(pos)
        self.radius = radius
        self.color = rgb(color if color is not None else C.INK)
        self.opacity = opacity

    def base_size(self):
        return 2 * self.radius, 2 * self.radius

    def set_color(self, col):
        self.color = rgb(col)
        return self

    def draw(self, cv):
        r = self.radius * self.scale * PPU
        if self.opacity <= 0.003 or r < 0.5:
            return
        n = int(2 * r + 4)
        m = Image.new("L", (n, n), 0)
        o = (n - 2 * r) / 2
        ImageDraw.Draw(m).ellipse([o, o, o + 2 * r, o + 2 * r], fill=255)
        _paste(cv, self.color, m, X(self.pos[0]) - n / 2, Y(self.pos[1]) - n / 2, self.opacity)


def _cum(pts):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return np.concatenate([[0], np.cumsum(seg)])


def point_at(pts, a):
    cum = _cum(pts)
    L = cum[-1]
    if L == 0:
        return pts[0].copy()
    s = np.clip(a, 0, 1) * L
    i = min(np.searchsorted(cum, s, side="right") - 1, len(pts) - 2)
    t = (s - cum[i]) / max(cum[i + 1] - cum[i], 1e-9)
    return pts[i] + (pts[i + 1] - pts[i]) * t


def sub_path(pts, a, b):
    """Часть ломаной между долями длины a и b."""
    cum = _cum(pts)
    L = cum[-1]
    if L == 0 or b <= a:
        return None
    sa, sb = a * L, b * L
    out = [point_at(pts, a)]
    for i in range(1, len(pts) - 1):
        if sa < cum[i] < sb:
            out.append(pts[i].copy())
    out.append(point_at(pts, b))
    return np.array(out)


class Poly(Mob):
    """Ломаная со стрелкой на конце (route), пунктир, отрезок, галочка. progress/lo — видимая часть (Create, вспышка)."""
    STATE = ("pts", "color", "sw", "progress", "lo", "opacity")

    def __init__(self, pts, color=None, width=2.5, tip=False, dashed=False, tip_len=0.16, num_dashes=None):
        self.pts = np.array(pts, float)
        self.color = rgb(color if color is not None else C.EDGE)
        self.sw = float(width)  # stroke_width Manim
        self.tip, self.dashed, self.tip_len = tip, dashed, tip_len
        self.num_dashes = num_dashes
        self.progress, self.lo, self.opacity = 1.0, 0.0, 1.0
        self.scale = 1.0

    @property
    def path(self):
        return self.pts

    def bbox(self):
        return np.array([self.pts[:, 0].min(), self.pts[:, 1].min(), self.pts[:, 0].max(), self.pts[:, 1].max()])

    def base_size(self):
        b = self.bbox()
        return b[2] - b[0], b[3] - b[1]

    def shift(self, d):
        self.pts = self.pts + np.asarray(d, float)
        return self

    def scale_by(self, k, about=None):
        c = self.center() if about is None else np.asarray(about, float)
        self.pts = c + (self.pts - c) * k
        return self

    def set_color(self, col):
        self.color = rgb(col)
        return self

    def copy(self):
        return Poly(self.pts, self.color, self.sw, self.tip, self.dashed, self.tip_len, self.num_dashes)

    def draw(self, cv):
        if self.opacity <= 0.003 or self.progress <= self.lo + 1e-4:
            return
        pts = self.pts
        lw = max(1, int(round(self.sw * STROKE_K * SS)))
        d = ImageDraw.Draw(cv) if self.opacity >= 0.997 else None
        bb = self.bbox()
        pad = lw + self.tip_len * PPU + 4
        ox, oy = X(bb[0]) - pad, Y(bb[3]) - pad
        if d is None:
            lay = Image.new("L", (int(X(bb[2]) - X(bb[0]) + 2 * pad), int(Y(bb[1]) - Y(bb[3]) + 2 * pad)), 0)
            dd, col, off = ImageDraw.Draw(lay), 255, (ox, oy)
        else:
            dd, col, off = d, _ci(self.color), (0, 0)

        def pix(p):
            return (X(p[0]) - off[0], Y(p[1]) - off[1])

        tip_on = self.tip and self.progress > 0.85 and self.lo == 0
        end = self.progress
        L = _cum(pts)[-1]
        if tip_on and L > 0:
            end = min(end, 1 - self.tip_len * 0.6 / L)
        if self.dashed:
            n = self.num_dashes or max(4, int(L / 0.18))
            for k in range(n):
                a, b = k / n, (k + 0.5) / n
                a, b = max(a, self.lo), min(b, end)
                seg = sub_path(pts, a, b) if b > a else None
                if seg is not None:
                    dd.line([pix(p) for p in seg], fill=col, width=lw)
        else:
            seg = sub_path(pts, self.lo, end)
            if seg is not None:
                dd.line([pix(p) for p in seg], fill=col, width=lw, joint="curve")
        if tip_on:
            a = pts[-1]
            v = pts[-1] - pts[-2]
            v = v / (np.linalg.norm(v) or 1)
            nrm = np.array([-v[1], v[0]])
            k = min(1.0, (self.progress - 0.85) / 0.15)
            tl = self.tip_len * k
            tri = [a, a - v * tl + nrm * tl / 2, a - v * tl - nrm * tl / 2]
            dd.polygon([pix(p) for p in tri], fill=col)
        if d is None:
            _paste(cv, self.color, lay, ox, oy, self.opacity)


# ---------------------------------------------------------------- составные объекты

def txt(s, size=24, color=None, bold=False, mono=False, max_w=None):
    return Text(s, size, color, bold=bold, mono=mono, max_w=max_w)


class Node(Group):
    def __init__(self, label, sub=None, w=2.0, h=0.9, pos=(0, 0), size=24, sub_size=16, sub2=None):
        super().__init__()
        self.box = Box(w, h, 0.14)
        self.label = txt(label, size, C.INK, bold=True, max_w=w - 0.2) if label else None
        self.add(self.box, self.label)
        self.sub = None
        if sub:
            self.sub = txt(sub, sub_size, C.INK2, max_w=w - 0.16)
            parts = [p for p in (self.label, self.sub) if p is not None]
            Group(*parts).arrange(DOWN, buff=0.09).move_to(self.box)
            self.add(self.sub)
        self.move_to(P(*pos))

    def on(self, color):
        return Tween(self.box, lambda b: (setattr(b, "stroke", rgb(color)), setattr(b, "stroke_w", 4.5),
                                          setattr(b, "fill", rgb(color)), setattr(b, "fill_op", C.ON_OP)))

    def off(self):
        return Tween(self.box, lambda b: (setattr(b, "stroke", rgb(C.EDGE)), setattr(b, "stroke_w", 2.5),
                                          setattr(b, "fill", rgb(C.CARD)), setattr(b, "fill_op", 1.0)))

    def left(self):
        return self.box.left()

    def right(self):
        return self.box.right()

    def top(self):
        return self.box.top()

    def bottom(self):
        return self.box.bottom()


def route(*pts, dashed=False, color=None):
    pts = [np.asarray(p, float) for p in pts]
    return Poly(pts, color if color is not None else C.EDGE, 2.5, tip=not dashed, dashed=dashed)


def line(a, b, color=None, width=2.5):
    return Poly([a, b], color if color is not None else C.EDGE, width)


def doc(color, w=0.36, h=0.46):
    r = Box(w, h, 0.05, stroke=color, stroke_w=3, fill=C.BG, fill_op=1)
    lines = Group(*[Poly([P(-w * 0.3, 0), P(w * (0.3 if i < 2 else 0.05), 0)], color, 2.5) for i in range(3)])
    lines.arrange(DOWN, buff=0.08).move_to(r)
    return Group(r, lines)


def check(color=None, s=1.0):
    return Poly([P(-0.14, 0.0) * s, P(-0.04, -0.11) * s, P(0.16, 0.14) * s], color or C.GREEN, 7)


def cross(color=None, s=1.0):
    color = color or C.RED
    return Group(Poly([P(-0.11, -0.11) * s, P(0.11, 0.11) * s], color, 7),
                 Poly([P(-0.11, 0.11) * s, P(0.11, -0.11) * s], color, 7))


def circle(radius, color=None, width=4):
    a = np.linspace(0, 2 * math.pi, 73)
    return Poly(np.stack([radius * np.cos(a), radius * np.sin(a)], axis=1), color or C.GOLD, width)


def surrounding(mob, color=None, buff=0.08, r=0.06, width=4):
    b = mob.bbox()
    return Box(b[2] - b[0] + 2 * buff, b[3] - b[1] + 2 * buff, r, stroke=color or C.YELLOW, stroke_w=width,
               fill_op=0, pos=((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))


def brace_right(mob, buff=0.12, color=None):
    """Фигурная скобка справа от объекта (Brace(mob, RIGHT))."""
    b = mob.bbox()
    x0, y0, hgt = b[2] + buff, b[1], b[3] - b[1]
    pts = [P(x0 + 0.2 * _brace_profile(abs(k - 0.5) * 2), y0 + hgt * k) for k in np.linspace(0, 1, 80)]
    return Poly(pts, color or C.YELLOW, 3)


def _brace_profile(u):
    # u: 0 — острие (середина), 1 — концы. Плечи у x≈0.45, острие у 1, концы у 0.
    if u < 0.12:
        return 0.45 + 0.55 * (1 - u / 0.12) ** 2
    if u > 0.88:
        return 0.45 * (1 - ((u - 0.88) / 0.12) ** 2)
    return 0.45


def token(color):
    return Group(Dot(0.2, color, C.GLOW), Dot(0.09, color))


# ---------------------------------------------------------------- анимации

class Anim:
    def __init__(self, rate=None):
        self.rate = rate or smooth

    def begin(self, scene):
        pass

    def interpolate(self, a):
        self.update(self.rate(a))

    def update(self, a):
        pass

    def finish(self, scene):
        self.interpolate(1.0)


class Tween(Anim):
    """fn переводит объект в конечное состояние (как .animate в Manim); start_fn — в начальное (FadeIn и т. п.)."""

    def __init__(self, mob, fn=None, start_fn=None, rate=None, add=False, remove=False):
        super().__init__(rate)
        self.mob, self.fn, self.start_fn, self.add, self.remove = mob, fn, start_fn, add, remove

    def begin(self, scene):
        if self.add:
            scene.add(self.mob)
        self.lv = self.mob.leaves()
        cur = [l.get_state() for l in self.lv]
        if self.fn:
            self.fn(self.mob)
            end = [l.get_state() for l in self.lv]
            for l, s in zip(self.lv, cur):
                l.set_state(s)
            self.s0, self.s1 = cur, end
        else:
            self.start_fn(self.mob)
            self.s0, self.s1 = [l.get_state() for l in self.lv], cur
        self.update(0.0)

    def update(self, a):
        for l, s0, s1 in zip(self.lv, self.s0, self.s1):
            l.set_state({k: _lerp(s0[k], s1[k], a) for k in s0})

    def finish(self, scene):
        self.interpolate(1.0)
        if self.remove:
            scene.remove(self.mob)
            self.update(0.0)  # как FadeOut в Manim: убранный объект возвращается в исходный вид для повторного показа


def _fade0(m):
    for l in m.leaves():
        l.opacity = 0.0


def FadeIn(m, shift=None, scale=None, rate=None):
    def st(mm):
        if scale:
            mm.scale_by(scale)
        if shift is not None:
            mm.shift(-np.asarray(shift, float))
        _fade0(mm)
    return Tween(m, start_fn=st, add=True, rate=rate)


def FadeOut(m, shift=None, scale=None, rate=None):
    def fn(mm):
        if scale:
            mm.scale_by(scale)
        if shift is not None:
            mm.shift(np.asarray(shift, float))
        _fade0(mm)
    return Tween(m, fn=fn, remove=True, rate=rate)


def GrowFromCenter(m):
    return Tween(m, start_fn=lambda mm: mm.scale_by(0.001), add=True)


def Create(m, rate=None):
    def st(mm):
        for l in mm.leaves():
            if isinstance(l, Poly):
                l.progress = 0.0
            else:
                l.opacity = 0.0
    return Tween(m, start_fn=st, add=True, rate=rate)


def Write(m):
    def st(mm):
        for l in mm.leaves():
            l.reveal = 0.0
    return Tween(m, start_fn=st, add=True, rate=linear)


def Indicate(m, color=None, scale_factor=1.2):
    return Tween(m, fn=lambda mm: (mm.scale_by(scale_factor), mm.set_color(color or C.YELLOW)),
                 rate=there_and_back_with_pause)


def Animate(m, fn, rate=None):
    return Tween(m, fn=fn, rate=rate)


class MoveAlong(Anim):
    def __init__(self, mob, pts, rate=None):
        super().__init__(rate)
        self.mob, self.pts = mob, np.array(pts, float)

    def update(self, a):
        self.mob.move_to(point_at(self.pts, a))


class PassingFlash(Anim):
    def __init__(self, pts, color, width=6, time_width=0.6, rate=None):
        super().__init__(rate)
        self.line = Poly(pts, color, width)
        self.tw = time_width

    def begin(self, scene):
        scene.add(self.line)
        self.update(0.0)

    def update(self, a):
        hi = a * (1 + self.tw)
        self.line.lo = float(np.clip(hi - self.tw, 0, 1))
        self.line.progress = float(np.clip(hi, 0, 1))

    def finish(self, scene):
        scene.remove(self.line)


class Flash(Anim):
    def __init__(self, point, color=None, line_length=0.2, num_lines=12, flash_radius=0.3, time_width=1.0,
                 width=3):
        super().__init__()
        c = point.center() if isinstance(point, Mob) else np.asarray(point, float)
        self.lines = []
        for k in range(num_lines):
            ang = 2 * math.pi * k / num_lines
            v = np.array([math.cos(ang), math.sin(ang)])
            self.lines.append(Poly([c + v * flash_radius, c + v * (flash_radius + line_length)],
                                   color or C.YELLOW, width))
        self.tw = time_width

    def begin(self, scene):
        for l in self.lines:
            scene.add(l)
        self.update(0.0)

    def update(self, a):
        hi = a * (1 + self.tw)
        for l in self.lines:
            l.lo = float(np.clip(hi - self.tw, 0, 1))
            l.progress = float(np.clip(hi, 0, 1))

    def finish(self, scene):
        for l in self.lines:
            scene.remove(l)


class ReplacementTransform(Anim):
    """Перетекание a → b: a уезжает и гаснет на месте b, b проявляется из места a (упрощённый морфинг Manim)."""

    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = a, b

    def begin(self, scene):
        ca, cb = self.a.center(), self.b.center()
        k = (self.b.width / self.a.width) if self.a.width > 1e-6 else 1.0
        ka, kb = float(np.clip(k, 0.3, 3.0)), float(np.clip(1 / k, 0.5, 2.0))
        self.ta = Tween(self.a, fn=lambda m: (m.scale_by(ka), m.move_to(cb), _fade0(m)),
                        rate=lambda t: t, remove=True)
        self.tb = Tween(self.b, start_fn=lambda m: (m.scale_by(kb), m.move_to(ca), _fade0(m)), add=True,
                        rate=lambda t: t)
        self.ta.begin(scene)
        self.tb.begin(scene)

    def update(self, a):
        self.ta.update(min(1.0, a * 1.4))
        self.tb.update(a)

    def finish(self, scene):
        self.ta.finish(scene)
        self.tb.finish(scene)


class Count(Anim):
    """Счётчик: текст-число плавно меняется от v0 до v1, левый край закреплён."""

    def __init__(self, text, v0, v1, fmt="{:.2f}", rate=None):
        super().__init__(rate)
        self.t, self.v0, self.v1, self.fmt = text, v0, v1, fmt

    def begin(self, scene):
        self.anchor = self.t.left()

    def update(self, a):
        self.t.s = self.fmt.format(self.v0 + (self.v1 - self.v0) * a)
        self.t.move_to(self.anchor, aligned_edge=LEFT)


class Lagged(Anim):
    def __init__(self, *anims, lag_ratio=0.05):
        super().__init__(linear)
        self.subs = _flat(anims)
        self.lag = lag_ratio

    def begin(self, scene):
        for s in self.subs:
            s.begin(scene)

    def interpolate(self, a):
        n = len(self.subs)
        d = 1 / (1 + (n - 1) * self.lag)
        for i, s in enumerate(self.subs):
            st = i * self.lag * d
            s.interpolate(float(np.clip((a - st) / d, 0, 1)))

    def finish(self, scene):
        for s in self.subs:
            s.finish(scene)


class Call(Anim):
    """Произвольное действие в начале шага (добавить/убрать объект без анимации)."""

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def begin(self, scene):
        self.fn(scene)


def _flat(xs):
    out = []
    for x in xs:
        if isinstance(x, (list, tuple)):
            out += _flat(x)
        elif x is not None:
            out.append(x)
    return out


# ---------------------------------------------------------------- сцена

class Scene:
    def __init__(self):
        self.mobs = []
        self.frames = []
        self.cap_m = None

    def add(self, *ms):
        for m in ms:
            if m not in self.mobs:
                self.mobs.append(m)

    def remove(self, *ms):
        """Убрать объект со сцены, в том числе изнутри группы (как Scene.remove в Manim)."""
        def nested(g, m):
            if not isinstance(g, Group):
                return False
            if any(i is m for i in g.items):
                g.items = [i for i in g.items if i is not m]
                return True
            return any(nested(i, m) for i in g.items)

        for m in ms:
            if any(x is m for x in self.mobs):
                self.mobs = [x for x in self.mobs if x is not m]
            else:
                for top in self.mobs:
                    if nested(top, m):
                        break

    def render(self):
        cv = Image.new("RGB", (W * SS, H * SS), _ci(rgb(C.BG)))
        for m in self.mobs:
            m.draw(cv)
        return cv.reduce(SS) if SS > 1 else cv

    def play(self, *anims, run_time=1.0):
        anims = _flat(anims)
        for a in anims:
            a.begin(self)
        n = max(1, int(round(run_time * FPS)))
        for k in range(n):
            for a in anims:
                a.interpolate(k / n)
            self.frames.append(self.render())
        for a in anims:
            a.finish(self)

    def wait(self, t=1.0):
        n = max(1, int(round(t * FPS)))
        f = self.render()
        self.frames += [f] * n

    # общие приёмы сцен коллеги
    def title(self, s):
        m = txt(s, 30, C.INK, bold=True, max_w=13.4)
        m.move_to(P(0, FRAME_H / 2 - 0.35 - m.height / 2))
        self.play(Write(m), run_time=1.2)
        return m

    def cap(self, s):
        """Смена подписи внизу. В отличие от Manim-оригинала — без наложения: старая гаснет за первую половину
        шага, новая проявляется за вторую (длительность шага та же)."""
        new = txt(s, 22, C.INK2, max_w=13.2).move_to(P(0, -3.5))
        old, self.cap_m = self.cap_m, new
        if old is None:
            return [FadeIn(new, shift=UP * 0.15)]
        return [FadeOut(old, shift=UP * 0.15, rate=lambda t: smooth(min(1.0, 2 * t))),
                FadeIn(new, shift=UP * 0.15, rate=lambda t: smooth(max(0.0, 2 * t - 1)))]

    def send(self, routes, color=None, run_time=0.9, extra=()):
        """Светящиеся токены бегут по проводам, по проводу проходит вспышка."""
        color = color or C.YELLOW
        dots, anims = [], []
        for r in routes:
            d = token(color).move_to(r.path[0])
            dots.append(d)
            anims += [MoveAlong(d, r.path), PassingFlash(r.path, color, 6, 0.6)]
        self.add(*dots)
        self.play(*anims, *_flat(list(extra)), run_time=run_time)
        self.remove(*dots)

    def outro(self):
        self.wait(1.6)
        self.play(*[FadeOut(m) for m in list(self.mobs)], run_time=0.8)
        self.wait(0.3)


def write_gif(frames, path, colors=64):
    """GIF по рецепту коллеги: palettegen (stats_mode=diff), без дизеринга, diff_mode=rectangle."""
    vf = (f"split[a][b];[a]palettegen=max_colors={colors}:stats_mode=diff[p];"
          f"[b][p]paletteuse=dither=none:diff_mode=rectangle")
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-filter_threads", "1", "-vf", vf, "-loop", "0", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    last, raw = None, None
    for f in frames:
        if f is not last:
            raw, last = f.tobytes(), f
        p.stdin.write(raw)
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    return os.path.getsize(path)
