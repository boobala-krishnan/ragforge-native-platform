"""Render a 30-second 3Blue1Brown-style explainer: "How Retrieval-Augmented Generation Works".

Run with:
    uv run --with pillow --with numpy --with imageio-ffmpeg --with edge-tts \
        python media/render_rag_explainer.py

Set PREVIEW=1 to render a small set of still frames instead of the full video.
The script writes build/ intermediates and how-rag-works-3b1b.mp4 next to itself.
"""

from __future__ import annotations

import asyncio
import math
import os
import subprocess
import wave
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
OUT = ROOT / "how-rag-works-3b1b.mp4"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

FPS = 30
DURATION = 30.0
FRAMES = int(round(FPS * DURATION))
W, H = 1920, 1080
SS = 2  # supersampling factor for smooth anti-aliased line art

# 3Blue1Brown-inspired palette on a deep navy canvas.
BG = (8, 11, 20)
PANEL = (17, 23, 38)
GRID = (30, 39, 60)
BLUE = (88, 196, 221)
TEAL = (92, 208, 170)
YELLOW = (255, 216, 102)
RED = (252, 98, 85)
PURPLE = (164, 148, 255)
CREAM = (236, 240, 248)
MUTED = (138, 151, 176)

FONT_DIR = Path(r"C:\Windows\Fonts")
VOICE = "en-US-AndrewNeural"
SR = 44100

NARRATION: list[tuple[float, float, str]] = [
    (0.30, 4.95, "Retrieval-augmented generation grounds a language model in your own documents."),
    (
        5.25,
        10.80,
        "First, documents are split into chunks and turned into embeddings — "
        "vectors that capture meaning.",
    ),
    (
        11.05,
        16.85,
        "The question becomes a vector too, landing near the matching chunk. "
        "A small angle means high similarity.",
    ),
    (
        17.05,
        21.90,
        "A vector database like pgvector retrieves the closest chunks as context, "
        "each tagged with a citation.",
    ),
    (
        22.15,
        26.85,
        "The model answers only from that evidence, linking the citation back to the source.",
    ),
    (26.80, 29.78, "No evidence? It abstains. Grounded answers, cited."),
]


# ---------------------------------------------------------------------------
# Math / colour helpers
# ---------------------------------------------------------------------------


def clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def mix(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = clamp01(t)
    return (
        int(round(c1[0] + (c2[0] - c1[0]) * t)),
        int(round(c1[1] + (c2[1] - c1[1]) * t)),
        int(round(c1[2] + (c2[2] - c1[2]) * t)),
    )


def seg(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    return clamp01((t - t0) / (t1 - t0))


def ease_out(p: float) -> float:
    p = clamp01(p)
    return 1.0 - (1.0 - p) ** 3


def ease_in(p: float) -> float:
    p = clamp01(p)
    return p**3


def ease_io(p: float) -> float:
    p = clamp01(p)
    return 3 * p * p - 2 * p * p * p


def ease_back(p: float) -> float:
    p = clamp01(p)
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * (p - 1) ** 3 + c1 * (p - 1) ** 2


def fade(t: float, t0: float, t1: float, fin: float = 0.3, fout: float = 0.3) -> float:
    return min(seg(t, t0, t0 + fin), 1.0 - seg(t, t1 - fout, t1))


def qbez(
    p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], u: float
) -> tuple[float, float]:
    v = 1.0 - u
    return (
        v * v * p0[0] + 2 * v * u * p1[0] + u * u * p2[0],
        v * v * p0[1] + 2 * v * u * p1[1] + u * u * p2[1],
    )


@lru_cache(maxsize=256)
def font(kind: str, size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = {
        "sans": "segoeuib.ttf" if bold else "segoeui.ttf",
        "semibold": "seguisb.ttf",
        "light": "segoeuil.ttf",
        "mono": "consolab.ttf" if bold else "consola.ttf",
        "math": "cambriab.ttf",
    }
    return ImageFont.truetype(str(FONT_DIR / names[kind]), int(round(size * SS)))


# ---------------------------------------------------------------------------
# Canvas wrapper: base 1920x1080 coordinates, drawn at SS scale
# ---------------------------------------------------------------------------


class Canvas:
    def __init__(self, img: Image.Image, master: float = 1.0) -> None:
        self.img = img
        self.d = ImageDraw.Draw(img)
        self.master = master

    def col(self, color: tuple[int, int, int], a: float = 1.0) -> tuple[int, int, int]:
        return mix(BG, color, clamp01(a * self.master))

    def line(
        self,
        pts: list[tuple[float, float]],
        color: tuple[int, int, int],
        width: float = 3.0,
        a: float = 1.0,
        glow: float = 0.0,
    ) -> None:
        if a * self.master <= 0.004 or len(pts) < 2:
            return
        sp = [(x * SS, y * SS) for x, y in pts]
        w = max(1, int(round(width * SS)))
        if glow > 0:
            self.d.line(sp, fill=self.col(color, 0.11 * glow * a), width=w * 4, joint="curve")
            self.d.line(sp, fill=self.col(color, 0.26 * glow * a), width=w * 2, joint="curve")
        self.d.line(sp, fill=self.col(color, a), width=w, joint="curve")

    def polygon(
        self, pts: list[tuple[float, float]], color: tuple[int, int, int], a: float = 1.0
    ) -> None:
        if a * self.master <= 0.004:
            return
        self.d.polygon([(x * SS, y * SS) for x, y in pts], fill=self.col(color, a))

    def circle(
        self,
        cx: float,
        cy: float,
        r: float,
        color: tuple[int, int, int],
        fill: tuple[int, int, int] | None = None,
        width: float = 2.5,
        a: float = 1.0,
        fill_a: float = 0.0,
        glow: float = 0.0,
    ) -> None:
        if a * self.master <= 0.004:
            return
        if glow > 0:
            for k, alpha in ((2.6, 0.08), (1.7, 0.16)):
                rr = r * k
                self.d.ellipse(
                    [(cx - rr) * SS, (cy - rr) * SS, (cx + rr) * SS, (cy + rr) * SS],
                    outline=self.col(color, alpha * glow * a),
                    width=max(1, int(round(width * SS))),
                )
        if fill_a > 0:
            self.d.ellipse(
                [(cx - r) * SS, (cy - r) * SS, (cx + r) * SS, (cy + r) * SS],
                fill=mix(BG, fill or color, clamp01(fill_a * a * self.master)),
                outline=self.col(color, a) if width > 0 else None,
                width=max(1, int(round(width * SS))),
            )
        elif width > 0:
            self.d.ellipse(
                [(cx - r) * SS, (cy - r) * SS, (cx + r) * SS, (cy + r) * SS],
                outline=self.col(color, a),
                width=max(1, int(round(width * SS))),
            )

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        color: tuple[int, int, int] = BLUE,
        fill: tuple[int, int, int] | None = None,
        width: float = 3.0,
        radius: float = 20.0,
        a: float = 1.0,
        fill_a: float = 0.86,
        glow: float = 0.0,
    ) -> None:
        if a * self.master <= 0.004:
            return
        sd = max(1, int(round(width * SS)))
        rad = radius * SS
        if glow > 0:
            for grow, alpha in ((10, 0.07), (5, 0.14)):
                gx, gy = (x - grow) * SS, (y - grow) * SS
                gx2, gy2 = (x + w + grow) * SS, (y + h + grow) * SS
                self.d.rounded_rectangle(
                    [gx, gy, gx2, gy2],
                    radius=rad + grow * SS,
                    outline=self.col(color, alpha * glow * a),
                    width=sd + int(grow * SS * 0.8),
                )
        self.d.rounded_rectangle(
            [x * SS, y * SS, (x + w) * SS, (y + h) * SS],
            radius=rad,
            fill=mix(BG, fill or PANEL, clamp01(fill_a * a * self.master)),
            outline=self.col(color, a),
            width=sd,
        )

    def ellipse(
        self,
        cx: float,
        cy: float,
        rx: float,
        ry: float,
        color: tuple[int, int, int],
        fill: tuple[int, int, int] | None = None,
        width: float = 3.0,
        a: float = 1.0,
        fill_a: float = 0.0,
    ) -> None:
        if a * self.master <= 0.004:
            return
        box = [(cx - rx) * SS, (cy - ry) * SS, (cx + rx) * SS, (cy + ry) * SS]
        if fill_a > 0:
            self.d.ellipse(
                box,
                fill=mix(BG, fill or color, clamp01(fill_a * a * self.master)),
                outline=self.col(color, a) if width > 0 else None,
                width=max(1, int(round(width * SS))),
            )
        elif width > 0:
            self.d.ellipse(box, outline=self.col(color, a), width=max(1, int(round(width * SS))))

    def arc(
        self,
        cx: float,
        cy: float,
        r: float,
        a1: float,
        a2: float,
        color: tuple[int, int, int],
        width: float = 3.0,
        a: float = 1.0,
    ) -> None:
        if a * self.master <= 0.004:
            return
        box = [(cx - r) * SS, (cy - r) * SS, (cx + r) * SS, (cy + r) * SS]
        self.d.arc(
            box,
            start=-math.degrees(a2),
            end=-math.degrees(a1),
            fill=self.col(color, a),
            width=max(1, int(round(width * SS))),
        )

    def text(
        self,
        x: float,
        y: float,
        s: str,
        size: float,
        color: tuple[int, int, int] = CREAM,
        kind: str = "sans",
        bold: bool = False,
        anchor: str = "la",
        a: float = 1.0,
    ) -> None:
        if not s or a * self.master <= 0.004:
            return
        self.d.text(
            (x * SS, y * SS),
            s,
            font=font(kind, int(round(size)), bold),
            fill=self.col(color, a),
            anchor=anchor,
        )

    def text_w(self, s: str, size: float, kind: str = "sans", bold: bool = False) -> float:
        return font(kind, int(round(size)), bold).getlength(s) / SS


def rich_text(
    c: Canvas,
    cx: float,
    y: float,
    parts: list[tuple[str, tuple[int, int, int]]],
    size: float,
    kind: str = "sans",
    bold: bool = True,
    a: float = 1.0,
    anchor: str = "ma",
) -> None:
    f = font(kind, int(round(size)), bold)
    total = sum(f.getlength(s) for s, _ in parts) / SS
    x = cx - total / 2 if anchor == "ma" else cx
    for s, color in parts:
        if a * c.master > 0.004:
            c.d.text((x * SS, y * SS), s, font=f, fill=c.col(color, a), anchor="la")
        x += f.getlength(s) / SS


def arrow(
    c: Canvas,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int],
    width: float = 4.0,
    head: float = 20.0,
    a: float = 1.0,
    glow: float = 0.0,
) -> None:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 1e-3 or a * c.master <= 0.004:
        return
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    h = min(head, length * 0.6)
    base = (p1[0] - ux * h, p1[1] - uy * h)
    c.line([p0, base], color, width=width, a=a, glow=glow)
    c.polygon(
        [
            p1,
            (base[0] + px * h * 0.55, base[1] + py * h * 0.55),
            (base[0] - px * h * 0.55, base[1] - py * h * 0.55),
        ],
        color,
        a=a,
    )


def dotted_curve(
    c: Canvas,
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: tuple[int, int, int],
    n: int = 26,
    r: float = 3.0,
    a: float = 1.0,
    upto: float = 1.0,
) -> None:
    if a * c.master <= 0.004 or upto <= 0:
        return
    for i in range(n):
        u = (i + 0.5) / n
        if u > upto:
            break
        x, y = qbez(p0, p1, p2, u)
        c.circle(x, y, r, color, a=a, width=0, fill_a=1.0)


def pill(
    c: Canvas,
    cx: float,
    cy: float,
    text: str,
    color: tuple[int, int, int],
    size: float = 24.0,
    pad_x: float = 22.0,
    h: float = 46.0,
    a: float = 1.0,
    kind: str = "mono",
    bold: bool = True,
) -> None:
    w = c.text_w(text, size, kind, bold) + pad_x * 2
    c.rect(
        cx - w / 2, cy - h / 2, w, h, color, fill=color, fill_a=0.14, width=2.5, radius=h / 2, a=a
    )
    c.text(cx, cy, text, size, color, kind=kind, bold=bold, anchor="mm", a=a)


def step_badge(
    c: Canvas, x: float, y: float, num: str, label: str, color: tuple[int, int, int], a: float
) -> None:
    if a * c.master <= 0.004:
        return
    c.circle(x, y, 21, color, fill=color, fill_a=0.18, width=2.5, a=a)
    c.text(x, y, num, 23, color, bold=True, anchor="mm", a=a)
    c.text(x + 34, y, label, 28, CREAM, kind="semibold", anchor="lm", a=a)


# ---------------------------------------------------------------------------
# Background
# ---------------------------------------------------------------------------


def make_background() -> Image.Image:
    ww, hh = W * SS, H * SS
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    nx = (xx / ww - 0.5) * 1.0
    ny = (yy / hh - 0.42) * 1.15
    d = np.sqrt(nx * nx + ny * ny)
    glow = np.clip(1.0 - d * 1.55, 0.0, 1.0) ** 2
    glow2 = (
        np.clip(1.0 - np.sqrt((xx / ww - 0.92) ** 2 + (yy / hh - 0.95) ** 2) * 1.5, 0.0, 1.0) ** 2
    )
    base = np.array(BG, dtype=np.float32)
    add1 = np.array((10, 19, 36), dtype=np.float32)
    add2 = np.array((4, 16, 20), dtype=np.float32)
    vign = 1.0 - 0.28 * np.clip(d * 1.1 - 0.25, 0.0, 1.0) ** 2
    arr = (base[None, None, :] + glow[..., None] * add1 + glow2[..., None] * add2) * vign[..., None]
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


BG_IMG: Image.Image
PARTICLES = [
    # x0, y0, speed, phase, radius, color
    (120, 180, 9, 0.2, 2.2, BLUE),
    (340, 860, 7, 1.4, 1.8, TEAL),
    (520, 120, 11, 2.1, 2.0, PURPLE),
    (760, 960, 6, 0.8, 1.6, BLUE),
    (980, 80, 8, 2.9, 2.2, TEAL),
    (1180, 990, 10, 1.1, 1.8, YELLOW),
    (1400, 130, 7, 2.4, 1.9, BLUE),
    (1640, 930, 9, 0.4, 2.1, PURPLE),
    (1810, 250, 8, 1.9, 1.7, TEAL),
    (220, 540, 6, 2.6, 1.5, YELLOW),
    (1720, 590, 7, 1.0, 1.8, BLUE),
    (900, 520, 5, 0.1, 1.4, PURPLE),
]


def draw_ambient(c: Canvas, t: float) -> None:
    # faint grid of dots
    for gx in range(96, W, 96):
        for gy in range(96, H, 96):
            c.d.ellipse(
                [gx * SS - 1.2 * SS, gy * SS - 1.2 * SS, gx * SS + 1.2 * SS, gy * SS + 1.2 * SS],
                fill=c.col(GRID, 0.55),
            )
    # drifting particles
    for x0, y0, speed, phase, r, color in PARTICLES:
        y = (y0 - t * speed) % H
        x = x0 + 26 * math.sin(t * 0.4 + phase)
        tw = 0.35 + 0.25 * math.sin(t * 0.9 + phase * 2)
        c.circle(x, y, r, color, a=tw, width=0)


# ---------------------------------------------------------------------------
# Chrome (header, chapter label, progress bar)
# ---------------------------------------------------------------------------


def draw_chrome(c: Canvas, t: float) -> None:
    a = seg(t, 0.45, 1.0) * (1.0 - seg(t, 28.45, 29.0))
    if a <= 0.004:
        return
    ch = Canvas(c.img, a)
    ch.text(84, 52, "RAGForge", 24, BLUE, bold=True, anchor="lm")
    w = ch.text_w("RAGForge", 24, "sans", True)
    ch.text(84 + w + 14, 52, "/  how RAG works", 24, MUTED, anchor="lm")
    labels = [
        (0.0, 5.2, "OVERVIEW"),
        (5.2, 11.0, "01 · EMBED"),
        (11.0, 17.0, "02 · SEARCH"),
        (17.0, 22.0, "03 · RETRIEVE"),
        (22.0, 27.0, "04 · GROUND & CITE"),
        (27.0, 30.0, "05 · VERIFY"),
    ]
    for t0, t1, label in labels:
        if t0 <= t < t1:
            ch.text(1836, 52, label, 22, MUTED, kind="semibold", anchor="rm")
    x0, x1, y = 84.0, 1836.0, 1040.0
    ch.line([(x0, y), (x1, y)], GRID, width=3, a=0.95)
    p = clamp01(t / DURATION)
    ch.line([(x0, y), (x0 + (x1 - x0) * p, y)], BLUE, width=4, glow=0.7)
    for bt in (5.2, 11.0, 17.0, 22.0, 27.0):
        xb = x0 + (x1 - x0) * (bt / DURATION)
        ch.line([(xb, y - 5), (xb, y + 5)], MUTED, width=2, a=0.85)


# ---------------------------------------------------------------------------
# Beat 0: Intro — question + document
# ---------------------------------------------------------------------------


def scene_intro(c: Canvas, t: float) -> None:
    m = fade(t, 0.0, 5.2, 0.35, 0.3)
    c.master = m
    lt = t

    a_title = ease_out(seg(lt, 0.08, 0.7))
    ty = 116 + (1 - a_title) * 18
    rich_text(
        c,
        960,
        ty,
        [
            ("How ", CREAM),
            ("Retrieval-Augmented", BLUE),
            (" Generation", TEAL),
            (" Works", CREAM),
        ],
        66,
        a=a_title,
    )
    # animated underline
    ul = ease_io(seg(lt, 0.55, 1.15))
    if ul > 0:
        c.line([(960 - 330 * ul, 208), (960 + 330 * ul, 208)], BLUE, width=4, glow=0.9)
    c.text(
        960,
        228,
        "A 30-second visual explainer  ·  RAGForge",
        28,
        MUTED,
        anchor="ma",
        a=seg(lt, 0.65, 1.1),
    )

    # Question card
    q_in = ease_out(seg(lt, 0.75, 1.25))
    qa = seg(lt, 0.75, 1.1)
    qy = 390 + (1 - q_in) * 26
    c.rect(120, qy, 660, 320, BLUE, fill=PANEL, fill_a=0.9, radius=26, a=qa, glow=0.75 * qa)
    c.text(162, qy + 34, "QUESTION", 22, BLUE, bold=True, anchor="la", a=qa * 0.95)
    c.text(162, qy + 86, "What is our", 54, CREAM, kind="semibold", a=qa)
    c.text(162, qy + 158, "refund policy?", 54, CREAM, kind="semibold", a=qa)
    if qa > 0.5:
        blink = 0.35 + 0.65 * (1.0 if math.sin(lt * 6.5) > -0.2 else 0.0)
        w2 = c.text_w("refund policy?", 54, "semibold")
        c.rect(
            162 + w2 + 10,
            qy + 166,
            5,
            46,
            YELLOW,
            fill=YELLOW,
            fill_a=1.0,
            width=0,
            radius=2,
            a=blink,
        )
    # little question-mark badge
    c.circle(726, qy + 60, 22, BLUE, fill=BLUE, fill_a=0.14, width=2, a=qa * 0.9)
    c.text(726, qy + 60, "?", 28, BLUE, bold=True, anchor="mm", a=qa * 0.9)

    # Document card
    d_in = ease_out(seg(lt, 1.05, 1.6))
    da = seg(lt, 1.05, 1.45)
    dy = 320 + (1 - d_in) * 26
    c.rect(1090, dy, 700, 560, BLUE, fill=PANEL, fill_a=0.9, radius=26, a=da, glow=0.45 * da)
    # folded corner
    c.polygon([(1740, dy), (1790, dy), (1790, dy + 50)], BLUE, a=da * 0.35)
    c.polygon([(1740, dy), (1790, dy + 50), (1740, dy + 50)], BLUE, a=da * 0.18)
    c.text(1132, dy + 40, "Refund Policy", 40, CREAM, bold=True, a=da)
    pill(c, 1690, dy + 62, "PDF", MUTED, size=20, pad_x=16, h=36, a=da * 0.9)
    c.line([(1132, dy + 108), (1748, dy + 108)], GRID, width=2, a=da)

    # highlight sweep behind the relevant sentence
    hs = ease_io(seg(lt, 2.35, 3.25))
    if hs > 0:
        c.rect(
            1120,
            dy + 148,
            608 * hs,
            92,
            YELLOW,
            fill=YELLOW,
            fill_a=0.16,
            width=0,
            radius=8,
            a=da * hs,
        )
    lines = [
        "Refunds are allowed within 30 days",
        "of purchase. Exchanges require a",
        "receipt. Contact support for",
        "damaged items.",
    ]
    for i, line in enumerate(lines):
        c.text(1132, dy + 152 + i * 45, line, 31, CREAM if i < 2 else mix(CREAM, MUTED, 0.35), a=da)
    # skeleton filler lines
    for i, wbar in enumerate((520, 470, 390)):
        c.rect(
            1132,
            dy + 362 + i * 26,
            wbar,
            10,
            MUTED,
            fill=GRID,
            fill_a=0.7,
            width=0,
            radius=5,
            a=da * 0.8,
        )
    if hs > 0:
        uw = 608 * hs
        c.line([(1120, dy + 244), (1120 + uw, dy + 244)], YELLOW, width=4, glow=0.7, a=da)
    c.text(1132, dy + 500, "source document  ·  refund_policy.md", 22, MUTED, a=da * 0.9)

    # dotted connector + travelling dot
    con_a = seg(lt, 1.75, 2.15)
    if con_a > 0:
        p0, p1, p2 = (800, 545), (940, 430), (1078, 540)
        dotted_curve(c, p0, p1, p2, BLUE, n=17, r=3.2, a=0.6 * con_a)
        if lt > 1.95:
            u = ((lt - 1.95) / 1.7) % 1.0
            x, y = qbez(p0, p1, p2, u)
            c.circle(x, y, 7, YELLOW, fill=YELLOW, fill_a=1.0, width=0, a=con_a, glow=1.0)


# ---------------------------------------------------------------------------
# Beat 1: Chunk -> embed -> vector
# ---------------------------------------------------------------------------


CHUNKS = [
    ("Refund Policy", BLUE, "chunk 1"),
    ("Refunds are allowed within 30 days", TEAL, "chunk 2"),
    ("of purchase. Exchanges require a receipt.", YELLOW, "chunk 3"),
    ("Contact support for damaged items.", PURPLE, "chunk 4"),
]

VECTOR_VALUES = ["0.12", "-0.48", "0.91", "0.07", "-0.33", "0.64", "-0.85", "0.29"]


def network_layout() -> tuple[list[list[tuple[float, float]]], list[tuple[int, int]]]:
    xs = [890, 1020, 1150]
    counts = [4, 5, 4]
    cy = 480
    spacing = 76
    layers = []
    for x, n in zip(xs, counts, strict=True):
        ys = [cy + (i - (n - 1) / 2) * spacing for i in range(n)]
        layers.append([(x, y) for y in ys])
    edges = []
    for li in range(2):
        for i in range(len(layers[li])):
            for j in range(len(layers[li + 1])):
                edges.append((li, i, j))
    return layers, edges


NET_LAYERS, NET_EDGES = network_layout()


def scene_embed(c: Canvas, t: float) -> None:
    m = fade(t, 5.2, 11.0, 0.3, 0.3)
    c.master = m
    lt = t - 5.2

    # Step headers
    step_badge(c, 128, 166, "1", "Chunk", BLUE, seg(lt, 0.08, 0.42))
    step_badge(c, 852, 166, "2", "Embed", PURPLE, seg(lt, 0.55, 0.9))
    step_badge(c, 1322, 166, "3", "Vector", TEAL, seg(lt, 0.95, 1.3))

    # Chunk cards split out of a single page
    spread = ease_io(seg(lt, 0.4, 1.15))
    gap = 2 + 18 * spread
    page_top, page_h = 228.0, 500.0
    card_h = (page_h - 3 * gap) / 4
    x0, cw = 100.0, 580.0
    cards_in = seg(lt, 0.05, 0.4)
    hl = ease_io(seg(lt, 1.35, 1.75))
    for i, (label, color, cid) in enumerate(CHUNKS):
        y = page_top + i * (card_h + gap)
        is_best = i == 1
        ca = cards_in * (1.0 if not is_best else 1.0)
        border = color
        glow = 0.85 * hl if is_best else 0.25
        c.rect(
            x0,
            y,
            cw,
            card_h,
            border,
            fill=PANEL,
            fill_a=0.9,
            radius=20,
            a=ca * (1.0 if not is_best else 1.0),
            glow=glow,
        )
        c.rect(
            x0 + 14, y + 16, 6, card_h - 32, color, fill=color, fill_a=0.95, width=0, radius=3, a=ca
        )
        c.text(x0 + 38, y + 18, cid, 18, MUTED, kind="mono", a=ca * 0.9)
        size = 28 if i == 0 else 25
        kind = "sans" if i == 0 else "semibold"
        bold = i == 0
        c.text(
            x0 + 38,
            y + card_h / 2 + 9,
            label,
            size,
            CREAM if (i != 0 and not is_best) else (CREAM if i == 0 else mix(CREAM, TEAL, 0.15)),
            kind=kind,
            bold=bold,
            anchor="lm",
            a=ca,
        )
    if hl > 0:
        pill(
            c,
            x0 + cw - 112,
            196,
            "matches question",
            TEAL,
            size=20,
            pad_x=16,
            h=36,
            a=hl,
        )
    c.text(
        390,
        798,
        "split at natural boundaries  ·  keep metadata",
        22,
        MUTED,
        anchor="ma",
        a=seg(lt, 0.9, 1.3),
    )

    # Curved feeds from chunks into the network input layer
    flow_a = seg(lt, 1.5, 1.9) * (1.0 - seg(lt, 4.25, 4.7))
    if flow_a > 0:
        for i in range(4):
            cy = page_top + i * (card_h + gap) + card_h / 2
            p0 = (x0 + cw + 8, cy)
            p2 = NET_LAYERS[0][i % 4]
            p1 = (800, (cy + p2[1]) / 2)
            dotted_curve(c, p0, p1, p2, CHUNKS[i][1], n=14, r=2.4, a=0.35 * flow_a)
            if lt > 1.8:
                u = ((lt - 1.8) / 1.45 + i * 0.21) % 1.0
                px, py = qbez(p0, p1, p2, u)
                c.circle(
                    px,
                    py,
                    6.5,
                    CHUNKS[i][1],
                    fill=CHUNKS[i][1],
                    fill_a=1.0,
                    width=0,
                    a=flow_a,
                    glow=0.9,
                )

    # Neural network
    net_a = seg(lt, 0.85, 1.3)
    if net_a > 0:
        for li, i, j in NET_EDGES:
            p0 = NET_LAYERS[li][i]
            p1 = NET_LAYERS[li + 1][j]
            wave = max(0.0, math.sin(lt * 2.6 - li * 0.9 - (i * 0.55 + j * 0.35))) ** 8
            wave2 = max(0.0, math.sin(lt * 2.6 + 1.7 - li * 0.9 - (i * 0.4 + j * 0.6))) ** 8
            pulse = max(wave, wave2 * 0.85)
            c.line(
                [p0, p1],
                mix(BLUE, TEAL, pulse * 0.6),
                width=2.0 + 2.0 * pulse,
                a=net_a * (0.16 + 0.62 * pulse),
                glow=pulse,
            )
        act_layers = [seg(lt, 0.85, 1.1), seg(lt, 1.35, 1.6), seg(lt, 1.85, 2.1)]
        for li, layer in enumerate(NET_LAYERS):
            for j, (nx, ny) in enumerate(layer):
                act = max(0.0, math.sin(lt * 3.1 - li * 1.1 + j * 0.55)) ** 4
                c.circle(
                    nx,
                    ny,
                    13,
                    mix(BLUE, YELLOW, act * 0.6),
                    fill=mix(PANEL, BLUE, 0.25 + 0.45 * act),
                    fill_a=0.95,
                    width=2.5,
                    a=net_a * act_layers[li],
                    glow=act * 0.8,
                )
        c.text(1020, 742, "embedding model", 23, MUTED, anchor="ma", a=net_a * 0.95)

    # Arrow network -> embedding card
    arr_a = seg(lt, 3.1, 3.4)
    if arr_a > 0:
        arrow(c, (1182, 480), (1300, 480), TEAL, width=4, head=18, a=arr_a, glow=0.7)

    # Embedding vector card
    card_in = ease_out(seg(lt, 3.15, 3.75))
    card_a = seg(lt, 3.15, 3.5)
    cx0 = 1322 + (1 - card_in) * 30
    cy0 = 246.0
    c.rect(
        cx0, cy0, 468, 534, TEAL, fill=PANEL, fill_a=0.92, radius=24, a=card_a, glow=0.75 * card_a
    )
    c.text(cx0 + 34, cy0 + 30, "embedding", 30, TEAL, bold=True, a=card_a)
    c.text(cx0 + 434, cy0 + 36, "vector", 20, MUTED, kind="mono", anchor="ra", a=card_a * 0.9)
    c.line([(cx0 + 34, cy0 + 82), (cx0 + 434, cy0 + 82)], GRID, width=2, a=card_a)
    for i, val in enumerate(VECTOR_VALUES):
        ra = seg(lt, 3.55 + i * 0.055, 3.85 + i * 0.055)
        row_y = cy0 + 112 + i * 46
        positive = not val.startswith("-")
        col = TEAL if positive else RED
        c.rect(cx0 + 38, row_y + 4, 14, 22, col, fill=col, fill_a=0.85, width=0, radius=4, a=ra)
        c.text(cx0 + 72, row_y + 15, val, 28, col, kind="mono", anchor="lm", a=ra)
        bar_w = 24 + min(1.0, abs(float(val))) * 130
        c.rect(
            cx0 + 190,
            row_y + 10,
            bar_w,
            10,
            col,
            fill=col,
            fill_a=0.5,
            width=0,
            radius=5,
            a=ra * 0.9,
        )
    c.text(cx0 + 234, cy0 + 490, "meaning, as numbers", 23, MUTED, anchor="ma", a=card_a * 0.95)

    c.text(
        960,
        872,
        "similar meaning  →  nearby vectors",
        27,
        CREAM,
        kind="semibold",
        anchor="ma",
        a=seg(lt, 4.35, 4.75),
    )


# ---------------------------------------------------------------------------
# Beat 2: Vector space + cosine similarity
# ---------------------------------------------------------------------------


def scene_vector(c: Canvas, t: float) -> None:
    m = fade(t, 11.0, 17.0, 0.3, 0.3)
    c.master = m
    lt = t - 11.0

    ox, oy = 400.0, 790.0
    plot_a = seg(lt, 0.05, 0.5)
    c.text(400, 158, "vector space", 28, BLUE, bold=True, a=plot_a)
    # dotted grid
    for gx in range(400, 1150, 94):
        for gy in range(220, 800, 95):
            if gx == 400 or gy == 790:
                continue
            c.circle(gx, gy, 2.0, GRID, fill=GRID, fill_a=0.85, width=0, a=plot_a * 0.9)
    arrow(c, (ox, oy), (1165, oy), MUTED, width=2.5, head=16, a=plot_a * 0.85)
    arrow(c, (ox, oy), (ox, 198), MUTED, width=2.5, head=16, a=plot_a * 0.85)

    # Background chunk points
    points = [
        ("shipping", (720, 600), BLUE),
        ("warranty", (740, 268), PURPLE),
        ("returns", (885, 552), YELLOW),
        ("receipt", (610, 700), BLUE),
    ]
    for i, (label, (px, py), col) in enumerate(points):
        pa = seg(lt, 0.35 + i * 0.09, 0.65 + i * 0.09)
        c.line([(ox, oy), (px, py)], col, width=1.5, a=pa * 0.16)
        c.circle(px, py, 8, col, fill=col, fill_a=0.75, width=0, a=pa)
        c.text(px + 14, py - 12, label, 22, MUTED, a=pa * 0.95)

    # c vector (matching chunk)
    c_a = 0.25
    c_len = 480.0
    c_tip = (ox + c_len * math.cos(c_a), oy - c_len * math.sin(c_a))
    ca = seg(lt, 0.55, 1.0)
    arrow(c, (ox, oy), c_tip, TEAL, width=5, head=22, a=ca, glow=0.9)
    c.circle(c_tip[0], c_tip[1], 12, TEAL, fill=TEAL, fill_a=0.9, width=0, a=ca, glow=1.0)
    c.text(c_tip[0] + 18, c_tip[1] - 52, "c · refund chunk", 24, TEAL, kind="semibold", a=ca)

    # q vector rotates toward c between lt 2.1 and 3.6
    rotate = ease_io(seg(lt, 2.1, 3.6))
    q_a = 1.15 + (0.65 - 1.15) * rotate
    q_len = 500.0
    q_tip = (ox + q_len * math.cos(q_a), oy - q_len * math.sin(q_a))
    qa = seg(lt, 0.75, 1.2)
    arrow(c, (ox, oy), q_tip, YELLOW, width=5, head=22, a=qa, glow=0.9)
    c.circle(q_tip[0], q_tip[1], 12, YELLOW, fill=YELLOW, fill_a=0.9, width=0, a=qa, glow=1.0)
    c.text(
        q_tip[0] - 8, q_tip[1] - 52, "q · question", 24, YELLOW, kind="semibold", anchor="ma", a=qa
    )

    # angle arc + theta
    arc_a = seg(lt, 1.15, 1.5)
    if arc_a > 0:
        c.arc(ox, oy, 132, c_a, q_a, CREAM, width=3.5, a=0.9 * arc_a)
        mid = (c_a + q_a) / 2
        tx = ox + 168 * math.cos(mid)
        ty = oy - 168 * math.sin(mid)
        c.text(tx, ty, "θ", 38, CREAM, bold=True, anchor="mm", a=arc_a)
        if lt > 3.75:
            c.text(
                ox + 40,
                oy + 44,
                "small angle  →  high similarity",
                24,
                TEAL,
                kind="semibold",
                a=seg(lt, 3.75, 4.05),
            )

    # Right panel: cosine similarity
    panel_in = ease_out(seg(lt, 0.35, 0.85))
    pa = seg(lt, 0.35, 0.75)
    px0 = 1230 + (1 - panel_in) * 24
    py0 = 205.0
    c.rect(px0, py0, 590, 620, BLUE, fill=PANEL, fill_a=0.92, radius=26, a=pa, glow=0.5 * pa)
    c.text(px0 + 36, py0 + 34, "cosine similarity", 31, CREAM, bold=True, a=pa)
    c.text(px0 + 36, py0 + 98, "cos(θ) = (q · c) / (‖q‖ ‖c‖)", 27, CREAM, kind="sans", a=pa)
    c.text(px0 + 36, py0 + 144, "compares direction, not length", 22, MUTED, a=pa * 0.95)
    c.line([(px0 + 36, py0 + 188), (px0 + 554, py0 + 188)], GRID, width=2, a=pa)

    diff = q_a - c_a
    score = math.cos(diff)
    score_a = seg(lt, 1.1, 1.4)
    c.text(px0 + 36, py0 + 216, "SIMILARITY", 21, MUTED, bold=True, anchor="la", a=score_a)
    score_color = mix(YELLOW, TEAL, seg(score, 0.62, 0.92))
    c.text(px0 + 34, py0 + 246, f"{score:.2f}", 84, score_color, bold=True, a=score_a)
    # score bar
    bx, by, bw, bh = px0 + 36, py0 + 382, 518, 24
    c.rect(bx, by, bw, bh, GRID, fill=GRID, fill_a=0.8, width=0, radius=12, a=score_a)
    c.rect(
        bx,
        by,
        max(18, bw * score),
        bh,
        score_color,
        fill=score_color,
        fill_a=0.95,
        width=0,
        radius=12,
        a=score_a,
        glow=0.8 * score_a,
    )
    c.text(bx, by + 38, "0.0", 19, MUTED, kind="mono", a=score_a * 0.9)
    c.text(bx + bw, by + 38, "1.0", 19, MUTED, kind="mono", anchor="ra", a=score_a * 0.9)

    done = seg(lt, 3.65, 3.95)
    if done > 0:
        pill(c, px0 + 295, py0 + 520, "nearest chunk found", TEAL, size=24, pad_x=24, h=48, a=done)
    c.text(
        px0 + 295,
        py0 + 575,
        "same direction = similar meaning",
        22,
        MUTED,
        anchor="ma",
        a=pa * 0.95,
    )


# ---------------------------------------------------------------------------
# Beat 3: Vector database retrieval
# ---------------------------------------------------------------------------


QUERY_RESULTS = [
    ("Refunds are allowed within 30 days", "refund_policy.md · chunk 2", "0.92", "[1]", YELLOW),
    ("Exchanges require a receipt.", "returns.md · chunk 1", "0.81", "[2]", BLUE),
    ("Shipping takes 3–5 business days.", "shipping.md · chunk 1", "0.74", "[3]", PURPLE),
]


def scene_retrieve(c: Canvas, t: float) -> None:
    m = fade(t, 17.0, 22.0, 0.3, 0.3)
    c.master = m
    lt = t - 17.0

    # Database cylinder
    db_a = seg(lt, 0.05, 0.5)
    cx, rx, ry = 455.0, 205.0, 46.0
    top_y, bot_y = 350.0, 702.0
    # pulse rings
    for k in range(3):
        u = (lt * 0.45 + k / 3.0) % 1.0
        if db_a > 0.5:
            grow = 12 + 46 * u
            c.rect(
                250 - grow * 0.5,
                286 - grow * 0.35,
                470 + grow,
                466 + grow * 0.7,
                BLUE,
                fill=BLUE,
                fill_a=0.0,
                width=2.5,
                radius=70,
                a=(1.0 - u) * 0.32 * db_a,
            )
    c.text(cx, 236, "PostgreSQL + pgvector", 33, BLUE, bold=True, anchor="ma", a=db_a)

    # body fill
    body_fill_a = 0.95 * db_a
    c.ellipse(cx, bot_y, rx, ry, BLUE, fill=PANEL, fill_a=body_fill_a, width=3, a=db_a)
    c.d.rectangle(
        [(cx - rx) * SS, top_y * SS, (cx + rx) * SS, bot_y * SS],
        fill=mix(BG, PANEL, clamp01(body_fill_a * db_a * m)),
    )
    c.line([(cx - rx, top_y), (cx - rx, bot_y)], BLUE, width=3, a=db_a)
    c.line([(cx + rx, top_y), (cx + rx, bot_y)], BLUE, width=3, a=db_a)
    c.ellipse(
        cx, top_y, rx, ry, BLUE, fill=mix(PANEL, BLUE, 0.12), fill_a=body_fill_a, width=3.5, a=db_a
    )
    for ly in (462.0, 570.0):
        box = [(cx - rx) * SS, (ly - ry) * SS, (cx + rx) * SS, (ly + ry) * SS]
        c.d.arc(box, start=0, end=180, fill=c.col(BLUE, db_a * 0.55), width=int(2.5 * SS))

    # floating vector points inside the database
    if db_a > 0:
        for k in range(16):
            ang = k * 2.399
            px = cx + math.sin(ang * 1.7 + lt * 0.35) * (rx * 0.62)
            py = 430 + ((k * 47 + lt * 18) % 240)
            col = (TEAL, YELLOW, BLUE, PURPLE)[k % 4]
            tw = 0.45 + 0.35 * math.sin(lt * 2.0 + k)
            c.circle(
                px, py, 5.0 + (k % 3), col, fill=col, fill_a=0.85, width=0, a=db_a * tw, glow=0.5
            )

    c.text(cx, 786, "vector index  ·  nearest neighbours", 22, MUTED, anchor="ma", a=db_a * 0.95)

    # streaming particles from database to result rows
    row_x, row_w, row_h = 995.0, 810.0, 140.0
    row_ys = [312.0, 472.0, 632.0]
    stream_a = seg(lt, 0.65, 1.0) * (1.0 - seg(lt, 3.1, 3.5))
    if stream_a > 0:
        for i, (_, _, _, _tag, col) in enumerate(QUERY_RESULTS):
            ty = row_ys[i] + row_h / 2
            p0 = (cx + rx + 12, 430 + i * 70)
            p1 = (810, 330 + i * 120)
            p2 = (row_x - 14, ty)
            dotted_curve(c, p0, p1, p2, col, n=16, r=2.6, a=0.28 * stream_a)
            u = ((lt - 0.85) / 1.05 + i * 0.24) % 1.0
            sx, sy = qbez(p0, p1, p2, u)
            c.circle(sx, sy, 7.5, col, fill=col, fill_a=1.0, width=0, a=stream_a, glow=1.0)

    # Results panel
    res_in = ease_out(seg(lt, 0.15, 0.65))
    ra = seg(lt, 0.15, 0.55)
    rx0 = 960 + (1 - res_in) * 26
    ry0 = 195.0
    c.rect(rx0, ry0, 880, 705, BLUE, fill=PANEL, fill_a=0.92, radius=26, a=ra, glow=0.45 * ra)
    c.text(rx0 + 38, ry0 + 34, "Top-K nearest chunks", 31, CREAM, bold=True, a=ra)
    c.text(rx0 + 842, ry0 + 38, "k = 3", 26, YELLOW, kind="mono", anchor="ra", a=ra)

    for i, (text, meta, score, tag, col) in enumerate(QUERY_RESULTS):
        r_in = ease_out(seg(lt, 0.95 + i * 0.42, 1.35 + i * 0.42))
        r_a = seg(lt, 0.95 + i * 0.42, 1.3 + i * 0.42)
        ry = row_ys[i]
        rxx = row_x + (1 - r_in) * 28
        best = i == 0
        glow = 0.75 * r_a if best else 0.15 * r_a
        if best and lt > 2.7:
            glow = (0.75 + 0.25 * math.sin(lt * 4.2)) * r_a
        c.rect(
            rxx,
            ry,
            row_w,
            row_h,
            col if best else BLUE,
            fill=PANEL,
            fill_a=0.9,
            radius=18,
            a=r_a,
            glow=glow,
        )
        # rank badge
        c.circle(rxx + 44, ry + row_h / 2, 22, col, fill=col, fill_a=0.16, width=2.5, a=r_a)
        c.text(rxx + 44, ry + row_h / 2, str(i + 1), 24, col, bold=True, anchor="mm", a=r_a)
        c.text(rxx + 88, ry + 30, text, 28, CREAM, kind="semibold", a=r_a)
        c.text(rxx + 88, ry + 84, meta, 21, MUTED, kind="mono", a=r_a * 0.95)
        c.text(rxx + 790, ry + 34, f"sim {score}", 24, col, kind="mono", anchor="ra", a=r_a)
        # citation chip
        pill(c, rxx + 744, ry + 94, tag, col, size=24, pad_x=18, h=42, a=r_a)

    c.text(
        rx0 + 440,
        ry0 + 654,
        "closest vectors  →  ranked chunks, each with a citation",
        23,
        MUTED,
        anchor="ma",
        a=seg(lt, 1.7, 2.1),
    )


# ---------------------------------------------------------------------------
# Beat 4: Grounded answer + citation link
# ---------------------------------------------------------------------------


def scene_ground(c: Canvas, t: float) -> None:
    m = fade(t, 22.0, 27.0, 0.3, 0.3)
    c.master = m
    lt = t - 22.0

    # Context panel
    ctx_a = seg(lt, 0.05, 0.45)
    c.rect(60, 200, 570, 645, BLUE, fill=PANEL, fill_a=0.92, radius=24, a=ctx_a, glow=0.45 * ctx_a)
    c.text(95, 232, "CONTEXT · evidence only", 25, BLUE, bold=True, a=ctx_a)
    c.text(596, 237, "top_k = 2", 21, MUTED, kind="mono", anchor="ra", a=ctx_a * 0.9)

    linked = seg(lt, 3.2, 3.7)
    link_pulse = 0.65 + 0.35 * math.sin(t * 5.0) if linked > 0 else 0.0
    # source card [1]
    c1_glow = 0.25 + (0.6 * link_pulse * linked)
    c.rect(
        95,
        292,
        500,
        210,
        YELLOW if linked > 0 else BLUE,
        fill=PANEL,
        fill_a=0.92,
        radius=18,
        a=ctx_a,
        glow=c1_glow,
    )
    pill(c, 142, 332, "[1]", YELLOW, size=22, pad_x=16, h=38, a=ctx_a)
    c.text(120, 372, "Refunds are allowed within", 28, CREAM, kind="semibold", a=ctx_a)
    c.text(120, 414, "30 days of purchase.", 28, CREAM, kind="semibold", a=ctx_a)
    c.text(120, 462, "refund_policy.md · chunk 2", 20, MUTED, kind="mono", a=ctx_a * 0.95)
    # source card [2]
    c.rect(95, 532, 500, 186, BLUE, fill=PANEL, fill_a=0.92, radius=18, a=ctx_a, glow=0.2 * ctx_a)
    pill(c, 142, 572, "[2]", BLUE, size=22, pad_x=16, h=38, a=ctx_a)
    c.text(120, 610, "Exchanges require a receipt.", 28, CREAM, kind="semibold", a=ctx_a)
    c.text(120, 662, "returns.md · chunk 1", 20, MUTED, kind="mono", a=ctx_a * 0.95)

    # context -> LLM chevrons
    ch_a = seg(lt, 0.55, 0.95)
    if ch_a > 0:
        for k in range(3):
            u = (lt * 0.9 + k / 3.0) % 1.0
            x = 640 + u * 110
            c.line(
                [(x, 470), (x + 14, 500), (x, 530)],
                BLUE,
                width=4,
                a=ch_a * (0.25 + 0.75 * math.sin(u * math.pi)),
                glow=0.5,
            )

    # LLM block
    llm_a = seg(lt, 0.4, 0.85)
    generating = seg(lt, 1.3, 1.6) * (1.0 - seg(lt, 3.0, 3.2))
    gen_pulse = generating * (0.5 + 0.5 * math.sin(t * 9.0))
    c.rect(
        770,
        355,
        300,
        295,
        PURPLE,
        fill=PANEL,
        fill_a=0.93,
        radius=24,
        a=llm_a,
        glow=0.5 * llm_a + 0.5 * gen_pulse,
    )
    # chip icon
    c.rect(885, 398, 70, 70, PURPLE, fill=PURPLE, fill_a=0.12, width=2.8, radius=12, a=llm_a)
    c.rect(907, 420, 26, 26, PURPLE, fill=PURPLE, fill_a=0.35, width=0, radius=5, a=llm_a)
    for k in range(4):
        off = 14 + k * 14
        c.line([(885, 398 + off), (871, 398 + off)], PURPLE, width=2.5, a=llm_a * 0.85)
        c.line([(955, 398 + off), (969, 398 + off)], PURPLE, width=2.5, a=llm_a * 0.85)
        c.line([(885 + off, 398), (885 + off, 384)], PURPLE, width=2.5, a=llm_a * 0.85)
        c.line([(885 + off, 468), (885 + off, 482)], PURPLE, width=2.5, a=llm_a * 0.85)
    c.text(920, 508, "LLM", 40, PURPLE, bold=True, anchor="ma", a=llm_a)
    c.text(920, 562, "answer from context only", 20, MUTED, anchor="ma", a=llm_a * 0.95)
    c.text(920, 688, "generation", 21, MUTED, anchor="ma", a=llm_a * 0.9)

    # LLM -> answer arrow
    arrow(c, (1082, 500), (1192, 500), TEAL, width=4, head=18, a=seg(lt, 0.8, 1.1), glow=0.7)

    # Answer card
    ans_in = ease_out(seg(lt, 0.7, 1.2))
    ans_a = seg(lt, 0.7, 1.05)
    ax = 1203 + (1 - ans_in) * 24
    ay = 248.0
    c.rect(ax, ay, 660, 505, TEAL, fill=PANEL, fill_a=0.92, radius=24, a=ans_a, glow=0.55 * ans_a)
    c.text(ax + 36, ay + 32, "GROUNDED ANSWER", 24, TEAL, bold=True, a=ans_a)

    s1 = "Refunds are allowed within"
    s2 = "30 days of purchase. "
    full_plain = s1 + " " + s2 + "[1]"
    total = len(full_plain)
    frac = ease_io(seg(lt, 1.35, 3.05))
    n = int(round(total * frac))
    line1_vis = s1[: min(n, len(s1))]
    rem = max(0, n - len(s1) - 1)
    line2_vis = s2[: min(rem, len(s2))]
    show_cite = n >= len(full_plain)
    txt_col = CREAM
    ty1, ty2 = ay + 104, ay + 160
    if line1_vis:
        c.text(ax + 36, ty1, line1_vis, 37, txt_col, kind="semibold", a=ans_a)
    if line2_vis:
        c.text(ax + 36, ty2, line2_vis, 37, txt_col, kind="semibold", a=ans_a)
    if 0 < frac < 1:
        # blinking cursor at the current typing position
        if rem <= len(s2):
            cx_cur = ax + 36 + c.text_w(line2_vis, 37, "semibold")
            cy_cur = ty2 + 2
        else:
            cx_cur = ax + 36 + c.text_w(line1_vis, 37, "semibold")
            cy_cur = ty1 + 2
        c.rect(cx_cur + 2, cy_cur, 4, 42, TEAL, fill=TEAL, fill_a=1.0, width=0, radius=2, a=ans_a)
    cite_pos = None
    if show_cite:
        lw2 = c.text_w(s2, 37, "semibold")
        ccx = ax + 36 + lw2 + 34
        ccy = ty2 + 22
        cite_a = ans_a * (1.0 + 0.0)
        cite_glow = 0.8 + 0.3 * math.sin(t * 6.0)
        c.rect(
            ccx - 30,
            ccy - 22,
            60,
            44,
            YELLOW,
            fill=YELLOW,
            fill_a=0.16,
            width=2.8,
            radius=11,
            a=cite_a,
            glow=cite_glow,
        )
        c.text(ccx, ccy, "[1]", 27, YELLOW, kind="mono", bold=True, anchor="mm", a=cite_a)
        cite_pos = (ccx, ccy)
    c.line([(ax + 36, ay + 242), (ax + 624, ay + 242)], GRID, width=2, a=ans_a)
    c.text(ax + 36, ay + 272, "Every claim is traceable.", 25, MUTED, a=ans_a * seg(lt, 2.6, 3.0))
    if seg(lt, 3.0, 3.3) > 0:
        src_a = seg(lt, 3.0, 3.3)
        c.text(ax + 36, ay + 322, "source:", 22, MUTED, a=ans_a * src_a)
        src_w = c.text_w("source:", 22)
        pill_w = c.text_w("refund_policy.md · chunk 2", 20, "mono", True) + 32
        pill(
            c,
            ax + 36 + src_w + 16 + pill_w / 2,
            ay + 338,
            "refund_policy.md · chunk 2",
            YELLOW,
            size=20,
            pad_x=16,
            h=38,
            a=src_a,
        )
    c.text(ax + 330, ay + 458, "answers only from evidence", 22, MUTED, anchor="ma", a=ans_a * 0.9)

    # Citation curve from answer [1] back to context source [1]
    link = ease_io(seg(lt, 3.05, 3.75))
    if link > 0 and cite_pos is not None:
        # Leave the citation chip straight up so the curve clears the answer
        # text and header, then arcs across to the source card.
        p0 = (cite_pos[0] + 22, cite_pos[1] - 18)
        p1 = (cite_pos[0] + 120, 18)
        p2 = (598, 352)
        pts = []
        steps = 60
        for i in range(steps + 1):
            u = (i / steps) * link
            pts.append(qbez(p0, p1, p2, u))
        if len(pts) >= 2:
            c.line(pts, YELLOW, width=4, glow=1.0)
            tip = pts[-1]
            prev = pts[-2]
            dx, dy = tip[0] - prev[0], tip[1] - prev[1]
            ang = math.atan2(dy, dx)
            hl = 17
            c.polygon(
                [
                    tip,
                    (tip[0] - hl * math.cos(ang - 0.45), tip[1] - hl * math.sin(ang - 0.45)),
                    (tip[0] - hl * math.cos(ang + 0.45), tip[1] - hl * math.sin(ang + 0.45)),
                ],
                YELLOW,
            )
            c.circle(tip[0], tip[1], 5.5, YELLOW, fill=YELLOW, fill_a=1.0, width=0, glow=1.0)
        if link > 0.92:
            c.text(
                1080,
                136,
                "citation links to its source",
                24,
                YELLOW,
                kind="semibold",
                anchor="ma",
                a=seg(link, 0.92, 1.0),
            )


# ---------------------------------------------------------------------------
# Beat 5: Abstain + end card
# ---------------------------------------------------------------------------


def scene_outro(c: Canvas, t: float) -> None:
    m = fade(t, 27.0, 30.0, 0.25, 0.35)
    c.master = m
    lt = t - 27.0

    # Sub-scene A: abstain
    a_fade = 1.0 - seg(lt, 1.35, 1.65)
    if a_fade > 0:
        prev_master = c.master
        c.master = prev_master * a_fade
        c.text(960, 292, "no supporting evidence", 28, MUTED, anchor="ma", a=seg(lt, 0.05, 0.3))
        card_in = ease_out(seg(lt, 0.05, 0.4))
        cy = 352 + (1 - card_in) * 16
        c.rect(
            430,
            cy,
            1060,
            230,
            RED,
            fill=PANEL,
            fill_a=0.92,
            radius=24,
            a=seg(lt, 0.05, 0.35),
            glow=0.55,
        )
        c.text(
            960,
            cy + 115,
            "Refunds are always free for life.",
            46,
            mix(CREAM, RED, 0.15),
            kind="semibold",
            anchor="mm",
            a=seg(lt, 0.1, 0.4),
        )
        tw = c.text_w("Refunds are always free for life.", 46, "semibold")
        strike = ease_io(seg(lt, 0.35, 0.75))
        if strike > 0:
            sx0 = 960 - tw / 2 - 24
            c.line([(sx0, cy + 118), (sx0 + (tw + 48) * strike, cy + 118)], RED, width=5, glow=0.0)
        # red X badge
        xbx, xby = 1408, cy + 115
        xa = seg(lt, 0.55, 0.85)
        if xa > 0:
            c.circle(xbx, xby, 34, RED, fill=RED, fill_a=0.16, width=4, a=xa, glow=0.8)
            c.line([(xbx - 14, xby - 14), (xbx + 14, xby + 14)], RED, width=5, a=xa)
            c.line([(xbx - 14, xby + 14), (xbx + 14, xby - 14)], RED, width=5, a=xa)
        ab = seg(lt, 0.72, 1.0)
        if ab > 0:
            pill(
                c,
                960,
                648,
                "model abstains instead of guessing",
                YELLOW,
                size=28,
                pad_x=28,
                h=56,
                a=ab,
                kind="semibold",
            )
        c.master = prev_master

    # Sub-scene B: end card
    if lt > 1.45:
        ea = ease_out(seg(lt, 1.5, 1.95))
        ey = 400 + (1 - ea) * 16
        rich_text(
            c,
            960,
            ey,
            [("RAG", BLUE), ("Forge", TEAL)],
            100,
            a=ea,
        )
        ul = ease_io(seg(lt, 1.7, 2.15))
        if ul > 0:
            c.line(
                [(960 - 215 * ul, ey + 128), (960 + 215 * ul, ey + 128)], BLUE, width=5, glow=1.0
            )
        c.text(
            960,
            ey + 170,
            "Grounded answers, with citations.",
            42,
            CREAM,
            kind="light",
            anchor="ma",
            a=seg(lt, 1.85, 2.25),
        )
        feats = [("chunk", BLUE), ("embed", TEAL), ("retrieve", YELLOW), ("cite", PURPLE)]
        for i, (label, col) in enumerate(feats):
            fa = ease_out(seg(lt, 2.0 + i * 0.07, 2.3 + i * 0.07))
            fx = 960 + (i - 1.5) * 190
            fy = ey + 292 + (1 - fa) * 12
            c.rect(
                fx - 78, fy - 27, 156, 54, col, fill=col, fill_a=0.12, width=2.5, radius=27, a=fa
            )
            c.circle(fx - 50, fy, 6, col, fill=col, fill_a=1.0, width=0, a=fa)
            c.text(fx + 10, fy, label, 24, col, kind="semibold", anchor="mm", a=fa)
        c.text(
            960, 870, "A 30-second visual explainer", 22, MUTED, anchor="ma", a=seg(lt, 2.15, 2.5)
        )


# ---------------------------------------------------------------------------
# Frame composition
# ---------------------------------------------------------------------------


def render_frame(t: float) -> Image.Image:
    img = BG_IMG.copy()
    c = Canvas(img, 1.0)
    draw_ambient(c, t)
    if t < 5.2:
        scene_intro(c, t)
    elif t < 11.0:
        scene_embed(c, t)
    elif t < 17.0:
        scene_vector(c, t)
    elif t < 22.0:
        scene_retrieve(c, t)
    elif t < 27.0:
        scene_ground(c, t)
    else:
        scene_outro(c, t)
    draw_chrome(c, t)
    # final fade to black
    fade_out = seg(t, 29.72, 30.0)
    if fade_out > 0:
        img = Image.blend(img, Image.new("RGB", img.size, (0, 0, 0)), fade_out)
    return img.resize((W, H), Image.Resampling.LANCZOS)


# ---------------------------------------------------------------------------
# Audio: neural narration + ambient synthesized score
# ---------------------------------------------------------------------------


async def _synthesize_beats() -> list[Path]:
    import edge_tts

    BUILD.mkdir(parents=True, exist_ok=True)
    fitted: list[Path] = []
    for i, (start, end, text) in enumerate(NARRATION):
        slot = end - start
        rate = 8
        raw = BUILD / f"beat{i}.mp3"
        for _ in range(4):
            comm = edge_tts.Communicate(text, VOICE, rate=f"+{rate}%")
            await comm.save(str(raw))
            dur = _media_duration(raw)
            if dur <= slot - 0.06:
                break
            rate = min(30, rate + max(3, int(math.ceil((dur / (slot - 0.06) - 1.0) * 100)) + 2))
        # decode to 44.1k mono s16 wav, optionally time-compress slightly
        wav_path = BUILD / f"beat{i}.wav"
        tempo = max(1.0, dur / (slot - 0.06)) if dur > slot - 0.06 else 1.0
        cmd = [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw)]
        if tempo > 1.001:
            cmd += ["-filter:a", f"atempo={min(tempo, 1.5):.4f}"]
        cmd += ["-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)]
        subprocess.run(cmd, check=True)
        fitted.append(wav_path)
        print(
            f"beat {i}: raw {dur:.2f}s slot {slot:.2f}s rate +{rate}% tempo {tempo:.2f}", flush=True
        )
    return fitted


def _media_duration(path: Path) -> float:
    cmd = [FFMPEG, "-hide_banner", "-i", str(path), "-f", "null", "-"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    for line in proc.stderr.splitlines():
        if "Duration:" in line:
            stamp = line.split("Duration:")[1].split(",")[0].strip()
            hh, mm, ss = stamp.split(":")
            return int(hh) * 3600 + int(mm) * 60 + float(ss)
    raise RuntimeError(f"Could not determine duration for {path}")


def _read_mono_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getframerate() == SR and wf.getsampwidth() == 2
        data = (
            np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
            / 32768.0
        )
    return data


def _make_music(duration: float | None = None) -> np.ndarray:
    total = DURATION if duration is None else duration
    n = int(SR * total)
    t = np.arange(n, dtype=np.float32) / SR
    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)

    # Warm, slow chord progression (Am9 - Fmaj7 - Cmaj7 - G6), 4 equal chords.
    chords = [
        (110.00, [220.00, 261.63, 329.63, 392.00, 493.88]),
        (87.31, [174.61, 220.00, 261.63, 329.63]),
        (130.81, [196.00, 261.63, 329.63, 392.00]),
        (98.00, [196.00, 246.94, 293.66, 329.63]),
    ]
    chord_len = total / len(chords)
    for ci, (bass, notes) in enumerate(chords):
        t0, t1 = ci * chord_len, (ci + 1) * chord_len
        env = np.clip((t - t0) / 1.1, 0, 1) * np.clip((t1 - t) / 1.1, 0, 1)
        env = np.sin(env * math.pi / 2) ** 2
        mask = (t >= t0) & (t <= t1)
        local = t[mask] - t0
        pad = np.zeros_like(local)
        for k, f in enumerate(notes):
            for det, _pan in ((-0.16, 0.35), (0.16, 0.65)):
                ff = f + det * 0.55
                vib = 0.0025 * np.sin(2 * math.pi * (0.17 + k * 0.03) * local + k)
                wave_k = np.sin(2 * math.pi * ff * local + vib * 6.0) + 0.22 * np.sin(
                    2 * math.pi * 2 * ff * local
                )
                pad += wave_k * (0.8 - 0.08 * k)
        pad = pad / max(1, len(notes) * 2)
        soft_bass = (
            0.32
            * np.sin(2 * math.pi * bass * local)
            * (0.75 + 0.25 * np.sin(2 * math.pi * 0.11 * local))
        )
        e = env[mask]
        left[mask] += (pad * 0.75 + soft_bass) * e
        right[mask] += (pad * 0.75 + soft_bass) * e

    # Gentle plucked arpeggio, eighth notes at 72 bpm.
    pluck_notes = [
        440.0,
        493.88,
        523.25,
        659.25,
        587.33,
        523.25,
        493.88,
        440.0,
        392.0,
        440.0,
        523.25,
        587.33,
    ]
    step = 60.0 / 72.0 / 2.0
    k = 0
    tt = step * 0.5
    while tt < total - 0.3:
        idx = k % len(pluck_notes)
        f = pluck_notes[idx]
        dur = 1.0
        start = int(tt * SR)
        length = min(int(dur * SR), n - start)
        if length > 0:
            lt = np.arange(length, dtype=np.float32) / SR
            pluck = np.sin(2 * math.pi * f * lt) * np.exp(-lt * 3.8) * 0.12
            pluck *= np.clip(lt / 0.01, 0, 1)
            pan = 0.35 if idx % 2 == 0 else 0.65
            left[start : start + length] += pluck * (1 - pan)
            right[start : start + length] += pluck * pan
        tt += step
        k += 1

    # Master fade in/out.
    master = np.clip(t / 1.5, 0, 1) * np.clip((total - t) / 1.6, 0, 1)
    left *= master * 0.55
    right *= master * 0.55
    return np.stack([left, right], axis=1)


def build_audio() -> Path:
    fitted = asyncio.run(_synthesize_beats())
    narration = np.zeros((int(SR * DURATION), 2), dtype=np.float32)
    for i, wav_path in enumerate(fitted):
        clip = _read_mono_wav(wav_path)
        start = int(NARRATION[i][0] * SR)
        end = min(start + len(clip), len(narration))
        clip = clip[: end - start] * 0.95
        narration[start:end, 0] += clip
        narration[start:end, 1] += clip
    music = _make_music()
    # duck music very slightly under narration
    env = np.abs(narration[:, 0])
    win = int(0.05 * SR)
    kernel = np.ones(win, dtype=np.float32) / win
    smooth = np.convolve(env, kernel, mode="same")
    duck = 1.0 - 0.45 * np.clip(smooth * 7.0, 0, 1)
    mix = narration + music * duck[:, None]
    peak = float(np.max(np.abs(mix)))
    if peak > 0.92:
        mix *= 0.92 / peak
    out = BUILD / "soundtrack.wav"
    pcm = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return out


# ---------------------------------------------------------------------------
# Video render
# ---------------------------------------------------------------------------


def render_preview() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    times = [1.4, 4.3, 6.0, 8.2, 10.3, 12.6, 15.9, 18.4, 21.2, 23.2, 25.7, 27.8, 29.2, 29.75]
    thumbs = []
    for i, t in enumerate(times):
        im = render_frame(t)
        im.save(BUILD / f"preview_{i:02d}_{t:.1f}.png")
        thumbs.append(im.resize((640, 360), Image.Resampling.LANCZOS))
    cols, rows = 3, math.ceil(len(thumbs) / 3)
    sheet = Image.new("RGB", (cols * 640, rows * 360), (0, 0, 0))
    for i, th in enumerate(thumbs):
        sheet.paste(th, ((i % cols) * 640, (i // cols) * 360))
    sheet.save(BUILD / "contact_sheet.png")
    print("preview written to", BUILD)


def render_video(soundtrack: Path) -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(soundtrack),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(OUT),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for i in range(FRAMES):
            t = i / FPS
            frame = render_frame(t)
            proc.stdin.write(frame.tobytes())
            if i % 60 == 0:
                print(f"frame {i}/{FRAMES} ({t:.1f}s)", flush=True)
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {rc}")
    finally:
        if proc.poll() is None:
            proc.kill()
    print("wrote", OUT, f"({OUT.stat().st_size / 1e6:.1f} MB)", flush=True)


def remux_audio(soundtrack: Path) -> None:
    """Replace the audio track of an existing render without re-encoding video."""
    tmp = OUT.with_suffix(".tmp.mp4")
    cmd = [
        FFMPEG,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(OUT),
        "-i",
        str(soundtrack),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(tmp),
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(OUT)
    print("remuxed audio into", OUT, f"({OUT.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> None:
    global BG_IMG
    BG_IMG = make_background()
    if os.environ.get("PREVIEW") == "1":
        render_preview()
        return
    soundtrack = build_audio()
    if os.environ.get("AUDIO_ONLY") == "1" and OUT.exists():
        remux_audio(soundtrack)
        return
    render_video(soundtrack)


if __name__ == "__main__":
    main()
