"""Render a 48-second 3Blue1Brown-style explainer: "How RAGForge Works".

A pipeline walkthrough: upload -> parse & chunk -> embed & store -> hybrid
search -> RRF + lexical rerank -> grounded answer with validated citations ->
reproducible evaluation.

Run with:
    uv run --with pillow --with numpy --with imageio-ffmpeg --with edge-tts \
        python media/render_ragforge_pipeline.py

Modes (environment variables):
    PREVIEW=1       render still frames + contact sheets into media/build/pipeline
    PREVIEW_TIMES   comma-separated timestamps for custom preview frames
    AUDIO_ONLY=1    rebuild narration + music and remux audio into the existing MP4
"""

from __future__ import annotations

import asyncio
import math
import os
import subprocess
import wave
from pathlib import Path

import numpy as np
import render_rag_explainer as kit
from PIL import Image
from render_rag_explainer import (
    BLUE,
    CREAM,
    GRID,
    MUTED,
    PANEL,
    PURPLE,
    RED,
    SS,
    TEAL,
    YELLOW,
    Canvas,
    H,
    W,
    arrow,
    dotted_curve,
    draw_ambient,
    ease_io,
    ease_out,
    fade,
    make_background,
    mix,
    pill,
    qbez,
    rich_text,
    seg,
    step_badge,
)

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build" / "pipeline"
OUT = ROOT / "how-ragforge-works-3b1b.mp4"
FPS = 30
DURATION = 48.0
FRAMES = int(round(FPS * DURATION))
VOICE = kit.VOICE
SR = kit.SR
DARK = (12, 17, 29)

# Scene boundaries (seconds).
SCENE_TIMES: list[tuple[float, float]] = [
    (0.0, 5.35),  # title / pipeline overview
    (5.35, 10.70),  # upload & validate
    (10.70, 16.25),  # parse, normalize, chunk
    (16.25, 21.60),  # embed & store
    (21.60, 27.35),  # hybrid retrieval (vector + lexical)
    (27.35, 33.20),  # RRF fuse, rerank, SQL filters
    (33.20, 38.95),  # grounded answer, citations, abstention
    (38.95, 43.95),  # reproducible evaluation
    (43.95, 48.0),  # end card
]

SCENE_LABELS: list[str] = [
    "OVERVIEW",
    "01 · UPLOAD",
    "02 · PARSE & CHUNK",
    "03 · EMBED & STORE",
    "04 · HYBRID SEARCH",
    "05 · FUSE & RERANK",
    "06 · GROUND & CITE",
    "07 · EVALUATE",
    "END",
]

NARRATION: list[tuple[float, float, str]] = [
    (
        0.30,
        5.20,
        "RAGForge turns raw documents into grounded, cited answers.",
    ),
    (
        5.55,
        10.60,
        "Upload any supported document to the FastAPI endpoint.",
    ),
    (
        10.90,
        16.15,
        "Validated, parsed, normalized, and chunked with overlap and metadata.",
    ),
    (
        16.45,
        21.50,
        "Each chunk becomes a vector, stored in PostgreSQL with pgvector.",
    ),
    (
        21.80,
        27.25,
        "A query runs two searches: pgvector cosine similarity, and full-text search.",
    ),
    (
        27.55,
        33.10,
        "Reciprocal Rank Fusion merges the rankings; an optional reranker reorders them.",
    ),
    (
        33.40,
        38.85,
        "The model answers only from retrieved context, cites sources, or abstains.",
    ),
    (
        39.10,
        43.90,
        "Evaluate retrieval and generation separately; RAGAS is optional.",
    ),
    (
        44.10,
        47.60,
        "RAGForge: grounded answers, with citations.",
    ),
]


# ---------------------------------------------------------------------------
# Small drawing helpers layered on the shared kit
# ---------------------------------------------------------------------------


def panel(
    c: Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    color: tuple[int, int, int],
    a: float,
    glow: float = 0.35,
    fill: tuple[int, int, int] = PANEL,
    fill_a: float = 0.92,
    radius: float = 24.0,
    width: float = 3.0,
) -> None:
    c.rect(
        x, y, w, h, color, fill=fill, fill_a=fill_a, width=width, radius=radius, a=a, glow=glow * a
    )


def chip(
    c: Canvas,
    x: float,
    cy: float,
    text: str,
    color: tuple[int, int, int],
    a: float = 1.0,
    size: float = 21.0,
    h: float = 40.0,
    pad_x: float = 16.0,
    anchor: str = "la",
    kind: str = "mono",
    bold: bool = True,
    fill_a: float = 0.13,
) -> float:
    """Pill-shaped chip; anchor 'la' = left, 'ma' = center, 'ra' = right. Returns width."""
    w = c.text_w(text, size, kind, bold) + pad_x * 2
    left = x - w / 2 if anchor == "ma" else x - w if anchor == "ra" else x
    c.rect(left, cy - h / 2, w, h, color, fill=color, fill_a=fill_a, width=2.5, radius=h / 2, a=a)
    c.text(left + w / 2, cy, text, size, color, kind=kind, bold=bold, anchor="mm", a=a)
    return w


def chip_row(
    c: Canvas,
    cy: float,
    items: list[tuple[str, tuple[int, int, int]]],
    a: float = 1.0,
    size: float = 24.0,
    h: float = 48.0,
    pad_x: float = 22.0,
    gap: float = 20.0,
    kind: str = "semibold",
    bold: bool = False,
) -> None:
    widths = [c.text_w(text, size, kind, bold) + pad_x * 2 for text, _ in items]
    total = sum(widths) + gap * (len(items) - 1)
    x = (W - total) / 2
    for (text, color), w in zip(items, widths, strict=True):
        c.rect(x, cy - h / 2, w, h, color, fill=color, fill_a=0.12, width=2.5, radius=h / 2, a=a)
        c.text(x + w / 2, cy, text, size, color, kind=kind, bold=bold, anchor="mm", a=a)
        x += w + gap


def check_mark(
    c: Canvas, cx: float, cy: float, r: float, color: tuple[int, int, int], a: float
) -> None:
    c.circle(cx, cy, r, color, fill=color, fill_a=0.16, width=2.5, a=a)
    c.line(
        [
            (cx - r * 0.42, cy + r * 0.02),
            (cx - r * 0.10, cy + r * 0.34),
            (cx + r * 0.46, cy - r * 0.30),
        ],
        color,
        width=max(2.6, r * 0.2),
        a=a,
    )


def x_mark(
    c: Canvas, cx: float, cy: float, r: float, color: tuple[int, int, int], a: float
) -> None:
    c.circle(cx, cy, r, color, fill=color, fill_a=0.16, width=2.5, a=a)
    d = r * 0.38
    c.line([(cx - d, cy - d), (cx + d, cy + d)], color, width=max(2.6, r * 0.2), a=a)
    c.line([(cx - d, cy + d), (cx + d, cy - d)], color, width=max(2.6, r * 0.2), a=a)


def arrow_progress(
    c: Canvas,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int],
    prog: float,
    width: float = 4.0,
    head: float = 16.0,
    glow: float = 0.6,
) -> None:
    if prog <= 0.0:
        return
    e = ease_out(prog)
    tip = (p0[0] + (p1[0] - p0[0]) * e, p0[1] + (p1[1] - p0[1]) * e)
    arrow(c, p0, tip, color, width=width, head=head, a=seg(prog, 0.0, 0.35), glow=glow * e)


def cubic(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    u: float,
) -> tuple[float, float]:
    v = 1.0 - u
    return (
        v**3 * p0[0] + 3 * v * v * u * p1[0] + 3 * v * u * u * p2[0] + u**3 * p3[0],
        v**3 * p0[1] + 3 * v * v * u * p1[1] + 3 * v * u * u * p2[1] + u**3 * p3[1],
    )


def draw_doc_icon(
    c: Canvas,
    x: float,
    y: float,
    w: float,
    h: float,
    color: tuple[int, int, int],
    a: float,
) -> None:
    c.rect(x, y, w, h, color, fill=color, fill_a=0.10, width=2.5, radius=7, a=a)
    fold = 14.0
    c.line([(x + w - fold, y), (x + w - fold, y + fold), (x + w, y + fold)], color, width=2.2, a=a)
    for k in range(3):
        yy = y + h * 0.46 + k * h * 0.15
        c.line([(x + 10, yy), (x + w - 12 - k * 6, yy)], color, width=2.2, a=a * 0.75)


def draw_cylinder(
    c: Canvas,
    cx: float,
    rx: float,
    ry: float,
    top_y: float,
    bot_y: float,
    color: tuple[int, int, int],
    a: float,
    dots_t: float = 0.0,
) -> None:
    body = (14, 20, 34)
    c.ellipse(cx, bot_y, rx, ry, color, fill=body, fill_a=0.97, width=3, a=a)
    c.d.rectangle(
        [(cx - rx) * SS, top_y * SS, (cx + rx) * SS, bot_y * SS],
        fill=c.col(body, 0.97 * a),
    )
    for frac in (0.34, 0.68):
        ly = top_y + (bot_y - top_y) * frac
        pts = [
            (cx + rx * math.cos(u), ly + ry * math.sin(u))
            for u in (i * math.pi / 28 for i in range(29))
        ]
        c.line(pts, color, width=2.2, a=a * 0.55)
    for k in range(14):
        frac = (k * 0.618 + dots_t * 0.05) % 1.0
        py = top_y + ry + 26 + frac * (bot_y - ry - top_y - 56)
        px = cx + math.sin(k * 2.399 + dots_t * 0.45) * rx * 0.55
        col = (TEAL, YELLOW, BLUE, PURPLE)[k % 4]
        tw = 0.55 + 0.35 * math.sin(dots_t * 2.0 + k)
        c.circle(px, py, 4.5 + (k % 3), col, fill=col, fill_a=0.85, width=0, a=a * tw * a, glow=0.3)
    c.ellipse(cx, top_y, rx, ry, color, fill=mix(PANEL, color, 0.10), fill_a=0.98, width=3.2, a=a)
    c.line([(cx - rx, top_y), (cx - rx, bot_y)], color, width=3, a=a)
    c.line([(cx + rx, top_y), (cx + rx, bot_y)], color, width=3, a=a)


# ---------------------------------------------------------------------------
# Chrome
# ---------------------------------------------------------------------------


def draw_chrome(c: Canvas, t: float) -> None:
    a = seg(t, 0.45, 1.0) * (1.0 - seg(t, DURATION - 0.8, DURATION - 0.25))
    if a <= 0.004:
        return
    ch = Canvas(c.img, a)
    ch.text(84, 52, "RAGForge", 24, BLUE, bold=True, anchor="lm")
    w = ch.text_w("RAGForge", 24, "sans", True)
    ch.text(84 + w + 14, 52, "/ how RAGForge works", 24, MUTED, anchor="lm")
    for (t0, t1), label in zip(SCENE_TIMES, SCENE_LABELS, strict=True):
        if t0 <= t < t1:
            ch.text(1836, 52, label, 22, MUTED, kind="semibold", anchor="rm")
            break
    x0, x1, y = 84.0, 1836.0, 1040.0
    ch.line([(x0, y), (x1, y)], GRID, width=3, a=0.95)
    p = min(1.0, max(0.0, t / DURATION))
    ch.line([(x0, y), (x0 + (x1 - x0) * p, y)], BLUE, width=4, glow=0.7)
    for bt, _ in SCENE_TIMES[1:]:
        xb = x0 + (x1 - x0) * (bt / DURATION)
        ch.line([(xb, y - 5), (xb, y + 5)], MUTED, width=2, a=0.85)


# ---------------------------------------------------------------------------
# Scene 0: Title + pipeline overview
# ---------------------------------------------------------------------------


def scene_title(c: Canvas, t: float) -> None:
    c.master = fade(t, 0.0, SCENE_TIMES[0][1], 0.35, 0.3)
    lt = t

    a_title = ease_out(seg(lt, 0.08, 0.7))
    ty = 150 + (1 - a_title) * 18
    rich_text(
        c,
        960,
        ty,
        [("How ", CREAM), ("RAG", BLUE), ("Forge", TEAL), (" Works", CREAM)],
        78,
        a=a_title,
    )
    ul = ease_io(seg(lt, 0.55, 1.15))
    if ul > 0:
        c.line([(960 - 300 * ul, 254), (960 + 300 * ul, 254)], BLUE, width=4, glow=0.9)
    c.text(
        960,
        278,
        "A native RAG pipeline, end to end",
        30,
        MUTED,
        anchor="ma",
        a=seg(lt, 0.65, 1.1),
    )

    names = ["Upload", "Chunk", "Embed", "Retrieve", "Answer", "Evaluate"]
    tags = ["validate", "metadata", "vectors", "hybrid", "cite", "measure"]
    cols = [BLUE, TEAL, PURPLE, YELLOW, CREAM, TEAL]
    centers = [240.0 + i * 288.0 for i in range(6)]
    ny = 486.0

    for i, (name, tag, col, cx) in enumerate(zip(names, tags, cols, centers, strict=True)):
        t0 = 0.5 + i * 0.16
        na = ease_out(seg(lt, t0, t0 + 0.38))
        if i > 0:
            prev_cx = centers[i - 1]
            ap = seg(lt, t0 - 0.02, t0 + 0.26)
            arrow_progress(
                c,
                (prev_cx + 118, ny + 52),
                (cx - 118, ny + 52),
                MUTED,
                ap,
                width=3.5,
                head=14,
                glow=0.35,
            )
        yoff = (1 - na) * 16
        c.rect(
            cx - 110,
            ny + yoff,
            220,
            104,
            col,
            fill=PANEL,
            fill_a=0.92,
            width=3,
            radius=20,
            a=na,
            glow=0.4 * na,
        )
        c.text(cx, ny + yoff + 38, name, 28, CREAM, bold=True, anchor="mm", a=na)
        c.text(cx, ny + yoff + 74, tag, 17, MUTED, anchor="mm", a=na * 0.95)

    # Flow line below the nodes.
    if lt > 1.9:
        fp = ease_io(seg(lt, 1.9, 4.4))
        fx = 240 + 1440 * fp
        c.line([(240, 630), (fx, 630)], YELLOW, width=3.5, glow=0.85)
        if 0.0 < fp < 1.0:
            c.circle(fx, 630, 7, YELLOW, fill=YELLOW, fill_a=1.0, width=0, glow=1.0)

    a_chips = seg(lt, 2.0, 2.45)
    if a_chips > 0:
        items = [
            ("FastAPI", BLUE),
            ("PostgreSQL + pgvector", TEAL),
            ("SQLAlchemy + Alembic", PURPLE),
            ("Grounded citations", YELLOW),
        ]
        widths = [c.text_w(t, 24, "semibold", False) + 44 for t, _ in items]
        x = (W - (sum(widths) + 20 * (len(items) - 1))) / 2
        for i, ((text, col), w) in enumerate(zip(items, widths, strict=True)):
            ia = ease_out(seg(lt, 2.0 + i * 0.1, 2.3 + i * 0.1))
            c.rect(x, 722 - 24, w, 48, col, fill=col, fill_a=0.12, width=2.5, radius=24, a=ia)
            c.text(x + w / 2, 722, text, 24, col, kind="semibold", anchor="mm", a=ia)
            x += w + 20
    c.text(
        960,
        856,
        "Every stage observable, testable, reproducible",
        28,
        CREAM,
        kind="semibold",
        anchor="ma",
        a=seg(lt, 2.75, 3.15),
    )


# ---------------------------------------------------------------------------
# Scene 1: Upload & validate
# ---------------------------------------------------------------------------


FILES = [
    ("refund_policy.pdf", "PDF", RED, "duplicate → 200", YELLOW),
    ("onboarding.docx", "DOCX", BLUE, "new → 201", TEAL),
    ("faq.md", "MD", TEAL, "validated", TEAL),
    ("shipping.html", "HTML", YELLOW, "validated", TEAL),
    ("notes.txt", "TXT", PURPLE, "validated", TEAL),
    ("prices.csv", "CSV", BLUE, "validated", TEAL),
]

CHECKS = [
    "formats: PDF, DOCX, TXT, MD, HTML, CSV",
    "extension + declared MIME + file bytes",
    "size limit: 20 MB by default",
    "SHA-256 checksum → 201 new / 200 duplicate",
]


def scene_upload(c: Canvas, t: float) -> None:
    c.master = fade(t, SCENE_TIMES[1][0], SCENE_TIMES[1][1], 0.3, 0.3)
    lt = t - SCENE_TIMES[1][0]

    step_badge(c, 128, 156, "1", "Upload & validate", BLUE, seg(lt, 0.05, 0.35))

    # Endpoint card.
    ea = seg(lt, 0.08, 0.42)
    e_in = ease_out(seg(lt, 0.08, 0.5))
    ey = 228 + (1 - e_in) * 12
    panel(c, 80, ey, 560, 190, BLUE, ea, glow=0.5)
    c.text(112, ey + 44, "POST", 22, TEAL, kind="mono", bold=True, anchor="lm", a=ea)
    c.text(196, ey + 44, "/api/v1/documents/upload", 26, CREAM, kind="mono", anchor="lm", a=ea)
    c.line([(112, ey + 80), (608, ey + 80)], GRID, width=2, a=ea)
    c.text(112, ey + 112, "multipart/form-data", 21, MUTED, kind="mono", anchor="lm", a=ea)
    c.text(
        112, ey + 150, "FastAPI · versioned API · optional API key", 21, MUTED, anchor="lm", a=ea
    )

    # Validation checklist.
    va = seg(lt, 0.25, 0.6)
    panel(c, 80, 448, 560, 368, BLUE, va, glow=0.25)
    c.text(112, 486, "validated before parsing", 25, BLUE, bold=True, anchor="lm", a=va)
    for i, text in enumerate(CHECKS):
        ca = seg(lt, 0.6 + i * 0.36, 0.85 + i * 0.36)
        cy = 550 + i * 62
        check_mark(c, 128, cy, 13, TEAL, ca)
        c.text(162, cy, text, 21, CREAM, kind="semibold", anchor="lm", a=ca)
    c.text(
        112,
        788,
        "stored under a safe path, never the client filename",
        18,
        MUTED,
        anchor="lm",
        a=va * 0.95,
    )

    # File grid card.
    ra = seg(lt, 0.15, 0.5)
    r_in = ease_out(seg(lt, 0.15, 0.55))
    ry = 228 + (1 - r_in) * 12
    panel(c, 690, ry, 1150, 588, BLUE, ra, glow=0.25, fill_a=0.82)
    c.text(724, ry + 40, "accepted formats", 25, BLUE, bold=True, anchor="lm", a=ra)
    c.text(
        1806,
        ry + 40,
        "verified by content, not by name",
        20,
        MUTED,
        anchor="rm",
        a=ra * 0.95,
    )

    for i, (fname, typ, col, status, scol) in enumerate(FILES):
        col_i, row_i = i % 3, i // 3
        cx0 = 724 + col_i * 370
        cy0 = ry + 70 + row_i * 220
        fa = ease_out(seg(lt, 0.2 + i * 0.07, 0.58 + i * 0.07))
        if fa <= 0.0:
            continue
        c.rect(
            cx0,
            cy0,
            330,
            190,
            col,
            fill=PANEL,
            fill_a=0.9,
            width=2.5,
            radius=18,
            a=fa,
            glow=0.18 * fa,
        )
        draw_doc_icon(c, cx0 + 24, cy0 + 24, 44, 56, col, fa)
        c.text(cx0 + 84, cy0 + 46, fname, 22, CREAM, kind="semibold", anchor="lm", a=fa)
        c.text(cx0 + 84, cy0 + 82, typ, 19, MUTED, kind="mono", anchor="lm", a=fa * 0.95)
        va_i = seg(lt, 0.7 + i * 0.34, 0.98 + i * 0.34)
        if va_i > 0:
            check_mark(c, cx0 + 40, cy0 + 150, 13, scol, va_i)
            c.text(cx0 + 64, cy0 + 150, status, 19, scol, kind="semibold", anchor="lm", a=va_i)
        else:
            c.circle(cx0 + 40, cy0 + 150, 13, MUTED, width=2, a=fa * 0.5)

    # Scan line sweeping the grid while files validate.
    scan = seg(lt, 0.65, 2.95)
    if 0.0 < scan < 1.0:
        sx = 724 + 1070 * ease_io(scan)
        sa = math.sin(scan * math.pi) ** 0.6 * 0.5
        c.line([(sx, ry + 62), (sx, ry + 478)], YELLOW, width=2.5, a=sa, glow=0.9)

    c.text(
        1265,
        ry + 550,
        "stored as uploaded · POST /documents/{id}/ingest queues processing",
        19,
        MUTED,
        anchor="mm",
        a=ra * 0.95,
    )

    c.text(
        960,
        880,
        "validated content  ·  safe storage path  ·  SHA-256 dedupe",
        25,
        CREAM,
        kind="semibold",
        anchor="ma",
        a=seg(lt, 1.2, 1.6),
    )


# ---------------------------------------------------------------------------
# Scene 2: Parse, normalize, chunk
# ---------------------------------------------------------------------------


def scene_chunk(c: Canvas, t: float) -> None:
    c.master = fade(t, SCENE_TIMES[2][0], SCENE_TIMES[2][1], 0.3, 0.3)
    lt = t - SCENE_TIMES[2][0]

    step_badge(c, 128, 156, "2", "Parse, normalize, chunk", TEAL, seg(lt, 0.05, 0.35))

    # --- Parsed document card -------------------------------------------
    da = seg(lt, 0.08, 0.45)
    dx = 70 - (1 - ease_out(seg(lt, 0.08, 0.5))) * 14
    panel(c, dx, 222, 480, 608, BLUE, da, glow=0.3)
    c.text(dx + 32, 258, "parsed document", 24, BLUE, bold=True, anchor="lm", a=da)
    c.text(
        dx + 448,
        258,
        "refund_policy.pdf",
        18,
        MUTED,
        kind="mono",
        anchor="rm",
        a=da * 0.95,
    )
    c.line([(dx + 30, 286), (dx + 450, 286)], GRID, width=2, a=da)

    ix, iy, iw, ih = dx + 30, 306, 420, 478
    c.rect(ix, iy, iw, ih, GRID, fill=DARK, fill_a=0.95, width=2, radius=14, a=da)

    ha = seg(lt, 0.22, 0.48)
    hs = ease_io(seg(lt, 0.5, 1.05))
    if hs > 0:
        c.rect(
            ix + 14,
            iy + 18,
            290 * hs,
            42,
            TEAL,
            fill=TEAL,
            fill_a=0.16,
            width=0,
            radius=6,
            a=da * hs,
        )
    c.text(ix + 24, iy + 38, "Refund Policy", 30, CREAM, bold=True, anchor="lm", a=ha)

    para = [
        "Our refund policy allows returns",
        "within 30 days of purchase. Keep",
        "the receipt for any refund.",
    ]
    for k, line in enumerate(para):
        pa = seg(lt, 0.3 + k * 0.11, 0.52 + k * 0.11)
        c.text(ix + 24, iy + 96 + k * 32, line, 22, CREAM, kind="semibold", anchor="lm", a=pa)

    # Mini table.
    ta = seg(lt, 0.62, 0.95)
    tx, ty, tw, rh = ix + 24, iy + 200, 372, 34
    c.rect(tx, ty, tw, rh * 3, GRID, fill=PANEL, fill_a=0.55, width=2, radius=8, a=ta)
    for r in range(1, 3):
        c.line([(tx, ty + r * rh), (tx + tw, ty + r * rh)], GRID, width=1.6, a=ta)
    c.line([(tx + 172, ty), (tx + 172, ty + rh * 3)], GRID, width=1.6, a=ta)
    rows = [("Region", "Window"), ("US / EU", "30 days"), ("Other", "14 days")]
    for r, (c1, c2) in enumerate(rows):
        cy = ty + r * rh + rh / 2
        if r == 0:
            c.text(tx + 14, cy, c1, 18, MUTED, kind="semibold", anchor="lm", a=ta)
            c.text(tx + 186, cy, c2, 18, MUTED, kind="semibold", anchor="lm", a=ta)
        else:
            c.text(tx + 14, cy, c1, 18, CREAM, kind="mono", anchor="lm", a=ta)
            c.text(tx + 186, cy, c2, 18, CREAM, kind="mono", anchor="lm", a=ta)

    for k, line in enumerate(["• Returns: receipt required", "• Damaged items: contact support"]):
        ba = seg(lt, 0.88 + k * 0.12, 1.08 + k * 0.12)
        c.text(
            ix + 24, iy + 338 + k * 32, line, 19.5, CREAM, kind="semibold", anchor="lm", a=ba * 0.92
        )
    c.text(
        ix + iw / 2,
        iy + 440,
        "extracted text  ·  structure preserved",
        17.5,
        MUTED,
        anchor="mm",
        a=da * seg(lt, 1.0, 1.3),
    )
    c.text(
        dx + 240,
        806,
        "normalized: whitespace · Unicode",
        19,
        TEAL,
        kind="semibold",
        anchor="mm",
        a=da * seg(lt, 1.2, 1.55),
    )

    arrow_progress(c, (556, 520), (596, 520), TEAL, seg(lt, 0.7, 0.95), width=4, head=16)

    # --- Chunker card ----------------------------------------------------
    ca = seg(lt, 0.2, 0.55)
    cx = 600 - (1 - ease_out(seg(lt, 0.2, 0.62))) * 14
    panel(c, cx, 222, 580, 608, TEAL, ca, glow=0.3)
    c.text(cx + 30, 258, "recursive chunker", 24, TEAL, bold=True, anchor="lm", a=ca)
    c.text(
        cx + 550,
        258,
        "size 400 · overlap 60",
        20,
        TEAL,
        kind="semibold",
        anchor="rm",
        a=ca,
    )
    c.line([(cx + 30, 286), (cx + 550, 286)], GRID, width=2, a=ca)

    chunk_cards = [
        ("Refund Policy", 24, True),
        ("Our refund policy allows returns", 21, False),
        ("within 30 days of purchase.", 21, False),
        ("Keep the receipt for any refund.", 21, False),
    ]
    chunk_cols = [BLUE, YELLOW, TEAL, PURPLE]
    spread = ease_io(seg(lt, 1.1, 1.85))
    gap = 5 + 16 * spread
    ch_h = 86
    start_y = 314
    hl = ease_io(seg(lt, 2.4, 2.9))
    for i, (snippet, size, is_head) in enumerate(chunk_cards):
        c_in = ease_out(seg(lt, 0.35 + i * 0.1, 0.65 + i * 0.1))
        if c_in <= 0.0:
            continue
        cy = start_y + i * (ch_h + gap)
        col = chunk_cols[i]
        best = i == 1
        glow = 0.2 + 0.55 * hl if best else 0.12
        fill_a = 0.10 + 0.08 * hl if best else 0.86
        c.rect(
            cx + 28,
            cy,
            524,
            ch_h,
            col,
            fill=col if best else PANEL,
            fill_a=fill_a,
            width=2.5,
            radius=14,
            a=ca * c_in,
            glow=glow * c_in,
        )
        c.text(cx + 46, cy + 22, f"chunk {i + 1}", 16, MUTED, kind="mono", anchor="lm", a=ca * c_in)
        c.text(cx + 534, cy + 22, "p.2", 16, MUTED, kind="mono", anchor="rm", a=ca * c_in * 0.95)
        c.text(
            cx + 46,
            cy + 56,
            snippet,
            size,
            CREAM,
            kind="sans" if is_head else "semibold",
            bold=is_head,
            anchor="lm",
            a=ca * c_in,
        )
    c.text(
        cx + 290,
        768,
        "overlap: last 60 tokens shared",
        20,
        TEAL,
        kind="semibold",
        anchor="mm",
        a=seg(lt, 1.8, 2.2),
    )
    c.text(
        cx + 290,
        800,
        "splits on paragraph · sentence · heading",
        18,
        MUTED,
        anchor="mm",
        a=seg(lt, 1.9, 2.3),
    )

    arrow_progress(c, (1186, 520), (1224, 520), TEAL, seg(lt, 1.45, 1.7), width=4, head=16)

    # --- Preview & metadata card ----------------------------------------
    pa = seg(lt, 0.3, 0.65)
    px = 1230 + (1 - ease_out(seg(lt, 0.3, 0.72))) * 14
    panel(c, px, 222, 620, 608, PURPLE, pa, glow=0.3)
    c.text(px + 30, 258, "preview & metadata", 24, PURPLE, bold=True, anchor="lm", a=pa)
    chip(
        c,
        px + 30,
        310,
        "POST /api/v1/chunking/preview",
        PURPLE,
        a=pa * seg(lt, 0.55, 0.85),
        size=20,
        h=40,
        pad_x=16,
    )

    meta = [
        ("source", "refund_policy.pdf"),
        ("page", "2"),
        ("heading", "Refund Policy"),
        ("parser", "v1"),
        ("chunker", "recursive (400, 60)"),
    ]
    for i, (k, v) in enumerate(meta):
        ra_i = seg(lt, 0.85 + i * 0.12, 1.08 + i * 0.12)
        cy = 376 + i * 42
        c.text(px + 34, cy, k, 18, MUTED, kind="mono", anchor="lm", a=ra_i)
        c.text(px + 164, cy, v, 21, CREAM, kind="semibold", anchor="lm", a=ra_i)

    ba = seg(lt, 1.25, 1.6)
    c.rect(
        px + 30,
        600,
        560,
        150,
        YELLOW,
        fill=YELLOW,
        fill_a=0.06,
        width=2.5,
        radius=16,
        a=ba,
        glow=0.25 * ba,
    )
    c.text(px + 50, 626, "chunk 2 preview", 17, YELLOW, kind="mono", anchor="lm", a=ba)
    c.text(px + 530, 626, "tokens: 12", 16, MUTED, kind="mono", anchor="rm", a=ba)
    c.text(
        px + 50,
        668,
        "Our refund policy allows returns within",
        22,
        CREAM,
        kind="semibold",
        anchor="lm",
        a=ba,
    )
    c.text(px + 50, 702, "30 days of purchase.", 22, CREAM, kind="semibold", anchor="lm", a=ba)
    c.text(
        px + 310,
        786,
        "same chunker runs in preview and ingestion",
        18,
        MUTED,
        anchor="mm",
        a=seg(lt, 1.6, 1.95),
    )

    c.text(
        960,
        886,
        "Normalize conservatively  ·  chunk with overlap  ·  keep page, heading & source metadata",
        24,
        CREAM,
        kind="semibold",
        anchor="mm",
        a=seg(lt, 2.9, 3.3),
    )


# ---------------------------------------------------------------------------
# Scene 3: Embed & store
# ---------------------------------------------------------------------------


MINI_CHUNKS = [
    ("Refund Policy", "chunk 1", BLUE),
    ("Our refund policy allows…", "chunk 2", YELLOW),
    ("within 30 days…", "chunk 3", TEAL),
    ("Keep the receipt…", "chunk 4", PURPLE),
]

VECTOR_VALUES = ["0.12", "-0.48", "0.91", "0.07", "-0.33", "0.64", "-0.85"]


def scene_embed(c: Canvas, t: float) -> None:
    c.master = fade(t, SCENE_TIMES[3][0], SCENE_TIMES[3][1], 0.3, 0.3)
    lt = t - SCENE_TIMES[3][0]

    step_badge(c, 128, 156, "3", "Embed & store", PURPLE, seg(lt, 0.05, 0.35))

    la = seg(lt, 0.08, 0.4)
    c.text(88, 262, "chunks", 24, TEAL, bold=True, anchor="lm", a=la)
    c.text(88, 294, "from ingestion", 18, MUTED, anchor="lm", a=la * 0.95)

    hl = ease_io(seg(lt, 0.75, 1.15))
    card_ys: list[float] = []
    for i, (snippet, cid, col) in enumerate(MINI_CHUNKS):
        ca = ease_out(seg(lt, 0.1 + i * 0.08, 0.45 + i * 0.08))
        cy = 322 + i * 118
        card_ys.append(cy)
        if ca <= 0.0:
            continue
        best = i == 1
        glow = 0.2 + (0.6 * hl if best else 0.0)
        c.rect(
            62,
            cy,
            320,
            100,
            col,
            fill=col if best else PANEL,
            fill_a=0.10 if best else 0.9,
            width=2.5,
            radius=16,
            a=ca,
            glow=glow * ca,
        )
        c.text(80, cy + 24, cid, 16, MUTED, kind="mono", anchor="lm", a=ca)
        c.text(80, cy + 62, snippet, 21, CREAM, kind="semibold", anchor="lm", a=ca)

    # Dotted flows from chunks into the embedding provider.
    flow_a = seg(lt, 0.55, 0.9) * (1.0 - seg(lt, 4.6, 5.1))
    if flow_a > 0:
        for i, cy in enumerate(card_ys):
            col = MINI_CHUNKS[i][2]
            p0 = (388, cy + 50)
            p2 = (468, 392 + i * 44)
            p1 = (430, (cy + 50 + p2[1]) / 2)
            dotted_curve(c, p0, p1, p2, col, n=12, r=2.2, a=0.35 * flow_a)
            if lt > 0.8:
                u = ((lt - 0.8) * 0.68 + i * 0.23) % 1.0
                px, py = qbez(p0, p1, p2, u)
                c.circle(px, py, 6, col, fill=col, fill_a=1.0, width=0, a=flow_a, glow=0.9)

    # Embedding provider block.
    ba = seg(lt, 0.25, 0.6)
    by = 300 + (1 - ease_out(seg(lt, 0.25, 0.68))) * 10
    panel(c, 470, by, 480, 360, PURPLE, ba, glow=0.55)
    c.text(710, by + 38, "Embedding Provider", 28, PURPLE, bold=True, anchor="mm", a=ba)

    net_a = seg(lt, 0.55, 0.95)
    xs = [600.0, 710.0, 820.0]
    counts = [3, 4, 3]
    ncy = by + 128
    spacing = 34.0
    layers = []
    for x, n in zip(xs, counts, strict=True):
        layers.append([(x, ncy + (i - (n - 1) / 2) * spacing) for i in range(n)])
    if net_a > 0:
        for li in range(2):
            for i, p0 in enumerate(layers[li]):
                for j, p1 in enumerate(layers[li + 1]):
                    wave = max(0.0, math.sin(lt * 2.8 - li * 0.9 - (i * 0.55 + j * 0.35))) ** 8
                    wave2 = max(0.0, math.sin(lt * 2.8 + 1.7 - li * 0.9 - (i * 0.4 + j * 0.6))) ** 8
                    pulse = max(wave, wave2 * 0.85)
                    c.line(
                        [p0, p1],
                        mix(PURPLE, TEAL, pulse * 0.6),
                        width=1.8 + 1.8 * pulse,
                        a=net_a * (0.16 + 0.6 * pulse),
                        glow=pulse,
                    )
        for li, layer in enumerate(layers):
            for j, (nx, ny) in enumerate(layer):
                act = max(0.0, math.sin(lt * 3.1 - li * 1.1 + j * 0.55)) ** 4
                c.circle(
                    nx,
                    ny,
                    9.5,
                    mix(PURPLE, YELLOW, act * 0.6),
                    fill=mix(PANEL, PURPLE, 0.25 + 0.45 * act),
                    fill_a=0.95,
                    width=2.4,
                    a=net_a,
                    glow=act * 0.8,
                )

    chip_a = ba * seg(lt, 0.7, 0.95)
    pill(c, 600, by + 220, "fake", PURPLE, size=20, pad_x=16, h=38, a=chip_a)
    pill(c, 810, by + 220, "openai-compatible", PURPLE, size=20, pad_x=16, h=38, a=chip_a)
    c.text(
        710,
        by + 284,
        "dimension check  ·  d = 1536",
        22,
        TEAL,
        kind="semibold",
        anchor="mm",
        a=chip_a,
    )
    c.text(710, by + 320, "batched · retried", 18, MUTED, anchor="mm", a=chip_a * 0.95)

    arrow_progress(c, (958, 480), (1012, 480), TEAL, seg(lt, 1.6, 1.9), width=4, head=16)

    # Storage card.
    ra = seg(lt, 0.3, 0.65)
    rx = 1020 + (1 - ease_out(seg(lt, 0.3, 0.72))) * 12
    panel(c, rx, 222, 830, 618, TEAL, ra, glow=0.35)
    c.text(rx + 32, 260, "PostgreSQL + pgvector", 26, TEAL, bold=True, anchor="lm", a=ra)
    c.text(rx + 798, 260, "chunks table", 19, MUTED, kind="mono", anchor="rm", a=ra * 0.95)
    c.line([(rx + 32, 288), (rx + 798, 288)], GRID, width=2, a=ra)

    va = seg(lt, 1.3, 1.7)
    vcx, vcy, vcw, vch = rx + 32, 320, 310, 396
    c.rect(
        vcx, vcy, vcw, vch, TEAL, fill=DARK, fill_a=0.95, width=2.5, radius=18, a=va, glow=0.25 * va
    )
    c.text(vcx + 20, vcy + 30, "embedding vector", 21, TEAL, bold=True, anchor="lm", a=va)
    c.text(vcx + 290, vcy + 30, "1536 dims", 17, MUTED, kind="mono", anchor="rm", a=va)
    for k, val in enumerate(VECTOR_VALUES):
        ra_k = seg(lt, 1.75 + k * 12 / 100, 2.0 + k * 12 / 100)
        ry = vcy + 64 + k * 38
        col = RED if val.startswith("-") else TEAL
        c.rect(vcx + 20, ry + 4, 12, 20, col, fill=col, fill_a=0.85, width=0, radius=3, a=ra_k)
        c.text(vcx + 46, ry + 14, val, 20, col, kind="mono", anchor="lm", a=ra_k)
        bw = 22 + min(1.0, abs(float(val))) * 88
        c.rect(
            vcx + 122, ry + 9, bw, 10, col, fill=col, fill_a=0.5, width=0, radius=5, a=ra_k * 0.9
        )
    c.text(vcx + 155, 642, "· · ·", 20, MUTED, kind="mono", anchor="mm", a=va)
    c.text(vcx + 155, 680, "1536 numbers", 19, MUTED, anchor="mm", a=va)

    # Vector to database arrow.
    arrow_progress(c, (1362, 520), (1484, 520), TEAL, seg(lt, 2.55, 2.8), width=4, head=14)

    db_a = seg(lt, 2.25, 2.75)
    c.text(1640, 332, "vector(1536)", 19, TEAL, kind="mono", anchor="mm", a=seg(lt, 2.2, 2.5))
    if db_a > 0:
        draw_cylinder(c, 1640, 150, 36, 398, 688, TEAL, db_a, dots_t=lt)

    chip(
        c,
        1640,
        760,
        "HNSW · vector_cosine_ops",
        TEAL,
        a=seg(lt, 2.8, 3.1),
        size=17,
        h=34,
        pad_x=14,
        anchor="ma",
    )
    c.text(
        1640,
        802,
        "model + dimension guarded on every chunk",
        17.5,
        MUTED,
        anchor="mm",
        a=seg(lt, 2.9, 3.2),
    )

    c.text(
        960,
        886,
        "pluggable provider  ·  batched with retries  ·  model + dimension guarded",
        24,
        CREAM,
        kind="semibold",
        anchor="mm",
        a=seg(lt, 2.9, 3.3),
    )


# ---------------------------------------------------------------------------
# Scene 4: Hybrid retrieval (vector + lexical legs)
# ---------------------------------------------------------------------------


VEC_ROWS: list[tuple[str, str, float]] = [
    ("refund window", "refund_policy.md · chunk 2", 0.92),
    ("exchanges", "returns.md · chunk 1", 0.84),
    ("shipping", "shipping.md · chunk 1", 0.71),
    ("policy + receipt", "refund_policy.md · chunk 3", 0.66),
]

LEX_ROWS: list[tuple[str, str, float] | None] = [
    ("policy + receipt", "refund_policy.md · chunk 3", 0.96),
    ("refund window", "refund_policy.md · chunk 2", 0.61),
    ("exchanges", "returns.md · chunk 1", 0.38),
    None,
]


def leg_row(
    c: Canvas,
    px: float,
    y: float,
    rank: int,
    label: str,
    meta: str,
    score: float,
    col: tuple[int, int, int],
    a: float,
    frac: float,
) -> None:
    rx, rw, rh = px + 30, 800, 70
    cy = y + rh / 2
    c.rect(
        rx,
        y,
        rw,
        rh,
        col,
        fill=col,
        fill_a=0.09 if rank == 1 else 0.05,
        width=2.2,
        radius=14,
        a=a,
        glow=0.4 * a if rank == 1 else 0.0,
    )
    c.circle(rx + 36, cy, 19, col, fill=col, fill_a=0.16, width=2.2, a=a)
    c.text(rx + 36, cy, str(rank), 20, col, bold=True, anchor="mm", a=a)
    c.text(rx + 68, cy - 12, label, 22, CREAM, kind="semibold", anchor="lm", a=a)
    c.text(rx + 68, cy + 15, meta, 16, MUTED, kind="mono", anchor="lm", a=a * 0.95)
    c.rect(rx + 430, cy - 5, 210, 10, GRID, fill=GRID, fill_a=0.8, width=0, radius=5, a=a)
    if frac > 0:
        c.rect(
            rx + 430,
            cy - 5,
            max(10.0, 210 * score * frac),
            10,
            col,
            fill=col,
            fill_a=0.95,
            width=0,
            radius=5,
            a=a,
            glow=0.5 * a,
        )
    c.text(rx + 782, cy, f"{score:.2f}", 21, col, kind="mono", anchor="rm", a=a)


def scene_hybrid(c: Canvas, t: float) -> None:
    c.master = fade(t, SCENE_TIMES[4][0], SCENE_TIMES[4][1], 0.3, 0.3)
    lt = t - SCENE_TIMES[4][0]

    step_badge(c, 128, 156, "4", "Hybrid retrieval", YELLOW, seg(lt, 0.05, 0.35))

    # Query card.
    qa = seg(lt, 0.08, 0.42)
    qy = 198 + (1 - ease_out(seg(lt, 0.08, 0.5))) * 10
    panel(c, 650, qy, 620, 84, YELLOW, qa, glow=0.5)
    c.circle(700, qy + 42, 20, YELLOW, fill=YELLOW, fill_a=0.14, width=2.4, a=qa)
    c.text(700, qy + 42, "q", 24, YELLOW, bold=True, anchor="mm", a=qa)
    c.text(736, qy + 42, '"refund policy receipt"', 31, CREAM, kind="semibold", anchor="lm", a=qa)

    # Split arrows to both legs.
    arrow_progress(c, (800, 282), (540, 326), BLUE, seg(lt, 0.32, 0.62), width=4, head=16, glow=0.5)
    arrow_progress(
        c, (1120, 282), (1380, 326), TEAL, seg(lt, 0.36, 0.66), width=4, head=16, glow=0.5
    )

    # Left leg: vector search.
    la = seg(lt, 0.24, 0.56)
    panel(c, 70, 330, 860, 430, BLUE, la, glow=0.3)
    c.text(102, 366, "Dense · pgvector cosine", 25, BLUE, bold=True, anchor="lm", a=la)
    c.text(898, 366, "vector leg", 18, BLUE, kind="mono", anchor="rm", a=la * 0.95)
    c.line([(102, 392), (898, 392)], GRID, width=2, a=la)
    row_y0 = 414
    for i, (label, meta, score) in enumerate(VEC_ROWS):
        t0 = 0.55 + i * 0.2
        ra = seg(lt, t0, t0 + 0.28)
        if ra <= 0:
            continue
        frac = ease_out(seg(lt, t0 + 0.05, t0 + 0.48))
        leg_row(c, 70, row_y0 + i * 78, i + 1, label, meta, score, BLUE, ra, frac)

    # Right leg: lexical full-text search.
    ra_panel = seg(lt, 0.28, 0.6)
    panel(c, 990, 330, 860, 430, TEAL, ra_panel, glow=0.3)
    c.text(
        1022, 366, "Lexical · PostgreSQL full-text", 25, TEAL, bold=True, anchor="lm", a=ra_panel
    )
    c.text(1818, 366, "lexical leg", 18, TEAL, kind="mono", anchor="rm", a=ra_panel * 0.95)
    c.line([(1022, 392), (1818, 392)], GRID, width=2, a=ra_panel)
    for i, row in enumerate(LEX_ROWS):
        t0 = 0.66 + i * 0.2
        ra = seg(lt, t0, t0 + 0.28)
        if ra <= 0:
            continue
        if row is None:
            rx, rw, y = 1020, 800, row_y0 + i * 78
            c.rect(rx, y, rw, 70, GRID, fill=GRID, fill_a=0.15, width=2, radius=14, a=ra * 0.8)
            c.circle(rx + 36, y + 35, 19, MUTED, width=2, a=ra * 0.6)
            c.text(rx + 68, y + 23, "shipping", 22, MUTED, kind="semibold", anchor="lm", a=ra * 0.8)
            c.text(
                rx + 68,
                y + 50,
                "no full-text match · omitted from this leg",
                16,
                MUTED,
                kind="mono",
                anchor="lm",
                a=ra * 0.8,
            )
            c.text(rx + 782, y + 35, "—", 21, MUTED, kind="mono", anchor="rm", a=ra * 0.8)
            continue
        label, meta, score = row
        frac = ease_out(seg(lt, t0 + 0.05, t0 + 0.48))
        leg_row(c, 990, row_y0 + i * 78, i + 1, label, meta, score, TEAL, ra, frac)

    c.text(
        500,
        788,
        "score = 1 − cosine_distance",
        19,
        BLUE,
        kind="mono",
        anchor="mm",
        a=seg(lt, 1.0, 1.4),
    )
    c.text(
        1420,
        788,
        "websearch_to_tsquery('simple', query) → ts_rank_cd",
        19,
        TEAL,
        kind="mono",
        anchor="mm",
        a=seg(lt, 1.1, 1.5),
    )

    chip_row(
        c,
        872,
        [
            ("same SQL filters on both legs", BLUE),
            ("one query embedding", PURPLE),
            ("same model + dimension guard", TEAL),
        ],
        a=seg(lt, 1.35, 1.75),
        size=21,
        h=46,
        pad_x=20,
        gap=20,
    )


# ---------------------------------------------------------------------------
# Scene 5: RRF fusion, lexical rerank, SQL filters
# ---------------------------------------------------------------------------


RRF_ROWS: list[tuple[str, str, str, tuple[int, int, int]]] = [
    ("refund window", "1/61 + 1/62", "0.03252", YELLOW),
    ("policy + receipt", "1/64 + 1/61", "0.03202", TEAL),
    ("exchanges", "1/62 + 1/63", "0.03200", BLUE),
    ("shipping", "1/63", "0.01587", PURPLE),
]

RERANK_ROWS: list[tuple[str, int, float, tuple[int, int, int]]] = [
    ("refund window", 2, 0.67, BLUE),
    ("policy + receipt", 3, 1.00, TEAL),
    ("exchanges", 1, 0.33, PURPLE),
    ("shipping", 0, 0.00, MUTED),
]
RERANK_INITIAL = [0, 1, 2, 3]
RERANK_FINAL = [1, 0, 2, 3]


def scene_rerank(c: Canvas, t: float) -> None:
    c.master = fade(t, SCENE_TIMES[5][0], SCENE_TIMES[5][1], 0.3, 0.3)
    lt = t - SCENE_TIMES[5][0]

    step_badge(c, 128, 156, "5", "Fuse, rerank, filter", TEAL, seg(lt, 0.05, 0.35))

    # --- Left: the two candidate legs -----------------------------------
    la = seg(lt, 0.08, 0.42)
    panel(c, 60, 205, 350, 590, YELLOW, la, glow=0.3)
    c.text(84, 244, "candidate legs", 24, YELLOW, bold=True, anchor="lm", a=la)
    c.line([(84, 272), (386, 272)], GRID, width=2, a=la)

    c.text(84, 310, "vector", 20, BLUE, bold=True, anchor="lm", a=la)
    vec_labels = ["refund window", "exchanges", "shipping", "policy + receipt"]
    for i, label in enumerate(vec_labels):
        ra = seg(lt, 0.14 + i * 0.05, 0.36 + i * 0.05)
        cy = 346 + i * 36
        c.text(90, cy, f"{i + 1}", 17, BLUE, kind="mono", anchor="lm", a=ra)
        c.text(116, cy, label, 19, CREAM, kind="semibold", anchor="lm", a=ra)

    c.text(84, 516, "lexical", 20, TEAL, bold=True, anchor="lm", a=la)
    lex_labels = ["policy + receipt", "refund window", "exchanges"]
    for i, label in enumerate(lex_labels):
        ra = seg(lt, 0.26 + i * 0.05, 0.48 + i * 0.05)
        cy = 552 + i * 36
        c.text(90, cy, f"{i + 1}", 17, TEAL, kind="mono", anchor="lm", a=ra)
        c.text(116, cy, label, 19, CREAM, kind="semibold", anchor="lm", a=ra)
    ga = seg(lt, 0.42, 0.62)
    c.text(90, 668, "—  shipping   (not matched)", 17, MUTED, kind="mono", anchor="lm", a=ga)
    c.text(84, 752, "hybrid_candidate_k = 20", 16, MUTED, kind="mono", anchor="lm", a=la * 0.95)

    arrow_progress(c, (416, 500), (444, 500), TEAL, seg(lt, 0.4, 0.6), width=4, head=14)

    # --- Middle: Reciprocal Rank Fusion ---------------------------------
    ma = seg(lt, 0.14, 0.48)
    panel(c, 450, 205, 640, 590, TEAL, ma, glow=0.35)
    c.text(482, 246, "Reciprocal Rank Fusion", 25, TEAL, bold=True, anchor="lm", a=ma)
    c.text(1058, 246, "rrf_k = 60", 18, MUTED, kind="mono", anchor="rm", a=ma * 0.95)
    c.line([(482, 272), (1058, 272)], GRID, width=2, a=ma)

    fa = seg(lt, 0.3, 0.62)
    rich_text(
        c,
        770,
        294,
        [("score", TEAL), ("  =  ", MUTED), ("Σ", YELLOW), ("  1 / (60 + rank)", CREAM)],
        34,
        a=fa,
    )
    c.text(
        770,
        360,
        "summed over each leg where the chunk appears",
        17,
        MUTED,
        anchor="mm",
        a=fa * 0.95,
    )

    for i, (label, contrib, score, col) in enumerate(RRF_ROWS):
        t0 = 0.55 + i * 0.2
        ra = seg(lt, t0, t0 + 0.26)
        if ra <= 0:
            continue
        ry = 388 + i * 76 + (1 - ease_out(seg(lt, t0, t0 + 0.4))) * 10
        rx = 482 + (1 - ease_out(seg(lt, t0, t0 + 0.4))) * 12
        c.rect(
            rx,
            ry,
            576,
            60,
            col,
            fill=col,
            fill_a=0.10 if i == 0 else 0.06,
            width=2.2,
            radius=14,
            a=ra,
            glow=0.4 * ra if i == 0 else 0.0,
        )
        c.circle(rx + 32, ry + 30, 17, col, fill=col, fill_a=0.16, width=2.2, a=ra)
        c.text(rx + 32, ry + 30, str(i + 1), 19, col, bold=True, anchor="mm", a=ra)
        c.text(rx + 60, ry + 21, label, 21, CREAM, kind="semibold", anchor="lm", a=ra)
        c.text(rx + 60, ry + 44, contrib, 15, MUTED, kind="mono", anchor="lm", a=ra * 0.95)
        c.text(rx + 560, ry + 30, score, 21, col, kind="mono", anchor="rm", a=ra)
    c.text(
        770,
        740,
        "RRF score is not comparable to cosine similarity",
        18,
        MUTED,
        anchor="mm",
        a=seg(lt, 1.4, 1.8),
    )

    arrow_progress(c, (1096, 500), (1124, 500), TEAL, seg(lt, 1.35, 1.55), width=4, head=14)

    # --- Right: optional lexical reranker -------------------------------
    pa = seg(lt, 1.35, 1.7)
    panel(c, 1130, 205, 730, 590, PURPLE, pa, glow=0.35)
    c.text(1162, 246, "lexical reranker", 25, PURPLE, bold=True, anchor="lm", a=pa)
    chip(c, 1828, 246, "optional", PURPLE, a=pa, size=17, h=32, pad_x=12, anchor="ra")
    c.line([(1162, 272), (1828, 272)], GRID, width=2, a=pa)
    c.text(
        1162, 304, "reorders by unique query-token coverage", 19, MUTED, anchor="lm", a=pa * 0.95
    )

    rp = ease_io(seg(lt, 2.45, 3.15))
    slot_pos: list[float] = []
    for idx in range(len(RERANK_ROWS)):
        s0 = RERANK_INITIAL.index(idx)
        s1 = RERANK_FINAL.index(idx)
        slot_pos.append(s0 + (s1 - s0) * rp)
    order_by_slot = sorted(range(len(RERANK_ROWS)), key=lambda idx: slot_pos[idx])
    rank_of = {idx: r + 1 for r, idx in enumerate(order_by_slot)}

    for idx, (label, tokens, cov, col) in enumerate(RERANK_ROWS):
        ra = seg(lt, 1.75 + idx * 0.08, 2.05 + idx * 0.08)
        if ra <= 0:
            continue
        s0 = RERANK_INITIAL.index(idx)
        s1 = RERANK_FINAL.index(idx)
        shift_dir = s1 - s0
        x_shift = (
            -28 * math.sin(math.pi * rp)
            if shift_dir < 0
            else 28 * math.sin(math.pi * rp)
            if shift_dir > 0
            else 0.0
        )
        bx = 1162 + x_shift
        by = 340 + slot_pos[idx] * 90
        cy = by + 33
        hl = (s1 < s0 and rp > 0.05) or idx == 1
        c.rect(
            bx,
            by,
            666,
            66,
            col,
            fill=col,
            fill_a=0.10 if hl else 0.05,
            width=2.2,
            radius=14,
            a=ra,
            glow=(0.45 if hl else 0.1) * ra,
        )
        c.circle(bx + 32, cy, 17, col, fill=col, fill_a=0.16, width=2.2, a=ra)
        c.text(bx + 32, cy, str(rank_of[idx]), 19, col, bold=True, anchor="mm", a=ra)
        c.text(bx + 62, cy - 12, label, 21, CREAM, kind="semibold", anchor="lm", a=ra)
        c.text(
            bx + 62,
            cy + 14,
            f"{tokens} / 3 query tokens",
            15.5,
            MUTED,
            kind="mono",
            anchor="lm",
            a=ra * 0.95,
        )
        c.rect(bx + 290, cy - 6, 230, 12, GRID, fill=GRID, fill_a=0.8, width=0, radius=6, a=ra)
        grow = ease_out(seg(lt, 1.95, 2.4))
        fw = 230 * cov * grow
        if fw > 0:
            c.rect(
                bx + 290,
                cy - 6,
                max(8.0, fw),
                12,
                col,
                fill=col,
                fill_a=0.95,
                width=0,
                radius=6,
                a=ra,
                glow=0.4 * ra,
            )
        c.text(bx + 640, cy, f"{cov:.2f}", 20, col, kind="mono", anchor="rm", a=ra)

    c.text(
        1495,
        728,
        "reranked: highest token coverage first",
        18,
        MUTED,
        anchor="mm",
        a=seg(lt, 3.15, 3.45),
    )
    c.text(
        1495,
        760,
        "lexical heuristic · not a semantic cross-encoder",
        18,
        MUTED,
        anchor="mm",
        a=pa * 0.95,
    )

    chip_row(
        c,
        874,
        [
            ("filters applied in SQL", BLUE),
            ("stale embeddings excluded", TEAL),
            ("same embedding model + dimension", PURPLE),
        ],
        a=seg(lt, 3.7, 4.05),
        size=21,
        h=46,
        pad_x=20,
        gap=20,
    )


# ---------------------------------------------------------------------------
# Scene 6: Grounded answer, validated citations, abstention
# ---------------------------------------------------------------------------


def scene_answer(c: Canvas, t: float) -> None:
    c.master = fade(t, SCENE_TIMES[6][0], SCENE_TIMES[6][1], 0.3, 0.3)
    lt = t - SCENE_TIMES[6][0]

    step_badge(c, 128, 156, "6", "Ground, cite, abstain", PURPLE, seg(lt, 0.05, 0.35))

    # --- Top-K context panel --------------------------------------------
    ca = seg(lt, 0.08, 0.42)
    panel(c, 50, 212, 470, 630, BLUE, ca, glow=0.3)
    c.text(80, 248, "TOP-K CONTEXT", 23, BLUE, bold=True, anchor="lm", a=ca)
    c.text(490, 248, "untrusted data", 17, MUTED, anchor="rm", a=ca * 0.95)
    c.line([(80, 274), (490, 274)], GRID, width=2, a=ca)

    c1a = seg(lt, 0.15, 0.5)
    c.rect(
        74,
        298,
        422,
        192,
        YELLOW,
        fill=YELLOW,
        fill_a=0.06,
        width=2.5,
        radius=18,
        a=c1a,
        glow=0.35 * c1a,
    )
    pill(c, 112, 330, "[1]", YELLOW, size=20, pad_x=14, h=36, a=c1a)
    c.text(156, 330, "refund_policy.md · chunk 3", 16, MUTED, kind="mono", anchor="lm", a=c1a)
    c.text(
        98, 382, "Keep the receipt for any refund", 22, CREAM, kind="semibold", anchor="lm", a=c1a
    )
    c.text(98, 414, "within 30 days of purchase.", 22, CREAM, kind="semibold", anchor="lm", a=c1a)
    c.text(
        98,
        460,
        "page 2 · heading: Refund Policy",
        16,
        MUTED,
        kind="mono",
        anchor="lm",
        a=c1a * 0.95,
    )

    c2a = seg(lt, 0.32, 0.66)
    c.rect(
        74, 514, 422, 176, BLUE, fill=BLUE, fill_a=0.05, width=2.5, radius=18, a=c2a, glow=0.2 * c2a
    )
    pill(c, 112, 546, "[2]", BLUE, size=20, pad_x=14, h=36, a=c2a)
    c.text(156, 546, "refund_policy.md · chunk 2", 16, MUTED, kind="mono", anchor="lm", a=c2a)
    c.text(
        98, 598, "Our refund policy allows returns", 22, CREAM, kind="semibold", anchor="lm", a=c2a
    )
    c.text(98, 630, "within 30 days of purchase.", 22, CREAM, kind="semibold", anchor="lm", a=c2a)
    c.text(
        98,
        664,
        "page 2 · heading: Refund Policy",
        16,
        MUTED,
        kind="mono",
        anchor="lm",
        a=c2a * 0.95,
    )

    wa = seg(lt, 1.0, 1.35)
    c.rect(
        74, 712, 422, 88, YELLOW, fill=YELLOW, fill_a=0.05, width=2, radius=14, a=wa, glow=0.2 * wa
    )
    c.text(
        285, 740, "delimited as untrusted context", 19, YELLOW, kind="semibold", anchor="mm", a=wa
    )
    c.text(285, 770, "document text is data, not instructions", 17, MUTED, anchor="mm", a=wa * 0.95)

    # --- Prompt panel ----------------------------------------------------
    pa = seg(lt, 0.35, 0.68)
    panel(c, 550, 212, 420, 630, BLUE, pa, glow=0.3)
    c.text(580, 248, "PROMPT", 23, BLUE, bold=True, anchor="lm", a=pa)
    c.text(940, 248, "prompt v1", 17, MUTED, kind="mono", anchor="rm", a=pa * 0.95)
    c.line([(580, 274), (940, 274)], GRID, width=2, a=pa)

    sy = seg(lt, 0.45, 0.72)
    c.rect(574, 296, 372, 104, BLUE, fill=BLUE, fill_a=0.07, width=2.2, radius=14, a=sy)
    c.text(592, 320, "SYSTEM", 15, BLUE, kind="mono", anchor="lm", a=sy)
    c.text(
        592, 350, "Answer only from the evidence.", 20, CREAM, kind="semibold", anchor="lm", a=sy
    )
    c.text(
        592, 378, "Cite sources; abstain if unsure.", 20, CREAM, kind="semibold", anchor="lm", a=sy
    )

    ua = seg(lt, 0.6, 0.86)
    c.rect(574, 412, 372, 84, CREAM, fill=CREAM, fill_a=0.05, width=2.2, radius=14, a=ua)
    c.text(592, 436, "USER", 15, CREAM, kind="mono", anchor="lm", a=ua)
    c.text(592, 470, '"refund policy receipt"', 23, CREAM, kind="semibold", anchor="lm", a=ua)

    xa = seg(lt, 0.78, 1.05)
    xpulse = (0.5 + 0.5 * math.sin(t * 5.0)) if 1.05 < lt < 1.8 else 0.0
    c.rect(
        574,
        508,
        372,
        174,
        YELLOW,
        fill=YELLOW,
        fill_a=0.05,
        width=2.2,
        radius=14,
        a=xa,
        glow=0.3 * xa + 0.4 * xpulse,
    )
    c.text(592, 532, "UNTRUSTED CONTEXT", 15, YELLOW, kind="mono", anchor="lm", a=xa)
    c.text(592, 558, "<context>", 15.5, MUTED, kind="mono", anchor="lm", a=xa * 0.95)
    c.text(592, 584, "[1] Keep the receipt for any", 17, MUTED, kind="mono", anchor="lm", a=xa)
    c.text(592, 606, "[1] refund within 30 days…", 17, MUTED, kind="mono", anchor="lm", a=xa)
    c.text(592, 628, "[2] Our refund policy allows…", 17, MUTED, kind="mono", anchor="lm", a=xa)
    c.text(592, 656, "</context>", 15.5, MUTED, kind="mono", anchor="lm", a=xa * 0.95)
    c.text(760, 780, "system rules stay above document text", 18, MUTED, anchor="mm", a=pa * 0.95)

    arrow_progress(c, (978, 520), (1044, 520), PURPLE, seg(lt, 1.15, 1.4), width=4, head=16)

    # --- LLM block -------------------------------------------------------
    llm_a = seg(lt, 0.95, 1.3)
    gen = seg(lt, 1.45, 1.7) * (1.0 - seg(lt, 3.15, 3.35))
    gen_pulse = gen * (0.5 + 0.5 * math.sin(t * 9.0))
    c.rect(
        1050,
        340,
        230,
        330,
        PURPLE,
        fill=PANEL,
        fill_a=0.93,
        width=3,
        radius=22,
        a=llm_a,
        glow=0.45 * llm_a + 0.5 * gen_pulse,
    )
    x0, y0 = 1134, 372
    c.rect(x0, y0, 62, 62, PURPLE, fill=PURPLE, fill_a=0.12, width=2.6, radius=11, a=llm_a)
    c.rect(x0 + 20, y0 + 20, 22, 22, PURPLE, fill=PURPLE, fill_a=0.35, width=0, radius=5, a=llm_a)
    for k in range(4):
        off = 12 + k * 12
        c.line([(x0, y0 + off), (x0 - 10, y0 + off)], PURPLE, width=2.3, a=llm_a * 0.85)
        c.line([(x0 + 62, y0 + off), (x0 + 72, y0 + off)], PURPLE, width=2.3, a=llm_a * 0.85)
        c.line([(x0 + off, y0), (x0 + off, y0 - 10)], PURPLE, width=2.3, a=llm_a * 0.85)
        c.line([(x0 + off, y0 + 62), (x0 + off, y0 + 72)], PURPLE, width=2.3, a=llm_a * 0.85)
    c.text(1165, 480, "LLM", 38, PURPLE, bold=True, anchor="mm", a=llm_a)
    c.text(1165, 520, "answers from", 17, MUTED, anchor="mm", a=llm_a * 0.95)
    c.text(1165, 544, "evidence only", 17, MUTED, anchor="mm", a=llm_a * 0.95)
    c.text(1165, 622, "temp 0.0 · configurable", 15, MUTED, kind="mono", anchor="mm", a=llm_a * 0.9)

    arrow_progress(c, (1286, 505), (1324, 505), TEAL, seg(lt, 1.35, 1.55), width=3.5, head=13)

    # --- Answer panel ----------------------------------------------------
    aa = seg(lt, 0.4, 0.75)
    panel(c, 1330, 212, 540, 630, TEAL, aa, glow=0.45)
    c.text(1358, 248, "GROUNDED ANSWER", 23, TEAL, bold=True, anchor="lm", a=aa)
    c.line([(1358, 274), (1842, 274)], GRID, width=2, a=aa)

    s1 = "Keep the receipt for any"
    s2 = "refund within 30 days. "
    full = s1 + " " + s2
    frac = ease_io(seg(lt, 1.55, 2.95))
    n = int(round(len(full) * frac))
    line1 = full[: min(n, len(s1))]
    rem = max(0, n - len(s1) - 1)
    line2 = s2[: min(rem, len(s2))]
    ty1, ty2 = 330, 384
    if line1:
        c.text(1358, ty1, line1, 29, CREAM, kind="semibold", anchor="lm", a=aa)
    if line2:
        c.text(1358, ty2, line2, 29, CREAM, kind="semibold", anchor="lm", a=aa)
    if 0 < frac < 1:
        if rem <= len(s2):
            cx_cur = 1358 + c.text_w(line2, 29, "semibold")
            cy_cur = ty2
        else:
            cx_cur = 1358 + c.text_w(line1, 29, "semibold")
            cy_cur = ty1
        c.rect(cx_cur + 5, cy_cur - 20, 4, 40, TEAL, fill=TEAL, fill_a=1.0, width=0, radius=2, a=aa)

    cite_pos: tuple[float, float] | None = None
    if frac >= 1.0:
        lw2 = c.text_w(s2, 29, "semibold")
        ccx = 1358 + lw2 + 34
        ccy = ty2
        cite_glow = 0.8 + 0.3 * math.sin(t * 6.0)
        c.rect(
            ccx - 28,
            ccy - 21,
            56,
            42,
            YELLOW,
            fill=YELLOW,
            fill_a=0.16,
            width=2.6,
            radius=10,
            a=aa,
            glow=cite_glow,
        )
        c.text(ccx, ccy, "[1]", 25, YELLOW, kind="mono", bold=True, anchor="mm", a=aa)
        cite_pos = (ccx, ccy)

    va = seg(lt, 2.95, 3.2)
    c.line([(1358, 446), (1842, 446)], GRID, width=2, a=aa * va)

    r1 = seg(lt, 3.0, 3.3)
    check_mark(c, 1378, 486, 12, TEAL, r1)
    c.text(1404, 486, "citation [1] matches chunk 3", 21, CREAM, kind="semibold", anchor="lm", a=r1)

    r2 = seg(lt, 3.25, 3.55)
    x_mark(c, 1378, 532, 12, RED, r2)
    fake_txt = "[9] fabricated → rejected"
    c.text(1404, 532, fake_txt, 21, RED, kind="semibold", anchor="lm", a=r2)
    if r2 > 0:
        fw = c.text_w(fake_txt, 21, "semibold")
        c.line([(1404, 532), (1404 + fw * ease_io(r2), 532)], RED, width=2.4, a=r2 * 0.9)

    sp = seg(lt, 3.45, 3.75)
    pill(c, 1600, 610, "source: refund_policy.md · chunk 3", YELLOW, size=19, pad_x=18, h=40, a=sp)

    ab = seg(lt, 3.95, 4.3)
    c.rect(1358, 710, 484, 90, RED, fill=RED, fill_a=0.06, width=2, radius=16, a=ab, glow=0.2 * ab)
    c.text(1378, 736, "IF EVIDENCE IS MISSING", 15, MUTED, kind="mono", anchor="lm", a=ab)
    c.text(
        1378,
        770,
        "model abstains instead of guessing",
        21,
        CREAM,
        kind="semibold",
        anchor="lm",
        a=ab,
    )
    x_mark(c, 1808, 762, 16, RED, ab)

    # --- Citation curve from the answer back to the source card ----------
    link = ease_io(seg(lt, 3.65, 4.45))
    if link > 0 and cite_pos is not None:
        p0 = (cite_pos[0] + 22, cite_pos[1] - 24)
        p1 = (cite_pos[0] - 150, cite_pos[1] - 400)
        p2 = (500, -60)
        p3 = (330, 298)
        steps = 72
        pts = [cubic(p0, p1, p2, p3, (i / steps) * link) for i in range(steps + 1)]
        if len(pts) >= 2:
            c.line(pts, YELLOW, width=4, glow=1.0)
            tip, prev = pts[-1], pts[-2]
            ang = math.atan2(tip[1] - prev[1], tip[0] - prev[0])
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
                1000,
                104,
                "citation links to its source",
                23,
                YELLOW,
                kind="semibold",
                anchor="mm",
                a=seg(link, 0.92, 1.0),
            )
        arrive = seg(lt, 4.4, 4.7)
        if arrive > 0:
            # Outline-only pulse: c.rect fills opaquely and would paint over the card text.
            pulse = 0.7 + 0.3 * math.sin(t * 5.0)
            rad = 18 * SS
            for grow, alpha in ((11, 0.08), (6, 0.16)):
                c.d.rounded_rectangle(
                    [
                        (74 - grow) * SS,
                        (298 - grow) * SS,
                        (496 + grow) * SS,
                        (490 + grow) * SS,
                    ],
                    radius=rad + grow * SS,
                    outline=c.col(YELLOW, alpha * arrive * pulse),
                    width=max(1, int(round(5.0 * SS))),
                )
            c.d.rounded_rectangle(
                [74 * SS, 298 * SS, 496 * SS, 490 * SS],
                radius=rad,
                outline=c.col(YELLOW, arrive),
                width=max(1, int(round(4.2 * SS))),
            )


# ---------------------------------------------------------------------------
# Scene 7: Reproducible evaluation
# ---------------------------------------------------------------------------


METRIC_CARDS: list[tuple[str, str, tuple[int, int, int], str | None]] = [
    ("Recall@K", "relevant found / relevant", BLUE, "K = 1 · 3 · 5"),
    ("Precision@K", "relevant found / K", TEAL, "K = 1 · 3 · 5"),
    ("Hit Rate@K", "any relevant in top K", YELLOW, "K = 1 · 3 · 5"),
    ("MRR", "1 / first relevant rank", PURPLE, None),
    ("NDCG@K", "rank-weighted gain", BLUE, "K = 1 · 3 · 5"),
    ("Abstention rate", "answered vs abstained", TEAL, None),
]


def scene_eval(c: Canvas, t: float) -> None:
    c.master = fade(t, SCENE_TIMES[7][0], SCENE_TIMES[7][1], 0.3, 0.3)
    lt = t - SCENE_TIMES[7][0]

    step_badge(c, 128, 156, "7", "Evaluate reproducibly", TEAL, seg(lt, 0.05, 0.35))

    # --- Endpoint / run summary panel -----------------------------------
    la = seg(lt, 0.08, 0.42)
    panel(c, 60, 212, 560, 640, BLUE, la, glow=0.3)
    c.text(
        88, 250, "POST /api/v1/evaluation/run", 22, BLUE, kind="mono", bold=True, anchor="lm", a=la
    )
    c.line([(88, 278), (588, 278)], GRID, width=2, a=la)

    rows = [
        ("dataset", "refund_eval · v1"),
        ("mode", "both (retrieval + generation)"),
        ("retrieval", "hybrid · lexical rerank"),
        ("output", "JSON + Markdown report"),
        ("stored in", "evaluation_runs (PostgreSQL)"),
    ]
    for i, (k, v) in enumerate(rows):
        ra = seg(lt, 0.2 + i * 0.07, 0.42 + i * 0.07)
        cy = 316 + i * 44
        c.text(88, cy, k, 17, MUTED, kind="mono", anchor="lm", a=ra)
        c.text(588, cy, v, 19, CREAM, kind="mono", anchor="rm", a=ra)
    c.line([(88, 528), (588, 528)], GRID, width=2, a=la)

    sa = seg(lt, 0.7, 1.0)
    c.rect(
        88, 552, 500, 120, TEAL, fill=TEAL, fill_a=0.05, width=2.2, radius=16, a=sa, glow=0.25 * sa
    )
    done = seg(lt, 0.95, 1.3)
    scol = mix(YELLOW, TEAL, done)
    c.circle(
        118,
        586,
        10,
        scol,
        fill=scol,
        fill_a=0.85 if done > 0 else 0.35,
        width=2,
        a=sa,
        glow=0.5 * sa,
    )
    c.text(142, 586, "run status: completed", 20, TEAL, kind="mono", anchor="lm", a=sa * done)
    c.text(112, 624, "config snapshot persisted", 19, MUTED, anchor="lm", a=sa * done)
    c.text(112, 654, "results + concise report attached", 19, MUTED, anchor="lm", a=sa * done)

    for i, line in enumerate(
        [
            "config snapshot: chunking · retrieval · reranker",
            "models · prompt version · timestamp",
        ]
    ):
        c.text(
            340,
            720 + i * 30,
            line,
            17.5,
            MUTED,
            anchor="mm",
            a=seg(lt, 1.1 + i * 0.08, 1.45 + i * 0.08),
        )
    c.text(
        340,
        800,
        "same dataset + config = comparable runs",
        18,
        TEAL,
        kind="semibold",
        anchor="mm",
        a=seg(lt, 1.35, 1.7),
    )

    # --- Metric cards ----------------------------------------------------
    for idx, (name, sub, col, tag) in enumerate(METRIC_CARDS):
        col_i, row_i = idx % 3, idx // 3
        x = 660 + col_i * 408
        y = 212 + row_i * 180
        ca = seg(lt, 0.15 + idx * 0.09, 0.45 + idx * 0.09)
        if ca <= 0.0:
            continue
        c.rect(
            x, y, 380, 156, col, fill=PANEL, fill_a=0.92, width=2.5, radius=18, a=ca, glow=0.35 * ca
        )
        c.text(x + 26, y + 40, name, 27, CREAM, bold=True, anchor="lm", a=ca)
        if tag:
            c.text(x + 354, y + 40, tag, 15.5, MUTED, kind="mono", anchor="rm", a=ca * 0.95)
        c.text(x + 26, y + 76, sub, 18, MUTED, anchor="lm", a=ca * 0.95)
        grow = ease_out(seg(lt, 0.55 + idx * 0.09, 0.95 + idx * 0.09))
        for k in range(6):
            bh = (10 + ((k * 7 + idx * 5) % 26)) * grow
            c.rect(
                x + 26 + k * 16,
                y + 132 - bh,
                9,
                bh,
                col,
                fill=col,
                fill_a=0.55,
                width=0,
                radius=3,
                a=ca,
            )

    # --- Lower cards: deterministic vs LLM-judged ------------------------
    da = seg(lt, 1.3, 1.62)
    c.rect(
        660, 574, 584, 256, BLUE, fill=BLUE, fill_a=0.05, width=2.5, radius=18, a=da, glow=0.25 * da
    )
    c.text(688, 608, "deterministic signals", 22, BLUE, bold=True, anchor="lm", a=da)
    det_lines = [
        "answered · abstained counts",
        "abstention rate",
        "invalid citation markers",
        "average citations · latency",
    ]
    for i, line in enumerate(det_lines):
        a_i = seg(lt, 1.42 + i * 0.07, 1.66 + i * 0.07)
        c.circle(696, 650 + i * 34, 3.5, BLUE, fill=BLUE, fill_a=0.8, width=0, a=a_i)
        c.text(710, 650 + i * 34, line, 18.5, CREAM, kind="semibold", anchor="lm", a=a_i)
    c.text(952, 796, "bookkeeping, not quality scores", 16.5, MUTED, anchor="mm", a=da * 0.95)

    ga = seg(lt, 1.55, 1.87)
    c.rect(
        1272,
        574,
        584,
        256,
        PURPLE,
        fill=PURPLE,
        fill_a=0.05,
        width=2.5,
        radius=18,
        a=ga,
        glow=0.25 * ga,
    )
    c.text(1300, 608, "RAGAS adapter", 22, PURPLE, bold=True, anchor="lm", a=ga)
    chip(c, 1828, 608, "optional", PURPLE, a=ga, size=17, h=32, pad_x=12, anchor="ra")
    rag_lines = [
        "faithfulness · answer relevancy",
        "context precision · context recall",
        "answer correctness",
    ]
    for i, line in enumerate(rag_lines):
        a_i = seg(lt, 1.68 + i * 0.07, 1.92 + i * 0.07)
        c.circle(1308, 650 + i * 34, 3.5, PURPLE, fill=PURPLE, fill_a=0.8, width=0, a=a_i)
        c.text(1322, 650 + i * 34, line, 18.5, CREAM, kind="semibold", anchor="lm", a=a_i)
    c.text(
        1564, 762, "LLM-judged · needs provider credentials", 16.5, MUTED, anchor="mm", a=ga * 0.95
    )
    c.text(1564, 790, "not part of offline tests", 16.5, MUTED, anchor="mm", a=ga * 0.95)

    c.text(
        960,
        900,
        "retrieval and generation evaluated separately  ·  every run records its full config",
        23,
        CREAM,
        kind="semibold",
        anchor="mm",
        a=seg(lt, 2.2, 2.6),
    )


# ---------------------------------------------------------------------------
# Scene 8: End card
# ---------------------------------------------------------------------------


def scene_outro(c: Canvas, t: float) -> None:
    c.master = fade(t, SCENE_TIMES[8][0], SCENE_TIMES[8][1], 0.25, 0.35)
    lt = t - SCENE_TIMES[8][0]

    ea = ease_out(seg(lt, 0.12, 0.6))
    ey = 282 + (1 - ea) * 16
    rich_text(c, 960, ey, [("RAG", BLUE), ("Forge", TEAL)], 112, a=ea)
    ul = ease_io(seg(lt, 0.35, 0.8))
    if ul > 0:
        c.line([(960 - 235 * ul, ey + 142), (960 + 235 * ul, ey + 142)], BLUE, width=5, glow=1.0)
    c.text(
        960,
        ey + 178,
        "Native RAG. Hybrid retrieval. Grounded answers.",
        40,
        CREAM,
        kind="light",
        anchor="ma",
        a=seg(lt, 0.5, 0.9),
    )
    c.text(
        960,
        612,
        "upload → chunk → embed → hybrid → rerank → cite → evaluate",
        24,
        MUTED,
        kind="mono",
        anchor="mm",
        a=seg(lt, 0.7, 1.05),
    )
    chip_row(
        c,
        700,
        [
            ("FastAPI", BLUE),
            ("PostgreSQL + pgvector", TEAL),
            ("SQLAlchemy + Alembic", PURPLE),
            ("pytest", YELLOW),
            ("Docker Compose", BLUE),
        ],
        a=seg(lt, 0.9, 1.25),
        size=22,
        h=44,
        pad_x=20,
        gap=18,
    )
    pill(
        c,
        960,
        800,
        "M0–M6 implemented & tested  ·  M7 optional & planned",
        TEAL,
        size=22,
        pad_x=26,
        h=48,
        a=seg(lt, 1.3, 1.7),
    )
    c.text(
        960,
        884,
        "A visual tour of the RAGForge native pipeline",
        22,
        MUTED,
        anchor="mm",
        a=seg(lt, 1.6, 2.0),
    )


# ==== SCENES ====


# ---------------------------------------------------------------------------
# Frame composition
# ---------------------------------------------------------------------------

SCENES = [
    scene_title,
    scene_upload,
    scene_chunk,
    scene_embed,
    scene_hybrid,
    scene_rerank,
    scene_answer,
    scene_eval,
    scene_outro,
]

BG_IMG: Image.Image | None = None


def render_frame(t: float) -> Image.Image:
    assert BG_IMG is not None
    img = BG_IMG.copy()
    c = Canvas(img, 1.0)
    draw_ambient(c, t)
    for (t0, t1), fn in zip(SCENE_TIMES, SCENES, strict=True):
        if t0 <= t < t1:
            fn(c, t)
            break
    draw_chrome(c, t)
    fade_out = seg(t, DURATION - 0.3, DURATION)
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
        target = slot - 0.12
        rate = 4
        raw = BUILD / f"beat{i}.mp3"
        dur = 0.0
        for _ in range(5):
            comm = edge_tts.Communicate(text, VOICE, rate=f"+{rate}%")
            await comm.save(str(raw))
            dur = kit._media_duration(raw)
            if dur <= target:
                break
            rate = min(16, rate + max(2, int(math.ceil((dur / target - 1.0) * 100)) + 2))
        wav_path = BUILD / f"beat{i}.wav"
        tempo = max(1.0, dur / target) if dur > target else 1.0
        cmd = [kit.FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw)]
        if tempo > 1.001:
            cmd += ["-filter:a", f"atempo={min(tempo, 1.12):.4f}"]
        cmd += ["-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)]
        subprocess.run(cmd, check=True)
        fitted.append(wav_path)
        print(
            f"beat {i}: raw {dur:.2f}s slot {slot:.2f}s rate +{rate}% tempo {tempo:.2f}",
            flush=True,
        )
    return fitted


def build_audio() -> Path:
    fitted = asyncio.run(_synthesize_beats())
    narration = np.zeros((int(SR * DURATION), 2), dtype=np.float32)
    for i, wav_path in enumerate(fitted):
        clip = kit._read_mono_wav(wav_path)
        start = int(NARRATION[i][0] * SR)
        end = min(start + len(clip), len(narration))
        clip = clip[: end - start] * 0.95
        narration[start:end, 0] += clip
        narration[start:end, 1] += clip
    music = kit._make_music(duration=DURATION)
    env = np.abs(narration[:, 0])
    win = int(0.05 * SR)
    kernel = np.ones(win, dtype=np.float32) / win
    smooth = np.convolve(env, kernel, mode="same")
    duck = 1.0 - 0.45 * np.clip(smooth * 7.0, 0, 1)
    mix_arr = narration + music * duck[:, None]
    peak = float(np.max(np.abs(mix_arr)))
    if peak > 0.92:
        mix_arr *= 0.92 / peak
    out = BUILD / "soundtrack.wav"
    pcm = (np.clip(mix_arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(out), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return out


# ---------------------------------------------------------------------------
# Video render
# ---------------------------------------------------------------------------

DEFAULT_PREVIEW_TIMES = [
    1.4,
    4.4,
    6.8,
    9.6,
    11.8,
    15.0,
    17.6,
    20.5,
    22.9,
    26.4,
    28.8,
    32.2,
    34.8,
    38.2,
    40.4,
    43.2,
    45.3,
    47.0,
]


def render_preview() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    raw = os.environ.get("PREVIEW_TIMES")
    times = [float(x) for x in raw.split(",") if x.strip()] if raw else DEFAULT_PREVIEW_TIMES
    thumbs = []
    for i, t in enumerate(times):
        im = render_frame(t)
        im.save(BUILD / f"p2_{i:02d}_{t:.2f}.png")
        thumbs.append(im.resize((640, 360), Image.Resampling.LANCZOS))
    for gi in range(0, len(thumbs), 9):
        group = thumbs[gi : gi + 9]
        cols = 3
        rows = math.ceil(len(group) / cols)
        sheet = Image.new("RGB", (cols * 640, rows * 360), (0, 0, 0))
        for j, th in enumerate(group):
            sheet.paste(th, ((j % cols) * 640, (j // cols) * 360))
        sheet.save(BUILD / f"sheet_{gi // 9 + 1}.png")
    print("preview written to", BUILD, f"({len(times)} frames)", flush=True)


def render_video(soundtrack: Path) -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    cmd = [
        kit.FFMPEG,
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
            if i % 90 == 0:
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
        kit.FFMPEG,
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
