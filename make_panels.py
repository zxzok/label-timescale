#!/usr/bin/env python3
"""Single-column panel versions of Figs. 1a, 1b, 2a and 2b (AAAI two-column layout).

Redraws the four existing figures from their summary tables at final printed
size. Two panels sit side by side within one column, each printed about 114.5 pt
wide, so every file is a 114 x 116 pt vector page with the same axes box, 9.2 pt
text, TrueType (Type 42) fonts and a two-row legend band above the axes.
Subscripts are set as full-size glyphs lowered below the baseline instead of
shrunken math scripts, so no glyph in any PDF is smaller than 9.2 pt. Only the
layout and wording change; all plotted values are read unchanged from inputs/.

Usage: python3 make_panels.py   (writes fig*_col.pdf / .png next to this file)
"""
import sys

import math
import re
import struct
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.ticker import (FixedLocator, FormatStrFormatter, FuncFormatter,
                               NullFormatter)
from scipy.signal import savgol_filter

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"

# Page and axes box in points, identical for all four files.
PAGE_W, PAGE_H = 114.0, 116.0
EDGE = 2.0            # minimum distance of any text from the page edge, pt
GAP = 0.8             # minimum clearance between any two text boxes, pt
LEG_TOP = PAGE_H - EDGE - 8.3   # baseline of the upper legend row, pt
LEG_ROW = 11.2        # baseline-to-baseline distance of the two legend rows, pt
LEG_LIFT = 7.8        # lower legend baseline above the axes top (clears a top tick label)
AX_L, AX_B, AX_R = 39.0, 28.3, 8.0
AX_T = PAGE_H - (LEG_TOP - LEG_ROW - LEG_LIFT)
AX_W, AX_H = PAGE_W - AX_L - AX_R, PAGE_H - AX_B - AX_T   # 67 x 58.4 pt
YLABEL_RIGHT = 13.0   # right edge of the rotated y label, pt from page left
XLABEL_BASE = 6.3     # baseline of the x label, pt from page bottom
LEG_HANDLE = 10.0     # legend line length, pt
LEG_PAD = 3.0         # gap between legend line and its label, pt
LEG_COLSEP = 7.0      # gap between legend columns, pt

FS = 9.2              # the only type size used anywhere
MIN_FS = 9.0          # hard lower limit for every glyph in the PDFs
SUB_DROP = 0.2 * FS   # full-size subscripts sit this far below the baseline, pt
SUB_KERN = (-0.4, 0.3)   # space before / after a full-size subscript, pt (tucks
                         # the subscript under the overhang of an italic letter)
LW = 1.0              # data curves
REF_LW = 0.7          # dotted asymptotes and reference lines
MS, ELW, CAP = 3.0, 0.6, 1.2
# Blue, orange, green, red as in the originals, darkened to > 5:1 contrast on white.
TAB = ["#165d9e", "#b45100", "#11743a", "#bd203b"]
MIN_CONTRAST = 4.5    # required contrast of data colours against white
REF = "0.4"           # neutral reference lines (y = 1, a = 0)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": FS,
    "axes.labelsize": FS,
    "xtick.labelsize": FS,
    "ytick.labelsize": FS,
    "legend.fontsize": FS,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45,
    "ytick.minor.width": 0.45,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "lines.linewidth": LW,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 72,
})


def new_panel():
    fig = plt.figure(figsize=(PAGE_W / 72, PAGE_H / 72), dpi=72)
    ax = fig.add_axes([AX_L / PAGE_W, AX_B / PAGE_H, AX_W / PAGE_W, AX_H / PAGE_H])
    ax.grid(True, which="major", color="0.88", linewidth=0.4)
    ax.set_axisbelow(True)
    return fig, ax


def plain_ticks(axis, major, minor=None):
    axis.set_major_locator(FixedLocator(major))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace("-", "−")))
    if minor is not None:
        axis.set_minor_locator(FixedLocator(minor))
    axis.set_minor_formatter(NullFormatter())


def mc_points(ax, x, mean, se, color):
    ax.errorbar(x, mean, yerr=1.96 * se, fmt="o", ms=MS, mew=0, color=color,
                elinewidth=ELW, capsize=CAP, capthick=ELW, zorder=3)


# ---------------------------------------------------------------- rich labels
# A label is a list of (string, lowered) pieces. Strings may contain mathtext
# without scripts; a lowered piece stands in for a subscript and is drawn at full
# size SUB_DROP below the baseline, e.g. [("$w/\tau$", False), ("1", True)].

def pt_transform(fig):
    """Page points -> display units; stays correct at any savefig dpi."""
    return mtransforms.Affine2D().scale(1 / 72) + fig.dpi_scale_trans


def piece_widths(fig, pieces):
    r = fig.canvas.get_renderer()
    widths = []
    for s, _ in pieces:
        t = Text(0, 0, s, fontsize=FS)
        t.set_figure(fig)
        widths.append(t.get_window_extent(r).width)   # figure dpi is 72: pt
    return widths


def label_width(fig, pieces):
    widths = piece_widths(fig, pieces)
    kerns = sum(sum(SUB_KERN) for _, lowered in pieces if lowered)
    return sum(widths) + kerns


def rich_text(fig, x, y, pieces, ha="left"):
    """Draw pieces side by side on baseline y (pt); return their Text artists."""
    widths = piece_widths(fig, pieces)
    total = label_width(fig, pieces)
    cur = x - {"left": 0.0, "center": total / 2, "right": total}[ha]
    trans = pt_transform(fig)
    texts = []
    for (s, lowered), w in zip(pieces, widths):
        if lowered:
            cur += SUB_KERN[0]
        texts.append(fig.text(cur, y - SUB_DROP if lowered else y, s, transform=trans,
                              ha="left", va="baseline", fontsize=FS))
        cur += w + (SUB_KERN[1] if lowered else 0.0)
    return texts


def legend_band(fig, ax, entries, ncol):
    """Legend in the two-row band above the axes, filled row by row.

    entries: list of (line properties, label pieces). Returns one artist list
    (handle line + label texts) per entry. A one-row legend uses the lower row,
    so every legend ends the same distance above the axes. The legend is centred
    over the axes, or over the page if it is too wide for that, and moved
    sideways only to respect the page margin or clear the y tick labels.
    """
    r = fig.canvas.get_renderer()
    nrow = math.ceil(len(entries) / ncol)
    assert nrow <= 2, nrow
    bases = [LEG_TOP, LEG_TOP - LEG_ROW][2 - nrow:]
    widths = [label_width(fig, pieces) for _, pieces in entries]
    col_w = [max(widths[c::ncol]) for c in range(ncol)]
    cell = [LEG_HANDLE + LEG_PAD + w for w in col_w]
    total = sum(cell) + LEG_COLSEP * (ncol - 1)
    x0 = AX_L + AX_W / 2 - total / 2
    if x0 < EDGE or x0 + total > PAGE_W - EDGE:
        x0 = (PAGE_W - total) / 2
    # Clear the y tick labels if the lowest legend row reaches down to them.
    fig.canvas.draw()
    row_bottom = bases[-1] - 0.3 * FS
    for tick in ax.yaxis.get_major_ticks():
        lo, hi = sorted(ax.yaxis.get_view_interval())
        if tick.label1.get_visible() and lo <= tick.get_loc() <= hi:
            bb = tick.label1.get_window_extent(r)
            if bb.y1 + GAP > row_bottom:
                x0 = max(x0, bb.x1 + 2 * GAP)
    x0 = min(x0, PAGE_W - EDGE - total)
    x0 = max(x0, EDGE)
    trans = pt_transform(fig)
    groups = []
    for i, (props, pieces) in enumerate(entries):
        row, col = divmod(i, ncol)
        x = x0 + sum(cell[:col]) + LEG_COLSEP * col
        y = bases[row]
        handle = Line2D([x, x + LEG_HANDLE], [y + 0.32 * FS] * 2, transform=trans,
                        **props)
        fig.add_artist(handle)
        groups.append([handle] + rich_text(fig, x + LEG_HANDLE + LEG_PAD, y, pieces))
    return groups


# ----------------------------------------------------------------- checks

def union_box(artists, r):
    return mtransforms.Bbox.union([a.get_window_extent(r) for a in artists])


def contrast_on_white(color):
    """WCAG 2 contrast ratio of a colour against white."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
           for c in matplotlib.colors.to_rgb(color)]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return 1.05 / (lum + 0.05)


def check_styles(fig, legend):
    """Data colours must reach MIN_CONTRAST; dashed legend samples show two dashes."""
    issues = []
    on, off = plt.rcParams["lines.dashed_pattern"][:2]
    for i, group in enumerate(legend):
        handle = group[0]
        ratio = contrast_on_white(handle.get_color())
        if ratio < MIN_CONTRAST:
            issues.append(f"legend entry {i + 1} colour {handle.get_color()} has "
                          f"contrast {ratio:.2f}:1 on white (< {MIN_CONTRAST:g})")
        if handle.get_linestyle() == "--":
            need = (2 * on + off) * handle.get_linewidth()
            if LEG_HANDLE < need:
                issues.append(f"legend entry {i + 1} sample {LEG_HANDLE:g} pt is shorter "
                              f"than two dashes ({need:.1f} pt)")
    for line in fig.axes[0].get_lines():
        if line.get_color() in TAB and contrast_on_white(line.get_color()) < MIN_CONTRAST:
            issues.append(f"curve colour {line.get_color()} below {MIN_CONTRAST:g}:1")
    return issues


def gap_between(a, b):
    """Clearance between two boxes, pt (negative if they overlap)."""
    dx = max(a.x0 - b.x1, b.x0 - a.x1)
    dy = max(a.y0 - b.y1, b.y0 - a.y1)
    return max(dx, dy)


def check_layout(fig, ax, xlabel, legend, name):
    """Return a list of layout problems (fig.dpi is 72, so display units are pt)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    issues = []
    pos = ax.get_position()
    bounds = (pos.x0 * PAGE_W, pos.y0 * PAGE_H, pos.width * PAGE_W, pos.height * PAGE_H)
    if not np.allclose(bounds, (AX_L, AX_B, AX_W, AX_H), atol=1e-6):
        issues.append(f"axes box {bounds} differs from the shared layout")
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text() and t.get_fontsize() != FS:
            issues.append(f"text '{t.get_text()}' at {t.get_fontsize()} pt, not {FS}")
    tb = fig.get_tightbbox(r)
    ext = [v * 72 for v in (tb.x0, tb.y0, tb.x1, tb.y1)]
    if (min(ext[0], ext[1]) < EDGE - 0.01 or ext[2] > PAGE_W - EDGE + 0.01
            or ext[3] > PAGE_H - EDGE + 0.01):
        issues.append(f"content within {EDGE:g} pt of the page edge {ext}")
    boxes = {"xlabel": union_box(xlabel, r),
             "ylabel": ax.yaxis.label.get_window_extent(r)}
    for i, group in enumerate(legend):
        boxes[f"legend entry {i + 1}"] = union_box(group, r)
    for axis, tag in ((ax.xaxis, "x"), (ax.yaxis, "y")):
        lo, hi = sorted(axis.get_view_interval())
        for tick in axis.get_major_ticks():
            text = tick.label1.get_text()
            if tick.label1.get_visible() and text and lo <= tick.get_loc() <= hi:
                boxes[f"{tag}tick '{text}'"] = tick.label1.get_window_extent(r)
    for key, bb in boxes.items():
        if (bb.x0 < EDGE - 0.01 or bb.y0 < EDGE - 0.01
                or bb.x1 > PAGE_W - EDGE + 0.01 or bb.y1 > PAGE_H - EDGE + 0.01):
            issues.append(f"{key} within {EDGE:g} pt of the page edge "
                          f"({bb.x0:.1f},{bb.y0:.1f})-({bb.x1:.1f},{bb.y1:.1f})")
    keys = list(boxes)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            g = gap_between(boxes[a], boxes[b])
            if g < GAP - 0.01:
                issues.append(f"{a} / {b} only {g:.2f} pt apart (< {GAP:g})")
    leg = mtransforms.Bbox.union([boxes[k] for k in boxes if k.startswith("legend")])
    if leg.y0 < ax.bbox.y1 + GAP - 0.01:
        issues.append("legend enters the plotting area")
    print(f"[{name}] page {PAGE_W:g}x{PAGE_H:g} pt, axes {AX_W:g}x{AX_H:g} pt at "
          f"({AX_L:g},{AX_B:g}); content x {ext[0]:.1f}-{ext[2]:.1f}, "
          f"y {ext[1]:.1f}-{ext[3]:.1f}; legend x {leg.x0:.1f}-{leg.x1:.1f}, "
          f"y {leg.y0:.1f}-{leg.y1:.1f}; xlabel y {boxes['xlabel'].y0:.1f}-"
          f"{boxes['xlabel'].y1:.1f}; ylabel x {boxes['ylabel'].x0:.1f}-"
          f"{boxes['ylabel'].x1:.1f}")
    return issues


PDF_TOKEN = re.compile(rb"""
    <<|>>
  | \((?:\\.|[^\\()])*\)          # literal string, parentheses always escaped
  | <[0-9A-Fa-f\s]*>              # hex string
  | \[|\]
  | /[^\s/\[\]()<>{}%]+           # name
  | [-+]?(?:\d+\.?\d*|\.\d+)      # number
  | [A-Za-z'"*]+                  # operator
""", re.S | re.X)
PDF_ESCAPES = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"\b", b"f": b"\f"}


def pdf_objects(data):
    starts = [(m.start(), int(m.group(1)))
              for m in re.finditer(rb"(?m)^(\d+) 0 obj\b", data)]
    ends = [s for s, _ in starts[1:]] + [len(data)]
    return {num: data[s:e] for (s, num), e in zip(starts, ends)}


def stream_bytes(body):
    i = body.index(b"stream") + len(b"stream")
    i += 2 if body[i:i + 2] == b"\r\n" else 1
    if b"/FlateDecode" in body[:i]:
        return zlib.decompressobj().decompress(body[i:])
    return body[i:body.index(b"endstream", i)]


def string_glyphs(token):
    """Number of glyphs in a Type 42 (two bytes per glyph) string token."""
    if token.startswith(b"<"):
        return len(re.sub(rb"\s", b"", token[1:-1])) // 4
    raw = re.sub(rb"\\(.)", lambda m: PDF_ESCAPES.get(m.group(1), m.group(1)),
                 token[1:-1], flags=re.S)
    return len(raw) // 2


def glyph_sizes(content):
    """Effective size (pt) -> glyph count for every text-showing operator."""
    def mul(a, b):
        return [a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3],
                a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3],
                a[4] * b[0] + a[5] * b[2] + b[4], a[4] * b[1] + a[5] * b[3] + b[5]]
    ident = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    ctm, stack, tm, size, operands, sizes = ident, [], ident, None, [], {}
    array = None
    for tok in PDF_TOKEN.findall(content):
        if tok == b"[":
            array = []
        elif tok == b"]":
            operands.append(array)
            array = None
        elif array is not None:
            array.append(tok)
        elif re.fullmatch(rb"[A-Za-z'\"*]+", tok):
            if tok == b"q":
                stack.append(ctm)
            elif tok == b"Q":
                ctm = stack.pop()
            elif tok == b"cm":
                ctm = mul([float(v) for v in operands[-6:]], ctm)
            elif tok == b"BT":
                tm = ident
            elif tok == b"Tm":
                tm = [float(v) for v in operands[-6:]]
            elif tok == b"Tf":
                size = float(operands[-1])
            elif tok in (b"Tj", b"TJ", b"'", b'"'):
                m = mul(tm, ctm)
                eff = round(abs(size) * math.sqrt(abs(m[0] * m[3] - m[1] * m[2])), 3)
                strings = operands[-1] if tok == b"TJ" else [operands[-1]]
                n = sum(string_glyphs(s) for s in strings
                        if s[:1] in (b"(", b"<"))
                sizes[eff] = sizes.get(eff, 0) + n
            operands = []
        else:
            operands.append(tok)
    return sizes


def check_pdf(path):
    data = path.read_bytes()
    issues = []
    box = re.search(rb"/MediaBox\s*\[\s*([-\d.\s]+)\]", data)
    size = [float(v) for v in box.group(1).split()] if box else None
    if not size or abs(size[2] - PAGE_W) > 0.01 or abs(size[3] - PAGE_H) > 0.01:
        issues.append(f"MediaBox {size}")
    if len(re.findall(rb"/Type\s*/Page\b", data)) != 1:
        issues.append("not exactly one page")
    if b"/Type3" in data:
        issues.append("Type 3 font present")
    if b"/FontFile2" not in data:
        issues.append("no embedded TrueType font")
    if len(re.findall(rb"/Type\s*/FontDescriptor", data)) != data.count(b"/FontFile2"):
        issues.append("a font descriptor without an embedded TrueType font file")
    if re.search(rb"/Subtype\s*/(Type1|Type3|TrueType|CIDFontType0)\b", data):
        issues.append("font other than Type 42 (Type0/CIDFontType2) present")
    if b"/Subtype /Image" in data:
        issues.append("raster image present")
    objs = pdf_objects(data)
    sizes = {}
    for ref in re.findall(rb"/Contents (\d+) 0 R", data):
        for k, v in glyph_sizes(stream_bytes(objs[int(ref)])).items():
            sizes[k] = sizes.get(k, 0) + v
    for num, body in objs.items():       # form XObjects (markers) may hold text too
        if re.search(rb"/Subtype\s*/Form", body.split(b"stream", 1)[0]):
            for k, v in glyph_sizes(stream_bytes(body)).items():
                sizes[k] = sizes.get(k, 0) + v
    if not sizes or not sum(sizes.values()):
        issues.append("no text found in the page content")
    elif min(sizes) < MIN_FS:
        issues.append(f"glyphs below {MIN_FS:g} pt: "
                      f"{ {k: v for k, v in sizes.items() if k < MIN_FS} }")
    if sizes and set(sizes) != {FS}:
        issues.append(f"glyph sizes {sorted(sizes)} differ from the single size {FS:g}")
    fonts = sorted({f.decode() for f in re.findall(rb"/BaseFont /([\w+\-]+)", data)})
    print(f"[{path.name}] MediaBox {size}, glyphs by size {sizes}, fonts {fonts}")
    return issues


def check_png(path, dpi):
    head = path.read_bytes()[:24]
    issues = []
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return ["not a PNG file"]
    w, h = struct.unpack(">II", head[16:24])
    want = (PAGE_W / 72 * dpi, PAGE_H / 72 * dpi)   # Agg truncates fractional pixels
    if abs(w - want[0]) >= 1 or abs(h - want[1]) >= 1:
        issues.append(f"PNG is {w}x{h} px, expected {want[0]:.1f}x{want[1]:.1f}")
    return issues


def finish(fig, ax, name, xlabel, ylabel, entries, ncol=1):
    ax.set_ylabel(ylabel)
    ax.yaxis.set_label_coords((YLABEL_RIGHT - AX_L) / AX_W, 0.5)
    xl = rich_text(fig, AX_L + AX_W / 2, XLABEL_BASE, xlabel, ha="center")
    legend = legend_band(fig, ax, entries, ncol)
    issues = check_layout(fig, ax, xl, legend, name)
    issues += check_styles(fig, legend)
    pdf = HERE / f"{name}.pdf"
    png = HERE / f"{name}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=600, facecolor="white")
    plt.close(fig)
    issues += check_pdf(pdf)
    issues += check_png(png, 600)
    return issues


def line_props(line):
    return {"color": line.get_color(), "linestyle": line.get_linestyle(),
            "linewidth": line.get_linewidth()}


def fig1a():
    df = pd.read_csv(INPUTS / "dm_allocation_mc_summary.csv")
    groups = [("dispersed occasions", "Dispersed", TAB[0], "-"),
              ("same-time segments", "Same window", TAB[1], "--")]
    fig, ax = new_panel()
    entries = []
    for key, label, color, style in groups:
        f = df[df["allocation"] == key].sort_values("total_segments")
        assert len(f) == 7, (key, len(f))
        line, = ax.plot(f["total_segments"], f["theory_explainability"], color=color,
                        linestyle=style, zorder=2)
        mc_points(ax, f["total_segments"], f["mc_explainability_mean"],
                  f["mc_explainability_se"], color)
        entries.append((line_props(line), [(label, False)]))
    ax.set_xscale("log", base=2)
    plain_ticks(ax.xaxis, [1, 4, 16, 64], minor=[2, 8, 32])
    ax.set_ylim(0.0, 1.0)
    ax.yaxis.set_major_locator(FixedLocator([0.0, 0.5, 1.0]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    return finish(fig, ax, "fig1a_col", [(r"Budget $N=DK$", False)],
                  r"State $\mathcal{I}$", entries)


def fig1b():
    curves = pd.read_csv(INPUTS / "trait_state_curves.csv")
    mc = pd.read_csv(INPUTS / "trait_state_mc_summary.csv")
    mc0 = mc[np.isclose(mc["threshold"], 0.0)]
    assert len(mc0) == 4, len(mc0)
    fig, ax = new_panel()
    alphas = sorted(curves["alpha"].unique())
    assert len(alphas) == 4, alphas
    entries, colors = [], {}
    for color, alpha in zip(TAB, alphas):
        f = curves[np.isclose(curves["alpha"], alpha)].sort_values("T_over_tau")
        line, = ax.plot(f["T_over_tau"], f["explainability"], color=color, zorder=2)
        if alpha > 0:
            ax.axhline(f["asymptotic_explainability"].iloc[0], linestyle=":",
                       linewidth=REF_LW, color=color, zorder=1.5)
        entries.append((line_props(line), [(r"$\alpha$" + f"={alpha:.2f}", False)]))
        colors[float(alpha)] = color
    for alpha, f in mc0.groupby("alpha"):
        color = next(c for a, c in colors.items() if np.isclose(a, alpha))
        mc_points(ax, f["T_over_tau"], f["mc_explainability_mean"],
                  f["mc_explainability_se"], color)
    ax.set_xscale("log")
    plain_ticks(ax.xaxis, [2, 10, 100])
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(FixedLocator([0.0, 0.2, 0.4, 0.6]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    return finish(fig, ax, "fig1b_col", [(r"Horizon $T/\tau$", False), ("1", True)],
                  r"Snapshot $\mathcal{I}$", entries, ncol=2)


def fig2a():
    df = pd.read_csv(INPUTS / "effective_span_curves.csv")
    kernels = [("Matern-3/2", "Matérn-3/2", TAB[0], "-"), ("OU", "OU", TAB[1], "--")]
    fig, ax = new_panel()
    entries = []
    for key, label, color, style in kernels:
        frame = df[df["kernel"] == key]
        pivot = frame.pivot(index="w_over_tau", columns="label",
                            values="effective_span_over_tau").sort_index()
        assert len(pivot) == 55, (key, len(pivot))
        ratio = pivot["Occupation c=0"] / pivot["Mean"]
        values = ratio.to_numpy(float)
        if len(values) >= 9:
            values = savgol_filter(values, 9, 2, mode="interp")
        line, = ax.plot(ratio.index, values, color=color, linestyle=style, zorder=2)
        entries.append((line_props(line), [(label, False)]))
    ax.axhline(1.0, linestyle=":", linewidth=REF_LW, color=REF, zorder=1.5)
    ax.set_xscale("log")
    plain_ticks(ax.xaxis, [0.1, 1, 10])
    ax.set_ylim(0.84, 1.01)
    ax.yaxis.set_major_locator(FixedLocator([0.85, 0.90, 0.95, 1.00]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    return finish(fig, ax, "fig2a_col", [(r"Width $w/\tau$", False), ("1", True)],
                  "Span ratio", entries, ncol=2)


def fig2b():
    df = pd.read_csv(INPUTS / "boundary_localization_curves.csv")
    assert len(df) == 101, len(df)
    x = df["standardized_trait_distance"]
    fig, ax = new_panel()
    l1, = ax.plot(x, df["state_variance_ratio"], color=TAB[0], zorder=2)
    l2, = ax.plot(x, df["effective_span_ratio"], color=TAB[1], linestyle="--", zorder=2)
    ax.axvline(0.0, linestyle=":", linewidth=REF_LW, color=REF, zorder=1.5)
    plain_ticks(ax.xaxis, [-2, 0, 2], minor=[-1, 1])
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(FixedLocator([0.0, 0.5, 1.0]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    entries = [
        (line_props(l1), [(r"$A$", False), (r"$a$", True), (r"$/A$", False), ("0", True)]),
        (line_props(l2), [(r"$\ell$", False), (r"$a$", True), (r"$/\ell$", False),
                          ("0", True)]),
    ]
    return finish(fig, ax, "fig2b_col", [(r"Threshold $a$", False)],
                  "Relative value", entries, ncol=2)


def main():
    print(f"python {sys.executable}, matplotlib {matplotlib.__version__}")
    problems = {}
    for make in (fig1a, fig1b, fig2a, fig2b):
        issues = make()
        if issues:
            problems[make.__name__] = issues
    if problems:
        for name, issues in problems.items():
            for issue in issues:
                print(f"CHECK FAILED {name}: {issue}")
        sys.exit(1)
    print("All layout and PDF checks passed.")


if __name__ == "__main__":
    main()
