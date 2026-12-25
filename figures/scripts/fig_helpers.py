# -*- coding: utf-8 -*-
"""
fig_helpers.py
High-level native-Visio drawing helpers shared by all PG-BRF-TCN figures.
All boxes, polygons, heatmaps, arrows and text runs are native Visio shapes.
"""
import math
from PIL import Image
from visio_lib import PAL, Canvas, PlotBox, legend_row
import visio_lib


def measure_formula(cv, expr, size, bold=False):
    e = expr.replace(r'\left', '').replace(r'\right', '')
    nodes = cv._parse(e)
    _, w, up, dn = visio_lib._layout_local(cv, nodes, size, bold)
    return w, up, dn


def fbox(cv, x, y, w, h, expr, size=15.0, color='ink', bold=False, align='center', min_size=13.5):
    """Place formula so its true visual bounding box (incl. fractions/radicals/bars) fits inside (x,y,w,h)."""
    expr = expr.replace(r'\left', '').replace(r'\right', '')
    s = float(size)
    for _ in range(40):
        wf, up, dn = measure_formula(cv, expr, s, bold)
        if (wf <= w - 0.06 and (up + dn) <= h - 0.02) or s <= min_size:
            break
        s -= 0.25
    wf, up, dn = measure_formula(cv, expr, s, bold)
    y_base = y + h / 2.0 + (dn - up) / 2.0
    if align == 'center':
        xp = x + w / 2.0
    elif align == 'left':
        xp = x + 0.03
    else:
        xp = x + w - 0.03
    cv.formula(xp, y_base, expr, size=s, color=color, align=align, bold=bold)
    return s, wf, up, dn

FONT_A = 'Arial'


def fit_size(cv, text, w_avail, size, min_size=10.0, font=FONT_A, bold=False, italic=False):
    min_size = min(float(min_size), float(size))
    s = float(size)
    target = max(0.05, w_avail * 0.88)
    while s > min_size and cv.measure(str(text), s, italic, bold, font) > target:
        s -= 0.25
    return max(min_size, s)


def line_top(cv, x, y_top, w, s, size=14.5, bold=False, italic=False, color='ink', font=FONT_A, align='left', min_size=13.5):
    """Single-line text whose TOP edge is at y_top; auto-fits font size to width w (never wraps)."""
    min_size = min(min_size, size)
    sz = fit_size(cv, s, w, size, min_size, font, bold, italic)
    h = sz * 1.24 / 72.0
    cv.text(x, y_top - h, w, h, s, size=sz, bold=bold, italic=italic, color=color, font=font, align=align, valign='middle', pad=0)
    return y_top - h


def tbox(cv, x, y, w, h, text=None, fill='white', line='blue', lw=1.2, radius=0.10, size=15.0,
         bold=False, color='ink', align='center', font=FONT_A, pad=0.07, dash=1, min_size=13.5, line_color_trans=0):
    """Box whose every text line is guaranteed to fit horizontally via pre-measurement."""
    if text is None:
        return cv.box(x, y, w, h, fill=fill, line=line, lw=lw, radius=radius, dash=dash, pad=pad, line_trans=line_color_trans)
    lines = str(text).split('\n') if isinstance(text, str) else [str(t) for t in text]
    avail = max(0.1, w - 2 * pad - 0.05)
    eff_size = size
    for ln in lines:
        eff_size = min(eff_size, fit_size(cv, ln, avail, size, min_size, font, bold))
    lh = eff_size * 1.20 / 72.0
    total_h = lh * len(lines)
    # Native background box without text
    cv.box(x, y, w, h, fill=fill, line=line, lw=lw, radius=radius, dash=dash, pad=pad, line_trans=line_color_trans)
    y_first_top = y + h / 2.0 + total_h / 2.0
    for i, ln in enumerate(lines):
        lw_txt = cv.measure(ln, eff_size, bold=bold, font=font)
        if align == 'center':
            bx = x + w / 2.0 - max(lw_txt, 0.05) / 2.0 - 0.03
            bw = max(lw_txt, 0.05) + 0.06
            ha = 'center'
        elif align == 'left':
            bx = x + pad + 0.02
            bw = max(lw_txt + 0.08, 0.08)
            ha = 'left'
        else:
            bx = x + w - pad - 0.02 - max(lw_txt, 0.05) - 0.06
            bw = max(lw_txt, 0.05) + 0.06
            ha = 'right'
        cv.text(bx, y_first_top - (i + 1) * lh, bw, lh, ln, size=eff_size, bold=bold,
                color=color, font=font, align=ha, valign='middle', pad=0)
    return eff_size


def badge(cv, x, y, w, h, text, fill='teal_fill', line='teal', color='teal_dark', size=14.0, bold=True, lw=1.1):
    return tbox(cv, x, y, w, h, text, fill=fill, line=line, lw=lw, radius=h * 0.45,
                size=size, bold=bold, color=color, pad=0.05)


def wrap_words(cv, text, max_w, size, bold=False, font=FONT_A):
    """Word-wrap text to max_w inches using exact font measurements."""
    out = []
    for para in str(text).split('\n'):
        if not para.strip():
            out.append('')
            continue
        words = para.split(' ')
        cur = ''
        for wd in words:
            cand = wd if not cur else cur + ' ' + wd
            if cv.measure(cand, size, bold=bold, font=font) <= max_w:
                cur = cand
            else:
                if cur:
                    out.append(cur)
                # If single word is wider than max_w, keep it on its own line (caller should check width)
                cur = wd
        if cur:
            out.append(cur)
    return out


def multiline(cv, x, y_top, w, text, size=14.5, bold=False, color='ink', font=FONT_A,
              line_h=None, align='left', wrap=True, italic=False):
    """Pre-wrapped multi-line text drawn line by line. y_top is TOP edge of text block. Returns bottom Y."""
    if line_h is None:
        line_h = size * 1.24 / 72.0
    lines = []
    for para in str(text).split('\n'):
        if not para.strip():
            lines.append('')
        elif wrap:
            lines.extend(wrap_words(cv, para, (w - 0.08) * 0.93, size, bold, font))
        else:
            lines.append(para)
    for i, ln in enumerate(lines):
        # cv.text now auto-widens box without wrapping while keeping alignment anchor fixed
        by = y_top - (i + 1) * line_h
        if align == 'left':
            cv.text(x, by, w, line_h, ln, size=size, bold=bold, italic=italic,
                    color=color, font=font, align='left', valign='middle', pad=0)
        elif align == 'center':
            cv.text(x, by, w, line_h, ln, size=size, bold=bold, italic=italic,
                    color=color, font=font, align='center', valign='middle', pad=0)
        else:
            cv.text(x, by, w, line_h, ln, size=size, bold=bold, italic=italic,
                    color=color, font=font, align='right', valign='middle', pad=0)
    return y_top - len(lines) * line_h


def phead(cv, x, y_top, tag, title, color='ink', size=19.0, accent=None, max_w=None, min_size=12.5):
    """Panel header at top-left (x, y_top). tag like 'a'. Returns bottom Y of header."""
    h = size / 72.0 * 1.40
    if accent:
        cv.box(x, y_top - h + 0.05, 0.07, h - 0.10, fill=accent, line=None, pad=0)
        x += 0.13
    wt = cv.measure(tag, size, bold=True, font=FONT_A)
    tx = x + wt + 0.16
    avail = (max_w if max_w is not None else (cv.W - tx - 0.08)) - wt - 0.22
    ms = min(min_size, size - 1.0)
    tsz = fit_size(cv, title, max(0.4, avail), size - 1.0, ms, FONT_A, True)
    th = tsz * 1.3 / 72.0
    # Align tag and title on common visual vertical center
    cy = y_top - h / 2.0
    cv.text(x, y_top - h, wt + 0.10, h, tag, size=size, bold=True, color=color, font=FONT_A, align='left', valign='middle', pad=0)
    cv.text(tx, cy - th / 2.0, tsz * 0 + max(0.5, avail) + 0.1, th, title, size=tsz, bold=True, color=color, font=FONT_A, align='left', valign='middle', pad=0)
    return y_top - h


def card(cv, x, y, w, h, title=None, body=None, accent='blue', fill='white', border=None, title_size=17.0, body_size=14.5,
         radius=0.10, pad=0.14, body_color='ink', bold_body=False):
    if border is None:
        border = accent
    cv.box(x, y, w, h, fill=fill, line=border, lw=1.15, radius=radius, pad=0)
    # Left accent bar
    cv.box(x + 0.025, y + 0.09, 0.055, h - 0.18, fill=accent, line=None, radius=0.02, pad=0)
    ty = y + h - pad
    if title:
        for ln in str(title).split('\n'):
            fsz = fit_size(cv, ln, w - 2 * pad - 0.06, title_size, 10.5, FONT_A, True)
            lh = fsz * 1.2 / 72.0
            cv.text(x + pad + 0.03, ty - lh, w - 2 * pad, lh, ln, size=fsz, bold=True, color=accent if accent != 'gray_line' else 'ink',
                    font=FONT_A, align='left', valign='middle', pad=0)
            ty -= lh * 1.05
        ty -= 0.05
    if body:
        if isinstance(body, (list, tuple)):
            all_lines = []
            for item in body:
                all_lines.extend(wrap_words(cv, str(item), (w - 2 * pad - 0.14) * 0.92, body_size, bold_body, FONT_A))
            ty = multiline(cv, x + pad + 0.03, ty, w - 2 * pad - 0.06, '\n'.join(all_lines), size=body_size,
                           bold=bold_body, color=body_color, line_h=body_size * 1.22 / 72.0, wrap=False)
        else:
            ty = multiline(cv, x + pad + 0.03, ty, w - 2 * pad - 0.06, str(body), size=body_size,
                           bold=bold_body, color=body_color, line_h=body_size * 1.22 / 72.0, wrap=True)
    return ty


def prism(cv, x, y, w, h, depth=0.16, fill='blue_fill2', side='blue_mid', top='blue_fill', line='blue', lw=1.15):
    """Native vector 3D cuboid (front + top + right side faces)."""
    # side face
    cv.poly([(x + w, y), (x + w + depth, y + depth), (x + w + depth, y + h + depth), (x + w, y + h)],
            fill=side, line_color=line, lw=lw, closed=True)
    # top face
    cv.poly([(x, y + h), (x + depth, y + h + depth), (x + w + depth, y + h + depth), (x + w, y + h)],
            fill=top, line_color=line, lw=lw, closed=True)
    # front face
    cv.box(x, y, w, h, fill=fill, line=line, lw=lw, radius=0, pad=0)


def tensor_stack(cv, x, y, w, h, n=4, dx=0.11, dy=0.11, depth=0.10, palette=('blue_fill2', 'blue_mid', 'blue_fill', 'blue')):
    """Stack n cuboids back to front. Returns front bottom-left (x, y)."""
    fill, side, top, line = palette
    for k in range(n - 1, -1, -1):
        prism(cv, x + k * dx, y + k * dy, w, h, depth=depth, fill=fill if k == 0 else top,
              side=side, top=top, line=line, lw=1.1)


def circ_op(cv, cx, cy, r, sym='+', fill='white', line='ink', color='ink', size=20, lw=1.5):
    cv.circle(cx, cy, r, fill=fill, line=line, lw=lw)
    if sym in ('Σ', '∏'):
        cv.formula(cx, cy - 0.07, sym, size=size - 1, color=color, align='center')
    else:
        cv.text(cx - r, cy - r, 2 * r, 2 * r, sym, size=size, bold=True, color=color, font=FONT_A, align='center', valign='middle', pad=0)


def star_poly(cv, cx, cy, r, fill='gold', line='ink', lw=1.0, inner_ratio=0.42):
    pts = []
    for i in range(10):
        ang = math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * inner_ratio
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    return cv.poly(pts, fill=fill, line_color=line, lw=lw, closed=True)


def icon_check(cv, cx, cy, s, color='teal', lw=2.4):
    cv.poly([(cx - s * 0.45, cy), (cx - s * 0.1, cy - s * 0.35), (cx + s * 0.5, cy + s * 0.35)],
            fill=None, line_color=color, lw=lw, closed=False)


def icon_cross(cv, cx, cy, s, color='red', lw=2.4):
    cv.line(cx - s * 0.35, cy - s * 0.35, cx + s * 0.35, cy + s * 0.35, color=color, lw=lw)
    cv.line(cx - s * 0.35, cy + s * 0.35, cx + s * 0.35, cy - s * 0.35, color=color, lw=lw)


def sun_icon(cv, cx, cy, r, color='amber', fill='amber_fill', lw=1.6, rays=8):
    for i in range(rays):
        a = 2 * math.pi * i / rays
        cv.line(cx + (r + 0.05) * math.cos(a), cy + (r + 0.05) * math.sin(a),
                cx + (r + 0.15) * math.cos(a), cy + (r + 0.15) * math.sin(a), color=color, lw=lw)
    cv.circle(cx, cy, r, fill=fill, line=color, lw=lw)


def mini_spark(cv, xs, ys, x, y, w, h, color='blue', lw=1.8, dash=1, ymin=None, ymax=None, fill_band=None, band_lo=None, band_hi=None):
    if ymin is None:
        ymin = min(min(ys), min(band_lo) if band_lo is not None else 0.0)
    if ymax is None:
        ymax = max(max(ys), max(band_hi) if band_hi is not None else 1.0)
    rng = (ymax - ymin) or 1.0
    X = lambda v: x + (v - min(xs)) / max(1e-9, max(xs) - min(xs)) * w
    Y = lambda v: y + (max(ymin, min(ymax, v)) - ymin) / rng * h
    if band_lo is not None and band_hi is not None:
        pts = list(zip(xs, band_hi)) + list(zip(reversed(xs), reversed(band_lo)))
        cv.poly([(X(px), Y(py)) for px, py in pts], fill=fill_band or color, line_color=None, trans=70, closed=True)
    pts = [(X(px), Y(py)) for px, py in zip(xs, ys)]
    cv.poly(pts, fill=None, line_color=color, lw=lw, dash=dash, closed=False)


def heatmap_tensor(cv, mat, x, y, w, h, vmin=None, vmax=None, per_col=False, border='axis'):
    """
    Draw (T, C) matrix as native Visio heatmap cells (row 0 at TOP, time flowing downward).
    Uses Applied Energy-style perceptual blue sequential colormap by default.
    """
    T = len(mat)
    C = len(mat[0])
    # Perceptual blue ramp stops (t in 0..1) -> hex
    stops = [(0.00, (247, 251, 255)), (0.28, (198, 224, 243)), (0.55, (115, 175, 217)),
             (0.80, (46, 117, 182)), (1.00, (20, 66, 110))]

    def cmap(v):
        v = max(0.0, min(1.0, v))
        for (p0, c0), (p1, c1) in zip(stops[:-1], stops[1:]):
            if p0 <= v <= p1:
                u = (v - p0) / (p1 - p0)
                r = round(c0[0] + u * (c1[0] - c0[0]))
                g = round(c0[1] + u * (c1[1] - c0[1]))
                b = round(c0[2] + u * (c1[2] - c0[2]))
                return f'#{r:02X}{g:02X}{b:02X}'
        return '#14426E'

    cw = w / C
    ch = h / T
    # Batch rectangles into list then set via direct COM calls (use rect for crisp no-border fill)
    for r in range(T):
        row = mat[r]
        for c in range(C):
            val = row[c]
            if per_col:
                col_vals = [mat[i][c] for i in range(T)]
                cmin, cmax = min(col_vals), max(col_vals)
                u = (val - cmin) / (cmax - cmin) if cmax - cmin > 1e-12 else 0.5
            else:
                lo = vmin if vmin is not None else 0.0
                hi = vmax if vmax is not None else 1.0
                u = (val - lo) / (hi - lo) if hi - lo > 1e-12 else 0.0
            # Slight 2% overlap to eliminate hairline seams in PDF viewers
            yy_top = y + h - (r + 1) * ch
            sh = cv.page.DrawRectangle(float(x + c * cw), float(yy_top - 0.002),
                                       float(x + (c + 1) * cw + 0.002), float(yy_top + ch + 0.004))
            cv.s.set_batch(sh, [('FillPattern', '1'), ('FillForegnd', rgb_of(cmap(u))),
                                ('LinePattern', '0'), ('ShdwPattern', '0')])
    if border:
        cv.box(x, y, w, h, fill=None, line=border, lw=1.2, radius=0, pad=0)


def rgb_of(hexstr):
    return f"RGB({int(hexstr[1:3],16)},{int(hexstr[3:5],16)},{int(hexstr[5:7],16)})"


def colorbar_v(cv, x, y, w, h, vmin, vmax, label_top=None, label_bot=None, unit='', show_labels=True):
    stops = [(0.00, (247, 251, 255)), (0.28, (198, 224, 243)), (0.55, (115, 175, 217)),
             (0.80, (46, 117, 182)), (1.00, (20, 66, 110))]

    def cmap(v):
        for (p0, c0), (p1, c1) in zip(stops[:-1], stops[1:]):
            if p0 <= v <= p1:
                u = (v - p0) / (p1 - p0)
                return f"#{round(c0[0]+u*(c1[0]-c0[0])):02X}{round(c0[1]+u*(c1[1]-c0[1])):02X}{round(c0[2]+u*(c1[2]-c0[2])):02X}"
        return '#14426E'

    n = 20
    for i in range(n):
        v = (i + 0.5) / n
        yy = y + i * h / n
        sh = cv.page.DrawRectangle(float(x), float(yy), float(x + w), float(yy + h / n + 0.004))
        cv.s.set_batch(sh, [('FillPattern', '1'), ('FillForegnd', rgb_of(cmap(v))), ('LinePattern', '0'), ('ShdwPattern', '0')])
    cv.box(x, y, w, h, fill=None, line='axis', lw=1.0, radius=0, pad=0)
    if show_labels:
        cv.text(x + w + 0.04, y + h - 0.12, 0.6, 0.24, label_top or f'{vmax:g}', size=13.5, color='ink', align='left', pad=0)
        cv.text(x + w + 0.04, y - 0.12, 0.6, 0.24, label_bot or f'{vmin:g}', size=13.5, color='ink', align='left', pad=0)
        if unit:
            cv.text(x - 0.1, y + h + 0.08, w + 0.9, 0.24, unit, size=13.5, color='muted', align='left', pad=0)


def hbar_panel(cv, labels, values, x, y, w, h, colors='blue', xmax=None, xmin=0.0, fmt='{:.1f}',
               title=None, unit='', highlights=None, baseline=0.0, value_inside=False, bar_frac=0.66,
               label_size=14.0, tick_size=13.5, best_star=False, error_lo=None, error_hi=None, show_values=True):
    """Horizontal bar/lollipop panel with row labels on the left. Returns (x_axis_left, x_axis_right, top_y, row_h)."""
    n = len(labels)
    x_lbl_w = w * 0.34
    x_ax0 = x + x_lbl_w
    x_ax1 = x + w - (0.72 if show_values else 0.15)
    if xmin == 0.0 and min(values) < 0:
        xmin = min(values) * 1.15
    if xmax is None:
        xmax = max(max(values), max(error_hi) if error_hi is not None else 0.0) * 1.12
    ax = PlotBox(cv, x_ax0, y + 0.36, x_ax1 - x_ax0, h - 0.75, (xmin, xmax), (-0.5, n - 0.5),
                 yticks=[], xticks=[xmin, (xmin + xmax) / 2, xmax], xlabel=(unit if unit else ''), title='', tick_size=tick_size)
    ax.xfmt = lambda v: f'{v:g}'
    ax.frame(grid_x=True)
    row_h = (h - 0.85) / n
    top_cy = y + h - 0.48
    for i, (lb, v) in enumerate(zip(labels, values)):
        cy = y + 0.40 + (h - 0.85) - (i + 0.5) * row_h
        col = colors[i] if isinstance(colors, (list, tuple)) else colors
        is_hi = highlights[i] if highlights else False
        # Highlight row band
        if is_hi:
            cv.box(x + 0.02, cy - row_h * 0.47, w - 0.04, row_h * 0.94, fill='blue_fill', line=None, radius=0.03, trans=25, pad=0)
        # label
        lsz = fit_size(cv, lb, x_lbl_w - 0.10, label_size, 11.0, FONT_A, is_hi)
        cv.text(x + 0.05, cy - row_h * 0.42, x_lbl_w - 0.08, row_h * 0.84, lb, size=lsz, bold=is_hi,
                color='ink', font=FONT_A, align='left', valign='middle', pad=0)
        # bar from baseline
        bx0 = ax.X(max(xmin, min(xmax, baseline)))
        bx1 = ax.X(max(xmin, min(xmax, v)))
        bh = row_h * bar_frac
        cv.box(min(bx0, bx1), cy - bh / 2, max(0.015, abs(bx1 - bx0)), bh, fill=col,
               line=None, radius=0, trans=(0 if is_hi else 8), pad=0)
        # error whisker
        if error_lo is not None and error_hi is not None:
            lo, hi = error_lo[i], error_hi[i]
            if lo is not None and hi is not None:
                cv.line(ax.X(lo), cy, ax.X(hi), cy, color='ink', lw=1.4, dash=1)
                cv.line(ax.X(lo), cy - bh * 0.32, ax.X(lo), cy + bh * 0.32, color='ink', lw=1.3, dash=1)
                cv.line(ax.X(hi), cy - bh * 0.32, ax.X(hi), cy + bh * 0.32, color='ink', lw=1.3, dash=1)
        # value label
        if show_values:
            sv = fmt.format(v)
            vw = cv.measure(sv, label_size - 1.0, bold=is_hi, font=FONT_A)
            right_side = (v >= baseline)
            tx = (max(bx0, bx1) + 0.06) if right_side else (min(bx0, bx1) - vw - 0.12)
            cv.text(tx, cy - 0.13, vw + 0.08, 0.26, sv, size=label_size - 1.0, bold=is_hi,
                    color='ink', font=FONT_A, align='left', valign='middle', pad=0)
        if best_star and is_hi:
            pass
    # xticks labels
    for xv in [xmin, (xmin + xmax) / 2, xmax]:
        xx = ax.X(xv)
        cv.text(xx - 0.4, y + 0.06, 0.8, 0.24, f'{xv:g}', size=tick_size, color='muted', font=FONT_A, align='center', pad=0)
    if title:
        cv.text(x, y + h - 0.02, w, 0.32, title, size=15.5, bold=True, color='ink', font=FONT_A, align='left', pad=0)
    return ax
