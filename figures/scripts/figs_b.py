# -*- coding: utf-8 -*-
"""
figs_b.py - Batch B figures drawn natively in local Microsoft Visio:
  Fig 5: Pearson correlation matrix + component correlations
  Fig 6: Sao Paulo April multi-metric comparison + matched PG-40 vs CNN intervals
  Fig 7: Training histories (5-seed mean and min-max bands from archived logs)
  Fig 8: Composite vs original objective dumbbell plots + peak MAE change forest
  Fig 9: Rolling development ablation deltas relative to full PG-8
  Fig 10: Original-protocol 6-metric dot plots on 114 Brazilian origins
  Fig 11: Shared-history 79-origin comparison + PG-8 vs persistence intervals
"""
import math
from visio_lib import PAL, PlotBox, legend_row
from fig_helpers import (
    tbox, badge, multiline, wrap_words, phead, card, prism, tensor_stack, circ_op,
    star_poly, icon_check, icon_cross, sun_icon, mini_spark, heatmap_tensor, colorbar_v,
    fit_size, fbox, line_top, FONT_A
)


def fnum(s):
    return float(str(s).replace(',', '').replace('−', '-').strip())


def row_label(cv, x, cy, w, s, size=14.0, bold=False, color='ink', align='left'):
    sz = fit_size(cv, s, w, size, min(size, 12.5), FONT_A, bold)
    cv.text(x, cy - 0.135, w, 0.27, s, size=sz, bold=bold, color=color, font=FONT_A, align=align, valign='middle', pad=0)
    return sz


def metric_dot_panel(cv, values, x_ax, y_bot, w_ax, h_ax, xmin, xmax, xticks,
                     fmt='{:.1f}', tick_fmt='{:g}', colors=None, kinds=None, best_idx=None,
                     sd=None, label_x=None, label_w=0.78, val_size=13.0, star_size=0.085):
    """Cleveland-style dot plot with auto-expanded limits so markers never clamp into value labels."""
    n = len(values)
    # Effective x range: include data, ticks and SD whiskers, plus right-side breathing room before label_x
    label_x_eff = max(label_x, x_ax + w_ax + 0.04) if label_x is not None else None
    pts = list(values)
    if sd is not None:
        for v, s_d in zip(values, sd):
            if s_d is not None:
                pts.extend([v - s_d, v + s_d])
    x0 = min([xmin] + pts + [t for t in xticks if xmin <= t <= xmax])
    x1_raw = max([xmax] + pts + [t for t in xticks if xmin <= t <= xmax])
    span0 = max(1e-6, x1_raw - x0)
    # Ensure rightmost point sits at least 0.12 in left of value label (or at <=88% of w_ax)
    right_guard = (label_x_eff - 0.12 - x_ax) if label_x_eff is not None else (0.88 * w_ax)
    right_guard = max(0.38 * w_ax, min(0.94 * w_ax, right_guard))
    xmax_eff = max(x1_raw + 0.06 * span0, x0 + (x1_raw - x0) * w_ax / max(0.2, right_guard))
    X = lambda v: x_ax + (v - x0) / (xmax_eff - x0) * w_ax

    for xv in xticks:
        if xv < x0 - 1e-9 or xv > xmax_eff + 1e-9:
            continue
        xx = X(xv)
        cv.line(xx, y_bot, xx, y_bot + h_ax, color='grid', lw=0.9, dash=1, round_cap=False)
        cv.line(xx, y_bot - 0.07, xx, y_bot, color='axis', lw=1.2, round_cap=False)
        tw = cv.measure(tick_fmt.format(xv), 12.5, font=FONT_A) + 0.06
        cv.text(xx - tw / 2.0, y_bot - 0.38, tw, 0.26, tick_fmt.format(xv), size=12.5, color='ink',
                font=FONT_A, align='center', valign='middle', pad=0)
    cv.line(x_ax, y_bot, x_ax + w_ax, y_bot, color='axis', lw=1.3, round_cap=False)
    cv.line(x_ax, y_bot, x_ax, y_bot + h_ax, color='axis', lw=1.1, round_cap=False)

    pitch = h_ax / n
    for i, v in enumerate(values):
        cy = y_bot + h_ax - (i + 0.5) * pitch
        col = colors[i] if isinstance(colors, (list, tuple)) else (colors or 'blue')
        kind = kinds[i] if isinstance(kinds, (list, tuple)) else (kinds or 'circle')
        cv.line(x_ax, cy, X(v), cy, color='gray_line', lw=1.1, dash=1, round_cap=False)
        if sd is not None and sd[i] is not None:
            lo, hi = X(v - sd[i]), X(v + sd[i])
            cv.line(lo, cy, hi, cy, color='ink', lw=1.2, dash=1, round_cap=False)
            cv.line(lo, cy - pitch * 0.20, lo, cy + pitch * 0.20, color='ink', lw=1.2, dash=1, round_cap=False)
            cv.line(hi, cy - pitch * 0.20, hi, cy + pitch * 0.20, color='ink', lw=1.2, dash=1, round_cap=False)
        mk_fill = 'white' if kind == 'open' else col
        mk_line = col if kind == 'open' else 'white'
        mk_kind = 'circle' if kind == 'open' else kind
        cv.marker(X(v), cy, min(0.078, pitch * 0.24), kind=mk_kind, fill=mk_fill, line=mk_line, lw=1.4)
        if label_x_eff is not None:
            sv = fmt.format(v)
            row_label(cv, label_x_eff, cy, label_w, sv, size=val_size, bold=(best_idx == i), color='ink', align='left')
            if best_idx == i and star_size > 0:
                sw = cv.measure(sv, val_size, bold=True, font=FONT_A) * 1.05
                sx = label_x_eff + min(label_w + 0.06, sw + 0.07)
                star_poly(cv, sx + star_size * 0.6, cy, star_size, fill='gold', line='amber_dark', lw=0.8)
    return pitch


def diverging_bar_panel(cv, labels, vals, x, y, w, h, xmin, xmax, xticks, title=None,
                        colors=None, fmt='{:.3f}', best_star=False):
    """Horizontal signed bar chart with explicit zero line and clean value labels."""
    x_lbl_w = w * 0.33
    x_ax0 = x + x_lbl_w
    x_ax1 = x + w - 0.12
    ax = PlotBox(cv, x_ax0, y + 0.52, x_ax1 - x_ax0, h - 1.05, (xmin, xmax), (-0.6, len(labels) - 0.4),
                 xticks=xticks, yticks=[], xlabel='', ylabel='', tick_size=13.0, xfmt=lambda v: f'{v:g}')
    ax.frame(grid_x=False)
    for xv in xticks:
        ax.vline(xv, color=('axis' if abs(xv) < 1e-9 else 'grid'), lw=(1.6 if abs(xv) < 1e-9 else 0.9), dash=(1 if abs(xv) < 1e-9 else 3))
    n = len(labels)
    row_h = (ax.h - 0.04) / n
    for i, (lb, v) in enumerate(zip(labels, vals)):
        cy = ax.y + ax.h - (i + 0.5) * row_h
        col = colors[i] if colors else ('teal' if v >= 0 else 'red')
        row_label(cv, x, cy, x_lbl_w - 0.10, lb, size=13.5, bold=(best_star and i == vals.index(max(vals))),
                  color='ink', align='left')
        bx0, bx1 = ax.X(0.0), ax.X(v)
        bh = row_h * 0.60
        cv.box(min(bx0, bx1), cy - bh / 2, max(0.015, abs(bx1 - bx0)), bh, fill=col, line=None, pad=0)
        sv = fmt.format(v)
        tw = cv.measure(sv, 13.0, bold=True, font=FONT_A) + 0.06
        if v >= 0:
            tx = bx1 + 0.05
        else:
            tx = bx1 - tw - 0.05
        # Keep value text inside axis region if possible, else shift right/left within card
        if tx + tw > x_ax1:
            tx = x_ax1 - tw
        if tx < x_ax0 - 0.05:
            tx = x_ax0
        cv.text(tx, cy - 0.12, tw, 0.24, sv, size=13.0, bold=True, color='ink', align='left', valign='middle', pad=0)
        if best_star and i == vals.index(max(vals)):
            star_poly(cv, min(x_ax1 - 0.08, max(bx0, bx1) + tw + 0.20), cy, 0.075, fill='gold', line='amber_dark', lw=0.7)
    # x tick labels
    for xv in xticks:
        xx = ax.X(xv)
        cv.text(xx - 0.32, y + 0.16, 0.64, 0.24, f'{xv:g}', size=13.0, color='muted', align='center', pad=0)
    if title:
        line_top(cv, x, y + h, w, title, size=15, bold=True, color='ink')


# =====================================================================
# FIGURE 5 — Pearson correlation heatmap and component correlations
# =====================================================================
def build_fig05(cv, D, T):
    p = D['pearson']
    mat = p['matrix']
    cols = p['cols']  # solar, irr, geo, lag, mix, res, power, measured
    n = len(cols)
    assert n == 8 and p['n_samples'] == 5043

    # Diverging colormap: negative blue (#2166AC), zero off-white (#F5F7FA), positive coral-red (#C94A38)
    def div_color(v):
        v = max(-1.0, min(1.0, v))
        if v >= 0:
            # white -> coral
            c0, c1 = (247, 248, 250), (201, 74, 56)
            u = v
        else:
            # white -> blue
            c0, c1 = (247, 248, 250), (38, 108, 176)
            u = -v
        r = round(c0[0] + u * (c1[0] - c0[0]))
        g = round(c0[1] + u * (c1[1] - c0[1]))
        b = round(c0[2] + u * (c1[2] - c0[2]))
        return f'#{r:02X}{g:02X}{b:02X}'

    phead(cv, 0.22, 6.76, 'a', '8 × 8 Pearson correlation matrix', size=18, accent='blue', max_w=6.6)

    hx, hy, hw, hh = 1.62, 1.06, 4.62, 4.62  # square 4.62 x 4.62 (top 5.68)
    cw, ch = hw / n, hh / n
    short_top = ['Solar', 'Irr', 'Geo', 'Lag', 'Mix', 'Res', 'PG-8', 'Obs']
    row_names = ['Solar', 'Irr ref', 'Geo ref', 'Lag ref', 'Mix μ', 'Residual', 'PG-8', 'Measured']

    # Column headers (top-aligned cleanly above square)
    for j in range(n):
        cx_mid = hx + (j + 0.5) * cw
        line_top(cv, cx_mid - cw / 2, hy + hh + 0.30, cw, short_top[j], size=13.5, bold=True, color='ink', align='center', min_size=12.0)

    from visio_lib import rgb
    for i in range(n):
        cy_top = hy + hh - i * ch
        # Row label right-aligned ending at hx - 0.10
        row_label(cv, 0.20, cy_top - ch / 2.0, hx - 0.32, row_names[i], size=13.5, bold=(i in (4, 5)), color='ink', align='right')
        for j in range(n):
            v = mat[i][j]
            is_diag = (i == j)
            fc = '#EDF1F5' if is_diag else div_color(v)
            cv.box(hx + j * cw, cy_top - ch, cw, ch, fill=fc, line='white', lw=1.2, pad=0)
            # Text color: dark ink on light cells, white on saturated cells
            tcol = 'white' if (abs(v) > 0.62 and not is_diag) else 'ink'
            sv = f'{v:.2f}' if is_diag else f'{v:.3f}'
            # cell width 0.577 in: 3-decimal '0.663' at 12.5 pt bold is ~0.42 in -> fits comfortably
            row_label(cv, hx + j * cw, cy_top - ch / 2.0, cw, sv, size=12.5, bold=(abs(v) > 0.6 and not is_diag),
                      color=tcol, align='center')
    cv.box(hx, hy, hw, hh, fill=None, line='axis', lw=1.3, pad=0)

    # Highlight boxes around key cells: (mix, measured) and (res, lag)
    for (ri, ci, col_h) in [(4, 7, 'purple'), (5, 3, 'amber')]:
        xx = hx + ci * cw
        yy = hy + hh - (ri + 1) * ch
        cv.box(xx + 0.02, yy + 0.02, cw - 0.04, ch - 0.04, fill=None, line=col_h, lw=2.4, radius=0, pad=0)
        # symmetric counterpart
        xx2 = hx + ri * cw
        yy2 = hy + hh - (ci + 1) * ch
        cv.box(xx2 + 0.02, yy2 + 0.02, cw - 0.04, ch - 0.04, fill=None, line=col_h, lw=2.4, radius=0, pad=0)

    # Colorbar to right of heatmap (with labels -1, -0.5, 0, 0.5, 1)
    cbx, cbw = 6.44, 0.20
    ncb = 40
    for k in range(ncb):
        vv = -1.0 + (k + 0.5) / ncb * 2.0  # bottom -1, top +1
        yy = hy + k * (hh / ncb)
        sh = cv.page.DrawRectangle(float(cbx), float(yy), float(cbx + cbw), float(yy + hh / ncb + 0.004))
        cv.s.set_batch(sh, [('FillPattern', '1'), ('FillForegnd', rgb(div_color(vv))), ('LinePattern', '0'), ('ShdwPattern', '0')])
    cv.box(cbx, hy, cbw, hh, fill=None, line='axis', lw=1.0, pad=0)
    for tv in [-1.0, -0.5, 0.0, 0.5, 1.0]:
        ty = hy + (tv + 1.0) / 2.0 * hh
        cv.line(cbx + cbw, ty, cbx + cbw + 0.07, ty, color='axis', lw=1.2)
        cv.text(cbx + cbw + 0.09, ty - 0.12, 0.62, 0.24, f'{tv:g}', size=13, color='ink', align='left', pad=0)
    line_top(cv, cbx - 0.05, hy + hh + 0.30, 0.95, 'r', size=14.5, bold=True, color='ink')

    # Bottom note under heatmap (above 0.2 margin)
    multiline(cv, 0.28, 0.96, 6.90,
              'Colored outlines: purple = Mix–Measured, amber = Residual–Lag. Units: fractions of AC capacity; N = 5,043 daylight slots.',
              size=13, color='muted', wrap=True, line_h=0.20)

    # Right side panels b and c: x from 7.68..12.38 (w = 4.70)
    ridx = {name: i for i, name in enumerate(cols)}
    # Panel b: corr with measured
    phead(cv, 7.68, 6.76, 'b', 'r with measured power', size=18, accent='purple', max_w=4.6)
    order_b = ['mix', 'geo', 'power', 'solar', 'irr', 'lag', 'res']
    labels_b = ['Mix μ', 'Geo ref', 'PG-8', 'Solar', 'Irr ref', 'Lag ref', 'Residual']
    vals_b = [mat[ridx[k]][ridx['measured']] for k in order_b]
    colors_b = ['purple', 'teal', 'ink', 'amber', 'blue', 'amber_dark', 'red']
    # Draw custom clean horizontal bar list with fixed numeric label column on right (like dot panels)
    # Layout b: y bars region from 4.30 to 6.08 (7 rows -> pitch 0.254? Use 0.29 pitch = 2.03 -> 4.05..6.08)
    bx_ax0, bx_ax1 = 8.98, 11.48
    xmin_b, xmax_b = -0.25, 0.80
    Xb = lambda v: bx_ax0 + (v - xmin_b) / (xmax_b - xmin_b) * (bx_ax1 - bx_ax0)
    # Axis grid lines at -0.2, 0, 0.2, 0.4, 0.6
    for xv in [-0.2, 0.0, 0.2, 0.4, 0.6]:
        xx = Xb(xv)
        cv.line(xx, 4.10, xx, 6.22, color=('axis' if xv == 0 else 'grid'), lw=(1.5 if xv == 0 else 0.9), dash=(1 if xv == 0 else 3))
        cv.text(xx - 0.3, 3.86, 0.6, 0.24, f'{xv:g}', size=13, color='muted', align='center', pad=0)
    cv.line(bx_ax0, 4.10, bx_ax1, 4.10, color='axis', lw=1.2)
    row_pitch_b = (6.22 - 4.10) / len(order_b)
    for i, (lb, v, col) in enumerate(zip(labels_b, vals_b, colors_b)):
        cy = 6.22 - (i + 0.5) * row_pitch_b
        row_label(cv, 7.68, cy, 1.22, lb, size=13.5, bold=(i == 0), color='ink')
        bx0, bx1 = Xb(0.0), Xb(v)
        cv.box(min(bx0, bx1), cy - row_pitch_b * 0.30, abs(bx1 - bx0), row_pitch_b * 0.60, fill=col, line=None, pad=0)
        row_label(cv, 11.56, cy, 0.80, f'{v:.3f}', size=13, bold=(i == 0), color='ink', align='left')
        if i == 0:
            star_poly(cv, 12.26, cy, 0.075, fill='gold', line='amber_dark', lw=0.7)
    line_top(cv, 7.68, 3.80, 4.70, 'Pearson r (axis −0.25 to 0.80)', size=13, color='muted', align='center') if False else None
    # Put axis label above bars? Already clear from title + ticks.

    # Panel c: residual correlation with refs and mix (4 bars)
    phead(cv, 7.68, 3.62, 'c', 'Residual r with refs & mix', size=18, accent='teal', max_w=4.6)
    order_c = ['lag', 'geo', 'mix', 'irr']
    labels_c = ['Lag ref', 'Geo ref', 'Mix μ', 'Irr ref']
    vals_c = [mat[ridx['res']][ridx[k]] for k in order_c]
    bx_ax0_c, bx_ax1_c = 8.98, 11.48
    xmin_c, xmax_c = -0.60, 0.15
    Xc = lambda v: bx_ax0_c + (v - xmin_c) / (xmax_c - xmin_c) * (bx_ax1_c - bx_ax0_c)
    for xv in [-0.6, -0.4, -0.2, 0.0]:
        xx = Xc(xv)
        cv.line(xx, 1.72, xx, 3.04, color=('axis' if xv == 0 else 'grid'), lw=(1.5 if xv == 0 else 0.9), dash=(1 if xv == 0 else 3))
        cv.text(xx - 0.3, 1.48, 0.6, 0.24, f'{xv:g}', size=13, color='muted', align='center', pad=0)
    cv.line(bx_ax0_c, 1.72, bx_ax1_c, 1.72, color='axis', lw=1.2)
    row_pitch_c = (3.04 - 1.72) / len(order_c)
    for i, (lb, v) in enumerate(zip(labels_c, vals_c)):
        cy = 3.04 - (i + 0.5) * row_pitch_c
        row_label(cv, 7.68, cy, 1.22, lb, size=13.5, color='ink')
        bx0, bx1 = Xc(0.0), Xc(v)
        col = 'teal' if abs(v) < 0.05 else 'blue'
        cv.box(min(bx0, bx1), cy - row_pitch_c * 0.28, max(0.02, abs(bx1 - bx0)), row_pitch_c * 0.56, fill=col, line=None, pad=0)
        row_label(cv, 11.56, cy, 0.80, f'{v:.3f}', size=13, bold=(i == 0), color='ink', align='left')
    # Axis note at bottom clean
    line_top(cv, 7.68, 1.38, 4.70, 'Negative r: residual opposes lag & geometry', size=13, bold=True, color='teal_dark', align='center', min_size=12.5) if False else None
    tbox(cv, 7.68, 0.24, 4.70, 1.08, None, fill='teal_fill', line='teal_mid', lw=1.0, radius=0.10)
    multiline(cv, 7.82, 1.24, 4.44,
              'Signed residual compensates: strongest negative association is with prior-day lag (−0.489). All correlations descriptive (5,043 slots).',
              size=13.5, color='ink', wrap=True, line_h=0.22)


# =====================================================================
# FIGURE 6 — Sao Paulo April multi-metric dot panels + paired intervals
# =====================================================================
def build_fig06(cv, D, T):
    rows = D['tables_rev12']['2']['rows']
    assert len(rows) == 11
    names = [r[1] if r[0] == 'Single fit' else f'{r[1]} (matched)' for r in rows]
    # Short names so labels fit left column: Matched PG-40 -> PG-40 (matched)
    peak_mae = [fnum(r[4]) for r in rows]
    time_mae = [fnum(r[5]) for r in rows]
    nrmse = [fnum(r[3]) for r in rows]
    rmse = [fnum(r[2]) for r in rows]
    ramp = [fnum(r[6]) for r in rows]

    phead(cv, 0.22, 7.96, 'São Paulo, April 2025', 'Five metrics aligned by model (Table S19)', size=18) if False else None
    # Custom header without panel letter for overall top title, then a-e on column headers
    line_top(cv, 0.24, 7.96, 12.1, 'São Paulo, April 2025: five error metrics on 51 origins (matched = common loss, 352 updates/seed)',
             size=17, bold=True, color='ink')

    # Column layout: labels x=0.24..2.56 (w 2.32); 5 metric columns across x=2.66..12.38
    x_lbl = 0.24
    w_lbl = 2.32
    col_x0 = 2.70
    col_w = 1.92
    col_gap = 0.06
    metrics = [
        ('a|Peak MAE (kW)', peak_mae, 0, 980, [0, 500], '{:.1f}', '{:g}'),
        ('b|Time MAE (min)', time_mae, 140, 200, [150, 175, 200], '{:.1f}', '{:g}'),
        ('c|nRMSE (%)', nrmse, 25, 34, [25, 30], '{:.2f}', '{:g}'),
        ('d|RMSE (kW)', rmse, 700, 900, [700, 800, 900], '{:.0f}', '{:g}'),
        ('e|Ramp (kW/15m)', ramp, 140, 210, [150, 200], '{:.1f}', '{:g}'),
    ]
    y_bot = 3.72
    h_ax = 3.42  # 11 rows -> pitch 0.31 in; model labels at 13 pt height 0.22 -> fits pitch
    top_ax = y_bot + h_ax

    # Column headers above axes (line_top top at y_top_ax + 0.46)
    for ci, (title, vals, xmin, xmax, xticks, fmt, tfmt) in enumerate(metrics):
        x_ax = col_x0 + ci * (col_w + col_gap)
        # highlight matched rows background (row 0 & row 1)
        pitch = h_ax / 11
        for r_hi, fc in [(0, 'blue_fill'), (1, 'blue_fill')]:
            cy = top_ax - (r_hi + 0.5) * pitch
            cv.box(0.22, cy - pitch * 0.48, 12.16, pitch * 0.96, fill=fc, line=None, radius=0.02, pad=0) if ci == 0 else None
        tag_s, mtitle_s = title.split('|')
        phead(cv, x_ax - 0.02, 7.62, tag_s, mtitle_s, size=15.5, accent=None, max_w=col_w + 0.02)

    # Draw model row labels (highlighted for rows 0,1)
    for i, nm in enumerate(names):
        cy = top_ax - (i + 0.5) * (h_ax / 11)
        short_nm = nm.replace(' (matched)', ' *')
        row_label(cv, x_lbl, cy, w_lbl, short_nm, size=13.0, bold=(i < 2), color=('blue_dark' if i < 2 else 'ink'))

    for ci, (title, vals, xmin, xmax, xticks, fmt, tfmt) in enumerate(metrics):
        x_ax = col_x0 + ci * (col_w + col_gap)
        colors = ['blue' if i < 2 else ('teal' if i == 2 else 'gray_dark') for i in range(11)]
        metric_dot_panel(cv, vals, x_ax, y_bot, 1.04, h_ax, xmin, xmax, xticks,
                         fmt=fmt, tick_fmt=tfmt, colors=colors, kinds='circle',
                         label_x=x_ax + 1.06, label_w=0.80, val_size=12.8)

    # Legend for row grouping + guide stems below axes (y = 3.14..3.26 above bottom panel f header at 3.10? y_bot=3.72 -> xticks bottom 3.72-0.38=3.34 -> put legend line at y=3.14..3.32 clean)
    legend_row(cv, [
        ('Matched (*)', 'blue', 'circle', 1), ('PG-8 single', 'teal', 'circle', 1), ('Other single fits', 'gray_dark', 'circle', 1),
    ], x=0.30, y=3.18, size=13.0, gap=0.34)
    line_top(cv, 7.40, 3.30, 4.98, 'Axis ticks non-zero in b–e; values on right of each dot.', size=12.5, color='muted', align='right') if False else None

    # Bottom panel f: paired PG-40 minus CNN forest plots (y = 0.16..2.98)
    phead(cv, 0.22, 2.98, 'f', 'Paired PG-40 minus Direct CNN (95% intervals; 5/5 fits favor PG-40)', size=18, accent='purple', max_w=12.0)

    def forest_card(x, w, title, est, lo, hi, xmin, xmax, xticks, unit_lbl, extra):
        tbox(cv, x, 0.16, w, 2.42, None, fill='white', line='purple_mid', lw=1.2, radius=0.10)
        line_top(cv, x + 0.14, 2.50, w - 0.28, title, size=15, bold=True, color='purple_dark')
        ax0, ax1 = x + 0.32, x + w - 0.32
        ay = 1.08
        X = lambda v: ax0 + (v - xmin) / (xmax - xmin) * (ax1 - ax0)
        # favorable region left of 0 shaded teal_fill
        zx = X(0.0)
        cv.box(ax0, ay - 0.24, zx - ax0, 0.80, fill='teal_fill', line=None, pad=0)
        cv.text(ax0 + 0.06, ay + 0.36, 2.0, 0.24, 'PG-40 better (negative)', size=12.5, bold=True, color='teal_dark', align='left', pad=0) if False else None
        for xv in xticks:
            xx = X(xv)
            cv.line(xx, ay - 0.24, xx, ay + 0.62, color=('axis' if xv == 0 else 'grid'), lw=(1.5 if xv == 0 else 0.9), dash=(1 if xv == 0 else 3))
            cv.text(xx - 0.35, ay - 0.50, 0.70, 0.24, f'{xv:g}', size=13, color='ink', align='center', pad=0)
        cv.line(ax0, ay - 0.24, ax1, ay - 0.24, color='axis', lw=1.2)
        # CI bar
        cy = ay + 0.10
        cv.line(X(lo), cy, X(hi), cy, color='blue_dark', lw=2.4)
        cv.line(X(lo), cy - 0.11, X(lo), cy + 0.11, color='blue_dark', lw=2.0)
        cv.line(X(hi), cy - 0.11, X(hi), cy + 0.11, color='blue_dark', lw=2.0)
        cv.marker(X(est), cy, 0.11, kind='diamond', fill='blue', line='white', lw=1.0)
        # CI text + extra below axis in two clean lines
        line_top(cv, x + 0.16, 0.50, w - 0.32, f'{est:.2f}  [{lo:.2f}, {hi:.2f}]  {unit_lbl}', size=14, bold=True, color='blue_dark', align='center')
        line_top(cv, x + 0.16, 0.44 - 0.0, w - 0.32, extra, size=12.5, color='ink', align='center') if False else None

    forest_card(0.24, 5.98, 'Peak-height MAE difference (kW)', -124.02, -191.02, -10.80,
                -220, 20, [-200, -100, 0], 'kW', '')
    forest_card(6.40, 5.98, 'Peak-time MAE difference (min)', -14.27, -19.68, -5.52,
                -24, 4, [-20, -10, 0], 'min', '')
    # Add parameter & 5/5 summary pills centered under titles? Add small badge inside bottom right of each forest card above numeric line
    tbox(cv, 3.60, 1.80, 2.44, 0.30, '5/5 fits favor PG-40', fill='teal_fill', line=None, radius=0.13, size=12.5, bold=True, color='teal_dark', pad=0.02)
    tbox(cv, 9.40, 1.80, 2.82, 0.30, 'ΔParams = +1 (18,148 vs 18,147)', fill='blue_fill', line=None, radius=0.13, size=12.5, bold=True, color='blue_dark', pad=0.02)


# =====================================================================
# FIGURE 7 — Training histories from archived logs (5 seeds mean & min-max)
# =====================================================================
def build_fig07(cv, D, T):
    import math
    import numpy as np
    Tdata = D['training']
    epochs = list(range(1, 26))

    panels = [
        ('a', 'Original GRU objective', 'PG8_original', 'GRU_original', 'blue', 'teal', 1.26, 4.68),
        ('b', 'Peak-oriented composite objective', 'PG8_composite', 'GRU_composite', 'blue', 'teal', 7.32, 4.68),
    ]
    for tag, title, k_pg, k_gr, c_pg, c_gr, x_ax, w_ax in panels:
        phead(cv, x_ax - 0.86, 5.92, tag, title, size=18, accent=c_pg, max_w=w_ax + 0.8)
        pg_m, pg_lo, pg_hi = Tdata[k_pg]['mean'], Tdata[k_pg]['min'], Tdata[k_pg]['max']
        gr_m, gr_lo, gr_hi = Tdata[k_gr]['mean'], Tdata[k_gr]['min'], Tdata[k_gr]['max']
        all_v = list(pg_lo) + list(gr_lo) + list(pg_hi) + list(gr_hi)
        b_step = 0.005
        y0_lim = math.floor(min(all_v) / b_step + 1e-9) * b_step
        y1_lim = math.ceil(max(all_v) / b_step - 1e-9) * b_step
        span_lim = y1_lim - y0_lim
        step = 0.005 if span_lim / 0.005 <= 8.5 else 0.01
        t_start = math.ceil(y0_lim / step - 1e-9) * step
        yticks = []
        tv = t_start
        while tv <= y1_lim + 1e-9:
            yticks.append(round(tv, 5))
            tv += step
        assert y0_lim <= min(all_v) + 1e-12 and y1_lim >= max(all_v) - 1e-12

        pb = PlotBox(cv, x_ax, 1.44, w_ax - 0.24, 3.58, (1, 25), (y0_lim, y1_lim),
                     xticks=[1, 5, 10, 15, 20, 25], yticks=yticks,
                     xlabel='Training epoch', ylabel='Mean batch loss',
                     tick_size=13.5, label_size=14.0,
                     yfmt=lambda v: f'{v:.3f}')
        pb.frame()
        pb.band(epochs, pg_lo, pg_hi, fill=c_pg, trans=78, line_color=None)
        pb.band(epochs, gr_lo, gr_hi, fill=c_gr, trans=78, line_color=None)
        pb.line(epochs, pg_m, color=c_pg, lw=2.8)
        pb.line(epochs, gr_m, color=c_gr, lw=2.8)
        for e in [1, 5, 10, 15, 20, 25]:
            idx = e - 1
            assert y0_lim - 1e-9 <= pg_m[idx] <= y1_lim + 1e-9
            assert y0_lim - 1e-9 <= gr_m[idx] <= y1_lim + 1e-9
            cv.circle(pb.X(e), pb.Y(pg_m[idx]), 0.064, fill='white', line=c_pg, lw=1.8)
            cv.circle(pb.X(e), pb.Y(gr_m[idx]), 0.064, fill='white', line=c_gr, lw=1.8)
        pb.labels(xlab_dy=0.0)

        # Clean manual open-marker legend on two items (exact geometry, no guessing)
        for ix, lbl, col in [(x_ax + 0.12, 'PG-8', c_pg), (x_ax + 1.92, 'GRU', c_gr)]:
            cv.line(ix, 5.18, ix + 0.42, 5.18, color=col, lw=2.8, round_cap=False)
            cv.circle(ix + 0.21, 5.18, 0.062, fill='white', line=col, lw=1.8)
            cv.text(ix + 0.52, 5.04, 0.85, 0.28, lbl, size=14, bold=True, color='ink', align='left', pad=0)

    # In-panel callout cards in empty upper-right region
    for x_left, k_pg, k_gr, col_pg, col_gr in [
        (3.38, 'PG8_original', 'GRU_original', 'blue_dark', 'teal_dark'),
        (9.42, 'PG8_composite', 'GRU_composite', 'blue_dark', 'teal_dark'),
    ]:
        pg_m = Tdata[k_pg]['mean']
        gr_m = Tdata[k_gr]['mean']
        pg_d = 100.0 * (pg_m[-1] - pg_m[0]) / pg_m[0]
        gr_d = 100.0 * (gr_m[-1] - gr_m[0]) / gr_m[0]
        tbox(cv, x_left, 3.74, 2.34, 1.14, None, fill='white', line='gray_mid', lw=1.1, radius=0.08)
        line_top(cv, x_left + 0.09, 4.82, 2.18, f'PG-8: {pg_m[0]:.3f}→{pg_m[-1]:.3f}', size=13.0, bold=True, color=col_pg, min_size=11.5)
        line_top(cv, x_left + 0.09, 4.54, 2.18, f'GRU: {gr_m[0]:.3f}→{gr_m[-1]:.3f}', size=13.0, bold=True, color=col_gr, min_size=11.5)
        line_top(cv, x_left + 0.09, 4.26, 2.18, f'Change: {pg_d:.1f}% / {gr_d:.1f}%', size=12.5, color='ink', min_size=11.5)

    line_top(cv, 0.30, 0.44, 12.0, '2,016-origin Brazilian refit on original labels; 5 seeds (mean line and min–max band), 32 batch losses per epoch. Loss scales differ between panels.',
             size=13.5, color='muted', align='center')


# =====================================================================
# FIGURE 8 — Composite vs original objective dumbbell + forest
# =====================================================================
def build_fig08(cv, D, T):
    rows = D['tables_rev12']['3']['rows']

    def get_row(sched, model, loss):
        m = [r for r in rows if r[0] == sched and r[1] == model and r[2] == loss]
        assert len(m) == 1, (sched, model, loss, m)
        return m[0]

    groups = [
        ('PG-8 · Fixed', get_row('Fixed', 'PG-8', 'Original'), get_row('Fixed', 'PG-8', 'Composite'), 'blue'),
        ('PG-8 · Selected', get_row('Selected', 'PG-8', 'Original'), get_row('Selected', 'PG-8', 'Composite'), 'blue'),
        ('GRU · Fixed', get_row('Fixed', 'GRU', 'Original'), get_row('Fixed', 'GRU', 'Composite'), 'purple'),
        ('GRU · Selected', get_row('Selected', 'GRU', 'Original'), get_row('Selected', 'GRU', 'Composite'), 'purple'),
    ]
    # Metrics indices in Table 3 rows: 4 nRMSE, 5 Peak MAE, 6 Time MAE, 7 Ramp
    metrics = [
        ('a', 'Peak MAE (kW)', 5, 180, 615, [250, 400, 550], '{:.1f}'),
        ('b', 'Day nRMSE (%)', 4, 23.6, 28.8, [24.5, 26.0, 27.5], '{:.2f}', '{:.1f}'),
        ('c', 'Time MAE (min)', 6, 152, 230, [165, 190, 215], '{:.1f}'),
        ('d', 'Ramp (kW/15m)', 7, 120, 138, [123, 129, 135], '{:.1f}'),
    ]

    y_bot = 3.46
    h_ax = 3.36  # 4 rows -> pitch 0.84 in (generous space for labels & epochs)
    top_ax = y_bot + h_ax  # 6.82
    x_lbl, w_lbl = 0.24, 2.42
    col_x0, col_w, col_gap = 2.74, 2.26, 0.14

    metrics_norm = [m if len(m) == 8 else (m[0], m[1], m[2], m[3], m[4], m[5], m[6], '{:g}') for m in metrics]
    for ci, (tag, mtitle, col_idx, xmin, xmax, xticks, fmt, xfmt) in enumerate(metrics_norm):
        x_ax = col_x0 + ci * (col_w + col_gap)
        phead(cv, x_ax - 0.02, 7.40, tag, mtitle, size=15.5, accent='blue' if ci % 2 == 0 else 'purple', max_w=col_w - 0.04, min_size=12.0)
        # Header note under title for epochs/units? Axis below handles scale.

    # Row labels on left
    for ri, (gname, ro, rc, base_col) in enumerate(groups):
        cy = top_ax - (ri + 0.5) * (h_ax / 4)
        row_label(cv, x_lbl, cy, w_lbl, gname, size=14.0, bold=True, color=('blue_dark' if base_col == 'blue' else 'purple_dark'))
        ep_o, ep_c = ro[3], rc[3]
        row_label(cv, x_lbl + 0.02, cy - 0.26, w_lbl, f'Epochs {ep_o} vs {ep_c}', size=12.5, color='muted') if False else None
        cv.text(x_lbl + 0.02, cy - 0.36, w_lbl, 0.24, f'Epochs: {ep_o} → {ep_c}', size=12.5, color='muted', align='left', pad=0)

    # Draw each metric panel with dumbbells
    for ci, (tag, mtitle, col_idx, xmin, xmax, xticks, fmt, xfmt) in enumerate(metrics_norm):
        x_ax = col_x0 + ci * (col_w + col_gap)
        w_ax = col_w
        # Verify all data values lie inside xlim
        for gname, ro, rc, base_col in groups:
            assert xmin < fnum(ro[col_idx]) < xmax and xmin < fnum(rc[col_idx]) < xmax
        for xv in xticks:
            xx = x_ax + (xv - xmin) / (xmax - xmin) * w_ax
            cv.line(xx, y_bot, xx, y_bot + h_ax, color='grid', lw=0.9, dash=1)
        cv.line(x_ax, y_bot, x_ax + w_ax, y_bot, color='axis', lw=1.3)
        cv.line(x_ax, y_bot, x_ax, y_bot + h_ax, color='axis', lw=1.1)
        for xv in xticks:
            xx = x_ax + (xv - xmin) / (xmax - xmin) * w_ax
            lbl_t = xfmt.format(xv)
            tw_t = cv.measure(lbl_t, 12.5, font=FONT_A) + 0.05
            cv.text(xx - tw_t / 2.0, y_bot - 0.36, tw_t, 0.25, lbl_t, size=12.5, color='ink', align='center', pad=0)
        X = lambda v: x_ax + (max(xmin, min(xmax, v)) - xmin) / (xmax - xmin) * w_ax
        for ri, (gname, ro, rc, base_col) in enumerate(groups):
            cy = top_ax - (ri + 0.5) * (h_ax / 4)
            vo, vc = fnum(ro[col_idx]), fnum(rc[col_idx])
            xo, xc = X(vo), X(vc)
            mc = base_col  # blue for PG-8, purple for GRU
            # Connector arrow from original (open circle) to composite (filled diamond)
            cv.line(min(xo, xc), cy, max(xo, xc), cy, color=mc, lw=1.8,
                    arrow_end=(10 if vc < vo else 0), arrow_start=(10 if vc > vo else 0), arrow_size=2)
            # Original open circle
            cv.circle(xo, cy, 0.075, fill='white', line=mc, lw=1.8)
            # Composite filled diamond
            cv.marker(xc, cy, 0.085, kind='diamond', fill=mc, line='white', lw=1.0)
            # Value labels above and below at midpoint offset to avoid touching markers:
            # Original value above original marker, composite value above composite marker? Both at cy+0.15 if markers far apart, else stagger.
            so, sc = fmt.format(vo), fmt.format(vc)
            cx_o = min(max(xo, x_ax + 0.44), x_ax + w_ax - 0.44)
            cx_c = min(max(xc, x_ax + 0.44), x_ax + w_ax - 0.44)
            row_label(cv, cx_o - 0.44, cy + 0.235, 0.88, so, size=12.5, bold=False, color=mc, align='center')
            row_label(cv, cx_c - 0.44, cy - 0.235, 0.88, sc, size=12.5, bold=True, color=mc, align='center')

    # Legend row between plots bottom ticks and panel e header
    y_leg = 2.98
    cv.circle(2.80, y_leg, 0.075, fill='white', line='blue_dark', lw=1.8)
    cv.text(2.94, y_leg - 0.13, 2.2, 0.26, 'Original objective (open)', size=13.5, color='ink', align='left', pad=0)
    cv.marker(5.36, y_leg, 0.085, kind='diamond', fill='blue', line='white', lw=1.0)
    cv.text(5.52, y_leg - 0.13, 2.6, 0.26, 'Composite objective (filled)', size=13.5, color='ink', align='left', pad=0)
    cv.text(7.60, y_leg - 0.13, 4.8, 0.26, 'Bold value = composite; rows give epochs used', size=12.5, color='muted', align='right', pad=0)

    # Panel e: forest plot of fixed-budget peak MAE change + trade-off badges
    phead(cv, 0.22, 2.66, 'e', 'Peak MAE change, composite − original (kW; fixed 25 epochs)', size=17.0, accent='purple', max_w=8.2)
    tbox(cv, 0.22, 0.14, 8.00, 2.10, None, fill='white', line='purple_mid', lw=1.2, radius=0.10)
    ax0, ax1, ay = 1.48, 5.50, 1.00
    xmin, xmax = -290.0, 20.0
    X = lambda v: ax0 + (v - xmin) / (xmax - xmin) * (ax1 - ax0)
    zx = X(0.0)
    cv.box(ax0, 0.52, zx - ax0, 1.28, fill='teal_fill', line=None, pad=0)
    for xv in [-250, -200, -150, -100, -50, 0]:
        xx = X(xv)
        cv.line(xx, 0.50, xx, 1.80, color=('axis' if xv == 0 else 'grid'), lw=(1.5 if xv == 0 else 0.9), dash=(1 if xv == 0 else 3))
        cv.text(xx - 0.32, 0.26, 0.64, 0.24, f'{xv:g}', size=13, color='ink', align='center', pad=0)
    f_rows = [('PG-8', -108.58, -164.97, -36.01, 'blue', 1.50), ('GRU', -176.86, -248.64, -78.02, 'purple', 0.86)]
    for lbl, est, lo, hi, col, cy in f_rows:
        cv.text(0.30, cy - 0.14, 1.05, 0.28, lbl, size=15, bold=True, color=col, align='right', pad=0)
        cv.line(X(lo), cy, X(hi), cy, color=col, lw=2.8)
        cv.line(X(lo), cy - 0.12, X(lo), cy + 0.12, color=col, lw=2.0)
        cv.line(X(hi), cy - 0.12, X(hi), cy + 0.12, color=col, lw=2.0)
        cv.marker(X(est), cy, 0.11, kind='diamond', fill=col, line='white', lw=1.0)
        # CI text in right numeric column of card (x 5.70..8.10)
        line_top(cv, 5.66, cy + 0.15, 2.48, f'{est:.2f} [{lo:.2f}, {hi:.2f}]', size=13.0, bold=True, color=col)
    cv.text(5.66, 0.24, 2.5, 0.24, 'Peak MAE change, 95% CI (kW)', size=12.5, color='muted', align='left', pad=0) if False else None

    # Right trade-off summary card x=8.44..12.38 (w 3.94), y 0.14..2.24
    card(cv, 8.44, 0.14, 3.94, 2.10, title='Trade-off on the same 114 origins',
         body=None, accent='amber', fill='amber_fill', title_size=14.5, pad=0.13)
    tbox(cv, 8.62, 1.38, 3.58, 0.40, 'PG-8: −27.89%    GRU: −39.63%',
         fill='white', line='amber_mid', lw=1.0, radius=0.15, size=14.0, bold=True, color='purple_dark', pad=0.03, min_size=12.5)
    multiline(cv, 8.64, 1.26, 3.54, 'Both models cut peak-height MAE but raise daylight nRMSE and ramp MAE (panels b and d).',
              size=13.0, color='ink', wrap=True, line_h=0.22)


# =====================================================================
# FIGURE 9 — Rolling development ablation deltas vs full PG-8
# =====================================================================
def build_fig09(cv, D, T):
    rows = D['tables_rev12']['4']['rows']
    base = rows[0]
    assert base[0] == 'PG-8, full model'
    b_nrmse, b_peak, b_time, b_ramp = fnum(base[1]), fnum(base[2]), fnum(base[3]), fnum(base[4])

    short_names = [
        'Full PG-8 (baseline)',
        'Omit irradiance curve',
        'Omit geometry curve',
        'Omit previous-day curve',
        'Omit lag curve (keep inputs)',
        'Uniform reference weights',
        'Omit maximum penalty',
        'Omit top-4 penalty',
        'Omit difference penalty',
        'GRU, composite loss',
    ]
    assert len(rows) == 10
    tag_cats = ['teal', 'blue', 'blue', 'blue', 'blue', 'amber', 'purple', 'purple', 'purple', 'gray_dark']

    metrics = [
        ('a', 'Δ nRMSE (pp)', 1, b_nrmse, [-0.5, 0.0, 1.0], '{:+.3f}', '{:g}'),
        ('b', 'Δ Peak MAE (kW)', 2, b_peak, [-50, 0, 50], '{:+.2f}', '{:g}'),
        ('c', 'Δ Time MAE (min)', 3, b_time, [-5, 0, 25], '{:+.2f}', '{:g}'),
        ('d', 'Δ Ramp (kW/15m)', 4, b_ramp, [-10, 0, 10], '{:+.2f}', '{:g}'),
    ]
    deltas = []
    for r in rows[1:]:
        deltas.append([fnum(r[c]) - bv for (_, _, c, bv, *_x) in metrics])

    y_bot, h_ax = 1.70, 5.38  # top = 7.08, 10 rows
    top_ax = y_bot + h_ax
    pitch = h_ax / 10
    cy_base = top_ax - 0.5 * pitch
    cy_gru = top_ax - 9.5 * pitch

    # Row highlight bands across full width
    cv.box(0.22, cy_base - pitch * 0.48, 12.16, pitch * 0.96, fill='gray_fill', line=None, radius=0.03, pad=0)
    cv.box(0.22, cy_gru - pitch * 0.48, 12.16, pitch * 0.96, fill='purple_fill', line=None, radius=0.03, pad=0)

    # Wide spacing between plot columns so axis lines & tick labels never touch
    col_x0, col_w, col_gap = 3.48, 2.02, 0.26
    nice_steps = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0]

    for ci, (tag, title, cidx, bv, _xt_unused, fmt, xfmt) in enumerate(metrics):
        x_ax = col_x0 + ci * (col_w + col_gap)
        phead(cv, x_ax - 0.02, 7.64, tag, title, size=15.5, accent='teal' if ci % 2 == 0 else 'blue', max_w=col_w + 0.14, min_size=11.5)

        vals_d = [d_arr[ci] for d_arr in deltas]
        sv_list = [fmt.format(v) for v in vals_d]
        tw_vis = [cv.measure(sv, 12.0, bold=True, font=FONT_A) * 1.06 + 0.06 for sv in sv_list]
        max_pos = max([v for v in vals_d if v >= 0] + [0.0])
        max_neg = max([-v for v in vals_d if v < 0] + [0.0])
        tw_pos = max([tw_vis[k] for k in range(len(vals_d)) if vals_d[k] >= 0] + [0.0])
        tw_neg = max([tw_vis[k] for k in range(len(vals_d)) if vals_d[k] < 0] + [0.0])

        L_neg = (tw_neg + 0.11) if max_neg > 0 else 0.22
        L_pos = (tw_pos + 0.11) if max_pos > 0 else 0.22
        bar_budget = col_w - L_neg - L_pos
        assert bar_budget >= 0.40, (tag, bar_budget, L_neg, L_pos)

        frac_neg = (max_neg / (max_pos + max_neg)) if (max_pos + max_neg) > 0 else 0.5
        frac_neg = min(0.75, max(0.25, frac_neg))
        ln_in = bar_budget * frac_neg
        lp_in = bar_budget * (1.0 - frac_neg)
        k_pos = (lp_in / max_pos) if max_pos > 0 else 1e9
        k_neg = (ln_in / max_neg) if max_neg > 0 else 1e9
        k = min(k_pos, k_neg)
        assert k > 0 and (max_pos * k + max_neg * k) >= 0.30, (tag, k)

        x0_zero = x_ax + L_neg + max_neg * k
        X = lambda v: x0_zero + v * k
        xmin = (x_ax - x0_zero) / k
        xmax = (x_ax + col_w - x0_zero) / k
        assert xmin <= -max_neg - 0.05 and xmax >= max_pos + 0.05, (tag, xmin, xmax)

        import math as _math
        rich_steps = [0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0, 15.0, 20.0, 25.0, 50.0, 100.0]
        in_lo = (x_ax + 0.24 - x0_zero) / k
        in_hi = (x_ax + col_w - 0.24 - x0_zero) / k
        valid_stps = [s for s in rich_steps if 0.48 <= s * k <= 0.72]
        assert valid_stps, (tag, k)
        stp = min(valid_stps, key=lambda s: abs(s * k - 0.60))
        n_min = int(_math.ceil(in_lo / stp - 1e-9))
        n_max = int(_math.floor(in_hi / stp + 1e-9))
        best_ticks = [round(n * stp, 6) for n in range(n_min, n_max + 1)]
        assert len(best_ticks) >= 2 and 0.0 in best_ticks, (tag, best_ticks)
        for xv in best_ticks:
            xx = X(xv)
            if xv == 0:
                continue
            cv.line(xx, y_bot, xx, y_bot + h_ax, color='grid', lw=0.9, dash=1, round_cap=False)
        cv.line(x0_zero, y_bot, x0_zero, y_bot + h_ax, color='axis', lw=1.6, dash=1, round_cap=False)
        cv.line(x_ax, y_bot, x_ax + col_w, y_bot, color='axis', lw=1.2, round_cap=False)
        for xv in best_ticks:
            xx = X(xv)
            cv.line(xx, y_bot - 0.07, xx, y_bot, color='axis', lw=1.2, round_cap=False)
            lbl_t = xfmt.format(xv)
            tw_t = cv.measure(lbl_t, 12.0, font=FONT_A) * 1.06 + 0.04
            cv.text(xx - tw_t / 2.0, y_bot - 0.36, tw_t, 0.25, lbl_t, size=12.0, color='ink', align='center', pad=0)
        last_right = -1e9
        for xv in best_ticks:
            lbl_t = xfmt.format(xv)
            tw_t = cv.measure(lbl_t, 12.0, font=FONT_A) * 1.08 + 0.04
            xl = X(xv) - tw_t / 2.0
            assert xl >= last_right + 0.05, f'Tick label collision in {tag}: {xv}'
            last_right = xl + tw_t

        cv.marker(x0_zero, cy_base, 0.082, kind='diamond', fill='gray_dark', line='white', lw=1.0)
        for i, dv in enumerate(vals_d):
            ri = i + 1
            cy = top_ax - (ri + 0.5) * pitch
            col = ('teal_mid' if dv < 0 else 'red_mid') if ri == 9 else ('teal' if dv < 0 else 'red')
            x0b, x1b = x0_zero, X(dv)
            cv.box(min(x0b, x1b), cy - pitch * 0.28, max(0.02, abs(x1b - x0b)), pitch * 0.56, fill=col, line=None, pad=0)
            sv = sv_list[i]
            tw = tw_vis[i]
            if dv >= 0:
                tx, wbox, al = x1b + 0.05, tw, 'left'
            else:
                tx, wbox, al = x1b - 0.05 - tw, tw, 'right'
            if dv >= 0:
                assert tx >= x0_zero + 0.04 and tx + cv.measure(sv, 12.0, bold=True) <= x_ax + col_w + 0.02
            else:
                assert tx + cv.measure(sv, 12.0, bold=True) <= x0_zero - 0.03 and tx >= x_ax - 0.02
            cv.text(tx, cy - 0.12, wbox, 0.24, sv, size=12.0, bold=True, color=('red_dark' if dv > 0 else 'teal_dark'),
                    align=al, valign='middle', pad=0)

    # Left row labels and category color strips
    for ri in range(10):
        cy = top_ax - (ri + 0.5) * pitch
        cv.box(0.24, cy - pitch * 0.34, 0.09, pitch * 0.68, fill=tag_cats[ri], line=None, radius=0.02, pad=0)
        row_label(cv, 0.38, cy, 3.02, short_names[ri], size=13.0, bold=(ri in (0, 1)), color=('ink' if ri != 9 else 'purple_dark'))

    # Bottom summary card with clearly separated 'Row groups' and 'Bars' keys
    tbox(cv, 0.22, 0.14, 12.16, 1.06, None, fill='white', line='gray_mid', lw=1.0, radius=0.10)
    cur_x = 0.36
    line_top(cv, cur_x, 0.99, 1.08, 'Row groups:', size=12.5, bold=True, color='muted')
    cur_x += 1.12
    for lbl, col in [('Full PG-8', 'teal'), ('Ref curves', 'blue'), ('Weights', 'amber'), ('Loss terms', 'purple'), ('GRU ref', 'gray_dark')]:
        cv.box(cur_x, 0.77, 0.22, 0.19, fill=col, line=None, radius=0.03, pad=0)
        cv.text(cur_x + 0.28, 0.72, 1.2, 0.28, lbl, size=12.5, color='ink', align='left', pad=0)
        cur_x += 0.28 + cv.measure(lbl, 12.5, font=FONT_A) * 1.06 + 0.24

    cur_x = max(cur_x + 0.08, 7.50)
    line_top(cv, cur_x, 0.99, 0.62, 'Bars:', size=12.5, bold=True, color='muted')
    cur_x += 0.62
    for lbl, col in [('Lower error (Δ < 0)', 'teal'), ('Higher error (Δ > 0)', 'red')]:
        cv.box(cur_x, 0.77, 0.22, 0.19, fill=col, line=None, radius=0.03, pad=0)
        cv.text(cur_x + 0.28, 0.72, 1.9, 0.28, lbl, size=12.5, color='ink', align='left', pad=0)
        cur_x += 0.28 + cv.measure(lbl, 12.5, font=FONT_A) * 1.06 + 0.22

    line_top(cv, 0.36, 0.62, 11.80,
             'Omitting the irradiance reference gives the largest nRMSE rise (+1.140 pp; peak MAE +36.78 kW unrounded). Deltas use Table S21 means.',
             size=13.0, color='ink')


# =====================================================================
# FIGURE 10 — Original protocols on 114 Brazilian origins (6 metrics)
# =====================================================================
def build_fig10(cv, D, T):
    rows = D['tables_rev12']['5']['rows']
    assert len(rows) == 6
    names = [r[0] for r in rows]
    nrmse_mean, nrmse_sd = [], []
    for r in rows:
        parts = r[1].split('±')
        nrmse_mean.append(fnum(parts[0]))
        nrmse_sd.append(fnum(parts[1]) if len(parts) > 1 else None)

    peak_mae = [fnum(r[2]) for r in rows]
    time_mae = [fnum(r[3]) for r in rows]
    tail_mae = [fnum(r[4]) for r in rows]
    dur_mae = [fnum(r[5]) for r in rows]
    ramp_mae = [fnum(r[6]) for r in rows]

    metrics = [
        ('a', 'Peak MAE (kW)', peak_mae, 0, 820, [0, 400, 800], '{:.1f}', '{:g}', None),
        ('b', 'nRMSE (%)', nrmse_mean, 24.5, 29.2, [25, 27, 29], '{:.2f}', '{:g}', nrmse_sd),
        ('c', 'Time MAE (min)', time_mae, 140, 225, [140, 180, 220], '{:.1f}', '{:g}', None),
        ('d', 'Tail MAE (kW)', tail_mae, 500, 950, [500, 700, 900], '{:.0f}', '{:g}', None),
        ('e', 'Duration (min)', dur_mae, 70, 102, [70, 85, 100], '{:.1f}', '{:g}', None),
        ('f', 'Ramp (kW/15m)', ramp_mae, 118, 138, [120, 130], '{:.1f}', '{:g}', None),
    ]

    y_bot, h_ax = 1.36, 3.44  # top 4.80, 6 rows -> pitch 0.573 in
    top_ax = y_bot + h_ax
    x_lbl, w_lbl = 0.22, 1.96
    col_x0, col_w, col_gap = 2.24, 1.66, 0.04

    # Highlight PG-8 row band across full width (row 0)
    pitch = h_ax / 6
    cy0 = top_ax - 0.5 * pitch
    cv.box(0.20, cy0 - pitch * 0.47, 12.18, pitch * 0.94, fill='blue_fill', line=None, radius=0.03, pad=0)

    for i, nm in enumerate(names):
        cy = top_ax - (i + 0.5) * pitch
        row_label(cv, x_lbl, cy, w_lbl, nm, size=13.5, bold=(i == 0), color=('blue_dark' if i == 0 else 'ink'))

    for ci, (tag, title, vals, xmin, xmax, xticks, fmt, tfmt, sd) in enumerate(metrics):
        x_ax = col_x0 + ci * (col_w + col_gap)
        phead(cv, x_ax - 0.02, top_ax + 0.66, tag, title, size=15.0, accent='blue' if ci == 0 else 'teal', max_w=col_w - 0.02, min_size=11.5)
        best_i = int(min(range(len(vals)), key=lambda k: vals[k]))
        colors = ['blue' if i == 0 else ('teal' if i in (1, 3) else 'gray_dark') for i in range(len(vals))]
        metric_dot_panel(cv, vals, x_ax, y_bot, 0.86, h_ax, xmin, xmax, xticks,
                         fmt=fmt, tick_fmt=tfmt, colors=colors, kinds='circle', best_idx=best_i,
                         sd=sd, label_x=x_ax + 0.87, label_w=0.78, val_size=12.5, star_size=0.072)

    # Bottom legend strip (y = 0.18..0.80): model colors & SD note & guide note
    tbox(cv, 0.22, 0.14, 12.16, 0.66, None, fill='white', line='gray_mid', lw=1.0, radius=0.10)
    legend_row(cv, [
        ('PG-8 (shaded)', 'blue', 'circle', 1), ('Matched-size / GRU', 'teal', 'circle', 1),
        ('Other baselines', 'gray_dark', 'circle', 1),
    ], x=0.36, y=0.46, size=13.0, gap=0.30)
    star_poly(cv, 7.90, 0.46, 0.085, fill='gold', line='amber_dark', lw=0.8)
    cv.text(8.02, 0.33, 4.3, 0.26, 'Best mean per column; bars on nRMSE = SD', size=12.5, color='ink', align='left', pad=0)


# =====================================================================
# FIGURE 11 — Shared-history 79 origins comparison + paired intervals
# =====================================================================
def build_fig11(cv, D, T):
    rows = D['tables_rev12']['6']['rows']
    assert len(rows) == 8
    names = [r[0] for r in rows]
    nrmse = [fnum(r[1]) for r in rows]
    peak_mae = [fnum(r[2]) for r in rows]
    time_mae = [fnum(r[3]) for r in rows]
    ramp_mae = [fnum(r[4]) for r in rows]

    # Panel a: alignment strip 89 accessible + 7 fallback (y = 6.92..7.86)
    phead(cv, 0.22, 7.96, 'a', 'Previous-day alignment on the 79 common origins', size=18, accent='teal', max_w=11.8)
    bx0, bw_tot = 0.36, 7.60
    w89 = bw_tot * 89.0 / 96.0
    w7 = bw_tot - w89
    tbox(cv, bx0, 6.86, w89, 0.52, '89 accessible lagged positions (shared measured power)',
         fill='teal', line='teal_dark', lw=1.1, radius=0.04, size=14, bold=True, color='white', pad=0.03)
    cv.box(bx0 + w89, 6.86, w7, 0.52, fill='amber_mid', line='amber_dark', lw=1.1, pad=0)
    cv.text(bx0 + w89 - 0.05, 6.86, w7 + 0.10, 0.52, '7', size=15, bold=True, color='amber_dark', align='center', valign='middle', pad=0)
    # Right explanation box next to strip (x = 8.14..12.38)
    tbox(cv, 8.18, 6.86, 4.20, 0.52, 'Slots 89–95 fallback: 79 × 7 = 553 differ',
         fill='amber_fill', line='amber', lw=1.1, radius=0.08, size=13.5, bold=True, color='amber_dark', pad=0.03, min_size=12.0)
    line_top(cv, 0.36, 6.80, 7.7, 'Slots 0–88 use identical history; slots 89–95 (amber) fall back to geometry for persistence vs model reference.',
             size=12.5, color='muted') if False else None

    # Panels b-e: 4 aligned dot panels for 8 models (y = 2.90..6.36)
    peak_best = int(min(range(8), key=lambda k: peak_mae[k]))
    nr_best = int(min(range(8), key=lambda k: nrmse[k]))
    tm_best = int(min(range(8), key=lambda k: time_mae[k]))
    rp_best = int(min(range(8), key=lambda k: ramp_mae[k]))

    metrics = [
        ('b', 'Peak MAE (kW)', peak_mae, 100, 780, [200, 500, 700], '{:.1f}', peak_best),
        ('c', 'nRMSE (%)', nrmse, 23.5, 32.5, [24, 27, 30], '{:.2f}', nr_best),
        ('d', 'Time MAE (min)', time_mae, 170, 260, [180, 220, 260], '{:.0f}', tm_best),
        ('e', 'Ramp (kW/15m)', ramp_mae, 118, 176, [120, 150], '{:.1f}', rp_best),
    ]
    y_bot, h_ax = 3.00, 3.36  # top 6.36, pitch 0.42
    top_ax = y_bot + h_ax
    x_lbl, w_lbl = 0.22, 2.34
    col_x0, col_w, col_gap = 2.64, 2.38, 0.06

    # Highlight PG-8 (row 1) and Persistence (row 0) bands
    pitch = h_ax / 8
    for ri, fc in [(0, 'amber_fill'), (1, 'blue_fill')]:
        cy = top_ax - (ri + 0.5) * pitch
        cv.box(0.20, cy - pitch * 0.47, 12.18, pitch * 0.94, fill=fc, line=None, radius=0.03, trans=20, pad=0)

    for i, nm in enumerate(names):
        cy = top_ax - (i + 0.5) * pitch
        nm_short = nm.replace(', ', ' ')
        row_label(cv, x_lbl, cy, w_lbl, nm_short, size=13.5, bold=(i in (0, 1)), color=('blue_dark' if i == 1 else ('amber_dark' if i == 0 else 'ink')))

    # Marker styles matching caption: filled blue circle PG-8 variants, open circle GRU variants, grey squares others, amber diamond persistence
    kinds, cols = [], []
    for i, nm in enumerate(names):
        if nm.startswith('PG'):
            kinds.append('circle'); cols.append('blue')
        elif nm.startswith('GRU'):
            kinds.append('open'); cols.append('purple')
        elif nm.startswith('Persistence'):
            kinds.append('diamond'); cols.append('amber')
        else:
            kinds.append('square'); cols.append('gray_dark')

    for ci, (tag, title, vals, xmin, xmax, xticks, fmt, best_i) in enumerate(metrics):
        x_ax = col_x0 + ci * (col_w + col_gap)
        phead(cv, x_ax - 0.02, 6.70, tag, title, size=15.5, accent='blue', max_w=col_w - 0.02, min_size=12.0)
        metric_dot_panel(cv, vals, x_ax, y_bot, 1.32, h_ax, xmin, xmax, xticks,
                         fmt=fmt, tick_fmt='{:g}', colors=cols, kinds=kinds, best_idx=best_i,
                         label_x=x_ax + 1.36, label_w=0.98, val_size=13.0, star_size=0.08)

    # Legend & note row between xticks and panel f (xticks bottom = 3.00 - 0.38 = 2.62 -> put legend at y = 2.38? f header top at 2.42 -> tight. Use legend at y = 2.50)
    # Place marker legend above panels instead (between top_ax+0.50 headers? Cleaner: put marker legend inside bottom f card left side or strip at y=2.44..2.72 single line)
    # Move panel f header slightly lower: f header at y_top = 2.38 (bottom 2.03), f card below 0.14..1.96 -> make f CI strips fit in 1.82 in height.
    cv.text(2.64, 2.38, 0.2, 0.2, '', size=10) if False else None
    # Draw compact marker legend centered at y = 2.52 (above f header at 2.26)
    lx_leg = 2.60
    for lbl, col, kind in [('PG-8 / PG-40', 'blue', 'circle'), ('GRU (open)', 'purple', 'open'),
                           ('Other', 'gray_dark', 'square'), ('Persistence', 'amber', 'diamond')]:
        if kind == 'open':
            cv.circle(lx_leg + 0.07, 2.44, 0.062, fill='white', line=col, lw=1.6)
        else:
            cv.marker(lx_leg + 0.07, 2.44, 0.062, kind=kind, fill=col, line='white', lw=0.8)
        cv.text(lx_leg + 0.18, 2.31, 1.8, 0.26, lbl, size=12.5, color='ink', align='left', pad=0)
        lx_leg += 0.18 + cv.measure(lbl, 13.0, font=FONT_A) * 1.06 + 0.30

    # Panel f: 4 mini paired CI strips (PG-8 minus Persistence, Table S4)
    phead(cv, 0.22, 2.20, 'f', 'Paired PG-8 minus Persistence (95% intervals, Table S4)', size=17.5, accent='purple', max_w=12.0)
    s4 = D['s4_intervals']
    # s4 order in tables_supp['S4']: nRMSE, Peak height, Peak time, Ramp — sort explicitly by metric keyword to align with b..e
    def find_s4(key):
        m = [r for r in s4 if key.lower() in r['metric'].lower()]
        assert len(m) == 1
        return m[0]

    f_specs = [
        ('Peak height (kW)', find_s4('Peak height'), -60, 150, [0], True),
        ('Day nRMSE (%)', find_s4('nRMSE'), -8.5, 2.5, [0], True),
        ('Peak time (min)', find_s4('Peak time'), -110, 15, [0], True),
        ('Ramp (kW/15 min)', find_s4('Ramp'), -48, -25, None, True),
    ]
    for i, (title, rec, xmin, xmax, zticks, _) in enumerate(f_specs):
        x = 0.24 + i * 3.04
        w = 2.96
        tbox(cv, x, 0.14, w, 1.68, None, fill='white', line='gray_mid', lw=1.0, radius=0.09)
        line_top(cv, x + 0.10, 1.76, w - 0.20, title, size=13.5, bold=True, color='ink', align='center', min_size=12.0)
        est, lo, hi = rec['diff'], rec['ci'][0], rec['ci'][1]
        lo_p, hi_p = min(xmin, lo * 1.12), max(xmax, hi * 1.12)
        ax0, ax1 = x + 0.24, x + w - 0.24
        X = lambda v: ax0 + (v - lo_p) / (hi_p - lo_p) * (ax1 - ax0)
        ay = 0.98
        # Favorable side: for PG-8 minus persistence, negative diff means PG-8 lower error (favorable)
        if hi < 0:
            # entire CI < 0 -> favorable teal
            cv.box(ax0, ay - 0.24, X(hi) - ax0, 0.48, fill='teal_fill', line=None, pad=0)
        elif lo > 0:
            cv.box(X(lo), ay - 0.24, ax1 - X(lo), 0.48, fill='red_fill', line=None, pad=0)
        if lo_p < 0 < hi_p:
            cv.line(X(0), ay - 0.28, X(0), ay + 0.28, color='axis', lw=1.4, dash=2)
            cv.text(X(0) - 0.25, 1.26, 0.5, 0.22, '0', size=12, color='muted', align='center', pad=0)
        cv.line(X(lo), ay, X(hi), ay, color='ink', lw=2.2)
        cv.line(X(lo), ay - 0.10, X(lo), ay + 0.10, color='ink', lw=1.8)
        cv.line(X(hi), ay - 0.10, X(hi), ay + 0.10, color='ink', lw=1.8)
        col_e = 'teal_dark' if est < 0 else 'red_dark'
        cv.marker(X(est), ay, 0.095, kind='diamond', fill=col_e, line='white', lw=0.9)
        line_top(cv, x + 0.08, 0.56, w - 0.16, f'{est:.2f} [{lo:.2f}, {hi:.2f}]', size=13.0, bold=True, color=col_e, align='center', min_size=11.5)
