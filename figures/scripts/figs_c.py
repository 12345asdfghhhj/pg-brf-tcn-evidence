# -*- coding: utf-8 -*-
"""
figs_c.py - Batch C figures drawn natively in local Microsoft Visio:
  Fig 12: ESP32-S3-N16R8 deployment (author board photo + native callouts, latency, parity, on-board scores)
  Fig 13: Workstation CPU latency (Sessions A, B, C separately on logarithmic ms scales)
  Fig 14: Australian clock transfer (Table S25 Original vs Corrected + 32-plant IQR/median spread)
  Fig 15: False-zero mechanism and training-label restoration sensitivity (Table S26 + label audit)
  Fig 16: 32 Australian plants paired deltas (capacity-ordered drops, delta bars, persistence comparison)
"""
import math
from pathlib import Path
import json
import numpy as np

from visio_lib import PAL, PlotBox, legend_row
from fig_helpers import (
    tbox, badge, multiline, phead, card, circ_op, star_poly, icon_check, icon_cross,
    fit_size, fbox, line_top, FONT_A
)
from figs_b import metric_dot_panel, row_label, fnum

BASE = Path(__file__).resolve().parents[1]
ASSETS = BASE / 'assets'
WORK = BASE / 'work'


def hbar(cv, x0, yc, val, vmax, w_max, h, fill, line=None, lw=0.9):
    """Draw a horizontal bar starting at x0 with exact linear length, centered at yc."""
    w = (val / vmax) * w_max if vmax > 0 else 0.0
    w_draw = max(0.0, w)
    if w_draw > 1e-4:
        cv.box(x0, yc - h / 2.0, w_draw, h, fill=fill, line=line, lw=lw, radius=0, pad=0)
    return x0 + w_draw


def vbox_stats(cv, cx, vals, Y, half_w, fill, edge):
    arr = np.asarray(vals, dtype=float)
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    vmin, vmax = float(arr.min()), float(arr.max())
    mean_v = float(arr.mean())
    cv.line(cx, Y(vmin), cx, Y(vmax), color='axis', lw=1.4, dash=1, round_cap=False)
    cv.line(cx - half_w * 0.65, Y(vmin), cx + half_w * 0.65, Y(vmin), color='axis', lw=1.4, round_cap=False)
    cv.line(cx - half_w * 0.65, Y(vmax), cx + half_w * 0.65, Y(vmax), color='axis', lw=1.4, round_cap=False)
    cv.box(cx - half_w, Y(q1), 2 * half_w, max(0.02, Y(q3) - Y(q1)), fill=fill, line=edge, lw=1.4, radius=0.04, pad=0)
    cv.line(cx - half_w, Y(med), cx + half_w, Y(med), color=edge, lw=2.8, round_cap=False)
    cv.marker(cx, Y(mean_v), r=0.065, kind='diamond', fill='white', line=edge, lw=1.5)
    return q1, med, q3, vmin, vmax, mean_v


# =====================================================================
# FIGURE 12 — ESP32-S3 edge deployment (W=12.6, H=8.6)
# =====================================================================
def build_fig12(cv, D, T):
    dev = D['device']
    s12 = D['s12_board']['rows']
    lm_info = json.loads((ASSETS / 'board_photo_upright_cropped_landmarks.json').read_text(encoding='utf-8'))
    lm = lm_info['landmarks']

    # ---------------- Panel a: board photo + native callouts ----------------
    tbox(cv, 0.22, 2.70, 5.28, 5.82, None, fill='gray_fill', line='gray_mid', lw=1.2, radius=0.12)
    phead(cv, 0.32, 8.44, 'a', 'ESP32-S3-N16R8 board (author photo)', size=16.5, accent='blue', max_w=5.05)
    px, py, pw, ph = cv.picture(str(ASSETS / 'board_photo_upright_cropped.jpg'), 0.32, 3.04, 2.32, 4.84, border='gray_dark', border_lw=1.3)

    def pt(u, v_top):
        return (px + u * pw, py + (1.0 - v_top) * ph)

    leaders = []  # (list of target points, list of (start_x, start_y) on label left edge)

    # Callout 1: PCB antenna
    ax_x, ax_y = 2.86, 2.54
    tbox(cv, 2.86, 7.44 - 0.29, 2.54, 0.58, None, fill='white', line='blue', lw=1.1, radius=0.08)
    cv.text(2.96, 7.44 - 0.16, 2.36, 0.32, 'PCB antenna', size=14, bold=True, color='blue_dark', align='left', pad=0)
    leaders.append(([(2.86, 7.44)], [pt(lm['antenna']['u'], lm['antenna']['v_from_top'])]))

    # Callout 2: shielded module
    tbox(cv, 2.86, 6.68 - 0.29, 2.54, 0.58, None, fill='white', line='blue', lw=1.1, radius=0.08)
    line_top(cv, 2.96, 6.68 + 0.23, 2.36, 'ESP32-S3-N16R8', size=13.5, bold=True, color='blue_dark', min_size=12.5)
    line_top(cv, 2.96, 6.68 - 0.02, 2.36, '16 MB flash · 8 MB PSRAM', size=12.5, color='ink', min_size=11.5)
    leaders.append(([(2.86, 6.68)], [pt(0.504, 0.2254)]))

    # Callout 3: RST & BOOT keys (2 leaders branching from left edge of label box)
    tbox(cv, 2.86, 5.92 - 0.29, 2.54, 0.58, None, fill='white', line='amber', lw=1.1, radius=0.08)
    cv.text(2.96, 5.92 - 0.16, 2.36, 0.32, 'RST & BOOT keys', size=14, bold=True, color='amber_dark', align='left', pad=0)
    leaders.append(([(2.86, 6.04), (2.86, 5.80)], [pt(lm['rst_btn']['u'], lm['rst_btn']['v_from_top']), pt(lm['boot_btn']['u'], lm['boot_btn']['v_from_top'])]))

    # Callout 4: pin headers
    tbox(cv, 2.86, 5.16 - 0.29, 2.54, 0.58, None, fill='white', line='gray_dark', lw=1.1, radius=0.08)
    line_top(cv, 2.96, 5.16 + 0.23, 2.36, 'Pin headers', size=13.5, bold=True, color='ink', min_size=12.5)
    line_top(cv, 2.96, 5.16 - 0.02, 2.36, '22 pins per side', size=12.5, color='ink', min_size=11.5)
    leaders.append(([(2.86, 5.10)], [pt(lm['pin_right']['u'], lm['pin_right']['v_from_top'])]))

    # Callout 5: RGB LED
    tbox(cv, 2.86, 4.40 - 0.29, 2.54, 0.58, None, fill='white', line='teal', lw=1.1, radius=0.08)
    cv.text(2.96, 4.40 - 0.16, 2.36, 0.32, 'RGB status LED', size=14, bold=True, color='teal_dark', align='left', pad=0)
    leaders.append(([(2.86, 4.40)], [pt(lm['rgb_led']['u'], lm['rgb_led']['v_from_top'])]))

    # Callout 6: USB-UART bridge
    tbox(cv, 2.86, 3.64 - 0.29, 2.54, 0.58, None, fill='white', line='purple', lw=1.1, radius=0.08)
    line_top(cv, 2.96, 3.64 + 0.23, 2.36, 'USB-UART bridge', size=13.5, bold=True, color='purple_dark', min_size=12.5)
    line_top(cv, 2.96, 3.64 - 0.02, 2.36, 'CH343 · COM18', size=12.5, color='ink', min_size=11.5)
    leaders.append(([(2.86, 3.64)], [pt(lm['ch343']['u'], lm['ch343']['v_from_top'])]))

    # Draw leader lines then target dots on top
    for starts, targets in leaders:
        for (sx, sy), (tx, ty) in zip(starts, targets):
            cv.line(sx, sy, tx, ty, color='axis', lw=1.3, dash=1, round_cap=False)
    for starts, targets in leaders:
        for (tx, ty) in targets:
            cv.circle(tx, ty, 0.058, fill='white', line=None, pad=0) if False else None
            cv.circle(tx, ty, 0.056, fill='white', line='white', lw=0.5, trans=10)
            cv.circle(tx, ty, 0.034, fill='red', line='red_dark', lw=0.6)

    line_top(cv, 0.32, 2.99, 5.08, 'PSRAM not enabled in timed app · ESP-IDF v5.3.5', size=12.5, color='muted', align='center')

    # ---------------- Panel b: pooled network & full latency (shared ms scale) ----------------
    tbox(cv, 5.74, 5.44, 6.64, 3.08, None, fill='white', line='gray_mid', lw=1.2, radius=0.10)
    phead(cv, 5.86, 8.44, 'b', 'Pooled on-board latency (ms, 1,200 calls each)', size=16, accent='blue', max_w=6.40)

    xa_b, w_ax_b = 7.86, 2.62
    vmax_b = 65.0
    Xb = lambda v: xa_b + min(max(v, 0.0), vmax_b) / vmax_b * w_ax_b
    rows_b = [
        ('PG-8 network', dev['PG-8']['net_p50'], dev['PG-8']['net_p05'], dev['PG-8']['net_p95'], dev['PG-8']['net_max'], 'blue_mid'),
        ('PG-8 full path', dev['PG-8']['full_p50'], dev['PG-8']['full_p05'], dev['PG-8']['full_p95'], dev['PG-8']['full_max'], 'blue'),
        ('GRU network', dev['GRU']['net_p50'], dev['GRU']['net_p05'], dev['GRU']['net_p95'], dev['GRU']['net_max'], 'gray_mid'),
        ('GRU full path', dev['GRU']['full_p50'], dev['GRU']['full_p05'], dev['GRU']['full_p95'], dev['GRU']['full_max'], 'gray_dark'),
    ]
    yc0_b, pitch_b = 7.42, 0.42
    # Legend strip above bars (y around 7.84)
    cv.line(5.98, 7.84, 6.24, 7.84, color='ink', lw=1.6, round_cap=False)
    cv.line(5.98, 7.74, 5.98, 7.94, color='ink', lw=1.6, round_cap=False)
    cv.line(6.24, 7.74, 6.24, 7.94, color='ink', lw=1.6, round_cap=False)
    cv.text(6.30, 7.70, 1.30, 0.28, '5th–95th pct', size=12.5, color='ink', align='left', pad=0)
    cv.marker(7.76, 7.84, r=0.062, kind='triangle', fill='white', line='ink', lw=1.2)
    cv.text(7.88, 7.70, 0.90, 0.28, 'maximum', size=12.5, color='ink', align='left', pad=0)

    cv.line(xa_b, 5.96, Xb(60) + 0.06, 5.96, color='axis', lw=1.4, round_cap=False)
    cv.line(xa_b, 5.96, xa_b, 7.64, color='axis', lw=1.2, round_cap=False)
    for tv in [0, 20, 40, 60]:
        xx = Xb(tv)
        cv.line(xx, 5.96, xx, 5.90, color='axis', lw=1.2, round_cap=False)
        cv.text(xx - 0.25, 5.60, 0.50, 0.26, f'{tv}', size=12.5, color='ink', align='center', pad=0)

    for i, (lbl, med, p05, p95, mx, col) in enumerate(rows_b):
        cy = yc0_b - i * pitch_b
        row_label(cv, 5.90, cy, 1.88, lbl, size=13.0, bold=(i % 2 == 1), color='ink', align='right')
        # Bar from 0 to median
        bw = max(0.02, Xb(med) - xa_b)
        cv.box(xa_b, cy - 0.11, bw, 0.22, fill=col, line=None, radius=0, pad=0)
        # p05-p95 whisker with caps
        cv.line(Xb(p05), cy, Xb(p95), cy, color='ink', lw=1.6, dash=1, round_cap=False)
        cv.line(Xb(p05), cy - 0.13, Xb(p05), cy + 0.13, color='ink', lw=1.3, round_cap=False)
        cv.line(Xb(p95), cy - 0.13, Xb(p95), cy + 0.13, color='ink', lw=1.3, round_cap=False)
        # Max triangle marker
        cv.marker(Xb(mx), cy, r=0.062, kind='triangle', fill='white', line='ink', lw=1.2)
        # Exact median label right of all markers
        tx = max(Xb(med), Xb(p95), Xb(mx)) + 0.12
        cv.text(tx, cy - 0.14, 1.10, 0.28, f'{med:.3f}', size=13.0, bold=True, color=('blue_dark' if i < 2 else 'ink'), align='left', pad=0)

    # Timing scope note in empty top-right strip (below legend row, above speedup badge)
    line_top(cv, 8.85, 7.98, 3.40, 'Excludes acquisition & UART · no power meter', size=11.5, color='muted', align='right', min_size=11.0)

    # Speedup callout in open whitespace above GRU bars
    tbox(cv, 9.52, 6.96, 2.74, 0.66, None, fill='teal_fill', line='teal', lw=1.2, radius=0.10)
    line_top(cv, 9.58, 7.56, 2.62, '7.45× faster full path', size=14.5, bold=True, color='teal_dark', align='center', min_size=13.0)
    line_top(cv, 9.58, 7.30, 2.62, 'GRU 57.57 ms vs PG-8 7.72 ms', size=12.0, color='ink', align='center', min_size=11.5)

    # ---------------- Panel c: 6 acquisition passes on shared time scale ----------------
    tbox(cv, 5.74, 2.70, 6.64, 2.60, None, fill='white', line='gray_mid', lw=1.2, radius=0.10)
    phead(cv, 5.86, 5.22, 'c', 'Six acquisition passes (same time scale)', size=16, accent='blue', max_w=6.40)
    pc = PlotBox(cv, 6.54, 3.62, 5.56, 1.14, (0.5, 6.5), (0.0, 65.0),
                 xticks=[1, 2, 3, 4, 5, 6], yticks=[0, 30, 60],
                 xlabel='Pass number', ylabel='ms', tick_size=12.5, label_size=13.0,
                 yfmt=lambda v: f'{int(v)}')
    pc.frame()
    pm_pg = dev['PG-8']['pass_med']
    pm_gr = dev['GRU']['pass_med']
    for i in range(6):
        xx_pg = pc.X(i + 1 - 0.11)
        xx_gr = pc.X(i + 1 + 0.11)
        # PG-8 whiskers
        p05g, p95g = dev['PG-8']['pass_p05'][i], dev['PG-8']['pass_p95'][i]
        cv.line(xx_pg, pc.Y(p05g), xx_pg, pc.Y(p95g), color='blue_dark', lw=1.3, round_cap=False)
        cv.line(xx_pg - 0.04, pc.Y(p05g), xx_pg + 0.04, pc.Y(p05g), color='blue_dark', lw=1.1, round_cap=False)
        cv.line(xx_pg - 0.04, pc.Y(p95g), xx_pg + 0.04, pc.Y(p95g), color='blue_dark', lw=1.1, round_cap=False)
        cv.circle(xx_pg, pc.Y(pm_pg[i]), 0.052, fill='blue', line='white', lw=0.8)
        # GRU whiskers
        p05r, p95r = dev['GRU']['pass_p05'][i], dev['GRU']['pass_p95'][i]
        cv.line(xx_gr, pc.Y(p05r), xx_gr, pc.Y(p95r), color='gray_dark', lw=1.3, round_cap=False)
        cv.line(xx_gr - 0.04, pc.Y(p05r), xx_gr + 0.04, pc.Y(p05r), color='gray_dark', lw=1.1, round_cap=False)
        cv.line(xx_gr - 0.04, pc.Y(p95r), xx_gr + 0.04, pc.Y(p95r), color='gray_dark', lw=1.1, round_cap=False)
        cv.circle(xx_gr, pc.Y(pm_gr[i]), 0.052, fill='gray_dark', line='white', lw=0.8)
    pc.labels(xlab_dy=0.0)

    # Two self-contained marker+label lines centered in the empty band between GRU (~57.5 ms, y~4.58+) and PG-8 (~7.7 ms, y~3.80-)
    x_ml = pc.X(1.15)
    w_ml = pc.X(6.1) - x_ml
    cv.circle(x_ml + 0.06, 4.31, 0.055, fill='blue', line='white', lw=0.6)
    line_top(cv, x_ml + 0.18, 4.43, w_ml - 0.18,
             f"PG-8 medians: {min(pm_pg):.2f}–{max(pm_pg):.2f} ms", size=12.5, bold=True, color='blue_dark', min_size=11.5)
    cv.circle(x_ml + 0.06, 4.04, 0.055, fill='gray_dark', line='white', lw=0.6)
    line_top(cv, x_ml + 0.18, 4.16, w_ml - 0.18,
             f"GRU medians: {min(pm_gr):.2f}–{max(pm_gr):.2f} ms", size=12.5, bold=True, color='gray_dark', min_size=11.5)

    # ---------------- Bottom row: d (footprint/parity/memory) and e (Table S12) ----------------
    tbox(cv, 0.22, 0.14, 6.04, 2.38, None, fill='white', line='gray_mid', lw=1.2, radius=0.10)
    phead(cv, 0.32, 2.44, 'd', 'Footprint, parity & memory', size=16.5, accent='teal', max_w=5.80)

    # Left sub-box: parameter and FP32 byte bars
    tbox(cv, 0.34, 0.24, 2.92, 1.78, None, fill='teal_fill', line='teal_mid', lw=1.0, radius=0.08)
    line_top(cv, 0.42, 1.96, 2.76, 'Parameter count (FP32 × 4 B)', size=13.0, bold=True, color='teal_dark', align='center')
    p_pg, p_gr = dev['PG-8']['params'], dev['GRU']['params']
    wb_pg, wb_gr = dev['PG-8']['weight_bytes'], dev['GRU']['weight_bytes']
    for j, (mlbl, pv, col) in enumerate([('GRU', p_gr, 'gray_dark'), ('PG-8', p_pg, 'blue')]):
        cy = 1.50 - j * 0.34
        cv.text(0.40, cy - 0.13, 0.46, 0.26, mlbl, size=12.5, bold=True, color='ink', align='left', pad=0)
        bw_end = hbar(cv, 0.92, cy, pv, p_gr, 1.16, 0.20, col)
        cv.text(bw_end + 0.05, cy - 0.13, 0.62, 0.26, f'{pv:,}', size=12.5, bold=True, color=col, align='left', pad=0)
    line_top(cv, 0.40, 0.88, 2.80, f'FP32: {wb_gr:,} → {wb_pg:,} B', size=12.5, bold=True, color='ink', align='center', min_size=11.5)
    red_pct = 100.0 * (1.0 - p_pg / p_gr)
    assert abs(red_pct - 80.70) < 0.01
    tbox(cv, 0.46, 0.30, 2.68, 0.32, f'Params & weights: −{red_pct:.2f}%', fill='white', line='teal', lw=1.0,
         radius=0.15, size=12.5, bold=True, color='teal_dark', pad=0.02, min_size=11.5)

    # Right sub-box: parity & memory audit lines
    x_ck = 3.38
    rows_d = [
        ('PG-8 max diff', '3.58e-7 p.u.', 'blue_dark'),
        ('GRU max diff', '2.98e-7 p.u.', 'gray_dark'),
        ('Free heap', '348,940 B', 'teal_dark'),
        ('Min stack left', '14,068 / 16,384 B', 'ink'),
    ]
    for i, (k_s, v_s, col) in enumerate(rows_d):
        yt = 1.98 - i * 0.36
        icon_check(cv, x_ck + 0.10, yt - 0.13, 0.15, color='teal_dark', lw=2.0)
        line_top(cv, x_ck + 0.24, yt, 1.24, k_s, size=12.5, bold=True, color='ink', min_size=11.5)
        if i < 2:
            mant = '3.58' if i == 0 else '2.98'
            cv.formula(x_ck + 2.36, yt + 0.005, mant + r' \times 10^{-7}', size=13.0, color=col, align='right', bold=True)
            line_top(cv, x_ck + 2.40, yt, 0.36, 'p.u.', size=12.5, bold=True, color=col, align='right', min_size=11.5)
        else:
            line_top(cv, x_ck + 1.50, yt, 1.26, v_s, size=12.5, bold=True, color=col, align='right', min_size=10.8)
    line_top(cv, 3.38, 0.56, 2.78, 'Parity on 38,400 outputs (200 inputs)', size=12.0, color='muted', align='center', min_size=11.0)

    # Panel e: on-board scores on 114 complete forecasts
    tbox(cv, 6.46, 0.14, 5.92, 2.38, None, fill='white', line='gray_mid', lw=1.2, radius=0.10)
    phead(cv, 6.56, 2.44, 'e', 'On-board scores (114 complete forecasts, Table S12)', size=15.5, accent='blue', max_w=5.72)

    # Parse S12 rows: row0 PG8 board, row1 PG8 desktop, row2 GRU board, row3 GRU desktop
    pg_b = s12[0]
    pg_d = s12[1]
    gr_b = s12[2]
    gr_d = s12[3]
    assert pg_b[2:] == pg_d[2:], 'PG-8 board and desktop metric columns expected identical in S12'
    metrics_e = [
        ('Day nRMSE (%)', float(pg_b[2]), float(gr_b[2]), '{:.2f}', 30.0, True),   # True = higher is better (false here)
        ('Peak MAE (kW)', float(pg_b[3]), float(gr_b[3]), '{:.2f}', 300.0, False),
        ('Time MAE (min)', float(pg_b[4]), float(gr_b[4]), '{:.1f}', 230.0, False),
        ('Joint hit (%)', float(pg_b[6]), float(gr_b[6]), '{:.2f}', 32.0, True),
    ]
    # 4 mini bar cards in a 4-column row inside e (vertical bars + clean labels)
    x_e0 = 6.58
    w_e_card, gap_e = 1.36, 0.05
    fmt_list = ['{:.2f}', '{:.1f}', '{:.1f}', '{:.2f}']
    for i, (title, v_pg, v_gr, _f, vmax, _pw) in enumerate(metrics_e):
        xc = x_e0 + i * (w_e_card + gap_e)
        tbox(cv, xc, 0.24, w_e_card, 1.78, None, fill='gray_fill', line='gray_mid', lw=0.9, radius=0.08)
        line_top(cv, xc + 0.04, 1.96, w_e_card - 0.08, title, size=12.5, bold=True, color='ink', align='center', min_size=11.5)
        bw_bar = 0.40
        base_y = 0.74
        max_bh = 0.56
        for j, (v, col, mlbl) in enumerate([(v_pg, 'blue', 'PG-8'), (v_gr, 'gray_dark', 'GRU')]):
            bx = xc + 0.14 + j * 0.50
            bh = max(0.03, max_bh * v / vmax)
            cv.box(bx, base_y, bw_bar, bh, fill=col, line=None, radius=0, pad=0)
            line_top(cv, bx - 0.10, base_y + bh + 0.27, bw_bar + 0.20, fmt_list[i].format(v), size=12.5, bold=True, color=col, align='center', min_size=11.5)
            cv.text(bx - 0.06, base_y - 0.27, bw_bar + 0.12, 0.24, mlbl, size=12.0, bold=True, color='ink', align='center', pad=0)


# =====================================================================
# FIGURE 13 — Workstation CPU latency, Sessions A, B, C (W=12.6, H=6.6)
# =====================================================================
def build_fig13(cv, D, T):
    cpu = D['cpu']

    def rows_for(sess_letter):
        return [r for r in cpu if str(r['session']).strip().upper() == sess_letter]

    label_map = {
        'PG-8': ('PG-8', '1,348 params'),
        'PG-40': ('PG-40', '18,148 params'),
        'Cross-Unet, timing only': ('Cross-Unet', 'timing only, 5.88M'),
        'Cross-Unet, fitted': ('Cross-Unet', 'fitted, 18.61M'),
        'GRU': ('GRU', '6,985 params'),
        'Ridge': ('Ridge', 'linear baseline'),
    }

    def draw_key(x_start, y_c):
        cv.marker(x_start, y_c, r=0.058, kind='circle', fill='blue', line='white', lw=0.8)
        line_top(cv, x_start + 0.09, y_c + 0.11, 0.40, 'med', size=12.0, color='muted')
        cv.line(x_start + 0.56, y_c, x_start + 0.82, y_c, color='blue', lw=3.2, round_cap=False)
        cv.line(x_start + 0.82, y_c - 0.08, x_start + 0.82, y_c + 0.08, color='blue', lw=1.4, round_cap=False)
        line_top(cv, x_start + 0.88, y_c + 0.11, 0.40, 'p95', size=12.0, color='muted')

    def draw_rows(rows, x_lbl, w_lbl, ax_x0, ax_w, val_x, val_w, y_bot, y_top, xmin, xmax, ticks, val_fmt='{:.3f}'):
        lx0, lx1 = math.log10(xmin), math.log10(xmax)

        def X(v):
            return ax_x0 + (math.log10(max(v, xmin)) - lx0) / (lx1 - lx0) * ax_w

        for tv in ticks:
            xx = X(tv)
            cv.line(xx, y_bot, xx, y_top, color='grid', lw=1.0, dash=1, round_cap=False)
            cv.line(xx, y_bot - 0.06, xx, y_bot, color='axis', lw=1.2, round_cap=False)
            cv.text(xx - 0.24, y_bot - 0.36, 0.48, 0.25, f'{tv:g}', size=12.0, color='ink', align='center', pad=0)
        cv.line(ax_x0, y_bot, ax_x0 + ax_w, y_bot, color='axis', lw=1.4, round_cap=False)
        cv.line(ax_x0, y_bot, ax_x0, y_top, color='axis', lw=1.2, round_cap=False)

        n = len(rows)
        pitch = (y_top - y_bot) / n
        for i, r in enumerate(rows):
            cy = y_top - (i + 0.5) * pitch
            mname = r['model']
            l1, l2 = label_map.get(mname, (mname, r['params_str']))
            is_pg8 = mname == 'PG-8'
            is_gru = mname == 'GRU'
            col = 'blue' if is_pg8 else ('gray_dark' if is_gru else ('teal' if mname == 'PG-40' else 'amber'))
            tcol = 'blue_dark' if is_pg8 else 'ink'
            if (y_top - y_bot) / n >= 0.75:
                line_top(cv, x_lbl, cy + 0.17, w_lbl, l1, size=13.5, bold=True, color=tcol, min_size=12.5)
                line_top(cv, x_lbl, cy - 0.08, w_lbl, l2, size=12.0, color='muted', min_size=11.0)
            else:
                line_top(cv, x_lbl, cy + 0.12, w_lbl, f'{l1} ({r["params_str"]})' if r['params'] else l1,
                         size=12.5, bold=is_pg8, color=tcol, min_size=11.5)
            # Stem from left axis to median
            cv.line(ax_x0, cy, X(r['median']), cy, color='gray_line', lw=1.2, dash=3, round_cap=False)
            # Median-to-p95 bar
            cv.line(X(r['median']), cy, X(r['p95']), cy, color=col, lw=3.4, round_cap=True)
            cv.line(X(r['p95']), cy - 0.10, X(r['p95']), cy + 0.10, color=col, lw=1.5, round_cap=False)
            cv.marker(X(r['median']), cy, r=0.066, kind='circle', fill=col, line='white', lw=1.0)
            txt = val_fmt.format(r['median']) + ' (' + val_fmt.format(r['p95']) + ')'
            line_top(cv, val_x, cy + 0.12, val_w, txt, size=12.0, bold=is_pg8, color=tcol, align='left', min_size=11.0)

    # ---- Panel a: Session A (left large card) ----
    tbox(cv, 0.22, 1.06, 5.42, 5.44, None, fill='white', line='blue', lw=1.3, radius=0.10)
    phead(cv, 0.34, 6.42, 'a', 'Session A (1 pass after 12 warm-ups)', size=16, accent='blue', max_w=3.95)
    draw_key(4.36, 6.28)
    line_top(cv, 0.36, 6.04, 5.14, 'Includes feature preparation and output projection', size=12.0, color='muted', align='left')
    rows_a = rows_for('A')
    assert len(rows_a) == 4
    draw_rows(rows_a, 0.36, 1.50, 1.94, 1.96, 4.00, 1.54, 1.98, 5.66, 0.4, 50.0, [0.5, 1, 5, 10, 50])
    line_top(cv, 1.94, 1.54, 1.96, 'CPU time (ms, log scale)', size=12.5, bold=True, color='axis', align='center')

    # ---- Panel b: Session B (right top card, 3 rows) ----
    tbox(cv, 5.84, 3.86, 6.54, 2.64, None, fill='white', line='teal', lw=1.3, radius=0.10)
    phead(cv, 5.96, 6.42, 'b', 'Session B (6 passes)', size=16, accent='teal', max_w=2.80)
    draw_key(11.10, 6.28)
    rows_b = rows_for('B')
    assert len(rows_b) == 3
    draw_rows(rows_b, 5.98, 1.56, 7.66, 2.18, 9.96, 2.30, 4.72, 6.02, 0.4, 5.0, [0.5, 1, 2, 5])
    line_top(cv, 7.66, 4.36, 2.18, 'CPU time (ms, log)', size=12.0, bold=True, color='axis', align='center', min_size=11.0)
    pg8_b = [r for r in rows_b if r['model'] == 'PG-8'][0]
    gru_b = [r for r in rows_b if r['model'] == 'GRU'][0]
    sp_b = gru_b['median'] / pg8_b['median']
    line_top(cv, 5.98, 4.30 + 0.0, 1.56, f"vs GRU:", size=12.0, color='muted', align='left') if False else None
    line_top(cv, 10.00, 4.28, 2.24, f"PG-8 {sp_b:.2f}× faster than GRU", size=12.0, bold=True, color='blue_dark', align='right', min_size=11.0)

    # ---- Panel c: Session C (right bottom card, 3 rows) ----
    tbox(cv, 5.84, 1.06, 6.54, 2.64, None, fill='white', line='purple', lw=1.3, radius=0.10)
    phead(cv, 5.96, 3.62, 'c', 'Session C (6 passes)', size=16, accent='purple', max_w=2.80)
    draw_key(11.10, 3.48)
    rows_c = rows_for('C')
    assert len(rows_c) == 3
    draw_rows(rows_c, 5.98, 1.56, 7.66, 2.18, 9.96, 2.30, 1.92, 3.22, 0.4, 5.0, [0.5, 1, 2, 5])
    line_top(cv, 7.66, 1.56, 2.18, 'CPU time (ms, log)', size=12.0, bold=True, color='axis', align='center', min_size=11.0)
    pg8_c = [r for r in rows_c if r['model'] == 'PG-8'][0]
    gru_c = [r for r in rows_c if r['model'] == 'GRU'][0]
    sp_c = gru_c['median'] / pg8_c['median']
    line_top(cv, 10.00, 1.48, 2.24, f"PG-8 {sp_c:.2f}× faster than GRU", size=12.0, bold=True, color='blue_dark', align='right', min_size=11.0)

    # Bottom audit strip across full width (clean single line below cards with generous margin)
    line_top(cv, 0.26, 0.74, 12.08,
             'Single-thread workstation CPU (Table S10); sessions never pooled. Values show median (p95) in ms; bold blue denotes PG-8.',
             size=13.0, color='muted', align='center', min_size=12.0)


# =====================================================================
# FIGURE 14 — Australia clock transfer (W=12.6, H=7.8)
# =====================================================================
def build_fig14(cv, D, T):
    t9 = D['tables_rev12']['9']['rows']
    assert len(t9) == 7
    labels = [r[0] for r in t9]
    # Table S25 header: Model, Day nRMSE O, Day nRMSE C, Peak O, Peak C, ...
    # Confirm exact columns by header check via known values:
    # Earlier verified row0 PG-8 = ['PG-8','43.92','43.82','63.34','63.35','62,916.32']
    # so index1 = nRMSE O, index2 = nRMSE C, index3 = Peak O, index4 = Peak C!
    nrmse_o = [fnum(r[1]) for r in t9]
    nrmse_c = [fnum(r[2]) for r in t9]
    peak_o = [fnum(r[3]) for r in t9]
    peak_c = [fnum(r[4]) for r in t9]
    assert abs(peak_o[0] - 63.34) < 1e-6 and abs(peak_c[0] - 63.35) < 1e-6
    assert abs(nrmse_c[0] - 43.82) < 1e-6

    # Shared model labels on left
    y_bot, h_ax = 1.56, 5.30  # top = 6.86
    n = len(labels)

    phead(cv, 0.22, 7.74, 'a', 'Peak MAE (% AC)', size=16.5, accent='blue', max_w=4.8)
    phead(cv, 5.12, 7.74, 'b', 'Daylight nRMSE (%)', size=16.5, accent='teal', max_w=3.4)
    phead(cv, 8.52, 7.74, 'c', '32-plant spread', size=16.5, accent='purple', max_w=3.85)

    # Top legend row above plots (between header bottom ~7.44 and plot top 6.86)
    bx_leg = 0.36
    cv.box(bx_leg, 6.98, 0.28, 0.20, fill='white', line='gray_dark', lw=1.2, radius=0, pad=0)
    cv.text(bx_leg + 0.34, 6.95, 1.30, 0.26, 'Original grid', size=13.0, color='ink', align='left', pad=0)
    cv.box(bx_leg + 1.80, 6.98, 0.28, 0.20, fill='blue', line='blue_dark', lw=1.0, radius=0, pad=0)
    cv.text(bx_leg + 2.14, 6.95, 2.10, 0.26, 'Corrected (t + 5 min)', size=13.0, color='ink', align='left', pad=0)

    # Alternating row bands across left label column and both bar panels
    pitch = h_ax / n
    for i in range(n):
        yc_row = y_bot + h_ax - (i + 0.5) * pitch
        if i % 2 == 1:
            cv.rect(0.20, yc_row - pitch / 2.0, 7.98, pitch, fill='gray_fill', line=None, trans=20)
        row_label(cv, 0.24, yc_row, 1.90, labels[i], size=13.0, bold=(i == 0), color=('blue_dark' if i == 0 else 'ink'), align='left')

    def draw_pair_bars(vals_o, vals_c, x_ax, w_ax, xmax, xticks):
        X = lambda v: x_ax + v / xmax * w_ax
        for tv in xticks:
            xx = X(tv)
            cv.line(xx, y_bot, xx, y_bot + h_ax, color='grid', lw=1.0, dash=1, round_cap=False)
            cv.line(xx, y_bot - 0.07, xx, y_bot, color='axis', lw=1.2, round_cap=False)
            cv.text(xx - 0.28, y_bot - 0.38, 0.56, 0.26, f'{tv:g}', size=12.5, color='ink', align='center', pad=0)
        cv.line(x_ax, y_bot, x_ax, y_bot + h_ax, color='axis', lw=1.4, round_cap=False)
        cv.line(x_ax, y_bot, x_ax + w_ax, y_bot, color='axis', lw=1.4, round_cap=False)
        for i, (vo, vc) in enumerate(zip(vals_o, vals_c)):
            yc_row = y_bot + h_ax - (i + 0.5) * pitch
            # Original bar upper (offset +0.17 data -> canvas offset computed via data span 7.3)
            y_span = 7.3
            dy_off = 0.165 / y_span * h_ax
            bh = 0.135 / y_span * h_ax * 2.0  # bar height ~0.20 in
            bh = 0.20
            yco = yc_row + dy_off
            ycc = yc_row - dy_off
            c_col = 'blue' if i < 2 else ('amber' if i == 2 else 'blue_mid')
            # Keep consistent Original white vs Corrected blue family? Use uniform blue for Corrected except Persistence amber highlight
            c_col = 'blue' if i != 2 else 'amber'
            o_col_line = 'gray_dark'
            cv.box(x_ax, yco - bh / 2.0, max(0.01, X(vo) - x_ax), bh, fill='white', line=o_col_line, lw=1.1, radius=0, pad=0)
            cv.box(x_ax, ycc - bh / 2.0, max(0.01, X(vc) - x_ax), bh, fill=c_col, line=None, radius=0, pad=0)
            line_top(cv, X(vo) + 0.05, yco + 0.11, 0.58, f'{vo:.2f}', size=11.5, color='muted', min_size=10.5)
            line_top(cv, X(vc) + 0.05, ycc + 0.11, 0.58, f'{vc:.2f}', size=11.5, bold=True, color=('amber_dark' if i == 2 else 'blue_dark'), min_size=10.5)

    draw_pair_bars(peak_o, peak_c, 2.20, 2.32, 75.0, [0, 25, 50])
    draw_pair_bars(nrmse_o, nrmse_c, 5.18, 2.32, 80.0, [0, 25, 50, 75])

    # Panel c: 32-plant distribution summary on corrected grid (IQR box, median tick, min-max whisker, mean diamond)
    tbox(cv, 8.48, 1.14, 3.90, 5.80, None, fill='gray_fill', line='gray_mid', lw=1.1, radius=0.10)
    au = D['au_plants']
    series_c = [
        ('PG-8', au['PG8_composite_old']['peak_pct'], 'blue_fill', 'blue'),
        ('Matched GRU', au['GRU_composite_old']['peak_pct'], 'purple_fill', 'purple'),
        ('Persistence', D['pers_au']['peak_pct'], 'amber_fill', 'amber_dark'),
    ]
    # Verify macro means match Corrected bars
    assert abs(float(np.mean(series_c[0][1])) - 63.35) < 0.01
    assert abs(float(np.mean(series_c[1][1])) - 44.76) < 0.01
    assert abs(float(np.mean(series_c[2][1])) - 10.67) < 0.01
    vmax_all = max(max(s[1]) for s in series_c)
    ymax_c = math.ceil(vmax_all / 25.0) * 25.0
    yticks_c = list(range(0, int(ymax_c) + 1, int(ymax_c // 4) if int(ymax_c) % 4 == 0 else 25))
    # Clean ticks [0, 25, 50, ... up to ymax_c]
    step_c = 25
    yticks_c = list(range(0, int(ymax_c) + 1, step_c))
    pc = PlotBox(cv, 9.16, 2.36, 3.02, 4.30, (0.4, 3.6), (0.0, ymax_c),
                 xticks=[], yticks=yticks_c, xlabel='', ylabel='Peak MAE (%)',
                 tick_size=12.0, label_size=12.5, yfmt=lambda v: f'{int(v)}')
    pc.frame()
    pc.labels(xlab_dy=0.0)
    names_c = ['PG-8', 'Matched\nGRU', 'Pers.']
    for i, (nm, vals, fc, ec) in enumerate(series_c):
        cx = pc.X(i + 1)
        vbox_stats(cv, cx, vals, pc.Y, 0.32, fc, ec)
        multiline(cv, cx - 0.52, 2.26, 1.04, names_c[i], size=12.5, bold=(i == 0),
                  color=(ec if i == 0 else 'ink'), align='center', wrap=False, line_h=0.21)

    # Mini key inside bottom of panel c card
    cv.marker(9.30, 1.38, r=0.058, kind='diamond', fill='white', line='ink', lw=1.3)
    cv.text(9.42, 1.25, 0.75, 0.26, 'Mean', size=12.0, color='ink', align='left', pad=0)
    cv.box(10.32, 1.30, 0.28, 0.17, fill='blue_fill', line='blue', lw=1.2, radius=0.02, pad=0)
    cv.text(10.66, 1.25, 1.62, 0.26, 'IQR & median', size=12.0, color='ink', align='left', pad=0)

    # Bottom full-width callout banner (y = 0.16..0.98)
    tbox(cv, 0.22, 0.14, 12.16, 0.86, None, fill='amber_fill', line='amber_mid', lw=1.1, radius=0.10)
    line_top(cv, 0.36, 0.88, 11.88,
             'Clock correction alone leaves PG-8 peak MAE unchanged (63.34% to 63.35%); transfer error persists across all 32 plants.',
             size=14.0, bold=True, color='amber_dark', align='center', min_size=12.5)
    line_top(cv, 0.36, 0.52, 11.88,
             'PG-8 excess over persistence: +52.68 percentage points [49.21, 56.58]; two-comparison Holm-adjusted p = 0.0625 (Table S7, Section 3.4).',
             size=13.0, color='ink', align='center', min_size=12.0)


# =====================================================================
# FIGURE 15 — False-zero mechanism & label restoration (W=12.6, H=12.6)
# =====================================================================
def build_fig15(cv, D, T):
    t10 = D['tables_rev12']['10']['rows']
    assert len(t10) == 8
    nrmse = [fnum(r[3]) for r in t10]
    peak = [fnum(r[4]) for r in t10]
    fz_strs = [r[2] for r in t10]
    fz_counts = [int(s.split('/')[0].replace(',', '').strip()) for s in fz_strs]

    labels = [
        'PG-8 original labels',
        'PG-8: 69 windows',
        'PG-8: other windows',
        'PG-8: all screened',
        'PG-8: + interpolated',
        'GRU original labels',
        'GRU: all screened',
        'Persistence',
    ]
    colors = ['red', 'amber', 'amber_mid', 'teal', 'teal_mid', 'purple', 'purple_mid', 'gray_dark']
    # Replace amber_mid dot on light background with solid amber/orange and teal_mid with blue for contrast
    colors = ['red', 'amber', 'amber', 'blue', 'teal', 'purple', 'purple', 'gray_dark']

    y_bot, h_ax = 7.48, 4.14  # top = 11.62
    n = 8
    pitch = h_ax / n

    phead(cv, 0.22, 12.48, 'a', 'Peak MAE (% AC)', size=16.5, accent='blue', max_w=4.3)
    phead(cv, 4.80, 12.48, 'b', 'Day nRMSE (%)', size=16.5, accent='teal', max_w=2.32)
    phead(cv, 7.24, 12.48, 'c', 'False zeros per fit', size=16.5, accent='red', max_w=5.1)

    # Legend row above plots (y ~ 11.84)
    lx = 0.28
    for lbl, col in [('PG-8', 'blue'), ('GRU', 'purple'), ('Persistence', 'gray_dark'), ('Original labels (red)', 'red')]:
        cv.circle(lx + 0.08, 11.84, 0.062, fill=col, line='white', lw=0.6)
        cv.text(lx + 0.19, 11.71, 1.5, 0.26, lbl, size=12.5, color='ink', align='left', pad=0)
        lx += cv.measure(lbl, 12.5, font=FONT_A) + 0.50

    # Shared row bands and labels on far left
    for i, lb in enumerate(labels):
        yc_row = y_bot + h_ax - (i + 0.5) * pitch
        if i % 2 == 1:
            cv.rect(0.20, yc_row - pitch / 2.0, 12.18, pitch, fill='gray_fill', line=None, trans=20)
        row_label(cv, 0.24, yc_row, 2.04, lb, size=13.0, bold=(i in (0, 3)), color=('red_dark' if i == 0 else ('blue_dark' if i == 3 else 'ink')), align='left')

    # Panel a & b via metric_dot_panel (aligned value columns)
    best_a = int(np.argmin(peak))
    metric_dot_panel(cv, peak, 2.36, y_bot, 1.36, h_ax, 0.0, 72.0, [0, 30, 60],
                     fmt='{:.2f}', tick_fmt='{:g}', colors=colors, kinds='circle',
                     best_idx=best_a, label_x=3.78, label_w=0.68, val_size=12.5, star_size=0.08)
    best_b = int(np.argmin(nrmse))
    metric_dot_panel(cv, nrmse, 4.96, y_bot, 1.36, h_ax, 0.0, 50.0, [0, 25, 50],
                     fmt='{:.2f}', tick_fmt='{:g}', colors=colors, kinds='circle',
                     best_idx=best_b, label_x=6.38, label_w=0.64, val_size=12.5, star_size=0.08)

    # Panel c horizontal bars + exact n/N column, manually aligned to same y rows
    xc0, w_ax_c, xmax_c = 7.40, 2.48, 1200.0
    for tv in [0, 400, 800, 1200]:
        xx = xc0 + tv / xmax_c * w_ax_c
        cv.line(xx, y_bot, xx, y_bot + h_ax, color='grid', lw=1.0, dash=1, round_cap=False)
        cv.line(xx, y_bot - 0.07, xx, y_bot, color='axis', lw=1.2, round_cap=False)
        cv.text(xx - 0.28, y_bot - 0.38, 0.56, 0.26, f'{tv}', size=12.5, color='ink', align='center', pad=0)
    cv.line(xc0, y_bot, xc0, y_bot + h_ax, color='axis', lw=1.3, round_cap=False)
    cv.line(xc0, y_bot, xc0 + w_ax_c, y_bot, color='axis', lw=1.3, round_cap=False)

    for i, (cnt, s_nt) in enumerate(zip(fz_counts, fz_strs)):
        yc_row = y_bot + h_ax - (i + 0.5) * pitch
        bh = 0.24
        if cnt > 0:
            bw = cnt / xmax_c * w_ax_c
            col_bar = 'red' if i == 0 else ('amber' if i in (1, 2) else ('purple' if i == 5 else 'gray_dark'))
            cv.box(xc0, yc_row - bh / 2, bw, bh, fill=col_bar, line=None, radius=0, pad=0)
        line_top(cv, 10.02, yc_row + 0.12, 2.24, s_nt, size=12.5, bold=(i in (0, 3, 6)), color=('red_dark' if i == 0 else 'ink'), align='left')
    line_top(cv, 10.02, y_bot + h_ax + 0.34, 2.24, 'n / N cases', size=12.5, bold=True, color='muted', align='left')

    # X-axis titles below a, b, c (y_top ~ 6.98, bottom ~ 6.72)
    line_top(cv, 2.36, 6.98, 2.02, 'Peak MAE (% AC)', size=13.0, bold=True, color='axis', align='center')
    line_top(cv, 4.96, 6.98, 2.00, 'Day nRMSE (%)', size=13.0, bold=True, color='axis', align='center')
    line_top(cv, xc0, 6.98, w_ax_c, 'False-zero count (denominator N labelled)', size=13.0, bold=True, color='axis', align='center', min_size=12.0)

    # Star legend note on left at y ~ 6.78
    star_poly(cv, 0.38, 6.80, 0.08, fill='gold', line='amber_dark', lw=0.8)
    line_top(cv, 0.52, 6.93, 1.80, 'Lowest error row', size=12.0, color='muted')

    # ---------------- Panel d: twin histograms across 1,033 false zeros ----------------
    phead(cv, 0.22, 6.46, 'd', 'Mechanism of 1,033 false zeros: signed correction flips positive mixtures below zero', size=17.0, accent='red', max_w=12.0)
    fz = D['fz']
    mm = fz['min_mix']
    rm = fz['raw_max']
    assert len(mm) == 1033 and all(v > 0 for v in mm) and all(v < 0 for v in rm)

    # Left histogram: min mixture
    b_mm = fz['bins_mm']
    h_mm = fz['hist_mm']
    ymax_mm = math.ceil(max(h_mm) / 40.0) * 40.0
    pl = PlotBox(cv, 1.12, 4.24, 4.34, 1.42, (0.0, 0.056), (0.0, ymax_mm),
                 xticks=[0.0, 0.02, 0.04], yticks=[0, int(ymax_mm / 2), int(ymax_mm)],
                 xlabel='Minimum daylight mixture μ', ylabel='Cases',
                 tick_size=12.0, label_size=12.5, xfmt=lambda v: f'{v:.2f}', yfmt=lambda v: f'{int(v)}')
    pl.frame()
    for k, cnt in enumerate(h_mm):
        x0b, x1b = pl.X(b_mm[k]), pl.X(b_mm[k + 1])
        if cnt > 0:
            cv.box(x0b, pl.y, x1b - x0b, pl.Y(cnt) - pl.y, fill='blue_mid', line='blue', lw=0.8, radius=0, pad=0)
    pl.vline(0.0, color='ink', lw=2.2, dash=1)
    pl.vline(0.05, color='red', lw=1.3, dash=3)
    pl.vline(fz['mm_mean'], color='teal_dark', lw=1.8, dash=2)
    pl.labels(xlab_dy=0.0)
    line_top(cv, 1.12, 5.98, 4.34, f"All 1,033 values > 0 (mean {fz['mm_mean']:.4f})", size=14.0, bold=True, color='blue_dark', align='center')
    line_top(cv, pl.X(0.05) - 0.96, pl.Y(ymax_mm * 0.95), 0.86, '5% line', size=12.0, color='red_dark', align='right')

    # Right histogram: max raw prediction
    b_rm = fz['bins_rm']
    h_rm = fz['hist_rm']
    ymax_rm = math.ceil(max(h_rm) / 40.0) * 40.0
    pr = PlotBox(cv, 8.00, 4.24, 4.36, 1.42, (-0.18, 0.0), (0.0, ymax_rm),
                 xticks=[-0.16, -0.08, 0.0], yticks=[0, int(ymax_rm / 2), int(ymax_rm)],
                 xlabel='Maximum raw pre-clipping prediction μ+δ', ylabel='',
                 tick_size=12.0, label_size=12.5, xfmt=lambda v: f'{v:.2f}', yfmt=lambda v: f'{int(v)}')
    pr.frame()
    for k, cnt in enumerate(h_rm):
        x0b, x1b = pr.X(b_rm[k]), pr.X(b_rm[k + 1])
        if cnt > 0:
            cv.box(x0b, pr.y, x1b - x0b, pr.Y(cnt) - pr.y, fill='red_mid', line='red', lw=0.8, radius=0, pad=0)
    pr.vline(0.0, color='ink', lw=2.2, dash=1)
    pr.labels(xlab_dy=0.0)
    line_top(cv, 8.00, 5.98, 4.36, f"All 1,033 values < 0 (mean {fz['rm_mean']:.4f})", size=14.0, bold=True, color='red_dark', align='center')

    # Central bridge mechanism card between histograms (x = 5.64..7.50)
    tbox(cv, 5.64, 3.92, 1.88, 2.06, None, fill='red_fill', line='red_mid', lw=1.2, radius=0.10)
    line_top(cv, 5.70, 5.88, 1.76, 'Daylight step', size=12.5, bold=True, color='red_dark', align='center')
    fbox(cv, 5.68, 5.36, 1.80, 0.34, 'μ > 0', size=17, color='blue_dark')
    cv.arrow([(6.58, 5.32), (6.58, 5.04)], color='red_dark', lw=1.8, head=11)
    fbox(cv, 5.66, 4.64, 1.84, 0.34, 'μ + δ < 0', size=16, color='red_dark')
    tbox(cv, 5.80, 4.02, 1.56, 0.46, None, fill='white', line='red', lw=1.3, radius=0.10)
    fbox(cv, 5.82, 4.06, 1.52, 0.38, 'ŷ = 0', size=19, color='red_dark', bold=True)

    # Bottom strip of d: concise mechanism statement (between xlabel bottom ~3.41 and e header top 3.26 -> put inside d header or above e)
    # Keep clean gap: e header at y_top = 3.28

    # ---------------- Panel e: label-screening funnel & low-peak recovery ----------------
    phead(cv, 0.22, 3.28, 'e', 'Label-screening audit and low-peak label counts', size=17.0, accent='teal', max_w=12.0)
    la = D['label_audit']

    # Left half: branching tree from 8,039 night-flagged positions
    tbox(cv, 0.26, 2.30, 5.84, 0.56, None, fill='gray_fill', line='gray_dark', lw=1.2, radius=0.08)
    line_top(cv, 0.34, 2.80, 5.68, f"Night-flagged zero positions:  {la['positions_zeroed_by_night_flag']:,}", size=14.5, bold=True, color='ink', align='center')

    # Split tree with clean arrow shafts >= 0.20 in
    cv.line(3.18, 2.30, 3.18, 2.20, color='axis', lw=1.6, round_cap=False)
    cv.line(1.80, 2.20, 3.18, 2.20, color='teal_dark', lw=1.6, round_cap=False)
    cv.line(3.18, 2.20, 4.78, 2.20, color='amber_dark', lw=1.6, round_cap=False)
    cv.arrow([(1.80, 2.20), (1.80, 1.96)], color='teal_dark', lw=1.8, head=11)
    cv.arrow([(4.78, 2.20), (4.78, 1.96)], color='amber_dark', lw=1.8, head=11)

    tbox(cv, 0.30, 1.08, 3.00, 0.86, None, fill='teal_fill', line='teal', lw=1.3, radius=0.08)
    line_top(cv, 0.36, 1.88, 2.88, 'Restored by label screen', size=13.5, bold=True, color='teal_dark', align='center')
    cv.text(0.36, 1.14, 2.88, 0.42, f"{la['screen_retained_total']:,}", size=22, bold=True, color='teal_dark', font=FONT_A, align='center', pad=0)

    tbox(cv, 3.48, 1.08, 2.62, 0.86, None, fill='amber_fill', line='amber', lw=1.3, radius=0.08)
    line_top(cv, 3.52, 1.88, 2.54, 'Only in broad sensitivity', size=12.5, bold=True, color='amber_dark', align='center', min_size=11.5)
    cv.text(3.52, 1.14, 2.54, 0.42, f"{la['remaining_broad_sensitivity']:,}", size=22, bold=True, color='amber_dark', font=FONT_A, align='center', pad=0)

    line_top(cv, 0.26, 0.99, 5.84,
             f"{la['retained_in_69_windows']:,} (in 69 windows) + {la['retained_outside_69_windows']:,} (outside) = {la['screen_retained_total']:,}",
             size=13.0, bold=True, color='teal_dark', align='center', min_size=12.0)
    line_top(cv, 0.26, 0.68, 5.84,
             f"Erased-maximum windows: {la['erased_max_windows']} of {la['train_windows_total']:,} fitting origins",
             size=12.5, color='muted', align='center', min_size=12.0)
    line_top(cv, 0.26, 0.39, 5.84,
             f"Check: {la['screen_retained_total']:,} + {la['remaining_broad_sensitivity']:,} = {la['positions_zeroed_by_night_flag']:,}",
             size=12.5, color='muted', align='center', min_size=12.0)

    # Right half: low-peak target counts Original vs Restored
    tbox(cv, 6.40, 0.18, 5.98, 2.70, None, fill='white', line='teal', lw=1.1, radius=0.10)
    line_top(cv, 6.52, 2.80, 5.74, f"Low-peak targets among {la['cases_at_risk']:,} positive cases", size=14.5, bold=True, color='ink', align='center')

    xa_e, w_ax_e, vmax_e = 8.46, 2.48, 2500.0
    groups_e = [
        ('Peaks below 5%\nof AC capacity', la['low5_orig'], la['low5_restored'], 2.12),
        ('Peaks below 10%\nof AC capacity', la['low10_orig'], la['low10_restored'], 1.16),
    ]
    cv.line(xa_e, 0.88, xa_e, 2.54, color='axis', lw=1.4, round_cap=False)
    for title_g, vo, vr, cy_g in groups_e:
        multiline(cv, 6.50, cy_g + 0.24, 1.86, title_g, size=13.0, bold=True, color='ink', align='left', wrap=False, line_h=0.21)
        # Original bar at cy_g + 0.16
        yco, ycr = cy_g + 0.16, cy_g - 0.16
        hbar(cv, xa_e, yco, vo, vmax_e, w_ax_e, 0.23, 'red')
        line_top(cv, xa_e + (vo / vmax_e) * w_ax_e + 0.07, yco + 0.12, 0.80, f'{vo:,}', size=13.0, bold=True, color='red_dark')
        hbar(cv, xa_e, ycr, vr, vmax_e, w_ax_e, 0.23, 'teal')
        line_top(cv, xa_e + (vr / vmax_e) * w_ax_e + 0.08, ycr + 0.12, 0.80, f'{vr:,}', size=13.0, bold=True, color='teal_dark')

    legend_row(cv, [('Original labels', 'red', 'patch', 1), ('All screened restored', 'teal', 'patch', 1)],
               x=6.70, y=0.42, size=13.0, gap=0.45, line_w=0.28)


# =====================================================================
# FIGURE 16 — 32 Australian plants paired deltas (W=12.6, H=7.6)
# =====================================================================
def build_fig16(cv, D, T):
    fp = D['fac_plants']
    old_v = fp['PG8_old']['peak_pct']
    rest_v = fp['PG8_quality']['peak_pct']
    pers_v = D['pers_au']['peak_pct']
    caps = fp['PG8_old']['capacity_kw']
    assert len(old_v) == 32 and all(caps[i] <= caps[i + 1] for i in range(31))
    assert abs(float(np.mean(old_v)) - 63.3522) < 1e-3
    assert abs(float(np.mean(rest_v)) - 18.2386) < 1e-3

    d_rest_orig = D['delta_orig_to_rest']
    d_rest_pers = D['delta_rest_to_pers']
    assert len(d_rest_orig) == 32 and len(d_rest_pers) == 32
    n_improve = sum(1 for d in d_rest_orig if d < 0)
    n_pers_lower = sum(1 for d in d_rest_pers if d > 0)
    assert n_improve == 32 and n_pers_lower == 30

    # ---------------- Panel a: 32 paired plants ordered by AC capacity ----------------
    phead(cv, 0.22, 7.52, 'a', 'All 32 Australian plants ordered by AC capacity', size=17.0, accent='blue', max_w=7.2)
    ymax_a = math.ceil((max(old_v) * 1.18) / 10.0) * 10.0
    yticks_a = [t for t in range(0, int(ymax_a) + 1, 20) if t <= ymax_a * 0.84]
    pa = PlotBox(cv, 1.08, 1.42, 6.12, 5.10, (0.0, 33.0), (0.0, ymax_a),
                 xticks=[1, 8, 16, 24, 32], yticks=yticks_a,
                 xlabel='Plant rank by AC capacity (lowest to highest)', ylabel='Peak MAE (% of AC)',
                 tick_size=13.0, label_size=14.0, yfmt=lambda v: f'{int(v)}')
    pa.frame()

    m_old = float(np.mean(old_v))
    m_rest = float(np.mean(rest_v))
    m_pers = float(np.mean(pers_v))

    pa.hline(m_old, color='red_mid', lw=1.4, dash=3)
    pa.hline(m_rest, color='teal_mid', lw=1.6, dash=3)
    pa.hline(m_pers, color='amber_dark', lw=1.6, dash=2)

    for i in range(32):
        xv = i + 1
        cx = pa.X(xv)
        cv.line(cx, pa.Y(old_v[i]), cx, pa.Y(rest_v[i]), color='blue_mid', lw=1.4, dash=1, round_cap=False)
    for i in range(32):
        xv = i + 1
        cx = pa.X(xv)
        cv.circle(cx, pa.Y(old_v[i]), 0.054, fill='white', line='red', lw=1.5)
        cv.marker(cx, pa.Y(rest_v[i]), r=0.058, kind='diamond', fill='teal', line='white', lw=0.8)

    # Two clean legend rows between header bottom (~7.20) and plot top (6.52)
    cv.circle(1.20, 7.03, 0.058, fill='white', line='red', lw=1.5)
    line_top(cv, 1.32, 7.15, 1.36, 'PG-8 original', size=12.5, bold=True, color='ink')
    cv.marker(2.86, 7.03, r=0.062, kind='diamond', fill='teal', line='white', lw=0.8)
    line_top(cv, 2.98, 7.15, 1.36, 'PG-8 restored', size=12.5, bold=True, color='ink')
    line_top(cv, 4.42, 7.15, 2.78, 'Connectors link paired fits per plant', size=12.0, color='muted', align='right')

    # Row 2: three dashed reference lines with exact measured widths
    lx_cur = 1.12
    for lbl, col, dsh in [(f'Orig. mean {m_old:.2f}%', 'red', 3), (f'Rest. mean {m_rest:.2f}%', 'teal', 3), (f'Pers. mean {m_pers:.2f}%', 'amber_dark', 2)]:
        cv.line(lx_cur, 6.71, lx_cur + 0.28, 6.71, color=col, lw=1.6, dash=dsh)
        line_top(cv, lx_cur + 0.34, 6.82, 1.60, lbl, size=12.0, color='ink')
        lx_cur += 0.34 + cv.measure(lbl, 12.0, font='Arial') + 0.28

    tbox(cv, pa.X(1.0) - 0.18, pa.Y(ymax_a * 0.97) - 0.30, 2.08, 0.32, f"{min(caps)/1000.0:.1f} MW (lowest cap.)",
         fill='white', line='gray_mid', lw=0.9, radius=0.06, size=12.0, bold=True, color='muted', pad=0.02, min_size=11.0)
    tbox(cv, pa.X(33.0) - 1.90, pa.Y(ymax_a * 0.97) - 0.30, 2.08, 0.32, f"{max(caps)/1000.0:.1f} MW (highest cap.)",
         fill='white', line='gray_mid', lw=0.9, radius=0.06, size=12.0, bold=True, color='muted', pad=0.02, min_size=11.0)
    pa.labels(xlab_dy=0.0)

    # ---------------- Panel b (top-right): per-plant delta restored minus original ----------------
    phead(cv, 7.52, 7.52, 'b', 'Δ Peak MAE (restored − original)', size=16.5, accent='teal', max_w=4.86)
    line_top(cv, 8.28, 7.14, 4.08, f"32/32 plants negative · mean {float(np.mean(d_rest_orig)):.2f} pp",
             size=13.0, bold=True, color='red_dark', align='left', min_size=12.0)
    pb = PlotBox(cv, 8.28, 4.30, 3.94, 2.48, (0.0, 33.0), (-72.0, 4.0),
                 xticks=[1, 8, 16, 24, 32], yticks=[-60, -40, -20, 0],
                 xlabel='', ylabel='Δ (pp)', tick_size=12.5, label_size=13.0,
                 yfmt=lambda v: f'{int(v)}')
    pb.frame()
    pb.hline(0, color='axis', lw=1.4, dash=1)
    mean_d1 = float(np.mean(d_rest_orig))
    for i, dv in enumerate(d_rest_orig):
        xv = i + 1
        x1 = pb.X(xv - 0.34)
        x2 = pb.X(xv + 0.34)
        y0, y1 = pb.Y(0), pb.Y(dv)
        cv.box(x1, y1, max(0.01, x2 - x1), y0 - y1, fill='teal', line=None, radius=0, pad=0)
    pb.hline(mean_d1, color='red_dark', lw=1.8, dash=2)
    pb.labels(xlab_dy=0.0)
    line_top(cv, pb.x, pb.y - 0.52, pb.w, 'Plant rank by AC capacity', size=12.0, color='axis', align='center')

    # ---------------- Panel c (bottom-right): restored PG-8 minus persistence ----------------
    phead(cv, 7.52, 3.28, 'c', 'Restored PG-8 minus persistence', size=16.5, accent='amber', max_w=4.86)
    d2_min = min(min(d_rest_pers), -2.5)
    d2_max = max(max(d_rest_pers), 5.0)
    lo_c = math.floor(d2_min / 2.0) * 2.0 - 1.0
    hi_c = math.ceil(d2_max / 4.0) * 4.0 + 3.0
    pc = PlotBox(cv, 8.28, 1.08, 3.94, 1.62, (0.0, 33.0), (lo_c, hi_c),
                 xticks=[1, 8, 16, 24, 32], yticks=[t for t in [-2, 0, 5, 10] if lo_c + 0.3 < t < hi_c - 0.3],
                 xlabel='', ylabel='Δ (pp)', tick_size=12.0, label_size=13.0,
                 yfmt=lambda v: f'{int(v)}')
    pc.frame()
    pc.hline(0, color='ink', lw=1.6, dash=1)
    for i, dv in enumerate(d_rest_pers):
        xv = i + 1
        x1 = pc.X(xv - 0.34)
        x2 = pc.X(xv + 0.34)
        y0, y1 = pc.Y(0), pc.Y(dv)
        col = 'red' if dv > 0 else 'teal'
        ylo, yhi = min(y0, y1), max(y0, y1)
        cv.box(x1, ylo, max(0.01, x2 - x1), max(0.012, yhi - ylo), fill=col, line=None, radius=0, pad=0)
    mean_d2 = float(np.mean(d_rest_pers))
    pc.hline(mean_d2, color='red_dark', lw=1.6, dash=2)
    line_top(cv, pc.X(1.0), pc.Y(hi_c - 1.2), pc.X(32.0) - pc.X(1.0),
             f"Mean +{mean_d2:.2f} pp [6.06, 9.05]", size=12.0, bold=True, color='red_dark', align='center', min_size=11.0)
    pc.labels(xlab_dy=0.0)
    # Legend for positive vs negative bars in bottom margin
    cv.box(7.56, 0.18, 0.22, 0.18, fill='red', line=None, radius=0, pad=0)
    cv.text(7.84, 0.12, 2.40, 0.30, f'>0: pers. lower ({n_pers_lower}/32)', size=12.0, bold=True, color='red_dark', align='left', valign='middle', pad=0)
    cv.box(10.20, 0.18, 0.22, 0.18, fill='teal', line=None, radius=0, pad=0)
    cv.text(10.48, 0.12, 1.90, 0.30, f'<0: PG-8 lower ({32 - n_pers_lower})', size=12.0, bold=True, color='teal_dark', align='left', valign='middle', pad=0)
