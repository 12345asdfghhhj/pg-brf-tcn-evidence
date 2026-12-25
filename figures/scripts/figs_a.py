# -*- coding: utf-8 -*-
"""
figs_a.py - Batch A figures drawn natively in local Microsoft Visio:
  Fig 1: PG-BRF-TCN architecture framework
  Fig 2: Reference mixing, bounded correction and output projection
  Fig 3: Causal information availability and leakage control
  Fig 4: Brazilian cohorts, rolling development and external transfer
  GA:    Graphical Abstract
Font discipline: manuscript canvases are W = 12.6 in for a 6.30 in print width (2:1 scale),
so canvas 14.5 pt -> >= 7.25 pt on paper; headers 17-19 pt canvas.
"""
import math
from pathlib import Path
from visio_lib import PAL, PlotBox, legend_row
from fig_helpers import (
    tbox, badge, multiline, wrap_words, phead, card, prism, tensor_stack, circ_op,
    star_poly, icon_check, icon_cross, sun_icon, mini_spark, heatmap_tensor, colorbar_v,
    fit_size, fbox, line_top, FONT_A
)


def transpose(mat):
    return [list(r) for r in zip(*mat)]


def hatch_rect(cv, x, y, w, h, color='red_mid', step=0.12, lw=1.1):
    """Native diagonal hatch lines clipped to rectangle (x, y, w, h)."""
    d = -w + step
    while d < w:
        pts = []
        for xx in (0.0, w):
            yy = xx + d
            if 0 <= yy <= h:
                pts.append((x + xx, y + yy))
        for yy in (0.0, h):
            xx = yy - d
            if 0 <= xx <= w:
                p = (x + xx, y + yy)
                if p not in pts:
                    pts.append(p)
        if len(pts) >= 2:
            cv.line(pts[0][0], pts[0][1], pts[1][0], pts[1][1], color=color, lw=lw, dash=1)
        d += step


# =====================================================================
# FIGURE 1 — Architecture framework (W=12.6, H=10.9)
# =====================================================================
def build_fig01(cv, D, T):
    x0, f0, w0 = T['x'], T['f'], T['w']

    # Stage containers: y = 2.64 .. 10.82 (h = 8.18); header ribbons at y = 10.28..10.72
    cv.stage_box(0.18, 2.64, 2.80, 8.18, 'a', 'Inputs & scaling', accent='blue', fill='blue_fill', header_size=17)
    cv.stage_box(3.26, 2.64, 2.56, 8.18, 'b', 'Hourly TCN', accent='teal', fill='teal_fill', header_size=17)
    cv.stage_box(6.12, 2.64, 3.44, 8.18, 'c', 'Bank & shared decoder', accent='purple', fill='purple_fill', header_size=17)
    cv.stage_box(9.84, 2.64, 2.58, 8.18, 'd', 'Projection', accent='amber', fill='amber_fill', header_size=17)

    # ================= Col a (cards x = 0.28..2.88, w = 2.60) =================
    # 1) X card: y = 8.86..10.20
    tbox(cv, 0.28, 8.86, 2.60, 1.34, None, fill='white', line='blue', lw=1.2, radius=0.08)
    heatmap_tensor(cv, transpose(x0), 0.38, 9.02, 1.18, 1.04, per_col=True)
    line_top(cv, 1.64, 10.12, 1.18, 'History X', size=15.5, bold=True, color='blue_dark')
    line_top(cv, 1.64, 9.80, 1.18, '96 × 15', size=16, bold=True, color='ink')
    multiline(cv, 1.64, 9.48, 1.18, 'u−25h45m\nto u−2h', size=13.5, color='ink', wrap=False, line_h=0.21)

    # Scaling 2-line bar: y = 8.22..8.78 (parallel scaling of measured channels)
    tbox(cv, 0.28, 8.22, 2.60, 0.56, 'Scale: P/C, I/1000\n(T−20)/20, v/10',
         fill='blue_fill2', line=None, radius=0.08, size=14.5, bold=True, color='blue_dark', pad=0.04)

    # 2) F & W cards: y = 6.48..8.12
    tbox(cv, 0.28, 6.48, 1.24, 1.64, None, fill='white', line='teal', lw=1.2, radius=0.08)
    line_top(cv, 0.32, 8.07, 1.16, 'F (96 × 5)', size=14.5, bold=True, color='teal_dark', align='center')
    heatmap_tensor(cv, transpose(f0), 0.36, 7.20, 1.08, 0.46, per_col=True)
    line_top(cv, 0.32, 7.15, 1.16, 'Calendar & s', size=13.5, color='teal_dark', align='center')
    line_top(cv, 0.32, 6.88, 1.16, 'Deterministic', size=13, color='muted', align='center')

    tbox(cv, 1.64, 6.48, 1.24, 1.64, None, fill='white', line='blue', lw=1.2, radius=0.08)
    line_top(cv, 1.68, 8.07, 1.16, 'W (24 × 8)', size=14.5, bold=True, color='blue_dark', align='center')
    heatmap_tensor(cv, transpose(w0), 1.72, 7.12, 0.88, 0.54, vmin=0.0, vmax=800.0)
    colorbar_v(cv, 2.64, 7.12, 0.08, 0.54, 0.0, 800.0, show_labels=False)
    line_top(cv, 1.68, 7.07, 1.16, 'GFS 00Z run', size=13.5, bold=True, color='blue_dark', align='center')
    line_top(cv, 1.68, 6.81, 1.16, 'DSWRF W/m²', size=13, color='muted', align='center')

    # Arrows F/W down to a builder
    cv.arrow([(0.90, 6.48), (0.90, 6.30)], color='teal', lw=1.8, head=10)
    cv.arrow([(2.26, 6.48), (2.26, 6.30)], color='blue', lw=1.8, head=10)

    # 3) Index & a_h builder card: y = 4.78..6.30
    tbox(cv, 0.28, 4.78, 2.60, 1.52, None, fill='white', line='blue', lw=1.2, radius=0.08)
    line_top(cv, 0.36, 6.25, 2.44, 'Hourly vector a (28)', size=14.5, bold=True, color='blue_dark')
    fbox(cv, 0.32, 5.56, 2.52, 0.42, 'k_{h,g}=clip(q_{h,g}/max(\\bar{s}_h,0.10),0,1.6)', size=14.5, min_size=12.0)
    seg_cols = ['blue'] * 8 + ['purple'] * 8 + ['teal'] * 8 + ['amber'] * 4
    cw = 2.36 / 28.0
    for i, col in enumerate(seg_cols):
        cv.box(0.40 + i * cw + 0.004, 5.22, cw - 0.008, 0.28, fill=col, line=None, pad=0)
    line_top(cv, 0.34, 5.16, 2.48, '8 + 8 + 8 + 4 = 28 entries', size=14, bold=True, color='ink', align='center')

    # 4) History summary r card: y = 2.76..4.62 (NO arrow from a to r; r comes directly from X)
    tbox(cv, 0.28, 2.76, 2.60, 1.86, None, fill='white', line='blue', lw=1.2, radius=0.08)
    line_top(cv, 0.36, 4.56, 2.44, 'History r (16) from X', size=14.5, bold=True, color='blue_dark')
    fbox(cv, 0.32, 3.76, 2.52, 0.52, 'η = Π_{[0,1.6]}( \\frac{Σ x_i I_i + 0.96}{Σ I_i^2 + 1.2} )', size=13.5)
    fbox(cv, 0.32, 3.20, 2.52, 0.52, 'c = Π_{[0.08,1.4]}( \\frac{Σ x_i s_i + 0.6}{Σ s_i^2 + 1} )', size=13.5)
    line_top(cv, 0.34, 3.14, 2.48, '+ maxima, means, coverage', size=13, color='muted', align='center')

    # ================= Clean orthogonal Col a -> Col b wires =================
    # Left box in Col b = Weather obs (receives a_h); right box = State MLP (receives r)
    # a_h wire via x = 3.06 inside gap 2.98..3.26 -> left box left edge (3.36, 9.60)
    cv.arrow([(2.88, 5.50), (3.06, 5.50), (3.06, 9.60), (3.36, 9.60)], color='blue', lw=1.7, head=11)
    # r wire via x = 3.20 up to top corridor y = 10.22 -> over State MLP top at x = 5.14 -> down into top
    cv.arrow([(2.88, 3.70), (3.20, 3.70), (3.20, 10.21), (5.14, 10.21), (5.14, 10.03)],
             color='blue_dark', lw=1.4, dash=3, head=9)

    # ================= Col b (3.26..5.82, interior x 3.36..5.72) =================
    tbox(cv, 3.36, 9.14, 1.16, 0.92, 'Weather obs\nLinear(28, d)\n28 → d', fill='white', line='teal', lw=1.2, radius=0.08, size=14, bold=False, color='ink', pad=0.04, min_size=13)
    tbox(cv, 4.56, 9.14, 1.16, 0.92, 'State MLP\ng(r) from r\n16 → d → d', fill='white', line='teal', lw=1.2, radius=0.08, size=14, bold=False, color='ink', pad=0.04, min_size=13)

    circ_op(cv, 4.54, 8.68, 0.16, sym='+', fill='teal_fill', line='teal', size=18)
    cv.arrow([(3.94, 9.14), (3.94, 8.84), (4.40, 8.71)], color='teal_dark', lw=1.6, head=9)
    cv.arrow([(5.14, 9.14), (5.14, 8.84), (4.68, 8.71)], color='teal_dark', lw=1.6, head=9)
    fbox(cv, 4.68, 8.12, 1.00, 0.32, 'H^{(0)}', size=15, color='teal_dark', align='left')
    cv.arrow([(4.54, 8.52), (4.54, 8.38)], color='teal', lw=1.6, head=8) if False else None
    # Arrow from H0 down into Block 1 top (y = 7.98): route from merge bottom? Formula is label next to wire; draw wire from merge bottom left side
    # Draw H0 arrow along x = 4.54 from merge bottom (8.52) into Block 1 top (7.98), and place formula beside wire on right? Width 2.48 overlaps wire at 4.54.
    # Instead place H0 formula inside Block 1 header strip as label of input, and arrow cleanly on left x = 3.50 from merge left.
    # Simpler & standard: arrow from merge bottom to Block 1 top on x = 4.54, and H0 formula placed ABOVE Block 1 to LEFT? Keep clean vertical arrow at x=4.54 and put formula BELOW merge with white background so wire goes behind text cleanly:
    cv.box(3.62, 8.16, 1.84, 0.30, fill='teal_fill', line=None, radius=0.06, pad=0) if False else None

    # Cleanest convention: merge -> down arrow on x = 4.54 from 8.52 to 7.98; formula placed inside Block 1 as first line label (no wire overlap).
    cv.arrow([(4.54, 8.52), (4.54, 7.99)], color='teal', lw=1.8, head=11)

    # Residual block 1: y = 6.68..7.98 (formula label in top strip of card)
    tbox(cv, 3.36, 6.68, 2.36, 1.30, None, fill='white', line='teal', lw=1.3, radius=0.10)
    tbox(cv, 3.86, 7.64, 1.72, 0.30, 'Block 1: δ = 1', fill='teal_fill', line=None, radius=0.06, size=14, bold=True, color='teal_dark', pad=0.02)
    tbox(cv, 4.04, 6.98, 1.18, 0.48, 'Conv1D\nSiLU (k=3)', fill='teal_fill', line='teal', radius=0.06, size=13, bold=True, color='ink', pad=0.03)
    cv.arrow([(4.63, 6.98), (4.63, 6.95)], color='teal_dark', lw=1.5, head=6)
    circ_op(cv, 4.63, 6.83, 0.11, sym='+', fill='teal', line='teal_dark', color='white', size=13, lw=1.0)
    cv.arrow([(4.63, 7.54), (3.58, 7.54), (3.58, 6.83), (4.51, 6.83)], color='teal', lw=1.4, dash=3, head=8)
    cv.arrow([(4.63, 6.68), (4.63, 6.36)], color='teal', lw=1.8, head=10)
    line_top(cv, 4.73, 6.64, 0.9, 'H1', size=13.5, bold=True, color='teal_dark')

    # Residual block 2: y = 5.06..6.36
    tbox(cv, 3.36, 5.06, 2.36, 1.30, None, fill='white', line='teal', lw=1.3, radius=0.10)
    tbox(cv, 3.86, 6.02, 1.72, 0.30, 'Block 2: δ = 3', fill='teal_fill', line=None, radius=0.06, size=14, bold=True, color='teal_dark', pad=0.02)
    tbox(cv, 4.04, 5.36, 1.18, 0.48, 'Conv1D\nSiLU (k=3)', fill='teal_fill', line='teal', radius=0.06, size=13, bold=True, color='ink', pad=0.03)
    cv.arrow([(4.63, 5.36), (4.63, 5.33)], color='teal_dark', lw=1.5, head=6)
    circ_op(cv, 4.63, 5.21, 0.11, sym='+', fill='teal', line='teal_dark', color='white', size=13, lw=1.0)
    cv.arrow([(4.63, 5.92), (3.58, 5.92), (3.58, 5.21), (4.51, 5.21)], color='teal', lw=1.4, dash=3, head=8)
    cv.arrow([(4.63, 5.06), (4.63, 4.84)], color='teal', lw=1.8, head=11)

    # Output Z + RF visual: y = 2.76..4.82
    tbox(cv, 3.36, 2.76, 2.36, 2.06, None, fill='white', line='teal', lw=1.2, radius=0.08)
    line_top(cv, 3.44, 4.76, 2.20, 'Encoded hourly states', size=14.5, bold=True, color='teal_dark', align='center')
    fbox(cv, 3.44, 4.12, 2.20, 0.36, 'Z = H^{(2)}  (24 × d)', size=14.5, color='teal_dark')
    tensor_stack(cv, 3.48, 3.38, 0.78, 0.56, n=4, dx=0.06, dy=0.05, depth=0.05,
                 palette=('teal_fill', 'teal_mid', 'sage_fill', 'teal'))
    multiline(cv, 4.60, 4.02, 1.04, '24 slots\nper forecast', size=13.5, color='ink', wrap=False, line_h=0.21)
    line_top(cv, 3.44, 3.26, 2.20, 'Receptive field: 9 hours', size=14, bold=True, color='teal_dark', align='center')
    for i in range(9):
        col = 'teal_dark' if i == 4 else 'teal'
        cv.box(3.50 + i * 0.235, 2.84, 0.205, 0.22, fill=col, line='white', lw=0.8, pad=0)

    # Z output arrow from Z card right border (5.72, 3.80) -> clean vertical corridor x=5.97 -> flow box left edge (6.34, 9.19)
    cv.arrow([(5.72, 3.80), (5.97, 3.80), (5.97, 9.19), (6.34, 9.19)], color='teal', lw=1.8, head=11)

    # ================= Col c (6.12..9.56, interior 6.24..9.44) =================
    # Mixing box: y = 7.82..10.20
    tbox(cv, 6.24, 7.82, 3.20, 2.38, None, fill='white', line='purple', lw=1.2, radius=0.08)
    line_top(cv, 6.34, 10.15, 3.00, '24-way weather bank mixing', size=14.5, bold=True, color='purple_dark')
    tbox(cv, 6.34, 8.66, 1.00, 1.12, 'Linear\nd → 24\nsoftmax', fill='purple_fill', line='purple', lw=1.2, radius=0.08, size=14.5, bold=True, color='purple_dark', pad=0.03)

    bank_rows = [('k_h', 'blue', 9.42), ('k_{h-1}', 'purple', 9.06), ('k_{h+1}', 'teal', 8.70)]
    for lbl, col, yy in bank_rows:
        cv.formula(7.90, yy + 0.02, lbl, size=14, color='ink', align='right')
        for g in range(8):
            cv.box(8.00 + g * 0.17, yy, 0.158, 0.28, fill=col, line='white', lw=0.6, pad=0)

    cv.arrow([(6.84, 8.66), (6.84, 8.56)], color='purple', lw=1.5, head=9)
    cv.arrow([(8.68, 8.70), (8.68, 8.56)], color='purple', lw=1.5, head=9)
    fbox(cv, 6.28, 8.16, 3.12, 0.36, 'k_h^* = α_h^T B_h', size=16, color='purple_dark')
    line_top(cv, 6.28, 8.10, 3.12, 'Repeat ×4 to 96 quarter-hours', size=13.5, color='muted', align='center')

    # Candidate powers B: y = 5.86..7.70
    tbox(cv, 6.24, 5.86, 3.20, 1.84, None, fill='white', line='purple', lw=1.2, radius=0.08)
    line_top(cv, 6.32, 7.65, 3.04, 'Candidate powers B (3 per slot)', size=14.5, bold=True, color='purple_dark')
    tbox(cv, 6.32, 7.00, 3.04, 0.38, None, fill='blue_fill', line='blue', lw=1.0, radius=0.07)
    cv.formula(6.44, 7.08, 's_j k_h^* η', size=15, color='blue_dark', align='left')
    cv.text(8.05, 7.05, 1.24, 0.26, 'Irradiance', size=14, bold=True, color='blue_dark', align='right', pad=0)

    tbox(cv, 6.32, 6.52, 3.04, 0.38, None, fill='teal_fill', line='teal', lw=1.0, radius=0.07)
    cv.formula(6.44, 6.60, 's_j c', size=15, color='teal_dark', align='left')
    cv.text(8.05, 6.57, 1.24, 0.26, 'Geometry', size=14, bold=True, color='teal_dark', align='right', pad=0)

    tbox(cv, 6.32, 6.04, 3.04, 0.38, None, fill='amber_fill', line='amber', lw=1.0, radius=0.07)
    cv.formula(6.44, 6.12, 'l_j  *', size=15, color='amber_dark', align='left')
    cv.text(8.05, 6.09, 1.24, 0.26, 'Lag ref *', size=14, bold=True, color='amber_dark', align='right', pad=0)
    line_top(cv, 6.32, 5.99, 3.04, '* l = s·c when lag missing (89–95)', size=13, color='red_dark', align='center') if False else None
    # B card bottom 5.86: row3 bottom is 6.04 -> 0.18 gap clean, no extra note needed (in Key & caption)

    # Concat strip: y = 5.14..5.70
    cv.arrow([(7.84, 5.86), (7.84, 5.71)], color='purple', lw=1.7, head=10)
    tbox(cv, 6.24, 5.14, 3.20, 0.56, 'Concat [z, f, p, B]\nd + 5 + 6 + 3 = d + 14', fill='white', line='gray_line', lw=1.1, radius=0.08,
         size=14, bold=True, color='ink', pad=0.03, min_size=13.5)

    cv.arrow([(7.84, 5.14), (7.84, 5.03)], color='purple', lw=1.7, head=10)

    # Shared decoder container: y = 2.76..5.02
    tbox(cv, 6.24, 2.76, 3.20, 2.26, None, fill='white', line='purple', lw=1.3, radius=0.08)
    line_top(cv, 6.34, 4.97, 1.80, 'Shared decoder', size=15, bold=True, color='purple_dark')
    tbox(cv, 8.18, 4.68, 1.18, 0.30, 'Zero-init last', fill='gold_fill', line='gold', radius=0.13, size=12.5, bold=True, color='amber_dark', pad=0.03)

    heights = [0.54, 0.33, 0.33, 0.22]
    xs_p = [6.50, 7.22, 7.90, 8.58]
    for i, (xx, hh) in enumerate(zip(xs_p, heights)):
        prism(cv, xx, 3.64, 0.42, hh, depth=0.08, fill='purple_fill', side='purple_mid', top='white', line='purple', lw=1.1)
        line_top(cv, xx - 0.12, 4.48, 0.66, ['d+14', 'd', 'd', '4'][i], size=13.5, bold=True, color='purple_dark', align='center')
    line_top(cv, 6.30, 3.36, 3.08, 'Layer widths [d+14, d, d, 4]', size=14.5, bold=True, color='ink', align='center')
    line_top(cv, 6.30, 3.08, 3.08, 'PG-8 [22,8,8,4] | PG-40 [54,40,40,4]', size=13.0, bold=True, color='purple_dark', align='center', min_size=12.0)
    # Zero-init meaning tiny note above bottom? Keep 2 lines above bottom 2.76 (3.08 - 0.23 = 2.85 > 2.76 ✓).

    # Output split arrows to Col d: v and e
    cv.arrow([(9.44, 4.30), (9.66, 4.30), (9.66, 9.56), (9.98, 9.56)], color='blue', lw=1.8, head=11)
    # Small circle 'v' label on vertical blue wire inside 0.28 gap? Gap 9.56..9.84 width 0.28; put v at x=9.66 with radius 0.11
    cv.circle(9.66, 6.55, 0.12, fill='blue', line=None)
    cv.text(9.54, 6.44, 0.24, 0.22, 'v', size=13, bold=True, color='white', align='center', valign='middle', pad=0)
    cv.arrow([(9.44, 3.70), (9.80, 3.70), (9.80, 8.14), (9.98, 8.14)], color='amber', lw=1.8, head=11)
    cv.circle(9.80, 5.30, 0.12, fill='amber', line=None)
    cv.text(9.68, 5.19, 0.24, 0.22, 'e', size=13, bold=True, color='white', align='center', valign='middle', pad=0)

    # ================= Col d (9.84..12.42, interior 9.96..12.32) =================
    # Convex mixture card: y = 9.02..10.20
    tbox(cv, 9.96, 9.02, 2.36, 1.18, None, fill='white', line='blue', lw=1.2, radius=0.08)
    line_top(cv, 10.04, 10.14, 2.20, 'Convex mixture μ', size=14.5, bold=True, color='blue_dark')
    fbox(cv, 10.00, 9.44, 2.28, 0.40, 'μ_j = softmax(v)^T B_j', size=15, color='blue_dark')
    fbox(cv, 10.02, 9.06, 2.24, 0.32, 'min(B) ≤ μ ≤ max(B)', size=13.5, color='muted')

    # Bounded correction card: y = 7.36..8.86
    tbox(cv, 9.96, 7.36, 2.36, 1.50, None, fill='white', line='amber', lw=1.2, radius=0.08)
    line_top(cv, 10.04, 8.80, 2.20, 'Bounded correction', size=14.5, bold=True, color='amber_dark')
    fbox(cv, 10.00, 7.90, 2.28, 0.58, 'δ_j=0.65\\sqrt{max(s_j,10^{-6})}tanh(e_j)', size=12.5, color='amber_dark', min_size=11.5)
    multiline(cv, 10.02, 7.82, 2.24, 'Narrow at low sun,\nwider at solar noon', size=13, color='muted', align='center', wrap=False, line_h=0.20)

    # Sum node: mu via left inner margin x = 9.905 (between container 9.84 and cards 9.96), delta straight down
    cv.poly([(9.96, 9.40), (9.90, 9.40), (9.90, 7.02), (10.96, 7.02)], fill=None, line_color='blue', lw=1.5, dash=1, closed=False)
    cv.line(10.96, 7.02, 11.01, 7.02, color='blue', lw=1.5, dash=1, arrow_end=8, arrow_size=1)
    cv.arrow([(11.14, 7.36), (11.14, 7.17)], color='amber', lw=1.7, head=9)
    circ_op(cv, 11.14, 7.02, 0.13, sym='+', fill='amber_fill', line='amber_dark', color='amber_dark', size=15)
    cv.arrow([(11.14, 6.89), (11.14, 6.65)], color='red', lw=1.6, head=9)
    fbox(cv, 11.28, 6.68, 1.04, 0.26, 'μ_j + δ_j', size=13.5, color='ink', align='left')

    # Projection card: y = 4.48..6.64
    tbox(cv, 9.96, 4.48, 2.36, 2.16, None, fill='white', line='red', lw=1.2, radius=0.08)
    line_top(cv, 10.04, 6.58, 2.20, 'Physical projection', size=14.5, bold=True, color='red_dark')
    tbox(cv, 10.06, 5.76, 2.16, 0.50, None, fill='gray_fill', line='gray_line', lw=1.0, radius=0.07)
    fbox(cv, 10.10, 5.80, 2.08, 0.42, 's_j ≤ 0  →  \\hat{y}_j = 0', size=15, color='ink')
    tbox(cv, 10.06, 4.56, 2.16, 1.10, None, fill='amber_fill', line='amber_mid', lw=1.0, radius=0.07)
    fbox(cv, 10.12, 5.28, 1.40, 0.32, 's_j > 0:', size=14, color='amber_dark', align='left')
    fbox(cv, 10.10, 4.62, 2.08, 0.62, '\\hat{y}_j = Π_{[0,1.05]}(μ_j + δ_j)', size=14.5, color='ink')

    cv.arrow([(11.14, 4.48), (11.14, 4.29)], color='red', lw=1.8, head=11)

    # Output card: y = 2.76..4.28
    tbox(cv, 9.96, 2.76, 2.36, 1.52, None, fill='teal_fill', line='teal', lw=1.6, radius=0.10)
    line_top(cv, 10.02, 4.22, 2.24, '96-point forecast', size=15, bold=True, color='teal_dark', align='center')
    fbox(cv, 10.00, 3.42, 2.28, 0.48, '\\hat{P} = C_s · \\hat{y}  (kW)', size=15.5, color='teal_dark')
    line_top(cv, 10.02, 3.34, 2.24, 'u to u + 23 h 45 min', size=13.5, color='ink', align='center')

    # ================= Bottom strip: y = 0.14..2.42 (h = 2.28) =================
    # Card 1: Parameters & MACs — chain below ty
    ty = card(cv, 0.18, 0.14, 3.88, 2.28, title='Parameter and MAC budget',
              accent='teal', fill='white', title_size=15.5, pad=0.13)
    fbox(cv, 0.38, ty - 0.36, 3.50, 0.34, 'Params = 9d^2 + 93d + 28', size=15.5, color='teal_dark', align='left')
    fbox(cv, 0.38, ty - 0.76, 3.50, 0.34, 'MACs = 337d^2 + 2,992d', size=15.5, color='teal_dark', align='left')
    for i, (lbl, pv, mac_s, col) in enumerate([('PG-8', 1348, '45,504 MACs', 'teal'), ('PG-40', 18148, '658,880 MACs', 'blue')]):
        yy_top = ty - 0.96 - i * 0.34
        line_top(cv, 0.38, yy_top, 0.72, lbl, size=13.5, bold=True, color=col)
        bw = 0.78 * pv / 18148.0
        cv.box(1.12, yy_top - 0.23, max(bw, 0.05), 0.18, fill=col, line=None, pad=0)
        line_top(cv, 1.96, yy_top, 0.78, f'{pv:,}', size=13.5, bold=True, color='ink')
        line_top(cv, 2.76, yy_top, 1.18, mac_s, size=13, color='muted')

    # Card 2: Loss — chain below ty
    ty = card(cv, 4.22, 0.14, 4.90, 2.28, title='Composite training objective',
              accent='purple', fill='white', title_size=15.5, pad=0.13)
    fbox(cv, 4.34, ty - 0.58, 4.66, 0.54, 'L = \\frac{Σ w_j(\\hat{y}_j − y_j)^2}{Σ w_j} + 0.10 \\bar{H}_{0.12}(Δ\\hat{y} − Δy)', size=15)
    fbox(cv, 4.34, ty - 1.16, 4.66, 0.54, '+ 0.17 [ 0.4 \\bar{H}_{0.16}(P(\\hat{y}) − P(y)) + 0.6 \\bar{H}_{0.16}(Q_4(\\hat{y}) − Q_4(y)) ]', size=14.5)
    fbox(cv, 4.36, 0.20, 4.62, 0.34, 'w = 0.05 + m,  m = 1[s > 0.05];  H_β: smooth L1', size=13.5, color='muted')

    # Card 3: Legend & notes
    ty = card(cv, 9.30, 0.14, 3.12, 2.28, title='Key and notes',
              accent='gray_dark', fill='white', title_size=15.5, pad=0.13)
    keys_sw = [('Irradiance', 'blue', 'blue_fill'), ('Geometry', 'teal', 'teal_fill'),
               ('Prior-day lag', 'amber', 'amber_fill'), ('Learned mix', 'purple', 'purple_fill')]
    for i, (lbl, lc, fc) in enumerate(keys_sw):
        cx = 9.44 + (i % 2) * 1.46
        cy_top = ty - 0.06 - (i // 2) * 0.32
        cv.box(cx, cy_top - 0.24, 0.24, 0.19, fill=fc, line=lc, lw=1.2, radius=0.03, pad=0)
        line_top(cv, cx + 0.29, cy_top - 0.01, 1.12, lbl, size=13, color='ink')
    line_top(cv, 9.44, 1.22, 2.86, '* Lag fallback (89–95); φ = SiLU', size=13, color='ink')
    line_top(cv, 9.44, 0.88, 2.86, 'Π = clip · nodes schematic', size=13, color='muted')
    line_top(cv, 9.44, 0.54, 2.86, 'P: max · Q4: top-4 mean', size=13, color='muted')


# =====================================================================
# FIGURE 2 — Reference curves, weights and bounded projection (H = 8.9)
# =====================================================================
def build_fig02(cv, D, T):
    ex = D['example']
    s = D['example_summary']
    cap = s['cap_kw']
    slots = ex['slot']
    n = len(slots)
    meas_kw = [v * cap for v in ex['measured']]
    pow_kw = [v * cap for v in ex['power']]
    mix_kw = [v * cap for v in ex['mix']]
    irr_kw = [v * cap for v in ex['irr']]
    geo_kw = [v * cap for v in ex['geo']]
    lag_kw = [v * cap for v in ex['lag']]
    sol = ex['solar']

    # Panel a: trace (xlabel bottom = 4.10 - 0.83 = 3.27)
    phead(cv, 0.22, 8.86, 'a', 'Archived forecast and references (origin 42000, C = 2.5 MW)', size=18, accent='blue', max_w=7.5)
    ax = PlotBox(cv, 1.28, 4.10, 6.76, 3.56, (0, 95), (0, 2850),
                 xticks=[0, 12, 24, 36, 48, 60, 72, 84, 95],
                 yticks=[0, 500, 1000, 1500, 2000, 2500],
                 xlabel='Quarter-hour slot from issue u (slot 0 = 12:00 UTC)',
                 ylabel='Power (kW)', tick_size=14, label_size=14.5,
                 yfmt=lambda v: f'{int(v):,}')
    ax.frame()

    def daylight_segs(s_arr, thresh=0.0):
        segs, in_seg, start = [], False, 0.0
        for i in range(n):
            cond = s_arr[i] > thresh
            if cond and not in_seg:
                s0, s1 = s_arr[i - 1], s_arr[i]
                start = 0.0 if i == 0 else ((i - 1) + (thresh - s0) / (s1 - s0) if s1 != s0 else float(i))
                in_seg = True
            elif not cond and in_seg:
                s0, s1 = s_arr[i - 1], s_arr[i]
                end = (i - 1) + (thresh - s0) / (s1 - s0) if s1 != s0 else float(i)
                segs.append((start, end))
                in_seg = False
        if in_seg:
            segs.append((start, 95.0))
        return segs

    segs = daylight_segs(sol, 0.0)
    inv, cur = [], 0.0
    for a0, b0 in segs:
        if a0 > cur:
            inv.append((cur, a0))
        cur = b0
    if cur < 95.0:
        inv.append((cur, 95.0))
    for a0, b0 in inv:
        xa, xb = ax.X(a0), ax.X(b0)
        cv.box(xa, ax.y, xb - xa, ax.h, fill='gray_mid', line=None, trans=48, pad=0)
        if b0 - a0 > 20:
            xm_n = (xa + xb) / 2.0
            cv.text(xm_n - 0.95, ax.Y(1080) - 0.28, 1.90, 0.56, 'Night (s ≤ 0)\n49 slots', size=14.5, bold=True,
                    color='gray_dark', align='center', pad=0, line_spacing=19)

    fx0 = ax.X(88.6)
    cv.box(max(ax.x, fx0), ax.y, ax.x + ax.w - max(ax.x, fx0), ax.h, fill='amber_fill', line=None, trans=18, pad=0)
    cv.text(ax.X(67) - 0.85, ax.Y(1790) - 0.28, 1.70, 0.56, 'Lag fallback\nslots 89–95', size=13.5, bold=True, color='amber_dark', align='center', pad=0, line_spacing=18)
    cv.arrow([(ax.X(76), ax.Y(1740)), (ax.X(90.5), ax.Y(1260))], color='amber_dark', lw=1.4, dash=3, head=10)

    ax.hline(1.05 * cap, color='red', lw=1.2, dash=3)
    cv.text(ax.X(32), ax.Y(1.05 * cap) + 0.04, 3.0, 0.26, 'Cap 1.05 C = 2,625 kW', size=13.5, bold=True, color='red_dark', align='left', pad=0)

    ax.line(slots, irr_kw, color='blue', lw=1.8, dash=2)
    ax.line(slots, geo_kw, color='teal', lw=1.8, dash=3)
    ax.line(slots, lag_kw, color='amber', lw=2.0, dash=4)
    ax.line(slots, mix_kw, color='purple', lw=2.4, dash=1)
    ax.line(slots, pow_kw, color='ink', lw=3.0, dash=1)
    ax.line(slots, meas_kw, color='red', lw=2.4, dash=1)
    ax.scatter(slots[::4], meas_kw[::4], r=0.045, kind='circle', fill='red', line='white', lw=0.6)

    t_m, t_f = s['t_measured_min'] / 15.0, s['t_forecast_min'] / 15.0
    ym, yf = s['measured_peak_kw'], s['forecast_peak_kw']
    xm, xf = ax.X(t_m), ax.X(t_f)
    cv.line(xm, ax.Y(ym), xm, ax.Y(yf) + 0.42, color='red_dark', lw=1.2, dash=3)
    cv.line(xf, ax.Y(yf), xf, ax.Y(yf) + 0.42, color='ink', lw=1.2, dash=3)
    y_time = ax.Y(yf) + 0.34
    cv.line(xm, y_time, xf, y_time, color='ink', lw=1.5, arrow_start=10, arrow_end=10, arrow_size=2)
    cv.text(xm - 0.18, y_time + 0.05, (xf - xm) + 0.36, 0.28, '+105 min', size=14, bold=True, color='ink', align='center', pad=0)
    xb = ax.X(20.0)
    cv.line(xb, ax.Y(ym), xb, ax.Y(yf), color='red_dark', lw=1.6, arrow_start=10, arrow_end=10, arrow_size=2)
    cv.line(ax.X(13.5), ax.Y(yf), xb + 0.05, ax.Y(yf), color='gray_dark', lw=1.0, dash=3)
    cv.line(ax.X(7.0), ax.Y(ym), xb + 0.05, ax.Y(ym), color='gray_dark', lw=1.0, dash=3)
    cv.text(xb + 0.12, (ax.Y(ym) + ax.Y(yf)) / 2 - 0.28, 2.3, 0.56, '+813.6 kW\npeak excess', size=14, bold=True, color='red_dark', align='left', pad=0, line_spacing=17)

    legend_row(cv, [
        ('Measured', 'red', 'line', 1), ('PG-8', 'ink', 'line', 1),
        ('Mix μ', 'purple', 'line', 1), ('Irr ref', 'blue', 'line', 2),
        ('Geo ref', 'teal', 'line', 3), ('Lag ref', 'amber', 'line', 4),
    ], x=1.22, y=7.76, size=14, gap=0.24, line_w=0.32)
    ax.labels(xlab_dy=0.0)

    # Panel b: weights
    phead(cv, 8.52, 8.86, 'b', 'Mixing weights', size=18, accent='purple', max_w=3.8)
    wb = PlotBox(cv, 9.56, 4.10, 2.80, 3.56, (0, 95), (0, 1.0),
                 xticks=[0, 24, 48, 72, 95], yticks=[0, 0.5, 1.0],
                 xlabel='Quarter-hour slot', ylabel='Weight', tick_size=14, label_size=14.5,
                 yfmt=lambda v: f'{v:.1f}')
    wb.frame()
    wirr, wgeo = ex['wirr'], ex['wgeo']
    c1 = wirr
    c2 = [wirr[i] + wgeo[i] for i in range(n)]
    wb.band(slots, c2, [1.0] * n, fill='amber_mid', trans=12, line_color=None)
    wb.band(slots, c1, c2, fill='teal_mid', trans=10, line_color=None)
    wb.band(slots, [0.0] * n, c1, fill='blue_mid', trans=8, line_color=None)
    wb.line(slots, c1, color='blue_dark', lw=1.5)
    wb.line(slots, c2, color='teal_dark', lw=1.5)
    wb.vline(89, color='red_dark', lw=1.4, dash=3)
    c2_mid_max = max(c2[40:81])
    y_fb_txt = wb.Y((c2_mid_max + 0.99) / 2.0) - 0.13
    cv.text(wb.X(40), y_fb_txt, wb.X(80) - wb.X(40), 0.26, 'Lag fallback', size=13.5, bold=True, color='red_dark', align='center', pad=0)
    legend_row(cv, [('irr', 'blue_mid', 'patch', 1), ('geo', 'teal_mid', 'patch', 1), ('lag', 'amber_mid', 'patch', 1)],
               x=9.62, y=7.76, size=14, gap=0.34, line_w=0.26)
    wb.labels(xlab_dy=0.0)

    # ---------------- Bottom row: c, d, e ----------------
    # Plot bottom y = 0.96 -> xlabel bottom = 0.13. Plot top = 0.96 + 1.68 = 2.64 < header bottom 2.75.
    # Panel c: correction bound (Mechanism schematic)
    phead(cv, 0.22, 3.10, 'c', 'Correction bound (schematic)', size=16, accent='amber', max_w=4.15)
    pe = PlotBox(cv, 1.28, 0.96, 2.80, 1.68, (0.0, 1.0), (-0.85, 0.98),
                 xticks=[0.0, 0.5, 1.0], yticks=[-0.65, 0, 0.65],
                 xlabel='Solar geometry s', ylabel='Offset from μ', tick_size=14, label_size=14.5,
                 yfmt=lambda v: '0' if abs(v) < 1e-6 else f'{v:.2f}')
    pe.frame()
    ss = [i / 100.0 for i in range(101)]
    env = [0.65 * math.sqrt(max(v, 1e-6)) for v in ss]
    nenv = [-v for v in env]
    pe.band(ss, nenv, env, fill='amber_mid', trans=30, line_color=None)
    pe.line(ss, env, color='amber_dark', lw=2.2)
    pe.line(ss, nenv, color='amber_dark', lw=2.2)
    pe.hline(0, color='purple', lw=2.0, dash=2)
    # Empty region below envelope on right or above envelope on left: label upper curve right side
    cv.text(pe.X(0.42), pe.Y(0.56), 1.3, 0.26, 'Upper/lower', size=13.5, bold=True, color='amber_dark', align='center', pad=0) if False else None
    fbox(cv, pe.X(0.34), pe.Y(0.40), 1.56, 0.34, '±0.65√s', size=14, color='amber_dark', align='left') if False else None
    # Place formula in clean top-right above upper envelope? Upper env at s=0.8 is 0.58; place text at y=0.66 near s=0.45 where env=0.436 -> above curve in empty space
    fbox(cv, pe.X(0.26), pe.Y(0.50), 1.66, 0.36, '0.65√max(s, 10⁻⁶)', size=13.5, color='amber_dark', align='left') if False else None
    tbox(cv, pe.X(0.12), 2.41, 2.24, 0.34, None, fill='white', line='amber_mid', radius=0.08, pad=0.03)
    fbox(cv, pe.X(0.12), 2.41, 2.24, 0.34, '0.65\\sqrt{max(s,10^{-6})}', size=13.5, color='amber_dark', min_size=12.0)
    pe.labels(xlab_dy=0.0)

    # Panel d: projection map (Mechanism schematic)
    phead(cv, 4.50, 3.10, 'd', 'Daytime projection Π (schematic)', size=16, accent='teal', max_w=4.10)
    pp = PlotBox(cv, 5.56, 0.96, 2.76, 1.68, (-0.20, 1.35), (-0.15, 1.25),
                 xticks=[0.0, 1.05], yticks=[0.0, 1.05],
                 xlabel='Raw signal u = μ + δ', ylabel='Projected ŷ', tick_size=14, label_size=14.5,
                 xfmt=lambda v: f'{v:.2f}', yfmt=lambda v: f'{v:.2f}')
    pp.frame()
    cp_x = [-0.20, 1.35]
    pp.band(cp_x, [-0.15, -0.15], [0.0, 0.0], fill='red_fill', trans=10, line_color=None)
    pp.band(cp_x, [1.05, 1.05], [1.25, 1.25], fill='red_fill', trans=10, line_color=None)
    pp.line([-0.15, 1.20], [-0.15, 1.20], color='gray_line', lw=1.3, dash=3)
    pp.line([-0.20, 0.0, 1.05, 1.35], [0.0, 0.0, 1.05, 1.05], color='teal_dark', lw=3.0)
    cv.circle(pp.X(0.0), pp.Y(0.0), 0.05, fill='teal_dark', line='white', lw=0.8)
    cv.circle(pp.X(1.05), pp.Y(1.05), 0.05, fill='amber_dark', line='white', lw=0.8)
    cv.text(pp.X(0.46), pp.Y(0.36), 1.2, 0.26, 'slope 1', size=14, bold=True, color='teal_dark', align='center', pad=0)
    pp.labels(xlab_dy=0.0)

    # Panel e: two solar thresholds & audit
    phead(cv, 8.70, 3.10, 'e', 'Thresholds & trace audit', size=18, accent='blue', max_w=3.8)
    n_night = sum(1 for v in sol if v <= 0.0)
    n_day = sum(1 for v in sol if v > 0.05)
    n_tw = 96 - n_night - n_day
    assert (n_night, n_tw, n_day) == (49, 2, 45), (n_night, n_tw, n_day)

    bx0, bw_tot, bh = 8.86, 3.38, 0.40
    by0 = 2.28
    cur_x = bx0
    for cnt, lc, fc in [(n_night, 'gray_dark', 'gray_mid'), (n_tw, 'gold', 'gold_fill'), (n_day, 'amber', 'amber_fill')]:
        wseg = bw_tot * cnt / 96.0
        cv.box(cur_x, by0, wseg, bh, fill=fc, line=lc, lw=1.1, radius=0, pad=0)
        if cnt >= 10:
            cv.text(cur_x, by0, wseg, bh, f'{cnt}', size=15, bold=True, color=lc, align='center', valign='middle', pad=0)
        cur_x += wseg

    leg_rows = [
        ('gray_mid', 'gray_dark', 'Night: 49 slots (s ≤ 0, output 0)'),
        ('gold_fill', 'gold', 'Twilight: 2 slots (0 < s ≤ 0.05)'),
        ('amber_fill', 'amber', 'Day mask: 45 slots (s > 0.05)'),
    ]
    for i, (fc, lc, txt) in enumerate(leg_rows):
        yt = 2.16 - i * 0.31
        cv.box(8.90, yt - 0.24, 0.24, 0.19, fill=fc, line=lc, lw=1.1, radius=0.03, pad=0)
        line_top(cv, 9.20, yt - 0.01, 3.06, txt, size=13.5, color='ink')

    mw = s['mean_weights_day']
    tbox(cv, 8.86, 0.86, 3.38, 0.38, f'Mean w (irr/geo/lag): {mw[0]:.2f}/{mw[1]:.2f}/{mw[2]:.2f}',
         fill='purple_fill', line='purple_mid', lw=1.0, radius=0.15, size=13.5, bold=True, color='purple_dark', pad=0.03)
    tbox(cv, 8.86, 0.24, 3.38, 0.52, None, fill='blue_fill', line='blue_mid', lw=1.0, radius=0.10)
    line_top(cv, 8.94, 0.71, 3.22, 'Residual identity error < 3e-8 p.u.', size=13.0, bold=True, color='blue_dark', align='center', min_size=12.0)
    line_top(cv, 8.94, 0.46, 3.22, 'Night slots projected to exact zero', size=12.5, color='blue_dark', align='center', min_size=11.5)


# =====================================================================
# FIGURE 3 — Causal information availability at 12:00 UTC (H = 7.8)
# =====================================================================
def build_fig03(cv, D, T):
    phead(cv, 0.22, 7.76, 'a', 'Role-specific cutoffs and label maturity around issue u', size=18, accent='blue', max_w=8.8)

    x0_ax, w_ax = 2.86, 6.26
    tmin, tmax = -27.0, 28.0
    X = lambda th: x0_ax + (th - tmin) / (tmax - tmin) * w_ax

    # Vertical gridlines & tick labels (axis baseline at y = 2.62)
    for th in [-24, -18, -12, -6, 0, 6, 12, 18, 24]:
        xx = X(th)
        cv.line(xx, 2.64, xx, 6.86, color='grid', lw=1.0, dash=1, round_cap=False)
        lbl = 'u' if th == 0 else f'{th:+d} h'
        cv.text(xx - 0.40, 2.36, 0.80, 0.28, lbl, size=14, bold=(th == 0), color='ink', align='center', pad=0)
    cv.text(5.80, 2.06, 2.8, 0.26, 'Hours relative to issue u', size=14.5, bold=True, color='axis', align='center', pad=0)

    # Issue line at u
    xu = X(0.0)
    cv.line(xu, 2.60, xu, 6.92, color='red_dark', lw=2.2, dash=1)
    tbox(cv, xu - 0.86, 6.94, 1.72, 0.34, 'u = 12:00 UTC', fill='red_fill', line='red', lw=1.2, radius=0.15, size=14, bold=True, color='red_dark', pad=0.03)

    # Maturity gate line at u+26h
    xm = X(26.0)
    cv.line(xm, 2.60, xm, 6.66, color='amber_dark', lw=2.0, dash=2)
    line_top(cv, xm - 1.85, 6.90, 1.78, 'u + 26 h gate', size=14, bold=True, color='amber_dark', align='right')

    def lane(y_top, line1, line2, color):
        tbox(cv, 0.28, y_top - 0.74, 2.46, 0.74, f'{line1}\n{line2}', fill='white', line=color, lw=1.2, radius=0.08,
             size=14, bold=True, color=color, align='left', pad=0.10)
        return y_top - 0.16

    # Lane 1: observations X
    y1 = lane(6.58, 'History X', 'u−25h45m to u−2h', 'blue_dark')
    b1a, b1b = X(-25.75), X(-2.0)
    cv.box(b1a, y1 - 0.30, b1b - b1a, 0.42, fill='blue_mid', line='blue_dark', lw=1.2, pad=0)
    cv.text(b1a, y1 - 0.30, b1b - b1a, 0.42, 'P, POA, GHI, T, wind', size=14, bold=True, color='ink', align='center', valign='middle', pad=0)
    ga, gb = X(-2.0), X(0.0)
    cv.box(ga, y1 - 0.30, gb - ga, 0.42, fill='red_fill', line='red', lw=1.0, pad=0)
    hatch_rect(cv, ga, y1 - 0.30, gb - ga, 0.42, color='red_mid', step=0.09, lw=1.0)
    cv.text(ga - 0.20, y1 - 0.58, (gb - ga) + 0.40, 0.26, '2 h blind', size=13, bold=True, color='red_dark', align='center', pad=0)

    # Lane 2: GFS W
    y2 = lane(5.66, 'GFS weather W', '00:00 UTC cycle', 'blue')
    xg0 = X(-12.0)
    cv.circle(xg0, y2 - 0.09, 0.09, fill='blue', line='blue_dark', lw=1.2)
    cv.text(xg0 - 0.90, y2 - 0.42, 1.80, 0.26, '00:00 UTC run', size=13.5, bold=True, color='blue_dark', align='center', pad=0)
    wx_a, wx_b = X(0.0), X(23.75)
    tbox(cv, wx_a, y2 - 0.30, wx_b - wx_a, 0.42, '24 h DSWRF × 8 proxies',
         fill='blue_fill2', line='blue', lw=1.2, radius=0.04, size=14, bold=True, color='blue_dark', pad=0.03)
    cv.arrow([(xg0, y2 - 0.09), (wx_a, y2 - 0.09)], color='blue', lw=1.4, dash=3, head=10)

    # Lane 3: deterministic F
    y3 = lane(4.74, 'Calendar & s', 'Deterministic', 'teal')
    cv.box(X(-26.0), y3 - 0.30, X(26.0) - X(-26.0), 0.42, fill='teal_fill', line='teal_mid', lw=1.0, dash=2, pad=0)
    tbox(cv, wx_a, y3 - 0.30, wx_b - wx_a, 0.42, '5 calendar / solar channels',
         fill='teal', line='teal_dark', lw=1.2, radius=0.04, size=14, bold=True, color='white', pad=0.03)

    # Lane 4: targets and maturity
    y4 = lane(3.82, 'Target labels y', 'u to u+23h45m', 'amber_dark')
    tbox(cv, wx_a, y4 - 0.30, wx_b - wx_a, 0.42, '96 targets (y = P/C)',
         fill='amber_mid', line='amber_dark', lw=1.2, radius=0.04, size=14, bold=True, color='amber_dark', pad=0.03)
    ma, mb = X(23.75), X(26.0)
    cv.box(ma, y4 - 0.30, mb - ma, 0.42, fill='amber_fill', line='amber_dark', lw=1.1, dash=3, pad=0)
    hatch_rect(cv, ma, y4 - 0.30, mb - ma, 0.42, color='amber_mid', step=0.06, lw=1.0)

    # Bottom rule card (inside left region): y = 0.18..1.92 (h = 1.74)
    tbox(cv, 0.28, 0.18, 8.96, 1.74, None, fill='gray_fill', line='gray_line', lw=1.1, radius=0.10)
    cv.text(0.44, 1.60, 2.05, 0.28, 'Training label rule:', size=15.5, bold=True, color='ink', align='left', pad=0)
    fbox(cv, 2.44, 1.57, 4.20, 0.34, 't + 26 h ≤ T_{fit}', size=17, color='blue_dark', align='left')
    x_tf = 5.40
    cv.line(0.62, 0.44, 8.98, 0.44, color='axis', lw=1.5, arrow_end=12)
    cv.line(x_tf, 0.38, x_tf, 1.36, color='red_dark', lw=2.2, dash=2)
    cv.text(x_tf - 1.32, 1.31, 0.64, 0.28, 'Cutoff', size=14, bold=True, color='red_dark', align='left', pad=0)
    fbox(cv, x_tf - 0.60, 1.29, 0.85, 0.32, 'T_{fit}', size=16, color='red_dark', align='left')
    # Eligible bar ending before cutoff
    cv.box(1.10, 1.00, 3.30, 0.28, fill='teal', line='teal_dark', lw=1.0, radius=0.04, pad=0)
    icon_check(cv, 4.70, 1.14, 0.22, color='teal_dark')
    cv.text(1.10, 0.68, 4.2, 0.26, 'Included: label mature', size=14, bold=True, color='teal_dark', align='left', pad=0)
    # Excluded bar straddling cutoff
    cv.box(4.80, 1.00, 0.0, 0.0, fill=None, line=None) if False else None
    # Place excluded bar below eligible bar at y = 0.50? Axis is at 0.44 — put excluded bar at y = 0.64? Keep clean:
    # Use two separate lanes above axis: eligible bar y=1.00..1.28 (left of cutoff), excluded bar on right of cutoff with origin marker
    cv.box(x_tf + 0.35, 1.00, 2.40, 0.28, fill='red_mid', line='red', lw=1.0, radius=0.04, pad=0)
    icon_cross(cv, x_tf + 2.98, 1.14, 0.20, color='red_dark')
    multiline(cv, x_tf + 0.35, 0.98, 3.0, '', size=14)
    cv.text(x_tf + 0.35, 0.64, 0.80, 0.26, 'Too late', size=13.5, bold=True, color='red_dark', align='left', pad=0)
    fbox(cv, x_tf + 1.24, 0.62, 2.20, 0.30, 't + 26 h > T_{fit}', size=15, color='red_dark', align='left')

    # Right column b (9.48..12.38): audit cards with >=14 pt body
    phead(cv, 9.48, 7.76, 'b', 'Audits & scaling', size=18, accent='teal', max_w=2.9)

    card(cv, 9.48, 6.02, 2.90, 1.38, title='Cutoff invariance',
         body=['51/51 April origins', 'Later-data perturbation left inputs unchanged'],
         accent='teal', fill='white', title_size=14.5, body_size=13.5, pad=0.12)

    card(cv, 9.48, 4.66, 2.90, 1.26, title='Origin audit',
         body=['2,166 origins verified across fitting and selection'],
         accent='blue', fill='white', title_size=14.5, body_size=13.5, pad=0.12)

    card(cv, 9.48, 2.24, 2.90, 2.30, title='Width score (d = 8,16,40)',
         body=None, accent='purple', fill='white', title_size=14.5, pad=0.12)
    fbox(cv, 9.56, 3.48, 2.74, 0.56, 'S = 0.60\\frac{nRMSE}{0.248642} + 0.25\\frac{MAE_p}{655.425}', size=13.5, color='purple_dark', min_size=11.5)
    fbox(cv, 9.56, 2.98, 2.74, 0.44, '+ 0.15\\frac{MAE_t}{162.76}', size=13.5, color='purple_dark', min_size=12.0)
    line_top(cv, 9.60, 2.88, 2.66, 'Train 1,523 · Val 407', size=13.5, color='ink')
    line_top(cv, 9.60, 2.62, 2.66, 'PG-40 (≤0.5%); PG-8 for MCU', size=13.0, color='ink', min_size=12.0)

    card(cv, 9.48, 0.18, 2.90, 1.98, title='Scaling',
         body=['Power / C,  irr / 1000', '(T − 20) / 20;  v / 10', 'Missing: value 0, flag 0'],
         accent='amber', fill='white', title_size=14.5, body_size=13.5, pad=0.12)


# =====================================================================
# FIGURE 4 — Cohorts, rolling development and external transfer (H = 8.5)
# =====================================================================
def build_fig04(cv, D, T):
    # Panel a: Brazilian cohorts (left)
    phead(cv, 0.22, 8.46, 'a', 'Brazilian cohorts (nested sets)', size=18, accent='blue', max_w=6.9)

    # Source pool card (0.28..2.68, y=4.30..8.10)
    tbox(cv, 0.28, 4.30, 2.40, 3.80, None, fill='blue_fill', line='blue', lw=1.3, radius=0.10)
    tbox(cv, 0.38, 7.56, 2.20, 0.42, 'Final refit pool', fill='blue', line=None, radius=0.08, size=15, bold=True, color='white', pad=0.03)
    cv.text(0.36, 7.06, 2.24, 0.40, '2,016', size=26, bold=True, color='blue_dark', font=FONT_A, align='center', pad=0)
    multiline(cv, 0.38, 7.04 - 0.0, 2.20, '', size=14)
    cv.text(0.36, 6.76, 2.24, 0.28, 'origins · 15 plants', size=14.5, bold=True, color='ink', align='center', pad=0)
    cv.text(0.36, 6.48, 2.24, 0.26, 'to 26 Mar 2025', size=14, color='muted', align='center', pad=0)
    for i in range(15):
        r, c = divmod(i, 5)
        cv.box(0.70 + c * 0.31, 5.90 - r * 0.28, 0.24, 0.22, fill='blue_mid', line='blue_dark', lw=0.8, radius=0.03, pad=0)
    cv.text(0.36, 4.88, 2.24, 0.26, '15 source plants', size=14, bold=True, color='blue_dark', align='center', pad=0)
    multiline(cv, 0.40, 4.80, 2.16, 'Select: 1,523 + 407 windows', size=13.5, color='muted', align='center', wrap=False) if False else None

    # April cohort (3.02..7.22, y=6.32..8.10)
    cv.arrow([(2.68, 7.20), (3.02, 7.20)], color='blue', lw=1.8, head=11)
    tbox(cv, 3.02, 6.32, 4.20, 1.78, None, fill='white', line='purple', lw=1.3, radius=0.10)
    tbox(cv, 3.12, 7.62, 4.00, 0.38, 'São Paulo April: 51 forecasts', fill='purple_fill', line=None, radius=0.06, size=15, bold=True, color='purple_dark', align='left', pad=0.08)
    bar_x, bar_w = 3.18, 2.20
    w42 = bar_w * 42.0 / 51.0
    w9 = bar_w * 9.0 / 51.0
    cv.box(bar_x, 7.06, w42, 0.44, fill='purple_mid', line='purple', lw=1.0, pad=0)
    cv.text(bar_x, 7.06, w42, 0.44, '42', size=15, bold=True, color='purple_dark', align='center', valign='middle', pad=0)
    cv.box(bar_x + w42, 7.06, w9, 0.44, fill='purple', line='purple_dark', lw=1.0, pad=0)
    cv.text(bar_x + w42 - 0.03, 7.06, w9 + 0.06, 0.44, '9', size=15, bold=True, color='white', align='center', valign='middle', pad=0)
    multiline(cv, 5.50, 7.52, 1.64, '42 (3 dev plants)\n9 (4th plant)', size=13.5, color='ink', wrap=False, line_h=0.23)
    cv.text(3.16, 6.66, 3.96, 0.28, '4 plants outside refit · 17 dates', size=14, bold=True, color='ink', align='left', pad=0)
    cv.text(3.16, 6.36, 3.96, 0.26, 'Matched CNN and individual fits', size=13.5, color='muted', align='left', pad=0)

    # Three states nested sets (3.02..7.22, y=4.30..6.18)
    cv.arrow([(2.68, 5.24), (3.02, 5.24)], color='teal', lw=1.8, head=11)
    tbox(cv, 3.02, 4.30, 4.20, 1.88, None, fill='teal_fill', line='teal', lw=1.3, radius=0.10)
    cv.text(3.12, 5.90, 4.00, 0.28, 'Three states: 200 → 114 → 79', size=15, bold=True, color='teal_dark', align='left', pad=0)
    tbox(cv, 3.12, 5.52, 1.22, 0.30, 'GO: 6', fill='blue_fill', line='blue', radius=0.12, size=13.5, bold=True, color='blue_dark', pad=0.02)
    tbox(cv, 4.42, 5.52, 1.22, 0.30, 'MS: 3', fill='teal_fill', line='teal', radius=0.12, size=13.5, bold=True, color='teal_dark', pad=0.02)
    tbox(cv, 5.72, 5.52, 1.40, 0.30, 'BA: 1', fill='amber_fill', line='amber', radius=0.12, size=13.5, bold=True, color='amber_dark', pad=0.02)
    # Nested set rectangles (79 inside 114 inside 200)
    cv.box(3.12, 4.38, 3.98, 1.06, fill='white', line='teal_mid', lw=1.2, dash=3, radius=0.06, pad=0)
    cv.text(3.20, 5.18, 3.84, 0.24, '200 candidates (19 Apr–8 May, 10 plants)', size=13.5, color='ink', align='left', pad=0)
    cv.box(3.18, 4.44, 2.66, 0.66, fill='teal_mid', line='teal_dark', lw=1.2, radius=0.05, pad=0)
    cv.text(3.26, 4.88, 2.56, 0.24, '114 complete (20 dates)', size=14, bold=True, color='ink', align='left', pad=0)
    cv.box(3.24, 4.48, 1.86, 0.34, fill='teal_dark', line=None, radius=0.04, pad=0)
    cv.text(3.24, 4.48, 1.86, 0.34, '79 subset', size=14, bold=True, color='white', align='center', valign='middle', pad=0)
    multiline(cv, 5.90, 5.12, 1.16, '9 plants\n89 lags', size=13.5, bold=True, color='teal_dark', align='center', wrap=False, line_h=0.22)

    # Panel b: Rolling development (x=7.54..12.38, y=4.30..8.10)
    phead(cv, 7.54, 8.46, 'b', 'Rolling folds (3 seeds/month)', size=18, accent='teal', max_w=4.8)
    tbox(cv, 7.54, 4.30, 4.84, 3.80, None, fill='white', line='teal_mid', lw=1.2, radius=0.10)

    fold_data = [
        ('Fold 1 · Jan 2025', 556, 450),
        ('Fold 2 · Feb 2025', 1006, 517),
        ('Fold 3 · Mar 2025', 1523, 407),
    ]
    for i, (nm, ntr, nev) in enumerate(fold_data):
        yy = 7.20 - i * 0.88
        cv.text(7.70, yy + 0.34, 4.5, 0.28, nm, size=14.5, bold=True, color='ink', align='left', pad=0)
        wtr = 1.00 + (ntr / 1523.0) * 1.50
        wev = 0.80 + (nev / 517.0) * 0.36
        bx = 7.72 + 0.28 * i
        tbox(cv, bx, yy - 0.04, wtr, 0.36, f'Train {ntr:,}', fill='blue_mid', line='blue', lw=1.0, radius=0.05, size=14, bold=True, color='blue_dark', pad=0.03)
        tbox(cv, bx + wtr + 0.04, yy - 0.04, wev, 0.36, f'Eval {nev}', fill='amber_mid', line='amber_dark', lw=1.0, radius=0.05, size=13.5, bold=True, color='amber_dark', pad=0.03)

    cv.line(7.76, 5.10, 12.04, 5.10, color='axis', lw=1.4, arrow_end=12)
    cv.text(8.70, 4.78, 3.2, 0.26, 'Time (expanding train window)', size=13.5, bold=True, color='axis', align='center', pad=0)
    tbox(cv, 7.70, 4.38, 4.52, 0.34, 'Total evaluation = 1,374 origins', fill='teal_fill', line='teal', lw=1.0, radius=0.14, size=14.5, bold=True, color='teal_dark', pad=0.03)

    # Panel c: Australia transfer (full width y=0.16..4.02)
    phead(cv, 0.22, 4.04, 'c', 'Australian external transfer: 32 plants, 864 forecasts, frozen Brazilian weights', size=18, accent='amber', max_w=12.0)
    tbox(cv, 0.22, 0.16, 12.16, 3.54, None, fill='amber_fill', line='amber', lw=1.2, radius=0.12)

    # Sub-c1: capacities & GFS dates dot grid
    tbox(cv, 0.38, 0.34, 4.66, 3.04, None, fill='white', line='amber_mid', lw=1.1, radius=0.10)
    cv.text(0.52, 3.08, 4.38, 0.28, 'Capacity range: 42.5–254.1 MW AC', size=14.5, bold=True, color='amber_dark', align='left', pad=0)
    rx0, rw = 0.66, 3.95
    cv.box(rx0, 2.72, rw, 0.18, fill='gray_fill', line='gray_line', lw=1.0, pad=0)
    cx_a, cx_b = rx0 + rw * 42.5 / 270.0, rx0 + rw * 254.1 / 270.0
    cv.box(cx_a, 2.72, cx_b - cx_a, 0.18, fill='amber_mid', line=None, pad=0)
    cv.line(cx_a, 2.62, cx_a, 2.98, color='amber_dark', lw=2.0)
    cv.line(cx_b, 2.62, cx_b, 2.98, color='amber_dark', lw=2.0)
    cv.text(cx_a - 0.3, 2.32, 0.6, 0.24, '42.5', size=13.5, bold=True, color='amber_dark', align='center', pad=0)
    cv.text(cx_b - 0.4, 2.32, 0.8, 0.24, '254.1', size=13.5, bold=True, color='amber_dark', align='center', pad=0)

    cv.text(0.52, 1.98, 4.38, 0.26, 'Dates 1 Sep–12 Oct: 27 of 42 with GFS', size=14, bold=True, color='ink', align='left', pad=0)
    for i in range(42):
        r, c = divmod(i, 7)
        cx = 0.84 + c * 0.29
        cy = 1.66 - r * 0.20
        if i < 27:
            cv.circle(cx, cy, 0.078, fill='teal', line='teal_dark', lw=0.7)
        else:
            cv.circle(cx, cy, 0.078, fill='white', line='gray_line', lw=1.0)
    cv.circle(2.96, 1.64, 0.08, fill='teal', line='teal_dark', lw=0.7)
    cv.text(3.10, 1.51, 1.86, 0.26, '27 complete', size=13.5, bold=True, color='teal_dark', align='left', pad=0)
    cv.circle(2.96, 1.24, 0.08, fill='white', line='gray_line', lw=1.0)
    cv.text(3.10, 1.11, 1.86, 0.26, '15 incomplete', size=13.5, color='muted', align='left', pad=0)
    cv.text(2.84, 0.54, 2.1, 0.48, '32 plants × 27\ndates = 864', size=14, bold=True, color='amber_dark', align='center', pad=0, line_spacing=17)

    # Sub-c2: telemetry availability
    tbox(cv, 5.22, 0.34, 3.34, 3.04, None, fill='white', line='amber_mid', lw=1.1, radius=0.10)
    cv.text(5.36, 3.08, 3.08, 0.28, 'Historical inputs at issue u', size=14.5, bold=True, color='ink', align='left', pad=0)
    icon_check(cv, 5.52, 2.66, 0.24, color='teal_dark', lw=2.6)
    cv.text(5.74, 2.52, 2.74, 0.30, 'Power available', size=15, bold=True, color='teal_dark', align='left', pad=0)
    icon_cross(cv, 5.52, 2.24, 0.22, color='red_dark', lw=2.4)
    cv.text(5.74, 2.10, 2.74, 0.30, 'POA, GHI, T, wind missing', size=14, bold=True, color='red_dark', align='left', pad=0)
    tbox(cv, 5.36, 0.50, 3.06, 1.44, None, fill='blue_fill', line='blue', lw=1.1, radius=0.08)
    multiline(cv, 5.46, 1.88, 2.86, 'Missing channels set to zero with flag 0 → irradiance response η uses its prior.', size=14, color='blue_dark', wrap=True, line_h=0.21)

    # Sub-c3: SCADA clock alignment
    tbox(cv, 8.74, 0.34, 3.48, 3.04, None, fill='white', line='amber_mid', lw=1.1, radius=0.10)
    cv.text(8.88, 3.08, 3.20, 0.28, 'SCADA clock correction', size=14.5, bold=True, color='amber_dark', align='left', pad=0)
    multiline(cv, 8.88, 2.76, 3.20, 'Labelled at interval end; sampled at start.', size=14, color='ink', wrap=True, line_h=0.20)
    tx0, tx1 = 9.00, 12.00
    cv.line(tx0, 1.76, tx1, 1.76, color='axis', lw=1.5, arrow_end=12)
    x_req, x_plus = 9.55, 10.65
    cv.line(x_req, 1.62, x_req, 1.94, color='red_dark', lw=2.2)
    cv.text(x_req - 0.7, 1.96, 1.4, 0.26, 'Label t', size=14, bold=True, color='red_dark', align='center', pad=0)
    cv.line(x_plus, 1.62, x_plus, 1.94, color='teal_dark', lw=2.2)
    cv.text(x_plus - 0.6, 1.96, 1.6, 0.26, 't + 5 min', size=14, bold=True, color='teal_dark', align='center', pad=0)
    cv.arrow([(x_req, 1.50), (x_plus, 1.50)], color='teal_dark', lw=1.5, head=11)
    multiline(cv, 8.88, 1.32, 3.20, 'Histories and targets both shift to the t + 5 min record; weights frozen.', size=13.5, color='muted', wrap=True, line_h=0.20)


# =====================================================================
# GRAPHICAL ABSTRACT (W=13.2, H=5.2, standalone file)
# =====================================================================
def build_ga(cv, D, T):
    x0 = T['x']
    stages = [
        (0.16, 2.96, '1  Inputs & priors', 'blue', 'blue_fill'),
        (3.44, 3.32, '2  PG-BRF-TCN core', 'teal', 'teal_fill'),
        (7.08, 3.02, '3  Forecast gains', 'purple', 'purple_fill'),
        (10.42, 2.62, '4  Edge & diagnosis', 'amber', 'amber_fill'),
    ]
    for x, w, title, acc, fl in stages:
        cv.box(x, 0.22, w, 4.80, fill=fl, line=acc, lw=1.8, radius=0.14, pad=0)
        tbox(cv, x + 0.10, 4.48, w - 0.20, 0.44, title, fill=acc, line=None, radius=0.09, size=20, bold=True, color='white', pad=0.04)

    for gx in (3.14, 6.78, 10.12):
        pts = [(gx, 2.90), (gx + 0.19, 2.90), (gx + 0.30, 2.62), (gx + 0.19, 2.34), (gx, 2.34), (gx + 0.11, 2.62)]
        cv.poly(pts, fill='amber', line_color='amber_dark', lw=1.2, closed=True)

    # Col 1
    heatmap_tensor(cv, transpose(x0), 0.32, 3.26, 1.34, 1.06, per_col=True)
    tbox(cv, 1.76, 3.80, 1.26, 0.52, 'History X\n96 × 15', fill='white', line='blue', radius=0.08, size=17, bold=True, color='blue_dark', pad=0.04)
    cv.text(1.76, 3.38, 1.26, 0.32, 'Ends at u − 2 h', size=15, color='ink', align='center', pad=0)

    heatmap_tensor(cv, transpose(T['w']), 0.32, 2.00, 1.34, 1.00, vmin=0.0, vmax=800.0)
    tbox(cv, 1.76, 2.48, 1.26, 0.52, 'GFS W\n24 × 8', fill='white', line='blue', radius=0.08, size=17, bold=True, color='blue_dark', pad=0.04)
    cv.text(1.76, 2.06, 1.26, 0.32, '00:00 UTC run', size=15, color='ink', align='center', pad=0)

    tbox(cv, 0.32, 0.36, 2.68, 1.32, None, fill='white', line='teal', lw=1.4, radius=0.10)
    sun_icon(cv, 0.64, 1.34, 0.14, color='amber_dark', fill='amber_fill', lw=1.6)
    cv.text(0.96, 1.18, 1.98, 0.32, 'Solar envelope s', size=15.5, bold=True, color='teal_dark', align='left', pad=0)
    fbox(cv, 0.38, 0.70, 2.56, 0.40, 'η (irradiance),  c (geometry)', size=15.5) if False else None
    cv.text(0.38, 0.76, 2.56, 0.30, 'η (POA),  c (geometry)', size=16, bold=True, color='ink', align='center', pad=0)
    cv.text(0.38, 0.40, 2.56, 0.28, 'History response priors', size=14, color='muted', align='center', pad=0)

    # Col 2
    tbox(cv, 3.58, 3.64, 1.32, 0.72, 'Hourly TCN\nk=3, δ=1, 3', fill='white', line='teal', lw=1.4, radius=0.10, size=16, bold=True, color='teal_dark', pad=0.04)
    cv.arrow([(4.95, 4.00), (5.25, 4.00)], color='teal_dark', lw=2.0, head=9)
    tbox(cv, 5.30, 3.64, 1.32, 0.72, 'Weather bank\n3 h × 8 proxies', fill='white', line='purple', lw=1.4, radius=0.10, size=15.5, bold=True, color='purple_dark', pad=0.04, min_size=13.0)

    for i, hh in enumerate([0.64, 0.42, 0.42]):
        prism(cv, 3.74 + i * 0.80, 2.80, 0.46, hh, depth=0.10, fill='purple_fill', side='purple_mid', top='white', line='purple', lw=1.3)
    cv.text(3.64, 2.44, 2.96, 0.32, 'Shared MLP [22, 8, 8, 4] · 1,348 params', size=15.5, bold=True, color='purple_dark', align='center', pad=0) if False else None
    tbox(cv, 3.60, 2.34, 3.00, 0.38, 'Shared MLP [22,8,8,4] · 1,348 params', fill='purple_fill', line=None, radius=0.16, size=13.5, bold=True, color='purple_dark', pad=0.03, min_size=12.5)

    tbox(cv, 3.60, 0.36, 3.00, 1.80, None, fill='white', line='amber', lw=1.8, radius=0.12)
    cv.text(3.68, 1.80, 2.84, 0.32, 'Bounded fusion', size=18, bold=True, color='amber_dark', align='center', pad=0)
    fbox(cv, 3.66, 1.12, 2.88, 0.62, '\\hat{y} = Π_{[0,1.05]}(μ + 0.65√s tanh(e))', size=17, color='ink')
    tbox(cv, 3.76, 0.46, 2.68, 0.42, 'Night: 0  ·  Day cap: 1.05 C', fill='amber_fill', line='amber_mid', radius=0.18, size=15.5, bold=True, color='amber_dark', pad=0.02)

    # Col 3: real trace + 2 hero stat cards
    ex = D['example']
    pb = PlotBox(cv, 7.70, 2.78, 2.20, 1.52, (0, 95), (0, 1.15),
                 xticks=[0, 48, 95], yticks=[0, 0.5, 1.0],
                 xlabel='', ylabel='', tick_size=14, label_size=14, yfmt=lambda v: f'{v:.1f}')
    pb.frame()
    slots = ex['slot']
    pb.line(slots, ex['measured'], color='red', lw=2.4)
    pb.line(slots, ex['power'], color='ink', lw=2.6)
    legend_row(cv, [('Measured', 'red', 'line', 1), ('PG-8', 'ink', 'line', 1)], x=7.56, y=4.34, size=13.5, gap=0.20, line_w=0.26)
    # No tick labels on GA mini trace (clean framed mini curve); add compact axis tag inside bottom-left
    cv.text(pb.X(56) - 0.48, pb.y + 0.06, 0.96, 0.24, '24 h horizon', size=12.5, color='muted', align='center', pad=0)

    tbox(cv, 7.24, 1.48, 2.70, 1.06, None, fill='white', line='purple', lw=1.5, radius=0.10)
    cv.text(7.32, 2.08, 1.44, 0.44, '−27.89%', size=25, bold=True, color='purple_dark', font=FONT_A, align='left', pad=0)
    multiline(cv, 8.80, 2.42, 1.10, 'Peak MAE\n(−39.63%\nfor GRU)', size=13.5, bold=True, color='ink', wrap=False, line_h=0.21)
    cv.text(7.32, 1.54, 2.54, 0.26, 'Composite loss, 800 updates', size=13.5, color='muted', align='left', pad=0)

    tbox(cv, 7.24, 0.34, 2.70, 1.06, None, fill='white', line='blue', lw=1.5, radius=0.10)
    cv.text(7.32, 0.98, 2.40, 0.40, '−124.02 kW', size=23, bold=True, color='blue_dark', font=FONT_A, align='left', pad=0)
    cv.text(7.32, 0.64, 2.54, 0.28, 'Peak MAE vs CNN (Δp = 1)', size=14, bold=True, color='ink', align='left', pad=0)
    cv.text(7.32, 0.36, 2.54, 0.26, '−14.27 min timing (5/5 fits)', size=13, color='muted', align='left', pad=0)

    # Col 4: MCU latency + diagnosis bars
    tbox(cv, 10.54, 3.50, 2.38, 0.88, None, fill='white', line='amber', lw=1.4, radius=0.10)
    cv.box(10.66, 3.66, 0.54, 0.56, fill='ink', line='gray_dark', lw=1.0, radius=0.03, pad=0)
    for i in range(4):
        py = 3.71 + i * 0.14
        cv.line(10.60, py, 10.66, py, color='ink', lw=1.5)
        cv.line(11.20, py, 11.26, py, color='ink', lw=1.5)
    cv.text(10.68, 3.80, 0.50, 0.28, 'S3', size=16, bold=True, color='white', align='center', pad=0)
    cv.text(11.30, 3.98, 1.56, 0.32, 'ESP32-S3 MCU', size=14.5, bold=True, color='amber_dark', align='left', pad=0)
    cv.text(11.30, 3.62, 1.56, 0.28, '7.45× faster', size=13.5, bold=True, color='teal_dark', align='left', pad=0)

    tbox(cv, 10.54, 2.34, 2.38, 1.04, None, fill='white', line='gray_line', lw=1.1, radius=0.10)
    for i, (lbl, val, col) in enumerate([('PG-8: 7.72 ms', 7.7225, 'teal'), ('GRU: 57.57 ms', 57.568, 'gray_dark')]):
        yy = 3.00 - i * 0.40
        cv.text(10.64, yy, 2.16, 0.26, lbl, size=13.5, bold=True, color=col, align='left', pad=0)
        bw = 1.98 * val / 57.568
        cv.box(10.64, yy - 0.12, max(bw, 0.08), 0.10, fill=col, line=None, pad=0)

    tbox(cv, 10.54, 0.34, 2.38, 1.88, None, fill='white', line='red', lw=1.3, radius=0.10)
    cv.text(10.62, 1.94, 2.22, 0.28, 'False zeros fixed', size=15.5, bold=True, color='red_dark', align='left', pad=0)
    vals = [('Orig', 63.35, 'red'), ('Restor.', 18.24, 'teal'), ('Pers.', 10.67, 'amber')]
    for i, (lbl, v, col) in enumerate(vals):
        bx = 10.68 + i * 0.73
        bh = 0.86 * v / 70.0
        cv.box(bx, 0.84, 0.48, bh, fill=col, line=None, pad=0)
        cv.text(bx - 0.11, 0.84 + bh + 0.01, 0.70, 0.26, f'{v:.1f}', size=14, bold=True, color=col, align='center', pad=0)
        cv.text(bx - 0.12, 0.50, 0.72, 0.28, lbl, size=13.5, bold=True, color='ink', align='center', pad=0)
