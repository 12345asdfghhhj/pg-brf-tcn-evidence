# -*- coding: utf-8 -*-
"""
visio_lib.py - Native Visio vector drawing library driven via local Visio COM.
Every box, line, arrow, polygon, curve and formula character is a native Visio shape.
No AI image generation is used anywhere. Optional raster photo insertion is explicit via picture().
"""
import math
import re
import time
import array
from pathlib import Path
from PIL import ImageFont, Image
import win32com.client as win32

# ---------------- Palette (semantic, inspired by Applied Energy reference swatches) ----------------
PAL = {
    'ink': '#1B2E3C',
    'muted': '#526575',
    'grid': '#E3EAF0',
    'axis': '#3A5062',
    'white': '#FFFFFF',
    # Blue: weather / data-driven branch
    'blue': '#2E75B6',
    'blue_dark': '#1F568A',
    'blue_mid': '#9CC2E6',
    'blue_fill': '#E8F2FB',
    'blue_fill2': '#D4E6F7',
    # Teal / sage: physical geometry / proposed model
    'teal': '#128C7E',
    'teal_dark': '#0C665C',
    'teal_mid': '#8CCBC0',
    'teal_fill': '#E7F5F1',
    'sage': '#4E8F6A',
    'sage_fill': '#EDF5E8',
    'sage_mid': '#B7D6A8',
    # Amber / orange: prior-day / persistence / bounded correction
    'amber': '#D9772B',
    'amber_dark': '#A85214',
    'amber_mid': '#F3C08E',
    'amber_fill': '#FDF2E6',
    # Purple: neural mixing / post-hoc sensitivity
    'purple': '#7B68B0',
    'purple_dark': '#58468C',
    'purple_mid': '#CFC5EA',
    'purple_fill': '#F1EEFA',
    # Coral / red: failure / erased labels / negative extremes
    'red': '#C94A38',
    'red_dark': '#993223',
    'red_mid': '#F2B1A7',
    'red_fill': '#FCEDEA',
    # Neutral grays
    'gray_fill': '#F4F6F8',
    'gray_mid': '#D4DCE3',
    'gray_line': '#A9B7C3',
    'gray_dark': '#687B8A',
    'gold_fill': '#FFF7DF',
    'gold': '#C9971C',
}

GREEK_LOWER = set('αβγδεζηθικλμνξπρστυφχψωϕ')
GREEK_UPPER = set('ΓΔΘΛΞΠΣΥΦΨΩ')
FUNCS = ['softmax', 'tanh', 'sinh', 'clip', 'max', 'min', 'exp', 'log', 'floor', 'sin', 'cos', 'mean', 'SiLU', 'Conv', 'Conv1D', 'Linear', 'ReLU', 'Params', 'MACs', 'nRMSE', 'MAE', 'RMSE']
SYMBOL_MAP = {
    r'\in': '∈', r'\le': '≤', r'\leq': '≤', r'\ge': '≥', r'\geq': '≥', r'\ne': '≠',
    r'\times': '×', r'\cdot': '·', r'\pm': '±', r'\infty': '∞', r'\approx': '≈',
    r'\sum': 'Σ', r'\Pi': 'Π', r'\Delta': 'Δ', r'\alpha': 'α', r'\beta': 'β',
    r'\gamma': 'γ', r'\delta': 'δ', r'\eta': 'η', r'\theta': 'θ', r'\kappa': 'κ',
    r'\lambda': 'λ', r'\mu': 'μ', r'\tau': 'τ', r'\phi': 'φ', r'\varphi': 'φ',
    r'\omega': 'ω', r'\epsilon': 'ε', r'\top': 'T',
}
SYMBOL_FONT_CHARS = set('∈')

FONT_FILES = {
    (False, False): r'C:\Windows\Fonts\times.ttf',
    (True, False): r'C:\Windows\Fonts\timesi.ttf',
    (False, True): r'C:\Windows\Fonts\timesbd.ttf',
    (True, True): r'C:\Windows\Fonts\timesbi.ttf',
}


def rgb(c):
    if c is None:
        return None
    c = PAL.get(c, c)
    c = c.lstrip('#')
    return f'RGB({int(c[0:2], 16)},{int(c[2:4], 16)},{int(c[4:6], 16)})'


class VisioSession:
    def __init__(self, visible=True):
        self.app = win32.DispatchEx('Visio.Application')
        self.app.Visible = visible
        self.app.ScreenUpdating = False
        self._tri_cache = {}

    def font_id(self, name):
        # Resolve from an open doc
        doc = self.app.ActiveDocument
        for f in doc.Fonts:
            if f.Name == name:
                return int(f.ID)
        return int(doc.Fonts.Item(0).ID)

    def new_doc(self, w_in, h_in):
        doc = self.app.Documents.Add('')
        page = doc.Pages.Item(1)
        page.PageSheet.CellsU('PageWidth').FormulaU = f'{w_in:.4f} in'
        page.PageSheet.CellsU('PageHeight').FormulaU = f'{h_in:.4f} in'
        self.app.ScreenUpdating = False
        return doc, page

    def set_batch(self, sh, props):
        """Set many ShapeSheet cells in one COM call. props is ordered list of (cell_name, formula_str)."""
        if not props:
            return
        key = tuple(n for n, _ in props)
        tri = self._tri_cache.get(key)
        if tri is None:
            tri = []
            for n, _ in props:
                if n == 'LocalizeFont':
                    tri.extend([3, 0, 53])
                    continue
                c = sh.CellsU(n)
                tri.extend([int(c.Section), int(c.Row), int(c.Column)])
            self._tri_cache[key] = tri
        sh.SetFormulas(tri, [v for _, v in props], 0)

    def close_doc(self, doc, save=False, path=None):
        try:
            if path:
                doc.SaveAs(str(path))
            doc.Saved = True
            doc.Close()
        except Exception:
            pass

    def quit(self):
        try:
            self.app.ScreenUpdating = True
        except Exception:
            pass
        try:
            self.app.Quit()
        except Exception:
            pass


class Canvas:
    def __init__(self, session, page, w_in, h_in, print_w_in=6.25):
        self.s = session
        self.page = page
        self.W = float(w_in)
        self.H = float(h_in)
        self.print_w = float(print_w_in)
        self.scale_to_print = print_w_in / float(w_in)
        self.fonts = {}
        for fn in ['Arial', 'Times New Roman', 'Calibri', 'Segoe UI Symbol']:
            for f in session.app.ActiveDocument.Fonts:
                if f.Name == fn:
                    self.fonts[fn] = str(int(f.ID))
                    break
        self._pil_cache = {}

    def pil_font(self, pt, italic=False, bold=False, font='Times New Roman'):
        if font == 'Arial':
            path = r'C:\Windows\Fonts\arialbi.ttf' if (italic and bold) else (
                r'C:\Windows\Fonts\arialbd.ttf' if bold else (r'C:\Windows\Fonts\ariali.ttf' if italic else r'C:\Windows\Fonts\arial.ttf'))
        else:
            path = FONT_FILES[(italic, bold)]
        key = (path, round(pt, 3))
        if key not in self._pil_cache:
            px = max(8, int(round(pt * 8)))
            self._pil_cache[key] = (ImageFont.truetype(path, px), px)
        f, px = self._pil_cache[key]
        return f, px

    def measure(self, text, pt, italic=False, bold=False, font='Times New Roman'):
        if not text:
            return 0.0
        f, px = self.pil_font(pt, italic, bold, font)
        # width in points = getlength * (pt / px), inches = / 72
        return float(f.getlength(text)) * pt / px / 72.0

    # ---------------- primitives ----------------
    def box(self, x, y, w, h, fill='white', line=None, lw=1.2, radius=0.0, dash=1,
            text=None, size=14, bold=False, italic=False, color='ink', font='Arial',
            align='center', valign='middle', trans=0, line_trans=0, pad=0.05, line_spacing=None):
        sh = self.page.DrawRectangle(float(x), float(y), float(x + w), float(y + h))
        if text is not None:
            sh.Text = str(text)
        ha = {'left': '0', 'center': '1', 'right': '2'}[align]
        va = {'top': '0', 'middle': '1', 'bottom': '2'}[valign]
        props = [
            ('Width', f'{w:.5f} in'), ('Height', f'{h:.5f} in'),
            ('PinX', f'{x + w / 2:.5f} in'), ('PinY', f'{y + h / 2:.5f} in'),
            ('FillPattern', '0' if fill is None else '1'),
            ('FillForegnd', rgb(fill) if fill else 'RGB(255,255,255)'),
            ('FillForegndTrans', f'{trans}%'),
            ('LinePattern', '0' if line is None else str(dash)),
            ('LineColor', rgb(line) if line else 'RGB(0,0,0)'),
            ('LineWeight', f'{lw:.3f} pt'),
            ('LineColorTrans', f'{line_trans}%'),
            ('Rounding', f'{radius:.4f} in'),
            ('ShdwPattern', '0'),
            ('LeftMargin', f'{pad:.4f} in'), ('RightMargin', f'{pad:.4f} in'),
            ('TopMargin', f'{max(0.01, pad*0.55):.4f} in'), ('BottomMargin', f'{max(0.01, pad*0.55):.4f} in'),
            ('Para.HorzAlign', ha), ('VerticalAlign', va),
            ('Char.Font', self.fonts.get(font, self.fonts['Arial'])),
            ('Char.AsianFont', self.fonts.get(font, self.fonts['Arial'])),
            ('Char.ComplexScriptFont', self.fonts.get(font, self.fonts['Arial'])),
            ('LocalizeFont', '0'),
            ('Char.Size', f'{size:.3f} pt'),
            ('Char.Style', str((1 if bold else 0) | (2 if italic else 0))),
            ('Char.Color', rgb(color)),
        ]
        sp = line_spacing if line_spacing is not None else size * 1.16
        props.append(('Para.SpLine', f'{sp:.3f} pt'))
        self.s.set_batch(sh, props)
        return sh

    def rect(self, x, y, w, h, fill='white', line=None, lw=1.2, dash=1, trans=0):
        return self.box(x, y, w, h, fill=fill, line=line, lw=lw, dash=dash, radius=0, trans=trans, pad=0.0)

    def text(self, x, y, w, h, s, size=14, bold=False, italic=False, color='ink', font='Arial',
             align='center', valign='middle', angle=0, pad=0.01, line_spacing=None):
        return self._text_impl(x, y, w, h, s, size, bold, italic, color, font, align, valign, angle, pad, line_spacing)

    def _text_impl(self, x, y, w, h, s, size, bold, italic, color, font, align, valign, angle, pad, line_spacing):
        ha = {'left': '0', 'center': '1', 'right': '2'}[align]
        va = {'top': '0', 'middle': '1', 'bottom': '2'}[valign]
        s_str = str(s)
        w_use = float(w)
        if not angle:
            # Prevent Visio auto word-wrap by making inner width exceed widest explicit line width by ~5% + margin
            lines = s_str.split('\n')
            max_tw = max([self.measure(ln, size, italic, bold, font) for ln in lines] + [0.0])
            need_w = max_tw * 1.05 + 2.0 * pad + 0.04
            if need_w > w_use:
                w_use = need_w
            if align == 'left':
                x_draw = float(x)
            elif align == 'center':
                x_draw = float(x + w / 2.0 - w_use / 2.0)
            else:
                x_draw = float(x + w - w_use)
        else:
            x_draw = float(x)
        sh = self.page.DrawRectangle(float(x_draw), float(y), float(x_draw + w_use), float(y + h))
        sh.Text = s_str
        props = [
            ('Width', f'{w_use:.5f} in'), ('Height', f'{h:.5f} in'),
            ('PinX', f'{x_draw + w_use / 2:.5f} in'), ('PinY', f'{y + h / 2:.5f} in'),
            ('FillPattern', '0'), ('LinePattern', '0'),
            ('LeftMargin', f'{pad:.4f} in'), ('RightMargin', f'{pad:.4f} in'),
            ('TopMargin', '0 in'), ('BottomMargin', '0 in'),
            ('Para.HorzAlign', ha), ('VerticalAlign', va),
            ('Char.Font', self.fonts.get(font, self.fonts['Arial'])),
            ('Char.AsianFont', self.fonts.get(font, self.fonts['Arial'])),
            ('Char.ComplexScriptFont', self.fonts.get(font, self.fonts['Arial'])),
            ('LocalizeFont', '0'),
            ('Char.Size', f'{size:.3f} pt'),
            ('Char.Style', str((1 if bold else 0) | (2 if italic else 0))),
            ('Char.Color', rgb(color)),
        ]
        if line_spacing is not None:
            sp = line_spacing
            props.append(('Para.SpLine', f'{sp:.3f} pt'))
        if angle:
            props.append(('Angle', f'{angle:.3f} deg'))
        self.s.set_batch(sh, props)
        return sh

    def oval(self, cx, cy, w, h, fill='white', line=None, lw=1.2, dash=1, trans=0):
        sh = self.page.DrawOval(float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2))
        props = [
            ('Width', f'{w:.5f} in'), ('Height', f'{h:.5f} in'),
            ('PinX', f'{cx:.5f} in'), ('PinY', f'{cy:.5f} in'),
            ('FillPattern', '0' if fill is None else '1'),
            ('FillForegnd', rgb(fill) if fill else 'RGB(255,255,255)'),
            ('FillForegndTrans', f'{trans}%'),
            ('LinePattern', '0' if line is None else str(dash)),
            ('LineColor', rgb(line) if line else 'RGB(0,0,0)'),
            ('LineWeight', f'{lw:.3f} pt'),
        ]
        self.s.set_batch(sh, props)
        return sh

    def circle(self, cx, cy, r, fill='white', line=None, lw=1.2, dash=1, trans=0):
        return self.oval(cx, cy, 2 * r, 2 * r, fill=fill, line=line, lw=lw, dash=dash, trans=trans)

    def line(self, x1, y1, x2, y2, color='ink', lw=1.4, dash=1, arrow_end=0, arrow_start=0, arrow_size=2, round_cap=True):
        sh = self.page.DrawLine(float(x1), float(y1), float(x2), float(y2))
        props = [
            ('LineColor', rgb(color) if color else 'RGB(0,0,0)'),
            ('LineWeight', f'{lw:.3f} pt'),
            ('LinePattern', '0' if color is None else str(dash)),
            ('EndArrow', str(arrow_end)), ('BeginArrow', str(arrow_start)),
            ('EndArrowSize', str(arrow_size)), ('BeginArrowSize', str(arrow_size)),
        ]
        if round_cap:
            props.append(('LineCap', '1'))
        self.s.set_batch(sh, props)
        return sh

    def poly(self, pts, fill=None, line_color='ink', lw=1.3, dash=1, trans=0, closed=False, arrow_end=0, arrow_size=2):
        if len(pts) < 2:
            return None
        arr = []
        seq = list(pts)
        if closed and len(seq) >= 3:
            if abs(seq[0][0] - seq[-1][0]) > 1e-6 or abs(seq[0][1] - seq[-1][1]) > 1e-6:
                seq.append(seq[0])
        for px, py in seq:
            arr.extend([float(px), float(py)])
        sh = self.page.DrawPolyline(array.array('f', arr), 0)
        props = []
        if closed:
            props.append(('Geometry1.NoFill', '0' if fill else '1'))
        props += [
            ('FillPattern', '0' if (not closed or not fill) else '1'),
            ('FillForegnd', rgb(fill) if fill else 'RGB(255,255,255)'),
            ('FillForegndTrans', f'{trans}%'),
            ('LinePattern', '0' if line_color is None else str(dash)),
            ('LineColor', rgb(line_color) if line_color else 'RGB(0,0,0)'),
            ('LineWeight', f'{lw:.3f} pt'),
            ('EndArrow', str(arrow_end)), ('EndArrowSize', str(arrow_size)),
            ('LineCap', '1'),
        ]
        self.s.set_batch(sh, props)
        return sh

    def arrow(self, pts, color='ink', lw=1.6, dash=1, head=13, size=2):
        if len(pts) == 2:
            return self.line(pts[0][0], pts[0][1], pts[1][0], pts[1][1], color=color, lw=lw, dash=dash,
                             arrow_end=head, arrow_size=size)
        if len(pts) < 2:
            return None
        if len(pts) > 2:
            self.poly(pts[:-1], fill=None, line_color=color, lw=lw, dash=dash, closed=False)
        return self.line(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw, dash=dash,
                         arrow_end=head, arrow_size=size)

    def marker(self, cx, cy, r, kind='circle', fill='blue', line='white', lw=0.9):
        if kind == 'circle':
            return self.circle(cx, cy, r, fill=fill, line=line, lw=lw)
        if kind == 'square':
            return self.box(cx - r, cy - r, 2 * r, 2 * r, fill=fill, line=line, lw=lw, radius=0, pad=0)
        if kind == 'diamond':
            return self.poly([(cx, cy + r * 1.25), (cx + r * 1.15, cy), (cx, cy - r * 1.25), (cx - r * 1.15, cy)],
                             fill=fill, line_color=line, lw=lw, closed=True)
        if kind == 'triangle':
            return self.poly([(cx, cy + r * 1.25), (cx + r * 1.15, cy - r), (cx - r * 1.15, cy - r)],
                             fill=fill, line_color=line, lw=lw, closed=True)
        return self.circle(cx, cy, r, fill=fill, line=line, lw=lw)

    def picture(self, path, x, y, w, h, border='gray_line', border_lw=1.2):
        """Insert raster picture preserving exact aspect ratio (contain fit inside x,y,w,h). Returns placed (px,py,pw,ph)."""
        with Image.open(path) as im:
            iw, ih = im.size
        ar = iw / ih
        box_ar = w / h
        if ar > box_ar:
            pw = w
            ph = w / ar
            px = x
            py = y + (h - ph) / 2
        else:
            ph = h
            pw = h * ar
            px = x + (w - pw) / 2
            py = y
        sh = self.page.Import(str(path))
        cx, cy = px + pw / 2, py + ph / 2
        self.s.set_batch(sh, [
            ('Width', f'{pw:.5f} in'), ('Height', f'{ph:.5f} in'),
            ('PinX', f'{cx:.5f} in'), ('PinY', f'{cy:.5f} in'),
            ('LinePattern', '0'), ('ShdwPattern', '0'),
        ])
        if border:
            self.box(px, py, pw, ph, fill=None, line=border, lw=border_lw, radius=0, pad=0)
        return px, py, pw, ph

    def panel_tag(self, x, y, tag, title, color='ink', size=18):
        """Nature/Applied Energy style panel header: bold lowercase letter + bold title, y = baseline."""
        wt = self.measure(tag, size, bold=True, font='Arial')
        self.text(x, y - 0.16, wt + 0.12, size / 72 * 1.5, tag, size=size, bold=True, color=color, font='Arial', align='left')
        self.text(x + wt + 0.14, y - 0.16, 11.5, size / 72 * 1.5, title, size=size - 1, bold=True, color=color, font='Arial', align='left')

    def stage_box(self, x, y, w, h, tag, title, accent='blue', fill='blue_fill', dashed=False, lw=1.4, header_size=17):
        """Applied Energy stage container: colored rounded box + top-left colored title pill/tag."""
        self.box(x, y, w, h, fill=fill, line=accent, lw=lw, radius=0.14, dash=(2 if dashed else 1), pad=0.08)
        txt = (f'{tag}   {title}' if tag else title)
        avail = w - 0.40
        fs = float(header_size)
        while fs > 13.0 and self.measure(txt, fs, bold=True, font='Arial') > avail:
            fs -= 0.25
        self.box(x + 0.10, y + h - 0.54, w - 0.20, 0.44, fill=accent, line=None, radius=0.09, pad=0.06,
                 text=txt, size=fs, bold=True, color='white', align='left')

    # ---------------- Formula layout engine (mini-LaTeX -> native Visio text runs & lines) ----------------
    def _parse(self, s):
        """Tokenize mini-LaTeX string into nodes: ('str', text), ('up', word), ('sp', None),
        ('grp', seq), ('sub', seq), ('sup', seq), ('frac', (num, den)), ('sqrt', seq), ('hat', seq), ('bar', seq)."""
        for k in sorted(SYMBOL_MAP.keys(), key=len, reverse=True):
            s = s.replace(k, SYMBOL_MAP[k])
        s = s.replace(r'\,', ' ').replace(r'\;', ' ').replace(r'\!', '')
        n = len(s)
        state = {'pos': 0}

        def parse_group():
            p = state['pos']
            while p < n and s[p] == ' ':
                p += 1
            state['pos'] = p
            if p < n and s[p] == '{':
                state['pos'] += 1
                seq = parse_seq('}')
                if state['pos'] < n and s[state['pos']] == '}':
                    state['pos'] += 1
                return seq
            if p < n:
                ch = s[p]
                state['pos'] += 1
                # Re-tokenize the single character (handles symbol glyphs or plain letters/digits)
                return [('str', ch)]
            return []

        def parse_seq(stop=None):
            out = []
            buf = ''

            def flush():
                nonlocal buf
                if buf:
                    out.append(('str', buf))
                    buf = ''

            while state['pos'] < n:
                ch = s[state['pos']]
                if stop and ch == stop:
                    break
                if ch == ' ':
                    flush()
                    out.append(('sp', None))
                    state['pos'] += 1
                    continue
                if ch == '}':
                    # unmatched closing brace -> literal skip
                    state['pos'] += 1
                    continue
                if s.startswith(r'\frac', state['pos']):
                    flush()
                    state['pos'] += 5
                    out.append(('frac', (parse_group(), parse_group())))
                    continue
                if s.startswith(r'\sqrt', state['pos']):
                    flush()
                    state['pos'] += 5
                    out.append(('sqrt', parse_group()))
                    continue
                if s.startswith(r'\hat', state['pos']):
                    flush()
                    state['pos'] += 4
                    out.append(('hat', parse_group()))
                    continue
                if s.startswith(r'\bar', state['pos']):
                    flush()
                    state['pos'] += 4
                    out.append(('bar', parse_group()))
                    continue
                if ch == '{':
                    flush()
                    state['pos'] += 1
                    sub = parse_seq('}')
                    if state['pos'] < n and s[state['pos']] == '}':
                        state['pos'] += 1
                    out.append(('grp', sub))
                    continue
                if ch in ('_', '^'):
                    flush()
                    kind = 'sub' if ch == '_' else 'sup'
                    state['pos'] += 1
                    out.append((kind, parse_group()))
                    continue
                matched = None
                for fn in FUNCS:
                    if s.startswith(fn, state['pos']):
                        end_p = state['pos'] + len(fn)
                        if end_p == n or not s[end_p].isalpha():
                            matched = fn
                            break
                if matched:
                    flush()
                    out.append(('up', matched))
                    state['pos'] += len(matched)
                    continue
                # Group plain characters (stop at special markup or spaces handled above)
                if ch in ('\\',):
                    # unknown backslash command: emit following letters upright as literal text
                    state['pos'] += 1
                    start_p = state['pos']
                    while state['pos'] < n and s[state['pos']].isalpha():
                        state['pos'] += 1
                    buf += s[start_p:state['pos']]
                    continue
                buf += ch
                state['pos'] += 1
            flush()
            return out

        return parse_seq()

    def _classify_char(self, ch):
        if ch in SYMBOL_FONT_CHARS:
            return ('sym', False, False, 'Segoe UI Symbol')
        if ch in GREEK_LOWER:
            return ('greek', True, False, 'Times New Roman')
        if ch in GREEK_UPPER:
            return ('greek', False, False, 'Times New Roman')
        if ('a' <= ch <= 'z') or ('A' <= ch <= 'Z') or ch in 'ŷ':
            return ('lat', True, False, 'Times New Roman')
        return ('num', False, False, 'Times New Roman')

def _layout_local(self, nodes, pt, bold=False):
    """Return (items_local, width, height_above, depth_below) where items are in local coords relative to baseline (0,0)."""
    pt_in = pt / 72.0
    items = []
    cur = 0.0
    max_up = 0.75 * pt_in
    max_dn = 0.22 * pt_in

    def add_run(txt, ital, bld, fname, x, base, p):
        w = self.measure(txt, p, ital, bld, fname)
        items.append(('text', x, base, txt, p, ital, bld, fname))
        nonlocal max_up, max_dn
        max_up = max(max_up, base + 0.70 * (p / 72.0))
        max_dn = max(max_dn, -(base - 0.21 * (p / 72.0)))
        return w

    i = 0
    while i < len(nodes):
        nd = nodes[i]
        typ = nd[0]
        if typ == 'sp':
            cur += 0.25 * pt_in
            i += 1
            continue
        if typ == 'str':
            txt = nd[1]
            j = 0
            while j < len(txt):
                st = self._classify_char(txt[j])
                k = j + 1
                while k < len(txt) and self._classify_char(txt[k]) == st:
                    k += 1
                subtxt = txt[j:k]
                _, ital, bld, fname = st
                # italic single letter gets tiny italic correction
                pad = 0.006 if (ital and len(subtxt) == 1) else 0.0
                cur += add_run(subtxt, ital, bld or bold, fname, cur, 0.0, pt) + pad
                j = k
            i += 1
            continue
        if typ == 'up':
            cur += add_run(nd[1], False, bold, 'Times New Roman', cur, 0.0, pt)
            i += 1
            continue
        if typ == 'grp':
            sub, gw, up, dn = _layout_local(self, nd[1], pt, bold)
            for it in sub:
                items.append(_shift_local(it, cur, 0.0))
            cur += gw
            max_up = max(max_up, up)
            max_dn = max(max_dn, dn)
            i += 1
            continue
        if typ in ('sub', 'sup'):
            spt = pt * 0.70
            sbase = -0.21 * pt_in if typ == 'sub' else 0.43 * pt_in
            sub, sw, up, dn = _layout_local(self, nd[1], spt, bold)
            for it in sub:
                items.append(_shift_local(it, cur, sbase))
            cur += sw + (0.022 if sw > 0.18 else 0.01)
            max_up = max(max_up, up + sbase)
            max_dn = max(max_dn, dn - sbase)
            i += 1
            continue
        if typ == 'frac':
            num, den = nd[1]
            fpt = pt * 0.84
            nitems, nw, nup, ndn = _layout_local(self, num, fpt, bold)
            ditems, dw, dup, ddn = _layout_local(self, den, fpt, bold)
            fw = max(nw, dw) + 0.13
            bar_y = 0.11 * pt_in
            num_base = bar_y + 0.14 * pt_in + ndn
            den_base = bar_y - 0.14 * pt_in - dup
            nx = (fw - nw) / 2.0
            dxn = (fw - dw) / 2.0
            for it in nitems:
                items.append(_shift_local(it, cur + nx, num_base))
            for it in ditems:
                items.append(_shift_local(it, cur + dxn, den_base))
            items.append(('line', cur - 0.02, bar_y, cur + fw + 0.02, bar_y, max(1.15, pt * 0.085)))
            cur += fw + 0.02
            max_up = max(max_up, num_base + nup)
            max_dn = max(max_dn, -(den_base - ddn))
            i += 1
            continue
        if typ == 'sqrt':
            inner, iw, iup, idn = _layout_local(self, nd[1], pt, bold)
            rw = 0.36 * pt_in
            inner_x = rw + 0.02
            top_y = max(iup, 0.72 * pt_in) + 0.07 * pt_in
            for it in inner:
                items.append(_shift_local(it, cur + inner_x, 0.0))
            lw = max(1.35, pt * 0.09)
            x_end = cur + inner_x + iw + 0.05
            # Single continuous radical hook + vinculum polyline (native vector, exact connection)
            # Encode as special 'polyline' item
            items.append(('radical', cur, top_y, cur + 0.12 * pt_in, -0.13 * pt_in,
                          cur + rw, top_y, x_end, top_y, lw))
            cur += inner_x + iw + 0.06
            max_up = max(max_up, top_y + 0.03 * pt_in)
            max_dn = max(max_dn, idn + 0.14 * pt_in)
            i += 1
            continue
        if typ in ('bar', 'hat'):
            inner, iw, iup, idn = _layout_local(self, nd[1], pt, bold)
            for it in inner:
                items.append(_shift_local(it, cur, 0.0))
            if typ == 'bar':
                by = max(iup, 0.50 * pt_in) + 0.11 * pt_in
                items.append(('line', cur + 0.005, by, cur + max(iw - 0.005, 0.01), by, max(1.2, pt * 0.085)))
                max_up = max(max_up, by + 0.05 * pt_in)
            else:
                cy = max(iup, 0.46 * pt_in) + 0.09 * pt_in
                cw = 0.28 * pt_in
                ch = 0.18 * pt_in
                cx = cur + iw / 2.0
                lw = max(1.25, pt * 0.095)
                items.append(('line', cx - cw / 2, cy, cx, cy + ch, lw))
                items.append(('line', cx, cy + ch, cx + cw / 2, cy, lw))
                max_up = max(max_up, cy + ch + 0.05 * pt_in)
            cur += iw + 0.01
            max_dn = max(max_dn, idn)
            i += 1
            continue
        i += 1
    return items, cur, max_up, max_dn


def _shift_local(it, dx, dy):
    if it[0] == 'text':
        _, x, base, txt, p, ital, bld, fname = it
        return ('text', x + dx, base + dy, txt, p, ital, bld, fname)
    elif it[0] == 'line':
        _, x1, y1, x2, y2, lw = it
        return ('line', x1 + dx, y1 + dy, x2 + dx, y2 + dy, lw)
    elif it[0] == 'radical':
        _, a, b, c, d, e, f, g, h, lw = it
        return ('radical', a + dx, b + dy, c + dx, d + dy, e + dx, f + dy, g + dx, h + dy, lw)


def _formula_clean(self, x, y_base, expr, size=15, color='ink', align='left', bold=False):
    expr = expr.replace(r'\left', '').replace(r'\right', '')
    nodes = self._parse(expr)
    local_items, w, _, _ = _layout_local(self, nodes, size, bold)
    x0 = x if align == 'left' else (x - w / 2.0 if align == 'center' else x - w)
    for it in local_items:
        if it[0] == 'text':
            _, dx, dbase, txt, pt, ital, bld, fname = it
            bw = self.measure(txt, pt, ital, bld, fname) + 0.05
            bh = max(0.30, 1.35 * pt / 72.0)
            piny = y_base + dbase + 0.3035 * pt / 72.0
            # Use native textbox then override all font slots including Asian font for Greek
            sh = self.page.DrawRectangle(float(x0 + dx - 0.003), float(piny - bh / 2.0),
                                         float(x0 + dx - 0.003 + bw), float(piny + bh / 2.0))
            sh.Text = txt
            fid = self.fonts.get(fname, self.fonts['Times New Roman'])
            self.s.set_batch(sh, [
                ('Width', f'{bw:.5f} in'), ('Height', f'{bh:.5f} in'),
                ('PinX', f'{x0 + dx - 0.003 + bw / 2.0:.5f} in'), ('PinY', f'{piny:.5f} in'),
                ('FillPattern', '0'), ('LinePattern', '0'),
                ('LeftMargin', '0 in'), ('RightMargin', '0 in'), ('TopMargin', '0 in'), ('BottomMargin', '0 in'),
                ('Para.HorzAlign', '0'), ('VerticalAlign', '1'),
                ('Char.Font', fid), ('Char.AsianFont', fid), ('Char.ComplexScriptFont', fid), ('LocalizeFont', '0'),
                ('Char.Size', f'{pt:.3f} pt'),
                ('Char.Style', str((1 if bld else 0) | (2 if ital else 0))),
                ('Char.Color', rgb(color)),
            ])
        elif it[0] == 'line':
            _, x1, y1, x2, y2, lw = it
            self.line(x0 + x1, y_base + y1, x0 + x2, y_base + y2, color=color, lw=lw, dash=1, round_cap=True)
        elif it[0] == 'radical':
            _, x0a, y0a, x1a, y1a, x2a, y2a, x3a, y3a, lw = it
            self.poly([(x0 + x0a, y_base + y0a), (x0 + x1a, y_base + y1a),
                       (x0 + x2a, y_base + y2a), (x0 + x3a, y_base + y3a)],
                      fill=None, line_color=color, lw=lw, dash=1, closed=False)
    return w


Canvas.formula = _formula_clean


# ---------------- Polygon / polyline clipping (Sutherland-Hodgman & Liang-Barsky) ----------------
def clip_polygon(poly, x0, y0, x1, y1):
    """Clip list of (x,y) to rectangle [x0,x1]x[y0,y1]."""
    if len(poly) < 3:
        return []
    pts = list(poly)
    edges = [
        (lambda p: p[0] >= x0, lambda a, b: (x0, a[1] + (b[1] - a[1]) * (x0 - a[0]) / (b[0] - a[0]) if b[0] != a[0] else a[1])),
        (lambda p: p[0] <= x1, lambda a, b: (x1, a[1] + (b[1] - a[1]) * (x1 - a[0]) / (b[0] - a[0]) if b[0] != a[0] else a[1])),
        (lambda p: p[1] >= y0, lambda a, b: (a[0] + (b[0] - a[0]) * (y0 - a[1]) / (b[1] - a[1]) if b[1] != a[1] else a[0], y0)),
        (lambda p: p[1] <= y1, lambda a, b: (a[0] + (b[0] - a[0]) * (y1 - a[1]) / (b[1] - a[1]) if b[1] != a[1] else a[0], y1)),
    ]
    for inside, inter in edges:
        out = []
        n = len(pts)
        if n == 0:
            break
        for i in range(n):
            cur_p = pts[i]
            prev_p = pts[i - 1]
            cin, pin = inside(cur_p), inside(prev_p)
            if cin:
                if not pin:
                    out.append(inter(prev_p, cur_p))
                out.append(cur_p)
            elif pin:
                out.append(inter(prev_p, cur_p))
        pts = out
    return pts if len(pts) >= 3 else []


def clip_polyline_segments(xs, ys, x0, y0, x1, y1):
    """Liang-Barsky segment clipping; returns list of lists of (x,y) polylines in data coordinates."""
    segs = []
    for i in range(len(xs) - 1):
        ax, ay = xs[i], ys[i]
        bx, by = xs[i + 1], ys[i + 1]
        if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (ax, ay, bx, by)):
            continue
        dx, dy = bx - ax, by - ay
        p = [-dx, dx, -dy, dy]
        q = [ax - x0, x1 - ax, ay - y0, y1 - ay]
        u1, u2 = 0.0, 1.0
        ok = True
        for pi, qi in zip(p, q):
            if abs(pi) < 1e-12:
                if qi < 0:
                    ok = False
                    break
            else:
                r = qi / pi
                if pi < 0:
                    if r > u2:
                        ok = False
                        break
                    if r > u1:
                        u1 = r
                else:
                    if r < u1:
                        ok = False
                        break
                    if r < u2:
                        u2 = r
        if not ok:
            continue
        nx0, ny0 = ax + u1 * dx, ay + u1 * dy
        nx1, ny1 = ax + u2 * dx, ay + u2 * dy
        if segs and math.hypot(segs[-1][-1][0] - nx0, segs[-1][-1][1] - ny0) < 1e-7:
            segs[-1].append((nx1, ny1))
        else:
            segs.append([(nx0, ny0), (nx1, ny1)])
    return segs


class PlotBox:
    """Native Visio chart axes with coordinate mapping and data drawing helpers."""
    def __init__(self, cv, x, y, w, h, xlim, ylim, xticks=None, yticks=None, logx=False,
                 xlabel='', ylabel='', title='', title_color='ink', tick_size=13.5, label_size=14.5,
                 xfmt=None, yfmt=None, grid_x=False, grid_y=True):
        self.cv = cv
        self.x, self.y, self.w, self.h = x, y, w, h
        self.x0, self.x1 = xlim
        self.y0, self.y1 = ylim
        self.logx = logx
        self.xticks = xticks if xticks is not None else []
        self.yticks = yticks if yticks is not None else []
        self.xlabel, self.ylabel, self.title = xlabel, ylabel, title
        self.title_color = title_color
        self.tick_size, self.label_size = tick_size, label_size
        self.xfmt = xfmt or (lambda v: f'{v:g}')
        self.yfmt = yfmt or (lambda v: f'{v:g}')
        self.grid_x, self.grid_y = grid_x, grid_y

    def X(self, xv):
        if self.logx:
            a, b = math.log10(self.x0), math.log10(self.x1)
            t = (math.log10(max(xv, 1e-12)) - a) / (b - a)
        else:
            t = (xv - self.x0) / (self.x1 - self.x0)
        return self.x + t * self.w

    def Y(self, yv):
        t = (yv - self.y0) / (self.y1 - self.y0)
        return self.y + t * self.h

    def frame(self, ylim_grid=True, spine_top=False, spine_right=False):
        cv = self.cv
        for yv in self.yticks:
            yy = self.Y(yv)
            if yy < self.y - 1e-6 or yy > self.y + self.h + 1e-6:
                continue
            cv.line(self.x, yy, self.x + self.w, yy, color='grid', lw=0.85, dash=1, round_cap=False)
        if self.grid_x:
            for xv in self.xticks:
                xx = self.X(xv)
                if self.x - 1e-6 <= xx <= self.x + self.w + 1e-6:
                    cv.line(xx, self.y, xx, self.y + self.h, color='grid', lw=0.85, dash=1, round_cap=False)
        # spines
        cv.line(self.x, self.y, self.x, self.y + self.h, color='axis', lw=1.5, round_cap=False)
        cv.line(self.x, self.y, self.x + self.w, self.y, color='axis', lw=1.5, round_cap=False)
        if spine_top:
            cv.line(self.x, self.y + self.h, self.x + self.w, self.y + self.h, color='axis', lw=1.2, round_cap=False)
        if spine_right:
            cv.line(self.x + self.w, self.y, self.x + self.w, self.y + self.h, color='axis', lw=1.2, round_cap=False)
        # tick marks
        for yv in self.yticks:
            yy = self.Y(yv)
            if self.y - 1e-6 <= yy <= self.y + self.h + 1e-6:
                cv.line(self.x - 0.08, yy, self.x, yy, color='axis', lw=1.3, round_cap=False)
        for xv in self.xticks:
            xx = self.X(xv)
            if self.x - 1e-6 <= xx <= self.x + self.w + 1e-6:
                cv.line(xx, self.y - 0.08, xx, self.y, color='axis', lw=1.3, round_cap=False)

    def labels(self, title_dy=0.16, xlab_dy=0.0, ylab_dx=None):
        cv = self.cv
        max_tw = 0.0
        for yv in self.yticks:
            yy = self.Y(yv)
            if self.y - 1e-6 <= yy <= self.y + self.h + 1e-6:
                sv = self.yfmt(yv)
                tw = cv.measure(sv, self.tick_size, font='Arial') + 0.06
                max_tw = max(max_tw, tw)
                cv.text(self.x - 0.14 - tw, yy - 0.15, tw + 0.04, 0.30, sv, size=self.tick_size,
                        color='ink', font='Arial', align='right', valign='middle', pad=0)
        for xv in self.xticks:
            xx = self.X(xv)
            if self.x - 1e-6 <= xx <= self.x + self.w + 1e-6:
                sv = self.xfmt(xv)
                tw = cv.measure(sv, self.tick_size, font='Arial') + 0.10
                cv.text(xx - tw / 2.0, self.y - 0.42, tw, 0.28, sv, size=self.tick_size,
                        color='ink', font='Arial', align='center', valign='middle', pad=0)
        if self.xlabel:
            cv.text(self.x, self.y - 0.83 - xlab_dy, self.w, 0.30, self.xlabel, size=self.label_size,
                    color='ink', font='Arial', align='center', valign='middle', pad=0)
        if self.ylabel:
            span = min(self.h, max(1.0, self.h))
            # Rotated box thickness after 90 deg rotation is its height (0.36); place left of widest tick label with margin
            cx = (self.x - (0.14 + max_tw + 0.40)) if ylab_dx is None else (self.x - ylab_dx)
            cy = self.y + self.h / 2.0
            cv.text(cx - span / 2.0, cy - 0.18, span, 0.36, self.ylabel, size=self.label_size,
                    color='ink', font='Arial', align='center', valign='middle', angle=90, pad=0)
        if self.title:
            cv.text(self.x, self.y + self.h + title_dy, self.w, 0.34, self.title, size=self.label_size + 0.5,
                    bold=True, color=self.title_color, font='Arial', align='left', valign='middle', pad=0)

    def line(self, xs, ys, color='teal', lw=2.2, dash=1):
        segs = clip_polyline_segments(xs, ys, self.x0, self.y0, self.x1, self.y1)
        for sg in segs:
            pts = [(self.X(px), self.Y(py)) for px, py in sg]
            self.cv.poly(pts, fill=None, line_color=color, lw=lw, dash=dash)

    def band(self, xs, ylo, yhi, fill='teal_mid', trans=65, line_color=None):
        poly = list(zip(xs, yhi)) + list(zip(reversed(xs), reversed(ylo)))
        cp = clip_polygon(poly, self.x0, self.y0, self.x1, self.y1)
        if len(cp) >= 3:
            self.cv.poly([(self.X(px), self.Y(py)) for px, py in cp], fill=fill, line_color=line_color,
                         lw=0.8, trans=trans, closed=True)

    def vline(self, xv, color='ink', lw=1.2, dash=2):
        xx = self.X(xv)
        self.cv.line(xx, self.y, xx, self.y + self.h, color=color, lw=lw, dash=dash)

    def hline(self, yv, color='ink', lw=1.2, dash=2):
        yy = self.Y(yv)
        self.cv.line(self.x, yy, self.x + self.w, yy, color=color, lw=lw, dash=dash)

    def scatter(self, xs, ys, r=0.06, kind='circle', fill='blue', line='white', lw=0.8):
        for xv, yv in zip(xs, ys):
            if self.x0 - 1e-9 <= xv <= self.x1 + 1e-9 and self.y0 - 1e-9 <= yv <= self.y1 + 1e-9:
                self.cv.marker(self.X(xv), self.Y(yv), r, kind=kind, fill=fill, line=line, lw=lw)

    def bar_v(self, xv, val, width, fill='blue', line=None, lw=0.8, base=0.0, trans=0):
        x1 = self.X(xv - width / 2.0)
        x2 = self.X(xv + width / 2.0)
        yb = self.Y(max(self.y0, min(self.y1, base)))
        yt = self.Y(max(self.y0, min(self.y1, val)))
        by = min(yb, yt)
        bh = abs(yt - yb)
        if bh > 1e-4:
            self.cv.box(x1, by, x2 - x1, bh, fill=fill, line=line, lw=lw, radius=0, trans=trans, pad=0)

    def bar_h(self, yv, val, height, fill='blue', line=None, lw=0.8, base=0.0, trans=0):
        y1 = self.Y(yv - height / 2.0)
        y2 = self.Y(yv + height / 2.0)
        xb = self.X(max(self.x0, min(self.x1, base)))
        xt = self.X(max(self.x0, min(self.x1, val)))
        bx = min(xb, xt)
        bw = abs(xt - xb)
        if bw > 1e-4:
            self.cv.box(bx, min(y1, y2), bw, abs(y2 - y1), fill=fill, line=line, lw=lw, radius=0, trans=trans, pad=0)


def legend_row(cv, items, x, y, size=13.5, gap=0.35, marker_r=0.065, line_w=0.42):
    """Draw horizontal legend: items = list of (label, color, style, dash) where style in ('line','patch','circle','diamond','square')."""
    cur = x
    for label, color, style, dash in items:
        if style == 'line':
            cv.line(cur, y, cur + line_w, y, color=color, lw=2.4, dash=dash)
            cur += line_w + 0.12
        elif style == 'patch':
            cv.box(cur, y - 0.10, line_w, 0.20, fill=color, line=None, pad=0)
            cur += line_w + 0.12
        else:
            cv.marker(cur + 0.12, y, marker_r, kind=style, fill=color, line='white', lw=0.8)
            cur += 0.36
        w = cv.measure(label, size, font='Arial') + 0.08
        cv.text(cur, y - 0.13, w, 0.26, label, size=size, color='ink', font='Arial', align='left')
        cur += w + gap
    return cur
