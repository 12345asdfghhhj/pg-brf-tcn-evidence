# -*- coding: utf-8 -*-
"""Offline dry-run harness for all figure builders (no Visio COM needed)."""
import sys
import time
import json
import traceback
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

from visio_lib import Canvas, PlotBox  # noqa: E402
from figure_manifest import FIGS  # noqa: E402


class MockShape:
    def __init__(self, *args):
        self.args = args

    def CellsU(self, name):
        class C:
            def FormulaU(self, v):
                pass
        return C()


class MockPage:
    def DrawRectangle(self, *a):
        return MockShape(*a)

    def DrawLine(self, *a):
        return MockShape(*a)

    def DrawOval(self, *a):
        return MockShape(*a)


class MockS:
    def set_batch(self, sh, props):
        pass


class MockCV:
    measure = Canvas.measure
    pil_font = Canvas.pil_font
    _parse = Canvas._parse
    _classify_char = Canvas._classify_char

    def __init__(self, W, H):
        self.W, self.H = float(W), float(H)
        self.page = MockPage()
        self.s = MockS()
        self.fonts = defaultdict(lambda: 1, {'Arial': 1, 'Times New Roman': 2})
        self._pil_cache = {}
        self.n_shapes = 0
        self.underscores = []
        self.outside = []

    def _check_bounds(self, tag, x, y, w, h, angle=0):
        if angle:
            return
        if x < -0.12 or y < -0.08 or (x + w) > self.W + 0.30 or (y + h) > self.H + 0.30:
            # Ignore auto-widening of text boxes (only check origin position for text)
            if tag != 'text' or x < -0.12 or y < -0.08 or x > self.W - 0.05 or y > self.H - 0.02:
                self.outside.append((tag, round(x, 2), round(y, 2), round(w, 2), round(h, 2)))

    def box(self, x, y, w, h, *a, **kw):
        self.n_shapes += 1
        t = kw.get('text', None)
        if isinstance(t, str) and '_' in t:
            self.underscores.append(t)
        self._check_bounds('box', x, y, w, h)
        return MockShape()

    def rect(self, x, y, w, h, *a, **kw):
        self.n_shapes += 1
        self._check_bounds('rect', x, y, w, h)
        return MockShape()

    def text(self, x, y, w, h, s, *a, **kw):
        self.n_shapes += 1
        if isinstance(s, str) and '_' in s:
            self.underscores.append(s)
        angle = kw.get('angle', 0)
        self._check_bounds('text', x, y, 0.1, h, angle)
        return MockShape()

    def line(self, *a, **kw):
        self.n_shapes += 1
        return MockShape()

    def poly(self, *a, **kw):
        self.n_shapes += 1
        return MockShape()

    def arrow(self, *a, **kw):
        self.n_shapes += 1
        return MockShape()

    def marker(self, *a, **kw):
        self.n_shapes += 1
        return MockShape()

    def circle(self, *a, **kw):
        self.n_shapes += 1
        return MockShape()

    def oval(self, *a, **kw):
        self.n_shapes += 1
        return MockShape()

    def formula(self, *a, **kw):
        self.n_shapes += 1
        return 1.0, MockShape()

    def picture(self, path, x, y, w, h, border='gray_line', border_lw=1.2):
        with Image.open(path) as im:
            iw, ih = im.size
        ar = iw / ih
        br = w / h
        if ar > br:
            pw, ph = w, w / ar
        else:
            ph, pw = h, h * ar
        px, py = x + (w - pw) / 2.0, y + (h - ph) / 2.0
        self.n_shapes += 1
        return px, py, pw, ph

    def stage_box(self, x, y, w, h, tag, title, accent='blue', fill='blue_fill', dashed=False, lw=1.4, header_size=17):
        self.box(x, y, w, h, fill=fill, line=accent, lw=lw, radius=0.14)
        from fig_helpers import tbox
        tbox(self, x + 0.12, y + h - 0.54, w - 0.24, 0.44, (f'{tag}  {title}' if tag else title),
             fill=accent, line=None, size=header_size, bold=True, color='white')


def main():
    pos = [a for a in sys.argv[1:] if not a.startswith('--')]
    sel = pos[0].split(',') if pos else [f['key'] for f in FIGS]
    strict = '--strict' in sys.argv
    D = json.loads((SCRIPTS.parent / 'work' / 'figure_data.json').read_text(encoding='utf-8'))
    T = np.load(SCRIPTS.parent / 'work' / 'tensor_example.npz')
    failed = []
    for f in FIGS:
        if f['key'] not in sel:
            continue
        t0 = time.time()
        try:
            mod = __import__(f['module'])
            fn = getattr(mod, f['func'])
            cv = MockCV(f['W'], f['H'])
            fn(cv, D, T)
            ok_flags = (not cv.underscores) and (not cv.outside)
            status = 'OK' if ok_flags else 'WARN'
            if strict and not ok_flags:
                status = 'FAIL'
                failed.append(f['key'])
            print(f"[{status}] {f['key']} ({time.time()-t0:.2f}s, calls={cv.n_shapes}, under={len(cv.underscores)}, outside={len(cv.outside)})")
            if cv.underscores:
                print('   underscores:', cv.underscores[:6])
            if cv.outside:
                print('   outside:', cv.outside[:6])
        except Exception as e:
            failed.append(f['key'])
            print(f"[FAIL] {f['key']}: {type(e).__name__}: {e}")
            traceback.print_exc()
    print('Dry-run finished. Failed:', failed)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
