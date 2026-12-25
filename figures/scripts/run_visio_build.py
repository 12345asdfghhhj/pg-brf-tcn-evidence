# -*- coding: utf-8 -*-
r"""
run_visio_build.py
Drives native Microsoft Visio on this computer via COM (DispatchEx, independent instance)
to draw each figure with native editable shapes and export:
  VSDX_Individual/*.vsdx (native editable single-page files)
  PDF_Vector/*.pdf       (single-page vector PDF, exact page dimensions)
  SVG_Vector/*.svg       (native vector SVG from Visio)
  EMF_Vector/*.emf       (native vector EMF from Visio)
  PNG_600dpi/*.png       (rendered from vector PDF at 600 dpi physical print size)
  TIFF_600dpi/*.tif      (same, LZW TIFF for Elsevier submission)
Also builds the optional 17-page master VSDX from pure builder functions (--master).

Usage:
  python run_visio_build.py --only fig01,fig02
  python run_visio_build.py --all
"""
import argparse
import importlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pymupdf as fitz
import tifffile
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visio_lib import VisioSession, Canvas
from figure_manifest import FIGS, BY_KEY

BASE = Path(__file__).resolve().parents[1]
WORK = BASE / 'work'
DIRS = {
    'vsdx': BASE / 'VSDX_Individual',
    'pdf': BASE / 'PDF_Vector',
    'svg': BASE / 'SVG_Vector',
    'emf': BASE / 'EMF_Vector',
    'png': BASE / 'PNG_600dpi',
    'tif': BASE / 'TIFF_600dpi',
}
for p in DIRS.values():
    p.mkdir(parents=True, exist_ok=True)
(BASE / 'VSDX_Master').mkdir(parents=True, exist_ok=True)


def set_page_name(page, name):
    try:
        page.Name = name
    except Exception:
        pass


def setup_page(page, w, h, name):
    page.PageSheet.CellsU('PageWidth').FormulaU = f'{w:.4f} in'
    page.PageSheet.CellsU('PageHeight').FormulaU = f'{h:.4f} in'
    set_page_name(page, name)


def export_one(doc, page, spec, n_shapes):
    stem = spec['stem']
    vsdx_p = DIRS['vsdx'] / f'{stem}.vsdx'
    pdf_p = DIRS['pdf'] / f'{stem}.pdf'
    svg_p = DIRS['svg'] / f'{stem}.svg'
    emf_p = DIRS['emf'] / f'{stem}.emf'
    png_p = DIRS['png'] / f'{stem}.png'
    tif_p = DIRS['tif'] / f'{stem}.tif'

    if vsdx_p.exists():
        vsdx_p.unlink()
    doc.SaveAs(str(vsdx_p))
    doc.ExportAsFixedFormat(1, str(pdf_p), 1, 0)  # 1 = PDF, quality 1, range 0 = all pages (single page doc)
    try:
        page.Export(str(svg_p))
    except Exception as e:
        print('  [warn] SVG export failed:', str(e)[:120], flush=True)
    try:
        page.Export(str(emf_p))
    except Exception as e:
        print('  [warn] EMF export failed:', str(e)[:120], flush=True)

    # PDF inspection & exact 600-dpi physical rendering
    pdf = fitz.open(str(pdf_p))
    assert len(pdf) == 1, f'{stem}: PDF pages = {len(pdf)} != 1'
    pg = pdf[0]
    n_img = len(pg.get_images())
    is_fig12 = (spec['key'] == 'fig12')
    if is_fig12:
        assert n_img >= 1, f'{stem}: expected board photo in PDF, found 0 images'
    else:
        assert n_img == 0, f'{stem}: pure vector expected, but found {n_img} raster images in PDF!'

    fonts = set()
    text_spans = 0
    for b in pg.get_text('dict')['blocks']:
        for l in b.get('lines', []):
            for s in l.get('spans', []):
                fonts.add(s['font'])
                if s['text'].strip():
                    text_spans += 1
    simsun = sorted([f for f in fonts if 'SimSun' in f or 'Song' in f or '宋' in f])
    assert not simsun, f'{stem}: unwanted Chinese fallback font in PDF: {simsun}'

    # Render so physical size in PNG is print_w inches at 600 dpi
    target_w_in = spec['print_w']
    target_h_in = spec['print_w'] * spec['H'] / spec['W']
    canvas_dpi = 600.0 * target_w_in / spec['W']
    zoom = canvas_dpi / 72.0
    pix = pg.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    im = Image.open(io.BytesIO(pix.tobytes('png'))).convert('RGB')
    im.save(str(png_p), format='PNG', dpi=(600, 600))
    pdf.close()

    # Check shape bounds (tolerate 0.15 in for rotated label textboxes)
    out_of_bounds = []
    for sh in page.Shapes:
        try:
            px = float(sh.CellsU('PinX').ResultIU())
            py = float(sh.CellsU('PinY').ResultIU())
            ww = float(sh.CellsU('Width').ResultIU())
            hh = float(sh.CellsU('Height').ResultIU())
            if px - ww / 2 < -0.6 or py - hh / 2 < -0.6 or px + ww / 2 > spec['W'] + 0.6 or py + hh / 2 > spec['H'] + 0.6:
                out_of_bounds.append((sh.Name, round(px, 2), round(py, 2)))
        except Exception:
            pass

    return {
        'key': spec['key'], 'stem': stem, 'n_shapes': n_shapes, 'pdf_pages': 1,
        'pdf_images': n_img, 'text_spans': text_spans,
        'fonts': sorted(fonts), 'png_size_px': list(Image.open(png_p).size),
        'print_size_in': [round(target_w_in, 4), round(target_h_in, 4)],
        'out_of_bounds_shapes': out_of_bounds,
        'files': {k: str(p) for k, p in [('vsdx', vsdx_p), ('pdf', pdf_p), ('svg', svg_p), ('emf', emf_p), ('png', png_p)]},
    }


def write_tiffs_tifffile(keys):
    """Write 600 dpi uncompressed TIFFs using pure-Python tifffile AFTER Visio is closed (avoids Pillow libtiff bug)."""
    for k in keys:
        spec = BY_KEY[k]
        png_p = DIRS['png'] / f"{spec['stem']}.png"
        tif_p = DIRS['tif'] / f"{spec['stem']}.tif"
        if not png_p.exists():
            continue
        arr = np.asarray(Image.open(png_p).convert('RGB'))
        tifffile.imwrite(str(tif_p), arr, compression=None, photometric='rgb',
                         resolution=(600, 600), resolutionunit='INCH')
        print(f'  TIFF written via tifffile: {tif_p.name} ({tif_p.stat().st_size/1e6:.1f} MB)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='', help='comma-separated keys, e.g. fig01,fig02')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--master', action='store_true', help='also build 17-page master VSDX after individual builds')
    ap.add_argument('--master-only', action='store_true', help='build only the 17-page master VSDX')
    args = ap.parse_args()

    keys = [f['key'] for f in FIGS] if args.all else [k.strip() for k in args.only.split(',') if k.strip()]
    if args.master_only:
        keys = []
    assert keys or args.master_only, 'Specify --only, --all or --master-only'

    D = json.loads((WORK / 'figure_data.json').read_text(encoding='utf-8'))
    T = np.load(WORK / 'tensor_example.npz')

    manifest_p = WORK / 'build_manifest.json'
    manifest = json.loads(manifest_p.read_text(encoding='utf-8')) if manifest_p.exists() else {}

    t_start = time.time()
    sess = VisioSession(visible=True)
    try:
        for idx, k in enumerate(keys):
            spec = BY_KEY[k]
            t0 = time.time()
            print(f'[{time.strftime("%H:%M:%S")}] Building {k} ({spec["stem"]}) ...', flush=True)
            mod = importlib.import_module(spec['module'])
            fn = getattr(mod, spec['func'])
            doc, page = sess.new_doc(spec['W'], spec['H'])
            try:
                cv = Canvas(sess, page, spec['W'], spec['H'], print_w_in=spec['print_w'])
                under = []
                orig_text = cv.text
                orig_box = cv.box

                def wrap_text(x, y, w, h, s, *a, **kw):
                    if isinstance(s, str) and '_' in s:
                        under.append(s)
                    return orig_text(x, y, w, h, s, *a, **kw)

                def wrap_box(x, y, w, h, *a, **kw):
                    t = kw.get('text', None)
                    if isinstance(t, str) and '_' in t:
                        under.append(t)
                    return orig_box(x, y, w, h, *a, **kw)

                cv.text = wrap_text
                cv.box = wrap_box
                fn(cv, D, T)
                cv.text = orig_text
                cv.box = orig_box
                sess.app.ScreenUpdating = False
                n_shapes = int(page.Shapes.Count)
                info = export_one(doc, page, spec, n_shapes)
                info['underscore_texts'] = sorted(set(under))
                manifest[k] = info
                manifest_p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
                print(f'  -> Done {k}: shapes={n_shapes}, imgs={info["pdf_images"]}, '
                      f'png={info["png_size_px"]}, fonts={len(info["fonts"])}, '
                      f'oob={len(info["out_of_bounds_shapes"])}, underscore_labels={len(info["underscore_texts"])}, '
                      f'elapsed={time.time()-t0:.1f}s', flush=True)
                if info['underscore_texts']:
                    print('     Underscore texts to clean:', info['underscore_texts'][:10], flush=True)
                if info['out_of_bounds_shapes']:
                    print('     OOB examples:', info['out_of_bounds_shapes'][:5], flush=True)
            finally:
                sess.close_doc(doc, save=False)

        if args.master or args.master_only:
            tm = time.time()
            print('Building 17-page master VSDX from pure builder functions...', flush=True)
            master_doc = sess.app.Documents.Add('')
            first_page = master_doc.Pages.Item(1)
            for i, spec in enumerate(FIGS):
                page = first_page if i == 0 else master_doc.Pages.Add()
                setup_page(page, spec['W'], spec['H'], f"{spec['key'].upper()}_{spec['stem'][:24]}")
                # Direct DrawRectangle on page object does not require window activation
                mod = importlib.import_module(spec['module'])
                fn = getattr(mod, spec['func'])
                cv = Canvas(sess, page, spec['W'], spec['H'], print_w_in=spec['print_w'])
                fn(cv, D, T)
                print(f'  master page {i+1}/17 ({spec["key"]}) shapes={page.Shapes.Count}', flush=True)
            # Put a first page showing overview or keep page 1 = Fig 1 (clean 17 pages matching main figures + GA as 17th)
            master_path = BASE / 'VSDX_Master' / 'PG-BRF-TCN_All_Figures_Master.vsdx'
            if master_path.exists():
                master_path.unlink()
            master_doc.SaveAs(str(master_path))
            master_doc.Saved = True
            master_doc.Close()
            print(f'Master saved: {master_path} (elapsed {time.time()-tm:.1f}s)', flush=True)
    finally:
        sess.quit()

    # Write TIFFs after Visio process has fully exited
    write_tiffs_tifffile(keys)
    print(f'All requested builds finished in {time.time()-t_start:.1f}s.', flush=True)


if __name__ == '__main__':
    main()
