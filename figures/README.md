# Figure source files and native Visio reproduction scripts

This folder holds the native Microsoft Visio sources and vector PDFs for Figures 1-16 and the Graphical Abstract, plus self-contained Python scripts that redraw them on a local Windows machine running Microsoft Visio.

## Pre-generated files included

- `PDF_Vector/` — 17 vector PDF files exported directly by Microsoft Visio (Figures 1-16 and `Graphical_Abstract_PG-BRF-TCN`).
- `VSDX_Individual/` — 17 single-page `.vsdx` documents containing native Visio shapes (rounded rectangles, lines, closed polylines, ovals, native text). Every box, arrow, residual connection, 3D tensor prism, formula character and curve segment can be selected and edited individually.
- `VSDX_Master/PG-BRF-TCN_All_Figures_Master.vsdx` — one 17-page master Visio document with tabs `Figure 1` to `Figure 16` and `Graphical Abstract`.
- `Figure_Provenance.csv` (at repository root) — figure-by-figure mapping of contents, source data basis, dimensions and shape counts.

## Raster images and fonts

- The **only** raster image embedded in any figure is the **author's own photograph** of the ESP32-S3-N16R8 board (`assets/board_photo_upright_cropped.jpg`) in Figure 12a. Pixel positions for the vector callout leader lines are recorded in `assets/board_photo_upright_cropped_landmarks.json`.
- In the exported vector PDFs, Figures 1-11 and 13-16 and the Graphical Abstract contain **0 embedded raster images**; Figure 12 contains **1** (that photograph).
- Embedded PDF fonts are limited to Arial and Times New Roman families (no SimSun fallback). All 17 PDFs were checked for out-of-bounds shapes (0) and code-style underscore strings in labels (0). Per-figure QA numbers are listed in `work/qa_summary.json`.

## Reproduce offline layout calculations (no Visio required)

Requires Python 3 with `numpy` and `Pillow`. This checks every builder function against the archived data snapshot using real font measurement, without opening Visio:

```bash
cd figures/scripts
python dry_run_figs.py --strict
```

Expected final line: `Dry-run finished. Failed: []`.

## Redraw all figures in local Microsoft Visio

Requirements: **Windows**, **Microsoft Visio** installed and activated, and Python packages `pywin32`, `pymupdf` (imports as `fitz`), `numpy`, `Pillow`, and `tifffile`.

```bash
pip install pywin32 pymupdf numpy pillow tifffile
cd figures/scripts
python run_visio_build.py --all --master
```

What this command does:
1. Launches an isolated `Visio.Application` COM instance, builds each page using native `DrawRectangle`, `DrawPolyline`, `DrawOval` and text operations, and saves `.vsdx`, vector `.pdf`, `.svg` and `.emf`.
2. Renders 600 dpi PNGs from the vector PDFs and writes 600 dpi RGB TIFFs with `tifffile` after closing Visio.
3. Rebuilds the 17-page master document in `VSDX_Master/`.
4. Updates `work/build_manifest.json` with shape counts, PDF image counts and font lists.

Note: `visio_lib.py` uses standard Windows font file paths under `C:\Windows\Fonts` for pixel-level text measurement and calls native `Char.Font`, `Char.AsianFont` and `Char.ComplexScriptFont` properties so Greek letters render in Times New Roman rather than falling back to an East Asian font.

## Five-point code overview (for the scripts in `scripts/`)

1. **Role of each file**
   - `visio_lib.py`: low-level Visio COM session management, native shape primitives, text width measurement and `PlotBox` axes helpers.
   - `fig_helpers.py`: layout components (panel headers, rounded text boxes, auto-fitted formula boxes, 3D tensor prisms, badges and icons).
   - `figure_manifest.py` + `caption_overrides.json`: single registry of the 17 figures (key, filename, canvas width/height in inches, print width, build function name) and English captions.
   - `figs_a.py` (`fig01`-`fig04`, `ga`), `figs_b.py` (`fig05`-`fig11`), `figs_c.py` (`fig12`-`fig16`): the 17 figure builder functions.
   - `dry_run_figs.py`: offline Mock-Canvas pre-check runner. `run_visio_build.py`: Visio COM batch driver and exporter.
2. **Role of each function**: `Canvas` methods draw individual Visio primitives or native text/formula runs; `PlotBox` methods map data values to canvas inches; `build_figXX(cv, D, T)` functions place panels for each figure; `run_visio_build.py` helpers (`setup_page`, `export_one`, `main`) set page dimensions, export formats, run PDF QA checks and write TIFFs.
3. **Data flow**: pre-verified numeric snapshot (`work/figure_data.json` and `work/tensor_example.npz`, derived from `evidence_archive` CSVs and manuscript tables) -> builder functions -> `Canvas`/`PlotBox` coordinate mapping -> native Visio shapes -> exported `.vsdx` and vector PDF -> 600 dpi PNG/TIFF.
4. **Why designed this way**: figures are drawn directly as native Visio shapes (not AI-generated raster art) so every element is editable and traceable; numeric labels and curves come only from archived data; `.gitattributes` keeps archived files byte-exact for hashing.
5. **How to debug**: run `python dry_run_figs.py --strict` first for fast offline tracebacks; for Visio COM errors on Windows, ensure Visio opens normally without modal dialogs and rerun a single figure with `python run_visio_build.py --only fig07` to isolate issues; never edit `evidence_archive` files to fix figure layout issues.
