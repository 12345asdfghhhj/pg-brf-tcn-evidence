# PG-BRF-TCN — Aggregate Evidence Archive and Reproducibility Materials

Companion data, model artifacts, device logs and native vector figure sources for the manuscript:

*PG-BRF-TCN: Lightweight Day-Ahead Photovoltaic Power Forecasting Based on Physics-Guided Bounded Reference Curve Fusion*

This repository archives the study's **aggregate evidence archive** (paired contrasts, plant-level errors by capacity rank, and device timing summaries), together with model source and frozen weights, offline verification scripts, and editable Visio figure sources. Underlying raw plant and weather datasets are described in manuscript references [38-43] and are not redistributed here as third-party raw archives.

## 1. Repository layout

| Path | Contents |
| --- | --- |
| `evidence_archive/` | Sealed, self-contained offline verification bundle. `verify.py` checks all 577 SHA-256-sealed files listed in `SHA256SUMS.txt` and recomputes window aggregates, paired contrasts, solar geometry checks, CPU timing summaries and ESP32-S3 log replays offline. |
| `evidence_archive/results/` | Derived model-evaluation CSVs, window-level `.csv.gz` tables, `.npz` prediction matrices, paired comparisons (`paired.csv`, `extra_pairs.csv`), false-zero and low-output audits (`false_zero_index.csv`, `low_output.csv`) and device weight/packet hashes. |
| `evidence_archive/models/` | 60 frozen `.pt` model weight files (PG-8 and GRU fits across seeds, objectives and label treatments). |
| `evidence_archive/frozen/` | Model definition (`field.py`), baseline/training reference code and data-preparation scripts. |
| `evidence_archive/board/` and `evidence_archive/hardware/` | ESP32-S3 C model code (`board/main/model.c`), headers and packed weight/input binaries, raw UART logs (`serial.log`), and replayed timing/parity tables (`hardware/measured/`, `hardware/replay/`). |
| `evidence_archive/logs/` | Per-fit training metadata JSONs and archived console/build logs. |
| `evidence_archive/prior/` and `evidence_archive/rev7/` | Supporting diagnostic summaries, envelope tables, CPU raw measurements and archived baseline tables cross-referenced in `evidence_archive/evidence.csv`. |
| `figures/` | 17 vector PDFs, 17 single-page native `.vsdx` files, one 17-page master `.vsdx`, portable Python drawing scripts, and the pre-verified numeric data snapshot used by the drawing functions. |
| `Figure_Provenance.csv` | English mapping of each figure to its file names, panel summary, source-data basis, embedded raster count and native shape count. |

## 2. Offline verification (recommended first step)

Verification does **not** retrain models, load PyTorch, access a training workspace, require a GPU, or re-flash hardware. It needs only **Python 3.11** and `numpy`/`pandas` at the pinned versions.

Open a terminal (PowerShell on Windows, or bash on macOS/Linux) and run:

```bash
cd evidence_archive
python -m venv .venv
```

Activate the environment and run `verify.py`:

- **Windows PowerShell**
  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r requirements.txt
  .\.venv\Scripts\python.exe -I -B verify.py
  ```
- **macOS / Linux**
  ```bash
  .venv/bin/python -m pip install -r requirements.txt
  .venv/bin/python -I -B verify.py
  ```

On the verification workstation (Python 3.11.0, numpy 2.4.6, pandas 3.1.1) this command completed in about 8 seconds.

Expected output includes `SHA256 577 files OK` and ends with:

```
PASS for checks listed above. Historical device logs replayed. No retraining, new board run or prospective evaluation in this command.
```

### Important file-integrity rules for reviewers

- **Do not alter line endings inside `evidence_archive/`.** `SHA256SUMS.txt` was computed on exact file bytes (CRLF text files). This repository includes a root `.gitattributes` with `* -text` so `git` never converts CRLF/LF on checkout on any operating system, even if your global Git `core.autocrlf` is enabled.
- Do not edit `evidence_archive/README.md`, `REPORT.md` or files under `evidence_archive/logs/` or `evidence_archive/hardware/`: all of them are sealed by `SHA256SUMS.txt`.
- `evidence_archive/private/` contains archived development-fold numeric prediction arrays (`.npy`/`.npz`). They are retained under their original relative paths solely because `SHA256SUMS.txt` seals them; the folder name is a historical artifact of the audit workspace and contains **no confidential or personal files**.
- Historical logs (`.err`, `.txt`, build receipts) record local workstation path strings from the audit machine for traceability. Personal Windows username segments were anonymized to `<user>`; `verify.py` does not access those external paths; it reads only files inside `evidence_archive/`. Some archived `.err` files are non-fatal early launcher logs (e.g., `cProfile` or module-name collisions during job submission); completed fits and timings are verified from the per-fit JSON records and sealed CSVs.
- Scripts in `evidence_archive/scripts/` and `evidence_archive/frozen/` that were used to launch training or build datasets contain the original local directory layout and are provided for source transparency. Offline verification uses `verify.py` directly and does not call those training scripts.

## 3. Figure files and native Visio sources

All figures were drawn on a local Windows workstation using **Microsoft Visio Professional** via native shape-drawing operations (rectangles, lines, polylines, ovals and text objects). They are not text-to-image raster art.

- Editable native shapes: every module box, arrow, residual connection, 3D tensor block, formula character, curve and bar is an individual native Visio object in `.vsdx`.
- Vector PDFs: Figures 1-11 and 13-16 and the Graphical Abstract have **zero embedded raster images**. Figure 12 embeds **one** raster image: the **author's own photograph** of their ESP32-S3-N16R8 test board in panel a.
- Fonts: Arial for labels and Times New Roman for mathematical expressions (no SimSun fallback).
- Full figure redraw instructions (offline dry-run without Visio, or full Visio batch build on Windows): see `figures/README.md`.

## 4. Scope and honesty notes on the archived results

- **Original vs post hoc label treatments:** Frozen Australian results (`old` / original labels) and post hoc label-screening retrain treatments (`quality`, `broad`, `zero69`, `others`) are archived separately and must not be conflated. Label restoration is a post hoc sensitivity analysis (see manuscript Sections 4.5 and 5.2 and `evidence_archive/policy.txt`, `factor_policy.txt`).
- **Measurement scope:** Fixed-budget comparisons use 2,016 fitting origins, 25 epochs (32 batches per epoch, 800 updates), seeds 42-46, AdamW (weight decay 0.001, gradient clip 1.5). Development width/objective selection used 6-epoch rolling fits (seeds 42-44).
- **ESP32-S3 measurements:** Board revision v0.2 at 240 MHz with 16 MB flash; package carries 8 MB PSRAM **but PSRAM was disabled in the timed application** (internal RAM used). Toolchain: ESP-IDF v5.3.5 and Xtensa GCC 13.2.0 (`-O2`, `-ffp-contract=off` for model code). Only seed 42 original-label composite-objective fits were run on the board. Timers exclude data acquisition, flash-to-RAM staging, initialization and UART output. No power meter was attached, so power/energy consumption and cold-start latency are **not** reported. Parity against desktop PyTorch FP32 used 200 inputs x 96 outputs (maximum absolute deviation `3.58e-7` for PG-8 and `2.98e-7` for GRU).

## 5. Data provenance and third-party datasets

Underlying plant and weather data are described in manuscript references [38-43]:

- Brazilian plant records from BR-PVGen [38]; issued irradiance from the 00:00 UTC NOAA Global Forecast System (GFS) 0.25-degree forecast archive [43].
- Australian plant register from the July 2025 AEMO NEM Generation Information [39], SCADA/dispatch definitions from AEMO data dictionaries [40, 41], and plant coordinates from Geoscience Australia [42].

Raw third-party archives remain subject to their original providers' terms of use. Derived window-level evaluation tables, model prediction matrices, aggregated contrasts and timing summaries generated in this study are archived in `evidence_archive/`.

## 6. Licenses

- **Code and scripts** (`evidence_archive/verify.py`, `evidence_archive/scripts/`, `evidence_archive/frozen/`, `evidence_archive/board/main/*.c`, `figures/scripts/`): released under the **MIT License** (see `LICENSE`).
- **Original derived data and evidence tables** produced for this study (`evidence_archive/results/`, `evidence_archive/prior/`, `evidence_archive/rev7/` derived summaries, and `Figure_Provenance.csv`): released under **Creative Commons Attribution 4.0 International (CC BY 4.0)** (`https://creativecommons.org/licenses/by/4.0/`). Third-party data sources cited above remain under their own licenses and terms.
