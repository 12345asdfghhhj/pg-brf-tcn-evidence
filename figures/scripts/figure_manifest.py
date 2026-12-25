# -*- coding: utf-8 -*-
"""Single source of truth for Rev14 Visio figure stems, sizes, modules and captions."""

# Canvas width is 12.60 in for manuscript figures; print width 6.30 in gives exact 2x scale (1 pt canvas -> 0.5 pt print).
FIGS = [
    dict(key='fig01', num=1, stem='Fig01_PGBRF_TCN_Architecture', module='figs_a', func='build_fig01',
         W=12.6, H=10.9, print_w=6.30, old_media='word/media/image13.png',
         caption=(
             "Figure 1. PG-BRF-TCN architecture from inputs to power. "
             "a, Input tensors and physical index normalization: colored cells show the actual X (96 × 15), F (96 × 5) and W (24 × 8) "
             "tensors of archived origin 42000 (W on a shared irradiance scale in W m−2; X and F scaled per channel for display). "
             "b, History-conditioned hourly TCN encoder: affine weather projection plus plant-history MLP, two residual blocks with "
             "kernel width 3 and dilations 1 and 3 (9-hourly-position receptive field), and hourly states Z in R^(24×d). "
             "c, Weather-bank transport and shared decoding: a 24-way softmax on hourly states mixes eight grid indices from the current, "
             "preceding and following hours into an effective index k*, repeated over four quarter-hour slots; three candidate powers "
             "(irradiance, solar geometry and previous-day lag, marked with an asterisk when geometry fallback is used) enter a shared MLP "
             "of widths [d + 14, d, d, 4] with numeric widths for PG-8 and PG-40 printed below the decoder blocks. "
             "d, Convex mixture μ and solar-bounded signed correction 0.65√max(s, 10−6) tanh(e), with night projection to zero for "
             "nonpositive solar elevation and clipping to [0, 1.05] during daylight. Bottom panels summarize parameter and MAC formulas, "
             "the composite training objective and the color key. Node counts and activation-bar shapes are schematic."
         )),
    dict(key='fig02', num=2, stem='Fig02_Reference_Mixing_Bounded_Projection', module='figs_a', func='build_fig02',
         W=12.6, H=8.9, print_w=6.30, old_media='word/media/image14.png',
         caption=(
             "Figure 2. Reference curves, mixing weights and bounded projection for the first archived three-state forecast "
             "(origin 42000, Goiás, capacity 2.5 MW; PG-8, seed 42). a, Measured power and PG-8 forecast alongside the irradiance, "
             "geometry and lagged reference components in kW; grey shading marks night projection for nonpositive solar elevation, "
             "amber shading marks the seven geometry-fallback slots (89–95, where lag equals geometry), and peak brackets compare "
             "measured (1,538.9 kW, slot 5) and forecast (2,352.5 kW, slot 12) peaks. b, Stacked softmax reference weights over the same "
             "96 slots with daylight means of 0.551, 0.181 and 0.268. c, Mechanism schematic of the solar-dependent correction envelope "
             "around the convex mixture. d, Mechanism schematic of daytime projection onto [0, 1.05]. e, Slot partition under the two "
             "solar thresholds (night, twilight and daylight loss mask) and verified algebraic identities of the archived trace."
         )),
    dict(key='fig03', num=3, stem='Fig03_Causal_Information_Availability', module='figs_a', func='build_fig03',
         W=12.6, H=7.8, print_w=6.30, old_media='word/media/image15.png',
         caption=(
             "Figure 3. Information availability and leakage control at a 12:00 UTC issue. a, Relative timeline around forecast origin u: "
             "plant observations span u − 25 h 45 min to u − 2 h (96 quarter-hour slots) with a two-hour blind buffer before issue; the "
             "00:00 UTC GFS run and deterministic calendar and solar geometry provide forecast inputs; target labels cover u to u + 23 h 45 min "
             "and enter fitting only when the origin plus 26 h is earlier than or equal to the fitting cutoff. b, Audited invariance and "
             "origin-count checks, the width-selection score (0.60, 0.25 and 0.15 weights on normalized nRMSE, peak-height MAE and peak-time MAE) "
             "and input scaling. Time intervals are schematic."
         )),
    dict(key='fig04', num=4, stem='Fig04_Cohorts_Rolling_Transfer', module='figs_a', func='build_fig04',
         W=12.6, H=8.5, print_w=6.30, old_media='word/media/image1.png',
         caption=(
             "Figure 4. Brazilian forecast cohorts, chronological rolling development and external Australian transfer. "
             "a, Source pool and nested Brazilian evaluation sets: the final refit used 2,016 origins from 15 source plants through "
             "26 March 2025; São Paulo April contains 51 origins at four plants outside this refit (42 at three plants used in earlier "
             "development and 9 at the fourth); of 200 three-state candidates (19 April to 8 May 2025, ten 2.5 MW plants in Goiás, "
             "Mato Grosso do Sul and Bahia), 114 have complete targets and 79 at nine plants have all 89 accessible previous-day lags valid. "
             "b, Three rolling months contribute 450, 517 and 407 evaluation origins (1,374 in total) from expanding training sets of "
             "556, 1,006 and 1,523 origins. c, Australian transfer evaluates 864 origins at 32 plants (42.5–254.1 MW AC) on 27 of 42 candidate "
             "dates (1 September to 12 October 2025) with frozen Brazilian weights; historical power is available while POA, GHI, temperature "
             "and wind are missing (prior used), and clock-corrected alignment samples the record five minutes after the original SCADA label. "
             "Exact training labels and purposes are listed in Table 1."
         )),
    dict(key='fig05', num=5, stem='Fig05_Pearson_Reference_Correlation', module='figs_b', func='build_fig05',
         W=12.6, H=6.8, print_w=6.30, old_media='word/media/image9.png',
         caption=(
             "Figure 5. Pearson correlations among reference components, mixture, residual and measured power in Brazil "
             "(5,043 pooled daylight quarter hours from 114 complete origins; PG-8 original labels, seed 42, one fit). "
             "a, Full 8 × 8 correlation matrix in capacity-normalized units; the residual is the signed correction before projection "
             "and the lag curve includes geometry fallback. b, Correlation with measured power for each component. "
             "c, Correlation of the signed residual with the reference curves, showing anti-correlation with the lag reference (−0.489). "
             "Values are descriptive associations to which repeated observations within plants and shared solar cycles contribute."
         )),
    dict(key='fig06', num=6, stem='Fig06_SaoPaulo_April_Matched_CNN', module='figs_b', func='build_fig06',
         W=12.6, H=8.0, print_w=6.30, old_media='word/media/image18.png',
         caption=(
             "Figure 6. São Paulo April 2025 comparison across error metrics on 51 origins at four plants (full values in Table S19). "
             "a–e, Model means under matched (top two rows) or original single-fit protocols, aligned by model; lower values indicate smaller "
             "errors. f, Paired difference of PG-40 minus the direct CNN (352 updates per seed under a common loss): peak-height MAE "
             "−124.02 kW (95% interval [−191.02, −10.80]) and peak-time MAE −14.27 min ([−19.68, −5.52]). All five paired fits favored PG-40 "
             "on both peak metrics and parameter counts differed by one (18,148 versus 18,147)."
         )),
    dict(key='fig07', num=7, stem='Fig07_Training_Histories_Archived', module='figs_b', func='build_fig07',
         W=12.6, H=6.05, print_w=6.30, old_media='word/media/image16.png',
         caption=(
             "Figure 7. Training histories for the 2,016-origin Brazilian refit on original labels (a, original GRU objective; "
             "b, peak-oriented composite objective). Lines are means across five seeds and shaded bands span the five-seed range. "
             "Each epoch averages 32 batch losses of a 25-epoch (800-update) budget; the panels use separate loss scales, and batch loss "
             "magnitudes are not directly comparable across the two objectives. Badges give epoch-1 and epoch-25 mean losses and the "
             "relative decrease over 25 epochs."
         )),
    dict(key='fig08', num=8, stem='Fig08_Composite_vs_Original_Objective', module='figs_b', func='build_fig08',
         W=12.6, H=7.4, print_w=6.30, old_media='word/media/image5.png',
         caption=(
             "Figure 8. Effect of changing only the training objective within each architecture on the 114 Brazilian origins (Table S20). "
             "a–d, Dumbbell plots connecting original-objective means (open circles) to composite-objective means (filled diamonds) for PG-8 "
             "and GRU under fixed 25-epoch and common-rule selected schedules (epochs labelled beside pairs); lower values indicate smaller "
             "errors. e, Paired architecture contrasts (PG-8 minus GRU, Table S2) and point changes from switching objective (text callouts: "
             "−108.58 kW and −176.86 kW peak-height MAE at 800 updates, with intervals [−164.97, −36.01] and [−248.64, −78.02]). "
             "Switching to the composite objective also raises daylight nRMSE and ramp MAE."
         )),
    dict(key='fig09', num=9, stem='Fig09_Rolling_Reference_Ablations', module='figs_b', func='build_fig09',
         W=12.6, H=8.2, print_w=6.30, old_media='word/media/image19.png',
         caption=(
             "Figure 9. Rolling development ablations and interventions on PG-8 across three months and three seeds per month "
             "(equal weight to month and seed, Table S21). Columns a–d show signed changes relative to full PG-8 in daylight nRMSE "
             "(percentage points), peak-height MAE (kW), peak-time MAE (min) and daylight ramp MAE (kW per 15 min); teal bars pointing left "
             "denote lower error than full PG-8 and red bars pointing right denote higher error. Small reference-curve thumbnails on the left "
             "use origin 42000 arrays to indicate the reference component changed by each intervention. The final row gives the GRU with "
             "composite loss. Daylight ramp percentages are listed in Table S21."
         )),
    dict(key='fig10', num=10, stem='Fig10_Original_Protocol_Multimetric', module='figs_b', func='build_fig10',
         W=12.6, H=5.82, print_w=6.30, old_media='word/media/image11.png',
         caption=(
             "Figure 10. Forecast errors on the same 114 Brazilian origins under original training protocols (Table S22). "
             "Six aligned panels show peak-height MAE, daylight nRMSE (with sample standard deviation error bars across five neural fits; "
             "Ridge and HistGB use one fit), peak-time MAE, tail MAE, duration MAE and ramp MAE; stars mark the lowest mean in each column. "
             "PG-8 has the lowest peak-height MAE (280.70 kW), while original-protocol GRU and Ridge give lower daylight nRMSE, timing MAE "
             "and ramp MAE. The shaded band marks PG-8; lower values indicate smaller errors."
         )),
    dict(key='fig11', num=11, stem='Fig11_SharedHistory_79_Origins', module='figs_b', func='build_fig11',
         W=12.6, H=8.12, print_w=6.30, old_media='word/media/image20.png',
         caption=(
             "Figure 11. Comparison on the 79 Brazilian origins at nine plants with complete accessible previous-day power (Table S23). "
             "a, Previous-day alignment on this common set: 89 lagged positions per forecast use measured values while seven trailing "
             "positions fall back to geometry, giving 553 differing daylight positions across 79 origins. b–e, Daylight nRMSE, peak-height MAE, "
             "peak-time MAE and ramp MAE; filled circles denote PG-8 variants, open circles denote GRU variants, squares other baselines and "
             "the diamond persistence. Stars mark the lowest mean in each panel. f, Paired PG-8 minus Persistence differences with archived "
             "95% intervals (Table S4): PG-8 lowers nRMSE, timing MAE and ramp MAE but raises peak-height MAE by 76.02 kW ([30.69, 122.08])."
         )),
    dict(key='fig12', num=12, stem='Fig12_ESP32S3_Deployment_Parity', module='figs_c', func='build_fig12',
         W=12.6, H=8.6, print_w=6.30, old_media='word/media/image17.png',
         caption=(
             "Figure 12. ESP32-S3 microcontroller inference with original Brazilian labels (PG-8, seed 42; GRU, seed 42). "
             "a, Laboratory test board carrying an ESP32-S3-N16R8 module (author's photograph; 16 MB flash, 8 MB in-package PSRAM not enabled "
             "in the timed application, 240 MHz CPU, CH343 USB-UART bridge, ESP-IDF v5.3.5). b, Pooled network-only and full-path latency "
             "(median, 5th–95th percentiles and maxima from 1,200 timed calls per model on a shared millisecond scale). "
             "c, Full-path latency across six acquisition passes in order (median marker and 5th–95th percentile whiskers for 200 inputs "
             "per pass after 12 warm-up runs per model, alternating model order) on the same time scale. d, Parameter and FP32 weight reduction "
             "(80.70% fewer parameters) and desktop-to-board parity (maximum absolute error 3.58 × 10−7 p.u. for PG-8 and 2.98 × 10−7 p.u. for "
             "GRU across 38,400 values, with unchanged free heap after warm-up). e, On-board forecast scores on the 114 complete Brazilian "
             "forecasts (Table S12), matching desktop scores and compared with the GRU. Timing excludes data acquisition and UART transfer; "
             "no power meter was used."
         )),
    dict(key='fig13', num=13, stem='Fig13_Workstation_CPU_Latency', module='figs_c', func='build_fig13',
         W=12.6, H=6.6, print_w=6.30, old_media='word/media/image3.png',
         caption=(
             "Figure 13. Single-thread workstation CPU latency for 200 inputs on a logarithmic time scale (Table S10). "
             "a, Session A (one pass after 12 warm-ups, including feature preparation and output projection) compares PG-8 (1,348 parameters), "
             "PG-40 (18,148), the timing-only 5.88M-parameter Cross-Unet and the 18.61M-parameter Cross-Unet that also supplied accuracy scores. "
             "b, Six-pass sessions B and C shown separately for PG-8, PG-40, Ridge and GRU so sessions are never pooled. Markers give medians "
             "and horizontal whiskers give 95th percentiles. PG-8 has a 0.5890 ms median in Session A (11.88 times faster than the timing-only "
             "Cross-Unet) and 0.61835 ms in Session C (versus 0.85940 ms for Ridge and 2.75060 ms for GRU)."
         )),
    dict(key='fig14', num=14, stem='Fig14_Australia_Clock_Transfer', module='figs_c', func='build_fig14',
         W=12.6, H=7.8, print_w=6.30, old_media='word/media/image4.png',
         caption=(
             "Figure 14. Frozen Brazilian models transferred to 864 Australian origins (32 plants, 27 forecasts per plant after clock correction, "
             "Table S25). a, Macro peak-height MAE (% of plant AC capacity) on the original SCADA grid and after clock correction (open versus "
             "filled bars) with the persistence benchmark marked. b, Daylight nRMSE (%) on the original and corrected grids. "
             "c, Spread across the 32 Australian plants on the corrected grid: dots show per-plant means over 27 origins and vertical bars show "
             "interquartile range with median tick, with PG-8 exceeding persistence by 52.68 percentage points ([49.21, 56.58]; two-comparison "
             "Holm p = 0.0625 in Table S7). Model weights and Brazilian training labels are unchanged."
         )),
    dict(key='fig15', num=15, stem='Fig15_Brazilian_Label_Restoration', module='figs_c', func='build_fig15',
         W=12.6, H=12.6, print_w=6.30, old_media='word/media/image21.png',
         caption=(
             "Figure 15. False-zero mechanism and post hoc training-label sensitivity on 864 corrected Australian origins (Table S26; Sections S11–S12). "
             "a, Peak-height MAE (% of AC capacity) for five PG-8 label treatments alongside original/restored GRU and persistence. "
             "b, Daylight nRMSE (%) on the same origins. c, False zeros per fit on the 4,065 cases with positive observed peaks (prediction peak "
             "below 5% of capacity for observed peaks at least 5%; persistence gives 4 out of 813 on its single deterministic fit). "
             "d, Twin histograms across all 1,033 original-label false zeros: the minimum positive reference mixture during daylight (left) and "
             "the maximum raw pre-clipping prediction (right) all lie on opposite sides of zero, showing that the signed correction cancelled "
             "positive mixtures before projection. e, Label-screening counts (8,039 positions zeroed by the night flag, 7,953 readings retained "
             "by the screen, of which 3,159 lie inside the 69 erased-maximum windows and 4,794 outside, plus 86 readings in the broader "
             "sensitivity) and the reduction in low-peak counts (peaks below 5% of capacity: 1,719 to 0; below 10%: 2,301 to 12)."
         )),
    dict(key='fig16', num=16, stem='Fig16_Australia_32Plant_Paired_Deltas', module='figs_c', func='build_fig16',
         W=12.6, H=7.6, print_w=6.30, old_media='word/media/image6.png',
         caption=(
             "Figure 16. Plant-resolved paired effect of restoring Brazilian training labels on 32 Australian plants "
             "(five fits per label treatment, each averaging 27 forecasts per plant after clock correction, Table S26 and archived per-site files). "
             "a, All 32 paired plants: circles show original-label PG-8 and diamonds show restored-label PG-8, connected by lines and ordered "
             "by plant AC capacity; every line slopes downward. b, Signed per-plant peak-height MAE change (restored minus original labels): "
             "all 32 plants improve with mean change −45.11 percentage points. c, Signed per-plant difference relative to persistence "
             "(restored PG-8 minus persistence): persistence has the lower error at 30 of 32 plants (mean advantage of persistence "
             "7.57 percentage points, 95% interval [6.06, 9.05])."
         )),
    dict(key='ga', num=0, stem='Graphical_Abstract_PG-BRF-TCN', module='figs_a', func='build_ga',
         W=13.2, H=5.2, print_w=6.30, old_media=None,
         caption=(
             "Graphical Abstract. PG-BRF-TCN: physics-guided bounded reference fusion and temporal convolution for solar PV power "
             "forecasting from delayed plant telemetry and numerical weather prediction, trained with a peak-oriented composite objective, "
             "validated against parameter-matched and recurrent baselines, deployed at 1,348 parameters on an ESP32-S3 microcontroller, and "
             "applied to diagnose false-zero transfer failures caused by erased training peaks."
         )),
]

import json as _json
from pathlib import Path as _Path

_cu = _Path(__file__).with_name('caption_overrides.json')
if _cu.exists():
    _ov = _json.loads(_cu.read_text(encoding='utf-8'))
    for _f in FIGS:
        if _f['key'] in _ov:
            _f['caption'] = _ov[_f['key']]

BY_KEY = {f['key']: f for f in FIGS}
