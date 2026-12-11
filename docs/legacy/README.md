# CES 6876 camera displacement pipeline — V3.1 (55 mm)

Revised from the uploaded V2. The original workflow remains: generate targets → synthetic verification → intrinsic calibration → pose check → index frames → track → independent-reference analysis → summary → rating-error Monte Carlo. Read `UPDATE_55MM.md` and `TEST_RESULTS.txt` for this update; `CHANGES_V3.md` and `TEST_RESULTS_V3_ORIGINAL.txt` document the original V3 audit.

## 1. Installation

Use a fresh environment (Python 3.11–3.13 recommended; the local test environment is recorded in TEST_RESULTS.txt). Windows PowerShell:

```powershell
cd camera_pipeline
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python tests/regression_v3.py
python tests/selftest.py
```

Mac/Linux: `python3 -m venv .venv`, then `source .venv/bin/activate` and the same pip/test commands. Install ExifTool if available; the EXIF library is a fallback. Do not install multiple OpenCV wheels together. RAW/EXIF packages are needed for actual CR2/DNG; the synthetic tests use PNGs and do not verify RAW decoding. On iPhone choose JPEG Lossless (Most Compatible) ProRAW if available. If decoding fails, investigate before shooting production data; the included TIFF conversion shell script is a Mac/Linux alternative. Preserve originals; any converted images need independent lens verification and consistent conversion.

## 2. Before the laboratory

- Keep the original V2 archive and original photos; extract V3 into a **new** folder. Copy your existing data folders and measured configuration values, not old analysis files. For this 55 mm revision see UPDATE_55MM.md before transferring data. Do not overwrite V3's new config with V2's config wholesale.
- Edit `config/project.yaml`: actual measured tag edges, board square/marker geometry, specimen geometry, measured plate dimensions for cross-checking, and reference standard uncertainty if known. `tags.moving_edge_by_test.A/B` supports different physical ID 0 copies. Nominal geometry is not a measured value. Set actual tag sizes before tracking. `Letter` is the US Letter board with 11×8 squares at 24 mm; `A4` retains the same pattern for older files. Print at actual size and verify flatness and scale.
- Default experimental sequence: **one unrecorded conditioning cycle followed by three recorded cycles**, including pilots, with seven states and ten frames per state. If you prefer to record conditioning, set `grouping.cycles: 4`, `grouping.pilot_cycles: 4`, and `analysis.exclude_cycles: [1]` BEFORE data collection; record four full cycles and retain three. A different pilot cycle count must be configured before generating its reference template. Do not exclude cycles after seeing their errors. V2's one-cycle pilot default has been changed to match the report's three recorded cycles.
- Put the camera on a fixed tripod, use fixed manual focus and zoom, full RAW, stable lighting, and disable DSLR optical stabilization. Check actual focal length in metadata. Board poses must be sharp, diverse and cover the working image region. Keep focus and zoom unchanged from calibration through the matching run.
- Verify the physical tag faces are coplanar with a straightedge. Camera pose estimates from small tags alone are uncertain. No software can guarantee coplanarity, mechanical stability, or focus retention.

## 3. Folder layout and calibration

```
camera_pipeline/
  config/project.yaml
  data/calib/DSLR250_2m/      # examples: DSLR55_4m, IPHONE5X_3m
  data/runs/A-2-250/DSLR/    # original camera files
  data/runs/A-2-250/IPHONE/
  data/runs/A-2-250/reference.csv
  results/
  print/
```

Run IDs `TEST-STANDOFF-LENS` (A-2-250, B-4-55, P-A-2-250). Pilot IDs begin P-. The physical camera setup is derived from the camera folder and run ID. Keep filenames unique. The standard calibration folder name identifies camera and standoff; alternatively specify `--camera` and `--standoff` explicitly. V3 verifies the identity and RAW settings of the calibration. Old V1/V2 calibration JSONs are not accepted: rerun the original board images through V3. A failed recalibration cannot leave the previous file silently usable (previous JSON is backed up).

```bash
python scripts/00_make_targets.py
python scripts/01_synthetic_check.py --setup DSLR250 DSLR55 IPHONE5X
python scripts/02_calibrate.py data/calib/DSLR250_2m --board A6 --camera DSLR250
python scripts/03_check_pose.py pose.CR2 --calib results/calib/DSLR250_2m.json --board A6 --out results/pose/DSLR250_2m.json
```

Board schedule: 250 mm at 2/3 m A6, 250 mm at 4 m Letter (or A4 if printed), DSLR55 and IPHONE5X all distances A3. Capture 20–40 views; accepted calibration must retain at least 12 and RMS ≤ 0.3 px, with finite camera parameters. Inspect the coverage PNG and physically plausible parameter estimates too. If full calibration is unstable for telephoto, try `--model tele` and document the reason. A PASS is not independent validation of displacement accuracy. When focus, zoom, image geometry or processing changes, recalibrate.

The pose tool uses the board plane normal and checks tilt < 2 degrees. If checking actual tags, use `--tags --test A` or `--tags --test B`. It reports normal offset (not camera depth difference) plus tag-normal angle. Tag-only PnP estimates can be noisy; verify with a straightedge. For tilt, use a board in the actual measurement plane; no automatic pose-acceptance gate is imposed on tracking because moving cameras/targets can invalidate a saved pose report. Do this check at every setup and retain the report.

Both calibration and indexing reject wrong focal-length EXIF; missing EXIF is rejected by default for both cameras. `--allow-missing-exif` is a deliberate override for externally verified converted images. It does not permit an explicitly wrong focal length. Never use synthetic test configurations with real data.

## 4. Collect and process runs

```bash
python tools/make_reference_template.py A-2-250
```

Fill **every** state row, including baseline and return to zero. Each state gets its actual reference and first DSLR/iPhone filename. Use exact filenames including extension. The `first_DSLR` and `first_IPHONE` fields define capture-state boundaries. Missing/duplicate boundaries or incorrect frame counts stop indexing by default. Do not add calibration/test shots at the end of a run folder; capture only planned states. If counts vary intentionally, use individual indexing with `--force` after verifying all boundaries; the deviation must be documented. The time/count modes are less reliable and only for explicitly reviewed data. Do not blindly force grouping or trust copied file modification times.

Choose one complete independent-reference column:

| Column | Meaning |
|---|---|
| `stack_mm` | Test A measured stack height at every state; zero minus current |
| `gauge_mm` | Test B gauge reading; current minus cycle zero (reverse using `--gauge-sign -1`) |
| `gap_mm` | Test B caliper gap; zero minus current |
| `ref_mm` | Already calculated downward-positive displacement from its own cycle zero; state 0 must be 0 |

No default plate thicknesses or other-cycle baselines are used. Measured plate dimensions in YAML are for a cross-check; the return state must be measured, not assumed. Optional `load_N`, `crosshead_mm`, `temp_C` are secondary checks; incomplete force/crosshead values are omitted rather than imputed. Calibration target and reference measurements are still subject to instrument uncertainty.

```bash
python tools/process_run.py A-2-250 --index-only
# inspect both results/runs/A-2-250/*/frames.csv files; use=0 excludes a frame
python tools/process_run.py A-2-250
python tools/process_run.py B-2-250 --gauge-sign -1  # only if the actual gauge counts down
```

`process_run.py` **reuses** existing frame indexes; `--reindex` deliberately replaces them. Custom `--data` paths are passed through to reference analysis. After editing source data or a reference log, explicitly reindex/reprocess affected runs. Keep results from alternate tracking methods in separate directories. `--index-only` does not need calibration yet. To process separately:

```bash
python scripts/04_index_frames.py data/runs/A-2-250/DSLR
python scripts/05_track.py results/runs/A-2-250/DSLR/frames.csv --calib results/calib/DSLR250_2m.json --jobs 4
python scripts/06_analyze_run.py results/runs/A-2-250/DSLR
```

If you have verified the original images and intentionally need a new index, use `04_index_frames.py ... --overwrite`. Corrupt frames are logged and excluded; complete detection failure stops with a diagnostic CSV. A cycle with fewer than two detected zero-state frames is excluded, never filled with another cycle. Report exclusions and both eligible-frame detection rate and overall usable-frame rates. Inspect `track.csv`, `track_meta.json`, `states.csv`, `analysis.json` and plots. Do not treat missing states as zero error.

## 5. Measurement and statistics

Default tracking uses the **fixed** AprilTag scale, median within each state (`analysis.scale_source: fixed`, `analysis.scale_mode: state`). Convert relative image coordinates into mm *before* subtracting the matching cycle baseline. Fixed-tag subtraction reduces common translation; using its axis compensates small in-plane roll. It does not remove arbitrary perspective, out-of-plane motion, or lens changes. `--scale-mode frame` follows the per-frame scale in the draft report; choose before analysis. `--scale-source moving` reproduces a moving-tag comparison; `--scale-source homography` maps the moving center into the fixed tag plane and requires coplanarity and upright tag orientation. Homography may amplify corner noise; validate against Test A before adopting. These are alternative methods, not interchangeable results. Summary refuses mixed scale methods.

Primary metrics use loaded states 1–5 only. State 0 provides the baseline; state 6 return-to-zero is reported separately. Q1 frame-level bias/RMSE are pooled by valid frame count; within-state and cycle scatter use degrees-of-freedom weighting. Q2 uses equal-weight *state means* at common run/cycle/state pairs in the DSLR55 and phone runs, not unequal frame counts. It reports common and available state counts, actual scale ratio and paired metrics. 55 mm and iPhone 5x are not exactly scale-matched. The paired CSV now reports bias/RMSE in mm as well as px; use mm for physical accuracy and px for localization accuracy. Inspect measured scale ratios. Separate Test A and B.

```bash
python scripts/07_summarize.py --include-pilots   # early diagnostic only
python scripts/07_summarize.py                    # production, excludes pilot data
python scripts/08_monte_carlo.py
```

The default MC inputs use Test B only; if none exist no substitute Test A data are silently used. `--mc-test A` is an explicit exploratory alternative; `--mc-test worse` reports A and B separately (no dimensionally invalid ranking of bias and scatter). The model uses additive and proportional bias, run-to-run spread and covariance, and conservative worst-run residual scatter by default. The residual of state means about the fitted line can include nonlinearity and reference error; compare with cycle-to-cycle scatter. Three cycles and few independent runs give limited distribution estimation. A single run cannot estimate between-run spread (reported as zero estimated spread, not proof of zero uncertainty); do sensitivity analysis and do not claim measured 95% confidence from 20,000 simulations.

`analysis.reference_std_mm` is optional standard uncertainty of the reference **displacement**, not its display graduation. Unknown is reported unknown; if supplied, MC also reports a conservative extra-independent-reference uncertainty scenario (`p_within_extra_reference`). Measured residuals already contain reference error, so adding it again can double count; it is not a deconvolution or a complete GUM budget. A full uncertainty model needs independent instrument characterization (including correlations, calibration and systematic uncertainty).

## 6. Monte Carlo output interpretation

For each camera and expected deflection, both the representative Eustis parameters and Kb=1 worst sensitivity are evaluated with exact nonlinear rating. Nonpositive/nonfinite readings are invalid; `p_flip` is the unconditional probability of a valid reversed posting decision, `p_invalid` is separate and `p_unsuccessful_decision` is their sum. All passing distance intervals are searched; no early stop at the first failure. Distances use the measured median mm/px per meter when available. `--manual` is purely illustrative, never produces an empirically screened maximum.

- `spec_chart.csv` / `spec_chart.tex`: representative case, tag-size-screened model limit. `spec_chart_worst_sensitivity.*`: Kb=1 case. `spec_chart_all.csv`: both. `theoretical_max_m_delta*` is the unconstrained prediction; `observed_passing_max_m_delta*` restricts it to standoffs actually present in the input data. Blank means no passing grid point, not zero metres. If the limit reaches the configured grid boundary, no farther limit has been established. `passing_intervals_m_delta*` lists every screened passing interval. Do not read a farthest passing point as meaning every smaller distance passes.
- The resolution screen uses the smallest tag edge observed among successfully tracked frames for the same setup/test (or a separately validated threshold entered as `monte_carlo.min_validated_tag_px`). This is a conservative **model-domain screen**, not proof of reliable detection or subpixel precision at every distance. Inspect detection/usable rates, actual target size, and the pixel-scatter-versus-standoff file. Larger field tags require new validation; no 2–4 m laboratory study can validate 40 m field results. `observed_passing_max` still denotes modeled rating performance, not a field-certified standoff.
- `mc_curves*.csv` contains probabilities and resolution flags; plots show the unconstrained model dashed and the resolution-screened portion solid. `pixel_scatter_by_standoff.csv` checks the extrapolation assumption. `q2_paired.csv`, `table_q1.tex`, `table_q2.tex`, `fig_q1_error_vs_standoff.*` and `fig_q2_device_px.*` are report outputs.

Keep the scientific caveat: substituting deflection for strain in the MBE adjustment is a research candidate, not an approved load-rating procedure. The simulation isolates modeled measurement error, not total bridge-rating uncertainty. No real experimental results are included in this ZIP.
