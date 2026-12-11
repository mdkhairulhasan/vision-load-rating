# Final experimental and analytical protocol

## Configurations

The final study uses `config/testA.yaml` and `config/testB.yaml`, copied byte-for-byte from the corrected final report package. The older `project.yaml` and `trial.yaml` and archived README are retained as historical/general pipeline configurations and should not be substituted for the final study. Test A uses three cycles of seven states, three frames/state/camera; Test B uses one cycle and one frame/state/camera. Both use 40 mm tag edges, fixed-tag state-median scaling, RAW linear gamma, camera white balance, and AprilTag 36h11 IDs 0 (moving) and 1 (fixed). Final intrinsic RMS gate 1 px; alignment limits 10° for A and 13° for B. These are provisional quality-control thresholds, not accuracy certification. The Letter189 board has a nominal 11×8 layout of 24 mm squares and 18 mm markers; the measured pattern is 264×189 mm, so physical Y coordinates use 189/192. A6 pose board: 7×5 squares at 18 mm and 13.5 mm markers.

## Test A spacer sequence

Nominal plate thicknesses measured individually: 10, 7.95, 4.16, 4.06, 4.00 mm. The reference logs carry calculated stack heights for each cycle, not independent assembled-height measurements. Vertical stacking order is undocumented; the following table lists combinations only.

| State | Plate combination (mm) | Stack height (mm) | Downward reference (mm) |
|---|---|---:|---:|
| S0 | 7.95 + 4.16 + 4.06 + 4.00 | 20.17 | 0 |
| S1 | 10 + 4.16 + 4.06 | 18.22 | 1.95 |
| S2 | 7.95 + 4.16 + 4.06 | 16.17 | 4.00 |
| S3 | 10 + 4.16 | 14.16 | 6.01 |
| S4 | 4.16 + 4.06 + 4.00 | 12.22 | 7.95 |
| S5 | 10 | 10.00 | 10.17 |
| S6 | restore S0 combination | 20.17 | 0 |

The same intended sequence is used in each recorded cycle. Three photos/state/camera, filenames `C1 1.CR2`, `C1 2.CR2`, etc. The `first_DSLR` and `first_IPHONE` columns identify group starts. Recreated states exhibit lateral movement; the data do not isolate optical error alone. Historical `test_a.plates_mm` config values are unused placeholders, **not** the actual measured plate list: analysis uses the included `reference.csv` files. Do not set `plates_measured: true` without a justified measured-removal sequence.

## Test B and recovery

Three-point bending of a 510×30×5 mm aluminum specimen with 460 mm span, at 2 m. One cycle, seven images per camera. Independent gauge, gap, crosshead and force entries are blank. Nominal targets are not measured beam deflections. Original dual-tag detections were 3/7 Canon and 4/7 iPhone; Gaussian-background subtraction gave 5/7 and 7/7 respectively. Canon lacked the initial baseline. The iPhone sequence reached 9.3631 mm, with a 0.3705 mm apparent return offset (not proof of permanent deformation). Recovery was post hoc, not independently validated.

`tools/recover_testB.py` estimates a smooth background from a 4× downsampled grayscale image using Gaussian sigma 5 pixels at reduced resolution. It restores the background dimensions, subtracts the background from the original grayscale image and adds 128 with clipping to [0,255]. Detection is on the normalized grid; edge refinement is attempted on the original grayscale image. Pixel positions are not geometrically resampled for tracking by the normalization itself. Detection recovery does not demonstrate improved displacement accuracy.

## Error and rating model

Per configuration, ordinary least squares on the 15 nonzero-state means estimates slope, intercept and residual standard deviation. Proportional bias b = slope − 1; intercept a and residual scatter are converted to pixels. The summary combines the two distance-specific regression estimates per camera, including covariance of b and a, and uses the maximum pixel residual SD across the two distances. The empirical scale model is m(d) = alpha*d, fitted using the median observed mm/px per meter. The simulation samples correlated Gaussian b and a and independent zero-mean Gaussian residual epsilon:

```
reading = delta*(1+b) + m(d)*(a+epsilon)
R_hat = R_true * delta / reading
RF_hat = RF_C * (1 + K_b*(R_hat-1))
```

The assumed rating parameters are RF_C = 0.71, R_true = 2.221, K_b = 0.5 (representative) or 1 (worst sensitivity). Seed 1, 20,000 realizations per scenario, assumed displacements 5, 10, 25 mm. Nonpositive/nonfinite readings count as nonpasses. The ±5% relative rating tolerance and 95% target coverage are adopted criteria. The reported 24 cells select 2 m/4 m from the wider computed grid and do not constitute field specifications; 25 mm exceeds the measured reference range. The fitted covariance is poorly constrained by only two coefficient pairs per camera. Optional reference-uncertainty sensitivity is unavailable because no reference SD was established.

`final_findings.py` also evaluates false acceptance at underlying RF=0.98 and nonpass at RF=1.02 for 5 mm expected deflection, holding the rating intercept A=0.355 fixed. The probabilities represent sensor-induced classification outcomes conditional on the model, not structural failure probability.
