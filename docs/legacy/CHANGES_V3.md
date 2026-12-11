# V3 audit / migration log

Based on the user's actual `camera_pipeline_v2.zip`. V2 is unchanged. This file describes code changes, not experimental verification. Original V2 CHANGES.md remains for history.

| V2 review item | V3 change |
|---|---|
| Calibration with too few views / failed RMS still used | 12-view minimum enforced; status, RMS, identity, RAW settings and finite parameters validated on load; old calibration needs regeneration |
| Incorrect coplanarity depth comparison | Signed normal distance between tag centers; board normal preferred, fixed-tag PnP fallback, angle and physical verification caveat |
| Missing phone focal metadata or wrong zoom | Absolute expected focal tolerance for both cameras in calibration and indexing; explicit missing-only override; preserve EXIF fields when falling back for missing time |
| Incomplete log / count grouping | Log default, full cycle/state and first filename checks, strict group size checks, explicit reviewed override |
| Corrected frame index overwritten / custom data path ignored | Reuse existing index, --reindex/--overwrite opt-in; pass explicit reference path; --index-only |
| Missing camera or reference baseline | Require ≥2 detected camera baseline frames; never borrow; strict complete independent reference and unique keys, no duplicate merges |
| Nominal plate data / incomplete measured references | Require complete measured reference for every state; plate thickness only cross-check; return-to-zero measured |
| First-cycle handling | Unrecorded conditioning then 3 retained cycles by default, including pilots; configurable 4 recorded / exclude first; predeclared exclusion, not error-based |
| Changing scale / moving target rotation | Fixed-tag scale by default; conversion before baseline; optional moving-tag / homography; retain scale diagnostics |
| Corrupt frame / no detections | Log per-frame exception, exclude failed detections; clear diagnostic and stop on zero success |
| Misleading detection rate | Report eligible detection and overall usable indexed/planned frame fractions |
| Return-to-zero mixed into loaded statistics | Loaded states separated from return, baseline and beam checks |
| Missing UTM load / crosshead baseline | Drop nonfinite readings; no borrowed crosshead zero; restrict stiffness to Test B |
| Unpaired phone comparison / empty Q2 | Common run/cycle/state observations; common counts and scale ratio; empty table supported |
| Unequal pooled RMSE / scatter | Frame-count weighting for RMSE and bias, dof weighting for within-group scatter |
| Signed additive offsets cancel | Additive and proportional bias spread plus covariance; use same systematic draw per simulated test |
| Invalid MC readings counted as flips | Separate true valid reversals, invalid and combined failure probabilities |
| Only Eustis case | Both Eustis representative and Kb=1 sensitivity cases |
| First failure mistaken for maximum | Search entire grid and report all passing intervals |
| Unrestricted standoff extrapolation | Distinguish unconstrained prediction, tag-size screen and observed grid points; no automatic claim of field validation |
| Reference uncertainty omitted | Optional additional-reference sensitivity with explicit unknown status and double-counting caveat |
| Q1 plot clips large/zero errors | Data-driven linear limits; zero visible |
| Dependency/API compatibility | Retain iterative undistortion wrapper; remove pandas include_groups version dependency; direct requirements pinned |

Additional: separate US Letter pattern and tag print outputs, no stale derived analysis after successful reindex or tracking retry, synthetic test fixture identity isolated from laboratory runs. See README for changes in defaults and migration instructions. The original self-test is retained with explicit synthetic fixtures and a reviewed log-count override; additional regression tests are in tests/regression_v3.py.

## Remaining scientific/operational limitations

Real CR2 and ProRAW files, reference instrument accuracy, camera/target pose and focus stability, environmental conditions, run-to-run parameter uncertainty and real long-standoff detection have not been validated. The optional homography uses a four-corner mapping and can be noisy. Three retained cycles do not yield a precise future-test error distribution. The reference sensitivity is intentionally separate, since subtracting reference variance from camera residuals is unjustified without an independent model. The resolution screen is not a universal detection limit. The 5%/95% requirement is a project criterion, not a code certification. Read the actual test log rather than treating a patch as proof of absence of all bugs.
