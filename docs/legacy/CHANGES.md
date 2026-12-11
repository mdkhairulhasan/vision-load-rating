# Changes after the code review (Dec 2026)

| # | Review item | Verdict | Fix |
|---|---|---|---|
| 1 | OpenCV API incompatibility | **Valid.** `undistortPoints(..., criteria=)` exists only in OpenCV 5; the synthetic renderer crashed on 4.x | `vdm/compat.py` wraps it (`undistortPointsIter` on 4.x); startup check for the aruco module; requirements pinned `>=4.8,<6`. Self-test passes on 4.10, 5.0 and 5.1 |
| 2 | First loading cycle not discarded | **Partly valid.** Test B already has an unrecorded seating cycle, but the analysis could not drop or inspect cycle 1 | Per-cycle bias/RMSE in `analysis.json`; warning if cycle 1 RMSE > 2x the others; `--exclude-cycles` / `analysis.exclude_cycles` |
| 3 | Frame grouping can misassign | **Valid.** A mismatch only printed a warning | Grouping from the run sheet (`first_DSLR`, `first_IPHONE` in reference.csv); time/count grouping now stops on any mismatch unless `--force`; pilots expect 1 cycle |
| 4 | Changing image scale | **Valid.** Per-frame mode multiplied a pixel *difference* by the current frame's scale | Each frame converted to mm before subtracting the zero; default scale = median per state; warning if scale varies > 0.2% between states |
| 5 | Missing zero states silently replaced | **Valid.** Cycle 1's zero was borrowed | Cycle without a zero state is flagged (`zero_ok = 0`) and excluded |
| 6 | Systematic error omitted from Monte Carlo | **Valid.** Only a fixed mean bias; no run-to-run spread, no offset | Bias drawn per simulated test from its run-to-run spread; offset term; scatter = state readings about the fitted line |
| 7 | Nominal spacer thickness as ground truth | **Valid.** Test A fell back to the placeholder 2.00 mm plates | Refused unless `stack_mm` is given or `test_a.plates_measured: true`; stack vs plates cross-check |
| 8 | Phone and DSLR not strictly paired | **Valid.** Phone runs from the 250 mm blocks were pooled into Q2 | Q2 uses only 60 mm runs with both cameras (`q2_paired.csv`), per test |
| 9 | Missing phone metadata bypasses validation | **Valid.** All-missing focal length only warned | Frames without focal length dropped; run stops if none has it (`--allow-missing-exif`); DSLR zoom-jump check added |
| 10 | Inappropriate pooling | **Valid.** Test A and B pooled into Monte Carlo and Q2; RMSE averaged linearly | Tests kept separate; RMS pooling of RMSE/scatter; dof-weighted pooled scatter; worst-standoff scatter by default |
| 11 | Invalid Monte Carlo readings | **Valid (minor).** Readings <= 0 counted silently as decision flips | Counted as failures and reported as `p_invalid` |
| 12 | Large errors hidden by plot limits | **Valid.** Q1 y-axis capped at 1 mm | Limits follow the data |

Also: the moving-tag edge can be set per test (`tags.moving_edge_by_test`) when ID 0 is printed twice.
