# Repository packaging verification

Local verification during packaging, 2026-12-11, Python 3.13.5, NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.10.8, OpenCV 4.13.0 (available preinstalled build):

| Check | Result |
|---|---|
| Python compilation (`compileall`) | Passed |
| Original V3 regression tests | 20/20 passed |
| Letter189 board tests | 3/3 passed |
| Recompute four Test A analyses directly from saved track CSVs and reference logs | Passed; recorded JSON metrics match at numerical tolerance |
| Recompute summary and Monte Carlo | Passed; 24 reported coverage probabilities match |
| Recompute supplemental findings | Passed; complete findings JSON and 4 classification-risk pairs match |

Known-truth synthetic Letter189 test: nominal geometry RMS 0.424016 px; corrected geometry RMS 0.000065 px. This is a synthetic test, not an empirical camera accuracy claim.

The verification wrapper checks numerical agreement, not byte-identical figures. The full synthetic end-to-end self-test was not rerun during this packaging session. RAW decoding (rawpy/ExifRead not installed in this session), fresh camera calibration, actual image detection, Windows/macOS execution, a fresh pip dependency installation, and remote GitHub Actions execution were not verified. The included processed data are sufficient for numerical reproduction without RAW files.

The reproduction check is not independent structural validation. See [experimental details](EXPERIMENT.md) for measurement and rating model assumptions.
