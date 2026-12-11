# Data provenance and release scope

The final report package was the authoritative source for the corrected Test A/B YAML files and the summary output. The Letter189 code, the two final supplemental scripts, and the processed-data archives match those included in the report package. SHA-256 digests of the original archives/scripts are in `SOURCE_ARCHIVES.sha256`. These original archives are not duplicated in this repository.

- Four final calibration JSON files and PNG plots, six final pose reports, four Test A tracking/analysis sets, two original Test B frame indices, and recovered iPhone Test B tracking are included.
- Trial/250 mm pose files were omitted because they were not used in the final study. Legacy code still supports other configurations; they are not results of this study.
- The `path` fields in frames/track CSVs and `frames_csv`/`calib` fields in tracking metadata were rewritten as repository-relative paths. Summary state-table paths were likewise made portable. No measurement or numerical error field was intentionally changed. Original acquisition timestamps and filenames are retained to preserve traceability; review whether to release these before publication.
- `data/runs/*/reference.csv` carries the recorded final reference logs. Test A reference heights are calculated from individual plate measurements; Test B has blank independent-reference columns. No missing data were imputed.
- `results/additional_analysis/` is the saved supplemental analysis snapshot. Reproduction writes to `reproduced/` and checks numerical agreement, not bitwise plot equivalence.
- The 266 experimental photos, intrinsic/pose RAW datasets and lab photographs are not included. Do not infer pixel-level reproducibility from this release. No large binary RAW file, private machine directory, student ID, or full course presentation is intentionally included. Review the release for personal or institutional information before public upload.
