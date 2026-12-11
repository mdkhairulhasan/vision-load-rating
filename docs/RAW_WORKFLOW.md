# Full RAW processing (optional, original files required)

The public snapshot contains no original CR2 or DNG files. Reproduce the paper's calculations first using `python tools/reproduce.py`. To rerun calibration, indexing or detection, use a **separate working copy** of the repo and place the original acquisitions in the indicated directories; full processing overwrites some results. Do not reprocess the recorded snapshot unintentionally.

Install `requirements.txt` in a fresh Python 3.11 environment (one OpenCV wheel only). Install ExifTool separately and check `exiftool -ver`; the pipeline also has an ExifRead fallback. The repository retains the original dependency pins. Confirm focal length and image dimensions; do not use JPEG conversions in place of the original RAW without a separate validation.

## 1. Intrinsics

Put the original board images in `data/calib/DSLR55_2m`, `DSLR55_4m`, `IPHONE5X_2m` and `IPHONE5X_4m`. Use the original Letter189 measured geometry only for that printed board. For newly printed boards verify dimensions first. From the repository root:

```bash
python scripts/02_calibrate.py data/calib/DSLR55_2m --board Letter189 --camera DSLR55 --model full --config config/testA.yaml --out results/calib/DSLR55_2m_full.json
python scripts/02_calibrate.py data/calib/DSLR55_4m --board Letter189 --camera DSLR55 --model full --config config/testA.yaml --out results/calib/DSLR55_4m_full.json
python scripts/02_calibrate.py data/calib/IPHONE5X_2m --board Letter189 --camera IPHONE5X --model full --config config/testA.yaml --out results/calib/IPHONE5X_2m_full.json
python scripts/02_calibrate.py data/calib/IPHONE5X_4m --board Letter189 --camera IPHONE5X --model full --config config/testA.yaml --out results/calib/IPHONE5X_4m_full.json
```

## 2. Extrinsic pose checks

Place the six matching A6 board RAW images in `data/pose/`. The original Test A pose filenames use camera and distance; B uses run and camera. This check assesses alignment, depth, tilt and reprojection error; it does not directly transform scalar displacement.

```bash
python scripts/03_check_pose.py data/pose/DSLR55_2m.CR2 --calib results/calib/DSLR55_2m_full.json --board A6 --config config/testA.yaml --out results/pose/DSLR55_2m_full.json
python scripts/03_check_pose.py data/pose/DSLR55_4m.CR2 --calib results/calib/DSLR55_4m_full.json --board A6 --config config/testA.yaml --out results/pose/DSLR55_4m_full.json
python scripts/03_check_pose.py data/pose/IPHONE5X_2m.DNG --calib results/calib/IPHONE5X_2m_full.json --board A6 --config config/testA.yaml --out results/pose/IPHONE5X_2m_full.json
python scripts/03_check_pose.py data/pose/IPHONE5X_4m.DNG --calib results/calib/IPHONE5X_4m_full.json --board A6 --config config/testA.yaml --out results/pose/IPHONE5X_4m_full.json
python scripts/03_check_pose.py data/pose/B-2-55_DSLR.CR2 --calib results/calib/DSLR55_2m_full.json --board A6 --config config/testB.yaml --out results/pose/B-2-55_DSLR.json
python scripts/03_check_pose.py data/pose/B-2-55_IPHONE.DNG --calib results/calib/IPHONE5X_2m_full.json --board A6 --config config/testB.yaml --out results/pose/B-2-55_IPHONE.json
```

## 3. Index and process Test A

Put the original files in `data/runs/A-2-55/{DSLR,IPHONE}` and `data/runs/A-4-55/{DSLR,IPHONE}`. Use the included reference logs. Check each first filename and frame count. Reindex to generate paths appropriate for your machine, not old absolute paths.

```bash
python tools/process_run.py A-2-55 --config config/testA.yaml --reindex --index-only
python tools/process_run.py A-4-55 --config config/testA.yaml --reindex --index-only
python tools/process_run.py A-2-55 --config config/testA.yaml --calib-dslr results/calib/DSLR55_2m_full.json --calib-iphone results/calib/IPHONE5X_2m_full.json --jobs 2
python tools/process_run.py A-4-55 --config config/testA.yaml --calib-dslr results/calib/DSLR55_4m_full.json --calib-iphone results/calib/IPHONE5X_4m_full.json --jobs 2
```

## 4. Test B detection and recovery

Place the original seven RAWs per camera into `data/runs/B-2-55/{DSLR,IPHONE}`. Only index with `process_run.py`; do not invoke the standard reference analysis since the required independent reference was not acquired.

```bash
python tools/process_run.py B-2-55 --config config/testB.yaml --reindex --index-only
python tools/recover_testB.py DSLR
python tools/recover_testB.py IPHONE
python tools/recover_testB.py IPHONE --track
```

Optional original detection comparison: use `scripts/05_track.py` with the B frame index, matching 2 m calibration and `config/testB.yaml`. Original tracking fails without the initial zero. Canon recovery can be attempted with `python tools/recover_testB.py DSLR --track` but the recorded dataset still failed baseline detection; do not fabricate a baseline or a displacement curve. For a new structural experiment measure actual reference deflections and repeat physical cycles.

## 5. Final summary

```bash
python scripts/07_summarize.py --config config/testA.yaml --mc-test A --out results/summary_final_A
python scripts/08_monte_carlo.py --config config/testA.yaml --inputs results/summary_final_A/mc_inputs.csv --out results/summary_final_A
python tools/final_findings.py
```

Only Test A feeds the statistical model. The supplemental script is specific to the final recorded dataset, not a general analysis API. The generated distance grid is not a field deployment recommendation.

## Original tests

With full dependencies, run `python tests/regression_v3.py`, `python tests/test_letter189.py`, and optionally `python tests/selftest.py` (synthetic full pipeline; may take several minutes). Historical logs in `legacy/` are not evidence of current RAW or hardware validation.
