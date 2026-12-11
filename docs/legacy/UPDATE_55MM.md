# V3.1 — Canon 55 mm update

## Install without losing your data
Extract the ZIP into a new directory, keeping the old V3 intact. The archive's root is `camera_pipeline_v3_55mm`. Copy existing iPhone calibration photos and the iPhone pose photo to the matching folders in the new directory. Do not copy old DSLR60 calibration images, pose images, or analysis results as DSLR55 files. Capture fresh images at the 55 mm mechanical stop. The old V3 venv can be activated using its original location; then change directory to the new project. Alternatively create a fresh venv using README.md. Do not move the existing venv directory. Copy measured tag/board/specimen dimensions and any measured reference uncertainty into both config files; do not overwrite either new config wholesale. Keep all originals and old results archived.

## Camera names and checks
- `DSLR55` replaces `DSLR60` everywhere in active calibration, tracking, run IDs, Q2 pairing, plot labels and Monte Carlo configuration. The camera body remains Canon EOS 60D.
- 55 mm EXIF tolerance is ±0.5 mm (normally exactly 55 mm in integer EXIF); 250 mm retains ±2 mm; iPhone retains its existing tolerance. Missing metadata is not silently accepted. The `tools/check_focal.py` utility lists EXIF checks without RAW decoding.
- `project.yaml` retains the original RMS limit of 0.3 px. `trial.yaml` uses 1.0 px for preliminary validation only; do not treat this as a certified accuracy limit. Keep the configuration consistent throughout each run. A PASS under the trial criterion does not imply a production PASS.
- The physical nominal scale at 2 m is 0.15636 mm/px for Canon 55 mm and 0.14304 mm/px for iPhone 5x. Canon's mm/px is about 9.3% larger. Q2 compares simultaneous paired state means under the same load and standoff, not an exact matched-scale experiment. The paired CSV includes mm and px errors, measured scale ratio, and both RMSE ratios. Report the difference and revise the Q2 wording in the report/presentation.

## PowerShell: 2 m preliminary trial
Run from the new project root with the existing environment activated. Set the zoom at the 55 mm mechanical stop, tape the zoom ring, and lock focus at the target distance. Collect 20–25 sharp calibration photos with diverse poses. Save Canon images in `data/calib/DSLR55_2m/` and the separate pose image in `data/pose/DSLR55_2m.CR2`. Use the same settings from calibration through the experiment.

```powershell
New-Item -ItemType Directory -Force data/calib/DSLR55_2m, data/pose
python tools/check_focal.py data/calib/DSLR55_2m --camera DSLR55 --config config/trial.yaml
python scripts/02_calibrate.py data/calib/DSLR55_2m --board Letter --camera DSLR55 --config config/trial.yaml --out results/calib/DSLR55_2m_trial.json
python scripts/03_check_pose.py data/pose/DSLR55_2m.CR2 --calib results/calib/DSLR55_2m_trial.json --board Letter --config config/trial.yaml --out results/pose/DSLR55_2m_trial.json
python scripts/02_calibrate.py data/calib/IPHONE5X_2m --board Letter --camera IPHONE5X --config config/trial.yaml --out results/calib/IPHONE5X_2m_trial.json
python scripts/03_check_pose.py data/pose/IPHONE5X_2m.DNG --calib results/calib/IPHONE5X_2m_trial.json --board Letter --config config/trial.yaml --out results/pose/IPHONE5X_2m_trial.json
```

Only run pose checks after the matching intrinsic calibration passes. Retake the pose at the actual tag plane when the camera moves. Inspect the physical plausibility, RMS, and coverage as well as PASS status. Repeat calibration if optical settings change. Use actual measured printed board sizes in both configs.

## Preliminary Test A at 2 m
Use pilot ID `P-A-2-55`. The two cameras' image folders are `data/runs/P-A-2-55/DSLR` and `data/runs/P-A-2-55/IPHONE`. Create the reference sheet before collecting the experimental images; fill in measured references and first filename for each state. Default is one unrecorded conditioning cycle followed by three recorded cycles, seven states, ten frames per state. If changing the pilot cycle count, configure before creating the sheet and collecting photos.

```powershell
python tools/make_reference_template.py P-A-2-55 --config config/trial.yaml
# After collecting both sets of images and filling reference.csv:
python tools/process_run.py P-A-2-55 --config config/trial.yaml --index-only
# Review the generated frame indexes, then:
python tools/process_run.py P-A-2-55 --config config/trial.yaml --calib-dslr results/calib/DSLR55_2m_trial.json --calib-iphone results/calib/IPHONE5X_2m_trial.json
python scripts/07_summarize.py --config config/trial.yaml --include-pilots --mc-test A --out results/summary_trial
```

Use the strict configuration and separately named output folders for later production runs. Archive trial results rather than mixing them with production summaries. See README.md for the complete methodology. The separate original V3 test report is historical; see TEST_RESULTS.txt for checks actually rerun on this version.
