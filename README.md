# Vision-Based Displacement Measurement for Diagnostic Bridge Load Rating

**Experimental characterization, accuracy requirements, and decision risk**

Research software accompanying the CES 6876 (Smart City Built Infrastructure), University of Central Florida, Fall 2026 final project by Md Khairul Hasan. This repository packages the final V3.1 Letter189 pipeline and the processed laboratory measurements used in the final report.

The pipeline tracks two AprilTags in single-camera images, estimates relative displacement, characterizes laboratory comparison errors, and propagates a fitted error model into diagnostic bridge load-rating scenarios. The project is exploratory research software, not a certified bridge assessment tool.

## Study overview

| Experiment | Cameras | Standoff | Recorded cycles | States/cycle | Frames/state/camera | Images |
|---|---|---|---:|---:|---:|---:|
| Test A: spacer displacement | Canon EOS 60D (55 mm), iPhone 16 Pro (5×) | 2 m | 3 | 7 | 3 | 126 |
| Test A: spacer displacement | Same | 4 m | 3 | 7 | 3 | 126 |
| Test B: three-point bending | Same | 2 m | 1 | 7 | 1 | 14 |
| **Total** | | | | | | **266** |

Test A provided 60 nonzero-state averages (15 per camera–distance configuration). Reference displacement is calculated from measured individual plate thicknesses, not independently verified assembled stack heights. Test B is a structural tracking demonstration without independent beam-deflection ground truth.

### Selected results

| Configuration | Test A RMSE (mm) | Bias (mm) | Within-state SD (mm) | Across-cycle SD (mm) |
|---|---:|---:|---:|---:|
| Canon 2 m | 0.2073 | +0.1555 | 0.0217 | 0.1255 |
| iPhone 2 m | 0.1147 | +0.0088 | 0.0146 | 0.1187 |
| Canon 4 m | 0.1459 | +0.0369 | 0.0533 | 0.1462 |
| iPhone 4 m | 0.1538 | −0.0346 | 0.0330 | 0.1672 |

![Test A measured versus reference displacement](results/additional_analysis/plots/response.png)

- Both targets were detected in all 252 Test A images.
- Stationary-reference subtraction reduced diagnostic RMSE by 7–57%; homography was not uniformly better.
- Test B illumination normalization increased combined dual-tag detection from 7/14 to 12/14, recovering all seven iPhone states. The Canon initial baseline remained unavailable.
- Rating-error tolerance and classification risk depend on structural response magnitude, measurement bias and rating sensitivity. Monte Carlo probabilities are conditional on the fitted laboratory model.

![Conditional rating classification probabilities](results/additional_analysis/plots/risk.png)

## Quick start: reproduce the final numerical results (no RAW images needed)

Use Python 3.11 (the repository also retains the original Python 3.11–3.13 pipeline recommendations). Run all commands from the repository root. On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-analysis.txt
python tools/reproduce.py
```

On macOS/Linux, substitute the environment creation and activation commands:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python tools/reproduce.py
```

The reproduction tool copies the four recorded Test A tracking tables, reruns the reference comparison, summary, Monte Carlo and supplemental analysis, and compares against the recorded study metrics. It does **not** overwrite the original processed measurements. The saved recovered iPhone Test B sequence is an input, not newly tracked. Outputs appear in `reproduced/` (ignored by Git). For a second run use `python tools/reproduce.py --out reproduced/run2`.

The original full-image pipeline needs additional packages and the original RAW images; see [RAW workflow](docs/RAW_WORKFLOW.md). The GitHub Actions workflow checks processed-data reproduction automatically when enabled on GitHub. It does not test RAW decoding.

## Repository structure

```text
vision-load-rating/
├── config/                  # Historical project/trial and final testA/testB YAML
├── scripts/                 # Numbered pipeline stages 00–08
├── vdm/                     # Calibration, geometry, detection and statistics modules
├── tools/                   # Run orchestration, recovery and final reproduction
├── tests/                   # Original regression and synthetic checks
├── data/                    # Reference logs + empty acquisition directories
├── results/                 # Recorded calibration, tracking and derived results
│   ├── calib/               # Four final intrinsic calibrations and plots
│   ├── pose/                # Six final extrinsic checks
│   ├── runs/                # Test A tracks/metrics and original Test B frame indices
│   ├── recovery/            # Recovered Test B iPhone track
│   ├── summary_final_A/     # Saved summary and Monte Carlo inputs/curves
│   └── additional_analysis/ # Supplemental metrics, risk and figures
├── docs/                    # Experimental details, limitations, provenance
├── .github/workflows/       # Automated reproduction check
├── requirements.txt         # Full pipeline dependencies
├── requirements-analysis.txt # Processed-data analysis dependencies
└── CITATION.cff             # Citation metadata
```

## Method and workflow

```mermaid
flowchart TD
    A[00: Print targets] --> C[02: Intrinsic calibration]
    B[01: Synthetic check] --> C
    C --> D[03: Extrinsic pose quality check]
    C --> F[05: Undistort and track tags]
    D -. alignment assessment .-> E[04: Index acquired frames]
    E --> F
    F --> G[06: Compare Test A with spacer references]
    G --> H[07: Summary and fitted error model]
    H --> I[08: Monte Carlo rating error]
    F --> J[Test B illumination recovery]
    I --> K[Supplemental findings and decision risk]
    J --> K
```

Intrinsics directly enter coordinate undistortion; extrinsics assess camera-to-target pose and are not directly used by the primary scalar displacement equation. See [experimental and statistical details](docs/EXPERIMENT.md), [validation](docs/VALIDATION.md), and [data provenance](docs/DATA.md).

## Scope and limitations

Submillimeter RMSE is comparison error for the laboratory measurement procedure, not traceable sensor-only accuracy. Manual repositioning, relaxed calibration tolerances, differing exposure settings and limited replication constrain interpretation. The Monte Carlo model uses Gaussian error components fitted to only two distance-specific regressions per camera. Deflection replacing strain is a hypothetical application of the adopted rating equation; the ±5% rating tolerance and 95% coverage target are research criteria, not code requirements. No bridge safety, field operating distance or structural failure probability is established. Test B is excluded from the fitted error model.

## Citation and publication

Please cite the associated final project report: *Vision-Based Displacement Measurement for Diagnostic Bridge Load Rating: Experimental Characterization, Accuracy Requirements, and Decision Risk*, Md Khairul Hasan, University of Central Florida, CES 6876, 2026. `CITATION.cff` provides editable software metadata. No DOI, peer-reviewed publication or remote URL is claimed. Update citation details if the study is published. Claude and ChatGPT assisted with code development, analysis and preparation; the author should review contributions and attribution before release.

## Licensing and redistribution

No open-source license has been selected on the author's behalf. Before making the repository public, confirm rights to the code, processed data and figures and choose the intended license. The included metadata does not grant reuse permission. Review institutional/course policies and any coauthor obligations. See [publication checklist](docs/PUBLISH.md).
