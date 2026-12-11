# Publish the repository

Suggested name: `vision-load-rating`.

Suggested description: *AprilTag-based displacement measurement, photogrammetric calibration, and conditional load-rating uncertainty analysis.*

1. Extract the ZIP and open its `vision-load-rating` folder in VS Code.
2. Review the included data, author attribution, institutional permission and licensing. Start private if unsure. No license has been selected automatically; GitHub public visibility alone is not an open-source license.
3. Create a new empty repository on GitHub. Do not initialize a README or other files, because this package already has them.
4. From the extracted folder, run `git init -b main`, `git add .`, `git status` and review the staged files before committing. Configure your Git name/email locally if prompted.
5. Run `git commit -m "Initial release of CES 6876 research pipeline"`, then `git remote add origin https://github.com/YOUR-USERNAME/vision-load-rating.git` and `git push -u origin main`. Replace YOUR-USERNAME and the repository name with your own.
6. Verify the README and plots render, and inspect the Actions reproduction job. The GitHub workflow has not been run remotely by the packaging process.
7. If publishing a paper, add the eventual DOI and repository URL to `CITATION.cff` and the README. Consider releasing a versioned archive through an institutional repository after author review.

Keep original RAW acquisitions in a separately managed dataset/archive. Do not override `.gitignore` just to commit them. The report/manuscript is not included; add it only if sharing rights and publication plans allow it.
