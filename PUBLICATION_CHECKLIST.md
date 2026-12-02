# GitHub Publication Checklist

- Proposed repository: `hiraambreen-eng/industrial-bottle-defect-inspection`
- Description: Automated industrial bottle defect inspection using Python, OpenCV, statistical anomaly detection, ECC image alignment and Streamlit. Evaluated on the official MVTec AD Bottle dataset with 90.36% classification accuracy.
- Topics: `python`, `opencv`, `computer-vision`, `industrial-machine-vision`, `anomaly-detection`, `quality-control`, `streamlit`, `defect-detection`
- Proposed visibility: public, pending explicit approval.

## Before publication

- [x] Confirm the GitHub connector login is hiraambreen-eng.
- [ ] Verify CLI authentication with gh auth status. GitHub CLI was unavailable in the Windows session.

- [x] Confirm MIT is compatible with the code-only publication scope. Preserve the upstream copyright and permission notice in THIRD_PARTY_LICENSE.txt. Dependencies are installed separately and retain their own licenses.
- [x] Review the tracked files and current documentation diff. A common credential-pattern scan found no matches in HEAD or tracked working files.
- [x] Verify local Git history and ignore rules exclude the dataset archive, extracted datasets, generated images, screenshots, reports, models, virtual environments, secrets and the upstream checkout.
- [x] Document the official 83-image baseline, mask metrics and evaluation limitations.
- [ ] Confirm MIT selection and the copyright holder for original project code before adding a project LICENSE.
- [x] Review and commit the current documentation locally. The browser download check is tracked separately.
- [ ] Confirm the destination repository under the existing account, visibility and first push before any remote action.
- [ ] Confirm CSV download completion in the target browser and open the downloaded file. Automated CSV content checks passed, but the browser session did not return a saved file.


## Licensing scope

The pinned upstream source code uses the MIT license. Its terms permit redistribution and modification provided the upstream copyright and permission notice are retained. Original project code can be released under MIT by its rights holder. The MVTec AD data and data-derived images are excluded from the proposed Git tree. MVTec AD remains under CC BY-NC-SA 4.0. Dependencies listed in requirements.txt are installed separately under their respective licenses.

## Final regression

The official 83-image evaluator rerun reproduced predictions.csv, summary.json and failure_cases.md byte for byte. The saved normal-model SHA-256 matched the verified baseline. The dependency check and Git whitespace check passed.
