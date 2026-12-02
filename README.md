# Industrial Bottle Defect Inspection

An educational machine vision project for inspecting top-down glass-bottle photos. Comparing raw images produces strong rim differences from shifts and reflections. This pipeline aligns the images and measures brightness deviations relative to normal bottle variation.

## Run locally on Windows

Tested with Python 3.14.4 and the dependencies in requirements.txt. From the project root in PowerShell:

```powershell
git clone https://github.com/Mrchuki/bottle-defect-detection.git reference
git -C reference checkout --detach da35d7c27a18eff479b5b72258c35c410fa2f054
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe build_normal_model.py
.\.venv\Scripts\python.exe inspect_defects.py
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Use the printed local URL. Upload one or more 900 × 900 bottle images with framing similar to the source samples. The dashboard displays the input, aligned image, mask, overlay and verdict, and exports the inspection CSV. Input or alignment errors appear as unclassified.

## Architecture and method

| Entry point | Responsibility |
|---|---|
| `load_sample.py` | Decode and save a bundled bottle image |
| `align_sample.py` | Shared affine ECC and an alignment demonstration |
| `build_normal_model.py` | Create the local statistical model from ten sorted good references |
| `inspect_defects.py` | Shared detector and bundled test runner |
| `evaluate_full_dataset.py` | Validate and evaluate the independently downloaded test split |
| `streamlit_app.py` | Upload, visualize and export results from the shared detector |

ECC fits an affine transform to `good_00.png` from identity with up to 100 iterations and epsilon 1e-5. The inverse warp uses bilinear sampling and white fill. Each aligned image is blurred in float32 with a 5 × 5 Gaussian kernel and sigmaX=0.

At a pixel, for n valid normal samples I, the population statistics are:

```text
mean = sum(I) / n
std = sqrt(sum((I - mean)^2) / n)
tolerance = max(std, 2)
difference = abs(smoothed_test - mean)
z = difference / tolerance
candidates = valid AND (z > 6)
mask = valid AND Open_7x7(candidates)
P = count(mask)
NOK if P > 500, otherwise OK
```

A detector pixel is eligible when all ten model samples support it and the test blur footprint avoids warp fill. The reference notebook uses the same thresholds and opening kernel without this validity restriction. Border exclusions can suppress detections, and opening can erase small defects. Reflections, lighting changes, perspective shifts and failure to converge can affect verdicts. This is a classical statistical prototype.

## Verified bundled results

- Alignment demonstration on two good images reduced shared-pixel MAE from 9.489 to 6.928.
- All nine model ECC fits succeeded. The model stack is (10, 900, 900). Full coverage is 788,800 of 810,000 pixels, and tolerance spans 2 to 72.120 grayscale levels.
- The bundled run completed 12/12 alignments and matched 12/12 filename labels. With NOK positive, TP=9, TN=3, FP=0, FN=0. Bundled accuracy, precision, recall, specificity and F1 were 100%, and false-alarm rate was 0%. This small demonstration gives no industrial or pixel-level performance estimate.
- Local generated examples include [alignment comparison](results/alignment/ecc_comparison.png), [tolerance heatmap](results/normal_model/tolerance_heatmap.png), [annotated detection](results/defect_detection/broken_large_00/annotated.png) and [predictions CSV](results/defect_detection/predictions.csv). Generate outputs locally using the corresponding scripts. Results are excluded from Git.

## Full evaluation · Official MVTec AD Bottle split

Download **Bottle** through the form under **Download dataset** on the official MVTec AD page. Use the official full archive if the download is only available as a single package. Extract its bottle folder under `data/bottle/` with `train/good/`, `test/{good,broken_small,broken_large,contamination}/`, and matching defect category directories under `ground_truth/`.

```powershell
.\.venv\Scripts\python.exe evaluate_full_dataset.py
```

Expected counts are 209 training and 83 test images (20 good and 63 defective). The evaluator checks image dimensions, mask filenames and binary contents, and exact decoded grayscale duplication against model and official train images and within the test split. Edited and near-duplicate images can evade this check. Evaluation reports unclassified rows separately. The image-level denominators use classified samples. Ground-truth masks are resampled onto the prediction grid with the same ECC transform using nearest-neighbor sampling. Pixel metrics pool classified defective images over their valid regions. CSV and summary report exclusions, and examples use red for prediction only, green for annotation only, yellow for overlap and gray for excluded area. The supplied archive contained 209 training images, 83 test images, and 63 nonempty binary ground-truth masks. All images and masks decoded at 900 × 900. Exact decoded grayscale comparisons found no model-reference/test overlap, official train/test overlap, duplicate official test images, or bundled-test/official-test matches. The saved model and fixed detector settings were reused.

### Official baseline results

All 83 alignments succeeded and no images were unclassified. With NOK positive, the confusion matrix was `[[18, 2], [6, 57]]` (actual rows and predicted columns ordered OK, NOK). Accuracy was 90.36%, precision 96.61%, recall 90.48%, specificity 90.00%, F1 93.44%, and false-alarm rate 10.00%.

| Test category | Images | Correct verdicts | Errors | Pixel precision | Pixel recall | Pixel IoU |
|---|---:|---:|---:|---:|---:|---:|
| Good | 20 | 18 | 2 false positives | — | — | — |
| Broken small | 22 | 19 | 3 false negatives | 97.31% | 15.69% | 15.62% |
| Broken large | 20 | 20 | 0 | 81.40% | 5.17% | 5.11% |
| Contamination | 21 | 18 | 3 false negatives | 98.49% | 59.09% | 58.55% |

Over the valid aligned regions of the 63 defective images, pooled precision was 96.48%, recall 26.68%, and IoU 26.43% (1,040,650 TP, 38,023 FP, 2,859,112 FN pixels). Exclusions ranged from 21,200 to 27,536 pixels per image. Of the ground-truth pixels mapped onto the aligned frames, 853 fell outside the valid region. Pixel precision here excludes good images. In particular, all large breaks were classified correctly, yet most annotated large-break pixels were missed.

False positives were good/010 and good/019. The good/019 overlay shows flagged arcs on the rim. Reflectance or residual registration error could contribute, and the overlay alone cannot identify the cause. False negatives were broken_small/005, /008 and /015 and contamination/003, /004 and /019. All six had zero aligned annotation pixels excluded by the validity mask. Contamination/019 produced zero flagged pixels. These results measure the fixed baseline on this dataset and leave production lighting and positioning sensitivity unquantified.

Local artifacts are under `results/full_evaluation/` in `predictions.csv`, `summary.json`, `failure_cases.md`, and `examples/`. All 12 example overlays reopened at 900 × 900.

## Data and attribution

The baseline is adapted from Iván Júdez's [Bottle Defect Detection](https://github.com/Mrchuki/bottle-defect-detection). Original project code by Hira Ambreen is available under the [MIT License](LICENSE). The upstream MIT copyright and permission notice remains in [THIRD_PARTY_LICENSE.txt](THIRD_PARTY_LICENSE.txt).

Bottle images come from [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) by Paul Bergmann, Michael Fauser, David Sattlegger and Carsten Steger. The dataset is CC BY-NC-SA 4.0. Commercial use is prohibited. The dataset archive, extracted datasets, reference checkout, model, generated images and evaluation artifacts are excluded from the publication tree. See [PUBLICATION_CHECKLIST.md](PUBLICATION_CHECKLIST.md) for release preparation.

## Local verification

A fresh Windows virtual environment installed the pinned requirements and passed pip check. Image loading, ECC, reference model construction and bundled inspection ran in that environment. The bundled predictions CSV reproduced its original SHA-256 hash. Streamlit returned HTTP 200 on its local health endpoint. Streamlit AppTest exercised multi-upload with one OK image, one NOK image and one corrupt file, and verified the image panels, verdicts, error display and CSV download control. CSV serialization and affine mask scoring were checked separately. Browser verification used a single upload batch with four official files, one per category. The original, aligned image, mask and overlay loaded for each sample. Verdicts and counts matched the official CSV: good/010 NOK (1,697), broken_small/005 OK (278), broken_large/000 NOK (5,380) and contamination/019 OK (0). Adding a corrupt PNG displayed an unclassified decode error alongside the valid results. Automated checks verified the generated CSV fields and counts. Browser download completion could not be confirmed. Local screenshots are under the Git-ignored results/dashboard_check directory.
