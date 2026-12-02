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

## Full evaluation · Pending official dataset

Download **Bottle** through the form under **Download dataset** on the official MVTec AD page. Use the official full archive if the download is only available as a single package. Extract its bottle folder under `data/bottle/` with `train/good/`, `test/{good,broken_small,broken_large,contamination}/`, and matching defect category directories under `ground_truth/`.

```powershell
.\.venv\Scripts\python.exe evaluate_full_dataset.py
```

Expected counts are 209 training and 83 test images (20 good and 63 defective). The evaluator checks image dimensions, mask filenames and binary contents, and exact decoded grayscale duplication against model and official train images and within the test split. Edited and near-duplicate images can evade this check. Evaluation reports unclassified rows separately. The image-level denominators use classified samples. Ground-truth masks are resampled onto the prediction grid with the same ECC transform using nearest-neighbor sampling. Pixel metrics pool classified defective images over their valid regions. CSV and summary report exclusions, and examples use red for prediction only, green for annotation only, yellow for overlap and gray for excluded area. Full metrics remain pending.

## Data and attribution

The baseline is adapted from Iván Júdez's [Bottle Defect Detection](https://github.com/Mrchuki/bottle-defect-detection). The upstream code is MIT-licensed. Its notice is preserved in [THIRD_PARTY_LICENSE.txt](THIRD_PARTY_LICENSE.txt).

Bottle images come from [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) by Paul Bergmann, Michael Fauser, David Sattlegger and Carsten Steger. The dataset is CC BY-NC-SA 4.0. Commercial use is prohibited. Dataset, reference checkout, model and generated images are excluded from the publication tree. See [PUBLICATION_CHECKLIST.md](PUBLICATION_CHECKLIST.md) for release preparation.

## Local verification

A fresh Windows virtual environment installed the pinned requirements and passed pip check. Image loading, ECC, reference model construction and bundled inspection ran in that environment. The bundled predictions CSV reproduced its original SHA-256 hash. Streamlit returned HTTP 200 on its local health endpoint. Streamlit AppTest exercised multi-upload with one OK image, one NOK image and one corrupt file, and verified the image panels, verdicts, error display and CSV download control. CSV serialization and affine mask scoring were checked separately. Browser interactions and real official-mask evaluation remain unverified.
