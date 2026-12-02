"""Run the notebook baseline on the bundled test set using the saved normal model."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import shutil

import cv2
import numpy as np

from align_sample import align_ecc


CATEGORIES = ("good", "broken_small", "broken_large", "contamination")
PIXEL_THRESHOLD = 6
IMAGE_THRESHOLD = 500


def load_model(path):
    """Read the fixed ECC template and verify the saved model maps."""
    with np.load(path) as model:
        base = model["aligned_stack"][0]
        mean, tolerance, count = (model[key] for key in ("mean", "tolerance", "count"))
        sample_count = len(model["names"])
    if (
        base.ndim != 2 or base.dtype != np.uint8 or sample_count != 10
        or any(array.shape != base.shape or not np.isfinite(array).all()
               for array in (mean, tolerance, count))
        or np.any(tolerance < 2) or np.any((count < 1) | (count > sample_count))
    ):
        raise ValueError("Invalid normal model maps or base image")
    supported = count == sample_count
    if not supported.any():
        raise ValueError("Normal model has no fully supported pixels")
    return base, mean, tolerance, supported


def inspect_image(image, base, mean, tolerance, supported, *, return_warp=False):
    """Return alignment, difference, mask and verdict for a grayscale image."""
    if image.shape != base.shape:
        raise ValueError(f"Expected shape {base.shape}, got {image.shape}")
    aligned, valid, correlation, warp = align_ecc(base, image)
    if not np.isfinite(correlation) or not np.isfinite(warp).all():
        raise ValueError("ECC returned a non-finite fit")

    # Match the 5x5 blur footprint and border handling used in Milestone 03.
    blur_valid = cv2.erode(
        valid.astype(np.uint8), np.ones((5, 5), np.uint8),
        borderType=cv2.BORDER_REFLECT_101,
    )
    valid = blur_valid.astype(bool) & supported
    if not valid.any():
        raise ValueError("No valid overlap after ECC and preprocessing")

    smooth = cv2.GaussianBlur(aligned.astype(np.float32), (5, 5), 0)
    difference = np.abs(smooth - mean)
    score = difference / tolerance
    if not np.isfinite(difference).all() or not np.isfinite(score).all():
        raise ValueError("Non-finite difference or anomaly score")
    candidates = ((score > PIXEL_THRESHOLD) & valid).astype(np.uint8) * 255
    mask = cv2.morphologyEx(candidates, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    mask[~valid] = 0
    pixels = int(cv2.countNonZero(mask))
    result = (aligned, difference, valid, mask, pixels,
              "NOK" if pixels > IMAGE_THRESHOLD else "OK", correlation)
    return (*result, warp) if return_warp else result


def save_outputs(source, folder, aligned, difference, valid, mask, pixels, verdict):
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, folder / "input.png")
    difference_view = cv2.applyColorMap(np.rint(difference).clip(0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    difference_view[~valid] = (70, 70, 70)
    annotated = cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
    flagged = mask != 0
    annotated[flagged] = (0, 0, 255)
    cv2.rectangle(annotated, (0, 0), (520, 50), (25, 25, 25), -1)
    cv2.putText(annotated, f"{source.stem}: {verdict} | {pixels} px", (12, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)
    for name, image in (
        ("aligned.png", aligned), ("absolute_difference.png", difference_view),
        ("defect_mask.png", mask), ("annotated.png", annotated),
    ):
        if not cv2.imwrite(str(folder / name), image):
            raise OSError(f"Could not save {folder / name}")


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=project / "results/normal_model/normal_model.npz")
    parser.add_argument("--tests", type=Path, default=project / "reference/dataset/test")
    parser.add_argument("--output", type=Path, default=project / "results/defect_detection")
    args = parser.parse_args()
    model = load_model(args.model)
    args.output.mkdir(parents=True, exist_ok=True)

    rows = []
    for category in CATEGORIES:
        for index in range(3):
            filename = f"{category}_{index:02}.png"
            source = args.tests / filename
            truth = "OK" if category == "good" else "NOK"
            try:
                if not source.is_file():
                    raise FileNotFoundError(f"Missing {source}")
                image = cv2.imread(str(source), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError("Could not decode image")
                result = inspect_image(image, *model)
            except (OSError, ValueError, cv2.error) as error:
                message = str(error).splitlines()[0]
                rows.append((filename, truth, "", "", "", "", message))
                print(f"{filename}: UNCLASSIFIED ({message})")
                continue

            aligned, difference, valid, mask, pixels, verdict, correlation = result
            save_outputs(source, args.output / source.stem, aligned, difference, valid, mask, pixels, verdict)
            rows.append((filename, truth, verdict, pixels, f"{correlation:.9f}", int(valid.sum()), ""))
            print(f"{filename}: {verdict} ({pixels} pixels), expected {truth}")

    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image", "expected", "prediction", "defect_pixels", "ecc", "valid_pixels", "error"))
        writer.writerows(rows)

    matrix = Counter((truth, verdict) for _, truth, verdict, *_ in rows if verdict)
    tp, tn = matrix["NOK", "NOK"], matrix["OK", "OK"]
    fp, fn = matrix["OK", "NOK"], matrix["NOK", "OK"]
    failed = len(rows) - sum(matrix.values())
    precision = tp / (tp + fp) if tp + fp else "undefined"
    recall = tp / (tp + fn) if tp + fn else "undefined"
    print(f"Total={len(rows)} classified={sum(matrix.values())} unclassified={failed}")
    print(f"TP={tp} TN={tn} FP={fp} FN={fn} precision={precision} recall={recall}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
