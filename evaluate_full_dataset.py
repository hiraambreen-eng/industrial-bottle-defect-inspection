"""Evaluate the fixed bottle baseline on an official MVTec AD Bottle split."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from inspect_defects import CATEGORIES, inspect_image, load_model


def read_png(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (900, 900):
        raise ValueError(f"Missing, unreadable or wrong size (expected 900x900): {path}")
    return image


def digest(image):
    return hashlib.sha256(image.tobytes()).digest()


def test_manifest(dataset):
    train = sorted((dataset / "train/good").glob("*.png"))
    tests = {category: sorted((dataset / "test" / category).glob("*.png"))
             for category in CATEGORIES}
    if len(train) != 209 or len(tests["good"]) != 20 or sum(map(len, tests.values())) != 83:
        raise ValueError(f"Expected 209 train, 20 good test, 63 defective test. "
                         f"Found train={len(train)}, test={ {k: len(v) for k, v in tests.items()} }")
    for category in CATEGORIES[1:]:
        expected = {f"{path.stem}_mask.png" for path in tests[category]}
        observed = {path.name for path in (dataset / "ground_truth" / category).glob("*.png")}
        if not expected or expected != observed:
            raise ValueError(f"{category}: missing masks={sorted(expected - observed)}, "
                             f"unexpected masks={sorted(observed - expected)}")
    return train, tests


def divide(numerator, denominator):
    return numerator / denominator if denominator else None


def summarize(rows):
    counts = Counter((row["truth"], row["prediction"]) for row in rows)
    tn, fp = counts["OK", "OK"], counts["OK", "NOK"]
    fn, tp = counts["NOK", "OK"], counts["NOK", "NOK"]
    classified = tn + fp + fn + tp
    return dict(total=len(rows), classified=classified, unclassified=len(rows) - classified,
                confusion_matrix=[[tn, fp], [fn, tp]], label_order=["OK", "NOK"],
                tp=tp, tn=tn, fp=fp, fn=fn, accuracy=divide(tp + tn, classified),
                precision=divide(tp, tp + fp), recall=divide(tp, tp + fn),
                specificity=divide(tn, tn + fp), f1=divide(2 * tp, 2 * tp + fp + fn),
                false_alarm_rate=divide(fp, fp + tn))


def localize(mask, truth, valid, warp):
    aligned_truth = cv2.warpAffine(
        truth.astype(np.uint8), warp, mask.shape[::-1],
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    ).astype(bool)
    predicted = mask != 0
    tp = int(np.count_nonzero(predicted & aligned_truth & valid))
    fp = int(np.count_nonzero(predicted & ~aligned_truth & valid))
    fn = int(np.count_nonzero(~predicted & aligned_truth & valid))
    return aligned_truth, dict(pixel_tp=tp, pixel_fp=fp, pixel_fn=fn,
                               pixel_precision=divide(tp, tp + fp), pixel_recall=divide(tp, tp + fn),
                               pixel_iou=divide(tp, tp + fp + fn),
                               gt_excluded=int(np.count_nonzero(aligned_truth & ~valid)))


def evaluate(dataset, model_path, references, output):
    train, tests = test_manifest(dataset)
    model = load_model(model_path)
    reference_hashes = {digest(read_png(references / f"good_{i:02}.png")) for i in range(10)}
    train_hashes = {digest(read_png(path)) for path in train}
    # Validate all coordinates and joins before writing metrics.
    manifest = []
    seen = set()
    for category, paths in tests.items():
        for path in paths:
            key = digest(read_png(path))
            if key in reference_hashes or key in train_hashes or key in seen:
                raise ValueError(f"Exact decoded grayscale overlap or duplicate: {category}/{path.name}")
            seen.add(key)
            mask_path = dataset / "ground_truth" / category / f"{path.stem}_mask.png"
            if category != "good":
                mask = read_png(mask_path)
                if not mask.any() or not np.isin(mask, [0, 255]).all():
                    raise ValueError(f"Expected a nonempty binary mask: {mask_path}")
            manifest.append((category, path, mask_path))

    examples = output / "examples"
    examples.mkdir(parents=True, exist_ok=True)
    rows, illustrated = [], set()
    for category, path, mask_path in manifest:
        row = dict(category=category, image=path.name, truth="OK" if category == "good" else "NOK",
                   prediction="UNCLASSIFIED", pixels=None, ecc=None, excluded=None, error="",
                   pixel_tp=None, pixel_fp=None, pixel_fn=None, pixel_precision=None,
                   pixel_recall=None, pixel_iou=None, gt_excluded=None)
        rows.append(row)
        try:
            aligned, _, valid, mask, pixels, verdict, ecc, warp = inspect_image(
                read_png(path), *model, return_warp=True
            )
        except (cv2.error, ValueError) as error:
            row["error"] = str(error)
            continue
        row.update(prediction=verdict, pixels=pixels, ecc=ecc, excluded=int(valid.size - valid.sum()))
        truth = np.zeros(mask.shape, dtype=bool)
        if category != "good":
            truth, metrics = localize(mask, read_png(mask_path) != 0, valid, warp)
            row.update(metrics)
        if category not in illustrated or verdict != row["truth"]:
            overlay = cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
            overlay[~valid] = (100, 100, 100)
            overlay[(mask != 0) & ~truth] = (0, 0, 255)
            overlay[truth & (mask == 0) & valid] = (0, 255, 0)
            overlay[(mask != 0) & truth] = (0, 255, 255)
            if not cv2.imwrite(str(examples / f"{category}_{path.stem}.png"), overlay):
                raise OSError("Could not save overlay")
            illustrated.add(category)

    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    overall = summarize(rows)
    localized = [r for r in rows if r["pixel_tp"] is not None]
    tp, fp, fn = (sum(r[key] for r in localized) for key in ("pixel_tp", "pixel_fp", "pixel_fn"))
    summary = dict(image_level=overall, categories={
        category: summarize([r for r in rows if r["category"] == category]) for category in CATEGORIES
    }, pixel_level=dict(images=len(localized), tp=tp, fp=fp, fn=fn,
                        precision=divide(tp, tp + fp), recall=divide(tp, tp + fn),
                        iou=divide(tp, tp + fp + fn),
                        excluded_gt_pixels=sum(r["gt_excluded"] for r in localized)))
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    cases = [f"- {r['category']}/{r['image']}: expected {r['truth']}, "
             f"got {r['prediction']}; {r['error'] or str(r['pixels']) + ' flagged pixels'}"
             for r in rows if r["truth"] != r["prediction"]]
    analysis = "# Inspection failures\n\n" + ("\n".join(cases) or "No image-level failure recorded.")
    analysis += ("\n\nReview CSV pixel FN, excluded pixels and GT exclusions for missed regions. "
                 "Overlays use red for prediction only, green for ground truth only, "
                 "yellow for overlap and gray for excluded area. "
                 "Reflection and lighting causes require visual review.\n")
    (output / "failure_cases.md").write_text(analysis, encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=project / "data/bottle")
    parser.add_argument("--model", type=Path, default=project / "results/normal_model/normal_model.npz")
    parser.add_argument("--output", type=Path, default=project / "results/full_evaluation")
    args = parser.parse_args()
    try:
        evaluate(args.dataset, args.model, project / "reference/dataset/references", args.output)
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(f"Evaluation stopped: {error}") from error


if __name__ == "__main__":
    main()
