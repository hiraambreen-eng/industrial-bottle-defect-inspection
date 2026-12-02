"""Build the notebook's statistical normal model from the ten good references."""

from pathlib import Path

from align_sample import align_ecc

import cv2
import matplotlib.pyplot as plt
import numpy as np


def main():
    project = Path(__file__).resolve().parent
    samples = project / "reference" / "dataset" / "references"
    output = project / "results" / "normal_model"
    names = [f"good_{index:02}.png" for index in range(10)]
    base = cv2.imread(str(samples / names[0]), cv2.IMREAD_GRAYSCALE)
    if base is None:
        raise SystemExit(f"Base image {names[0]} could not be loaded. Model skipped.")

    aligned_images = [base]
    warp_masks = [np.ones(base.shape, dtype=bool)]
    failures = []
    comparison = None
    for name in names[1:]:
        moving = cv2.imread(str(samples / name), cv2.IMREAD_GRAYSCALE)
        try:
            if moving is None or moving.shape != base.shape:
                raise ValueError("unreadable image or dimensions differ from the base")
            aligned, valid, correlation, warp = align_ecc(base, moving)
            if not valid.any() or not np.isfinite(correlation) or not np.isfinite(warp).all():
                raise ValueError("ECC returned an invalid fit or empty overlap")
        except (cv2.error, ValueError) as error:
            failures.append(name)
            print(f"FAIL {name}: {error}")
            continue

        aligned_images.append(aligned)
        warp_masks.append(valid)
        print(f"PASS {name}: ECC {correlation:.6f}")
        if comparison is None:
            comparison = (moving, aligned, name)

    print(f"Base: {names[0]}; ECC succeeded: {len(aligned_images) - 1}; failed: {len(failures)}")
    if failures:
        raise SystemExit(f"Model skipped because these references failed: {', '.join(failures)}")

    raw_stack = np.stack(aligned_images)
    smoothed = np.stack([
        cv2.GaussianBlur(image.astype(np.float32), (5, 5), 0) for image in raw_stack
    ])
    # Keep a smoothed sample only when its entire Gaussian footprint is valid.
    # Reflect the mask at the frame edge, matching GaussianBlur's default border.
    kernel = np.ones((5, 5), dtype=np.uint8)
    valid = np.stack([
        cv2.erode(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_REFLECT_101) == 1
        for mask in warp_masks
    ])
    count = valid.sum(axis=0, dtype=np.uint8)
    mean = np.sum(smoothed, axis=0, where=valid) / count
    variance = np.sum((smoothed - mean) ** 2, axis=0, where=valid) / count
    std = np.sqrt(variance)
    tolerance = np.maximum(std, 2.0)
    for label, array in (
        ("aligned stack", raw_stack), ("smoothed stack", smoothed),
        ("mean", mean), ("std", std), ("tolerance", tolerance), ("count", count),
    ):
        if not np.isfinite(array).all():
            raise SystemExit(f"Non-finite values in {label}. Model skipped.")
        print(f"{label}: shape={array.shape}, range=[{array.min():.6f}, {array.max():.6f}]")
    print(f"Full coverage: {np.count_nonzero(count == len(names))} / {count.size}")

    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "normal_model.npz", names=names, aligned_stack=raw_stack,
        smoothed_stack=smoothed, valid=valid, count=count, mean=mean, std=std,
        tolerance=tolerance,
    )
    mean_png = np.rint(mean).astype(np.uint8)
    if not cv2.imwrite(str(output / "mean.png"), mean_png):
        raise SystemExit("Could not write mean.png")

    fig, ax = plt.subplots(layout="constrained")
    heatmap = ax.imshow(tolerance, cmap="magma", vmin=2)
    ax.set_title("Normal tolerance")
    ax.axis("off")
    fig.colorbar(heatmap, ax=ax, label="Grayscale levels")
    fig.savefig(output / "tolerance_heatmap.png", dpi=150)
    plt.close(fig)

    moving, aligned, name = comparison
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    for ax, image, title in zip(
        axes, (base, moving, aligned), (f"Base: {names[0]}", f"Before: {name}", "After ECC")
    ):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(output / "aligned_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
