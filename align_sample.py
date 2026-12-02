"""Align two bundled good bottle images using the reference notebook's ECC method."""

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def align_ecc(reference, moving):
    """Return the affine-aligned image, its valid sampling mask, and ECC fit."""
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)
    correlation, warp = cv2.findTransformECC(
        reference, moving, warp, cv2.MOTION_AFFINE, criteria
    )

    height, width = reference.shape
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    aligned = cv2.warpAffine(moving, warp, (width, height), flags=flags, borderValue=255)
    coverage = cv2.warpAffine(
        np.ones(moving.shape, dtype=np.float32), warp, (width, height), flags=flags
    )
    return aligned, coverage == 1, correlation, warp


def main():
    project = Path(__file__).resolve().parent
    samples = project / "reference" / "dataset" / "references"
    output = project / "results" / "alignment"
    reference = cv2.imread(str(samples / "good_00.png"), cv2.IMREAD_GRAYSCALE)
    moving = cv2.imread(str(samples / "good_01.png"), cv2.IMREAD_GRAYSCALE)
    if reference is None or moving is None:
        raise SystemExit("Could not load good_00.png and good_01.png.")
    if reference.shape != moving.shape:
        raise SystemExit("ECC demo requires matching image dimensions.")

    try:
        aligned, valid, correlation, warp = align_ecc(reference, moving)
    except cv2.error as error:
        raise SystemExit(f"ECC alignment failed: {error}") from error

    height, width = reference.shape

    if not valid.any():
        raise SystemExit("ECC produced no valid overlap for comparison.")
    before = cv2.absdiff(reference, moving)
    after = cv2.absdiff(reference, aligned)
    before_mae = before[valid].mean()
    after_mae = after[valid].mean()

    output.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output / "good_01_aligned.png"), aligned):
        raise SystemExit("Could not save the aligned image.")

    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    for axis, image, title in zip(
        axes[0], (reference, moving, aligned),
        ("Reference: good_00", "Before: good_01", "After: aligned good_01"),
    ):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title)
        axis.axis("off")
    for axis, difference, title in zip(
        axes[1, :2], (before, after),
        (f"Before difference (MAE {before_mae:.3f})", f"After difference (MAE {after_mae:.3f})"),
    ):
        heatmap = axis.imshow(
            np.ma.masked_where(~valid, difference), cmap="inferno", vmin=0, vmax=120
        )
        axis.set_title(title)
        axis.axis("off")
    axes[1, 2].axis("off")
    fig.colorbar(heatmap, ax=axes[1, :2], label="Absolute gray-level difference (clipped at 120)")
    fig.savefig(output / "ecc_comparison.png", dpi=150)
    plt.close(fig)

    print(f"Image size: {width} x {height}")
    print(f"Valid pixels: {valid.sum()} / {valid.size}")
    print(f"ECC correlation: {correlation:.6f}")
    print(f"Affine matrix (reference to moving coordinates):\n{warp}")
    print(f"MAE before: {before_mae:.6f}; after: {after_mae:.6f}")
    if after_mae >= before_mae:
        raise SystemExit("FAIL: alignment did not reduce MAE. Comparison images saved.")
    print("PASS: alignment reduced MAE.")


if __name__ == "__main__":
    main()
