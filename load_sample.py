from pathlib import Path

import cv2


project = Path(__file__).resolve().parent
sample = project / "reference" / "dataset" / "references" / "good_00.png"
output = project / "results" / "sample_good_00.png"

image = cv2.imread(str(sample), cv2.IMREAD_UNCHANGED)
if image is None:
    raise SystemExit(f"Could not decode {sample}")

output.parent.mkdir(exist_ok=True)
if not cv2.imwrite(str(output), image):
    raise SystemExit(f"Could not save {output}")

height, width = image.shape[:2]
channels = image.shape[2] if image.ndim == 3 else 1
print(f"PASS: {sample.name}, {width} x {height} pixels, {channels} channel(s), {image.dtype}")
print(f"Saved {output}")
