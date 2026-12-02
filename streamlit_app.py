"""Local Streamlit interface for the existing bottle inspection baseline."""

import csv
import io
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from inspect_defects import inspect_image, load_model


MODEL = Path(__file__).resolve().parent / "results/normal_model/normal_model.npz"


@st.cache_resource
def cached_model(path, modified):
    return load_model(path)


def process_upload(data, model):
    buffer = np.frombuffer(data, dtype=np.uint8)
    original = cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None
    if original is None:
        raise ValueError("Could not decode this image.")
    # Use the same grayscale decoder as the batch detector.
    gray = cv2.imdecode(buffer, cv2.IMREAD_GRAYSCALE)
    aligned, _, _, mask, pixels, verdict, _ = inspect_image(gray, *model)
    overlay = cv2.cvtColor(aligned, cv2.COLOR_GRAY2RGB)
    overlay[mask != 0] = (255, 64, 64)
    return cv2.cvtColor(original, cv2.COLOR_BGR2RGB), aligned, mask, overlay, pixels, verdict


def csv_report(rows):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(("image", "verdict", "flagged_pixels", "error"))
    for name, verdict, pixels, error in rows:
        # Uploaded filenames are untrusted spreadsheet text.
        if name.lstrip().startswith(("=", "+", "-", "@")) or name.startswith(("\t", "\r", "\n")):
            name = "'" + name
        writer.writerow((name, verdict, pixels, error))
    return buffer.getvalue()


def main():
    st.set_page_config(page_title="Bottle Defect Inspection", layout="wide")
    st.title("Bottle Defect Inspection")
    st.write("Check top-down bottle photos against a normal reference built from ten good samples.")
    st.caption("Educational prototype. Industrial performance has not been validated.")
    try:
        model = cached_model(MODEL, MODEL.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Normal model unavailable. Run build_normal_model.py first. {error}")
        return

    files = st.file_uploader(
        "Upload bottle images", type=["png", "jpg", "jpeg"], accept_multiple_files=True,
        help="Use 900 x 900 images with framing similar to the reference bottles.",
    )
    if not files:
        return

    rows = []
    for index, file in enumerate(files):
        with st.expander(file.name, expanded=index == 0):
            try:
                original, aligned, mask, overlay, pixels, verdict = process_upload(file.getvalue(), model)
            except (ValueError, cv2.error) as error:
                message = " ".join(str(error).split())
                st.error(f"Unclassified. {message}")
                rows.append((file.name, "UNCLASSIFIED", None, message))
                continue
            verdict_column, count_column = st.columns(2)
            verdict_column.metric("Verdict", verdict)
            count_column.metric("Flagged pixels", f"{pixels:,}")
            for column, image, label in zip(
                st.columns(4), (original, aligned, mask, overlay),
                ("Original", "Aligned", "Defect mask", "Defect overlay"),
            ):
                column.image(image, caption=label, width="stretch")
            rows.append((file.name, verdict, pixels, ""))
    st.download_button("Download inspection CSV", csv_report(rows),
                       file_name="inspection.csv", mime="text/csv", on_click="ignore")


if __name__ == "__main__":
    main()
