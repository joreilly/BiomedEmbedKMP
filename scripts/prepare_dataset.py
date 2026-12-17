#!/usr/bin/env python3
"""Builds the bundled chest X-ray sample set from Google's public NIH ChestX-ray14 subset.

For each finding, picks IMAGES_PER_CLASS images labelled present (1.0) and the same number
labelled absent (0.0) (blank labels mean "not assessed" and are skipped), downloads the DICOMs
from Google's public bucket (the same source as the EmbeddingGemma for Biomedicine CXR demo),
converts them to 8-bit greyscale JPEGs and writes a manifest the app reads.

    python3 -m venv .venv && .venv/bin/pip install pydicom pillow numpy
    .venv/bin/python scripts/prepare_dataset.py
"""
import csv
import io
import json
import pathlib
import random
import urllib.request

import numpy as np
import pydicom
from PIL import Image
from pydicom import pixels as pydicom_pixels

LABELS_URL = "https://storage.googleapis.com/healthai-us/encoded-data/nih/radiology/cxr/cxr14_subset_labels.csv"
DICOM_BASE_URL = "https://storage.googleapis.com/healthai-us/nih-cxr-14/dicom"

FINDINGS = {
    "CARDIOMEGALY": "Cardiomegaly",
    "EFFUSION": "Effusion",
    "PNEUMOTHORAX": "Pneumothorax",
    "ATELECTASIS": "Atelectasis",
    "CONSOLIDATION": "Consolidation",
    "PULMONARY_EDEMA": "Pulmonary edema",
    "AIRSPACE_OPACITY": "Airspace opacity",
    "FRACTURE": "Fracture",
}
IMAGES_PER_CLASS = 20
MAX_SIDE = 512
SEED = 539

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "shared" / "composeResources" / "files" / "cxr"
CACHE_DIR = ROOT / "build" / "dicom-cache"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def dicom_to_jpeg(dicom_bytes: bytes) -> bytes:
    """Same windowing as the demo's embedder.py: modality + VOI LUT, MONOCHROME1 inverted."""
    ds = pydicom.dcmread(io.BytesIO(dicom_bytes))
    arr = pydicom_pixels.apply_modality_lut(ds.pixel_array, ds)
    if "VOILUTSequence" in ds or ("WindowCenter" in ds and "WindowWidth" in ds):
        arr = pydicom_pixels.apply_voi_lut(arr, ds)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    lo, hi = float(arr.min()), float(arr.max())
    arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
    img = Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="L")
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def main() -> None:
    rows = [r for r in csv.DictReader(io.StringIO(fetch(LABELS_URL).decode("utf-8-sig")))
            if r["split"] == "train"]
    rng = random.Random(SEED)

    findings = []
    selected: dict[str, dict] = {}
    for key, name in FINDINGS.items():
        present = sorted(r["image_id"] for r in rows if r[key] == "1.0")
        absent = sorted(r["image_id"] for r in rows if r[key] == "0.0")
        p = rng.sample(present, IMAGES_PER_CLASS)
        a = rng.sample(absent, IMAGES_PER_CLASS)
        findings.append({"id": key, "name": name, "present": p, "absent": a})
        for image_id in p + a:
            selected[image_id] = next(r for r in rows if r["image_id"] == image_id)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for i, (image_id, row) in enumerate(sorted(selected.items()), 1):
        out = OUT_DIR / f"{image_id}.jpg"
        if out.exists():
            continue
        cached = CACHE_DIR / row["dicom_file"]
        if not cached.exists():
            cached.write_bytes(fetch(f"{DICOM_BASE_URL}/{row['dicom_file']}"))
        out.write_bytes(dicom_to_jpeg(cached.read_bytes()))
        print(f"[{i}/{len(selected)}] {out.name}")

    manifest = {
        "source": "NIH ChestX-ray14 (NIH Clinical Center), labelled subset published by Google Health AI",
        "findings": findings,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(selected)} images, {len(findings)} findings -> {OUT_DIR}")


if __name__ == "__main__":
    main()
