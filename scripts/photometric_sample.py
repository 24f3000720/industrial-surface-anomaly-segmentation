"""Compute full-dataset Cohen's d for each defect class.

Run from the repository root:
    python scripts/photometric_sample.py
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import cv2


ROOT = Path(__file__).resolve().parents[1]
TRAIN_CSV = ROOT / "data" / "train.csv"
TRAIN_IMAGES = ROOT / "data" / "train"
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]


def decode_rle(mask_rle, height=128, width=800):
    mask = np.zeros(height * width, dtype=np.uint8)
    tokens = list(map(int, mask_rle.split())) if mask_rle.strip() else []
    for start, length in zip(tokens[::2], tokens[1::2]):
        mask[start - 1:start - 1 + length] = 1
    return mask.reshape((height, width), order="F").astype(bool)


def image_statistics(item):
    image_id, rows = item
    image = cv2.imread(str(TRAIN_IMAGES / f"{image_id}.jpg"), cv2.IMREAD_GRAYSCALE)
    image = image.astype(np.float64)
    result = {}
    for defect_type, mask_rle in rows:
        mask = decode_rle(mask_rle)
        defect = image[mask]
        background = image[~mask]
        result[defect_type] = (
            len(defect), defect.sum(), np.square(defect).sum(),
            len(background), background.sum(), np.square(background).sum(),
        )
    return result


def main():
    dataframe = pd.read_csv(TRAIN_CSV, keep_default_na=False)
    positive = dataframe[dataframe["mask_rle"].str.strip().ne("")]
    grouped = {
        image_id: list(group[["defect_type", "mask_rle"]].itertuples(index=False, name=None))
        for image_id, group in positive.groupby("image_id")
    }
    totals = {c: np.zeros(6, dtype=np.float64) for c in CLASSES}

    with ThreadPoolExecutor(max_workers=4) as executor:
        for result in executor.map(image_statistics, grouped.items()):
            for defect_type, values in result.items():
                totals[defect_type] += values

    for defect_type in CLASSES:
        n_def, sum_def, sq_def, n_bg, sum_bg, sq_bg = totals[defect_type]
        mean_def = sum_def / n_def
        mean_bg = sum_bg / n_bg
        var_def = (sq_def - n_def * mean_def**2) / (n_def - 1)
        var_bg = (sq_bg - n_bg * mean_bg**2) / (n_bg - 1)
        pooled_std = np.sqrt(
            ((n_def - 1) * var_def + (n_bg - 1) * var_bg) / (n_def + n_bg - 2)
        )
        cohens_d = (mean_def - mean_bg) / pooled_std
        print(
            f"{defect_type}: Cohen's d={cohens_d:.6f}; "
            f"defect_mean={mean_def:.6f}; background_mean={mean_bg:.6f}; "
            f"defect_pixels={int(n_def)}; background_pixels={int(n_bg)}"
        )


if __name__ == "__main__":
    main()
