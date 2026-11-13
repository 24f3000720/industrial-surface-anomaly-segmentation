"""Apply validation-selected 8-connected minimum areas to an existing CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from models.final_model import CLASSES, HEIGHT, WIDTH, encode_rle

EIGHT_CONNECTED = np.ones((3, 3), dtype=np.uint8)


def decode_rle(value: str) -> np.ndarray:
    flat = np.zeros(HEIGHT * WIDTH, dtype=np.uint8)
    tokens = np.fromstring(value, sep=" ", dtype=np.int64) if value.strip() else np.empty(0, dtype=np.int64)
    for start, length in zip(tokens[::2], tokens[1::2]):
        left = max(0, int(start) - 1)
        right = min(HEIGHT * WIDTH, left + max(0, int(length)))
        if left < right:
            flat[left:right] = 1
    return flat.reshape((HEIGHT, WIDTH), order="F").astype(bool)


def apply_minimum_area(mask: np.ndarray, minimum_area: int) -> np.ndarray:
    if minimum_area <= 0 or not mask.any():
        return mask
    labels, _ = ndimage.label(mask, structure=EIGHT_CONNECTED)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= minimum_area
    keep[0] = False
    return keep[labels]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--postprocess-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = json.loads(args.postprocess_json.read_text())
    min_areas = config["min_areas"]
    table = pd.read_csv(args.input, keep_default_na=False)
    if "mask_rle" not in table or "defect_type" not in table:
        raise ValueError("Input CSV must contain mask_rle and defect_type columns.")

    processed = []
    for row in table.itertuples(index=False):
        class_name = row.defect_type
        if class_name not in CLASSES:
            raise ValueError(f"Unexpected defect_type {class_name!r}")
        mask = decode_rle(row.mask_rle)
        mask = apply_minimum_area(mask, int(min_areas[class_name]))
        processed.append(encode_rle(mask) or " ")

    table["mask_rle"] = processed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"Wrote post-processed submission to {args.output}; areas={min_areas}")


if __name__ == "__main__":
    main()
