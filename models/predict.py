"""Generate a competition-format submission from a trained checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from models.final_model import CLASSES, DEFAULT_THRESHOLD, load_checkpoint, predict_probabilities, predictions_to_rles

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=PROJECT / "models/checkpoints/final_efficientnet_b0.pt")
    parser.add_argument("--sample-submission", type=Path, default=PROJECT / "data/sample_submission.csv")
    parser.add_argument("--test-dir", type=Path, default=PROJECT / "data/test")
    parser.add_argument("--output", type=Path, default=PROJECT / "submission.csv")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Defaults to the checkpoint's validation-selected threshold")
    parser.add_argument("--thresholds-json", type=Path, default=None,
                        help="Optional class-specific thresholds from tune_thresholds.py")
    parser.add_argument("--tta-hflip", action="store_true",
                        help="Average normal and horizontally flipped predictions")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    threshold = args.threshold if args.threshold is not None else checkpoint.get("threshold", DEFAULT_THRESHOLD)
    if args.thresholds_json:
        threshold_data = json.loads(args.thresholds_json.read_text())
        threshold = threshold_data["thresholds"]
    submission = pd.read_csv(args.sample_submission, keep_default_na=False)
    rows = []
    for image_id, group in submission.groupby("image_id", sort=False):
        with Image.open(args.test_dir / f"{image_id}.jpg") as image:
            probs = predict_probabilities(model, image, device, tta_hflip=args.tta_hflip)
        rles = predictions_to_rles(probs, threshold)
        by_class = dict(zip(CLASSES, rles))
        for row in group.itertuples(index=False):
            rows.append({"ID": row.ID, "image_id": image_id,
                         "defect_type": row.defect_type,
                         "mask_rle": by_class[row.defect_type] or " "})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["ID", "image_id", "defect_type", "mask_rle"]).to_csv(args.output, index=False)
    print(f"Wrote {len(rows)} rows to {args.output} using {device}, threshold={threshold}")


if __name__ == "__main__":
    main()
