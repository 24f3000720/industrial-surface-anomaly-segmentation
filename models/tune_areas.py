"""Tune per-class minimum connected-component areas on validation only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import DataLoader

from models.final_model import CLASSES, HEIGHT, WIDTH, load_checkpoint
from models.train import SurfaceDataset, load_records, split_records

AREA_CANDIDATES = (0, 4, 8, 16, 32, 64, 128)
SEED = 42
EIGHT_CONNECTED = np.ones((3, 3), dtype=np.uint8)


def filter_components(mask: np.ndarray, minimum_area: int, labels=None, sizes=None) -> np.ndarray:
    if minimum_area <= 0 or not mask.any():
        return mask
    if labels is None:
        labels, _ = ndimage.label(mask, structure=EIGHT_CONNECTED)
    if sizes is None:
        sizes = np.bincount(labels.ravel())
    keep = sizes >= minimum_area
    keep[0] = False
    return keep[labels]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--thresholds-json", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("models/checkpoints/validation_postprocess.json"))
    parser.add_argument("--limit-images", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--tta-hflip", action="store_true")
    args = parser.parse_args()

    threshold_data = json.loads(args.thresholds_json.read_text())
    thresholds = threshold_data["thresholds"]
    records = load_records(args.limit_images)
    _, valid_rows, split_hash = split_records(records, args.seed)
    loader = DataLoader(
        SurfaceDataset(valid_rows), batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    if checkpoint.get("split_hash") != split_hash:
        raise ValueError("Checkpoint and area-tuning validation split do not match.")
    if threshold_data.get("split_hash") != split_hash:
        raise ValueError("Threshold file and area-tuning validation split do not match.")

    # Per class/area: positive Dice sum, empty FP fraction sum, empty exact count.
    stats = np.zeros((len(CLASSES), len(AREA_CANDIDATES), 3), dtype=np.float64)
    positive_pairs = np.zeros(len(CLASSES), dtype=np.int64)
    empty_pairs = np.zeros(len(CLASSES), dtype=np.int64)
    model.eval()

    for images, targets in loader:
        images = images.to(device)
        probabilities = torch.sigmoid(model(images))
        if args.tta_hflip:
            flipped = torch.flip(images, dims=(-1,))
            flipped_probabilities = torch.sigmoid(model(flipped))
            probabilities = 0.5 * (
                probabilities + torch.flip(flipped_probabilities, dims=(-1,))
            )

        probabilities = probabilities.float().cpu().numpy()
        targets = targets.numpy().astype(bool)

        for batch_index in range(len(probabilities)):
            for class_index, class_name in enumerate(CLASSES):
                threshold = float(thresholds[class_name])
                binary = probabilities[batch_index, class_index] >= threshold
                truth = targets[batch_index, class_index]
                gt_count = int(truth.sum())
                positive = gt_count > 0
                if positive:
                    positive_pairs[class_index] += 1
                else:
                    empty_pairs[class_index] += 1

                labels, _ = ndimage.label(binary, structure=EIGHT_CONNECTED)
                sizes = np.bincount(labels.ravel())

                for area_index, minimum_area in enumerate(AREA_CANDIDATES):
                    predicted = filter_components(binary, minimum_area, labels, sizes)
                    pred_count = int(predicted.sum())
                    if positive:
                        intersection = int(np.logical_and(predicted, truth).sum())
                        stats[class_index, area_index, 0] += (
                            2.0 * intersection / max(1, pred_count + gt_count)
                        )
                    else:
                        stats[class_index, area_index, 1] += pred_count / (HEIGHT * WIDTH)
                        stats[class_index, area_index, 2] += float(pred_count == 0)

    total_positive = int(positive_pairs.sum())
    total_empty = int(empty_pairs.sum())
    if not total_positive or not total_empty:
        raise ValueError("Validation split needs both positive and empty image-class pairs.")

    chosen_areas = {}
    chosen_indices = {}
    for class_index, class_name in enumerate(CLASSES):
        candidate_scores = (
            0.70 * stats[class_index, :, 0] / total_positive
            - 0.20 * stats[class_index, :, 1] / total_empty
            + 0.10 * stats[class_index, :, 2] / total_empty
        )
        best_index = int(np.argmax(candidate_scores))
        chosen_indices[class_name] = best_index
        chosen_areas[class_name] = int(AREA_CANDIDATES[best_index])

    selected = np.array([
        stats[index, chosen_indices[name]] for index, name in enumerate(CLASSES)
    ])
    foreground_dice = float(selected[:, 0].sum() / total_positive)
    false_positive_score = float(1.0 - selected[:, 1].sum() / total_empty)
    empty_accuracy = float(selected[:, 2].sum() / total_empty)
    tuned_score = (
        0.70 * foreground_dice + 0.20 * false_positive_score + 0.10 * empty_accuracy
    )

    result = {
        "thresholds": thresholds,
        "min_areas": chosen_areas,
        "validation_metrics_after_area_tuning": {
            "official_score": tuned_score,
            "foreground_dice": foreground_dice,
            "false_positive_score": false_positive_score,
            "empty_accuracy": empty_accuracy,
        },
        "validation_pairs": {"positive": total_positive, "empty": total_empty},
        "area_candidates": list(AREA_CANDIDATES),
        "split_hash": split_hash,
        "tta_hflip": args.tta_hflip,
        "warning": "Area choices were selected on validation; Kaggle score is the unseen evaluation.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
