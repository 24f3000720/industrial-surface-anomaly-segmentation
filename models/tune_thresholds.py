"""Select one probability threshold per class on the held-out validation set.

Example from the project root:
    python -m models.tune_thresholds \\
      --checkpoint models/checkpoints/final_efficientnet_b0.pt \\
      --output models/checkpoints/validation_thresholds.json

Thresholds are selected by the competition's weighted metric on validation;
never tune them against test masks or the public leaderboard.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.final_model import CLASSES, HEIGHT, WIDTH, load_checkpoint
from models.train import SurfaceDataset, load_records, split_records

SEED = 42

DEFAULT_THRESHOLDS = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)


@torch.inference_mode()
def collect_candidate_metrics(model, loader, device, thresholds):
    """Accumulate per-class Dice/false-positive/empty stats for each threshold."""
    # stats[class, threshold] = positive Dice sum, empty FP-fraction sum,
    # empty correct count. Totals are aggregated over image-class pairs.
    stats = np.zeros((len(CLASSES), len(thresholds), 3), dtype=np.float64)
    positive_pairs = np.zeros(len(CLASSES), dtype=np.int64)
    empty_pairs = np.zeros(len(CLASSES), dtype=np.int64)
    model.eval()
    for images, targets in loader:
        logits = model(images.to(device))
        probs = torch.sigmoid(logits)
        targets = targets.to(device).bool()
        gt_counts = targets.sum(dim=(2, 3))
        positive_pairs += (gt_counts > 0).sum(dim=0).cpu().numpy()
        empty_pairs += (gt_counts == 0).sum(dim=0).cpu().numpy()
        for t_index, threshold in enumerate(thresholds):
            predicted = probs >= threshold
            pred_counts = predicted.sum(dim=(2, 3))
            intersections = (predicted & targets).sum(dim=(2, 3))
            for class_index in range(len(CLASSES)):
                gt = gt_counts[:, class_index]
                pred = pred_counts[:, class_index]
                inter = intersections[:, class_index]
                pos = gt > 0
                neg = ~pos
                if pos.any():
                    dice = (2.0 * inter[pos].float() /
                            (pred[pos] + gt[pos]).clamp_min(1).float()).sum()
                    stats[class_index, t_index, 0] += float(dice.cpu())
                if neg.any():
                    stats[class_index, t_index, 1] += float(
                        (pred[neg].float() / (HEIGHT * WIDTH)).sum().cpu())
                    stats[class_index, t_index, 2] += float((pred[neg] == 0).sum().cpu())
    return stats, positive_pairs, empty_pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("models/checkpoints/validation_thresholds.json"))
    parser.add_argument("--limit-images", type=int, default=0,
                        help="Must match the training run: 0 for full data, 1200 for Milestone 4")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--thresholds", type=float, nargs="+", default=list(DEFAULT_THRESHOLDS))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    records = load_records(args.limit_images)
    _, validation_rows, split_hash = split_records(records, args.seed)
    loader = DataLoader(SurfaceDataset(validation_rows), batch_size=args.batch_size,
                        shuffle=False, num_workers=args.workers,
                        pin_memory=torch.cuda.is_available())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    if checkpoint.get("split_hash") != split_hash:
        raise ValueError("Checkpoint split hash does not match this validation split. "
                         "Use the same data limit and seed as its training run.")

    stats, positive_pairs, empty_pairs = collect_candidate_metrics(
        model, loader, device, args.thresholds)
    total_positive = int(positive_pairs.sum())
    total_empty = int(empty_pairs.sum())
    if total_positive == 0 or total_empty == 0:
        raise ValueError("Validation split must contain both positive and empty image-class pairs.")

    # The official metric is additive by image-class pair, so each class's
    # threshold can be selected independently while preserving the global score.
    choices = {}
    chosen_index = {}
    for class_index, class_name in enumerate(CLASSES):
        candidate_scores = (
            0.70 * stats[class_index, :, 0] / total_positive
            - 0.20 * stats[class_index, :, 1] / total_empty
            + 0.10 * stats[class_index, :, 2] / total_empty
        )
        best = int(np.argmax(candidate_scores))
        chosen_index[class_name] = best
        choices[class_name] = float(args.thresholds[best])

    selected = np.array([
        stats[i, chosen_index[name]] for i, name in enumerate(CLASSES)
    ])
    foreground_dice = float(selected[:, 0].sum() / total_positive)
    false_positive_score = float(1.0 - selected[:, 1].sum() / total_empty)
    empty_accuracy = float(selected[:, 2].sum() / total_empty)
    official_score = (0.70 * foreground_dice + 0.20 * false_positive_score
                      + 0.10 * empty_accuracy)

    baseline_index = {float(t): i for i, t in enumerate(args.thresholds)}
    if 0.5 in baseline_index:
        base_stats = np.array([stats[i, baseline_index[0.5]] for i in range(len(CLASSES))])
        base_score = float(
            0.70 * base_stats[:, 0].sum() / total_positive
            + 0.20 * (1.0 - base_stats[:, 1].sum() / total_empty)
            + 0.10 * base_stats[:, 2].sum() / total_empty
        )
    else:
        base_score = None

    result = {
        "thresholds": choices,
        "validation_metrics_after_tuning": {
            "official_score": official_score,
            "foreground_dice": foreground_dice,
            "false_positive_score": false_positive_score,
            "empty_accuracy": empty_accuracy,
        },
        "validation_score_at_global_0.5": base_score,
        "validation_pairs": {"positive": total_positive, "empty": total_empty},
        "split_hash": split_hash,
        "warning": "Tuned validation score is optimistic after threshold selection; "
                   "use Kaggle submission as the final unseen evaluation.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
