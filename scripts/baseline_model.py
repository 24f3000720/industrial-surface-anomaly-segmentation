"""Native-resolution baseline and threshold sweep for Milestone 1 Q11-Q12.

Run from the repository root:
    python scripts/baseline_model.py --epochs 5
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import cv2
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
H, W = 128, 800


def decode_rle(mask_rle):
    mask = np.zeros(H * W, dtype=np.float32)
    tokens = list(map(int, mask_rle.split())) if mask_rle.strip() else []
    for start, length in zip(tokens[::2], tokens[1::2]):
        mask[start - 1:start - 1 + length] = 1
    return mask.reshape((H, W), order="F")


def prepare_records():
    dataframe = pd.read_csv(ROOT / "data" / "train.csv", keep_default_na=False)
    dataframe["positive"] = dataframe["mask_rle"].str.strip().ne("")
    records = []
    for image_id, group in dataframe.groupby("image_id", sort=True):
        masks = np.zeros((4, H, W), dtype=np.float32)
        active = []
        for index, defect_type in enumerate(CLASSES):
            row = group[group["defect_type"] == defect_type].iloc[0]
            if row["positive"]:
                masks[index] = decode_rle(row["mask_rle"])
                active.append(defect_type)
        combination = "+".join(active) if active else "clean"
        records.append((image_id, masks, combination))
    return records


def stratified_split(records, seed=42):
    rng = random.Random(seed)
    by_combination = {}
    for record in records:
        by_combination.setdefault(record[2], []).append(record)
    train, validation = [], []
    for group in by_combination.values():
        rng.shuffle(group)
        n_validation = round(len(group) * 0.2)
        validation.extend(group[:n_validation])
        train.extend(group[n_validation:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


class SurfaceDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        image_id, masks, _ = self.records[index]
        image = cv2.imread(
            str(ROOT / "data" / "train" / f"{image_id}.jpg"),
            cv2.IMREAD_GRAYSCALE,
        ).astype(np.float32) / 255.0
        return torch.from_numpy(image[None]), torch.from_numpy(masks), image_id


class TinyNativeUNet(nn.Module):
    """Small fully-convolutional native-resolution baseline for CPU/MPS runs."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 4, 1),
        )

    def forward(self, x):
        return self.net(x)


def evaluate(model, loader, device, thresholds):
    results = {str(t): {"dice": [], "empty_fp_fraction": [], "empty_correct": [], "predicted_pixels": []} for t in thresholds}
    model.eval()
    with torch.no_grad():
        for images, truth, _ in loader:
            probabilities = torch.sigmoid(model(images.to(device))).cpu().numpy()
            truth = truth.numpy().astype(bool)
            for threshold in thresholds:
                predicted = probabilities >= threshold
                bucket = results[str(threshold)]
                for pred_image, true_image in zip(predicted, truth):
                    for pred_mask, true_mask in zip(pred_image, true_image):
                        true_count = true_mask.sum()
                        pred_count = pred_mask.sum()
                        bucket["predicted_pixels"].append(int(pred_count))
                        if true_count:
                            intersection = np.logical_and(pred_mask, true_mask).sum()
                            bucket["dice"].append(float(2 * intersection / (pred_count + true_count)))
                        else:
                            bucket["empty_fp_fraction"].append(float(pred_count / (H * W)))
                            bucket["empty_correct"].append(float(pred_count == 0))

    summary = {}
    for threshold, values in results.items():
        foreground_dice = float(np.mean(values["dice"]))
        false_positive_score = 1.0 - float(np.mean(values["empty_fp_fraction"]))
        empty_accuracy = float(np.mean(values["empty_correct"]))
        empty_pairs = len(values["empty_correct"])
        positive_pairs = len(values["dice"])
        naive_dice = (sum(values["dice"]) + sum(values["empty_correct"])) / (positive_pairs + empty_pairs)
        official_score = 0.70 * foreground_dice + 0.20 * false_positive_score + 0.10 * empty_accuracy
        summary[threshold] = {
            "foreground_dice": foreground_dice,
            "false_positive_score": false_positive_score,
            "empty_accuracy": empty_accuracy,
            "naive_mean_dice": naive_dice,
            "official_score": official_score,
            "mean_predicted_pixels_per_pair": float(np.mean(values["predicted_pixels"])),
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    torch.manual_seed(42)
    records = prepare_records()
    train_records, validation_records = stratified_split(records)
    train_loader = DataLoader(SurfaceDataset(train_records), batch_size=args.batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(SurfaceDataset(validation_records), batch_size=args.batch_size, shuffle=False, num_workers=0)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = TinyNativeUNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # Foreground-aware weighting prevents the extremely sparse masks from
    # collapsing into an all-empty prediction.
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([100.0, 100.0, 30.0, 20.0], device=device).view(4, 1, 1)
    )
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for images, masks, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images.to(device)), masks.to(device))
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(f"epoch={epoch + 1}/{args.epochs} loss={np.mean(losses):.6f}")
    summary = evaluate(model, validation_loader, device, [0.3, 0.5, 0.7, 0.9])
    output = {"device": str(device), "train_images": len(train_records), "validation_images": len(validation_records), "metrics": summary}
    output_path = ROOT / "reports" / "q12_threshold_sweep.json"
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
