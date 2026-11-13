"""Train a reproducible model and save the best validation-score checkpoint.

From the project directory, use for the Milestone 4 audit protocol:
    python -m models.train --limit-images 1200 --epochs 30

Use ``--limit-images 0`` only for a final full-data fit after choosing all
settings and threshold using validation. W&B logging is enabled by default.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from models.final_model import CLASSES, HEIGHT, WIDTH, build_model

PROJECT = Path(__file__).resolve().parents[1]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def decode_rle(value: str) -> np.ndarray:
    flat = np.zeros(HEIGHT * WIDTH, dtype=np.float32)
    if value.strip():
        tokens = np.fromstring(value, sep=" ", dtype=np.int64)
        for start, length in zip(tokens[::2], tokens[1::2]):
            left = max(0, int(start) - 1)
            right = min(HEIGHT * WIDTH, left + max(0, int(length)))
            if left < right:
                flat[left:right] = 1.0
    return flat.reshape((HEIGHT, WIDTH), order="F")


def load_records(limit_images: int) -> list[dict]:
    table = pd.read_csv(PROJECT / "data" / "train.csv", keep_default_na=False)
    image_ids = sorted(table["image_id"].unique())
    if limit_images:
        image_ids = image_ids[:limit_images]
    records = []
    for image_id in image_ids:
        group = table[table.image_id == image_id]
        rles = []
        active = []
        for defect in CLASSES:
            rows = group.loc[group.defect_type == defect, "mask_rle"]
            rle = rows.iloc[0] if len(rows) else ""
            rles.append(rle)
            if rle.strip():
                active.append(defect)
        records.append({"image_id": image_id, "rles": rles,
                        "combination": "+".join(active) if active else "clean"})
    return records


def split_records(records: list[dict], seed: int) -> tuple[list[dict], list[dict], str]:
    """80/20 combination-stratified split; singleton strata join rare_other."""
    counts: dict[str, int] = {}
    for row in records:
        counts[row["combination"]] = counts.get(row["combination"], 0) + 1
    strata: dict[str, list[dict]] = {}
    for row in records:
        key = row["combination"] if counts[row["combination"]] >= 2 else "rare_other"
        strata.setdefault(key, []).append(row)
    stratified = [row["combination"] if counts[row["combination"]] >= 2 else "rare_other"
                  for row in records]
    stratified_counts = Counter(stratified)
    # Scikit-learn requires at least two examples in every stratum. When the
    # combined rare_other stratum is itself a singleton, keep it in training
    # and stratify the remaining records. For 1,200 rows this still yields the
    # prescribed 960/240 split (sklearn rounds the 20% validation count up).
    singleton_rows = [row for row, label in zip(records, stratified)
                      if stratified_counts[label] == 1]
    splittable = [(row, label) for row, label in zip(records, stratified)
                  if stratified_counts[label] >= 2]
    train, valid = train_test_split(
        [row for row, _ in splittable], test_size=0.2,
        random_state=seed, stratify=[label for _, label in splittable])
    train.extend(singleton_rows)
    train.sort(key=lambda x: x["image_id"])
    valid.sort(key=lambda x: x["image_id"])
    split_text = "\n".join([*(f"train,{x['image_id']}" for x in train),
                             *(f"val,{x['image_id']}" for x in valid)])
    return train, valid, hashlib.sha256(split_text.encode()).hexdigest()


class SurfaceDataset(Dataset):
    def __init__(self, rows: list[dict], augment: bool = False):
        self.rows, self.augment = rows, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(PROJECT / "data" / "train" / f"{row['image_id']}.jpg") as im:
            image = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
        masks = np.stack([decode_rle(x) for x in row["rles"]])
        if self.augment and random.random() < 0.5:
            image, masks = image[:, ::-1].copy(), masks[:, :, ::-1].copy()
        if self.augment and random.random() < 0.5:
            gain = random.uniform(0.9, 1.1)
            bias = random.uniform(-0.04, 0.04)
            image = np.clip(image * gain + bias, 0, 1)
        return torch.from_numpy(image[None]), torch.from_numpy(masks)


def compound_loss(logits, targets):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits).reshape(-1)
    target = targets.reshape(-1)
    dice = 1 - (2 * (probs * target).sum() + 1) / (probs.sum() + target.sum() + 1)
    return 0.5 * bce + 0.5 * dice


@torch.inference_mode()
def evaluate(model, loader, device, threshold):
    model.eval()
    val_loss, seen = 0.0, 0
    foreground, empty_fp, empty_correct = [], [], []
    for images, truth in loader:
        images, truth = images.to(device), truth.to(device)
        logits = model(images)
        val_loss += float(compound_loss(logits, truth)) * len(images)
        seen += len(images)
        preds = (torch.sigmoid(logits) >= threshold).cpu().numpy()
        targets = truth.cpu().numpy().astype(bool)
        for pi, yi in zip(preds, targets):
            for p, y in zip(pi, yi):
                pc, yc = int(p.sum()), int(y.sum())
                if yc:
                    foreground.append(2 * int(np.logical_and(p, y).sum()) / max(1, pc + yc))
                else:
                    empty_fp.append(pc / (HEIGHT * WIDTH))
                    empty_correct.append(float(pc == 0))
    fd = float(np.mean(foreground)) if foreground else 0.0
    fp = 1 - float(np.mean(empty_fp)) if empty_fp else 1.0
    ea = float(np.mean(empty_correct)) if empty_correct else 1.0
    return {"val_loss": val_loss / max(1, seen), "foreground_dice": fd,
            "false_positive_score": fp, "empty_accuracy": ea,
            "official_score": 0.70 * fd + 0.20 * fp + 0.10 * ea}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-images", type=int, default=1200,
                        help="Milestone 4 uses first 1200 sorted IDs; 0 uses all images")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--wandb-project", default="24F3000720-t32026")
    parser.add_argument("--run-name", default="efficientnet_b0_unet_final")
    parser.add_argument("--output", type=Path, default=Path("models/checkpoints/final_efficientnet_b0.pt"))
    args = parser.parse_args()
    seed_everything(args.seed)
    torch.backends.cudnn.benchmark = torch.cuda.is_available()
    records = load_records(args.limit_images)
    train_rows, valid_rows, split_hash = split_records(records, args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    train_loader = DataLoader(SurfaceDataset(train_rows, augment=True), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    valid_loader = DataLoader(SurfaceDataset(valid_rows), batch_size=args.batch_size,
                              shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    model = build_model(pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup_epochs = min(2, max(1, args.epochs // 5))
    def lr_scale(epoch_index: int) -> float:
        if epoch_index < warmup_epochs:
            return (epoch_index + 1) / warmup_epochs
        span = max(1, args.epochs - warmup_epochs)
        progress = min(1.0, (epoch_index - warmup_epochs) / span)
        return 0.5 * (1.0 + np.cos(np.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_scale)
    amp_enabled = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    wandb = None
    if not args.no_wandb:
        import wandb as wandb_module
        wandb = wandb_module
        wandb_config = {**vars(args), "output": str(args.output),
                        "architecture": "SMP U-Net EfficientNet-B0 ImageNet",
                           "classes": CLASSES, "split_hash": split_hash,
                           "train_images": len(train_rows), "validation_images": len(valid_rows),
                           "device": str(device), "amp": amp_enabled}
        wandb.init(project=args.wandb_project, name=args.run_name, config=wandb_config)
    best_score, best_epoch, stale = -1.0, 0, 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_sum, count = 0.0, 0
        for images, targets in train_loader:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                loss = compound_loss(model(images), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_sum += float(loss.detach()) * len(images)
            count += len(images)
        metrics = evaluate(model, valid_loader, device, args.threshold)
        scheduler.step()
        row = {"epoch": epoch, "train_loss": train_sum / max(1, count),
               "lr": optimizer.param_groups[0]["lr"], **metrics}
        history.append(row)
        print(json.dumps(row), flush=True)
        if wandb:
            wandb.log(row, step=epoch)
        if metrics["official_score"] > best_score:
            best_score, best_epoch, stale = metrics["official_score"], epoch, 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "validation_metrics": metrics, "threshold": args.threshold,
                        "classes": CLASSES, "height": HEIGHT, "width": WIDTH,
                        "architecture": "smp.Unet(efficientnet-b0, imagenet)",
                        "split_hash": split_hash, "seed": args.seed}, args.output)
        else:
            stale += 1
            if stale >= args.patience:
                break
    summary = {"best_epoch": best_epoch, "best_validation_score": best_score,
               "checkpoint": str(args.output), "split_hash": split_hash,
               "train_images": len(train_rows), "validation_images": len(valid_rows),
               "history": history}
    sidecar = args.output.with_suffix(".json")
    sidecar.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if wandb:
        wandb.summary.update({"best_epoch": best_epoch, "best_validation_score": best_score})
        wandb.finish()


if __name__ == "__main__":
    main()
