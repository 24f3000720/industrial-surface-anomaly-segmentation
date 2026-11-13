"""Model definitions, compound loss, Macro Dice metric, and W&B training loop."""

import argparse
import os
import time
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import wandb

from scripts.preprocess import CLASSES, MIN_AREAS, SteelDataset, build_stratified_folds

PROB_THRESH = 0.50


class SegmentationLoss(nn.Module):
    """Configurable BCE, soft Dice, or combined 50/50 BCE+Dice loss."""

    def __init__(self, mode: str = "bce_dice", smooth: float = 1e-6):
        super().__init__()
        self.mode = mode
        self.bce = nn.BCEWithLogitsLoss()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        if self.mode == "bce":
            return bce_loss

        probs = torch.sigmoid(logits)
        p = probs.view(probs.size(0), probs.size(1), -1)
        t = targets.view(targets.size(0), targets.size(1), -1)
        intersection = (p * t).sum(dim=-1)
        dice_loss = 1.0 - ((2.0 * intersection + self.smooth) / (p.sum(dim=-1) + t.sum(dim=-1) + self.smooth)).mean()
        return dice_loss if self.mode == "dice" else 0.5 * bce_loss + 0.5 * dice_loss


def binarize_predictions(probs: np.ndarray, thresh: float = PROB_THRESH, min_areas=MIN_AREAS) -> np.ndarray:
    """Apply probability threshold and remove small false-positive masks."""
    masks = probs > thresh
    for c, min_area in enumerate(min_areas):
        small = masks[:, c].sum(axis=(1, 2)) < min_area
        masks[small, c] = False
    return masks


def evaluate_predictions(probs: np.ndarray, targets: np.ndarray, thresh: float = PROB_THRESH, min_areas=MIN_AREAS):
    """Compute official Macro Dice (F1), per-class Dice, and pixel accuracy."""
    preds = binarize_predictions(probs, thresh, min_areas)
    gts = targets > 0.5
    pixel_acc = float((preds == gts).mean())

    n, c_count = probs.shape[:2]
    scores = np.zeros((n, c_count), dtype=np.float64)
    for i in range(n):
        for c in range(c_count):
            p_area, g_area = preds[i, c].sum(), gts[i, c].sum()
            if g_area == 0 and p_area == 0:
                scores[i, c] = 1.0
            elif g_area > 0 and p_area > 0:
                scores[i, c] = (2.0 * (preds[i, c] & gts[i, c]).sum()) / (p_area + g_area)
    return scores.mean(), scores.mean(axis=0), pixel_acc


class DoubleConv(nn.Module):
    """Two 3x3 Conv-BN-ReLU layers."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ScratchUNet(nn.Module):
    """Four-stage U-Net built from scratch for 128x800 steel strip images."""

    def __init__(self, in_ch: int = 3, out_ch: int = 4):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.enc1, self.enc2 = DoubleConv(in_ch, 32), DoubleConv(32, 64)
        self.enc3, self.enc4 = DoubleConv(64, 128), DoubleConv(128, 256)
        self.bottleneck = DoubleConv(256, 512)

        self.up4, self.dec4 = nn.ConvTranspose2d(512, 256, 2, 2), DoubleConv(512, 256)
        self.up3, self.dec3 = nn.ConvTranspose2d(256, 128, 2, 2), DoubleConv(256, 128)
        self.up2, self.dec2 = nn.ConvTranspose2d(128, 64, 2, 2), DoubleConv(128, 64)
        self.up1, self.dec1 = nn.ConvTranspose2d(64, 32, 2, 2), DoubleConv(64, 32)
        self.head = nn.Conv2d(32, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        x4 = self.enc4(self.pool(x3))
        b = self.bottleneck(self.pool(x4))

        d4 = self.dec4(torch.cat([x4, self.up4(b)], dim=1))
        d3 = self.dec3(torch.cat([x3, self.up3(d4)], dim=1))
        d2 = self.dec2(torch.cat([x2, self.up2(d3)], dim=1))
        d1 = self.dec1(torch.cat([x1, self.up1(d2)], dim=1))
        return self.head(d1)


def build_model(model_name: str) -> nn.Module:
    """Instantiate one of the three project architectures."""
    if model_name == "scratch_unet":
        return ScratchUNet(in_ch=3, out_ch=4)
    if model_name == "pretrained_unet":
        return smp.Unet(encoder_name="resnet34", encoder_weights="imagenet", in_channels=3, classes=4)
    if model_name == "advanced_fpn":
        return smp.FPN(encoder_name="efficientnet-b0", encoder_weights="imagenet", in_channels=3, classes=4)
    raise ValueError(f"Unknown model: {model_name}")


def train_epoch(model, loader, criterion, optimizer, device: str) -> float:
    model.train()
    total_loss = 0.0
    for images, masks, _ in tqdm(loader, desc="Train", leave=False):
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def predict_loader(model, loader, device: str, criterion=None):
    model.eval()
    total_loss = 0.0
    probs_list, targets_list = [], []
    for images, masks, _ in tqdm(loader, desc="Val", leave=False):
        logits = model(images.to(device))
        if criterion is not None:
            total_loss += criterion(logits, masks.to(device)).item()
        probs_list.append(torch.sigmoid(logits).cpu().numpy())
        targets_list.append(masks.numpy())
    probs = np.concatenate(probs_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    avg_loss = total_loss / len(loader) if criterion is not None else None
    return avg_loss, probs, targets


def run_experiment(
    model_name: str,
    tr_loader: DataLoader,
    va_loader: DataLoader,
    device: str,
    lr: float = 5e-4,
    loss_mode: str = "bce_dice",
    epochs: int = 15,
    patience: int = 5,
    ckpt_dir: str = "checkpoints",
    wandb_project: str = "Industrial-Surface-Anomaly-Segmentation",
    run_name: str = None,
    save_ckpt: bool = True,
):
    """Train a model with CosineAnnealingLR, early stopping, and W&B logging."""
    os.makedirs(ckpt_dir, exist_ok=True)
    model = build_model(model_name).to(device)
    params_m = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    criterion = SegmentationLoss(mode=loss_mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tag = run_name or f"{model_name}_fold0"
    wandb.init(project=wandb_project, name=tag, reinit=True,
               config={"model": model_name, "epochs": epochs, "lr": lr, "loss": loss_mode})

    best_dice, best_acc, best_cls, wait = 0.0, 0.0, np.zeros(4), 0
    ckpt_path = os.path.join(ckpt_dir, f"{model_name}_best.pth") if save_ckpt else None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        tr_loss = train_epoch(model, tr_loader, criterion, optimizer, device)
        val_loss, val_probs, val_targets = predict_loader(model, va_loader, device, criterion)
        val_dice, cls_dices, pixel_acc = evaluate_predictions(val_probs, val_targets)
        scheduler.step()

        wandb.log({
            "epoch": epoch, "train_loss": tr_loss, "val_loss": val_loss,
            "val_macro_dice": val_dice, "val_pixel_acc": pixel_acc,
            **{f"val_dice_{c}": cls_dices[i] for i, c in enumerate(CLASSES)},
        })
        print(f"[{tag}] Ep {epoch:02d}/{epochs} | Loss {tr_loss:.4f}/{val_loss:.4f} | Dice {val_dice:.4f} | Acc {pixel_acc:.4f}")

        if val_dice > best_dice:
            best_dice, best_acc, best_cls, wait = val_dice, pixel_acc, cls_dices, 0
            if save_ckpt:
                torch.save({"model_state_dict": model.state_dict(), "val_dice": val_dice, "class_dices": cls_dices}, ckpt_path)
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    train_time_s = round(time.time() - t0, 1)
    wandb.summary["train_time_s"] = train_time_s
    wandb.finish()
    return ckpt_path, best_dice, best_acc, best_cls, params_m, train_time_s


def main():
    parser = argparse.ArgumentParser(description="Train segmentation architectures with W&B tracking.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--ckpt-dir", default="checkpoints")
    parser.add_argument("--models", nargs="+", default=["scratch_unet", "pretrained_unet", "advanced_fpn"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--loss", default="bce_dice", choices=["bce", "dice", "bce_dice"])
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--wandb-project", default="Industrial-Surface-Anomaly-Segmentation")
    parser.add_argument("--tune", action="store_true", help="Run 3-epoch subset tuning before full training.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    img_dir = os.path.join(args.data_dir, "train")
    df_images = build_stratified_folds(os.path.join(args.data_dir, "train.csv"))
    train_df = df_images[df_images["fold"] != args.fold].reset_index(drop=True)
    val_df = df_images[df_images["fold"] == args.fold].reset_index(drop=True)

    tr_loader = DataLoader(SteelDataset(train_df, img_dir, is_train=True), batch_size=args.batch_size, shuffle=True)
    va_loader = DataLoader(SteelDataset(val_df, img_dir, is_train=False), batch_size=args.batch_size, shuffle=False)

    wandb.login(anonymous="allow")
    best_lr, best_loss = args.lr, args.loss

    if args.tune:
        tr_strat = train_df["defect_b_present"].astype(str) + "_" + train_df["defect_c_present"].astype(str)
        va_strat = val_df["defect_b_present"].astype(str) + "_" + val_df["defect_c_present"].astype(str)
        _, sub_tr = train_test_split(train_df, test_size=1500, stratify=tr_strat, random_state=42)
        _, sub_va = train_test_split(val_df, test_size=500, stratify=va_strat, random_state=42)
        sub_tr_l = DataLoader(SteelDataset(sub_tr, img_dir, is_train=True), batch_size=args.batch_size, shuffle=True)
        sub_va_l = DataLoader(SteelDataset(sub_va, img_dir, is_train=False), batch_size=args.batch_size, shuffle=False)

        tune_rows = []
        for lr_t, loss_t in [(1e-4, "bce_dice"), (5e-4, "bce_dice"), (1e-3, "bce_dice"), (5e-4, "bce"), (5e-4, "dice")]:
            _, d, _, _, _, _ = run_experiment("advanced_fpn", sub_tr_l, sub_va_l, device, lr=lr_t, loss_mode=loss_t,
                                              epochs=3, ckpt_dir=args.ckpt_dir, wandb_project=args.wandb_project,
                                              run_name=f"tune_fpn_lr{lr_t}_{loss_t}", save_ckpt=False)
            tune_rows.append({"lr": lr_t, "loss": loss_t, "dice": d})
        top = pd.DataFrame(tune_rows).sort_values("dice", ascending=False).iloc[0]
        best_lr, best_loss = float(top["lr"]), str(top["loss"])
        print(f"Selected via subset tuning -> LR: {best_lr} | Loss: {best_loss}")

    rows = []
    for name in args.models:
        _, dice, acc, cls_d, params_m, sec = run_experiment(
            name, tr_loader, va_loader, device, lr=best_lr, loss_mode=best_loss,
            epochs=args.epochs, ckpt_dir=args.ckpt_dir, wandb_project=args.wandb_project,
        )
        rows.append({"model": name, "params_M": round(params_m, 2), "time_s": sec,
                     "macro_dice_F1": round(float(dice), 4), "pixel_acc": round(float(acc), 4),
                     **{c: round(float(cls_d[i]), 4) for i, c in enumerate(CLASSES)}})
    print(pd.DataFrame(rows).sort_values("macro_dice_F1", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
