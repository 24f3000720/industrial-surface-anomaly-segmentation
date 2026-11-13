"""Data preprocessing, RLE codec, stratified splitting, and PyTorch Dataset."""

import argparse
import os
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset

CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]
IMG_H, IMG_W = 128, 800
MIN_AREAS = [200, 200, 400, 400]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def rle_decode(rle_str: str, height: int = IMG_H, width: int = IMG_W) -> np.ndarray:
    """Decode a 1-indexed column-major RLE string into a 2D binary mask."""
    mask = np.zeros(height * width, dtype=np.uint8)
    if not isinstance(rle_str, str) or not rle_str.strip():
        return mask.reshape((height, width), order="F")

    nums = [int(x) for x in rle_str.split()]
    for start, length in zip(nums[0::2], nums[1::2]):
        mask[start - 1 : start - 1 + length] = 1
    return mask.reshape((height, width), order="F")


def rle_encode(mask: np.ndarray) -> str:
    """Encode a 2D binary mask into a 1-indexed column-major RLE string."""
    flat = mask.flatten(order="F")
    if flat.sum() == 0:
        return " "

    padded = np.concatenate([[0], flat, [0]])
    changes = np.where(padded[1:] != padded[:-1])[0]
    starts = changes[0::2] + 1
    lengths = changes[1::2] - changes[0::2]
    return " ".join(f"{int(s)} {int(l)}" for s, l in zip(starts, lengths))


def build_stratified_folds(train_csv: str, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Pivot train.csv to one row per image and assign stratified multi-label folds."""
    df_raw = pd.read_csv(train_csv)
    df_raw["has_defect"] = df_raw["mask_rle"].notna() & (df_raw["mask_rle"].str.strip() != "")

    masks_wide = df_raw.pivot(index="image_id", columns="defect_type", values="mask_rle").fillna("")
    has_wide = df_raw.pivot(index="image_id", columns="defect_type", values="has_defect").astype(int)

    df_images = pd.concat(
        [has_wide.add_suffix("_present"), masks_wide.add_suffix("_rle")],
        axis=1,
    ).reset_index()

    df_images["signature"] = (
        df_images["defect_a_present"].astype(str) + "_" +
        df_images["defect_b_present"].astype(str) + "_" +
        df_images["defect_c_present"].astype(str) + "_" +
        df_images["defect_d_present"].astype(str)
    )

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    df_images["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(df_images, df_images["signature"])):
        df_images.loc[val_idx, "fold"] = fold
    return df_images


def augment_pair(img: np.ndarray, mask: np.ndarray):
    """Apply joint spatial flips and mild brightness scaling."""
    if np.random.rand() < 0.5:
        img, mask = np.fliplr(img).copy(), np.fliplr(mask).copy()
    if np.random.rand() < 0.5:
        img, mask = np.flipud(img).copy(), np.flipud(mask).copy()
    if np.random.rand() < 0.5:
        img = np.clip(img.astype(np.float32) * np.random.uniform(0.85, 1.15), 0, 255)
    return img, mask


def to_tensors(img: np.ndarray, mask: np.ndarray = None):
    """Normalize RGB image with ImageNet stats and convert to CHW PyTorch tensors."""
    norm = (img.astype(np.float32) / 255.0 - MEAN) / STD
    img_t = torch.from_numpy(norm).permute(2, 0, 1)
    if mask is None:
        return img_t
    mask_t = torch.from_numpy(mask).permute(2, 0, 1).float()
    return img_t, mask_t


class SteelDataset(Dataset):
    """PyTorch Dataset returning normalized steel strip images and 4-channel masks."""

    def __init__(self, df: pd.DataFrame, img_dir: str, is_train: bool = False, is_test: bool = False):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.is_train = is_train
        self.is_test = is_test

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_id = row["image_id"]
        img = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, f"{img_id}.jpg")), cv2.COLOR_BGR2RGB)

        if self.is_test:
            return to_tensors(img), img_id

        mask = np.zeros((IMG_H, IMG_W, 4), dtype=np.uint8)
        for c_idx, c_name in enumerate(CLASSES):
            mask[:, :, c_idx] = rle_decode(row[f"{c_name}_rle"])

        if self.is_train:
            img, mask = augment_pair(img, mask)
        img_t, mask_t = to_tensors(img, mask)
        return img_t, mask_t, img_id


def main():
    parser = argparse.ArgumentParser(description="Verify data preprocessing and stratified folds.")
    parser.add_argument("--train-csv", default="data/train.csv")
    args = parser.parse_args()

    df_images = build_stratified_folds(args.train_csv)
    print(f"Total unique images: {len(df_images)}")
    print("Class prevalence per fold:")
    print(df_images.groupby("fold")[[f"{c}_present" for c in CLASSES]].mean().round(4))


if __name__ == "__main__":
    main()
