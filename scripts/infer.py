"""Inference script with optional horizontal-flip TTA and Kaggle RLE export."""

import argparse
import csv
import os
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from scripts.preprocess import CLASSES, MIN_AREAS, SteelDataset, rle_encode
from scripts.train import PROB_THRESH, binarize_predictions, build_model


@torch.no_grad()
def generate_submission(
    model_name: str,
    checkpoint_path: str,
    test_dir: str,
    sample_sub_path: str,
    output_path: str = "submission.csv",
    batch_size: int = 8,
    thresh: float = PROB_THRESH,
    use_tta: bool = True,
):
    """Run test inference, filter noise masks, encode RLEs, and validate CSV."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(model_name).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()

    sub_df = pd.read_csv(sample_sub_path, dtype=str)
    test_ids = sub_df["image_id"].unique()
    loader = DataLoader(SteelDataset(pd.DataFrame({"image_id": test_ids}), test_dir, is_test=True),
                        batch_size=batch_size, shuffle=False)

    preds_map = {}
    for images, img_ids in tqdm(loader, desc="Test Inference"):
        x = images.to(device)
        probs = torch.sigmoid(model(x))
        if use_tta:
            probs_flip = torch.flip(torch.sigmoid(model(torch.flip(x, dims=[-1]))), dims=[-1])
            probs = 0.5 * (probs + probs_flip)

        masks_bin = binarize_predictions(probs.cpu().numpy(), thresh=thresh, min_areas=MIN_AREAS)
        for b, img_id in enumerate(img_ids):
            for c, c_name in enumerate(CLASSES):
                preds_map[(img_id, c_name)] = rle_encode(masks_bin[b, c])

    sub_df["mask_rle"] = [preds_map.get((r.image_id, r.defect_type), " ") for r in sub_df.itertuples()]
    sub_df.to_csv(output_path, index=False, quoting=csv.QUOTE_ALL)

    check = pd.read_csv(output_path)
    assert check.isnull().sum().sum() == 0 and len(check) == len(sub_df)
    print(f"Saved {output_path}: {check.shape} | Defect masks: {(check['mask_rle'].str.strip() != '').sum()}")


def main():
    parser = argparse.ArgumentParser(description="Generate Kaggle RLE submission from a saved checkpoint.")
    parser.add_argument("--model", default="advanced_fpn", choices=["scratch_unet", "pretrained_unet", "advanced_fpn"])
    parser.add_argument("--checkpoint", default="checkpoints/advanced_fpn_best.pth")
    parser.add_argument("--test-dir", default="data/test")
    parser.add_argument("--sample-sub", default="data/sample_submission.csv")
    parser.add_argument("--output", default="submission.csv")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--thresh", type=float, default=PROB_THRESH)
    parser.add_argument("--no-tta", action="store_true")
    args = parser.parse_args()

    generate_submission(
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        test_dir=args.test_dir,
        sample_sub_path=args.sample_sub,
        output_path=args.output,
        batch_size=args.batch_size,
        thresh=args.thresh,
        use_tta=not args.no_tta,
    )


if __name__ == "__main__":
    main()
