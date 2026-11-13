"""Final candidate: ImageNet EfficientNet-B0 encoder with an SMP U-Net decoder.

Inputs are native 128x800 grayscale strips normalized to [0, 1]. Outputs are
four independent defect logits in the order in ``CLASSES``. The independent
sigmoid heads preserve the competition's per-class mask/RLE representation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
import segmentation_models_pytorch as smp

HEIGHT, WIDTH = 128, 800
CLASSES = ("defect_a", "defect_b", "defect_c", "defect_d")
DEFAULT_THRESHOLD = 0.5  # Change only after selecting it on validation data.


def build_model(*, pretrained: bool = True) -> torch.nn.Module:
    """Create the selected architecture; pretrained weights initialize training."""
    return smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights="imagenet" if pretrained else None,
        in_channels=1,
        classes=len(CLASSES),
        encoder_depth=5,
        decoder_channels=(256, 128, 64, 32, 16),
        decoder_use_norm="batchnorm",
        decoder_interpolation="nearest",
        activation=None,
    )


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a project checkpoint and its inference metadata."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model, checkpoint


def preprocess(image: Image.Image | np.ndarray) -> torch.Tensor:
    """Convert one image to a [1, 1, 128, 800] grayscale float tensor."""
    if isinstance(image, Image.Image):
        image = image.convert("L")
        if image.size != (WIDTH, HEIGHT):
            raise ValueError(f"Expected native image size {(WIDTH, HEIGHT)}, got {image.size}")
        array = np.asarray(image, dtype=np.float32) / 255.0
    else:
        array = np.asarray(image)
        if array.ndim == 3:
            if array.shape[-1] == 3:
                array = np.asarray(Image.fromarray(array.astype(np.uint8)).convert("L"))
            else:
                raise ValueError(f"Expected grayscale or RGB image, got shape {array.shape}")
        if array.shape != (HEIGHT, WIDTH):
            raise ValueError(f"Expected native image shape {(HEIGHT, WIDTH)}, got {array.shape}")
        array = array.astype(np.float32)
        if array.max(initial=0) > 1:
            array /= 255.0
    return torch.from_numpy(np.ascontiguousarray(array))[None, None]


@torch.inference_mode()
def predict_probabilities(
    model: torch.nn.Module,
    image: Image.Image | np.ndarray,
    device: str | torch.device = "cpu",
    tta_hflip: bool = False,
) -> np.ndarray:
    """Return [4,128,800] probabilities, optionally averaging a horizontal flip."""
    model.eval()
    tensor = preprocess(image).to(device)
    probabilities = torch.sigmoid(model(tensor))
    if tta_hflip:
        flipped = torch.flip(tensor, dims=(-1,))
        flipped_probabilities = torch.sigmoid(model(flipped))
        flipped_probabilities = torch.flip(flipped_probabilities, dims=(-1,))
        probabilities = 0.5 * (probabilities + flipped_probabilities)
    return probabilities[0].float().cpu().numpy()


def encode_rle(mask: np.ndarray) -> str:
    """Encode a binary 128x800 mask using 1-indexed column-major runs."""
    flat = np.asarray(mask, dtype=np.uint8).reshape(-1, order="F")
    padded = np.concatenate(([0], flat, [0]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    starts = changes[::2] + 1
    lengths = changes[1::2] - changes[::2]
    return " ".join(f"{start} {length}" for start, length in zip(starts, lengths))


def predictions_to_rles(probabilities: np.ndarray, threshold=DEFAULT_THRESHOLD) -> list[str]:
    """Threshold [4,H,W] probabilities using one or four class thresholds."""
    if probabilities.shape != (len(CLASSES), HEIGHT, WIDTH):
        raise ValueError(f"Expected {(len(CLASSES), HEIGHT, WIDTH)}, got {probabilities.shape}")
    if np.isscalar(threshold):
        thresholds = [float(threshold)] * len(CLASSES)
    elif isinstance(threshold, dict):
        thresholds = [float(threshold[name]) for name in CLASSES]
    else:
        thresholds = [float(value) for value in threshold]
    if len(thresholds) != len(CLASSES):
        raise ValueError(f"Expected one threshold or {len(CLASSES)} class thresholds")
    return [encode_rle(probabilities[i] >= thresholds[i]) for i in range(len(CLASSES))]
