"""Small Gradio interface for reviewing one strip and its four predicted masks."""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image
import torch

try:  # project-root launch: python -m models.app
    from models.final_model import CLASSES, DEFAULT_THRESHOLD, load_checkpoint, predict_probabilities
except ModuleNotFoundError:  # Hugging Face Space with this folder as its root
    from final_model import CLASSES, DEFAULT_THRESHOLD, load_checkpoint, predict_probabilities

CHECKPOINT = Path(os.environ.get("MODEL_CHECKPOINT", "models/checkpoints/final_efficientnet_b0.pt"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")
MODEL, METADATA = load_checkpoint(CHECKPOINT, DEVICE)


def inspect(image: Image.Image, threshold: float):
    probabilities = predict_probabilities(MODEL, image, DEVICE)
    outputs = []
    for index, name in enumerate(CLASSES):
        mask = probabilities[index] >= threshold
        overlay = np.asarray(image.convert("RGB")).copy()
        overlay[mask] = (255, 40, 40)
        outputs.extend([Image.fromarray(overlay), Image.fromarray((probabilities[index] * 255).astype(np.uint8))])
    return outputs


with gr.Blocks(title="Industrial Surface Anomaly Segmentation") as demo:
    gr.Markdown("# Industrial Surface Anomaly Segmentation\nUpload a native 800×128 strip. Red overlays show thresholded defect masks; grayscale panels show probabilities.")
    with gr.Row():
        image = gr.Image(type="pil", label="Input strip")
        threshold = gr.Slider(0.05, 0.95, value=float(METADATA.get("threshold", DEFAULT_THRESHOLD)), step=0.01, label="Probability threshold")
    button = gr.Button("Segment")
    outputs = []
    with gr.Column():
        for defect in CLASSES:
            gr.Markdown(f"### {defect}")
            with gr.Row():
                outputs.extend([gr.Image(label="Overlay"), gr.Image(label="Probability")])
    button.click(inspect, inputs=[image, threshold], outputs=outputs)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
