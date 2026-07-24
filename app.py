import os
from pathlib import Path

import torch
import gradio as gr
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).parent
DEFAULT_WEIGHTS = PROJECT_ROOT / r"models\best_epoch10.pt"


def _pick_device() -> str | int:
    return 0 if torch.cuda.is_available() else "cpu"


def _load_model(weights_path: str) -> YOLO:
    p = Path(weights_path)
    if not p.is_file():
        raise FileNotFoundError(f"Weights not found: {p.resolve()}")
    return YOLO(str(p))


def predict(image, weights_path: str, topk: int = 2):
    if not weights_path:
        raise gr.Error("Pilih file model (.pt) terlebih dahulu.")

    model = _load_model(weights_path)
    device = _pick_device()

    results = model.predict(
        source=image,
        imgsz=224,
        device=device,
        verbose=False,
    )

    r = results[0]
    probs = r.probs
    if probs is None:
        raise RuntimeError("No classification probabilities returned. Ensure you loaded a *-cls.pt model.")

    data = probs.data.detach().cpu().tolist()
    names = model.names
    conf = {names.get(i, str(i)): float(p) for i, p in enumerate(data)}

    top_sorted = sorted(conf.items(), key=lambda x: x[1], reverse=True)
    top_sorted = top_sorted[: max(1, min(topk, len(top_sorted)))]

    pred_label, pred_conf = top_sorted[0]
    summary = "\n".join([f"{k}: {v:.4f}" for k, v in top_sorted])
    title = f"Predicted: {pred_label} (conf={pred_conf:.4f})"

    return title, conf, summary


with gr.Blocks(title="YOLO11 Thumbnail Classifier") as demo:
    gr.Markdown(
        """# YOLO11 Classifier (vulgar vs nonvulgar)
Upload 1 image lalu klik **Predict**.

Model default ada di: `models/best_epoch10.pt`
"""
    )

    with gr.Row():
        image_in = gr.Image(type="pil", label="Upload image")

    # File picker only (no manual path textbox)
    weights_in = gr.File(
        label="Pilih model (.pt)",
        file_types=[".pt"],
        type="filepath",
        value=str(DEFAULT_WEIGHTS) if DEFAULT_WEIGHTS.exists() else None,
    )

    topk_in = gr.Slider(1, 10, value=2, step=1, label="Top-K")

    btn = gr.Button("Predict")

    title_out = gr.Markdown()
    conf_out = gr.Label(num_top_classes=10, label="Probabilities")
    summary_out = gr.Textbox(lines=4, label="Top-K summary")

    btn.click(
        fn=predict,
        inputs=[image_in, weights_in, topk_in],
        outputs=[title_out, conf_out, summary_out],
    )


if __name__ == "__main__":
    os.environ.setdefault("GRADIO_TEMP_DIR", str(PROJECT_ROOT / ".gradio_tmp"))
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True)
